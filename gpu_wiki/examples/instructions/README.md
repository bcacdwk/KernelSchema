# Warp 指令依赖与发射

[样例目录](../README.md) › [instructions](README.md)

| 源文件或输入 | 关联条目、用途与先决条件 |
| --- | --- |
| [warp_issue.cu](warp_issue.cu) | E20050 · 一个或八个 warp 的 SHFL 依赖和发射。CUDA Toolkit、C++17 可用于静态反汇编，采集六种工况需要匹配的 GPU。 |

<a id="run"></a>

[E20050 的三个对照](../../microbench/nvidia/b300/measurement/E20050-dependency-chain-and-independent-issue-windows.md#warp-shuffle-example) 使用同一条 full-warp `shfl.sync.bfly.b32`，每次从 `lane ^ 1` 取 32 位值。给定每 warp 总指令数时，改变 warp 数或独立的寄存器链数。[CUDA 源码](warp_issue.cu)

使用 CUDA Toolkit 和兼容的 C++17 编译器，在本目录运行。以下目标适用于 A100，H100 可改为 `sm_90`，B300 可改为 `sm_103`。从 `nvcc --list-gpu-code` 可查该 Toolkit 支持的目标。

```bash
arch=sm_80
nvcc -O3 -std=c++17 -arch="$arch" -lineinfo warp_issue.cu -o warp_issue
nvcc -O3 -std=c++17 -arch="$arch" -lineinfo --cubin warp_issue.cu -o warp_issue.cubin
nvdisasm warp_issue.cubin > warp_issue.sass
cuobjdump --dump-sass warp_issue > warp_issue-executable.sass
```

无 GPU 可以检查两个 `shuffle` 函数的回边。单链循环应有一个 `SHFL.BFLY`，目的寄存器在下一次成为源；四链循环应有四个 `SHFL.BFLY`，各自读写不同寄存器。起点读时钟后有 CTA 同步，末端以各 lane 的比较结果做 barrier reduction，thread 0 在所有 lane 正确的路径才取第二次时钟。反汇编可逐目标核对这些数据依赖。

有可见 GPU 时执行：

```bash
./warp_issue
```

应打印设备名、计算能力及六行工况。每组固定每 warp 4,100 或 8,196 条 SHFL，顺次取 `(warps, chains) = (1,1)、(8,1)、(8,4)`。第一组的 `warp_inst` 分别为 4,100、32,800、32,800，第二组分别为 8,196、65,568、65,568。每条链有自己的 lane 标签，奇数轮后应在相邻 lane 找到该标签，偶数轮后回到原 lane。任何 lane 或链核验失败即停止，未检测到可用 CUDA 设备或兼容驱动退出 77。

`median_cycles` 对相同配置先独立启动一次预热，再取五次独立启动的设备总周期中位数；每次启动只有一个 CTA。`warp_inst_per_clk = warp_inst / median_cycles` 计目标指令，每条满 warp 的 SHFL 算一次。固定窗口开销可以用两个长度的差分估算。多 warp、多个独立寄存器还改变调度与回边成本，测到的是所列 CTA 的实际循环速率。[历史 CREDUX 的不同设备窗口与单位](../../microbench/nvidia/b300/arithmetic/E20001-warp-reduction-latency-and-throughput.md#credux-max-f32)
