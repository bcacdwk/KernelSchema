# Warp 指令依赖、发射与 shared 争用

[样例目录](../README.md) › [instructions](README.md)

| 源文件或输入 | 关联条目、用途与先决条件 |
| --- | --- |
| [warp_issue.cu](warp_issue.cu) | E20050 · 一个或八个 warp 的 SHFL 依赖和发射。CUDA Toolkit、C++17 可用于静态反汇编，采集六种工况需要匹配的 GPU。 |
| [quack_gpu_pipe_microbench.cu](quack_gpu_pipe_microbench.cu) | E20001 · B300/SM103a，独立 shared 读、写、纯 CREDUX.MAX.F32 及读/写混跑五组。源于 QuACK 的 Apache-2.0 程序。 |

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

<a id="credux-paired"></a>

## B300 的 CREDUX.MAX.F32 与 shared 读写

本例据 QuACK 的 `gpu_pipe_microbench.cu`（修订 0735c7d4，提交作者 Tri Dao）改写。保留 FP32 max、八条寄存器链、16 个交错步及每步 0 或 4 条归约，只编译原实验用到的五种组合。运行参数固定为 256 threads/CTA、50000 轮，grid.x 查询当前可见设备的 SM 数。每个组合各一次预热和一次测量。[CUDA 源码](quack_gpu_pipe_microbench.cu) · [Apache-2.0 许可](LICENSE-quack.txt)

使用支持 SM103a 的 Toolkit 和 C++17 编译器，在本目录编译。显式的架构专用目标允许 `redux.sync.max.f32`。

```bash
nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a quack_gpu_pipe_microbench.cu -o quack_paired
cuobjdump --dump-sass quack_paired > quack_paired.sass
./quack_paired
```

CUDA 13.1.115 / GCC 13 的离线编译在五个核中按配置生成了 `CREDUX.MAX.F32`、`LDS.128`、`STS.128`；读组在计时前另有初始化 store。该次验证没有可见 CUDA 设备，运行入口返回 77。可见设备 0 为 CC 10.3 时，程序打印设备/网格、动态申请 B/CTA、occupancy 上界、最慢 CTA 周期、shared B/CTA、归约 warp-inst/CTA 以及两种速率。读/写项的分子分别为 3,276,800,000 B，r4 项为 25,600,000 warp-inst，混合行同时有这两项。最后两行把混跑实测周期各除以两个单跑周期的最大值与和。历史的约 1.71 warp-inst/clk/SM 与读/写配对比由原作者实机采集。[历史计时条件与复算](../../microbench/nvidia/b300/arithmetic/E20001-warp-reduction-latency-and-throughput.md#conditions)
