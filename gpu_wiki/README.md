# GPU Wiki

从设备、指令、性能报告或编程接口选择入口。每个条目只有一个 E 号，文件名由编号和英文主题组成。E1 开头是硬件，E2 是微测，E4 是性能报告，E5–E9 依次是 CUDA C++、CuTe C++、CuTe DSL、PTX、SASS。

<a id="by-card"></a>

## 按卡查资源

同一台 B300 SXM6 AC 上，shared 默认 49,152 B/block、opt-in 232,448 B/block、总额 233,472 B/SM。MI355X 的 gfx950 卡档另列每 CU 的 160 KB LDS 与 64 个 bank。[E10001 B300 的 CTA 与 SM 资源](hardware/nvidia/E10001-b300-hardware-specifications.md#execution-limits) · [E10020 MI355X 的 LDS 容量与 bank 数](hardware/amd/E10020-mi355x-hardware-specifications.md#on-chip-memory) · [全部卡档](hardware/README.md)

<a id="by-instruction"></a>

## 按指令或访存查测法

B300 的 CREDUX.MAX.F32 单 warp 依赖链为 31 cyc，独立归约在 256 threads、1 CTA/SM 下为 1.70–1.71 warp-inst/clk/SM。要算 H100 的地址分布，可从 lane 的 sector 和 half-line 例进入。[E20001 CREDUX 的两个分母](microbench/nvidia/b300/arithmetic/E20001-warp-reduction-latency-and-throughput.md#credux-max-f32) · [E21101 H100 的访存地址与 bank](microbench/nvidia/h100/E21101-warp-address-sectors-and-shared-memory-banks.md) · [按卡与测量对象查微测](microbench/README.md)

<a id="by-tool"></a>

## 按工具、平台和采集版查报告

用 B300 的 NCU 2025.4.0.0 查 4096³ BF16 persistent-2CTA 热启动的物理 DRAM 带宽，或用 L20D 的 2025.4.1.0 查五个 capture 的时长中位数。[E40001 同一 action 的读写字节与 ns](profile/nsight-compute/nvidia-sm103/2025.4.0.0/E40001-gemm-action-bandwidth.md#gemm-hot) · [E40002 L20D 的五窗合并](profile/nsight-compute/nvidia-sm103/2025.4.1.0/E40002-l20d-capture-medians.md#launch) · [性能工具与平台](profile/README.md)

<a id="by-problem"></a>

## 按编程问题选择技术栈

SM103 的 CUTLASS 例 89 在 M128/N256/K64、VS16 下，SFA/SFB 分别占 512/1,024 B。要验证一个 cubin 具体发了哪条指令，可从 SASS 的函数相对偏移查起。[E60001 从坐标求 scale 布局](programming/cute-cpp/E60001-blockscaled-scale-layout.md#scale-layout) · [E90001 按同一 cubin 配对函数与偏移](programming/sass/E90001-cubin-function-offsets.md#same-cubin) · [五种编程栈](programming/README.md)

各层 [README.md](README.md) 按问题列出下一层，最下层把正文与同号的 TSV 放在一起。已知编号可直接搜文件名，例如 `E60001-`。需要复算时到[本地样例与输入](examples/README.md)，各目录附有运行命令、所需环境与预期输出。
