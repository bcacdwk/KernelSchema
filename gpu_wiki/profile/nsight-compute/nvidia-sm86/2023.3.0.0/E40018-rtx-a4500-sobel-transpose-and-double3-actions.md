# E40018　RTX A4500 的六个 NCU action 能解释哪些访存差异？

<a id="samples"></a>

NVIDIA 随工具分发的三对示教报告都记录了 **NVIDIA RTX A4500（CC 8.6、56 SM）**，各有一个 range、一个 action、839 个不同 metric 名。Session 的 **Nsight Compute Target 2023.3.0.0 build 33266684** 是生产端，命令路径含 2023.3.1，读取原件的安装包是 2025.4.1.0。六次 Session 都记 CUDA 12.3、display driver 545.19。附表保留采集时间（原时区未注明）、输入、几何、原计数和字节，读表即可复算。[六个 action 及完整 metric 名](E40018-sample-actions.tsv) · [E10029 报告设备的可见容量及其他资源](../../../../hardware/nvidia/E10029-rtx-a4500-device-attributes.md#reported-device)

| 同一示例的两次独立启动 | 输入和每 CTA 线程 | 同窗可比的计数 | 单 action 时长 |
| --- | --- | --- | --- |
| Sobel float / double | 1024×1024 像素，grid 64×64，block 16×16 | 22 / 34 regs/thread；float 的 long-scoreboard 原始 warp 样本共 372，其中最热 PC 有 274（73.7%） | 31,872 / 628,032 ns |
| FP32 transposeCoalesced / transposeNoBankConflicts | 8192×8192，grid 256×256，block 32×8，均 24 regs/thread | 每个 action 都是 8,388,608 global-load sectors / 2,097,152 requests = 4；shared-load conflicts 为 65,011,712 / 0，shared-load wavefronts 为 67,446,928 / 2,098,898 | 1,420,832 / 997,632 ns |
| addConstDouble / addConstDouble3 | 同为 1,048,576 个 double3、每数组 24 MiB，block 256，grid 12,288 / 4,096，均 16 regs/thread | 同为 98,304 global-load requests；分别 786,432 / 2,359,296 sectors，即 8 / 24 sectors/request | 89,728 / 89,856 ns |

**Sobel 的 274/372 是谁的份额？** 分母是 float 版这次 action 的一个 stall reason 的原始样本，分子是同一 reason 的绝对 PC 0x7ff17525d470 的计数。换成所有 stall、所有周期或整台 GPU 的时间就改变了分母。要研究 float/double 的时长差，下一步查两份 action 的动态指令、pipe 与编译资源；这对含访存和控制流的图像核不足以测 FP64 峰值。[原 PC 的统计方法](../../nvidia-sm103/2025.4.0.0/E40007-pc-correlation-and-source-lines.md#measurement)

**转置加一列为何值得查 shared？** 两核把 32×32 tile 搬入 shared；第二份把物理行距从 32 改为 33 个 float。global load 两行各自仍为 4 sectors/request，shared load 额外 wavefront 消失，1,420,832 / 997,632 = **1.424×**。要将这个解释迁至新输入，应同时取 load/store 的对应路径、字节和时长，再确认新的 tile、访问方向及冲突。

**double3 的 sectors/request 变成三倍，时间也会三倍吗？** 同一块数组被视作连续标量 double 或每线程一个 double3。每个 double3 含三个 double，标量版本以三倍线程数发射。两次 duration 相差 128 ns；物理 DRAM read 分别是 25,170,176 与 25,172,480 B。因此 L1 全局 load 的 sectors/request 不能直接换成 DRAM bytes、实际 GB/s 或端到端加速。申请对照时固定相同元素数和总工作量，取目标层的同窗分子分母。

来源为 NVIDIA Nsight Compute 安装包的 instructionMix、sharedBankConflicts、uncoalescedGlobalAccesses 随附范例。此页只保留示例输入与可核实的事实。
