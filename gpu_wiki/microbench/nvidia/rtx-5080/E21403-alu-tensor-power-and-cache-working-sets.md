# E21403 RTX 5080 的 ALU、精度功耗与缓存工作集

RTX 5080/GB203 的精度功耗实验中，五个输入格为 16.753、39.383、46.723、46.661、46.806 W。FP4 的约 16.75 W 是功耗；指针链工作集大于 71 MB 的约 876.7 cycles 是独立时延观测。

**SM120 上的混合 ALU 和矩阵精度与缓存测法各有哪些条件？**

<a id="measurement-conditions"></a>

## 设备、计时与输入

按操作、输入或计时窗口选择结果。 依赖链指令延迟、独立链发射率和全设备吞吐分别使用各自的分母。

按数据源、目的层、工作集和并行度找工况。 比较带宽时对齐逻辑载荷口径，比较指针链时对齐实际依赖访问数。

<a id="measurement-protocol"></a>

## RTX-5080 · 指令与计时

**论文方法与观察**

| 对象或问题 | 数值或结论 | 设备、方法与输入 |
| --- | --- | --- |
| IV-C FP64 Execution Units | 仅执行两条相依 FP64 指令时，RTX 5080 的片段为 37.5 cycles，1024 条链另见表 III。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 37.5 cycles · 原文讨论/方法 |
| VII-A Dense GEMM | GEMM 的 32 MB workspace 和每形状 100 次均值，功耗用 nvidia-smi。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 原文讨论/方法 |
| FP64 dependent instructions ×2 | 37.5 cycles | RTX GeForce 5080 / GB203 · 两条相依指令，与 1024 条链分开 · 依赖/完成时延 |
| MMA completion | 1.21094 cycles | RTX GeForce 5080 / GB203 · ILP=1，1 warp · 图 5，作者报告的 completion cycles/instruction |

<a id="dense-fp8-gemm"></a>

## cuBLASLt 的 FP8 Dense GEMM：图 11 时长与表 VII 吞吐

8192³ 的 RTX 5080 耗时 **4.710 ms**，这个点只写在图 11 图注。按论文公式，`2 × 8192³ / (0.004710 s × 10¹²) = 233.44 TFLOP/s`。表 VII 却印 **0.233 TFLOP/s**，相差约 1000 倍。其他形状缺同样精度的图注时长，以下保留表 VII 原印数和单位。

| M × N × K | H100 PCIe / GH100（原表 TFLOP/s） | RTX 5080 / GB203（原表 TFLOP/s） |
| --- | ---: | ---: |
| 8192 × 8192 × 8192 | 0.887 | 0.233 |
| 2048 × 2048 × 2048 | 0.554 | 0.191 |
| 2048 × 2048 × 4096 | 0.674 | 0.192 |
| 2048 × 4096 × 8192 | 0.759 | 0.217 |
| 1024 × 1024 × 1024 | 0.239 | 0.134 |

这里 D-GEMM 表示 Dense GEMM。cuBLASLt 计算 D=AᵀB+C，A/B 为 FP8 E4M3，C 为 BF16，D 存 FP8，workspace 32 MB，各形状计 100 次均值。以上是整次矩阵运算；单 warp 的 MMA 完成周期有各自的操作数与窗口。[图 11、表 VII 与算式](https://arxiv.org/html/2507.10789v2#S7.SS1)

<a id="mixed-alu-chains"></a>

## 混合 INT32 mad 与 FP32 fma 的 true / completion 周期

表 III 比较 INT32 `mad`、FP32 `fma` 以及混合两者的指令流，FP64 单列。每格依次为串行依赖链的 true latency、独立指令可重叠的 completion latency，单位均为 cycles/instruction。每种负载执行 1024 次取均值，GB203 的首轮偏高，作者将其排除。论文没有给出 Mixed 1/2 的精确顺序和比例。

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2507.10789v2 · RTX GeForce 5080 / GB203 | GPUs = GB203，Pure INT32 = 4/16.97 cycles，Pure FP32 = 4/7.97 cycles，Mixed 1 = 15.96/14 cycles，Mixed 2 = 26.28/18 cycles，Pure FP64 = 63.57/11 cycles | GPUs=GB203，原表用 true/completion 成对报告，第 IV 节开头给出两种定义，第 IV.A 节说明 clock64 开销。GB203 名称见设备表 I。 |

<a id="low-precision-matrix-operands"></a>

## low precision matrix operands

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2507.10789v2 · RTX GeForce 5080 / H100 PCIe (per row) | Format = e2m1，D-Types = FP4，PTX Instruction = .m16n8k32.row.col.f32.e2m1.e2m1.f32 | Format=e2m1 |
| 2507.10789v2 · RTX GeForce 5080 / H100 PCIe (per row) | Format = e3m2，D-Types = FP6，PTX Instruction = .m16n8k32.row.col.f32.e3m2.e3m2.f32 | Format=e3m2 |
| 2507.10789v2 · RTX GeForce 5080 / H100 PCIe (per row) | Format = e2m3，D-Types = FP6，PTX Instruction = .m16n8k32.row.col.f32.e2m3.e2m3.f32 | Format=e2m3 |
| 2507.10789v2 · RTX GeForce 5080 / H100 PCIe (per row) | Format = e4m3，D-Types = FP8，PTX Instruction = .m16n8k32.row.col.f32.e4m3.e4m3.f32 | Format=e4m3 |
| 2507.10789v2 · RTX GeForce 5080 / H100 PCIe (per row) | Format = e5m2，D-Types = FP8，PTX Instruction = .m16n8k32.row.col.f32.e5m2.e5m2.f32 | Format=e5m2 |

<a id="power-by-dtype"></a>

## power by dtype

论文给出的五种输入分别消耗多少瓦，作者用哪一段解释了该表？

Jarmusch 等表 VI 的两列为功耗，单位 W。 §V.C 的结果段直接把 FP4 的 16.753 释为约 16.75 W，又说明 FP6、FP8 的约 39/46 W 与 GH100 的约 55 W。 GB203 的五格为 16.753、39.383、46.723、46.661、46.806 W。 GH100 的两个 FP8 格为 55.823、55.786 W。 原表的输入格式与功耗列分别列于表 VI，§V.C 将 FP4、FP6、FP8 的该项数值解释为 W。

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2507.10789v2 · RTX GeForce 5080 / H100 PCIe (per row) | Data Formats = FP4 e2m1，Blackwell = 16.753 W | §V.C 的功耗。 Data Formats=FP4 e2m1 |
| 2507.10789v2 · RTX GeForce 5080 / H100 PCIe (per row) | Data Formats = FP6 e2m3，Blackwell = 39.383 W | §V.C 的功耗。 Data Formats=FP6 e2m3 |
| 2507.10789v2 · RTX GeForce 5080 / H100 PCIe (per row) | Data Formats = FP6 e3m2，Blackwell = 46.723 W | §V.C 的功耗。 Data Formats=FP6 e3m2 |
| 2507.10789v2 · RTX GeForce 5080 / H100 PCIe (per row) | Data Formats = FP8 e4m3，Blackwell = 46.661 W | §V.C 的功耗。 Data Formats=FP8 e4m3 |
| 2507.10789v2 · RTX GeForce 5080 / H100 PCIe (per row) | Data Formats = FP8 e5m2，Blackwell = 46.806 W | §V.C 的功耗。 Data Formats=FP8 e5m2 |

<a id="working-set-protocol"></a>

## RTX-5080 · 访存工况

**论文方法与观察**

| 对象或问题 | 数值或结论 | 设备、方法与输入 |
| --- | --- | --- |
| V-D Warp Scaling and Shared Memory Access | 一 warp、ILP=1 的低精度 MMA，RTX 5080 为 1.21094 cycles，H100 PCIe 为 1.65625 cycles，作者称 completion。 6 ILP、32 warp 的吞吐另计。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 1.21094 cycles，1.65625 cycles · 原文讨论/方法 |
| VI-A Memory Hierarchy Overview | 作者用 128/256 KB、30/60 MB 量级标识三个工作集区间。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 128KB，256KB，30 MB，60MB · 原文讨论/方法 |
| VI-A Memory Hierarchy Overview | S6.I1.i1.p1 两个 L1 区间端点的近似分段，见同页总段。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 128KB，256KB · 原文讨论/方法 |
| VI-A Memory Hierarchy Overview | S6.I1.i2.p1 两个 L2 区间端点的近似分段，见同页总段。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 30 MB，60MB · 原文讨论/方法 |
| VI-B Shared Memory and L1 Cache Behavior | 两卡在 Fig.6 所示 L1 区域的 pointer chase 约 30–40 cycles。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 30-40 cycles · 原文讨论/方法 |
| VI-B Shared Memory and L1 Cache Behavior | H100 PCIe 与 RTX 5080 的合并 L1/SMEM 报 256、128 KB/SM。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 256 KB，128 KB · 原文讨论/方法 |
| VI-B Shared Memory and L1 Cache Behavior | 动态申请 SMEM 约 227 KB/SM（GH100）和 99 KB/SM（GB203），文中静态默认均标 48 KB/SM。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 227 KB，99 KB，48 KB · 原文讨论/方法 |
| VI-C L2 Cache | 常规 L2 命中 RTX 5080 约 358 cycles、H100 PCIe 约 273，H100 PCIe 在 31–45 MB 报约 508 cycles。 分区机理是作者解释。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 358 cycles，273 cycles，508 cycles，31 MB，45 MB，65 MB，50 MB · 原文讨论/方法 |
| VI-D Global Memory | 持续读 H100 PCIe/RTX 5080 为 15.8/8.2 TB/s，写为 2.2/1.6，Fig.6 的 H100 超 55 MB 约 658.7 cycles，RTX 5080 超 71 MB 约 876.7 cycles。 作者未单列此持续读写的实际流量层级。 | RTX GeForce 5080 / H100 PCIe（逐卡见自述） · 15.8 TB/s，8.2 TB/s，2.2 TB/s，1.6 TB/s，71 MB，55 MB，876.7 cycles，658.7 cycles · 原文讨论/方法 |
| L1 pointer chase | 30–40 cycles | RTX GeForce 5080 / GB203 · Fig.6 的 L1 区段 · 依赖/完成时延 |
| L2 pointer chase | 358 cycles | RTX GeForce 5080 / GB203 · 常规命中，约数 · 依赖/完成时延 |
| sustained read | 8.2 TB/s | RTX GeForce 5080 / GB203 · Fig.10，持续传输，流量层级未单列 · 整次持续读/写 |
| sustained write | 1.6 TB/s | RTX GeForce 5080 / GB203 · Fig.10 · 整次持续读/写 |
| global pointer chase | 876.7 cycles | RTX GeForce 5080 / GB203 · Fig.6，超 71 MB · 依赖/完成时延 |

## 相关实验与规格

[RTX-5080 的硬件规格与适用条件](../../../hardware/nvidia/E10013-rtx-5080-hardware-specifications.md)

实验与规格表据 Aaron Jarmusch 等的论文改编，按设备、精度与计时窗重新编排。[论文与原表](https://arxiv.org/html/2507.10789v2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
