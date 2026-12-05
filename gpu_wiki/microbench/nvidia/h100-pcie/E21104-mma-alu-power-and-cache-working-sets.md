# E21104 H100 PCIe 的 MMA、ALU、功耗与工作集

GH100 PCIe 在 Jarmusch 等的指针链实验中，工作集大于 55 MB 时约 658.7 cycles。矩阵完成、ALU 混发和 NVML 功耗各有独立输入；功耗按 W，指令表按实际定义的 cycles 与 ILP。

**在同一篇论文的 H100 PCIe 实验中如何按精度和协议读取结果？**

<a id="measurement-conditions"></a>

## 设备、计时与输入

按操作、输入或计时窗口选择结果。 依赖链指令延迟、独立链发射率和全设备吞吐分别使用各自的分母。

按数据源、目的层、工作集和并行度找工况。 比较带宽时对齐逻辑载荷口径，比较指针链时对齐实际依赖访问数。

<a id="measurement-protocol"></a>

## H100-PCIe · 指令与计时

若比较 GH100 和 GB203 的整次矩阵调用，请按形状读[FP8 Dense GEMM 表 VII 与 RTX 5080 图注的单位冲突](../rtx-5080/E21403-alu-tensor-power-and-cache-working-sets.md#dense-fp8-gemm)。

**论文方法与观察**

| 对象或问题 | 数值或结论 | 设备、方法与输入 |
| --- | --- | --- |
| MMA completion | 1.65625 cycles | H100 PCIe / GH100 · ILP=1，1 warp · 图 5，作者报告的 completion cycles/instruction |

<a id="mixed-alu-chains"></a>

## 混合 INT32 mad 与 FP32 fma 的 true / completion 周期

表 III 比较 INT32 `mad`、FP32 `fma` 以及混合两者的指令流，FP64 单列。每格依次为串行依赖链的 true latency、独立指令可重叠的 completion latency，单位均为 cycles/instruction。每种负载执行 1024 次取均值，GB203 的首轮偏高，作者将其排除。论文没有给出 Mixed 1/2 的精确顺序和比例。

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2507.10789v2 · H100 PCIe / GH100 | GPUs = GH100，Pure INT32 = 4/16.69 cycles，Pure FP32 = 4/7.86 cycles，Mixed 1 = 31.62/16 cycles，Mixed 2 = 43.54/20 cycles，Pure FP64 = 8.04/13 cycles | GPUs=GH100，原表用 true/completion 成对报告，第 IV 节开头给出两种定义，第 IV.A 节说明 clock64 开销。GB203 名称见设备表 I。 |

<a id="power-by-dtype"></a>

## power by dtype

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2507.10789v2 · H100 PCIe / GH100 | Hopper = n/a | §V.C 的功耗。 Data Formats=FP4 e2m1 |
| 2507.10789v2 · H100 PCIe / GH100 | Hopper = n/a | §V.C 的功耗。 Data Formats=FP6 e2m3 |
| 2507.10789v2 · H100 PCIe / GH100 | Hopper = n/a | §V.C 的功耗。 Data Formats=FP6 e3m2 |
| 2507.10789v2 · H100 PCIe / GH100 | Hopper = 55.823 W | §V.C 的功耗。 Data Formats=FP8 e4m3 |
| 2507.10789v2 · H100 PCIe / GH100 | Hopper = 55.786 W | §V.C 的功耗。 Data Formats=FP8 e5m2 |

<a id="working-set-protocol"></a>

## H100-PCIe · 访存工况

**论文方法与观察**

| 对象或问题 | 数值或结论 | 设备、方法与输入 |
| --- | --- | --- |
| L1 pointer chase | 30–40 cycles | H100 PCIe / GH100 · Fig.6 的 L1 区段 · 依赖/完成时延 |
| L2 pointer chase | 273 cycles | H100 PCIe / GH100 · 常规命中，约数 · 依赖/完成时延 |
| L2 pointer chase | 508 cycles | H100 PCIe / GH100 · 31–45 MB，约数 · 依赖/完成时延 |
| sustained read | 15.8 TB/s | H100 PCIe / GH100 · Fig.10，持续传输，流量层级未单列 · 整次持续读/写 |
| sustained write | 2.2 TB/s | H100 PCIe / GH100 · Fig.10 · 整次持续读/写 |
| global pointer chase | 658.7 cycles | H100 PCIe / GH100 · Fig.6，超 55 MB · 依赖/完成时延 |

## 相关实验与规格

[H100-PCIe 的硬件规格与适用条件](../../../hardware/nvidia/E10005-h100-pcie-hardware-specifications.md)

实验与规格表据 Aaron Jarmusch 等的论文改编，按设备、精度与计时窗重新编排。[论文与原表](https://arxiv.org/html/2507.10789v2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
