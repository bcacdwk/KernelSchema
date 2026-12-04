# E21201 H200 逐精度张量吞吐

同一精度表的 H200 对照在 FP6/FP4 写为 N/A，B200 一列的 New 表示新增支持。这两行没有速度比。INT8 对照 3088.4 与 B200 的 3928.5 TOPS 可按整数运算口径得约 1.27。

**比较 H200 与 B200 同形状时哪些 dtype 无数据或分母缺失？**

<a id="measurement-conditions"></a>

## 设备、计时与输入

按操作、输入或计时窗口选择结果。 依赖链指令延迟、独立链发射率和全设备吞吐分别使用各自的分母。

<a id="matrix-dependency-latency"></a>

## matrix · 依赖与结果时延

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2512.02189v3 · Hopper / H200 (paper comparison) | Instruction = wgmma，Tile Shape = m64n64k16，Scope = Warp-group，SI-LAT (cycles) = 32.0 cycles | Instruction=wgmma，Tile Shape=m64n64k16，Scope=Warp-group，FP16，TMEM 作累加（Blackwell），作者 dependency-chain SI-LAT，非管线深度。 原方法，固定 FP4/FP6 方法。 |
| 2512.02189v3 · Hopper / H200 (paper comparison) | Instruction = wgmma，Tile Shape = m64n128k16，Scope = Warp-group，SI-LAT (cycles) = 64.0 cycles | Instruction=wgmma，Tile Shape=m64n128k16，Scope=Warp-group，FP16，TMEM 作累加（Blackwell），作者 dependency-chain SI-LAT，非管线深度。 原方法，固定 FP4/FP6 方法。 |
| 2512.02189v3 · Hopper / H200 (paper comparison) | Instruction = wgmma，Tile Shape = m64n256k16，Scope = Warp-group，SI-LAT (cycles) = 128.0 cycles | Instruction=wgmma，Tile Shape=m64n256k16，Scope=Warp-group，FP16，TMEM 作累加（Blackwell），作者 dependency-chain SI-LAT，非管线深度。 原方法，固定 FP4/FP6 方法。 |

<a id="dtype-throughput"></a>

## dtype throughput

Aaron Jarmusch 等的表 VII 并列同负载的 B200 和 H200，% Peak 用 B200 的理论峰值作分母。 FP6、FP4 的 H200 栏均为 N/A，速度栏的 New 表示 B200 新增精度，这两行没有可计算的加速比。

表 VII 标题统写 TFLOPS。 浮点行沿用该单位，B200 的 INT8 数值 3928.5 在表 VI 的 INT8→INT32 行相同，正文明确写作 **3928.5 TOPS**。 H200 的 3088.4 是表 VII 同一 INT8 行的对照值，作者未在该格另标整数单位。 按同一整数吞吐口径，3928.5 / 3088.4 ≈ 1.27。

| 精度 | H200 吞吐 | 作者的 B200/H200 速度栏 |
| --- | --- | --- |
| FP64 | 34.0 TFLOPS | 1.32× |
| FP32 | 378.4 TFLOPS | 1.27× |
| TF32 | 756.9 TFLOPS | 1.27× |
| BF16 | 1513.5 TFLOPS | 1.27× |
| FP16 | 1515.2 TFLOPS | 1.27× |
| FP8 | 3026.9 TFLOPS | 1.27× |
| FP6 | N/A | New |
| FP4 | N/A | New |
| INT8 | 3088.4（INT8 同行对照，单位见上） | 1.27× |

## 相关实验与规格

[H200 的硬件规格与适用条件](../../../hardware/nvidia/E10007-h200-hardware-specifications.md)

实验与规格表据 Aaron Jarmusch 等的论文改编，按设备、精度与计时窗重新编排。[论文与原表](https://arxiv.org/html/2512.02189v3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
