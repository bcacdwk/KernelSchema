# E21001 B200 的指令、功耗与逐精度吞吐

Jarmusch 等报告 B200 的 INT8→INT32 为 3928.5 TOPS，FP8/FP4 的另一组指令窗为 1912.8/3850.1 TFLOPS。表 VII 的 H200 INT8 对照为 3088.4，按同整数口径比约 1.27；FP4/FP6 的 New 无 H200 分母。

**混合 ALU、张量核与不同 dtype 的值如何保持原单位和 New/N/A？**

<a id="measurement-conditions"></a>

## 设备、计时与输入

按操作、输入或计时窗口选择结果。 依赖链指令延迟、独立链发射率和全设备吞吐分别使用各自的分母。

<a id="measurement-protocol"></a>

## B200 · 指令与计时

**论文方法与观察**

| 对象或问题 | 数值或结论 | 设备、方法与输入 |
| --- | --- | --- |
| III-A Blackwell Architecture | B200 双 die 作为一个设备的作者架构说明。 | B200，H200 对照只依原段 · 192 GB · 原文讨论/方法 |
| VI-A 5th-Generation Tensor Cores | 表 V，B200 的依赖链 SI-LAT 在这些 tile 约 11.0–11.4 cycles。 Hopper 使用 wgmma，作者未测管线深度。 | B200，H200 对照只依原段 · 11.0–11.4 cycles · 原文讨论/方法 |
| VI-A 5th-Generation Tensor Cores | 表 VI 横跨多个精度。 吞吐分子分别为浮点操作或整数操作，延迟 11.2–12.6 cycles。 | B200，H200 对照只依原段 · INT8 3928.5 TOPS，11.2–12.6 cycles · 原文讨论/方法 |
| VI-A 5th-Generation Tensor Cores | 表 VI，作者报告 FP16 输入换累加器时吞吐 964.8→482.4 TFLOPS，归因属于作者解释。 | B200，H200 对照只依原段 · 482.4 TFLOPS，50% · 原文讨论/方法 |
| VI-A 5th-Generation Tensor Cores | 表 VI 的 INT8 是 3928.5 TOPS，FP8/FP4 分别为 1912.8/3850.1 TFLOPS。 | B200，H200 对照只依原段 · 3928.5 TOPS，1912.8 TFLOPS，3850.1 TFLOPS · 原文讨论/方法 |
| VI-B Extended Precision Support: FP4 and FP6 | 表 VI 的 FP4/FP6 累加列为 FP16，§VI.B 写 PTX .f32，两组作者读数只带双引与未解类型。 | B200，H200 对照只依原段 · 12.6 cycles，2567.2 TFLOPS · 原文讨论/方法 |
| VI-B Extended Precision Support: FP4 and FP6 | FP4 的完整算法路径包含转换，作者没有单独计时解量化。 MXFP4/32 与 NVFP4/16 分列。 | B200，H200 对照只依原段 · 12.6 cycles，96.2% · 原文讨论/方法 |
| VI-B Extended Precision Support: FP4 and FP6 | 表 VII 的整配置比例与表 VI 的指令工况分列，FP6 的 5134.4 与 FP4 的 7700.2 TFLOPS 各自回表。 | B200，H200 对照只依原段 · 5134.4 TFLOPS，96.0%，7700.2 TFLOPS，96.2% · 原文讨论/方法 |
| VI-B Extended Precision Support: FP4 and FP6 | 表 VII 的利用率由作者给定理论峰值归一，访存/发射归因需要相应计数。 | B200，H200 对照只依原段 · 3850.6 TFLOPS，96.3%，7700.2 TFLOPS，96.2%，96–99% · 原文讨论/方法 |
| VII-A Experimental Methodology | 整算子 10 次热身后 100 次，另有分位数和 NVML 10 ms 采样窗。 | B200，H200 对照只依原段 · 10ms · 原文讨论/方法 |
| VII-B 1 Precision Mode Impact | 精度/缓存利用涉及 Mistral 实际负载，不能充作 load 指令计量。 | B200，H200 对照只依原段 · 原文讨论/方法 |
| VII-B 1 Precision Mode Impact | 模型 perplexity 比较不属微测。 | B200，H200 对照只依原段 · 原文讨论/方法 |
| VII-B 2 Batch Size Sensitivity | Mixtral 时延的批量和 P99/median 是整模型口径。 | B200，H200 对照只依原段 · 原文讨论/方法 |
| VII-C 1 FP64 Performance | 作者区分 DGEMM FP64 路径与 tcgen05，整核吞吐按矩阵。 | B200，H200 对照只依原段 · 36.3 TFLOPS，80.7%，40 TFLOPS，18.9 TFLOPS，55.6%，34 TFLOPS，45% · 原文讨论/方法 |

<a id="matrix-type-and-opcode"></a>

## 各精度的 PTX 与 SASS 对照

若论文只给映射或图、没有配套 cubin 与原表，应将实证限定在哪一步？

原论文按其版本与设备保存只有示意图、明确 n/a、作者描述的 PTX/SASS 映射及量纲，不从图像反推原始点。 图中同一现象若正文给出具体数值，引用相应正文条件。 每格以版本、表/图、行/列与字段为键。 另一台设备或另一版本同名指令不能给论文补 cubin 及 n/a。

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2512.02189v3 · B200 / H200 (per row) | Precision = FP16, BF16，PTX ( tcgen05.mma ) = kind::f16，SASS = HMMA，wgmma = HGMMA | Precision=FP16, BF16 |
| 2512.02189v3 · B200 / H200 (per row) | Precision = FP32, TF32，PTX ( tcgen05.mma ) = kind::tf32，SASS = HMMA，wgmma = HGMMA | Precision=FP32, TF32 |
| 2512.02189v3 · B200 / H200 (per row) | Precision = FP8，PTX ( tcgen05.mma ) = kind::mxf8 / f8f6f4，SASS = QMMA，wgmma = QGMMA | Precision=FP8 |
| 2512.02189v3 · B200 / H200 (per row) | Precision = FP6，PTX ( tcgen05.mma ) = kind::mxf6，SASS = QMMA，wgmma = N/A | Precision=FP6 |
| 2512.02189v3 · B200 / H200 (per row) | Precision = FP4，PTX ( tcgen05.mma ) = kind::mxf4 / mxf4nvf4，SASS = OMMA，wgmma = N/A | Precision=FP4 |
| 2512.02189v3 · B200 / H200 (per row) | Precision = INT4, INT8，PTX ( tcgen05.mma ) = kind::i8，SASS = IMMA，wgmma = IGMMA | Precision=INT4, INT8 |
| 2512.02189v3 · B200 / H200 (per row) | Precision = FP64，PTX ( tcgen05.mma ) = not supported，SASS = — ∗，wgmma = DMMA | Precision=FP64 |

<a id="matrix-dependency-latency"></a>

## 矩阵操作依赖链的完成周期

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2512.02189v3 · Blackwell / B200 | Instruction = tcgen05.mma，Tile Shape = m64n64k16，Scope = Warp，SI-LAT (cycles) = 11.0 cycles | Instruction=tcgen05.mma，Tile Shape=m64n64k16，Scope=Warp，FP16，TMEM 作累加（Blackwell），作者 dependency-chain SI-LAT，非管线深度。 原方法，固定 FP4/FP6 方法。 |
| 2512.02189v3 · Blackwell / B200 | Instruction = tcgen05.mma，Tile Shape = m128n128k16，Scope = Warp，SI-LAT (cycles) = 11.3 cycles | Instruction=tcgen05.mma，Tile Shape=m128n128k16，Scope=Warp，FP16，TMEM 作累加（Blackwell），作者 dependency-chain SI-LAT，非管线深度。 原方法，固定 FP4/FP6 方法。 |
| 2512.02189v3 · Blackwell / B200 | Instruction = tcgen05.mma，Tile Shape = m256n256k16，Scope = Warp，SI-LAT (cycles) = 11.4 cycles | Instruction=tcgen05.mma，Tile Shape=m256n256k16，Scope=Warp，FP16，TMEM 作累加（Blackwell），作者 dependency-chain SI-LAT，非管线深度。 原方法，固定 FP4/FP6 方法。 |

<a id="matrix-shape-and-accumulation"></a>

## 矩阵形状、累加与输出类型

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2512.02189v3 · B200 | Input (A/B) = FP16，Accum (C/D) = FP16，Shape = m64n8k16，Latency = 11.2 cycles，Throughput = 964.8 TFLOPS | Input (A/B)=FP16，Accum (C/D)=FP16，Shape=m64n8k16，表 VI 给 m64n8k16，latency cycles、浮点吞吐 TFLOPS/整数 TOPS。 FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 |
| 2512.02189v3 · B200 | Input (A/B) = FP16，Accum (C/D) = FP32，Shape = m64n8k16，Latency = 11.5 cycles，Throughput = 482.4 TFLOPS | Input (A/B)=FP16，Accum (C/D)=FP32，Shape=m64n8k16，表 VI 给 m64n8k16，latency cycles、浮点吞吐 TFLOPS/整数 TOPS。 FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 |
| 2512.02189v3 · B200 | Input (A/B) = BF16，Accum (C/D) = FP32，Shape = m64n8k16，Latency = 11.4 cycles，Throughput = 481.6 TFLOPS | Input (A/B)=BF16，Accum (C/D)=FP32，Shape=m64n8k16，表 VI 给 m64n8k16，latency cycles、浮点吞吐 TFLOPS/整数 TOPS。 FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 |
| 2512.02189v3 · B200 | Input (A/B) = FP8，Accum (C/D) = FP16，Shape = m64n8k16，Latency = 11.8 cycles，Throughput = 1925.3 TFLOPS | Input (A/B)=FP8，Accum (C/D)=FP16，Shape=m64n8k16，表 VI 给 m64n8k16，latency cycles、浮点吞吐 TFLOPS/整数 TOPS。 FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 |
| 2512.02189v3 · B200 | Input (A/B) = FP8，Accum (C/D) = FP32，Shape = m64n8k16，Latency = 12.1 cycles，Throughput = 1912.8 TFLOPS | Input (A/B)=FP8，Accum (C/D)=FP32，Shape=m64n8k16，表 VI 给 m64n8k16，latency cycles、浮点吞吐 TFLOPS/整数 TOPS。 FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 |
| 2512.02189v3 · B200 | Input (A/B) = FP6，Accum (C/D) = FP16，Shape = m64n8k16，Latency = 12.3 cycles，Throughput = 2567.2 TFLOPS | Input (A/B)=FP6，Accum (C/D)=FP16，Shape=m64n8k16，表 VI 给 m64n8k16，latency cycles、浮点吞吐 TFLOPS/整数 TOPS。 FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 |
| 2512.02189v3 · B200 | Input (A/B) = FP4，Accum (C/D) = FP16，Shape = m64n8k16，Latency = 12.6 cycles，Throughput = 3850.1 TFLOPS | Input (A/B)=FP4，Accum (C/D)=FP16，Shape=m64n8k16，表 VI 给 m64n8k16，latency cycles、浮点吞吐 TFLOPS/整数 TOPS。 FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 |
| 2512.02189v3 · B200 | Input (A/B) = INT8，Accum (C/D) = INT32，Shape = m64n8k16，Latency = 11.9 cycles，Throughput = 3928.5 TOPS | Input (A/B)=INT8，Accum (C/D)=INT32，Shape=m64n8k16，表 VI 给 m64n8k16，latency cycles、浮点吞吐 TFLOPS/整数 TOPS。 FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 |

<a id="dtype-throughput"></a>

## B200 与 H200 同负载的逐精度吞吐

Aaron Jarmusch 等的表 VII 并列同负载的 B200 和 H200，% Peak 用 B200 的理论峰值作分母。 FP6、FP4 的 H200 栏均为 N/A，速度栏的 New 表示 B200 新增精度，这两行没有可计算的加速比。

表 VII 标题统写 TFLOPS。 浮点行沿用该单位，B200 的 INT8 数值 3928.5 在表 VI 的 INT8→INT32 行相同，正文明确写作 **3928.5 TOPS**。 H200 的 3088.4 是表 VII 同一 INT8 行的对照值，作者未在该格另标整数单位。 按同一整数吞吐口径，3928.5 / 3088.4 ≈ 1.27。

表 VI 的 m64n8k16 单独给 latency 与该 shape 的 throughput，表 VII 的 FP4、FP6 数字来自精度模式汇总。

| 精度 | B200 吞吐 | B200 / 理论峰值 | H200 吞吐 | 作者的 B200/H200 速度栏 |
| --- | --- | --- | --- | --- |
| FP64 | 44.8 TFLOPS | 99.6% | 34.0 TFLOPS | 1.32× |
| FP32 | 482.0 TFLOPS | 96.4% | 378.4 TFLOPS | 1.27× |
| TF32 | 964.5 TFLOPS | 96.5% | 756.9 TFLOPS | 1.27× |
| BF16 | 1926.4 TFLOPS | 96.3% | 1513.5 TFLOPS | 1.27× |
| FP16 | 1929.6 TFLOPS | 96.5% | 1515.2 TFLOPS | 1.27× |
| FP8 | 3850.6 TFLOPS | 96.3% | 3026.9 TFLOPS | 1.27× |
| FP6 | 5134.4 TFLOPS | 96.0% | N/A | New |
| FP4 | 7700.2 TFLOPS | 96.2% | N/A | New |
| INT8 | 3928.5 TOPS | 98.2% | 3088.4（INT8 同行对照，单位见上） | 1.27× |

## 相关实验与规格

[B200 的硬件规格与适用条件](../../../hardware/nvidia/E10002-b200-hardware-specifications.md)

实验与规格表据 Aaron Jarmusch 等的论文改编，按设备、精度与计时窗重新编排。[论文与原表](https://arxiv.org/html/2512.02189v3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
