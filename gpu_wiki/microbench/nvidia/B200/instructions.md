# B200 · 指令与计时

按操作、输入或计时窗口选择结果。依赖链指令延迟、独立链发射率和全设备吞吐分别使用各自的分母。 [Wiki 入口](../../../README.md)

<a id="paper-method"></a>

### paper method

<details>
<summary>作者实验方法与正文观察</summary>

| 原操作、字段或问题 | 数值、原单位或判断 | 原卡、方法及输入 | 原件 |
| --- | --- | --- | --- |
| <a id="v-16e1e057fed4"></a>III-A Blackwell Architecture | S3.SS1.p1 B200 双 die 作为一个设备的作者架构说明。 | B200；H200 对照只依原段 · 192 GB · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S3.SS1.p1) |
| <a id="v-a43ba6447483"></a>VI-A 5th-Generation Tensor Cores | S6.SS1.p4 表 V，B200 的依赖链 SI-LAT 在这些 tile 约 11.0–11.4 cycles。Hopper 使用 wgmma，作者未测管线深度。 | B200；H200 对照只依原段 · 11.0–11.4 cycles · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S6.SS1.p4) |
| <a id="v-e0b1259a91b4"></a>VI-A 5th-Generation Tensor Cores | S6.SS1.p6 表 VI 横跨多个精度。吞吐分子分别为浮点操作或整数操作，延迟 11.2–12.6 cycles。 | B200；H200 对照只依原段 · 3928.5 TFLOPS；11.2–12.6 cycles · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S6.SS1.p6) |
| <a id="v-7bc3a8961fe8"></a>VI-A 5th-Generation Tensor Cores | S6.SS1.p7 表 VI，作者报告 FP16 输入换累加器时吞吐 964.8→482.4 TFLOPS，归因属于作者解释。 | B200；H200 对照只依原段 · 482.4 TFLOPS；50% · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S6.SS1.p7) |
| <a id="v-ccd83ea886cf"></a>VI-A 5th-Generation Tensor Cores | S6.SS1.p8 表 VI 的 INT8 是 3928.5 TOPS，FP8/FP4 分别为 1912.8/3850.1 TFLOPS。 | B200；H200 对照只依原段 · 3928.5 TOPS；1912.8 TFLOPS；3850.1 TFLOPS · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S6.SS1.p8) |
| <a id="v-31e9c0adc69e"></a>VI-B Extended Precision Support: FP4 and FP6 | S6.SS2.p1 表 VI 的 FP4/FP6 累加列为 FP16，§VI.B 写 PTX .f32；两组作者读数只带双引与未解类型。 | B200；H200 对照只依原段 · 12.6 cycles；2567.2 TFLOPS · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S6.SS2.p1) |
| <a id="v-aae5ebe397ff"></a>VI-B Extended Precision Support: FP4 and FP6 | S6.SS2.p2 FP4 的完整算法路径包含转换；作者没有单独计时解量化。MXFP4/32 与 NVFP4/16 分列。 | B200；H200 对照只依原段 · 12.6 cycles；96.2% · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S6.SS2.p2) |
| <a id="v-92c6848317f9"></a>VI-B Extended Precision Support: FP4 and FP6 | S6.SS2.p3 表 VII 的整配置比例与表 VI 的指令工况分列；FP6 的 5134.4 与 FP4 的 7700.2 TFLOPS 各自回表。 | B200；H200 对照只依原段 · 5134.4 TFLOPS；96.0%；7700.2 TFLOPS；96.2% · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S6.SS2.p3) |
| <a id="v-5c5086476309"></a>VI-B Extended Precision Support: FP4 and FP6 | S6.SS2.p4 表 VII 的利用率由作者给定理论峰值归一；访存/发射归因需要相应计数。 | B200；H200 对照只依原段 · 3850.6 TFLOPS；96.3%；7700.2 TFLOPS；96.2%；96–99% · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S6.SS2.p4) |
| <a id="v-63af5591371b"></a>VII-A Experimental Methodology | S7.SS1.p1 整算子 10 次热身后 100 次，另有分位数和 NVML 10 ms 采样窗。 | B200；H200 对照只依原段 · 10ms · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S7.SS1.p1) |
| <a id="v-6c61d2e82fc7"></a>VII-B 1 Precision Mode Impact | S7.SS2.SSS1.p2 精度/缓存利用涉及 Mistral 实际负载，不能充作 load 指令计量。 | B200；H200 对照只依原段 · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S7.SS2.SSS1.p2) |
| <a id="v-ad33970f78e5"></a>VII-B 1 Precision Mode Impact | S7.SS2.SSS1.p5 模型 perplexity 比较不属微测。 | B200；H200 对照只依原段 · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S7.SS2.SSS1.p5) |
| <a id="v-f10bd9f0564f"></a>VII-B 2 Batch Size Sensitivity | S7.SS2.SSS2.p2 Mixtral 时延的批量和 P99/median 是整模型口径。 | B200；H200 对照只依原段 · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S7.SS2.SSS2.p2) |
| <a id="v-b624966c464c"></a>VII-C 1 FP64 Performance | S7.SS3.SSS1.p1 作者区分 DGEMM FP64 路径与 tcgen05；整核吞吐按原矩阵。 | B200；H200 对照只依原段 · 36.3 TFLOPS；80.7%；40 TFLOPS；18.9 TFLOPS；55.6%；34 TFLOPS；45% · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S7.SS3.SSS1.p1) |

</details>

<a id="paper-s6-t4"></a>

### paper s6 t4

若论文只给映射或图、没有配套 cubin 与原表，应将实证限定在哪一步？

<a id="reading-paper-limit"></a>

原论文按其版本与设备保存只有示意图、明确 n/a、作者描述的 PTX/SASS 映射及量纲，不从图像反推原始点。图中同一现象若正文给出具体数值，引用相应正文条件。 每格以版本、表/图、行/列与字段为键。另一台设备或另一版本同名指令不能给论文补 cubin 及 n/a。

**Aaron Jarmusch 等论文的固定行**

[原文](https://arxiv.org/html/2512.02189v3#S6.T4)

| 版本与原卡 | 字段与结果 | 原操作数及条件 | 署名来源，CC BY 4.0 |
| --- | --- | --- | --- |
| <a id="aaron-jarmus-1c1bed98759c"></a>S6.T4 · 2512.02189v3 · B200 / H200 (per row) | Precision = FP16, BF16；PTX ( tcgen05.mma ) = kind::f16；SASS = HMMA；wgmma = HGMMA | Precision=FP16, BF16 | tr=2 |
| <a id="aaron-jarmus-b56674324d34"></a>S6.T4 · 2512.02189v3 · B200 / H200 (per row) | Precision = FP32, TF32；PTX ( tcgen05.mma ) = kind::tf32；SASS = HMMA；wgmma = HGMMA | Precision=FP32, TF32 | tr=3 |
| <a id="aaron-jarmus-ad42cbc3381d"></a>S6.T4 · 2512.02189v3 · B200 / H200 (per row) | Precision = FP8；PTX ( tcgen05.mma ) = kind::mxf8 / f8f6f4；SASS = QMMA；wgmma = QGMMA | Precision=FP8 | tr=4 |
| <a id="aaron-jarmus-87157e7d19c8"></a>S6.T4 · 2512.02189v3 · B200 / H200 (per row) | Precision = FP6；PTX ( tcgen05.mma ) = kind::mxf6；SASS = QMMA；wgmma = N/A | Precision=FP6 | tr=5 |
| <a id="aaron-jarmus-49793ec8a19c"></a>S6.T4 · 2512.02189v3 · B200 / H200 (per row) | Precision = FP4；PTX ( tcgen05.mma ) = kind::mxf4 / mxf4nvf4；SASS = OMMA；wgmma = N/A | Precision=FP4 | tr=6 |
| <a id="aaron-jarmus-a5b288a63ff8"></a>S6.T4 · 2512.02189v3 · B200 / H200 (per row) | Precision = INT4, INT8；PTX ( tcgen05.mma ) = kind::i8；SASS = IMMA；wgmma = IGMMA | Precision=INT4, INT8 | tr=7 |
| <a id="aaron-jarmus-9a803d970ba6"></a>S6.T4 · 2512.02189v3 · B200 / H200 (per row) | Precision = FP64；PTX ( tcgen05.mma ) = not supported；SASS = — ∗；wgmma = DMMA | Precision=FP64 | tr=8 |

<a id="paper-s6-t5"></a>

### paper s6 t5

**Aaron Jarmusch 等论文的固定行**

[原文](https://arxiv.org/html/2512.02189v3#S6.T5)

| 版本与原卡 | 字段与结果 | 原操作数及条件 | 署名来源，CC BY 4.0 |
| --- | --- | --- | --- |
| <a id="aaron-jarmus-0ac4b2f34504"></a>S6.T5 · 2512.02189v3 · Blackwell / B200 | Instruction = tcgen05.mma；Tile Shape = m64n64k16；Scope = Warp；SI-LAT (cycles) = 11.0 cycles | Instruction=tcgen05.mma；Tile Shape=m64n64k16；Scope=Warp；FP16，TMEM 作累加（Blackwell）；作者 dependency-chain SI-LAT，非管线深度。原方法 S6.SS1.p4，固定 FP4/FP6 方法 S4.SS1.SSS4.p1。 | tr=5 |
| <a id="aaron-jarmus-d2d8e9e56662"></a>S6.T5 · 2512.02189v3 · Blackwell / B200 | Instruction = tcgen05.mma；Tile Shape = m128n128k16；Scope = Warp；SI-LAT (cycles) = 11.3 cycles | Instruction=tcgen05.mma；Tile Shape=m128n128k16；Scope=Warp；FP16，TMEM 作累加（Blackwell）；作者 dependency-chain SI-LAT，非管线深度。原方法 S6.SS1.p4，固定 FP4/FP6 方法 S4.SS1.SSS4.p1。 | tr=6 |
| <a id="aaron-jarmus-e3ba3240b745"></a>S6.T5 · 2512.02189v3 · Blackwell / B200 | Instruction = tcgen05.mma；Tile Shape = m256n256k16；Scope = Warp；SI-LAT (cycles) = 11.4 cycles | Instruction=tcgen05.mma；Tile Shape=m256n256k16；Scope=Warp；FP16，TMEM 作累加（Blackwell）；作者 dependency-chain SI-LAT，非管线深度。原方法 S6.SS1.p4，固定 FP4/FP6 方法 S4.SS1.SSS4.p1。 | tr=7 |

<a id="paper-s6-t6"></a>

### paper s6 t6

**Aaron Jarmusch 等论文的固定行**

[原文](https://arxiv.org/html/2512.02189v3#S6.T6)

| 版本与原卡 | 字段与结果 | 原操作数及条件 | 署名来源，CC BY 4.0 |
| --- | --- | --- | --- |
| <a id="aaron-jarmus-19ff521ee2d9"></a>S6.T6 · 2512.02189v3 · B200 | Input (A/B) = FP16；Accum (C/D) = FP16；Shape = m64n8k16；Latency = 11.2 cycles；Throughput = 964.8 TFLOPS | Input (A/B)=FP16；Accum (C/D)=FP16；Shape=m64n8k16；表 VI 给 m64n8k16；latency cycles、浮点吞吐 TFLOPS/整数 TOPS。FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 | tr=2 |
| <a id="aaron-jarmus-a33ea7e67dbd"></a>S6.T6 · 2512.02189v3 · B200 | Input (A/B) = FP16；Accum (C/D) = FP32；Shape = m64n8k16；Latency = 11.5 cycles；Throughput = 482.4 TFLOPS | Input (A/B)=FP16；Accum (C/D)=FP32；Shape=m64n8k16；表 VI 给 m64n8k16；latency cycles、浮点吞吐 TFLOPS/整数 TOPS。FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 | tr=3 |
| <a id="aaron-jarmus-346fdf96a488"></a>S6.T6 · 2512.02189v3 · B200 | Input (A/B) = BF16；Accum (C/D) = FP32；Shape = m64n8k16；Latency = 11.4 cycles；Throughput = 481.6 TFLOPS | Input (A/B)=BF16；Accum (C/D)=FP32；Shape=m64n8k16；表 VI 给 m64n8k16；latency cycles、浮点吞吐 TFLOPS/整数 TOPS。FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 | tr=4 |
| <a id="aaron-jarmus-0e410e43d8de"></a>S6.T6 · 2512.02189v3 · B200 | Input (A/B) = FP8；Accum (C/D) = FP16；Shape = m64n8k16；Latency = 11.8 cycles；Throughput = 1925.3 TFLOPS | Input (A/B)=FP8；Accum (C/D)=FP16；Shape=m64n8k16；表 VI 给 m64n8k16；latency cycles、浮点吞吐 TFLOPS/整数 TOPS。FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 | tr=5 |
| <a id="aaron-jarmus-1c88e9451ce2"></a>S6.T6 · 2512.02189v3 · B200 | Input (A/B) = FP8；Accum (C/D) = FP32；Shape = m64n8k16；Latency = 12.1 cycles；Throughput = 1912.8 TFLOPS | Input (A/B)=FP8；Accum (C/D)=FP32；Shape=m64n8k16；表 VI 给 m64n8k16；latency cycles、浮点吞吐 TFLOPS/整数 TOPS。FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 | tr=6 |
| <a id="aaron-jarmus-ca747b381665"></a>S6.T6 · 2512.02189v3 · B200 | Input (A/B) = FP6；Accum (C/D) = FP16；Shape = m64n8k16；Latency = 12.3 cycles；Throughput = 2567.2 TFLOPS | Input (A/B)=FP6；Accum (C/D)=FP16；Shape=m64n8k16；表 VI 给 m64n8k16；latency cycles、浮点吞吐 TFLOPS/整数 TOPS。FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 | tr=7 |
| <a id="aaron-jarmus-956c17d9247a"></a>S6.T6 · 2512.02189v3 · B200 | Input (A/B) = FP4；Accum (C/D) = FP16；Shape = m64n8k16；Latency = 12.6 cycles；Throughput = 3850.1 TFLOPS | Input (A/B)=FP4；Accum (C/D)=FP16；Shape=m64n8k16；表 VI 给 m64n8k16；latency cycles、浮点吞吐 TFLOPS/整数 TOPS。FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 | tr=8 |
| <a id="aaron-jarmus-e87bb54f9911"></a>S6.T6 · 2512.02189v3 · B200 | Input (A/B) = INT8；Accum (C/D) = INT32；Shape = m64n8k16；Latency = 11.9 cycles；Throughput = 3928.5 TOPS | Input (A/B)=INT8；Accum (C/D)=INT32；Shape=m64n8k16；表 VI 给 m64n8k16；latency cycles、浮点吞吐 TFLOPS/整数 TOPS。FP4/FP6 的表列 Accum FP16 与 §VI.B 正文 .f32 冲突。 | tr=9 |

<a id="paper-s6-t7"></a>

### B200 与 H200 同负载的逐精度吞吐

Aaron Jarmusch 等的表 VII 并列同负载的 B200 和 H200，% Peak 用 B200 的理论峰值作分母。FP6、FP4 的 H200 栏均为 N/A，速度栏的 New 表示 B200 新增精度，这两行没有可计算的加速比。[表 VII，CC BY 4.0](https://arxiv.org/html/2512.02189v3#S6.T7)

表 VII 标题统写 TFLOPS。浮点行沿用该单位；B200 的 INT8 数值 3928.5 在表 VI 的 INT8→INT32 行相同，正文明确写作 **3928.5 TOPS**。H200 的 3088.4 是表 VII 同一 INT8 行的对照值，作者未在该格另标整数单位。按同一整数吞吐口径，3928.5 / 3088.4 ≈ 1.27。[表 VI 的 INT8/INT32 原行](https://arxiv.org/html/2512.02189v3#S6.T6.2.9) · [§VI.A 的整数单位](https://arxiv.org/html/2512.02189v3#S6.SS1.p8)

表 VI 的 m64n8k16 单独给 latency 与该 shape 的 throughput；表 VII 的 FP4、FP6 数字来自精度模式汇总。[精度模式与峰值百分比](https://arxiv.org/html/2512.02189v3#S6.SS2.p3)

| 精度 | B200 吞吐 | B200 / 理论峰值 | H200 吞吐 | 作者的 B200/H200 速度栏 | 原行 |
| --- | --- | --- | --- | --- | --- |
| <a id="aaron-jarmus-7cd1cbd14298"></a>FP64 | 44.8 TFLOPS | 99.6% | 34.0 TFLOPS | 1.32× | [第 2 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.2) |
| <a id="aaron-jarmus-6e63eceed5c3"></a>FP32 | 482.0 TFLOPS | 96.4% | 378.4 TFLOPS | 1.27× | [第 3 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.3) |
| <a id="aaron-jarmus-a646ec9039ad"></a>TF32 | 964.5 TFLOPS | 96.5% | 756.9 TFLOPS | 1.27× | [第 4 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.4) |
| <a id="aaron-jarmus-5c48098e79db"></a>BF16 | 1926.4 TFLOPS | 96.3% | 1513.5 TFLOPS | 1.27× | [第 5 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.5) |
| <a id="aaron-jarmus-ad21e8079601"></a>FP16 | 1929.6 TFLOPS | 96.5% | 1515.2 TFLOPS | 1.27× | [第 6 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.6) |
| <a id="aaron-jarmus-fdeaa8cbfea5"></a>FP8 | 3850.6 TFLOPS | 96.3% | 3026.9 TFLOPS | 1.27× | [第 7 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.7) |
| <a id="aaron-jarmus-949f75e15af4"></a>FP6 | 5134.4 TFLOPS | 96.0% | N/A | New | [第 8 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.8) |
| <a id="aaron-jarmus-c8e27bcf1878"></a>FP4 | 7700.2 TFLOPS | 96.2% | N/A | New | [第 9 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.9) |
| <a id="aaron-jarmus-2164ee9558d0"></a>INT8 | 3928.5 TOPS | 98.2% | 3088.4（INT8 同行对照，单位见上） | 1.27× | [第 10 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.10) |

<a id="paper-s7-t10"></a>

### paper s7 t10

**Aaron Jarmusch 等论文的固定行**

| 版本与原卡 | 字段与结果 | 原操作数及条件 | 署名来源，CC BY 4.0 |
| --- | --- | --- | --- |
| <a id="aaron-jarmus-c4b60eb3aa4f"></a>S7.T10 · 2512.02189v3 · B200 / H200 (per row) | STREAM Triad (4–16 GB) = 4.14 | B200；H200 列为 —；BW (TB/s) | [S7.T10，行 7 列 3](https://arxiv.org/html/2512.02189v3#S7.T10.2.7.3) |

同卡整算子可查 [FlashInfer 实测窗口](flashinfer-operator-windows.md)。
