# H200 · 指令与计时

按操作、输入或计时窗口选择结果。依赖链指令延迟、独立链发射率和全设备吞吐分别使用各自的分母。 [Wiki 入口](../../../README.md)

<a id="paper-s6-t5"></a>

### paper s6 t5

**Aaron Jarmusch 等论文的固定行**

[原文](https://arxiv.org/html/2512.02189v3#S6.T5)

| 版本与原卡 | 字段与结果 | 原操作数及条件 | 署名来源，CC BY 4.0 |
| --- | --- | --- | --- |
| <a id="aaron-jarmus-f0a536f2e547"></a>S6.T5 · 2512.02189v3 · Hopper / H200 (paper comparison) | Instruction = wgmma；Tile Shape = m64n64k16；Scope = Warp-group；SI-LAT (cycles) = 32.0 cycles | Instruction=wgmma；Tile Shape=m64n64k16；Scope=Warp-group；FP16，TMEM 作累加（Blackwell）；作者 dependency-chain SI-LAT，非管线深度。原方法 S6.SS1.p4，固定 FP4/FP6 方法 S4.SS1.SSS4.p1。 | tr=2 |
| <a id="aaron-jarmus-8244e0a12c76"></a>S6.T5 · 2512.02189v3 · Hopper / H200 (paper comparison) | Instruction = wgmma；Tile Shape = m64n128k16；Scope = Warp-group；SI-LAT (cycles) = 64.0 cycles | Instruction=wgmma；Tile Shape=m64n128k16；Scope=Warp-group；FP16，TMEM 作累加（Blackwell）；作者 dependency-chain SI-LAT，非管线深度。原方法 S6.SS1.p4，固定 FP4/FP6 方法 S4.SS1.SSS4.p1。 | tr=3 |
| <a id="aaron-jarmus-9d00f5884426"></a>S6.T5 · 2512.02189v3 · Hopper / H200 (paper comparison) | Instruction = wgmma；Tile Shape = m64n256k16；Scope = Warp-group；SI-LAT (cycles) = 128.0 cycles | Instruction=wgmma；Tile Shape=m64n256k16；Scope=Warp-group；FP16，TMEM 作累加（Blackwell）；作者 dependency-chain SI-LAT，非管线深度。原方法 S6.SS1.p4，固定 FP4/FP6 方法 S4.SS1.SSS4.p1。 | tr=4 |

<a id="paper-s6-t7"></a>

### H200 各精度的吞吐和缺项

Aaron Jarmusch 等的表 VII 并列同负载的 B200 和 H200，% Peak 用 B200 的理论峰值作分母。FP6、FP4 的 H200 栏均为 N/A，速度栏的 New 表示 B200 新增精度，这两行没有可计算的加速比。[表 VII，CC BY 4.0](https://arxiv.org/html/2512.02189v3#S6.T7)

表 VII 标题统写 TFLOPS。浮点行沿用该单位；B200 的 INT8 数值 3928.5 在表 VI 的 INT8→INT32 行相同，正文明确写作 **3928.5 TOPS**。H200 的 3088.4 是表 VII 同一 INT8 行的对照值，作者未在该格另标整数单位。按同一整数吞吐口径，3928.5 / 3088.4 ≈ 1.27。[表 VI 的 INT8/INT32 原行](https://arxiv.org/html/2512.02189v3#S6.T6.2.9) · [§VI.A 的整数单位](https://arxiv.org/html/2512.02189v3#S6.SS1.p8)

| 精度 | H200 吞吐 | 作者的 B200/H200 速度栏 | 原行 |
| --- | --- | --- | --- |
| <a id="aaron-jarmus-b848ff926e5a"></a>FP64 | 34.0 TFLOPS | 1.32× | [第 2 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.2) |
| <a id="aaron-jarmus-ced4e49d597b"></a>FP32 | 378.4 TFLOPS | 1.27× | [第 3 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.3) |
| <a id="aaron-jarmus-7411538a6190"></a>TF32 | 756.9 TFLOPS | 1.27× | [第 4 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.4) |
| <a id="aaron-jarmus-9fa6e1dc901f"></a>BF16 | 1513.5 TFLOPS | 1.27× | [第 5 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.5) |
| <a id="aaron-jarmus-15ffa8565175"></a>FP16 | 1515.2 TFLOPS | 1.27× | [第 6 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.6) |
| <a id="aaron-jarmus-abbc62aea290"></a>FP8 | 3026.9 TFLOPS | 1.27× | [第 7 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.7) |
| <a id="aaron-jarmus-7ef1b9fde1df"></a>FP6 | N/A | New | [第 8 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.8) |
| <a id="aaron-jarmus-c9e5b58aa5a3"></a>FP4 | N/A | New | [第 9 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.9) |
| <a id="aaron-jarmus-fff0a4ae7690"></a>INT8 | 3088.4（INT8 同行对照，单位见上） | 1.27× | [第 10 行](https://arxiv.org/html/2512.02189v3#S6.T7.2.10) |
