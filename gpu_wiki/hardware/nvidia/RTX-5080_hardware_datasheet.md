# RTX-5080 硬件与适用口径

Aaron Jarmusch 等将 RTX GeForce 5080 标为 GB203。论文将 FP32 与 INT32 记作统一单元，另列每 SM 两个 FP64 执行单元。下表引自 arXiv 2507.10789v2，CC BY 4.0。[FP32/INT32](#v-0b16d3c38c28) · [FP64](#v-68c8f8b26dc2) [Wiki 入口](../../README.md)

<a id="compute"></a>

### 执行单元与算术精度

**论文作者卡档或支持表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-0b16d3c38c28"></a>FP32 per SM | Unified INT32/FP32 Unit | GB203 | [S3.T1，行 4 列 3](https://arxiv.org/html/2507.10789v2#S3.T1.2.4.3) |
| <a id="v-68c8f8b26dc2"></a>FP64 per SM | 2 | GB203 | [S3.T1，行 6 列 3](https://arxiv.org/html/2507.10789v2#S3.T1.2.6.3) |

<a id="execution-limits"></a>

### 执行资源与启动上限

**论文作者卡档或支持表**

GB203

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-2c2f6ece5faa"></a>GPU Name | RTX GeForce 5080 | [S3.T1，行 3 列 3](https://arxiv.org/html/2507.10789v2#S3.T1.2.3.3) |
| <a id="v-2b21ce0717e8"></a>INT32 per SM | Unified INT32/FP32 Unit | [S3.T1，行 5 列 3](https://arxiv.org/html/2507.10789v2#S3.T1.2.5.3) |
| <a id="v-22217ad5cb7b"></a>tensor cores | 5th gen (supports FP4 and FP6) | [S3.T1，行 7 列 3](https://arxiv.org/html/2507.10789v2#S3.T1.2.7.3) |
| <a id="v-9d56082adcf6"></a>Transformer Engine | 2nd gen | [S3.T1，行 8 列 3](https://arxiv.org/html/2507.10789v2#S3.T1.2.8.3) |
| <a id="v-14a3b66a7774"></a>Supported Datatypes | FP4, FP6, FP8, INT8, FP16, BF16, TF32, FP64 | [S5.T4，行 2 列 2](https://arxiv.org/html/2507.10789v2#S5.T4.2.2.2) |

<a id="identity"></a>

### 芯片与实例身份

**论文作者卡档或支持表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-b5551163ae83"></a>Architecture | Blackwell | GB203 | [S3.T1，行 2 列 3](https://arxiv.org/html/2507.10789v2#S3.T1.2.2.3) |

<a id="memory"></a>

### 显存与带宽

**论文作者卡档或支持表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-fcae4e5e6873"></a>Global Memory (GB) | 16 (GDDR7) GB | GB203 | [S3.T2，行 7 列 3](https://arxiv.org/html/2507.10789v2#S3.T2.2.7.3) |

<a id="on-chip-memory"></a>

### 片上存储

论文写 MB/SM 的 L2 数字能否再乘 SM 数？

<a id="reading-paper"></a>

论文分别列 GH100 的 50（两个分区）、GB203 的 65（一个分区）；原印单位为 MB/SM，作者按设备讨论。两条指针链在 >55 MB、>71 MB 各给约 658.7、876.7 cycles。[两卡原工况](../../microbench/nvidia/RTX-5080/memory.md#v-273dcef0a05d)

Jarmusch 等表 II 的 GH100、GB203 是两个独立列，L0 i-cache 和寄存器各有两格。L2 原表单位写 MB/SM，正文按设备讨论容量。保留原标签。表 IV 列 GB203 有 tcgen05，图注又称 sm_120a 尚不支持。另一篇 B200 论文表 VI 将 FP4、FP6 的 C/D 列作 FP16，正文 §VI.B 却称采用 .f32 输出和 FP32 accumulation。 重建列名属于提取更正。两篇各自的表内/正文冲突保留署名，B200 数值仅按该论文原操作身份，正式数值精度需同构建 descriptor、SASS 与输出。

**Aaron Jarmusch 等论文的固定行**

[原文](https://arxiv.org/html/2507.10789v2#S3.T2)

**论文作者卡档或支持表**

适用范围：GB203；Jarmusch 等；GB203 · [原文](https://arxiv.org/html/2507.10789v2#S3.T2)

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-f2d877329d45"></a>L0 i-cache | unified | tr 2 td 3 |
| <a id="v-df6f1fd480b3"></a>Register File Size (KB/SM) | 256 KB/SM | tr 3 td 3 |
| <a id="v-7cc081d14068"></a>L1 cache Size (KB/SM) | 128 (unified) KB/SM | [S3.T2，行 4 列 3](https://arxiv.org/html/2507.10789v2#S3.T2.2.4.3) |
| <a id="v-88be887ffaf8"></a>Shared Memory Size (KB/SM) | (unified) KB/SM（GB203；该格仅写 unified，容量未列） | [S3.T2，行 5 列 3](https://arxiv.org/html/2507.10789v2#S3.T2.2.5.3) |
| <a id="v-c8f356cebdaa"></a>L2 Cache (Size MB/SM) | 65 (1 partition) MB/SM（GB203；作者表头作 MB/SM，数字的归一分母未另证） | [S3.T2，行 6 列 3](https://arxiv.org/html/2507.10789v2#S3.T2.2.6.3) |

<a id="tensor-core"></a>

### 矩阵计算与乘加

**论文作者卡档或支持表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-ef5b93208fc4"></a>MMA Instructions | mma, wmma, tcgen05 | GB203 | [S5.T4，行 3 列 2](https://arxiv.org/html/2507.10789v2#S5.T4.2.3.2) |
