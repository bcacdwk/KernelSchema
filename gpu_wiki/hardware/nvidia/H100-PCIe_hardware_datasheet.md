# H100-PCIe 硬件与适用口径

Aaron Jarmusch 等的 GH100 PCIe 实例表列每 SM 128 个 FP32、64 个 FP64 执行单元。读带宽或功耗对照时选同文 GH100 一列。下表引自 arXiv 2507.10789v2，CC BY 4.0。[FP32](#v-a1c0db81178d) · [FP64](#v-2032f52bd1b7) [Wiki 入口](../../README.md)

<a id="compute"></a>

### 执行单元与算术精度

**论文作者卡档或支持表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-a1c0db81178d"></a>FP32 per SM | 128 | GH100 | [S3.T1，行 4 列 2](https://arxiv.org/html/2507.10789v2#S3.T1.2.4.2) |
| <a id="v-2032f52bd1b7"></a>FP64 per SM | 64 | GH100 | [S3.T1，行 6 列 2](https://arxiv.org/html/2507.10789v2#S3.T1.2.6.2) |

<a id="execution-limits"></a>

### 执行资源与启动上限

**论文作者卡档或支持表**

GH100

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-418d21fe54ff"></a>GPU Name | H100 PCIe | [S3.T1，行 3 列 2](https://arxiv.org/html/2507.10789v2#S3.T1.2.3.2) |
| <a id="v-aa453de7fbc4"></a>INT32 per SM | 64 | [S3.T1，行 5 列 2](https://arxiv.org/html/2507.10789v2#S3.T1.2.5.2) |
| <a id="v-3b76f59c1550"></a>tensor cores | 4th gen | [S3.T1，行 7 列 2](https://arxiv.org/html/2507.10789v2#S3.T1.2.7.2) |
| <a id="v-53f44820ff97"></a>Transformer Engine | 1st gen | [S3.T1，行 8 列 2](https://arxiv.org/html/2507.10789v2#S3.T1.2.8.2) |
| <a id="v-d4912a0e8bd9"></a>Supported Datatypes | FP8, INT8, FP16, BF16, TF32, FP64 | [S5.T4，行 2 列 3](https://arxiv.org/html/2507.10789v2#S5.T4.2.2.3) |

<a id="identity"></a>

### 芯片与实例身份

**论文作者卡档或支持表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-a3d5726d50a4"></a>Architecture | Hopper | GH100 | [S3.T1，行 2 列 2](https://arxiv.org/html/2507.10789v2#S3.T1.2.2.2) |

<a id="memory"></a>

### 显存与带宽

**论文作者卡档或支持表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-663c7cb90b54"></a>Global Memory (GB) | 80 (HBM2e) GB | GH100 | [S3.T2，行 7 列 2](https://arxiv.org/html/2507.10789v2#S3.T2.2.7.2) |

<a id="on-chip-memory"></a>

### 片上存储

**Aaron Jarmusch 等论文的固定行**

[原文](https://arxiv.org/html/2507.10789v2#S3.T2)

**论文作者卡档或支持表**

适用范围：GH100；Jarmusch 等；GH100 · [原文](https://arxiv.org/html/2507.10789v2#S3.T2)

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-e9911d3284f2"></a>L0 i-cache | separate partition | tr 2 td 2 |
| <a id="v-2cdb6e9121ed"></a>Register File Size (KB/SM) | 256 KB/SM | tr 3 td 2 |
| <a id="v-b2dfdc6e92fc"></a>L1 cache Size (KB/SM) | 256 (unified) KB/SM | [S3.T2，行 4 列 2](https://arxiv.org/html/2507.10789v2#S3.T2.2.4.2) |
| <a id="v-9b711de2d84f"></a>Shared Memory Size (KB/SM) | 228 (unified) KB/SM | [S3.T2，行 5 列 2](https://arxiv.org/html/2507.10789v2#S3.T2.2.5.2) |
| <a id="v-d2be960231d8"></a>L2 Cache (Size MB/SM) | 50 (2 partitions) MB/SM（GH100；作者表头作 MB/SM，数字的归一分母未另证） | [S3.T2，行 6 列 2](https://arxiv.org/html/2507.10789v2#S3.T2.2.6.2) |

<a id="tensor-core"></a>

### 矩阵计算与乘加

**论文作者卡档或支持表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-eb5c57a356a6"></a>MMA Instructions | mma, wmma, wgmma | GH100 | [S5.T4，行 3 列 3](https://arxiv.org/html/2507.10789v2#S5.T4.2.3.3) |
