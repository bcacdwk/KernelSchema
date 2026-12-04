# E10005 H100-PCIe 的硬件规格与适用条件

Jarmusch 等所测 GH100 PCIe 配 80 GB HBM2e，资源表每 SM 给出 128 个 FP32、64 个 FP64 单元。选同一板型的 SASS、工作集和时钟再代入性能模型。

**这块 GH100 的 HBM 与每 SM 的 FP32、FP64 资源是多少？**

<a id="identity"></a>

## 型号、设备与板型

**论文设备表或支持矩阵**

| 属性或实验项 | 值与单位 | 适用范围 |
| --- | --- | --- |
| Architecture | Hopper | GH100 |

<a id="execution-limits"></a>

## 每 CTA 与每 SM 的资源预算

GH100

**论文设备表或支持矩阵**

| 属性或实验项 | 值与单位 |
| --- | --- |
| GPU Name | H100 PCIe |
| INT32 per SM | 64 |
| tensor cores | 4th gen |
| Transformer Engine | 1st gen |
| Supported Datatypes | FP8, INT8, FP16, BF16, TF32, FP64 |

<a id="compute"></a>

## 计算吞吐与精度

**论文设备表或支持矩阵**

| 属性或实验项 | 值与单位 | 适用范围 |
| --- | --- | --- |
| FP32 per SM | 128 | GH100 |
| FP64 per SM | 64 | GH100 |

<a id="tensor-core"></a>

## Tensor Core 精度与峰值

**论文设备表或支持矩阵**

| 属性或实验项 | 值与单位 | 适用范围 |
| --- | --- | --- |
| MMA Instructions | mma, wmma, wgmma | GH100 |

<a id="memory"></a>

## 显存、带宽与缓存

**论文设备表或支持矩阵**

| 属性或实验项 | 值与单位 | 适用范围 |
| --- | --- | --- |
| Global Memory (GB) | 80 (HBM2e) GB | GH100 |

<a id="on-chip-memory"></a>

## 片上存储

适用范围：GH100，Jarmusch 等，GH100

**论文设备表或支持矩阵**

| 属性或实验项 | 值与单位 |
| --- | --- |
| L0 i-cache | separate partition |
| Register File Size (KB/SM) | 256 KB/SM |
| L1 cache Size (KB/SM) | 256 (unified) KB/SM |
| Shared Memory Size (KB/SM) | 228 (unified) KB/SM |
| L2 Cache (Size MB/SM) | 50 (2 partitions) MB/SM（GH100，作者表头作 MB/SM，数字的归一分母未另证） |

<a id="specifications"></a>

## 规格与适用边界

Aaron Jarmusch 等的 GH100 PCIe 实例表列每 SM 128 个 FP32、64 个 FP64 执行单元。 读带宽或功耗对照时选同文 GH100 一列。 下表引自 arXiv 2507.10789v2，CC BY 4.0。

## 相关实验与规格

[H100 PCIe 的 MMA、ALU、功耗与工作集](../../microbench/nvidia/h100-pcie/E21104-mma-alu-power-and-cache-working-sets.md)

实验与规格表据 Aaron Jarmusch 等的论文改编，按设备、精度与计时窗重新编排。[论文与原表](https://arxiv.org/html/2507.10789v2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
