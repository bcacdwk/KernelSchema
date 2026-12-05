# E21002 B200 的硬件解压与分层工作集

B200 的 nvCOMP 实验以 100 MB 数据集、64 KB chunk 分别按压缩输入与解压输出计 GB/s。[chunk 的 85% 判据](#decompression-inflight-chunks)在方法节与表 III 图注用了不同分母，[SpMV 的 3.16×](#compressed-spmv)是另一组整算子估算。

**解压输入/输出字节、chunk 在途量与缓存遍历各测什么？**

<a id="measurement-conditions"></a>

## 设备、计时与输入

按数据源、目的层、工作集和并行度找工况。 比较带宽时对齐逻辑载荷口径，比较指针链时对齐实际依赖访问数。

<a id="cache-latency"></a>

## 技术笔记的远近 L2 延迟有哪几项缺测条件？

历史按 V100、A100、H100、所称 Blackwell 依次列 6、40、50、126 MB，并以两个约 63 MB 分区解释最后一项。 该笔记给近/远访问约 300/800 cycles，H200 远端约 700，A100 近/远约 200/550。 原节缺工作集、指针链、发起 SM、频率及逐点报告，且标题与内文的设备身份冲突。 这些只作历史估算。 若要复现分区差异，需先固定设备与首发 SM，控制工作集、访问模式和命中层级，成对记录依赖 load 的原始周期。

<a id="working-set-bandwidth-summary"></a>

## 跨工作集的有效带宽

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2512.02189v3 · B200 / H200 (per row) | STREAM Triad (4–16 GB) = 4.14 | B200，H200 列为 —，BW (TB/s) |

同卡的 [SpMV 稀疏矩阵、平均耗时与压缩基线](E21002-decompression-chunks-and-memory-working-sets.md#compressed-spmv) 使用整算子窗口。

<a id="decompression-formats"></a>

## 100 MB 输入的解压吞吐与延迟

Aaron Jarmusch 等用 64 KB chunk 解压 100 MB 数据集。 输入和输出带宽分别按压缩数据读入量、解压数据产生量计，时延覆盖端到端解压。 cascaded 与 ans 只报告输出带宽和时延。

| 格式 | 压缩比 | 输入 GB/s | 输出 GB/s | 时延 ms | 作者用例 |
| --- | --- | --- | --- | --- | --- |
| lz4 | 1.00× | 173.23 | 172.55 | 0.608 | — |
| snappy | 1.91× | 61.38 | 117.24 | 0.894 | Real-time |
| zstd | 2.00× | 77.50 | 154.94 | 0.677 | General |
| gzip | 2.00× | 42.00 | 83.83 | 1.251 | Legacy |
| cascaded | N/A | N/A | 213.42 | 0.491 | — |
| bitcomp | 3.00× | 154.02 | 462.37 | 0.227 | Scientific |
| ans | N/A | N/A | 539.21 | 0.194 | — |

<a id="lz4-data-patterns"></a>

## LZ4 的数据模式如何改变输入和输出带宽？

Aaron Jarmusch 等使用 100 MB 数据集和 LZ4，分别计压缩输入与解压输出的字节。

| 数据模式 | 压缩比 | 输入 GB/s | 输出 GB/s | 时延 ms |
| --- | --- | --- | --- | --- |
| Random | 1.00× | 173.23 | 172.55 | 0.608 |
| Mixed | 1.98× | 80.11 | 158.94 | 0.660 |
| Repetitive | 15.02× | 14.63 | 219.80 | 0.477 |
| Zeros | 245.45× | 0.85 | 209.83 | 0.500 |

<a id="decompression-inflight-chunks"></a>

## 解压 chunk 大小时应保持多少在途操作？

B200 的表 III 对 100 MB 载荷启用 nvCOMP 硬件解压，扫描 1…1024 个并发操作。CPU 预压缩，设备端计解压及搬运，100 次热身后取 1000 次均值。方法节的 85% 效率按「每操作吞吐 ÷ 峰值单操作吞吐」定义，表 III 图注却写「维持约 85% 以上峰值吞吐的最小并发」。两种表述均出自作者，表中也没有注明峰值 GB/s 所取的压缩输入或解压输出端。

饱和批大小另按继续增加并发时约 5% 的边际吞吐增益取点。例如 128 KB 的深度为 8、饱和批大小为 256，都是这组请求尺寸和判据下的实验值，不能据此确定整卡队列的物理槽数。

| chunk | 峰值 GB/s | 流水深度（并发操作） | 饱和批大小 | 相对串行的最大倍数 |
| --- | --- | --- | --- | --- |
| 32 KB | 55.84 | 1 | 1024 | 89.11× |
| 64 KB | 71.70 | 2 | 512 | 60.61× |
| 128 KB | 87.67 | 8 | 256 | 35.77× |
| 256 KB | 112.10 | 8 | 256 | 47.19× |

<a id="compressed-spmv"></a>

## 压缩表示的 SpMV：3.16× 的基线是什么？

Jarmusch 等 v3 的表 XIV 报下面三组 SpMV 整算子数据。§VII-A 的整算子协议为 10 次热身后取 100 次均值。

| 稀疏矩阵 | 稀疏率 | GFLOP/s | 平均 ms |
| --- | ---: | ---: | ---: |
| webbase-1M | 99.99% | 5.08 | 39.32 |
| circuit5M | 99.95% | 4.94 | 201.44 |
| ldoor | 99.98% | 5.03 | 71.93 |

三行都印 **3.16×**。表题写「Hardware Decompression」，正文将该倍数称为**软件压缩表示相对未压缩基线的估算**，并称稀疏行指针数组的 RLE 压缩比约 8.2×。论文没有给出与每行配对的未压缩时间，也没有分离硬件 DE 在这些 SpMV 调用中的贡献。独立 DE 微测的 GB/s、并发请求数和串行基线见[表 III 的 chunk 窗口](#decompression-inflight-chunks)。[SpMV 表 XIV 与同节正文](https://arxiv.org/html/2512.02189v3#S7.T14)

<a id="stream-triad-working-sets"></a>

## STREAM triad 的工作集与字节口径

**Jarmusch 等的论文数据**

| 版本与设备 | 字段与结果 | 原操作数及条件 |
| --- | --- | --- |
| 2512.02189v3 · B200 | Array Size = 4 GB，B200 (TB/s) = 4.141 TB/s，B200 % peak = 51.8 % | Array Size=4 GB |
| 2512.02189v3 · B200 | Array Size = 16 GB，B200 (TB/s) = 4.140 TB/s，B200 % peak = 51.8 % | Array Size=16 GB |

<a id="working-set-protocol"></a>

## 缓存与 DRAM 的工作集和计时方式

**论文方法与观察**

| 对象或问题 | 数值或结论 | 设备、方法与输入 |
| --- | --- | --- |
| IV-A 2 Decompression Engine Characterization | 七格式、100 MB 数据集、预先压缩，设备端解压含数据传输，100 次热身后取 1000 次均值，输入与输出字节分别作分子。 | B200，H200 对照只依原段 · 100MB · 原文讨论/方法 |
| IV-A 2 Decompression Engine Characterization | chunk 32–256 KB、1–1024 并行请求。 作者以约 85% 单操作峰值界定流水深度，约 5% 边际收益界定饱和。 | B200，H200 对照只依原段 · 32KB，64KB，128KB，256KB，85%，5% · 原文讨论/方法 |
| V-A Tensor Memory (TMEM) | 作者说明 B200 TMEM 512 columns × 128 lanes × 32 bit/SM。 | B200，H200 对照只依原段 · 256KB · 原文讨论/方法 |
| V-A Tensor Memory (TMEM) | B200 宽度/stride 测例的 64×64 FP8 tile 为 4 KB。 文中带宽结论按作者 TMEM 方法使用。 | B200，H200 对照只依原段 · 4KB，256KB，16 TB/s · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 表 I 中 Bitcomp 输出 462.4 GB/s，0.227 ms。 | B200，H200 对照只依原段 · 462 GB/s，462.4 GB/s，0.227ms · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 0.227–1.251 ms 的正文范围包含超过 1 ms 的值，以表 I 按格式核对。 | B200，H200 对照只依原段 · 1.251ms · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 表 I 中 zstd 输入/输出为 77.5/154.9 GB/s。 Snappy 0.894 ms。 GZIP 输入/输出为 42.0/83.8 GB/s。 | B200，H200 对照只依原段 · 77.5 GB/s，154.9 GB/s，0.894ms，42.0 GB/s，83.8 GB/s · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 表 II，LZ4 数据分布改变压缩比，压缩输入吞吐和解压输出吞吐分开。 | B200，H200 对照只依原段 · 170–220 GB/s，173.23 GB/s，0.85 GB/s · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 表 II，不同熵的 LZ4 输入下，输出范围与输入变化分开，按 pattern。 | B200，H200 对照只依原段 · 160–220 GB/s，219.80 GB/s · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 表 II 的 100 MB LZ4 工作集，各模式端到端时间依表中 latency 列。 | B200，H200 对照只依原段 · 0.477–0.660ms，100MB · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 表 III 将 chunk 大小、并发深度一起扫描。 | B200，H200 对照只依原段 · 32–64 KB，128–256 KB · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 表 III，32 KB 与 256 KB 的峰值分别 55.84/112.10 GB/s。 小 chunk 的最佳深度 1–2，大 chunk 约 8。 | B200，H200 对照只依原段 · 55.84 GB/s，32 KB，112.10 GB/s，256 KB，32–64 KB，128–256 KB · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 表 III，32 KB 请求至 batch=1024 仍上升，较大 chunk 在 batch 约 256 达饱和口径。 | B200，H200 对照只依原段 · 32 KB，128–256 KB · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 单请求从 32 KB 的 0.63 GB/s 升至 256 KB 的 3.13 GB/s，另有并发测试。 | B200，H200 对照只依原段 · 0.63 GB/s，32 KB，3.13 GB/s，256 KB · 原文讨论/方法 |
| V-B Decompression Engine (DE) | 在本文数据上作者给 32–64 KB 小块 1–2 流水深度，更大块约 8，随数据和实现适用。 | B200，H200 对照只依原段 · 32–64 KB，128–256 KB · 原文讨论/方法 |
| VII-A Experimental Methodology | 该文给 CUDA 12.6，STREAM/DGEMM 是 driver 560.x、nvcc 12.6，模型中的 L2 hit-rate 由 throughput counters 解释，非逐请求命中计数。 | B200，H200 对照只依原段 · 68–84% · 原文讨论/方法 |
| VII-C 2 Sustained Memory Bandwidth | STREAM Triad 三数组，本机实测 4 GB 与 16 GB，64/128 GB 档未运行。 | B200，H200 对照只依原段 · 64 GB，128 GB，192 GB，384 GB，4–16 GB · 原文讨论/方法 |
| VII-C 2 Sustained Memory Bandwidth | B200 两个已测数组档约 4.14 TB/s，约 52% 的 8 TB/s。 | B200，H200 对照只依原段 · 原文讨论/方法 |

## 相关实验与规格

[B200 的硬件规格与适用条件](../../../hardware/nvidia/E10002-b200-hardware-specifications.md) · [B200 上 FlashInfer 的 FP8 GEMM 与专家路由计时](E21003-flashinfer-fp8-gemm-and-moe-windows.md)

实验与规格表据 Aaron Jarmusch 等的论文改编，按设备、精度与计时窗重新编排。[论文与原表](https://arxiv.org/html/2512.02189v3) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
