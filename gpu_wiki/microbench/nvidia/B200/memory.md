# B200 · 访存工况

按数据源、目的层、工作集和并行度找工况。比较带宽时对齐逻辑载荷口径，比较指针链时对齐实际依赖访问数。 [Wiki 入口](../../../README.md)

<a id="paper-s4-t1"></a>

### 100 MB 数据集的解压吞吐和时延

Aaron Jarmusch 等用 64 KB chunk 解压 100 MB 数据集。输入和输出带宽分别按压缩数据读入量、解压数据产生量计，时延覆盖端到端解压。cascaded 与 ans 只报告输出带宽和时延。[表 I，CC BY 4.0](https://arxiv.org/html/2512.02189v3#S4.T1)

| 格式 | 压缩比 | 输入 GB/s | 输出 GB/s | 时延 ms | 作者用例 | 原行 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="aaron-jarmus-c1c0907262ab"></a>lz4 | 1.00× | 173.23 | 172.55 | 0.608 | — | [第 2 行](https://arxiv.org/html/2512.02189v3#S4.T1.2.2) |
| <a id="aaron-jarmus-6673cec598e8"></a>snappy | 1.91× | 61.38 | 117.24 | 0.894 | Real-time | [第 3 行](https://arxiv.org/html/2512.02189v3#S4.T1.2.3) |
| <a id="aaron-jarmus-be2459301eb1"></a>zstd | 2.00× | 77.50 | 154.94 | 0.677 | General | [第 4 行](https://arxiv.org/html/2512.02189v3#S4.T1.2.4) |
| <a id="aaron-jarmus-cc48090e4c08"></a>gzip | 2.00× | 42.00 | 83.83 | 1.251 | Legacy | [第 5 行](https://arxiv.org/html/2512.02189v3#S4.T1.2.5) |
| <a id="aaron-jarmus-382e8448c060"></a>cascaded | N/A | N/A | 213.42 | 0.491 | — | [第 6 行](https://arxiv.org/html/2512.02189v3#S4.T1.2.6) |
| <a id="aaron-jarmus-42d7ca81e08b"></a>bitcomp | 3.00× | 154.02 | 462.37 | 0.227 | Scientific | [第 7 行](https://arxiv.org/html/2512.02189v3#S4.T1.2.7) |
| <a id="aaron-jarmus-ee727d8e17a2"></a>ans | N/A | N/A | 539.21 | 0.194 | — | [第 8 行](https://arxiv.org/html/2512.02189v3#S4.T1.2.8) |

<a id="paper-s5-t2"></a>

### LZ4 的数据模式如何改变输入和输出带宽？

Aaron Jarmusch 等使用 100 MB 数据集和 LZ4，分别计压缩输入与解压输出的字节。[表 II，CC BY 4.0](https://arxiv.org/html/2512.02189v3#S5.T2)

| 数据模式 | 压缩比 | 输入 GB/s | 输出 GB/s | 时延 ms | 原行 |
| --- | --- | --- | --- | --- | --- |
| <a id="aaron-jarmus-ccfac15d2894"></a>Random | 1.00× | 173.23 | 172.55 | 0.608 | [第 3 行](https://arxiv.org/html/2512.02189v3#S5.T2.2.3) |
| <a id="aaron-jarmus-4d2fd68c3fc5"></a>Mixed | 1.98× | 80.11 | 158.94 | 0.660 | [第 4 行](https://arxiv.org/html/2512.02189v3#S5.T2.2.4) |
| <a id="aaron-jarmus-b9938de171a2"></a>Repetitive | 15.02× | 14.63 | 219.80 | 0.477 | [第 5 行](https://arxiv.org/html/2512.02189v3#S5.T2.2.5) |
| <a id="aaron-jarmus-050a374a87ff"></a>Zeros | 245.45× | 0.85 | 209.83 | 0.500 | [第 6 行](https://arxiv.org/html/2512.02189v3#S5.T2.2.6) |

<a id="paper-s5-t3"></a>

### 解压 chunk 大小时应保持多少在途操作？

Aaron Jarmusch 等在 B200 上通过 nvCOMP 启用硬件解压，载荷为 100 MB。作者将维持约 85% 以上峰值带宽的最小并发数记为流水深度，并另列饱和批大小、相对串行的最大倍数。[表 III，CC BY 4.0](https://arxiv.org/html/2512.02189v3#S5.T3)

| chunk | 峰值 GB/s | 流水深度（并发操作） | 饱和批大小 | 相对串行的最大倍数 | 原行 |
| --- | --- | --- | --- | --- | --- |
| <a id="aaron-jarmus-7ba71fa1c330"></a>32 KB | 55.84 | 1 | 1024 | 89.11× | [第 3 行](https://arxiv.org/html/2512.02189v3#S5.T3.2.1.3) |
| <a id="aaron-jarmus-51527e96e0b9"></a>64 KB | 71.70 | 2 | 512 | 60.61× | [第 4 行](https://arxiv.org/html/2512.02189v3#S5.T3.2.1.4) |
| <a id="aaron-jarmus-4d7bfd58aa5a"></a>128 KB | 87.67 | 8 | 256 | 35.77× | [第 5 行](https://arxiv.org/html/2512.02189v3#S5.T3.2.1.5) |
| <a id="aaron-jarmus-fa60a9be3ada"></a>256 KB | 112.10 | 8 | 256 | 47.19× | [第 6 行](https://arxiv.org/html/2512.02189v3#S5.T3.2.1.6) |

<a id="paper-s7-t13"></a>

### paper s7 t13

**Aaron Jarmusch 等论文的固定行**

| 版本与原卡 | 字段与结果 | 原操作数及条件 | 署名来源，CC BY 4.0 |
| --- | --- | --- | --- |
| <a id="aaron-jarmus-26d8cb9e02da"></a>S7.T13 · 2512.02189v3 · B200 | Array Size = 4 GB；B200 (TB/s) = 4.141 TB/s；B200 % peak = 51.8 % | Array Size=4 GB | [原文](https://arxiv.org/html/2512.02189v3#S7.T13)  tr=2 |
| <a id="aaron-jarmus-ecd5312a86e3"></a>S7.T13 · 2512.02189v3 · B200 | Array Size = 16 GB；B200 (TB/s) = 4.140 TB/s；B200 % peak = 51.8 % | Array Size=16 GB | [原文](https://arxiv.org/html/2512.02189v3#S7.T13)  tr=3 |

<a id="paper-working-sets"></a>

### paper working sets

<details>
<summary>作者实验方法与正文观察</summary>

| 原操作、字段或问题 | 数值、原单位或判断 | 原卡、方法及输入 | 原件 |
| --- | --- | --- | --- |
| <a id="v-9675611cc29f"></a>IV-A 2 Decompression Engine Characterization | S4.SS1.SSS2.p1 七格式、100 MB 数据集、预先压缩，设备端解压含数据传输；100 次热身后取 1000 次均值，输入与输出字节分别作分子。 | B200；H200 对照只依原段 · 100MB · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S4.SS1.SSS2.p1) |
| <a id="v-7279b60e79f2"></a>IV-A 2 Decompression Engine Characterization | S4.SS1.SSS2.p2 chunk 32–256 KB、1–1024 并行请求。作者以约 85% 单操作峰值界定流水深度，约 5% 边际收益界定饱和。 | B200；H200 对照只依原段 · 32KB；64KB；128KB；256KB；85%；5% · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S4.SS1.SSS2.p2) |
| <a id="v-65baa1a2cac9"></a>V-A Tensor Memory (TMEM) | S5.SS1.p1 作者说明 B200 TMEM 512 columns × 128 lanes × 32 bit/SM。 | B200；H200 对照只依原段 · 256KB · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS1.p1) |
| <a id="v-2ec9799e0be6"></a>V-A Tensor Memory (TMEM) | S5.SS1.p3 B200 宽度/stride 测例的 64×64 FP8 tile 为 4 KB。文中带宽结论按作者 TMEM 方法使用。 | B200；H200 对照只依原段 · 4KB；256KB；16 TB/s · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS1.p3) |
| <a id="v-ef8584b11a7f"></a>V-B Decompression Engine (DE) | S5.SS2.p2 表 I 中 Bitcomp 输出 462.4 GB/s，0.227 ms。 | B200；H200 对照只依原段 · 462 GB/s；462.4 GB/s；0.227ms · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p2) |
| <a id="v-ca52ead60d60"></a>V-B Decompression Engine (DE) | S5.SS2.p3 0.227–1.251 ms 的正文范围包含超过 1 ms 的值；以表 I 按格式核对。 | B200；H200 对照只依原段 · 1.251ms · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p3) |
| <a id="v-a725042d8aa1"></a>V-B Decompression Engine (DE) | S5.SS2.p4 表 I 中 zstd 输入/输出为 77.5/154.9 GB/s。Snappy 0.894 ms。GZIP 输入/输出为 42.0/83.8 GB/s。 | B200；H200 对照只依原段 · 77.5 GB/s；154.9 GB/s；0.894ms；42.0 GB/s；83.8 GB/s · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p4) |
| <a id="v-f4a609e3b248"></a>V-B Decompression Engine (DE) | S5.SS2.p5 表 II，LZ4 数据分布改变压缩比；压缩输入吞吐和解压输出吞吐分开。 | B200；H200 对照只依原段 · 170–220 GB/s；173.23 GB/s；0.85 GB/s · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p5) |
| <a id="v-c77f36075516"></a>V-B Decompression Engine (DE) | S5.SS2.p6 表 II，不同熵的 LZ4 输入下，输出范围与输入变化分开；按原 pattern 查。 | B200；H200 对照只依原段 · 160–220 GB/s；219.80 GB/s · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p6) |
| <a id="v-8915d80754ee"></a>V-B Decompression Engine (DE) | S5.SS2.p7 表 II 的 100 MB LZ4 工作集，各模式端到端时间依表中 latency 列。 | B200；H200 对照只依原段 · 0.477–0.660ms；100MB · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p7) |
| <a id="v-808f140f40a7"></a>V-B Decompression Engine (DE) | S5.SS2.p8 表 III 将 chunk 大小、并发深度一起扫描。 | B200；H200 对照只依原段 · 32–64 KB；128–256 KB · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p8) |
| <a id="v-ace1c51e7f76"></a>V-B Decompression Engine (DE) | S5.SS2.p9 表 III，32 KB 与 256 KB 的峰值分别 55.84/112.10 GB/s。小 chunk 的最佳深度 1–2，大 chunk 约 8。 | B200；H200 对照只依原段 · 55.84 GB/s；32 KB；112.10 GB/s；256 KB；32–64 KB；128–256 KB · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p9) |
| <a id="v-85929d243945"></a>V-B Decompression Engine (DE) | S5.SS2.p10 表 III，32 KB 请求至 batch=1024 仍上升，较大 chunk 在 batch 约 256 达饱和口径。 | B200；H200 对照只依原段 · 32 KB；128–256 KB · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p10) |
| <a id="v-65e8b4733533"></a>V-B Decompression Engine (DE) | S5.SS2.p11 单请求从 32 KB 的 0.63 GB/s 升至 256 KB 的 3.13 GB/s；另有并发测试。 | B200；H200 对照只依原段 · 0.63 GB/s；32 KB；3.13 GB/s；256 KB · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p11) |
| <a id="v-6f328219b577"></a>V-B Decompression Engine (DE) | S5.SS2.p13 在本文数据上作者给 32–64 KB 小块 1–2 流水深度，更大块约 8；随数据和实现适用。 | B200；H200 对照只依原段 · 32–64 KB；128–256 KB · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S5.SS2.p13) |
| <a id="v-3416a1f03bbe"></a>VII-A Experimental Methodology | S7.SS1.p2 该文给 CUDA 12.6，STREAM/DGEMM 是 driver 560.x、nvcc 12.6；模型中的 L2 hit-rate 由 throughput counters 解释，非逐请求命中计数。 | B200；H200 对照只依原段 · 68–84% · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S7.SS1.p2) |
| <a id="v-e0bef70a4f01"></a>VII-C 2 Sustained Memory Bandwidth | S7.SS3.SSS2.p1 STREAM Triad 三数组；本机实测 4 GB 与 16 GB，64/128 GB 档未运行。 | B200；H200 对照只依原段 · 64 GB；128 GB；192 GB；384 GB；4–16 GB · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S7.SS3.SSS2.p1) |
| <a id="v-320a3565aaea"></a>VII-C 2 Sustained Memory Bandwidth | S7.SS3.SSS2.p2 B200 两个已测数组档约 4.14 TB/s，约 52% 的 8 TB/s。 | B200；H200 对照只依原段 · 原文讨论/方法 | [原文](https://arxiv.org/html/2512.02189v3#S7.SS3.SSS2.p2) |

</details>
