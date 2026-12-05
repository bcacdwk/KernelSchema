# E21006 B200 attention 的 MFU、时钟与矩阵工作量

假设峰值随频率线性变，校正后的 MFU=名义 MFU×参考频率/实际频率。2048³ 得 46.63%×1965/1939≈47.26%，4096³ 得 58.50%×1965/1586≈72.48%。TCA 的 active/elapsed 计数独立保留。

**同一 shape 的两种后端、padding 与 TCA 怎样归一？**

<a id="flashmla"></a>

## FlashMLA 在 B200 的稀疏与稠密报告分别用了什么？

未充分优化的 FP8 cache 稀疏 decode 作者报告可达 350 TFLOP/s，稀疏 MLA prefill 前向在 B200 / CUDA 12.9 报 1,450 TFLOP/s。 另有 NVIDIA 所报的稠密 MHA prefill 前向/反向 1,460/1,000 TFLOP/s，源码入口和结果都属于不同任务。 该汇总没有列这些最大值对应的逐点形状，不能直接当同形状的速度比。

<a id="clock-corrected-mfu"></a>

## B200 研究记录的 clock-corrected MFU 应按哪个方向归一？

原文定义 nominal MFU=F/(t×peak_nom)。 假设相同指令构成且峰值随频率线性变，改用实际时钟对应的峰值应乘 f_ref/f_actual。 2048³ 的 46.63%×1965/1939≈47.26%，4096³ 的 58.50%×1965/1586≈72.48%，旧公式反写 f_actual/f_ref，给出不同值。 TCA 仍以自己的 active/elapsed 计数定义，不由这一折算直接得到。 对 2048³、4096³，参考表的 TCA 分别 50.0%、74.25%，功率分别 964、984 W。 TCA 与按实际时钟换算的 MFU 相减分别约 2.74、1.77 个百分点。

<a id="matrix-work"></a>

## 为什么不能把 B200 这两次 FA2/cuDNN 的“四倍”当每条 HMMA 的普适实际吞吐？

作者同表给两组 34,359,738,368 FLOPs，分别除指令数 8,388,608 和 65,536，得 4,096 和 524,288 FLOP/instruction，除以各自 TC active cycles 67,108,864 和 16,777,216，得 512 和 2048 FLOP/active-cycle。 工作量和两种分母均保留。 这个 4 倍属于所报两次观察，同章以原始 MFU 7.63% 除 TCA 51% 约为 0.150，不能直接复出标为 0.254 的另一列。

原笔记用 Tensor Core 忙周期占观测周期定义 TCA，用模型有效 FLOP/(时间×选定峰值) 定义 MFU。 FMA 按 2 FLOP，矩阵乘有效工作 2MNK，涉及 attention 训练还应报告是否额外重算 score。 在作者的 B200 模型中每 SM 四个 SMSP，各列 16,384 个 32-bit 寄存器（64 KiB/SMSP），SM 层列 TMA 和 256 KB L1/shared。 原章混用 Tensor Core 个数、warp 投递和微架构归因，应分别核对应 MMA 的实际发射粒度、tile 和指令，不能从 active/elapsed 单列推出额定忙槽数。

<a id="nvml-and-kernel-clock"></a>

## NVML 与内核时钟的时间窗怎样影响 MFU？

低负载 1024³ 原表列 409 W、1965 MHz、MFU 9.66%、TCA 9.6%，重负载作者见到 1643 MHz、1 kW 并引空冷 1.2 kW 参照。 在峰值随时钟线性且指令路径不变的模型下，名义分母换成实际频率要乘 f_ref/f_actual。 原式写成相反方向，按两格的 1939、1586 MHz 复算结果与印出的 47.26%、72.48% 一致。 原文自述 200 Hz 的 NVML 采样与另一个 clock64/时间窗不同，表中保留各原值。

| Config | MFU | TCA | Avg Clock | Power | Corrected MFU | Gap |
| --- | --- | --- | --- | --- | --- | --- |
| 1024³ | 9.66% | 9.6% | 1965 MHz | 409W | 9.66% | -0.06% |
| 2048³ | 46.63% | 50.0% | 1939 MHz | 964W | 47.26% | 2.74% |
| 4096³ | 58.50% | 74.25% | 1586 MHz | 984W | 72.48% | 1.77% |

| Config | NVML Clock | clock64 Actual | Overclock % | TCA | Corrected MFU | Gap |
| --- | --- | --- | --- | --- | --- | --- |
| 4096³ | 1515 MHz | 1376 MHz | 10.1% | 90.26% | 89.68% | 0.58% |
| 16384×4K×16K | 1471 MHz | 1340 MHz | 9.8% | 94.70% | 93.07% | 1.63% |

<a id="padding"></a>

## padding 对计量的影响能否从同一形状复算？

作者的 4096³、tile 256×128 中，tensor_active 与 FLOPs/FPC 理论数同为 134,217,728，16384×4K×16K 的 320×128 tile 中，两列为 2,181,038,080 和 2,147,483,648，比例约 1.01563。 较大 tile 的复用收益与尾部浪费可并存，同一有效 FLOP 分子不包含被填充的元素。 该表把第二格另报为 corrected MFU 94.52%、gap 0.18 点，与前一时钟表 93.07%、1.63 点应各留其窗。

| Config | Kernel | Tile | tensor_active | Theoretical (FLOPs/FPC) | Ratio | Corrected MFU | Gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4096³ | nvjet_tst_256x128 | 256×128 | 134,217,728 | 134,217,728 | 1.000000 | 89.68% | 0.58% |
| 16384×4K×16K | nvjet_tst_320x128 | 320×128 | 2,181,038,080 | 2,147,483,648 | 1.01563 | 94.52% | 0.18% |

<a id="instruction-counts"></a>

## 不同比例列能否直接证明 HMMA 只用四分之一资源？

不要。 下面三组分别是模型层统计、分离的两次 batch matmul 和单 attention 的作者表。 原 7.63%/51%≈0.150，并非印出的 0.254。 第一张表的某些印数接近 MFU/TCA，虽表头写 MFU/(TCA×0.588)，不能由所有行一致复算。 除非给出各次相同的时钟口径、有效工作和实际执行路径，不可从这些数量推广为所有 D、S、B、H 的常数。

Clock：1965。

| Config | Attn % | MFU | TCA | MFU/(TCA×0.588) |
| --- | --- | --- | --- | --- |
| d=1024, seq=512 | 7.7% | 19.91% | 24.45% | 0.814 |
| d=256, seq=1024 | 40% | 7.13% | 14.36% | 0.496 |
| d=256, seq=2048 | 57% | 8.20% | 20.68% | 0.396 |
| d=128, seq=2048 | 73% | 6.49% | 18.19% | 0.357 |

| Component | MFU | TCA | Ratio (clock-corrected) |
| --- | --- | --- | --- |
| bmm Q@K^T (N=512) | 9.28% | 15.7% | 1.005 |
| bmm P@V (N=64) | 11.67% | 39% | 0.509 |
| Flash Attention 2 | 7.65% | 51% | 0.255 |

| Config | D | B×H | MFU | TCA | Ratio |
| --- | --- | --- | --- | --- | --- |
| S512_D64_H16 | 64 | 512 | 7.63% | 51% | 0.254 |
| S512_D128_H8 | 128 | 256 | 8.81% | 59% | 0.254 |
| S512_D32_H32 | 32 | 1024 | 5.81% | 39% | 0.253 |
| S1024_D64_H16 | 64 | 1024 | 6.68% | 45% | 0.252 |
| S2048_D64_H16 | 64 | 256 | 8.57% | 57% | 0.256 |
| S4096_D64_H4 | 64 | 16 | 7.92% | 53% | 0.254 |
| flash_attn_v2 (Dao) | 64 | 512 | 8.49% | 57% | 0.253 |
| pytorch_sdpa_flash | 64 | 512 | 7.63% | 51% | 0.254 |

<a id="residency"></a>

## 相同 FLOP 数为何对应不同指令条数和驻留形态？

旧 FA2 launch 的 block 128 threads、255 regs/thread 得裸乘 32,640 regs/block，按 65,536 regs/SM 至多二块，66,560 B/CTA 按 233,472 B/SM 给三块，因此此简化模型由寄存器先限。 原文另用 256 块、160 SM×2 槽，与本章其他位置的 148 SM 矛盾，不能据此标定具体板卡。 两组各给相同 34,359,738,368 FLOP，除以对应指令数得 4096 和 524288 FLOP/instruction，除相应 active cycles 得 512 和 2048 FLOP/active-cycle。 同窗比较另列 65.25% 的 Tensor Inst Rate 与 TCA 相等，单凭两个派生指标无法识别物理内部闲置 lane。

| SMSP Metric | min (1-block SM) | max (2-block SM) | Ratio |
| --- | --- | --- | --- |
| TCA | 37.75% | 75.50% | 2.0x |
| Warps Active | 0.66 | 2.04 | 3.1x |
| Tensor Instructions | 8,192 | 16,384 | 2.0x |
| HMMA FLOPs | 134,217,728 | 268,435,456 | 2.0x |

| Counter | FA2 | cuDNN |
| --- | --- | --- |
| ops_path_tensor_op_hmma (per-warp) | 34,359,738,368 | 0 |
| ops_path_tensor_op_utchmma (per-warp-group) | 0 | 34,359,738,368 |

| Metric | FA2 (HMMA) | cuDNN (UTCHMMA) | Ratio |
| --- | --- | --- | --- |
| Tensor Instructions | 8,388,608 | 65,536 | 128x |
| FLOPs/Instruction | 4,096 | 524,288 | 1/128 |
| TC Active Cycles | 67,108,864 | 16,777,216 | 4x |
| FLOPs/Active-Cycle | 512 | 2,048 | 1/4 |

| Metric | FA2 | cuDNN |
| --- | --- | --- |
| Block Size | 128 (4 warps) | 512 (16 warps) |
| Registers/Thread | 255 | 128 |
| SharedMem/Block | 66,560 B | 233,472 B |
| SMSP Warps Active (avg) | 1.64 | 3.99 |

<a id="inferred-clock"></a>

## 由指令数反推时钟需要哪些额外假设？

在 F=2,250 TFLOP/s、148×4 个等价单元、2,048 FLOP/active-cycle 且全活跃的假设下，反算时钟约 1,856 MHz，与 1,965 MHz 的差值还需实机和指令调度条件解释。 技术说明将 HMMA 与 UTCHMMA 归因为不同“lane”利用率，是作者解释，不能从两次实测推导普适代际效率。 0.200、0.180、0.100、0.425 ms/step 的四条路径各有自己的 MFU/TCA/ratio，保留适用范围。

| Backend | ms/step | Corrected MFU | TCA | Corrected Ratio |
| --- | --- | --- | --- | --- |
| FA2 (PyTorch SDPA) | 0.200 | 7.63% | 51% | 0.254 |
| FA2 (Dao flash_attn) | 0.180 | 8.49% | 57% | 0.253 |
| cuDNN Attention | 0.100 | 15.25% | 26% | 0.997 |
| Efficient (xFormers) | 0.425 | 3.59% | 48% | 0.127 |

<a id="matched-shapes"></a>

## 同一后端的形状、耗时和 MFU 应怎样配对？

以原文相同的 S、D 配对时间与 MFU，可把形状变化和换后端分开。 以 cuDNN 为例，四形状 S512/D64、S1024/D128、S2048/D128、S4096/D128 的耗时依次 0.064/0.037/0.035/0.064 ms，MFU 23.98/40.98/43.80/47.64%，FA4 为 0.091/0.091/0.090/0.091 ms 和 16.84/16.82/16.90/33.53%。 该组不列 Hopper-specific FA3 的 B200 执行。 作者还报告 fused 路径峰值显存为 224–225 MB 或 12–64 MB，未融合 math 为 160–1272 MB，需原 shape 对齐。 整组按作者的计算与内核身份读，其他前端的名次和“代际普适”概括不作设备常数。 由三个源头分别核实频率与功耗、实际指令、padding 的无效工作。

| Backend | S=512 D=64 | S=1024 D=128 | S=2048 D=128 | S=4096 D=128 |
| --- | --- | --- | --- | --- |
| cuDNN | 23.98% | 40.98% | 43.80% | 47.64% |
| FA4 (CuTe-DSL) | 16.84% | 16.82% | 16.90% | 33.53% |
| FA2 (Dao) | 14.03% | 15.06% | 15.46% | 16.01% |
| SDPA Flash | 12.73% | 13.80% | 14.06% | 14.48% |
| Flex (Triton) | 12.50% | 12.73% | 13.55% | 14.52% |
| Efficient | 5.97% | 7.04% | 6.16% | 6.21% |
| Math (unfused) | 0.78% | 1.20% | 1.24% | 1.25% |
| cuDNN | 0.064 | 0.037 | 0.035 | 0.064 |
| FA4 (CuTe-DSL) | 0.091 | 0.091 | 0.090 | 0.091 |
| FA2 (Dao) | 0.109 | 0.101 | 0.099 | 0.191 |
| SDPA Flash | 0.120 | 0.111 | 0.109 | 0.211 |
| Flex (Triton) | 0.122 | 0.120 | 0.113 | 0.210 |
| Efficient | 0.256 | 0.217 | 0.248 | 0.492 |
| Math (unfused) | 1.955 | 1.276 | 1.232 | 2.450 |

## 相关实验与规格

[B200 的硬件规格与适用条件](../../../hardware/nvidia/E10002-b200-hardware-specifications.md)

<a id="paged-decode-backends"></a>

## B200 的 1-token 与 4-token paged decode 各计了哪些字节？

FlashInfer 的公开基准输出以 B200 为图表设备，BF16、页大小 16、64 个 Q 头、8 个 KV 头、D=128，B 取 1/8/64，KV 长度 1024/4096/16384。输出标记 MTP=0/3，对应每个请求 1/4 个 Q token。先 plan、预分配输出，再以 CUDA Graph、冷 L2 选项、10 次 dry run、50 次 repeat 测 run 的均值，启用 PDL。TRT-LLM 路径把 64 MiB workspace 清零，CuTe DSL 路径将输出置零；这些分配在 run 窗前。FA2 在 Q token 多于 1 时被程序跳过。

B=1、KV=1024、MTP=0 时，FA2、TRT-LLM、CuTe DSL 分别为 12.243、6.301、4.862 µs。脚本分子为 Q 加输出两份 Q 大小，再加 K/V 缓冲，共 2×1×64×128×2 + 1×1024×2×8×128×2 = 4,227,072 B。除以 4.862 µs 得约 0.87 TB/s，原表显示 0.9。保持 B=1，把 KV 长度增至 4096，三个中后两者为 8.128、11.002 µs，排序翻转。同表的 18 种形状、45 个有效后端组合均给出原时长、按一位小数显示的带宽以及逻辑分子。原输出未附逐次物理 DRAM 读写或运行时钟。[B200 paged decode 逐形状和后端](E21006-paged-decode-backends.tsv)
