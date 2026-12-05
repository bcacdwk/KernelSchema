# B300 SXM6 AC · Nsight Compute 2026.1.1.0

[该平台的采集版本](../README.md) › [2026.1.1.0](README.md)

按套件、case 和实际输入选目标 launch。`sm__cycles_active.max` 是各 SM 活跃周期的最大值。同一 case 做三次，表中列中位与范围。

[采集口径与时钟](#method) · [七套工作负载的 500 个具体 case](#suites)

<a id="method"></a>

## 采集口径与时钟

| 条目或本地表 | 可用输入与查询条件 |
| --- | --- |
| [E40009 怎样选择 active.max 的一次启动？](E40009-active-cycles-case-identity.md) | B300 SXM6 AC，按 case、ordinal、grid/block/cluster 与 SM kHz 对照三个重复的最小、中位、最大值。 |

<a id="suites"></a>

## 七套工作负载的 500 个具体 case

| 条目或本地表 | 可用输入与查询条件 |
| --- | --- |
| [E40010 cuBLASLt 的 beta、epilogue 或 batch 改了哪次乘法？](E40010-cublas-active-cycles.md) | 50 个 case。[BLF-BATCHED-C00](E40010-cublas-active-cycles.md#blf-batched-c00) 是 BF16 512³、batch 64、NN、beta=0，见 ordinal 3。 |
| [E40011 CUTLASS 的分组 GEMM 或卷积在第几次启动计数？](E40011-cutlass-active-cycles.md) | 100 个 case。[CUF-DSL-BS-SM103-C04](E40011-cutlass-active-cycles.md#cuf-dsl-bs-sm103-c04) 的 ordinal 17 选中 2×4×1 cluster。 [Tensor active 的合成 MMA 正控及缺失的 patch 身份](../2026.1/E40019-workload-preconditions-and-profiler-windows.md#synthetic-mma) |
| [E40012 DeepGEMM 的 NN、NT、masked 与 einsum 如何选窗？](E40012-deepgemm-active-cycles.md) | 100 个 case。按转置、实际有效 M、expert 数或 [einsum](E40012-deepgemm-active-cycles.md#dgf-bf16-einsum-bhd-hdr-bhr-c03) 下标选定工作量和 launch。 |
| [E40013 FlashAttention 的登记 head dimension 与实际 Q/K/V 一致吗？](E40013-flashattention-active-cycles.md) | 100 个 case。[FAF-BWD-HD192-2C-C04](E40013-flashattention-active-cycles.md#faf-bwd-hd192-2c-c04) 实际 SQ=256、SK=1280、Dq=Dv=128。 |
| [E40014 FlashInfer 的 GQA、MLA、分组 GEMM 或 sampling 用哪个输入？](E40014-flashinfer-active-cycles.md) | 50 个 case。[FIF-MLA-FP16-C02](E40014-flashinfer-active-cycles.md#fif-mla-fp16-c02) 的 batch 为 74。GQA 补查头数、页长与分片。 |
| [E40015 FlashMLA 的 sparse decode 或反向在哪个 split、KV 长度上计数？](E40015-flashmla-active-cycles.md) | 50 个 case。[MLF-MLDEC-H128-NOSPLIT-C01](E40015-flashmla-active-cycles.md#mlf-mldec-h128-nosplit-c01) 的 KV 长 8192、topk=512，选 ordinal 10。 |
| [E40016 Triton 与 Gluon 的归约、top-k 和 attention 各用了什么形状？](E40016-triton-active-cycles.md) | 50 个 case。[reduce-R03](E40016-triton-active-cycles.md#trf-tk-reduce-r03) 输入 8×1024×640。topk-R03 输入 6465×96。 |

E40009–E40016 的参考数据由 The CycleScope authors 以 MIT 许可发布。[CycleScope-LICENSE.txt](CycleScope-LICENSE.txt)。
