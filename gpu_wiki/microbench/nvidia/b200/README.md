# B200 微基准

| 条目或数据 | 读者问题 | 关键词或适用条件 |
| --- | --- | --- |
| [E21001 B200 指令与精度](E21001-instruction-latency-and-dtype-throughput.md) | 哪些吞吐可与 H200 直接换算比值，哪些只有新增支持？ | INT8 的 TOPS，FP4/FP6 的 New |
| [E21002 B200 解压与缓存](E21002-decompression-chunks-and-memory-working-sets.md) | chunk 的串行、饱和时长和各层工作集如何计量？ | 100 MB、64 KB chunk，约 85% 峰值 |
| [E21003 FP8 GEMM 与 MoE](E21003-flashinfer-fp8-gemm-and-moe-windows.md) | 哪些形状、路由和量化条件相同才可比较后端？ | FlashInfer 0.6.2，seed 42、5 次热身/30 次计时 |
| [E21004 归一化、量化与 KV](E21004-flashinfer-normalization-quantization-and-kv-writes.md) | 怎样按融合后的输出、scale 及 KV 页布局核计字节？ | FlashInfer 0.6.2，RMSNorm、RoPE |
| [E21005 词表采样](E21005-flashinfer-sampling-primitives-and-vocabulary.md) | 相同词表下怎样按 logits、概率、top-k 和 top-p 配对？ | FlashInfer 0.6.2，相同 batch、同一操作计时 |
| [E21006 B200 时钟与 MFU](E21006-attention-clock-corrected-mfu-and-matrix-work.md) | 如何用实际时钟修正 MFU，并保留 TCA 计数的分母？ | 2048³ 与 4096³，active/elapsed |
| [E21007 B200 双 CTA 驻留](E21007-cluster-residency-and-tensor-memory-budget.md) | tile 成对运行时怎样算每 SM 的资源、矩阵工作与尾波？ | TMEM、寄存器、shared，CLC |
