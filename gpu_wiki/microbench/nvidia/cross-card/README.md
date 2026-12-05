# NVIDIA 跨卡算子实验

| 按问题选实验 | 同目录原值或图读附表 |
| --- | --- |
| [E21701 CUTLASS GEMM、卷积与不同分母](E21701-cutlass-release-gemm-and-convolution-comparisons.md) | [布局百分比](E21701-layout-ratios.tsv) · [软件、卷积和功率分母](E21701-release-baselines.tsv) |
| [E21702 Attention 的方向、精度和后端](E21702-attention-directions-and-precision-by-device.md) | [旧图柱标](E21702-attention-windows.tsv) · [论文工况](E21702-report-conditions.tsv) [十张速度图的方向、缺格和演示数据边界](E21702-attention-directions-and-precision-by-device.md#figure-speedups)；[80 个工况的倍率标签](E21702-figure-speedups.tsv)。 |
| [E21703 W4A16 分 K 与数据并行](E21703-w4a16-split-k-and-data-parallel-gemm.md) | [36 对形状与 TFLOP/s](E21703-paired-tflops.tsv) [拆分因子和 A100 单次采样的 13 个观察量](E21703-w4a16-split-k-and-data-parallel-gemm.md#split-factor-and-profile)。 |

GEMM 图例和软件组合：[A2](E21701-cutlass-release-gemm-and-convolution-comparisons.md#a2) · [A40](E21701-cutlass-release-gemm-and-convolution-comparisons.md#a40) · [L40](E21701-cutlass-release-gemm-and-convolution-comparisons.md#l40) · [Titan V（TitanV）](E21701-cutlass-release-gemm-and-convolution-comparisons.md#titan-v) · [RTX 2080 Ti](E21701-cutlass-release-gemm-and-convolution-comparisons.md#rtx-2080-ti) · [A100（图例）](E21701-cutlass-release-gemm-and-convolution-comparisons.md#a100-release) · [H100（图例）](E21701-cutlass-release-gemm-and-convolution-comparisons.md#h100-release) · [H100 SXM5 700 W](E21701-cutlass-release-gemm-and-convolution-comparisons.md#h100-sxm5-700w) · [Blackwell SM100（SKU 未给）](E21701-cutlass-release-gemm-and-convolution-comparisons.md#sm100-at-power)。

Attention：[H800 PCIe](E21702-attention-directions-and-precision-by-device.md#h800-pcie) · [H20Z（8K 图题）](E21702-attention-directions-and-precision-by-device.md#h20z) · [Tesla T4](E21702-attention-directions-and-precision-by-device.md#t4) · [H20](E21702-attention-directions-and-precision-by-device.md#h20) · [H200 SXM](E21702-attention-directions-and-precision-by-device.md#h200) · [L20](E21702-attention-directions-and-precision-by-device.md#l20) · [RTX 5090](E21702-attention-directions-and-precision-by-device.md#rtx-5090)。W4A16：[A100 PCIe 40 GB](E21703-w4a16-split-k-and-data-parallel-gemm.md#a100-pcie-40gb) · [A100 SXM 80 GB](E21703-w4a16-split-k-and-data-parallel-gemm.md#a100-sxm-80gb) · [H100 PCIe](E21703-w4a16-split-k-and-data-parallel-gemm.md#h100-pcie)。

[H800 SXM 的 FP16/FP8 GEMM](E21701-cutlass-release-gemm-and-convolution-comparisons.md#h800-sxm-gemm)固定 M=N=8192，七个 K 各有独立两组的原值和单位复算。[同型号标签的 Mamba2 chunk-scan](../../../hardware/nvidia/E10009-h800-sxm5-hardware-specifications.md#h800-sxm-chunk-scan)另按序列长度计工作量。
