# GPU 硬件规格

| 入口 | 收录编号 | 读者问题 | 关键词或条件 |
| --- | --- | --- | --- |
| [NVIDIA](nvidia/README.md) | E10001–10017、E10022–10030 | 怎样选 B300 的 shared 额度、Hopper 板型或 RTX 工作站峰值？ | Blackwell、Hopper、Ampere、RTX。[HGX B300 单 GPU 与八卡 INT8](nvidia/E10001-b300-hardware-specifications.md#hgx-int8) |
| [AMD Instinct](amd/README.md) | E10018–10020 | 比较 MFMA 或 LDS 时，该用哪一卡的 CU、bank 与带宽？ | MI300X、MI308X、MI355X |
| [平头哥 PPU](t-head/README.md) | E10021 | PPU001 怎样映射 shared bank，软件预设有哪些边界？ | PPU001 的 32 个 4 B bank；[PPU0015 / M890 的分组地址、AIU 与预取](t-head/E10021-ppu001-hardware-specifications.md#ppu0015-aiu) |

Tesla K40、M40、P100、V100，A100 的 SXM4 / PCIe 40 GB，以及 RTX 2080 Ti、A6000、A4500 均有独立板档。按实验图例可直接查[A2](../microbench/nvidia/cross-card/E21701-cutlass-release-gemm-and-convolution-comparisons.md#a2) · [A40](../microbench/nvidia/cross-card/E21701-cutlass-release-gemm-and-convolution-comparisons.md#a40) · [L40](../microbench/nvidia/cross-card/E21701-cutlass-release-gemm-and-convolution-comparisons.md#l40) · [Titan V（TitanV）](../microbench/nvidia/cross-card/E21701-cutlass-release-gemm-and-convolution-comparisons.md#titan-v) · [H800 PCIe](../microbench/nvidia/cross-card/E21702-attention-directions-and-precision-by-device.md#h800-pcie) · [H20Z（8K 图题）](../microbench/nvidia/cross-card/E21702-attention-directions-and-precision-by-device.md#h20z) · [Tesla T4](../microbench/nvidia/cross-card/E21702-attention-directions-and-precision-by-device.md#t4) · [GeForce RTX 5060 8 GB](../profile/nsight-compute/nvidia-sm103/2025.4.0.0/E40003-range-replay-and-kernel-filters.md#rtx5060-rms-pingpong)，或查[所有具名设备](nvidia/README.md#by-measured-device)。

H800 的[具名 SXM 测窗](nvidia/E10009-h800-sxm5-hardware-specifications.md#h800-sxm-chunk-scan)与 SXM5 的 FlashMLA 规格和运行条件分别查阅。
