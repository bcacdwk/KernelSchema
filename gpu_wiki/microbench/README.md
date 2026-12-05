# GPU 微基准与算子测量

| 入口 | 收录编号 | 读者问题 | 关键词或条件 |
| --- | --- | --- | --- |
| [NVIDIA](nvidia/README.md) | E20001、E21404 等 | 如何查 B300 的有效 lane 率与 SMEM/TMEM 窗口，或同形状 H200 的前向、反向时间？ | B300、B200、Hopper、L20、GeForce RTX |
| [AMD Instinct](amd/README.md) | E21501–21504 | 如何从 dispatch、ATT、LDS 访问或 MFMA tile 找到瓶颈？ | MI300X、MI308X、MI355X |
| [平头哥 PPU](t-head/README.md) | E21601 | 哪种访存访问同一 bank，AIU 请求从哪里搬到哪里？ | PPU001 的 AIU、PPU001 / PPU0015 的 shared 跨距 |

按设备进入[NVIDIA 跨卡比较](nvidia/cross-card/README.md)可查 A2、A40、L40、Titan V 的历史布局，H800 PCIe、H20Z、T4 的 attention，以及 A100/H100 各指定板型的 W4A16 分 K。B200 的[4096³ FP16 整核计时](nvidia/b200/E21008-fp16-gemm-tile-and-consumer-timings.md#full-problem)保留原始毫秒。

B300 的 [dense INT8 warp MMA](nvidia/b300/tensor/E20031-warp-matrix-instructions-and-fragment-loads.md#dense-s8-warp)给出整卡 event 与逐 SM 两种计时，附 2×MAC 的换算。

[H800 SXM 的 FP16/FP8 两组 GEMM](nvidia/cross-card/E21701-cutlass-release-gemm-and-convolution-comparisons.md#h800-sxm-gemm)保留作者的时间单位与可复算的解释。
