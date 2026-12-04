# NVIDIA 微基准与算子测量

| 入口 | 收录编号 | 读者问题 | 关键词或条件 |
| --- | --- | --- | --- |
| [B300](b300/README.md) | E20001–20055、E20101–20111 | 指令等待、访存吞吐、调度或模型参数应该查哪个实验？ | SM103、同一计时窗口 |
| [B200](b200/README.md) | E21001–21007 | 怎样比对 FlashInfer 后端、时钟校正 MFU 或双 CTA 驻留？ | SM100、0.6.2、TMEM |
| [H100（板型未注明）](h100/README.md) | E21101–21103 | 怎样从 warp 地址算 sector，从混合归约估 shared 与 SHFL 的开销？ | half-line、bank、spill |
| [H100 PCIe](h100-pcie/README.md) | E21104 | 怎样配对精度功耗、ALU 混发和缓存工作集的周期？ | GH100 PCIe、80 GB HBM2e |
| [H200](h200/README.md) | E21201–21202 | 哪些张量精度可用，长序列 FFPA 快在前向还是反向？ | Hopper、D=512、SDPA |
| [L20](l20/README.md) | E21301–21302 | 如何配对 attention 的分块或逐形状 GEMM 的精度与 swizzle？ | split-Q、SGEMM 的 378 格 |
| [RTX 3080 Laptop](rtx-3080-laptop/README.md) | E21401 | 同一移动卡上加深 attention 流水何时受益？ | H=8/48，GEMM 另有 cuBLAS 对照 |
| [RTX 4090](rtx-4090/README.md) | E21402 | 哪些 attention 或 HGEMM 结果给齐形状和算法分子？ | FP16、cuBLAS |
| [RTX 5080](rtx-5080/README.md) | E21403 | 怎样把低精度矩阵负载功耗和缓存延迟分开？ | GB203、NVML 与指针链 |
| [RTX 5090](rtx-5090/README.md) | E21404 | 改变归约宽度会增加几轮 shared 交换？ | BF16 Hadamard、8K–32K |
