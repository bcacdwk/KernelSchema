# B300 张量指令与矩阵运算

| 条目或数据 | 读者问题 | 关键词或适用条件 |
| --- | --- | --- |
| [E20003 TCGEN05 MMA 的发射与完成](E20003-tcgen05-mma-issue-and-completion.md) | 各发等待、成组末尾等待和双 SM 计时各涵盖什么？ | BF16 单/双 CTA，F8F6F4 小 burst |
| [E20006 TMEM 读写与等待](E20006-tensor-memory-load-store-and-wait.md) | 同一 x128 读宽为什么会测到两种等待时间？ | 每步 wait 的 101 cyc，有旁路工作的 545.81 cyc |
| [E20028 TMEM 列的分配与归还](E20028-tensor-memory-allocation-and-release.md) | 哪些参与者能分配或归还列，冷分配要等多久？ | alloc/dealloc、relinquish，CTA group 1/2 |
| [E20029 SMEM 到 TMEM 的搬运](E20029-tensor-memory-copy-and-shift.md) | tcgen05.cp 或 shift 如何分别计算持续搬运和单次完成？ | 128×256b、128 个在途，commit 通知 |
| [E20030 Tensor Core 的同步](E20030-tensor-core-commit-wait-and-fence.md) | commit、wait 和 fence 分别由谁发出、等哪一次完成？ | mbarrier、wait::ld/st，空组基线 |
| [E20031 warp 矩阵与 fragment](E20031-warp-matrix-instructions-and-fragment-loads.md) | mma.sync、ldmatrix 的依赖、独立累加和读回各测什么？ | m16n8k16、x4，矩阵布局与转置 |
| [E20041 FP4 操作数与 scale 布局](E20041-fp4-matrix-operand-layout-and-scale.md) | 怎样放置 FP4 半字节和 scale，怎样检验每个输出？ | K-major 8×32 INTER，NVFP4 block16 |
| [E20048 整核 GEMM](E20048-whole-kernel-gemm-shape-and-clock.md) | 怎样用 M/N/K 和一次完整调用的时间复算 GEMM 吞吐？ | 2MNK，BF16 decode、M=64 |
| [E20049 SS/TS 与张量峰值](E20049-tensor-peak-by-cta-group-and-operand-source.md) | 一组单或双 CTA 的工作如何折算成每 SM 的峰值？ | 148 SM、1.902 GHz，SS/TS 供数 |
