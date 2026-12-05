# PTX 指令与目标

[编程目录](../README.md) › [ptx](README.md)

查完整 PTX 指令时保留 ISA 版本、target、地址空间与操作数类型。包装器表以实现中的 wrapper 名和参数名检索。

[矩阵指令、目标与 TMEM](#matrix) · [异步访存、同步、数值与内联约束](#memory)

<a id="matrix"></a>

## 矩阵指令、目标与 TMEM

| 条目或本地表 | 可用输入与查询条件 |
| --- | --- |
| [E80001 tcgen05 block16/block32 的 K96 各需几个 scale？](E80001-blockscaled-mma-operands.md) | PTX ISA 9.1/9.2，SM103，沿每侧外轴每项取 6 或 3 个。再检查 CTA group、描述字与 TMEM 地址。 |
| [E80001 表 · block-scaled MMA 包装器](E80001-wrapper-enums.tsv) | 70 行。以 tcgen05_mma_block_scale_block16 等 wrapper 检索 __cta_group 与合法参数枚举。 |
| [E80002 哪一版 ptxas 接受 sm_103、sm_103f、sm_103a？](E80002-target-and-assembler-matrix.md) | 按 ISA、整条指令和操作数比各目标。教学 block16 在 13.1.115 下可离线重组。 |
| [E80005 怎样从 MMA 形状确认 register tuple 或 descriptor？](E80005-matrix-mma-fragments-and-descriptors.md) | SM70 至 Blackwell 的 warp mma.sync、Hopper wgmma、tcgen05，用 dtype、形状、SS/RS/TS 对照。 |
| [E80005 表 · 矩阵指令包装器](E80005-wrapper-enums.tsv) | 38 行。以 tcgen05_mma 或 collector 的形态核 __cta_group 与 __kind 的可取值。 |
| [E80007 TMEM 的分配、异步 MMA、load/store 与释放怎样排顺序？](E80007-tensor-memory-allocation-and-completion.md) | Blackwell 按 CTA group、shape、repeat 查 alloc、commit 到 mbarrier、wait::ld/st、dealloc。[x8 的地址与步长](E80007-tensor-memory-allocation-and-completion.md#x8-fragment) · [四版图表及组装正负对照](E80007-tensor-memory-allocation-and-completion.md#x8-versions)。 |
| [E80007 表 · TMEM 分配与拷贝包装器](E80007-wrapper-enums.tsv) | 22 行。按 tcgen05_alloc 或具体 tcgen05_cp 形态查 __cta_group。 |

<a id="memory"></a>

## 异步访存、同步、数值与内联约束

| 条目或本地表 | 可用输入与查询条件 |
| --- | --- |
| [E80003 cp.async、TMA 与向量访存要求哪个空间、方向和对齐？](E80003-async-bulk-copy-and-address-spaces.md) | 以 16 B 的 cp.async.cg.shared.global 核 global→shared，再选 group wait、mbarrier 或跨线程同步。[m8n8.b16 的 ldmatrix/stmatrix 目标和 SASS](E80003-async-bulk-copy-and-address-spaces.md#detail-13)。 [FP4x2 的源操作数、0xD2 与 0x2D](E80003-async-bulk-copy-and-address-spaces.md#conversion)。 |
| [E80003 表 · copy 与访存包装器](E80003-wrapper-enums.tsv) | 8 行。从 cp_async_bulk_tensor 或 multimem_st 的 wrapper 名找 CTA group 或 scope。 |
| [E80004 mbarrier 的 arrival、expected bytes、parity 各等什么？](E80004-barriers-fences-and-memory-orders.md) | 按 PTX 指令、CTA/cluster scope 和阶段查 fence.proxy、atom 或 barrier 的参与者。 [FP16/BF16 multimem 的映射与拒绝目标](E80004-barriers-fences-and-memory-orders.md#multimem-code-and-address)。 [双缓冲 Step 7 的四个到达计数](E80004-barriers-fences-and-memory-orders.md#step7-barrier-participants)。 [跨 GPU 取回 FP32 和 ld_reduce、原位 red、广播 st；acquire/relaxed](E80004-barriers-fences-and-memory-orders.md#multimem-fp32-order) |
| [E80004 表 · 同步包装器](E80004-wrapper-enums.tsv) | 10 行。按 fence、mbarrier_test_wait 的参数查 scope_cta、scope_cluster 等合法枚举。 |
| [E80006 cvt 舍入、打包和 warp 投票各依赖哪些位或 lane？](E80006-vector-conversion-and-warp-votes.md) | 给目标、舍入模式与 mask。用中点和溢出值检验 cvt.rn.satfinite，核子字段顺序。 |
| [E80006 表 · multimem_red 的 scope 和语义](E80006-wrapper-enums.tsv) | 2 行。按 __scope、__sem 查 multimem_red 的 scope 与 sem_relaxed/sem_release。 |
| [E80008 inline PTX 的 r、l、f 与 predicate 怎样绑定 C++ 参数？](E80008-inline-ptx-constraints-and-lowering.md) | 看完整 asm 块、地址空间、输入/读写约束和目标的 fallback，用同一构建对照生成指令。 |

[M64、非 .ws 的行标记实验和两种 TMEM lane 对齐](E80007-tensor-memory-allocation-and-completion.md#layout-f)
