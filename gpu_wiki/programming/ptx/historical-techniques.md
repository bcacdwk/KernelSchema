# PTX · 旧卡上的设计取舍

迁移旧 PTX 时，先确认参与者、对齐与地址空间，再核这一版是否真的产生了对应机器指令。下面各条属于原作者列出的架构和工况。

历史原章链接固定在 atrex-kernel-agent 的提交 `ebce3d754c46287d8008352c0a012b12f4f0651c`，按原资料的受众回查。

<a id="correctness"></a>

## 哪些变更必须重验数值和状态

同一原观察若同时涉及本题与其他题，可从 [CUDA C++ · 旧卡上的设计取舍](../cuda-cpp/historical-techniques.md#history-6701d9cb458a47) 交叉阅读。

<a id="memory"></a>

## 访存或布局改动何时会反而变慢

| 原目标与工作负载 | 观察、约束或失败条件 | 原文及行 |
|---|---|---|
| <a id="history-d78ed59c6c1d00"></a>blackwell · nvfp4-mxfp4-numeric-system-quantization | FP4 payload、scale 表示和物理 scale layout 分列。UE8M0/32 与 UE4M3/16 依 MMA kind 配对；用独立解包参考核结果。 | [原章 1–6 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/nvfp4-mxfp4-numeric-system-quantization.md?plain=1#L1-L6) |
| <a id="history-70924ca6e2e0b5"></a>generic · nvidia-ptx-sync-and-async | 异步 copy 的发起、提交、完成与其他线程的可见性分开；barrier、fence、wait 各自有参与范围。 | [原章 1–336 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L1-L336) |

同一原观察若同时涉及本题与其他题，可从 [CUDA C++ · 旧卡上的设计取舍](../cuda-cpp/historical-techniques.md#history-19b51a7382d206) 交叉阅读。

<a id="scheduling"></a>

## 哪些工作可以重叠，哪些必须等

| 原目标与工作负载 | 观察、约束或失败条件 | 原文及行 |
|---|---|---|
| <a id="history-065f6e5a9ceaf5"></a>generic · ptx-instruction-set | WMMA 的片段接口、mma.sync 的 lane fragment、wgmma 的四 warp 参与及 tcgen05 的 TMEM D 是不同世代合同；PTX 到 SASS 的细节用版本化构建核。 | [原章 1–2 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-instruction-set.md?plain=1#L1-L2) |

<a id="implementation"></a>

## 选实现时先核哪个接口或目标

| 原目标与工作负载 | 观察、约束或失败条件 | 原文及行 |
|---|---|---|
| <a id="history-e861165c223b99"></a>hopper · vectorized-fp8-conversion | FP8/16 转换的 lane packing 与舍入模式决定结果；以实际 emit 的 cvt 选项和输入顺序核，跨版本自动向量化需实物。 | [原章 3–24 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/hands-on/vectorized-fp8-conversion.md?plain=1#L3-L24) |

同一原观察若同时涉及本题与其他题，可从 [CUDA C++ · 旧卡上的设计取舍](../cuda-cpp/historical-techniques.md#history-19b51a7382d206) 交叉阅读。

[返回编程问题](../../README.md#by-problem)

<a id="legacy-recast-fragment"></a>

## half/bfloat16 的数值和 MMA/ldmatrix 的寄存器形参何时不同？

旧 CuTe DSL 内联 PTX 示例用 recast_ptr 重新解释已排好的片段，以 32-bit 寄存器携带打包的 half/bfloat16。这一步改变寄存器视图；把一个数直接做浮点转整数会改变位模式。使用具体指令的输入寄存器组、对齐和 lane 分布核对实际形状。 [旧章原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-inline-ptx-patterns.md?plain=1#L93-L106)

<a id="dsl-asm-coverage"></a>

## 什么时候需要检查内联 PTX 替代路径？

旧运行以 activemask、atom.add.noftz.f16、atom.global.add.v4.f32、tanh.approx.f32 等为例说明当时使用内联 asm 的范围。它们分属活动掩码、原子语义和近似运算；先核当前 NVVM/DSL 的对应操作所保留的类型、舍入或作用域，再按目标架构试编。 [旧章原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-inline-ptx-patterns.md?plain=1#L209-L218)

<a id="r2p-mask-boundary"></a>

## R2P 的静态列掩码怎样配到下游条件？

旧示意按 -1 << col_lim 构造列掩码，R2P 一次抽取 16 个 predicate。先按边界核对哪一位代表可见列、是否反相，再跟随使用 predicate 的 masked value。源级 mask/where 的生成顺序本身不能给出 wall。

[qwen3.5-gdn-prefill-kernel-optimization.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/qwen3.5-gdn-prefill-kernel-optimization.md?plain=1#L83)

<a id="arch-case-dc882624100c"></a>

### V100 的 125 TFLOP/s 是模型还是一次实测？

V100 示例按每 SM 每周期 1024 FLOP×80 SM×1.53 GHz≈125.34 TFLOP/s，这是假设满占算器的理论峰值。每个 FMA 按 2 FLOP 记。Amdahl 公式 1/[(1−p)+p/s] 有固定工作量与可加时间的前提；强扩展固定问题，弱扩展保持每处理器工作量。旧文约 1.5× 年增长、dispatch 比例和 ISA 历史归纳均不能充当单一 kernel 的测量。

[旧章 nvidia-tensor-core-evolution-history L3–73](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-tensor-core-evolution-history.md?plain=1#L3-L73)

<a id="arch-case-fd5dd9864ef1"></a>

### 按每条 MMA 的形状怎样区分 FLOP 数、发射间隔和响应延迟？

16×8×16=2048 FMA，64×256×16=262144 FMA=524288 FLOP；用 4096 FLOP/cycle 相除得 128 cycles 的理想服务量，并非实测依赖延迟。Ampere 可用寄存器 fragment 与 cp.async；Hopper 有 cluster DSM、TMA、四 warp WGMMA；SM100 的 CTA pair、TMEM 与 elected 发起者改变输入与完成协议。大 tile 提高复用也可造成 tail，更低占用是否占优取决于原问题。稀疏/低精度吞吐按明确输入/accumulator 与 SKU 判断，不能从单一图推知具体世代已停止支持整数。

[旧章 nvidia-tensor-core-evolution-history L81–194](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-tensor-core-evolution-history.md?plain=1#L81-L194)

<a id="arch-case-68c76029cb92"></a>

### A100、H100、B200 的哪条数据链需要显式完成？

A100 可 cp.async 将 global→shared 后等组、ldmatrix 组装寄存器、mma.sync 计算；H100 TMA transaction→shared，再发 WGMMA，读累加器前等已提交的 MMA 组；B200 相应 UMMA→TMEM，在 mbarrier 完成后从 TMEM 读出并等待相应 load。mbarrier、warpgroup 与 TMEM 的时间窗不同。旧“各种 tile 约 11 cycles”未说明 issue 间隔、等待或实测方法，不能作为 MMA latency 常数。

[旧章 ptx-instruction-evolution-a100-h100-b200 L3–113](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-instruction-evolution-a100-h100-b200.md?plain=1#L3-L113) · [固定源码 02_mma_tma_sm100.cu L55](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/blackwell/02_mma_tma_sm100.cu#L55-L63)

<a id="arch-case-c3faa47a3cb5"></a>

### PTX 虚拟架构、SASS 与 Volta 四线程 quad 能怎样比较？

PTX 是编译目标 IR，SASS 为某 SM 实际模块中的机器指令；程序模型中的 warp 协同与硬件执行片段不等价。Volta 的特定 MMA 可按 quadpair 理解，不能从名称推出一次调用只需 8 个活跃线程。矩阵乘的 2MNK FLOP（FMA 按两次）要与可用时钟和 SKU 比。Amdahl 速度上限及强扩展固定问题、弱扩展固定每资源工作量，与 GPU occupancy 分母不同。

[旧章 tensor-core-volta-to-blackwell L3–84](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/tensor-core-volta-to-blackwell.md?plain=1#L3-L84)

<a id="arch-case-5dd662a538c3"></a>

### 从 SM80 到 SM100，哪些操作从寄存器依赖变成显式 barrier？

SM80 cp.async 输送 shared、等组后可用 warp MMA；SM90 TMA 用 transaction barrier，WGMMA 的四 warp 在 commit/wait 后使用寄存器输出。SM100 由 elected thread 发 tcgen05.mma，D 在 TMEM，CTA pair/collector、scale 与稀疏 metadata 取对应指令。变大 tile 可提高复用也会加强量化/尾波。低精度、稀疏峰值和不同卡执行率应各用自己型号/格式的分母；单 CTA 驻留不能被称为强扩展本身。

[旧章 tensor-core-volta-to-blackwell L92–195](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/tensor-core-volta-to-blackwell.md?plain=1#L92-L195) · [固定源码 wgmma_tma_sm90.cu L231](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/hopper/wgmma_tma_sm90.cu#L231-L239)

<a id="decide-historic"></a>

## 更换输入会怎样改变旧例的计算

按原例的操作数重算结果或更新顺序。源片段没有计时器时，只能验证计算关系。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-f4731d9ceace"></a><code>flash-attention-4-warp-specialization-2cta · 3.1 tcgen05.mma Scaled-MMA and NVFP4 Atom</code> | <code>调用 tiled_mma.set(tcgen05.Field.SFA, tCtSFA&#91;sf_kblock_coord&#93;.iterator)；调用 tiled_mma.set(tcgen05.Field.SFB, tCtSFB&#91;sf_kblock_coord&#93;.iterator)；调用 cute.gemm(tiled_mma, tCtAcc, tCrA&#91;kblock_coord&#93;, tCrB&#91;kblock_coord&#93;, tCtAcc)</code> |

固定源码示例。[flash-attention-4-warp-specialization-2cta.md L63-L65](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-warp-specialization-2cta.md?plain=1#L63-L65)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-db1e15552d2f"></a><code>cutedsl-sm100-helper-api · `make_blockscaled_trivial_tiled_mma`</code> | <code>赋型/赋值 tiled_mma ← sm100.make_trivial_tiled_mma(ab_dtype=cutlass.BFloat16, acc_dtype=cutlass.Float32, a_leading_mode=tcgen05.OperandMajorMode.K, b_leading_mode=tcgen05.OperandMajorMode.K, cta_group=tcgen05.CtaGroup.ONE, mma_tiler_mn=(128, 256), a_source=tcgen05.OperandSource.SMEM)</code> |
| <a id="decision-bd1a7138ec9f"></a><code>fp8-block-scale-gemm · SM100 Path (Blackwell, tcgen05.mma)</code> | <code>调用或更新 asm volatile( "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X " "&#91;%0&#93;, %1, %2, %3, %4, %5;" :: "r"(tmem), "l"(a_desc), "l"(b_desc), "r"(sf_a_desc), "r"(sf_b_desc), "n"(1) );</code> |
| <a id="decision-9e56b7116bc3"></a><code>hopper-cutedsl-sm90 · Warp-Level ldmatrix/stmatrix</code> | <code>来源/控制辅助 from cutlass.cute.nvgpu.warp import LdMatrix8x8x16bOp, LdMatrix16x8x8bOp, LdMatrix16x16x8bOp, StMatrix8x8x16bOp, StMatrix16x8x8bOp</code> <br> <code>赋型/赋值 ld_op ← LdMatrix8x8x16bOp(transpose=False, num_matrices=1)</code> |

固定源码示例。[fp8-block-scale-gemm.md L58-L66](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/fp8-block-scale-gemm.md?plain=1#L58-L66) · [cutedsl-sm100-helper-api.md L54-L58](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cutedsl-sm100-helper-api.md?plain=1#L54-L58)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e7b3a66b324c"></a><code>fine-grained-quantization · Hopper: CUDA Core Promotion (Nc=128)</code> | <code>分支/循环谓词 (wgmma_count == 4)；调用或更新 wgmma_wait();</code> |
| <a id="decision-dedfb14979ac"></a><code>warp-specialization · Warp Role Assignment</code> | <code>调用或更新 tcgen05_fence_after_thread_sync();</code> |

固定源码示例。[fine-grained-quantization.md L109-L111](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/fine-grained-quantization.md?plain=1#L109-L111) · [warp-specialization.md L111-L112](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/warp-specialization.md?plain=1#L111-L112)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-8243be04b5e8"></a><code>cutedsl-nvfp4-gemm-tutorial · 6. TMEM Layout: Accumulator + SFA + SFB Compact Packing</code> | <code>赋型/赋值 sfa_tmem_ptr ← cute.recast_ptr(acc_tmem_ptr + tcgen05.find_tmem_tensor_col_offset(tCtAcc), dtype=sf_dtype)；赋型/赋值 tCtSFA ← cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)</code> <br> <code>赋型/赋值 sfb_tmem_ptr ← cute.recast_ptr(acc_tmem_ptr + tcgen05.find_tmem_tensor_col_offset(tCtAcc) + tcgen05.find_tmem_tensor_col_offset(tCtSFA), dtype=sf_dtype)</code> |
| <a id="decision-97954808520c"></a><code>cutedsl-nvfp4-gemm-tutorial · 7. S2T Copy (SMEM to TMEM)</code> | <code>赋型/赋值 copy_atom_s2t ← cute.make_copy_atom(tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE), sf_dtype)；赋型/赋值 tiled_copy_s2t_sfa ← tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA_compact)</code> |
| <a id="decision-299cf1cae416"></a><code>deepgemm · FP8 Accumulation with Nc=128 CUDA Core Promotion</code> | <code>调用或更新 asm volatile( "tcgen05.mma.cta_group::1.kind::f8f6f4" " &#91;%0&#93;, %1, %2, %3, %4;" : : "l"(tmem_addr), "l"(a_smem_addr), "l"(b_smem_addr), "r"(packed_scales), "n"(SCALE_D_ENABLED) );</code> |
| <a id="decision-d2005ab01d45"></a><code>fused-moe · Gated Dual GEMM Kernel (Hackathon Problem 3)</code> | <code>调用或更新 asm volatile( "tcgen05.mma.cta_group::1.kind::f8f6f4" " &#91;%0&#93;, %1, %2, %3, %4;" :: "r"(tmem_gate), "l"(x_smem&#91;stage&#93;), "l"(wg_smem&#91;stage&#93;), "r"(scales_gate), "n"(1) );；调用或更新 asm volatile( "tcgen05.mma.cta_group::1.kind::f8f6f4" " &#91;%0&#93;, %1, %2, %3, %4;" :: "r"(tmem_up), "l"(x_smem&#91;stage&#93;), "l"(wu_smem&#91;stage&#93;), "r"(scales_up), "n"(1) );</code> |
| <a id="decision-19faf74be1e6"></a><code>fused-moe · Gated Dual GEMM Kernel (Hackathon Problem 3)</code> | <code>调用或更新 asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned %0, %1;" :: "r"(tmem_gate), "r"(256));；调用或更新 asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned %0, %1;" :: "r"(tmem_up), "r"(256));</code> |
| <a id="decision-d74bc5356721"></a><code>gated-delta-net · TFLA: Tiled Flash Linear Attention</code> | <code>调用或更新 asm volatile( "tcgen05.mma.cta_group::1.kind::f16f16f32" " &#91;%0&#93;, %1, %2;" : : "l"(tmem_addr), "l"(a_smem_addr), "l"(b_smem_addr) );</code> |
| <a id="decision-4ddefd0dac67"></a><code>gated-dual-gemm · Kernel Structure (Blackwell)</code> | <code>调用或更新 tcgen05_mma(x_smem&#91;stage&#93;, wg_smem&#91;stage&#93;, tmem_gate);；调用或更新 tcgen05_mma(x_smem&#91;stage&#93;, wu_smem&#91;stage&#93;, tmem_up);</code> |
| <a id="decision-f386e718616e"></a><code>gemm-optimization-guide · 7.3 Using PTX MMA Instructions</code> | <code>调用或更新 asm volatile( "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, &#91;%4&#93;;\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr) );</code> <br> <code>调用或更新 asm volatile( "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 " "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n" : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3) );</code> |
| <a id="decision-047270a295c5"></a><code>nvfp4-gemm · Warp-Specialized Kernel Structure</code> | <code>调用或更新 asm volatile( "tcgen05.mma.cta_group::1.kind::f8f6f4" " &#91;%0&#93;, %1, %2, %3, %4;" :: "r"(tmem_addr), "l"((uint64_t)&amp;smem-&gt;A_smem&#91;stage&#93;), "l"((uint64_t)&amp;smem-&gt;B_smem&#91;stage&#93;), "r"(packed_scales), "n"(1) );</code> |
| <a id="decision-6ed871860809"></a><code>register-to-tmem · Hopper: Register-Based Lifecycle</code> | <code>调用或更新 wgmma_m64n256k16(acc, a_frag, smem_b_desc);；调用或更新 wgmma_commit();；调用或更新 wgmma_wait();</code> |
| <a id="decision-28f404e36375"></a><code>vectorized-loads · L1 Cache Policy Differentiation</code> | <code>调用或更新 asm volatile( "ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, &#91;%4&#93;;" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "l"(matrix_a_ptr) );</code> |

固定源码示例。[gemm-optimization-guide.md L341-L349](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L341-L349) · [gemm-optimization-guide.md L354-L359](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L354-L359)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-c3d71c66cdd3"></a><code>ptx-sass-programming · 2.3 Warp-Level Shuffle Operations</code> | <code>调用或更新 asm("shfl.sync.idx.b32 %0, %1, 0, 31, 0xffffffff;" : "=r"(val) : "r"(val));</code> |
| <a id="decision-b873dfff1ca3"></a><code>vectorized-loads · L1 Cache Policy Differentiation</code> | <code>调用或更新 asm volatile( "ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3}, &#91;%4&#93;;" : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "l"(vector_b_ptr) );</code> |

固定源码示例。[vectorized-loads.md L104-L110](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/vectorized-loads.md?plain=1#L104-L110) · [ptx-sass-programming.md L169-L171](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L169-L171)

<a id="decide-history"></a>

## 原工况的假设与结果

原作者表行按同一输入、单位和时间窗取数。采用前先检查设备、版本、操作数及所用分母。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-a7aa6278db03"></a><code>CUTLASS Quantization and Block-Scaled GEMM · 1 张有独立条件的表</code> | <code>promote_core → Operation=accum(i) += accum_temp(i)；Instruction=FADD；Usage=Simple accumulation, no scale factor</code> <br> <code>scale_core → Operation=accum(i) += accum_temp(i) * scale；Instruction=FFMA；Usage=Multiply by scale factor then accumulate</code> |
| <a id="decision-ac7e28a8c6ab"></a><code>NVFP4/MXFP4 Numeric System: PTX, CUTLASS, Triton, and Quantization · 1 张有独立条件的表</code> | <code>mx_float4_t → Scale type=UE8M0；PTX kind=mxf4</code> <br> <code>nv_float4_t → Scale type=UE4M3；PTX kind=mxf4nvf4</code> |

固定源码示例。[nvfp4-mxfp4-numeric-system-quantization.md L184](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/nvfp4-mxfp4-numeric-system-quantization.md?plain=1#L184) · [nvfp4-mxfp4-numeric-system-quantization.md L185](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/nvfp4-mxfp4-numeric-system-quantization.md?plain=1#L185)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-1d0956616703"></a><code>NCU Profile-Driven Optimization Workflow · 1 张有独立条件的表</code> | <code>Cache modifier not as expected → Possible Mechanism=Incorrect cache policy；Priority Fix Direction=Use DSL cache-policy primitive or targeted inline PTX</code> |

固定源码示例。[ncu-profile-driven-optimization-workflow.md L208](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L208)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-98844a63d568"></a><code>FlashInfer: Efficient and Customizable Attention Engine for LLM Inference · 1 张有独立条件的表</code> | <code>Ampere/Ada (sm80-sm89) → Copy Instruction=LDGSTS (128B)；Use Case=All KV-Cache types；Bandwidth Optimization=~6.6 TB/s at 32KiB in-flight</code> <br> <code>Hopper (sm90) → Copy Instruction=TMA (Tensor Memory Accelerator)；Use Case=Contiguous dense KV-Cache；Bandwidth Optimization=Hardware-accelerated, non-blocking</code> |
| <a id="decision-2f67bcbfd60d"></a><code>NCU Profile-Driven Optimization Workflow · 1 张有独立条件的表</code> | <code>Repeated cvt / pack / unpack → Possible Mechanism=Dtype or epilogue path mismatch；Priority Fix Direction=Fix dispatch, accumulator, or quant layout</code> |
| <a id="decision-7e55958bf3df"></a><code>PTX MMA Instruction Evolution (NVIDIA General) · 1 张有独立条件的表</code> | <code>Blackwell GEMM → Recommended Instruction=tcgen05.mma；Rationale=TMEM accumulator, latest architecture</code> <br> <code>Performance-critical (SM75-SM89) → Recommended Instruction=mma.sync；Rationale=Precise layout control, hand-tunable</code> |

固定源码示例。[flashinfer-efficient-attention-engine.md L109](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/flashinfer-efficient-attention-engine.md?plain=1#L109) · [flashinfer-efficient-attention-engine.md L110](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/flashinfer-efficient-attention-engine.md?plain=1#L110)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-1f7a0c6e735e"></a><code>NCU Profile-Driven Optimization Workflow · 1 张有独立条件的表</code> | <code>Excess bar.sync / mbarrier → Possible Mechanism=Excessive synchronization or phase lifetime error；Priority Fix Direction=Simplify barrier lifetime, adjust pipeline stages</code> |

固定源码示例。[ncu-profile-driven-optimization-workflow.md L205](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L205)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-01b92ee6a64f"></a><code>FlashInfer: Efficient and Customizable Attention Engine for LLM Inference · 1 张有独立条件的表</code> | <code>Hopper Fallback → Copy Instruction=LDGSTS；Use Case=Sparse/non-contiguous access；Bandwidth Optimization=When TMA doesn't support non-affine patterns</code> |
| <a id="decision-96cbc01aa71f"></a><code>NCU Profile-Driven Optimization Workflow · 1 张有独立条件的表</code> | <code>Large instruction window with imc_miss → Possible Mechanism=I-cache / front-end pressure；Priority Fix Direction=Split / specialize kernel, reduce unroll</code> <br> <code>tcgen05 / wgmma sparse or missing in tensor kernel → Possible Mechanism=Lowering took the wrong path；Priority Fix Direction=Force tensor path or adjust kernel stack config</code> |
| <a id="decision-af40296c7c98"></a><code>PTX MMA Instruction Evolution (NVIDIA General) · 1 张有独立条件的表</code> | <code>Inference (sparse models) → Recommended Instruction=mma.sp / wgmma.sp；Rationale=2:4 sparse acceleration</code> <br> <code>Simple GEMM (portable) → Recommended Instruction=wmma；Rationale=Compiler-managed fragments, simplest</code> |

固定源码示例。[flashinfer-efficient-attention-engine.md L111](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/flashinfer-efficient-attention-engine.md?plain=1#L111) · [ncu-profile-driven-optimization-workflow.md L206](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L206)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b074f875f33a"></a><code>NCU Profile-Driven Optimization Workflow · 1 张有独立条件的表</code> | <code>Expected vector load but generated scalar ld.global → Possible Mechanism=Alignment / aliasing not proven；Priority Fix Direction=Add vector path, alignment guard, __restrict__</code> <br> <code>Local memory load/store appears → Possible Mechanism=Register spill；Priority Fix Direction=Reduce tile / unroll / live range</code> |
| <a id="decision-c91cb895659d"></a><code>PTX MMA Instruction Evolution (NVIDIA General) · 1 张有独立条件的表</code> | <code>Hopper GEMM → Recommended Instruction=wgmma.mma_async；Rationale=Async + SMEM input, maximum throughput</code> |

固定源码示例。[ncu-profile-driven-optimization-workflow.md L201](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L201) · [ncu-profile-driven-optimization-workflow.md L203](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L203)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d7ad5bb3be00"></a><code>NCU Profile-Driven Optimization Workflow · 1 张有独立条件的表</code> | <code>Low bytes/sector and load scalarized → Possible Mechanism=Poor coalescing or load scalarized；Priority Fix Direction=Vectorize, adjust layout / stride</code> |

固定源码示例。[ncu-profile-driven-optimization-workflow.md L202](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L202)
