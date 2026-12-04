# CUDA 错误、资源与事件调用的实际输入

从实际有序参数和原声明/实现读取输入条件、返回值或副作用。给多个兼容重载时，最终选择还要匹配实际类型。源码构造、指针包装和真实 CUDA 提交分别解释。

[回到 CUDA 调用与数据移动](launch-and-data-movement.md) · [GPU Wiki](../../README.md#by-problem)

<a id="decide-historic"></a>

## 更换输入会怎样改变旧例的计算

按原例的操作数重算结果或更新顺序。源片段没有计时器时，只能验证计算关系。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-f9767a18d9d2"></a><code>gpu-instruction-optimization · Vectorized Load/Store</code> | <code>声明值/类型 float4 vec = reinterpret_cast&lt;float4*&gt;(data)&#91;idx/4&#93;;</code> |
| <a id="decision-f5088f0b4c94"></a><code>hierarchical-reduction-memory-bound · 3.2 Vectorized Load/Store</code> | <code>声明值/类型 float4 vals = reinterpret_cast&lt;float4*&gt;(input)&#91;tid&#93;;</code> |
| <a id="decision-63c2ca390a67"></a><code>operator-optimization-cookbook · 5.1 Float4 Vectorization</code> | <code>调用或更新 #define FLOAT4(value) (reinterpret_cast&lt;float4*&gt;(&amp;(value))&#91;0&#93;)</code> |

固定源码示例。[gpu-instruction-optimization.md L100-L101](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-instruction-optimization.md?plain=1#L100-L101) · [operator-optimization-cookbook.md L276](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L276)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-83d83c134c97"></a><code>blackwell-cutedsl-sm100 · 1.2 UMMA::DescriptorIterator — No SmemCopyAtom</code> | <code>编译要求 static_assert(cute::is_void_v&lt;SmemCopyAtomA&gt;, "SM100 UMMA cannot have a non-void copy atom for smem sourced instructions.");；编译要求 static_assert(cute::is_void_v&lt;SmemCopyAtomB&gt;, "SM100 UMMA cannot have a non-void copy atom for smem sourced instructions.");</code> |
| <a id="decision-3b1e88154b62"></a><code>blackwell-cutedsl-sm100 · 2.2 TmemAllocator</code> | <code>声明值/类型 uint32_t tmem_base_ptr = shared_storage.tmem_base_ptr;；调用或更新 collective_mainloop.set_tmem_offsets(tmem_storage, tmem_base_ptr);</code> <br> <code>调用或更新 tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns, &amp;shared_storage.tmem_base_ptr);；调用或更新 __syncwarp();；调用或更新 tmem_allocation_result_barrier.arrive;</code> <br> <code>调用或更新 tmem_allocator.release_allocation_lock();；调用或更新 tmem_allocator.free(tmem_base_ptr, TmemAllocator::Sm100TmemCapacityColumns);</code> |
| <a id="decision-d16cc11e32d4"></a><code>blackwell-cutedsl-sm100 · 8.2 SmemCopyAtom is Mandatory</code> | <code>编译要求 static_assert(not cute::is_void_v&lt;SmemCopyAtomA&gt;, "SM120 mainloop must specify a copy atom for A operand smem-&gt;rmem reads.");；编译要求 static_assert(not cute::is_void_v&lt;SmemCopyAtomB&gt;, "SM120 mainloop must specify a copy atom for B operand smem-&gt;rmem reads.");</code> |
| <a id="decision-6c213f0fe8ec"></a><code>cutlass-quantization-block-scaled · 3.1 Scale Granularity Parameters</code> | <code>关联类型 using CopyAtomSFA = Copy_Atom&lt;SM80_CP_ASYNC_CACHEALWAYS&lt;ElementBlockScale&gt;, ElementBlockScale&gt;;；关联类型 using CopyAtomSFB = Copy_Atom&lt;SM80_CP_ASYNC_CACHEALWAYS&lt;ElementBlockScale&gt;, ElementBlockScale&gt;;</code> |
| <a id="decision-ddc7cf159eee"></a><code>hopper-cutedsl-sm90 · SmemLayoutAtomKind</code> | <code>赋型/赋值 atom ← make_smem_layout_atom(SmemLayoutAtomKind.MN_SW128, cutlass.Float16)</code> |
| <a id="decision-98c13d5a5295"></a><code>sm120-gdn-decode-cpasync-cache-mode · 4. SMEM Staging + Latency Hiding</code> | <code>调用 cute.copy(tiled_copy_h0, thr_gH0, thr_sH0)；调用 cute.arch.cp_async_commit_group()</code> |
| <a id="decision-d3f33aa51753"></a><code>tma-gather-sparse-decode · Integration with TMEM/UMMA</code> | <code>调用或更新 SM100_UTCCP_128dp256bit_1cta::copy(smem_Q, tmem_Q);</code> |
| <a id="decision-96cd2416c9b1"></a><code>warp-specialization-design-principles · Turing (SM70-75): Software Pipelining</code> | <code>调用或更新 smem_load(frag, smem&#91;k&#93;);；调用或更新 mma_sync(accum, frag_a, frag_b);</code> <br> <code>调用或更新 smem_store(smem, reg);；调用或更新 __syncthreads();</code> |

固定源码示例。[sm120-gdn-decode-cpasync-cache-mode.md L51-L53](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/kernel-opt/cutedsl/sm120-gdn-decode-cpasync-cache-mode.md?plain=1#L51-L53) · [tma-gather-sparse-decode.md L60-L61](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/tma-gather-sparse-decode.md?plain=1#L60-L61)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-6f68b530895e"></a><code>nvidia-cutedsl-arch-primitives · Store</code> | <code>调用 store(ptr, val, cop='wb', ss=None, sem='release', scope='gpu')</code> |

固定源码示例。[nvidia-cutedsl-arch-primitives.md L201-L206](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/nvidia-cutedsl-arch-primitives.md?plain=1#L201-L206)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e537bd718cd7"></a><code>cutlass-cute-fundamentals · copy</code> | <code>调用或更新 copy(copy_atom, src, dst);</code> <br> <code>调用或更新 copy(src, dst);</code> |

固定源码示例。[cutlass-cute-fundamentals.md L327-L328](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L327-L328) · [cutlass-cute-fundamentals.md L330-L331](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L330-L331)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-9eb50bd12566"></a><code>async-global-to-shared-copy · Usage Pattern</code> | <code>调用或更新 compute(smem&#91;stage&#93;);</code> |
| <a id="decision-a899412b704c"></a><code>block-scaled-mma · Mode: MXF8/MXF4/NVF4 Block-Scaled Matrix Multiplication</code> | <code>调用 cute.copy(tma_scale_a, scale_a_gmem, scale_a_smem)；调用 cute.copy(tma_scale_b, scale_b_gmem, scale_b_smem)</code> |
| <a id="decision-36fe4b14e932"></a><code>cutlass-fmha-mla · Blackwell Implementation Details</code> | <code>调用或更新 copy(tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADrS);</code> <br> <code>调用或更新 copy(tiled_tmem_store, tTMEM_STORErS_x4, tTMEM_STOREtS_x4);</code> |
| <a id="decision-c08a796d57bb"></a><code>cutlass-quantization-block-scaled · 6.2 Special smem Allocation</code> | <code>关联类型 using SmemAllocTypeA = conditional_t&lt;IsF8F6F4 &amp;&amp; sizeof_bits_v&lt;ElementAMma&gt; &lt; 8, uint8_t, ElementAMma&gt;;</code> |
| <a id="decision-557295e78b82"></a><code>double-buffering · TMEM Double-Buffering</code> | <code>调用或更新 #define TMEM_BUF_A_OFFSET 0；调用或更新 #define TMEM_BUF_B_OFFSET 256；调用或更新 #define TMEM_COLS_PER_BUF 256</code> |
| <a id="decision-c4b92742256c"></a><code>epilogue-fusion · Overlapping MMA with Epilogue via Double-Buffering</code> | <code>声明值/类型 int tmem_col_offset = buf * 256;；调用或更新 epilogue_store(params, t, tmem_col_offset, warp_id);</code> <br> <code>声明值/类型 int tmem_col_offset = buf * 256;；调用或更新 tcgen05_mma_with_offset(tmem_col_offset, params.smem_A, params.smem_B);</code> |
| <a id="decision-1700741b23a5"></a><code>flash-attention-hopper · Pattern: TMA + WGMMA-based FMHA</code> | <code>调用 cute.copy(tma_q, q_gmem, q_smem)</code> |
| <a id="decision-3b78a2b69155"></a><code>ping-pong-scheduling · Pattern</code> | <code>声明值/类型 uint32_t tmem_A = tmem_alloc(256);；声明值/类型 uint32_t tmem_B = tmem_alloc(256);</code> |
| <a id="decision-6eca3fe2d558"></a><code>ptx-programming-model · Variable Declaration</code> | <code>调用或更新 smem&#91;16384&#93;;</code> |
| <a id="decision-6e8454b3254e"></a><code>register-to-tmem · Mistake 1: Treating TMEM Like Registers</code> | <code>声明值/类型 float result = tmem_acc&#91;row&#93;&#91;col&#93; + bias;</code> |
| <a id="decision-a39174b5c790"></a><code>register-to-tmem · Overlapped Epilogue and MMA</code> | <code>声明值/类型 uint32_t* tmp = tmem_cur;；调用或更新 tmem_cur = tmem_nxt;；调用或更新 tmem_nxt = tmp;</code> <br> <code>调用或更新 compute_tile(*tmem_cur, tile_0);；调用或更新 fence_and_sync();</code> <br> <code>调用或更新 epilogue_from_tmem(*tmem_cur, output_tile&#91;num_tiles-1&#93;);</code> <br> <code>调用或更新 epilogue_from_tmem(*tmem_cur, output_tile&#91;t-1&#93;);</code> <br> <code>调用或更新 tmem_dealloc(tmem_a, 256);；调用或更新 tmem_dealloc(tmem_b, 256);</code> |
| <a id="decision-fe98f4479ca4"></a><code>tcgen05-mma-tmem · Pattern: Double-Buffered TMEM</code> | <code>赋型/赋值 tmem_acc_0 ← cute.make_fragment_like(tiled_mma.accumulator())；赋型/赋值 tmem_acc_1 ← cute.make_fragment_like(tiled_mma.accumulator())</code> |
| <a id="decision-a3bf29f9d014"></a><code>tma-gather-sparse-decode · Integration with TMEM/UMMA</code> | <code>调用或更新 cute::TMEM::Allocator1Sm().allocate(512, &amp;tmem_Q);</code> <br> <code>调用或更新 ku::utcmma_ss(smem_P, smem_V, acc_O);</code> <br> <code>调用或更新 ku::utcmma_ts(tmem_Q, smem_K, acc_S);</code> |
| <a id="decision-ade9a45402e7"></a><code>wgmma-to-tcgen05 · Step 1: Replace Accumulator Storage</code> | <code>声明值/类型 uint32_t tmem_acc = tmem_alloc(256);</code> |
| <a id="decision-665f7d1d4fc2"></a><code>wgmma-to-tcgen05 · Step 2: Remove ldmatrix</code> | <code>声明值/类型 uint64_t desc_a = make_smem_desc_128b(smem_a_ptr);</code> |

固定源码示例。[block-scaled-mma.md L17-L19](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/block-scaled-mma.md?plain=1#L17-L19) · [tcgen05-mma-tmem.md L34-L36](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/tcgen05-mma-tmem.md?plain=1#L34-L36)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-bf56c42a4c69"></a><code>cutlass-cute-fundamentals · Partitioning with TiledCopy</code> | <code>调用或更新 cute::copy(copy_a, tAgA, tAsA);</code> |

固定源码示例。[cutlass-cute-fundamentals.md L315](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L315)

<a id="decide-interfaces"></a>

## 调用如何选择重载、返回值与执行范围

用实参的类型、顺序、执行策略和返回对象匹配重载。storage、identity、输入与输出迭代器即使都能写成指针，也各占不同的参数槽。

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4a5555665279"></a><code>cudaStreamCreate</code> | <code>&amp;custom_stream</code> <br> <code>&amp;handle</code> <br> <code>&amp;result.stream → (!result.stream) / (primary_ctx)</code> <br> <code>&amp;s</code> <br> <code>&amp;stream</code> <br> <code>&amp;stream_handle</code> |
| <a id="decision-ec0a0686a2c4"></a><code>cudaStreamDestroy</code> | <code>custom_stream</code> <br> <code>e.stream → (e.stream)</code> <br> <code>handle</code> <br> <code>s</code> <br> <code>stream</code> |

固定源码示例。[async_resources_handle.cuh L133-L133](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/async_resources_handle.cuh#L133-L133) · [async_resources_handle.cuh L372-L372](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/async_resources_handle.cuh#L372-L372)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-11858831bcf5"></a><code>cudaEventDestroy</code> | <code>ev</code> |

固定源码示例。[event_smoke.cu L42-L42](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/ccclrt/event/event_smoke.cu#L42-L42)

<a id="decide-operations"></a>

## 数据传给谁，何时发生可见的效果

先认出操作的真实接收者和作用域，再核对出现非缺省实参、地址空间或控制路径的调用。声明、提交和完成分别使用各自的返回值或事件。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-5f1c3c9ed1d0"></a><code>CUTLASS_ASSERT</code> | <code>CUTLASS_ASSERT(desc.element_size_bits &gt; 0)</code> |
| <a id="decision-4a0fe4584564"></a><code>OutputTileThreadMapDesc</code> | <code>OutputTileThreadMapDesc( ThreadMap::kThreads, ThreadMap::kElementsPerAccess, make_OutputTileShapeDesc&lt;typename ThreadMap::Shape&gt;(), make_OutputTileShapeDesc&lt;typename ThreadMap::Iterations&gt;(), make_OutputTileShapeDesc&lt;typename ThreadMap::Delta&gt;(), make_OutputTileShapeDesc&lt;typename ThreadMap::Count&gt;() ) → → 返回给调用者</code> |
| <a id="decision-4bb2b1681cc4"></a><code>cutlass::reduction::thread::detail::ApplyArrayOperator</code> | <code>ApplyArrayOperator( reduction_op, accumulator, cvt) → (not_done) / (guards&#91;b&#93;) → accumulator</code> <br> <code>ApplyArrayOperator( reduction_op, accumulator, frag) → (blockDim.z &gt; 1) / (threadIdx.z == 0) / z &lt; blockDim.z → accumulator</code> |
| <a id="decision-d8c9475abbd5"></a><code>flash::round_down</code> | <code>round_down(attention_chunk_divmod, n_idx) → (Is_local &amp;&amp; attention_chunk_divmod.divisor &gt; 0)</code> <br> <code>round_down(attention_chunk_divmod, n_idx) → (Is_local) / (attention_chunk_divmod.divisor &gt; 0)</code> |
| <a id="decision-f2e527d76cbc"></a><code>flash::round_up</code> | <code>round_up(attention_chunk_divmod, n_idx) → (Is_causal &#124;&#124; Is_local) / (Is_local &amp;&amp; attention_chunk_divmod.divisor &gt; 0)</code> <br> <code>round_up(attention_chunk_divmod, n_idx) → (Is_local &amp;&amp; attention_chunk_divmod.divisor &gt; 0)</code> |
| <a id="decision-e96163b6bb3c"></a><code>is_tma_multicast_legal</code> | <code>is_tma_multicast_legal(shape_m, best_block_m, 2, num_device_sms) → (!swap_ab) / (shape_n &gt;= 1024 &amp;&amp; is_tma_multicast_legal(shape_m, best_block_m, 2, num_device_sms) &amp;&amp; num_groups == 1)</code> <br> <code>is_tma_multicast_legal(shape_n, best_block_n, 2, num_device_sms) → (!swap_ab) / (shape_m &gt;= 1024 &amp;&amp; is_tma_multicast_legal(shape_n, best_block_n, 2, num_device_sms) &amp;&amp; num_groups == 1)</code> |
| <a id="decision-46b8d2695887"></a><code>make_InterleavedPredicatedTileIteratorDesc</code> | <code>make_InterleavedPredicatedTileIteratorDesc&lt;Element, ThreadMap&gt;()</code> |
| <a id="decision-703fc98bd690"></a><code>mx_fp8_dequant.cuda</code> | <code>mx_fp8_dequant.cuda() → i ∈ range(num_batches) → mxfp8_dequantize_batches</code> |
| <a id="decision-daa0df68f9a7"></a><code>nvrtcCompileProgram</code> | <code>nvrtcCompileProgram(program, static_cast&lt;int&gt;(option_cstrs.size()), option_cstrs.data()) → compile_result</code> <br> <code>nvrtcCompileProgram(program, static_cast&lt;int&gt;(option_cstrs.size()), option_cstrs.data()) → → compile_result</code> |

固定源码示例。[utils.h L110-L112](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/utils.h#L110-L112) · [utils.h L115-L117](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/utils.h#L115-L117)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-01a5e33373d0"></a><code>CUTLASS_ASSERT</code> | <code>CUTLASS_ASSERT(idx &lt; kPredicates)</code> <br> <code>CUTLASS_ASSERT(word &lt; kWordCount)</code> |
| <a id="decision-7a00c46a51cd"></a><code>KU_ASSERT</code> | <code>KU_ASSERT(false) → (ret_code != CUresult::CUDA_SUCCESS)</code> |
| <a id="decision-f3b193723d27"></a><code>cuMemMap</code> | <code>cuMemMap(ptr_, size_, 0, handle_, 0) → (ctx.fabric_supported) / (mem_create_status != CUDA_SUCCESS) / (cuMemMap(ptr_, size_, 0, handle_, 0) != CUDA_SUCCESS)</code> |
| <a id="decision-97035b76dd35"></a><code>expected_device</code> | <code>expected_device and x.device != expected_device → 决定真/假分支</code> |
| <a id="decision-233a3beef55d"></a><code>inspectorCudaWrapCleanup</code> | <code>inspectorCudaWrapCleanup() → (!pfn_cuGetErrorString)</code> |
| <a id="decision-35d194947371"></a><code>loadCudaSymbol</code> | <code>loadCudaSymbol("cuGetErrorString")</code> |
| <a id="decision-687bc484c9e6"></a><code>nvrtc.nvrtcGetErrorString</code> | <code>nvrtc.nvrtcGetErrorString(error) → ¬(isinstance(error, driver.CUresult)) ∧ ¬(isinstance(error, runtime.cudaError_t)) ∧ isinstance(error, nvrtc.nvrtcResult) → 返回给调用方</code> |

固定源码示例。[helper_macros.hpp L115-L116](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cutlass/detail/helper_macros.hpp#L115-L116) · [inspector_cudawrap.cc L129-L140](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/plugins/profiler/inspector/inspector_cudawrap.cc#L129-L140)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e27b9b628adf"></a><code>DISPATCH_BOOL</code> | <code>DISPATCH_BOOL(same_schedule_for_all_heads, SAME_SCHEDULER_FOR_ALL_HEADS, &#91;&amp;&#93; { cudaError_t status = BatchPrefillWithPagedKVCacheDispatched&lt; HEAD_DIM_QK, HEAD_DIM_VO, MASK_MODE, USE_SLIDING_WINDOW, SAME_SCHEDULER_FOR_ALL_HEADS, AttentionVariant&gt;(params, enable_pdl, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchPrefillWithPagedKVCacheSM90Run failed with error: " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-f29335546828"></a><code>DISPATCH_BOOL</code> | <code>DISPATCH_BOOL(same_schedule_for_all_heads, SAME_SCHEDULER_FOR_ALL_HEADS, &#91;&amp;&#93; { cudaError_t status = BatchPrefillWithRaggedKVCacheDispatched&lt; HEAD_DIM_QK, HEAD_DIM_VO, MASK_MODE, USE_SLIDING_WINDOW, SAME_SCHEDULER_FOR_ALL_HEADS, AttentionVariant&gt;(params, enable_pdl, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchPrefillWithRaggedKVCacheSM90Run failed with error: " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-394c2ad0f728"></a><code>DISPATCH_CTA_TILE_Q</code> | <code>DISPATCH_CTA_TILE_Q(plan_info.cta_tile_q, CTA_TILE_Q, { status = flashinfer::BatchPrefillWithPagedKVCacheDispatched&lt; CTA_TILE_Q, HEAD_DIM_QK, HEAD_DIM_VO, POS_ENCODING_MODE, /*use_fp16_qk_reduction=*/USE_FP16_QK_REDUCTION, MASK_MODE, AttentionVariant, PagedParams&gt;(params, tmp_v, tmp_s, enable_pdl, stream); })</code> |
| <a id="decision-40d2e14f15f0"></a><code>DISPATCH_CTA_TILE_Q</code> | <code>DISPATCH_CTA_TILE_Q(plan_info.cta_tile_q, CTA_TILE_Q, { status = flashinfer::BatchPrefillWithRaggedKVCacheDispatched&lt; CTA_TILE_Q, HEAD_DIM_QK, HEAD_DIM_VO, POS_ENCODING_MODE, /*use_fp16_qk_reduction=*/USE_FP16_QK_REDUCTION, MASK_MODE, AttentionVariant, RaggedParams&gt;(params, tmp_v, tmp_s, enable_pdl, stream); })</code> |
| <a id="decision-0e62d6e009c8"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream () → at::cuda::getCurrentCUDAStream().stream；(!tile_scheduler_metadata.has_value())</code> |
| <a id="decision-90b922ed9f29"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream().stream () → combine_params = { b, s_q, h_q, d_v, params.lse, params.out, params.stride_lse_b, params.stride_lse_s_q, params.stride_o_b, params.stride_o_s_q, params.stride_o_h_q, params.lse_accum, params.o_accum, params.stride_lse_accum_split, params.stride_lse_accum_s_q, params.stride_o_accum_split, params.stride_o_accum_s_q, params.stride_o_accum_h_q, params.tile_scheduler_metadata_ptr, params.num_splits_ptr, params.num_sm_part</code> |
| <a id="decision-36c614bf04c3"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream().stream () → combine_params = { batch_size, seqlen_q_ori, num_heads_q, head_size_v, params.softmax_lse_ptr, params.o_ptr, num_heads*q_seq_per_hk, num_heads_q, num_heads_q*seqlen_q_ori*head_size_v, num_heads_q*head_size_v, head_size_v, params.softmax_lseaccum_ptr, params.oaccum_ptr, num_heads*q_seq_per_hk, num_heads_q, num_heads_q*seqlen_q_ori*head_size_v, num_heads_q*head_size_v, head_size_v, params.tile_scheduler_metadata_ptr, p</code> |
| <a id="decision-643d37d3a0b9"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream().stream () → get_sched_meta_params = { b, s_q, impl_meta.block_size_topk, impl_meta.fixed_overhead_num_blocks, topk, extra_topk, ku::get_optional_tensor_ptr&lt;int&gt;(topk_length), ku::get_optional_tensor_ptr&lt;int&gt;(extra_topk_length), nullptr, (DecodingSchedMeta*)tile_scheduler_metadata-&gt;data_ptr(), num_splits-&gt;data_ptr&lt;int&gt;(), impl_meta.num_sm_parts, at::cuda::getCurrentCUDAStream().stream() }；(!tile_scheduler_metadata.has_value())</code> |
| <a id="decision-b432274a6bc6"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream().stream () → get_sched_meta_params = { batch_size, seqlen_q_ori, 64, 5, -1, -1, nullptr, nullptr, seqlens_k.data_ptr&lt;int&gt;(), (DecodingSchedMeta*)tile_scheduler_metadata-&gt;data_ptr(), num_splits-&gt;data_ptr&lt;int&gt;(), num_sm_parts, at::cuda::getCurrentCUDAStream().stream() }；(!tile_scheduler_metadata.has_value())</code> |
| <a id="decision-9d1f0d3b727b"></a><code>comm_backend.barrier</code> | <code>comm_backend.barrier() → MNNVLAllReduceFusionWorkspace.__init__</code> <br> <code>comm_backend.barrier() → use_symm_dev_mem → trtllm_create_ipc_workspace_for_all_reduce_fusion</code> |
| <a id="decision-843df6c51c63"></a><code>event.current_stream_wait</code> | <code>event.current_stream_wait() → current_x ∈ x_list ∧ return_recv_hook ∈ (False, True) ∧ dispatch_use_fp8 ∈ (False, True) ∧ round_scale ∈ (False, True) if dispatch_use_fp8 else (False,) ∧ use_ue8m0 ∈ (False, True) if round_scale else (False,) ∧ i ∈ range(num_times % 2 + 1) → test_main</code> |
| <a id="decision-73d072ccf14b"></a><code>event.current_stream_wait</code> | <code>event.current_stream_wait() → current_x ∈ x_list ∧ return_recv_hook ∈ (False, True) ∧ dispatch_use_fp8 ∈ (False, True) ∧ round_scale ∈ (False, True) if dispatch_use_fp8 else (False,) ∧ use_ue8m0 ∈ (False, True) if round_scale else (False,) ∧ zero_copy ∈ (False,) if use_logfmt else (False, True) → test_main</code> |
| <a id="decision-d8a0dc93f2bd"></a><code>isValidSM120MOESpecialisation</code> | <code>isValidSM120MOESpecialisation&lt;T, WeightType&gt;()</code> |
| <a id="decision-093ec7dfd9af"></a><code>is_sm100a_supported</code> | <code>is_sm100a_supported(device) or is_sm110a_supported(device) → 决定真/假分支</code> |
| <a id="decision-e119e6c58fab"></a><code>is_sm12x_supported</code> | <code>is_sm12x_supported(query.device) → is_e4m3 → 决定真/假分支</code> |
| <a id="decision-679d8ea3b05c"></a><code>kda::sm100::run_kda_fwd_intra_sm100</code> | <code>run_kda_fwd_intra_sm100(params, at::cuda::getCurrentCUDAStream())</code> |
| <a id="decision-7e99d9fb78f7"></a><code>kda::sm100::run_kda_fwd_intra_sm100_impl</code> | <code>run_kda_fwd_intra_sm100_impl(params, stream)</code> |
| <a id="decision-93b2e8e13747"></a><code>kda::sm100::run_kda_fwd_recomp_w_u_sm100</code> | <code>run_kda_fwd_recomp_w_u_sm100(params, at::cuda::getCurrentCUDAStream())</code> |
| <a id="decision-fe06d7ddc5e1"></a><code>kda::sm100::run_kda_fwd_recomp_w_u_sm100_impl</code> | <code>run_kda_fwd_recomp_w_u_sm100_impl(params, stream)</code> |
| <a id="decision-0983e828a77e"></a><code>not</code> | <code>not is_sm12x_supported(query.device) → backend == 'xqa' → 决定真/假分支</code> <br> <code>not is_sm12x_supported(query.device) → 决定真/假分支</code> |
| <a id="decision-079fbece2068"></a><code>oneshotAllreduceFusionDispatch</code> | <code>oneshotAllreduceFusionDispatch&lt;c_type&gt;(params) → (use_oneshot)</code> |
| <a id="decision-31c6c12a9aaa"></a><code>sampling::TopKDispatch</code> | <code>TopKDispatch&lt;c_type, int32_t&gt;( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;int32_t*&gt;(output_indices.data_ptr()), static_cast&lt;c_type*&gt;(output_values.data_ptr()), batch_size, static_cast&lt;uint32_t&gt;(top_k), d, row_states_ptr, sorted_output, deterministic, tie_break_mode, stream, dsa_graph_safe)</code> |
| <a id="decision-f6a17ededca5"></a><code>sampling::TopKRaggedTransformDispatch</code> | <code>TopKRaggedTransformDispatch&lt;c_type, int32_t&gt;( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;int32_t*&gt;(output_indices.data_ptr()), static_cast&lt;const int32_t*&gt;(offsets.data_ptr()), static_cast&lt;int32_t*&gt;(lengths.data_ptr()), row_starts_ptr, num_rows, static_cast&lt;uint32_t&gt;(top_k), max_len, row_states_ptr, deterministic, tie_break_mode, stream, dsa_graph_safe)</code> |
| <a id="decision-a582dc4f15ee"></a><code>self._mpicomm.Barrier</code> | <code>self._mpicomm.Barrier() → MPIBackend.barrier</code> |
| <a id="decision-4cd7c949f782"></a><code>sm100_bf16_mega_moe</code> | <code>sm100_bf16_mega_moe(y, l1_acts, l2_acts, l1_weights, l2_weights, cumulative_local_expert_recv_stats, sym_buffer_ptrs, rank_idx, num_max_tokens_per_rank, num_experts_per_rank, num_tokens, num_topk, hidden, intermediate_hidden, activation_clamp, fast_math) → (arch_major == 10)</code> |
| <a id="decision-b79b6da41762"></a><code>sm100_fp8_fp4_mega_moe</code> | <code>sm100_fp8_fp4_mega_moe(y, l1_acts, l1_acts_sf, l2_acts, l2_acts_sf, l1_weights, l2_weights, l1_weights_sf, l2_weights_sf, cumulative_local_expert_recv_stats, sym_buffer_ptrs, rank_idx, num_max_tokens_per_rank, num_experts_per_rank, num_tokens, num_topk, hidden, intermediate_hidden, activation_clamp, fast_math) → (arch_major == 10)</code> |
| <a id="decision-4faa8ebf90ae"></a><code>twoshotAllreduceFusionDispatch</code> | <code>twoshotAllreduceFusionDispatch&lt;c_type&gt;(params) → (use_oneshot)</code> |
| <a id="decision-a563b3eb1017"></a><code>uses_chunked</code> | <code>uses_chunked and is_sm12x_supported(query.device) → 决定真/假分支</code> |
| <a id="decision-4c69274bca24"></a><code>父锁内定义 · 343 个已核配置</code> | <code>BatchDecodeWithPagedKVCacheDispatchedMLA&lt;HEAD_DIM_CKV, HEAD_DIM_KPE, AttentionVariant,</code> <br> <code>BatchDecodeWithPagedKVCacheDispatchedMlaCuteSM80&lt;HEAD_DIM_CKV, HEAD_DIM_KPE,</code> <br> <code>flashinfer::BatchDecodeWithPagedKVCacheDispatched&lt;HEAD_DIM_QK, POS_ENCODING_MODE,</code> <br> <code>flashinfer::SingleDecodeWithKVCacheDispatched&lt;HEAD_DIM_QK, POS_ENCODING_MODE,</code> |

固定源码示例。[dense_decode.h L111-L111](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/api/dense_decode.h#L111-L111) · [tvm_ffi_utils.h L269-L279](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/tvm_ffi_utils.h#L269-L279)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-639cdf3624e7"></a><code>HandleAlgoKnobUserStream</code> | <code>HandleAlgoKnobUserStream(stream=42) → idx</code> |
| <a id="decision-59dcb7c7099c"></a><code>MPI.COMM_WORLD.Barrier</code> | <code>MPI.COMM_WORLD.Barrier() → mpi_barrier</code> |
| <a id="decision-360a7af6f723"></a><code>Stream.from_handle</code> | <code>Stream.from_handle(handle=stream) → ¬(stream is None) ∧ ¬(isinstance(stream, Stream)) ∧ isinstance(stream, int) → 返回给调用方</code> |
| <a id="decision-a2664144aef9"></a><code>_cuda_rt.cudaStreamCreate</code> | <code>_cuda_rt.cudaStreamCreate(ctypes.byref(s)) → cuda_stream_create</code> |
| <a id="decision-c6ed69e15e8e"></a><code>_cuda_rt.cudaStreamSynchronize</code> | <code>_cuda_rt.cudaStreamSynchronize(stream) → cuda_stream_synchronize</code> |
| <a id="decision-09a37023b95d"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream () → at::cuda::getCurrentCUDAStream().stream；(seqlen &gt; 0 &amp;&amp; batch_size &gt; 0)</code> <br> <code>at::cuda::getCurrentCUDAStream () → at::cuda::getCurrentCUDAStream().stream；(total_q &gt; 0 &amp;&amp; (total_k + params.total_knew) &gt; 0 &amp;&amp; num_heads_k &gt; 0)</code> <br> <code>at::cuda::getCurrentCUDAStream () → at::cuda::getCurrentCUDAStream().stream；(total_q &gt; 0 &amp;&amp; total_k &gt; 0 &amp;&amp; num_heads_k &gt; 0)</code> <br> <code>at::cuda::getCurrentCUDAStream () → at::cuda::getCurrentCUDAStream().stream；(use_prepare_varlen)</code> |
| <a id="decision-f1ad0a8c8d2f"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream () → at::cuda::getCurrentCUDAStream().stream；(〈x〉 &gt; 0)；x 取 max_seqlen_k、seqlen_k</code> <br> <code>at::cuda::getCurrentCUDAStream () → at::cuda::getCurrentCUDAStream().〈x〉；x 取 stream、unwrap</code> <br> <code>at::cuda::getCurrentCUDAStream () → cublasLtMatmul</code> <br> <code>at::cuda::getCurrentCUDAStream () → event-&gt;record</code> <br> <code>at::cuda::getCurrentCUDAStream () → stream = at::cuda::getCurrentCUDAStream()</code> |
| <a id="decision-e8fdb165a0d7"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream (〈x〉()) → stream = at::cuda::getCurrentCUDAStream(〈x〉())；x 取 block_logits.get_device、input.get_device、kcache.get_device、logits.get_device、q_fp8.get_device、qflat.get_device、qkv.get_device、x.get_device、x_scale.get_device</code> |
| <a id="decision-3de5a7eadcc8"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream().stream () → params = { b, s_q, h_q, h_kv, d_qk, d_v, sm_scale, sm_scale * LOG_2_E, num_blocks, page_block_size, topk, model_type, (bf16*)q.data_ptr(), (bf16*)kv.data_ptr(), (int*)indices.data_ptr(), ku::get_optional_tensor_ptr&lt;int&gt;(topk_length), ku::get_optional_tensor_ptr&lt;float&gt;(attn_sink), (float*)lse.data_ptr(), (bf16*)out.data_ptr(), extra_num_blocks, extra_page_block_size, extra_topk, ku::get_optional_tensor_ptr&lt;bf16&gt;(extra</code> |
| <a id="decision-dd8164e00db6"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream().stream () → params = { s_q, s_kv, h_q, h_kv, d_qk, d_v, topk, sm_scale, sm_scale * LOG_2_E, (bf16*)q.data_ptr(), (bf16*)kv.data_ptr(), (int*)indices.data_ptr(), ku::get_optional_tensor_ptr&lt;float&gt;(attn_sink), ku::get_optional_tensor_ptr&lt;int&gt;(topk_length), int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)), int64_stride_to_int(kv.stride(0)), int64_stride_to_int(kv.stride(1)), int64_stride_to_int(indices.stride(0)),</code> |
| <a id="decision-8489c6d36853"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream().stream () → stream = at::cuda::getCurrentCUDAStream().stream()</code> <br> <code>at::cuda::getCurrentCUDAStream().stream () → stream = at::cuda::getCurrentCUDAStream().stream()；(seqlen &gt; 0 &amp;&amp; batch_size &gt; 0)</code> <br> <code>at::cuda::getCurrentCUDAStream().stream () → stream = at::cuda::getCurrentCUDAStream().stream()；(total_q &gt; 0 &amp;&amp; (total_k + params.total_knew) &gt; 0 &amp;&amp; num_heads_k &gt; 0)</code> |
| <a id="decision-30fb14e74b57"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream().stream () → stream = at::cuda::getCurrentCUDAStream().stream()；(total_q &gt; 0 &amp;&amp; total_k &gt; 0 &amp;&amp; num_heads_k &gt; 0)</code> <br> <code>at::cuda::getCurrentCUDAStream().stream () → stream = at::cuda::getCurrentCUDAStream().stream()；(use_prepare_varlen)</code> <br> <code>at::cuda::getCurrentCUDAStream().stream () → stream = at::cuda::getCurrentCUDAStream().stream()；(〈x〉 &gt; 0)；x 取 max_seqlen_k、seqlen_k</code> |
| <a id="decision-d8f3f6621b62"></a><code>at::cuda::getCurrentCUDAStream</code> | <code>at::cuda::getCurrentCUDAStream().stream () → 〈x〉 = at::cuda::getCurrentCUDAStream().stream()；x 取 launch_params.stream、params.stream</code> <br> <code>at::cuda::getCurrentCUDAStream().unwrap () → at::cuda::getCurrentCUDAStream().unwrap().wait</code> <br> <code>at::cuda::getCurrentCUDAStream().unwrap().wait (*event)</code> <br> <code>getCurrentCUDAStream() → (n &gt; 0)</code> |
| <a id="decision-57c32282bda6"></a><code>barrier_block</code> | <code>barrier_block&lt;kNumRanks&gt;(barrier_signal_ptrs, rank, timeout_cycles)</code> |
| <a id="decision-77803c6cf4fa"></a><code>bootstrapP2PBarrier</code> | <code>bootstrapP2PBarrier(commState, 〈x〉, rank, nranks, tag) → → 返回状态交由调用者检查；x 取 NULL、ranks</code> |
| <a id="decision-7007ce0b303a"></a><code>comm.Barrier</code> | <code>comm.Barrier() → run_task</code> |
| <a id="decision-4cac95565715"></a><code>comm.barrier</code> | <code>comm.barrier() → _run_mnnvl_ar</code> <br> <code>comm.barrier() → 捕获 Exception ∧ any(all_failures) → _run_mnnvl_ar</code> |
| <a id="decision-0f6b246c2399"></a><code>cp_async_wait</code> | <code>cp_async_wait()</code> <br> <code>cp_async_wait(Int&lt;N&gt;)</code> <br> <code>cp_async_wait&lt;0&gt;()</code> <br> <code>cp_async_wait&lt;0&gt;() → m_block &gt;= m_block_min</code> <br> <code>cp_async_wait&lt;0&gt;() → masking_step &lt; n_masking_steps</code> <br> <code>cp_async_wait&lt;0&gt;() → n_block &gt;= n_block_min</code> <br> <code>cp_async_wait&lt;1&gt;() → (V_in_regs)</code> |
| <a id="decision-6e4b858407ab"></a><code>cp_async_wait</code> | <code>cp_async_wait&lt;N&gt;()</code> |
| <a id="decision-bb057ac53a2d"></a><code>cudaThreadExchangeStreamCaptureMode</code> | <code>cudaThreadExchangeStreamCaptureMode(&amp;mode) → (devShmPtr) / (regRes == cudaSuccess) → regRes</code> <br> <code>cudaThreadExchangeStreamCaptureMode(&amp;mode) → (devShmPtr) → regRes</code> <br> <code>cudaThreadExchangeStreamCaptureMode(&amp;mode) → (devShmPtr) → 返回状态交由调用者检查</code> |
| <a id="decision-0f82c59f120d"></a><code>cuda_stream_synchronize</code> | <code>cuda_stream_synchronize(stream) → cached_mode → main</code> <br> <code>cuda_stream_synchronize(stream) → main</code> |
| <a id="decision-cadc60025e3a"></a><code>cudnn.set_stream</code> | <code>cudnn.set_stream(_cudnn_handle, stream.cuda_stream) → _create_cudnn_handle</code> <br> <code>cudnn.set_stream(handle=_cudnn_handles&#91;key&#93;, stream=stream) → _get_handle</code> |
| <a id="decision-9ec966088f83"></a><code>device.create_stream</code> | <code>device.create_stream(stream) → ¬(stream is None) ∧ ¬(isinstance(stream, Stream)) ∧ ¬(isinstance(stream, int)) → 返回给调用方</code> |
| <a id="decision-53a83015b519"></a><code>driver.cuGreenCtxStreamCreate</code> | <code>driver.cuGreenCtxStreamCreate(green_ctx, driver.CUstream_flags.CU_STREAM_NON_BLOCKING, 0) → split ∈ resources → stream</code> |
| <a id="decision-23bda60ae9ab"></a><code>event.current_stream_wait</code> | <code>event.current_stream_wait() → previous_mode ∈ (False, True) ∧ async_mode ∈ (False, True) ∧ current_x ∈ (x_pure_rand, x, x_e4m3) ∧ with_topk ∈ (False, True) → test_main</code> <br> <code>event.current_stream_wait() → previous_mode ∈ (False, True) ∧ async_mode ∈ (False, True) ∧ current_x ∈ (x_pure_rand, x, x_e4m3) ∧ with_topk ∈ (False, True) ∧ not with_topk → test_main</code> |
| <a id="decision-15a8d43f6b4e"></a><code>flashinfer::trtllm_alltoall::moeAllToAllPrepareIndices</code> | <code>moeAllToAllPrepareIndices( worldInfo, expertParallelInfo, static_cast&lt;int&gt;(maxTokenCountPerRank), static_cast&lt;int*&gt;(gatheredTargetRankIds.data_ptr()), realRankTokenCountCumSumPtr, static_cast&lt;int*&gt;(localGatherIndices.data_ptr()), static_cast&lt;int*&gt;(sendRankCountCumSum.data_ptr()), static_cast&lt;int*&gt;(sendRankLocalIndices.data_ptr()), static_cast&lt;int*&gt;(recvRankCountCumSum.data_ptr()), static_cast&lt;int*&gt;(recvRankLocalIndices.data_ptr()), static_cast&lt;int*&gt;(backwardRecvRankLocalIndices.data_ptr()), stream) → → cudaResult</code> |
| <a id="decision-958f496e6145"></a><code>flashinfer::trtllm_alltoall::moeLocalGather</code> | <code>moeLocalGather( worldInfo, expertParallelInfo, static_cast&lt;int&gt;(maxTokenCountPerRank), localMaxTokenCount, static_cast&lt;int*&gt;(recvRankCumSum.data_ptr()), static_cast&lt;int*&gt;(localGatherIndices.data_ptr()), static_cast&lt;int*&gt;(gatheredExpertIds.data_ptr()), static_cast&lt;float*&gt;(gatheredScales.data_ptr()), static_cast&lt;int*&gt;(localExpertIds.data_ptr()), static_cast&lt;float*&gt;(localScales.data_ptr()), stream)</code> |
| <a id="decision-a20d15ee48d1"></a><code>flashinfer::trtllm_alltoall::moe_prepare::computeCumsum</code> | <code>computeCumsum( static_cast&lt;int*&gt;(sendRankCountCumSum.data_ptr()), static_cast&lt;int*&gt;(recvRankCountCumSum.data_ptr()), epRank, epSize, stream)</code> |
| <a id="decision-b90f5719626b"></a><code>flashinfer::trtllm_alltoall::moe_prepare::moveIndice</code> | <code>moveIndice( static_cast&lt;int*&gt;(sendRankCountCumSum.data_ptr()), static_cast&lt;int*&gt;(recvRankCountCumSum.data_ptr()), static_cast&lt;int*&gt;(sendRankIndices.data_ptr()), static_cast&lt;int*&gt;(gatherSendRankIndices.data_ptr()), static_cast&lt;int*&gt;(backwardRecvRankIndices.data_ptr()), static_cast&lt;int*&gt;(gatherBackwardRecvRankIndices.data_ptr()), static_cast&lt;int*&gt;(recvRankIndices.data_ptr()), static_cast&lt;int*&gt;(gatherRecvRankIndices.data_ptr()), epRank, epSize, maxTokenCountPerRank, stream)</code> |
| <a id="decision-9f4ae9ff456c"></a><code>get_stream_ptr</code> | <code>get_stream_ptr(stream) → root is None → Communicator.reduce</code> <br> <code>get_stream_ptr(stream) → ¬(root is None) → Communicator.reduce</code> |
| <a id="decision-cdf969a07b05"></a><code>logging.StreamHandler</code> | <code>logging.StreamHandler(sys.stdout) → _fa_log_level &gt;= 1 ∧ _default_handler is None → _default_handler</code> |
| <a id="decision-eadb479a3bbd"></a><code>mpi_comm.Barrier</code> | <code>mpi_comm.Barrier() → _ ∈ range(iters) → bench_native</code> <br> <code>mpi_comm.Barrier() → _ ∈ range(warmup) → bench_native</code> <br> <code>mpi_comm.Barrier() → bench_native</code> |
| <a id="decision-6860b6c5538c"></a><code>peer_barrier_ptrs_in.data_ptr</code> | <code>data_ptr() → i &lt; tp_size</code> |
| <a id="decision-5f48fc96b565"></a><code>peer_barrier_ptrs_out.data_ptr</code> | <code>data_ptr() → i &lt; tp_size</code> |
| <a id="decision-ebcf041dd4b8"></a><code>pipeline.producer_get_barrier</code> | <code>producer_get_barrier(state)</code> |
| <a id="decision-19a8e366e469"></a><code>pipeline_.consumer_try_wait</code> | <code>consumer_try_wait(state)</code> |
| <a id="decision-59f51e8c93d0"></a><code>pipeline_.producer_get_barrier</code> | <code>producer_get_barrier(state)</code> |
| <a id="decision-38ddfac9af85"></a><code>pipelines_&#91;i&#93;-&gt;producer_tail</code> | <code>producer_tail(states&#91;i&#93;) → i &lt; NumPipelines</code> |
| <a id="decision-206c7c26f13f"></a><code>runtime.cudaStreamBeginCapture</code> | <code>runtime.cudaStreamBeginCapture(self.stream, runtime.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal) → err</code> |
| <a id="decision-51cf652cb2d4"></a><code>runtime.cudaStreamDestroy</code> | <code>runtime.cudaStreamDestroy(self.stream) → self.stream is not None → err</code> |
| <a id="decision-6e3289c4650a"></a><code>runtime.cudaStreamEndCapture</code> | <code>runtime.cudaStreamEndCapture(self.stream) → (err, self.graph)</code> |
| <a id="decision-9e12f76a6132"></a><code>runtime.cudaStreamSynchronize</code> | <code>runtime.cudaStreamSynchronize(self.stream) → err</code> |
| <a id="decision-d1760cbf5cd7"></a><code>self.comm.barrier</code> | <code>self.comm.barrier() → i ∈ range(self.size) → PosixFDHandleExchanger.allgather</code> <br> <code>self.comm.barrier() → self.rank == root ∧ p ∈ range(1, self.size) → PosixFDHandleExchanger.broadcast</code> <br> <code>self.comm.barrier() → ¬(self.rank == root) ∧ _ ∈ range(self.rank) → PosixFDHandleExchanger.broadcast</code> <br> <code>self.comm.barrier() → ¬(self.rank == root) ∧ _ ∈ range(self.size - self.rank - 1) → PosixFDHandleExchanger.broadcast</code> |
| <a id="decision-82f74686df37"></a><code>self.event.current_stream_wait</code> | <code>self.event.current_stream_wait() → EventOverlap.current_stream_wait</code> <br> <code>self.event.current_stream_wait() → self.event is not None → EventOverlap.__exit__</code> |
| <a id="decision-19388bb39a92"></a><code>stream.__cuda_stream__</code> | <code>stream.__cuda_stream__() → ¬(stream is None) ∧ ¬(isinstance(stream, int)) ∧ ¬(isinstance(stream, Stream)) → 返回给调用方</code> |
| <a id="decision-9c4574c5270b"></a><code>stream.flush</code> | <code>stream.flush() → _send</code> |
| <a id="decision-30627ded18cb"></a><code>stream.read</code> | <code>stream.read(4) → header</code> |
| <a id="decision-8292c63032a8"></a><code>stream.write</code> | <code>stream.write(struct.pack('&lt;I', len(data))) → _send</code> |
| <a id="decision-6742127331db"></a><code>sync_check_cuda_error</code> | <code>sync_check_cuda_error(stream)</code> <br> <code>sync_check_cuda_error(stream) → (args.do_finalize)</code> |

固定源码示例。[event.hpp L46-L46](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/examples/device/ep/csrc/event.hpp#L46-L46) · [flash_api.cpp L498-L498](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/flash_api.cpp#L498-L498)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-19157ab036d8"></a><code>CHECK_CUDA</code> | <code>CHECK_CUDA(cuLibraryUnload(lib_)) → (lib_ != nullptr)</code> <br> <code>CHECK_CUDA(mat1)</code> <br> <code>CHECK_CUDA(mat2)</code> |
| <a id="decision-8f063e266535"></a><code>CUTE_NAMED_BINARY_OP</code> | <code>CUTE_NAMED_BINARY_OP(max_fn, cute::max)</code> <br> <code>CUTE_NAMED_BINARY_OP(min_fn, cute::min)</code> |
| <a id="decision-6b2578bdaac6"></a><code>CUTE_NAMED_UNARY_OP</code> | <code>CUTE_NAMED_UNARY_OP(conjugate, cute::conj)</code> |
| <a id="decision-06ca7e89b7c5"></a><code>CUTE_RIGHT_UNARY_OP</code> | <code>CUTE_RIGHT_UNARY_OP(post_decrement, --)</code> <br> <code>CUTE_RIGHT_UNARY_OP(post_increment, ++)</code> |
| <a id="decision-2060460a41bd"></a><code>__match_any_sync</code> | <code>__match_any_sync(grpMask, x) → match</code> |
| <a id="decision-ebee238acd0e"></a><code>alpha</code> | <code>alpha is not None and alpha.device != a.device → 决定真/假分支</code> |
| <a id="decision-5eca565b9f25"></a><code>at::cuda::detail::getDefaultCUDAGenerator</code> | <code>at::cuda::detail::getDefaultCUDAGenerator () → at::get_generator_or_default&lt;at::CUDAGeneratorImpl&gt;</code> <br> <code>at::cuda::detail::getDefaultCUDAGenerator () → at::get_generator_or_default&lt;at::CUDAGeneratorImpl&gt;；(p_dropout &gt; 0.0)</code> |
| <a id="decision-763da27fadca"></a><code>at::cuda::getCurrentDeviceProperties</code> | <code>at::cuda::getCurrentDeviceProperties () → at::cuda::getCurrentDeviceProperties()-&gt;〈x〉；x 取 major、minor、multiProcessorCount</code> <br> <code>at::cuda::getCurrentDeviceProperties () → 〈x〉 = at::cuda::getCurrentDeviceProperties()；x 取 device_prop、dprops、launch_params.props</code> |
| <a id="decision-2576ea42b4bc"></a><code>attn_mask.device</code> | <code>attn_mask.device != query.device → 决定真/假分支</code> |
| <a id="decision-a140bed277b1"></a><code>block_tables.device</code> | <code>block_tables.device != query.device → 决定真/假分支</code> |
| <a id="decision-cbf8b27caf13"></a><code>buffer.device_id</code> | <code>buffer.device_id != self.device.device_id → 决定真/假分支</code> |
| <a id="decision-1df9dcbc69f7"></a><code>cnt.device</code> | <code>cnt.device != idx.device → 决定真/假分支</code> |
| <a id="decision-cddda30e975c"></a><code>command.source_archives</code> | <code>command.source_archives and (not self.source_archives) → 决定真/假分支</code> <br> <code>command.source_archives and key is None → 决定真/假分支</code> <br> <code>command.source_archives → command.submission is None → 决定真/假分支</code> |
| <a id="decision-0e99ede7973a"></a><code>cudaDriverGetVersion</code> | <code>cudaDriverGetVersion(&amp;cudaDriverVersion) → (cudaDriverVersion == -1)</code> <br> <code>cudaDriverGetVersion(&amp;cudaDriverVersion) → (cudaDriverVersion == -1) → rasClientRunInit</code> |
| <a id="decision-0981cd667f58"></a><code>cudaHostGetDevicePointer</code> | <code>cudaHostGetDevicePointer(&amp;dptr, (void*)hptr, 0) → (devShmPtr) / (regRes == cudaSuccess) → regRes</code> <br> <code>cudaHostGetDevicePointer(&amp;dptr, (void*)hptr, 0) → (devShmPtr) → 返回状态交由调用者检查</code> |
| <a id="decision-ca24d87048ed"></a><code>cudaRuntimeGetVersion</code> | <code>cudaRuntimeGetVersion(&amp;cudaRuntimeVersion) → (cudaRuntimeVersion == -1)</code> <br> <code>cudaRuntimeGetVersion(&amp;cudaRuntimeVersion) → (cudaRuntimeVersion == -1) → rasClientRunInit</code> |
| <a id="decision-1068a50a61bb"></a><code>cudart</code> | <code>cudart == 0 and arch == 0 → 决定真/假分支</code> |
| <a id="decision-a62adb9754af"></a><code>cum_seq_lens_q.device</code> | <code>cum_seq_lens_q.device != query.device → is_varlen_q → 决定真/假分支</code> |
| <a id="decision-90379c8f2b83"></a><code>device</code> | <code>device is None → 决定真/假分支</code> |
| <a id="decision-9545fe8b7658"></a><code>device.type</code> | <code>device.type != 'cuda' → 决定真/假分支</code> <br> <code>device.type == 'cuda' → 决定真/假分支</code> |
| <a id="decision-253b3dbe9fed"></a><code>device_arch</code> | <code>device_arch != 80 → 决定真/假分支</code> |
| <a id="decision-6014dc47f5da"></a><code>device_capacity</code> | <code>device_capacity in _hw_descriptors → 决定真/假分支</code> |
| <a id="decision-5c6ed91b434c"></a><code>embedded_device_failure</code> | <code>embedded_device_failure(job) → 决定真/假分支</code> |
| <a id="decision-0c6f7e81a3f1"></a><code>end.synchronize</code> | <code>end.synchronize() → _ ∈ range(repeats) → benchmark</code> |
| <a id="decision-35bb9d74ab8c"></a><code>full_cnt</code> | <code>full_cnt is not None and mask_cnt.device != full_cnt.device → 决定真/假分支</code> |
| <a id="decision-ec48df2b17c4"></a><code>get_cuda_data_type</code> | <code>get_cuda_data_type&lt;AT&gt;()</code> <br> <code>get_cuda_data_type&lt;BT&gt;()</code> <br> <code>get_cuda_data_type&lt;DT&gt;()</code> |
| <a id="decision-11e1e1de77a7"></a><code>get_cuda_symbol</code> | <code>get_cuda_symbol("cuCtxGetCurrent")</code> <br> <code>get_cuda_symbol("cuDeviceGetAttribute")</code> <br> <code>get_cuda_symbol("cuPointerSetAttribute")</code> |
| <a id="decision-e12db089be88"></a><code>get_mma_kind</code> | <code>get_mma_kind() → (get_mma_kind() == MmaKind::BF16)</code> |
| <a id="decision-b54dd7f4573f"></a><code>global_scaling_factor.device</code> | <code>global_scaling_factor.device != device → global_scaling_factor is not None → 决定真/假分支</code> |
| <a id="decision-35de6329e709"></a><code>growCollectivePool</code> | <code>growCollectivePool() → (g_eventPool.collFreeList == nullptr) → res</code> |
| <a id="decision-e2c789026f23"></a><code>indices.device</code> | <code>indices.device != device → 决定真/假分支</code> |
| <a id="decision-7ed7a91d1b8c"></a><code>init_cuda_wrapper</code> | <code>init_cuda_wrapper() → (init_cuda_wrapper() != 0)</code> |
| <a id="decision-b0bf6b83b6b7"></a><code>input.device.type</code> | <code>input.device.type != 'cuda' → 决定真/假分支</code> |
| <a id="decision-1a67bed8d4b0"></a><code>inspectorCudaWrapCleanup</code> | <code>inspectorCudaWrapCleanup() → (!pfn_cuDeviceGet)</code> <br> <code>inspectorCudaWrapCleanup() → (!pfn_cuDeviceGetUuid)</code> |
| <a id="decision-77c43717ba6c"></a><code>isValidBlackwellMOESpecialisation</code> | <code>isValidBlackwellMOESpecialisation&lt;T, WeightType, EpilogueTag, Fusion&gt;()</code> |
| <a id="decision-9f3bca54b602"></a><code>isValidHopperMOESpecialisation</code> | <code>isValidHopperMOESpecialisation&lt;T, WeightType, EpilogueTag, Fusion&gt;()</code> |
| <a id="decision-8654218f2298"></a><code>kv_cache.device</code> | <code>kv_cache.device != query.device → 决定真/假分支</code> |
| <a id="decision-30d806c3f83d"></a><code>len</code> | <code>len(supported_cuda_archs) == 0 → 决定真/假分支</code> |
| <a id="decision-270d6873a45f"></a><code>lens.device</code> | <code>lens.device != device → 决定真/假分支</code> |
| <a id="decision-a8befd0e45d8"></a><code>loadCudaSymbol</code> | <code>loadCudaSymbol("cuDeviceGet")</code> <br> <code>loadCudaSymbol("cuDeviceGetUuid")</code> |
| <a id="decision-6f67d2bbb346"></a><code>logical_device</code> | <code>logical_device &lt; len(visible_devices) → parent_visible is not None → 决定真/假分支</code> |
| <a id="decision-b234eacdd74d"></a><code>mask.device</code> | <code>mask.device != a.device → 决定真/假分支</code> |
| <a id="decision-9fc693f8b19c"></a><code>maybe_seed_arr.device</code> | <code>maybe_seed_arr.device != device → maybe_seed_arr is not None → 决定真/假分支</code> |
| <a id="decision-dbbbc4560920"></a><code>mma_bf16_m16n8k16</code> | <code>mma_bf16_m16n8k16(qr.a&#91;ks&#93;&#91;0&#93;, qr.a&#91;ks&#93;&#91;1&#93;, qr.a&#91;ks&#93;&#91;2&#93;, qr.a&#91;ks&#93;&#91;3&#93;, pf.b&#91;ks&#93;&#91;0&#93;, pf.b&#91;ks&#93;&#91;1&#93;, ra&#91;0&#93;, ra&#91;1&#93;, ra&#91;2&#93;, ra&#91;3&#93;) → ks &lt; N_ROPE_CHUNKS → r</code> |
| <a id="decision-4561f65fdffc"></a><code>norm_out.device</code> | <code>norm_out.device != device → ¬(norm_out is None) → 决定真/假分支</code> |
| <a id="decision-07b1bd2eb233"></a><code>not</code> | <code>not command.source_archives → 决定真/假分支</code> <br> <code>not mask.is_cuda → 决定真/假分支</code> |
| <a id="decision-f4249e7b20ea"></a><code>nvrtcGetProgramLog</code> | <code>nvrtcGetProgramLog(program, compilation_log.data()) → (get_env&lt;int&gt;("DG_JIT_DEBUG", 0) or compile_result != NVRTC_SUCCESS) / (log_size &gt; 1) → 返回状态交由调用者检查</code> |
| <a id="decision-aed3e97ab563"></a><code>out.device</code> | <code>out.device != a.device → out is not None → 决定真/假分支</code> <br> <code>out.device != input.device → 决定真/假分支</code> |
| <a id="decision-fdd158ea207a"></a><code>out_lse.device</code> | <code>out_lse.device != self._device → out_lse is not None → 决定真/假分支</code> |
| <a id="decision-f61f94768d58"></a><code>preview_command</code> | <code>preview_command(command, execution_capabilities=bound.capabilities) → args.dry_run and (not health) → 决定真/假分支</code> |
| <a id="decision-ebda8598ca8c"></a><code>q.device.type</code> | <code>q.device.type != 'cuda' → 决定真/假分支</code> |
| <a id="decision-f3bbd102a309"></a><code>residual_out.device</code> | <code>residual_out.device != device → ¬(residual_out is None) → 决定真/假分支</code> |
| <a id="decision-5d6999673004"></a><code>s.synchronize</code> | <code>s.synchronize() → capture_graph</code> |
| <a id="decision-1f227d7d9283"></a><code>segment.kv_cache.device</code> | <code>segment.kv_cache.device != device → (i, segment) ∈ enumerate(sparse_mla_segments) ∧ i &gt; 0 → 决定真/假分支</code> |
| <a id="decision-4d1c04b85bfa"></a><code>seq_lens.device</code> | <code>seq_lens.device != device → 决定真/假分支</code> |
| <a id="decision-cfde4251b1ec"></a><code>sparse_indices.device</code> | <code>sparse_indices.device != query.device → 决定真/假分支</code> |
| <a id="decision-21dda04a9964"></a><code>topk_lens.device</code> | <code>topk_lens.device != device → 决定真/假分支</code> |
| <a id="decision-89e9e0088d84"></a><code>weight.device</code> | <code>weight.device != input.device → 决定真/假分支</code> |
| <a id="decision-9f97e7df448a"></a><code>x_in.device</code> | <code>x_in.device != handler.device → 决定真/假分支</code> |
| <a id="decision-21b1ce48a2c0"></a><code>x_out.device</code> | <code>x_out.device != x_in.device → x_out is not None → 决定真/假分支</code> |

固定源码示例。[doca_verbs_cuda_wrapper.cpp L58-L65](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/transport/net_ib/gdaki/doca-gpunetio/src/doca_verbs_cuda_wrapper.cpp#L58-L65) · [bmm_fp8.cuh L128-L140](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/gemm/bmm_fp8.cuh#L128-L140)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-cd4f294e46cf"></a><code>cp_async_wait</code> | <code>cp_async_wait&lt;0&gt;() → (SharedMemoryClear == SharedMemoryClearOption::kZfill)</code> |
| <a id="decision-d0ef48b8762f"></a><code>cuMemMap</code> | <code>cuMemMap(ptr, aligned_bytes, 0, handle, 0) → → 返回状态交由调用者检查</code> |
| <a id="decision-ced95d5e7de6"></a><code>cuda.cuCtxSynchronize</code> | <code>cuda.cuCtxSynchronize() → SymmDeviceMemory._allocate_unicast_buffers</code> |
| <a id="decision-69cfd0e9c9b4"></a><code>cudaHostRegister</code> | <code>cudaHostRegister((void*)hptr, realShmSize, cudaHostRegisterPortable &#124; cudaHostRegisterMapped) → (devShmPtr) / (regRes == cudaSuccess) → regRes</code> <br> <code>cudaHostRegister((void*)hptr, realShmSize, cudaHostRegisterPortable &#124; cudaHostRegisterMapped) → (devShmPtr) → 返回状态交由调用者检查</code> |
| <a id="decision-8fb8925bb30b"></a><code>cudaHostUnregister</code> | <code>cudaHostUnregister(handle-&gt;shmPtr) → (handle) / (handle-&gt;shmPtr) / (handle-&gt;devShmPtr) → 返回状态交由调用者检查</code> |
| <a id="decision-34f7b739f4c3"></a><code>flashinfer::bmm_fp8::bmm_fp8_run_with_algo</code> | <code>bmm_fp8_run_with_algo&lt;b_type, a_type, d_type&gt;( workspace_buffer.data_ptr(), workspace_buffer.numel() * get_element_size(workspace_buffer), static_cast&lt;b_type*&gt;(B.data_ptr()), static_cast&lt;a_type*&gt;(A.data_ptr()), static_cast&lt;d_type*&gt;(D.data_ptr()), batch_size, n, m, k, static_cast&lt;float*&gt;(B_scale.data_ptr()), static_cast&lt;float*&gt;(A_scale.data_ptr()), lt_handle, stream, algo_buffer.data_ptr(), static_cast&lt;int&gt;(algo_idx))</code> |
| <a id="decision-d02cdce9d37e"></a><code>flashinfer::bmm_fp8::get_fp8_algorithms</code> | <code>get_fp8_algorithms&lt;b_type, a_type, d_type&gt;( batch_size, n, m, k, static_cast&lt;float*&gt;(B_scale.data_ptr()), static_cast&lt;float*&gt;(A_scale.data_ptr()), workspace_buffer.numel() * get_element_size(workspace_buffer), lt_handle, algo_buffer.data_ptr(), max_algos)</code> |
| <a id="decision-11a4bb499c6d"></a><code>flashinfer::trtllm_alltoall::getMoeCommWorkspaceSize</code> | <code>getMoeCommWorkspaceSize(epSize32) → → 返回给调用者</code> |
| <a id="decision-b89c948ebb4d"></a><code>flashinfer::trtllm_alltoall::moe_prepare::allToAllMetadata</code> | <code>allToAllMetadata( static_cast&lt;int*&gt;(expertsIds.data_ptr()), static_cast&lt;int*&gt;(preparedLocalExpertIds.data_ptr()), scalesPtr, preparedLocalScalesPtr, localExpertStaticsPtr, gatheredExpertStaticsPtr, workspace, static_cast&lt;int*&gt;(sendRankCountCumSum.data_ptr()), static_cast&lt;int*&gt;(sendRankIndices.data_ptr()), static_cast&lt;int*&gt;(recvRankCountCumSum.data_ptr()), static_cast&lt;int*&gt;(recvRankIndices.data_ptr()), tokenCount, maxTokenCountPerRank, topK, expertCount, slotCount, epRank, epSize, stream)</code> |
| <a id="decision-b78bc0f6255b"></a><code>flashinfer::trtllm_alltoall::moe_prepare::computeCountAndIndice</code> | <code>computeCountAndIndice( static_cast&lt;int*&gt;(expertsIds.data_ptr()), static_cast&lt;int*&gt;(sendRankCountCumSum.data_ptr()), static_cast&lt;int*&gt;(recvRankCountCumSum.data_ptr()), static_cast&lt;int*&gt;(sendRankIndices.data_ptr()), static_cast&lt;int*&gt;(backwardRecvRankIndices.data_ptr()), static_cast&lt;int*&gt;(recvRankIndices.data_ptr()), workspace, tokenCount, maxTokenCountPerRank, topK, slotCount, epRank, epSize, stream)</code> |
| <a id="decision-fae3ff39941a"></a><code>flashinfer::trtllm_alltoall::moe_prepare::getMoePrepareWorkspaceSize</code> | <code>getMoePrepareWorkspaceSize(epSize32) → → 返回给调用者</code> |
| <a id="decision-2b26b92981ff"></a><code>fwd_epilogue_t2r_kk</code> | <code>fwd_epilogue_t2r_kk&lt;TileT, UseTF32Inverse, RoundingTF32&gt;( tmem_qk_addr, idx_in_warpgroup, sub_seq_len, beta_row, sKK) → (idx_in_warpgroup &lt; 64)</code> |
| <a id="decision-1df4b8d93d8a"></a><code>fwd_epilogue_t2r_qk</code> | <code>fwd_epilogue_t2r_qk&lt;TileT&gt;(tmem_qk_addr, idx_in_warpgroup, sub_seq_len, scale, qk_out_base) → (idx_in_warpgroup &lt; 64)</code> |
| <a id="decision-2fe96c212452"></a><code>get_barrier_workspace_size</code> | <code>get_barrier_workspace_size(〈x〉, mma_warp_groups, barrier_bits) → !defined(__CUDACC_RTC__)；(decomposition_mode == DecompositionMode::DataParallel) / (decomposition_mode == DecompositionMode::SplitK &#124;&#124; (decomposition_mode == DecompositionMode::Heuristic &amp;&amp; splits &gt; 1)) → barrier_workspace_size；x 取 output_tiles、sk_tiles</code> |
| <a id="decision-4b29c5db3df3"></a><code>get_cuda_symbol</code> | <code>get_cuda_symbol("cuMemGetHandleForAddressRange")</code> |
| <a id="decision-8348934bc504"></a><code>get_smem_size</code> | <code>get_smem_size(num_stages, shape_k, best_block_m, best_block_n, 128, swap_ab) → → smem_size</code> |
| <a id="decision-bbec24f4fee2"></a><code>mmap</code> | <code>mmap(NULL, realShmSize, PROT_READ &#124; PROT_WRITE, MAP_SHARED, fd, 0)</code> |
| <a id="decision-30b9e9b755e5"></a><code>moe_reduction_device_num_experts</code> | <code>moe_reduction_device_num_experts is None → isinstance(workspace, TRTLLMAllReduceFusionWorkspace) ∧ pattern == AllReduceFusionPattern.kMoEReductionARResidualRMSNorm → 决定真/假分支</code> |
| <a id="decision-22ecc54aafd8"></a><code>runMla</code> | <code>runMla&lt;CutlassIn, CutlassOut&gt;( workspace.data_ptr(), out.data_ptr(), lse.data_ptr(), q_nope_pe.data_ptr(), ckv_kpe_cache.data_ptr(), kv_lens.data_ptr(), page_table.data_ptr(), batches, page_count_per_seq, page_count_total, page_size, device_index, stream, inv_o_scale)</code> |
| <a id="decision-f0f96b3a273d"></a><code>self.research.synchronize_shared_queue</code> | <code>self.research.synchronize_shared_queue(list(history.shared_queue), origin=self.origin) → SupervisorJournalService._sync_research</code> |
| <a id="decision-d7e69790d880"></a><code>workspace_buffer.device</code> | <code>workspace_buffer.device != query.device → 决定真/假分支</code> |

固定源码示例。[tile_scheduler_params.h L928-L932](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cutlass/gemm/kernel/tile_scheduler_params.h#L928-L932) · [linux.cc L679](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/os/linux.cc#L679)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-ab920a6741f8"></a><code>CUTLASS_ASSERT</code> | <code>CUTLASS_ASSERT(desc.advance_rank == 0 &#124;&#124; desc.advance_rank == 1)</code> <br> <code>CUTLASS_ASSERT(threadblock_output_shape.column() != 0) → (threadblock_output_shape.row() != 0 &amp;&amp; threadblock_output_shape.column() !=0 )</code> <br> <code>CUTLASS_ASSERT(threadblock_output_shape.row() != 0) → (threadblock_output_shape.row() != 0 &amp;&amp; threadblock_output_shape.column() !=0 )</code> |
| <a id="decision-7e1b60efa92b"></a><code>KU_ASSERT</code> | <code>KU_ASSERT(dim &gt;= 1)</code> |
| <a id="decision-5deeab217c78"></a><code>PTHREADCHECK</code> | <code>PTHREADCHECK(pthread_attr_destroy(&amp;attr), "pthread_attr_destroy") → → 返回状态交由调用者检查</code> <br> <code>PTHREADCHECK(pthread_attr_getstacksize(&amp;attr, &amp;stackSize), "pthread_attr_getstacksize") → → 返回状态交由调用者检查</code> <br> <code>PTHREADCHECK(pthread_attr_init(&amp;attr), "pthread_attr_init") → → 返回状态交由调用者检查</code> <br> <code>PTHREADCHECK(pthread_attr_setstacksize(&amp;attr, SAFE_STACK_SIZE), "pthread_attr_setstacksize") → (stackSize &lt; SAFE_STACK_SIZE) → 返回状态交由调用者检查</code> |
| <a id="decision-8fa1c15cc06b"></a><code>PTHREADCHECK</code> | <code>PTHREADCHECK(pthread_setattr_default_np(&amp;attr), "pthread_setattr_default_np") → (stackSize &lt; SAFE_STACK_SIZE) → 返回状态交由调用者检查</code> |
| <a id="decision-4fb67328d0cc"></a><code>artifact.layout.framework</code> | <code>artifact.layout.framework == 'cuda' → 决定真/假分支</code> |
| <a id="decision-63c7a5a585c7"></a><code>canonical_warp_idx_sync</code> | <code>canonical_warp_idx_sync() → → warp_id</code> |
| <a id="decision-a5a5550e6b52"></a><code>const_expr</code> | <code>const_expr(cute.rank(mQ.shape&#91;0&#93;) == 1) → ¬(const_expr(not ragged)) → 决定真/假分支</code> |
| <a id="decision-fbd493b25c56"></a><code>dumper-&gt;startThread</code> | <code>startThread() → (dumpdir != nullptr)</code> |
| <a id="decision-23bf127b261d"></a><code>gamma.value</code> | <code>size(0) → (rmsnorm_fusion)</code> <br> <code>size(0) → (rmsnorm_fusion) → 返回状态交由调用者检查</code> |
| <a id="decision-6fa0b2884c64"></a><code>ku::tcgen05_after_thread_sync</code> | <code>tcgen05_after_thread_sync()</code> |
| <a id="decision-56e4e6836af3"></a><code>ku::tcgen05_before_thread_sync</code> | <code>tcgen05_before_thread_sync()</code> |
| <a id="decision-ab9ee62588bf"></a><code>kv_lora_rank</code> | <code>kv_lora_rank != 512 or qk_rope_head_dim != 64 or query.size(-1) != 576 → 决定真/假分支</code> |
| <a id="decision-879e4d772b99"></a><code>make_OutputTileThreadMapDesc</code> | <code>make_OutputTileThreadMapDesc&lt;ThreadMap&gt;()</code> |
| <a id="decision-8f86be341668"></a><code>maybe_offset_arr.device</code> | <code>maybe_offset_arr.device != device → maybe_offset_arr is not None → 决定真/假分支</code> |
| <a id="decision-4cd5f1a53b31"></a><code>not</code> | <code>not is_cuda_tile_available() → 决定真/假分支</code> |
| <a id="decision-4e1dbd2bc373"></a><code>rail_manager.getRail</code> | <code>setProgressThreadEnabled(true) → (progress_thread_enabled_) / i &lt; rail_manager.getNumRails()</code> |
| <a id="decision-64633bd65caf"></a><code>sf_out.device</code> | <code>sf_out.device != device → expected_sf_shape is not None ∧ ¬(sf_out is None) → 决定真/假分支</code> |

固定源码示例。[checks.h L89-L96](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/include/checks.h#L89-L96) · [helper_macros.hpp L115-L116](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cutlass/detail/helper_macros.hpp#L115-L116)

<a id="decide-values"></a>

## 输入怎样改变输出、偏移或容量

先选生效的入口和分支，再用这一行的式子换算返回值、容量或索引。涉及元素、字节、tile 和线程的量各按所写操作数计算。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-12c54d0d3f09"></a><code>device_arch != &lt;literal&gt;</code> | <code>device_arch != '90' → use_deepseek_fp8_block_scale；raise NotImplementedError('FP8 block scaling not yet implemented for Blackwell.')</code> |

固定源码示例。[core.py L993](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/core.py#L993)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-411865aec447"></a><code>_patched_load_cuda_library(self)</code> | <code>_patched_load_cuda_library(self) → &#91;cuda_runtime.cudaLibrary_t(〈x〉)&#93;；若 not result 则 _original_load_cuda_library(self)；若 err != cuda_runtime.cudaError_t.cudaSuccess 则 _original_load_cuda_library(self)；若 捕获 Exception 则 _original_load_cuda_library(self)；若 dev ∈ range(self.num_devices) ∧ err_val.value != 0 则 _original_load_cuda_library(self)；x 取 lib_handle.value、lib_ptr.value</code> |
| <a id="decision-260cbb18a244"></a><code>cudaGetErrorName</code> | <code>buffer.data(), "CUDA Error: %s, Code: %d at %s:%d\n", cudaGetErrorName(err), err, __FILE__, __LINE__);（CUDA_CHECK） → 将已有错误码转为对应库的诊断文字，不创建错误或同步 GPU。</code> |
| <a id="decision-3d69aa25c6c3"></a><code>not device.startswith(&lt;literal&gt;) or &lt;literal&gt; in PurePosixPath(device).parts</code> | <code>not device.startswith('/dev/') or '..' in PurePosixPath(device).parts → device ∈ assignment&#91;'devices'&#93;；raise ValueError('invalid GPU device path')</code> |
| <a id="decision-673aed16d834"></a><code>not hasattr(cudnn, &lt;literal&gt;)</code> | <code>not hasattr(cudnn, 'moe_grouped_matmul_mode') → raise RuntimeError(f'cuDNN {feature} requires a frontend exposing `cudnn.moe_grouped_matmul_mode`, but it is missing from the installed `cudnn` Python package. Upgrade with: pip install -U nvidia-cudnn-frontend')</code> |
| <a id="decision-d6b4f9aee983"></a><code>nvrtcGetErrorString</code> | <code>std::cerr &lt;&lt; "NVRTC error: " &lt;&lt; nvrtcGetErrorString(result) &lt;&lt; std::endl;（CHECK_NVRTC） → 将已有错误码转为对应库的诊断文字，不创建错误或同步 GPU。</code> |
| <a id="decision-5bd31c8bced9"></a><code>research_synchronization not in {&lt;literal&gt;, &lt;literal&gt;, &lt;literal&gt;}</code> | <code>research_synchronization not in {'independent', 'synchronous', 'asynchronous'} → raise ValueError('Invalid research synchronization mode')</code> |
| <a id="decision-cbe2a9d32fc0"></a><code>self.research_synchronization not in {&lt;literal&gt;, &lt;literal&gt;, &lt;literal&gt;}</code> | <code>self.research_synchronization not in {'independent', 'synchronous', 'asynchronous'} → raise ValueError('Runtime research_synchronization must be independent, synchronous, or asynchronous')</code> |

固定源码示例。[cute_dsl_ptxas.py L81-L129](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/cute_dsl_ptxas.py#L81-L129) · [cute_dsl_ptxas.py L167-L217](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/dsl/cute_dsl_ptxas.py#L167-L217)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d2f64c26c005"></a><code>not hasattr(common_check, &lt;literal&gt;)</code> | <code>not hasattr(common_check, 'is_compute_capability_supported') → not has_backend_choices()；raise ValueError(f'Invalid is_compute_capability_supported call: {common_check.__name__} does not have is_compute_capability_supported decorator')</code> |

固定源码示例。[utils.py L1114](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/utils.py#L1114)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-686d938590f5"></a><code>warpgroup_commit_batch</code> | <code>warpgroup_commit_batch() → 调用</code> <br> <code>warpgroup_commit_batch() → 调用 CUTE_INVALID_CONTROL_PATH</code> |

固定源码示例。[wgmma.cuh L11-L13](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/ptx/wgmma.cuh#L11-L13) · [fp8_blockscale_mma_utils.cuh L481-L487](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/fp8_blockscale_gemm/fp8_blockscale_mma_utils.cuh#L481-L487)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-210626956ed8"></a><code>--kind &#124; --mode &#124; --no-sync</code> | <code>python3 tools/sandbox.py --kind evaluate --mode correctness_only --no-sync → 作者调用/选项范例</code> |
| <a id="decision-2575f2190f3e"></a><code>--no-sync</code> | <code>duplicates. --no-sync disables artifact synchronization; it does not make the Runtime client return early. → 作者调用/选项范例</code> |
| <a id="decision-936562590476"></a><code>__init__(self,fn,arg_names,configs,key,reset_to_zero,restore_value,pre_hook,post_hook,prune_configs_by,warmup,rep,use_cuda_graph,d</code> | <code>__init__(self, fn, arg_names, configs, key, reset_to_zero, restore_value, pre_hook=None, post_hook=None, prune_configs_by: Optional&#91;Dict&#93;=None, warmup=None, rep=None, use_cuda_graph=False, do_bench=None, cache_results=False) → 若 warmup is not None or rep is not None or use_cuda_graph 则 None；若 warmup is not None or rep is not None or use_cuda_graph ∧ use_cuda_graph 则 None</code> |
| <a id="decision-cb796c6340a2"></a><code>_find_cuda_home()</code> | <code>_find_cuda_home() → cuda_home</code> |
| <a id="decision-764efdc0b840"></a><code>autotune(configs,key,prune_configs_by,reset_to_zero,restore_value,pre_hook,post_hook,warmup,rep,use_cuda_graph,do_bench,cache_resu</code> | <code>autotune(configs, key, prune_configs_by=None, reset_to_zero=None, restore_value=None, pre_hook=None, post_hook=None, warmup=None, rep=None, use_cuda_graph=False, do_bench=None, cache_results=False) → decorator</code> |
| <a id="decision-4f8986192c13"></a><code>build_cflags(common_cflags,extra_cflags)</code> | <code>build_cflags(common_cflags: List&#91;str&#93;, extra_cflags: Optional&#91;List&#91;str&#93;&#93;=None) → cflags</code> |
| <a id="decision-90aeabc29835"></a><code>build_common_cflags(cuda_home,extra_include_dirs)</code> | <code>build_common_cflags(cuda_home: str, extra_include_dirs: Optional&#91;List&#91;Path&#93;&#93;=None) → common_cflags</code> |
| <a id="decision-d4e475c15f4e"></a><code>build_cuda_cflags(common_cflags,extra_cuda_cflags)</code> | <code>build_cuda_cflags(common_cflags: List&#91;str&#93;, extra_cuda_cflags: Optional&#91;List&#91;str&#93;&#93;=None) → cuda_cflags</code> |
| <a id="decision-539ab8ac8d13"></a><code>cuDeviceGetAttribute</code> | <code>cuDeviceGetAttribute(int* pi, CUdevice_attribute attrib, CUdevice dev) const → 本地声明或调用</code> |
| <a id="decision-ea3561f0851d"></a><code>cudnn_spda_bwd_setup(q,k,v,o,g,lse,causal,window_size_left)</code> | <code>cudnn_spda_bwd_setup(q, k, v, o, g, lse, causal=False, window_size_left=-1) → run</code> |
| <a id="decision-0f21ce34f191"></a><code>cudnn_spda_setup(q,k,v,causal,window_size_left)</code> | <code>cudnn_spda_setup(q, k, v, causal=False, window_size_left=-1) → run</code> |
| <a id="decision-f3d18886b7a0"></a><code>gen_mixed_comm_module()</code> | <code>gen_mixed_comm_module() → gen_jit_spec('mixed_comm', source_paths, extra_include_paths=&#91;str(path_base / 'include')&#93;, extra_cuda_cflags=nvcc_flags, extra_ldflags=ldflags, needs_device_linking=True)</code> |
| <a id="decision-05d096f52b49"></a><code>generate_ninja_build_for_op(name,sources,extra_cflags,extra_cuda_cflags,extra_ldflags,extra_include_dirs,needs_device_linking)</code> | <code>generate_ninja_build_for_op(name: str, sources: List&#91;Path&#93;, extra_cflags: Optional&#91;List&#91;str&#93;&#93;, extra_cuda_cflags: Optional&#91;List&#91;str&#93;&#93;, extra_ldflags: Optional&#91;List&#91;str&#93;&#93;, extra_include_dirs: Optional&#91;List&#91;Path&#93;&#93;, needs_device_linking: bool=False) → '\n'.join(lines)</code> |
| <a id="decision-6e594f82d145"></a><code>get_cuda_path()</code> | <code>get_cuda_path() → cuda_home；若 cuda_home is not None 则 cuda_home</code> |
| <a id="decision-b559b90df846"></a><code>get_system_includes(cuda_home)</code> | <code>get_system_includes(cuda_home: str) → system_includes</code> |
| <a id="decision-8ef7ef49d8ce"></a><code>is_cuda_version_at_least(version_str)</code> | <code>is_cuda_version_at_least(version_str: str) → get_cuda_version() &gt;= Version(version_str)</code> |
| <a id="decision-83cbfee1eb74"></a><code>load_checkpoint(path,device)</code> | <code>load_checkpoint(path, device='cpu') → state_dict</code> |
| <a id="decision-ad7e93945cc4"></a><code>pair_complete_events(events)</code> | <code>pair_complete_events(events: list&#91;PackedEvent&#93;, *, region_names: dict&#91;int, str&#93; &#124; None=None) → out</code> |
| <a id="decision-4250f400345e"></a><code>prepare_recompute_wu_inputs(B,T,device,cu_seqlens,chunk_size)</code> | <code>prepare_recompute_wu_inputs(B, T, device, cu_seqlens=None, chunk_size=BT) → (q, k, v, g, beta, Akk, cu_seqlens, chunk_indices)</code> |
| <a id="decision-bf8155cfcb44"></a><code>self.research_synchronization != &lt;literal&gt;</code> | <code>self.research_synchronization != 'asynchronous' → return</code> <br> <code>self.research_synchronization != 'synchronous' → return None</code> |

固定源码示例。[benchmark_attn.py L146-L212](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/benchmark_attn.py#L146-L212) · [benchmark_attn.py L91-L143](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/benchmark_attn.py#L91-L143)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d615449e4181"></a><code>__CUDA_ALIGN__</code> | <code>struct __CUDA_ALIGN__(16) type { float array&#91;4&#93;; } → defined(ENABLE_FP8)；本地声明或调用</code> <br> <code>struct __CUDA_ALIGN__(16) type { half array&#91;8&#93;; } → defined(ENABLE_FP8)；本地声明或调用</code> <br> <code>struct __CUDA_ALIGN__(32) type { float array&#91;8&#93;; } → defined(ENABLE_FP8)；本地声明或调用</code> <br> <code>struct __CUDA_ALIGN__(4) type { half array&#91;2&#93;; } → defined(ENABLE_FP8)；本地声明或调用</code> <br> <code>struct __CUDA_ALIGN__(64) type { float array&#91;16&#93;; } → defined(ENABLE_FP8)；本地声明或调用</code> |
| <a id="decision-5a7f894bf9e1"></a><code>__CUDA_ALIGN__</code> | <code>struct __CUDA_ALIGN__(8) type { float array&#91;2&#93;; } → defined(ENABLE_FP8)；本地声明或调用</code> <br> <code>struct __CUDA_ALIGN__(8) type { half array&#91;4&#93;; } → defined(ENABLE_FP8)；本地声明或调用</code> <br> <code>struct __CUDA_ALIGN__(std::alignment_of_v&lt;T&gt;) type { T array&#91;1&#93;; } → defined(ENABLE_FP8)；本地声明或调用</code> <br> <code>typedef struct __CUDA_ALIGN__(〈x〉) { → CUDA 头以该宏附加对齐要求，在所列类型/宏处按参数字节数控制表示，和运行时指针是否对齐分开。；x 取 16、2、32、4、8</code> |
| <a id="decision-7948be5324c8"></a><code>cuda::getCurrentCUDABlasHandle</code> | <code>at::cuda::getCurrentCUDABlasHandle() → linear_bias_wgrad_cuda(const T *input, const T *d_output, int64_t in_features, int64_t batch_size, int64_t out_features, T *d_weight, T *d_bias, void *lt_workspace, size_t workspaceSize)</code> |
| <a id="decision-2404e876ce3d"></a><code>get_comm_alltoall_module()</code> | <code>get_comm_alltoall_module() → SimpleNamespace(moe_comm_prepare_indices=moe_comm_prepare_indices, moe_local_gather=moe_local_gather, moe_comm=moe_comm, set_moe_max_usable_sm_count=set_moe_max_usable_sm_count, get_moe_commworkspace_size_per_rank=get_moe_commworkspace_size_per_rank, get_moe_prepare_workspace_size_per_rank=get_moe_prepare_workspace_size_per_rank, moe_prepare=moe_prepare)</code> |

固定源码示例。[fused_dense_cuda.cu L615](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/fused_dense_lib/fused_dense_cuda.cu#L615) · [cudaFp8Utils.h L125-L127](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/include/tensorrt_llm/common/cudaFp8Utils.h#L125-L127)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-36c160e0d300"></a><code>shard_state_dict_tp(state_dict,config,world_size,rank)</code> | <code>shard_state_dict_tp(state_dict, config, world_size, rank) → state_dict</code> |

固定源码示例。[gpt.py L698-L811](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/models/gpt.py#L698-L811)
