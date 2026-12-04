# 算子库集成 · 模板接口暴露的关联类型与计算量

<a id="client-typed-conditions"></a>

## 哪些实际输入会改变本字段的结果？

先选输入/输出槽、布局或配置字段，再看哪一个源公式适用于本次函数或原生类型。每个文件只有在完整原文件内该字段所有声明同值、且局部输入/分支相同的情况下才以文件名代表这个范围；其余明确列原函数或行。〔甲／乙〕仅表示固定材料中真正出现的备选名称，没有展开未验证的笛卡尔积。不同修订的运算、实测与指令可用性应独立核证。

[Wiki 入口](../../README.md)

<a id="decide-types"></a>

## 哪些类型、布局或资源随特化改变

从实际实例沿字段读出类型、布局和静态值。模板参数仍为符号时，从同一实例的输入替换；一旦特化固定值，按它检查访问位宽、分片和共享内存。

### 通信端点、请求与连接

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-e308f4d0563e"></a><code>defaultCeSyncPoolSize</code> | <code>该取 8 @ plugin</code> |
| <a id="decision-8e664f8b7d85"></a><code>kNumMaxTopK</code> | <code>该取 11 @ nixl_ep_ll</code> |
| <a id="decision-1eacad7965ef"></a><code>kNumMaxTopk</code> | <code>该取 11 @ nixl_ep_ll</code> |
| <a id="decision-42f08399d799"></a><code>kNumMaxUnrolls</code> | <code>该取 4 @ nixl_ep_ll</code> |
| <a id="decision-2db0cfe5712b"></a><code>ncclNvmlMaxDevices</code> | <code>该取 32 @ nvmlwrap &#91;defined(NCCL_NVMLWRAP_H_)&#93;</code> |
| <a id="decision-8e3b6844c716"></a><code>ncclSymkMaxBlocks</code> | <code>该取 64 @ sym_kernels &#91;defined(NCCL_SYM_KERNELS_H_)&#93;</code> |

固定源码示例。[plugin.cc L32](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/plugins/profiler/example/plugin.cc#L32) · [nvmlwrap.h L311](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/include/nvmlwrap.h#L311)

### 元素类型、数值与转换

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-8093189199f6"></a><code>BF16_STRIDE</code> | <code>KV::Q_NOPE_BF16_STRIDE，KV=KVCacheTraits&lt;MT&gt; @ fp8_quant</code> |
| <a id="decision-6fb46be004c7"></a><code>BLOCK_SIZE</code> | <code>该取 128 @ fp4_kv_dequantization</code> <br> <code>该取 16 @ fp4Quantize</code> |
| <a id="decision-d383856a22e2"></a><code>BYTES_PER_ELEMENT</code> | <code>该取 2 @ cudnn_sdpa_kernel_launcher</code> |
| <a id="decision-dfdb79e7054c"></a><code>BlockRadixSortT</code> | <code>SortTopKByIndexBlockRadixSort&lt;WITH_VALUES,BLOCK_THREADS,ITEMS_PER_THREAD,DType&gt;::Type，WITH_VALUES=(MODE == FilteredTopKMode::Plain) @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> <br> <code>cub::BlockRadixSort&lt;float,kThreadsPerBlock,kItemsPerThread,int&gt; @ fused_sampler</code> <br> <code>cub::BlockRadixSort&lt;float,kThreadsPerBlock2,1,int&gt;，kThreadsPerBlock2=kNmax * kMaxTopK @ fused_sampler</code> <br> <code>cub::BlockRadixSort&lt;uint32_t,BLOCK_THREADS,ITEMS_PER_THREAD,uint32_t&gt; @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> |
| <a id="decision-6e515d0971c5"></a><code>BlockReduce</code> | <code>cub::BlockReduce&lt;float,kBlockDim&gt; @ RoutingCustomPolicy</code> <br> <code>cub::BlockReduce&lt;float2,block_size&gt; @ fused_dit_layernorm &#91;defined(FLASHINFER_FUSED_DIT_LAYERNORM_CUH_)&#93;</code> |
| <a id="decision-617c287e49ba"></a><code>BlockScan</code> | <code>cub::BlockScan&lt;uint32_t,BLOCK_THREADS,cub::BLOCK_SCAN_RAKING_MEMOIZE&gt; @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> |
| <a id="decision-d0194b6893e4"></a><code>CVT_ELTS_PER_THREAD</code> | <code>该取 8 @ fp4_kv_quantization</code> |
| <a id="decision-ec4cd69583eb"></a><code>CVT_NUM_THREADS_PER_SF</code> | <code>SF_VEC_SIZE / CVT_ELTS_PER_THREAD @ quantization_utils &#91;defined(__CUDA_ARCH__), defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)&#93;</code> <br> <code>SF_VEC_SIZE / CVT_ELTS_PER_THREAD，SF_VEC_SIZE=16, CVT_ELTS_PER_THREAD=8 @ fp4_kv_quantization</code> |
| <a id="decision-e9e914b48754"></a><code>DType</code> | <code>decltype(dtype_tag)::type @ fused_sampler</code> |
| <a id="decision-69330f16451f"></a><code>DTypeQKAccum</code> | <code>若 USE_FP16_QK_REDUCTION &amp;&amp; std::is_same_v&lt;DTypeQ,half&gt; 选 half；否则选 float，DTypeQ=typename Params::DTypeQ @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-5e706ce93c7f"></a><code>DTypeQKAccum_D</code> | <code>若 USE_FP16_QK_REDUCTION &amp;&amp; std::is_same_v&lt;DTypeQ_D,half&gt; 选 half；否则选 float，DTypeQ_D=typename DecodeParams::DTypeQ @ batch_pod &#91;!defined(FLASHINFER〕_POD_CUH_)&#93;</code> |
| <a id="decision-bbdf40cc6bbf"></a><code>DTypeQKAccum_P</code> | <code>若 USE_FP16_QK_REDUCTION &amp;&amp; std::is_same_v&lt;DTypeQ_P,half&gt; 选 half；否则选 float，DTypeQ_P=typename PrefillParams::DTypeQ @ batch_pod &#91;!defined(FLASHINFER〕_POD_CUH_)&#93;</code> |
| <a id="decision-12e794d4482c"></a><code>DetCollectBlockScan</code> | <code>cub::BlockScan&lt;uint32_t,BLOCK_SIZE,cub::BLOCK_SCAN_RAKING_MEMOIZE&gt; @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> |
| <a id="decision-1e4a5e02ebd9"></a><code>ELTS_PER_THREAD</code> | <code>std::is_same_v&lt;T,float&gt;? 8:16 @ quantization</code> <br> <code>该取 16 @ fp4_kv_dequantization</code> |
| <a id="decision-a30ef309a624"></a><code>KV_STRIDE</code> | <code>REPACK_BF16 ? KTraits::REPACK_STRIDE_QK:UPCAST_STRIDE_K @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-4caa7466ca10"></a><code>K_scales</code> | <code>K / NVFP4_BLOCK_SIZE @ fp4_kv_dequantization</code> |
| <a id="decision-2c0350e7d58e"></a><code>MAX_NUM_OF_PROB_VEC_ELEMENT_PER_THREAD</code> | <code>((NUM_MAX_LOCAL_EXPERTS * LSA_TEAM_SIZE - 1)/ INTRA_NODE_RED_GROUP::size())+ 1 @ hybrid_ep</code> |
| <a id="decision-345f5ee686b0"></a><code>NT_PER_WARP_XV</code> | <code>V_CHUNK / 8 / DSV3_2_N_WARPS，V_CHUNK=QUANT_TILE @ decode_dsv3_2_kernel</code> <br> <code>V_CHUNK / 8 / DSV4_N_WARPS，V_CHUNK=QUANT_TILE @ decode_dsv4_kernel</code> <br> <code>V_CHUNK / 8 / N_MATH_WARPS，V_CHUNK=KV::QUANT_TILE @ kv_cache_traits</code> |
| <a id="decision-49f657496520"></a><code>NUM_CONSUMER_WARPS</code> | <code>该取 8 @ quantization</code> |
| <a id="decision-087b0bba2ed4"></a><code>NUM_OF_BF16X2_ELEMENTS_PER_TOKEN</code> | <code>HIDDEN_DIM / 2 @ hybrid_ep</code> |
| <a id="decision-ea22b08f35da"></a><code>NUM_SCALES</code> | <code>D_NOPE / QUANT_TILE，D_NOPE=512, QUANT_TILE=128 @ kv_cache_traits</code> <br> <code>该取 7 @ kv_cache_traits</code> |
| <a id="decision-c3f7108ce041"></a><code>NUM_THREADS_PER_BLOCK</code> | <code>256 /(n_elements) @ histogram</code> |
| <a id="decision-bc286906953e"></a><code>NVFP4_BLOCK_SIZE</code> | <code>该取 16 @ fp4_kv_dequantization</code> |
| <a id="decision-3fe9877cbd6d"></a><code>OrderedType</code> | <code>RadixTopKTraits&lt;DType&gt;::OrderedType @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> |
| <a id="decision-31076b08d445"></a><code>PACKED_PER_THREAD</code> | <code>CVT_ELTS_PER_THREAD / 2，CVT_ELTS_PER_THREAD=8 @ fp4_kv_quantization</code> <br> <code>ELTS_PER_THREAD / 2 @ fp4_kv_dequantization</code> |
| <a id="decision-acbdf3af5e52"></a><code>PackedQuantizedType</code> | <code>若 std::is_same_v&lt;T,float&gt; 选 float；否则选 float2 @ trtllm_allreduce_fusion</code> |
| <a id="decision-d4e79c7331dc"></a><code>QUANT_TILE</code> | <code>该取 128 @ kv_cache_traits</code> <br> <code>该取 64 @ kv_cache_traits</code> |
| <a id="decision-4d174ef6d74b"></a><code>Q_NOPE_STRIDE</code> | <code>KV::Q_NOPE_STRIDE，KV=KVCacheTraits&lt;MT&gt; @ fp8_quant</code> |
| <a id="decision-44597e2ea8fe"></a><code>QuantT_packed_t</code> | <code>packed_as&lt;QuantT,num_elems_T&gt;::type，num_elems_T=num_elems&lt;T&gt;::value @ norm &#91;defined(FLASHINFER_NORM_CUH_)&#93;</code> |
| <a id="decision-244e335a0e35"></a><code>QuantizedPackedType</code> | <code>若 ELTS_PER_THREAD == 8 选 float2；否则选 float @ trtllm_mnnvl_allreduce</code> |
| <a id="decision-a89f7731d243"></a><code>REG_HEAD_BF16X2_ELEMENTS_PER_TOKEN</code> | <code>COMBINE_REG_HEAD_HIDDEN_DIM / 2 @ hybrid_ep</code> |
| <a id="decision-8644019d91d6"></a><code>REPACK_STRIDE_QK</code> | <code>HEAD_DIM_QK / upcast_size&lt;DTypeQ_&gt;() @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-01003d71dbd6"></a><code>REPACK_STRIDE_VO</code> | <code>HEAD_DIM_VO / upcast_size&lt;DTypeQ_&gt;() @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-d450a9361fe8"></a><code>ROWS_PER_WARP</code> | <code>该取 4 @ quantization_utils &#91;TmaKernelTraits&#93;</code> <br> <code>该取 8 @ quantization_utils &#91;TmaKernelTraitsTwoBytes&#93;</code> |
| <a id="decision-c91e43bcfc85"></a><code>ROW_ITERATIONS</code> | <code>TMA_ROW_TILE / ROWS_PER_WARP，TMA_ROW_TILE=16, ROWS_PER_WARP=8 @ quantization_utils &#91;TmaKernelTraitsTwoBytes&#93;</code> <br> <code>TMA_ROW_TILE / ROWS_PER_WARP，TMA_ROW_TILE=8, ROWS_PER_WARP=4 @ quantization_utils &#91;TmaKernelTraits&#93;</code> |
| <a id="decision-b4a30ff7a5eb"></a><code>RadixTopKDetBlockScanT</code> | <code>cub::BlockScan&lt;uint32_t,BLOCK_THREADS,cub::BLOCK_SCAN_RAKING_MEMOIZE&gt; @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> |
| <a id="decision-315ff925695b"></a><code>RedType</code> | <code>TopKRedType&lt;Type&gt; @ moeTopKFuncs &#91;defined(TRTLLM_MOETOPKFUNCS_CUH_H)&#93;</code> |
| <a id="decision-f4ac2b227693"></a><code>ReductionKTraits</code> | <code>StateReductionKernelTraits&lt;HEAD_DIM_VO,4,NUM_THREADS,DTypeO,DTypeO,IdType&gt;，DTypeO=typename Params::DTypeO, IdType=typename Params::IdType @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> |
| <a id="decision-b54d9ab5ffcc"></a><code>SCALE_BYTES_PER_TOKEN</code> | <code>该取 8 @ kv_cache_traits</code> |
| <a id="decision-0284eacfdd96"></a><code>SF_DTYPE</code> | <code>dl_uint8 @ fp4_gemm_cutlass</code> |
| <a id="decision-8b290133a4f3"></a><code>THREADS_PER_ROW</code> | <code>该取 4 @ quantization_utils &#91;TmaKernelTraitsTwoBytes&#93;</code> <br> <code>该取 8 @ quantization_utils &#91;TmaKernelTraits&#93;</code> |
| <a id="decision-d59646962dec"></a><code>TMA_COL_TILE</code> | <code>Traits::TMA_COL_TILE，Traits=TmaKernelTraits&lt;T&gt; @ quantization</code> <br> <code>该取 128 @ quantization_utils &#91;TmaKernelTraits&#93;</code> <br> <code>该取 64 @ quantization_utils &#91;TmaKernelTraitsTwoBytes&#93;</code> |
| <a id="decision-8fc96abf2f9c"></a><code>TMA_ROW_TILE</code> | <code>Traits::TMA_ROW_TILE，Traits=TmaKernelTraits&lt;T&gt; @ quantization</code> <br> <code>该取 16 @ quantization_utils &#91;TmaKernelTraitsTwoBytes&#93;</code> <br> <code>该取 8 @ quantization_utils &#91;TmaKernelTraits&#93;</code> |
| <a id="decision-4a2a879f31e8"></a><code>UPCAST_STRIDE_CKV</code> | <code>HEAD_DIM_CKV / upcast_size&lt;DTypeKV_&gt;() @ mla &#91;KernelTraits, defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-a2ff375e4a2d"></a><code>UPCAST_STRIDE_FINAL_O</code> | <code>HEAD_DIM_CKV / upcast_size&lt;DTypeO_&gt;() @ mla &#91;KernelTraits, defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-3a135380b6f4"></a><code>UPCAST_STRIDE_K</code> | <code>HEAD_DIM_QK / upcast_size&lt;DTypeKV_&gt;() @ prefill &#91;KernelTraits, defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-c89acad8d42f"></a><code>UPCAST_STRIDE_KPE</code> | <code>HEAD_DIM_KPE / upcast_size&lt;DTypeKV_&gt;() @ mla &#91;KernelTraits, defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-592568e751fd"></a><code>UPCAST_STRIDE_O</code> | <code>HEAD_DIM_VO / upcast_size&lt;DTypeO_&gt;() @ prefill &#91;KernelTraits, defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-b8f3896a7862"></a><code>UPCAST_STRIDE_P</code> | <code>CTA_TILE_KV / upcast_size&lt;DTypeKV_&gt;() @ mla &#91;KernelTraits, defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-3ab2cf61cf28"></a><code>UPCAST_STRIDE_Q</code> | <code>HEAD_DIM_QK / upcast_size&lt;DTypeQ_&gt;() @ prefill &#91;KernelTraits, defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-8c5ed4d690c0"></a><code>UPCAST_STRIDE_Q_NOPE</code> | <code>HEAD_DIM_CKV / upcast_size&lt;DTypeQ_&gt;() @ mla &#91;KernelTraits, defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-cdf5569c749d"></a><code>UPCAST_STRIDE_Q_PE</code> | <code>HEAD_DIM_KPE / upcast_size&lt;DTypeQ_&gt;() @ mla &#91;KernelTraits, defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-fdb7043f74d9"></a><code>UPCAST_STRIDE_V</code> | <code>HEAD_DIM_VO / upcast_size&lt;DTypeKV_&gt;() @ prefill &#91;KernelTraits, defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-3d52e55df894"></a><code>UniformRescaleMask</code> | <code>UniformRescaleMaskT&lt;warpTile.y&gt; @ mha</code> |
| <a id="decision-0afcd533f5ac"></a><code>UniformRescaleMaskT</code> | <code>Vec&lt;uint32_t,divUp(tileM,warp_size)&gt; @ mha_components</code> |
| <a id="decision-d1abaf65e757"></a><code>VO_COLS_PER_TILE</code> | <code>16 / upcast_size&lt;DTypeKV&gt;()，DTypeKV=typename KTraits::DTypeKV @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-0203be2623af"></a><code>VV_STRIDE</code> | <code>REPACK_BF16 ? KTraits::REPACK_STRIDE_VO:UPCAST_STRIDE_V @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-8dbdbd4cedf5"></a><code>bcastWarps</code> | <code>hasOut ?(work-&gt;regUsed ?((totalWarps - 2)&gt;&gt;1)- 1:2):0，hasOut=nvls-&gt;out != -1, totalWarps=NCCL_MAX_NTHREADS/WARP_SIZE @ all_reduce</code> <br> <code>hasUp ?(work-&gt;regUsed ?((totalWarps - 2)&gt;&gt;1)- 1:4):0，hasUp=treeUp != -1, totalWarps=NCCL_MAX_NTHREADS/WARP_SIZE @ all_reduce</code> |
| <a id="decision-78bc29d92ef5"></a><code>block_idx</code> | <code>col_start / NVFP4_BLOCK_SIZE，col_start=base_col + tid * CVT_ELTS_PER_THREAD @ fp4_kv_quantization</code> |
| <a id="decision-13cbe2d20202"></a><code>block_scale_size</code> | <code>isFP4Out ? nvfp4_block_size:mxfp8_block_size @ ln_fwd_silu_kernel</code> |
| <a id="decision-6dde702b79c0"></a><code>decodeWarpIdx</code> | <code>__shfl_sync(0xffffffff,warpId %(numDecodeWarps + 1),0)，warpId=__shfl_sync(0xffffffff, threadId / 32, 0), laneId = get_lane_id(), numDecodeWarps=hiddenBf16Int4Pad / (kNumRecvUnrolls * 32) @ low_latency</code> |
| <a id="decision-d3ec9529f422"></a><code>decode_warp_idx</code> | <code>__shfl_sync(0xffffffff,warp_id %(num_decode_warps + 1),0)，num_decode_warps=hidden_bf16_int4_pad / (kNumRecvUnrolls * 32) @ nixl_ep_ll</code> |
| <a id="decision-77b7536a952a"></a><code>elements_per_load_loop</code> | <code>n_blocks_per_row * kLoaderThreads * kItemsPerThread，kLoaderThreads=kThreadsPerBlock - kKeeperThreads @ fused_sampler</code> |
| <a id="decision-edaedf96523e"></a><code>elts_per_block</code> | <code>BLOCK_SIZE * CVT_ELTS_PER_THREAD，CVT_ELTS_PER_THREAD=8 @ fp4_kv_quantization</code> <br> <code>BLOCK_SIZE * ELTS_PER_THREAD @ fp4_kv_dequantization</code> |
| <a id="decision-0679e1cc2c08"></a><code>gate_shift_scale_stride</code> | <code>该取 6 @ fused_dit_layernorm &#91;defined(FLASHINFER_FUSED_DIT_LAYERNORM_CUH_)&#93;</code> |
| <a id="decision-f0a86986734c"></a><code>gatherWarps</code> | <code>work-&gt;regUsed ? 1:(totalWarps - reduceWarps - bcastWarps)&gt;&gt;1，totalWarps=NCCL_MAX_NTHREADS/WARP_SIZE, bcastWarps=hasOut ? (work-&gt;regUsed ? ((totalWarps - 2) &gt;&gt; 1) - 1 : 2) : 0, reduceWarps=work-&gt;regUsed ? (totalWarps - bcastWarps - 2) : (hasOut ? 3 : nranks &lt;= 6 ? 7 : 5) @ all_reduce</code> |
| <a id="decision-f30068a05f78"></a><code>gatherWarps</code> | <code>work-&gt;regUsed ? 1:(totalWarps - reduceWarps - bcastWarps)&gt;&gt;1，totalWarps=NCCL_MAX_NTHREADS/WARP_SIZE, bcastWarps=hasUp ? (work-&gt;regUsed ? ((totalWarps - 2) &gt;&gt; 1) - 1 : 4) : 0, reduceWarps=work-&gt;regUsed ? (totalWarps - bcastWarps - 2) : (hasUp ? 5 : nranks &lt;= 6 ? 7 : 5) @ all_reduce</code> |
| <a id="decision-7690d3898164"></a><code>internal_quantize_a</code> | <code>!std::is_same_v&lt;ElementA,__nv_fp8_e4m3&gt; @ fp8_blockscale_gemm &#91;defined(ENABLE_FP8_BLOCK_SCALE)&#93;</code> |
| <a id="decision-5308b3ba1152"></a><code>internal_quantize_b</code> | <code>!std::is_same_v&lt;ElementB,__nv_fp8_e4m3&gt; @ fp8_blockscale_gemm &#91;defined(ENABLE_FP8_BLOCK_SCALE)&#93;</code> |
| <a id="decision-1a634d6330c0"></a><code>iwarp</code> | <code>threadIdx.x / kWarpSize，kWarpSize=32 @ fused_rmsnorm_with_scale</code> <br> <code>tid / kWarpSize，kWarpSize=32, tid=static_cast&lt;int&gt;(threadIdx.x) @ fused_sampler_temperature</code> |
| <a id="decision-091837ff3e22"></a><code>kBatchPerBlock</code> | <code>kWarpCount / kWarpPerBatch，kWarpCount=4, kWarpPerBatch=4 @ fused_rmsnorm_with_scale</code> <br> <code>kWarpCount / kWarpPerBatch，kWarpCount=4, kWarpPerBatch=4, kWarpPerBatch=4 @ fused_rmsnorm_with_scale</code> <br> <code>kWarpCount / kWarpPerBatch，kWarpCount=4, kWarpPerBatch=4, kWarpPerBatch=4, kWarpPerBatch=1 @ fused_rmsnorm_with_scale</code> |
| <a id="decision-9665de2510f1"></a><code>kNumBF16PerWarpBytes</code> | <code>32 * kNumRecvUnrolls * kNumElemsPerInt4 * 2 @ nixl_ep_ll</code> |
| <a id="decision-d1a859257aee"></a><code>kNumLogFMTPerWarpBytes</code> | <code>kNumBF16PerWarpBytes / 16 * 10，kNumBF16PerWarpBytes=32 * kNumRecvUnrolls * kNumElemsPerInt4 * 2 @ low_latency</code> |
| <a id="decision-b9420123ffef"></a><code>kUseScaleShift</code> | <code>LayerNormModeTrait&lt;mode&gt;::use_scale_shift @ fused_dit_layernorm &#91;defined(FLASHINFER_FUSED_DIT_LAYERNORM_CUH_)&#93;</code> |
| <a id="decision-d75954cb12f6"></a><code>kWarpPerBatch</code> | <code>该取 1 @ fused_rmsnorm_with_scale</code> <br> <code>该取 4 @ fused_rmsnorm_with_scale</code> |
| <a id="decision-a549269addd1"></a><code>logits_dtype</code> | <code>(logits.scalar_type()== torch::kFloat32)? 0:1 @ entry</code> |
| <a id="decision-212db6ad5770"></a><code>nThreadsBcast</code> | <code>(bcastWarps)*WARP_SIZE，bcastWarps=hasOut ? (work-&gt;regUsed ? ((totalWarps - 2) &gt;&gt; 1) - 1 : 2) : 0 @ all_reduce</code> <br> <code>(bcastWarps)*WARP_SIZE，bcastWarps=hasUp ? (work-&gt;regUsed ? ((totalWarps - 2) &gt;&gt; 1) - 1 : 4) : 0 @ all_reduce</code> <br> <code>NCCL_MAX_NTHREADS - nThreadsNetSend - nThreadsGather，nThreadsNetSend=work-&gt;oneNode ? 0 : (work-&gt;netRegUsed ? WARP_SIZE : 6 * WARP_SIZE), nThreadsGather=work-&gt;regUsed ? roundUp(nvls-&gt;nHeads &lt;&lt; 2, WARP_SIZE) : 8 * WARP_SIZE @ all_gather</code> |
| <a id="decision-ceb713f1c2a2"></a><code>nThreadsBcast</code> | <code>WARP_SIZE +((hasUp &amp;&amp; hasDn)? COLLNET_COPY_THREADS:hasUp ? 0:2*COLLNET_COPY_THREADS)，COLLNET_COPY_THREADS=96, hasUp=(direct-&gt;up&#91;0&#93; &gt;= 0) ? 1 : 0, hasDn=(direct-&gt;down&#91;0&#93; &gt;= 0) ? 1 : 0 @ all_reduce</code> |
| <a id="decision-971a4ef4d216"></a><code>nThreadsGather</code> | <code>gatherWarps*WARP_SIZE，gatherWarps=work-&gt;regUsed ? 1 : (totalWarps - reduceWarps - bcastWarps) &gt;&gt; 1 @ all_reduce</code> <br> <code>work-&gt;regUsed ? roundUp(nvls-&gt;nHeads&lt;&lt;2,WARP_SIZE):8 * WARP_SIZE @ all_gather</code> |
| <a id="decision-8eac6bbf3876"></a><code>nThreadsReduce</code> | <code>NCCL_MAX_NTHREADS - nThreadsNetRecv - nThreadsScatter，nThreadsNetRecv=work-&gt;oneNode ? 0 : (work-&gt;netRegUsed ? WARP_SIZE : 6 * WARP_SIZE), nThreadsScatter=work-&gt;regUsed ? roundUp(nvls-&gt;nHeads &lt;&lt; 2, WARP_SIZE) : 8 * WARP_SIZE @ reduce_scatter</code> <br> <code>reduceWarps*WARP_SIZE，reduceWarps=work-&gt;regUsed ? (totalWarps - bcastWarps - 2) : (hasOut ? 3 : nranks &lt;= 6 ? 7 : 5) @ all_reduce</code> |
| <a id="decision-0b7438d00c66"></a><code>nThreadsReduce</code> | <code>reduceWarps*WARP_SIZE，reduceWarps=work-&gt;regUsed ? (totalWarps - bcastWarps - 2) : (hasUp ? 5 : nranks &lt;= 6 ? 7 : 5) @ all_reduce</code> |
| <a id="decision-5d15664c3d68"></a><code>nThreadsReduce</code> | <code>work-&gt;nWarps*WARP_SIZE - nThreadsScatter - nThreadsGather - nThreadsBcast，nThreadsScatter=WARP_SIZE + ((hasUp &amp;&amp; hasDn) ? COLLNET_COPY_THREADS : hasUp ? 3*COLLNET_COPY_THREADS : 0), nThreadsGather=((hasUp &amp;&amp; hasDn) ? COLLNET_COPY_THREADS : hasUp ? 2*COLLNET_COPY_THREADS : 0), nThreadsBcast=WARP_SIZE + ((hasUp &amp;&amp; hasDn) ? COLLNET_COPY_THREADS : hasUp ? 0 : 2*COLLNET_COPY_THREADS) @ all_reduce</code> |
| <a id="decision-cba2fe93765e"></a><code>nThreadsScatter</code> | <code>scatterWarps*WARP_SIZE，scatterWarps=work-&gt;regUsed ? 1 : (totalWarps - reduceWarps - bcastWarps + 1) &gt;&gt; 1 @ all_reduce</code> <br> <code>work-&gt;regUsed ? roundUp(nvls-&gt;nHeads&lt;&lt;2,WARP_SIZE):8 * WARP_SIZE @ reduce_scatter</code> |
| <a id="decision-6e8460766bef"></a><code>numFloat2PerThread</code> | <code>numElemsPerThread / 2 @ fused_qk_rmsnorm_rope &#91;defined(FLASHINFER_FUSED_QK_RMSNORM_ROPE_CUH_)&#93;</code> <br> <code>numElemsPerThread / 2，numElemsPerThread=head_dim / THREADS_PER_WARP @ fused_qk_rmsnorm_rope &#91;defined(FLASHINFER_FUSED_QK_RMSNORM_ROPE_CUH_)&#93;</code> |
| <a id="decision-47945bac2bdf"></a><code>numScales</code> | <code>kHidden / kNumPerChannels，kNumPerChannels=128 @ low_latency</code> |
| <a id="decision-f0b568c12461"></a><code>num_decode_warps</code> | <code>hidden_bf16_int4_pad /(kNumRecvUnrolls * 32) @ nixl_ep_ll</code> |
| <a id="decision-ebc1495142a1"></a><code>num_expected_l1_blocks_per_expert</code> | <code>num_expected_m_blocks * num_l1_n_blocks，num_expected_m_blocks=std::max(ceil_div(static_cast&lt;int&gt;(std::ceil(num_expected_tokens_per_expert)), block_m), 1), num_l1_n_blocks=(2 * intermediate_hidden) / block_n @ mega_moe</code> |
| <a id="decision-3d437514d6b6"></a><code>num_expected_m_blocks</code> | <code>std::max(ceil_div(static_cast&lt;int&gt;(std::ceil(num_expected_tokens_per_expert)),block_m),1) @ mega_moe</code> |
| <a id="decision-5c4dc0ec7bc0"></a><code>num_scales</code> | <code>hidden / 128 @ common</code> <br> <code>kHidden / kNumPerChannels，kNumPerChannels=128 @ nixl_ep_ll</code> |
| <a id="decision-b1a136623b0b"></a><code>reduceWarps</code> | <code>work-&gt;regUsed ?(totalWarps - bcastWarps - 2):(hasOut ? 3:nranks&lt;= 6 ? 7:5)，hasOut=nvls-&gt;out != -1, nranks=ncclShmem.comm.nRanks, totalWarps=NCCL_MAX_NTHREADS/WARP_SIZE, bcastWarps=hasOut ? (work-&gt;regUsed ? ((totalWarps - 2) &gt;&gt; 1) - 1 : 2) : 0 @ all_reduce</code> |
| <a id="decision-7268e55d5271"></a><code>reduceWarps</code> | <code>work-&gt;regUsed ?(totalWarps - bcastWarps - 2):(hasUp ? 5:nranks&lt;= 6 ? 7:5)，nranks=ncclShmem.comm.nRanks, hasUp=treeUp != -1, totalWarps=NCCL_MAX_NTHREADS/WARP_SIZE, bcastWarps=hasUp ? (work-&gt;regUsed ? ((totalWarps - 2) &gt;&gt; 1) - 1 : 4) : 0 @ all_reduce</code> |
| <a id="decision-3509edf09f88"></a><code>scalar_t</code> | <code>at::Half @ fused_dense</code> |
| <a id="decision-e8d41f54c8a6"></a><code>scaleState</code> | <code>!std::is_same_v&lt;state_scale_t,void&gt; @ invoke_selective_state_update_mtp &#91;defined(FLASHINFER_MAMBA_INVOKE_SELECTIVE_STATE_UPDATE_MTP_CUH_)&#93;</code> |
| <a id="decision-6c9de06231df"></a><code>scale_block_size</code> | <code>该取 128 @ nccl_ep</code> |
| <a id="decision-cc352f164f2c"></a><code>scale_idx_0</code> | <code>col / NVFP4_BLOCK_SIZE，col=col_start + i * 4 @ fp4_kv_dequantization</code> |
| <a id="decision-80c925fd8ec5"></a><code>scale_idx_1</code> | <code>(col + 2)/ NVFP4_BLOCK_SIZE，col=col_start + i * 4 @ fp4_kv_dequantization</code> |
| <a id="decision-2cc60e14462e"></a><code>scale_t</code> | <code>若 kUseUE8M0 选 uint8_t；否则选 float @ low_latency</code> |
| <a id="decision-94c2bab58081"></a><code>scatterWarps</code> | <code>work-&gt;regUsed ? 1:(totalWarps - reduceWarps - bcastWarps + 1)&gt;&gt;1，totalWarps=NCCL_MAX_NTHREADS/WARP_SIZE, bcastWarps=hasOut ? (work-&gt;regUsed ? ((totalWarps - 2) &gt;&gt; 1) - 1 : 2) : 0, reduceWarps=work-&gt;regUsed ? (totalWarps - bcastWarps - 2) : (hasOut ? 3 : nranks &lt;= 6 ? 7 : 5) @ all_reduce</code> |
| <a id="decision-e55f8d853275"></a><code>scatterWarps</code> | <code>work-&gt;regUsed ? 1:(totalWarps - reduceWarps - bcastWarps + 1)&gt;&gt;1，totalWarps=NCCL_MAX_NTHREADS/WARP_SIZE, bcastWarps=hasUp ? (work-&gt;regUsed ? ((totalWarps - 2) &gt;&gt; 1) - 1 : 4) : 0, reduceWarps=work-&gt;regUsed ? (totalWarps - bcastWarps - 2) : (hasUp ? 5 : nranks &lt;= 6 ? 7 : 5) @ all_reduce</code> |
| <a id="decision-b36ec72befc6"></a><code>vec2_dtype_t</code> | <code>vec2_dtype&lt;T&gt;::type，type=T, type=half2, type=__nv_bfloat162, type=__nv_fp8x2_e4m3, type=__nv_fp8x2_e5m2 @ vec_dtypes &#91;defined(VEC_DTYPES_CUH_)&#93;</code> |

固定源码示例。[fused_dense.cpp L18](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/fused_dense_lib/fused_dense.cpp#L18) · [hybrid_ep.cuh L1678](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L1678)

### 调度、目标与后端

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-856fbf2f9c5d"></a><code>CVT_FP4_ELTS_PER_THREAD</code> | <code>该取 16 @ nvfp4_attention_sm120_quantize</code> |
| <a id="decision-26d20e2e3de8"></a><code>DOCA_POST_STREAM_NUM</code> | <code>该取 4 @ gpunetio_backend_aux &#91;defined(GPUNETIO_BACKEND_AUX_H)&#93;</code> |
| <a id="decision-79a986319451"></a><code>GmmaAcc</code> | <code>Array2D&lt;GmmaAccCoreMat,exactDiv(nbRows,gmma::instM),exactDiv(nbCols,gmma::instNBase)&gt; @ mha_sm90</code> |
| <a id="decision-d726de1d2df8"></a><code>GmmaAccCoreMat</code> | <code>Array2D&lt;float,2,2&gt; @ mha_sm90</code> |
| <a id="decision-108029be95f3"></a><code>H_BLOCKS</code> | <code>(NUM_HEADS + HPB - 1)/ HPB @ sparse_mla_sm120_decode_dsv3_2</code> |
| <a id="decision-9b2b31f25343"></a><code>INTER_NODE_GROUP_WARPS</code> | <code>multinode_layout ? HYBRIDEP_DISPATCH_N2N_WARPS:0，multinode_layout=(NUM_LSA_TEAMS != 1) @ hybrid_ep</code> |
| <a id="decision-527c6d0858aa"></a><code>MERGE_BLOCK_THREADS</code> | <code>该取 64 @ sparse_mla_sm120_decode_dsv3_2</code> |
| <a id="decision-cf4b7ccd359e"></a><code>MERGE_DIMS_PER_THREAD</code> | <code>KV::D_V / MERGE_BLOCK_THREADS，KV=KVCacheTraits&lt;MT&gt;, MERGE_BLOCK_THREADS=64 @ sparse_mla_sm120_decode_dsv3_2</code> |
| <a id="decision-4188aeb7fa29"></a><code>N2N_WARPS</code> | <code>(NUM_LSA_TEAMS == 1)? 1:HYBRIDEP_DISPATCH_N2N_WARPS @ hybrid_ep</code> |
| <a id="decision-f6f00214e0f0"></a><code>NUM_IN_STAGES</code> | <code>该取 〈x〉 @ invoke_selective_state_update_mtp &#91;defined(FLASHINFER_MAMBA_INVOKE_SELECTIVE_STATE_UPDATE_MTP_CUH_), defined(FLASHINFER_MAMBA_ENABLE_SM100)&#93;；x 取 1、2</code> |
| <a id="decision-534c174c4562"></a><code>NUM_THREADS_PER_SEQ</code> | <code>BLOCK_SIZE / CVT_FP4_ELTS_PER_THREAD @ nvfp4_attention_sm120_quantize</code> |
| <a id="decision-5a5481a7ab3d"></a><code>NUM_THREADS_PER_TOKEN</code> | <code>head_dim / CVT_FP4_ELTS_PER_THREAD @ nvfp4_attention_sm120_quantize</code> |
| <a id="decision-b4c57650dd3f"></a><code>SCALE_GRANULARITY_K</code> | <code>该取 128 @ gemm_groupwise_sm100</code> |
| <a id="decision-7f443cb3e6ff"></a><code>SCALE_GRANULARITY_M</code> | <code>该取 1 @ gemm_groupwise_sm100</code> |
| <a id="decision-30e151591c5e"></a><code>SCALE_GRANULARITY_N</code> | <code>该取 128 @ gemm_groupwise_sm100</code> |
| <a id="decision-1bf024f68a3e"></a><code>TILE_K</code> | <code>该取 128 @ group_gemm_mxfp4_groupwise_sm100</code> |
| <a id="decision-aee60c142bf2"></a><code>TILE_M</code> | <code>该取 128 @ group_gemm_mxfp4_groupwise_sm100</code> |
| <a id="decision-a15f13cd3871"></a><code>TILE_N</code> | <code>该取 128 @ group_gemm_mxfp4_groupwise_sm120</code> <br> <code>该取 64 @ group_gemm_mxfp4_groupwise_sm100</code> |
| <a id="decision-2d5689140b77"></a><code>UniformNeedRescaleMask</code> | <code>Vec&lt;uint32_t,divUp(ctaNbQHeads,warp_size)&gt; @ mha_sm90</code> <br> <code>Vec&lt;uint32_t,divUp(exactDiv(ShmQWiseVec::size,gmma::instM)*(gmma::instM / 4),warp_size)&gt; @ mha_sm90</code> <br> <code>Vec&lt;uint32_t,divUp(warpTile.y,warp_size)&gt; @ mla_sm120</code> |
| <a id="decision-1f7efea74a0a"></a><code>aligned_smem_kv_scale_size_per_stage</code> | <code>align(block_kv * static_cast&lt;int&gt;(kv_cache_scales.element_size()),swizzle_alignment)，swizzle_alignment=head_dim * 8 @ sm90_fp8_mqa_logits</code> |
| <a id="decision-f7a1b782e6d8"></a><code>aligned_smem_weight_size_per_stage</code> | <code>align(next_n * num_heads * static_cast&lt;int&gt;(weights.element_size()),swizzle_alignment)，swizzle_alignment=head_dim * 8 @ sm90_fp8_mqa_logits</code> |
| <a id="decision-9e17c86e21e4"></a><code>alignment</code> | <code>sizeof(Vec&lt;IOHead,ctaNbValidQHeads&gt;) @ mha_sm90</code> |
| <a id="decision-c7712e118912"></a><code>barrier_t</code> | <code>cuda::barrier&lt;cuda::thread_scope_block&gt; @ tma &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> |
| <a id="decision-7a0f8e93f3d1"></a><code>cta_tile_q</code> | <code>该取 64 @ scheduler &#91;defined(FLASHINFER_ATTENTION_SCHEDULER_CUH_)&#93;</code> |
| <a id="decision-dbdcd37a08e8"></a><code>gemm0NbGmmaGrps</code> | <code>该取 1 @ mha_sm90</code> |
| <a id="decision-413c925b9cf9"></a><code>gemm0NbWarps</code> | <code>gmmaWarpsPerGrp * gemm0NbGmmaGrps @ mha_sm90</code> |
| <a id="decision-78bb9b982017"></a><code>gemm1NbGmmaGrps</code> | <code>该取 1 @ mha_sm90</code> |
| <a id="decision-4420164ecda9"></a><code>gemm1NbGmmaInstK</code> | <code>exactDiv(gemm1CtaTileNbTokens,gmma::instK&lt;MathElem&gt;) @ mha_sm90</code> |
| <a id="decision-310e832f9783"></a><code>gemm1NbGmmaInstM</code> | <code>exactDiv(headElems,gmma::instM) @ mha_sm90</code> |
| <a id="decision-b57430514b63"></a><code>gemm1NbWarps</code> | <code>gmmaWarpsPerGrp * gemm1NbGmmaGrps @ mha_sm90</code> |
| <a id="decision-be67e88ff452"></a><code>gmmaInstK</code> | <code>gmma::instK&lt;MathElem&gt; @ mha_sm90 &#91;defined(__CUDA_ARCH__), defined(__CUDA_ARCH_FEAT_SM90_ALL), !(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1&#93;</code> |
| <a id="decision-7b7c2bea2b02"></a><code>gmmaWarpGrpSize</code> | <code>warp_size * gmmaWarpsPerGrp @ mha_sm90</code> |
| <a id="decision-869f496c9cc9"></a><code>gmmaWarpsPerGrp</code> | <code>该取 4 @ mha_sm90</code> |
| <a id="decision-34479c27f1be"></a><code>headsPerWarp</code> | <code>divUp(ctaNbValidQHeads,nbMathWarps) @ mha_sm90 &#91;defined(__CUDA_ARCH__), defined(__CUDA_ARCH_FEAT_SM90_ALL), !(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1&#93;</code> |
| <a id="decision-01b768f50aec"></a><code>isKVCacheQuantized</code> | <code>(cacheElemSize&lt;2) @ mha &#91;defined(__CUDA_ARCH__), defined(__CUDA_ARCH_FEAT_SM90_ALL), !(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1〕&#93;</code> |
| <a id="decision-b48bb8252db8"></a><code>itemsPerThread</code> | <code>colsPerStage / lanesPerRow，lanesPerRow=(consumerWarps * warpSize) / DIM @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> |
| <a id="decision-04d37a033987"></a><code>kMaxCachedCudaDevices</code> | <code>该取 32 @ sparse_mla_sm120_prefill</code> |
| <a id="decision-be72acee7835"></a><code>kv_scale_size_per_stage</code> | <code>block_kv * static_cast&lt;int&gt;(kv_scales.element_size()) @ sm90_fp8_mqa_logits</code> |
| <a id="decision-947944a6b29f"></a><code>mma_m</code> | <code>该取 64 @ sm90_fp8_mqa_logits</code> |
| <a id="decision-1d117a5d9164"></a><code>multiBlockMathWarps</code> | <code>该取 8 @ mla_sm120</code> |
| <a id="decision-cf2289901327"></a><code>nbGmmaInstK</code> | <code>exactDiv(cacheHeadPartElems,gmmaInstK) @ mha_sm90 &#91;defined(__CUDA_ARCH__), defined(__CUDA_ARCH_FEAT_SM90_ALL), !(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1&#93;</code> |
| <a id="decision-cc7cf86813e5"></a><code>nbGmmaInstM</code> | <code>exactDiv(gemm0CtaTileNbTokens,gmma::instM) @ mha_sm90 &#91;defined(__CUDA_ARCH__), defined(__CUDA_ARCH_FEAT_SM90_ALL), !(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1&#93;</code> |
| <a id="decision-15bf4c5a53e1"></a><code>nbIOWarps</code> | <code>该取 4 @ mha_sm90</code> |
| <a id="decision-5454a01513bb"></a><code>nbMathWarps</code> | <code>gemm0NbWarps + gemm1NbWarps @ mha_sm90 &#91;defined(__CUDA_ARCH__), defined(__CUDA_ARCH_FEAT_SM90_ALL), !(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1&#93;</code> <br> <code>该取 8 @ mla_sm120</code> |
| <a id="decision-b77d6ffb1448"></a><code>nbMathWarpsA</code> | <code>该取 8 @ mla_sm120</code> |
| <a id="decision-e4eeb1caebbf"></a><code>nbMathWarpsB</code> | <code>该取 8 @ mla_sm120</code> |
| <a id="decision-5ecc3b442c0a"></a><code>nbMultiBlockBufs</code> | <code>该取 2 @ mla_sm120</code> |
| <a id="decision-0ec3422b5faa"></a><code>nbQLdWarps</code> | <code>needInputCvt ? nbIOWarps - 2:1 @ mha_sm90</code> |
| <a id="decision-cf7b39745c7b"></a><code>nbRegsForIOWarps</code> | <code>该取 32 @ mla_sm120</code> |
| <a id="decision-fdf104df2ecc"></a><code>nbRegsForMathWarps</code> | <code>该取 232 @ mla_sm120</code> |
| <a id="decision-6fd1ea274776"></a><code>nbVPartsPerWarp</code> | <code>exactDiv(warpTile.x,partElemsV) @ mla_sm120</code> |
| <a id="decision-bd51ccaf4fdb"></a><code>nbWarps</code> | <code>gemm0NbWarps + gemm1NbWarps + nbIOWarps @ mha_sm90</code> |
| <a id="decision-14d7cb6455b1"></a><code>numWarps</code> | <code>1 + consumerWarps @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> <br> <code>1 + numConsumers，numConsumers=4 @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> <br> <code>numProducers + numConsumers，numConsumers=4, numConsumers=(DIM / 64) * 4, numProducers=1 @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> |
| <a id="decision-a9b056b62784"></a><code>num_dispatch_threads</code> | <code>该取 128 @ mega_moe</code> |
| <a id="decision-3e533298735a"></a><code>num_math_threads</code> | <code>num_math_warp_groups * 128，num_math_warp_groups=split_kv / mma_m @ sm90_fp8_mqa_logits</code> <br> <code>该取 512 @ sm90_fp8_mqa_logits</code> |
| <a id="decision-78e2d802ebba"></a><code>num_math_warp_groups</code> | <code>split_kv / mma_m，mma_m=64 @ sm90_fp8_mqa_logits</code> |
| <a id="decision-d1153d546e44"></a><code>num_q_stages</code> | <code>3,num_kv_stages = 3 @ sm90_fp8_mqa_logits</code> |
| <a id="decision-e16dcd0aa976"></a><code>num_specialized_threads</code> | <code>该取 128 @ sm90_fp8_mqa_logits</code> |
| <a id="decision-74a5e319d6be"></a><code>num_stages</code> | <code>(smem_capacity - smem_fixed)/ smem_size_per_stage，smem_size_per_stage=smem_a_size_per_stage + smem_b_size_per_stage + smem_sfa_per_stage + smem_sfb_per_stage + 2 * 8, smem_fixed=smem_dispatch_size + smem_cd + smem_amax_reduction + smem_barriers + smem_tmem_ptr @ mega_moe</code> |
| <a id="decision-c4d0c17d30fc"></a><code>num_threads</code> | <code>std::max(128U,bdx * bdy) @ decode &#91;!defined(FLASHINFER_ATTENTION_SCHEDULER〕_CUH_)&#93;</code> <br> <code>该取 32 @ sm90_fp8_mqa_logits</code> |
| <a id="decision-9076bb9edcf4"></a><code>page_block_size</code> | <code>kv_layout.page_block_size @ sparse_mla_sm120 &#91;SparseMlaSm120PagedAttention, SparseMlaSm120DecodeDsv4&#93;</code> |
| <a id="decision-7401dd85f329"></a><code>qo_heads_per_block</code> | <code>bdy * tile_size_qo_heads @ decode &#91;!defined(FLASHINFER_ATTENTION_SCHEDULER〕_CUH_)&#93;</code> |
| <a id="decision-474c05a471d3"></a><code>rowsPerWarp</code> | <code>exactDiv(PartialResult::nbRowsPerChunk,nbMathWarps) @ mla_sm120</code> <br> <code>warpSize / lanesPerRow，lanesPerRow=(consumerWarps * warpSize) / DIM @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> |
| <a id="decision-3f3eb19012e4"></a><code>sizeof_dtype_o</code> | <code>该取 2 @ scheduler &#91;defined(FLASHINFER_ATTENTION_SCHEDULER_CUH_)&#93;</code> |
| <a id="decision-9afe6d539fe3"></a><code>smem_barriers</code> | <code>(num_dispatch_warps + kNumEpilogueStages * 2 + num_epilogue_warps * 2)* 8，kNumEpilogueStages=2 @ mega_moe</code> |
| <a id="decision-2a7b826b6939"></a><code>smem_kv_size_per_stage</code> | <code>block_kv * head_dim * static_cast&lt;int&gt;(〈x〉()) @ sm90_fp8_mqa_logits；x 取 kv.element_size、kv_cache.element_size</code> |
| <a id="decision-f40e200c6900"></a><code>smem_q_size_per_stage</code> | <code>〈x〉 * num_heads * head_dim * static_cast&lt;int&gt;(q.element_size()) @ sm90_fp8_mqa_logits；x 取 block_q、next_n</code> |
| <a id="decision-9e89c5ee7a74"></a><code>smem_umma_barriers</code> | <code>num_math_warp_groups * 2 * 8，num_math_warp_groups=split_kv / mma_m @ sm90_fp8_mqa_logits</code> |
| <a id="decision-1eb75fe09daa"></a><code>smem_weight_size_per_stage</code> | <code>block_q * num_heads * static_cast&lt;int&gt;(weights.element_size()) @ sm90_fp8_mqa_logits</code> |
| <a id="decision-331350c2468a"></a><code>stage</code> | <code>该取 0 @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> |
| <a id="decision-4c76b4c111aa"></a><code>stageCols</code> | <code>2 * sectorSize / sizeof(state_t)，sectorSize=32 @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> |
| <a id="decision-31a6dbb7c9e1"></a><code>stagesBoth</code> | <code>DIM / rowsPerStage - numStages @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> <br> <code>DSTATE / colsPerStage - numStages @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> |
| <a id="decision-3d089f861a10"></a><code>stride_bz_input</code> | <code>input.stride(0) @ nvfp4_attention_sm120_quantize</code> |
| <a id="decision-535f2d9f54e6"></a><code>stride_bz_output</code> | <code>output.stride(0) @ nvfp4_attention_sm120_quantize</code> |
| <a id="decision-483157f7ef7d"></a><code>stride_bz_output_sf</code> | <code>output_sf.stride(0) @ nvfp4_attention_sm120_quantize</code> |
| <a id="decision-c994465d1168"></a><code>swizzle_alignment</code> | <code>head_dim * 8 @ sm90_fp8_mqa_logits</code> |
| <a id="decision-790e04f74c25"></a><code>tileNbAtomBx2</code> | <code>exactDiv(tokensPerTile,kernelQmmaShape.n * 2) @ mla_sm120</code> |
| <a id="decision-a17917cb1e21"></a><code>tileNbInstK</code> | <code>exactDiv(tokensPerTile,kernelQmmaShape.k) @ mla_sm120</code> |
| <a id="decision-966a00a21cab"></a><code>tile_size_per_bdx</code> | <code>GROUP_SIZE == 1 ?(sizeof(DTypeKV)== 1 ? 2U:4U):1U，DTypeKV=typename Params::DTypeKV @ decode &#91;!defined(FLASHINFER_ATTENTION_SCHEDULER〕_CUH_)&#93;</code> |
| <a id="decision-f3c2af3eb466"></a><code>tile_size_qo_heads</code> | <code>该取 2 @ decode &#91;!defined(FLASHINFER_ATTENTION_SCHEDULER〕_CUH_)&#93;</code> |
| <a id="decision-fe9b7ad1dc8f"></a><code>token_block_id</code> | <code>blockIdx.x @ nvfp4_attention_sm120_quantize</code> |
| <a id="decision-a6756877ce5d"></a><code>warp_timing_entry_t</code> | <code>dispatch_kernel_param_t&lt;TOKEN_DATA_TYPE,LSA_TEAM_SIZE&gt;::warp_timing_entry_t @ hybrid_ep &#91;defined(HYBRIDEP_ENABLE_WARP_TIMING)&#93;</code> |
| <a id="decision-7ca36090cc0b"></a><code>warpsPerGrp</code> | <code>exactDiv(nbMathWarps,nbMathGrps) @ mla_sm120</code> |

固定源码示例。[hybrid_ep.cuh L1115](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L1115) · [hybrid_ep.cuh L4449](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L4449)

### 生产者、消费者与完成

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-fad819144c46"></a><code>AllLdStThreadsSync</code> | <code>该取 1 @ named_barriers</code> |
| <a id="decision-8646668c3c09"></a><code>BlockStats</code> | <code>Stats&lt;T,1,WARPS_M,WARPS_N,USE_CLUSTER,WHOLE_CTA&gt; @ ln_silu_headers</code> |
| <a id="decision-024e408312e7"></a><code>MAX_BARRIER_SESSIONS</code> | <code>该取 32 @ nccl_ep</code> |
| <a id="decision-6565dbac8f7e"></a><code>NUM_K_TILES</code> | <code>div_ceil(K,MMA_K * WARP_TILE_K) @ hgemm_mma_stage</code> <br> <code>div_ceil(K,WMMA_K * WARP_TILE_K) @ hgemm_wmma_stage</code> |
| <a id="decision-1945cf59b53e"></a><code>NUM_OF_DATA_PIPELINE_PER_BLOCK</code> | <code>multinode_layout ? 1:2，multinode_layout=(NUM_LSA_TEAMS != 1) @ hybrid_ep</code> |
| <a id="decision-0e7dcb14a438"></a><code>NUM_OF_STAGES_G2S_PER_PIPELINE</code> | <code>NUM_OF_STAGES_G2S / NUM_OF_DATA_PIPELINE_PER_BLOCK @ hybrid_ep</code> |
| <a id="decision-14cd5353a44b"></a><code>NUM_OF_STAGES_G2S_PER_WARP</code> | <code>NUM_OF_STAGES_G2S / INTER_NODE_G2S_GROUP::warp_size() @ hybrid_ep</code> |
| <a id="decision-323d7c634de3"></a><code>NUM_OF_STAGES_S2G_PER_PIPELINE</code> | <code>NUM_OF_STAGES_S2G / NUM_OF_DATA_PIPELINE_PER_BLOCK @ hybrid_ep</code> |
| <a id="decision-84319b49c5d4"></a><code>NUM_OF_THREADS_PER_PIPELINE</code> | <code>(INTER_NODE_RED_GROUP::warp_size()/ NUM_OF_DATA_PIPELINE_PER_BLOCK)* WARP_SIZE，WARP_SIZE=32 @ hybrid_ep</code> |
| <a id="decision-99b77a4c382a"></a><code>NUM_STAGES</code> | <code>该取 1 @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> <br> <code>该取 2 @ mla &#91;defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> <br> <code>该取 4 @ quantization_utils &#91;TmaKernelTraitsTwoBytes&#93;</code> <br> <code>该取 6 @ quantization_utils &#91;TmaKernelTraits&#93;</code> |
| <a id="decision-5a67e8d40ce4"></a><code>NUM_THREADS</code> | <code>该取 256 @ hgemm_wgmma_fp16acc_stages_tn &#91;defined(NO_WGMMA_HGEMM_BIN), defined(FLASHINFER_MLA_FA2_CUH_), !defined(NO_WGMMA_HGEMM_BIN), else of (!defined(NO_WGMMA_HGEMM_BIN))&#93;</code> |
| <a id="decision-53412d120e78"></a><code>STAGES_PER_PIPELINE</code> | <code>NUM_OF_STAGES / NUM_PIPELINES @ hybrid_ep</code> |
| <a id="decision-653f18dfa0b9"></a><code>STATE_STAGES</code> | <code>(numPasses == 1)? 1:2，numPasses=DIM_PER_CTA / ROWS_PER_PASS @ kernel_selective_state_update_mtp_simple</code> |
| <a id="decision-b89db0559d0b"></a><code>THREADS_PER_CTA</code> | <code>THREADS_PER_PIPELINE * PIPELINE_PER_CTA，THREADS_PER_PIPELINE=THREADS_PER_UNIT * UNIT_PER_PIPELINE @ trtllm_alltoall_prepare</code> |
| <a id="decision-d48b0d7b64c8"></a><code>THREADS_PER_PIPELINE</code> | <code>THREADS_PER_UNIT * UNIT_PER_PIPELINE @ trtllm_alltoall_prepare</code> |
| <a id="decision-4e23539a0780"></a><code>TMA_BARRIER_SECTION_SIZE</code> | <code>该取 1024 @ quantization_utils</code> |
| <a id="decision-050ab47b8a1c"></a><code>WARP_TILE_K</code> | <code>该取 1 @ hgemm_wmma_stage</code> <br> <code>该取 2 @ hgemm_mma_stage &#91;defined(NO_MMA_HGEMM_BIN), else of (!defined(NO_MMA_HGEMM_BIN)〕〕)&#93;</code> |
| <a id="decision-784e5029b584"></a><code>WarpStats</code> | <code>Stats&lt;T,1,WARPS_M,1,USE_CLUSTER,WHOLE_CTA&gt; @ ln_silu_headers</code> |
| <a id="decision-83175c994397"></a><code>barrier</code> | <code>cuda::barrier&lt;cuda::thread_scope_block&gt; @ hgemm_wgmma_fp16acc_stages_tn</code> |
| <a id="decision-b99ad4b767ad"></a><code>block_id</code> | <code>cluster.block_rank() @ fast_topk_clusters_exact &#91;defined(FLASHINFER_TOPK_CLUSTERS_CUH_), defined(__CUDA_ARCH__), !defined(__CUDA_ARCH__) &#124;&#124; __CUDA_ARCH__ &gt;= 900&#93;</code> |
| <a id="decision-1efefaeb55b5"></a><code>entry_barrier_arbitrary</code> | <code>该取 4 @ ln_silu_headers</code> <br> <code>该取 5 @ ln_silu_headers</code> |
| <a id="decision-7be259cb7a31"></a><code>indices_stride</code> | <code>static_cast&lt;int&gt;(indices.stride(0)) @ flashinfer_fast_topk_clusters_binding</code> |
| <a id="decision-12a8454db21c"></a><code>logit_stride</code> | <code>static_cast&lt;int&gt;(logits.stride(0)) @ flashinfer_fast_topk_clusters_binding</code> |
| <a id="decision-f35e241f4eb2"></a><code>next_stage_idx</code> | <code>(iter + 1)% kNumStages @ nixl_ep_ht</code> |
| <a id="decision-0e81df41b97a"></a><code>num_blocks_k</code> | <code>K / BK @ hgemm_wgmma_fp16acc_stages_tn</code> |
| <a id="decision-afb175ce9047"></a><code>num_stages_default</code> | <code>该取 2 @ kernel_config</code> |
| <a id="decision-78e29997fbec"></a><code>num_stages_extended</code> | <code>该取 3 @ kernel_config</code> |
| <a id="decision-075bebd5a828"></a><code>ovf_stride</code> | <code>static_cast&lt;int&gt;(cached_overflow.stride(0))/(4 * n_clusters)，n_clusters=static_cast&lt;int&gt;(num_clusters) @ flashinfer_fast_topk_clusters_binding</code> |
| <a id="decision-96216ce3bcfd"></a><code>page_table_stride</code> | <code>static_cast&lt;int&gt;(page_table.stride(0)) @ flashinfer_fast_topk_clusters_binding</code> |
| <a id="decision-dc3f0dcc0b60"></a><code>s_a_mma_k_store_offset</code> | <code>K_STAGE * BM *(BK + A_PAD)，BM=MMA_M * MMA_TILE_M * WARP_TILE_M, BK=MMA_K @ hgemm_mma_stage</code> |
| <a id="decision-ce0aa3d1458d"></a><code>s_a_stage_offset</code> | <code>BM * BK，BM=MMA_M * MMA_TILE_M * VAL_TILE_M, BK=MMA_K @ notes-v2</code> <br> <code>BM *(BK + A_PAD)，BM=MMA_M * MMA_TILE_M * WARP_TILE_M, BK=MMA_K @ hgemm_mma_stage</code> <br> <code>BM *(BK + A_PAD)，BM=WMMA_M * WMMA_TILE_M * WARP_TILE_M, BK=WMMA_K * WARP_TILE_K @ hgemm_wmma_stage</code> <br> <code>BM *(BK + A_PAD)，BM=WMMA_M * WMMA_TILE_M * WARP_TILE_M, BK=WMMA_K @ hgemm_wmma_stage</code> |
| <a id="decision-532c4547364d"></a><code>s_b_mma_k_store_offset</code> | <code>K_STAGE * BK *(BN + B_PAD)，BN=MMA_N * MMA_TILE_N * WARP_TILE_N, BK=MMA_K @ hgemm_mma_stage</code> <br> <code>K_STAGE * BN *(BK + B_PAD)，BN=MMA_N * MMA_TILE_N * WARP_TILE_N, BK=MMA_K @ hgemm_mma_stage_tn_swizzle_x2</code> |
| <a id="decision-ee748927c2f9"></a><code>s_b_stage_offset</code> | <code>BK *(BN + B_PAD)，BN=MMA_N * MMA_TILE_N * WARP_TILE_N, BK=MMA_K @ hgemm_mma_stage</code> <br> <code>BK *(BN + B_PAD)，BN=WMMA_N * WMMA_TILE_N * WARP_TILE_N, BK=WMMA_K * WARP_TILE_K @ hgemm_wmma_stage</code> <br> <code>BK *(BN + B_PAD)，BN=WMMA_N * WMMA_TILE_N * WARP_TILE_N, BK=WMMA_K @ hgemm_wmma_stage</code> <br> <code>BN * BK，BN=MMA_N * MMA_TILE_N * VAL_TILE_N, BK=MMA_K @ notes-v2</code> <br> <code>BN *(BK + B_PAD)，BN=MMA_N * MMA_TILE_N * WARP_TILE_N, BK=MMA_K @ hgemm_mma_stage_tn</code> |
| <a id="decision-6e24edaaeace"></a><code>stage_idx</code> | <code>iter % kNumStages @ nixl_ep_ht</code> <br> <code>my_abs_offset % ring_len，ring_len=NUM_OF_STAGES_G2S, my_abs_offset=global_offset + rank_in_batch @ hybrid_ep</code> <br> <code>starting_G2S_index +(my_abs_offset % ring_len)，my_abs_offset=global_offset + rank_in_batch, my_abs_offset=global_offset + rdma_local_rank @ hybrid_ep</code> |
| <a id="decision-caadedd91176"></a><code>stage_idx</code> | <code>starting_G2S_index +(my_abs_offset % ring_len)，my_abs_offset=global_offset + rank_in_batch, ring_len=ending_G2S_index - starting_G2S_index, my_abs_offset=global_offset + rank_in_batch @ hybrid_ep</code> <br> <code>starting_G2S_index +(my_abs_offset % ring_len)，starting_G2S_index=NUM_OF_STAGES_G2S_PER_WARP * INTER_NODE_G2S_GROUP::warp_rank(), ring_len=ending_G2S_index - starting_G2S_index, my_abs_offset=global_offset + rank_in_batch @ hybrid_ep</code> |
| <a id="decision-27725d023682"></a><code>stage_sel</code> | <code>((NUM_K_TILES -(K_STAGE - 1)+ k)% K_STAGE)，NUM_K_TILES=div_ceil(K, WMMA_K * WARP_TILE_K) @ hgemm_wmma_stage</code> <br> <code>((NUM_K_TILES -(K_STAGE - 1)+ k)% K_STAGE)，NUM_K_TILES=div_ceil(K, WMMA_K) @ hgemm_wmma_stage</code> |
| <a id="decision-b0c9060b477c"></a><code>stages_i</code> | <code>static_cast&lt;int&gt;(stages) @ ffpa_attn_api &#91;defined(ENABLE_FFPA_CUDA_IMPL)&#93;</code> |
| <a id="decision-a259414db3ab"></a><code>thread_rank_within_pipeline</code> | <code>INTER_NODE_RED_GROUP::thread_rank()% NUM_OF_THREADS_PER_PIPELINE，NUM_OF_THREADS_PER_PIPELINE=(INTER_NODE_RED_GROUP::warp_size() / NUM_OF_DATA_PIPELINE_PER_BLOCK) * WARP_SIZE @ hybrid_ep</code> |
| <a id="decision-093a40a7eb85"></a><code>token_tail_S2G_stage_stride</code> | <code>tail_hidden_dim / 2，tail_hidden_dim=hidden_dim &gt; COMBINE_REG_HEAD_HIDDEN_DIM ? (hidden_dim - COMBINE_REG_HEAD_HIDDEN_DIM) : 0 @ hybrid_ep</code> |
| <a id="decision-86ad21a319dc"></a><code>warp</code> | <code>tid / WARP_SIZE，tid=threadIdx.x % WARPGROUP_SIZE @ hgemm_wgmma_fp16acc_stages_tn</code> |
| <a id="decision-77860a932acf"></a><code>warp_idx</code> | <code>threadIdx.x / 32 @ fast_topk_clusters_exact &#91;defined(FLASHINFER_TOPK_CLUSTERS_CUH_)&#93;</code> |
| <a id="decision-0884327f9910"></a><code>warp_rank_within_pipeline</code> | <code>thread_rank_within_pipeline / WARP_SIZE，WARP_SIZE=32, thread_rank_within_pipeline=INTER_NODE_RED_GROUP::thread_rank() % NUM_OF_THREADS_PER_PIPELINE @ hybrid_ep</code> |

固定源码示例。[hybrid_ep.cuh L1080](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L1080) · [hybrid_ep.cuh L1599](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L1599)

### 返回值、状态与作用域

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-48b40efb765a"></a><code>BLOCK_GROUP_IDX_SHIFT</code> | <code>该取 12 @ profiler &#91;defined(FLASHINFER_PROFILER_CUH_)&#93;</code> |
| <a id="decision-1b144dff660a"></a><code>BLOCK_SIZE</code> | <code>该取 32 @ ln_silu_headers</code> <br> <code>该取 512 @ air_top_p</code> |
| <a id="decision-4069f13f83d3"></a><code>BLOCK_SIZE_M</code> | <code>该取 64 @ config</code> |
| <a id="decision-154fdc41875c"></a><code>BYTES_PER_128B_BLOCK</code> | <code>该取 128 @ moeCommKernelsCommon</code> |
| <a id="decision-41fdd58abbf8"></a><code>BYTES_PER_16B_BLOCK</code> | <code>该取 16 @ moeCommKernelsCommon</code> |
| <a id="decision-bbd600432333"></a><code>BlockScan</code> | <code>cub::BlockScan&lt;int,MAX_BUCKET_SIZE&gt;，MAX_BUCKET_SIZE=256 @ plan</code> |
| <a id="decision-e2568ff7a63a"></a><code>DEFAULT_BLOCK_SIZE</code> | <code>该取 512 @ trtllm_allreduce</code> |
| <a id="decision-d77c8c7df136"></a><code>GPU_BUF_SIZE</code> | <code>2*1024*1024 @ net</code> |
| <a id="decision-06583a3b29dd"></a><code>GROUP_COUNT_PER_BLOCK</code> | <code>该取 8 @ trtllm_alltoall</code> |
| <a id="decision-048fb60ff197"></a><code>InterCTASync</code> | <code>InterCTASync&lt;CTAS_PER_ROW&gt; @ ln_utils</code> |
| <a id="decision-eedeeaeb1712"></a><code>MAX_ALL_REDUCE_BLOCKS</code> | <code>该取 24 @ trtllm_allreduce</code> |
| <a id="decision-d0b8e9b2ff2e"></a><code>MAX_GROUP_COUNT_PER_BLOCK</code> | <code>该取 8 @ moeCommKernelsCommon</code> |
| <a id="decision-7481ffbcb3b6"></a><code>NUM_BLOCKS</code> | <code>(N + 256 - 1)/ 256 @ histogram</code> |
| <a id="decision-851e440bbf4a"></a><code>NUM_DECODE_KERNELS</code> | <code>该取 5 @ cudnn_sdpa_kernel_launcher</code> |
| <a id="decision-820fba9917b1"></a><code>PAGE_BLOCK_SIZE</code> | <code>该取 64 @ config</code> |
| <a id="decision-47f3676222e4"></a><code>REDUCTION_MEM_SIZE</code> | <code>128 * 1024 @ cudnn_sdpa_kernel_launcher</code> |
| <a id="decision-4a1b4c85c1b7"></a><code>ROWS_PER_BLOCK</code> | <code>该取 4 @ kernel_selective_state_update_stp</code> |
| <a id="decision-3b9f6e50eb72"></a><code>T_scalar</code> | <code>packed_as&lt;T,1&gt;::type @ norm &#91;defined(FLASHINFER_NORM_CUH_)&#93;</code> |
| <a id="decision-4ddbe3feb947"></a><code>blockId</code> | <code>blockIdx.x @ nms</code> |
| <a id="decision-ab5e723958b8"></a><code>block_idx_g</code> | <code>idx / pbs，idx=(idx_raw &gt;= 0) ? idx_raw : 0 @ decode_dsv3_2_kernel</code> <br> <code>idx / section_pbs，section_pbs=is_extra ? pbs_extra : pbs, idx=idx_raw @ decode_dsv4_kernel</code> <br> <code>idx / section_pbs，section_pbs=is_extra ? pbs_extra : pbs, idx=idx_raw, idx=(idx_raw &gt;= 0) ? idx_raw : 0 @ decode_dsv4_kernel</code> |
| <a id="decision-a750d4df0b8e"></a><code>block_n</code> | <code>该取 128 @ mega_moe</code> |
| <a id="decision-899a79044ef2"></a><code>block_size</code> | <code>该取 384 @ fused_dit_layernorm &#91;defined(FLASHINFER_FUSED_DIT_LAYERNORM_CUH_)&#93;</code> |
| <a id="decision-b207f8fb2bc8"></a><code>block_y</code> | <code>blockIdx.x @ mat_transpose</code> |
| <a id="decision-84bacb08e650"></a><code>blocks</code> | <code>prop.multiProcessorCount @ gpu_pipe_microbench</code> |
| <a id="decision-895389ec06d6"></a><code>device_mem_vector_t</code> | <code>std::vector&lt;ucp_device_mem_list_elem_t&gt; @ mem_list &#91;defined(HAVE_UCX_GPU_DEVICE_API)&#93;</code> |
| <a id="decision-150328f2d431"></a><code>h_block_idx</code> | <code>blockIdx.y @ decode_dsv3_2_kernel</code> |
| <a id="decision-16fbae2b10db"></a><code>kBlockSize</code> | <code>该取 128 @ dsv3_router_gemm</code> <br> <code>该取 256 @ api_log_stats</code> |
| <a id="decision-edf9301a208b"></a><code>kBlocksPerSM</code> | <code>该取 10 @ invoke_selective_state_update_mtp &#91;defined(FLASHINFER_MAMBA_INVOKE_SELECTIVE_STATE_UPDATE_MTP_CUH_)&#93;</code> |
| <a id="decision-a2abb08d5b3d"></a><code>kMaxBlocks</code> | <code>该取 36 @ vllm_custom_all_reduce</code> |
| <a id="decision-df4a44b6b49c"></a><code>kMaxDevices</code> | <code>该取 16 @ fused_sampler_temperature</code> |
| <a id="decision-f0b31fda9b34"></a><code>kMaxItersPerBlock</code> | <code>该取 16 @ fused_sampler_temperature</code> |
| <a id="decision-0e22eaf442f9"></a><code>kMinHistoryTokensPerBlock</code> | <code>该取 128 @ common</code> |
| <a id="decision-2a763b2bd631"></a><code>kNumMaxTopK</code> | <code>该取 9 @ low_latency</code> |
| <a id="decision-5efe7f2a4d79"></a><code>kUseGammaBeta</code> | <code>LayerNormModeTrait&lt;mode&gt;::use_gamma_beta @ fused_dit_layernorm &#91;defined(FLASHINFER_FUSED_DIT_LAYERNORM_CUH_)&#93;</code> |
| <a id="decision-1001dbe9b9f4"></a><code>k_elems_per_k_iteration</code> | <code>VPT * kBlockSize @ dsv3_router_gemm</code> |
| <a id="decision-ba1c909c3083"></a><code>load_block_m</code> | <code>block_m / 2 @ mega_moe</code> |
| <a id="decision-1fa0b683cb85"></a><code>mArch</code> | <code>__CUDA_ARCH__ / 10 @ arch_condition &#91;defined(FLASHINFER_ARCH_CONDITION_H_), defined(__CUDA_ARCH__)&#93;</code> <br> <code>该取 0 @ arch_condition &#91;defined(FLASHINFER_ARCH_CONDITION_H_), defined(__CUDA_ARCH__), else of (defined(__CUDA_ARCH__))&#93;</code> |
| <a id="decision-8c20d3240ad4"></a><code>mMajor</code> | <code>__CUDA_ARCH__ / 100 @ arch_condition &#91;defined(FLASHINFER_ARCH_CONDITION_H_), defined(__CUDA_ARCH__)&#93;</code> <br> <code>该取 0 @ arch_condition &#91;defined(FLASHINFER_ARCH_CONDITION_H_), defined(__CUDA_ARCH__), else of (defined(__CUDA_ARCH__))&#93;</code> |
| <a id="decision-24b07ff5611e"></a><code>mxfp8_block_size</code> | <code>该取 32 @ ln_fwd_silu_kernel</code> |
| <a id="decision-fcb89a26b771"></a><code>nGpus</code> | <code>(gpu == -1)? system-&gt;nodes&#91;GPU&#93;.count:1 @ search</code> |
| <a id="decision-0006b778e8ec"></a><code>n_blocks_per_row</code> | <code>pick_n_blocks_per_row(batch_size,::hpc::get_sm_count(),kNmax)，kNmax=kMaxBlocksPerBatch&lt;kMaxTopK&gt; @ fused_sampler</code> <br> <code>pick_n_blocks_per_row(batch_size,n_max_per_row)，n_max_per_row=::hpc::get_sm_count() @ fused_sampler_temperature</code> |
| <a id="decision-80002c325f65"></a><code>numMantissa</code> | <code>该取 23 @ air_top_p</code> |
| <a id="decision-2ce5160551a0"></a><code>num_l1_n_blocks</code> | <code>(2 * intermediate_hidden)/ block_n @ mega_moe</code> |
| <a id="decision-741f1b9415b0"></a><code>num_m_block</code> | <code>(params.seqlen_q + Kernel_traits::kBlockM - 1)/ Kernel_traits::kBlockM @ flash_fwd_launch_template</code> |
| <a id="decision-f09d697d6c14"></a><code>num_mma_elem_bytes</code> | <code>get_num_mma_elem_bytes(mma_kind) @ mega_moe</code> |
| <a id="decision-85ba10721542"></a><code>num_n_block</code> | <code>(params.seqlen_k + Kernel_traits::kBlockN - 1)/ Kernel_traits::kBlockN @ flash_bwd_launch_template</code> |
| <a id="decision-f9140a2f66b8"></a><code>num_scalars</code> | <code>SINGLE_CTA ? 5:4 @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> |
| <a id="decision-b874000bc7ee"></a><code>nvfp4_block_size</code> | <code>该取 16 @ ln_fwd_silu_kernel</code> |
| <a id="decision-05b9a45e7a51"></a><code>pair_block_idx</code> | <code>blockIdx.x @ moe_bgmv_impl</code> |
| <a id="decision-e8416b31f4f6"></a><code>pairs_per_block_decode</code> | <code>该取 4 @ kernel_config</code> |
| <a id="decision-07077c7c3085"></a><code>pairs_per_block_prefill</code> | <code>该取 1 @ kernel_config</code> |
| <a id="decision-d0e544dee86b"></a><code>use_gamma_beta</code> | <code>(mode == FusedLayerNormMode::GATE_RESIDUAL_GAMMA_BETA) @ fused_dit_layernorm &#91;defined(FLASHINFER_FUSED_DIT_LAYERNORM_CUH_)&#93;</code> |

固定源码示例。[flash_fwd_launch_template.h L106](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/flash_attn/src/flash_fwd_launch_template.h#L106) · [flash_bwd_launch_template.h L74](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/flash_bwd_launch_template.h#L74)

### 存储空间、地址与对齐

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-fc6ba9fe48e2"></a><code>GIN_ALIGNMENT</code> | <code>该取 4096 @ nccl_ep</code> |
| <a id="decision-2c600b90aad2"></a><code>INTS_PER_128B_BLOCK</code> | <code>BYTES_PER_128B_BLOCK / sizeof(int)，BYTES_PER_128B_BLOCK=128 @ moeCommKernelsCommon</code> |
| <a id="decision-33cbb9778eb3"></a><code>KV_SCALE_GMEM_OFFSET</code> | <code>D_NOPE + D_ROPE * sizeof(bf16)，D_NOPE=448, D_ROPE=64 @ kv_cache_traits</code> <br> <code>D_NOPE，D_NOPE=512 @ kv_cache_traits</code> |
| <a id="decision-1d0eceda31f8"></a><code>KV_SMEM_STRIDE</code> | <code>D_NOPE + 16，D_NOPE=448 @ kv_cache_traits</code> <br> <code>D_NOPE + SCALE_BYTES_PER_TOKEN，D_NOPE=512, SCALE_BYTES_PER_TOKEN=NUM_SCALES * sizeof(float) @ kv_cache_traits</code> <br> <code>KV::KV_SMEM_STRIDE，KV=KVCacheTraits&lt;MT&gt; @ decode_dsv3_2_kernel</code> |
| <a id="decision-bd3bd895e02d"></a><code>NUM_STAGES_SMEM</code> | <code>该取 2 @ utils &#91;defined(FLASHINFER_UTILS_CUH_)&#93;</code> |
| <a id="decision-cf44f30edac5"></a><code>NUM_WARPS_KV</code> | <code>kBf16VOSplit ? 2:get_num_warps_kv(CTA_TILE_Q)，kBf16VOSplit=(sizeof(DTypeKV) &lt;= 2) &amp;&amp; !is_fp4_type_v&lt;DTypeKV&gt; &amp;&amp; (HEAD_DIM_VO &gt;= 512) &amp;&amp; (CTA_TILE_Q == 32) @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> <br> <code>kBf16VOSplit ? 2:get_num_warps_kv(CTA_TILE_Q)，kBf16VOSplit=(sizeof(DTypeKV) == 2) &amp;&amp; (HEAD_DIM_VO &gt;= 512) &amp;&amp; (CTA_TILE_Q == 32) @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-70dc2e6ec8d8"></a><code>NUM_WARPS_Q</code> | <code>kBf16VOSplit ? 2:get_num_warps_q(CTA_TILE_Q)，kBf16VOSplit=(sizeof(DTypeKV) &lt;= 2) &amp;&amp; !is_fp4_type_v&lt;DTypeKV&gt; &amp;&amp; (HEAD_DIM_VO &gt;= 512) &amp;&amp; (CTA_TILE_Q == 32) @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> <br> <code>kBf16VOSplit ? 2:get_num_warps_q(CTA_TILE_Q)，kBf16VOSplit=(sizeof(DTypeKV) == 2) &amp;&amp; (HEAD_DIM_VO &gt;= 512) &amp;&amp; (CTA_TILE_Q == 32) @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-0bf3cb635495"></a><code>REDUCE_GRP_STRIDE</code> | <code>N_MATH_WARPS * HPB @ smem_layout</code> |
| <a id="decision-06c9b2f2616a"></a><code>SCALE_BYTES_PER_TOKEN</code> | <code>NUM_SCALES * sizeof(float)，NUM_SCALES=D_NOPE / QUANT_TILE @ kv_cache_traits</code> |
| <a id="decision-921f18eba81b"></a><code>SCALE_OFFSET</code> | <code>UNIT_SIZE * UNIT_PER_ITER * sizeof(int)，UNIT_SIZE=UNIT_SIZE_INPUT @ trtllm_alltoall_prepare</code> |
| <a id="decision-7d38ac612610"></a><code>SMEM_KV_SCALE_BUF</code> | <code>NEED_SCALE_BUF ? BI * KV::SCALE_BYTES_PER_TOKEN:0，KV=KVCacheTraits&lt;MT&gt;, NEED_SCALE_BUF=(KV::KV_SMEM_COPY_BYTES &lt; KV::KV_SCALE_GMEM_OFFSET + KV::SCALE_BYTES_PER_TOKEN) @ smem_layout</code> |
| <a id="decision-3fd64e2aa313"></a><code>SMEM_PER_STAGE_GROUP</code> | <code>4 *(16 * 64 + 8 * 64)* 2 @ tinygemm2</code> |
| <a id="decision-2301ebc0e529"></a><code>SMEM_STAGE_SIZE</code> | <code>SMEM_ROWS * SMEM_COLS，SMEM_ROWS=TMA_ROW_TILE, SMEM_COLS=8 * TMA_COL_TILE @ quantization_utils</code> |
| <a id="decision-98ae545844a5"></a><code>SMEM_STRIDE</code> | <code>KV::KV_SMEM_STRIDE，KV=KVCacheTraits&lt;MT&gt; @ kv_cache_io</code> |
| <a id="decision-070b4af99353"></a><code>UINT64_PER_128B_BLOCK</code> | <code>BYTES_PER_128B_BLOCK / sizeof(uint64_t)，BYTES_PER_128B_BLOCK=128 @ moeCommKernelsCommon</code> |
| <a id="decision-cd257a109132"></a><code>WFP8_PARITY_STRIDE</code> | <code>LMG::N_HG * WFP8_GRP_SIZE，LMG=SmemLayoutMG&lt;MT, CM&gt;, N_HG=LMG::N_HG, WFP8_GRP_SIZE=HPB * (BI + 16) @ smem_layout</code> |
| <a id="decision-4e0dfe6dcb39"></a><code>WSC_GRP_STRIDE</code> | <code>CT::N_V_CHUNKS * HPB，CT=ComputeTraits&lt;MT, CM&gt; @ smem_layout</code> |
| <a id="decision-aca353ec95c2"></a><code>alignment</code> | <code>该取 128 @ kernel_selective_state_update_mtp_async_horizontal</code> <br> <code>该取 32 @ fp4_gemm_cutlass</code> |
| <a id="decision-3c05fcfc64ae"></a><code>kCudaMemAlign</code> | <code>该取 128 @ workspace</code> |
| <a id="decision-8840fddfd9c9"></a><code>kDtypePerInt4</code> | <code>sizeof(int4)/ sizeof(dtype_t) @ nixl_ep_ht</code> |
| <a id="decision-28e3141acc3c"></a><code>kELTS_PER_THREAD</code> | <code>sizeof(PackedType)/ sizeof(T) @ trtllm_mnnvl_allreduce</code> |
| <a id="decision-b8fe60c97863"></a><code>kKSmemMaxSize</code> | <code>K_smem_size * 2，K_smem_size=((kHeadDim / kMmaAtomK) * (Bc * (kMmaAtomK + kPadK))) @ launch_templates &#91;defined(ENABLE_FFPA_PERSIST_KV_G2S)&#93;</code> |
| <a id="decision-0589254486a1"></a><code>kNumBF16PerWarpBytes</code> | <code>32 * kNumRecvUnrolls * kNumElemsPerInt4 * 2，kNumElemsPerInt4=sizeof(int4) / sizeof(nv_bfloat16), kNumRecvUnrolls=2 @ low_latency</code> |
| <a id="decision-f979c99f10f7"></a><code>kQKSmemMaxSize</code> | <code>(Q_smem_size + K_smem_size)，Q_smem_size=((kHeadDim / kMmaAtomK) * (Br * (kMmaAtomK + kPadQ))), K_smem_size=((kHeadDim / kMmaAtomK) * (Bc * (kMmaAtomK + kPadK))), Q_smem_size=((kPersistQg2s ? (kHeadDim / kMmaAtomK) : kStageQK) * (Br * (kMmaAtomK + kPadQ))) * 2, K_smem_size=((kStageQK) * (Bc * (kMmaAtomK + kPadK))) * 2 @ launch_templates &#91;defined(ENABLE_FFPA_PERSIST_KV_G2S)&#93;</code> |
| <a id="decision-532a7be56605"></a><code>kQKSmemMaxSize</code> | <code>(Q_smem_size + K_smem_size)，Q_smem_size=((kHeadDim / kMmaAtomK) * (Br * (kMmaAtomK + kPadQ))), K_smem_size=((kHeadDim / kMmaAtomK) * (Bc * (kMmaAtomK + kPadK))), Q_smem_size=((kPersistQg2s ? (kHeadDim / kMmaAtomK) : kStageQK) * (Br * (kMmaAtomK + kPadQ))) * 2, K_smem_size=((kStageQK) * (Bc * (kMmaAtomK + kPadK))) * 2, Q_smem_size=((kPersistQg2s ? (kHeadDim / kMmaAtomK) : kStageQK) * (Br * (kMmaAtomK + kPadQ))) * 2, K_smem_size=((kStageQK) * (Bc * (kMmaAtomK + kPadK))) * 2 @ launch_templates &#91;defined(ENABLE_FFPA_PERSIST_KV_G2S), else of (defined(ENABLE_FFPA_PERSIST_KV_G2S))&#93;</code> |
| <a id="decision-9aacdc7c185d"></a><code>kQSmemMaxSize</code> | <code>Q_smem_size * 2，Q_smem_size=((kHeadDim / kMmaAtomK) * (Br * (kMmaAtomK + kPadQ))) @ launch_templates &#91;defined(ENABLE_FFPA_PERSIST_KV_G2S)&#93;</code> |
| <a id="decision-343e5ec51df9"></a><code>kVSmemMaxSize</code> | <code>V_smem_size * 2，V_smem_size=((kHeadDim / (kMmaAtomN * 2)) * (Bc * (kMmaAtomN * 2 + kPadV))) @ launch_templates &#91;defined(ENABLE_FFPA_PERSIST_KV_G2S)&#93;</code> <br> <code>V_smem_size，V_smem_size=((kHeadDim / (kMmaAtomN * 2)) * (Bc * (kMmaAtomN * 2 + kPadV))), V_smem_size=(kStagePV * (Bc * (kMmaAtomN * 2 + kPadV))) * 2 @ launch_templates &#91;defined(ENABLE_FFPA_PERSIST_KV_G2S)&#93;</code> |
| <a id="decision-54655d74c6f7"></a><code>kVSmemMaxSize</code> | <code>V_smem_size，V_smem_size=((kHeadDim / (kMmaAtomN * 2)) * (Bc * (kMmaAtomN * 2 + kPadV))), V_smem_size=(kStagePV * (Bc * (kMmaAtomN * 2 + kPadV))) * 2, V_smem_size=(kStagePV * (Bc * (kMmaAtomN * 2 + kPadV))) * 2 @ launch_templates &#91;defined(ENABLE_FFPA_PERSIST_KV_G2S), else of (defined(ENABLE_FFPA_PERSIST_KV_G2S))&#93;</code> |
| <a id="decision-d174861d80f2"></a><code>max_smem_per_threadblock</code> | <code>max_smem_per_sm / num_ctas_per_sm，num_ctas_per_sm=max_smem_per_sm &gt; (16 * HEAD_DIM_QK * sizeof(DTypeQ_D) * 16) ? 2 : 1 @ batch_pod &#91;!defined(FLASHINFER〕_POD_CUH_)&#93;</code> |
| <a id="decision-41ff48da868a"></a><code>max_smem_per_threadblock_p</code> | <code>max_smem_per_sm / num_ctas_per_sm_p，num_ctas_per_sm_p=max_smem_per_sm &gt; (16 * HEAD_DIM_QK * sizeof(DTypeQ_P) * 16) ? 2 : 1 @ pod &#91;defined(FLASHINFER_POD_CUH_)&#93;</code> |
| <a id="decision-0e6d2b54fc77"></a><code>numDecodeWarps</code> | <code>hiddenBf16Int4Pad /(kNumRecvUnrolls * 32)，kNumRecvUnrolls=2, hiddenBf16Int4Pad=align(static_cast&lt;int&gt;(hiddenBf16Int4), 32 * kNumSendUnrolls) @ low_latency</code> |
| <a id="decision-839a458e3e4b"></a><code>num_elements</code> | <code>size / sizeof(uint32_t)，size=4 * 1024 @ single_write_test</code> |
| <a id="decision-5d322cc9fde0"></a><code>num_smem_stages</code> | <code>KTraits::NUM_SMEM_STAGES @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> <br> <code>该取 4 @ cascade &#91;defined(FLASHINFER_CASCADE_CUH_)&#93;</code> |
| <a id="decision-dd1920b68cf3"></a><code>packed_tile_t</code> | <code>PackedAligned&lt;state_t,elemsPerTileMember&gt;，elemsPerTileMember=sramReadsPerThreadPerTile * stateValuesPerBank @ kernel_selective_state_update_mtp_async_horizontal</code> |
| <a id="decision-b5ac234d7595"></a><code>partsPerWarpInst</code> | <code>exactDiv(grainBytesSmem * warp_size,partBytes) @ mhaUtils</code> |
| <a id="decision-b869abc915e8"></a><code>registered_string</code> | <code>registered_string_in&lt;domain::global&gt; @ nvtx3 &#91;defined(NVTX3_CPP_DEFINITIONS_V1_0), !defined(NVTX3_CPP_DEFINITIONS_V1_0)&#93;</code> |
| <a id="decision-31c745973596"></a><code>scalarSize</code> | <code>sizeof(T) @ reduce_copy__impl &#91;defined(_NCCL_DEVICE_REDUCE_COPY__IMPL_H_), defined(__CUDACC_EXTENDED_LAMBDA__), NCCL_CHECK_CUDACC &amp;&amp; defined(__CUDACC_EXTENDED_LAMBDA__)&#93;</code> |
| <a id="decision-aa441b5b78ad"></a><code>smemSizePerWarp</code> | <code>ncclTmaShmemScratchWarpSize() @ all_gather &#91;defined(NCCL_DEVICE_SYMMETRIC_PRIMITIVES_H_)&#93;</code> |
| <a id="decision-4873bf758a37"></a><code>smem_a_size_per_stage</code> | <code>load_block_m * block_k * num_mma_elem_bytes，num_mma_elem_bytes=get_num_mma_elem_bytes(mma_kind), load_block_m=block_m / 2 @ mega_moe</code> |
| <a id="decision-143892b532cb"></a><code>smem_b_size_per_stage</code> | <code>block_n * block_k * num_mma_elem_bytes，num_mma_elem_bytes=get_num_mma_elem_bytes(mma_kind) @ mega_moe</code> |
| <a id="decision-0df7a98e2139"></a><code>smem_sfa_per_stage</code> | <code>is_mma_with_sf(mma_kind)? sf_block_m *(block_k / gran_k):0 @ mega_moe</code> |
| <a id="decision-8344a2253044"></a><code>smem_sfb_per_stage</code> | <code>is_mma_with_sf(mma_kind)? sf_block_n *(block_k / gran_k):0 @ mega_moe</code> |
| <a id="decision-71bdda0eb738"></a><code>smem_size_per_stage</code> | <code>smem_a_size_per_stage + smem_b_size_per_stage + smem_sfa_per_stage + smem_sfb_per_stage + 2 * 8，smem_sfa_per_stage=is_mma_with_sf(mma_kind) ? sf_block_m * (block_k / gran_k) : 0, smem_sfb_per_stage=is_mma_with_sf(mma_kind) ? sf_block_n * (block_k / gran_k) : 0, smem_a_size_per_stage=load_block_m * block_k * num_mma_elem_bytes, smem_b_size_per_stage=block_n * block_k * num_mma_elem_bytes @ mega_moe</code> |
| <a id="decision-90813cefb10f"></a><code>vec_alignment</code> | <code>alignof(vec_t&lt;DType,VEC_SIZE&gt;) @ sampling &#91;defined(FLASHINFER_SAMPLING_CUH_)&#93;</code> |
| <a id="decision-7e1786876608"></a><code>warp_smem_Bc</code> | <code>warp_tile_id * kMmaAtomN @ prefill</code> |
| <a id="decision-265e2813c469"></a><code>warp_smem_Br</code> | <code>mma_tile_id *(kMmaAtomM) @ prefill</code> |
| <a id="decision-f50ed06569cc"></a><code>warp_smem_a_m</code> | <code>warp_m *(WMMA_M * WARP_TILE_M)+ i * WMMA_M，warp_m=warp_id / 〈x〉 @ hgemm_wmma；x 取 2、4</code> |
| <a id="decision-dde1c52718da"></a><code>warp_smem_b_n</code> | <code>warp_n *(WMMA_N * WARP_TILE_N)+ j * WMMA_N，warp_n=warp_id % 〈x〉 @ hgemm_wmma；x 取 2、4</code> |
| <a id="decision-8761fe8f92d3"></a><code>warp_smem_d</code> | <code>warp_tile_id * kMmaAtomN @ prefill</code> |
| <a id="decision-091df984313e"></a><code>warp_smem_k</code> | <code>warp_k * WMMA_K @ hgemm_wmma_stage</code> |

固定源码示例。[low_latency.cu L1318](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/low_latency.cu#L1318) · [low_latency.cu L1329](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/low_latency.cu#L1329)

### 坐标、布局与分块

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-cbddfb03b921"></a><code>ACC_TILES</code> | <code>N_V_CHUNKS * NT_PER_WARP_XV，N_V_CHUNKS=KV::D_NOPE / V_CHUNK, NT_PER_WARP_XV=V_CHUNK / 8 / N_MATH_WARPS @ kv_cache_traits</code> |
| <a id="decision-ad9c69005da1"></a><code>BLOCK_DIM</code> | <code>INTER_NODE_GROUP::size()+ INTRA_NODE_G2S_GROUP::size()+ INTRA_NODE_S2G_GROUP::size()，INTER_NODE_GROUP=warp_group&lt;INTER_NODE_GROUP_WARPS, INTER_NODE_GROUP_START&gt;, INTRA_NODE_G2S_GROUP=warp_group&lt;INTRA_NODE_G2S_GROUP_WARPS, INTRA_NODE_G2S_GROUP_START&gt;, INTRA_NODE_S2G_GROUP=warp_group&lt;INTRA_NODE_S2G_GROUP_WARPS, INTRA_NODE_S2G_GROUP_START&gt; @ hybrid_ep</code> |
| <a id="decision-21656e499971"></a><code>BLOCK_DIM</code> | <code>INTRA_NODE_RED_GROUP::size()+ INTER_NODE_RED_GROUP::size()+ INTRA_NODE_G2S_GROUP::size()+ INTER_NODE_G2S_GROUP::size()+ INTER_NODE_RDMA_GROUP::size()，INTRA_NODE_RED_GROUP=warp_group&lt;INTRA_NODE_RED_GROUP_WARPS, INTRA_NODE_RED_GROUP_START&gt;, INTER_NODE_RED_GROUP=warp_group&lt;INTER_NODE_RED_GROUP_WARPS, INTER_NODE_RED_GROUP_START&gt;, INTRA_NODE_G2S_GROUP=warp_group&lt;INTRA_NODE_G2S_GROUP_WARPS, INTRA_NODE_G2S_GROUP_START&gt;, INTER_NODE_G2S_GROUP=warp_group&lt;INTER_NODE_G2S_GROUP_WARPS, INTER_NODE_G2S_GROUP_START&gt;, INTER_NODE_RDMA_GROUP=warp_group&lt;INTER_NODE_RDMA_GROUP_WARPS, INTER_NODE_RDMA_GROUP_START&gt; @ hybrid_ep</code> |
| <a id="decision-a59fa4033ce7"></a><code>BLOCK_THREADS</code> | <code>N_TOTAL_WARPS * 32 @ kv_cache_traits</code> <br> <code>该取 1024 @ sampling &#91;!defined(FLASHINFER_TOPK〕_CUH_)&#93;</code> |
| <a id="decision-93c1fde43ea7"></a><code>BlockScan</code> | <code>cub::BlockScan&lt;int,kThreadPerBlock&gt; @ count</code> |
| <a id="decision-0da432f88efa"></a><code>BlockStats</code> | <code>Stats&lt;T,1,WARPS_M,WARPS_N&gt; @ ln_utils</code> |
| <a id="decision-bcf819ef52d8"></a><code>COLLNET_COPY_THREADS</code> | <code>该取 96 @ all_reduce</code> |
| <a id="decision-0a487b0fe59f"></a><code>COL_STRIDE</code> | <code>Kernel_traits::CTAS * THREADS_PER_WARP @ ln_bwd_kernels</code> |
| <a id="decision-0ca1d9008785"></a><code>CTA_TILE_KV</code> | <code>NUM_MMA_KV * NUM_WARPS_KV * 16 @ prefill &#91;KernelTraits, defined(FLASHINFER_PREFILL_CUH_)&#93;</code> <br> <code>该取 64 @ mla &#91;defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-afe8a600b61e"></a><code>CTA_TILE_Q</code> | <code>该取 128 @ utils &#91;defined(FLASHINFER_UTILS_CUH_)&#93;</code> <br> <code>该取 16 @ pod</code> |
| <a id="decision-e4c4c8a9d36d"></a><code>CTA_TILE_Q_D</code> | <code>该取 16 @ batch_pod</code> |
| <a id="decision-82ad3f7539c6"></a><code>CVT_FP4_ELTS_PER_THREAD</code> | <code>该取 8 @ trtllm_allreduce_fusion</code> |
| <a id="decision-86e841b27bc4"></a><code>DSV3_2_BLOCK_THREADS</code> | <code>DSV3_2_N_TOTAL_WARPS * 32，DSV3_2_N_TOTAL_WARPS=DSV3_2_N_WARPS + DSV3_2_IO_WARPS @ decode_dsv3_2_kernel</code> |
| <a id="decision-54286945ea4a"></a><code>DSV3_2_ENTRIES_PER_WARP</code> | <code>DSV3_2_BI / DSV3_2_N_WARPS，DSV3_2_N_WARPS=8, DSV3_2_BI=DSV3_2_CAND_WINDOW @ decode_dsv3_2_kernel</code> |
| <a id="decision-4391af257a43"></a><code>DSV3_2_IO_THREADS</code> | <code>DSV3_2_IO_WARPS * 32，DSV3_2_IO_WARPS=1 @ decode_dsv3_2_kernel</code> |
| <a id="decision-ded2e1dc1027"></a><code>DSV3_2_IO_WARPS</code> | <code>该取 1 @ decode_dsv3_2_kernel</code> |
| <a id="decision-b1d23d2236e2"></a><code>DSV3_2_MATH_THREADS</code> | <code>DSV3_2_N_WARPS * 32，DSV3_2_N_WARPS=8 @ decode_dsv3_2_kernel</code> |
| <a id="decision-02f33520dbd9"></a><code>DSV3_2_N_TOTAL_WARPS</code> | <code>DSV3_2_N_WARPS + DSV3_2_IO_WARPS，DSV3_2_N_WARPS=8, DSV3_2_IO_WARPS=1 @ decode_dsv3_2_kernel</code> |
| <a id="decision-17f5b2a9e7f0"></a><code>DSV3_2_N_WARPS</code> | <code>该取 8 @ decode_dsv3_2_kernel</code> |
| <a id="decision-fbd9256f7330"></a><code>DSV3_2_QK_N_TILES</code> | <code>DSV3_2_ENTRIES_PER_WARP / 8，DSV3_2_ENTRIES_PER_WARP=DSV3_2_BI / DSV3_2_N_WARPS @ decode_dsv3_2_kernel</code> |
| <a id="decision-ead50795983a"></a><code>DSV4_BLOCK_THREADS</code> | <code>DSV4_N_TOTAL_WARPS * 32，DSV4_N_TOTAL_WARPS=DSV4_N_WARPS + DSV4_IO_WARPS @ decode_dsv4_kernel</code> |
| <a id="decision-fff3877724bd"></a><code>DSV4_ENTRIES_PER_WARP</code> | <code>DSV4_BI / DSV4_N_WARPS，DSV4_N_WARPS=8, DSV4_BI=DSV4_CAND_WINDOW @ decode_dsv4_kernel</code> |
| <a id="decision-22fcb88acbb4"></a><code>DSV4_IO_THREADS</code> | <code>DSV4_IO_WARPS * 32，DSV4_IO_WARPS=1 @ decode_dsv4_kernel</code> |
| <a id="decision-0ea637d31b70"></a><code>DSV4_IO_WARPS</code> | <code>该取 1 @ decode_dsv4_kernel</code> |
| <a id="decision-b5c0dccd698e"></a><code>DSV4_MATH_THREADS</code> | <code>DSV4_N_WARPS * 32，DSV4_N_WARPS=8 @ decode_dsv4_kernel</code> |
| <a id="decision-07185ce2cc80"></a><code>DSV4_N_TOTAL_WARPS</code> | <code>DSV4_N_WARPS + DSV4_IO_WARPS，DSV4_N_WARPS=8, DSV4_IO_WARPS=1 @ decode_dsv4_kernel</code> |
| <a id="decision-1480261b47f8"></a><code>DSV4_N_WARPS</code> | <code>该取 8 @ decode_dsv4_kernel</code> |
| <a id="decision-7078896cdf27"></a><code>DSV4_QK_N_TILES</code> | <code>DSV4_ENTRIES_PER_WARP / 8，DSV4_ENTRIES_PER_WARP=DSV4_BI / DSV4_N_WARPS @ decode_dsv4_kernel</code> |
| <a id="decision-a0cf4b9a668b"></a><code>ELTS_PER_THREAD</code> | <code>该取 8 @ fused_dit_layernorm &#91;defined(FLASHINFER_FUSED_DIT_LAYERNORM_CUH_)&#93;</code> |
| <a id="decision-d89c343fa76c"></a><code>ENTRIES_PER_WARP</code> | <code>BI / N_MATH_WARPS @ kv_cache_traits</code> |
| <a id="decision-baeaa363f0ed"></a><code>FILTERED_TOPK_BLOCK_THREADS</code> | <code>该取 1024 @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> |
| <a id="decision-af9870a8cf34"></a><code>GROUP_STRIDE</code> | <code>HPB * BI @ xv_rope_mma</code> |
| <a id="decision-725dd4e56fd7"></a><code>HEAD_DIM_VO_TILE</code> | <code>NUM_MMA_D_VO_TILE * 16 @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-153cfbd34660"></a><code>INTER_NODE_G2S_GROUP_WARPS</code> | <code>multinode_layout ? 1:2，multinode_layout=(NUM_LSA_TEAMS != 1) @ hybrid_ep</code> |
| <a id="decision-3a1978901885"></a><code>INTER_NODE_RDMA_GROUP_WARPS</code> | <code>multinode_layout ? 1:0，multinode_layout=(NUM_LSA_TEAMS != 1) @ hybrid_ep</code> |
| <a id="decision-057147a13a41"></a><code>INTER_NODE_RED_GROUP_WARPS</code> | <code>该取 4 @ hybrid_ep</code> |
| <a id="decision-7d42d8c1dea6"></a><code>INTRA_NODE_G2S_GROUP_WARPS</code> | <code>multinode_layout ? 1:0，multinode_layout=(NUM_LSA_TEAMS != 1) @ hybrid_ep</code> |
| <a id="decision-ede3f23949d8"></a><code>INTRA_NODE_RED_GROUP_WARPS</code> | <code>multinode_layout ? 4:0，multinode_layout=(NUM_LSA_TEAMS != 1) @ hybrid_ep</code> |
| <a id="decision-8da726ffa867"></a><code>IO_STRIDE</code> | <code>D_NOPE + D_ROPE_C * 2，D_NOPE=KV::D_NOPE, D_ROPE_C=KV::D_ROPE @ decode_dsv4_kernel</code> |
| <a id="decision-53a17faf86bc"></a><code>IO_THREADS</code> | <code>N_IO_WARPS * 32 @ kv_cache_traits</code> |
| <a id="decision-d3b7e5f5fece"></a><code>ITEMS_PER_THREAD</code> | <code>该取 4 @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> |
| <a id="decision-73c5e013515c"></a><code>KV_THR_LAYOUT_COL</code> | <code>SWIZZLE_MODE_KV == SwizzleMode::k128B ? 8:4 @ prefill &#91;KernelTraits, defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-ebab41d9ef41"></a><code>KV_THR_LAYOUT_ROW</code> | <code>KTraits::KV_THR_LAYOUT_ROW @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_), KernelTraits, defined(FLASHINFER_PREFILL_CUH_)&#93;</code> <br> <code>SWIZZLE_MODE_KV == SwizzleMode::k128B ? 4:8 @ prefill &#91;KernelTraits, defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-777dd0473264"></a><code>KV_tile_size</code> | <code>Bc *(kHeadDim + kPad)，Bc=kMmaAtomN * kMmaTileSeqLenK * kValTileSeqLenK @ notes-v2</code> |
| <a id="decision-734f02b21724"></a><code>K_WARP_SIZE</code> | <code>(WARP_SIZE + ROW_PER_WARP - 1)/ ROW_PER_WARP @ hgemv</code> |
| <a id="decision-74adae2b0109"></a><code>K_tile_size</code> | <code>(Bc *(kHeadDim + kPadK))，Bc=kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK, kPadK=8 @ flash_attn_mma_share_kv</code> <br> <code>(kHeadDim / kMmaAtomK)* Bc *(kMmaAtomK + kPadK)，kMmaAtomK=16, Bc=kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK, kPadK=0 @ flash_attn_mma_share_kv_swizzle_qk</code> <br> <code>Bc *(kHeadDim + kPadK)，Bc=kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK @ flash_attn_mma_share_kv</code> <br> <code>Bc *(kMmaAtomK + kPadK)，Bc=kMmaAtomN * kMmaTileSeqLenK * kValTileSeqLenK @ ffpa_attn_fwd</code> |
| <a id="decision-6d540887bbc3"></a><code>K_tile_size</code> | <code>Bc *(kMmaAtomK + kPadK)，Bc=kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK @ flash_attn_mma_tiling_qk</code> |
| <a id="decision-afa41afe6d7a"></a><code>MATH_THREADS</code> | <code>N_MATH_WARPS * 32 @ kv_cache_traits</code> |
| <a id="decision-a6f8028f6c8f"></a><code>MinWarpPerBlock</code> | <code>该取 4 @ all_gather</code> |
| <a id="decision-45507f3128d7"></a><code>N2N_WARPS</code> | <code>INTER_NODE_GROUP::size()/ 32 @ hybrid_ep</code> |
| <a id="decision-c43e07a82500"></a><code>NUM_COMPUTE_WARPS_PER_GROUP</code> | <code>该取 4 @ kernel_selective_state_update_mtp_horizontal</code> |
| <a id="decision-374997d30610"></a><code>NUM_D_VO_TILES</code> | <code>NUM_MMA_D_VO / NUM_MMA_D_VO_TILE @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-6f25cdf378d6"></a><code>NUM_K_TILES</code> | <code>div_ceil(K,BK)，BK=MMA_K @ notes-v2</code> <br> <code>div_ceil(K,MMA_K) @ hgemm_mma</code> <br> <code>div_ceil(K,WMMA_K) @ hgemm_wmma</code> |
| <a id="decision-428b5ba2fa8a"></a><code>NUM_OF_TOTAL_THREADS</code> | <code>NUM_THREADS_PER_BLOCK * NUM_OF_BLOCKS @ hybrid_ep</code> |
| <a id="decision-bead4030409f"></a><code>NUM_OF_WARPS_PER_BLOCK</code> | <code>NUM_THREADS_PER_BLOCK / WARP_SIZE，WARP_SIZE=32 @ hybrid_ep</code> |
| <a id="decision-1c8c32bc4cba"></a><code>NUM_OF_WARPS_PER_BLOCK_SCAN</code> | <code>NUM_THREADS_PER_BLOCK / 32 @ hybrid_ep</code> |
| <a id="decision-d8040d525f3a"></a><code>NUM_THREADS</code> | <code>NUM_WARPS_Q * NUM_WARPS_KV * WARP_SIZE @ prefill &#91;KernelTraits, defined(FLASHINFER_PREFILL_CUH_)&#93;</code> <br> <code>该取 128 @ hgemv</code> <br> <code>该取 384 @ cudnn_sdpa_kernel_launcher</code> <br> <code>该取 512 @ cudnn_sdpa_kernel_launcher</code> |
| <a id="decision-9179f26bdd00"></a><code>NUM_THREADS_PER_SF</code> | <code>SF_VEC_SIZE / ELTS_PER_THREAD_T @ fused_dit_layernorm &#91;defined(FLASHINFER_FUSED_DIT_LAYERNORM_CUH_), defined(__CUDA_ARCH__), defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)〕&#93;</code> |
| <a id="decision-e718afc96f8c"></a><code>NUM_TMA_WARPS</code> | <code>该取 1 @ kernel_selective_state_update_mtp_horizontal</code> |
| <a id="decision-2e4e67444588"></a><code>NUM_WARPS</code> | <code>(NUM_THREADS + WARP_SIZE - 1)/ WARP_SIZE @ dot_product</code> <br> <code>NUM_COMPUTE_WARPS_PER_GROUP + NUM_TMA_WARPS，NUM_COMPUTE_WARPS_PER_GROUP=4, NUM_TMA_WARPS=1 @ kernel_selective_state_update_mtp_horizontal</code> <br> <code>NUM_THREADS / 32 @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> <br> <code>NUM_THREADS / WARP_SIZE，NUM_THREADS=128 @ hgemv</code> <br> <code>NUM_WARPS_Q * NUM_WARPS_KV @ prefill &#91;KernelTraits, defined(FLASHINFER_PREFILL_CUH_)&#93;</code> <br> <code>该取 16 @ kernel_selective_state_update_mtp_vertical</code> |
| <a id="decision-068f0f6f36d8"></a><code>NUM_WARPS</code> | <code>该取 4 @ invoke_selective_state_update_mtp &#91;!defined(FLASHINFER_MAMBA_LAUNCH_CHECKPOINTING_SSU〕_CUH_)&#93;</code> |
| <a id="decision-bc24e58fe6d7"></a><code>NUM_WARPS_KV_1</code> | <code>get_num_warps_kv(CTA_TILE_Q_1) @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> |
| <a id="decision-e0a589416bbd"></a><code>NUM_WARPS_KV_2</code> | <code>get_num_warps_kv(CTA_TILE_Q_2) @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> |
| <a id="decision-cbf0b72f134b"></a><code>NUM_WARPS_KV_D</code> | <code>get_num_warps_kv(CTA_TILE_Q_D) @ batch_pod &#91;!defined(FLASHINFER〕_POD_CUH_)&#93;</code> |
| <a id="decision-f7145802c368"></a><code>NUM_WARPS_KV_P</code> | <code>get_num_warps_kv(CTA_TILE_Q_P) @ batch_pod &#91;!defined(FLASHINFER〕_POD_CUH_)&#93;</code> |
| <a id="decision-5d409a0df1a8"></a><code>NUM_WARPS_Q_1</code> | <code>get_num_warps_q(CTA_TILE_Q_1) @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> |
| <a id="decision-eb0e0b777e06"></a><code>NUM_WARPS_Q_2</code> | <code>get_num_warps_q(CTA_TILE_Q_2) @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> |
| <a id="decision-3eb3e1cc7185"></a><code>NUM_WARPS_Q_D</code> | <code>get_num_warps_q(CTA_TILE_Q_D) @ batch_pod &#91;!defined(FLASHINFER〕_POD_CUH_)&#93;</code> |
| <a id="decision-658811f3cd6b"></a><code>NUM_WARPS_Q_P</code> | <code>get_num_warps_q(CTA_TILE_Q_P) @ batch_pod &#91;!defined(FLASHINFER〕_POD_CUH_)&#93;</code> |
| <a id="decision-9990883fa30a"></a><code>N_IO_WARPS</code> | <code>该取 4 @ kv_cache_traits</code> |
| <a id="decision-ee2bd429c608"></a><code>N_MATH_WARPS</code> | <code>该取 8 @ kv_cache_traits</code> |
| <a id="decision-4e77ebaf25a9"></a><code>N_TOTAL_WARPS</code> | <code>N_MATH_WARPS + N_IO_WARPS @ kv_cache_traits</code> |
| <a id="decision-278f9bd62d55"></a><code>NumExpertWarps</code> | <code>(MaxNumExperts - 1)/ MaxNumExpertsUnit + 1 @ noAuxTcKernels</code> |
| <a id="decision-be5b6a0354a6"></a><code>NumInterTopKPerThread</code> | <code>(NumInterTopK * NumExpertWarps - 1)/ WARP_SIZE + 1 @ noAuxTcKernels</code> |
| <a id="decision-79a1538a32ee"></a><code>NumWarps</code> | <code>MaxNumExperts / WARP_SIZE @ noAuxTcKernels</code> <br> <code>NumThreads / WarpSize，NumThreads=1024 @ RoutingCustomPolicy</code> |
| <a id="decision-7999c2565f13"></a><code>OUT_STAGING_STRIDE</code> | <code>D_V + 8 @ kv_cache_traits</code> |
| <a id="decision-73d82b2353f5"></a><code>OUT_TILES_PER_HEAD</code> | <code>D_V / OUT_VEC @ kv_cache_traits</code> |
| <a id="decision-2b0f9d6b9747"></a><code>PairBlockScan</code> | <code>cub::BlockScan&lt;DeterministicCollectCountPair,BLOCK_THREADS,cub::BLOCK_SCAN_RAKING_MEMOIZE&gt; @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> |
| <a id="decision-cdc94adf595b"></a><code>Q_NOPE_BF16_STRIDE</code> | <code>D_NOPE + 8，D_NOPE=448 @ kv_cache_traits</code> <br> <code>D_NOPE + 8，D_NOPE=512 @ kv_cache_traits</code> |
| <a id="decision-1c1d51264adc"></a><code>Q_NOPE_STRIDE</code> | <code>D_NOPE + 16，D_NOPE=448 @ kv_cache_traits</code> <br> <code>D_NOPE + 16，D_NOPE=512 @ kv_cache_traits</code> |
| <a id="decision-4d8aca066ea7"></a><code>Q_tile_id</code> | <code>blockIdx.x @ ffpa_attn_fwd</code> |
| <a id="decision-e303a21272a5"></a><code>Q_tile_size</code> | <code>(Br *(kHeadDim + kPadQ))，Br=kMmaAtomM * kMmaTileSeqLenQ * kWarpTileSeqLenQ, kPadQ=8 @ flash_attn_mma_share_kv</code> <br> <code>(kHeadDim / kMmaAtomK)* Br *(kMmaAtomK + kPadQ)，kMmaAtomK=16, Br=kMmaAtomM * kMmaTileSeqLenQ * kWarpTileSeqLenQ, kPadQ=0 @ flash_attn_mma_share_kv_swizzle_q</code> <br> <code>Br *(kHeadDim + kPad)，Br=kMmaAtomM * kMmaTileSeqLenQ * kValTileSeqLenQ @ notes-v2</code> |
| <a id="decision-9e2b24aa4a7c"></a><code>ROPE_DIMS_PER_WARP</code> | <code>D_ROPE_C / DSV4_N_WARPS，D_ROPE_C=KV::D_ROPE @ decode_dsv4_kernel</code> |
| <a id="decision-0e5a19fb7dee"></a><code>ROPE_N_TILES</code> | <code>ROPE_DIMS_PER_WARP / 8，ROPE_DIMS_PER_WARP=D_ROPE_C / DSV4_N_WARPS @ decode_dsv4_kernel</code> |
| <a id="decision-5d9856a63677"></a><code>ROWS_PER_ITERATION</code> | <code>(KTraits::NUM_THREADS)/ NUM_THRS_PER_ROW @ mla &#91;defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-8e10bc86bad9"></a><code>ROWS_PER_WARP</code> | <code>warpSize / LANES_PER_ROW，LANES_PER_ROW=8 @ kernel_selective_state_update_mtp_async_horizontal</code> |
| <a id="decision-e183e43b8b57"></a><code>ROW_PER_WARP</code> | <code>该取 2 @ hgemv</code> |
| <a id="decision-e23b1dc49da4"></a><code>STRIDE</code> | <code>WARP_SIZE_S / 4 @ mat_transpose</code> |
| <a id="decision-094d53650fc0"></a><code>S_tile_size</code> | <code>Br *(Bc + kPad)，Br=kMmaAtomM * kMmaTileSeqLenQ * kWarpTileSeqLenQ, Bc=kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK @ flash_attn_mma_split_kv</code> |
| <a id="decision-0738f11e36c5"></a><code>THREADS_PER_CTA</code> | <code>NUM_WARPS * 32 @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-830915f0929e"></a><code>THREADS_PER_WARP</code> | <code>该取 32 @ ln_utils &#91;defined(FLASHINFER_FUSED_DIT_LAYERNORM_CUH_), defined(FLASHINFER_FUSED_QK_RMSNORM_ROPE_CUH_)&#93;</code> |
| <a id="decision-0f165a057fe2"></a><code>TILE</code> | <code>该取 16 @ notes-v2</code> |
| <a id="decision-470938645bac"></a><code>TILE_M_1</code> | <code>该取 128 @ cudnn_sdpa_kernel_launcher</code> |
| <a id="decision-2ffc1c57dbbd"></a><code>TILE_N_1</code> | <code>该取 128 @ cudnn_sdpa_kernel_launcher</code> |
| <a id="decision-84ea662c3152"></a><code>TILE_SIZE</code> | <code>该取 256 @ seq_chunk_cumsum</code> |
| <a id="decision-e04fafa9dca2"></a><code>U64_DATA_REG_PER_THREAD</code> | <code>该取 8 @ trtllm_alltoall</code> |
| <a id="decision-e90531d2c82b"></a><code>VECS_PER_THREAD</code> | <code>DIMS_PER_THREAD / 8 @ decode_dsv4_kernel</code> |
| <a id="decision-f1845881da94"></a><code>V_TRANS_STRIDE</code> | <code>BI + 16 @ kv_cache_traits</code> <br> <code>BI + 8 @ kv_cache_traits</code> |
| <a id="decision-1d5ac6b133d1"></a><code>V_tile_size</code> | <code>(Bc *(kHeadDim + kPadV))，Bc=kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK, kPadV=8 @ flash_attn_mma_share_kv</code> <br> <code>(Bc / kMmaAtomK)* kHeadDim *(kMmaAtomK + kPadV)，kMmaAtomK=16, Bc=kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK, kPadV=0 @ flash_attn_mma_share_kv_swizzle_qkv</code> <br> <code>Bc *(kHeadDim + kPadV)，Bc=kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK @ flash_attn_mma_share_kv</code> <br> <code>Bc *(kMmaAtomN * 2 + kPadV)，Bc=kMmaAtomN * kMmaTileSeqLenK * kValTileSeqLenK @ ffpa_attn_fwd</code> |
| <a id="decision-0e1af4d4cd5b"></a><code>V_tile_size</code> | <code>Bc *(kMmaAtomN * 2 + kPadV)，Bc=kMmaAtomN * kMmaTileSeqLenK * kWarpTileSeqLenK @ flash_attn_mma_tiling_qkv</code> <br> <code>kMmaAtomK *(kHeadDim + kPadV) @ flash_attn_mma_tiling_qk</code> |
| <a id="decision-f8c8442e12d6"></a><code>WARP_COUNT</code> | <code>NUM_BUCKETS / WARP_SIZE，WARP_SIZE=32 @ air_top_p</code> |
| <a id="decision-dc46ada9dd9d"></a><code>WARP_NUM</code> | <code>NUM_THREADS / WARP_SIZE @ softmax</code> |
| <a id="decision-abc633e65ceb"></a><code>WARP_PER_GROUP</code> | <code>该取 2 @ trtllm_alltoall</code> |
| <a id="decision-e3f7cf52a4a4"></a><code>WARP_SIZE</code> | <code>该取 32 @ hybrid_ep &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-98156ec7a37e"></a><code>WARP_TILE_M</code> | <code>该取 2 @ hgemm_wmma</code> <br> <code>该取 4 @ hgemm_mma &#91;defined(NO_MMA_HGEMM_BIN), else of (!defined(NO_MMA_HGEMM_BIN)〕〕)&#93;</code> |
| <a id="decision-373f23fff025"></a><code>WARP_TILE_N</code> | <code>该取 4 @ hgemm_mma &#91;defined(NO_MMA_HGEMM_BIN), else of (!defined(NO_MMA_HGEMM_BIN)〕〕)&#93;</code> |
| <a id="decision-353317dab4f6"></a><code>WT_WARPS_PER_BLOCK</code> | <code>BLOCK_DIM / 32，BLOCK_DIM=INTER_NODE_GROUP::size() + INTRA_NODE_G2S_GROUP::size() + INTRA_NODE_S2G_GROUP::size() @ hybrid_ep &#91;defined(HYBRIDEP_ENABLE_WARP_TIMING)&#93;</code> |
| <a id="decision-2ffc8c8d27d5"></a><code>W_FP8_STRIDE</code> | <code>BI + 16 @ kv_cache_traits</code> <br> <code>DSV3_2_BI + 16 @ decode_dsv3_2_kernel</code> <br> <code>DSV4_BI + 16 @ decode_dsv4_kernel</code> <br> <code>该取 0 @ kv_cache_traits</code> |
| <a id="decision-194579b49d4e"></a><code>WarpAcc</code> | <code>WarpAccT&lt;tileM,8&gt; @ mha_components</code> <br> <code>WarpAccT&lt;warpTile.y,warpTile.x&gt; @ mha</code> |
| <a id="decision-b4a814fb1af5"></a><code>WarpAccT</code> | <code>Array2D&lt;InstAcc,exactDiv(m,16),exactDiv(n,8)&gt; @ mha_components</code> |
| <a id="decision-fa610416a050"></a><code>WarpSize</code> | <code>该取 32 @ RoutingKernelTopK</code> |
| <a id="decision-a6028207d57b"></a><code>WarpStats</code> | <code>Stats&lt;T,1,WARPS_M,1&gt; @ ln_utils</code> |
| <a id="decision-b761588e3b8f"></a><code>_WT_WARPS</code> | <code>(INTER_NODE_GROUP::size()+ INTRA_NODE_G2S_GROUP::size()+ INTRA_NODE_S2G_GROUP::size())/ 32 @ hybrid_ep &#91;defined(HYBRIDEP_ENABLE_WARP_TIMING)&#93;</code> |
| <a id="decision-8dc0d1c58b43"></a><code>block_mn</code> | <code>该取 128 @ smxx_layout</code> <br> <code>该取 48 @ smxx_layout</code> <br> <code>该取 64 @ smxx_layout</code> |
| <a id="decision-bd03b5b7ecca"></a><code>block_packed_sf_k</code> | <code>该取 16 @ smxx_layout</code> |
| <a id="decision-5018af84fdc0"></a><code>block_size</code> | <code>num_warps_per_block * 32，num_warps_per_block=32 @ concat_mla &#91;defined(FLASHINFER_CONCAT_MLA_CUH_)&#93;</code> |
| <a id="decision-8b2ad17f1a57"></a><code>block_x</code> | <code>(blockIdx.x + blockIdx.y)% gridDim.x @ mat_transpose</code> |
| <a id="decision-14dc64d58fb9"></a><code>cols_per_block</code> | <code>(cols_raw + kItemsPerThread - 1)/ kItemsPerThread * kItemsPerThread，kItemsPerThread=4, cols_raw=(kVocabSize + n_blocks_per_row - 1) / n_blocks_per_row @ fused_sampler_temperature</code> |
| <a id="decision-41b3b6649ad8"></a><code>elem_per_thread</code> | <code>hidden_size_pack2 / block_size，hidden_size_pack2=hidden_size / 2 @ fused_dit_layernorm &#91;defined(FLASHINFER_FUSED_DIT_LAYERNORM_CUH_)&#93;</code> |
| <a id="decision-797424e1cd66"></a><code>elemsPerThread</code> | <code>DIM / warpSize @ kernel_selective_state_update_mtp_vertical</code> |
| <a id="decision-031c1deeed7e"></a><code>flat_warp_id</code> | <code>(blockIdx.x * blockDim.x + threadIdx.x)/ 32 @ concat_mla &#91;defined(FLASHINFER_CONCAT_MLA_CUH_)&#93;</code> |
| <a id="decision-137f487e0f25"></a><code>gemm1WarpsPerGrp</code> | <code>exactDiv(headElems,warpTile.x) @ mha</code> |
| <a id="decision-909219e0c4fb"></a><code>globalNthreads</code> | <code>blockDim.x * gridDim.x * nRanks @ main</code> |
| <a id="decision-ca73b0f5a34e"></a><code>h_tile</code> | <code>blockIdx.x % REPLICATE_H，REPLICATE_H=(NUM_HEADS + HPB - 1) / HPB @ prefill_kernel</code> <br> <code>blockIdx.x % REPLICATE_H，REPLICATE_H=NUM_HEADS / MG_HEADS_PER_CTA @ prefill_kernel</code> |
| <a id="decision-4543116efd47"></a><code>iwarp</code> | <code>threadIdx.x / 32 @ fuse_allreduce_rmsnorm_high_throughput</code> |
| <a id="decision-f5e14613e9cc"></a><code>kElemsPerThread</code> | <code>kCols /(kNumThreads / BrOrBc) @ tma &#91;defined(__CUDA_ARCH__), defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ &gt;= 900&#93;</code> <br> <code>该取 8 @ ffpa_attn_fwd</code> |
| <a id="decision-03c7a7efc281"></a><code>kGroupPerThread</code> | <code>该取 2 @ count</code> |
| <a id="decision-618062cb8022"></a><code>kItemsPerThread</code> | <code>该取 4 @ fused_sampler</code> |
| <a id="decision-1d749611df22"></a><code>kKeeperThreads</code> | <code>kMaxTopK / kItemsPerThread @ fused_sampler</code> |
| <a id="decision-966cfe131062"></a><code>kLoaderThreads</code> | <code>kThreadsPerBlock - kKeeperThreads，kKeeperThreads=kMaxTopK / kItemsPerThread @ fused_sampler</code> |
| <a id="decision-38019df699ab"></a><code>kNumActiveThreads</code> | <code>kHeadDim / 8 @ ffpa_attn_fwd</code> <br> <code>kHeadDim / kElemsPerThread，kElemsPerThread=8 @ ffpa_attn_fwd</code> |
| <a id="decision-21689fa5598e"></a><code>kNumCombineForwarderWarps</code> | <code>该取 24 @ nixl_ep_ht</code> |
| <a id="decision-7a8774d17975"></a><code>kNumMaxWarpGroups</code> | <code>该取 32 @ low_latency</code> |
| <a id="decision-3cb7151674c4"></a><code>kNumTMABytesPerForwarderWarp</code> | <code>该取 9248 @ nixl_ep_ht</code> |
| <a id="decision-967331d68c97"></a><code>kNumTMABytesPerSenderWarp</code> | <code>该取 16384 @ nixl_ep_ht</code> |
| <a id="decision-90d99152a3fe"></a><code>kNumTMABytesPerWarp</code> | <code>该取 16384 @ nixl_ep_ht</code> <br> <code>该取 8192 @ nixl_ep_ht</code> |
| <a id="decision-61b7a03d115a"></a><code>kNumTMAThreads</code> | <code>该取 128 @ compiler</code> |
| <a id="decision-8995a0c111f4"></a><code>kNumThreadPerBlcok</code> | <code>该取 〈x〉 @ fuse_allreduce_rmsnorm_high_throughput；x 取 512、640、896</code> |
| <a id="decision-b89a940f1517"></a><code>kNumWarp</code> | <code>kNumThreadPerBlcok / 32 @ fuse_allreduce_rmsnorm_high_throughput</code> |
| <a id="decision-f995e441e407"></a><code>kNumWarps</code> | <code>kBlockSize / kWarpSize，kWarpSize=32 @ dsv3_router_gemm</code> <br> <code>kNumThreads / WARP_SIZE，kNumThreads=((kNumActiveThreads + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE @ ffpa_attn_fwd</code> <br> <code>kThreadsPerBlock / kWarpSize，kWarpSize=32 @ fused_sampler</code> |
| <a id="decision-71333e990609"></a><code>kSamplePerBlock</code> | <code>kStemBlockSize / kStride @ stem_oam_prep_varlen_q_dim128</code> |
| <a id="decision-fc3e4f6a513a"></a><code>kThreadPerBlock</code> | <code>该取 256 @ count</code> |
| <a id="decision-0e3dcbbf5862"></a><code>kThreads</code> | <code>该取 256 @ mhc_post</code> |
| <a id="decision-a242ef441743"></a><code>kWARP_SIZE</code> | <code>该取 32 @ moeTopKFuncs &#91;defined(TRTLLM_MOETOPKFUNCS_CUH_H)&#93;</code> |
| <a id="decision-08186bf4aba4"></a><code>kWarpSize</code> | <code>该取 32 @ trtllm_allreduce</code> |
| <a id="decision-a56ce056c9a0"></a><code>kWarpThreads</code> | <code>该取 32 @ mhc_pre_big_fuse</code> |
| <a id="decision-f20cbd7b1f25"></a><code>kWarps</code> | <code>BLOCK_SIZE / kWarpThreads @ mhc_pre_big_fuse</code> |
| <a id="decision-46fb8ef93838"></a><code>k_iterations</code> | <code>kHiddenDim / k_elems_per_k_iteration，k_elems_per_k_iteration=VPT * kBlockSize @ dsv3_router_gemm</code> |
| <a id="decision-ede77a4cb4c9"></a><code>maxNbHeadsPerWarp</code> | <code>exactDiv(maxNbCopiedHeads,nbWarps) @ mhaUtils</code> |
| <a id="decision-a7549488a09c"></a><code>max_num_blocks_per_seq</code> | <code>!paged_KV ? 0:block_table.size(1)，paged_KV=block_table_.has_value() @ mha_fwd_kvcache</code> |
| <a id="decision-1793579e0083"></a><code>multinode_layout</code> | <code>(NUM_LSA_TEAMS != 1) @ hybrid_ep</code> |
| <a id="decision-7619098e1deb"></a><code>mwarp</code> | <code>warp_rank，warp_rank=threadIdx.x / 32 @ prefill_kernel</code> |
| <a id="decision-7b889381f1ed"></a><code>nSendWarpsForExtraGroup</code> | <code>NCCL_SIMPLE_EXTRA_GROUP_IF_NTHREADS_GE/WARP_SIZE @ sendrecv</code> |
| <a id="decision-cdbcfd9a3587"></a><code>nThreadsGather</code> | <code>((hasUp &amp;&amp; hasDn)? COLLNET_COPY_THREADS:hasUp ? 2*COLLNET_COPY_THREADS:0)，COLLNET_COPY_THREADS=96, hasUp=(direct-&gt;up&#91;0&#93; &gt;= 0) ? 1 : 0, hasDn=(direct-&gt;down&#91;0&#93; &gt;= 0) ? 1 : 0 @ all_reduce</code> |
| <a id="decision-d1ff414971bc"></a><code>nThreadsNetRecv</code> | <code>work-&gt;oneNode ? 0:(work-&gt;netRegUsed ? WARP_SIZE:6 * WARP_SIZE) @ reduce_scatter</code> |
| <a id="decision-622f12478854"></a><code>nThreadsNetSend</code> | <code>work-&gt;oneNode ? 0:(work-&gt;netRegUsed ? WARP_SIZE:6 * WARP_SIZE) @ all_gather</code> |
| <a id="decision-9801af32a1f4"></a><code>nThreadsScatter</code> | <code>WARP_SIZE +((hasUp &amp;&amp; hasDn)? COLLNET_COPY_THREADS:hasUp ? 3*COLLNET_COPY_THREADS:0)，COLLNET_COPY_THREADS=96, hasUp=(direct-&gt;up&#91;0&#93; &gt;= 0) ? 1 : 0, hasDn=(direct-&gt;down&#91;0&#93; &gt;= 0) ? 1 : 0 @ all_reduce</code> |
| <a id="decision-9818ab70f55a"></a><code>nWarps</code> | <code>tn/WARP_SIZE，tn=blockDim.x @ sendrecv</code> |
| <a id="decision-1b6000d27d70"></a><code>nbThreads</code> | <code>warp_size * nbWarps @ mhaUtils</code> |
| <a id="decision-4170aee68059"></a><code>nbWarpIters</code> | <code>exactDiv(exactDiv(cols,2)* rows,warp_size) @ mhaUtils</code> |
| <a id="decision-4adb03e272e6"></a><code>nbWarpsPerCta</code> | <code>ctaShapeInWarps.x * ctaShapeInWarps.y * ctaShapeInWarps.z @ mha</code> |
| <a id="decision-26dd187dedfa"></a><code>nbWorkingWarps</code> | <code>mha::min(nbWarps,nbWarpIters) @ mhaUtils</code> |
| <a id="decision-1bab971db616"></a><code>ncclSymkMaxThreads</code> | <code>该取 512 @ sym_kernels &#91;defined(NCCL_SYM_KERNELS_H_)&#93;</code> |
| <a id="decision-6f9d4954b015"></a><code>needed_blocks</code> | <code>ceil_div(batch_size * num_heads,num_warps) @ norm &#91;defined(FLASHINFER_NORM_CUH_)&#93;</code> |
| <a id="decision-db31c6bb3051"></a><code>nope_dst_stride_v</code> | <code>(k_stride_1&gt;&gt;2) @ concat_mla &#91;defined(FLASHINFER_CONCAT_MLA_CUH_)&#93;</code> |
| <a id="decision-b50d084af340"></a><code>nope_src_stride_v</code> | <code>(k_nope_stride_1&gt;&gt;2) @ concat_mla &#91;defined(FLASHINFER_CONCAT_MLA_CUH_)&#93;</code> |
| <a id="decision-2ebb5079eb7e"></a><code>numElemsPerThread</code> | <code>head_dim / THREADS_PER_WARP @ fused_qk_rmsnorm_rope &#91;defined(FLASHINFER_FUSED_QK_RMSNORM_ROPE_CUH_)&#93;</code> |
| <a id="decision-58b18d5017bf"></a><code>numWarpGroups</code> | <code>ceil_div(numExperts,numDeviceSms) @ low_latency</code> |
| <a id="decision-c7284ec89391"></a><code>numWarps</code> | <code>该取 4 @ kernel_selective_state_update_stp</code> |
| <a id="decision-d25d93466290"></a><code>numWarpsPerGroup</code> | <code>32 / numWarpGroups，numWarpGroups=ceil_div(numExperts, numDeviceSms) @ low_latency</code> |
| <a id="decision-7bbe1731ab95"></a><code>num_blocks</code> | <code>!paged_KV ? 0:kcache.size(0)，paged_KV=block_table_.has_value() @ mha_fwd_kvcache</code> |
| <a id="decision-4649b39d072b"></a><code>num_non_epilogue_threads</code> | <code>该取 128 @ mega_moe</code> |
| <a id="decision-d3b9de852bd6"></a><code>num_of_token_rows_per_thread</code> | <code>((num_of_total_token_rows - 1)/ NUM_OF_TOTAL_THREADS)+ 1，num_of_total_token_rows=(NUM_LSA_TEAMS - 1) * num_of_tokens_per_rank @ hybrid_ep</code> |
| <a id="decision-2b0bc178a819"></a><code>num_of_tokens_per_block</code> | <code>num_of_tokens_per_warp * NUM_OF_WARPS_PER_BLOCK，NUM_OF_WARPS_PER_BLOCK=NUM_THREADS_PER_BLOCK / WARP_SIZE, num_of_tokens_per_warp=num_of_tokens_per_thread * WARP_SIZE @ hybrid_ep</code> |
| <a id="decision-09d34d5f1bff"></a><code>num_of_tokens_per_thread</code> | <code>((num_of_total_attn_tokens - 1)/ NUM_OF_TOTAL_THREADS)+ 1，NUM_OF_TOTAL_THREADS=NUM_THREADS_PER_BLOCK * NUM_OF_BLOCKS, num_of_total_attn_tokens=num_of_tokens_per_rank * num_of_ranks_per_node * NUM_LSA_TEAMS @ hybrid_ep</code> |
| <a id="decision-2a6f87b42871"></a><code>num_of_tokens_per_warp</code> | <code>num_of_tokens_per_thread * WARP_SIZE，WARP_SIZE=32, num_of_tokens_per_thread=((num_of_total_attn_tokens - 1) / NUM_OF_TOTAL_THREADS) + 1 @ hybrid_ep</code> |
| <a id="decision-e991cc7bc1af"></a><code>num_threads</code> | <code>(NUM_WARPS_Q * NUM_WARPS_KV)* WARP_SIZE @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> <br> <code>NUM_WARPS * warpSize @ kernel_selective_state_update_mtp_simple</code> <br> <code>std::max(128,32 * num_channels) @ nixl_ep_ht</code> <br> <code>该取 1 @ test_transfer</code> <br> <code>该取 128 @ cascade &#91;defined(FLASHINFER_CASCADE_CUH_)&#93;</code> <br> <code>该取 2 @ test_transfer</code> <br> <code>该取 4 @ test_transfer</code> |
| <a id="decision-6788193dd578"></a><code>num_threads</code> | <code>该取 512 @ smxx_layout</code> |
| <a id="decision-bf5e15f19905"></a><code>num_threads_p</code> | <code>(NUM_WARPS_Q_P * NUM_WARPS_KV_P)* WARP_SIZE @ batch_pod &#91;!defined(FLASHINFER〕_POD_CUH_)&#93;</code> |
| <a id="decision-72f2d9e5d638"></a><code>num_tiles</code> | <code>(feat_in + tile_size - 1)/ tile_size，tile_size=tx * ty * vec_size @ moe_bgmv_impl</code> |
| <a id="decision-8479466d64a0"></a><code>num_warp_groups</code> | <code>ceil_div(num_experts,num_device_sms) @ nixl_ep_ll</code> |
| <a id="decision-48dd826f898d"></a><code>num_warps</code> | <code>num_threads / 32，num_threads=std::max(128, 32 * num_channels) @ nixl_ep_ht</code> |
| <a id="decision-5a44d0437e26"></a><code>num_warps_per_block</code> | <code>该取 32 @ concat_mla &#91;defined(FLASHINFER_CONCAT_MLA_CUH_)&#93;</code> |
| <a id="decision-1b78f485f222"></a><code>num_warps_per_group</code> | <code>32 / num_warp_groups，num_warp_groups=ceil_div(num_experts, num_device_sms) @ nixl_ep_ll</code> |
| <a id="decision-d8222b77d392"></a><code>nwarps</code> | <code>nthreads/WARP_SIZE @ prims_ll128</code> |
| <a id="decision-4b839a81abda"></a><code>p2_threads</code> | <code>BLOCK_SIZE - kWarpThreads @ mhc_pre_big_fuse</code> |
| <a id="decision-ee453184109f"></a><code>page_block_size</code> | <code>!paged_KV ? 1:kcache.size(1)，paged_KV=block_table_.has_value() @ mha_fwd_kvcache</code> |
| <a id="decision-e67da178253b"></a><code>quadPerWarp</code> | <code>warp_size / 4 @ mha_components</code> |
| <a id="decision-06ef6112a8fb"></a><code>rank_tile</code> | <code>该取 8 @ kernel_config</code> |
| <a id="decision-2997068c8ad8"></a><code>rank_tile_idx</code> | <code>blockIdx.y @ moe_bgmv_impl</code> |
| <a id="decision-cb0dfdd0b7e6"></a><code>rope_dst_stride_v</code> | <code>(k_stride_1&gt;&gt;1) @ concat_mla &#91;defined(FLASHINFER_CONCAT_MLA_CUH_)&#93;</code> |
| <a id="decision-6048124dd45f"></a><code>row_in_warp</code> | <code>lane_id / 4，lane_id=threadIdx.x % WARP_SIZE @ prefill</code> |
| <a id="decision-256c690badd9"></a><code>rowsPerWarp</code> | <code>(ROWS_PER_BLOCK + numWarps - 1)/ numWarps @ kernel_selective_state_update_stp</code> <br> <code>DIM / NUM_COMPUTE_WARPS_PER_GROUP @ kernel_selective_state_update_mtp_vertical</code> <br> <code>async_horiz::ROWS_PER_WARP @ kernel_selective_state_update_mtp_async_horizontal</code> <br> <code>horiz::ROWS_PER_WARP @ kernel_selective_state_update_mtp_horizontal</code> <br> <code>simple_horiz::ROWS_PER_WARP @ kernel_selective_state_update_mtp_simple</code> |
| <a id="decision-d422f6f2bf5b"></a><code>rowsPerWarpPerPass</code> | <code>该取 4 @ kernel_selective_state_update_mtp_vertical</code> |
| <a id="decision-d5298e7df60e"></a><code>stateValuesPerThread</code> | <code>DSTATE / warpSize @ kernel_selective_state_update_mtp_vertical</code> <br> <code>DSTATE_PAD / lanesPerRow，lanesPerRow=horiz::LANES_PER_ROW, DSTATE_PAD=SramT::DSTATE_PAD @ kernel_selective_state_update_mtp_horizontal</code> <br> <code>DSTATE_PADDED / lanesPerRow，lanesPerRow=async_horiz::LANES_PER_ROW, DSTATE_PADDED=nextPow2(DSTATE) @ kernel_selective_state_update_mtp_async_horizontal</code> |
| <a id="decision-250bb21e4bcf"></a><code>stateValuesPerThread</code> | <code>DSTATE_PADDED / lanesPerRow，lanesPerRow=simple_horiz::LANES_PER_ROW, DSTATE_PADDED=nextPow2(DSTATE) @ kernel_selective_state_update_mtp_simple</code> |
| <a id="decision-72c72cb2c718"></a><code>store_warp_regs_O_Br</code> | <code>mma_tile_id *(kMmaAtomM) @ prefill</code> |
| <a id="decision-b2fffa145231"></a><code>store_warp_regs_O_d</code> | <code>j * kMmaAtomN @ prefill</code> |
| <a id="decision-4d5aa2a6aeaa"></a><code>stride</code> | <code>(coopStride != 0)? coopStride:warpSize，warpSize=32, coopStride=CoopStride&lt;Coop&gt;::value @ reduce_copy__impl &#91;defined(_NCCL_DEVICE_REDUCE_COPY__IMPL_H_), defined(__CUDACC_EXTENDED_LAMBDA__), NCCL_CHECK_CUDACC &amp;&amp; defined(__CUDACC_EXTENDED_LAMBDA__)&#93;</code> |
| <a id="decision-0f0936612d3c"></a><code>stride</code> | <code>(defaultStride != 0)? defaultStride:min(coopSize,warpSize)，coopSize=coop.size(), warpSize=32, defaultStride=CoopStride&lt;Coop&gt;::value @ reduce_copy__impl &#91;defined(_NCCL_DEVICE_REDUCE_COPY__IMPL_H_), defined(__CUDACC_EXTENDED_LAMBDA__), NCCL_CHECK_CUDACC &amp;&amp; defined(__CUDACC_EXTENDED_LAMBDA__)&#93;</code> |
| <a id="decision-6f33beaf1fa6"></a><code>stride_dp_size</code> | <code>floor_div&lt;local_tp_size&gt;(block_size_y) @ mixed_comm</code> |
| <a id="decision-d2e2c0b2f1a4"></a><code>threadId</code> | <code>threadIdx.x @ nms</code> |
| <a id="decision-6b17782507e5"></a><code>threadRank</code> | <code>coop.thread_rank() @ reduce_copy__impl &#91;defined(_NCCL_DEVICE_REDUCE_COPY__IMPL_H_), defined(__CUDACC_EXTENDED_LAMBDA__), NCCL_CHECK_CUDACC &amp;&amp; defined(__CUDACC_EXTENDED_LAMBDA__)&#93;</code> |
| <a id="decision-2be26bd457bc"></a><code>threadsPerBlock</code> | <code>blockDim.x @ nms</code> |
| <a id="decision-5ec0ce303e46"></a><code>threads_per_sf</code> | <code>sf_vec_size / elems_per_vec @ moeAlltoAllKernels</code> |
| <a id="decision-20441cd7c499"></a><code>threads_per_token</code> | <code>kThreads / TokensPerBlock @ mhc_post</code> |
| <a id="decision-d357509816b0"></a><code>tierThreads_</code> | <code>tierMaxExp_&lt;= 1024 ? tierMaxExp_:1024，tierMaxExp_=decltype(eTag_)::value @ RoutingCustomPolicy</code> <br> <code>tierMaxExp_&lt;= 1024 ? tierMaxExp_:1024，tierMaxExp_=decltype(eTag_)::value, tierMaxExp_=decltype(eTag_)::value @ RoutingCustomPolicy</code> <br> <code>tierMaxExp_&lt;= 1024 ? tierMaxExp_:1024，tierMaxExp_=decltype(eTag_)::value, tierMaxExp_=decltype(eTag_)::value, tierMaxExp_=decltype(eTag_)::value @ RoutingCustomPolicy</code> |
| <a id="decision-94c9cbd5db68"></a><code>tilePack</code> | <code>UnrollPacks*WARP_SIZE @ all_reduce</code> |
| <a id="decision-f338fc715836"></a><code>tileSize</code> | <code>UnrollPacks*WARP_SIZE*BytePerPack @ all_gather</code> <br> <code>UnrollPacks*WARP_SIZE*BytePerPack，BytePerPack=16, UnrollPacks = 8 @ primitives &#91;defined(NCCL_DEVICE_SYMMETRIC_PRIMITIVES_H_)&#93;</code> <br> <code>tilePack * BytePerPack，tilePack=UnrollPacks*WARP_SIZE @ reduce_scatter</code> <br> <code>tilePack*BytePerPack，tilePack=UnrollPacks*WARP_SIZE @ all_reduce</code> |
| <a id="decision-eb1bbba3c50e"></a><code>tile_V_d</code> | <code>(j&gt;&gt;1) @ ffpa_attn_fwd</code> |
| <a id="decision-0573967cb366"></a><code>tile_m</code> | <code>cfg.kTileM @ entry</code> |
| <a id="decision-b95199bddfbc"></a><code>tile_n</code> | <code>64 * cfg.k_warpgroup_n @ entry</code> |
| <a id="decision-e0bd1ec3d071"></a><code>tile_size</code> | <code>tx * ty * vec_size @ moe_bgmv_impl</code> |
| <a id="decision-ebb8b28a5aa9"></a><code>tiles_with_wgn2</code> | <code>ceil_div_int(m,kTileM)* ceil_div_int(n,kTileN * kWgn2)* split_k，kTileM=16, kTileN=64, kWgn2=2 @ entry</code> |
| <a id="decision-5eaded519157"></a><code>token_stride</code> | <code>(size_t)NUM_HEADS * D_V @ prefill_kernel</code> |
| <a id="decision-798b7e58531b"></a><code>totalWarps</code> | <code>NCCL_MAX_NTHREADS/WARP_SIZE @ all_reduce</code> |
| <a id="decision-dfa7a2b131e2"></a><code>warp</code> | <code>threadIdx.x / kWarpThreads @ mhc_pre_big_fuse</code> <br> <code>tid / 32 @ notes-v2</code> |
| <a id="decision-a87a512d72ce"></a><code>warpLdBytes</code> | <code>partBytes * maxNbCopiedHeads @ mhaUtils</code> |
| <a id="decision-87aa25515bff"></a><code>warpSize</code> | <code>该取 32 @ reduce_copy__impl &#91;defined(_NCCL_DEVICE_REDUCE_COPY__IMPL_H_), defined(__CUDACC_EXTENDED_LAMBDA__), defined(FLASHINFER_MAMBA_COMMON_CUH_), NCCL_CHECK_CUDACC &amp;&amp; defined(__CUDACC_EXTENDED_LAMBDA__)&#93;</code> |
| <a id="decision-39e51b2dbecf"></a><code>warp_KV</code> | <code>warp_id / 2，warp_id=tid / WARP_SIZE @ flash_attn_mma_split_kv</code> <br> <code>该取 0 @ ffpa_attn_fwd</code> |
| <a id="decision-2fa43079aecd"></a><code>warp_QP</code> | <code>threadIdx.x / WARP_SIZE @ ffpa_attn_fwd</code> <br> <code>warp_id % 2，warp_id=tid / WARP_SIZE @ flash_attn_mma_split_kv</code> |
| <a id="decision-c45ddd4eaaaf"></a><code>warp_first_cand</code> | <code>warp_id * DSV3_2_ENTRIES_PER_WARP @ decode_dsv3_2_kernel</code> <br> <code>warp_id * DSV3_2_ENTRIES_PER_WARP，warp_id=threadIdx.x / 32 @ decode_dsv3_2_kernel</code> <br> <code>warp_id * DSV4_ENTRIES_PER_WARP @ decode_dsv4_kernel</code> |
| <a id="decision-5370c0cd64dd"></a><code>warp_first_cand_xv</code> | <code>warp_id * DSV3_2_ENTRIES_PER_WARP @ decode_dsv3_2_kernel</code> <br> <code>warp_id * DSV4_ENTRIES_PER_WARP @ decode_dsv4_kernel</code> |
| <a id="decision-71d5fb018797"></a><code>warp_id</code> | <code>threadIdx.x / 32 @ decode_dsv3_2_kernel</code> <br> <code>threadIdx.x / kWarpThreads @ mhc_pre_big_fuse</code> <br> <code>tid / WARP_SIZE，tid=threadIdx.x @ ffpa_attn_fwd</code> <br> <code>tid / WARP_SIZE，tid=threadIdx.y * blockDim.x + threadIdx.x @ hgemm_mma</code> <br> <code>tid / kWarpThreads，tid=threadIdx.x @ mhc_pre_big_fuse</code> |
| <a id="decision-c0ebd20b7209"></a><code>warp_m</code> | <code>warp_id % 2，warp_id=tid / WARP_SIZE @ hgemm_mma</code> <br> <code>warp_id / 2，warp_id=tid / WARP_SIZE @ hgemm_wmma</code> <br> <code>warp_id / 4，warp_id=tid / WARP_SIZE @ hgemm_wmma</code> |
| <a id="decision-d03c7d19c5f8"></a><code>warp_n</code> | <code>warp_id % 2，warp_id=tid / WARP_SIZE @ hgemm_wmma</code> <br> <code>warp_id % 4，warp_id=tid / WARP_SIZE @ hgemm_wmma</code> <br> <code>warp_id / 2，warp_id=tid / WARP_SIZE @ hgemm_mma</code> |
| <a id="decision-b39064866f44"></a><code>warp_rank</code> | <code>threadIdx.x / 32 @ prefill_kernel</code> |
| <a id="decision-ede893763746"></a><code>warp_size</code> | <code>该取 32 @ utils &#91;defined(FLASHINFER_NORM_CUH_)&#93;</code> |
| <a id="decision-260e6ab0b9a7"></a><code>warps_per_block</code> | <code>threads / kWarpSize @ gpu_pipe_microbench</code> |

固定源码示例。[mha_fwd_kvcache.cpp L325](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn_ck/mha_fwd_kvcache.cpp#L325) · [mha_fwd_kvcache.cpp L326](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn_ck/mha_fwd_kvcache.cpp#L326)
