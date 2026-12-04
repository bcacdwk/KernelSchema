# 算子库集成 · 布局、步幅、访问宽度与分区怎样从构建输入导出

<a id="client-typed-conditions"></a>

## 哪些实际输入会改变本字段的结果？

先选输入/输出槽、布局或配置字段，再看哪一个源公式适用于本次函数或原生类型。每个文件只有在完整原文件内该字段所有声明同值、且局部输入/分支相同的情况下才以文件名代表这个范围；其余明确列原函数或行。〔甲／乙〕仅表示固定材料中真正出现的备选名称，没有展开未验证的笛卡尔积。不同修订的运算、实测与指令可用性应独立核证。

[Wiki 入口](../../README.md)

<a id="decide-types"></a>

## 哪些类型、布局或资源随特化改变

从实际实例沿字段读出类型、布局和静态值。模板参数仍为符号时，从同一实例的输入替换；一旦特化固定值，按它检查访问位宽、分片和共享内存。

### 元素类型、数值与转换

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-b4555ac66036"></a><code>MatrixLayout</code> | <code>std::tuple&lt;cudaDataType_t,cublasLtOrder_t,uint64_t,uint64_t&gt; @ cublasMMWrapper</code> |
| <a id="decision-2ba04a134eae"></a><code>QuantVectorSize</code> | <code>该取 1 @ defines</code> <br> <code>该取 16 @ defines</code> |
| <a id="decision-ceef966eda23"></a><code>TileState</code> | <code>cub::ScanTileState&lt;int32_t&gt; @ seq_chunk_cumsum</code> |

固定源码示例。[cublasMMWrapper.h L117](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/common/cublasMMWrapper.h#L117) · [defines.h L209](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/xqa/defines.h#L209)

### 调度、目标与后端

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-da5515c0addd"></a><code>TileMaskRow</code> | <code>Vec&lt;uint32_t,exactDiv(tileSize,32)&gt; @ mha_sm90</code> |
| <a id="decision-3e70cf04e5a7"></a><code>WarpOutSwizzleBuf</code> | <code>Array2D&lt;LdGrain,exactDiv(exactDiv(sizeof(SharedMemB::XVBuffer),sizeof(OutputElem)* warpTile.x),nbMathWarps),exactDiv(sizeof(OutputElem)* warpTile.x,grainBytes)&gt; @ mla_sm120</code> |
| <a id="decision-9975d4895804"></a><code>WarpOutputTile</code> | <code>Array2D&lt;uint32_t,InstAcc::rows * Consumer::WarpAcc::rows,Consumer::WarpAcc::cols&gt;，WarpAcc=WarpAccT&lt;warpTile.y, warpTile.x&gt; @ mla_sm120</code> |
| <a id="decision-35e30a4ac68e"></a><code>beamSearchGemm0CtaTileNbTokens</code> | <code>exactDiv(gemm0CtaTileNbTokens,beamWidth) @ mha_sm90</code> |
| <a id="decision-b8ccc18017f6"></a><code>gemm0CtaTileNbTokens</code> | <code>gemm0WarpGrpTileNbTokens * gemm0NbGmmaGrps @ mha_sm90</code> |
| <a id="decision-e6374d52ba39"></a><code>gemm0WarpGrpTileNbTokens</code> | <code>该取 64 @ mha_sm90</code> |
| <a id="decision-c520297ef43a"></a><code>kTaskStride</code> | <code>dynamic::kTaskScheduleInfoStride @ assign_task</code> |
| <a id="decision-0f6c7fadbe00"></a><code>multiBlockMinNbTiles</code> | <code>multiBlockMinNbTilesPerCta * 2 @ mha_sm90</code> |
| <a id="decision-c80102e5e481"></a><code>multiBlockMinNbTilesPerCta</code> | <code>该取 1 @ mha_sm90</code> <br> <code>该取 2 @ mla_sm120</code> |
| <a id="decision-75ece135f2a5"></a><code>tokensPerTile</code> | <code>is_fp8 ? 64:32 @ mla_sm120</code> |
| <a id="decision-7289f658af2c"></a><code>warpTileNbAtomBx2</code> | <code>exactDiv(warpTile.x,kernelQmmaShape.n * 2) @ mla_sm120</code> |

固定源码示例。[assign_task.cu L137](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/attention/decode/assign_task.cu#L137) · [mha_sm90.cu L102](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/xqa/mha_sm90.cu#L102)

### 生产者、消费者与完成

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-9a42742cea76"></a><code>kValTileHeadDimV</code> | <code>kHeadDim /(8 * kMmaTileHeadDimV)，kHeadDim=64, kStageV = 2, kPadV = 8, kMmaTileHeadDimV=1 @ notes-v2</code> |
| <a id="decision-3ab141dd8768"></a><code>kWarpTileSeqLenK</code> | <code>(kStage&gt;1)? 4:8 @ flash_attn_mma_share_kv &#91;defined(BUILD_FLASH_ATTN_MMA_L20)&#93;</code> |

固定源码示例。[flash_attn_mma_share_kv.cu L885](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_kv.cu#L885) · [notes-v2.cu L3709](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L3709)

### 存储空间、地址与对齐

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-75f43e1a125e"></a><code>Alignment</code> | <code>(Bytes &amp; -Bytes)，Bytes=n * static_cast&lt;int&gt;(sizeof(T)) @ vector__types &#91;defined(_NCCL_DEVICE_VECTOR__TYPES_H_)&#93;</code> <br> <code>该取 1 @ vector__types &#91;defined(_NCCL_DEVICE_VECTOR__TYPES_H_)&#93;</code> |
| <a id="decision-48b30133cfd9"></a><code>elemsPerTileMember</code> | <code>sramReadsPerThreadPerTile * stateValuesPerBank，stateValuesPerBank=bankSize / sizeof(state_t), sramReadsPerThreadPerTile=numBanks / lanesPerRow @ kernel_selective_state_update_mtp_async_horizontal</code> |
| <a id="decision-1dddd28ff898"></a><code>kCachelineAlignment</code> | <code>该取 128 @ trtllm_moe_alltoall</code> |
| <a id="decision-0b00df4e7844"></a><code>kNumPsumLayoutElems</code> | <code>kUsePsumLayout ? math::constexpr_align(kNumPsumGroups * 2,4u):0 @ smxx_layout</code> |
| <a id="decision-9585017aa839"></a><code>kSmemAlignment</code> | <code>该取 1024 @ mega_moe</code> |

固定源码示例。[vector__types.h L38](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/include/nccl_device/impl/vector__types.h#L38) · [vector__types.h L52](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/include/nccl_device/impl/vector__types.h#L52)

### 坐标、布局与分块

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-d23983f2d06a"></a><code>GemmOutRegTile</code> | <code>Array2D&lt;InputElem2,WarpAcc::rows * InstAcc::rows,WarpAcc::cols * exactDiv(InstAcc::cols,2)&gt; @ mha</code> |
| <a id="decision-5e12024cc460"></a><code>cacheVTileSeqLen</code> | <code>该取 32 @ mha &#91;defined(__CUDA_ARCH__), !(IS_MLA) &amp;&amp; else of (!defined(__CUDA_ARCH__)) &amp;&amp; __CUDA_ARCH__ == 860 &#124;&#124; __CUDA_ARCH__ == 890 &#124;&#124; __CUDA_ARCH__ == 1200 &#124;&#124; __CUDA_ARCH__ == 1210〕&#93;</code> |
| <a id="decision-c9c6cbb56abe"></a><code>cacheVTileSeqLen</code> | <code>该取 64 @ mha &#91;defined(__CUDA_ARCH__), !(IS_MLA) &amp;&amp; else of (!defined(__CUDA_ARCH__)) &amp;&amp; else of (__CUDA_ARCH__ == 860 &#124;&#124; __CUDA_ARCH__ == 890 &#124;&#124; __CUDA_ARCH__ == 1200 &#124;&#124; __CUDA_ARCH__ == 1210) and (__CUDA_ARCH__ == 800 &#124;&#124; __CUDA_ARCH__ == 870 &#124;&#124; __CUDA_ARCH__ == 900 &#124;&#124; __CUDA_ARCH__ == 1000 &#124;&#124; __CUDA_ARCH__ == 1030 &#124;&#124; __CUDA_ARCH__ == 1100)&#93;</code> |
| <a id="decision-24b9a30ae2d1"></a><code>cacheVTileSeqStride</code> | <code>cacheVTileSeqLen * gemm1NbWarpGrps @ mha</code> |
| <a id="decision-f5fd55572411"></a><code>columnGroupStride</code> | <code>kColumnGroup0Size * kRowGroup1Size，kColumnGroup0Size=4, kRowGroup1Size=kRowGroup0Size * 4 @ fp4Op</code> |
| <a id="decision-4d83aa42dbd8"></a><code>coopStride</code> | <code>CoopStride&lt;Coop&gt;::value @ reduce_copy__impl &#91;defined(_NCCL_DEVICE_REDUCE_COPY__IMPL_H_), defined(__CUDACC_EXTENDED_LAMBDA__), NCCL_CHECK_CUDACC &amp;&amp; defined(__CUDACC_EXTENDED_LAMBDA__)&#93;</code> |
| <a id="decision-63290f3c813d"></a><code>defaultStride</code> | <code>CoopStride&lt;Coop&gt;::value @ reduce_copy__impl &#91;defined(_NCCL_DEVICE_REDUCE_COPY__IMPL_H_), defined(__CUDACC_EXTENDED_LAMBDA__), NCCL_CHECK_CUDACC &amp;&amp; defined(__CUDACC_EXTENDED_LAMBDA__)&#93;</code> |
| <a id="decision-7c72e66c41cd"></a><code>elemsPerTile</code> | <code>elemsPerTileMember * lanesPerRow，lanesPerRow=async_horiz::LANES_PER_ROW, elemsPerTileMember=sramReadsPerThreadPerTile * stateValuesPerBank @ kernel_selective_state_update_mtp_async_horizontal</code> <br> <code>elemsPerTileMember * lanesPerRow，lanesPerRow=horiz::LANES_PER_ROW, elemsPerTileMember=sramReadsPerThreadPerTile * stateValuesPerBank @ kernel_selective_state_update_mtp_horizontal</code> |
| <a id="decision-b86e38479059"></a><code>elemsPerTile</code> | <code>elemsPerTileMember * lanesPerRow，lanesPerRow=simple_horiz::LANES_PER_ROW, elemsPerTileMember=sramReadsPerThreadPerTile * stateValuesPerBank @ kernel_selective_state_update_mtp_simple</code> |
| <a id="decision-9ff00a02bec5"></a><code>isFullTile</code> | <code>(nbValidRows == warpTile.y) @ mha</code> |
| <a id="decision-76d962377526"></a><code>kGemmTileN</code> | <code>该取 64 @ fuse_moe</code> |
| <a id="decision-f0446aec1e0d"></a><code>kLoopStride</code> | <code>32 *(UNROLL_FACTOR) @ device_primitives</code> |
| <a id="decision-f86a947e8e8d"></a><code>kMaxDForSmallBlockTile</code> | <code>该取 256 @ launch_templates</code> |
| <a id="decision-f9cdd5378254"></a><code>kMinTileM</code> | <code>该取 8 @ entry</code> |
| <a id="decision-0fc8cf4467cd"></a><code>kMmaTileHeadDimV</code> | <code>该取 1 @ launch_templates &#91;defined(BUILD_FLASH_ATTN_MMA_L20), else of (defined(BUILD_FLASH_ATTN_MMA_L20)〕〕), else of (defined(BUILD_FLASH_ATTN_MMA_L20)〕), defined(BUILD_FLASH_ATTN_MMA_L20〕〕)&#93;</code> <br> <code>该取 4 @ flash_attn_mma_split_kv</code> |
| <a id="decision-2b4b3684c80a"></a><code>kMmaTileSeqLenK</code> | <code>该取 1 @ launch_templates &#91;defined(BUILD_FLASH_ATTN_MMA_L20), else of (defined(BUILD_FLASH_ATTN_MMA_L20)〕〕), else of (defined(BUILD_FLASH_ATTN_MMA_L20)〕)&#93;</code> <br> <code>该取 4 @ flash_attn_mma_split_kv</code> |
| <a id="decision-45fc1edafba2"></a><code>kMmaTileSeqLenP</code> | <code>(2 * kHeadDim)/ WARP_SIZE @ flash_attn_mma_tiling_qk_swizzle_qkv</code> <br> <code>(kHeadDim&lt;128)? 4:4 @ flash_attn_mma_split_q</code> <br> <code>(kHeadDim&lt;128)? 4:8 @ flash_attn_mma_tiling_qk</code> <br> <code>(kHeadDim&lt;128)? 8:8 @ flash_attn_mma_share_kv &#91;defined(BUILD_FLASH_ATTN_MMA_L20), else of (defined(BUILD_FLASH_ATTN_MMA_L20))&#93;</code> <br> <code>(kHeadDim&lt;256)? 4:8 @ flash_attn_mma_share_kv_swizzle_qkv &#91;defined(BUILD_FLASH_ATTN_MMA_L20)&#93;</code> |
| <a id="decision-7311412f656a"></a><code>kMmaTileSeqLenP</code> | <code>(kHeadDim&lt;256)? 8:8 @ flash_attn_mma_share_kv_swizzle_qkv &#91;defined(BUILD_FLASH_ATTN_MMA_L20), else of (defined(BUILD_FLASH_ATTN_MMA_L20))&#93;</code> <br> <code>getConfigMmaTileSeqLenQP&lt;kHeadDim&gt;() @ launch_templates</code> <br> <code>该取 2 @ flash_attn_mma_split_kv</code> <br> <code>该取 4 @ flash_attn_mma_share_kv &#91;defined(BUILD_FLASH_ATTN_MMA_L20)&#93;</code> |
| <a id="decision-a2190f156c95"></a><code>kMmaTileSeqLenQ</code> | <code>(2 * kHeadDim)/ WARP_SIZE @ flash_attn_mma_tiling_qk_swizzle_qkv</code> <br> <code>(kHeadDim&lt;128)? 4:4 @ flash_attn_mma_split_q</code> <br> <code>(kHeadDim&lt;128)? 4:8 @ flash_attn_mma_tiling_qk</code> <br> <code>(kHeadDim&lt;128)? 8:8 @ flash_attn_mma_share_kv &#91;defined(BUILD_FLASH_ATTN_MMA_L20), else of (defined(BUILD_FLASH_ATTN_MMA_L20))&#93;</code> <br> <code>(kHeadDim&lt;256)? 4:8 @ flash_attn_mma_share_kv_swizzle_qkv &#91;defined(BUILD_FLASH_ATTN_MMA_L20)&#93;</code> |
| <a id="decision-4f0388915486"></a><code>kMmaTileSeqLenQ</code> | <code>(kHeadDim&lt;256)? 8:8 @ flash_attn_mma_share_kv_swizzle_qkv &#91;defined(BUILD_FLASH_ATTN_MMA_L20), else of (defined(BUILD_FLASH_ATTN_MMA_L20))&#93;</code> <br> <code>getConfigMmaTileSeqLenQP&lt;kHeadDim&gt;() @ launch_templates</code> <br> <code>该取 2 @ flash_attn_mma_split_kv</code> <br> <code>该取 4 @ flash_attn_mma_share_kv &#91;defined(BUILD_FLASH_ATTN_MMA_L20)&#93;</code> |
| <a id="decision-084cb8a58954"></a><code>kMmaTileSeqLenQP</code> | <code>(kHeadDim&lt;= kMaxDForSmallBlockTile)? 8:8 @ launch_templates &#91;defined(ENABLE_FFPA_PERSIST_KV_G2S), else of (defined(ENABLE_FFPA_PERSIST_KV_G2S)〕)&#93;</code> |
| <a id="decision-4abcefe6da9c"></a><code>kStride</code> | <code>kThreadsPerBlock * kItemsPerThread，kItemsPerThread=4 @ fused_sampler_temperature</code> <br> <code>kThreadsPerBlock * kItemsPerThread，kThreadsPerBlock=256, kItemsPerThread=4 @ fused_sampler_temperature</code> |
| <a id="decision-6d5629f24a3f"></a><code>kTargetTiles</code> | <code>该取 64 @ entry</code> |
| <a id="decision-6bcccf1a2e7c"></a><code>kTileM</code> | <code>该取 128 @ entry</code> <br> <code>该取 16 @ count</code> <br> <code>该取 32 @ count</code> <br> <code>该取 48 @ count</code> <br> <code>该取 64 @ prefill</code> <br> <code>该取 8 @ count</code> |
| <a id="decision-107fdc1c0d0b"></a><code>kTileN</code> | <code>decltype(tilen_tag)::value @ assign_task</code> <br> <code>该取 128 @ entry</code> <br> <code>该取 64 @ entry</code> |
| <a id="decision-46c5dc78817b"></a><code>kValTileHeadDimV</code> | <code>(kHeadDim /(kMmaAtomN * kMmaTileHeadDimV))，kMmaAtomN=8, kMmaTileHeadDimV=1 @ launch_templates</code> <br> <code>getConfigWarpTileHeadDimV&lt;kHeadDim&gt;() @ launch_templates</code> |
| <a id="decision-2c9d5b9fb0f5"></a><code>kValTileSeqLenK</code> | <code>getConfigWarpTileSeqLenK&lt;kHeadDim&gt;() @ launch_templates</code> <br> <code>该取 8 @ notes-v2</code> |
| <a id="decision-0d52334d02c0"></a><code>kValTileSeqLenP</code> | <code>该取 1 @ launch_templates</code> |
| <a id="decision-26051289b552"></a><code>kValTileSeqLenQ</code> | <code>该取 1 @ launch_templates</code> |
| <a id="decision-9c226c83ac53"></a><code>kWarpTileHeadDimV</code> | <code>(kHeadDim /(kMmaAtomN * kMmaTileHeadDimV))，kMmaAtomN=8, kMmaTileHeadDimV=4 @ flash_attn_mma_split_kv</code> |
| <a id="decision-3d2ec6fc4e2e"></a><code>kWarpTileSeqLenK</code> | <code>(kHeadDim&lt;128)? 8:16 @ flash_attn_mma_tiling_qk</code> <br> <code>(kHeadDim&lt;128)? 8:2 @ flash_attn_mma_split_q</code> <br> <code>(kHeadDim&lt;128)? 8:4 @ flash_attn_mma_share_kv &#91;defined(BUILD_FLASH_ATTN_MMA_L20), else of (defined(BUILD_FLASH_ATTN_MMA_L20))&#93;</code> <br> <code>(kHeadDim&lt;128)? 8:8 @ flash_attn_mma_share_qkv &#91;defined(BUILD_FLASH_ATTN_MMA_L20), else of (defined(BUILD_FLASH_ATTN_MMA_L20))&#93;</code> <br> <code>2 * kMmaTileSeqLenQ，kMmaTileSeqLenQ=(2 * kHeadDim) / WARP_SIZE @ flash_attn_mma_tiling_qk_swizzle_qkv</code> |
| <a id="decision-d5c7a3506734"></a><code>kWarpTileSeqLenK</code> | <code>该取 2 @ flash_attn_mma_split_kv</code> |
| <a id="decision-26a6a93a03ec"></a><code>kWarpTileSeqLenP</code> | <code>该取 1 @ flash_attn_mma_share_kv &#91;defined(BUILD_FLASH_ATTN_MMA_L20), else of (defined(BUILD_FLASH_ATTN_MMA_L20)〕〕), else of (defined(BUILD_FLASH_ATTN_MMA_L20)〕), defined(BUILD_FLASH_ATTN_MMA_L20〕〕)&#93;</code> <br> <code>该取 2 @ flash_attn_mma_split_kv</code> |
| <a id="decision-7c48d4d9f015"></a><code>kWarpTileSeqLenQ</code> | <code>该取 1 @ flash_attn_mma_share_kv &#91;defined(BUILD_FLASH_ATTN_MMA_L20), else of (defined(BUILD_FLASH_ATTN_MMA_L20)〕〕), else of (defined(BUILD_FLASH_ATTN_MMA_L20)〕), defined(BUILD_FLASH_ATTN_MMA_L20〕〕)&#93;</code> <br> <code>该取 2 @ flash_attn_mma_split_kv</code> |
| <a id="decision-e4e1c7b3303a"></a><code>nbCacheVTilesPerXTile</code> | <code>exactDiv(warpTile.x,cacheVTileSeqLen) @ mha</code> |
| <a id="decision-ad85eb64c91c"></a><code>nbPagesPerCtaTile</code> | <code>exactDiv(ctaTile.x,tokensPerPage) @ mha</code> |
| <a id="decision-13e1386059dc"></a><code>nbTileBuffers</code> | <code>该取 2 @ mha</code> |
| <a id="decision-28d94b2d8acc"></a><code>nbWarpGrpsPerXTile</code> | <code>mha::min(nbCacheVTilesPerXTile,gemm1NbWarpGrps) @ mha</code> |
| <a id="decision-65c8fe85c743"></a><code>nbXItersPerCtaTile</code> | <code>exactDiv(ctaShapeInWarps.x,nbXTilesPerXIter) @ mha</code> |
| <a id="decision-cfb84d723464"></a><code>numTiles</code> | <code>stateValuesPerThread / elemsPerTileMember，stateValuesPerThread=DSTATE_PAD / lanesPerRow, elemsPerTileMember=sramReadsPerThreadPerTile * stateValuesPerBank @ kernel_selective_state_update_mtp_horizontal</code> <br> <code>stateValuesPerThread / elemsPerTileMember，stateValuesPerThread=DSTATE_PADDED / lanesPerRow, elemsPerTileMember=sramReadsPerThreadPerTile * stateValuesPerBank @ kernel_selective_state_update_mtp_async_horizontal</code> |
| <a id="decision-e86cfbd03da0"></a><code>pairsPerTileMember</code> | <code>elemsPerTileMember / 2，elemsPerTileMember=sramReadsPerThreadPerTile * stateValuesPerBank @ kernel_selective_state_update_mtp_async_horizontal</code> |
| <a id="decision-8764bd4b99a7"></a><code>rowGroup0Stride</code> | <code>kColumnGroup0Size * rowGroup1Stride，kColumnGroup0Size=4, rowGroup1Stride=kColumnGroup0Size @ fp4Op</code> |
| <a id="decision-5f2816c0c473"></a><code>rowGroup1Stride</code> | <code>kColumnGroup0Size，kColumnGroup0Size=4 @ fp4Op</code> |
| <a id="decision-db89124ac6ae"></a><code>runtimeStride</code> | <code>(coopStride != 0)? coopStride:min(coopSize,warpSize)，warpSize=32, coopStride=CoopStride&lt;Coop&gt;::value, coopSize=coop.size() @ reduce_copy__impl &#91;defined(_NCCL_DEVICE_REDUCE_COPY__IMPL_H_), defined(__CUDACC_EXTENDED_LAMBDA__), NCCL_CHECK_CUDACC &amp;&amp; defined(__CUDACC_EXTENDED_LAMBDA__)&#93;</code> |
| <a id="decision-a6b230ad8d9f"></a><code>sramReadsPerThreadPerTile</code> | <code>numBanks / lanesPerRow，lanesPerRow=async_horiz::LANES_PER_ROW, numBanks=32 @ kernel_selective_state_update_mtp_async_horizontal</code> <br> <code>numBanks / lanesPerRow，lanesPerRow=horiz::LANES_PER_ROW, numBanks=32 @ kernel_selective_state_update_mtp_horizontal</code> <br> <code>numBanks / lanesPerRow，lanesPerRow=simple_horiz::LANES_PER_ROW, numBanks=32 @ kernel_selective_state_update_mtp_simple</code> |
| <a id="decision-224f8d073d93"></a><code>xIterSeqStride</code> | <code>cacheVTileSeqStride * nbVItersPerXIter @ mha</code> |

固定源码示例。[device_primitives.cuh L22](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/device_primitives.cuh#L22) · [reduce_copy__impl.h L368](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/include/nccl_device/impl/reduce_copy__impl.h#L368)
