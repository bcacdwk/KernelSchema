# 算子库集成 · 原生 kernel、collective 与回写操作如何选择实现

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
| <a id="decision-ddba191e99f9"></a><code>defaultKernelLaunchPoolSize</code> | <code>该取 8 @ plugin</code> |

固定源码示例。[plugin.cc L29](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/plugins/profiler/example/plugin.cc#L29)

### 元素类型、数值与转换

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-c495e0e9d9f6"></a><code>Kernel_traits_f</code> | <code>layer_norm::Kernel_traits_finalize&lt;HIDDEN_SIZE,weight_t,input_t,residual_t,output_t,compute_t,index_t,HasColscaleConst,32 * 32,BYTES_PER_LDG_FINAL&gt; @ ln_bwd_kernels</code> |
| <a id="decision-3734c099c1da"></a><code>kMmaAccFloat32PV</code> | <code>该取 0 @ ffpa_attn_fwd_fp16_hdim1024 &#91;defined(ENABLE_FFPA_FORCE_PV_F16)&#93;</code> <br> <code>该取 1 @ ffpa_attn_fwd_bf16_hdim1024 &#91;defined(ENABLE_FFPA_FORCE_PV_F16), else of (defined(ENABLE_FFPA_FORCE_PV_F16))&#93;</code> |
| <a id="decision-60419095d7ce"></a><code>kMmaAccFloat32QK</code> | <code>该取 0 @ ffpa_attn_fwd_fp16_hdim1024 &#91;defined(ENABLE_FFPA_FORCE_QK_F16)&#93;</code> <br> <code>该取 1 @ ffpa_attn_fwd_bf16_hdim1024 &#91;defined(ENABLE_FFPA_FORCE_QK_F16), else of (defined(ENABLE_FFPA_FORCE_QK_F16))&#93;</code> |

固定源码示例。[ln_bwd_kernels.cuh L517-L526](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/ln_bwd_kernels.cuh#L517-L526) · [ffpa_attn_fwd_bf16_hdim1024.cu L19](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/csrc/cuffpa/generated/ffpa_attn_fwd_bf16_hdim1024.cu#L19)

### 调度、目标与后端

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-1acd15679857"></a><code>MMA_SM</code> | <code>该取 1 @ gemm_groupwise_sm100</code> |
| <a id="decision-7fbe381a1a21"></a><code>kNumDispatchRDMASenderWarps</code> | <code>该取 7 @ nixl_ep_ht</code> |

固定源码示例。[nixl_ep_ht.cu L1288](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/examples/device/ep/csrc/kernels/nixl_ep_ht.cu#L1288) · [gemm_groupwise_sm100.cu L53](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/gemm_groupwise_sm100.cu#L53)

### 生产者、消费者与完成

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-204733e62946"></a><code>AllMmaThreadsSync</code> | <code>该取 0 @ named_barriers</code> |
| <a id="decision-9935f87d7ab5"></a><code>MmaCooperativeStore</code> | <code>该取 2 @ named_barriers</code> |
| <a id="decision-98e1951cf557"></a><code>WGMMA_K</code> | <code>该取 16 @ hgemm_wgmma_fp16acc_stages_tn &#91;defined(NO_WGMMA_HGEMM_BIN), else of (!defined(NO_WGMMA_HGEMM_BIN)〕)&#93;</code> |
| <a id="decision-7331d571550e"></a><code>WGMMA_M</code> | <code>该取 64 @ hgemm_wgmma_fp16acc_stages_tn &#91;defined(NO_WGMMA_HGEMM_BIN), else of (!defined(NO_WGMMA_HGEMM_BIN)〕)&#93;</code> |
| <a id="decision-bd7ac10a7711"></a><code>WGMMA_N</code> | <code>该取 128 @ hgemm_wgmma_fp16acc_stages_tn &#91;defined(NO_WGMMA_HGEMM_BIN), else of (!defined(NO_WGMMA_HGEMM_BIN)〕)&#93;</code> |
| <a id="decision-1554c1a87607"></a><code>WMMA_K</code> | <code>该取 8 @ sgemm_wmma_tf32_stage</code> |

固定源码示例。[named_barriers.hpp L36](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/csrc/kda/sm90/collective/named_barriers.hpp#L36) · [named_barriers.hpp L38](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/csrc/kda/sm90/collective/named_barriers.hpp#L38)

### 返回值、状态与作用域

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-d68f2b75925c"></a><code>BlockKernelMaxNumTokens</code> | <code>该取 4 @ RoutingCustomPolicy</code> |
| <a id="decision-697049d465eb"></a><code>DynBlockKernelMaxNumExperts</code> | <code>该取 512 @ RoutingCustomPolicy</code> |
| <a id="decision-a3990347b8e3"></a><code>DynBlockKernelMaxNumTokens</code> | <code>该取 16 @ RoutingCustomPolicy</code> |
| <a id="decision-559f7e8e8c4f"></a><code>Kernel_traits_f</code> | <code>layer_norm::Kernel_traits_finalize&lt;HIDDEN_SIZE,weight_t,input_t,residual_t,output_t,compute_t,index_t,false,32 * 32,BYTES_PER_LDG_FINAL&gt; @ ln_parallel_residual_bwd_kernels</code> |
| <a id="decision-be51621d8d6a"></a><code>MMA_K</code> | <code>该取 16 @ hgemm_mma &#91;defined(NO_MMA_HGEMM_BIN), else of (!defined(NO_MMA_HGEMM_BIN)〕〕)&#93;</code> |
| <a id="decision-da5e1fdd2d4c"></a><code>MMA_M</code> | <code>该取 16 @ hgemm_mma &#91;defined(NO_MMA_HGEMM_BIN), else of (!defined(NO_MMA_HGEMM_BIN)〕〕)&#93;</code> |
| <a id="decision-a1abdd9c2831"></a><code>MMA_N</code> | <code>该取 8 @ hgemm_mma &#91;defined(NO_MMA_HGEMM_BIN), else of (!defined(NO_MMA_HGEMM_BIN)〕〕)&#93;</code> |
| <a id="decision-382d9ee61e27"></a><code>NUM_MMA_D</code> | <code>produce_v ? KTraits::NUM_MMA_D_VO:KTraits::NUM_MMA_D_QK @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-bdf991164e6e"></a><code>NUM_MMA_KV</code> | <code>该取 8 @ utils &#91;defined(FLASHINFER_UTILS_CUH_)&#93;</code> |
| <a id="decision-48103ca8236f"></a><code>NUM_MMA_KV_1</code> | <code>该取 4 @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> |
| <a id="decision-97a550b0e495"></a><code>NUM_MMA_KV_2</code> | <code>该取 2 @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> |
| <a id="decision-1f3c1040b090"></a><code>NUM_MMA_Q</code> | <code>该取 1 @ utils &#91;defined(FLASHINFER_UTILS_CUH_)&#93;</code> |
| <a id="decision-fb3ad5139466"></a><code>WMMA_K</code> | <code>该取 16 @ hgemm_wmma</code> |
| <a id="decision-eef1274de004"></a><code>WMMA_M</code> | <code>该取 16 @ hgemm_wmma</code> <br> <code>该取 32 @ hgemm_wmma</code> |
| <a id="decision-1c02cddd1305"></a><code>WMMA_N</code> | <code>该取 16 @ hgemm_wmma</code> <br> <code>该取 8 @ hgemm_wmma</code> |
| <a id="decision-9491fa66ec87"></a><code>kDynamicNumTokensPerPageKernelKey</code> | <code>该取 128 @ fmhaKernels</code> |
| <a id="decision-decda559a669"></a><code>kMaxDForSmallDKernel</code> | <code>该取 128 @ launch_templates</code> |
| <a id="decision-f1e782bd9238"></a><code>kMaxKernelSelectionPasses</code> | <code>该取 4 @ fmhaKernels</code> |
| <a id="decision-3e1206f36d6b"></a><code>kMmaAtomK</code> | <code>该取 16 @ launch_templates</code> |
| <a id="decision-07a83ac092f2"></a><code>kMmaAtomM</code> | <code>16,kMmaAtomN = 8,kMmaAtomK = 16 @ notes-v2</code> <br> <code>该取 16 @ launch_templates</code> |
| <a id="decision-d55563707074"></a><code>kMmaAtomN</code> | <code>该取 8 @ launch_templates</code> |

固定源码示例。[ln_parallel_residual_bwd_kernels.cuh L521-L530](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/ln_parallel_residual_bwd_kernels.cuh#L521-L530) · [persistent.cuh L654](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/persistent.cuh#L654)

### 存储空间、地址与对齐

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-12fab2c0abc8"></a><code>NUM_MMA_Q</code> | <code>kBf16VOSplit ? 1:get_num_mma_q(CTA_TILE_Q)，kBf16VOSplit=(sizeof(DTypeKV) &lt;= 2) &amp;&amp; !is_fp4_type_v&lt;DTypeKV&gt; &amp;&amp; (HEAD_DIM_VO &gt;= 512) &amp;&amp; (CTA_TILE_Q == 32) @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> <br> <code>kBf16VOSplit ? 1:get_num_mma_q(CTA_TILE_Q)，kBf16VOSplit=(sizeof(DTypeKV) == 2) &amp;&amp; (HEAD_DIM_VO &gt;= 512) &amp;&amp; (CTA_TILE_Q == 32) @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-b3849584d4da"></a><code>SMEM_BYTES_GAMMA</code> | <code>THREADS_PER_ROW * BATCH_SIZE * LDGS * sizeof(Wvec)，Wvec=typename Ktraits::Wvec @ ln_fwd_silu_kernel</code> |

固定源码示例。[prefill.cuh L2053](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/prefill.cuh#L2053) · [prefill.cuh L3618](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/prefill.cuh#L3618)

### 坐标、布局与分块

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-89b352612e99"></a><code>Kernel_traits</code> | <code>Kernel_traits&lt;weight_t,input_t,residual_t,output_t,compute_t,index_t,HIDDEN_SIZE,CTAS_PER_ROW,WARPS_M,WARPS_N,BYTES_PER_LDG&gt; @ ln_fwd_kernels</code> <br> <code>Kernel_traits&lt;weight_t,input_t,residual_t,output_t,compute_t,index_t,HIDDEN_SIZE,CTAS_PER_ROW,WARPS_M,WARPS_N,BYTES_PER_LDG_MAIN&gt; @ ln_bwd_kernels</code> |
| <a id="decision-a2189e3b03d8"></a><code>MMA_TILE_M</code> | <code>该取 2 @ hgemm_mma &#91;defined(NO_MMA_HGEMM_BIN), else of (!defined(NO_MMA_HGEMM_BIN)〕〕)&#93;</code> |
| <a id="decision-121bc0b7fa65"></a><code>MMA_TILE_N</code> | <code>该取 4 @ hgemm_mma &#91;defined(NO_MMA_HGEMM_BIN), else of (!defined(NO_MMA_HGEMM_BIN)〕〕)&#93;</code> |
| <a id="decision-f875c29893d6"></a><code>NUM_MMA_D_CKV</code> | <code>HEAD_DIM_CKV / 16 @ mla &#91;KernelTraits, defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-870417886ad8"></a><code>NUM_MMA_D_KPE</code> | <code>HEAD_DIM_KPE / 16 @ mla &#91;KernelTraits, defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-d8db30ceb541"></a><code>NUM_MMA_D_QK</code> | <code>HEAD_DIM_QK / 16 @ batch_pod &#91;!defined(FLASHINFER_PREFILL〕_CUH_)&#93;</code> |
| <a id="decision-bce03905b630"></a><code>NUM_MMA_D_VO</code> | <code>HEAD_DIM_VO / 16 @ batch_pod &#91;!defined(FLASHINFER_PREFILL〕_CUH_)&#93;</code> |
| <a id="decision-9c907b0fae47"></a><code>NUM_MMA_D_VO_TILE</code> | <code>NUM_MMA_D_VO&gt;16 ? 16:NUM_MMA_D_VO @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-857053a60916"></a><code>NUM_MMA_KV</code> | <code>CTA_TILE_KV_ / 16 @ mla &#91;KernelTraits, defined(FLASHINFER_MLA_FA2_CUH_)&#93;</code> |
| <a id="decision-16e356ac1a6d"></a><code>NUM_MMA_KV_FULL</code> | <code>CTA_TILE_KV / 16 @ prefill &#91;defined(FLASHINFER_PREFILL_CUH_)&#93;</code> |
| <a id="decision-5ce61377c04e"></a><code>NUM_MMA_Q_1</code> | <code>get_num_mma_q(CTA_TILE_Q_1) @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> |
| <a id="decision-2dd0e92b979b"></a><code>NUM_MMA_Q_2</code> | <code>get_num_mma_q(CTA_TILE_Q_2) @ persistent &#91;defined(FLASHINFER_PERSISTENT_CUH_)&#93;</code> |
| <a id="decision-f1ee18e8de0b"></a><code>NUM_MMA_Q_D</code> | <code>get_num_mma_q(CTA_TILE_Q_D) @ batch_pod &#91;!defined(FLASHINFER〕_POD_CUH_)&#93;</code> |
| <a id="decision-ca7afe68cb8b"></a><code>NUM_MMA_Q_P</code> | <code>get_num_mma_q(CTA_TILE_Q_P) @ batch_pod &#91;!defined(FLASHINFER〕_POD_CUH_)&#93;</code> |
| <a id="decision-a3228ecd8f86"></a><code>WMMA_TILE_M</code> | <code>该取 2 @ hgemm_wmma</code> <br> <code>该取 4 @ hgemm_wmma</code> |
| <a id="decision-a70701b73918"></a><code>WMMA_TILE_N</code> | <code>该取 2 @ hgemm_wmma</code> <br> <code>该取 4 @ hgemm_wmma</code> |
| <a id="decision-ffb98ff789b6"></a><code>elemsPerThreadEpilogue</code> | <code>DIM / warpSize @ kernel_selective_state_update_mtp_horizontal</code> <br> <code>DIM_PER_CTA / warpSize @ kernel_selective_state_update_mtp_async_horizontal</code> |

固定源码示例。[ln_bwd_kernels.cuh L463-L474](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/ln_bwd_kernels.cuh#L463-L474) · [ln_fwd_kernels.cuh L214-L225](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/ln_fwd_kernels.cuh#L214-L225)
