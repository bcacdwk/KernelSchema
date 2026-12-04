# 算子库集成 · pipeline、warp、cluster 和 shared-storage 的取值来源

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
| <a id="decision-59665217f1ac"></a><code>kWarpCount</code> | <code>该取 4 @ fused_rmsnorm_with_scale</code> |

固定源码示例。[fused_rmsnorm_with_scale.cu L145](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/normalization/fused_rmsnorm_with_scale.cu#L145)

### 调度、目标与后端

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-86a0ff56db5e"></a><code>kTaskScheduleInfoStride</code> | <code>sizeof(TaskScheduleInfo)/ sizeof(int) @ sched_task_info &#91;defined(SRC_ATTENTION_DECODE_SCHED_TASK_INFO_H_)&#93;</code> |
| <a id="decision-842541e8272f"></a><code>numStages</code> | <code>(totalStages&gt;= 4)? 4:totalStages，totalStages=DSTATE / stageCols @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> <br> <code>该取 3 @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> |
| <a id="decision-f67393bfb64a"></a><code>rowsPerStage</code> | <code>4 * numConsumers，numConsumers=4 @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> |
| <a id="decision-8fa98ffd2c59"></a><code>totalStages</code> | <code>DSTATE / stageCols，stageCols=2 * sectorSize / sizeof(state_t) @ kernel_selective_state_update_stp &#91;defined(FLASHINFER_MAMBA_ENABLE_SM90)&#93;</code> |

固定源码示例。[sched_task_info.h L33](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/attention/decode/sched_task_info.h#L33) · [kernel_selective_state_update_stp.cuh L1267](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/mamba/kernel_selective_state_update_stp.cuh#L1267)

### 生产者、消费者与完成

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-a07ab023af09"></a><code>CgaBarrier</code> | <code>MBarrier&lt;Scope::CGA&gt; @ barriers</code> |
| <a id="decision-e119b54e1571"></a><code>CtaBarrier</code> | <code>MBarrier&lt;Scope::CTA&gt; @ barriers</code> <br> <code>cuda::barrier&lt;cuda::thread_scope_block&gt; @ barriers</code> |
| <a id="decision-1ef94950833d"></a><code>CtaBarrierPair</code> | <code>MBarrierPair&lt;Scope::CTA,Scope::CTA&gt; @ utils</code> |
| <a id="decision-3ada88fc5fc0"></a><code>MaxNumTokensSingleCluster</code> | <code>NumBlocksPerCluster * NumThreads，NumThreads=1024 @ RoutingCustomPolicy</code> |
| <a id="decision-06ba85444b95"></a><code>MaxNumTokensSingleClusterScores</code> | <code>NumBlocksPerCluster * NumWarps，NumWarps=NumThreads / WarpSize @ RoutingCustomPolicy</code> |
| <a id="decision-335ae1097c20"></a><code>NumBarriersUsed</code> | <code>该取 4 @ named_barriers</code> |
| <a id="decision-604d8b779dcc"></a><code>kBarrierFlagCount</code> | <code>该取 256 @ trtllm_allreduce_fusion</code> |
| <a id="decision-4b8625f20d17"></a><code>kClusterMaxSize</code> | <code>该取 8 @ trtllm_allreduce</code> |
| <a id="decision-2b19288153da"></a><code>kNumEpilogueStages</code> | <code>该取 2 @ mega_moe</code> |
| <a id="decision-6afe3347caa7"></a><code>kNumStages</code> | <code>该取 2 @ nixl_ep_ht</code> <br> <code>该取 3 @ low_latency</code> |
| <a id="decision-973938deeee7"></a><code>kNumTMABufferBytesPerStage</code> | <code>kNumTMALoadBytes *(NUM_MAX_NVL_PEERS + 1)+ 16 @ nixl_ep_ht</code> |
| <a id="decision-1d5ca80904ab"></a><code>kNumTMAStoreStages</code> | <code>该取 2 @ mega_moe</code> |
| <a id="decision-46935585418f"></a><code>kStateStages</code> | <code>(kNumPasses == 1)? 1:2，kNumPasses=DIM_PER_CTA / kRowsPerPassLocal @ invoke_selective_state_update_mtp &#91;defined(FLASHINFER_MAMBA_INVOKE_SELECTIVE_STATE_UPDATE_MTP_CUH_)&#93;</code> |
| <a id="decision-be0e4e17556d"></a><code>n_clusters</code> | <code>static_cast&lt;int&gt;(num_clusters) @ flashinfer_fast_topk_clusters_binding</code> |
| <a id="decision-58917aeb94aa"></a><code>nbOtherBarriers</code> | <code>nbVBuffers * gemm1NbWarpGrps + gemm1NbWarpGrps @ mha</code> |

固定源码示例。[low_latency.cu L1219](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/low_latency.cu#L1219) · [nixl_ep_ht.cu L1626](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/examples/device/ep/csrc/kernels/nixl_ep_ht.cu#L1626)

### 存储空间、地址与对齐

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-527b0ba311e3"></a><code>kNumTMABufferBytesPerStage</code> | <code>kNumTMALoadBytes *(NUM_MAX_NVL_PEERS + 1)+ 16，kNumTMALoadBytes=sizeof(int4) * 32 @ nixl_ep_ht</code> |

固定源码示例。[nixl_ep_ht.cu L2020](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/examples/device/ep/csrc/kernels/nixl_ep_ht.cu#L2020)

### 坐标、布局与分块

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-40c57158b60b"></a><code>NumThreads</code> | <code>该取 1024 @ RoutingCustomPolicy</code> |
| <a id="decision-116cfaf49e1b"></a><code>kNumMathThreadsPerGroup</code> | <code>该取 128 @ compiler</code> |
| <a id="decision-6baf3e4462ae"></a><code>kNumThreads</code> | <code>256,kNumExpertsPerSM = 4,kNumRanksPerSM = 8 @ layout</code> <br> <code>WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK @ ffpa_attn_fwd</code> <br> <code>WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK，kMmaTileSeqLenQ=2, kMmaTileSeqLenK=4 @ flash_attn_mma_split_kv</code> <br> <code>WARP_SIZE * kMmaTileSeqLenQ * kMmaTileSeqLenK，kMmaTileSeqLenQ=getConfigMmaTileSeqLenQP&lt;kHeadDim&gt;(), kMmaTileSeqLenK=1 @ launch_templates</code> <br> <code>该取 1024 @ nixl_ep_ll</code> <br> <code>该取 32 @ nixl_ep_ll</code> <br> <code>该取 512 @ nixl_ep_ht</code> |
| <a id="decision-8144ff34a385"></a><code>kThreadsPerBlock</code> | <code>该取 1024 @ fused_sampler</code> <br> <code>该取 256 @ fused_sampler_temperature</code> |
| <a id="decision-4604b25118e6"></a><code>kThreadsPerBlock2</code> | <code>kNmax * kMaxTopK，kNmax=kMaxBlocksPerBatch&lt;kMaxTopK&gt; @ fused_sampler</code> |
| <a id="decision-2d953e513cf0"></a><code>kWarpCount</code> | <code>kThreadsPerBlock / kWarpSize，kWarpSize=32 @ fused_sampler_temperature</code> |

固定源码示例。[fused_sampler.cu L307](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/sampler/fused_sampler.cu#L307) · [fused_sampler.cu L34](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/sampler/fused_sampler.cu#L34)
