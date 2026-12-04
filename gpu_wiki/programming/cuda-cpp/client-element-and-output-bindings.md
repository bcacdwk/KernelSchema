# 算子库集成 · 乘数、累加与输出在原生接口里取什么类型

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
| <a id="decision-ed15bc1fa918"></a><code>ScalarBlockScan</code> | <code>cub::BlockScan&lt;uint32_t,BLOCK_THREADS,cub::BLOCK_SCAN_RAKING_MEMOIZE&gt; @ topk &#91;defined(FLASHINFER_TOPK_CUH_)&#93;</code> |

固定源码示例。[topk.cuh L1095](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/topk.cuh#L1095)

### 调度、目标与后端

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-e3799278e196"></a><code>nbComputeWarpsB</code> | <code>该取 8 @ mla_sm120</code> |

固定源码示例。[mla_sm120.cu L262](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/xqa/mla_sm120.cu#L262)

### 返回值、状态与作用域

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-00b6379375e2"></a><code>kScalarBytes</code> | <code>该取 4 @ gpu_pipe_microbench</code> |

固定源码示例。[gpu_pipe_microbench.cu L75](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/gpu_pipe_microbench.cu#L75)

### 存储空间、地址与对齐

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-2732d8d0f254"></a><code>itemsPerScalar</code> | <code>sizeof(WideT)/ sizeof(T) @ air_top_p</code> |
| <a id="decision-66804138925e"></a><code>kNumElements</code> | <code>sizeof(PackedType)/ sizeof(T) @ trtllm_mnnvl_allreduce &#91;defined(SRC_ALLREDUCE_FUSE_ALLREDUCE_RMSNORM_LOW_LATENCY_H_)&#93;</code> |

固定源码示例。[fuse_allreduce_rmsnorm_low_latency.h L152](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/allreduce/fuse_allreduce_rmsnorm_low_latency.h#L152) · [air_top_p.cuh L203](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/air_top_p.cuh#L203)

### 坐标、布局与分块

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-4526331a70cf"></a><code>numComputeThreads</code> | <code>horiz::NUM_COMPUTE_WARPS_PER_GROUP * warpSize @ kernel_selective_state_update_mtp_horizontal</code> |

固定源码示例。[kernel_selective_state_update_mtp_horizontal.cuh L234](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/mamba/kernel_selective_state_update_mtp_horizontal.cuh#L234)
