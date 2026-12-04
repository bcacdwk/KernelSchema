# 原生 atom 和迭代器怎样表示各自的 fragment

先看 atom 的 A/B/C/D 寄存器数组，再看每个寄存器所打包的逻辑元素与 lane 映射。

4 个 32-bit 寄存器是每个参与线程 16 B 的存储槽。算整个 warp 的载荷时再检查 lane 是否广播或重复。 [各代 atom 的寄存器](warp-mma-registers.md)

[返回张量与流水](layout-and-pipelines.md#r16-associated-types) · [GPU Wiki](../../README.md#by-problem)

<a id="decide-types"></a>

### 元素类型、数值与转换

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-6efbed784307"></a><code>AccumulatorFragment</code> | <code>逻辑元素 ElementAccumulator，共有 kElementsPerAccess 个，ElementAccumulator=float @ epilogue_with_visitor</code> <br> <code>逻辑元素 ElementAccumulator，共有 kElementsPerAccess 个；ElementAccumulator=float @ epilogue_with_visitor</code> |

固定源码示例。[epilogue_with_visitor.h L60-L60](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/epilogue/threadblock/epilogue_with_visitor.h#L60-L60) · [epilogue_with_visitor.h L60](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cutlass/epilogue/threadblock/epilogue_with_visitor.h#L60)

### 调度、目标与后端的同值特化

| 字段 | 固定实例的值或计算式 | 适用的实现或特化 |
|---|---|---|
| <a id="binding-6d62d2261a5e"></a><code>ARegisters</code> | <code>1 个 uint64_t 槽组成</code> | <code>gemm（SM103）；mma_sm100_umma（SM10）</code> |
| <a id="binding-9e21bbee0b04"></a><code>ARegisters</code> | <code>2 个 double 槽组成</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-3cd792c407ca"></a><code>ARegisters</code> | <code>4 个 double 槽组成</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-4fb9a5b4d199"></a><code>ARegisters</code> | <code>4 个 uint32_t 槽组成</code> | <code>mma_sm120；sm89_utils</code> |
| <a id="binding-fc6a8feda9a4"></a><code>ARegisters</code> | <code>8 个 double 槽组成</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-9c0e40c4cf5a"></a><code>ARegisters</code> | <code>complex&lt;double&gt;&#91;1&#93;</code> | <code>mma_sm80</code> |
| <a id="binding-4ef0bf919b96"></a><code>ARegisters</code> | <code>complex&lt;double&gt;&#91;2&#93;</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-2031302a591d"></a><code>ARegisters</code> | <code>complex&lt;double&gt;&#91;4&#93;</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-7701125f939a"></a><code>ARegisters</code> | <code>complex&lt;double&gt;&#91;8&#93;</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-a3d08df98136"></a><code>BRegisters</code> | <code>1 个 double 槽组成</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-c9c91124198d"></a><code>BRegisters</code> | <code>1 个 uint32_t 槽组成</code> | <code>mma_sm61</code> |
| <a id="binding-813bb605904f"></a><code>BRegisters</code> | <code>2 个 double 槽组成</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-910af0add811"></a><code>BRegisters</code> | <code>2 个 uint32_t 槽组成</code> | <code>mma_sm120；sm89_utils</code> |
| <a id="binding-387a9e49c58c"></a><code>BRegisters</code> | <code>4 个 double 槽组成</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-47b07192386e"></a><code>BRegisters</code> | <code>complex&lt;double&gt;&#91;1&#93;</code> | <code>mma_sm80（SM90）</code> |
| <a id="binding-0c439143c6d1"></a><code>BRegisters</code> | <code>complex&lt;double&gt;&#91;2&#93;</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-d75f01f5f370"></a><code>BRegisters</code> | <code>complex&lt;double&gt;&#91;4&#93;</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-21f56ffd02d4"></a><code>CRegisters</code> | <code>1 个 int32_t 槽组成</code> | <code>mma_sm61</code> |
| <a id="binding-422a78ea9424"></a><code>CRegisters</code> | <code>4 个 double 槽组成</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-bdb0635fde3d"></a><code>CRegisters</code> | <code>4 个 float 槽组成</code> | <code>mma_sm120（SM120, float_e2m1_t）；sm89_utils</code> |
| <a id="binding-d7a012a7cad3"></a><code>CRegisters</code> | <code>complex&lt;double&gt;&#91;2&#93;</code> | <code>mma_sm80</code> |
| <a id="binding-d6e2bb5c1765"></a><code>CRegisters</code> | <code>complex&lt;double&gt;&#91;4&#93;</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-272ce207cd24"></a><code>DRegisters</code> | <code>1 个 int32_t 槽组成</code> | <code>mma_sm61</code> |
| <a id="binding-af3ea68dc803"></a><code>DRegisters</code> | <code>1 个 uint128_t 槽组成</code> | <code>copy_sm100；copy_sm90</code> |
| <a id="binding-983ba1bd59b5"></a><code>DRegisters</code> | <code>1 个 uint256_t 槽组成</code> | <code>copy_sm100</code> |
| <a id="binding-28e190294c5c"></a><code>DRegisters</code> | <code>1 个 uint32_t 槽组成</code> | <code>copy_sm100（SM100）；copy_sm75（SM100）</code> |
| <a id="binding-15fd2b5a050b"></a><code>DRegisters</code> | <code>2 个 uint32_t 槽组成</code> | <code>copy_sm100；copy_sm75</code> |
| <a id="binding-040e58ecf351"></a><code>DRegisters</code> | <code>4 个 double 槽组成</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-da366bb4b25b"></a><code>DRegisters</code> | <code>4 个 float 槽组成</code> | <code>mma_sm120（SM120, float_e2m1_t）；sm89_utils</code> |
| <a id="binding-b1f5310103f1"></a><code>DRegisters</code> | <code>4 个 uint32_t 槽组成</code> | <code>copy_sm100；copy_sm75</code> |
| <a id="binding-a2efb109a099"></a><code>DRegisters</code> | <code>8 个 uint32_t 槽组成</code> | <code>copy_sm100</code> |
| <a id="binding-5caf5be4af9b"></a><code>DRegisters</code> | <code>complex&lt;double&gt;&#91;2&#93;</code> | <code>mma_sm80</code> |
| <a id="binding-ae70f3368a1f"></a><code>DRegisters</code> | <code>complex&lt;double&gt;&#91;4&#93;</code> | <code>mma_sm90（SM90）</code> |
| <a id="binding-a3e325a2cf06"></a><code>SFARegisters</code> | <code>1 个 uint32_t 槽组成</code> | <code>mma_sm100_umma</code> |
| <a id="binding-6e10eb8c6c99"></a><code>SFBRegisters</code> | <code>1 个 uint32_t 槽组成</code> | <code>mma_sm100_umma</code> |
| <a id="binding-1aa9ca37b532"></a><code>SRegisters</code> | <code>1 个 uint128_t 槽组成</code> | <code>copy_sm100；copy_sm75</code> |
| <a id="binding-737fe500c202"></a><code>SRegisters</code> | <code>1 个 uint256_t 槽组成</code> | <code>copy_sm100</code> |
| <a id="binding-a696ab91198b"></a><code>SRegisters</code> | <code>1 个 uint32_t 槽组成</code> | <code>copy_sm100（SM100）；copy_sm90</code> |
| <a id="binding-77aec7d75591"></a><code>SRegisters</code> | <code>1 个 uint64_t 槽组成</code> | <code>copy_sm100（SM100）</code> |
| <a id="binding-d2e783987030"></a><code>SRegisters</code> | <code>2 个 uint32_t 槽组成</code> | <code>copy_sm100；copy_sm90</code> |
| <a id="binding-fc5a8872065c"></a><code>SRegisters</code> | <code>4 个 uint32_t 槽组成</code> | <code>copy_sm100；copy_sm90</code> |
| <a id="binding-76398896267a"></a><code>SRegisters</code> | <code>8 个 uint32_t 槽组成</code> | <code>copy_sm100</code> |

[固定实例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm80.hpp#L357-L357)

### 调度、目标与后端

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-02e62b810476"></a><code>ARegisters</code> | <code>1 个 float 槽组成 @ mma_sm100</code> <br> <code>1 个 float2 槽组成 @ mma_sm100</code> <br> <code>1 个 uint32_t 槽组成 @ mma_sm100_umma</code> |
| <a id="decision-aa207e475b81"></a><code>BRegisters</code> | <code>1 个 float 槽组成 @ mma_sm100</code> <br> <code>1 个 float2 槽组成 @ mma_sm100</code> <br> <code>1 个 uint64_t 槽组成 @ mma_sm100_umma</code> <br> <code>16 个 uint32_t 槽组成 @ cute_extension &#91;SM120&#93;</code> <br> <code>4 个 uint32_t 槽组成 @ mma_sm120_sparse</code> <br> <code>8 个 uint32_t 槽组成 @ cute_extension &#91;SM120&#93;</code> |
| <a id="decision-528e5f727ed6"></a><code>CRegisters</code> | <code>1 个 float2 槽组成 @ mma_sm100</code> <br> <code>1 个 uint32_t 槽组成 @ mma_sm100_umma</code> <br> <code>16 个 float 槽组成 @ cute_extension &#91;SM120&#93;</code> <br> <code>32 个 float 槽组成 @ cute_extension &#91;SM120&#93;</code> |
| <a id="decision-edc667515eed"></a><code>DRegisters</code> | <code>1 个 float2 槽组成 @ mma_sm100</code> <br> <code>128 个 uint32_t 槽组成 @ copy_sm100 &#91;SM100&#93;</code> <br> <code>16 个 float 槽组成 @ cute_extension &#91;SM120&#93;</code> <br> <code>32 个 float 槽组成 @ cute_extension &#91;SM120&#93;</code> <br> <code>32 个 uint32_t 槽组成 @ copy_sm100 &#91;SM100&#93;</code> <br> <code>void @ mma_sm100_umma</code> |
| <a id="decision-5779f9b0fc12"></a><code>ERegisters</code> | <code>1 个 uint32_t 槽组成 @ mma_sm120_sparse</code> |
| <a id="decision-e99c9f041272"></a><code>SFARegisters</code> | <code>1 个 uint8_t 槽组成 @ mma_sm120 &#91;SM120, float_ue8m0_t&#93;</code> |
| <a id="decision-fb48b304ea82"></a><code>SFBRegisters</code> | <code>1 个 uint8_t 槽组成 @ mma_sm120 &#91;SM120, float_ue8m0_t&#93;</code> |
| <a id="decision-52cd273f213d"></a><code>kNumDispatchRegisters</code> | <code>kUseMoreEpilogueRegisters ? 48:96，kUseMoreEpilogueRegisters=kNumExpertsPerRank &lt;= 64 @ sm100_bf16_mega_moe &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)&#93;</code> |
| <a id="decision-8d963b31f834"></a><code>kNumEpilogueRegisters</code> | <code>kUseMoreEpilogueRegisters ? 208:160，kUseMoreEpilogueRegisters=kNumExpertsPerRank &lt;= 64 @ sm100_bf16_mega_moe &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)&#93;</code> |
| <a id="decision-9b95cf73e3e5"></a><code>kNumMathRegisters</code> | <code>(kNumPipelineUnrolls == 0 ? 232:240) @ sm90_fp8_gemm_1d1d &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 900)) or defined(__CLION_IDE__)&#93;</code> <br> <code>kNumMathThreads == 128 ? 248:224 @ sm90_bf16_gemm &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 900)) or defined(__CLION_IDE__)&#93;</code> |
| <a id="decision-2360a5035320"></a><code>kNumMathRegisters</code> | <code>kNumMathThreads == 128 ? 248:232 @ sm90_fp8_gemm_1d2d &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 900)) or defined(__CLION_IDE__)&#93;</code> <br> <code>该取 104 @ sm90_fp8_paged_mqa_logits</code> <br> <code>该取 112 @ sm90_fp8_mqa_logits</code> <br> <code>该取 224 @ sm100_mqa_logits</code> |
| <a id="decision-2bef0fe2e43e"></a><code>kNumMathRegisters</code> | <code>该取 232 @ sm90_bmk_bnk_mn &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 900)) or defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 900)) or defined(__CLION_IDE__〕)&#93;</code> <br> <code>该取 256 @ sm90_tf32_hc_prenorm_gemm &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 900)) or defined(__CLION_IDE__)&#93;</code> |
| <a id="decision-60bb9953ef29"></a><code>kNumNonEpilogueRegisters</code> | <code>kUseMoreEpilogueRegisters ? 40:88，kUseMoreEpilogueRegisters=kNumExpertsPerRank &lt;= 64 @ sm100_bf16_mega_moe &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)&#93;</code> |
| <a id="decision-fa34713b2a32"></a><code>kNumSpecializedRegisters</code> | <code>该取 56 @ sm100_mqa_logits</code> |
| <a id="decision-9195ef325bad"></a><code>kNumTMARegisters</code> | <code>(kNumPipelineUnrolls == 0 ? 40:24) @ sm90_fp8_gemm_1d1d &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 900)) or defined(__CLION_IDE__)&#93;</code> <br> <code>该取 32 @ sm90_fp8_mqa_logits</code> <br> <code>该取 40 @ sm90_bmk_bnk_mn &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 900)) or defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 900)) or defined(__CLION_IDE__〕)&#93;</code> |
| <a id="decision-31cbe8b58511"></a><code>kNumTMARegisters</code> | <code>该取 48 @ sm90_bf16_gemm &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 900)) or defined(__CLION_IDE__)&#93;</code> <br> <code>该取 64 @ sm90_fp8_paged_mqa_logits</code> |
| <a id="decision-30cb04ed52c0"></a><code>kUseMoreEpilogueRegisters</code> | <code>kNumExpertsPerRank&lt;= 64 @ sm100_bf16_mega_moe &#91;defined(__CUDA_ARCH__), defined(__CLION_IDE__), (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)&#93;</code> |

固定源码示例。[copy_sm100.hpp L7623-L7623](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/copy_sm100.hpp#L7623-L7623) · [copy_sm100.hpp L7670-L7670](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/copy_sm100.hpp#L7670-L7670)

### 存储空间、地址与对齐

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-de8f479f4d7e"></a><code>ARegisters</code> | <code>1 个 uint32_t 槽组成 @ gemm</code> |
| <a id="decision-1e43fe5515eb"></a><code>BRegisters</code> | <code>1 个 uint64_t 槽组成 @ gemm</code> |
| <a id="decision-da860f27f903"></a><code>CRegisters</code> | <code>1 个 uint32_t 槽组成 @ gemm</code> |
| <a id="decision-b8b87128385d"></a><code>DRegisters</code> | <code>1 个 uint16_t 槽组成 @ copy_red_global</code> <br> <code>1 个 uint64_t 槽组成 @ copy_red_global</code> <br> <code>void @ gemm</code> |
| <a id="decision-507dc5a8e524"></a><code>SRegisters</code> | <code>1 个 uint16_t 槽组成 @ copy_red_global</code> |

固定源码示例。[gemm.cuh L119](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/kerutils/include/kerutils/device/sm100/gemm.cuh#L119) · [gemm.cuh L121](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/kerutils/include/kerutils/device/sm100/gemm.cuh#L121)
