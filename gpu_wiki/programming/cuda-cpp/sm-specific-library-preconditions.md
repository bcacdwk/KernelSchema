# 按真实特化定位库的少见编译错误

按命中的具体运算检查位宽、布局和允许的 A/B 类型组合。

128-bit 向量操作的输入类型必须占 16 B；给 8 B 类型即使地址碰巧 16 B 对齐，位宽检查仍会失败。 [FlashMLA 向量访问](#vector-io)

从报错中的模板或宏识别对应目标，按每个具体条件修改输入。各个例子给出一项会通过或会拒绝的控制，目标板计时与这些静态检查分开。

<a id="vector-io"></a>

## FlashMLA 的 SM80 和 SM100 向量读写各接收什么

SM80 的 KU_LDG_128 要求 global 地址与结果缓冲的类型分别是指针或数组，并将两个 64 位输出交给 v2.u64，合 16 B。SM100 的 KU_LDG_256 对两侧施加同样的类别检查，改由 v4.u64 产生四个 64 位结果，共 32 B；KU_STG_256 从源缓冲取四个 64 位值写 global，也同时检查源和目标类别。传一个普通 64 位标量会在宏展开处被拒。指针类型通过后还需满足实际地址对齐和可访问范围。 [SM80 读](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/kerutils/include/kerutils/device/sm80/intrinsics.cuh#L133-L145) · [SM100 读](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/kerutils/include/kerutils/device/sm100/intrinsics.cuh#L183-L195) · [SM100 写](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/kerutils/include/kerutils/device/sm100/intrinsics.cuh#L199-L210)

<a id="mx-input-pair"></a>

## MX 混合精度允许哪几种 A/B 配对

该 CUTLASS builder 的 MX_F4F6F8 分支用 UE8M0 作为 scale。A、B 可以同时使用运行时选择的 FP4/FP6/FP8 标签；也可以两者均取编译期类型，各自在 E2M1、E2M3、E3M2、E4M3、E5M2 中选。静态 E4M3 A 配动态 FP4 B 不符合这两组选择，静态 E4M3 × E2M1 满足此项，后面仍要核布局、scale vector 和 schedule。多个父锁中同一检查可能位于 sm1xx_common 或较早的 SM100 builder。 [共用 builder 的两个分支](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/builders/sm1xx_common.inl#L541-L578) · [早期 SM100 builder 同一条件](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cutlass/gemm/collective/builders/sm100_blockscaled_umma_builder.inl#L202-L234)

<a id="activation"></a>

## fpA/intB 分发为何拒绝 FP8 激活

在固定 FlashInfer 的 TensorRT-LLM 适配器中，半精度和 float 可通过此检查；ENABLE_BF16 打开时再允许 __nv_bfloat16，且此分支内同时定义 ENABLE_FP8 才列入 __nv_fp8_e4m3。仅开启 FP8 而 BF16 分支未启用时，实际编译走 half/float 的 else 分支。此处限制 activation，不能据此断言某个 weight 类型或当前设备已执行。 [嵌套的两个编译开关](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/fpA_intB_gemm/fpA_intB_gemm_template.h#L58-L79)

<a id="radix"></a>

## 自定义 radix 分解能返回空字段元组吗

CUB 的 for_each_member_impl 要求 tuple 至少有一个成员，即 sizeof...(Ts) 非零。digit extractor 随后以反向下标序列访问成员，从最低有效字段向最高有效字段处理；单字段可通过非空检查，空元组在实例化时拒绝。 [CUB 聚合字段次序](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/block/radix_rank_sort_operations.cuh#L164-L175)

<a id="async-memory"></a>

## 异步分配的资源属性需要什么

cuda::__uninitialized_async_buffer 的属性包必须至少含一个 execution-space property。该类把属性传给类型擦除的 memory resource，并保存 stream、元素数和 alignof(T)；仅从元素类型无法决定资源可在哪个空间访问。 [资源属性与对象存储](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__container/uninitialized_async_buffer.h#L75-L93)

<a id="wmma-70-73"></a>

## 旧 SM70 WMMA · FP16 操作数

归档的 WMMA 模板在 FP16 乘数这一特化只允许 M×N×K 为 16×16×16、8×32×16 或 32×8×16。取 8×32×16 合法；原错误消息把中间形状印为 8×328×16，实际比较使用 N=32。这是定版 Doxygen 内嵌头的形状谓词。 [生成视图 l00073](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/wmma__sm70_8h_source.html#L101)

<a id="wmma-72-70"></a>

## 旧 SM72 WMMA · 有符号 INT8 操作数

归档的 WMMA 模板在 有符号 INT8 乘数这一特化只允许 M×N×K 为 16×16×16、8×32×16 或 32×8×16。取 8×32×16 合法；原错误消息把中间形状印为 8×328×16，实际比较使用 N=32。这是定版 Doxygen 内嵌头的形状谓词。 [生成视图 l00070](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/wmma__sm72_8h_source.html#L101)

<a id="wmma-72-150"></a>

## 旧 SM72 WMMA · 无符号 INT8 操作数

归档的 WMMA 模板在 无符号 INT8 乘数这一特化只允许 M×N×K 为 16×16×16、8×32×16 或 32×8×16。取 8×32×16 合法；原错误消息把中间形状印为 8×328×16，实际比较使用 N=32。这是定版 Doxygen 内嵌头的形状谓词。 [生成视图 l00150](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/wmma__sm72_8h_source.html#L101)

[返回按真实特化定位库的少见编译错误专题](target-selection.md#libraries) · [GPU Wiki 目录](../../README.md)

<a id="decide-operations"></a>

### 通信端点、请求与连接

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-8344c9fd136a"></a><code>tensorrt_llm::kernels::computeHelixMaxChannelCount</code> | <code>原函数入口 → 原函数入口</code> |

固定源码示例。[trtllm_dcp_alltoall.cu L153](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/trtllm_dcp_alltoall.cu#L153)

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b36da546e665"></a><code>#if</code> | <code>(std::is_same_v&lt;DTypeQ, nv_bfloat16&gt;) → (std::is_same_v&lt;DTypeQ, nv_bfloat16&gt;)</code> |
| <a id="decision-9ce3ec2aae8d"></a><code>FLASHINFER_ERROR</code> | <code>(std::is_same_v&lt;AT, __nv_fp8_e5m2&gt; &amp;&amp; std::is_same_v&lt;BT, __nv_fp8_e5m2&gt;) → (std::is_same_v&lt;AT, __nv_fp8_e5m2&gt; &amp;&amp; std::is_same_v&lt;BT, __nv_fp8_e5m2&gt;)</code> <br> <code>(std::is_same_v&lt;T, __nv_fp8_e4m3&gt;) / (std::is_same_v&lt;T, __nv_fp8_e5m2&gt;) / (std::is_same_v&lt;T, __nv_bfloat16&gt;) / (std::is_same_v&lt;T, half&gt;) → (std::is_same_v&lt;T, __nv_fp8_e4m3&gt;) / (std::is_same_v&lt;T, __nv_fp8_e5m2&gt;) / (std::is_same_v&lt;T, __nv_bfloat16&gt;) / (std::is_same_v&lt;T, half&gt;)</code> |
| <a id="decision-c85583055d5a"></a><code>Fp8PerTensorLauncher::getValidConfigs</code> | <code>(dtype_act == btg::Dtype::Bfloat16 &amp;&amp; dtype_weights == btg::Dtype::Bfloat16) / (fp8_quantization_type == Fp8QuantizationType::DeepSeekFp8 &amp;&amp; dtype_act == btg::Dtype::E4m3 &amp;&amp; dtype_weights == btg::Dtype::E4m3) / (fp8_quantization_type == Fp8QuantizationType::MxFp8 &amp;&amp; dtype_act == btg::Dtype::MxE4m3 &amp;&amp; dtype_weights == btg::Dtype::MxE4m3) / ((fp8_quantization_type == Fp8QuantizationType::PerTensorFp8 &#124;&#124; fp8_quantization_type == Fp8QuantizationType::NoneFp8) &amp;&amp; dtype_weights == btg::Dtype::E4m3) → (dtype_act == btg::Dtype::Bfloat16 &amp;&amp; dtype_weights == btg::Dtype::Bfloat16) / (fp8_quantization_type == Fp8QuantizationType::DeepSeekFp8 &amp;&amp; dtype_act == btg::Dtype::E4m3 &amp;&amp; dtype_weights == btg::Dtype::E4m3) / (fp8_quantization_type == Fp8QuantizationType::MxFp8 &amp;&amp; dtype_act == btg::Dtype::MxE4m3 &amp;&amp; dtype_weights == btg::Dtype::MxE4m3) / ((fp8_quantization_type == Fp8QuantizationType::PerTensorFp8 &#124;&#124; fp8_quantization_type == Fp8QuantizationType::NoneFp8) &amp;&amp; dtype_weights == btg::Dtype::E4m3)</code> |
| <a id="decision-dd8b6804b145"></a><code>at::TensorOptions</code> | <code>DG_TENSORMAP_COMPATIBLE；(sf.scalar_type() == torch::kFloat and (gran_k == 32 or gran_k == 128) and arch_major == 10) → DG_TENSORMAP_COMPATIBLE；(sf.scalar_type() == torch::kFloat and (gran_k == 32 or gran_k == 128) and arch_major == 10)</code> |
| <a id="decision-dde86a545d1c"></a><code>bmm1_scale.as</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-846612bb6ac9"></a><code>bmm2_scale.as</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-b4f26a904a0e"></a><code>cutlass::round_up</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-6a13ad63ceb1"></a><code>fp4_quantize</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-2ce046958816"></a><code>gemm1_weights.dtype</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-3d6bfa81e62b"></a><code>gemm1_weights_scale.ndim</code> | <code>(quantization_type == Fp8QuantizationType::DeepSeekFp8) → (quantization_type == Fp8QuantizationType::DeepSeekFp8)</code> |
| <a id="decision-554d01e86d8c"></a><code>gemm2_weights.dtype</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-92d97b67e8ad"></a><code>gemm2_weights_scale.ndim</code> | <code>(quantization_type == Fp8QuantizationType::DeepSeekFp8) → (quantization_type == Fp8QuantizationType::DeepSeekFp8)</code> |
| <a id="decision-e5640fd6ec16"></a><code>maybe_bmm1_scale_log2_tensor.has_value</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-5073b787ad2d"></a><code>maybe_bmm2_scale_tensor.has_value</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-2ea618a08830"></a><code>nvfp4_quant_and_per_token_scale</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-b81666bf389d"></a><code>reinterpret_cast</code> | <code>ti &lt; static_cast&lt;size_t&gt;(data_shape&#91;0&#93;) / group &lt; groups_per_hidden_dim / ki &lt; sf_vec_size → ti &lt; static_cast&lt;size_t&gt;(data_shape&#91;0&#93;) / group &lt; groups_per_hidden_dim / ki &lt; sf_vec_size</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-d4811decbf18"></a><code>rope_quantize</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-ef250e3ccd45"></a><code>std::make_unique</code> | <code>(quantization_type == Fp8QuantizationType::DeepSeekFp8 &amp;&amp; dtype_act == btg::Dtype::E4m3 &amp;&amp; dtype_weights == btg::Dtype::E4m3) → (quantization_type == Fp8QuantizationType::DeepSeekFp8 &amp;&amp; dtype_act == btg::Dtype::E4m3 &amp;&amp; dtype_weights == btg::Dtype::E4m3)</code> |
| <a id="decision-3ec1dbea3fa0"></a><code>torch::arange</code> | <code>DG_TENSORMAP_COMPATIBLE；(sf.scalar_type() == torch::kFloat and (gran_k == 32 or gran_k == 128) and arch_major == 10) → DG_TENSORMAP_COMPATIBLE；(sf.scalar_type() == torch::kFloat and (gran_k == 32 or gran_k == 128) and arch_major == 10)</code> |

固定源码示例。[layout.hpp L52](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/csrc/apis/layout.hpp#L52) · [trtllm_fused_moe_kernel_launcher.cu L2445](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/trtllm_fused_moe_kernel_launcher.cu#L2445)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4a370118cebd"></a><code>#define</code> | <code>#define FLASHINFER_CUBLAS_CHECK(EXPR) \ { \ cublasStatus_t e = (EXPR); \ FLASHINFER_CHECK(e == CUBLAS_STATUS_SUCCESS, \ "CUBLAS Error: " + std::string(cublasGetStatusString(e))); \ } → 原函数入口</code> |
| <a id="decision-0f5479d4a211"></a><code>DG_STATIC_ASSERT</code> | <code>(kNumBytes &gt; 0 and kNumBytes % 16 == 0) / (kNumBytes &gt; 0 and kNumBytes % 8 == 0) / (kNumBytes &gt; 0 and kNumBytes % 4 == 0) → (kNumBytes &gt; 0 and kNumBytes % 16 == 0) / (kNumBytes &gt; 0 and kNumBytes % 8 == 0) / (kNumBytes &gt; 0 and kNumBytes % 4 == 0)</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-a79d6ddca0f4"></a><code>FLASHINFER_ERROR</code> | <code>(!foundKernels) → (!foundKernels)</code> <br> <code>(num_qo_heads % num_kv_heads != 0) → (num_qo_heads % num_kv_heads != 0)</code> |

固定源码示例。[utils.cuh L60](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/common/utils.cuh#L60) · [utils.cuh L69](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/common/utils.cuh#L69)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-17a435e7b17c"></a><code>BatchPrefillWithPagedKVCacheDispatched</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-376e3c649846"></a><code>BatchPrefillWithRaggedKVCacheDispatched</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-d973f47f84dd"></a><code>BatchPrefillWithRaggedKVCacheSM90Run</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-7272ea2505d3"></a><code>CUTE_INVALID_CONTROL_PATH</code> | <code>else of (defined(CUTE_ARCH_TMA_SM90_ENABLED)) → else of (defined(CUTE_ARCH_TMA_SM90_ENABLED))</code> |
| <a id="decision-f1a13a402846"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-b06f4746197d"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-3a8d07003fbe"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-1d82bceff94c"></a><code>DISPATCH_FLOATING_TYPES_FOR_ALLREDUCE</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-cecb89520645"></a><code>DISPATCH_FLOATING_TYPES_FOR_MNNVL_ALLREDUCE</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-b3d0886ce108"></a><code>DISPATCH_context</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-2fea810d0115"></a><code>SinglePrefillWithKVCacheDispatched</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-496b99e98a0e"></a><code>cast_smem_ptr_to_uint</code> | <code>defined(CUTE_ARCH_TMA_SM90_ENABLED) → defined(CUTE_ARCH_TMA_SM90_ENABLED)</code> |
| <a id="decision-fe1268dae708"></a><code>clock64</code> | <code>(defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)；(warp_idx == 0 and cute::elect_one_sync()) / (warp_idx == 1 and is_leader_cta) / (scheduler.get_next_block(m_block_idx, n_block_idx)) / k_block_idx &lt; num_total_k_blocks / (kTensorCoreUtilControl &lt; 100) / (cute::elect_one_sync()) / (clock64() - start_clock &lt; kNumDummyCycles) → (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)；(warp_idx == 0 and cute::elect_one_sync()) / (warp_idx == 1 and is_leader_cta) / (scheduler.get_next_block(m_block_idx, n_block_idx)) / k_block_idx &lt; num_total_k_blocks / (kTensorCoreUtilControl &lt; 100) / (cute::elect_one_sync()) / (clock64() - start_clock &lt; kNumDummyCycles)</code> |
| <a id="decision-b723dbabea57"></a><code>clock64</code> | <code>(defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)；(warp_idx == 0 and cute::elect_one_sync()) / (warp_idx == 1 and is_leader_cta) / (scheduler.get_next_block(m_block_idx, n_block_idx)) / k_block_idx &lt; num_total_k_blocks / (kTensorCoreUtilControl &lt; 100) → (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)；(warp_idx == 0 and cute::elect_one_sync()) / (warp_idx == 1 and is_leader_cta) / (scheduler.get_next_block(m_block_idx, n_block_idx)) / k_block_idx &lt; num_total_k_blocks / (kTensorCoreUtilControl &lt; 100)</code> |
| <a id="decision-5e2af349c393"></a><code>dispatchMXFP8xMXFP8GemmClusterShapeSm100</code> | <code>(gemmConfig.tile_config_sm100) → (gemmConfig.tile_config_sm100)</code> |
| <a id="decision-538297885108"></a><code>dispatchNVFP4xNVFP4GemmClusterShapeSm100</code> | <code>(gemmConfig.tile_config_sm100) → (gemmConfig.tile_config_sm100)</code> |
| <a id="decision-b5c8cacd7c65"></a><code>dispatchNVFP4xNVFP4GemmClusterShapeSm103</code> | <code>(gemmConfig.tile_config_sm100) → (gemmConfig.tile_config_sm100)</code> |
| <a id="decision-1b55b2a22396"></a><code>flashinfer::SinglePrefillWithKVCacheDispatched</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-d9c76fff63ab"></a><code>genericMxfp8GemmKernelLauncherSm120</code> | <code>(gemmConfig.tile_config_sm120) → (gemmConfig.tile_config_sm120)</code> |
| <a id="decision-765a9ba750d4"></a><code>single_prefill_with_kv_cache_sm90</code> | <code>原函数入口 → 原函数入口</code> |

固定源码示例。[copy_sm90_bulk_reduce.hpp L21](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/copy_sm90_bulk_reduce.hpp#L21) · [copy_sm90_bulk_reduce.hpp L27](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/copy_sm90_bulk_reduce.hpp#L27)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-18d7c0ef4aeb"></a><code>cutlass::arch::NamedBarrier::arrive</code> | <code>i &gt; 0 → i &gt; 0</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-03ffba970205"></a><code>cutlass::arch::NamedBarrier::sync</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-82670c06d1a2"></a><code>genericFp4GemmKernelLauncher</code> | <code>(UseStreamK) → (UseStreamK)</code> <br> <code>(gemmConfig.cluster_shape) → (gemmConfig.cluster_shape)</code> |
| <a id="decision-9351415c8e68"></a><code>genericFp4GemmKernelLauncherStreamK</code> | <code>(UseStreamK) → (UseStreamK)</code> |
| <a id="decision-fecfb172d0f1"></a><code>genericFp4UltraGemmKernelLauncher</code> | <code>(gemmConfig.cluster_shape) → (gemmConfig.cluster_shape)</code> |
| <a id="decision-d55715d83372"></a><code>genericMxfp8GemmKernelLauncher</code> | <code>(gemmConfig.cluster_shape) → (gemmConfig.cluster_shape)</code> |
| <a id="decision-d3c6bffe3a93"></a><code>pipeline.consumer_wait</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-527a8b6b7108"></a><code>pipeline_.consumer_wait</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-ddd5cde8b4f2"></a><code>tensorrt_llm::common::getMultiProcessorCount</code> | <code>(useDynBlock) / (useStaticBlock) / (useSingleCluster) / (canUseCoop) → (useDynBlock) / (useStaticBlock) / (useSingleCluster) / (canUseCoop)</code> |

固定源码示例。[trtllm_fused_moe_routing_common.cu L105](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/fused_moe/trtllm_backend/trtllm_fused_moe_routing_common.cu#L105) · [pipeline.cuh L124](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/sm120/nvfp4_attention_sm120/primitives/pipeline.cuh#L124)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-6b48095f66af"></a><code>#define</code> | <code>!defined(CUTLASS_GDC_ENABLED) → !defined(CUTLASS_GDC_ENABLED)</code> <br> <code>defined(ENABLE_FP8) → defined(ENABLE_FP8)</code> <br> <code>else of (DISABLE_TIMEOUT) → else of (DISABLE_TIMEOUT)</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-b97bb5908a5b"></a><code>BatchDecodeWithPagedKVCachePlan</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-51a20a7b6ba8"></a><code>C++ 调用的实参</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-6ebf4b739bc2"></a><code>CUDA_ARCH_CONDITIONAL_OR_FAMILY</code> | <code>!defined(CUTLASS_GDC_ENABLED) → !defined(CUTLASS_GDC_ENABLED)</code> |
| <a id="decision-c09c251a3144"></a><code>CUDA_ARCH_FAMILY</code> | <code>!defined(CUTLASS_GDC_ENABLED) → !defined(CUTLASS_GDC_ENABLED)</code> |
| <a id="decision-5fe4aa7e7688"></a><code>CUTLASS_CUDA_DRIVER_WRAPPER_CALL</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-5eb167147d4f"></a><code>DG_CUDA_UNIFIED_CHECK</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-275009bb9b2d"></a><code>DG_NVRTC_CHECK</code> | <code>(get_env&lt;int&gt;("DG_JIT_DEBUG", 0) or compile_result != NVRTC_SUCCESS) / (log_size &gt; 1) → (get_env&lt;int&gt;("DG_JIT_DEBUG", 0) or compile_result != NVRTC_SUCCESS) / (log_size &gt; 1)</code> <br> <code>(ptx_path.has_value()) → (ptx_path.has_value())</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-b2c1575db31e"></a><code>DecodePlan</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-de2838c709da"></a><code>FLASHINFER_CUBLAS_CALL</code> | 该式直接决定结果 |
| <a id="decision-a6bbaefc8a89"></a><code>FLASHINFER_CUDA_CALL</code> | 该式直接决定结果 |
| <a id="decision-e88e14555d32"></a><code>OnlineSoftmax</code> | 该式直接决定结果 |
| <a id="decision-922eadfa0c97"></a><code>append_paged_kv_cache</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-1c23a73d53eb"></a><code>append_paged_mla_kv_cache</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-4c586e77d250"></a><code>apply_llama31_rope</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-0c757f540ed1"></a><code>apply_llama31_rope_pos_ids</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-5bfb2860e181"></a><code>at::cuda::ScalarTypeToCudaDataType</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-96f663a32fe9"></a><code>at::cuda::getCurrentDeviceProperties</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-66b3b876068c"></a><code>blackwell_fmha_plan</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-1ac7c6e08b91"></a><code>call_external_command</code> | <code>(ptx_path.has_value()) → (ptx_path.has_value())</code> <br> <code>else of (defined(DG_JIT_USE_LIBRARY_ENUM_KERNELS)) → else of (defined(DG_JIT_USE_LIBRARY_ENUM_KERNELS))</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-b279ed7b4eb8"></a><code>check_tensor_param</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-3e8afbfd041c"></a><code>clock64</code> | <code>(selected) / (clock64() - start &lt; 128) → (selected) / (clock64() - start &lt; 128)</code> <br> <code>(selected) → (selected)</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-8025757c1f46"></a><code>command.c_str</code> | <code>(get_env("DG_JIT_DEBUG", 0) or get_env("DG_JIT_PRINT_COMPILER_COMMAND", 0)) → (get_env("DG_JIT_DEBUG", 0) or get_env("DG_JIT_PRINT_COMPILER_COMMAND", 0))</code> |
| <a id="decision-8e6eba0b5957"></a><code>cutlass::maximum</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-29304b434a64"></a><code>cutlass::minimum</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-94d10b1fc09a"></a><code>device_runtime-&gt;get_cublaslt_handle</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-4395eb8aa315"></a><code>ffi::Tensor::FromEnvAlloc</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-b9b2e91d70c7"></a><code>fmtstr</code> | <code>(result) → (result)</code> |
| <a id="decision-2ae4eef0c081"></a><code>gamma.data_ptr</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-1195d9eebc72"></a><code>gamma.has_value</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-d4f3a844ece3"></a><code>gamma.size</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-2eff78b7a589"></a><code>gemm</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-487bef319a66"></a><code>gemm.isValidConfig</code> | <code>(gemm.isValidConfig(config, gemmData)) → (gemm.isValidConfig(config, gemmData))</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-dd8c31ea61ed"></a><code>gemm1_alpha.has_value</code> | <code>(gemm1_alpha.has_value() &#124;&#124; gemm1_beta.has_value() &#124;&#124; gemm1_clamp_limit.has_value()) → (gemm1_alpha.has_value() &#124;&#124; gemm1_beta.has_value() &#124;&#124; gemm1_clamp_limit.has_value())</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-ef890c0d5d8c"></a><code>gemm1_beta.has_value</code> | <code>(gemm1_alpha.has_value() &#124;&#124; gemm1_beta.has_value() &#124;&#124; gemm1_clamp_limit.has_value()) → (gemm1_alpha.has_value() &#124;&#124; gemm1_beta.has_value() &#124;&#124; gemm1_clamp_limit.has_value())</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-e7bfa2537f0f"></a><code>gemm1_clamp_limit.has_value</code> | <code>(gemm1_alpha.has_value() &#124;&#124; gemm1_beta.has_value() &#124;&#124; gemm1_clamp_limit.has_value()) → (gemm1_alpha.has_value() &#124;&#124; gemm1_beta.has_value() &#124;&#124; gemm1_clamp_limit.has_value())</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-8c475197eaff"></a><code>gemmRunner.getConfigs</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-5e695ee4d413"></a><code>getCutlassConfigs</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-c0101309b824"></a><code>get_best_config</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-67579ad68f76"></a><code>launchMHAFlashInfer</code> | <code>else of (MLA_WRAPPER) → else of (MLA_WRAPPER)</code> |
| <a id="decision-2fdf76824eef"></a><code>mGemm2.getDefaultValidConfigIndex</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-6b81e6c61c13"></a><code>mGemm2.run</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-96f5e7e14015"></a><code>mPermuteGemm1.getDefaultValidConfigIndex</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-192c3e86bb9b"></a><code>mPermuteGemm1.run</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-88b69e59f777"></a><code>moeActivation</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-5a28729c8b7f"></a><code>ptx_command.c_str</code> | <code>(ptx_path.has_value()) / (get_env("DG_JIT_DEBUG", 0) or get_env("DG_JIT_PRINT_COMPILER_COMMAND", 0)) → (ptx_path.has_value()) / (get_env("DG_JIT_DEBUG", 0) or get_env("DG_JIT_PRINT_COMPILER_COMMAND", 0))</code> |
| <a id="decision-88f59653a13a"></a><code>radix_topk</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-d78765bf228f"></a><code>radix_topk_ragged_transform</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-76c5bb990d06"></a><code>routingCustom::getMaxNumExperts</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-b1efdcc377af"></a><code>run</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-55bca493ca42"></a><code>sampling::OnlineSoftmax</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-9f70f85b83c2"></a><code>sampling_from_logits</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-22878b61615c"></a><code>sampling_from_probs</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-6701ab40c95c"></a><code>seq_chunk_cumsum</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-f3b338e26836"></a><code>single_prefill_with_kv_cache</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-ac26295a3381"></a><code>tensor_a.scalar_type</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-3d5378e038f1"></a><code>tensor_b.scalar_type</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-00c1ef09ba74"></a><code>tensorrt_llm::common::getMultiProcessorCount</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-0b430fbb8444"></a><code>tensorrt_llm::common::getSMVersion</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-bd80a5da5cce"></a><code>tensorrt_llm::kernels::launchHelixAllToAll</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-c64c7b15caa5"></a><code>torch::Tensor</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-ccbb9f5f45c0"></a><code>torch::TensorOptions</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-37f48a1f5276"></a><code>tvm::ffi::make_object</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-2a0497cfb485"></a><code>z_tensor.size</code> | <code>(z.has_value()) / (is_varlen) → (z.has_value()) / (is_varlen)</code> <br> <code>(z.has_value()) → (z.has_value())</code> |

固定源码示例。[trtllm_fused_moe_kernel_launcher.cu L774](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/trtllm_fused_moe_kernel_launcher.cu#L774) · [trtllm_fused_moe_kernel_launcher.cu L97](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/trtllm_fused_moe_kernel_launcher.cu#L97)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-da5a41038286"></a><code>cutlass::arch::fence_view_async_tmem_load</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-d6baedd7929e"></a><code>device_runtime-&gt;get_cublaslt_workspace</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-3176276c5586"></a><code>gemmRunner.getWorkspaceSize</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-ea47daa257e0"></a><code>get_tma_aligned_size</code> | <code>(tma_stride_check) → (tma_stride_check)</code> |
| <a id="decision-fb7a9956f965"></a><code>mGemm2.getWorkspaceSizeInBytes</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-4d8f16de174b"></a><code>mPermuteGemm1.getWorkspaceSizeInBytes</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-a243a8bc37e6"></a><code>std::make_shared</code> | <code>(get_env&lt;int&gt;("DG_JIT_USE_NVRTC", 0)) → (get_env&lt;int&gt;("DG_JIT_USE_NVRTC", 0))</code> |
| <a id="decision-dea10c077fb1"></a><code>tensorrt_llm::common::nextWorkspacePtr</code> | <code>i &lt; buffers.size() → i &lt; buffers.size()</code> |
| <a id="decision-9ddf8bbd4422"></a><code>tensorrt_llm::kernels::computeHelixWorkspaceSizePerRank</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-5f13be2a3262"></a><code>tensorrt_llm::kernels::initializeHelixWorkspace</code> | <code>原函数入口 → 原函数入口</code> |

固定源码示例。[compiler.hpp L356](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/csrc/jit/compiler.hpp#L356) · [smxx_cublaslt.hpp L61](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/csrc/jit_kernels/impls/smxx_cublaslt.hpp#L61)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-38f7bf074e3b"></a><code>CustomStride</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-8381b2d6fa01"></a><code>clock64</code> | <code>!DISABLE_SYNC_FOR_PROFILING；(is_first_warp) / (is_last_token) / peer_rank &lt; ep_size → !DISABLE_SYNC_FOR_PROFILING；(is_first_warp) / (is_last_token) / peer_rank &lt; ep_size</code> <br> <code>!DISABLE_SYNC_FOR_PROFILING；(is_first_warp) / peer_rank &lt; ep_size → !DISABLE_SYNC_FOR_PROFILING；(is_first_warp) / peer_rank &lt; ep_size</code> |
| <a id="decision-443d3c129cdc"></a><code>clock64</code> | <code>(sm_idx == 0) / (thread_idx == 0) / (ptx::ld_acq_sys(signal_ptr) != target) / (clock64() - start_clock &gt;= kNumTimeoutCycles) → (sm_idx == 0) / (thread_idx == 0) / (ptx::ld_acq_sys(signal_ptr) != target) / (clock64() - start_clock &gt;= kNumTimeoutCycles)</code> <br> <code>(sm_idx == 0) / (thread_idx == 0) → (sm_idx == 0) / (thread_idx == 0)</code> <br> <code>(thread_idx == 0) / (clock64() - start_clock &gt;= kNumTimeoutCycles) → (thread_idx == 0) / (clock64() - start_clock &gt;= kNumTimeoutCycles)</code> |
| <a id="decision-f3ee7867b404"></a><code>clock64</code> | <code>(thread_idx == 0) → (thread_idx == 0)</code> |
| <a id="decision-20ddd3e89bf4"></a><code>cute::ceil_div</code> | <code>(Is_causal &#124;&#124; Is_local) → (Is_causal &#124;&#124; Is_local)</code> <br> <code>(Is_local) / (n_block &gt;= cute::ceil_div(sink_token_length, kBlockN)) → (Is_local) / (n_block &gt;= cute::ceil_div(sink_token_length, kBlockN))</code> <br> <code>(Split) → (Split)</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-3313e1f9d4b4"></a><code>cutlass::make_cute_packed_stride</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-a5440e7a0d4d"></a><code>mGemm2.isValidConfigIndex</code> | <code>i &lt; mPassingConfigs.size() / (mPermuteGemm1.isValidConfigIndex(config.gemm1Config, topK, hiddenSize, intermediateSize, numLocalExperts, numTokens) &amp;&amp; mGemm2.isValidConfigIndex(config.gemm2Config, topK, hiddenSize, intermediateSize, numLocalExperts, numTokens)) → i &lt; mPassingConfigs.size() / (mPermuteGemm1.isValidConfigIndex(config.gemm1Config, topK, hiddenSize, intermediateSize, numLocalExperts, numTokens) &amp;&amp; mGemm2.isValidConfigIndex(config.gemm2Config, topK, hiddenSize, intermediateSize, numLocalExperts, numTokens))</code> |
| <a id="decision-43c2f1b99a28"></a><code>mPermuteGemm1.isValidConfigIndex</code> | <code>i &lt; mPassingConfigs.size() / (mPermuteGemm1.isValidConfigIndex(config.gemm1Config, topK, hiddenSize, intermediateSize, numLocalExperts, numTokens) &amp;&amp; mGemm2.isValidConfigIndex(config.gemm2Config, topK, hiddenSize, intermediateSize, numLocalExperts, numTokens)) → i &lt; mPassingConfigs.size() / (mPermuteGemm1.isValidConfigIndex(config.gemm1Config, topK, hiddenSize, intermediateSize, numLocalExperts, numTokens) &amp;&amp; mGemm2.isValidConfigIndex(config.gemm2Config, topK, hiddenSize, intermediateSize, numLocalExperts, numTokens))</code> |
| <a id="decision-ce6ba3ec57c5"></a><code>softmax_stats.ndim</code> | <code>i &lt; softmax_stats.ndim() → i &lt; softmax_stats.ndim()</code> <br> <code>原函数入口 → 原函数入口</code> |
| <a id="decision-b723ce5d1f84"></a><code>softmax_stats.size</code> | <code>i &lt; partial_o.ndim() - 2 → i &lt; partial_o.ndim() - 2</code> <br> <code>softmax_stats.size(-1) → 原函数入口</code> |
| <a id="decision-30b66792bcb9"></a><code>strideBatchGemm</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-0cbe847e5f29"></a><code>tensor_a.stride</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-f97ce4fb3a8c"></a><code>tensor_b.stride</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-298c0893a665"></a><code>tensor_d.stride</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-dc7954dbd72c"></a><code>z_tensor.stride</code> | <code>(z.has_value()) → (z.has_value())</code> |

固定源码示例。[sm100_bf16_gemm.hpp L340](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/csrc/jit_kernels/impls/sm100_bf16_gemm.hpp#L340) · [sm100_bf16_gemm.hpp L344](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/csrc/jit_kernels/impls/sm100_bf16_gemm.hpp#L344)

<a id="decide-predicates"></a>

### 通信端点、请求与连接

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-14aa36e4526c"></a><code>!SINGLE_SRC &#124;&#124; UNROLL_SOURCE == 1</code> | <code>nccl::utility::reduceCopyLoopCoreImpl 当 &amp;&amp; NCCL_CHECK_CUDACC &amp;&amp; defined(__CUDACC_EXTENDED_LAMBDA__)</code> |
| <a id="decision-7e813b48d35f"></a><code>!UseMultimem</code> | <code>multimem__funcs.h，NCCL_CHECK_CUDACC &amp;&amp; else of (__CUDA_ARCH__ &lt; 900)</code> |
| <a id="decision-fc036d262790"></a><code>!mUsePerChannelScalingGemm1 &amp;&amp; !mUsePerChannelScalingGemm2</code> | <code>trtllm_fused_moe_runner.cu</code> |
| <a id="decision-c65cc31c79ac"></a><code>"allgather"</code> | <code>plugin.c，(collType)</code> |
| <a id="decision-bb56e573bad2"></a><code>"allreduce"</code> | <code>plugin.c，(collType)</code> |
| <a id="decision-7a6f0416dd92"></a><code>"collnet_chain"</code> | <code>plugin.c，(algorithm)</code> |
| <a id="decision-425e7bdb9067"></a><code>"collnet_direct"</code> | <code>plugin.c，(algorithm)</code> |
| <a id="decision-96cf951d6927"></a><code>"ll"</code> | <code>plugin.c，(protocol)</code> |
| <a id="decision-45e2f18cdf06"></a><code>"ll128"</code> | <code>plugin.c，(protocol)</code> |
| <a id="decision-9a233ed6c856"></a><code>"nvls"</code> | <code>plugin.c，(algorithm)</code> |
| <a id="decision-c5aa33a99a08"></a><code>"nvls_tree"</code> | <code>plugin.c，(algorithm)</code> |
| <a id="decision-4f2083af8fe2"></a><code>"pat"</code> | <code>plugin.c，(algorithm)</code> |
| <a id="decision-c133eb7935cc"></a><code>"reduce"</code> | <code>plugin.c，(collType)</code> |
| <a id="decision-b5bcac742ded"></a><code>"reducescatter"</code> | <code>plugin.c，(collType)</code> |
| <a id="decision-31258fd6f9cc"></a><code>"ring"</code> | <code>plugin.c，(algorithm)</code> |
| <a id="decision-776c5eb92c0c"></a><code>"simple"</code> | <code>plugin.c，(protocol)</code> |
| <a id="decision-4a41cf7474ba"></a><code>"tree"</code> | <code>plugin.c，(algorithm)</code> |
| <a id="decision-261a63cad330"></a><code>"unknown"</code> | <code>plugin.c，(algorithm)</code> <br> <code>plugin.c，(collType)</code> <br> <code>plugin.c，(protocol)</code> |
| <a id="decision-859fd8105c54"></a><code>(int)ncclSymkKernelId_Count &lt; 32</code> | <code>kernelMask_user 当 (got == -1u) / (name == nullptr &#124;&#124; strcmp(name, "^") == 0)</code> |
| <a id="decision-5e90c731de43"></a><code>(n &amp; (n - 1)) == 0</code> | <code>nccl::utility::EltPack&lt;n&gt; reducePack 当 &amp;&amp; NCCL_CHECK_CUDACC</code> |
| <a id="decision-f19f95c5a9eb"></a><code>2*NCCL_MAX_DEV_WORK_P2P_PER_BATCH &lt;= MAXCHANNELS</code> | <code>proxy.h</code> |
| <a id="decision-f48dd8ea841d"></a><code>GROUP_COUNT_PER_BLOCK &lt;= 8</code> | <code>flashinfer::trtllm_alltoall::AllToAllChannelCommunicatorBase</code> |
| <a id="decision-28f9c50995e2"></a><code>MaxDsts &lt;= 1 &#124;&#124; MaxSrcs &lt;= 1</code> | <code>RunWorkColl&lt;ncclFuncReduceScatter,NCCL_ALGO_NVLS,NCCL_PROTO_SIMPLE&gt;::Scatterer::operator</code> |
| <a id="decision-753620ce5c1c"></a><code>MaxDsts&lt;=1 &#124;&#124; MaxSrcs&lt;=1</code> | <code>RunWorkColl&lt;ncclFuncAllGather,NCCL_ALGO_NVLS,NCCL_PROTO_SIMPLE&gt;::Scatterer::operator</code> <br> <code>RunWorkColl&lt;〈x〉,NCCL_ALGO_COLLNET_DIRECT,NCCL_PROTO_SIMPLE&gt;::Scatterer::operator；x 取 ncclFuncAllGather、ncclFuncReduceScatter</code> |
| <a id="decision-3d813598db82"></a><code>SlicePerChunk == 1</code> | <code>RunWorkColl&lt;ncclFuncReduceScatter,NCCL_ALGO_NVLS,NCCL_PROTO_SIMPLE&gt;::Scatterer::operator</code> |
| <a id="decision-e767fa496e15"></a><code>SlicePerChunk==1</code> | <code>RunWorkColl&lt;ncclFuncAllGather,NCCL_ALGO_NVLS,NCCL_PROTO_SIMPLE&gt;::Scatterer::operator</code> <br> <code>RunWorkColl&lt;〈x〉,NCCL_ALGO_COLLNET_DIRECT,NCCL_PROTO_SIMPLE&gt;::Scatterer::operator；x 取 ncclFuncAllGather、ncclFuncReduceScatter</code> |
| <a id="decision-0b5112b9c86e"></a><code>cumulative_local_expert_recv_stats-&gt;is_contiguous(</code> | <code>mega.hpp，(cumulative_local_expert_recv_stats.has_value())</code> |
| <a id="decision-46e4418b6dc6"></a><code>cumulative_local_expert_recv_stats-&gt;scalar_type() == torch::kInt</code> | <code>mega.hpp，(cumulative_local_expert_recv_stats.has_value())</code> |
| <a id="decision-1ba68b4a620c"></a><code>get_major_type_ab(a) == cute::UMMA::Major::K</code> | <code>hyperconnection.hpp，DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-291d7dd71fa5"></a><code>get_major_type_ab(b) == cute::UMMA::Major::K</code> | <code>hyperconnection.hpp，DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-4057f2bf4a31"></a><code>getenv(name)</code> | <code>plugin.c</code> |
| <a id="decision-3fb0efcc8f55"></a><code>m == m_ and m == m__ and n == n_ and k == k_</code> | <code>hyperconnection.hpp，DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE、(num_splits.has_value())</code> |
| <a id="decision-8f2d0d34bc9f"></a><code>n &gt; 0 and k &gt; 0</code> | <code>hyperconnection.hpp，DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-e7af2782a236"></a><code>nccl::utility::always_false&lt;T&gt;::value</code> | <code>〈x〉 当 &amp;&amp; NCCL_CHECK_CUDACC &amp;&amp; else of (defined(__CUDACC_EXTENDED_LAMBDA__))；x 取 ncclLocalCopy、ncclLocalReduceSum、ncclLocalReduceSumCopy、ncclLsaCopy、ncclLsaReduceLsaCopy、ncclLsaReduceMultimemCopy、ncclLsaReduceSum、ncclLsaReduceSumCopy、ncclLsaReduceSumLsaCopy、ncclLsaReduceSumMultimemCopy、ncclMultimemCopy、ncclMultimemReduceSum、ncclMultimemReduceSumCopy、ncclMultimemReduceSumLsaCopy、ncclMultimemReduceSumMultimemCopy</code> |
| <a id="decision-9f35b12bacb1"></a><code>ncclSuccess</code> | <code>plugin.c</code> |
| <a id="decision-c75e7713d558"></a><code>num_splits.value() == num_splits_ and num_splits.value() == num_splits__ and num_splits.value() &gt;= 1</code> | <code>hyperconnection.hpp，DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE、(num_splits.has_value())</code> |
| <a id="decision-e6c2e4907ece"></a><code>pluginConnect_v10(dev, NULL, handle, sendComm, sendDevComm)</code> | <code>plugin.c</code> |
| <a id="decision-ae7001e7fc53"></a><code>pluginConnect_v4(dev, &amp;pluginHandle, sendComm)</code> | <code>plugin.c</code> |
| <a id="decision-4c87e62a2a1d"></a><code>pluginGetProperties_v10(dev, (ncclNetProperties_v10_t*)props)</code> | <code>plugin.c</code> |
| <a id="decision-27e147b0a618"></a><code>pluginIflush(recvComm, 1, &amp;data, &amp;size, &amp;mhandle, request)</code> | <code>plugin.c</code> |
| <a id="decision-b66e98028bee"></a><code>pluginInit(ctx, commId, (ncclNetCommConfig_t*)config, logFunction, profFunction)</code> | <code>plugin.c</code> |
| <a id="decision-5234ef7afb13"></a><code>pluginInit_v10(logFunction, NULL)</code> | <code>plugin.c</code> |
| <a id="decision-96fe637c3c8a"></a><code>pluginIrecv(recvComm, 1, data, sizesOut, tags, mhandles, NULL, request)</code> | <code>plugin.c</code> |
| <a id="decision-c2ac53f8baa5"></a><code>pluginIrecv(recvComm, n, data, sizes, tags, mhandles, NULL, request)</code> | <code>plugin.c</code> |
| <a id="decision-edff0d417cfc"></a><code>pluginIrecv_v8(recvComm, 1, &amp;data, &amp;size, &amp;tag, &amp;mhandle, request)</code> | <code>plugin.c</code> |
| <a id="decision-e32cb66e9956"></a><code>pluginIsend(sendComm, data, (int)size, tag, mhandle, NULL, request)</code> | <code>plugin.c</code> |
| <a id="decision-6fd3bb15a6c3"></a><code>pluginIsend(sendComm, data, size, tag, mhandle, NULL, request)</code> | <code>plugin.c</code> |
| <a id="decision-71dfb90b9c83"></a><code>pluginIsend_v8(sendComm, data, size, 0, mhandle, request)</code> | <code>plugin.c</code> |
| <a id="decision-53edca66af98"></a><code>pluginRegMr(collComm, data, size, type, mhandle)</code> | <code>plugin.c</code> |
| <a id="decision-e15502e06c5b"></a><code>processLocalSendCompletion(comp)</code> | <code>libfabric_rail.cpp，(flags &amp; FI_SEND)</code> |
| <a id="decision-b5e5e8be3d2e"></a><code>processLocalTransferCompletion(comp, "read")</code> | <code>libfabric_rail.cpp，(flags &amp; FI_SEND) / (flags &amp; FI_RECV) / (flags &amp; FI_WRITE) / (flags &amp; FI_READ)</code> |
| <a id="decision-9296144a64f2"></a><code>processLocalTransferCompletion(comp, "write")</code> | <code>libfabric_rail.cpp，(flags &amp; FI_SEND) / (flags &amp; FI_RECV) / (flags &amp; FI_WRITE)</code> |
| <a id="decision-61dc3e9954bc"></a><code>processRecvCompletion(comp)</code> | <code>libfabric_rail.cpp，(flags &amp; FI_SEND) / (flags &amp; FI_RECV)</code> |
| <a id="decision-51d2325ef6d6"></a><code>processRemoteWriteCompletion(comp)</code> | <code>libfabric_rail.cpp，(flags &amp; FI_SEND) / (flags &amp; FI_RECV) / (flags &amp; FI_WRITE) / (flags &amp; FI_READ) / (flags &amp; FI_REMOTE_WRITE &#124;&#124; flags &amp; FI_REMOTE_CQ_DATA)</code> |
| <a id="decision-377ebad583ef"></a><code>resp&#91;0&#93;.has_value(), true</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT</code> <br> <code>obj_plugin.cpp</code> |
| <a id="decision-b3048e6818cd"></a><code>resp&#91;1&#93;.has_value(), true</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT</code> <br> <code>obj_plugin.cpp</code> |
| <a id="decision-95ce32b6308b"></a><code>resp&#91;2&#93;.has_value(), false</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT</code> <br> <code>obj_plugin.cpp</code> |
| <a id="decision-d207f6a7b839"></a><code>sqr_sum.is_contiguous(</code> | <code>hyperconnection.hpp，DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-153a5e7bdf33"></a><code>typedef enum { // Low-Latency (LL) mode NCCL_EP_ALGO_LOW_LATENCY = 0, // High-Throughput (HT) mode NCCL_EP_ALGO_HIGH_THROUGHPUT = 1 } ncclEpAlgorithm_t</code> | <code>nccl_ep.h</code> |
| <a id="decision-03bd7faf8555"></a><code>typedef enum { NCCL_EP_TENSOR_FLAG_NONE = 0, } ncclEpTensorFlags_t</code> | <code>nccl_ep.h</code> |
| <a id="decision-8a4cb96038da"></a><code>typedef enum { NCCL_INIT = 0x1, NCCL_COLL = 0x2, NCCL_P2P = 0x4, NCCL_SHM = 0x8, NCCL_NET = 0x10, NCCL_GRAPH = 0x20, NCCL_TUNING = 0x40, NCCL_ENV = 0x80, NCCL_ALLOC = 0x100, NCCL_CALL = 0x200, NCCL_PROXY = 0x400, NCCL_NVLS = 0x800, NCCL_BOOTSTRAP = 0x1000, NCCL_REG = 0x2000, NCCL_PROFILE = 0x4000, NCCL_RAS = 0x8000, NCCL_ALL = ~0 } ncclDebugLogSubSys</code> | <code>common.h</code> |
| <a id="decision-50fa61d651c6"></a><code>typedef enum { NCCL_LOG_NONE = 0, NCCL_LOG_VERSION = 1, NCCL_LOG_WARN = 2, NCCL_LOG_INFO = 3, NCCL_LOG_ABORT = 4, NCCL_LOG_TRACE = 5 } ncclDebugLogLevel</code> | <code>common.h</code> |
| <a id="decision-fcb852f68b78"></a><code>typedef enum { NCCL_NET_DEVICE_HOST=0, NCCL_NET_DEVICE_UNPACK=1, NCCL_NET_DEVICE_GIN_PROXY=2, NCCL_NET_DEVICE_GIN_GDAKI=3, } ncclNetDeviceType</code> | <code>net_device.h</code> |
| <a id="decision-ce827b4c439e"></a><code>typedef enum { NCCL_PARAM_FLAG_NONE = 0, NCCL_PARAM_FLAG_PUBLISHED = 1ULL &lt;&lt; 0, // public parameters in NCCL doc NCCL_PARAM_FLAG_DEPRECATED = 1ULL &lt;&lt; 1, NCCL_PARAM_FLAG_CACHED = 1ULL &lt;&lt; 2, // value cached, subsequent change has no effect NCCL_PARAM_FLAG_UNUSED = 1ULL &lt;&lt; 3 // parameter has no effect } ncclParamFlag_t</code> | <code>common.h，!defined(PARAM_COMMON_H_INCLUDED)</code> |
| <a id="decision-2abee0f8604b"></a><code>typedef enum { NCCL_PARAM_TYPE_I8 = 1, NCCL_PARAM_TYPE_I16, NCCL_PARAM_TYPE_I32, NCCL_PARAM_TYPE_I64, NCCL_PARAM_TYPE_U8, NCCL_PARAM_TYPE_U16, NCCL_PARAM_TYPE_U32, NCCL_PARAM_TYPE_U64, NCCL_PARAM_TYPE_BOOL, NCCL_PARAM_TYPE_CSTR, NCCL_PARAM_TYPE_RAW } ncclParamTypeId_t</code> | <code>common.h，!defined(PARAM_COMMON_H_INCLUDED)</code> |
| <a id="decision-112bbbc87868"></a><code>typedef enum { NCCL_PROFILER_NET_TYPE_IB = (1U &lt;&lt; NCCL_PROFILER_NET_VER_BITS), NCCL_PROFILER_NET_TYPE_SOCK = (2U &lt;&lt; NCCL_PROFILER_NET_VER_BITS), } ncclProfilerNetType</code> | <code>profiler_net.h</code> |
| <a id="decision-0868127badf4"></a><code>typedef enum { ncclGinProxyOpPut = 1 &lt;&lt; 0, ncclGinProxyOpBaseMask = 1 &lt;&lt; 0, ncclGinProxyOpWithInline = 1 &lt;&lt; 1, ncclGinProxyOpWithCounter = 1 &lt;&lt; 2, ncclGinProxyOpWithSignalInc = 1 &lt;&lt; 3, ncclGinProxyOpWithSignalAdd = 1 &lt;&lt; 4, ncclGinProxyOpVASignal = 1 &lt;&lt; 5, // VA signals do not include put. ncclGinProxyOpGet = 1 &lt;&lt; 6, ncclGinProxyOpFlush = 1 &lt;&lt; 7, } ncclGinProxyOp_t</code> | <code>gin_proxy_device_host_common.h</code> |
| <a id="decision-05164f651d36"></a><code>typedef enum {NCCL_INIT=1, NCCL_COLL=2, NCCL_P2P=4, NCCL_SHM=8, NCCL_NET=16, NCCL_GRAPH=32, NCCL_TUNING=64, NCCL_ENV=128, NCCL_ALLOC=256, NCCL_CALL=512, NCCL_PROXY=1024, NCCL_NVLS=2048, NCCL_BOOTSTRAP=4096, NCCL_REG=8192, NCCL_DESTROY=65536, NCCL_ALL=~0} ncclDebugLogSubSys</code> | <code>common.h</code> |
| <a id="decision-96d58fd90fcd"></a><code>typedef enum {NCCL_LOG_NONE=0, NCCL_LOG_VERSION=1, NCCL_LOG_WARN=2, NCCL_LOG_INFO=3, NCCL_LOG_ABORT=4, NCCL_LOG_TRACE=5} ncclDebugLogLevel</code> | <code>common.h</code> |
| <a id="decision-d4c36362a390"></a><code>typedef struct __attribute__((packed)) { ncclGinProxyQword_t qword&#91;ncclGinProxyGfdQwords&#93;</code> | <code>gin_proxy_device_host_common.h</code> |
| <a id="decision-78b6c705eb94"></a><code>typedef struct ncclEpCombineConfig ncclEpCombineConfig_t</code> | <code>nccl_ep.h</code> |
| <a id="decision-35993f23c12f"></a><code>typedef struct ncclEpCompleteConfig ncclEpCompleteConfig_t</code> | <code>nccl_ep.h</code> |
| <a id="decision-15bb795dc446"></a><code>typedef struct ncclEpGroup* ncclEpGroup_t</code> | <code>nccl_ep.h</code> |
| <a id="decision-259a1ef27684"></a><code>typedef struct ncclEpHandle* ncclEpHandle_t</code> | <code>nccl_ep.h</code> |
| <a id="decision-e6ab184a6fb5"></a><code>typedef struct ncclEpHandleConfig* ncclEpHandleConfig_t</code> | <code>nccl_ep.h</code> |
| <a id="decision-f129e5e728b0"></a><code>typedef struct ncclGin ncclGin_t</code> | <code>gin_host_win_stub.h，else of (defined(__CUDACC__))</code> |
| <a id="decision-a4adab837527"></a><code>typedef struct ncclGinHostPlugin ncclGin_t</code> | <code>gin_host_win_stub.h，defined(__CUDACC__)</code> |
| <a id="decision-92d844c5d9ec"></a><code>typedef struct ncclNDTensor* ncclNDTensor_t</code> | <code>nccl_ep.h</code> |
| <a id="decision-d56abd5301c2"></a><code>typedef struct ncclProfilerApiState { int profilerGroupDepth</code> | <code>profiler.h</code> |
| <a id="decision-4093434dd15f"></a><code>typedef struct { // Plugin-specific TC value int trafficClass</code> | <code>net_v10.h</code> <br> <code>net_v11.h</code> <br> <code>net_v12.h</code> |
| <a id="decision-0a03fc39ca09"></a><code>typedef struct { TuningConfig* configs</code> | <code>plugin.c</code> |
| <a id="decision-61de359d7434"></a><code>typedef struct { ncclFunc_t collType</code> | <code>plugin.c</code> |
| <a id="decision-5b6db26ccc88"></a><code>typedef struct { ncclNetCommAttr_v11_t sendCommAttr</code> | <code>net_v11.h</code> |
| <a id="decision-58b7888c3426"></a><code>typedef struct { ncclNetCommAttr_v12_t sendCommAttr</code> | <code>net_v12.h</code> |
| <a id="decision-e8afc0e280f1"></a><code>typedef struct { ncclNetDeviceType netDeviceType</code> | <code>net_device.h</code> |
| <a id="decision-56f0f328d46e"></a><code>typedef struct { ncclParamTypeId_t typeId</code> | <code>common.h，!defined(PARAM_COMMON_H_INCLUDED)</code> |
| <a id="decision-566077d10ed7"></a><code>typedef unsigned long pid_t</code> | <code>common.h，defined(NCCL_OS_WINDOWS)</code> |
| <a id="decision-9f238474f0a2"></a><code>typedef void (*ncclDebugLogger_t)(ncclDebugLogLevel level, unsigned long flags, const char *file, int line, const char *fmt, ...)</code> | <code>common.h</code> |
| <a id="decision-e3c4c9eed4e1"></a><code>typedef void* ncclGinWindow_t</code> | <code>gin_host_win_stub.h</code> |
| <a id="decision-7483f239b72a"></a><code>using nixlUcxReq = void *</code> | <code>ucx_utils.h</code> |

固定源码示例。[nccl_ep.h L16-L18](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/include/nccl_ep.h#L16-L18) · [nccl_ep.h L170](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/include/nccl_ep.h#L170)

### 元素类型、数值与转换

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-45a40a304e07"></a><code>!IsBlockScaled &#124;&#124; IsBlackwell</code> | <code>moe_gemm_tma_ws_launcher.inl</code> |
| <a id="decision-b72bda9dc159"></a><code>!IsNVFP44Over6Config&lt;NVFP4_4OVER6_CONFIG&gt;::value &#124;&#124; !UE8M0_SF</code> | <code>quantization.cuh，defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-824d06e35dff"></a><code>!IsNVFP44Over6Config&lt;NVFP4_4OVER6_CONFIG&gt;::value &#124;&#124; SF_VEC_SIZE == CVT_FP4_SF_VEC_SIZE</code> | <code>quantization.cuh，defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-98012199badf"></a><code>!IsNVFP44Over6Config&lt;NVFP4_4OVER6_CONFIG&gt;::value &#124;&#124; quantization_type == BlockScaleQuantizationType::FP16_TO_FP4</code> | <code>quantization.cuh，defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-df36c7747153"></a><code>!UseMultimem &#124;&#124; (!std::is_same&lt;PackEltType, int8_t&gt;::value &amp;&amp; !std::is_same&lt;PackEltType, uint8_t&gt;::value)</code> | <code>nccl::utility::LoadImpl::run 当 &amp;&amp; NCCL_CHECK_CUDACC</code> |
| <a id="decision-12a4d51e4bf6"></a><code>!UseMultimem &#124;&#124; std::is_same&lt;RedOp, OpSum&lt;PackEltType&gt;&gt;::value</code> | <code>nccl::utility::LoadImpl::run 当 &amp;&amp; NCCL_CHECK_CUDACC</code> |
| <a id="decision-3728e5752938"></a><code>!args.use_multicast &amp;&amp; !args.use_inter</code> | <code>flashinfer::mixed_comm::allgather_unicast_single</code> <br> <code>flashinfer::mixed_comm::reducescatter_unicast_single</code> |
| <a id="decision-e431c896d387"></a><code>!args.use_multicast &amp;&amp; args.use_inter</code> | <code>flashinfer::mixed_comm::allgather_unicast_multi</code> <br> <code>flashinfer::mixed_comm::reducescatter_unicast_multi</code> |
| <a id="decision-940b36ae80a3"></a><code>!cutlass::platform::is_same&lt;ActivationType, __nv_fp8_e4m3&gt;::value &#124;&#124; cutlass::platform::is_same&lt;ScaleZeroType, half&gt;::value</code> | <code>fpA_intB_gemm_template.h，(sm_ &gt;= 75 &amp;&amp; sm_ &lt; 80) / ((sm_ &gt;= 80 &amp;&amp; sm_ &lt; 89) &#124;&#124; sm_ &gt;= 100) / (sm_ == 89) / (sm_ == 90)</code> |
| <a id="decision-17b5b6886ff6"></a><code>!isBlockScaleOut &#124;&#124; (Ktraits::COLS % mxfp8_block_size == 0)</code> | <code>ln_fwd_kernel 当 row &lt; params.rows / it &lt; LDGS / (isBlockScaleOut)</code> |
| <a id="decision-3ecc6a0b5c6b"></a><code>!is_fp4_type_v&lt;DTypeKV&gt;</code> | <code>vosplit_compute_pv</code> |
| <a id="decision-2bf1f304b17b"></a><code>!is_nvfp4 &amp;&amp; !is_mxfp8</code> | <code>cutlass_fused_moe_kernels.cuh，permuted_row &lt; num_valid_tokens / (is_nvfp4 &#124;&#124; is_mxfp8) / (PRE_QUANT_AWQ)</code> |
| <a id="decision-e2732037f29f"></a><code>!state_scale.has_value()</code> | <code>checkpointing_ssu.cu，(is_quantized_state)</code> |
| <a id="decision-ecc13d6d1975"></a><code>!std::is_same&lt;DTypeQKAccum, __half&gt;::value</code> | <code>KernelTraits 当 &amp;&amp; else of (defined(FP16_QK_REDUCTION_SUPPORTED))</code> <br> <code>logits_transform 当 &amp;&amp; else of (defined(FP16_QK_REDUCTION_SUPPORTED)) ∧ mma_q &lt; KTraits::NUM_MMA_Q / mma_kv &lt; KTraits::NUM_MMA_KV / reg_id &lt; 8</code> |
| <a id="decision-495f018e8461"></a><code>!std::is_same_v&lt;InputActivationsType, ExpandedActivationsType&gt;</code> | <code>cutlass_fused_moe_kernels.cuh，permuted_row &lt; num_valid_tokens / (is_nvfp4 &#124;&#124; is_mxfp8) / (PRE_QUANT_AWQ)</code> |
| <a id="decision-97c61c0993ae"></a><code>!std::is_same_v&lt;T, float&gt;</code> | <code>flashinfer::trtllm_allreduce_fusion::allreduce_sum 当 (Fp32Acc)</code> |
| <a id="decision-b0279e807b61"></a><code>!std::is_same_v&lt;T_in, T_out&gt;</code> | <code>flashinfer::mixed_comm::convert_dtype</code> |
| <a id="decision-6a7f71fb84aa"></a><code>"broadcast"</code> | <code>plugin.c，(collType)</code> |
| <a id="decision-577cc7d59811"></a><code>"not implemented."</code> | <code>quantization_utils.cuh</code> |
| <a id="decision-af533815af5f"></a><code>#define KU_CHECK_DTYPE(tensor, target_dtype) TORCH_CHECK(ku::_check_optional_tensor(tensor, &#91;&#93;(const at::Tensor&amp; t) { return t.dtype() == (target_dtype); }), #tensor " must have dtype " #target_dtype)</code> | <code>torch_tensors.h</code> |
| <a id="decision-dab1e3b2ab8c"></a><code>(kscale.dtype().itemsize() == 4 &#124;&#124; kscale.dtype().itemsize() == 1)</code> | <code>entry.cc</code> |
| <a id="decision-d4a7edd84e5f"></a><code>(n &amp; (n - 1)) == 0</code> | <code>nccl::utility::EltPack&lt;n&gt; castPack 当 &amp;&amp; NCCL_CHECK_CUDACC</code> <br> <code>nccl::utility::EltPack&lt;uint8_t,n&gt; reducePack 当 &amp;&amp; NCCL_CHECK_CUDACC</code> |
| <a id="decision-66f3e0ba4ca3"></a><code>(pass == 0) ? quantize_e4m3_byte(x) : quantize_e4m3_residual_byte(x)</code> | <code>scale_mma.cuh，(SF == ScaleFormat::ARBITRARY_FP32)</code> |
| <a id="decision-315654d08e8d"></a><code>(quant_type == 0 &#124;&#124; quant_type == 1)</code> | <code>entry.cc</code> |
| <a id="decision-3dd52e7b3112"></a><code>*reinterpret_cast&lt;ptr_t*&gt;(&amp;mapped_ptr)</code> | <code>sym_buffer.cuh，defined(__CUDA_ARCH__) or defined(__CLION_IDE__)</code> |
| <a id="decision-72eaf0d487e8"></a><code>0 &lt;= actTypeInt &amp;&amp; actTypeInt &lt; static_cast&lt;int64_t&gt;(ActivationType::InvalidType)</code> | <code>trtllm_fused_moe_runner.cu</code> |
| <a id="decision-c2a2fcd95171"></a><code>0x7F</code> | <code>scale_mma.cuh，(KV::SCALE_FORMAT == ScaleFormat::ARBITRARY_FP32)</code> |
| <a id="decision-3f195347f73c"></a><code>::hpc::sampler::rng::kPerLaunchOffsetIncrement &gt;= static_cast&lt;uint64_t&gt;(kMaxItersPerBlock * kItemsPerThread)</code> | <code>fused_sampler_temperature.cu</code> |
| <a id="decision-847426ba608c"></a><code>A.dim() == 2</code> | <code>nvfp4_scaled_mm_kernels.cu</code> |
| <a id="decision-91ba1dc4d9f6"></a><code>A_sf.dim() == 2</code> | <code>nvfp4_scaled_mm_kernels.cu</code> |
| <a id="decision-f2306272fdc7"></a><code>B.dim() == 2</code> | <code>nvfp4_scaled_mm_kernels.cu</code> |
| <a id="decision-10c477def039"></a><code>B.dtype() == input_dtype</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu</code> |
| <a id="decision-9b2fdacbeb14"></a><code>B_sf.dim() == 2</code> | <code>nvfp4_scaled_mm_kernels.cu</code> |
| <a id="decision-7078962262bb"></a><code>BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NONE &#124;&#124; !PRE_QUANT_AWQ</code> | <code>cutlass_fused_moe_kernels.cuh</code> |
| <a id="decision-7a9bc9f3d3a4"></a><code>C.dtype() == input_dtype</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu</code> |
| <a id="decision-d358d39fddfe"></a><code>CVT_FP4_NUM_THREADS_PER_SF == 1 &#124;&#124; CVT_FP4_NUM_THREADS_PER_SF == 2</code> | <code>flashinfer::〈x〉::utils::* cvt_quant_to_fp4_get_sf_out_offset 当 defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)；x 取 trtllm_allreduce_fusion、trtllm_moe_allreduce_fusion</code> <br> <code>tensorrt_llm::kernels::* cvt_quant_to_fp4_get_sf_out_offset 当 defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-8f74130443ad"></a><code>CVT_NUM_THREADS_PER_SF == 1 &#124;&#124; CVT_NUM_THREADS_PER_SF == 2 &#124;&#124; CVT_NUM_THREADS_PER_SF == 4</code> | <code>flashinfer::fused_layernorm::* cvt_quant_get_sf_out_offset 当 &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> <br> <code>tensorrt_llm::kernels::* cvt_quant_get_sf_out_offset 当 defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-a707ccd0a337"></a><code>D.dtype() == weight_dtype</code> | <code>selective_state_update.cu</code> |
| <a id="decision-5611baf5430b"></a><code>D.value().dtype() == dt_bias.value().dtype()</code> | <code>checkpointing_ssu.cu，(D.has_value() &amp;&amp; dt_bias.has_value())</code> |
| <a id="decision-f100ccfc5e7a"></a><code>ELTS_PER_THREAD == 8 &amp;&amp; (std::is_same_v&lt;T, half&gt; &#124;&#124; std::is_same_v&lt;T, __nv_bfloat16&gt;)</code> | <code>flashinfer::trtllm_mnnvl_allreduce::quant::quant_nvfp4 当 CUDA_VERSION &gt;= 12080</code> |
| <a id="decision-da417ec8d665"></a><code>ELTS_PER_THREAD == 8 &#124;&#124; ELTS_PER_THREAD == 4</code> | <code>flashinfer::trtllm_mnnvl_allreduce::quant::quant_fp8</code> |
| <a id="decision-37f944e6ca18"></a><code>Fp8WeightQuad{quantize_weight_e4m3_for_pass&lt;SF&gt;(h0_e0, pass), quantize_weight_e4m3_for_pass&lt;SF&gt;(h0_e1, pass), quantize_weight_e4m3_for_pass&lt;SF&gt;(h1_e0, pass), quantize_weight_e4m3_for_pass&lt;SF&gt;(h1_e1, pass)}</code> | <code>scale_mma.cuh</code> |
| <a id="decision-f04cbcfecdb6"></a><code>GetQuantType&lt;Pattern&gt; == QuantType::kNone</code> | <code>flashinfer::trtllm_allreduce_fusion::FusedOp::operator 当 (GetQuantType&lt;Pattern&gt; == QuantType::kFP8) / (GetQuantType&lt;Pattern&gt; == QuantType::kPerTokenGroupFP8Packed)</code> |
| <a id="decision-b8c263acd907"></a><code>N % 2 == 0</code> | <code>utils.cuh，(std::is_same_v&lt;T, float&gt; &amp;&amp; std::is_same_v&lt;U, __nv_bfloat16&gt;) / (std::is_same_v&lt;T, float&gt; &amp;&amp; std::is_same_v&lt;U, __half2&gt;) / (std::is_same_v&lt;T, __nv_bfloat16&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, __nv_bfloat162&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, __half2&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, float&gt; &amp;&amp; std::is_same_v&lt;U, __nv_fp8x4_e4m3&gt;) / (std::is_same_v&lt;T, __nv_fp8x4_e4m3&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, __nv_fp8_e4m3&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, __nv_bfloat162&gt; &amp;&amp; std::is_same_v&lt;U, __nv_fp8x4_e4m3&gt;) / (std::is_same_v&lt;T, float&gt; &amp;&amp; std::is_same_v&lt;U, __nv_bfloat162&gt;)</code> |
| <a id="decision-3e4c9ace6b19"></a><code>NUM_THREADS_PER_SF == 2</code> | <code>flashinfer::fused_layernorm::FP4Converter&lt; TIn, UE8M0_SF, std::enable_if_t&lt;std::is_same_v&lt;half&gt; &#124;&#124; std::is_same_v&lt;__nv_bfloat16&gt;&gt;&gt;::post_process 当 &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ &gt;= 1000</code> |
| <a id="decision-e97f49315a22"></a><code>NUM_THREADS_PER_SF == 4</code> | <code>flashinfer::fused_layernorm::FP8Converter&lt; TIn, std::enable_if_t&lt;std::is_same_v&lt;half&gt; &#124;&#124; std::is_same_v&lt;__nv_bfloat16&gt;&gt;&gt;::post_process 当 &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-4ef0e1807bde"></a><code>QType == QuantType::kNone &#124;&#124; RMSNormFusion</code> | <code>flashinfer::trtllm_mnnvl_allreduce::oneshotAllreduceFusionKernel</code> |
| <a id="decision-eb61bd2a0a03"></a><code>SF_VEC_SIZE == 16</code> | <code>quantization.cuh，defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-8176463e7bbc"></a><code>VEC_SIZE % 2 == 0</code> | <code>flashinfer::vec2_dtype_t get_vec2_element</code> |
| <a id="decision-c5bce9deedc1"></a><code>WarpAcc::rows * InstAcc::rows * 8 &lt;= ThrdRegRowMax::size * warp_size</code> | <code>rescaleAcc 当 !(IS_MLA)</code> |
| <a id="decision-621992787d1b"></a><code>\ cutlass::platform::is_same&lt;EpilogueTag, \ tensorrt_llm::cutlass_extensions::EpilogueOpDefault&gt;::value, \ "TMA Warp Specialized Grouped GEMM specialisation doesn't support fused activation"</code> | <code>moe_gemm_tma_ws_launcher.inl</code> |
| <a id="decision-48999b8de43d"></a><code>__bfloat162float(x)</code> | <code>dtype_traits.cuh</code> |
| <a id="decision-283a1a2081e3"></a><code>__float2bfloat16_rn(x)</code> | <code>dtype_traits.cuh</code> |
| <a id="decision-0c2dcf4ffc6a"></a><code>__float2half_rn(x)</code> | <code>dtype_traits.cuh</code> |
| <a id="decision-845f11b3b8ac"></a><code>__half2float(x)</code> | <code>dtype_traits.cuh</code> |
| <a id="decision-38d19440cf55"></a><code>__hmax(a, b)</code> | <code>dtype_traits.cuh</code> |
| <a id="decision-0e4ac5b0165d"></a><code>a.scalar_type() == torch::kBFloat16</code> | <code>hyperconnection.hpp，DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-27be1d9a972a"></a><code>a_dtype == torch::kBFloat16 and b_dtype == torch::kBFloat16</code> | <code>config.hpp，(get_mma_kind() == MmaKind::BF16)</code> |
| <a id="decision-af3d00bdba81"></a><code>a_dtype == torch::kFloat8_e4m3fn or a_dtype == kPackedFP4</code> | <code>config.hpp，(get_mma_kind() == MmaKind::BF16)</code> |
| <a id="decision-6a9b94c19e7c"></a><code>ab.scalar_type() == kPackedFP4 and arch_major == 10</code> | <code>layout.hpp，(ab.scalar_type() != torch::kFloat8_e4m3fn)</code> |
| <a id="decision-4346acc7cfe8"></a><code>absl::SimpleAtoi(it-&gt;second, &amp;result) ? result : default_value</code> | <code>ucx_utils.h，(std::is_same_v&lt;T, int&gt;)</code> |
| <a id="decision-f102509fb4c7"></a><code>act_and_mul_scale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-adcd930f7449"></a><code>alibi_slopes.dtype() == torch::kFloat32</code> | <code>flash_api.cpp，else of (defined(FLASHATTENTION_DISABLE_ALIBI))、(alibi_slopes_.has_value())</code> |
| <a id="decision-7682ed9ac442"></a><code>args.use_multicast &amp;&amp; !args.use_inter</code> | <code>flashinfer::mixed_comm::allgather_multicast_single</code> <br> <code>flashinfer::mixed_comm::reducescatter_multicast_single</code> |
| <a id="decision-8fba28ba131e"></a><code>args.use_multicast &amp;&amp; args.use_inter</code> | <code>flashinfer::mixed_comm::allgather_multicast_multi</code> <br> <code>flashinfer::mixed_comm::reducescatter_multicast_multi</code> |
| <a id="decision-74074a2e5d3f"></a><code>b.scalar_type() == torch::kFloat</code> | <code>hyperconnection.hpp，DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-e936865495f0"></a><code>b_dtype == torch::kFloat8_e4m3fn or b_dtype == kPackedFP4</code> | <code>config.hpp，(get_mma_kind() == MmaKind::BF16)</code> |
| <a id="decision-3fe1654b4c09"></a><code>beta.dtype() == wtype</code> | <code>ln_api.cpp，(beta_.has_value())</code> |
| <a id="decision-9ab1876509cd"></a><code>beta0.dtype() == wtype</code> | <code>ln_api.cpp，(beta0_.has_value())</code> |
| <a id="decision-0840be047145"></a><code>beta1.dtype() == wtype</code> | <code>ln_api.cpp，(beta1_.has_value())</code> |
| <a id="decision-a6eb1dba7d91"></a><code>bias.dtype() == input.dtype(</code> | <code>fused_dense.cpp，(bias_.has_value())</code> |
| <a id="decision-53f5dff85477"></a><code>bias_type == torch::kFloat32 &#124;&#124; bias_type == Q.scalar_type()</code> | <code>launch_templates.cuh，(has_attn_bias)</code> |
| <a id="decision-df91e7cecaff"></a><code>block_ids.scalar_type() == torch::kInt32</code> | <code>entry.cc</code> |
| <a id="decision-bb74353d11e4"></a><code>block_logits.dtype() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-dc38f6636423"></a><code>block_mask_tensor.scalar_type() == torch::kUInt8</code> | <code>entry.cc，(has_block_mask)</code> |
| <a id="decision-7ca8d62d5b52"></a><code>block_size_y == 1</code> | <code>flashinfer::mixed_comm::〈x〉；x 取 allgather_unicast_multi、allgather_unicast_single、allreduce_opt_bytes1_unicast_multi、allreduce_opt_bytes1_unicast_single、allreduce_opt_bytes2_unicast、fused_allreduce_allgather_opt_bytes1_unicast_single、fused_reducescatter_allreduce_opt_bytes1_unicast_single、reducescatter_unicast_multi、reducescatter_unicast_single</code> |
| <a id="decision-7155c0f3cd1f"></a><code>block_table.dtype() == torch::kInt32</code> | <code>dense_decode.h</code> <br> <code>flash_api.cpp，(paged_KV)</code> |
| <a id="decision-e2751e6f4046"></a><code>buffer_flags.scalar_type() == torch::kUInt32 &#124;&#124; buffer_flags.scalar_type() == torch::kInt32</code> | <code>entry.cc</code> |
| <a id="decision-1203b2c87999"></a><code>cache_batch_idx.scalar_type() == torch::kInt32</code> | <code>flash_api.cpp，(cache_batch_idx_.has_value())</code> |
| <a id="decision-e9af8e5705dd"></a><code>cache_buf_idx.dtype().code == kDLInt &amp;&amp; cache_buf_idx.dtype().bits == 32</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-0e86fe640055"></a><code>cd_dtype == torch::kBFloat16 or cd_dtype == torch::kFloat</code> | <code>config.hpp</code> |
| <a id="decision-fca31444a127"></a><code>colscale.dtype() == wtype</code> | <code>ln_api.cpp，(colscale_.has_value())</code> |
| <a id="decision-815d4d7b41de"></a><code>colscale.is_contiguous(</code> | <code>ln_api.cpp，(colscale_.has_value())</code> |
| <a id="decision-f84988cdafb4"></a><code>colscale.is_cuda(</code> | <code>ln_api.cpp，(colscale_.has_value())</code> |
| <a id="decision-6ba9a791efb2"></a><code>colscale.sizes() == c10::IntArrayRef{cols}</code> | <code>ln_api.cpp，(colscale_.has_value())</code> |
| <a id="decision-7de0bb96a97b"></a><code>configIndex &gt;= 0 &amp;&amp; configIndex &lt; static_cast&lt;int64_t&gt;(mPassingConfigs.size())</code> | <code>trtllm_fused_moe_runner.cu</code> |
| <a id="decision-d804bad1858d"></a><code>constexpr int num_elements = (Dims * ...)</code> | <code>utils.cuh</code> |
| <a id="decision-9b9bc2d59e9f"></a><code>cs.dtype().code == kDLInt &amp;&amp; cs.dtype().bits == 32</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-08872e31bc7b"></a><code>cu_seqlens_k.dtype() == torch::kInt32</code> | <code>flash_api.cpp</code> <br> <code>flash_api.cpp，(is_varlen_k)</code> |
| <a id="decision-1e0ef5bf7991"></a><code>cu_seqlens_k_new.dtype() == torch::kInt32</code> | <code>flash_api.cpp，(k_new_.has_value()) / (is_varlen_k_new)</code> |
| <a id="decision-efa0a7aaac49"></a><code>cu_seqlens_q.dtype() == torch::kInt32</code> | <code>flash_api.cpp</code> <br> <code>flash_api.cpp，(is_varlen_q)</code> |
| <a id="decision-b432b257202e"></a><code>cutlass::platform::is_same&lt;T, SafeBF16&gt;::value &#124;&#124; \ cutlass::platform::is_same&lt;T, half&gt;::value &#124;&#124; \ cutlass::platform::is_same&lt;T, float&gt;::value &#124;&#124; IsFP8 &#124;&#124; IsFP4, \ "Specialized for bfloat16, half, float, fp8, fp4"</code> | <code>moe_gemm_tma_ws_launcher.inl</code> |
| <a id="decision-a2e846d77e4a"></a><code>cutlass::platform::is_same&lt;T, WeightType&gt;::value &#124;&#124; IsWFP4AFP8, \ "TMA warp specialized MOE implementation does not support mixed input types"</code> | <code>moe_gemm_tma_ws_launcher.inl</code> |
| <a id="decision-9f1d68df50f7"></a><code>d.scalar_type() == torch::kFloat</code> | <code>hyperconnection.hpp，DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-94197cf6e5a2"></a><code>d_split == 1</code> | <code>checkpointing_ssu.cu，(is_quantized_state)</code> |
| <a id="decision-30b2c23ca206"></a><code>data_buffer_ptrs.scalar_type() == torch::kInt64</code> | <code>entry.cc</code> |
| <a id="decision-2f376d258b31"></a><code>detail::uint_as_float(bits)</code> | <code>scale_convert.cuh</code> |
| <a id="decision-a44361c736a5"></a><code>dk.dtype() == q_dtype</code> | <code>flash_api.cpp，(dk_.has_value())</code> |
| <a id="decision-1da636c0e72f"></a><code>dk.dtype() == q_type</code> | <code>flash_api.cpp，(dk_.has_value())</code> |
| <a id="decision-3214b583363e"></a><code>dmask.dtype() == mtype</code> | <code>ln_api.cpp，(dmask_.has_value())</code> |
| <a id="decision-d977d9cec5e8"></a><code>dmask0.dtype() == mtype</code> | <code>ln_api.cpp，(dmask0_.has_value())</code> |
| <a id="decision-200866e0ea10"></a><code>dmask1.dtype() == mtype</code> | <code>ln_api.cpp，(dmask0_.has_value()) / (has_x1)</code> |
| <a id="decision-5a5a391a44db"></a><code>dout.dtype() == q_dtype</code> | <code>flash_api.cpp</code> |
| <a id="decision-8b8479da53a1"></a><code>dout.dtype() == q_type</code> | <code>flash_api.cpp</code> |
| <a id="decision-272a7599b811"></a><code>down_scale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-27ceb4e6d85b"></a><code>down_scale.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-af86f83c134d"></a><code>down_weight_scale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-7e1c74db75c2"></a><code>down_weight_scale.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-ff459931463e"></a><code>down_weight_scale.size(1) == down_weight.size(1) / 128</code> | <code>entry.cc</code> |
| <a id="decision-da411be6dbf8"></a><code>down_weight_scale.size(2) == (down_weight.size(2) / 128 + 3) / 4 * 4</code> | <code>entry.cc</code> |
| <a id="decision-49ca53d951e5"></a><code>dq.dtype() == q_dtype</code> | <code>flash_api.cpp，(dq_.has_value())</code> |
| <a id="decision-713ab3739b63"></a><code>dq.dtype() == q_type</code> | <code>flash_api.cpp，(dq_.has_value())</code> |
| <a id="decision-89796662c26e"></a><code>draft_token_ids-&gt;scalar_type() == torch::kInt64</code> | <code>entry.cc，(draft_token_ids.has_value())</code> |
| <a id="decision-a6e8aeaf0a57"></a><code>dt_bias.value().dtype() == weight_dtype</code> | <code>selective_state_update.cu，(dt_bias.has_value())</code> |
| <a id="decision-e7c45ad734e1"></a><code>dv.dtype() == q_dtype</code> | <code>flash_api.cpp，(dv_.has_value())</code> |
| <a id="decision-6fdde937790e"></a><code>dv.dtype() == q_type</code> | <code>flash_api.cpp，(dv_.has_value())</code> |
| <a id="decision-abe7751569e6"></a><code>dx.dtype() == rtype</code> | <code>ln_api.cpp，(dx_.has_value())</code> |
| <a id="decision-051ca2c9f3c6"></a><code>dz.dtype() == otype</code> | <code>ln_api.cpp</code> |
| <a id="decision-5e018c00ca98"></a><code>dz0.dtype() == otype</code> | <code>ln_api.cpp</code> |
| <a id="decision-515d4a6bb651"></a><code>dz1.dtype() == otype</code> | <code>ln_api.cpp，(dz1_.has_value())</code> |
| <a id="decision-b63762e177a7"></a><code>elems_per_thd % 2 == 0</code> | <code>flashinfer::mixed_comm::convert_dtype</code> |
| <a id="decision-2d3858ed56c7"></a><code>elems_per_vec == 8</code> | <code>tensorrt_llm::kernels::moe_alltoall::vectorized_combine_impl 当 offset &lt; size_per_token / (QuantMode == MoeA2ACombineQuantMode::NONE) / (QuantMode == MoeA2ACombineQuantMode::MXFP8)</code> |
| <a id="decision-3563f2264a60"></a><code>elems_per_vec == 8 &#124;&#124; elems_per_vec == 16</code> | <code>tensorrt_llm::kernels::moe_alltoall::vectorized_combine_impl 当 offset &lt; size_per_token / (QuantMode == MoeA2ACombineQuantMode::NONE) / (QuantMode == MoeA2ACombineQuantMode::MXFP8) / (QuantMode == MoeA2ACombineQuantMode::NVFP4 &#124;&#124; QuantMode == MoeA2ACombineQuantMode::MXFP4)</code> |
| <a id="decision-7c17751b0852"></a><code>extra_kv-&gt;dtype() == torch::kFloat8_e4m3fn &#124;&#124; extra_kv-&gt;dtype() == torch::kInt8 &#124;&#124; extra_kv-&gt;dtype() == torch::kUInt8</code> | <code>sparse_decode.h，(extra_kv.has_value())</code> |
| <a id="decision-c749a5e81b43"></a><code>false</code> | <code>dense_decode.h，(q_dtype == torch::kBFloat16) / (q_dtype == torch::kHalf)</code> <br> <code>entry.cc，(topk.has_value()) / (topk-&gt;scalar_type() == torch::kInt32) / (topk-&gt;scalar_type() == torch::kInt64)</code> <br> <code>ln_api.cpp，( dtype == torch::kFloat16 ) / ( dtype == torch::kBFloat16 ) / ( dtype == torch::kFloat32 )</code> |
| <a id="decision-fa4944135fdb"></a><code>false</code> | <code>trtllm_fused_moe_runner.cu，(routingMethodType == RoutingMethodType::DeepSeekV3 &amp;&amp; nGroup &lt;= 1) / (routingMethodType == RoutingMethodType::MiniMax2) / (routingMethodType == RoutingMethodType::DeepSeekV3) / (routingMethodType == RoutingMethodType::Llama4) / (routingMethodType == RoutingMethodType::Default &#124;&#124; routingMethodType == RoutingMethodType::Renormalize &#124;&#124; routingMethodType == RoutingMethodType::RenormalizeNaive &#124;&#124; routingMethodType == RoutingMethodType::TopK &#124;&#124; routingMethodType == RoutingMethodType::SigmoidRenorm &#124;&#124; routingMethodType == RoutingMethodType::Sigmoid )</code> |
| <a id="decision-aeed4b2c9f8e"></a><code>gamma1.dtype() == wtype</code> | <code>ln_api.cpp，(dz1_.has_value())</code> <br> <code>ln_api.cpp，(gamma1_.has_value())</code> |
| <a id="decision-95d18a3776b6"></a><code>gate_up_scale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-b62d4f24b33b"></a><code>gate_up_scale.dtype() == torch::kFloat32 &amp;&amp; down_scale.dtype() == torch::kFloat32 &amp;&amp; act_and_mul_scale.dtype() == torch::kFloat32 &amp;&amp; topk_scale.dtype() == torch::kFloat32</code> | <code>entry.cc</code> |
| <a id="decision-9651da8edfc8"></a><code>gate_up_scale.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-88838a265b30"></a><code>gate_up_weight_scale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-f8690827aa6a"></a><code>gate_up_weight_scale.dtype() == torch::kFloat32 &amp;&amp; down_weight_scale.dtype() == torch::kFloat32 &amp;&amp; topk_scale.dtype() == torch::kFloat32</code> | <code>entry.cc</code> |
| <a id="decision-9f23d8a4d0ef"></a><code>gate_up_weight_scale.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-afab8041f15c"></a><code>gate_up_weight_scale.size(1) == gate_up_weight.size(1) / 128</code> | <code>entry.cc</code> |
| <a id="decision-6bc8ea457d7d"></a><code>gate_up_weight_scale.size(2) == (gate_up_weight.size(2) / 128 + 3) / 4 * 4</code> | <code>entry.cc</code> |
| <a id="decision-6f5992b483e5"></a><code>getBoolEnv("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH") &#124;&#124; getBoolEnv("TRTLLM_DISABLE_FP4_QUANT_FAST_MATH")</code> | <code>envUtils.cpp</code> |
| <a id="decision-cda0bb4ccbb3"></a><code>gumbel_noise-&gt;scalar_type() == torch::kFloat32</code> | <code>entry.cc，(gumbel_noise.has_value())</code> |
| <a id="decision-911d027f7b97"></a><code>in_residual.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-29138079991f"></a><code>input.dtype() == d_output.dtype(</code> | <code>fused_dense.cpp</code> |
| <a id="decision-6bdaafc0b4c3"></a><code>input.dtype() == torch::kFloat16 &#124;&#124; input.dtype() == torch::kBFloat16</code> | <code>fused_dense.cpp</code> |
| <a id="decision-670d0babb73d"></a><code>input.dtype() == weight.dtype(</code> | <code>fused_dense.cpp</code> |
| <a id="decision-6208c171c0d0"></a><code>input.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-2461d9e57b06"></a><code>input.scalar_type() == torch::kBFloat16 &amp;&amp; weight.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-e98026fc1305"></a><code>input.scalar_type() == torch::kFloat32 &#124;&#124; input.scalar_type() == torch::kFloat16 &#124;&#124; input.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-aba050235d01"></a><code>input_x.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-75f7bbebc5e9"></a><code>intermediate_states_buffer.value().dtype() == state_dtype</code> | <code>selective_state_update.cu，(intermediate_states_buffer.has_value())</code> |
| <a id="decision-2feffd1c7ab1"></a><code>is_gelu ? (pre_act.dtype() == weight.dtype()) : (pre_act.dtype() == torch::kUInt8</code> | <code>fused_dense.cpp</code> |
| <a id="decision-96edc68350b6"></a><code>is_opt_bytes1_mode(mode) &amp;&amp; !args.use_multicast &amp;&amp; !args.use_inter</code> | <code>flashinfer::mixed_comm::allreduce_opt_bytes1_unicast_single</code> <br> <code>flashinfer::mixed_comm::fused_allreduce_allgather_opt_bytes1_unicast_single</code> <br> <code>flashinfer::mixed_comm::fused_reducescatter_allreduce_opt_bytes1_unicast_single</code> |
| <a id="decision-c2ae84dfe2e8"></a><code>is_opt_bytes1_mode(mode) &amp;&amp; !args.use_multicast &amp;&amp; args.use_inter</code> | <code>flashinfer::mixed_comm::allreduce_opt_bytes1_unicast_multi</code> |
| <a id="decision-75137e44788e"></a><code>is_opt_bytes1_mode(mode) &amp;&amp; args.use_multicast &amp;&amp; !args.use_inter</code> | <code>flashinfer::mixed_comm::allreduce_opt_bytes1_multicast_single</code> <br> <code>flashinfer::mixed_comm::fused_allreduce_allgather_opt_bytes1_multicast_single</code> <br> <code>flashinfer::mixed_comm::fused_reducescatter_allreduce_opt_bytes1_multicast_single</code> |
| <a id="decision-128fc6f0143a"></a><code>is_opt_bytes1_mode(mode) &amp;&amp; args.use_multicast &amp;&amp; args.use_inter</code> | <code>flashinfer::mixed_comm::allreduce_opt_bytes1_multicast_multi</code> |
| <a id="decision-4058852b0b35"></a><code>is_opt_bytes2_mode(mode) &amp;&amp; !args.use_multicast &amp;&amp; args.use_inter</code> | <code>flashinfer::mixed_comm::allreduce_opt_bytes2_unicast</code> |
| <a id="decision-0e2278a86d72"></a><code>is_opt_bytes2_mode(mode) &amp;&amp; args.use_multicast &amp;&amp; args.use_inter</code> | <code>flashinfer::mixed_comm::allreduce_opt_bytes2_multicast</code> |
| <a id="decision-1b3f1975fbd7"></a><code>iscales.size(0) == batch</code> | <code>selective_state_update.cu，(intermediate_state_scales.has_value())</code> |
| <a id="decision-72f23bfb1a81"></a><code>iscales.size(1) == cache_steps</code> | <code>selective_state_update.cu，(intermediate_state_scales.has_value())</code> |
| <a id="decision-476b40b1219b"></a><code>iscales.size(2) == nheads</code> | <code>selective_state_update.cu，(intermediate_state_scales.has_value())</code> |
| <a id="decision-3309c2d3c5a6"></a><code>iscales.size(3) == dim</code> | <code>selective_state_update.cu，(intermediate_state_scales.has_value())</code> |
| <a id="decision-679a30645641"></a><code>k.dtype() == q_dtype</code> | <code>flash_api.cpp</code> <br> <code>flash_api.cpp，(k_.has_value())</code> |
| <a id="decision-81f18803ed23"></a><code>k.dtype() == q_type</code> | <code>flash_api.cpp</code> |
| <a id="decision-a7a93aa8a3a5"></a><code>kBlockSize % kRowsPerScaleChunk == 0</code> | <code>stem_kernels.cuh</code> |
| <a id="decision-4c6a7afbe9fd"></a><code>kMmaAccFloat32PV == 0 &#124;&#124; kMmaAccFloat32PV == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-f178f7266194"></a><code>kMmaAccFloat32QK == 0 &#124;&#124; kMmaAccFloat32QK == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-87b3d16534b3"></a><code>kOStorageAccFloat32 == 0 &#124;&#124; kOStorageAccFloat32 == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-a5e60040cdb6"></a><code>k_new.dtype() == q_type</code> | <code>flash_api.cpp，(k_new_.has_value())</code> |
| <a id="decision-afada12c6bec"></a><code>k_norm_weight_opt.value().scalar_type() == torch::kFloat</code> | <code>entry.cc，(k_norm_weight_opt.has_value())</code> |
| <a id="decision-03859d9c9201"></a><code>k_scale.dim() == 1 &amp;&amp; k_scale.size(0) == 1</code> | <code>entry.cc</code> |
| <a id="decision-bd81a9f0b0b4"></a><code>kcache.dtype() == q_dtype</code> | <code>dense_decode.h</code> |
| <a id="decision-159778ab8a93"></a><code>kcache.dtype().itemsize() == 1</code> | <code>entry.cc</code> |
| <a id="decision-85e8cf82243b"></a><code>kcache.scalar_type() == torch::kFloat8_e4m3fn</code> | <code>entry.cc</code> |
| <a id="decision-62f96ea72a98"></a><code>kscale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-f8eee87a7a39"></a><code>kv.dtype() == torch::kFloat8_e4m3fn &#124;&#124; kv.dtype() == torch::kInt8 &#124;&#124; kv.dtype() == torch::kUInt8</code> | <code>sparse_decode.h</code> |
| <a id="decision-6afd958e1516"></a><code>kv_batch_idx.scalar_type() == torch::kInt32</code> | <code>flash_api.cpp，(kv_batch_idx_.has_value())</code> |
| <a id="decision-83be914b2a0e"></a><code>kv_seq_lens.dtype() == torch::kInt32</code> | <code>entry.cc</code> |
| <a id="decision-91188b7a0674"></a><code>l1_weights.scalar_type() == torch::kBFloat16</code> | <code>mega.hpp</code> |
| <a id="decision-a19da8697b61"></a><code>l2_weights.scalar_type() == torch::kBFloat16</code> | <code>mega.hpp</code> |
| <a id="decision-579e64cb8194"></a><code>leftpad_k.dtype() == torch::kInt32</code> | <code>flash_api.cpp，(leftpad_k_.has_value())</code> |
| <a id="decision-271047488211"></a><code>logits.scalar_type() == torch::kFloat32 &#124;&#124; logits.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-87c0167fd00c"></a><code>lse_partial.scalar_type() == at::ScalarType::Float</code> | <code>flash_api.cpp</code> |
| <a id="decision-d4a83f2c5bc8"></a><code>mDtypeK == DATA_TYPE_E4M3 &#124;&#124; mDtypeK == DATA_TYPE_E2M1 &#124;&#124; mDtypeK == DATA_TYPE_FP16 &#124;&#124; mDtypeK == DATA_TYPE_BF16 &#124;&#124; mDtypeK == DATA_TYPE_INT8</code> | <code>fmhaRunner.cuh</code> |
| <a id="decision-c0f66c1ad424"></a><code>mDtypeOut == DATA_TYPE_E4M3 &#124;&#124; mDtypeOut == DATA_TYPE_FP16 &#124;&#124; mDtypeOut == DATA_TYPE_BF16 &#124;&#124; mDtypeOut == DATA_TYPE_E2M1</code> | <code>fmhaRunner.cuh</code> |
| <a id="decision-37fd6ed5f4e4"></a><code>mDtypeQ == DATA_TYPE_E4M3 &#124;&#124; mDtypeQ == DATA_TYPE_FP16 &#124;&#124; mDtypeQ == DATA_TYPE_BF16 &#124;&#124; mDtypeQ == DATA_TYPE_INT8</code> | <code>fmhaRunner.cuh</code> |
| <a id="decision-4e86b200ba3f"></a><code>mDtypeV == DATA_TYPE_E4M3 &#124;&#124; mDtypeV == DATA_TYPE_E2M1 &#124;&#124; mDtypeV == DATA_TYPE_FP16 &#124;&#124; mDtypeV == DATA_TYPE_BF16</code> | <code>fmhaRunner.cuh</code> |
| <a id="decision-afbdbb86b552"></a><code>mGemm2.mDtypeAct == btg::Dtype::E2m1</code> | <code>trtllm_fused_moe_runner.cu，(args.mDtypeElt == btg::Dtype::E4m3 &amp;&amp; args.mUseDeepSeekFp8) / (mUsePerTokenScalingGemm2)</code> |
| <a id="decision-54293c3cdd3a"></a><code>mPermuteGemm1.mDtypeOutput == btg::Dtype::Bfloat16</code> | <code>trtllm_fused_moe_runner.cu，(args.mDtypeElt == btg::Dtype::E4m3 &amp;&amp; args.mUseDeepSeekFp8) / (mUsePerTokenScalingGemm2)</code> |
| <a id="decision-d4faca12194d"></a><code>mc_input.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-9270d7c04214"></a><code>mc_output.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-c45fe3abb54b"></a><code>mha::is_same_v&lt;InputElem, __nv_bfloat16&gt;</code> | <code>applyF16ScalingFactor 当 (mha::is_same_v&lt;InputElem, half&gt;)</code> |
| <a id="decision-2566a03323c7"></a><code>mha::is_same_v&lt;InputElem, half&gt; &#124;&#124; mha::is_same_v&lt;InputElem, __nv_bfloat16&gt;</code> | <code>convertKCacheWordToF16</code> <br> <code>convertVCacheWordToF16</code> |
| <a id="decision-8cc197d5d107"></a><code>mha::is_same_v&lt;InputElem, half&gt; &#124;&#124; mha::is_same_v&lt;InputElem, __nv_bfloat16&gt; &#124;&#124; mha::is_same_v&lt;InputElem, __nv_fp8_e4m3&gt;</code> | <code>mma</code> |
| <a id="decision-6cc4e87dc2a4"></a><code>mha::is_same_v&lt;MathElem, __nv_fp8_e4m3&gt;</code> | <code>storeGemm0AccToShm 当 !(IS_MLA) &amp;&amp; SWAP_AB &amp;&amp; else of (CACHE_ELEM_ENUM == 0) and (CACHE_ELEM_ENUM == 2) ∧ i &lt; acc.rows / j &lt; acc.cols</code> |
| <a id="decision-f5451ff130cf"></a><code>mu.dtype() == ctype</code> | <code>ln_api.cpp</code> |
| <a id="decision-eb19495c3629"></a><code>multicast_x.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-3298250d0eac"></a><code>multicast_x.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-b145c3e653c5"></a><code>need_nvfp4_quant &#124;&#124; need_mxfp8_quant &#124;&#124; PRE_QUANT_AWQ &#124;&#124; std::is_same_v&lt;InputActivationsType, ExpandedActivationsType&gt;</code> | <code>cutlass_fused_moe_kernels.cuh</code> |
| <a id="decision-59621a760a05"></a><code>not disable_ue8m0_cast</code> | <code>layout.hpp，DG_TENSORMAP_COMPATIBLE、(sf.scalar_type() == torch::kFloat and (gran_k == 32 or gran_k == 128) and arch_major == 10)</code> |
| <a id="decision-4085b9f3dfd9"></a><code>num_prompt_tokens.dtype() == torch::kInt32</code> | <code>entry.cc</code> |
| <a id="decision-299f00c96451"></a><code>num_seq_kvcache.scalar_type() == torch::kInt32</code> | <code>entry.cc</code> |
| <a id="decision-7cd5d90b4101"></a><code>nv_bfloat162 { data_bf16x2.x * scale, data_bf16x2.y * scale }</code> | <code>helpers.h</code> |
| <a id="decision-70bd986d18de"></a><code>old_B.dtype() == input_dtype</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-0a894d39edf6"></a><code>old_cumAdt.dtype().code == kDLFloat &amp;&amp; old_cumAdt.dtype().bits == 32</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-35846d3917e6"></a><code>old_dt.dtype().code == kDLFloat &amp;&amp; old_dt.dtype().bits == 32</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-52861f6ae8de"></a><code>old_x.dtype() == input_dtype</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-e2c42ab7794b"></a><code>op == WeightOnlyQuantOp::FINEGRAINED_SCALE_AND_ZEROS</code> | <code>weight_only_quant_op.h</code> |
| <a id="decision-727a33d31d4f"></a><code>op == WeightOnlyQuantOp::FINEGRAINED_SCALE_AND_ZEROS &#124;&#124; op == WeightOnlyQuantOp::FINEGRAINED_SCALE_ONLY</code> | <code>weight_only_quant_op.h</code> |
| <a id="decision-2b13ae2198b7"></a><code>out.dtype() == q_dtype</code> | <code>flash_api.cpp</code> <br> <code>flash_api.cpp，(out_.has_value())</code> |
| <a id="decision-ecced899ec61"></a><code>out.dtype() == q_type</code> | <code>flash_api.cpp</code> |
| <a id="decision-4081506539ae"></a><code>out.value().dtype() == input_dtype</code> | <code>selective_state_update.cu，(out.has_value())</code> |
| <a id="decision-684d2f432751"></a><code>out_k.is_contiguous() &amp;&amp; out_k.scalar_type() == torch::kFloat8_e4m3fn</code> | <code>entry.cc，(out_k_opt.has_value())</code> |
| <a id="decision-102f60120c8b"></a><code>out_partial_type == at::ScalarType::Float</code> | <code>flash_api.cpp</code> |
| <a id="decision-105a2200937a"></a><code>out_q.is_contiguous() &amp;&amp; out_q.scalar_type() == torch::kFloat8_e4m3fn</code> | <code>entry.cc，(out_q_opt.has_value())</code> |
| <a id="decision-a61a87efa471"></a><code>out_residual.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-b04f4ea7d778"></a><code>out_type == at::ScalarType::Float &#124;&#124; out_type == at::ScalarType::BFloat16 &#124;&#124; out_type == at::ScalarType::Half</code> | <code>flash_api.cpp</code> |
| <a id="decision-efe27c3fa962"></a><code>out_v.is_contiguous() &amp;&amp; out_v.scalar_type() == torch::kFloat8_e4m3fn</code> | <code>entry.cc，(out_v_opt.has_value())</code> |
| <a id="decision-7da3e1053edd"></a><code>output.dtype() == input_dtype</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-a48013015aaa"></a><code>output.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-dcb002268637"></a><code>output.value().dtype() == torch::kBFloat16</code> | <code>entry.cc，(output.has_value())</code> |
| <a id="decision-1d97cceb5579"></a><code>output_tensor.scalar_type() == torch::kFloat8_e4m3fn</code> | <code>entry.cc</code> |
| <a id="decision-62e1cfa1c7c4"></a><code>output_x.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-27edb9155731"></a><code>page_table.dtype() == torch::kInt32</code> | <code>flash_api.cpp，(paged_KV)</code> |
| <a id="decision-40220f7de98e"></a><code>penalty_mask-&gt;scalar_type() == torch::kUInt8</code> | <code>entry.cc，(has_penalty_mask)</code> |
| <a id="decision-54b2440f9359"></a><code>prev_num_accepted.dtype().code == kDLInt &amp;&amp; prev_num_accepted.dtype().bits == 32</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-e8392fa6e01e"></a><code>ptr - reinterpret_cast&lt;uint64_t&gt;(rdma_buffer_ptr)</code> | <code>api.cuh</code> |
| <a id="decision-f25ae7cc6c93"></a><code>q.scalar_type() == torch::kFloat8_e4m3fn</code> | <code>entry.cc</code> |
| <a id="decision-f39a1a64f070"></a><code>q_dtype == torch::kBFloat16 &#124;&#124; q_dtype == torch::kHalf</code> | <code>dense_decode.h</code> |
| <a id="decision-88fc0366838a"></a><code>q_dtype == torch::kFloat16 &#124;&#124; q_dtype == torch::kBFloat16</code> | <code>flash_api.cpp</code> |
| <a id="decision-6adf2630138e"></a><code>q_norm_weight_opt.value().scalar_type() == torch::kFloat</code> | <code>entry.cc，(q_norm_weight_opt.has_value())</code> |
| <a id="decision-4f6a99705191"></a><code>q_scale_inv_opt.has_value()</code> | <code>entry.cc，(quant_policy == 2)</code> |
| <a id="decision-644ceb8813d0"></a><code>q_scale_inv_opt.value().scalar_type() == torch::kFloat</code> | <code>entry.cc，(quant_policy == 2)</code> |
| <a id="decision-128b8cb7b47f"></a><code>q_seq_lens.dtype() == torch::kInt32</code> | <code>entry.cc</code> |
| <a id="decision-4f4705c69104"></a><code>q_type == at::ScalarType::Half &#124;&#124; q_type == at::ScalarType::BFloat16</code> | <code>flash_api.cpp，(dprops-&gt;major &lt; 9)</code> <br> <code>flash_api.cpp，(head_size_v != head_size) / (head_size_v &gt; 256)</code> <br> <code>flash_api.cpp，(q_v_.has_value())</code> |
| <a id="decision-0fab5bf910f8"></a><code>q_type == at::ScalarType::Half &#124;&#124; q_type == at::ScalarType::BFloat16 &#124;&#124; q_type == at::ScalarType::Float8_e4m3fn</code> | <code>flash_api.cpp</code> |
| <a id="decision-f6e34004e75d"></a><code>q_v.dtype() == q_type</code> | <code>flash_api.cpp，(q_v_.has_value())</code> |
| <a id="decision-c418d09d370a"></a><code>qkv.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-579829258f0f"></a><code>qkv_dtype == at::ScalarType::Half &#124;&#124; qkv_dtype == at::ScalarType::BFloat16 &#124;&#124; qkv_dtype == at::ScalarType::Float8_e4m3fn</code> | <code>flash_api.cpp</code> |
| <a id="decision-a6547e92935c"></a><code>qscale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-68846cc89541"></a><code>qscale.dim() == 3</code> | <code>entry.cc</code> |
| <a id="decision-34a9ec2eca61"></a><code>quant_policy == 1 &#124;&#124; quant_policy == 2</code> | <code>entry.cc</code> |
| <a id="decision-c240fbc5e4b0"></a><code>quantize_e4m3_byte(x)</code> | <code>scale_mma.cuh，(SF == ScaleFormat::ARBITRARY_FP32)</code> |
| <a id="decision-7e171236986f"></a><code>reinterpret_cast&lt;ptr_t&gt;(base)</code> | <code>sym_buffer.cuh，defined(__CUDA_ARCH__) or defined(__CLION_IDE__)</code> |
| <a id="decision-fc42ebe86a09"></a><code>reinterpret_cast&lt;void *&gt;(static_cast&lt;std::uintptr_t&gt;(ptr_))</code> | <code>vmm.hpp</code> |
| <a id="decision-c5586df4c414"></a><code>residual_in.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-e34fe8232ea7"></a><code>residual_out.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-6ac7082e590f"></a><code>rotary_cos.scalar_type() == q_dtype</code> | <code>flash_api.cpp，(rotary_cos_.has_value())</code> |
| <a id="decision-c3f006053659"></a><code>rotary_sin.scalar_type() == q_dtype</code> | <code>flash_api.cpp，(rotary_cos_.has_value())</code> |
| <a id="decision-9f9def0a98d7"></a><code>rowscale.dtype() == itype</code> | <code>ln_api.cpp，(rowscale_.has_value())</code> |
| <a id="decision-39792c4215bf"></a><code>rowscale.is_contiguous(</code> | <code>ln_api.cpp，(rowscale_.has_value())</code> |
| <a id="decision-fbe8dd9a3021"></a><code>rowscale.is_cuda(</code> | <code>ln_api.cpp，(rowscale_.has_value())</code> |
| <a id="decision-a9c4e40ff33b"></a><code>rowscale.sizes() == c10::IntArrayRef{rows}</code> | <code>ln_api.cpp，(rowscale_.has_value())</code> |
| <a id="decision-ff38152db2ae"></a><code>rs.dtype().code == kDLInt &amp;&amp; rs.dtype().bits == 64</code> | <code>checkpointing_ssu.cu，(rand_seed.has_value())</code> |
| <a id="decision-cdde98a31e8e"></a><code>rsigma.dtype() == ctype</code> | <code>ln_api.cpp</code> |
| <a id="decision-d334898fb83f"></a><code>scale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-3c73a839952f"></a><code>scale.has_value()</code> | <code>entry.cc</code> |
| <a id="decision-6dbf76316ad4"></a><code>scale.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-4dd7a92635df"></a><code>scale.numel() == 1</code> | <code>entry.cc</code> |
| <a id="decision-c7bba6a1b718"></a><code>scale.size(0) == state_cache_size</code> | <code>selective_state_update.cu</code> |
| <a id="decision-8db0e3a0b470"></a><code>scale.size(1) == nheads</code> | <code>selective_state_update.cu</code> |
| <a id="decision-6b7335109a01"></a><code>scale.size(2) == dim</code> | <code>selective_state_update.cu</code> |
| <a id="decision-4b69b66d2a39"></a><code>scale.stride(1) == dim</code> | <code>selective_state_update.cu</code> |
| <a id="decision-e8d4faad6b1e"></a><code>scale.stride(2) == 1</code> | <code>selective_state_update.cu</code> |
| <a id="decision-3e92f5d5d039"></a><code>scale_tensor.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-77c9c4c211df"></a><code>scale_tensor.numel() == 1</code> | <code>entry.cc</code> |
| <a id="decision-8c63d0bd6642"></a><code>scale_tensor.scalar_type() == torch::kFloat32</code> | <code>entry.cc</code> |
| <a id="decision-829014a380db"></a><code>seqlens.dtype() == torch::kInt32 &amp;&amp; cu_seqlens.dtype() == torch::kInt32</code> | <code>entry.cc</code> |
| <a id="decision-b2c19e10260f"></a><code>seqlens_k.dtype() == torch::kInt32</code> | <code>dense_decode.h</code> <br> <code>flash_api.cpp，(seqlens_k_.has_value())</code> |
| <a id="decision-21f16d9688f0"></a><code>seqlens_rotary.dtype() == torch::kInt32</code> | <code>flash_api.cpp，(rotary_cos_.has_value()) / (seqlens_rotary_.has_value())</code> |
| <a id="decision-2337a5b309e8"></a><code>seqused_k.dtype() == torch::kInt32</code> | <code>flash_api.cpp，(seqused_k_.has_value())</code> |
| <a id="decision-1ad41bb627c4"></a><code>seqused_k_.dtype() == torch::kInt32</code> | <code>flash_api.cpp，(seqused_k.has_value())</code> |
| <a id="decision-aea68584c56a"></a><code>seqused_q.dtype() == torch::kInt32</code> | <code>flash_api.cpp，(seqused_q_.has_value())</code> |
| <a id="decision-7ca1477a1eca"></a><code>sf.dim() == static_cast&lt;int&gt;(num_groups.has_value()) + 2</code> | <code>layout.hpp</code> |
| <a id="decision-6ed65f5cc925"></a><code>sf.size(-1) == ceil_div(k, gran_k * (sf_dtype == torch::kFloat ? 1 : 4</code> | <code>layout.hpp</code> |
| <a id="decision-0373983786e0"></a><code>sf_dtype == torch::kFloat or sf_dtype == torch::kInt</code> | <code>layout.hpp</code> |
| <a id="decision-a83917604084"></a><code>sfa_dtype == torch::kFloat and sfb_dtype == torch::kFloat</code> | <code>layout.hpp，(arch_major == 9)</code> |
| <a id="decision-6384395116c2"></a><code>sfb_dtype == torch::kFloat or sfb_dtype == torch::kInt</code> | <code>layout.hpp，(arch_major == 9) / (arch_major == 10)</code> |
| <a id="decision-45fa6282dcf2"></a><code>shapes&#91;ii&#93; &lt;= (uint64_t(1) &lt;&lt; 32</code> | <code>create_tensor_map.cuh，ii &lt; dim</code> |
| <a id="decision-1e55174d3f59"></a><code>shapes&#91;ii&#93; &gt;= (uint64_t(1</code> | <code>create_tensor_map.cuh，ii &lt; dim</code> |
| <a id="decision-6cd5fc8c9688"></a><code>signal.scalar_type() == torch::kInt64</code> | <code>entry.cc</code> |
| <a id="decision-cb38f9175efb"></a><code>slot_id-&gt;scalar_type() == torch::kInt32</code> | <code>entry.cc，(has_penalty_mask)</code> |
| <a id="decision-950b98f3f60d"></a><code>sqr_sum.scalar_type() == torch::kFloat</code> | <code>hyperconnection.hpp，DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-01c706522cf2"></a><code>ss.size(0) == state_cache_size</code> | <code>checkpointing_ssu.cu，(state_scale.has_value())</code> |
| <a id="decision-b8df66d86192"></a><code>ss.size(1) == nheads</code> | <code>checkpointing_ssu.cu，(state_scale.has_value())</code> |
| <a id="decision-67aebd8462ea"></a><code>ss.size(2) == dim</code> | <code>checkpointing_ssu.cu，(state_scale.has_value())</code> |
| <a id="decision-eaaa21073213"></a><code>ss.stride(1) == dim</code> | <code>checkpointing_ssu.cu，(state_scale.has_value())</code> |
| <a id="decision-ca7d71571815"></a><code>ss.stride(2) == 1</code> | <code>checkpointing_ssu.cu，(state_scale.has_value())</code> |
| <a id="decision-8d33967aeab3"></a><code>ss_dt.code == kDLFloat &amp;&amp; ss_dt.bits == 32</code> | <code>checkpointing_ssu.cu，(state_scale.has_value())</code> |
| <a id="decision-b83917c7ee71"></a><code>state_batch_idx_dtype.code == dst_state_batch_idx_dtype.code &amp;&amp; state_batch_idx_dtype.bits == dst_state_batch_idx_dtype.bits</code> | <code>selective_state_update.cu，(state_batch_indices.has_value() &amp;&amp; dst_state_batch_indices.has_value())</code> |
| <a id="decision-9d90e6653824"></a><code>state_batch_idx_dtype.code == intermediate_idx_dtype.code &amp;&amp; state_batch_idx_dtype.bits == intermediate_idx_dtype.bits</code> | <code>selective_state_update.cu，(state_batch_indices.has_value() &amp;&amp; intermediate_state_indices.has_value())</code> |
| <a id="decision-4cdd0a76ea50"></a><code>state_scale.has_value()</code> | <code>checkpointing_ssu.cu，(is_quantized_state)</code> |
| <a id="decision-740b92144c7b"></a><code>static_cast&lt;T&gt;(1) &lt;&lt; detail::ceil_log2(n)</code> | <code>math.hpp</code> |
| <a id="decision-adc09a744bb0"></a><code>static_cast&lt;inspectorResult_t&gt;(0)</code> | <code>inspector_ring.h</code> |
| <a id="decision-5abdf30c08fc"></a><code>static_cast&lt;inspectorResult_t&gt;(2)</code> | <code>inspector_ring.h，(!ring)</code> |
| <a id="decision-0c8d2d8d42d2"></a><code>static_cast&lt;int32_t&gt;(strides.size()) == dim</code> | <code>create_tensor_map.cuh</code> |
| <a id="decision-d6abda17e467"></a><code>static_cast&lt;int32_t&gt;(tileShapes.size()) &lt;= dim</code> | <code>create_tensor_map.cuh</code> |
| <a id="decision-3ca6c9c121d4"></a><code>static_cast&lt;int64_t&gt;(paddedRow) * paddedColumn</code> | <code>quantization.h</code> |
| <a id="decision-5fac1d6c0c4b"></a><code>static_cast&lt;int64_t&gt;(totalRow) * totalColumn</code> | <code>quantization.h</code> |
| <a id="decision-07bf1584ac9c"></a><code>static_cast&lt;size_t&gt;(value * multiplier)</code> | <code>envUtils.cpp</code> |
| <a id="decision-27dca97fb080"></a><code>static_cast&lt;uint16_t&gt;(ea) &#124; (static_cast&lt;uint16_t&gt;(eb) &lt;&lt; 8)</code> | <code>scale_convert.cuh</code> |
| <a id="decision-0f4e509694d0"></a><code>static_cast&lt;uint8_t&gt;((detail::float_as_uint(v) &gt;&gt; 23) &amp; 0xFF)</code> | <code>scale_convert.cuh</code> |
| <a id="decision-cdc60a220a83"></a><code>std::is_same&lt;Dtype, at::Half&gt;::value &#124;&#124; std::is_same&lt;Dtype, at::BFloat16&gt;::value</code> | <code>〈x〉 当 defined(CUBLAS_VERSION) &amp;&amp; CUBLAS_VERSION &gt;= 11600；x 取 gemm_bgradb_lt、gemm_bias_act_lt、gemm_dact_bgradb_lt</code> |
| <a id="decision-33e44b967952"></a><code>std::is_same_v&lt;DTypeKV, __nv_fp8_e4m3&gt;</code> | <code>flashinfer::mla::hopper::repack_fp8_kv_to_bf16</code> |
| <a id="decision-9b0871c3f49a"></a><code>std::is_same_v&lt;NVFP4_4OVER6_CONFIG, std::false_type&gt; &#124;&#124; IsNVFP44Over6Config&lt;NVFP4_4OVER6_CONFIG&gt;::value</code> | <code>tensorrt_llm::kernels::cvt_warp_fp16_to_fp4 当 defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-628de9887627"></a><code>std::is_same_v&lt;T, float&gt; &#124;&#124; std::is_same_v&lt;T, half&gt; &#124;&#124; std::is_same_v&lt;T, __nv_bfloat16&gt; &#124;&#124; std::is_same_v&lt;T, int&gt;</code> | <code>tensorrt_llm::kernels::reduce_topk::TopKRedType</code> |
| <a id="decision-a7e2ca534517"></a><code>std::is_same_v&lt;T, nv_bfloat16&gt;</code> | <code>flashinfer::mixed_comm::multicast_load_reduce 当 (std::is_same_v&lt;T, nv_half&gt;)</code> |
| <a id="decision-d33353e775f4"></a><code>std::is_same_v&lt;T, nv_half&gt; &#124;&#124; std::is_same_v&lt;T, nv_bfloat16&gt;</code> | <code>flashinfer::mixed_comm::fill_neg_zero</code> <br> <code>flashinfer::mixed_comm::has_neg_zero</code> <br> <code>flashinfer::mixed_comm::replace_neg_zero</code> |
| <a id="decision-5183347a66d9"></a><code>std::is_same_v&lt;T, void&gt;</code> | <code>ffpa::tma::get_tensor_map_dtype 当 (std::is_same_v&lt;T, __half&gt;) / (std::is_same_v&lt;T, __nv_bfloat16&gt;) / (std::is_same_v&lt;T, float&gt;)</code> |
| <a id="decision-a332cc59021c"></a><code>std::is_same_v&lt;T_IN, T_OUT&gt;</code> | <code>hpc::allreduce::kernels::</code> |
| <a id="decision-15ced4381e62"></a><code>std::is_same_v&lt;T_in, nv_bfloat16&gt;</code> | <code>flashinfer::mixed_comm::convert_dtype 当 (std::is_same_v&lt;T_in, float&gt;) / i &lt; elems_per_thd / (std::is_same_v&lt;T_in, nv_half&gt;)</code> |
| <a id="decision-334a82b244d7"></a><code>std::is_same_v&lt;T_out, float&gt;</code> | <code>flashinfer::mixed_comm::convert_dtype 当 (std::is_same_v&lt;T_in, float&gt;)</code> |
| <a id="decision-46ab8d86d8d9"></a><code>std::is_same_v&lt;T_out, nv_bfloat16&gt;</code> | <code>flashinfer::mixed_comm::convert_dtype 当 (std::is_same_v&lt;T_in, float&gt;) / i &lt; elems_per_thd / (std::is_same_v&lt;T_out, nv_half&gt;)</code> |
| <a id="decision-0936cf42a514"></a><code>std::is_same_v&lt;TypeExpW, float&gt; &#124;&#124; std::is_same_v&lt;TypeExpW, half&gt; &#124;&#124; std::is_same_v&lt;TypeExpW, __nv_bfloat16&gt;</code> | <code>moe::dev::routing::topk::TopKRedType</code> |
| <a id="decision-510763df66c3"></a><code>std::is_same_v&lt;kDataType, __half&gt;</code> | <code>ffpa::prefill::〈x〉 当 (kMmaAccFloat32)；x 取 sync_apply_attn_bias、sync_apply_causal_mask、sync_apply_kv_mask、sync_online_safe_softmax、sync_rescaling_tiling_o</code> |
| <a id="decision-7a60f6be93b0"></a><code>std::is_same_v&lt;kDataType, __nv_bfloat16&gt;</code> | <code>ffpa::mma::m16n8k16_abf32 当 (std::is_same_v&lt;kDataType, __half&gt;)</code> |
| <a id="decision-d79684f73fb5"></a><code>std::is_same_v&lt;state_t, __nv_fp8_e4m3&gt;</code> | <code>flashinfer::mamba::checkpointing::encode_state_replay_8bit 当 n &lt; NUM_N_PASSES / (PHILOX_ROUNDS &gt; 0) / (std::is_same_v&lt;state_t, int8_t&gt;)</code> <br> <code>flashinfer::mamba::checkpointing::〈x〉 当 (std::is_same_v&lt;state_t, int8_t&gt;)；x 取 encode_rn_8bit、quant_max_8bit、state_byte_of</code> |
| <a id="decision-a3edfe4a2ea4"></a><code>std::is_same_v&lt;state_t, half&gt;</code> | <code>flashinfer::mamba::invokeSelectiveStateUpdate 当 (PHILOX_ROUNDS &gt; 0)</code> <br> <code>flashinfer::mamba::mtp::invokeSelectiveStateUpdateMTP 当 (PHILOX_ROUNDS &gt; 0)</code> |
| <a id="decision-61b6cb352ebf"></a><code>sym_buffer.nbytes() &gt;= static_cast&lt;size_t&gt;(num_required_bytes</code> | <code>mega.hpp</code> |
| <a id="decision-a2bedbb021fd"></a><code>t-&gt;scalar_type() == torch::kFloat32, name</code> | <code>entry.cc</code> |
| <a id="decision-2cf2a05c0ffa"></a><code>temperature-&gt;scalar_type() == torch::kFloat32</code> | <code>entry.cc，(temperature.has_value())</code> |
| <a id="decision-0e8cde9dcff2"></a><code>topK &lt;= 22</code> | <code>trtllm_fused_moe_runner.cu，(routingMethodType == RoutingMethodType::DeepSeekV3 &amp;&amp; nGroup &lt;= 1) / (routingMethodType == RoutingMethodType::MiniMax2) / (routingMethodType == RoutingMethodType::DeepSeekV3)</code> |
| <a id="decision-c8c5a6f35b6d"></a><code>topK == 1</code> | <code>trtllm_fused_moe_runner.cu，(routingMethodType == RoutingMethodType::DeepSeekV3 &amp;&amp; nGroup &lt;= 1) / (routingMethodType == RoutingMethodType::MiniMax2) / (routingMethodType == RoutingMethodType::DeepSeekV3) / (routingMethodType == RoutingMethodType::Llama4)</code> |
| <a id="decision-8cda438ea7ea"></a><code>topkGroup &lt;= 4</code> | <code>trtllm_fused_moe_runner.cu，(routingMethodType == RoutingMethodType::DeepSeekV3 &amp;&amp; nGroup &lt;= 1) / (routingMethodType == RoutingMethodType::MiniMax2) / (routingMethodType == RoutingMethodType::DeepSeekV3)</code> |
| <a id="decision-1b147a887e82"></a><code>topk_ids.dtype() == torch::kInt32</code> | <code>entry.cc</code> |
| <a id="decision-1664cf80443c"></a><code>topk_ids.size(0) == topk_scale.size(0)</code> | <code>entry.cc</code> |
| <a id="decision-4bda0bfbc771"></a><code>topk_ids.size(1) == topk_scale.size(1)</code> | <code>entry.cc</code> |
| <a id="decision-367f62ba8ef3"></a><code>topk_pos.size(0) == topk_scale.size(0)</code> | <code>entry.cc</code> |
| <a id="decision-2b53ce9bd5cc"></a><code>topk_pos.size(1) == topk_scale.size(1)</code> | <code>entry.cc</code> |
| <a id="decision-4caebdbba072"></a><code>topk_scale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-eec0c5a1e71c"></a><code>topk_scale.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-63c9bc9fb8e8"></a><code>typedef const void *(NVTX_API * NvtxGetExportTableFunc_t)(uint32_t exportTableId)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-acf328fd287a"></a><code>typedef ncclResult_t (*ncclProfilerCallback_t)(void** eHandle, int type, void* phandle, int64_t pluginId, void* extData)</code> | <code>common.h</code> |
| <a id="decision-ef136da228fd"></a><code>typedef struct { int32_t maxConcurrentPeers</code> | <code>net_v11.h</code> <br> <code>net_v12.h</code> |
| <a id="decision-93258c1ad5bc"></a><code>typedef struct { uint8_t type</code> | <code>net_ib_v1.h</code> <br> <code>net_socket_v1.h</code> |
| <a id="decision-e973ae36c704"></a><code>typedef struct { unsigned int round_scales</code> | <code>nccl_ep.h</code> |
| <a id="decision-de6d617060c3"></a><code>typedef void (NVTX_API * nvtxDomainNameCategoryA_impl_fntype)(nvtxDomainHandle_t domain, uint32_t category, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-2a71ee10bd75"></a><code>typedef void (NVTX_API * nvtxDomainNameCategoryW_impl_fntype)(nvtxDomainHandle_t domain, uint32_t category, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-1521ec2c1266"></a><code>typedef void (NVTX_API * nvtxNameCategoryA_impl_fntype)(uint32_t category, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-e07d0af60643"></a><code>typedef void (NVTX_API * nvtxNameCategoryW_impl_fntype)(uint32_t category, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-8319af2c2dbc"></a><code>typedef void (NVTX_API * nvtxNameOsThreadA_impl_fntype)(uint32_t threadId, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-3e466812d2ab"></a><code>typedef void (NVTX_API * nvtxNameOsThreadW_impl_fntype)(uint32_t threadId, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-67cfd5d27fe7"></a><code>using FunctionKey = uint64_t</code> | <code>ln.h</code> |
| <a id="decision-c533c5f67ab6"></a><code>using Operator = OpMultiplyAddDequantizeInterleavedBToA</code> | <code>mma.h</code> |
| <a id="decision-cb51881558f8"></a><code>using TaggedOperator = OpMultiplyAddDequantizeInterleavedBToA_fine_scale</code> | <code>mma.h</code> |
| <a id="decision-67b5f58fdd45"></a><code>using TaggedOperator = OpMultiplyAddDequantizeInterleavedBToA_fine_scalebias</code> | <code>mma.h</code> |
| <a id="decision-55618564a297"></a><code>using TaggedOperator = OpMultiplyAddDequantizeInterleavedBToA_percol_scale</code> | <code>mma.h</code> |
| <a id="decision-46568aa86744"></a><code>using TransformAfterLDG = FastInterleavedAndBiasedNumericArrayConverter&lt;typename MmaOperator::ArchMmaOperator::ElementB, typename IteratorB::Element, IteratorB::Fragment::kElements&gt;</code> | <code>default_dq_mma.h</code> |
| <a id="decision-95c106f248cb"></a><code>using TransformAfterLDG = NumericArrayConverter&lt;typename IteratorB::Element, typename IteratorB::Element, IteratorB::Fragment::kElements&gt;</code> | <code>default_dq_mma.h</code> |
| <a id="decision-eacc810f589d"></a><code>using TransformAfterLDS = FastInterleavedAndBiasedNumericArrayConverter&lt; typename MmaOperator::ArchMmaOperator::ElementB, typename TransformAfterLDG::result_type::Element, MmaOperator::FragmentB::kElements&gt;</code> | <code>default_dq_mma.h</code> |
| <a id="decision-00ce966179e1"></a><code>using TransformAfterLDS = NumericArrayConverter&lt;typename MmaOperator::ArchMmaOperator::ElementB, typename MmaOperator::ArchMmaOperator::ElementB, MmaOperator::FragmentB::kElements&gt;</code> | <code>default_dq_mma.h</code> |
| <a id="decision-701e009d053f"></a><code>using bf16 = cutlass::bfloat16_t</code> | <code>defines.h</code> |
| <a id="decision-01d895e00908"></a><code>using cuuint64_t = unsigned long long</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-01e56d115399"></a><code>using fp32 = float</code> | <code>ln.h</code> |
| <a id="decision-1ac4dcda46ff"></a><code>using fp8 = cutlass::float_e4m3_t</code> | <code>defines.h</code> |
| <a id="decision-2138b1ffe9a2"></a><code>using index_t = int64_t</code> | <code>params.h</code> |
| <a id="decision-08152722ecae"></a><code>using int16_t = signed short</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-7f425ddb37e1"></a><code>using int32_t = signed int</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-e77ece1e5ec9"></a><code>using int64_t = signed long long</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-be1b2f67bc6c"></a><code>using int8_t = signed char</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-e85f22b10ea5"></a><code>using uint16_t = unsigned short</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-72da4591e027"></a><code>using uint32_t = unsigned int</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-2fa9d537c4d3"></a><code>using uint64_t = unsigned long long</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-a25584772b86"></a><code>using uint8_t = unsigned char</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-e65c2f4da64a"></a><code>v.dtype() == q_dtype</code> | <code>flash_api.cpp</code> <br> <code>flash_api.cpp，(k_.has_value())</code> |
| <a id="decision-9624aa6b4c0c"></a><code>v.dtype() == q_type</code> | <code>flash_api.cpp</code> |
| <a id="decision-309f63260778"></a><code>v_new.dtype() == q_type</code> | <code>flash_api.cpp，(k_new_.has_value())</code> |
| <a id="decision-97e0a38a92ad"></a><code>v_scale.dim() == 1 &amp;&amp; v_scale.size(0) == 1</code> | <code>entry.cc</code> |
| <a id="decision-0a16d6993e40"></a><code>vcache.dtype() == q_dtype</code> | <code>flash_api.cpp</code> |
| <a id="decision-193d61bc5371"></a><code>vcache.dtype().itemsize() == 1</code> | <code>entry.cc</code> |
| <a id="decision-16c7bb1f9342"></a><code>vcache.scalar_type() == torch::kFloat8_e4m3fn</code> | <code>entry.cc</code> |
| <a id="decision-685b8f094f06"></a><code>vec_size % 16 == 0</code> | <code>flashinfer::vec_t&lt;uint8_t,vec_size&gt;</code> |
| <a id="decision-9b694cbaf92d"></a><code>vec_size % 2 == 0</code> | <code>flashinfer::vec_cast&lt;〈x〉,__nv_fp4x2_e2m1&gt;::cast 当 &amp;&amp; defined(FLASHINFER_ENABLE_FP4_E2M1) &amp;&amp; CUDA_VERSION &gt;= 12080；x 取 half、nv_bfloat16</code> |
| <a id="decision-666f2dee9591"></a><code>vec_size % 4 == 0</code> | <code>flashinfer::vec_cast&lt;half,〈x〉&gt;::cast 当 &amp;&amp; else of (defined(FLASHINFER_HARDWARE_FP8_CONVERSION_ENABLED)) ∧ (vec_size == 1) / (vec_size == 2)；x 取 __nv_fp8_e4m3、__nv_fp8_e5m2</code> <br> <code>flashinfer::vec_cast&lt;nv_bfloat16,〈x〉&gt;::cast 当 (vec_size == 1) / (vec_size == 2)；x 取 __nv_fp8_e4m3、__nv_fp8_e5m2</code> <br> <code>flashinfer::vec_t&lt;float,vec_size&gt;</code> |
| <a id="decision-7aa47d8dcd38"></a><code>vec_size % 8 == 0</code> | <code>flashinfer::vec_t&lt;half,vec_size&gt;</code> <br> <code>flashinfer::vec_t&lt;nv_bfloat16,vec_size&gt;</code> |
| <a id="decision-5c93fa54c8f6"></a><code>vscale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-8151235f3ee2"></a><code>w_high.dtype() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-790cb6c60197"></a><code>w_low.dtype() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-dfe8b029b36b"></a><code>w_scale.size(2) % 4 == 0</code> | <code>entry.cc</code> |
| <a id="decision-3cea6e754761"></a><code>weight.dtype() == d_output.dtype(</code> | <code>fused_dense.cpp</code> |
| <a id="decision-9b4bff6de44b"></a><code>weight.dtype() == torch::kFloat16 &#124;&#124; weight.dtype() == torch::kBFloat16</code> | <code>fused_dense.cpp</code> |
| <a id="decision-a1351fd5523b"></a><code>weight.scalar_type() == at::kFloat8_e4m3fn</code> | <code>entry.cc</code> |
| <a id="decision-9c967e7532e7"></a><code>weight.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-e7a0d6190d35"></a><code>weight_gamma.scalar_type() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-bc13634ff941"></a><code>x.dtype() == torch::kBFloat16</code> | <code>entry.cc</code> |
| <a id="decision-835da4587eaa"></a><code>x.dtype() == torch::kFloat8_e4m3fn &amp;&amp; gate_up_weight.dtype() == torch::kFloat8_e4m3fn &amp;&amp; down_weight.dtype() == torch::kFloat8_e4m3fn</code> | <code>entry.cc</code> |
| <a id="decision-8e2b10827306"></a><code>x.dtype() == torch::kFloat8_e4m3fn &amp;&amp; weight.dtype() == torch::kFloat8_e4m3fn</code> | <code>entry.cc</code> |
| <a id="decision-db20b07d2449"></a><code>x.is_cuda(), m</code> | <code>nvfp4_scaled_mm_kernels.cu</code> |
| <a id="decision-0a3ef878852a"></a><code>x.scalar_type() == at::kFloat8_e4m3fn</code> | <code>entry.cc</code> |
| <a id="decision-0b7d842c29d2"></a><code>x.scalar_type() == st</code> | <code>nvfp4_scaled_mm_kernels.cu</code> |
| <a id="decision-d97cde4a611e"></a><code>x0.dtype() == itype</code> | <code>ln_api.cpp，(colscale_.has_value())</code> |
| <a id="decision-aa95ad7adc79"></a><code>x0.is_cuda(</code> | <code>ln_api.cpp，(colscale_.has_value())</code> |
| <a id="decision-2d787079553e"></a><code>x0_subset.dtype() == torch::kInt32</code> | <code>ln_api.cpp，(x0_subset_.has_value())</code> |
| <a id="decision-84387edd0863"></a><code>x_scale.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-a3ad9c5f3aa5"></a><code>x_scale.dtype() == torch::kFloat32 &amp;&amp; w_scale.dtype() == torch::kFloat32</code> | <code>entry.cc</code> |
| <a id="decision-07671708703a"></a><code>x_scale.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-ad69455653c7"></a><code>x_scale.size(0) == x.size(0)</code> | <code>entry.cc</code> |
| <a id="decision-cf2881f3e9db"></a><code>x_scale.size(1) == x.size(1) / 128</code> | <code>entry.cc</code> |
| <a id="decision-e4a196f1c4d1"></a><code>y.scalar_type() == torch::kBFloat16</code> | <code>entry.cc，(output.has_value())</code> |
| <a id="decision-82aa7ed855b8"></a><code>y_scale.dtype() == torch::kFloat32</code> | <code>entry.cc</code> |
| <a id="decision-2346a2fcd32e"></a><code>y_scale.scalar_type() == at::kFloat</code> | <code>entry.cc</code> |
| <a id="decision-380878805b77"></a><code>z.value().dtype() == input_dtype</code> | <code>checkpointing_ssu.cu，(z.has_value())</code> <br> <code>selective_state_update.cu，(z.has_value())</code> |
| <a id="decision-e55382de24d1"></a><code>z_subset.dtype() == torch::kInt32</code> | <code>ln_api.cpp，(x0_subset_.has_value())</code> |
| <a id="decision-4ad48e0ab652"></a><code>{128, (paged_kv_non_TMA &#124;&#124; softcap) &amp;&amp; is_local ? 128 : 160, true, true}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96) / (headdim &lt;= 128) / (headdim &lt;= 192)</code> |
| <a id="decision-100f14b6c12a"></a><code>{128, 64, 8, 2, false}</code> | <code>tile_size.h，(element_size == 2)</code> |
| <a id="decision-d610c643757a"></a><code>{128, 96, true, false}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim_v == 512) / (headdim_v == 256)</code> |
| <a id="decision-68d8bc81fcff"></a><code>{128, is_local ? 64 : 128, true, !paged_kv_non_TMA}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96) / (headdim &lt;= 128) / (headdim &lt;= 192)</code> |
| <a id="decision-c1d5877a9c68"></a><code>{128, is_local ? 64 : 80, true, true}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96) / (headdim &lt;= 128) / (headdim &lt;= 192)</code> |
| <a id="decision-cdbdc0d901e7"></a><code>{128, paged_kv_non_TMA ? 160 : (v_colmajor &#124;&#124; (softcap &amp;&amp; is_local) ? 192 : 224), true, true}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96) / (headdim &lt;= 128)</code> |
| <a id="decision-07d2f700c7bf"></a><code>{128, paged_kv_non_TMA &#124;&#124; is_local ? 96 : (headdim_v &lt;= 128 ? 128 : 112), true, true}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96) / (headdim &lt;= 128) / (headdim &lt;= 192)</code> |
| <a id="decision-16cb21d7c450"></a><code>{128, use_8_warps ? (varlen_and_split ? (is_local ? 96 : 112) : (is_local ? 96 : 128)) : (is_local ? 48 : 64), use_8_warps ? 8 : 4, 1, use_8_warps}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96) / (headdim &lt;= 128)</code> |
| <a id="decision-0208d6e29071"></a><code>{128, use_blockN_128 ? 128 : 176, true, true}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96) / (headdim &lt;= 128)</code> |
| <a id="decision-bedec1d9c011"></a><code>{128, varlen_and_split ? 80 : (is_local ? 96 : 112), 4, 1, false}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64)</code> |
| <a id="decision-a11cda62d147"></a><code>{128, varlen_and_split &#124;&#124; is_local ? 48 : 64, 4, 1, false}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96)</code> |
| <a id="decision-efae57cce1e6"></a><code>{192, 128, true, true}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96)</code> |
| <a id="decision-fb5d8f814c73"></a><code>{192, 160, true, true}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64)</code> |
| <a id="decision-b65c68d94840"></a><code>{192, is_local &#124;&#124; paged_kv_non_TMA ? 128 : 144, false, true}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96)</code> |
| <a id="decision-b0bf4873a9df"></a><code>{192, use_blockN_128 ? 128 : 192, use_blockN_128, true}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim_v == 512) / (headdim_v == 256)</code> |
| <a id="decision-c4b10b2128d3"></a><code>{64, 64, false, false}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim_v == 512)</code> |

固定源码示例。[flash_api.cpp L1236](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/flash_attn/flash_api.cpp#L1236) · [flash_api.cpp L1359](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/flash_attn/flash_api.cpp#L1359)

### 参考值与误差

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-26e6b5ba0407"></a><code>!mPassingConfigIndices.empty(), error_msg.str(</code> | <code>trtllm_batched_gemm_runner.cu</code> |
| <a id="decision-41ebd51a4d7f"></a><code>!useDeepSeekFp8</code> | <code>trtllm_fused_moe_runner.cu，(useBiasMn)</code> |
| <a id="decision-bdec2ce644b2"></a><code>(x &amp; (x - 1)) == 0</code> | <code>assertIsPowerOf2</code> |
| <a id="decision-d948f986cb73"></a><code>NCCL_LL_CLEAN_MASK % NCCL_STEPS == 0</code> | <code>device.h</code> |
| <a id="decision-925dfebb777f"></a><code>NCCL_STEPS &lt;= NCCL_NET_MAX_REQUESTS</code> | <code>net.cc</code> |
| <a id="decision-b61eae0423cd"></a><code>NVFP4_4OVER6_CONFIG::errMode == NVFP44Over6ErrMode::MAE</code> | <code>tensorrt_llm::kernels::compute_4over6_error_rn 当 (NVFP4_4OVER6_CONFIG::errMode == NVFP44Over6ErrMode::MSE) / (NVFP4_4OVER6_CONFIG::errMode == NVFP44Over6ErrMode::MAE)</code> |
| <a id="decision-78edc3f92add"></a><code>RUN_ALL_TESTS()</code> | <code>main.cpp</code> |
| <a id="decision-3b48a5793106"></a><code>TEST_F(HardwareWarningTest, EfaHardwareMismatchNoWarning) {</code> | <code>hw_warning_test.cpp</code> |
| <a id="decision-3b6ddc82dd3f"></a><code>TEST_F(HardwareWarningTest, EfaHardwareMismatchWarning) {</code> | <code>hw_warning_test.cpp</code> |
| <a id="decision-64c1056aa824"></a><code>TEST_F(HardwareWarningTest, NoWarningWhenIbAndCudaSupported) {</code> | <code>hw_warning_test.cpp</code> |
| <a id="decision-5e8cddf094dc"></a><code>TEST_F(HardwareWarningTest, WarnWhenGpuPresentButCudaNotSupported) {</code> | <code>hw_warning_test.cpp</code> |
| <a id="decision-b8a7eb2adf70"></a><code>TEST_F(HardwareWarningTest, WarnWhenIbPresentButRdmaNotSupported) {</code> | <code>hw_warning_test.cpp</code> |
| <a id="decision-9c1540f35805"></a><code>TEST_F(MetadataExchangeTestFixture, EtcdSendLocalAndFetchRemote) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-7902bc392c47"></a><code>TEST_F(MetadataExchangeTestFixture, EtcdSendLocalPartialAndFetchRemote) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-cf7dbc302106"></a><code>TEST_F(MetadataExchangeTestFixture, EtcdSendLocalPartialAndFetchRemoteWithErrors) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-580e9b18bf83"></a><code>TEST_F(MetadataExchangeTestFixture, GetLocalAndLoadRemote) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-7f2f87280965"></a><code>TEST_F(MetadataExchangeTestFixture, GetLocalPartialAndLoadRemote) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-88245d243580"></a><code>TEST_F(MetadataExchangeTestFixture, GetLocalPartialWithErrors) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-d4a771ba5f7c"></a><code>TEST_F(MetadataExchangeTestFixture, LoadRemoteWithErrors) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-6a96e3a74e3b"></a><code>TEST_F(MetadataExchangeTestFixture, LocalNonLocalMDExchange) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-c4aacc05baed"></a><code>TEST_F(MetadataExchangeTestFixture, SocketFetchRemoteAndInvalidateLocal) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-ad04af412691"></a><code>TEST_F(MetadataExchangeTestFixture, SocketSendLocalAndInvalidateLocal) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-21ff0d902cff"></a><code>TEST_F(MetadataExchangeTestFixture, SocketSendLocalPartialWithErrors) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-2b7c66b2864e"></a><code>TEST_F(MetadataExchangeTestFixture, SocketSendPartialLocal) {</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-893f63b8c5fd"></a><code>TEST_P(SingleWriteTest, MultipleWorkersPut) {</code> | <code>single_write_test.cu</code> |
| <a id="decision-b325deda668e"></a><code>TEST_P(SingleWriteTest, SingleWorkerPut) {</code> | <code>single_write_test.cu</code> |
| <a id="decision-85f09d24fbc7"></a><code>TEST_P(SingleWriteTest, SingleWorkerPutGap) {</code> | <code>single_write_test.cu</code> |
| <a id="decision-3fb4890df06c"></a><code>TEST_P(TestTransfer, EmptyNotificationPayload) {</code> | <code>test_transfer.cpp</code> |
| <a id="decision-8e9cfc31d3e8"></a><code>TEST_P(TestTransfer, ListenerCommSize) {</code> | <code>test_transfer.cpp</code> |
| <a id="decision-8b121fc537b0"></a><code>TEST_P(TestTransfer, NotificationOnly) {</code> | <code>test_transfer.cpp</code> |
| <a id="decision-1189451508e4"></a><code>TEST_P(TestTransfer, RandomSizes)</code> | <code>test_transfer.cpp</code> |
| <a id="decision-3466b437f061"></a><code>TEST_P(TestTransfer, SelfNotification) {</code> | <code>test_transfer.cpp</code> |
| <a id="decision-42014cb632d4"></a><code>TEST_P(TestTransfer, remoteMDFromSocket)</code> | <code>test_transfer.cpp</code> |
| <a id="decision-ea3bde7971eb"></a><code>TEST_P(TestTransferTelemetry, GetXferTelemetryAPI) {</code> | <code>test_transfer.cpp</code> |
| <a id="decision-403f5c9f4bbc"></a><code>TEST_P(TestTransferTelemetry, GetXferTelemetryAPICfg) {</code> | <code>test_transfer.cpp</code> |
| <a id="decision-7df74881b59f"></a><code>TEST_P(TestTransferTelemetry, GetXferTelemetryDisabled) {</code> | <code>test_transfer.cpp</code> |
| <a id="decision-ed44861d79e0"></a><code>TEST_P(TestTransferTelemetry, GetXferTelemetryFile) {</code> | <code>test_transfer.cpp</code> |
| <a id="decision-37aac37ad3b4"></a><code>TEST_P(setupObjAccelTestFixture, AccelQueryMemTest) {</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT</code> |
| <a id="decision-b7bf3c6fade8"></a><code>TEST_P(setupObjAccelTestFixture, AccelXferMultiBufsTest) {</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT</code> |
| <a id="decision-fd2ef5f7af61"></a><code>TEST_P(setupObjAccelTestFixture, AccelXferTest) {</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT</code> |
| <a id="decision-6f0365c9ab72"></a><code>TEST_P(setupObjCrtTestFixture, CrtQueryMemTest) {</code> | <code>obj_plugin.cpp</code> |
| <a id="decision-f6f54d353d4f"></a><code>TEST_P(setupObjCrtTestFixture, CrtXferMultiBufsTest) {</code> | <code>obj_plugin.cpp</code> |
| <a id="decision-67677c0653ff"></a><code>TEST_P(setupObjCrtTestFixture, CrtXferTest) {</code> | <code>obj_plugin.cpp</code> |
| <a id="decision-8e8255475ab6"></a><code>TEST_P(setupObjDellTestFixture, DellQueryMemTest) {</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT</code> |
| <a id="decision-1e10f705046e"></a><code>TEST_P(setupObjDellTestFixture, DellXferMultiBufsTest) {</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT</code> |
| <a id="decision-0c910e3070ab"></a><code>TEST_P(setupObjDellTestFixture, DellXferTest) {</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT</code> |
| <a id="decision-2cd6e9ad1d2a"></a><code>TEST_P(setupObjTestFixture, XferMultiBufsTest) {</code> | <code>obj_plugin.cpp</code> |
| <a id="decision-3be24007a73c"></a><code>TEST_P(setupObjTestFixture, XferTest) {</code> | <code>obj_plugin.cpp</code> |
| <a id="decision-6c189f4cbae8"></a><code>TEST_P(setupObjTestFixture, queryMemTest) {</code> | <code>obj_plugin.cpp</code> |
| <a id="decision-88137e6faeda"></a><code>cache_steps &gt;= 0</code> | <code>selective_state_update.cu</code> |
| <a id="decision-310534b41bf0"></a><code>cache_steps &gt;= 1</code> | <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-511d385c48d8"></a><code>dst_data, pattern</code> | <code>single_write_test.cu</code> |
| <a id="decision-08da3d5beaa0"></a><code>gtest::RunTests(argc, argv)</code> | <code>main.cpp</code> |
| <a id="decision-581948296bc6"></a><code>lig.getIgnoredCount(), 1</code> | <code>hw_warning_test.cpp</code> |
| <a id="decision-0bfbf4025eaf"></a><code>lig_efa_warn.getIgnoredCount(), 1</code> | <code>hw_warning_test.cpp</code> |
| <a id="decision-2b6a966861f0"></a><code>ncclInternalError</code> | <code>plugin.c</code> |
| <a id="decision-973c7135709d"></a><code>nixl::ucx::toNixlStatus(state)</code> | <code>ucx_utils.h</code> |
| <a id="decision-3bc01ee232c4"></a><code>notif, expected_notif</code> | <code>test_transfer.cpp</code> |
| <a id="decision-f83e03f5de0a"></a><code>received, patterns&#91;worker_id&#93;</code> | <code>single_write_test.cu，worker_id &lt; numWorkers</code> |
| <a id="decision-872447cff7b2"></a><code>remote_agent_name, getAgentName(i</code> | <code>test_transfer.cpp，i &lt;= end / j &lt;= end</code> |
| <a id="decision-1972558fc266"></a><code>skip &lt; N</code> | <code>memoryUtils.h</code> |
| <a id="decision-e7e3dae601ea"></a><code>status == cudaSuccess</code> | <code>entry.cc</code> |
| <a id="decision-e964887c12a4"></a><code>typedef cudaError_t (*ncclEpAllocFn_t)(void** ptr, size_t size)</code> | <code>nccl_ep.h</code> |
| <a id="decision-3a2fd0376a73"></a><code>typedef cudaError_t (*ncclEpFreeFn_t)(void* ptr)</code> | <code>nccl_ep.h</code> |
| <a id="decision-952d21498366"></a><code>typedef enum { jsonSuccess, jsonFileError, jsonUnknownStateError, jsonEmptyStateError, jsonExpectedNonNoneStateError, jsonStringOverflowError, jsonStringBadChar, jsonMemoryError, jsonLockError, } jsonResult_t</code> | <code>json.h</code> |
| <a id="decision-15c12a70019e"></a><code>typedef enum { ncclSuccess = 0, ncclUnhandledCudaError = 1, ncclSystemError = 2, ncclInternalError = 3, ncclInvalidArgument = 4, ncclInvalidUsage = 5, ncclRemoteError = 6, ncclInProgress = 7, ncclNumResults = 8 } ncclResult_t</code> | <code>common.h</code> |

固定源码示例。[nccl_ep.h L78](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/include/nccl_ep.h#L78) · [nccl_ep.h L79](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/include/nccl_ep.h#L79)

### 调度、目标与后端

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-c159551ae006"></a><code>!IsFP8Input &#124;&#124; (IsFP8Input &amp;&amp; !IsArrayOfPointersGemm)</code> | <code>sm90_gmma_builder_gated.inl</code> |
| <a id="decision-296622de9879"></a><code>!IsMixedInput &#124;&#124; !IsWarpSpecializedTransposeB</code> | <code>sm90_gmma_builder_mixed_input.inl</code> |
| <a id="decision-08e6c98b5a52"></a><code>!IsMixedInput &#124;&#124; TiledMmaGmmaMajorB == GMMA::Major::K &#124;&#124; sizeof_bits&lt;RealElementB&gt;::value == 16</code> | <code>sm90_gmma_builder_mixed_input.inl</code> |
| <a id="decision-1f70de3cc7c9"></a><code>!IsWarpSpecializedTransposeB</code> | <code>sm90_gmma_builder_interleaved.inl</code> |
| <a id="decision-fcf2f3fea134"></a><code>!usePagedKVCache</code> | <code>mla_sm120.cu，!defined(GENERATE_CUBIN) &amp;&amp; else of (IS_MLA)</code> |
| <a id="decision-03b22f940e2f"></a><code>"This kernel is for Hopper only"</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; else of (defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1) &amp;&amp; GENERATE_CUBIN</code> |
| <a id="decision-721cc4841b97"></a><code>#ifdef HAVE_CUDA TEST_P(setupObjDellTestFixture, DellVramXferTest) { int device_count = 0; cudaError_t err = cudaGetDeviceCount(&amp;device_count); if (err != cudaSuccess &#124;&#124; device_count == 0) { GTEST_SKIP() &lt;&lt; "No CUDA devices available, skipping VRAM test"; } transferHandler&lt;VRAM_SEG, OBJ_SEG&gt; transfer( localBackendEngine_, localBackendEngine_, dell_agent_name, dell_agent_name, false, 1); transfer.setLocalMem(); transfer.testTransfer(NIXL_WRITE); transfer.resetLocalMem(); transfer.testTransfer(NIXL_READ); transfer.checkLocalMem(); } #endif</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT &amp;&amp; defined(HAVE_CUDA)</code> |
| <a id="decision-5da8f7f644e9"></a><code>(AB_Stages &amp; (AB_Stages - 1)) == 0</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSFConfig</code> |
| <a id="decision-0336ce7c6001"></a><code>(inputElemSize == cacheElemSize &amp;&amp; mha::is_same_v&lt;InputElem, CacheElem&gt;) &#124;&#124; inputElemSize &gt; cacheElemSize</code> | <code>mha_sm90.cu，!(IS_MLA)</code> |
| <a id="decision-3d093fb16264"></a><code>(kNumTileKPerPackSF &gt;= AB_Stages &amp;&amp; kNumTileKPerPackSF % AB_Stages == 0) &#124;&#124; (AB_Stages &gt; kNumTileKPerPackSF &amp;&amp; AB_Stages % kNumTileKPerPackSF == 0)</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSFConfig</code> |
| <a id="decision-bfdb33ebd3aa"></a><code>(kTileK % kGranK == 0) &#124;&#124; (kGranK % kTileK == 0)</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSFConfig</code> |
| <a id="decision-05b7c9d22f25"></a><code>(sf.stride(-1) == 1 and sf.stride(-2) == sf.size(-1)) or (sf.stride(-1) == sf.size(-2) and sf.stride(-2) == 1</code> | <code>layout.hpp，(sm90_sfb_check)</code> |
| <a id="decision-ef05fc434c28"></a><code>A_CPY_VEC_remapped{} == 32 / cutlass::sizeof_bits&lt;InternalElementA&gt;::value</code> | <code>sm90_mma_interleaved_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> |
| <a id="decision-3df101f306ea"></a><code>BLOCK_DIM_X * ITEMS_PER_THREAD == NumWarps * 32</code> | <code>flash_prepare_scheduler.cu</code> |
| <a id="decision-abf5ca59d087"></a><code>BLOCK_THREADS % 32 == 0</code> | <code>flashinfer::sparse_mla_sm120::sparse_mla_decode_dsv4_merge_kernel</code> |
| <a id="decision-691ee6a4c82b"></a><code>BLOCK_THREADS * DIMS_PER_THREAD == D_V_VAL</code> | <code>flashinfer::sparse_mla_sm120::sparse_mla_decode_dsv4_merge_kernel</code> |
| <a id="decision-bf1d47886638"></a><code>CTA_N * 4 &lt; TmemAllocator::Sm100TmemCapacityColumns * 4 / 2</code> | <code>tgv_gemm.cuh</code> |
| <a id="decision-e655aa730153"></a><code>CVT_FP4_ELTS_PER_THREAD == 8 &#124;&#124; CVT_FP4_ELTS_PER_THREAD == 16</code> | <code>flashinfer::nvfp4_attention_sm120::scaled_fp4_quant_kernel</code> <br> <code>flashinfer::nvfp4_attention_sm120::scaled_fp4_quant_trans_kernel</code> |
| <a id="decision-3b6b3638dddf"></a><code>DIMS_PER_THREAD % 8 == 0</code> | <code>flashinfer::sparse_mla_sm120::sparse_mla_decode_dsv4_merge_kernel</code> |
| <a id="decision-2843bc90ac9a"></a><code>DSTATE % stageCols == 0 &amp;&amp; DSTATE &gt;= stageCols</code> | <code>flashinfer::mamba::invokeSelectiveStateUpdate 当 defined(FLASHINFER_MAMBA_ENABLE_SM90)</code> |
| <a id="decision-501b4bc2ee04"></a><code>GT == GemmType::GroupedWithOffset &#124;&#124; GT == GemmType::Normal</code> | <code>deep_gemm::SchedulerSelectorSwapAB::select_type</code> |
| <a id="decision-c7c534e04179"></a><code>HEADS_PER_GROUP % HEADS_PER_CTA == 0</code> | <code>flashinfer::mamba::mtp::invokeSelectiveStateUpdateMTP 当 &amp;&amp; defined(FLASHINFER_MAMBA_ENABLE_SM100) ∧ (algorithm == SSUAlgorithm::kHorizontal)</code> |
| <a id="decision-ee5bfcb6e33f"></a><code>HEAD_DIM_QK == HEAD_DIM_VO</code> | <code>BatchPrefillWithRaggedKVCacheSM90Run</code> <br> <code>batch_prefill_fp8_sm90.cu</code> <br> <code>single_prefill_with_kv_cache_sm90</code> |
| <a id="decision-a243a78be828"></a><code>Int&lt;DispatchPolicy::Stages&gt;{} == size&lt;2&gt;(sA)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-f0ce2899cde8"></a><code>Int&lt;DispatchPolicy::Stages&gt;{} == size&lt;2&gt;(sAux)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp</code> |
| <a id="decision-06f9d9c59ec9"></a><code>Int&lt;DispatchPolicy::Stages&gt;{} == size&lt;2&gt;(sB)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-a7dc35b989a8"></a><code>IsMixedInput &#124;&#124; !IsArrayOfPointersGemm</code> | <code>sm90_gmma_builder_mixed_input.inl</code> |
| <a id="decision-a163eaa7c61b"></a><code>KV::D_QK == 576</code> | <code>flashinfer::sparse_mla_sm120::launch_decode_dsv3_2_impl</code> <br> <code>flashinfer::sparse_mla_sm120::sparse_mla_decode_dsv3_2_kernel</code> |
| <a id="decision-f2462de04753"></a><code>KVCacheTraits&lt;MT&gt;::D_QK == 576</code> | <code>flashinfer::sparse_mla_sm120::dispatch_v32</code> |
| <a id="decision-cd571ec44619"></a><code>K_BLOCK_MAX &gt;= 4</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-4ede47666448"></a><code>MT == ModelType::DSV4</code> | <code>flashinfer::sparse_mla_sm120::DecodeDsv4Smem</code> |
| <a id="decision-2bdd38b8b57a"></a><code>MultiBlockSMem::nbIOWarps &lt;= MultiBlockSMem::nbBuf</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；(wid &lt; nbMathWarps) / (wid &lt; nbMathWarps + MultiBlockSMem::nbIOWarps)</code> |
| <a id="decision-64ca7df26ff5"></a><code>NUM_HEADS % MG_HEADS_PER_CTA_LOCAL == 0</code> | <code>flashinfer::sparse_mla_sm120::launch_prefill_mg</code> <br> <code>flashinfer::sparse_mla_sm120::launch_prefill_mg_dual</code> <br> <code>flashinfer::sparse_mla_sm120::launch_prefill_mg_dual_fulltile</code> |
| <a id="decision-b94f185d90f1"></a><code>PACK_NK % kTileK == 0</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSFConfig</code> |
| <a id="decision-ec1669e2e53d"></a><code>SLIDING_WINDOW == 0 &amp;&amp; LOW_PREC_OUTPUT == 0 &amp;&amp; USE_INPUT_KV == 0 &amp;&amp; USE_BEAM_SEARCH == 0</code> | <code>mla_sm120.cu，IS_MLA</code> |
| <a id="decision-a994c6d7b620"></a><code>SPEC_DEC</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(SPEC_Q_SEQ_LEN)</code> |
| <a id="decision-7cbdae359d33"></a><code>SPEC_DEC == 0</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1 &amp;&amp; USE_INPUT_KV &#124;&#124; ENABLE_PDL == 2 &amp;&amp; USE_INPUT_KV；(warpIdx.z == 0) / (warpIdx.z == 1) / (warpIdx.x &lt; nbQLdWarps) / (warpIdx.x == nbQLdWarps) / (warpIdx.x == nbQLdWarps + 1) / idxIter &lt; nbIters / (anyNewTokens)</code> |
| <a id="decision-cc547450e598"></a><code>ScaleGranularity == 16</code> | <code>group_gemm_nvfp4_groupwise_sm120.cuh</code> |
| <a id="decision-964e78c127cf"></a><code>ScaleGranularity == 32</code> | <code>flashinfer::group_gemm::CutlassMXFP4GroupwiseScaledGroupGEMMSM100</code> <br> <code>group_gemm_mxfp4_groupwise_sm120.cuh</code> |
| <a id="decision-ac71a8cefda7"></a><code>SharedMem::KBuffer::rows % 8 == 0</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；(warpIdx.z == 0) / idxIter &lt; nbIters / idxPart &lt; cacheHeadNbParts</code> |
| <a id="decision-c106511b5d7b"></a><code>alpha.dtype() == torch::kFloat32</code> | <code>kda_sm90.cu，(alpha_.has_value())</code> |
| <a id="decision-8d864a969759"></a><code>bdx &lt;= 32</code> | <code>flashinfer::BatchDecodeWithPagedKVCacheDispatched</code> <br> <code>flashinfer::BatchDecodeWithPagedKVCacheWorkEstimationDispatched</code> |
| <a id="decision-36e9bd84697c"></a><code>bdx &lt;= 32U</code> | <code>flashinfer::SingleDecodeWithKVCacheDispatched</code> |
| <a id="decision-21f7e8e62e48"></a><code>beamWidth == 1</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1 &amp;&amp; USE_INPUT_KV &#124;&#124; ENABLE_PDL == 2 &amp;&amp; USE_INPUT_KV；(warpIdx.z == 0) / (warpIdx.z == 1) / (warpIdx.x &lt; nbQLdWarps) / (warpIdx.x == nbQLdWarps) / (warpIdx.x == nbQLdWarps + 1) / idxIter &lt; nbIters / (anyNewTokens)</code> |
| <a id="decision-9a630f7266d5"></a><code>beamWidth == 1</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1 &amp;&amp; USE_INPUT_KV &#124;&#124; ENABLE_PDL == 2 &amp;&amp; USE_INPUT_KV；(warpIdx.z == 0) / (warpIdx.z == 1) / (warpIdx.x &lt; nbQLdWarps) / (warpIdx.x == nbQLdWarps) / idxIter &lt; nbIters / (anyNewTokens)</code> |
| <a id="decision-d53ae1840c46"></a><code>beamWidth == 1</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；(warpIdx.z == 0) / (warpIdx.z == 1)</code> <br> <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；(warpIdx.z == 0) / (warpIdx.z == 1) / (warpIdx.x &lt; nbQLdWarps)</code> |
| <a id="decision-c86cbc8bf6ad"></a><code>c.has_value() and d.scalar_type() == torch::kFloat</code> | <code>sm90_fp8_gemm_1d1d.hpp</code> |
| <a id="decision-8804dc089ab9"></a><code>cacheHeadNbParts == nbQParts</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；(warpIdx.z == 0) / idxIter &lt; nbIters</code> |
| <a id="decision-2ddc3ba70f6b"></a><code>config.storage_config.swizzle_a_mode == config.layout.block_k</code> | <code>sm90_fp8_gemm_1d1d.hpp</code> |
| <a id="decision-075508fa511a"></a><code>config.storage_config.swizzle_b_mode == config.layout.block_k</code> | <code>sm90_fp8_gemm_1d1d.hpp</code> |
| <a id="decision-2f6da36682ab"></a><code>ctaNbValidQHeads &lt;= 32</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; else of (SPEC_DEC &amp;&amp; !SWAP_AB) and (SPEC_DEC &amp;&amp; SWAP_AB)</code> |
| <a id="decision-4419e7daa209"></a><code>ctaNbValidQHeads &lt;= gmmaWarpsPerGrp * warp_size</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；(warpIdx.z == 0) / (warpIdx.z == 1) / idxIter &lt; nbIters / (idxIter == nbIters - 1) / (isMultiBlockMode)</code> |
| <a id="decision-8012fc82dfd1"></a><code>cu_seqlens.dtype() == torch::kInt32</code> | <code>kda_sm90.cu</code> |
| <a id="decision-f10c4d92cce4"></a><code>current_tile_id</code> | <code>tile_scheduler.hpp</code> |
| <a id="decision-97370aa8f922"></a><code>current_tile_id &lt; total_tiles()</code> | <code>tile_scheduler.hpp</code> |
| <a id="decision-ed724bbf40dc"></a><code>cutlass::detail::dependent_false&lt;ElementA&gt;</code> | <code>sm90_gmma_builder_gated.inl，!defined(CUTLASS_SM90_COLLECTIVE_BUILDER_SUPPORTED)</code> |
| <a id="decision-4774d31095d3"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>mixed_input_utils.hpp，(KernelConversionMode == ConversionMode::DirectConvert &#124;&#124; KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> <br> <code>mixed_input_utils.hpp，(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> |
| <a id="decision-0dcab58ac11c"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>mixed_input_utils.hpp，(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (ModeHasScales)</code> <br> <code>mixed_input_utils.hpp，(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> |
| <a id="decision-dc18fe069ae1"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>mixed_input_utils.hpp，(k_block == 0) / (KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales)</code> <br> <code>mixed_input_utils.hpp，(k_block == 0) / (KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> |
| <a id="decision-a540451f5498"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp，(KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero) / (KernelConversionMode != ConversionMode::DirectConvert)</code> |
| <a id="decision-19a9b5ad25b0"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp，(TensormapUpdateShapesStridesForAandScale) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero) / (KernelConversionMode != ConversionMode::DirectConvert)</code> |
| <a id="decision-6dace8e0645f"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp，(problem_shapes.is_host_problem_shape_available()) / i &lt; problem_shapes.groups() / (KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales)</code> |
| <a id="decision-0d4a9254605b"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp，(problem_shapes.is_host_problem_shape_available()) / i &lt; problem_shapes.groups() / (KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> |
| <a id="decision-eb22d2b501b1"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>sm90_mma_interleaved_tma_gmma_rs_warpspecialized_mixed_input.hpp，(kNumKIterationsPerWarpBLoad != 1) / (KernelConversionMode == ConversionMode::DirectConvert) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> |
| <a id="decision-36d4660350bd"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>sm90_mma_interleaved_tma_gmma_rs_warpspecialized_mixed_input.hpp，(kNumKIterationsPerWarpBLoad != 1) / (k_block % kNumKIterationsPerWarpBLoad == 0) / (KernelConversionMode == ConversionMode::DirectConvert) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> |
| <a id="decision-830da97360fc"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>sm90_mma_interleaved_tma_gmma_rs_warpspecialized_mixed_input.hpp，(lane_predicate) / (KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales)</code> <br> <code>sm90_mma_interleaved_tma_gmma_rs_warpspecialized_mixed_input.hpp，(lane_predicate) / (KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> |
| <a id="decision-ac25aa47aedc"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>〈x〉，(KernelConversionMode == ConversionMode::DirectConvert) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)；x 取 mixed_input_utils.hpp、sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp、sm90_mma_interleaved_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> |
| <a id="decision-34076f359c1b"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>〈x〉，(KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)；x 取 mixed_input_utils.hpp、sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp、sm90_mma_interleaved_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> |
| <a id="decision-414928f30bd4"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>〈x〉，(KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales)；x 取 mixed_input_utils.hpp、sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp、sm90_mma_interleaved_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> |
| <a id="decision-94faf145c537"></a><code>decltype(rank(acc_layout))::value == 3</code> | <code>flashinfer::mamba::checkpointing::convert_layout_acc_Aregs_sm80</code> |
| <a id="decision-ceb680356be2"></a><code>decltype(rank(get&lt;0&gt;(acc_layout)))::value == 2</code> | <code>flashinfer::mamba::checkpointing::convert_layout_acc_Aregs_sm80</code> |
| <a id="decision-c0851c43f1be"></a><code>decltype(size&lt;0, 0&gt;(acc_layout))::value == 2</code> | <code>flashinfer::mamba::checkpointing::convert_layout_acc_Aregs_sm80</code> |
| <a id="decision-963a230bc090"></a><code>decltype(size&lt;0, 1&gt;(acc_layout))::value == 2</code> | <code>flashinfer::mamba::checkpointing::convert_layout_acc_Aregs_sm80</code> |
| <a id="decision-073f25dae111"></a><code>dependent_false&lt;ActivationType&gt;</code> | <code>sm90_mma_interleaved_tma_gmma_rs_warpspecialized_mixed_input.hpp，(cute::sizeof_bits_v&lt;ActivationType&gt; == 8) / (cute::sizeof_bits_v&lt;ActivationType&gt; == 16)</code> |
| <a id="decision-c1fe48d9d44a"></a><code>dependent_false&lt;T&gt;</code> | <code>copy_traits_sm90_multimem.hpp，(cute::is_same_v&lt;T, cutlass::half_t&gt; &amp;&amp; N == 8) / (cute::is_same_v&lt;T, cutlass::bfloat16_t&gt; &amp;&amp; N == 8)</code> |
| <a id="decision-154e53544388"></a><code>dependent_false&lt;WeightType, ActivationType&gt;</code> | <code>sm90_mma_interleaved_tma_gmma_rs_warpspecialized_mixed_input.hpp，(cute::sizeof_bits_v&lt;WeightType&gt; == 4 &amp;&amp; cute::sizeof_bits_v&lt;ActivationType&gt; == 8) / (cute::sizeof_bits_v&lt;WeightType&gt; == 4 &amp;&amp; cute::sizeof_bits_v&lt;ActivationType&gt; == 16) / (cute::sizeof_bits_v&lt;WeightType&gt; == 8 &amp;&amp; cute::sizeof_bits_v&lt;ActivationType&gt; == 16)</code> |
| <a id="decision-de09a3ffdcc7"></a><code>dk_stride2 == 1</code> | <code>fmha_cutlass_bwd_sm100.cuh</code> |
| <a id="decision-b4771c2d001c"></a><code>do_stride2 == 1</code> | <code>fmha_cutlass_bwd_sm100.cuh</code> |
| <a id="decision-79c3a93cc5b8"></a><code>dq_stride2 == 1</code> | <code>fmha_cutlass_bwd_sm100.cuh</code> |
| <a id="decision-db8768c47d0c"></a><code>dv_stride2 == 1</code> | <code>fmha_cutlass_bwd_sm100.cuh</code> |
| <a id="decision-023759ac355e"></a><code>false</code> | <code>dense_decode.h，(!arch.is_sm90a())</code> <br> <code>sparse_decode.h，(arch.is_sm100f()) / (arch.is_sm90a())</code> <br> <code>sparse_fwd.h，(is_sm90a) / (is_sm100f)</code> |
| <a id="decision-d55d466df81b"></a><code>gemm0CtaTileNbTokens == gemm1CtaTileNbTokens</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1</code> <br> <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；(warpIdx.z == 0) / (warpIdx.z == 1)</code> |
| <a id="decision-ef4034655195"></a><code>grainsPerPaddedInputHead &lt;= warp_size</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；(wid &lt; nbMathWarps) / (wid &lt; nbMathWarps + MultiBlockSMem::nbIOWarps) / idxBlock &lt; nbSubSeq / (isHeadPadded)</code> |
| <a id="decision-78f7c37a836c"></a><code>handle</code> | <code>gds_mt_backend.cpp</code> |
| <a id="decision-4950eaf95b30"></a><code>inputSeqLen == 1</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1 &amp;&amp; USE_INPUT_KV &#124;&#124; ENABLE_PDL == 2 &amp;&amp; USE_INPUT_KV；(warpIdx.z == 0) / (warpIdx.z == 1) / (warpIdx.x &lt; nbQLdWarps) / (warpIdx.x == nbQLdWarps) / idxIter &lt; nbIters / (anyNewTokens)</code> |
| <a id="decision-5247970525ad"></a><code>input_state.dtype() == torch::kFloat32</code> | <code>kda_sm90.cu，(input_state_.has_value())</code> |
| <a id="decision-de422a57bb65"></a><code>is_rmem&lt;Engine&gt;::value</code> | <code>mma_traits_sm90_gmma.hpp，(is_same_v&lt;typename Engine::value_type, float&gt;)</code> |
| <a id="decision-dd12e5f9b45b"></a><code>is_rmem&lt;FrgTensorC&gt;::value</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-9bc1377b7cab"></a><code>is_sm90a &#124;&#124; is_sm100f</code> | <code>sparse_fwd.h</code> |
| <a id="decision-2525c7c39eb4"></a><code>is_static&lt;ClusterShape_MNK&gt;::value</code> | <code>sm90_gmma_builder_gated.inl</code> |
| <a id="decision-d1c5e158db93"></a><code>is_static&lt;Layout&gt;::value</code> | <code>mma_traits_sm90_gmma.hpp</code> |
| <a id="decision-c7e7929081a6"></a><code>is_static&lt;TileShape&gt;::value</code> | <code>sm70_gemm.hpp</code> |
| <a id="decision-c92afaffca88"></a><code>is_static&lt;TileShape_MNK&gt;::value</code> | <code>sm90_gmma_builder_gated.inl</code> |
| <a id="decision-b4517d427570"></a><code>k.dtype() == torch::kBFloat16</code> | <code>kda_sm90.cu</code> |
| <a id="decision-d0546815dd65"></a><code>kGemmType == GemmType::Normal &#124;&#124; kGemmType == GemmType::Batched &#124;&#124; kGemmType == GemmType::MGroupedContiguous &#124;&#124; kGemmType == GemmType::MGroupedContiguousWithPsumLayout &#124;&#124; kGemmType == GemmType::MGroupedContiguousWithZeroPadding &#124;&#124; kGemmType == GemmType::MGroupedMasked</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Scheduler</code> |
| <a id="decision-f41bd62a2a95"></a><code>kGranK % MMA_K == 0</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSFConfig</code> |
| <a id="decision-8145f08d5aae"></a><code>kNumMathWarps == 8</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledMMAConfig</code> |
| <a id="decision-e904d55e9c66"></a><code>kTileK % MMA_K == 0</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSFConfig</code> |
| <a id="decision-2b2354fa7d7b"></a><code>kTileM == 128</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSwapABR2GStoreConfig</code> <br> <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSwapABTmaStoreConfig</code> |
| <a id="decision-0e15177b0cd2"></a><code>kTileM &gt;= kNumMathWarpM * 16</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledMMAConfig</code> |
| <a id="decision-3e07e5c6a82b"></a><code>kTileN &gt;= 8 &amp;&amp; (kTileN % 8) == 0</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledMMAConfig</code> |
| <a id="decision-02fe70d66dee"></a><code>k_stride2 == 1</code> | <code>fmha_cutlass_bwd_sm100.cuh</code> |
| <a id="decision-5ba49d32528e"></a><code>ks_cpu&#91;i&#93; % 128 == 0</code> | <code>sm90_fp8_gemm_1d1d.hpp，i &lt; num_groups</code> |
| <a id="decision-58342a43aaba"></a><code>lanesPerRow &gt;= 1</code> | <code>flashinfer::mamba::selective_state_update_kernel_producer_consumer_horizontal 当 defined(FLASHINFER_MAMBA_ENABLE_SM90) ∧ (warp == consumerWarps)</code> |
| <a id="decision-08ad629fb529"></a><code>lse_stride0 == 1</code> | <code>fmha_cutlass_bwd_sm100.cuh</code> |
| <a id="decision-fac4ab6a8140"></a><code>mSM == kSM_100 &#124;&#124; mSM == kSM_103</code> | <code>fmhaRunner.cuh</code> |
| <a id="decision-66d19dd3dde4"></a><code>major_a == cute::UMMA::Major::K and major_b == cute::UMMA::Major::K</code> | <code>sm90_fp8_gemm_1d1d.hpp</code> |
| <a id="decision-9c31c927ce58"></a><code>major_a == cute::UMMA::Major::MN and major_b == cute::UMMA::Major::MN</code> | <code>sm100_bf16_gemm.hpp</code> |
| <a id="decision-4ba9ac27fd34"></a><code>make_coord(batch_idx, v_head_idx, seq_idx, qk_head_idx)</code> | <code>tile_scheduler.hpp</code> |
| <a id="decision-992269aebdb4"></a><code>mma_tile_m == epi_tile_m</code> | <code>sm90_epilogue_tma_warpspecialized.hpp</code> |
| <a id="decision-ea5d462b2cbe"></a><code>mma_tile_n % epi_tile_n == 0</code> | <code>sm90_epilogue_tma_warpspecialized.hpp</code> |
| <a id="decision-60da21ca8eab"></a><code>multiBlockMinNbTiles &gt;= multiBlockMinNbTilesPerCta * 2</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1</code> <br> <code>mla_sm120.cu，IS_MLA</code> |
| <a id="decision-724e30a3c0d0"></a><code>nbBuffers == SharedMem::nbKBuf &amp;&amp; nbBuffers == SharedMem::nbVBuf &amp;&amp; nbBuffers == SharedMem::nbXBuf</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1</code> |
| <a id="decision-b139ed69eb12"></a><code>nbWarps &gt;= MultiBlockSMem::nbBuf</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1</code> |
| <a id="decision-be93bea8ce43"></a><code>needInputCvt &#124;&#124; needCacheCvt &#124;&#124; mha::is_same_v&lt;InputElem, CacheElem&gt;</code> | <code>mha_sm90.cu，!(IS_MLA)</code> |
| <a id="decision-1d7ed7d7e460"></a><code>o_stride2 == 1</code> | <code>fmha_cutlass_bwd_sm100.cuh</code> |
| <a id="decision-cb7520627cd4"></a><code>output_state-&gt;dtype() == torch::kFloat32</code> | <code>kda_sm90.cu，(output_state.has_value())</code> |
| <a id="decision-63a40baf2cca"></a><code>params.num_blocks * params.num_heads</code> | <code>tile_scheduler.hpp</code> |
| <a id="decision-05c69b88a573"></a><code>q.dtype() == torch::kBFloat16</code> | <code>kda_sm90.cu</code> |
| <a id="decision-1dc991d69e05"></a><code>q_stride2 == 1</code> | <code>fmha_cutlass_bwd_sm100.cuh</code> |
| <a id="decision-f057c6a4e56c"></a><code>rank(sfatensor) &gt;= Int&lt;2&gt;{}</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSFConfig::thrfrg_SFA</code> |
| <a id="decision-75586ffb3e66"></a><code>rank(sfbtensor) &gt;= Int&lt;2&gt;{}</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSFConfig::thrfrg_SFB</code> |
| <a id="decision-5a1401a4c2a4"></a><code>rank(tensor) == Int&lt;3&gt;{}</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSFConfig::transform_fragment_for_qmma</code> |
| <a id="decision-7d21b029d441"></a><code>scheduler_metadata.dtype() == torch::kInt32</code> | <code>flash_api.cpp，(scheduler_needs_semaphore &#124;&#124; use_prepare_varlen) / (scheduler_metadata_.has_value())</code> |
| <a id="decision-ce44938a51e3"></a><code>seq_idx &gt;= 0 &amp;&amp; seq_idx &lt; params.num_seqs</code> | <code>tile_scheduler.hpp</code> |
| <a id="decision-500aa815144c"></a><code>sf.stride(-3) == sf.size(-2) * sf.size(-1</code> | <code>layout.hpp，(sm90_sfb_check) / (num_groups.has_value())</code> |
| <a id="decision-cfe3266e19a3"></a><code>size&lt;0&gt;(tRS_rAcc) % FragmentSize == 0</code> | <code>sm90_epilogue_tma_warpspecialized.hpp</code> |
| <a id="decision-e40fcf5668b7"></a><code>size&lt;1&gt;(tCaC) % size&lt;3&gt;(tDgC) == 0</code> | <code>sm70_epilogue_vectorized.hpp</code> |
| <a id="decision-5b95dab1a187"></a><code>size&lt;1&gt;(tCrA_mma) == size&lt;1&gt;(accum)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-aaa9f304f40d"></a><code>size&lt;1&gt;(tCsA) == size&lt;1&gt;(accum0)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp</code> |
| <a id="decision-6fa97be68e8d"></a><code>size&lt;1&gt;(tCsA) == size&lt;1&gt;(accum1)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp，(SwapAB)</code> |
| <a id="decision-21e9c5d798a7"></a><code>size&lt;1&gt;(tCsA) == size&lt;1&gt;(tCrA_copy_view)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-7310a1f7a3e9"></a><code>size&lt;1&gt;(tCsAux) == size&lt;1&gt;(accum1)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp，(SwapAB)</code> |
| <a id="decision-5f50b94c13bf"></a><code>size&lt;1&gt;(tCsAux) == size&lt;2&gt;(accum1)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp，(SwapAB)</code> |
| <a id="decision-cb60de28ec53"></a><code>size&lt;1&gt;(tCsB) == size&lt;2&gt;(accum)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-728919bd62cc"></a><code>size&lt;1&gt;(tCsB) == size&lt;2&gt;(accum0)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp</code> |
| <a id="decision-31c5c2ff8512"></a><code>size&lt;1&gt;(tCsB) == size&lt;2&gt;(accum1)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp，(SwapAB)</code> |
| <a id="decision-09ced9d2fc3d"></a><code>size&lt;2&gt;(shape(tensor)) == Int&lt;1&gt;{}</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledSFConfig::transform_fragment_for_qmma</code> |
| <a id="decision-1840c13440b6"></a><code>size&lt;2&gt;(tCaC) % size&lt;4&gt;(tDgC) == 0</code> | <code>sm70_epilogue_vectorized.hpp</code> |
| <a id="decision-32a0f8575671"></a><code>size&lt;2&gt;(tCsA) == size&lt;2&gt;(tCrA_copy_view)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-b1ef8390fd10"></a><code>size&lt;2&gt;(tCsA) == size&lt;2&gt;(tCsAux)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp，(SwapAB)</code> |
| <a id="decision-f4d2c79a4869"></a><code>size&lt;2&gt;(tCsA) == size&lt;2&gt;(tCsB)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-78143c460ef3"></a><code>size&lt;2&gt;(tCsB) == size&lt;2&gt;(tCsAux)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp，(SwapAB)</code> |
| <a id="decision-78857a17fba8"></a><code>size&lt;2&gt;(typename MMA_Atom::Shape_MNK{}) == 32</code> | <code>flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledMMAConfig</code> |
| <a id="decision-85bea5d53d3f"></a><code>size&lt;3&gt;(tCsA) == size&lt;3&gt;(tCsAux)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp，(SwapAB)</code> |
| <a id="decision-beaeb95626d7"></a><code>size&lt;3&gt;(tCsA) == size&lt;3&gt;(tCsB)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-43da769b7e3b"></a><code>size&lt;3&gt;(tCsB) == size&lt;3&gt;(tCsAux)</code> | <code>sm90_mma_gated_tma_gmma_ss_warpspecialized.hpp，(SwapAB)</code> |
| <a id="decision-874d1e038635"></a><code>sizeof(PackedVec) == sizeof(T) * CVT_FP4_ELTS_PER_THREAD</code> | <code>flashinfer::nvfp4_attention_sm120::scaled_fp4_quant_kernel</code> <br> <code>flashinfer::nvfp4_attention_sm120::scaled_fp4_quant_trans_kernel</code> |
| <a id="decision-c0e9cb76b455"></a><code>sizeof(T) == 128/8</code> | <code>sm90::decode::sparse_fp8::load_128b_from_gmem</code> |
| <a id="decision-7df8191bf37a"></a><code>sizeof(T) == 64/8</code> | <code>sm90::decode::sparse_fp8::load_64b_from_gmem</code> |
| <a id="decision-28aa2f6dc0fc"></a><code>sizeof...(TMs) == 2</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp，(KernelConversionMode == ConversionMode::DirectConvert)</code> |
| <a id="decision-68719ca6547c"></a><code>sizeof...(TMs) == 3</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp，(KernelConversionMode == ConversionMode::DirectConvert) / (KernelConversionMode == ConversionMode::ConvertAndScale)</code> |
| <a id="decision-29198a52be2e"></a><code>sizeof...(TMs) == 4</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp，(KernelConversionMode == ConversionMode::DirectConvert) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> |
| <a id="decision-9666a0b3030d"></a><code>sizeof...(Ts) == 2</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp，(KernelConversionMode == ConversionMode::DirectConvert)</code> |
| <a id="decision-5fd398560540"></a><code>sizeof...(Ts) == 3</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp，(KernelConversionMode == ConversionMode::DirectConvert) / (KernelConversionMode == ConversionMode::ConvertAndScale)</code> |
| <a id="decision-9c9572c36783"></a><code>sizeof...(Ts) == 4</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp，(KernelConversionMode == ConversionMode::DirectConvert) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> |
| <a id="decision-08f4607fe96a"></a><code>sm_version &lt; 90 &amp;&amp; "Invalid cutlass GEMM config"</code> | <code>cutlass_gemm_configs.h，、(is_tma_warp_specialized) / (tile_config_sm80 != flashinfer::gemm::CutlassTileConfig::ChooseWithHeuristic)</code> |
| <a id="decision-6a49e130bdc4"></a><code>smemSize &lt;= kSmemLimitBytes</code> | <code>mla_sm120.cu，IS_MLA</code> |
| <a id="decision-901838f57106"></a><code>specDecQLen * headGrpSize &lt;= 32</code> | <code>mha_sm90.cu，!(IS_MLA) &amp;&amp; defined(SPEC_Q_SEQ_LEN)</code> |
| <a id="decision-bda4ff7ad50d"></a><code>std::is_same&lt;T, half&gt;::value &#124;&#124; std::is_same&lt;T, nv_bfloat16&gt;::value</code> | <code>flashinfer::nvfp4_attention_sm120::scaled_fp4_quant_kernel</code> <br> <code>flashinfer::nvfp4_attention_sm120::scaled_fp4_quant_trans_kernel</code> |
| <a id="decision-8de806004698"></a><code>std::is_same&lt;typename PrefillParams::DTypeKV, typename DecodeParams::DTypeKV&gt;::value</code> | <code>flashinfer::BatchPODWithKVCacheTensorDispatched</code> <br> <code>flashinfer::PODWithKVCacheTensorDispatched</code> |
| <a id="decision-72dcb311f679"></a><code>std::is_same&lt;typename PrefillParams::DTypeO, typename DecodeParams::DTypeO&gt;::value</code> | <code>flashinfer::BatchPODWithKVCacheTensorDispatched</code> <br> <code>flashinfer::PODWithKVCacheTensorDispatched</code> |
| <a id="decision-6b95b056f6e9"></a><code>std::is_same&lt;typename PrefillParams::DTypeQ, typename DecodeParams::DTypeQ&gt;::value</code> | <code>flashinfer::BatchPODWithKVCacheTensorDispatched</code> <br> <code>flashinfer::PODWithKVCacheTensorDispatched</code> |
| <a id="decision-2bb8e3d5706e"></a><code>std::is_same_v&lt;DTypeQ, DTypeKV&gt;</code> | <code>BatchPrefillWithRaggedKVCacheSM90Run</code> <br> <code>batch_prefill_fp8_sm90.cu</code> <br> <code>single_prefill_with_kv_cache_sm90</code> |
| <a id="decision-ccf63f21cdb2"></a><code>std::is_same_v&lt;ElementSFA, cutlass::float_ue4m3_t&gt;</code> | <code>group_gemm_nvfp4_groupwise_sm120.cuh</code> |
| <a id="decision-7a59da88d15e"></a><code>std::is_same_v&lt;ElementSFB, cutlass::float_ue4m3_t&gt;</code> | <code>group_gemm_nvfp4_groupwise_sm120.cuh</code> |
| <a id="decision-b908d3cd5165"></a><code>stride&lt;0&gt;(typename TiledMma::BLayout{}) == 0 and size&lt;0&gt;(typename TiledMma::BLayout{}) == NumThreadsPerWarpGroup</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp</code> |
| <a id="decision-4d39a52a0150"></a><code>swizzleBytes == 128 &#124;&#124; swizzleBytes == 64 &#124;&#124; swizzleBytes == 32</code> | <code>mha_sm90.cu，!(IS_MLA)</code> |
| <a id="decision-4ba5bd9edd71"></a><code>typename TiledCopyS2R::TiledNumThr{} == size&lt;0&gt;(typename TiledMma::AtomLayoutC_TV{}</code> | <code>sm70_epilogue_vectorized.hpp</code> |
| <a id="decision-3faeccfccc81"></a><code>use_psum_layout</code> | <code>sm100_bf16_gemm.hpp，(expected_m_for_psum_layout)</code> |
| <a id="decision-fc142267b3b5"></a><code>v.dtype() == torch::kBFloat16</code> | <code>kda_sm90.cu</code> |
| <a id="decision-937fbf522f3b"></a><code>v_stride2 == 1</code> | <code>fmha_cutlass_bwd_sm100.cuh</code> |
| <a id="decision-38dd9e912daf"></a><code>{ .grid = grid, .num_seqs = problem_size.num_seqs, .num_v_heads = problem_size.num_v_heads, .heads_per_group = heads_per_group, }</code> | <code>tile_scheduler.hpp</code> |
| <a id="decision-48993dad5495"></a><code>{ .seq_idx = seq_idx, .qk_head_idx = qk_head_idx, .head_idx = head_idx, .tok_offset = s, .seq_len = seq_len, }</code> | <code>tile_scheduler.hpp</code> |
| <a id="decision-2a885095b1a5"></a><code>{128, kBlockN_64 ? 64 : 96, 8, sm86_or_89 ? 1 : 2, !kBlockN_64}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96) / (headdim &lt;= 128) / (headdim &lt;= 192)</code> |
| <a id="decision-0a3401111ae0"></a><code>{128, sm86_or_89 ? (append_kv ? 32 : (varlen_and_split &#124;&#124; is_local ? 48 : 64)) : (append_kv ? 48 : (varlen_and_split &#124;&#124; is_local ? 64 : 96)), 8, 1, sm86_or_89 &amp;&amp; !append_kv}</code> | <code>tile_size.h，(element_size == 2) / (headdim &lt;= 64) / (headdim &lt;= 96) / (headdim &lt;= 128) / (headdim &lt;= 192)</code> |
| <a id="decision-44abd596646b"></a><code>{args.work_indptr, args.qo_tile_indices, args.qo_head_indices, args.batch_indices, hw_info.sm_count}</code> | <code>fmha_tile_scheduler.hpp</code> |

固定源码示例。[config.hpp L125-L126](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/config.hpp#L125-L126) · [flash_api.cpp L1010](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/flash_api.cpp#L1010)

### 生产者、消费者与完成

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-81a6384a02cf"></a><code>!(is_start &amp;&amp; need_fence)</code> | <code>vllm::multi_gpu_barrier</code> |
| <a id="decision-c331d416a7a9"></a><code>Br &gt;= Bc</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> |
| <a id="decision-bc4d82c973a1"></a><code>Br &gt;= Bc</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-2c4d7c52b89c"></a><code>INTER_NODE_G2S_GROUP::warp_size() == NUM_OF_DATA_PIPELINE_PER_BLOCK</code> | <code>hybrid_ep::hybrid_ep::combine</code> |
| <a id="decision-9718fc30e04c"></a><code>INTER_NODE_RED_GROUP::warp_size() % NUM_OF_DATA_PIPELINE_PER_BLOCK == 0</code> | <code>hybrid_ep::inter_node_red_warp_group_device_function</code> |
| <a id="decision-748007485b4c"></a><code>NUM_OF_IN_FLIGHT_S2G &lt; STAGES_PER_PIPELINE</code> | <code>hybrid_ep::S2G_warp_group_device_function</code> |
| <a id="decision-abf9b7c943a4"></a><code>NUM_OF_STAGES % NUM_PIPELINES == 0</code> | <code>hybrid_ep::__launch_bounds__</code> |
| <a id="decision-cdcb0b7a2cf2"></a><code>NUM_OF_STAGES_G2S % INTER_NODE_G2S_GROUP::warp_size() == 0</code> | <code>hybrid_ep.cuh</code> |
| <a id="decision-9e3fdebd0fda"></a><code>NUM_OF_STAGES_G2S % NUM_OF_DATA_PIPELINE_PER_BLOCK == 0</code> | <code>hybrid_ep::inter_node_red_warp_group_device_function</code> |
| <a id="decision-84d441e31fef"></a><code>NUM_OF_STAGES_S2G % NUM_OF_DATA_PIPELINE_PER_BLOCK == 0</code> | <code>hybrid_ep::inter_node_red_warp_group_device_function</code> |
| <a id="decision-042198455052"></a><code>PipelineConfig::PACKET_SIZE_IN_U64 * PipelineConfig::PACKET_PER_STEP * STEP_DEPTH &lt;= FIFO_SIZE_IN_U64</code> | <code>flashinfer::trtllm_alltoall::moe_prepare::allToAllMetadata 当 (topK % 4 == 0)</code> |
| <a id="decision-a95d028e9cf6"></a><code>block_size_y == 1</code> | <code>flashinfer::mixed_comm::allreduce_opt_waits_multi</code> <br> <code>flashinfer::mixed_comm::allreduce_opt_waits_single</code> <br> <code>flashinfer::mixed_comm::fused_allreduce_allgather_opt_waits_multi 当 (local_dp_size == 1)</code> <br> <code>flashinfer::mixed_comm::fused_reducescatter_allreduce_opt_waits_multi 当 (local_dp_size == 1)</code> |
| <a id="decision-53039d8020e8"></a><code>data.mPtrExpertCounts != nullptr</code> | <code>trtllm_fused_moe_routing_common.cu，(useDynBlock) / (useStaticBlock) / (useSingleCluster) / (useCoop)</code> |
| <a id="decision-9d48e9bb29f0"></a><code>is_opt_bytes2_mode(mode)</code> | <code>mixed_comm_decl.cuh，(is_opt_waits_mode(mode)) / (is_opt_bytes1_mode(mode))</code> |
| <a id="decision-f1a3170ea7ae"></a><code>is_opt_bytes2_mode(mode) &amp;&amp; args.use_inter</code> | <code>flashinfer::mixed_comm::〈x〉 当 (is_opt_waits_mode(mode)) / (is_opt_bytes1_mode(mode))；x 取 allreduce_kernel、fused_allreduce_allgather_kernel、fused_reducescatter_allreduce_kernel</code> |
| <a id="decision-023bb0e7d8d2"></a><code>is_opt_waits_mode(mode) &amp;&amp; !args.use_inter</code> | <code>flashinfer::mixed_comm::allreduce_opt_waits_single</code> <br> <code>flashinfer::mixed_comm::fused_allreduce_allgather_opt_waits_single</code> <br> <code>flashinfer::mixed_comm::fused_reducescatter_allreduce_opt_waits_single</code> |
| <a id="decision-ee93ff1ab223"></a><code>is_opt_waits_mode(mode) &amp;&amp; args.use_inter</code> | <code>flashinfer::mixed_comm::allreduce_opt_waits_multi</code> <br> <code>flashinfer::mixed_comm::fused_allreduce_allgather_opt_waits_multi</code> <br> <code>flashinfer::mixed_comm::fused_reducescatter_allreduce_opt_waits_multi</code> |
| <a id="decision-6ab1d5658b30"></a><code>kHeadDim % kElemsPerThread == 0</code> | <code>ffpa_attn_splitkv_decode_stage1_template</code> |
| <a id="decision-ce815378ba5b"></a><code>kHeadDim % kVecF32 == 0</code> | <code>ffpa_attn_splitkv_decode_stage1_template 当 global_k &lt; split_end</code> <br> <code>ffpa_attn_splitkv_decode_stage2_template</code> |
| <a id="decision-0e95020405a6"></a><code>kHeadDim % kVecO == 0</code> | <code>ffpa_attn_splitkv_decode_stage2_template</code> |
| <a id="decision-a70d7e3b9412"></a><code>kHeadDim % kVecRow == 0</code> | <code>ffpa_attn_splitkv_decode_stage1_template</code> |
| <a id="decision-730c7a77eac7"></a><code>kIsVCanLoadIn128b &#124;&#124; kIsVCanLoadIn64b</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> |
| <a id="decision-091b63cb92a8"></a><code>kItemsPerLane &lt;= 4</code> | <code>hpc::sampler::fused_sampler_kernels::stage2_kernel</code> |
| <a id="decision-3ab8b74c8a7b"></a><code>kMmaAtomM == 16 &amp;&amp; kMmaAtomN == 8 &amp;&amp; kMmaAtomK == 16</code> | <code>flash_attn_mma_stages_split_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> |
| <a id="decision-a3919708211b"></a><code>kMmaAtomM == 16 &amp;&amp; kMmaAtomN == 8 &amp;&amp; kMmaAtomK == 16</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> |
| <a id="decision-3d21a81d1993"></a><code>kMmaAtomM == 16 &amp;&amp; kMmaAtomN == 8 &amp;&amp; kMmaAtomK == 16</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-70cd789ddf19"></a><code>kMmaTileSeqLenP &lt;= 16 &amp;&amp; kMmaTileHeadDimV == 1</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> |
| <a id="decision-a37bcb3ee95e"></a><code>kMmaTileSeqLenP &lt;= 8 &amp;&amp; kMmaTileHeadDimV == 1</code> | <code>flash_attn_mma_stages_split_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> |
| <a id="decision-aa3ad8669b34"></a><code>kMmaTileSeqLenP &lt;= 8 &amp;&amp; kMmaTileHeadDimV == 1</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-aea45b0719f0"></a><code>kMmaTileSeqLenP == 2 &amp;&amp; kMmaTileHeadDimV == 4</code> | <code>flash_attn_mma_stages_split_kv_kernel</code> |
| <a id="decision-8e9c5a36243e"></a><code>kMmaTileSeqLenQ &lt;= 16 &amp;&amp; kMmaTileSeqLenK == 1</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> |
| <a id="decision-aada9c816407"></a><code>kMmaTileSeqLenQ &lt;= 8 &amp;&amp; kMmaTileSeqLenK == 1</code> | <code>flash_attn_mma_stages_split_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> |
| <a id="decision-7baee746bf8b"></a><code>kMmaTileSeqLenQ &lt;= 8 &amp;&amp; kMmaTileSeqLenK == 1</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-d1d055ccd546"></a><code>kMmaTileSeqLenQ == 2 &amp;&amp; kMmaTileSeqLenK == 4</code> | <code>flash_attn_mma_stages_split_kv_kernel</code> |
| <a id="decision-00aba47e2d0b"></a><code>kNumThreads / kHeadDim == 2</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> |
| <a id="decision-aacc050039ca"></a><code>kOStorageAccFloat32 == 0 &#124;&#124; kOStorageAccFloat32 == 1</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> |
| <a id="decision-44131eca445a"></a><code>kOStorageAccFloat32 == 0 &#124;&#124; kOStorageAccFloat32 == 1</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-7c8873a25931"></a><code>kPad &gt;= 0 &amp;&amp; kPad % 8 == 0</code> | <code>flash_attn_mma_stages_split_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_kernel</code> |
| <a id="decision-135032624a6e"></a><code>kPadK &gt;= 0 &amp;&amp; kPadK % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> |
| <a id="decision-07ec4bfccf8c"></a><code>kPadK &gt;= 0 &amp;&amp; kPadK % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-ec2dba187957"></a><code>kPadQ &gt;= 0 &amp;&amp; kPadQ % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> |
| <a id="decision-5259a031abcd"></a><code>kPadQ &gt;= 0 &amp;&amp; kPadQ % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-1b92a59767fa"></a><code>kPadV &gt;= 0 &amp;&amp; kPadV % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> |
| <a id="decision-3a9d94227226"></a><code>kPadV &gt;= 0 &amp;&amp; kPadV % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-0319cdc31e2f"></a><code>kStage % kWarpGroupN == 0</code> | <code>smallm_fp8_qkpertoken_perhead_vperhead_dim128_static.cu</code> |
| <a id="decision-993e2e6444b7"></a><code>kStage &lt; 3 &amp;&amp; kStage &gt; 0</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> |
| <a id="decision-e72491204f18"></a><code>kStage &lt; 3 &amp;&amp; kStage &gt; 0</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-e7316b96043c"></a><code>kStage &gt; 0 &amp;&amp; kStage &lt; 3</code> | <code>flash_attn_mma_stages_split_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_kernel</code> |
| <a id="decision-d54eceaf7660"></a><code>kStagePV &lt; 5 &amp;&amp; kStagePV &gt; 0</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-976c2fa7bdd0"></a><code>kStageQK &lt; 5 &amp;&amp; kStageQK &gt; 0</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-248eaa23779f"></a><code>kStageQK == 1 &amp;&amp; kStagePV == 1</code> | <code>ffpa_attn_fwd.cuh</code> |
| <a id="decision-2db675749bdb"></a><code>kWarpTileSeqLenP == 1</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> |
| <a id="decision-99a49193393a"></a><code>kWarpTileSeqLenP == 1</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-26c0c3844eec"></a><code>kWarpTileSeqLenP == 1</code> | <code>〈x〉 当 tile_K_seqlen &lt; Tc / tile_V_Bc &lt; (Bc / kMmaAtomK)；x 取 flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel、flash_attn_mma_stages_split_q_tiling_qk_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> |
| <a id="decision-3993e5d2640e"></a><code>kWarpTileSeqLenP == 1</code> | <code>〈x〉 当 tile_K_seqlen &lt; Tc；x 取 flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel、flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel、flash_attn_mma_stages_split_q_tiling_qk_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel、flash_attn_mma_stages_split_q_tiling_qkv_kernel、flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel、flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-7846dbe3aebe"></a><code>kWarpTileSeqLenP == 1 &amp;&amp; kWarpTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV))</code> | <code>flash_attn_mma_stages_split_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> |
| <a id="decision-24c86e6c6ab4"></a><code>kWarpTileSeqLenP == 1 &amp;&amp; kWarpTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV))</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> |
| <a id="decision-510ce8d8f4bd"></a><code>kWarpTileSeqLenP == 1 &amp;&amp; kWarpTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV))</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-90a6a258f9b6"></a><code>kWarpTileSeqLenP == 2 &amp;&amp; kWarpTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV))</code> | <code>flash_attn_mma_stages_split_kv_kernel</code> |
| <a id="decision-60b217bed3e7"></a><code>kWarpTileSeqLenQ == 1</code> | <code>〈x〉 当 tile_K_seqlen &lt; Tc / tile_K_d &lt; (kHeadDim / kMmaAtomK)；x 取 flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel、flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel、flash_attn_mma_stages_split_q_tiling_qk_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel、flash_attn_mma_stages_split_q_tiling_qkv_kernel、flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel、flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-49bb0f7090d9"></a><code>kWarpTileSeqLenQ == 1</code> | <code>〈x〉 当 tile_K_seqlen &lt; Tc；x 取 flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel、flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel、flash_attn_mma_stages_split_q_tiling_qk_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel、flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel、flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel、flash_attn_mma_stages_split_q_tiling_qkv_kernel、flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel、flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-269ddea3c18f"></a><code>kWarpTileSeqLenQ == 1 &amp;&amp; kWarpTileSeqLenK &lt;= 16</code> | <code>flash_attn_mma_stages_split_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_kernel</code> |
| <a id="decision-f7fc0aac527a"></a><code>kWarpTileSeqLenQ == 1 &amp;&amp; kWarpTileSeqLenK &lt;= 16</code> | <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_acc_f32_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_tiling_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-7d883255068d"></a><code>kWarpTileSeqLenQ == 1 &amp;&amp; kWarpTileSeqLenK &lt;= 32</code> | <code>flash_attn_mma_stages_split_q_tiling_qk_swizzle_qkv_kernel</code> |
| <a id="decision-788f82912387"></a><code>kWarpTileSeqLenQ == 2 &amp;&amp; kWarpTileSeqLenK == 2</code> | <code>flash_attn_mma_stages_split_kv_kernel</code> |
| <a id="decision-0db51ce97c40"></a><code>kWarpTileSeqLenQ &gt;= 2</code> | <code>flash_attn_mma_stages_split_kv_kernel 当 i &lt; kWarpTileSeqLenP / j &lt; kWarpTileHeadDimV</code> |
| <a id="decision-fbc9102b3b99"></a><code>offsetof(struct ncclDevComm_v22902, lsaBarrier) == 120</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-2d36590b2701"></a><code>offsetof(struct ncclDevComm_v22902, railGinBarrier) == 128</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-a53516895bff"></a><code>scope == Scope::CGA</code> | <code>MBarrier::arrive 当 else of (!USE_CUSTOM_BARRIER) &amp;&amp; __CUDA_ARCH__ &gt;= 900 ∧ (scope == Scope::CTA)</code> <br> <code>MBarrier::arrive_tx 当 else of (!USE_CUSTOM_BARRIER) &amp;&amp; __CUDA_ARCH__ &gt;= 900 ∧ (arriveCount == 1) / (scope == Scope::CTA)</code> |
| <a id="decision-79c7876103d7"></a><code>scope == Scope::CTA &amp;&amp; order == ArriveOrder::RELEASE</code> | <code>MBarrier::arrive 当 else of (!USE_CUSTOM_BARRIER) &amp;&amp; else of (__CUDA_ARCH__ &gt;= 900)</code> |
| <a id="decision-e16b32bf69d9"></a><code>std::regex_search(output, match, std::regex(R"(release (\d+\.\d+))"</code> | <code>compiler.hpp</code> |
| <a id="decision-d9d99f8b2237"></a><code>true</code> | <code>ln_fwd_silu_kernel.cuh，LN_USE_CLUSTER &amp;&amp; else of ((__CUDA_ARCH__ &gt;= 900) &amp;&amp; (CUDART_VERSION &gt;= 12080))；(CTAS_PER_ROW &gt; 1)</code> <br> <code>ln_silu_headers.cuh，else of ((__CUDA_ARCH__ &gt;= 900) &amp;&amp; (CUDART_VERSION &gt;= 12080))；(USE_CLUSTER)</code> |
| <a id="decision-6f7468158f4b"></a><code>typedef void (NVTX_API * nvtxDomainSyncUserAcquireFailed_impl_fntype)(nvtxSyncUser_t handle)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-c3cd34761458"></a><code>typedef void (NVTX_API * nvtxDomainSyncUserAcquireStart_impl_fntype)(nvtxSyncUser_t handle)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-9f9126dbe4b4"></a><code>typedef void (NVTX_API * nvtxDomainSyncUserAcquireSuccess_impl_fntype)(nvtxSyncUser_t handle)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-ea9f8e903774"></a><code>typedef void (NVTX_API * nvtxNameCuStreamA_fakeimpl_fntype)(nvtx_CUstream stream, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-6f031fcd99bf"></a><code>typedef void (NVTX_API * nvtxNameCuStreamW_fakeimpl_fntype)(nvtx_CUstream stream, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-0756e7bf0c35"></a><code>typedef void (NVTX_API * nvtxNameCudaStreamA_fakeimpl_fntype)(nvtx_cudaStream_t stream, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-daa1b4ecf728"></a><code>typedef void (NVTX_API * nvtxNameCudaStreamA_impl_fntype)(cudaStream_t stream, const char* name)</code> | <code>nvtxImplCudaRt_v3.h</code> |
| <a id="decision-db749d00e5d0"></a><code>typedef void (NVTX_API * nvtxNameCudaStreamW_fakeimpl_fntype)(nvtx_cudaStream_t stream, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-e938ac8e3db5"></a><code>typedef void (NVTX_API * nvtxNameCudaStreamW_impl_fntype)(cudaStream_t stream, const wchar_t* name)</code> | <code>nvtxImplCudaRt_v3.h</code> |
| <a id="decision-77aec29a8245"></a><code>typedef void* nvtx_CUstream</code> | <code>nvtxTypes.h</code> |
| <a id="decision-00f6e169cba3"></a><code>typedef void* nvtx_cudaStream_t</code> | <code>nvtxTypes.h</code> |
| <a id="decision-b6d078bca714"></a><code>using transac_bar_t = cutlass::arch::ClusterTransactionBarrier</code> | <code>defines.h</code> |

固定源码示例。[hybrid_ep.cuh L1284](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L1284) · [hybrid_ep.cuh L2454](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L2454)

### 返回值、状态与作用域

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-1644cd9169d2"></a><code>!(Clear_OOB_MN &amp;&amp; !Clear_OOB_K)</code> | <code>utils.h</code> |
| <a id="decision-87b02cc76f6f"></a><code>!(Is_causal &amp;&amp; Is_local)</code> | <code>FLASH_NAMESPACE::DEFINE_FLASH_BACKWARD_KERNEL 当 defined(ARCH_SUPPORTS_FLASH)</code> <br> <code>FLASH_NAMESPACE::DEFINE_FLASH_FORWARD_KERNEL 当 defined(ARCH_SUPPORTS_FLASH)</code> |
| <a id="decision-d9f3826da7c0"></a><code>!(dst_state_batch_indices.has_value() &amp;&amp; intermediate_states_buffer.has_value())</code> | <code>selective_state_update.cu</code> |
| <a id="decision-b55bc0b46ab6"></a><code>!IsFP4 &#124;&#124; IsBlackwell</code> | <code>moe_gemm_tma_ws_launcher.inl</code> |
| <a id="decision-2ed0e7c013a2"></a><code>!Kernel_traits::Is_Q_in_regs</code> | <code>FLASH_NAMESPACE::run_flash_splitkv_fwd</code> |
| <a id="decision-1a6df97aa493"></a><code>!cubin.empty() &#124;&#124; isPathValid(path_</code> | <code>runtime.cuh</code> |
| <a id="decision-234af0a03f2e"></a><code>!kTransposed</code> | <code>moe_cutlass_kernel.h</code> |
| <a id="decision-0f45e832aabd"></a><code>!mPassingConfigs.empty()</code> | <code>trtllm_fused_moe_runner.cu</code> |
| <a id="decision-fa96b8d926b3"></a><code>!paged_KV &#124;&#124; page_block_size % 128 == 0</code> | <code>mha_fwd_kvcache.cpp</code> |
| <a id="decision-6436145989dd"></a><code>!paged_KV &#124;&#124; page_block_size % 256 == 0</code> | <code>flash_api.cpp</code> |
| <a id="decision-027006a507c3"></a><code>!params.pack_gqa &#124;&#124; params.arch &lt; 90 &#124;&#124; (params.page_table &amp;&amp; !params.pagedkv_tma) &#124;&#124; params.num_splits &gt; 1</code> | <code>flash_api.cpp，defined(FLASHATTENTION_DISABLE_PACKGQA)</code> |
| <a id="decision-5f94a0019a99"></a><code>!validConfigIndices.empty()</code> | <code>trtllm_batched_gemm_runner.cu</code> |
| <a id="decision-0b4ed89029aa"></a><code>#define KU_CHECK_CONTIGUOUS(tensor) TORCH_CHECK(ku::_check_optional_tensor(tensor, &#91;&#93;(const at::Tensor&amp; t) { return t.is_contiguous(); }), #tensor " must be contiguous")</code> | <code>torch_tensors.h</code> |
| <a id="decision-afe929f01e8f"></a><code>#define KU_CHECK_DEVICE(tensor) TORCH_CHECK(ku::_check_optional_tensor(tensor, &#91;&#93;(const at::Tensor&amp; t) { return t.is_cuda(); }), #tensor " must be on CUDA")</code> | <code>torch_tensors.h</code> |
| <a id="decision-3b0bc2758c4a"></a><code>&amp;NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).etblCallbacks</code> | <code>nvtxImpl.h，(exportTableId)</code> |
| <a id="decision-111412881098"></a><code>&amp;NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).etblVersionInfo</code> | <code>nvtxImpl.h，(exportTableId)</code> |
| <a id="decision-7bde3766aa12"></a><code>(3072 / 2) % block_size == 0</code> | <code>fused_dit_layernorm.cuh</code> |
| <a id="decision-fc59cc3a3106"></a><code>(StaticH % kVecWidth) == 0</code> | <code>flashinfer::mhc::launch_vec_plan 当 (StaticH != 0)</code> |
| <a id="decision-4ff2161cea2b"></a><code>(a % b != 0) ? (a / b + 1) : (a / b)</code> | <code>utils.cuh</code> |
| <a id="decision-c1584906fa3b"></a><code>(a + b - 1) / b</code> | <code>host.h</code> |
| <a id="decision-6671c7fa8d11"></a><code>(a + b - 1) / b * b</code> | <code>host.h</code> |
| <a id="decision-2df20efb68fc"></a><code>(block_size == 32 &#124;&#124; block_size == 64)</code> | <code>entry.cc</code> |
| <a id="decision-4fde2fa2a918"></a><code>(char*)ring-&gt;entries + idx * ring-&gt;entrySize</code> | <code>inspector_ring.h</code> |
| <a id="decision-1608db30ba88"></a><code>(cq != nullptr &amp;&amp; endpoint != nullptr &amp;&amp; domain != nullptr)</code> | <code>libfabric_rail.cpp</code> |
| <a id="decision-01917721a4f0"></a><code>(device_id &lt; num_nvidia_accel) ? FI_HMEM_CUDA : FI_HMEM_NEURON</code> | <code>libfabric_topology.h</code> |
| <a id="decision-6f3cd5fb8c8d"></a><code>(kPersistQg2s &amp; kPersistQs2r) == 0</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> |
| <a id="decision-cb223652f261"></a><code>(kRegPipeKV &amp; kPersistVs2r) == 0</code> | <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-a05f060f5594"></a><code>(major &gt; 12 or (major == 12 and minor &gt;= 3)) and "NVCC version should be &gt;= 12.3"</code> | <code>compiler.hpp</code> |
| <a id="decision-b2e4941f7918"></a><code>(major &gt; 12 or (major == 12 and minor &gt;= 3)) and "NVRTC version should be &gt;= 12.3"</code> | <code>compiler.hpp</code> |
| <a id="decision-9a7a648ef126"></a><code>(start == std::string::npos &#124;&#124; end == std::string::npos) ? "" : str.substr(start, end - start + 1)</code> | <code>envUtils.cpp</code> |
| <a id="decision-7a6eb70921f1"></a><code>(type_key &lt;&lt; 32) &#124; hidden_size</code> | <code>ln.h</code> |
| <a id="decision-6df4afd392e8"></a><code>(x + y - 1) / y</code> | <code>math.cuh</code> |
| <a id="decision-ecd505976375"></a><code>*outQp != NULL</code> | <code>common.h</code> |
| <a id="decision-eec782cb6e57"></a><code>*rails_&#91;rail_id&#93;</code> | <code>libfabric_rail_manager.h</code> |
| <a id="decision-ffb78918efe1"></a><code>-1</code> | <code>lora.cpp</code> |
| <a id="decision-947b7aa8b8c1"></a><code>BLOCK_SIZE % 32 == 0</code> | <code>flashinfer::sampling::FilteredTopKUnifiedKernel</code> |
| <a id="decision-663dc6996cb4"></a><code>Br == Bc</code> | <code>launch_ffpa_attn_fwd_template</code> |
| <a id="decision-a4dfed519aab"></a><code>CACHE_ELEM_ENUM != 0</code> | <code>defines.h，LOW_PREC_OUTPUT</code> |
| <a id="decision-29e91d44067d"></a><code>CACHE_HINT == CacheHint::EVICT_FIRST &#124;&#124; CACHE_HINT == CacheHint::EVICT_NORMAL &#124;&#124; CACHE_HINT == CacheHint::EVICT_LAST</code> | <code>kerutils::create_simple_cache_policy 当 (CACHE_HINT == CacheHint::EVICT_FIRST) / (CACHE_HINT == CacheHint::EVICT_NORMAL) / (CACHE_HINT == CacheHint::EVICT_LAST)</code> |
| <a id="decision-6344b58de64a"></a><code>CTAS_PER_ROW &lt;= 32</code> | <code>layer_norm::Reducer::allreduce</code> <br> <code>layer_norm::Stats::compute</code> |
| <a id="decision-375aae43a80c"></a><code>CTAS_PER_ROW == 1</code> | <code>layer_norm::ln_fwd_kernel 当 row &lt; params.rows</code> <br> <code>layer_norm::ln_parallel_residual_fwd_kernel 当 row &lt; params.rows</code> |
| <a id="decision-62b847613fd7"></a><code>DSTATE % INPUT_PACK == 0</code> | <code>flashinfer::mamba::mtp::load_simple</code> |
| <a id="decision-5e1c7a859020"></a><code>DSTATE % N_PER_PASS == 0</code> | <code>flashinfer::mamba::checkpointing::replay_state_mma</code> |
| <a id="decision-44d3539bd2ce"></a><code>DSTATE % STATE_PACK == 0</code> | <code>flashinfer::mamba::mtp::load_simple</code> |
| <a id="decision-b25425fd48b8"></a><code>DSTATE % lanesPerRow == 0</code> | <code>flashinfer::mamba::mtp::role_update_state_horizontal</code> <br> <code>flashinfer::mamba::mtp::update_state_async_horizontal</code> <br> <code>flashinfer::mamba::mtp::update_state_simple</code> |
| <a id="decision-fc325b186835"></a><code>D_PER_CTA % 16 == 0</code> | <code>flashinfer::mamba::checkpointing::replay_state_mma</code> |
| <a id="decision-7e231a6ffb1a"></a><code>D_PER_CTA == 64</code> | <code>flashinfer::mamba::checkpointing::〈x〉；x 取 add_init_out_8bit、checkpointing_ssu_kernel_8bit、compute_no_write_output_8bit、compute_output_8bit、encode_state_replay_8bit、replay_state_mma_8bit_chain</code> |
| <a id="decision-d71fc7cfbaae"></a><code>D_PER_CTA &gt;= 16</code> | <code>flashinfer::mamba::checkpointing::replay_state_mma</code> |
| <a id="decision-c75e02de4323"></a><code>D_PER_CTA &gt;= 32</code> | <code>flashinfer::mamba::checkpointing::checkpointing_ssu_kernel</code> |
| <a id="decision-1ba0a27cd6d9"></a><code>FUSION == EpilogueFusion::NONE &#124;&#124; FUSION == EpilogueFusion::FINALIZE, \ "Unimplemented fusion provided to TMA WS MoE gemm launcher"</code> | <code>moe_gemm_tma_ws_launcher.inl</code> |
| <a id="decision-32e6a7d225d7"></a><code>Gemm0Acc::size == 1 &#124;&#124; Gemm0Acc::size % 2 == 0</code> | <code>storeGemm0AccToShm 当 !(IS_MLA) &amp;&amp; SWAP_AB &amp;&amp; CACHE_ELEM_ENUM == 0</code> |
| <a id="decision-8e48d6c87b5b"></a><code>HEADS_PER_GROUP % HEADS_PER_CTA == 0</code> | <code>flashinfer::mamba::mtp::selective_state_update_kernel_horizontal_mtp</code> |
| <a id="decision-0f0c5f7c7e72"></a><code>K &gt; 0</code> | <code>moe::dev::routing::topk::reduceTopK</code> <br> <code>tensorrt_llm::kernels::reduce_topk::reduceTopK</code> <br> <code>tensorrt_llm::kernels::reduce_topk::reduceTopKFunc</code> |
| <a id="decision-974ad7102f54"></a><code>KT::kUseTmaStore</code> | <code>utils.cuh</code> |
| <a id="decision-ff84fc2fb233"></a><code>KVCacheTraits&lt;ModelType::DSV3_2&gt;::D_ROPE == D_ROPE</code> | <code>kv_cache_traits.cuh</code> |
| <a id="decision-5859e5cd5d45"></a><code>KVCacheTraits&lt;ModelType::DSV3_2&gt;::D_V == D_V</code> | <code>kv_cache_traits.cuh</code> |
| <a id="decision-4e62169905a1"></a><code>KVCacheTraits&lt;ModelType::DSV4&gt;::D_ROPE == D_ROPE</code> | <code>kv_cache_traits.cuh</code> |
| <a id="decision-b2e0d25794e1"></a><code>KVCacheTraits&lt;ModelType::DSV4&gt;::D_V == D_V</code> | <code>kv_cache_traits.cuh</code> |
| <a id="decision-c78f3c6e1e65"></a><code>KVCacheTraits&lt;ModelType::GLM_NSA&gt;::D_ROPE == D_ROPE</code> | <code>kv_cache_traits.cuh</code> |
| <a id="decision-10346d5346ed"></a><code>KVCacheTraits&lt;ModelType::GLM_NSA&gt;::D_V == D_V</code> | <code>kv_cache_traits.cuh</code> |
| <a id="decision-9a5354ad306a"></a><code>Log_max_splits &gt;= 1</code> | <code>FLASH_NAMESPACE::DEFINE_FLASH_FORWARD_KERNEL</code> |
| <a id="decision-6485f40256a8"></a><code>MAX_WINDOW &lt;= MMA_prop::K_BIG</code> | <code>flashinfer::mamba::checkpointing::checkpointing_ssu_kernel</code> <br> <code>flashinfer::mamba::checkpointing::checkpointing_ssu_kernel_8bit</code> |
| <a id="decision-dbbdef08aed3"></a><code>MMA_prop::K_BIG == 16</code> | <code>flashinfer::mamba::checkpointing::replay_state_mma_8bit_chain</code> |
| <a id="decision-6c7e186d1290"></a><code>MT == ModelType::DSV4</code> | <code>decode_dsv4_kernel.cuh</code> |
| <a id="decision-cf5c7082d879"></a><code>M_slice &lt; MMA_M</code> | <code>utils.h，(M_slice &gt;= 0)</code> |
| <a id="decision-169676325481"></a><code>MultimemSrcs &lt;= MinSrcs &amp;&amp; MultimemDsts &lt;= MinDsts</code> | <code>reduceCopy</code> |
| <a id="decision-228b9b99f0f8"></a><code>N &lt; 5</code> | <code>tensorrt_llm::kernels::reduce_topk::reduceTopKFunc</code> |
| <a id="decision-700b42851fcc"></a><code>N &lt;= 16</code> | <code>tensorrt_llm::kernels::reduce_topk::reduceTopK</code> |
| <a id="decision-af71a80b9efc"></a><code>N &lt;= 4 &#124;&#124; N % 4 == 0</code> | <code>tensorrt_llm::kernels::reduce_topk::reduceTopK</code> |
| <a id="decision-4cb03865f211"></a><code>N &lt;= 64</code> | <code>moe::dev::routing::topk::reduceTopK</code> |
| <a id="decision-76e586641f39"></a><code>N == 1</code> | <code>flashinfer::fused_rope_detail::packed_as</code> |
| <a id="decision-a30782f9a453"></a><code>N &gt; 0</code> | <code>moe::dev::routing::topk::reduceTopK</code> <br> <code>tensorrt_llm::kernels::reduce_topk::reduceTopK</code> <br> <code>tensorrt_llm::kernels::reduce_topk::reduceTopKFunc</code> |
| <a id="decision-e7a16fb1ba8b"></a><code>N &gt; 0 &amp;&amp; N &lt;= 64</code> | <code>moe::dev::routing::topk::Sort</code> |
| <a id="decision-8999da86bd69"></a><code>NPREDICTED &lt;= MAX_WINDOW</code> | <code>flashinfer::mamba::checkpointing::checkpointing_ssu_kernel</code> <br> <code>flashinfer::mamba::checkpointing::checkpointing_ssu_kernel_8bit</code> |
| <a id="decision-a22aa95b11bc"></a><code>NUM_HEADS % MG_HEADS_PER_CTA == 0</code> | <code>prefill_mg_impl</code> |
| <a id="decision-19e1401c0a5e"></a><code>NUM_LSA_TEAMS &lt;= 33</code> | <code>hybrid_ep.cuh，(NUM_LSA_TEAMS == 1) / i &lt; total_num_of_chunks / j &lt; num_of_token_groups_for_current_chunk / k &lt; NUM_OF_TOKENS_PER_GROUP / (NUM_LSA_TEAMS &gt; 1)</code> |
| <a id="decision-66bfed3e2c9c"></a><code>NUM_N_PASSES % 2 == 0</code> | <code>flashinfer::mamba::checkpointing::replay_state_mma</code> <br> <code>flashinfer::mamba::checkpointing::replay_state_mma_8bit_chain</code> |
| <a id="decision-37baadcc2759"></a><code>NUM_OF_TOKENS_PER_CHUNK % NUM_OF_TOKENS_PER_GROUP == 0</code> | <code>hybrid_ep.cuh</code> |
| <a id="decision-7bb79a316567"></a><code>NUM_SPLITS == 1 &#124;&#124; !COMPUTE_SQRSUM</code> | <code>flashinfer::mhc::mhc_pre_big_fuse_kernel</code> |
| <a id="decision-543a71a02ee9"></a><code>NVFP44Over6ErrMode::MAE</code> | <code>envUtils.cpp，(!mode.has_value())</code> <br> <code>envUtils.cpp，(*mode == "MAE")</code> |
| <a id="decision-35a242dea68f"></a><code>NVFP44Over6ErrMode::MSE</code> | <code>envUtils.cpp，(*mode == "MSE")</code> |
| <a id="decision-d903eed1a17a"></a><code>N_HG &gt; 0</code> | <code>xv_rope_mma_mg</code> |
| <a id="decision-01ff78a50fa1"></a><code>NumBytesPerPartialElt == 2</code> | <code>tensorrt_llm::kernels::fmhaReductionKernel</code> |
| <a id="decision-78630b172269"></a><code>NumChunks &lt;= 64</code> | <code>moe::dev::routing::routingIndicesBlockScoresKernel</code> |
| <a id="decision-19c07acca310"></a><code>PREFETCH_SIZE == PrefetchSize::B64 &#124;&#124; PREFETCH_SIZE == PrefetchSize::B128 &#124;&#124; PREFETCH_SIZE == PrefetchSize::B256</code> | <code>kerutils::cp_async_cacheglobal 当 (PREFETCH_SIZE == PrefetchSize::B64) / (PREFETCH_SIZE == PrefetchSize::B128) / (PREFETCH_SIZE == PrefetchSize::B256)</code> |
| <a id="decision-b338235ea420"></a><code>PRIMARY_PRIORITY == CacheHint::EVICT_FIRST &#124;&#124; PRIMARY_PRIORITY == CacheHint::EVICT_NORMAL &#124;&#124; PRIMARY_PRIORITY == CacheHint::EVICT_LAST &#124;&#124; PRIMARY_PRIORITY == CacheHint::EVICT_UNCHANGED</code> | <code>kerutils::create_fraction_based_cache_policy 当 (PRIMARY_PRIORITY == CacheHint::EVICT_FIRST) / (PRIMARY_PRIORITY == CacheHint::EVICT_NORMAL) / (PRIMARY_PRIORITY == CacheHint::EVICT_LAST) / (PRIMARY_PRIORITY == CacheHint::EVICT_UNCHANGED)</code> |
| <a id="decision-255e602a8c5d"></a><code>Pow2{n * N}</code> | <code>pow_2.hpp，(N &amp; (N - 1) == 0)</code> |
| <a id="decision-959a7690ec4c"></a><code>SECONDARY_PRIORITY == CacheHint::EVICT_FIRST &#124;&#124; \ SECONDARY_PRIORITY == CacheHint::EVICT_UNCHANGED, \ "Unsupported secondary cache hint for create_fraction_based_cache_policy."</code> | <code>kerutils::create_fraction_based_cache_policy</code> |
| <a id="decision-1f812f705d98"></a><code>SF_TOTAL_BYTES % 4 == 0</code> | <code>page_produce_kv_sf</code> <br> <code>produce_kv_sf</code> |
| <a id="decision-13bbcc0fc8ed"></a><code>SLIDING_WINDOW == 0 &amp;&amp; LOW_PREC_OUTPUT == 0 &amp;&amp; USE_INPUT_KV == 0 &amp;&amp; USE_BEAM_SEARCH == 0</code> | <code>launchMLA 当 !defined(GENERATE_CUBIN) &amp;&amp; IS_MLA</code> |
| <a id="decision-8065ada662f7"></a><code>SPEC_DEC</code> | <code>defines.h，defined(SPEC_Q_SEQ_LEN)</code> |
| <a id="decision-c34f6feb9c11"></a><code>StaticH != 0</code> | <code>flashinfer::mhc::__launch_bounds__</code> |
| <a id="decision-fec6cae3bfdd"></a><code>T(0) &lt; T(-1)</code> | <code>reduce_kernel.h</code> |
| <a id="decision-8280895631ea"></a><code>TMA_STATE_ROWS % horiz::ROWS_PER_PASS == 0</code> | <code>flashinfer::mamba::mtp::role_update_state_horizontal</code> |
| <a id="decision-0772f25b4ea3"></a><code>Uint(0) &lt; Uint(-1)</code> | <code>utility.h，__cplusplus</code> |
| <a id="decision-f73628b34cbb"></a><code>VecSize == 4</code> | <code>moe::dev::routing::routingLlama4::routingIndicesHistogramScoresKernel</code> |
| <a id="decision-0a6964ca1217"></a><code>a &amp; (b.n - 1)</code> | <code>pow_2.hpp</code> |
| <a id="decision-89b4f7b92751"></a><code>a &lt; b.n</code> | <code>pow_2.hpp</code> |
| <a id="decision-7ff760bb8874"></a><code>a &gt;&gt; b.log2_n</code> | <code>pow_2.hpp</code> |
| <a id="decision-0fb3b72a7f5d"></a><code>activation == "swiglu"</code> | <code>mega.hpp</code> |
| <a id="decision-15cb5b4741e3"></a><code>activation_clamp &gt;= 0</code> | <code>mega.hpp</code> |
| <a id="decision-1f740cad1b7a"></a><code>add_option_t&lt;kTag, Value, Options...&gt;()</code> | <code>options.hpp</code> |
| <a id="decision-7f369e0da724"></a><code>all_devices</code> | <code>libfabric_topology.h</code> |
| <a id="decision-3cd0456c1e4f"></a><code>attn_bias.device() == Q.device()</code> | <code>launch_templates.cuh，(has_attn_bias)</code> |
| <a id="decision-8a4a9e113e3a"></a><code>attn_bias.is_cuda()</code> | <code>launch_templates.cuh，(has_attn_bias)</code> |
| <a id="decision-e9d484b99e4c"></a><code>baseComm-&gt;nDataQps != -1</code> | <code>common.h</code> |
| <a id="decision-d7539d23c00a"></a><code>baseComm-&gt;nqps != -1</code> | <code>common.h</code> |
| <a id="decision-04e155ffad9d"></a><code>beamWidth == 1</code> | <code>F16QToF8Converter 当 !(IS_MLA) &amp;&amp; CACHE_ELEM_ENUM == 0 &#124;&#124; CACHE_ELEM_ENUM == 2 &amp;&amp; else of (!(SPEC_DEC))</code> <br> <code>F16QToF8Converter&lt;nbThrds,beamWidth&gt;::load 当 !(IS_MLA) &amp;&amp; CACHE_ELEM_ENUM == 0 &#124;&#124; CACHE_ELEM_ENUM == 2 &amp;&amp; SPEC_DEC ∧ iter &lt; nbIters</code> <br> <code>finalizeAndWriteOut_sync 当 !(IS_MLA) &amp;&amp; else of (SWAP_AB) &amp;&amp; SPEC_DEC ∧ m &lt; Gemm1Acc::rows / iter &lt; nbIters / (wholeHeads &#124;&#124; cGrain &lt; grainsPerDstHead)</code> |
| <a id="decision-a7baf7b9b7da"></a><code>beta.is_cuda(</code> | <code>ln_api.cpp，(beta_.has_value())</code> |
| <a id="decision-e68759e57427"></a><code>beta.sizes() == gamma.sizes(</code> | <code>ln_api.cpp，(beta_.has_value())</code> |
| <a id="decision-c3cb8558220b"></a><code>beta0.is_cuda(</code> | <code>ln_api.cpp，(beta0_.has_value())</code> |
| <a id="decision-4b6c297c2124"></a><code>beta0.sizes() == gamma0.sizes(</code> | <code>ln_api.cpp，(beta0_.has_value())</code> |
| <a id="decision-4974abb8519b"></a><code>beta1.is_cuda(</code> | <code>ln_api.cpp，(beta1_.has_value())</code> |
| <a id="decision-67b7e9aa6444"></a><code>beta1.sizes() == gamma0.sizes(</code> | <code>ln_api.cpp，(beta1_.has_value())</code> |
| <a id="decision-afdc6757e56c"></a><code>bias.is_cuda(</code> | <code>fused_dense.cpp，(bias_.has_value())</code> |
| <a id="decision-a480d486a1b6"></a><code>block_ids.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-6619562704fa"></a><code>block_ids.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-15b272dafd75"></a><code>block_logits.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-b21d4ca7b005"></a><code>block_logits.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-52f53e267efb"></a><code>block_mask_tensor.device() == q.device()</code> | <code>entry.cc，(has_block_mask)</code> |
| <a id="decision-01a2bcf9d683"></a><code>block_mask_tensor.is_contiguous()</code> | <code>entry.cc，(has_block_mask)</code> |
| <a id="decision-04193511615c"></a><code>block_size == 32 &#124;&#124; block_size == 64</code> | <code>entry.cc</code> |
| <a id="decision-3469a3b57704"></a><code>block_size == 64</code> | <code>entry.cc</code> |
| <a id="decision-8ee3adea673e"></a><code>buffer_flags.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-bad8dcd1582f"></a><code>cacheElemSize * 2 * nbPairsPerThrd &lt;= grainBytes &amp;&amp; grainBytes % (cacheElemSize * 2 * nbPairsPerThrd) == 0</code> | <code>storeRotatedPairsForQ 当 !(IS_MLA) ∧ (isWorkingThrd) / (forNeox)</code> |
| <a id="decision-8ea9ef38b51b"></a><code>cacheElemSize * nbPairsPerThrd &lt;= grainBytes &amp;&amp; grainBytes % (cacheElemSize * nbPairsPerThrd) == 0</code> | <code>storeRotatedPairsForQ 当 !(IS_MLA) ∧ (isWorkingThrd) / (forNeox) / i &lt; 2</code> |
| <a id="decision-6ceb99c3eb0b"></a><code>cols % 2 == 0</code> | <code>reorder16bQHeadsToMatch8bKCache</code> |
| <a id="decision-d1dc3d90ae20"></a><code>cols % iterCols == 0</code> | <code>reorder16bQHeadsToMatch8bKCache</code> |
| <a id="decision-afd069efd853"></a><code>cos_sin.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-5f436df186f1"></a><code>ctaIdxXyToBatchIdx</code> | <code>trtllm_batched_gemm_runner.cu，(!mOptions.staticBatch)</code> |
| <a id="decision-d93fd0f61f58"></a><code>ctaIdxXyToMnLimit</code> | <code>trtllm_batched_gemm_runner.cu，(!mOptions.staticBatch)</code> |
| <a id="decision-b557811496b5"></a><code>cu_seqlens.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-bf7ffebcba4f"></a><code>cu_seqlens.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-01bab0326e67"></a><code>cu_seqlens_q.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-62cf2bf0cb02"></a><code>d_output.is_cuda(</code> | <code>fused_dense.cpp</code> |
| <a id="decision-25703311d2d3"></a><code>d_split == 1 &#124;&#124; d_split == 2</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-e9bc19736741"></a><code>data_buffer_ptrs.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-65ab8a5dc226"></a><code>decltype(fp8Data)::size == 4</code> | <code>storeGemm0AccToShm 当 !(IS_MLA) &amp;&amp; else of (SWAP_AB) ∧ m &lt; Gemm0Acc::rows / i &lt; GmmaAccCoreMat::rows</code> |
| <a id="decision-3d58c02e6fd8"></a><code>dependent_false&lt;arch&gt;</code> | <code>default_fpA_intB_traits.h</code> |
| <a id="decision-6c23082dfc18"></a><code>devIndex &gt;= 0 &amp;&amp; devIndex &lt; commBase-&gt;vProps.ndevs</code> | <code>common.h</code> |
| <a id="decision-a63cde7bbc21"></a><code>dmask.is_cuda(</code> | <code>ln_api.cpp，(dmask_.has_value())</code> |
| <a id="decision-08ae188672a6"></a><code>dmask0.is_cuda(</code> | <code>ln_api.cpp，(dmask0_.has_value())</code> |
| <a id="decision-24734b494bcd"></a><code>dmask1.is_cuda(</code> | <code>ln_api.cpp，(dmask0_.has_value()) / (has_x1)</code> |
| <a id="decision-e775e3f32efb"></a><code>down_weight.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-fa08d963ff17"></a><code>down_weight.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-e6ede88c15d8"></a><code>draft_token_ids-&gt;is_contiguous()</code> | <code>entry.cc，(draft_token_ids.has_value())</code> |
| <a id="decision-d5275f66861f"></a><code>dx.is_cuda(</code> | <code>ln_api.cpp，(dx_.has_value())</code> |
| <a id="decision-fbea70888f7b"></a><code>dz.is_cuda(</code> | <code>ln_api.cpp</code> |
| <a id="decision-572214a816eb"></a><code>dz0.is_cuda(</code> | <code>ln_api.cpp</code> |
| <a id="decision-4e81c65130df"></a><code>dz1.is_cuda(</code> | <code>ln_api.cpp，(dz1_.has_value())</code> |
| <a id="decision-35672947a936"></a><code>elemSizeBytes % 4 == 0</code> | <code>fused_qk_rmsnorm_rope.cuh</code> |
| <a id="decision-fc847edba1cf"></a><code>env &amp;&amp; env&#91;0&#93; == '1' &amp;&amp; env&#91;1&#93; == '\0'</code> | <code>envUtils.cpp</code> |
| <a id="decision-36f089161f0b"></a><code>eph == nullptr</code> | <code>ucx_utils.cpp，(state)</code> |
| <a id="decision-b4cb40d93b60"></a><code>eph == ucp_ep</code> | <code>ucx_utils.cpp</code> |
| <a id="decision-e54a4e162568"></a><code>err == 0</code> | <code>trtllm_batched_gemm_runner.cu</code> |
| <a id="decision-b045455053b7"></a><code>exit_code == 0</code> | <code>kernel_runtime.hpp，else of (defined(DG_JIT_USE_LIBRARY_ENUM_KERNELS))</code> |
| <a id="decision-42e5eb5723c7"></a><code>extent.column() % (T1 * T3) == 0</code> | <code>permute.h</code> |
| <a id="decision-76e5a801ca94"></a><code>extent.column() % (T2 * T3) == 0</code> | <code>permute.h</code> |
| <a id="decision-8f5c47667b46"></a><code>extent.column() % D1 == 0</code> | <code>permute.h</code> |
| <a id="decision-01c0f59dc481"></a><code>extent.column() % D2 == 0</code> | <code>permute.h</code> |
| <a id="decision-4f2c672e4167"></a><code>extent.row() % D1 == 0</code> | <code>permute.h</code> |
| <a id="decision-d63a52d5c374"></a><code>extent.row() % T1 == 0</code> | <code>permute.h</code> |
| <a id="decision-b5e4b160b804"></a><code>extent.row() % T2 == 0</code> | <code>permute.h</code> |
| <a id="decision-d2da156d7631"></a><code>false</code> | <code>common.h，else of ((defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 800))) and ((defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &lt; 800)))</code> <br> <code>cudnn_sdpa_kernel_launcher.cu，else of (defined(CUDNN_SDPA_CUBIN_PATH))</code> <br> <code>flash_api.cpp，else of (!defined(FLASHATTENTION_DISABLE_SPLIT))</code> <br> <code>fmhaKernels.cuh，else of (defined(TLLM_GEN_FMHA_CUBIN_PATH))</code> <br> <code>fmhaKernels.cuh，else of (defined(TLLM_GEN_FMHA_METAINFO_HASH))</code> <br> <code>mha_stdheaders.cuh，else of (!defined(GENERATE_CUBIN))</code> |
| <a id="decision-20601a799fba"></a><code>false</code> | <code>moe_cutlass_kernel.h，defined(__CUDA_ARCH__) &amp;&amp; else of (else of (else of ((__CUDA_ARCH__ &gt;= 800) &amp;&amp; (__CUDA_ARCH__ &lt; 890)) and ((__CUDA_ARCH__ &gt;= 890) &amp;&amp; (__CUDA_ARCH__ &lt; 900))) and ((__CUDA_ARCH__ &gt;= 900)))</code> <br> <code>trtllm_fused_moe_runner.cu，(actType)</code> |
| <a id="decision-f706e090ef1b"></a><code>false &amp;&amp; "Invalid SM version"</code> | <code>cutlass_gemm_configs.h</code> |
| <a id="decision-952a4cd1d79b"></a><code>false and "Corrupted JIT cache directory"</code> | <code>kernel_runtime.hpp，(not std::filesystem::exists(dir_path / "kernel.cu") or not std::filesystem::exists(dir_path / "kernel.cubin"))</code> |
| <a id="decision-f097a29eba05"></a><code>false and "NVCC PTX compilation failed"</code> | <code>compiler.hpp，(ptx_path.has_value()) / (ptx_return_code != 0)</code> |
| <a id="decision-85b7cd0a6039"></a><code>false and "NVCC compilation failed"</code> | <code>compiler.hpp，(return_code != 0)</code> |
| <a id="decision-4c93c8db58e6"></a><code>false and "cuobjdump failed"</code> | <code>compiler.hpp，(return_code != 0)</code> |
| <a id="decision-decbb93373fe"></a><code>feat_in % vec_size == 0</code> | <code>moe_bgmv_expand_sliced</code> |
| <a id="decision-c795bf2fa295"></a><code>fi_mr_desc(mr)</code> | <code>libfabric_rail.cpp</code> |
| <a id="decision-0e1c7b6313ec"></a><code>fi_mr_key(mr)</code> | <code>libfabric_rail.cpp</code> |
| <a id="decision-e07b2dc998d5"></a><code>gamma.is_cuda(</code> | <code>ln_api.cpp</code> |
| <a id="decision-9c48db7b9882"></a><code>gamma.numel() == cols</code> | <code>ln_api.cpp</code> |
| <a id="decision-a54a7f83d524"></a><code>gamma0.is_cuda(</code> | <code>ln_api.cpp</code> |
| <a id="decision-5fb068b76ec9"></a><code>gamma1.is_contiguous(</code> | <code>ln_api.cpp，(dz1_.has_value())</code> <br> <code>ln_api.cpp，(gamma1_.has_value())</code> |
| <a id="decision-23203e8c87eb"></a><code>gamma1.is_cuda(</code> | <code>ln_api.cpp，(dz1_.has_value())</code> <br> <code>ln_api.cpp，(gamma1_.has_value())</code> |
| <a id="decision-d074193e84c2"></a><code>gamma1.sizes() == gamma0.sizes(</code> | <code>ln_api.cpp，(dz1_.has_value())</code> <br> <code>ln_api.cpp，(gamma1_.has_value())</code> |
| <a id="decision-d8b12fb97a44"></a><code>gamma1_.has_value(</code> | <code>ln_api.cpp，(dz1_.has_value())</code> |
| <a id="decision-ad9708ba3851"></a><code>gate_up_weight.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-f52035142139"></a><code>gate_up_weight.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-214362c8e0fc"></a><code>getBoolEnv("FLASHINFER_NVFP4_4OVER6")</code> | <code>envUtils.cpp</code> |
| <a id="decision-fc7f558e8b9a"></a><code>getBoolEnv("FLASHINFER_NVFP4_4OVER6_E4M3_USE_256")</code> | <code>envUtils.cpp</code> |
| <a id="decision-6410ad412b43"></a><code>getBoolEnv("FLASHINFER_NVFP4_4OVER6_ERR_USE_FAST_MATH")</code> | <code>envUtils.cpp</code> |
| <a id="decision-08576972a745"></a><code>getBoolEnv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY")</code> | <code>envUtils.cpp</code> |
| <a id="decision-d9bbb53aca64"></a><code>get_major_type_ab(l1_weights) == cute::UMMA::Major::K</code> | <code>mega.hpp</code> |
| <a id="decision-6c0c262355f7"></a><code>get_major_type_ab(l2_weights) == cute::UMMA::Major::K</code> | <code>mega.hpp</code> |
| <a id="decision-5c62d247ad59"></a><code>gumbel_noise-&gt;is_contiguous()</code> | <code>entry.cc，(gumbel_noise.has_value())</code> |
| <a id="decision-74baef20d175"></a><code>headElems == 64 &#124;&#124; headElems == 128 &#124;&#124; headElems == 256 &#124;&#124; headElems == 576</code> | <code>mha.h</code> |
| <a id="decision-23d75b449e59"></a><code>hidden % 128 == 0 and intermediate_hidden % 128 == 0</code> | <code>mega.hpp，(with_sf)</code> |
| <a id="decision-8be7e8c299c9"></a><code>hidden == hidden_</code> | <code>mega.hpp</code> |
| <a id="decision-b5afdf9be058"></a><code>in_residual.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-f37a51673f63"></a><code>input.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-1df7abf3f313"></a><code>input.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-cc8d069980c0"></a><code>input.is_cuda(</code> | <code>fused_dense.cpp</code> |
| <a id="decision-79799300cb6b"></a><code>inputElemSize == 2</code> | <code>F16QToF8Converter 当 !(IS_MLA) &amp;&amp; CACHE_ELEM_ENUM == 0 &#124;&#124; CACHE_ELEM_ENUM == 2</code> <br> <code>F16QToF8Converter&lt;nbThrds,beamWidth&gt;::load 当 !(IS_MLA) &amp;&amp; CACHE_ELEM_ENUM == 0 &#124;&#124; CACHE_ELEM_ENUM == 2 ∧ iter &lt; nbIters</code> |
| <a id="decision-09466de9cbd0"></a><code>inputElemSize == cacheElemSize</code> | <code>F16QToF8Converter&lt;nbThrds,beamWidth&gt;::store 当 !(IS_MLA) &amp;&amp; CACHE_ELEM_ENUM == 0 &#124;&#124; CACHE_ELEM_ENUM == 2 &amp;&amp; CACHE_ELEM_ENUM == 0 ∧ iter &lt; nbIters</code> |
| <a id="decision-fe39bc1b8109"></a><code>inputElemSize &gt;= cacheElemSize</code> | <code>mha.cu，!(IS_MLA)</code> |
| <a id="decision-d269af5823b7"></a><code>input_x.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-91de1fde800d"></a><code>intermediate_hidden_2 == 2 * intermediate_hidden</code> | <code>mega.hpp</code> |
| <a id="decision-b3e424f23601"></a><code>isGatedAct</code> | <code>trtllm_fused_moe_runner.cu，(useBiasMn)</code> |
| <a id="decision-b030bcf9a5e5"></a><code>is_opt_bytes1_mode(mode) &amp;&amp; args.use_inter</code> | <code>flashinfer::mixed_comm::fused_allreduce_allgather_opt_bytes1_multi</code> <br> <code>flashinfer::mixed_comm::fused_reducescatter_allreduce_opt_bytes1_multi</code> |
| <a id="decision-c77d576c2c99"></a><code>is_opt_bytes2_mode(mode) &amp;&amp; args.use_inter</code> | <code>flashinfer::mixed_comm::fused_allreduce_allgather_opt_bytes2</code> <br> <code>flashinfer::mixed_comm::fused_reducescatter_allreduce_opt_bytes2</code> |
| <a id="decision-56f36e3ad305"></a><code>is_sm8x</code> | <code>flash_api.cpp</code> |
| <a id="decision-de268931d8c3"></a><code>is_sm8x_min</code> | <code>flash_api.cpp</code> |
| <a id="decision-80a6676b7512"></a><code>is_valid_block_y(block_size_y, local_tp_size, local_dp_size, mode)</code> | <code>flashinfer::mixed_comm::allgather_kernel</code> <br> <code>flashinfer::mixed_comm::allreduce_kernel</code> <br> <code>flashinfer::mixed_comm::fused_allreduce_allgather_kernel</code> <br> <code>flashinfer::mixed_comm::fused_reducescatter_allreduce_kernel</code> <br> <code>flashinfer::mixed_comm::reducescatter_kernel</code> |
| <a id="decision-ae2305583ba2"></a><code>is_valid_mode&lt;args.use_local_tp, use_inter_tp&gt;(mode)</code> | <code>flashinfer::mixed_comm::allgather_kernel</code> <br> <code>flashinfer::mixed_comm::allreduce_kernel</code> <br> <code>flashinfer::mixed_comm::fused_allreduce_allgather_kernel</code> <br> <code>flashinfer::mixed_comm::fused_reducescatter_allreduce_kernel</code> <br> <code>flashinfer::mixed_comm::reducescatter_kernel</code> |
| <a id="decision-f7be9d589868"></a><code>is_valid_op&lt;args.use_local_tp, args.use_local_dp, use_inter_tp, use_inter_dp&gt;(op)</code> | <code>flashinfer::mixed_comm::allgather_kernel</code> <br> <code>flashinfer::mixed_comm::allreduce_kernel</code> <br> <code>flashinfer::mixed_comm::fused_allreduce_allgather_kernel</code> <br> <code>flashinfer::mixed_comm::fused_reducescatter_allreduce_kernel</code> <br> <code>flashinfer::mixed_comm::reducescatter_kernel</code> |
| <a id="decision-c7930e70677b"></a><code>it != mPassingConfigs.end()</code> | <code>trtllm_fused_moe_runner.cu</code> |
| <a id="decision-bb4908dc9c76"></a><code>k.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-e2b9f93f299b"></a><code>k.scalar_type() == q_type</code> | <code>flash_api.cpp</code> |
| <a id="decision-9e9deedb6d6f"></a><code>kBytes == 16 &#124;&#124; kBytes == 8</code> | <code>ffpa::cp_async::cp_async</code> <br> <code>ffpa::cp_async::cp_async_zfill</code> |
| <a id="decision-7ff602863db1"></a><code>kEx * mnEx == 4</code> | <code>loadInstInMat 当 !(IS_MLA)</code> |
| <a id="decision-51d320a032a5"></a><code>kMmaAtomM == 16 &amp;&amp; kMmaAtomN == 8 &amp;&amp; kMmaAtomK == 16</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-52c5368e3963"></a><code>kNumRegs == 2</code> | <code>ffpa::prefill::sync_fetch_qkv_frags_s2r 当 (kTrans)</code> |
| <a id="decision-7d1dd0d44231"></a><code>kNumRegs == 2 &#124;&#124; kNumRegs == 4</code> | <code>ffpa::prefill::sync_fetch_qkv_frags_s2r 当 (kTrans)</code> |
| <a id="decision-5f226b1be731"></a><code>kPadK &gt;= 0 &amp;&amp; kPadK % 8 == 0</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-308f6ba430b6"></a><code>kPadQ &gt;= 0 &amp;&amp; kPadQ % 8 == 0</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-1c7796d73caa"></a><code>kPadV &gt;= 0 &amp;&amp; kPadV % 8 == 0</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-d87a0f1ba6b7"></a><code>kPersistQg2s == 0 &#124;&#124; kPersistQg2s == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> |
| <a id="decision-17ba3b4ab217"></a><code>kPersistQs2r == 0 &#124;&#124; kPersistQs2r == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-51f150736d67"></a><code>kPersistVs2r == 0 &#124;&#124; kPersistVs2r == 1</code> | <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-db1d21a14622"></a><code>kPrefetchPV == 0 &#124;&#124; kPrefetchPV == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-6f32c7ff84c4"></a><code>kPrefetchQK == 0 &#124;&#124; kPrefetchQK == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-a184277ba09c"></a><code>kRegPipeKV == 0 &#124;&#124; kRegPipeKV == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-9f90b4e59f42"></a><code>kSamplePerBlock &gt;= 1 &amp;&amp; kSamplePerBlock &lt;= 32</code> | <code>stem_kernels.cuh</code> |
| <a id="decision-b11f9c122e23"></a><code>kStemBlockSize % kBlockSize == 0</code> | <code>stem_kernels.cuh</code> |
| <a id="decision-c9a0e8a9c228"></a><code>kUseGemv</code> | <code>ffpa_attn_fwd.cuh</code> |
| <a id="decision-555f4f71a0e2"></a><code>kcache.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-b9cff4c17c84"></a><code>kflat.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-8b1abf922c07"></a><code>kv_indices.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-7bd242eeacd3"></a><code>kv_seq_lens.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-6d7241717d7e"></a><code>kvcache_indices.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-aa54bd5e83ce"></a><code>l1_weights.is_contiguous() and l2_weights.is_contiguous(</code> | <code>mega.hpp</code> |
| <a id="decision-c876ec79173f"></a><code>launcher_it != launchers_map.end()</code> | <code>trtllm_fused_moe_kernel_launcher.cu</code> |
| <a id="decision-124afbe3e12c"></a><code>lig.getIgnoredCount(), 2</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-a4f4f6ded604"></a><code>lig1.getIgnoredCount(), 1</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-af2f74c9a692"></a><code>lig2.getIgnoredCount(), 1</code> | <code>metadata_exchange.cpp</code> |
| <a id="decision-1db32deef7cf"></a><code>local_size &gt; 1</code> | <code>flashinfer::mixed_comm::MixedCommArgs</code> |
| <a id="decision-fd3e6b99d57b"></a><code>log_size &gt; 1</code> | <code>compiler.hpp，(get_env&lt;int&gt;("DG_JIT_DEBUG", 0) or compile_result != NVRTC_SUCCESS) / (compile_result != NVRTC_SUCCESS)</code> |
| <a id="decision-67acf42059ef"></a><code>lowPrecOutput == false</code> | <code>mha.h，IS_MLA</code> |
| <a id="decision-39a55d6f075d"></a><code>max(max(t.x, t.y), max(t.z, t.w))</code> | <code>helpers.h</code> |
| <a id="decision-d1269d0c7aef"></a><code>maxNbCopiedHeads &lt;= dstNbHeads</code> | <code>copyPartialHeadsAsync</code> |
| <a id="decision-79966d85adac"></a><code>max_window == MAX_WINDOW</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-77b5643cd1e2"></a><code>mc_input.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-5d61a9b1ca48"></a><code>mc_output.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-e56229b4fe26"></a><code>me-&gt;head == nullptr</code> | <code>queue.h</code> |
| <a id="decision-dec0d2d73ff7"></a><code>min(min(t.x, t.y), min(t.z, t.w))</code> | <code>helpers.h</code> |
| <a id="decision-7030406aae26"></a><code>mu.is_cuda(</code> | <code>ln_api.cpp</code> |
| <a id="decision-928c43b298dd"></a><code>multicomm_-&gt;CreateTensorSync(bytes, &amp;sptrs, &amp;devices, &amp;multi_sptr, &amp;multi_device)</code> | <code>entry.cc</code> |
| <a id="decision-826ddf90f6f8"></a><code>multinode_x.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-b9127ec6480a"></a><code>n * N</code> | <code>pow_2.hpp</code> |
| <a id="decision-32072cf5624e"></a><code>n * b</code> | <code>pow_2.hpp</code> |
| <a id="decision-88c5566e3bd9"></a><code>n &lt;= 1 ? 0 : 1 + ceil_log2((n + 1) / 2)</code> | <code>math.hpp</code> |
| <a id="decision-6ba2fca7a13c"></a><code>nQps &gt; 0</code> | <code>p2p_resiliency_recovery.cc</code> |
| <a id="decision-13cbd54cd098"></a><code>nbBuffers &gt;= 1</code> | <code>CircIdx</code> |
| <a id="decision-00f82d831c5c"></a><code>nbMat == 1 &#124;&#124; nbMat == 2</code> | <code>utils.cuh，(nbMat == 1) / (nbMat == 2)</code> <br> <code>utils.cuh，__CUDA_ARCH__ &gt;= 1000；(nbMat == 1) / (nbMat == 2)</code> |
| <a id="decision-c766229ff399"></a><code>nbMat == 1 &#124;&#124; nbMat == 2 &#124;&#124; nbMat == 4</code> | <code>utils.cuh，(nbMat == 4) / (nbMat == 2) / (nbMat == 1)</code> <br> <code>utils.cuh，__CUDA_ARCH__ &gt;= 〈x〉；(nbMat == 4) / (nbMat == 2) / (nbMat == 1)；x 取 1000、900</code> |
| <a id="decision-4415e32c8e3a"></a><code>nbPairs % nbPairsPerThrd == 0</code> | <code>loadHead 当 !(IS_MLA)</code> <br> <code>storeRotatedPairsForKV 当 !(IS_MLA)</code> <br> <code>storeRotatedPairsForQ 当 !(IS_MLA)</code> |
| <a id="decision-1383bc8d52ff"></a><code>nbThrdsPerInstNBase * RegColWiseVec::size == exactDiv(ShmQWiseVec::size, GmmaAccCoreMat::cols)</code> | <code>loadShmColWiseVecWithDup 当 !(IS_MLA) &amp;&amp; SWAP_AB ∧ i &lt; exactDiv(ShmQWiseVec::size, gmma::instNBase)</code> |
| <a id="decision-d94abce5a46d"></a><code>nbValidRows &lt;= 32u</code> | <code>mha.cu，!(IS_MLA) &amp;&amp; SPEC_DEC</code> |
| <a id="decision-ec1f87a2a7b4"></a><code>nbWords == 1 &#124;&#124; nbWords == 2 &#124;&#124; nbWords == 4</code> | <code>tma::storeAsync 当 (nbWords == 1) / (nbWords == 2) / (nbWords == 4)</code> |
| <a id="decision-bb6ef63887a4"></a><code>new_state != state</code> | <code>ucx_utils.cpp</code> |
| <a id="decision-fb5b0ac1808b"></a><code>nheads % ngroups == 0</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu</code> |
| <a id="decision-c0dcca852273"></a><code>node_count == 1</code> | <code>libfabric_topology.cpp</code> |
| <a id="decision-0570dd19a200"></a><code>not cuda_home.empty(</code> | <code>compiler.hpp</code> |
| <a id="decision-fb0198abfc0a"></a><code>not cuobjdump_path.empty(</code> | <code>compiler.hpp</code> |
| <a id="decision-e381633547e3"></a><code>not library_include_path.empty(</code> | <code>compiler.hpp</code> |
| <a id="decision-a288cbc0b324"></a><code>not library_root_path.empty(</code> | <code>compiler.hpp</code> |
| <a id="decision-9cad40ab4c7e"></a><code>not std::regex_search(output, std::regex(R"(Local memory used)"</code> | <code>compiler.hpp，(get_env("DG_JIT_PTXAS_CHECK", 0))</code> |
| <a id="decision-57e558c423ea"></a><code>npredicted &lt;= max_window</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-8ba27b0eec2a"></a><code>numBatches &gt; 0</code> | <code>trtllm_batched_gemm_runner.cu</code> |
| <a id="decision-4bd7c885d8e1"></a><code>numNonExitingCtas</code> | <code>trtllm_batched_gemm_runner.cu，(!mOptions.staticBatch)</code> |
| <a id="decision-2394b169940a"></a><code>numTokens &gt; 0</code> | <code>trtllm_batched_gemm_runner.cu，(mOptions.routeAct)</code> |
| <a id="decision-63728a843bda"></a><code>num_bits == 128 &#124;&#124; num_bits == 256</code> | <code>flashinfer::cp_async::load</code> <br> <code>flashinfer::cp_async::pred_load</code> |
| <a id="decision-fa95f98fc8c4"></a><code>num_experts == num_experts_</code> | <code>mega.hpp</code> |
| <a id="decision-9339fd97aa7e"></a><code>num_heuristic_results == 1 and "Unable to find any algorithm for the GEMM"</code> | <code>smxx_cublaslt.hpp</code> |
| <a id="decision-e8a9a28f5146"></a><code>num_min_ring_tokens &lt;= num_ring_tokens and num_ring_tokens &lt;= num_max_ring_tokens</code> | <code>mega.hpp</code> |
| <a id="decision-e8eaf4a6446d"></a><code>num_per_expert.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-8e8422877478"></a><code>num_per_expert.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-2f696287e070"></a><code>num_prompt_tokens.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-50b892b40c58"></a><code>num_seq_kvcache.device().is_cpu()</code> | <code>entry.cc</code> |
| <a id="decision-17ff243c19e8"></a><code>num_seq_kvcache.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-66cd38d25e56"></a><code>num_seq_kvcache.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-f6527ced282a"></a><code>num_seqlen_per_req.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-0142a828c154"></a><code>num_sf_ring_tokens % 4 == 0</code> | <code>mega.hpp，(with_sf)</code> |
| <a id="decision-64444861e656"></a><code>num_sms % 2 == 0</code> | <code>config.hpp</code> |
| <a id="decision-b6ddc67b6aa0"></a><code>numa_node_id != INVALID_NUMA_NODE_ID</code> | <code>libfabric_topology.cpp，(hwloc_node != nullptr) / (topmost_speed != 0.0f)</code> |
| <a id="decision-d5d24e1604c4"></a><code>out.scalar_type() == out_type</code> | <code>flash_api.cpp，(out_.has_value())</code> |
| <a id="decision-94588a642b51"></a><code>outDone</code> | <code>p2p_resiliency_recovery.cc</code> |
| <a id="decision-a99376738416"></a><code>out_k_opt.value().is_contiguous()</code> | <code>entry.cc，(out_k_opt.has_value())</code> |
| <a id="decision-b015932f7487"></a><code>out_q.is_contiguous()</code> | <code>entry.cc，(out_q_opt.has_value())</code> |
| <a id="decision-9b2664db0dc5"></a><code>out_residual.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-c63b01830e4d"></a><code>out_v.is_contiguous()</code> | <code>entry.cc，(out_v_opt.has_value())</code> |
| <a id="decision-cd782b828d97"></a><code>output.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-a423ceab4323"></a><code>output.value().device().is_cuda()</code> | <code>entry.cc，(output.has_value())</code> |
| <a id="decision-c3348f280555"></a><code>output_tensor.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-175095a07295"></a><code>output_tensor.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-b5f1772e786e"></a><code>output_tensor.sizes() == input.sizes()</code> | <code>entry.cc</code> |
| <a id="decision-2e0050f8cf66"></a><code>output_x.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-72c5931524e0"></a><code>page_block_size == 64</code> | <code>dense_decode.h</code> |
| <a id="decision-795472b25bcb"></a><code>params.arch == 90</code> | <code>flash_api.cpp，(q_v_.has_value())</code> |
| <a id="decision-de5c86ff7ea9"></a><code>penalty_mask-&gt;is_contiguous()</code> | <code>entry.cc，(has_penalty_mask)</code> |
| <a id="decision-f54e216609ea"></a><code>permutedIdxToBiasRowIdx != nullptr</code> | <code>trtllm_fused_moe_runner.cu，(mBiasType == batchedGemm::gemm::BiasType::Mn)</code> |
| <a id="decision-94210fa58277"></a><code>persistentQ</code> | <code>mha.cu，!(IS_MLA)</code> |
| <a id="decision-9c5731019987"></a><code>plan-&gt;rmaArgs-&gt;nRmaTasksProxy == 1</code> | <code>rma_proxy_launch.cc</code> |
| <a id="decision-77dc08a210b4"></a><code>pre_act.is_cuda(</code> | <code>fused_dense.cpp</code> |
| <a id="decision-429e3e218994"></a><code>ptrBias != nullptr</code> | <code>trtllm_fused_moe_runner.cu，(mBiasType == batchedGemm::gemm::BiasType::Mn)</code> |
| <a id="decision-42662a7c4a00"></a><code>q.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-c4ec32bdc6de"></a><code>q_fp8.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-a866125382c4"></a><code>q_seq_lens.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-7cd2f761fa7e"></a><code>qflat.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-d77cfd684d44"></a><code>qkv.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-f03462780528"></a><code>qp != NULL</code> | <code>common.h</code> |
| <a id="decision-39fd0f6e00de"></a><code>recoveryCloseRequests.empty(</code> | <code>p2p_resiliency_recovery.cc</code> |
| <a id="decision-4fd006e91347"></a><code>recoveryContext</code> | <code>p2p_resiliency_recovery.cc</code> |
| <a id="decision-3a0742d3169a"></a><code>recoveryInbox.empty(</code> | <code>p2p_resiliency_recovery.cc</code> |
| <a id="decision-7bd74a44d98a"></a><code>recoveryQueue.empty(</code> | <code>p2p_resiliency_recovery.cc</code> |
| <a id="decision-0b963c6f8477"></a><code>req != NULL</code> | <code>p2p.cc</code> |
| <a id="decision-02dd0773557b"></a><code>resCtx != NULL</code> | <code>p2p_resiliency_recovery.cc</code> |
| <a id="decision-57d815b5aa8e"></a><code>resCtx-&gt;recoveryEnabled</code> | <code>p2p_resiliency_recovery.cc</code> |
| <a id="decision-3e95500c5d43"></a><code>residual.is_cuda(</code> | <code>ln_api.cpp，(residual_.has_value())</code> |
| <a id="decision-37dac01d1712"></a><code>residual_in.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-95439bea4126"></a><code>residual_out.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-9c7cf6d3e014"></a><code>respBuff != NULL</code> | <code>proxy.cc，(found == 0) / (resp.respSize &gt; 0)</code> |
| <a id="decision-66dd49cd5df0"></a><code>return_code == 0</code> | <code>compiler.hpp</code> |
| <a id="decision-6d23629aaeb6"></a><code>ring-&gt;head != ring-&gt;tail</code> | <code>inspector_ring.h</code> |
| <a id="decision-d0e9f31ceba6"></a><code>rm == 1 and rn == 1 and rk == 32</code> | <code>mega.hpp</code> |
| <a id="decision-4ba1bc442719"></a><code>rotary_cos.scalar_type() == q_type</code> | <code>flash_api.cpp，(rotary_cos_.has_value())</code> |
| <a id="decision-37c23e97d66e"></a><code>rotary_sin.scalar_type() == q_type</code> | <code>flash_api.cpp，(rotary_cos_.has_value())</code> |
| <a id="decision-166d5af05413"></a><code>routeMap</code> | <code>trtllm_batched_gemm_runner.cu，(mOptions.routeAct)</code> |
| <a id="decision-87db6b4588ce"></a><code>row_indices.scalar_type() == at::kInt</code> | <code>entry.cc</code> |
| <a id="decision-28541fe44168"></a><code>rs.numel() == 1</code> | <code>checkpointing_ssu.cu，(rand_seed.has_value())</code> <br> <code>selective_state_update.cu，(rand_seed.has_value())</code> |
| <a id="decision-0872eff31462"></a><code>rsigma.is_cuda(</code> | <code>ln_api.cpp</code> |
| <a id="decision-e797eb3120e9"></a><code>running</code> | <code>entry.cc</code> |
| <a id="decision-23aaf7db14ed"></a><code>runtime != nullptr</code> | <code>compiler.hpp</code> |
| <a id="decision-ed18b62fb4c1"></a><code>s&#91;1&#93; == sz&#91;2&#93; * sz&#91;3&#93;</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-dbc1afa9ed0d"></a><code>s&#91;2&#93; == sz&#91;3&#93;</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-f7350302d829"></a><code>s&#91;3&#93; == 1</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-20e0430e7fa4"></a><code>sbi_dt.code == kDLInt &amp;&amp; (sbi_dt.bits == 32 &#124;&#124; sbi_dt.bits == 64)</code> | <code>checkpointing_ssu.cu，(state_batch_indices.has_value())</code> |
| <a id="decision-bd974bf446ea"></a><code>seqlens.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-d9dea1a1f490"></a><code>seqlens.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-42a726315cef"></a><code>seqlens_kvcache.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-861740145118"></a><code>seqlens_q.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-e1232565579b"></a><code>seqused_k_.is_cuda()</code> | <code>flash_api.cpp，(seqused_k.has_value())</code> |
| <a id="decision-2ee9d40fcab1"></a><code>signal.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-10c23bba43c7"></a><code>size == 4 &#124;&#124; size == 8 &#124;&#124; size == 16</code> | <code>ldgsts::copyAsync</code> |
| <a id="decision-e210b47ba0aa"></a><code>slot_id-&gt;is_contiguous()</code> | <code>entry.cc，(has_penalty_mask)</code> |
| <a id="decision-8defdb842037"></a><code>state_batch_indices.has_value()</code> | <code>selective_state_update.cu，(num_accepted_tokens.has_value())</code> |
| <a id="decision-0e0827a669ee"></a><code>state_cache_size &gt;= batch</code> | <code>selective_state_update.cu</code> |
| <a id="decision-78bebc6020ff"></a><code>std::filesystem::exists(nvcc_path</code> | <code>compiler.hpp</code> |
| <a id="decision-d32dbc6db2f5"></a><code>std::find(std::begin(kPciDeviceEfa), std::end(kPciDeviceEfa), device_id) != std::end(kPciDeviceEfa)</code> | <code>hw_info.cpp</code> |
| <a id="decision-050ad9f31962"></a><code>std::is_signed&lt;IntBytes&gt;::value</code> | <code>reduceCopyPacks</code> |
| <a id="decision-2a03936eccd0"></a><code>std::nullopt</code> | <code>envUtils.cpp，(env == nullptr)</code> <br> <code>hw_info.cpp</code> <br> <code>hw_info.cpp，(!file.is_open())</code> <br> <code>hw_info.cpp，(!std::getline(file, value))</code> |
| <a id="decision-ea7ef3f23fe7"></a><code>std::stoul(value, nullptr, 0)</code> | <code>hw_info.cpp</code> |
| <a id="decision-2d0746da319e"></a><code>std::string(env)</code> | <code>envUtils.cpp</code> |
| <a id="decision-636dca1b8dfc"></a><code>switch_rail_data.max_rails_ &lt;= switch_rail_count</code> | <code>libfabric_rail_manager.cpp</code> |
| <a id="decision-525f8c50558a"></a><code>t-&gt;is_contiguous(), name</code> | <code>entry.cc</code> |
| <a id="decision-4fe98afa5f6e"></a><code>tactic &gt;= 0 &amp;&amp; tactic &lt; gemm.getNumGemmConfigs()</code> | <code>trtllm_gemm_runner.cu</code> |
| <a id="decision-ade4807b903d"></a><code>task-&gt;ctx == ctx</code> | <code>rma_proxy_launch.cc</code> <br> <code>rma_proxy_launch.cc，i &lt; nRmaTasksProxy</code> |
| <a id="decision-b784ec4613cd"></a><code>task_map.has_value()</code> | <code>entry.cc</code> |
| <a id="decision-5e3bf2584db0"></a><code>temperature-&gt;is_contiguous()</code> | <code>entry.cc，(temperature.has_value())</code> |
| <a id="decision-80ac8fb5f1b4"></a><code>thrdsPerRow &lt;= 32</code> | <code>Consumer::storeOutput 当 IS_MLA</code> |
| <a id="decision-ad354c706c07"></a><code>tokensPerPage != 0 &amp;&amp; nbPages != 0</code> | <code>HeadPtr</code> <br> <code>IndexedHeadPtrImpl</code> |
| <a id="decision-1976e4daa425"></a><code>topk-&gt;is_contiguous()</code> | <code>entry.cc，(topk.has_value())</code> |
| <a id="decision-2aba28fdfd91"></a><code>topk_ids.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-2fb079bc2308"></a><code>topk_ids.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-beed46158c15"></a><code>topk_pos.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-b608a9fedaad"></a><code>topk_pos.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-395aa7c5a0b8"></a><code>totalNumPaddedTokens</code> | <code>trtllm_batched_gemm_runner.cu，(!mOptions.staticBatch)</code> |
| <a id="decision-2c93e1cdc61e"></a><code>typedef NvtxFunctionPointer** NvtxFunctionTable</code> | <code>nvtxTypes.h</code> |
| <a id="decision-f8f33c1940c6"></a><code>typedef enum NvtxExportTableID { NVTX_ETID_INVALID = 0, NVTX_ETID_CALLBACKS = 1, NVTX_ETID_RESERVED0 = 2, NVTX_ETID_VERSIONINFO = 3, /* --- New constants must only be added directly above this line --- */ NVTX_ETID_SIZE, NVTX_ETID_FORCE_INT = 0x7fffffff } NvtxExportTableID</code> | <code>nvtxTypes.h</code> |
| <a id="decision-baa635a35965"></a><code>typedef enum { JSON_NONE, // A pseudo-state meaning that the document is empty JSON_KEY, JSON_OBJECT_EMPTY, JSON_OBJECT_SOME, JSON_LIST_EMPTY, JSON_LIST_SOME, } jsonState_t</code> | <code>json.h</code> |
| <a id="decision-4a53bc76c710"></a><code>typedef int (NVTX_API * NvtxInitializeInjectionNvtxFunc_t)(NvtxGetExportTableFunc_t exportTable)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-6b517742e3da"></a><code>typedef int (NVTX_API * nvtxDomainRangePop_impl_fntype)(nvtxDomainHandle_t domain)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-1114faa6021f"></a><code>typedef int (NVTX_API * nvtxDomainRangePushEx_impl_fntype)(nvtxDomainHandle_t domain, const nvtxEventAttributes_t* eventAttrib)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-5fdfbbd88e65"></a><code>typedef int (NVTX_API * nvtxRangePop_impl_fntype)(void)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-f0c0c8f0175c"></a><code>typedef int (NVTX_API * nvtxRangePushA_impl_fntype)(const char* message)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-48b8912ee4ee"></a><code>typedef int (NVTX_API * nvtxRangePushEx_impl_fntype)(const nvtxEventAttributes_t* eventAttrib)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-450d7cf1a90c"></a><code>typedef int (NVTX_API * nvtxRangePushW_impl_fntype)(const wchar_t* message)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-93e295314651"></a><code>typedef nvtxDomainHandle_t (NVTX_API * nvtxDomainCreateA_impl_fntype)(const char* message)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-1d4013dea1c0"></a><code>typedef nvtxDomainHandle_t (NVTX_API * nvtxDomainCreateW_impl_fntype)(const wchar_t* message)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-6f85bf13726f"></a><code>typedef nvtxRangeId_t (NVTX_API * nvtxDomainRangeStartEx_impl_fntype)(nvtxDomainHandle_t domain, const nvtxEventAttributes_t* eventAttrib)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-4636c6fdea5b"></a><code>typedef nvtxRangeId_t (NVTX_API * nvtxRangeStartA_impl_fntype)(const char* message)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-8b65f5b652aa"></a><code>typedef nvtxRangeId_t (NVTX_API * nvtxRangeStartEx_impl_fntype)(const nvtxEventAttributes_t* eventAttrib)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-7554d1a0fe0f"></a><code>typedef nvtxRangeId_t (NVTX_API * nvtxRangeStartW_impl_fntype)(const wchar_t* message)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-5a537bbde3ad"></a><code>typedef nvtxResourceHandle_t (NVTX_API * nvtxDomainResourceCreate_impl_fntype)(nvtxDomainHandle_t domain, nvtxResourceAttributes_t* attribs)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-6ebbfe2c6afa"></a><code>typedef nvtxSyncUser_t (NVTX_API * nvtxDomainSyncUserCreate_impl_fntype)(nvtxDomainHandle_t domain, const nvtxSyncUserAttributes_t* attribs)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-ccc7cdea1449"></a><code>typedef std::unordered_map&lt;std::string, NicInfo&gt; NicInfoMap</code> | <code>libfabric_topology.h</code> |
| <a id="decision-c3bbc5c3d2e7"></a><code>typedef struct NvtxExportTableCallbacks { size_t struct_size</code> | <code>nvtxTypes.h</code> |
| <a id="decision-b18fe94e64f2"></a><code>typedef struct jsonFileOutput jsonFileOutput</code> | <code>json.h</code> |
| <a id="decision-349b4c1e0d1d"></a><code>typedef struct nvtxSyncUser* nvtxSyncUser_t</code> | <code>nvtxTypes.h</code> |
| <a id="decision-651db113c35c"></a><code>typedef struct nvtxSyncUserAttributes_v0 nvtxSyncUserAttributes_t</code> | <code>nvtxTypes.h</code> |
| <a id="decision-0982b5cf54b7"></a><code>typedef struct { char* name</code> | <code>net_v4.h</code> |
| <a id="decision-3b068c80aa03"></a><code>typedef struct { int nNvlDomains</code> | <code>tuner_v5.h</code> |
| <a id="decision-833503fcf294"></a><code>typedef struct { int nSignals</code> | <code>gin_host_win_stub.h</code> |
| <a id="decision-21872f0ff95d"></a><code>typedef struct { int ndevs</code> | <code>net_v10.h</code> <br> <code>net_v11.h</code> <br> <code>net_v12.h</code> <br> <code>net_v9.h</code> |
| <a id="decision-4798e1561e64"></a><code>typedef struct { void* mhandle</code> | <code>net_v10.h</code> <br> <code>net_v11.h</code> <br> <code>net_v12.h</code> <br> <code>net_v8.h</code> <br> <code>net_v9.h</code> |
| <a id="decision-a3575e2e7c68"></a><code>typedef union { struct { size_t transSize</code> | <code>profiler_v1.h</code> <br> <code>profiler_v2.h</code> <br> <code>profiler_v3.h</code> <br> <code>profiler_v4.h</code> <br> <code>profiler_v5.h</code> |
| <a id="decision-7354be313942"></a><code>typedef void (* NvtxFunctionPointer)(void)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-bd972d7aa087"></a><code>typedef void (NVTX_API * nvtxDomainDestroy_impl_fntype)(nvtxDomainHandle_t domain)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-6b0f7256a1ba"></a><code>typedef void (NVTX_API * nvtxDomainMarkEx_impl_fntype)(nvtxDomainHandle_t domain, const nvtxEventAttributes_t* eventAttrib)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-e5edc012dd9b"></a><code>typedef void (NVTX_API * nvtxDomainRangeEnd_impl_fntype)(nvtxDomainHandle_t domain, nvtxRangeId_t id)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-ba8108d9b621"></a><code>typedef void (NVTX_API * nvtxDomainResourceDestroy_impl_fntype)(nvtxResourceHandle_t resource)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-c9b99e8a6bdf"></a><code>typedef void (NVTX_API * nvtxDomainSyncUserDestroy_impl_fntype)(nvtxSyncUser_t handle)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-cc4f018c98ce"></a><code>typedef void (NVTX_API * nvtxDomainSyncUserReleasing_impl_fntype)(nvtxSyncUser_t handle)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-25d7c5979233"></a><code>typedef void (NVTX_API * nvtxInitialize_impl_fntype)(const void* reserved)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-ab26c608a3e7"></a><code>typedef void (NVTX_API * nvtxMarkA_impl_fntype)(const char* message)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-784b8522f0bc"></a><code>typedef void (NVTX_API * nvtxMarkEx_impl_fntype)(const nvtxEventAttributes_t* eventAttrib)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-aad4ae5d9361"></a><code>typedef void (NVTX_API * nvtxMarkW_impl_fntype)(const wchar_t* message)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-a6baa23386a7"></a><code>typedef void (NVTX_API * nvtxNameClCommandQueueA_fakeimpl_fntype)(nvtx_cl_command_queue command_queue, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-e46c6525c4c0"></a><code>typedef void (NVTX_API * nvtxNameClCommandQueueW_fakeimpl_fntype)(nvtx_cl_command_queue command_queue, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-d86d7fa89ffc"></a><code>typedef void (NVTX_API * nvtxNameClContextA_fakeimpl_fntype)(nvtx_cl_context context, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-85efe58454c6"></a><code>typedef void (NVTX_API * nvtxNameClContextW_fakeimpl_fntype)(nvtx_cl_context context, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-48a4ee8f5629"></a><code>typedef void (NVTX_API * nvtxNameClDeviceA_fakeimpl_fntype)(nvtx_cl_device_id device, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-a636bd1cbad4"></a><code>typedef void (NVTX_API * nvtxNameClDeviceW_fakeimpl_fntype)(nvtx_cl_device_id device, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-f50454db4761"></a><code>typedef void (NVTX_API * nvtxNameClEventA_fakeimpl_fntype)(nvtx_cl_event evnt, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-d43941329f59"></a><code>typedef void (NVTX_API * nvtxNameClEventW_fakeimpl_fntype)(nvtx_cl_event evnt, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-a4beaa365950"></a><code>typedef void (NVTX_API * nvtxNameClMemObjectA_fakeimpl_fntype)(nvtx_cl_mem memobj, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-65862452d1e3"></a><code>typedef void (NVTX_API * nvtxNameClMemObjectW_fakeimpl_fntype)(nvtx_cl_mem memobj, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-96bb6802ac8c"></a><code>typedef void (NVTX_API * nvtxNameClProgramA_fakeimpl_fntype)(nvtx_cl_program program, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-514fe8e86310"></a><code>typedef void (NVTX_API * nvtxNameClProgramW_fakeimpl_fntype)(nvtx_cl_program program, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-33cd1cfa5a3c"></a><code>typedef void (NVTX_API * nvtxNameClSamplerA_fakeimpl_fntype)(nvtx_cl_sampler sampler, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-175199f79481"></a><code>typedef void (NVTX_API * nvtxNameClSamplerW_fakeimpl_fntype)(nvtx_cl_sampler sampler, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-64b21dcf074c"></a><code>typedef void (NVTX_API * nvtxNameCuContextA_fakeimpl_fntype)(nvtx_CUcontext context, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-c6668be47e5e"></a><code>typedef void (NVTX_API * nvtxNameCuContextW_fakeimpl_fntype)(nvtx_CUcontext context, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-2d65540e4720"></a><code>typedef void (NVTX_API * nvtxNameCuDeviceA_fakeimpl_fntype)(nvtx_CUdevice device, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-c2836612d36a"></a><code>typedef void (NVTX_API * nvtxNameCuDeviceW_fakeimpl_fntype)(nvtx_CUdevice device, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-3e9ceafbd710"></a><code>typedef void (NVTX_API * nvtxNameCuEventA_fakeimpl_fntype)(nvtx_CUevent event, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-8f2504cec0ac"></a><code>typedef void (NVTX_API * nvtxNameCuEventW_fakeimpl_fntype)(nvtx_CUevent event, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-ed4a7693b12d"></a><code>typedef void (NVTX_API * nvtxNameCudaDeviceA_impl_fntype)(int device, const char* name)</code> | <code>nvtxImplCudaRt_v3.h</code> |
| <a id="decision-173e4749fa5d"></a><code>typedef void (NVTX_API * nvtxNameCudaDeviceW_impl_fntype)(int device, const wchar_t* name)</code> | <code>nvtxImplCudaRt_v3.h</code> |
| <a id="decision-9a84e0b1ee0f"></a><code>typedef void (NVTX_API * nvtxNameCudaEventA_fakeimpl_fntype)(nvtx_cudaEvent_t event, const char* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-246772c3cce1"></a><code>typedef void (NVTX_API * nvtxNameCudaEventA_impl_fntype)(cudaEvent_t event, const char* name)</code> | <code>nvtxImplCudaRt_v3.h</code> |
| <a id="decision-e34f9508263a"></a><code>typedef void (NVTX_API * nvtxNameCudaEventW_fakeimpl_fntype)(nvtx_cudaEvent_t event, const wchar_t* name)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-35a66ca2899c"></a><code>typedef void (NVTX_API * nvtxNameCudaEventW_impl_fntype)(cudaEvent_t event, const wchar_t* name)</code> | <code>nvtxImplCudaRt_v3.h</code> |
| <a id="decision-603dcb4e9b17"></a><code>typedef void (NVTX_API * nvtxRangeEnd_impl_fntype)(nvtxRangeId_t id)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-b26445186977"></a><code>typedef void *doca_gpu_verbs_service_t</code> | <code>doca_gpunetio.h</code> |
| <a id="decision-c0e7314cdb97"></a><code>typedef void* nvtx_CUcontext</code> | <code>nvtxTypes.h</code> |
| <a id="decision-f671e1b617af"></a><code>typedef void* nvtx_CUevent</code> | <code>nvtxTypes.h</code> |
| <a id="decision-ec17fa7671ed"></a><code>typedef void* nvtx_cl_command_queue</code> | <code>nvtxTypes.h</code> |
| <a id="decision-d05eb1d287d4"></a><code>typedef void* nvtx_cl_context</code> | <code>nvtxTypes.h</code> |
| <a id="decision-7bc37097c460"></a><code>typedef void* nvtx_cl_device_id</code> | <code>nvtxTypes.h</code> |
| <a id="decision-e7f4d68f42a9"></a><code>typedef void* nvtx_cl_event</code> | <code>nvtxTypes.h</code> |
| <a id="decision-f07b93b1e900"></a><code>typedef void* nvtx_cl_kernel</code> | <code>nvtxTypes.h</code> |
| <a id="decision-ccee6fdf7ba7"></a><code>typedef void* nvtx_cl_mem</code> | <code>nvtxTypes.h</code> |
| <a id="decision-2fd12432f1bc"></a><code>typedef void* nvtx_cl_platform_id</code> | <code>nvtxTypes.h</code> |
| <a id="decision-ee182c3a42d2"></a><code>typedef void* nvtx_cl_program</code> | <code>nvtxTypes.h</code> |
| <a id="decision-ade7f4eea7f7"></a><code>typedef void* nvtx_cl_sampler</code> | <code>nvtxTypes.h</code> |
| <a id="decision-d6014a84732b"></a><code>typedef void* nvtx_cudaEvent_t</code> | <code>nvtxTypes.h</code> |
| <a id="decision-1bfda0aa751b"></a><code>useShuffledMatrix</code> | <code>trtllm_fused_moe_runner.cu，(useBiasMn)</code> |
| <a id="decision-f2b8645e0b4d"></a><code>use_dp</code> | <code>mixed_comm_decl.cuh，(use_mixed) / (use_tp)</code> |
| <a id="decision-1a2037287276"></a><code>using BwdFunction = std::function&lt;void(LaunchParams&lt;BwdParams&gt;&amp;, const bool)&gt;</code> | <code>ln.h</code> |
| <a id="decision-cb6cedfbf3bd"></a><code>using BwdRegistry = std::unordered_map&lt;FunctionKey, BwdFunction&gt;</code> | <code>ln.h</code> |
| <a id="decision-2de41791a5a7"></a><code>using CublasGemmWrapper = tensorrt_llm::common::CublasMMWrapper</code> | <code>lora.h</code> |
| <a id="decision-4dfd656b3853"></a><code>using Cvec = layer_norm::Vec&lt;compute_t, NUM_ELTS&gt;</code> | <code>ln_kernel_traits.h</code> |
| <a id="decision-d038cad5f267"></a><code>using DefaultOptions = std::tuple&lt;&gt;</code> | <code>options.hpp</code> |
| <a id="decision-798881609482"></a><code>using ExpertSelectParams = typename ExpertSelectPolicy::template Params&lt;OutputT&gt;</code> | <code>RoutingKernel.h</code> |
| <a id="decision-b2dbd00f193b"></a><code>using FwdFunction = std::function&lt;void(LaunchParams&lt;FwdParams&gt;&amp;, const bool)&gt;</code> | <code>ln.h</code> |
| <a id="decision-feaa9dbd1116"></a><code>using FwdRegistry = std::unordered_map&lt;FunctionKey, FwdFunction&gt;</code> | <code>ln.h</code> |
| <a id="decision-a6c08046ce4e"></a><code>using Ivec = layer_norm::Vec&lt;input_t, NUM_ELTS&gt;</code> | <code>ln_kernel_traits.h</code> |
| <a id="decision-2a50d253385d"></a><code>using Mvec = layer_norm::Vec&lt;mask_t, NUM_ELTS&gt;</code> | <code>ln_kernel_traits.h</code> |
| <a id="decision-79cc56bca837"></a><code>using Operator = TaggedMmaOp</code> | <code>mma.h</code> |
| <a id="decision-6d81aa6b48da"></a><code>using Ovec = layer_norm::Vec&lt;output_t, NUM_ELTS&gt;</code> | <code>ln_kernel_traits.h</code> |
| <a id="decision-5d1095cb55d4"></a><code>using Reducer = layer_norm::Reducer&lt;compute_t_, 1, 1, 1&gt;</code> | <code>ln_kernel_traits.h</code> |
| <a id="decision-69cf86e2d5a7"></a><code>using Rvec = layer_norm::Vec&lt;residual_t, NUM_ELTS&gt;</code> | <code>ln_kernel_traits.h</code> |
| <a id="decision-f14cf43e0027"></a><code>using SparseFwdArgT = std::conditional_t&lt;is_decode_v&lt;FWD_MODE&gt;, SparseAttnDecodeParams, SparseAttnFwdParams&gt;</code> | <code>params.h</code> |
| <a id="decision-ba2a9ecba386"></a><code>using TaggedOperator = MmaOp</code> | <code>mma.h</code> |
| <a id="decision-800718303fb9"></a><code>using Wvec = layer_norm::Vec&lt;weight_t, NUM_ELTS&gt;</code> | <code>ln_kernel_traits.h</code> |
| <a id="decision-71727b017a08"></a><code>using add_option_t = typename detail::add_option_impl&lt;Option&lt;kTag, Value&gt;, std::tuple&lt;Options...&gt;&gt;::options</code> | <code>options.hpp</code> |
| <a id="decision-86cb372b1608"></a><code>using am_deleter_t = std::function&lt;void(void *request, void *buffer)&gt;</code> | <code>ucx_utils.h</code> |
| <a id="decision-ca9e07f83c1e"></a><code>using false_type = integral_constant&lt;bool, false&gt;</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-6e742b6f170e"></a><code>using find_option_t = typename detail::find_option_impl&lt;kTag, Default, std::tuple&lt;Options...&gt;&gt;::option_value</code> | <code>options.hpp</code> |
| <a id="decision-6aaad5984eba"></a><code>using find_option_t = typename find_option&lt;kTag, Default, Options...&gt;::option_value</code> | <code>fmha_options.hpp</code> |
| <a id="decision-78997f31c6f7"></a><code>using options = std::tuple&lt;Options..., NewOption&gt;</code> | <code>options.hpp</code> |
| <a id="decision-f53cdace9c5e"></a><code>using reduce_t = typename layer_norm::TypeToVec2&lt;compute_t&gt;::Type</code> | <code>ln_kernel_traits.h</code> |
| <a id="decision-356f51b580d9"></a><code>using true_type = integral_constant&lt;bool, true&gt;</code> | <code>nvrtc_std.cuh，defined(NVRTC_JIT_COMPILATION)</code> |
| <a id="decision-002d569563cd"></a><code>v.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-cd2a1f4077ff"></a><code>v.scalar_type() == q_type</code> | <code>flash_api.cpp</code> |
| <a id="decision-f797ba1220a8"></a><code>validElemsPerHead % 16 == 0</code> | <code>storeRotatedPairsForQ 当 !(IS_MLA)</code> |
| <a id="decision-3033baa85aba"></a><code>validElemsPerHead &gt;= headElems - exactDiv(headElems, nbQParts)</code> | <code>storeRotatedPairsForQ 当 !(IS_MLA) ∧ (validElemsPerHead &lt; headElems)</code> |
| <a id="decision-4fe764cb136d"></a><code>valid_it != valid_cfgs.end()</code> | <code>trtllm_fused_moe_kernel_launcher.cu</code> |
| <a id="decision-f2a5922ae70a"></a><code>vbias.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-0cc2ca1f8cfc"></a><code>vcache.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-119fd3d77286"></a><code>vec_size % 16 == 0</code> | <code>flashinfer::vec_t&lt;__nv_fp8_e4m3,vec_size&gt;</code> <br> <code>flashinfer::vec_t&lt;__nv_fp8_e5m2,vec_size&gt;</code> |
| <a id="decision-93624d7f4c69"></a><code>vec_size % 32 == 0</code> | <code>flashinfer::vec_t&lt;__nv_fp4_e2m1,vec_size&gt; 当 &amp;&amp; defined(FLASHINFER_ENABLE_FP4_E2M1) &amp;&amp; CUDA_VERSION &gt;= 12080</code> |
| <a id="decision-080c021085ca"></a><code>w_high.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-5c41510f2c66"></a><code>w_low.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-23142535d9db"></a><code>wc != NULL</code> | <code>p2p.cc</code> |
| <a id="decision-8846acabf31a"></a><code>weight.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-49c734e3d030"></a><code>weight.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-baee39965ace"></a><code>weight.is_cuda(</code> | <code>fused_dense.cpp</code> |
| <a id="decision-8cb6591156e6"></a><code>weight_gamma.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-bcb63d4a80a7"></a><code>x.device().is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-3238d0e8575f"></a><code>x.is_contiguous()</code> | <code>entry.cc</code> |
| <a id="decision-409b7153f678"></a><code>x.is_cuda(</code> | <code>ln_api.cpp</code> |
| <a id="decision-b1863cbb7caf"></a><code>x.is_cuda() &amp;&amp; weight.is_cuda()</code> | <code>entry.cc</code> |
| <a id="decision-5738c7cac369"></a><code>x0.is_cuda(</code> | <code>ln_api.cpp</code> |
| <a id="decision-b7fb33c26eda"></a><code>x0_subset.is_cuda(</code> | <code>ln_api.cpp，(x0_subset_.has_value())</code> |
| <a id="decision-63618a39554d"></a><code>x1.is_cuda(</code> | <code>ln_api.cpp，(x1_.has_value())</code> |
| <a id="decision-ac455bb4518c"></a><code>y.device().is_cuda()</code> | <code>entry.cc，(output.has_value())</code> |
| <a id="decision-159d50095781"></a><code>y.get_device() == q.get_device()</code> | <code>entry.cc，(output.has_value())</code> |
| <a id="decision-926d64e2f4ff"></a><code>y.is_contiguous()</code> | <code>entry.cc，(output.has_value())</code> |
| <a id="decision-7c81ba4d1995"></a><code>z_subset.is_cuda(</code> | <code>ln_api.cpp，(x0_subset_.has_value())</code> |
| <a id="decision-536375df5dca"></a><code>{OBJ_SEG, DRAM_SEG, VRAM_SEG}</code> | <code>engine_impl.h</code> |
| <a id="decision-bf5aa987daa7"></a><code>{val}</code> | <code>envUtils.cpp</code> |

固定源码示例。[flash_api.cpp L370](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/flash_attn/flash_api.cpp#L370) · [flash_api.cpp L583](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/flash_attn/flash_api.cpp#L583)

### 存储空间、地址与对齐

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-b9544600380a"></a><code>!Kernel_traits::Share_Q_K_smem</code> | <code>FLASH_NAMESPACE::run_flash_splitkv_fwd</code> |
| <a id="decision-8f46003d1c5d"></a><code>!grpLoadV &#124;&#124; sizeof(SharedMem::VSmemBuffer::Elem) / cacheElemSize * SharedMem::VSmemBuffer::cols == headElems</code> | <code>smemXVPartGemm 当 !(IS_MLA)</code> |
| <a id="decision-861be20b75c2"></a><code>((Br / Bc) &gt;= 2)</code> | <code>〈x〉 当 (kStage &gt; 1)；x 取 launch_flash_attn_mma_stages_split_q_shared_qkv、launch_flash_attn_mma_stages_split_q_shared_qkv_Os2g、launch_flash_attn_mma_stages_split_q_shared_qkv_acc_f32、launch_flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr、launch_flash_attn_mma_stages_split_q_shared_qkv_swizzle_q、launch_flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk、launch_flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv</code> |
| <a id="decision-e2e22fd07bcd"></a><code>(isMLA &#124;&#124; validElemsPerHead &lt;= 256) &amp;&amp; (sizeof(CacheElem) * validElemsPerHead) % 16 == 0</code> | <code>mha.h</code> |
| <a id="decision-73f4969fde1d"></a><code>(kPersistQg2s &amp; kShareSmemQKV) == 0</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> |
| <a id="decision-8970738d91ba"></a><code>(mha::is_same_v&lt;KElemType, half&gt; &#124;&#124; mha::is_same_v&lt;KElemType, __nv_bfloat16&gt; &#124;&#124; mha::is_same_v&lt;KElemType, int8_t&gt; &#124;&#124; mha::is_same_v&lt;KElemType, __nv_fp8_e4m3&gt;)</code> | <code>smemQKPartGemm 当 !(IS_MLA) &amp;&amp; !ENABLE_4BIT_KV_CACHE</code> |
| <a id="decision-378c2e930797"></a><code>(mha::is_same_v&lt;VElemType, half&gt; &#124;&#124; mha::is_same_v&lt;VElemType, __nv_bfloat16&gt; &#124;&#124; mha::is_same_v&lt;VElemType, int8_t&gt; &#124;&#124; mha::is_same_v&lt;VElemType, __nv_fp8_e4m3&gt;)</code> | <code>smemXVPartGemm 当 !(IS_MLA) &amp;&amp; !ENABLE_4BIT_KV_CACHE</code> |
| <a id="decision-5f81a046a380"></a><code>(offset + problem_idx * (alignment - 1)) / alignment * alignment</code> | <code>math.cuh</code> |
| <a id="decision-867a7b2b5a63"></a><code>16 &lt;= alignof(max_align_t)</code> | <code>uploadWork 当 else of ((__cplusplus &gt;= 201103L) &#124;&#124; (defined(_MSC_VER) &amp;&amp; _MSVC_LANG &gt;= 201103L)) ∧ (plan-&gt;workStorageType)</code> |
| <a id="decision-6ff901fed238"></a><code>8*sizeof(UInt) &lt;= 64</code> | <code>reverseSubBits 当 (nSubBits &gt;= 16 &amp;&amp; 8*sizeof(UInt) == nSubBits) / (8*sizeof(UInt))</code> |
| <a id="decision-a59599295dea"></a><code>A_PAD == 0 &amp;&amp; B_PAD &gt;= 0 &amp;&amp; B_PAD % 8 == 0</code> | <code>hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_tn_swizzle_x4_kernel</code> |
| <a id="decision-8150a894bd59"></a><code>Br &gt;= Bc</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> |
| <a id="decision-2f5d0969099c"></a><code>Br &gt;= Bc</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-42ea054f8514"></a><code>CUTE_STATIC_ASSERT(kNumTMAAlignmentBytes % sizeof(ElementSFLoad) == 0, "element_size must be a multiple of 16")</code> | <code>builder.cuh</code> |
| <a id="decision-1d6c406d4915"></a><code>GmmaAccCoreMat::cols == 2 &amp;&amp; sizeof(InputElem) == 2</code> | <code>saveTransposedOutput 当 !(IS_MLA) &amp;&amp; SWAP_AB &amp;&amp; else of (CACHE_ELEM_ENUM == 0) and (CACHE_ELEM_ENUM == 2) ∧ m &lt; Gemm1Acc::rows / n &lt; Gemm1Acc::cols / i &lt; GmmaAccCoreMat::rows</code> |
| <a id="decision-7ac04daac013"></a><code>KTraits::NUM_MMA_D_QK % (2 * KTraits::NUM_WARPS_Q) == 0</code> | <code>k_smem_inplace_apply_rotary 当 (KTraits::NUM_MMA_D_QK == 4 &amp;&amp; KTraits::NUM_WARPS_Q == 4)</code> |
| <a id="decision-2be07ee17246"></a><code>KTraits::NUM_MMA_D_QK % 4 == 0</code> | <code>q_smem_inplace_apply_rotary 当 (get_warp_idx_kv&lt;KTraits&gt;(tid.z) == 0)</code> <br> <code>q_smem_inplace_apply_rotary_with_pos 当 (get_warp_idx_kv&lt;KTraits&gt;(tid.z) == 0)</code> |
| <a id="decision-c47cf5f55af2"></a><code>KTraits::NUM_MMA_KV % 2 == 0</code> | <code>k_smem_inplace_apply_rotary 当 (KTraits::NUM_MMA_D_QK == 4 &amp;&amp; KTraits::NUM_WARPS_Q == 4)</code> |
| <a id="decision-202caefd3df3"></a><code>KTraits::NUM_WARPS_KV == 1</code> | <code>k_smem_inplace_apply_rotary 当 (KTraits::NUM_MMA_D_QK == 4 &amp;&amp; KTraits::NUM_WARPS_Q == 4)</code> |
| <a id="decision-f4f08e7141d8"></a><code>KV::scale_to_ue8m0(reinterpret_cast&lt;const float*&gt;(scale_base)&#91;blk&#93;)</code> | <code>scale_mma.cuh，(KV::SCALE_FORMAT == ScaleFormat::ARBITRARY_FP32) / (KV::SCALE_IN_KV_SMEM)</code> |
| <a id="decision-acf918f515e2"></a><code>K_STAGE &gt;= 2</code> | <code>hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_tn_swizzle_x4_kernel</code> |
| <a id="decision-8f786d24231b"></a><code>KernelParams::MaxNumExperts / sizeof(int32_t) &lt;= WarpSize</code> | <code>moe::dev::routing::routingLlama4::routingIndicesWarpKernel</code> |
| <a id="decision-4e88230d96be"></a><code>MAXCHANNELS &lt;= sizeof(*comm-&gt;connectRecv)*8</code> | <code>commAlloc</code> |
| <a id="decision-ff01fda4b39b"></a><code>MAXCHANNELS &lt;= sizeof(*comm-&gt;connectSend)*8</code> | <code>commAlloc</code> |
| <a id="decision-046cbd51ef6a"></a><code>MMA_M == 16 &amp;&amp; MMA_N == 8 &amp;&amp; MMA_K == 16</code> | <code>hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_tn_swizzle_x4_kernel</code> |
| <a id="decision-e8a3b398c792"></a><code>MMA_TILE_M == 2 &amp;&amp; MMA_TILE_N == 4</code> | <code>hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_tn_swizzle_x4_kernel</code> |
| <a id="decision-81f3cf1015c5"></a><code>N &gt; 0</code> | <code>flashinfer::mamba::PackedAligned</code> |
| <a id="decision-2d5ba71d1a3f"></a><code>NUM_OF_TOKENS_PER_CHUNK % sizeof(rdma_to_attn_map_load_t) == 0</code> | <code>hybrid_ep.cuh</code> <br> <code>hybrid_ep::S2G_warp_group_device_function</code> <br> <code>hybrid_ep::inter_node_N2N_warp_group_device_function</code> <br> <code>hybrid_ep::intra_node_red_warp_group_device_function</code> |
| <a id="decision-e26a4012bcae"></a><code>N_HG * HPB * D_ROPE * sizeof(bf16) &lt;= SMEM_W_FP8_MG</code> | <code>SmemLayoutMG</code> |
| <a id="decision-1dc878b5aea5"></a><code>SPEC_Q_SEQ_LEN &lt;= sizeof(MaskType) * 8</code> | <code>warpGrpApplyMask 当 !(IS_MLA) &amp;&amp; SWAP_AB &amp;&amp; SPEC_DEC</code> |
| <a id="decision-348aeb4a2be8"></a><code>SharedMem::XSmemBuffer::rows == 8 * InstAcc::rows * WarpAcc::rows</code> | <code>smemXVPartGemm 当 !(IS_MLA)</code> |
| <a id="decision-544236046db1"></a><code>SharedMemA::regQParts &lt;= SharedMemA::shmQParts</code> | <code>Producer::loadQ 当 IS_MLA &amp;&amp; USE_REG_Q</code> |
| <a id="decision-0fad013c1cd8"></a><code>SharedMemA::regQParts &gt; 0</code> | <code>Producer::compute 当 IS_MLA &amp;&amp; USE_REG_Q ∧ true</code> |
| <a id="decision-f4708547e065"></a><code>SharedMemB::nbAccRowMaxSumCopies == ctaShape.x</code> | <code>Consumer 当 IS_MLA</code> |
| <a id="decision-241e48741147"></a><code>TOTAL &lt;= 101376</code> | <code>SmemLayout</code> <br> <code>SmemLayoutMG</code> |
| <a id="decision-b2f32801d1b2"></a><code>WARP_TILE_M == 4 &amp;&amp; WARP_TILE_M == 4 &amp;&amp; WARP_TILE_K == 2</code> | <code>hgemm_mma_m16n8k16_mma2x4_warp4x4x2_stages_dsmem_tn_swizzle_x4_kernel</code> |
| <a id="decision-4dc25d7dd10d"></a><code>WarpKernelSmemStride == WarpSize + 1</code> | <code>moe::dev::routing::routingLlama4::routingIndicesWarpKernel</code> |
| <a id="decision-696adf5a888a"></a><code>alignof(IPC_KEY) == alignof(cudaIpcMemHandle_t</code> | <code>vllm_custom_all_reduce.cuh，vllm</code> |
| <a id="decision-bc2f0ff142d3"></a><code>alignof(IPC_KEY) == alignof(cudaIpcMemHandle_t)</code> | <code>vllm_custom_all_reduce.cuh</code> |
| <a id="decision-81429ca1a26d"></a><code>alignof(Impl) &lt;= alignof(Storage)</code> | <code>ncclCoopAny::* get_vtable 当 &amp;&amp; NCCL_CHECK_CUDACC</code> |
| <a id="decision-2dac12dee957"></a><code>cacheHeadPartElems &gt;= gmma::instM</code> | <code>transposeVTile 当 !(IS_MLA) &amp;&amp; else of (SWAP_AB) ∧ m &lt; exactDiv(SharedMem::VTBuffer::rows, gmma::instM)</code> |
| <a id="decision-1a2b6e455ae3"></a><code>ceil_div(x, alignment) * alignment</code> | <code>math.cuh</code> |
| <a id="decision-689cb6163213"></a><code>cols &lt;= warp_size</code> | <code>smemRotateInplace 当 !(IS_MLA) &amp;&amp; 0 ∧ (cols &lt;= warp_size)</code> |
| <a id="decision-e897c0258279"></a><code>comm-&gt;sharedRes-&gt;proxyState == nullptr</code> | <code>proxy.cc</code> |
| <a id="decision-81e0ad51d0bc"></a><code>const_cast&lt;ControlRequestPool &amp;&gt;(control_request_pool_).allocate(needed_size, req_id)</code> | <code>libfabric_rail.cpp</code> |
| <a id="decision-f1860519cff7"></a><code>const_cast&lt;DataRequestPool &amp;&gt;(data_request_pool_).allocate(op_type, req_id)</code> | <code>libfabric_rail.cpp</code> |
| <a id="decision-6667fb18d524"></a><code>ctaSize &gt;= sizeof(smem.ctaRowMax) / sizeof(float)</code> | <code>mha.cu，!(IS_MLA) &amp;&amp; CTA_ROW_MAX_BACKWARD_METHOD != 0</code> |
| <a id="decision-be3042f3f225"></a><code>ctaSize &gt;= sizeof(smem.ctaRowMaxBwdBarriers) / sizeof(SharedMem::Barrier)</code> | <code>mha.cu，!(IS_MLA) &amp;&amp; CTA_ROW_MAX_BACKWARD_METHOD == 3</code> |
| <a id="decision-0f3767d9435d"></a><code>ctaSize &gt;= uint32_t(sizeof(smem.xBarriers) / sizeof(CtaBarrierPair))</code> | <code>mha.cu，!(IS_MLA)</code> |
| <a id="decision-751a0c37224e"></a><code>gemmKSplit % 4 == 0</code> | <code>smemQKPartGemm 当 !(IS_MLA) &amp;&amp; ENABLE_4BIT_KV_CACHE</code> |
| <a id="decision-cef1d483bebf"></a><code>grpLoadV &#124;&#124; sizeof(SharedMem::VSmemBuffer::Elem) / cacheElemSize * SharedMem::VSmemBuffer::cols == warpTile.x</code> | <code>smemXVPartGemm 当 !(IS_MLA)</code> |
| <a id="decision-5d37006a4da8"></a><code>head_size % alignment == 0</code> | <code>flash_api.cpp</code> |
| <a id="decision-f8099506d0af"></a><code>head_size_v % alignment == 0</code> | <code>flash_api.cpp</code> |
| <a id="decision-880ac950079d"></a><code>inputSeqLen == 1</code> | <code>smemRotateInplace 当 !(IS_MLA) &amp;&amp; 0</code> |
| <a id="decision-9b144b0b0d24"></a><code>is_rmem&lt;FrgTensorO&gt;::value</code> | <code>mainloop_mma.cuh</code> |
| <a id="decision-0b1941d304db"></a><code>k % alignment == 0</code> | <code>nvfp4_scaled_mm_kernels.cu</code> |
| <a id="decision-5bfb91b022b8"></a><code>kCanPrefetchQs2r &amp;&amp; kNumPrefetchQs2r &gt; 1</code> | <code>〈x〉 当 j &lt; kWarpTileHeadDimV；x 取 flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel、flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel、flash_attn_mma_stages_split_q_shared_qkv_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-899e40013385"></a><code>kElemsPerThread * sizeof(T) == 16</code> | <code>ffpa::tma::wait_and_repack_tmp_to_dst 当 defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ &gt;= 900</code> |
| <a id="decision-c0c83f7937e1"></a><code>kEx == 2</code> | <code>smemXVPartGemm 当 !(IS_MLA) &amp;&amp; ENABLE_4BIT_KV_CACHE ∧ s &lt; gemmKSplit</code> |
| <a id="decision-19a4c4003635"></a><code>kExK == 1</code> | <code>smemQKPartGemm 当 !(IS_MLA) &amp;&amp; ENABLE_4BIT_KV_CACHE</code> |
| <a id="decision-d4e7bd9daa5e"></a><code>kHeadDim &lt;= 256</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> |
| <a id="decision-71b9fab4612f"></a><code>kHeadDim &lt;= 512</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-8ab9375cbfe4"></a><code>kHeadDim &gt;= 32</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-0643519cf0b0"></a><code>kMmaAtomM == 16 &amp;&amp; kMmaAtomN == 8 &amp;&amp; kMmaAtomK == 16</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> |
| <a id="decision-0abfb9803158"></a><code>kMmaAtomM == 16 &amp;&amp; kMmaAtomN == 8 &amp;&amp; kMmaAtomK == 16</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-d2edc157fdf3"></a><code>kMmaTileSeqLenP &lt;= 8 &amp;&amp; kMmaTileHeadDimV == 1</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> |
| <a id="decision-2b6c46e84711"></a><code>kMmaTileSeqLenP &lt;= 8 &amp;&amp; kMmaTileHeadDimV == 1</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-70aa80bd143b"></a><code>kMmaTileSeqLenQ &lt;= 8 &amp;&amp; kMmaTileSeqLenK == 1</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> |
| <a id="decision-286426f9497b"></a><code>kMmaTileSeqLenQ &lt;= 8 &amp;&amp; kMmaTileSeqLenK == 1</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-70f136ab1e8a"></a><code>kNumElements == 1 &#124;&#124; kNumElements == 2 &#124;&#124; kNumElements == 4 &#124;&#124; kNumElements == 8 &#124;&#124; kNumElements == 16 &#124;&#124; kNumElements == 32 &#124;&#124; kNumElements == 64 &#124;&#124; kNumElements == 128</code> | <code>kerutils::tmem_ld_32dp32bNx</code> <br> <code>kerutils::tmem_st_32dp32bNx</code> |
| <a id="decision-d6114b5399b3"></a><code>kNumReplications == 1 &#124;&#124; kNumReplications == 2 &#124;&#124; kNumReplications == 4 &#124;&#124; kNumReplications == 8 &#124;&#124; kNumReplications == 16 &#124;&#124; kNumReplications == 32</code> | <code>kerutils::tmem_ld_16dp256bNx</code> |
| <a id="decision-c2e73fb068b4"></a><code>kNumReplications == 1 &#124;&#124; kNumReplications == 2 &#124;&#124; kNumReplications == 4 &#124;&#124; kNumReplications == 8 &#124;&#124; kNumReplications == 16 &#124;&#124; kNumReplications == 32 &#124;&#124; kNumReplications == 64</code> | <code>kerutils::tmem_ld_16dp128bNx</code> |
| <a id="decision-48b510daff91"></a><code>kOStorageAccFloat32 == 0 &#124;&#124; kOStorageAccFloat32 == 1</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> |
| <a id="decision-fbf51aa29753"></a><code>kOStorageAccFloat32 == 0 &#124;&#124; kOStorageAccFloat32 == 1</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-ad73e10cb4c6"></a><code>kPadK &gt;= 0 &amp;&amp; kPadK % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> |
| <a id="decision-c36849c07b8b"></a><code>kPadK &gt;= 0 &amp;&amp; kPadK % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-ec64240effd9"></a><code>kPadQ &gt;= 0 &amp;&amp; kPadQ % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> |
| <a id="decision-13ffe02c9076"></a><code>kPadQ &gt;= 0 &amp;&amp; kPadQ % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-dd0ecd9c9bd7"></a><code>kPadV &gt;= 0 &amp;&amp; kPadV % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> |
| <a id="decision-586b19044d3b"></a><code>kPadV &gt;= 0 &amp;&amp; kPadV % 8 == 0</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-d8f33df49b4c"></a><code>kPersistQs2r == 1</code> | <code>ffpa::prefill::check_small_d_compiling_states 当 (kShareSmemQKV)</code> |
| <a id="decision-3fd80c6e4c62"></a><code>kShareSmemQKV == 0 &#124;&#124; kShareSmemQKV == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-0c6cbd2845d7"></a><code>kStage &lt; 3 &amp;&amp; kStage &gt; 0</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> |
| <a id="decision-0eb36dc04da5"></a><code>kStage &gt; 0 &amp;&amp; kStage &lt; 3</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-9a0f61494d0a"></a><code>kWarpTileSeqLenP == 1</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> |
| <a id="decision-e2c295b486d1"></a><code>kWarpTileSeqLenP == 1</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-f0713bbf9746"></a><code>kWarpTileSeqLenP == 1</code> | <code>〈x〉 当 tile_K_seqlen &lt; Tc / tile_V_Bc &lt; (Bc / kMmaAtomK)；x 取 flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel、flash_attn_mma_stages_split_q_shared_kv_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel、flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel、flash_attn_mma_stages_split_q_shared_qkv_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-23c49388dfc4"></a><code>kWarpTileSeqLenP == 1</code> | <code>〈x〉 当 tile_K_seqlen &lt; Tc；x 取 flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel、flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel、flash_attn_mma_stages_split_q_shared_kv_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel、flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel、flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel、flash_attn_mma_stages_split_q_shared_qkv_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-78576a3b21fd"></a><code>kWarpTileSeqLenP == 1 &amp;&amp; kWarpTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV))</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> |
| <a id="decision-811c2e57d5f8"></a><code>kWarpTileSeqLenP == 1 &amp;&amp; kWarpTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV))</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-78e021f49985"></a><code>kWarpTileSeqLenQ == 1</code> | <code>〈x〉 当 tile_K_seqlen &lt; Tc / tile_K_d &lt; (kHeadDim / kMmaAtomK) / (kCanPrefetchQs2r)；x 取 flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel、flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel、flash_attn_mma_stages_split_q_shared_kv_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> |
| <a id="decision-79049692c276"></a><code>kWarpTileSeqLenQ == 1</code> | <code>〈x〉 当 tile_K_seqlen &lt; Tc / tile_K_d &lt; (kHeadDim / kMmaAtomK)；x 取 flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel、flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel、flash_attn_mma_stages_split_q_shared_qkv_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-cde3ed1b8810"></a><code>kWarpTileSeqLenQ == 1</code> | <code>〈x〉 当 tile_K_seqlen &lt; Tc；x 取 flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel、flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel、flash_attn_mma_stages_split_q_shared_kv_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel、flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel、flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel、flash_attn_mma_stages_split_q_shared_qkv_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel、flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-30d1bea091e2"></a><code>kWarpTileSeqLenQ == 1 &amp;&amp; kWarpTileSeqLenK &lt;= 16</code> | <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_kv_swizzle_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_Os2g_kernel</code> |
| <a id="decision-5175ab66d840"></a><code>kWarpTileSeqLenQ == 1 &amp;&amp; kWarpTileSeqLenK &lt;= 16</code> | <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_acc_f32_rr_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_q_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qk_kernel</code> <br> <code>flash_attn_mma_stages_split_q_shared_qkv_swizzle_qkv_kernel</code> |
| <a id="decision-5610cb492ef9"></a><code>k_alignment % 32 == 0</code> | <code>layout.hpp，DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-6d70a97a2f0f"></a><code>mha::is_same_v&lt;InputElem, half&gt;</code> | <code>smemRotateInplace 当 !(IS_MLA) &amp;&amp; 0</code> |
| <a id="decision-52e8ed73ea50"></a><code>mha::is_same_v&lt;InputElem, half&gt; &#124;&#124; mha::is_same_v&lt;InputElem, __nv_bfloat16&gt;</code> | <code>smemQKPartGemm 当 !(IS_MLA)</code> <br> <code>smemXVPartGemm 当 !(IS_MLA)</code> |
| <a id="decision-0513ca308925"></a><code>mha::is_same_v&lt;KElemType, __nv_fp4_e2m1&gt;</code> | <code>smemQKPartGemm 当 !(IS_MLA) &amp;&amp; else of (!ENABLE_4BIT_KV_CACHE)</code> |
| <a id="decision-69478080f9b3"></a><code>mha::is_same_v&lt;VElemType, __nv_fp4_e2m1&gt;</code> | <code>smemXVPartGemm 当 !(IS_MLA) &amp;&amp; else of (!ENABLE_4BIT_KV_CACHE)</code> |
| <a id="decision-0e0e6b06ec58"></a><code>mnEx == 2</code> | <code>smemXVPartGemm 当 !(IS_MLA) &amp;&amp; ENABLE_4BIT_KV_CACHE ∧ s &lt; gemmKSplit</code> |
| <a id="decision-14c8858ef972"></a><code>n % alignment == 0</code> | <code>nvfp4_scaled_mm_kernels.cu</code> |
| <a id="decision-77c6f6104f5a"></a><code>nbBars == nbBarsRef</code> | <code>SharedMemA::invalidateBarriers 当 IS_MLA &amp;&amp; !defined(__CUDACC_RTC__)</code> <br> <code>SharedMemB::invalidateBarriers 当 IS_MLA &amp;&amp; !defined(__CUDACC_RTC__)</code> |
| <a id="decision-ad05f17b53f0"></a><code>nbParts % 2 == 0</code> | <code>smemRotateInplace 当 !(IS_MLA) &amp;&amp; 0</code> |
| <a id="decision-8860bc837540"></a><code>nbThrdsPerInstNBase * RegColWiseVec::size == exactDiv(ShmQWiseVec::size, GmmaAccCoreMat::cols)</code> | <code>loadGmemColWiseVecWithDup 当 !(IS_MLA) &amp;&amp; SWAP_AB ∧ i &lt; exactDiv(ShmQWiseVec::size, gmma::instNBase)</code> |
| <a id="decision-d1f622d13125"></a><code>nbValidRows &lt;= SharedMem::XSmemBuffer::rows</code> | <code>mha.cu，!(IS_MLA) &amp;&amp; else of (SPEC_DEC)</code> |
| <a id="decision-9c8e24e39e81"></a><code>nbXBuf == nbVBuf</code> | <code>SharedMem 当 !(IS_MLA)</code> |
| <a id="decision-5f012486f1ed"></a><code>nbXBuffers == 1</code> | <code>SharedMem 当 !(IS_MLA)</code> |
| <a id="decision-09c1b048d08f"></a><code>num_stages_smem &lt;= bdx</code> | <code>flashinfer::BatchDecodeWithPagedKVCacheDevice</code> <br> <code>flashinfer::BatchDecodeWithPagedKVCacheKernelMLA</code> |
| <a id="decision-14e904558ef3"></a><code>offsetof(struct ncclComm, endMagic) == sizeof(struct ncclComm) - sizeof(uint64_t)</code> | <code>comm.h</code> |
| <a id="decision-d9cfa030b51b"></a><code>reinterpret_cast&lt;const float*&gt;(scale_base)&#91;blk&#93;</code> | <code>scale_mma.cuh，(KV::SCALE_IN_KV_SMEM)</code> |
| <a id="decision-bc82f83e21a4"></a><code>reqSize &lt;= sizeof(hdr.data</code> | <code>proxy.cc</code> |
| <a id="decision-4576cb2f736c"></a><code>scale_base&#91;blk&#93;</code> | <code>scale_mma.cuh，(KV::SCALE_FORMAT == ScaleFormat::ARBITRARY_FP32) / (KV::SCALE_IN_KV_SMEM)</code> |
| <a id="decision-a9d393ae41fc"></a><code>sf.stride(-1) == get_tma_aligned_size(mn, sf.element_size(</code> | <code>layout.hpp，(tma_stride_check)</code> |
| <a id="decision-fd6a02dc6162"></a><code>sharedProxyState-&gt;refCount == 0</code> | <code>proxy.cc，(sharedProxyState)</code> |
| <a id="decision-4263239a9514"></a><code>shared_output_tensor.device().is_cuda()</code> | <code>entry.cc，(shared_output.has_value())</code> |
| <a id="decision-8b4e6f332f4d"></a><code>shared_output_tensor.dtype() == torch::kBFloat16</code> | <code>entry.cc，(shared_output.has_value())</code> |
| <a id="decision-bfca2b882dde"></a><code>shared_output_tensor.is_contiguous()</code> | <code>entry.cc，(shared_output.has_value())</code> |
| <a id="decision-2e5be35e53eb"></a><code>sizeof(Acc)/sizeof(Elt) == sizeof(AccPack)/sizeof(EltPack)</code> | <code>loadPacks::accumulateLoads</code> |
| <a id="decision-7b1b01439e32"></a><code>sizeof(CacheElem) == 1</code> | <code>convertKCacheWordToF16</code> <br> <code>convertVCacheWordToF16</code> |
| <a id="decision-cc099d8e7c04"></a><code>sizeof(DType) == 1</code> | <code>flashinfer::mma::m16k32_rowsum_f8f8f32</code> |
| <a id="decision-418cfd690e1d"></a><code>sizeof(DType) == 2</code> | <code>flashinfer::mma::m16k16_rowsum_f16f16f32</code> |
| <a id="decision-9c49e642c2bc"></a><code>sizeof(DTypeKV) == 2</code> | <code>k_smem_inplace_apply_rotary</code> |
| <a id="decision-80136d9102bc"></a><code>sizeof(DTypeO) == 2</code> | <code>flashinfer::write_o_</code> |
| <a id="decision-f0b56d2369c6"></a><code>sizeof(DTypeQ) == 2</code> | <code>prefill.cuh，(std::is_same_v&lt;DTypeQ, nv_bfloat16&gt;)</code> |
| <a id="decision-8e97dc73ded2"></a><code>sizeof(Dst) == sizeof(data)</code> | <code>loadInstInMat 当 !(IS_MLA)</code> |
| <a id="decision-bcff52e91b70"></a><code>sizeof(DstT) &lt;= sizeof(SrcT)</code> | <code>loadPacks::copy</code> |
| <a id="decision-0ecf814b1037"></a><code>sizeof(Dtype) == 0</code> | <code>tensorrt_llm::kernels::convertAndStoreToGmem</code> <br> <code>tensorrt_llm::kernels::convertToFloatAndAccumulate</code> |
| <a id="decision-61955c28d832"></a><code>sizeof(Element) == 2</code> | <code>mainloop_kda_fwd.hpp</code> |
| <a id="decision-e07de78dec68"></a><code>sizeof(IPC_KEY) == sizeof(cudaIpcMemHandle_t</code> | <code>vllm_custom_all_reduce.cuh，vllm</code> |
| <a id="decision-51fa069dbbce"></a><code>sizeof(IPC_KEY) == sizeof(cudaIpcMemHandle_t)</code> | <code>vllm_custom_all_reduce.cuh</code> |
| <a id="decision-1025ad9b01f9"></a><code>sizeof(Impl) &lt;= sizeof(Storage)</code> | <code>ncclCoopAny::* get_vtable 当 &amp;&amp; NCCL_CHECK_CUDACC</code> |
| <a id="decision-58e8c5f9445f"></a><code>sizeof(Int) &lt;= sizeof(long long)</code> | <code>firstOneBit 当 &amp;&amp; else of (__CUDA_ARCH__) ∧ (sizeof(Int) &lt;= sizeof(int)) / (sizeof(Int) &lt;= sizeof(long)) / (sizeof(Int) &lt;= sizeof(long long))</code> <br> <code>〈x〉 当 &amp;&amp; __CUDA_ARCH__ ∧ (sizeof(Int) &lt;= sizeof(int)) / (sizeof(Int) &lt;= sizeof(long long))；x 取 firstOneBit、log2Down、log2Up</code> |
| <a id="decision-3e113e8d6f8b"></a><code>sizeof(Int) &lt;= sizeof(unsigned long long)</code> | <code>countOneBits 当 &amp;&amp; else of (__CUDA_ARCH__) ∧ (sizeof(Int) &lt;= sizeof(unsigned int)) / (sizeof(Int) &lt;= sizeof(unsigned long)) / (sizeof(Int) &lt;= sizeof(unsigned long long))</code> <br> <code>〈x〉 当 &amp;&amp; __CUDA_ARCH__ ∧ (sizeof(Int) &lt;= sizeof(unsigned int)) / (sizeof(Int) &lt;= sizeof(unsigned long long))；x 取 countOneBits、reverseBits</code> |
| <a id="decision-34c7e2caa828"></a><code>sizeof(Int) &lt;= sizeof(unsigned long long)</code> | <code>〈x〉 当 &amp;&amp; else of (__CUDA_ARCH__) ∧ (x == 0) / (sizeof(Int) &lt;= sizeof(unsigned int)) / (sizeof(Int) &lt;= sizeof(unsigned long)) / (sizeof(Int) &lt;= sizeof(unsigned long long))；x 取 log2Down、log2Up</code> |
| <a id="decision-fe998044d7fd"></a><code>sizeof(InverseType) == sizeof(Element)</code> | <code>mainloop_kda_fwd.hpp</code> |
| <a id="decision-11a61e78ab65"></a><code>sizeof(Key) &lt;= sizeof(uintptr_t)</code> | <code>ncclIntruAddressMap</code> |
| <a id="decision-d292409c55e7"></a><code>sizeof(MatDesc) == 8</code> | <code>gmma.cuh</code> <br> <code>gmma::MatDesc::&amp; raw</code> |
| <a id="decision-3438b30a593a"></a><code>sizeof(MathElem) * gemm0CtaTileNbTokens == xPartBytes</code> | <code>storeGemm0AccToShm 当 !(IS_MLA) &amp;&amp; SWAP_AB &amp;&amp; CACHE_ELEM_ENUM == 0</code> |
| <a id="decision-e4a88dd16d40"></a><code>sizeof(MultiBlockSMem) &lt;= smemSize</code> | <code>mha.cu，!(IS_MLA)；(warpIdx.z == 0) / (isMultiBlock)</code> |
| <a id="decision-d872c2c92531"></a><code>sizeof(NopeVec) * 32 == QK_NOPE_HEAD_DIM * sizeof(DType)</code> | <code>flashinfer::ConcatMLAKKernel</code> |
| <a id="decision-315dc190af50"></a><code>sizeof(OrderedType) == 4</code> | <code>flashinfer::sampling::FilteredTopKUnifiedKernel 当 (topk == 0) / (NUM_ROUNDS == 1) / (s_refine_overflow)</code> |
| <a id="decision-b976d6134673"></a><code>sizeof(OutSwizzleBuf) &lt;= sizeof(SharedMem::ReusedXVOutSwizzleBuf::XV)</code> | <code>SharedMem 当 !(IS_MLA)</code> |
| <a id="decision-5a77a0c7eeeb"></a><code>sizeof(Packed) == sizeof(type)</code> | <code>tensorrt_llm::common::batchWarpReduceSum 当 defined(ENABLE_FP8)</code> |
| <a id="decision-b2c7abdcdebb"></a><code>sizeof(PackedType) % sizeof(T) == 0</code> | <code>flashinfer::trtllm_mnnvl_allreduce::utils::getPackedLamportInit</code> <br> <code>hpc::allreduce::getPackedLamportInit</code> |
| <a id="decision-8b86d2f16f7b"></a><code>sizeof(PackedType) == 0</code> | <code>flashinfer::trtllm_mnnvl_allreduce::utils::loadPackedVolatile</code> <br> <code>hpc::allreduce::loadPackedVolatile 当 &amp;&amp; defined(__CUDACC__)</code> |
| <a id="decision-14aa174050cd"></a><code>sizeof(PackedVecT) == sizeof(Type) * CVT_FP16_TO_FP4_ELTS_PER_THREAD</code> | <code>quantization.cuh，defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-0169afba6692"></a><code>sizeof(PackedVecT) == sizeof(Type) * ELTS_PER_THREAD</code> | <code>quantization.cuh，defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-ae56ccc7316e"></a><code>sizeof(PaddedInputHead) == grainBytes * SharedMem::XSmemBuffer::cols * gemm1WarpsPerGrp</code> | <code>mha.cu，!(IS_MLA)</code> |
| <a id="decision-f5d8ef3c4585"></a><code>sizeof(PermuteOrder) == 2</code> | <code>utils.cuh</code> |
| <a id="decision-4b825841eee8"></a><code>sizeof(PostProcSMem) &lt;= smemSize</code> | <code>mha.cu，!(IS_MLA)；(warpIdx.z == 0) / (gemm1NbWarpGrps == 1)</code> |
| <a id="decision-de3821c5b242"></a><code>sizeof(RadixDeterministicCollectScratch) % sizeof(uint32_t) == 0</code> | <code>flashinfer::sampling::RadixGroupResetStateLastCTA 当 (s_is_last_cta) / (det_scratch != nullptr)</code> |
| <a id="decision-a212d816f199"></a><code>sizeof(RopeVec) * 32 == QK_ROPE_HEAD_DIM * sizeof(DType)</code> | <code>flashinfer::ConcatMLAKKernel</code> |
| <a id="decision-ac2354d98a81"></a><code>sizeof(SrcT) &lt;= sizeof(DstT)</code> | <code>loadPacks::reduceBatch</code> <br> <code>loadPacks::reduceMultimemBatch</code> |
| <a id="decision-ffb092d1cfae"></a><code>sizeof(SrcT_1) == sizeof(SrcT)</code> | <code>loadPacks::reduceMultimemBatch</code> |
| <a id="decision-a13c297764db"></a><code>sizeof(SwizzleBuf) &lt;= sizeof(swizzleBuf)</code> | <code>finalizeAndWriteOut_sync 当 !(IS_MLA) &amp;&amp; else of (SWAP_AB)</code> |
| <a id="decision-a603d67f34b0"></a><code>sizeof(T) % 4 == 0</code> | <code>tensorrt_llm::common::stas 当 (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 800))</code> |
| <a id="decision-1d4d9697f5be"></a><code>sizeof(T) % 4 == 0 &amp;&amp; sizeof(T) &lt;= 16 &amp;&amp; alignof(T) == sizeof(T)</code> | <code>hasBankConflict</code> |
| <a id="decision-6b83b71c69be"></a><code>sizeof(T) &lt;= sizeof(*ncclCoopBcast_Cta_stash())</code> | <code>ncclCoopBcast 当 &amp;&amp; NCCL_CHECK_CUDACC</code> |
| <a id="decision-303287fcd722"></a><code>sizeof(T) &lt;= sizeof(ncclCoopBcast_WarpSpan_stash()&#91;0&#93;)</code> | <code>ncclCoopBcast 当 &amp;&amp; NCCL_CHECK_CUDACC</code> |
| <a id="decision-aff01bca8606"></a><code>sizeof(T) == 0</code> | <code>flashinfer::trtllm_mnnvl_allreduce::utils::〈x〉 当 (std::is_same_v&lt;T, float&gt;) / (std::is_same_v&lt;T, __nv_bfloat16&gt; &#124;&#124; std::is_same_v&lt;T, __nv_half&gt;)；x 取 isNegZero、negZero</code> <br> <code>hpc::allreduce::〈x〉 当 (std::is_same_v&lt;T, float&gt;) / (std::is_same_v&lt;T, __nv_bfloat16&gt; &#124;&#124; std::is_same_v&lt;T, __nv_half&gt;)；x 取 isNegZero、negZero</code> |
| <a id="decision-26ccdf5ae8bf"></a><code>sizeof(T) == 1</code> | <code>* alignDown</code> <br> <code>* alignUp</code> <br> <code>flashinfer::mma::mma_sync_m16n16k32_row_col_f8f8f32</code> <br> <code>nccl::utility::* alignDown 当 &amp;&amp; __cplusplus</code> <br> <code>nccl::utility::* alignUp 当 &amp;&amp; __cplusplus</code> |
| <a id="decision-35f745d99814"></a><code>sizeof(T) == 16</code> | <code>kerutils::st_async</code> |
| <a id="decision-9e9d53a46d86"></a><code>sizeof(T) == 2</code> | <code>k_frag_apply_llama_rope</code> <br> <code>tensorrt_llm::kernels::DstVec&lt;8&gt;</code> |
| <a id="decision-43ffe5b8efc5"></a><code>sizeof(T) == 4</code> | <code>hashRegData</code> <br> <code>tensorrt_llm::kernels::DstVec&lt;4&gt;</code> |
| <a id="decision-beccc47f9e8f"></a><code>sizeof(T) == 4 &#124;&#124; sizeof(T) == 2</code> | <code>flashinfer::sampling::fast_topk_cuda_v4 当 &amp;&amp; !defined(__CUDA_ARCH__) &#124;&#124; __CUDA_ARCH__ &gt;= 900</code> |
| <a id="decision-0417f98e5aa2"></a><code>sizeof(T)!=sizeof(T)</code> | <code>nccl::utility::&amp;&amp; declval 当 &amp;&amp; __cplusplus</code> |
| <a id="decision-64706a5b4228"></a><code>sizeof(T)==1</code> | <code>RunWorkBatch&lt;ncclFuncSendRecv,NCCL_ALGO_RING,NCCL_PROTO_SIMPLE&gt;</code> |
| <a id="decision-c469c4f8a662"></a><code>sizeof(TPacked) == sizeof(TIn) * ELTS_PER_THREAD_T</code> | <code>flashinfer::fused_layernorm::FP4Converter&lt; TIn, UE8M0_SF, std::enable_if_t&lt;std::is_same_v&lt;half&gt; &#124;&#124; std::is_same_v&lt;__nv_bfloat16&gt;&gt;&gt;::post_process 当 &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ &gt;= 1000</code> <br> <code>flashinfer::fused_layernorm::FP8Converter&lt; TIn, std::enable_if_t&lt;std::is_same_v&lt;half&gt; &#124;&#124; std::is_same_v&lt;__nv_bfloat16&gt;&gt;&gt;::post_process 当 &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-d0afab588968"></a><code>sizeof(TraceBufferHeader) == 64</code> | <code>atrex_timeline.cuh</code> |
| <a id="decision-c739968f4532"></a><code>sizeof(TraceRecord) == 16</code> | <code>atrex_timeline.cuh</code> |
| <a id="decision-5a349d63bd95"></a><code>sizeof(Type) == 1</code> | <code>layer_norm::BytesToType&lt;1&gt;</code> |
| <a id="decision-b47f8c4a99ef"></a><code>sizeof(Type) == 16</code> | <code>layer_norm::BytesToType&lt;16&gt;</code> |
| <a id="decision-14d8c699b38e"></a><code>sizeof(Type) == 2</code> | <code>layer_norm::BytesToType&lt;2&gt;</code> |
| <a id="decision-b9a466bdb823"></a><code>sizeof(Type) == 32</code> | <code>layer_norm::BytesToType&lt;32&gt;</code> |
| <a id="decision-8c8321f8d145"></a><code>sizeof(Type) == 4</code> | <code>layer_norm::BytesToType&lt;4&gt;</code> |
| <a id="decision-eed7f04decae"></a><code>sizeof(Type) == 64</code> | <code>layer_norm::BytesToType&lt;64&gt;</code> |
| <a id="decision-6520d397566e"></a><code>sizeof(Type) == 8</code> | <code>layer_norm::BytesToType&lt;8&gt;</code> |
| <a id="decision-3d936a15c477"></a><code>sizeof(Vec&lt;PartialResult::Chunk, nbMultiBlockBufs&gt;) &lt; offsetof(SharedMemB, xBars)</code> | <code>SharedMemB::&amp; getMultiBlockBufs 当 IS_MLA &amp;&amp; !defined(__CUDACC_RTC__)</code> |
| <a id="decision-d2a47e88a507"></a><code>sizeof(WarpOutSwizzleBuf::Elem) * WarpOutSwizzleBuf::cols * 8 % 1024 == 0</code> | <code>Consumer::storeOutput 当 IS_MLA ∧ iter &lt; nbIters / j &lt; WarpOutputTile::cols / i &lt; srcRowsPerIter</code> |
| <a id="decision-cb534effccbf"></a><code>sizeof(WideT) % sizeof(T) == 0</code> | <code>flashinfer::sampling::air_top_p::vectorizedProcess 当 (sizeof(T) &gt;= sizeof(WideT))</code> |
| <a id="decision-5b64c013a59b"></a><code>sizeof(bool) == 1</code> | <code>hybrid_ep.cuh</code> <br> <code>hybrid_ep::S2G_warp_group_device_function</code> <br> <code>hybrid_ep::inter_node_N2N_warp_group_device_function</code> <br> <code>hybrid_ep::inter_node_red_warp_group_device_function</code> <br> <code>hybrid_ep::intra_node_G2S_warp_group_device_function</code> <br> <code>hybrid_ep::intra_node_red_warp_group_device_function</code> |
| <a id="decision-37b1b32fe787"></a><code>sizeof(collNetRecvConnectInfo) &lt;= CONNECT_SIZE</code> | <code>coll_net.cc</code> |
| <a id="decision-cbddbea5611b"></a><code>sizeof(collNetRecvConnectInfo) &lt;= sizeof(struct ncclConnect)</code> | <code>recvSetup</code> |
| <a id="decision-11ac499d4c3c"></a><code>sizeof(collNetSendConnectInfo) &lt;= CONNECT_SIZE</code> | <code>coll_net.cc</code> |
| <a id="decision-99f43bfcf9e2"></a><code>sizeof(collNetSendConnectInfo) &lt;= sizeof(struct ncclConnect)</code> | <code>sendProxyConnect</code> |
| <a id="decision-e3c592783878"></a><code>sizeof(dst) == sizeof(src) * warp_size</code> | <code>reorderAndStoreGemmOutTile 当 !(IS_MLA)</code> <br> <code>storeOrderedGemmOutTile 当 !(IS_MLA)</code> <br> <code>storeReorderedXTile 当 !(IS_MLA)</code> |
| <a id="decision-d4411abc647f"></a><code>sizeof(elts) == sizeof(Type) * NUM_ELTS</code> | <code>tensorrt_llm::kernels::PackedVec</code> |
| <a id="decision-70dc17357c57"></a><code>sizeof(elts) == sizeof(__nv_fp8_e4m3) * NUM_ELTS</code> | <code>tensorrt_llm::kernels::PackedVec&lt;__nv_fp8_e4m3,NUM_ELTS&gt;</code> |
| <a id="decision-648df8422bfb"></a><code>sizeof(float4) &gt;= sizeof(T)</code> | <code>flashinfer::mamba::getVectorLoadSizeForFullUtilization</code> |
| <a id="decision-4bfa23b42791"></a><code>sizeof(input_t) == 2</code> | <code>flashinfer::mamba::checkpointing::〈x〉；x 取 compute_and_store_output、compute_no_write_output、compute_no_write_output_8bit、compute_output_8bit、encode_state_replay_8bit、replay_state_mma、replay_state_mma_8bit_chain</code> |
| <a id="decision-9c07dbb719aa"></a><code>sizeof(int32_t) == 4</code> | <code>mha_stdheaders.cuh，else of (!defined(GENERATE_CUBIN))</code> |
| <a id="decision-c3a46d942095"></a><code>sizeof(int8_t) == 1</code> | <code>mha_stdheaders.cuh，else of (!defined(GENERATE_CUBIN))</code> |
| <a id="decision-c06652a90a43"></a><code>sizeof(ncclDevChannel) &lt;= 16*WARP_SIZE</code> | <code>ncclKernelMain 当 (tid/WARP_SIZE)</code> |
| <a id="decision-b658cc0eb4a9"></a><code>sizeof(ncclGinCpuProxyRequest) &lt;= sizeof(ncclGinRequest_t)</code> | <code>gin_proxy.h</code> |
| <a id="decision-0a9ad99fd787"></a><code>sizeof(ncclGinType_t_v22902) == 1</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-211ef478ad47"></a><code>sizeof(ncclKernelComm) &lt;= 16*WARP_SIZE</code> | <code>ncclKernelMain 当 (tid/WARP_SIZE)</code> |
| <a id="decision-21ca028b0711"></a><code>sizeof(ncclNetHandle_t) + sizeof(int) &lt;= CONNECT_SIZE</code> | <code>net.cc</code> |
| <a id="decision-26400acce59b"></a><code>sizeof(ncclNetHandle_t) &lt;= CONNECT_SIZE</code> | <code>net.cc</code> |
| <a id="decision-e2dc69155d64"></a><code>sizeof(p2pConnectInfo) &lt;= CONNECT_SIZE</code> | <code>p2p.cc</code> |
| <a id="decision-ae686a2b8d50"></a><code>sizeof(res) == sizeof(*dest_row_ptr)</code> | <code>cutlass_fused_moe_kernels.cuh，permuted_row &lt; num_valid_tokens / (is_nvfp4 &#124;&#124; is_mxfp8) / elem_index &lt; num_elems_in_col / (need_nvfp4_quant &#124;&#124; need_mxfp8_quant)</code> |
| <a id="decision-673179aec9b9"></a><code>sizeof(src) == sizeof(dst) * warp_size</code> | <code>loadGemmOutTile 当 !(IS_MLA)</code> |
| <a id="decision-f4a79dd5c5ef"></a><code>sizeof(state_t) == 1</code> | <code>flashinfer::mamba::checkpointing::〈x〉；x 取 CheckpointingSsuStorage8bit、add_init_out_8bit、checkpointing_ssu_kernel_8bit、compute_no_write_output_8bit、encode_state_replay_8bit、replay_state_mma_8bit_chain</code> |
| <a id="decision-d59114ed28a7"></a><code>sizeof(state_t) == 2</code> | <code>flashinfer::mamba::checkpointing::exchange_ntile_state_store_global</code> <br> <code>flashinfer::mamba::checkpointing::replay_state_mma 当 np &lt; NUM_N_PASSES / local_n &lt; 2 / i &lt; size(frag_h) / (kPhiloxF16)</code> |
| <a id="decision-542d7af7bc8f"></a><code>sizeof(struct ncclCommProperties_v22902) == 40</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-e57bbd3e08fc"></a><code>sizeof(struct ncclDevComm_v22902) == 200</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-81e6a8309097"></a><code>sizeof(struct ncclNetSocketHandle) &lt;= NCCL_NET_HANDLE_MAXSIZE</code> | <code>ncclNetSocketListen</code> |
| <a id="decision-8ad1945ae11c"></a><code>sizeof(struct p2pConnectInfo) &lt;= CONNECT_SIZE</code> | <code>p2p.cc</code> |
| <a id="decision-789978544f4e"></a><code>sizeof(struct p2pConnectInfo) &lt;= sizeof(struct ncclConnect)</code> | <code>p2pRecvSetup</code> <br> <code>p2pSendSetup</code> |
| <a id="decision-691a734c44e5"></a><code>sizeof(struct shmConnectInfo) &lt;= sizeof(struct ncclConnect)</code> | <code>shmRecvSetup</code> <br> <code>shmSendSetup</code> |
| <a id="decision-6447bd1ca29d"></a><code>sizeof(typename Fragment::value_type) == 1</code> | <code>utils.h</code> |
| <a id="decision-eeb9e5edd486"></a><code>sizeof(u.val) == sizeof(u.elts)</code> | <code>tensorrt_llm::kernels::fp32_vec_to_e4m3</code> |
| <a id="decision-0a68be4ebed7"></a><code>sizeof(u8) == 1 &amp;&amp; sizeof(u16) == 2 &amp;&amp; sizeof(u32) == 4 &amp;&amp; sizeof(u64) == 8</code> | <code>atrex_timeline.cuh</code> |
| <a id="decision-4f41a1580f2e"></a><code>sizeof(uint16_t) == 2</code> | <code>mha_stdheaders.cuh，else of (!defined(GENERATE_CUBIN))</code> |
| <a id="decision-0a0aad6f30cb"></a><code>sizeof(uint32_t) == 4</code> | <code>mha_stdheaders.cuh，else of (!defined(GENERATE_CUBIN))</code> |
| <a id="decision-e2ae00b23984"></a><code>sizeof(uint64_t) == 8</code> | <code>mha_stdheaders.cuh，else of (!defined(GENERATE_CUBIN))</code> |
| <a id="decision-6096a7afeb34"></a><code>sizeof(uint8_t) == 1</code> | <code>mha_stdheaders.cuh，else of (!defined(GENERATE_CUBIN))</code> |
| <a id="decision-bc96408b97d1"></a><code>sizeof(void*) == sizeof(fptr_t)</code> | <code>vllm_custom_all_reduce.cu</code> |
| <a id="decision-2cf2f3258201"></a><code>sizeof(xRowScalesF16) == sizeof(ThrdRegRowMax)</code> | <code>smemXVPartGemm 当 !(IS_MLA) ∧ (!enableMicroFastPath &#124;&#124; !skipXRowRescale)</code> |
| <a id="decision-541d0f4d751b"></a><code>sizeof...(TIndices) &lt; N - skip</code> | <code>tensorrt_llm::common::flat_index</code> |
| <a id="decision-c14fcc2cc60b"></a><code>smemSize &lt; kMAX_SMEM_SIZE</code> | <code>mha.cu，!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__)</code> |
| <a id="decision-14a2ab90f7c3"></a><code>so.device().is_cuda()</code> | <code>entry.cc，(shared_output.has_value())</code> |
| <a id="decision-e2825e77ed5c"></a><code>so.dtype() == torch::kBFloat16</code> | <code>entry.cc，(shared_output.has_value())</code> |
| <a id="decision-0363da471f96"></a><code>std::is_signed&lt;IntBytes&gt;::value</code> | <code>copyGlobalShared_WarpUnrolled</code> |
| <a id="decision-b976213bbf1f"></a><code>step_size == 2</code> | <code>flashinfer::smem_t::advance_offset_by_column 当 (swizzle_mode == SwizzleMode::k128B)</code> |
| <a id="decision-0c0bf0939ab8"></a><code>step_size == 2 &#124;&#124; step_size == 4 &#124;&#124; step_size % 8 == 0</code> | <code>flashinfer::smem_t::advance_offset_by_column 当 (swizzle_mode == SwizzleMode::k128B)</code> |
| <a id="decision-cecae89e7e0a"></a><code>step_size == 4 &#124;&#124; step_size % 8 == 0</code> | <code>flashinfer::smem_t::advance_offset_by_row 当 (swizzle_mode == SwizzleMode::k128B)</code> |
| <a id="decision-871e763245eb"></a><code>stride == 4</code> | <code>flashinfer::smem_t::get_permuted_offset 当 (swizzle_mode == SwizzleMode::k128B)</code> |
| <a id="decision-1ebe5d59623b"></a><code>thrdLdBytes &gt;= grainBytesSmem</code> | <code>copyPartialHeadsAsync</code> |
| <a id="decision-a3c893155399"></a><code>tileSize == sizeof(fullMask) * 8</code> | <code>warpGrpApplyMask 当 !(IS_MLA) &amp;&amp; else of (SWAP_AB) &amp;&amp; SPEC_DEC</code> |
| <a id="decision-324ebf519e13"></a><code>typedef nvtxMemHeap_t* nvtxMemHeapHandle_t</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-38b7d1622135"></a><code>typedef nvtxMemPermissions_t* nvtxMemPermissionsHandle_t</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-c8dab1c35b1d"></a><code>typedef nvtxMemRegion_t* nvtxMemRegionHandle_t</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-a67cc58b4247"></a><code>typedef nvtxStringHandle_t (NVTX_API * nvtxDomainRegisterStringA_impl_fntype)(nvtxDomainHandle_t domain, const char* string)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-34446ad8d417"></a><code>typedef nvtxStringHandle_t (NVTX_API * nvtxDomainRegisterStringW_impl_fntype)(nvtxDomainHandle_t domain, const wchar_t* string)</code> | <code>nvtxTypes.h</code> |
| <a id="decision-96d79f6374aa"></a><code>typedef struct nvtxMemHeap_v1 nvtxMemHeap_t</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-1f99de92ed4e"></a><code>typedef struct nvtxMemPermissionsAssignBatch_v1 { uint16_t extCompatID</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-8448e52e19a2"></a><code>typedef struct nvtxMemPermissionsAssignRegionDesc_v1 { uint32_t flags</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-2f013de3ed78"></a><code>typedef struct nvtxMemPermissions_v1 nvtxMemPermissions_t</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-e170bdcfa4b3"></a><code>typedef struct nvtxMemRegionNameDesc_v1 { uint32_t regionRefType</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-470133471fd8"></a><code>typedef struct nvtxMemRegion_v1 nvtxMemRegion_t</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-36ba8bb5cf92"></a><code>typedef struct nvtxMemRegionsNameBatch_v1 { uint16_t extCompatID</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-a7c222d7e58a"></a><code>typedef struct nvtxMemRegionsRegisterBatch_v1 { uint16_t extCompatID</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-4dc81876efa2"></a><code>typedef struct nvtxMemRegionsResizeBatch_v1 { uint16_t extCompatID</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-94b1afc80d8f"></a><code>typedef struct nvtxMemRegionsUnregisterBatch_v1 { uint16_t extCompatID</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-d53fd9a545f1"></a><code>typedef struct nvtxMemVirtualRangeDesc_v1 { size_t size</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-79720bebad00"></a><code>typedef union nvtxMemRegionRef_t { void const* pointer</code> | <code>nvToolsExtMem.h，!defined(NVTOOLSEXTV3_MEM_V1)</code> |
| <a id="decision-29808251846e"></a><code>ue8m0_to_fp32(scale_base&#91;blk&#93;)</code> | <code>scale_mma.cuh，(KV::SCALE_IN_KV_SMEM)</code> |
| <a id="decision-5868aa9f1f4c"></a><code>using CublasGemmWrapperPtr = std::shared_ptr&lt;CublasGemmWrapper&gt;</code> | <code>lora.h</code> |
| <a id="decision-9ebd5ab37bc5"></a><code>vSliceCols % 2 == 0</code> | <code>smemXVPartGemm 当 !(IS_MLA) &amp;&amp; ENABLE_4BIT_KV_CACHE ∧ s &lt; gemmKSplit</code> |
| <a id="decision-42e755ae8657"></a><code>warpTile.y &lt;= SharedMem::XSmemBuffer::rows</code> | <code>mha.cu，!(IS_MLA) &amp;&amp; SPEC_DEC</code> |
| <a id="decision-7870b8b34c1c"></a><code>warp_size % cols == 0</code> | <code>smemRotateInplace 当 !(IS_MLA) &amp;&amp; 0 ∧ (cols &lt;= warp_size)</code> |
| <a id="decision-2ac509e624c3"></a><code>warp_size % thrdGrpSize == 0</code> | <code>smemRotateInplace 当 !(IS_MLA) &amp;&amp; 0 ∧ (cols &lt;= warp_size)</code> |
| <a id="decision-897456cb34ed"></a><code>workspace.token_scales_fc2 != nullptr</code> | <code>trtllm_fused_moe_runner.cu，(args.mDtypeElt == btg::Dtype::E4m3 &amp;&amp; args.mUseDeepSeekFp8) / (mUsePerTokenScalingGemm2)</code> |
| <a id="decision-f1f6172f258a"></a><code>workspaceSize</code> | <code>envUtils.cpp</code> |

固定源码示例。[vllm_custom_all_reduce.cuh L291](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/comm/vllm_custom_all_reduce.cuh#L291) · [vllm_custom_all_reduce.cuh L292](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/comm/vllm_custom_all_reduce.cuh#L292)

### 坐标、布局与分块

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-60527984d16d"></a><code>!IsNVFP44Over6Config&lt;NVFP4_4OVER6_CONFIG&gt;::value &#124;&#124; !UE8M0_SF</code> | <code>tensorrt_llm::kernels::cvt_warp_fp16_to_fp4 当 defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-41307eeac870"></a><code>!IsNVFP44Over6Config&lt;NVFP4_4OVER6_CONFIG&gt;::value &#124;&#124; BlockScalingType == TmaWarpSpecializedGroupedGemmInput::FpXBlockScalingType::NVFP4</code> | <code>cutlass_fused_moe_kernels.cuh</code> |
| <a id="decision-b51d780ced14"></a><code>!IsNVFP44Over6Config&lt;NVFP4_4OVER6_CONFIG&gt;::value &#124;&#124; SF_VEC_SIZE == 16</code> | <code>tensorrt_llm::kernels::cvt_warp_fp16_to_fp4 当 defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-2cbf7456874c"></a><code>!USE_KV_REPACK &#124;&#124; HEAD_DIM_CKV_ == 512</code> | <code>flashinfer::mla::hopper::HopperKernelTraits</code> |
| <a id="decision-73581ea17c05"></a><code>!USE_KV_REPACK &#124;&#124; HEAD_DIM_KPE_ == 64</code> | <code>flashinfer::mla::hopper::HopperKernelTraits</code> |
| <a id="decision-0fd134f1db8c"></a><code>#define KU_CHECK_LAST_DIM_CONTIGUOUS(tensor) TORCH_CHECK(ku::_check_optional_tensor(tensor, &#91;&#93;(const at::Tensor&amp; t) { return t.size(-1) == 1 &#124;&#124; t.stride(-1) == 1; }), #tensor " must have contiguous last dimension")</code> | <code>torch_tensors.h</code> |
| <a id="decision-d23889741803"></a><code>#define KU_CHECK_NDIM(tensor, ndim) TORCH_CHECK(ku::_check_optional_tensor(tensor, &#91;&amp;&#93;(const at::Tensor&amp; t) { return t.dim() == (ndim); }), #tensor " must have " #ndim " dimensions")</code> | <code>torch_tensors.h</code> |
| <a id="decision-8011772b189d"></a><code>((requests_.size() - free_indices_.size()) * 100) / requests_.size()</code> | <code>libfabric_rail.cpp</code> |
| <a id="decision-f5282488c6b3"></a><code>(COMBINE_REG_HEAD_HIDDEN_DIM % 2) == 0</code> | <code>hybrid_ep.cuh</code> |
| <a id="decision-78901d281d5f"></a><code>(HeadDimPerCta * NumBytesPerPartialElt) % 16 == 0</code> | <code>tensorrt_llm::kernels::fmhaReductionKernel</code> |
| <a id="decision-64449fe0f4f9"></a><code>(StaticH % TileElems) == 0</code> | <code>flashinfer::mhc::__launch_bounds__</code> |
| <a id="decision-ba72ad277616"></a><code>(TileElems % kVecWidth) == 0</code> | <code>flashinfer::mhc::__launch_bounds__</code> |
| <a id="decision-257478c9f708"></a><code>(grainBytes * srcCols * kernelQmmaShape.m) % 1024 == 0</code> | <code>Mat16x32Loader::Mat16x32Loader::16) 当 IS_MLA</code> |
| <a id="decision-aefa1342d18a"></a><code>(head_dim &amp; (head_dim - 1)) == 0</code> | <code>fused_qk_rmsnorm_rope.cuh</code> |
| <a id="decision-dd860ea5afda"></a><code>(kMmaAtomM * kMmaTileSeqLenQ * kValTileSeqLenQ) &gt;= (kMmaAtomN * kMmaTileSeqLenK * kValTileSeqLenK)</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-f85b046e6d03"></a><code>(kRegPipeKV &amp; kPersistVs2r) == 0</code> | <code>ffpa_attn_fwd.cuh，tile_K_seqlen &lt; Tc_eff / j &lt; kValTileHeadDimV</code> |
| <a id="decision-0689e56ff75b"></a><code>(problem_size&#91;0&#93; * problem_size&#91;1&#93; * problem_size&#91;2&#93;) % OutputTile&#91;2&#93; == 0</code> | <code>threadblock_swizzle.h</code> |
| <a id="decision-30c49bb3feb9"></a><code>A.size(0) == nheads</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu</code> |
| <a id="decision-6ea64bcc2434"></a><code>A.size(1) == dim</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu</code> |
| <a id="decision-c28554bdf60e"></a><code>A.size(2) == dstate</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu</code> |
| <a id="decision-ba8ee3119e13"></a><code>A.stride(0) == 1</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-94750b91f8fd"></a><code>A.stride(1) == 0</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu</code> |
| <a id="decision-b99cbae1e8e5"></a><code>A.stride(2) == 0</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu</code> |
| <a id="decision-28d060d3908c"></a><code>B.size(0) == 1</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-2bce28e8e63b"></a><code>B.size(0) == batch</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> <br> <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-155a9fe7edf3"></a><code>B.size(1) == ngroups</code> | <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-997cec260bcb"></a><code>B.size(1) == npredicted</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-59327061180b"></a><code>B.size(1) == ntokens_mtp</code> | <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-7a3ca795fed0"></a><code>B.size(1) == total_tokens</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-0f6b2425fe09"></a><code>B.size(2) == dstate</code> | <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-505a3f523e22"></a><code>B.size(2) == ngroups</code> | <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-cfc830c51613"></a><code>B.size(3) == dstate</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-64f506bfea09"></a><code>B.stride(1) == dstate</code> | <code>selective_state_update.cu</code> |
| <a id="decision-79497ba49fce"></a><code>B.stride(2) == dstate</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-e35ac219b544"></a><code>C.size(0) == 1</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-03221a305b45"></a><code>C.size(0) == batch</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> <br> <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-4c6f6114ea31"></a><code>C.size(1) == ngroups</code> | <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-68e00d2ab607"></a><code>C.size(1) == npredicted</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-73bc73648920"></a><code>C.size(1) == ntokens_mtp</code> | <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-92a20c31f7ff"></a><code>C.size(1) == total_tokens</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-652b2483249f"></a><code>C.size(2) == dstate</code> | <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-2f432a486561"></a><code>C.size(2) == ngroups</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-9662acd36494"></a><code>C.size(3) == dstate</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-555c1f597206"></a><code>C.stride(1) == dstate</code> | <code>selective_state_update.cu</code> |
| <a id="decision-20404c469234"></a><code>C.stride(2) == dstate</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-79a49be94319"></a><code>COLS == THREADS_PER_ROW * LDGS * NUM_ELTS * CTAS_PER_ROW</code> | <code>layer_norm::ln_bwd_kernel</code> <br> <code>layer_norm::ln_parallel_residual_bwd_kernel</code> |
| <a id="decision-9f4ffc4de857"></a><code>COMBINE_REG_HEAD_HIDDEN_DIM &lt;= MAX_HIDDEN_DIM</code> | <code>hybrid_ep.cuh</code> |
| <a id="decision-970d227290ee"></a><code>CUTE_STATIC_ASSERT(epi_tile_m % mma_tile_m == 0, "MMA_TILE_M must divide EPI_TILE_M")</code> | <code>epilogue_moe_finalize.hpp</code> |
| <a id="decision-c932fdecb9b1"></a><code>CUTE_STATIC_ASSERT(mma_tile_n % epi_tile_n == 0, "EPI_TILE_N must divide MMA_TILE_N")</code> | <code>epilogue_moe_finalize.hpp</code> |
| <a id="decision-0d7d6b407b94"></a><code>CVT_ELTS_PER_THREAD == 16</code> | <code>tensorrt_llm::kernels::cvt_warp_fp8_to_fp4 当 defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)</code> |
| <a id="decision-400fdc1def57"></a><code>CVT_ELTS_PER_THREAD == 8 &#124;&#124; CVT_ELTS_PER_THREAD == 16</code> | <code>tensorrt_llm::kernels::〈x〉 当 defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)；x 取 cvt_warp_fp16_to_fp4、cvt_warp_fp16_to_fp4_with_vec_max、cvt_warp_fp16_to_mxfp8</code> |
| <a id="decision-dfc2d0bf0ec8"></a><code>D.size(0) == nheads</code> | <code>selective_state_update.cu</code> |
| <a id="decision-b74b52050a96"></a><code>D.size(1) == dim</code> | <code>selective_state_update.cu</code> |
| <a id="decision-bc9a985c40ac"></a><code>D.stride(0) == 1</code> | <code>selective_state_update.cu</code> |
| <a id="decision-2dca27645e00"></a><code>D.stride(1) == 0</code> | <code>selective_state_update.cu</code> |
| <a id="decision-b310ff98ba98"></a><code>DIM % CTAS_PER_HEAD == 0</code> | <code>flashinfer::mamba::mtp::invokeSelectiveStateUpdateMTP</code> <br> <code>flashinfer::mamba::mtp::selective_state_update_kernel_async_horizontal_mtp</code> <br> <code>flashinfer::mamba::mtp::selective_state_update_kernel_simple_mtp</code> |
| <a id="decision-6770f78239d0"></a><code>DIM % D_SPLIT == 0</code> | <code>flashinfer::mamba::checkpointing::checkpointing_ssu_kernel</code> |
| <a id="decision-03001b7f257f"></a><code>DIM % TMA_STATE_ROWS == 0</code> | <code>flashinfer::mamba::mtp::role_load_horizontal</code> <br> <code>flashinfer::mamba::mtp::role_update_state_horizontal</code> |
| <a id="decision-5ea529be658f"></a><code>DIM_PER_CTA % INPUT_PACK == 0</code> | <code>flashinfer::mamba::mtp::load_simple</code> |
| <a id="decision-b239194f96eb"></a><code>DIM_PER_CTA % ROWS_PER_PASS == 0</code> | <code>flashinfer::mamba::mtp::〈x〉；x 取 selective_state_update_kernel_async_horizontal_mtp、selective_state_update_kernel_simple_mtp、update_state_async_horizontal、update_state_simple</code> |
| <a id="decision-b847ee57a1d4"></a><code>DIM_PER_CTA % kRowsPerPass == 0</code> | <code>flashinfer::mamba::mtp::invokeSelectiveStateUpdateMTP</code> |
| <a id="decision-232546a493f7"></a><code>Dst::size == WarpOutputTile::rows * 8 &amp;&amp; Dst::size % WarpOutSwizzleBuf::rows == 0</code> | <code>Consumer::storeOutput 当 IS_MLA</code> |
| <a id="decision-9435365a42b9"></a><code>Dv.size(0) == nheads</code> | <code>checkpointing_ssu.cu，(D.has_value())</code> |
| <a id="decision-8b5d68ce8ecd"></a><code>Dv.size(1) == dim</code> | <code>checkpointing_ssu.cu，(D.has_value())</code> |
| <a id="decision-f8e3aaa1f51b"></a><code>Dv.stride(0) == 1</code> | <code>checkpointing_ssu.cu，(D.has_value())</code> |
| <a id="decision-a15326ab4c5c"></a><code>Dv.stride(1) == 0</code> | <code>checkpointing_ssu.cu，(D.has_value())</code> |
| <a id="decision-764e5425d132"></a><code>ELEM_PER_THREAD == 8</code> | <code>cutlass_fused_moe_kernels.cuh，permuted_row &lt; num_valid_tokens / (is_nvfp4 &#124;&#124; is_mxfp8)</code> |
| <a id="decision-723aaf5ed06d"></a><code>GROUP_SIZE &gt; 0 &amp;&amp; GROUP_SIZE &lt;= WARP_SIZE</code> | <code>warp_reduce_max</code> |
| <a id="decision-5859b39e8e5a"></a><code>HEAD_DIM_VO &lt;= 256 &amp;&amp; HEAD_DIM_QK &lt;= 256</code> | <code>flashinfer::BatchPagedAttentionPersistent</code> |
| <a id="decision-99456cbc1260"></a><code>INTER_NODE_G2S_GROUP::size() == 32</code> | <code>hybrid_ep::__launch_bounds__ 当 (NUM_LSA_TEAMS != 1)</code> |
| <a id="decision-6135952da387"></a><code>INTER_NODE_GROUP::size() % 32 == 0 &amp;&amp; INTER_NODE_GROUP::size() &lt;= 64</code> | <code>hybrid_ep::__launch_bounds__ 当 (NUM_LSA_TEAMS != 1)</code> |
| <a id="decision-88d8d80b300e"></a><code>INTER_NODE_GROUP::size() &gt;= NUM_LSA_TEAMS - 1</code> | <code>hybrid_ep::N2N_warp_group_device_function</code> |
| <a id="decision-74efdc8a4414"></a><code>INTER_NODE_RDMA_GROUP::size() == 32</code> | <code>hybrid_ep::inter_node_N2N_warp_group_device_function</code> |
| <a id="decision-ba395f2120fd"></a><code>INTER_NODE_RDMA_GROUP::size() &gt;= NUM_LSA_TEAMS - 1</code> | <code>hybrid_ep::inter_node_N2N_warp_group_device_function</code> |
| <a id="decision-3b77d7a3855b"></a><code>INTRA_NODE_G2S_GROUP::size() == 32</code> | <code>hybrid_ep::__launch_bounds__ 当 (NUM_LSA_TEAMS != 1)</code> |
| <a id="decision-b12e5e620778"></a><code>IO_STRIDE % 16 == 0</code> | <code>KVIOTraits</code> |
| <a id="decision-64741924d8ce"></a><code>K &lt; WarpSize</code> | <code>RoutingKernelTopK.cuh</code> |
| <a id="decision-8ed037f87db3"></a><code>K &lt; kWARP_SIZE</code> | <code>moeTopKFuncs.cuh</code> |
| <a id="decision-c92b01ea967c"></a><code>K &lt;= WarpSize</code> | <code>moe::dev::routing::topk::reduceTopK</code> |
| <a id="decision-0e4313d59814"></a><code>LSA_TEAM_SIZE &lt;= WARP_SIZE</code> | <code>hybrid_ep::__launch_bounds__</code> |
| <a id="decision-1c4f02554df9"></a><code>LocalRank &lt; WorldSize</code> | <code>trtllm_mnnvl_allreduce.cuh</code> |
| <a id="decision-6795af500b7b"></a><code>MAX_NUM_OF_TOKENS_PER_RANK % NUM_OF_TOKENS_PER_CHUNK == 0</code> | <code>hybrid_ep.cuh</code> <br> <code>hybrid_ep::N2N_warp_group_device_function</code> <br> <code>hybrid_ep::__launch_bounds__</code> |
| <a id="decision-f5a9aba67a8a"></a><code>M_PER_WARP == MMA_prop::M</code> | <code>flashinfer::mamba::checkpointing::encode_state_replay_8bit</code> <br> <code>flashinfer::mamba::checkpointing::replay_state_mma_8bit_chain</code> |
| <a id="decision-3bd5069e93fd"></a><code>MaxNumExperts % NumThreadsBlock == 0</code> | <code>moe::dev::routing::routingCustom::routingIndicesBlockKernel</code> |
| <a id="decision-e14e2a57a4bb"></a><code>MaxNumExperts % NumThreadsExperts == 0</code> | <code>moe::dev::routing::routingCustom::routingIndicesDynBlockKernel</code> |
| <a id="decision-942d8d40c480"></a><code>MaxNumExperts % WarpSize == 0</code> | <code>moe::dev::routing::routingCustom::routingIndicesDynBlockKernel</code> |
| <a id="decision-821d162b8fea"></a><code>MaxSend &lt;= ThreadPerSync &amp;&amp; MaxRecv &lt;= ThreadPerSync</code> | <code>Primitives&lt; T, RedOp, Fan, Direct, ProtoSimple, P2p, isNetOf::Primitives 当 (mode == primsModeDefault)</code> |
| <a id="decision-6b9cf188295c"></a><code>NPREDICTED_PAD_MMA_M * kDGroupsPerWarp == 32</code> | <code>flashinfer::mamba::checkpointing::compute_output_8bit</code> |
| <a id="decision-f7674a8f1256"></a><code>NUM_MMA_D_VO % NUM_MMA_D_VO_TILE == 0</code> | <code>KernelTraits</code> |
| <a id="decision-03cff72854e8"></a><code>NUM_MMA_KV * 2 % NUM_WARPS_Q == 0</code> | <code>page_produce_kv 当 (KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B)</code> <br> <code>produce_kv 当 (KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B)</code> |
| <a id="decision-463570c2360a"></a><code>NUM_MMA_KV * 4 % NUM_WARPS_Q == 0</code> | <code>page_produce_kv 当 (KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B)</code> <br> <code>produce_kv 当 (KTraits::SWIZZLE_MODE_KV == SwizzleMode::k128B)</code> |
| <a id="decision-904bd48e9415"></a><code>NUM_N_TILES * N_TILE == D_PER_CTA</code> | <code>flashinfer::mamba::checkpointing::add_init_out_8bit</code> |
| <a id="decision-6601452442b2"></a><code>NUM_N_TILES == 1 &#124;&#124; NUM_N_TILES == 2</code> | <code>flashinfer::mamba::checkpointing::compute_and_store_output</code> <br> <code>flashinfer::mamba::checkpointing::compute_no_write_output</code> |
| <a id="decision-c96d3f78c35b"></a><code>NUM_N_TILES == 2</code> | <code>flashinfer::mamba::checkpointing::compute_no_write_output_8bit</code> |
| <a id="decision-5e6ce07885f1"></a><code>NUM_OF_TOKENS_PER_CHUNK % 32 == 0</code> | <code>hybrid_ep::N2N_warp_group_device_function</code> |
| <a id="decision-2e6ad2fd1a11"></a><code>NUM_OF_TOKENS_PER_CHUNK % INTER_NODE_RDMA_GROUP::size() == 0</code> | <code>hybrid_ep::inter_node_N2N_warp_group_device_function</code> |
| <a id="decision-59cc35db5e61"></a><code>NUM_OF_TOKENS_PER_CHUNK % NUM_OF_TOKENS_PER_GROUP == 0</code> | <code>hybrid_ep::inter_node_red_warp_group_device_function</code> |
| <a id="decision-ae129c8144a0"></a><code>NUM_RES * Ktraits::THREADS_PER_CTA == COLS</code> | <code>layer_norm::ln_bwd_kernel 当 ( WARPS_M == 1 )</code> <br> <code>layer_norm::ln_parallel_residual_bwd_kernel 当 ( WARPS_M == 1 )</code> |
| <a id="decision-12dd2c0ebf4c"></a><code>NUM_THREADS % bdx == 0</code> | <code>flashinfer::StateReductionKernelTraits</code> |
| <a id="decision-1b62821dcf5d"></a><code>NUM_WARPS == 4</code> | <code>flashinfer::mamba::checkpointing::compute_output_8bit</code> |
| <a id="decision-d906244db1b7"></a><code>NumBytePerSlice % NumBytesPerHeadDim == 0</code> | <code>tensorrt_llm::kernels::fmhaReductionKernel</code> |
| <a id="decision-23476d41dc80"></a><code>NumExpertWarps &lt;= WarpSize</code> | <code>moe::dev::routing::routingCustom::warpExclusiveScan</code> |
| <a id="decision-ef5b7e151323"></a><code>OutputTile&#91;0&#93; == 1 &amp;&amp; OutputTile&#91;1&#93; == 1</code> | <code>threadblock_swizzle.h</code> |
| <a id="decision-03f4f9791288"></a><code>PartialResult::nbRowsPerChunk == warpTile.y</code> | <code>Consumer::compute 当 IS_MLA</code> |
| <a id="decision-b6cec4c5db42"></a><code>RanksPerNode &lt;= MAX_RANKS_PER_NODE</code> | <code>flashinfer::trtllm_allreduce::reduce_fusion::lamport_style_one_shot_all_reduce_norm_kernel 当 (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900) &amp;&amp; (__CUDA_ARCH__ &lt; 1200))</code> |
| <a id="decision-ec2cd3f08cda"></a><code>SubTile&#91;0&#93; == 1 &amp;&amp; SubTile&#91;1&#93; == 1</code> | <code>threadblock_swizzle.h</code> |
| <a id="decision-074a2ec4f50c"></a><code>SwizzleBuf::cols == exactDiv(Gemm1Acc::cols, 2)</code> | <code>finalizeAndWriteOut_sync 当 !(IS_MLA) &amp;&amp; else of (SWAP_AB) ∧ m &lt; Gemm1Acc::rows / i &lt; GmmaAccCoreMat::rows</code> |
| <a id="decision-8219c5d41ebf"></a><code>Threads * kVecWidth == TileElems</code> | <code>flashinfer::mhc::__launch_bounds__</code> |
| <a id="decision-c3ce3b7de0cf"></a><code>WARPS_M == 1 &#124;&#124; Ktraits::CTAS_PER_ROW == 1</code> | <code>layer_norm::ln_bwd_kernel 当 ( WARPS_M == 1 )</code> <br> <code>layer_norm::ln_parallel_residual_bwd_kernel 当 ( WARPS_M == 1 )</code> |
| <a id="decision-4413ac2ca30c"></a><code>WARPS_N &lt;= 32</code> | <code>layer_norm::Stats&lt;1,WARPS_M,WARPS_N&gt;::compute</code> |
| <a id="decision-68477e72f61d"></a><code>WarpKernelMaxNumTokens &lt;= 127</code> | <code>moe::dev::routing::routingLlama4::routingIndicesWarpKernel</code> |
| <a id="decision-8c7f111f9365"></a><code>WarpKernelMaxNumTokens &lt;= WarpSize</code> | <code>moe::dev::routing::routingLlama4::routingIndicesWarpKernel 当 (params.mPtrScores != nullptr &amp;&amp; params.mPtrTopKIds == nullptr)</code> |
| <a id="decision-50e1f6b2e540"></a><code>WarpOutSwizzleBuf::rows % 8 == 0</code> | <code>Consumer 当 IS_MLA</code> |
| <a id="decision-e94aa9221057"></a><code>WorldSize % kRankChunk == 0</code> | <code>flashinfer::trtllm_mnnvl_allreduce::utils::reduceLamportRanksChunked</code> |
| <a id="decision-b635ac83e10a"></a><code>alibi_slopes.stride(-1) == 1</code> | <code>flash_api.cpp，else of (defined(FLASHATTENTION_DISABLE_ALIBI))、(alibi_slopes_.has_value())</code> <br> <code>mha_fwd_kvcache.cpp，(alibi_slopes_.has_value())</code> |
| <a id="decision-719155653519"></a><code>attn_bias.stride(3) == 1</code> | <code>launch_templates.cuh，(has_attn_bias)</code> |
| <a id="decision-544684381975"></a><code>batch_offset.has_value(</code> | <code>smxx_cublaslt.hpp，(batch_count.has_value())</code> |
| <a id="decision-79e49a6c1410"></a><code>beamWidth &lt; warp_size</code> | <code>mhaUtils.cuh</code> |
| <a id="decision-9f6a9fd185ff"></a><code>bias.size(0) == nheads</code> | <code>selective_state_update.cu</code> |
| <a id="decision-3bb037e58fd5"></a><code>bias.size(1) == dim</code> | <code>selective_state_update.cu</code> |
| <a id="decision-176fbcfaadcf"></a><code>bias.stride(0) == 1</code> | <code>selective_state_update.cu</code> |
| <a id="decision-5d207e7fce98"></a><code>bias.stride(1) == 0</code> | <code>selective_state_update.cu</code> |
| <a id="decision-a4c49262381b"></a><code>block_mask_tensor.dim() == 4 &amp;&amp; block_mask_tensor.size(0) == num_batch &amp;&amp; block_mask_tensor.size(1) == num_head_q &amp;&amp; block_mask_tensor.size(2) == expected_max_num_tile_m</code> | <code>entry.cc，(has_block_mask)</code> |
| <a id="decision-392637e89711"></a><code>block_table.stride(-1) == 1</code> | <code>dense_decode.h</code> <br> <code>flash_api.cpp，(paged_KV)</code> |
| <a id="decision-11648b79552b"></a><code>cache_buf_idx.size(0) == state_cache_size</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-b7fa13f4f83e"></a><code>cs.size(0) == batch + 1</code> | <code>selective_state_update.cu，(cu_seqlens.has_value())</code> |
| <a id="decision-23f31f4cbc91"></a><code>cs.size(0) &gt;= 2</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-9598a25b5403"></a><code>ctaShape.x * ctaShape.y == nbMathWarps</code> | <code>Consumer 当 IS_MLA</code> |
| <a id="decision-b6423dffcb4a"></a><code>ctaShapeInWarps.y == 1</code> | <code>mha.cu，!(IS_MLA)</code> <br> <code>mha.cu，!(IS_MLA)；(warpIdx.z == 0) / (isMultiBlock)</code> |
| <a id="decision-8daadf6b8d39"></a><code>ctaShapeInWarps.z == 2</code> | <code>mha.cu，!(IS_MLA)</code> |
| <a id="decision-57765771f329"></a><code>ctaSize &gt;= gemm1NbWarpGrps * nbVBuffers</code> | <code>mha.cu，!(IS_MLA) &amp;&amp; GRP_LOAD_V</code> |
| <a id="decision-8cc03789c184"></a><code>cumulative_local_expert_recv_stats-&gt;numel() == num_experts_per_rank</code> | <code>mega.hpp，(cumulative_local_expert_recv_stats.has_value())</code> |
| <a id="decision-96085e3a3d78"></a><code>cvtExpansion &lt;= LdGrain::size</code> | <code>reorderAndStoreGemmOutTile 当 !(IS_MLA) ∧ m &lt; exactDiv(dst.rows, 8) / n &lt; exactDiv(dst.cols * grainBytes / inputElemSize, 8 * 2)</code> |
| <a id="decision-fc503c0c5083"></a><code>db.size(0) == nheads</code> | <code>checkpointing_ssu.cu，(dt_bias.has_value())</code> |
| <a id="decision-701d3d7d73af"></a><code>db.size(1) == dim</code> | <code>checkpointing_ssu.cu，(dt_bias.has_value())</code> |
| <a id="decision-2e76d10c1303"></a><code>db.stride(0) == 1</code> | <code>checkpointing_ssu.cu，(dt_bias.has_value())</code> |
| <a id="decision-78b4434397cc"></a><code>db.stride(1) == 0</code> | <code>checkpointing_ssu.cu，(dt_bias.has_value())</code> |
| <a id="decision-bee5272a14e6"></a><code>decltype(size(a_kpair))::value == 8</code> | <code>flashinfer::mamba::checkpointing::replay_state_mma_8bit_chain 当 kpair &lt; NUM_K_PAIRS</code> |
| <a id="decision-926510db8a88"></a><code>decltype(size(frag_B))::value == 4</code> | <code>flashinfer::mamba::checkpointing::add_init_out_8bit</code> |
| <a id="decision-702fe0cec735"></a><code>decltype(size(frag_h))::value == FRAG_SIZE</code> | <code>flashinfer::mamba::checkpointing::replay_state_mma_8bit_chain 当 kpair &lt; NUM_K_PAIRS / local_n &lt; 2</code> |
| <a id="decision-6d3b118618e4"></a><code>decltype(size&lt;0, 0&gt;(frag))::value == 4</code> | <code>utils.h</code> |
| <a id="decision-ce609e53bfbb"></a><code>decltype(size&lt;0, 1&gt;(frag))::value == 2</code> | <code>utils.h</code> |
| <a id="decision-e5695fdf5c73"></a><code>decltype(size&lt;2&gt;(tensor))::value % 2 == 0</code> | <code>FLASH_NAMESPACE::Dropout::apply_dropout</code> |
| <a id="decision-9c807ec9de6d"></a><code>decltype(stride&lt;0, 0&gt;(frag))::value == 1</code> | <code>utils.h</code> |
| <a id="decision-477f8721cf09"></a><code>decltype(stride&lt;0, 1&gt;(frag))::value == 4</code> | <code>utils.h</code> |
| <a id="decision-b45b75faab37"></a><code>dim % d_split == 0</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-a2d61d794575"></a><code>dim / d_split &gt;= 32</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-e5a1354bf740"></a><code>dim == 2 or dim == 3</code> | <code>layout.hpp</code> |
| <a id="decision-6761d76c7ef7"></a><code>dk.stride(-1) == 1</code> | <code>flash_api.cpp，(dk_.has_value())</code> |
| <a id="decision-15502e7fd9ae"></a><code>dout.stride(-1) == 1</code> | <code>flash_api.cpp</code> |
| <a id="decision-8c044f26f543"></a><code>dq.stride(-1) == 1</code> | <code>flash_api.cpp，(dq_.has_value())</code> |
| <a id="decision-be550dfab91d"></a><code>dt.size(0) == 1</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-d825b3f5fc37"></a><code>dt.size(0) == batch</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> <br> <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-03ed1e48e29f"></a><code>dt.size(1) == nheads</code> | <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-eec78e3c5578"></a><code>dt.size(1) == npredicted</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-202be99b98c0"></a><code>dt.size(1) == ntokens_mtp</code> | <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-7dc0d2ba671c"></a><code>dt.size(1) == total_tokens</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-6d0f2dea3304"></a><code>dt.size(2) == dim</code> | <code>selective_state_update.cu</code> |
| <a id="decision-94c5ec6857a8"></a><code>dt.size(2) == nheads</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-105745977ef6"></a><code>dt.size(3) == dim</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-cd7e977e500a"></a><code>dt.stride(1) == 1</code> | <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-d92a4b8770bb"></a><code>dt.stride(2) == 0</code> | <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-6e3566ae9da6"></a><code>dt.stride(2) == 1</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-3dc2ab0af4cb"></a><code>dt.stride(3) == 0</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-048011a81ad7"></a><code>dv.stride(-1) == 1</code> | <code>flash_api.cpp，(dv_.has_value())</code> |
| <a id="decision-01072a4a5dc7"></a><code>elem_per_thread == 4</code> | <code>flashinfer::fused_layernorm::meta_fused_layernorm</code> |
| <a id="decision-5758ff122217"></a><code>elemsPerTileMember % 2 == 0</code> | <code>flashinfer::mamba::mtp::role_update_state_horizontal</code> <br> <code>flashinfer::mamba::mtp::update_state_async_horizontal</code> <br> <code>flashinfer::mamba::mtp::update_state_simple</code> |
| <a id="decision-2721f37c3fef"></a><code>exactDiv(gmma::instM, gmmaWarpsPerGrp) == grainBytes</code> | <code>loadVTileTransposed 当 !(IS_MLA) &amp;&amp; SWAP_AB ∧ i &lt; gemm1NbGmmaInstM</code> |
| <a id="decision-63664e372f00"></a><code>extra_kv-&gt;stride(1) == bytes_per_token</code> | <code>sparse_decode.h，(extra_kv.has_value())</code> |
| <a id="decision-27c146de7acd"></a><code>false</code> | <code>common.h，(orig_stride &gt; std::numeric_limits&lt;int&gt;::max())</code> <br> <code>create_tensor_map.cuh，ii &lt; tileShapes.size() / (tileShapes&#91;ii&#93; &gt; 256)</code> <br> <code>mha.cu，!(IS_MLA) &amp;&amp; else of (BEAM_WIDTH == 1) &amp;&amp; ENABLE_4BIT_KV_CACHE；(warpIdx.z == 0)</code> <br> <code>selective_state_update.cu，(x.dim() == 3 &amp;&amp; !has_cu_seqlens) / (x.dim() == 4 &#124;&#124; (x.dim() == 3 &amp;&amp; has_cu_seqlens))</code> |
| <a id="decision-790af9b490ae"></a><code>forceMmhaMaxSeqLenTile</code> | <code>envUtils.cpp</code> |
| <a id="decision-a8c9e48d3184"></a><code>gemm0CtaTileNbTokens % tokensPerPage == 0 &#124;&#124; tokensPerPage % gemm0CtaTileNbTokens == 0</code> | <code>KVTilePartLoader 当 !(IS_MLA)</code> |
| <a id="decision-f1defd91119a"></a><code>gran_k == 32 or gran_k == 128</code> | <code>layout.hpp，DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-1d001125906e"></a><code>has_int1&lt;Stride&gt;::value</code> | <code>layout.hpp</code> |
| <a id="decision-ff89cbf0b704"></a><code>head_dim % (THREADS_PER_WARP * 2) == 0</code> | <code>fused_qk_rmsnorm_rope.cuh</code> |
| <a id="decision-bedf4e22f2d4"></a><code>intermediate_state_indices.value().size(0) == batch</code> | <code>selective_state_update.cu</code> |
| <a id="decision-f12488b6ec63"></a><code>is_sfa.has_value(</code> | <code>layout.hpp，DG_TENSORMAP_COMPATIBLE、(auto p = std::get_if&lt;std::tuple&lt;int, int, int&gt;&gt;(&amp;recipe))</code> |
| <a id="decision-73b989226610"></a><code>is_static&lt;decltype(tXrA.layout())&gt;::value</code> | <code>ada_blockwise_gemm::AdaBlockwiseGemmKernel::operator</code> |
| <a id="decision-58eee85bcfd0"></a><code>it != supported_tile_nums.end()</code> | <code>trtllm_fused_moe_kernel_launcher.cu</code> |
| <a id="decision-127c3ee4dbfe"></a><code>k.stride(-1) == 1</code> | <code>flash_api.cpp</code> <br> <code>flash_api.cpp，(k_.has_value())</code> |
| <a id="decision-b71133b60935"></a><code>kCanPrefetchQs2r</code> | <code>flash_attn_mma_share_qkv.cu，tile_K_seqlen &lt; Tc</code> |
| <a id="decision-55f771949d41"></a><code>kColStride % kStep == 0</code> | <code>ffpa::swizzle::permuted</code> <br> <code>swizzle_permuted_j</code> |
| <a id="decision-3ab59cf151af"></a><code>kColStride &lt;= 16</code> | <code>ffpa::swizzle::permuted 当 (kStep == 4)</code> <br> <code>swizzle_permuted_j</code> |
| <a id="decision-b1951d993f55"></a><code>kColStride == 16 &#124;&#124; kColStride == 32 &#124;&#124; kColStride == 64 &#124;&#124; kColStride == 8</code> | <code>ffpa::swizzle::permuted</code> |
| <a id="decision-6ea6907a6937"></a><code>kDimQK % 32 == 0</code> | <code>stem_kernels.cuh</code> |
| <a id="decision-55af0e64face"></a><code>kDimV % 32 == 0</code> | <code>stem_kernels.cuh</code> |
| <a id="decision-b49b308f72f0"></a><code>kHeadDim &lt;= 256</code> | <code>ffpa_attn_fwd.cuh</code> |
| <a id="decision-f7e0c859e3fa"></a><code>kHiddenDim % 1024 == 0</code> | <code>flashinfer::trtllm_dsv3_router_gemm::generic_router_gemm_op</code> |
| <a id="decision-44926dbaf7fc"></a><code>kItemPerThread * kWarpSize &gt;= kQKHeadDim</code> | <code>rope.cu，(kNormPolicy &gt; 0)</code> |
| <a id="decision-9b8acba61650"></a><code>kMmaTileSeqLenP &lt;= 8 &amp;&amp; kMmaTileHeadDimV == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-e408c7032bb2"></a><code>kMmaTileSeqLenQ &lt;= 8 &amp;&amp; kMmaTileSeqLenK == 1</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-af69d12b1d5f"></a><code>kNumPacks &lt;= kWarpSize</code> | <code>rope.cu</code> |
| <a id="decision-28335bee8df2"></a><code>kNumVElemPerRow % kItemPerThread == 0</code> | <code>rope.cu</code> |
| <a id="decision-0197ff91d959"></a><code>kQKHeadDim % kItemPerThread == 0</code> | <code>rope.cu</code> <br> <code>rope.cu，(kNormPolicy &gt; 0)</code> |
| <a id="decision-9580a7c31c81"></a><code>kRankChunk &gt; 0</code> | <code>flashinfer::trtllm_mnnvl_allreduce::utils::reduceLamportRanksChunked</code> |
| <a id="decision-c93b7476ae04"></a><code>kStemBlockSize % kStride == 0</code> | <code>stem_kernels.cuh</code> |
| <a id="decision-1e09efd30b5f"></a><code>kStep == 4</code> | <code>swizzle_permuted_j 当 (kStep == 8)</code> |
| <a id="decision-1d76587ba5cf"></a><code>kStep == 4 &#124;&#124; kStep == 8</code> | <code>ffpa::swizzle::permuted</code> <br> <code>swizzle_permuted_j</code> |
| <a id="decision-89f44b5ca556"></a><code>kThreads % TokensPerBlock == 0</code> | <code>flashinfer::mhc::__launch_bounds__</code> |
| <a id="decision-dd09639d88ae"></a><code>kThreadsGroupSize == 1 &#124;&#124; kThreadsGroupSize == 2 &#124;&#124; kThreadsGroupSize == 4 &#124;&#124; kThreadsGroupSize == 8 &#124;&#124; kThreadsGroupSize == 16 &#124;&#124; kThreadsGroupSize == 32</code> | <code>flashinfer::trtllm_alltoall::computeSendRecvIndicesKernel</code> <br> <code>flashinfer::trtllm_alltoall::computeSendRecvRankCountKernel</code> |
| <a id="decision-4332ff72140c"></a><code>kTileN % block_size == 0</code> | <code>entry.cc</code> |
| <a id="decision-80b2f227e7a1"></a><code>kValTileSeqLenP == 1</code> | <code>ffpa_attn_fwd.cuh</code> <br> <code>ffpa_attn_fwd.cuh，tile_K_seqlen &lt; Tc_eff</code> |
| <a id="decision-abd57d5fc174"></a><code>kValTileSeqLenP == 1 &amp;&amp; kValTileHeadDimV == (kHeadDim / (kMmaAtomN * kMmaTileHeadDimV))</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-e806fe155e03"></a><code>kValTileSeqLenQ == 1</code> | <code>ffpa_attn_fwd.cuh，tile_K_seqlen &lt; Tc_eff</code> <br> <code>ffpa_attn_fwd.cuh，tile_K_seqlen &lt; Tc_eff / tile_K_d &lt; (kHeadDim / kMmaAtomK)</code> |
| <a id="decision-3bb80e84dc44"></a><code>kValTileSeqLenQ == 1 &amp;&amp; kValTileSeqLenK &lt;= 16</code> | <code>ffpa::prefill::check_large_d_compiling_states</code> <br> <code>ffpa::prefill::check_small_d_compiling_states</code> |
| <a id="decision-b11d995d88ef"></a><code>k_new.stride(-1) == 1</code> | <code>flash_api.cpp，(k_new_.has_value())</code> |
| <a id="decision-d4f932ebdc42"></a><code>kcache.stride(-1) == 1</code> | <code>dense_decode.h</code> <br> <code>flash_api.cpp</code> |
| <a id="decision-87696ce1e1b8"></a><code>kv.stride(1) == bytes_per_token</code> | <code>sparse_decode.h</code> |
| <a id="decision-ce64a04ac19a"></a><code>logits.dim() == 2</code> | <code>entry.cc</code> |
| <a id="decision-b49b1ecf50ac"></a><code>logits.stride(1) == 1</code> | <code>entry.cc</code> |
| <a id="decision-7a7edc39c9b9"></a><code>logits_row_stride &gt;= vocab_size</code> | <code>entry.cc</code> |
| <a id="decision-78030f299f79"></a><code>lse_partial.stride(-2) == 1</code> | <code>flash_api.cpp</code> |
| <a id="decision-d87ebc3bb0ad"></a><code>mPassingConfigIndices.size() &gt; 0</code> | <code>trtllm_gemm_runner.cu</code> <br> <code>trtllm_low_latency_gemm_runner.cu</code> |
| <a id="decision-0cbdb35ef603"></a><code>maxNumCtasInBatchDim &gt; 0</code> | <code>trtllm_batched_gemm_runner.cu，(!mOptions.staticBatch &amp;&amp; numTokens != 0)</code> |
| <a id="decision-eac42cf6626d"></a><code>nat.size(0) &gt;= batch</code> | <code>selective_state_update.cu，(num_accepted_tokens.has_value())</code> |
| <a id="decision-1725d50fb59d"></a><code>nbDims &gt;= 1 &amp;&amp; nbDims &lt;= 5</code> | <code>tma::〈x〉 当 (nbDims == 1) / (nbDims == 2) / (nbDims == 3) / (nbDims == 4) / (nbDims == 5)；x 取 loadAsync、storeAsync</code> |
| <a id="decision-bdd1336c8486"></a><code>nbIters == exactDiv(nbWarpIters, nbWorkingWarps)</code> | <code>reorder16bQHeadsToMatch8bKCache</code> |
| <a id="decision-85259d86350e"></a><code>nbQBuffers == 1</code> | <code>mha.cu，!(IS_MLA) &amp;&amp; SPEC_DEC；(warpIdx.z == 0)</code> <br> <code>mha.cu，!(IS_MLA) &amp;&amp; else of (SPEC_DEC)；(warpIdx.z == 0)</code> |
| <a id="decision-9ae90ad667c6"></a><code>nbTokens == gemm0CtaTileNbTokens</code> | <code>KVTilePartLoader::loadData 当 !(IS_MLA)</code> |
| <a id="decision-f4c4149870c9"></a><code>nbTokens == tokensPerTile</code> | <code>KVTilePartLoader::loadData 当 IS_MLA</code> |
| <a id="decision-dc7ed7078262"></a><code>nbValidRows &lt;= warpTile.y</code> | <code>mha.cu，!(IS_MLA)</code> <br> <code>mha.cu，!(IS_MLA) &amp;&amp; SPEC_DEC；(warpIdx.z == 0)</code> <br> <code>mha.cu，!(IS_MLA) &amp;&amp; else of (SPEC_DEC)；(warpIdx.z == 0)</code> |
| <a id="decision-6b4145a8bce1"></a><code>nbXTilesPerXIter * nbWarpGrpsPerXTile == gemm1NbWarpGrps</code> | <code>mha.cu，!(IS_MLA)；(warpIdx.z == 0) / (needMergeGlobal) / i &lt; nbXTilesPerXIter</code> |
| <a id="decision-83a41f0a173a"></a><code>nccl::utility::isPow2(nThreadsPow2) &amp;&amp; nThreadsPow2 &lt;= 32</code> | <code>ncclCoopTile 当 &amp;&amp; NCCL_CHECK_CUDACC</code> |
| <a id="decision-a697471f6a39"></a><code>ncclShmemScratchWarpSize() &gt;= WARP_SHM_SIZE</code> | <code>ncclNetDeviceUnpackInner</code> |
| <a id="decision-26db75af9506"></a><code>not is_sfa.has_value(</code> | <code>layout.hpp，DG_TENSORMAP_COMPATIBLE、(auto p = std::get_if&lt;std::tuple&lt;int, int, int&gt;&gt;(&amp;recipe)) / (auto p = std::get_if&lt;std::tuple&lt;int, int&gt;&gt;(&amp;recipe))</code> |
| <a id="decision-1bccf126b102"></a><code>notif_list.size(), expected_count</code> | <code>test_transfer.cpp</code> |
| <a id="decision-e8fd2202bdca"></a><code>npredicted == NPREDICTED, is_varlen ? "max_seqlen=" : "x.size(1)=", npredicted</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-f85a1a40bebe"></a><code>numElemsPerThread % 2 == 0</code> | <code>fused_qk_rmsnorm_rope.cuh</code> |
| <a id="decision-416c39026133"></a><code>num_experts % num_ranks == 0</code> | <code>mega.hpp</code> |
| <a id="decision-832eb347ef83"></a><code>num_experts_per_rank == num_experts_per_rank_</code> | <code>mega.hpp</code> |
| <a id="decision-c9fc6f7dfeb9"></a><code>num_ring_tokens % layout::kLCMCandidateBlockM == 0</code> | <code>mega.hpp</code> |
| <a id="decision-6da74f6dd87b"></a><code>num_seq_pad_per_group % tilem == 0</code> | <code>entry.cc</code> |
| <a id="decision-5a8682d75ef9"></a><code>num_tile_kv_in_mask &gt; 0</code> | <code>entry.cc，(has_block_mask)</code> |
| <a id="decision-2dbe94f1bdbd"></a><code>num_tokens &lt;= num_max_tokens_per_rank</code> | <code>mega.hpp</code> |
| <a id="decision-b5fb99d43d59"></a><code>offsetof(struct ncclComm, startMagic) == 0</code> | <code>comm.h</code> |
| <a id="decision-46c6995b664a"></a><code>offsetof(struct ncclCommProperties_v22902, ginType) == 34</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-4d49e233ccd0"></a><code>offsetof(struct ncclDevComm_v22902, ginContextCount) == 136</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-81524e939718"></a><code>offsetof(struct ncclDevComm_v22902, ginCounterBase) == 184</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-aae3412922ad"></a><code>offsetof(struct ncclDevComm_v22902, ginCounterCount) == 188</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-d782c736e533"></a><code>offsetof(struct ncclDevComm_v22902, ginHandles) == 144</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-682882e7c28e"></a><code>offsetof(struct ncclDevComm_v22902, ginNetDeviceTypes) == 137</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-a7480edf6f23"></a><code>offsetof(struct ncclDevComm_v22902, ginSignalBase) == 176</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-a515f1d9dd37"></a><code>offsetof(struct ncclDevComm_v22902, ginSignalCount) == 180</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-3dd5db7c7352"></a><code>offsetof(struct ncclDevComm_v22902, ginSignalShadows) == 192</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-cb0ecbd3d66d"></a><code>offsetof(struct ncclDevComm_v22902, lsaMultimem) == 112</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-41647ff8b2ad"></a><code>offsetof(struct ncclDevComm_v22902, lsaRank) == 12</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-f2dd5457bc46"></a><code>offsetof(struct ncclDevComm_v22902, lsaSize) == 16</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-99910d7323ca"></a><code>offsetof(struct ncclDevComm_v22902, lsaSize_rcp32) == 20</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-0d4d993e6faa"></a><code>offsetof(struct ncclDevComm_v22902, nRanks) == 4</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-134b8dd8265d"></a><code>offsetof(struct ncclDevComm_v22902, nRanks_rcp32) == 8</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-060ec0d5150c"></a><code>offsetof(struct ncclDevComm_v22902, rank) == 0</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-6ed2e8d498e5"></a><code>offsetof(struct ncclDevComm_v22902, resourceWindow) == 32</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-8ece251ba64a"></a><code>offsetof(struct ncclDevComm_v22902, resourceWindow_inlined) == 40</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-8bc9a5cbdccb"></a><code>offsetof(struct ncclDevComm_v22902, windowTable) == 24</code> | <code>devcomm_v22902.cc</code> |
| <a id="decision-6bfdd7f5d6e0"></a><code>old_B.size(0) == state_cache_size</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-4bfe3493e11c"></a><code>old_B.size(1) == 2</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-56a781eb74b3"></a><code>old_B.size(2) == max_window</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-0c94f01b6d5e"></a><code>old_B.size(3) == ngroups</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-473ca29eb4a1"></a><code>old_B.size(4) == dstate</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-5a13dda4c8e1"></a><code>old_B.stride(3) == dstate</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-d65ee89d9afc"></a><code>old_cumAdt.size(0) == state_cache_size</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-e07fe6493ac1"></a><code>old_cumAdt.size(1) == 2</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-880ec35d7adc"></a><code>old_cumAdt.size(2) == nheads</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-912eea88e00f"></a><code>old_cumAdt.size(3) == max_window</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-472cd1c71a94"></a><code>old_dt.size(0) == state_cache_size</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-40c1bd29deef"></a><code>old_dt.size(1) == 2</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-6e18deff7156"></a><code>old_dt.size(2) == nheads</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-71f3f36fb0a4"></a><code>old_dt.size(3) == max_window</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-729d9483e3d7"></a><code>old_x.size(0) == state_cache_size</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-b6c6154eb292"></a><code>old_x.size(1) == max_window</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-81b6c63faff5"></a><code>old_x.size(2) == nheads</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-847ce831eedf"></a><code>old_x.size(3) == dim</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-53bfa5c2a691"></a><code>old_x.stride(2) == dim</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-87fe58492073"></a><code>out.stride(-1) == 1</code> | <code>flash_api.cpp</code> <br> <code>flash_api.cpp，(out_.has_value())</code> |
| <a id="decision-8a6e4ee308eb"></a><code>out.write(data.data(), data.size(</code> | <code>compiler.hpp</code> |
| <a id="decision-625c027db7b2"></a><code>out_partial.stride(-1) == 1</code> | <code>flash_api.cpp</code> |
| <a id="decision-1d382d0492bd"></a><code>output.size(0) == 1</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-958550f4e2e6"></a><code>output.size(0) == batch</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> <br> <code>selective_state_update.cu，(out.has_value())</code> <br> <code>selective_state_update.cu，(out.has_value()) / (is_varlen)</code> |
| <a id="decision-bce8e3080044"></a><code>output.size(1) == nheads</code> | <code>selective_state_update.cu，(out.has_value())</code> <br> <code>selective_state_update.cu，(out.has_value()) / (is_varlen)</code> |
| <a id="decision-64c655d26d3c"></a><code>output.size(1) == npredicted</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-91c0e55c01f0"></a><code>output.size(1) == ntokens_mtp</code> | <code>selective_state_update.cu，(out.has_value()) / (is_varlen)</code> |
| <a id="decision-4766e2dd0e14"></a><code>output.size(1) == total_tokens</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-a7f593f4a625"></a><code>output.size(2) == dim</code> | <code>selective_state_update.cu，(out.has_value())</code> <br> <code>selective_state_update.cu，(out.has_value()) / (is_varlen)</code> |
| <a id="decision-70aa1f62516a"></a><code>output.size(2) == nheads</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(out.has_value()) / (is_varlen)</code> |
| <a id="decision-08665839e51e"></a><code>output.size(3) == dim</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(out.has_value()) / (is_varlen)</code> |
| <a id="decision-69461613720d"></a><code>output.stride(1) == dim</code> | <code>selective_state_update.cu，(out.has_value())</code> |
| <a id="decision-70751438e68e"></a><code>output.stride(2) == dim</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-d6770356518a"></a><code>page_table.stride(-1) == 1</code> | <code>flash_api.cpp，(paged_KV)</code> |
| <a id="decision-ea8fccc0574f"></a><code>persistentQ &amp;&amp; ctaShapeInWarps.y == 1</code> | <code>mha.cu，!(IS_MLA)</code> |
| <a id="decision-fd637b4870d4"></a><code>prev_num_accepted.size(0) == state_cache_size</code> | <code>checkpointing_ssu.cu</code> |
| <a id="decision-4c7df0eda223"></a><code>q.stride(-1) == 1</code> | <code>dense_decode.h</code> <br> <code>flash_api.cpp</code> |
| <a id="decision-2c41cb377081"></a><code>q_v.stride(-1) == 1</code> | <code>flash_api.cpp，(q_v_.has_value())</code> |
| <a id="decision-b60f579ed446"></a><code>rank(D) == Int&lt;3&gt;{}</code> | <code>utils.h</code> |
| <a id="decision-40dbd86bb38e"></a><code>rank(S) == Int&lt;3&gt;{}</code> | <code>utils.h</code> |
| <a id="decision-d2267bc61e83"></a><code>recipe_a.has_value() != recipe.has_value(</code> | <code>layout.hpp，DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-7bc99675068a"></a><code>recipe_a.has_value() == recipe_b.has_value(</code> | <code>layout.hpp，DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-3d3a8dbc454d"></a><code>remote_agent_name, getAgentName(i</code> | <code>single_write_test.cu，i &lt; agents.size() / j &lt; agents.size()</code> |
| <a id="decision-6e16ea6922a2"></a><code>requests_.size() - free_indices_.size()</code> | <code>libfabric_rail.cpp</code> |
| <a id="decision-e204c3dd9277"></a><code>resp.size(), 3</code> | <code>obj_cuobj_plugin.cpp，defined HAVE_CUOBJ_CLIENT</code> <br> <code>obj_plugin.cpp</code> |
| <a id="decision-21c6f743d1ca"></a><code>rowBytes % cacheLineSize == 0 &#124;&#124; cacheLineSize % rowBytes == 0</code> | <code>Array2D::&amp; at 当 1 ∧ (swizzle)</code> |
| <a id="decision-46218621e3b4"></a><code>rowBytes == 32</code> | <code>gmma::getSwizzleMode 当 (rowBytes % 128 == 0) / (rowBytes == 64)</code> |
| <a id="decision-d827bb1478d2"></a><code>rowsPerWarp % rowsPerWarpPerPass == 0</code> | <code>flashinfer::mamba::mtp::role_update_state</code> |
| <a id="decision-61a6609bc54e"></a><code>sanitizeBlockSize(getIntEnv(name))</code> | <code>envUtils.cpp</code> |
| <a id="decision-149d4c3406e4"></a><code>sanitizeBlockSize(std::nullopt)</code> | <code>envUtils.cpp</code> |
| <a id="decision-de63c709caea"></a><code>sbi.dim() == 1 &#124;&#124; sbi.dim() == 2</code> | <code>selective_state_update.cu</code> |
| <a id="decision-cfe8039b8981"></a><code>sbi.size(0) == batch</code> | <code>checkpointing_ssu.cu，(state_batch_indices.has_value())</code> |
| <a id="decision-692da1d1cc1f"></a><code>sbi.size(0) &gt;= batch</code> | <code>selective_state_update.cu</code> |
| <a id="decision-2d18ee0404d4"></a><code>sbi.size(1) &gt;= max_seqlen</code> | <code>selective_state_update.cu，(sbi.dim() == 2)</code> |
| <a id="decision-4a3354de520f"></a><code>seqlens.size(0) &lt;= 512</code> | <code>entry.cc</code> |
| <a id="decision-6bf8440fa598"></a><code>sf.dim() == 2</code> | <code>layout.hpp，DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-d0fbb98bb1af"></a><code>sf.scalar_type() == type_check.value(</code> | <code>layout.hpp，(type_check.has_value())</code> |
| <a id="decision-8a86c9ed50c3"></a><code>sf.size(-2) == ceil_div(mn, gran_mn</code> | <code>layout.hpp</code> |
| <a id="decision-3965c4ba27a5"></a><code>sf.size(-3) == num_groups.value(</code> | <code>layout.hpp，(num_groups.has_value())</code> |
| <a id="decision-63e098f31d0f"></a><code>sf.stride(-2) == 1 or mn == 1</code> | <code>layout.hpp，(tma_stride_check)</code> |
| <a id="decision-0350989d5a61"></a><code>sf.stride(-3) == sf.stride(-1) * sf.size(-1</code> | <code>layout.hpp，(tma_stride_check) / (num_groups.has_value())</code> |
| <a id="decision-99a0f68a3050"></a><code>size&lt;0&gt;(S) == size&lt;0&gt;(D)</code> | <code>utils.h</code> |
| <a id="decision-2d17103ee206"></a><code>size&lt;1&gt;(S) == size&lt;1&gt;(D)</code> | <code>utils.h</code> |
| <a id="decision-75d3c5adc6f0"></a><code>size&lt;2&gt;(S) == size&lt;2&gt;(D)</code> | <code>utils.h</code> |
| <a id="decision-cd366e72642d"></a><code>sm_version &gt;= 90 &amp;&amp; "Invalid cutlass GEMM config"</code> | <code>cutlass_gemm_configs.h，、(is_tma_warp_specialized)</code> |
| <a id="decision-d48b6ed76000"></a><code>std::get&lt;0&gt;(recipe) == 1 and std::get&lt;1&gt;(recipe) == 1</code> | <code>layout.hpp，DG_TENSORMAP_COMPATIBLE</code> |
| <a id="decision-0c6a263e701b"></a><code>std::is_standard_layout&lt;TllmGenFmhaRunnerParams&gt;::value</code> | <code>TllmGenFmhaRunnerParams::TllmGenFmhaRunnerParams</code> |
| <a id="decision-8d474113130f"></a><code>stem_block_size == 128 &amp;&amp; stem_stride == 16</code> | <code>entry.cc</code> |
| <a id="decision-fe0374a1f915"></a><code>storeUnits.x * storeUnits.y == 4</code> | <code>loadGemmOutTile 当 !(IS_MLA) &amp;&amp; __CUDA_ARCH__ &gt;= 900</code> <br> <code>storeOrderedGemmOutTile 当 !(IS_MLA) &amp;&amp; __CUDA_ARCH__ &gt;= 900</code> |
| <a id="decision-5ca1b9127c3d"></a><code>strides&#91;0&#93; == 1</code> | <code>create_tensor_map.cuh</code> |
| <a id="decision-848cbe0aa7b9"></a><code>strides&#91;1&#93; == sizes&#91;2&#93; * sizes&#91;3&#93;</code> | <code>selective_state_update.cu</code> |
| <a id="decision-e010b66d8905"></a><code>strides&#91;2&#93; == sizes&#91;3&#93;</code> | <code>selective_state_update.cu</code> |
| <a id="decision-22b65fac4014"></a><code>strides&#91;3&#93; == 1</code> | <code>selective_state_update.cu</code> |
| <a id="decision-66ac815bc75d"></a><code>symbol_names.size() == 1</code> | <code>kernel_runtime.hpp，else of (defined(DG_JIT_USE_LIBRARY_ENUM_KERNELS))</code> |
| <a id="decision-3e863e58f074"></a><code>t-&gt;dim() == 1, name</code> | <code>entry.cc</code> |
| <a id="decision-f6b8a22d6e7c"></a><code>t.dim() == N</code> | <code>layout.hpp</code> |
| <a id="decision-51d59f9b1ed9"></a><code>t.stride(-1) == 1</code> | <code>layout.hpp</code> |
| <a id="decision-a7bb4998a921"></a><code>t.stride(-2) == 1 or t.stride(-1) == 1</code> | <code>layout.hpp</code> |
| <a id="decision-b7cc934ee333"></a><code>t.stride(0) == t.size(-2) * t.size(-1</code> | <code>layout.hpp，(dim == 3)</code> |
| <a id="decision-6442a2ad895f"></a><code>temperature-&gt;dim() == 1</code> | <code>entry.cc，(temperature.has_value())</code> |
| <a id="decision-91896557b1c1"></a><code>thrdsPerSeg &gt; 0 &amp;&amp; thrdsPerSeg &lt;= warp_size</code> | <code>copyPartialHeadsAsync</code> |
| <a id="decision-6f05a4741820"></a><code>tileSize == 64</code> | <code>warpGrpApplyMask 当 !(IS_MLA) &amp;&amp; else of (SWAP_AB) &amp;&amp; SPEC_DEC</code> |
| <a id="decision-f47faeab1772"></a><code>tokensPerPage % tokensPerTile == 0 &#124;&#124; tokensPerTile % tokensPerPage == 0</code> | <code>KVTilePartLoader 当 IS_MLA</code> |
| <a id="decision-76992dfcad55"></a><code>topk-&gt;dim() == 1</code> | <code>entry.cc，(topk.has_value())</code> |
| <a id="decision-aba2fb6b6f51"></a><code>typedef struct { int nranks</code> | <code>gin_proxy_device_host_common.h</code> |
| <a id="decision-7b7c5068501d"></a><code>useTileSizeKv64</code> | <code>envUtils.cpp</code> |
| <a id="decision-3b6ecd85076f"></a><code>using Reducer = layer_norm::Reducer&lt;reduce_t, CTAS_PER_ROW, WARPS_M, WARPS_N&gt;</code> | <code>ln_kernel_traits.h</code> |
| <a id="decision-2af51bdd13b5"></a><code>using Stats = layer_norm::Stats&lt;compute_t, CTAS_PER_ROW, WARPS_M, WARPS_N&gt;</code> | <code>ln_kernel_traits.h</code> |
| <a id="decision-3c596bd99a22"></a><code>v.stride(-1) == 1</code> | <code>flash_api.cpp</code> <br> <code>flash_api.cpp，(k_.has_value())</code> |
| <a id="decision-65e349634665"></a><code>v_new.stride(-1) == 1</code> | <code>flash_api.cpp，(k_new_.has_value())</code> |
| <a id="decision-7425dd19b905"></a><code>vcache.stride(-1) == 1</code> | <code>flash_api.cpp</code> |
| <a id="decision-a74439ee1b15"></a><code>warpTile.x &gt;= cacheVTileSeqLen</code> | <code>mha.cu，!(IS_MLA)</code> |
| <a id="decision-6f13486ec2a1"></a><code>warp_size * nbWarps &gt;= beamWidth * nbLoadedPages</code> | <code>loadPagesForBeamSearchAsync</code> |
| <a id="decision-853e8bf398a7"></a><code>weight_gamma.dim() == 1 &amp;&amp; weight_gamma.size(0) == token_dim</code> | <code>entry.cc，(rmsnorm_fusion)</code> |
| <a id="decision-8a148bccd4e1"></a><code>x.size(0) == 1</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-0c9ce17d3803"></a><code>x.size(0) == batch</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-0a7b8f4f7faa"></a><code>x.size(1) == nheads</code> | <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-7609a8b2a7df"></a><code>x.size(1) == npredicted</code> | <code>checkpointing_ssu.cu，(is_varlen)</code> |
| <a id="decision-1ac605ac67ad"></a><code>x.size(2) == dim</code> | <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-5c05a3796ba4"></a><code>x.size(2) == nheads</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-5d3eb9ead7f6"></a><code>x.size(3) == dim</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-46f30313de57"></a><code>x.stride(1) == dim</code> | <code>selective_state_update.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-b9b8bde76f9f"></a><code>x.stride(2) == dim</code> | <code>checkpointing_ssu.cu</code> <br> <code>selective_state_update.cu，(is_varlen)</code> |
| <a id="decision-c40201697d04"></a><code>z_tensor.size(0) == batch</code> | <code>selective_state_update.cu，(z.has_value())</code> <br> <code>selective_state_update.cu，(z.has_value()) / (is_varlen)</code> |
| <a id="decision-33d46982e068"></a><code>z_tensor.size(1) == nheads</code> | <code>selective_state_update.cu，(z.has_value())</code> <br> <code>selective_state_update.cu，(z.has_value()) / (is_varlen)</code> |
| <a id="decision-c73ec17c697b"></a><code>z_tensor.size(1) == ntokens_mtp</code> | <code>selective_state_update.cu，(z.has_value()) / (is_varlen)</code> |
| <a id="decision-7c8dba1c6a56"></a><code>z_tensor.size(2) == dim</code> | <code>selective_state_update.cu，(z.has_value())</code> <br> <code>selective_state_update.cu，(z.has_value()) / (is_varlen)</code> |
| <a id="decision-dbc2f037133d"></a><code>z_tensor.size(2) == nheads</code> | <code>selective_state_update.cu，(z.has_value()) / (is_varlen)</code> |
| <a id="decision-1ea7a3497380"></a><code>z_tensor.size(3) == dim</code> | <code>selective_state_update.cu，(z.has_value()) / (is_varlen)</code> |
| <a id="decision-12eea86a3850"></a><code>z_tensor.stride(1) == dim</code> | <code>selective_state_update.cu，(z.has_value())</code> |
| <a id="decision-1f46dbb63790"></a><code>zv.size(0) == 1</code> | <code>checkpointing_ssu.cu，(z.has_value()) / (is_varlen)</code> |
| <a id="decision-bab90612bafa"></a><code>zv.size(0) == batch</code> | <code>checkpointing_ssu.cu，(z.has_value()) / (is_varlen)</code> |
| <a id="decision-50f766676eaa"></a><code>zv.size(1) == npredicted</code> | <code>checkpointing_ssu.cu，(z.has_value()) / (is_varlen)</code> |
| <a id="decision-08e06abf1437"></a><code>zv.size(1) == total_tokens</code> | <code>checkpointing_ssu.cu，(z.has_value()) / (is_varlen)</code> |
| <a id="decision-1e503cabc79c"></a><code>zv.size(2) == nheads</code> | <code>checkpointing_ssu.cu，(z.has_value())</code> |
| <a id="decision-a0041c82f55f"></a><code>zv.size(3) == dim</code> | <code>checkpointing_ssu.cu，(z.has_value())</code> |
| <a id="decision-f070d5ecfe2c"></a><code>zv.stride(2) == dim</code> | <code>checkpointing_ssu.cu，(z.has_value())</code> |

固定源码示例。[flash_api.cpp L1241](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/flash_attn/flash_api.cpp#L1241) · [flash_api.cpp L1242](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/flash_attn/flash_api.cpp#L1242)

<a id="decide-types"></a>

### 元素类型、数值与转换

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-9e5b78f36db4"></a><code>OnlineSoftmax</code> | <code>NUM_ROWS_PER_THREAD、/*WITH_SCALE=*/true</code> <br> <code>float</code> |
| <a id="decision-4274565604df"></a><code>TensorReductionAffineContiguousParams</code> | <code>Rank、ReducedRank、ElementOutput、ElementSource、ReductionOp、VectorLength、ElementCompute、Threads、BatchSize</code> |
| <a id="decision-c26776c943e4"></a><code>TensorReductionAffineStridedParams</code> | <code>Rank、ReducedRank、ElementOutput、ElementSource、ReductionOp、VectorLength、ElementCompute、Threads、BatchSize</code> |
| <a id="decision-8f103143e434"></a><code>Wmma</code> | <code>InstructionShape_、ElementA、LayoutA、ElementB、LayoutB、ElementC、LayoutC、Operator_ @ defined(CUTLASS_ARCH_WMMA_ENABLED)</code> |
| <a id="decision-4249e6b70625"></a><code>WmmaFragmentArray</code> | <code>nvcuda::wmma::fragment&lt;Use, m, n, k, ElementT, Layout&gt;、kFragments @ defined(CUTLASS_ARCH_WMMA_ENABLED)</code> |
| <a id="decision-23dbdc9030a8"></a><code>complex</code> | <code>double</code> <br> <code>float</code> |
| <a id="decision-bed7d34a85cd"></a><code>fast_mod_div</code> | <code>uint32_t</code> |
| <a id="decision-11a58fa44586"></a><code>fragment</code> | <code>Use、m、n、k、ElementT、Layout @ defined(CUTLASS_ARCH_WMMA_ENABLED)</code> |
| <a id="decision-1b96920840a6"></a><code>fwd_epilogue_t2r_kk</code> | <code>TileT、UseTF32Inverse、RoundingTF32 @ (idx_in_warpgroup &lt; 64)</code> |
| <a id="decision-1d8cd30e7664"></a><code>map_to_cutlass</code> | <code>cutlass::bfloat16_t</code> <br> <code>half</code> <br> <code>nv_bfloat16</code> |
| <a id="decision-9cadfab9aa11"></a><code>tuple_element</code> | <code>I、CUTE_STL_NAMESPACE::tuple&lt;T...&gt;</code> <br> <code>I、CUTE_STL_NAMESPACE::tuple&lt;T...&gt; @ defined(CUTE_STL_NAMESPACE_IS_CUDA_STD)</code> |
| <a id="decision-6a6925e3fe31"></a><code>type_c</code> | <code>typename CUTE_STL_NAMESPACE::tuple_element&lt;I, CUTE_STL_NAMESPACE::tuple&lt;T...&gt;&gt;::type</code> <br> <code>typename CUTE_STL_NAMESPACE::tuple_element&lt;I, CUTE_STL_NAMESPACE::tuple&lt;T...&gt;&gt;::type @ defined(CUTE_STL_NAMESPACE_IS_CUDA_STD)</code> |

固定源码示例。[type_list.hpp L122](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/container/type_list.hpp#L122) · [type_list.hpp L88](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/container/type_list.hpp#L88)

### 调度、目标与后端

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-b58b640cfbe2"></a><code>BatchDecodeWithPagedKVCacheDispatched</code> | <code>HEAD_DIM_QK、POS_ENCODING_MODE、AttentionVariant</code> |
| <a id="decision-5fa9a8387608"></a><code>BatchDecodeWithPagedKVCacheDispatchedMLA</code> | <code>HEAD_DIM_CKV、HEAD_DIM_KPE、AttentionVariant、Params</code> |
| <a id="decision-fb793485a1fd"></a><code>BatchDecodeWithPagedKVCacheDispatchedMlaCuteSM80</code> | <code>HEAD_DIM_CKV、HEAD_DIM_KPE、QO_TILE_LEN、Params</code> |
| <a id="decision-cbd71cb0e44a"></a><code>BatchDecodeWithPagedKVCacheWorkEstimationDispatched</code> | <code>GROUP_SIZE、HEAD_DIM_QK、POS_ENCODING_MODE、AttentionVariant、Params</code> |
| <a id="decision-f9e14786241b"></a><code>BatchDecodeWithPagedKVCacheWorkEstimationDispatchedMLA</code> | <code>HEAD_DIM_CKV、HEAD_DIM_KPE、AttentionVariant、Params</code> |
| <a id="decision-2a65e75da12a"></a><code>BatchDecodeWithPagedKVCacheWorkEstimationDispatchedMlaCuteSM80</code> | <code>HEAD_DIM_CKV、HEAD_DIM_KPE、QO_TILE_LEN、AttentionVariant、Params</code> |
| <a id="decision-9eaef867761d"></a><code>BatchPrefillWithPagedKVCacheDispatched</code> | <code>CTA_TILE_Q、HEAD_DIM_QK、HEAD_DIM_VO、POS_ENCODING_MODE、/*use_fp16_qk_reduction=*/USE_FP16_QK_REDUCTION、MASK_MODE、AttentionVariant、PagedParams</code> <br> <code>HEAD_DIM_QK、HEAD_DIM_VO、MASK_MODE、USE_SLIDING_WINDOW、SAME_SCHEDULER_FOR_ALL_HEADS、AttentionVariant</code> |
| <a id="decision-0823245799ae"></a><code>BatchPrefillWithRaggedKVCacheDispatched</code> | <code>CTA_TILE_Q、HEAD_DIM_QK、HEAD_DIM_VO、POS_ENCODING_MODE、/*use_fp16_qk_reduction=*/USE_FP16_QK_REDUCTION、MASK_MODE、AttentionVariant、RaggedParams</code> <br> <code>HEAD_DIM_QK、HEAD_DIM_VO、MASK_MODE、USE_SLIDING_WINDOW、SAME_SCHEDULER_FOR_ALL_HEADS、AttentionVariant</code> |
| <a id="decision-de512138b78e"></a><code>SingleDecodeWithKVCacheDispatched</code> | <code>HEAD_DIM_QK、POS_ENCODING_MODE、AttentionVariant</code> |
| <a id="decision-9f6782181ebb"></a><code>SinglePrefillWithKVCacheDispatched</code> | <code>HEAD_DIM_QK、HEAD_DIM_VO、MASK_MODE、USE_SLIDING_WINDOW、AttentionVariant</code> <br> <code>HEAD_DIM_QK、HEAD_DIM_VO、POS_ENCODING_MODE、/*use_fp16_qk_reduction=*/USE_FP16_QK_REDUCTION、MASK_MODE、AttentionVariant</code> |
| <a id="decision-f125b09c36a5"></a><code>TopKDispatch</code> | <code>c_type、int32_t</code> |
| <a id="decision-df47cfd6ed05"></a><code>TopKPageTableTransformDispatch</code> | <code>c_type、int32_t</code> |
| <a id="decision-5cce43ca973f"></a><code>TopKRaggedTransformDispatch</code> | <code>c_type、int32_t</code> |
| <a id="decision-e0130715c4f2"></a><code>dispatch_kernel</code> | <code>TypeA、TypeB、TypeC、AccType、TypeBias、UmmaMajorA、UmmaMajorB</code> |

固定源码示例。[batch_decode.cu L193-L194](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/batch_decode.cu#L193-L194) · [batch_decode.cu L64-L65](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/batch_decode.cu#L64-L65)

### 生产者、消费者与完成

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-54811ee9fe43"></a><code>atomic</code> | <code>bool</code> <br> <code>bool @ !defined(PARAM_H_INCLUDED)</code> <br> <code>int</code> <br> <code>size_t</code> <br> <code>uint32_t</code> <br> <code>uint32_t @ (sock-&gt;abortFlag &amp;&amp; std::atomic_load_explicit((std::atomic&lt;uint32_t&gt;*)sock-&gt;abortFlag, std::memory_order_acquire))</code> <br> <code>uint64_t</code> |
| <a id="decision-af3afe409d61"></a><code>atomic_add</code> | <code>complex&lt;T&gt;</code> |
| <a id="decision-e0cc95b16bff"></a><code>atomic_ref</code> | <code>uint64_t @ NCCL_CHECK_CUDACC</code> <br> <code>uint64_t @ NCCL_CHECK_CUDACC ∧ (coop.thread_rank() == 0)</code> <br> <code>uint64_t、cuda::thread_scope_system @ else of (defined(DOCA_GPUNETIO_VERBS_HAS_STORE_RELAXED_MMIO)) ∧ (!(code_opt &amp; DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_DB_RINGING)) / i &lt; num_qps / (old_prod_indices&#91;i&#93; &lt; prod_indices&#91;i&#93;)</code> |
| <a id="decision-826544011782"></a><code>atomic_wrapper</code> | <code>uint64_t</code> |
| <a id="decision-3aac3fd9d9c8"></a><code>doca_gpu_dev_verbs_atomic_max</code> | <code>uint64_t、resource_sharing_mode、true @ ∧ (!(code_opt &amp; DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_DB_RINGING)) / i &lt; num_qps</code> |
| <a id="decision-dd4e12778916"></a><code>doca_gpu_dev_verbs_atomic_read</code> | <code>uint64_t、DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU @ ∧ (abortFlag) / peer &lt; ctx.nRanks</code> |
| <a id="decision-d763b849accc"></a><code>run_fwd_for_small_topk_phase1_kernel</code> | <code>SparseAttnFwdMode::DecodeWithSplitKV、512</code> <br> <code>SparseAttnFwdMode::Prefill、512</code> |
| <a id="decision-c44337012630"></a><code>run_fwd_phase1_kernel</code> | <code>512</code> <br> <code>512、false</code> <br> <code>512、false @ (params.d_qk == 512) / (have_topk_length)</code> <br> <code>512、true</code> <br> <code>512、true @ (params.d_qk == 512) / (have_topk_length)</code> <br> <code>576</code> <br> <code>576、false</code> |
| <a id="decision-ec2dad88b4b0"></a><code>run_fwd_phase1_kernel</code> | <code>576、false @ (params.d_qk == 512) / (params.d_qk == 576) / (have_topk_length)</code> <br> <code>576、true</code> <br> <code>576、true @ (params.d_qk == 512) / (params.d_qk == 576) / (have_topk_length)</code> <br> <code>HEAD_DIM_QK、HAVE_TOPK_LENGTH</code> |

固定源码示例。[gin_gdaki.h L429](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/include/nccl_device/gin/gdaki/gin_gdaki.h#L429) · [gin__funcs.h L725](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/include/nccl_device/impl/gin__funcs.h#L725)

### 返回值、状态与作用域

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-d324de1e622f"></a><code>BlockLoad</code> | <code>bool、256、8、cub::BLOCK_LOAD_VECTORIZE</code> |
| <a id="decision-1d276154cda6"></a><code>CuBlasLtDescriptor</code> | <code>cublasLtMatmulDescOpaque_t、&amp;cublasLtMatmulDescDestroy</code> <br> <code>cublasLtMatmulPreferenceOpaque_t、&amp;cublasLtMatmulPreferenceDestroy</code> |
| <a id="decision-539eada47cce"></a><code>Tensor4DPermute0213ColumnMajor</code> | <code>D1、D2</code> <br> <code>D2、D1</code> |
| <a id="decision-bb5b585c4296"></a><code>Tensor4DPermute0213ColumnMajorInverse</code> | <code>D1、D2</code> |
| <a id="decision-3161a97f9518"></a><code>Tensor4DPermute0213RowMajor</code> | <code>D1、D2</code> <br> <code>D2、D1</code> |
| <a id="decision-34c7221042b7"></a><code>Tensor4DPermute0213RowMajorInverse</code> | <code>D1、D2</code> |
| <a id="decision-0900dca87ea6"></a><code>Tensor5DPermute02413ColumnMajor</code> | <code>T1、T2、T3</code> |
| <a id="decision-21cc7fb20767"></a><code>Tensor5DPermute02413ColumnMajorInverse</code> | <code>T1、T2、T3</code> |
| <a id="decision-116fac4fd0a8"></a><code>Tensor5DPermute20314RowMajor</code> | <code>T1、T2、T3</code> |
| <a id="decision-fc36c7921f09"></a><code>Tensor5DPermute20314RowMajorInverse</code> | <code>T1、T2、T3</code> |
| <a id="decision-08ba771a3a5d"></a><code>integer_subbyte</code> | <code>Bits、Signed</code> |
| <a id="decision-14842db3151e"></a><code>size</code> | <code>0 @ !defined(__CUDACC_RTC__)</code> <br> <code>1 @ !defined(__CUDACC_RTC__)</code> <br> <code>2 @ !defined(__CUDACC_RTC__)</code> |
| <a id="decision-8d4ca8a1d4b2"></a><code>tgv_gemm_impl</code> | <code>cutlass_input_type、cutlass_output_type</code> |

固定源码示例。[kernel_hardware_info.h L115](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/kernel_hardware_info.h#L115) · [kernel_hardware_info.h L116](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/kernel_hardware_info.h#L116)

### 存储空间、地址与对齐

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-ef501c79e7e8"></a><code>is_smem</code> | <code>P、void_t&lt;typename P::iterator&gt;</code> <br> <code>smem_ptr&lt;P&gt;</code> |
| <a id="decision-ee9683c9eb5a"></a><code>iter_adaptor</code> | <code>P、smem_ptr&lt;P&gt;</code> |

固定源码示例。[pointer.hpp L157](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/pointer.hpp#L157) · [pointer.hpp L163](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/pointer.hpp#L163)

### 坐标、布局与分块

| 字段 | 实例中的选择 |
|---|---|
| <a id="decision-3003104cff54"></a><code>CuBlasLtDescriptor</code> | <code>cublasLtMatrixLayoutOpaque_t、&amp;cublasLtMatrixLayoutDestroy</code> |
| <a id="decision-35ff93deab05"></a><code>MatrixShape</code> | <code>1、1</code> <br> <code>1、1 @ defined(CUTLASS_ARCH_WMMA_ENABLED)</code> |
| <a id="decision-6c1f62e234ce"></a><code>WmmaTensorOpPolicy</code> | <code>WarpShape、OperatorShape、layout::RowMajor @ defined(CUTLASS_ARCH_WMMA_ENABLED)</code> |
| <a id="decision-e454901dd294"></a><code>max_threads</code> | <code>BlockPersistentRunner1、BlockPersistentRunner2、BlockReductionRunner</code> <br> <code>Runner1、RestRunners...</code> <br> <code>Runner1、Runner2、RestRunners...</code> <br> <code>Runner2、RestRunners...</code> |

固定源码示例。[persistent_template.cuh L50](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/persistent_template.cuh#L50) · [persistent_template.cuh L52](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/persistent_template.cuh#L52)

<a id="decide-values"></a>

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e38b1a570816"></a><code>(defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 800) &amp;&amp; defined(ENABLE_BF16))</code> | <code>#if (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 800) &amp;&amp; defined(ENABLE_BF16)) → &#124;&#124; std::is_same_v&lt;T_in, __nv_bfloat16&gt;</code> |
| <a id="decision-057a6d4df7ee"></a><code>QuantizationSFLayout</code> | <code>enum class QuantizationSFLayout { // Block scale factors are stored in swizzled layout for cutlass FP4 kernel. Scale factor // blocks are organized in 512-byte blocks in global memory, with each block having 128x4 FP8 // values. The SF matrix dimensions are therefore padded - rows to the nearest multiple of 128 and // columns to the nearest multiple of 4. // // The scale factor block rows map to data block rows in an interleaved pattern: // For a scale factor row 'i', it maps to data block row: (i % 4) * 32 + (i / 4) // Column 'j' in the scale factor block corresponds to scaling the j-th block in the data tensor. SWIZZLED_128x4, SWIZZLED_8x4, // Block scale factors are stored in linear layout (row-major). This is used in some trtllm-gen // kernels standard. LINEAR } → 显式类型/枚举或初值</code> |
| <a id="decision-b94b6bd42033"></a><code>RADIX_TOPK_MAX_DETERMINISTIC_CTAS_PER_GROUP = 256</code> | <code>constexpr uint32_t RADIX_TOPK_MAX_DETERMINISTIC_CTAS_PER_GROUP = 256 → 显式类型/枚举或初值</code> |
| <a id="decision-21a25b1b65f6"></a><code>ScaleFormat</code> | <code>enum class ScaleFormat { POW2_FP32, UE8M0_BYTE, ARBITRARY_FP32 } → 显式类型/枚举或初值</code> |
| <a id="decision-577b1368b16f"></a><code>__CUDA_ARCH__</code> | <code>#ifdef __CUDA_ARCH__ → r = __float_as_uint(v)</code> <br> <code>#ifdef __CUDA_ARCH__ → r = __uint_as_float(v)</code> |
| <a id="decision-9cc433900db2"></a><code>kMaxDForOStoreFloat32 = 512</code> | <code>static constexpr int kMaxDForOStoreFloat32 = 512 → 显式类型/枚举或初值</code> |

固定源码示例。[preQuantScaleKernel.cu L57](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/kernels/preQuantScaleKernel.cu#L57) · [model_type.h L37](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/sparse_mla_sm120/model/model_type.h#L37)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-bb8844cef88f"></a><code>(defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000 &amp;&amp; __CUDA_ARCH__ &lt; 1200))</code> | <code>#if (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000 &amp;&amp; __CUDA_ARCH__ &lt; 1200)) → #define KERUTILS_ENABLE_SM100A</code> |
| <a id="decision-dfde5f9a767b"></a><code>(defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000))</code> | <code>#if (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)) → #define KERUTILS_ENABLE_SM100</code> |
| <a id="decision-e0cb69db2a7d"></a><code>(defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 800))</code> | <code>#if (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 800)) → #define KERUTILS_ENABLE_SM80</code> |
| <a id="decision-75be2e04fac5"></a><code>(defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900 &amp;&amp; __CUDA_ARCH__ &lt; 1000))</code> | <code>#if (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900 &amp;&amp; __CUDA_ARCH__ &lt; 1000)) → #define KERUTILS_ENABLE_SM90A</code> |
| <a id="decision-8952282b8972"></a><code>(defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900))</code> | <code>#if (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900)) → #define KERUTILS_ENABLE_SM90</code> |
| <a id="decision-500d6be2c5a9"></a><code>B300</code> | <code>- SM100/103 (Blackwell B200, B300): Native float2 packed math (FFMA2); primary target → 手册、列表或目标标签</code> <br> <code>f"Blockscaled GEMM requires SM100 (B200/B300) or SM110; got SM{sm_major}x. " → Assert @ _run_blockscaled</code> |
| <a id="decision-4361e9a2e8b5"></a><code>CuTe make_stride</code> | <code>原函数入口 → kda_sm100.cu</code> |
| <a id="decision-85d6ae2daaec"></a><code>SM100,B200,B300</code> | <code>- SM100/103 (Blackwell B200, B300): Native float2 packed math (FFMA2); primary target → 手册、列表或目标标签</code> |
| <a id="decision-b2e89b2d0f19"></a><code>SM100,B200,B300,SM110</code> | <code>f"Blockscaled GEMM requires SM100 (B200/B300) or SM110; got SM{sm_major}x. " → Assert @ _run_blockscaled</code> |
| <a id="decision-123018ec739f"></a><code>SM100,B200,SM103,B300</code> | <code>Returns ``True`` for SM100 (e.g. B200) and SM103 (e.g. B300). → 手册、列表或目标标签</code> |
| <a id="decision-57bf601a0f43"></a><code>SM100,SM103</code> | <code>"CuteDSL NVFP4 fused MoE (SM100/SM103). Accepts NvFP4-packed input + " → 赋给 cute_dsl_fused_moe_nvfp4_trace</code> <br> <code>"Dynamic tokensPerPage tests require SM100 or SM103 Blackwell GPUs." → compute_capability&#91;0&#93; != 10；Expr @ _skip_if_not_blackwell</code> <br> <code>"Please set CULA_DISABLE_SM100=1 and CULA_DISABLE_SM103=1 to disable them, " → 手册、列表或目标标签</code> <br> <code>"batch_deepgemm_fp8_nt_groupwise is only supported on SM100, SM103." → compute_capability&#91;0&#93; != 10；Expr @ test_fp8_groupwise_batch_deepgemm_masked</code> |
| <a id="decision-54fcf63576da"></a><code>SM100,SM103</code> | <code>"gemm_fp8_nt_groupwise is only supported on SM100, SM103 in trtllm backend." → backend == 'trtllm' ∧ compute_capability&#91;0&#93; != 10；Expr @ test_fp8_groupwise_gemm</code> <br> <code>"group_deepgemm_fp8_nt_groupwise is only supported on SM100, SM103 in trtllm backend." → compute_capability&#91;0&#93; != 10；Expr @ test_fp8_groupwise_group_deepgemm</code> <br> <code>- SM100 vs SM103 architecture dispatch for TMEM load (plain vs fused-reduce) → 手册、列表或目标标签</code> |
| <a id="decision-1e4bdecd236a"></a><code>SM100,SM103</code> | <code>- ``backend="cute-dsl"`` (SM100/SM103 ``CuteDslMoEWrapper``): gated SwiGLU only, → 手册、列表或目标标签</code> <br> <code>All tests run on SM100/SM103 only (Blackwell). → 手册、列表或目标标签</code> <br> <code>CC_MAJOR != 10, reason="DiT attention tests require SM100/SM103 (Blackwell)." → FunctionDef @ 〈x〉；x 取 test_trtllm_ragged_dit_qk_bf16_v_fp8、test_trtllm_ragged_dit_qkv_fp8</code> <br> <code>Contains the SM100 vs SM103 architecture dispatch for TMEM load, → 手册、列表或目标标签</code> |
| <a id="decision-45bda3d64f74"></a><code>SM100,SM103</code> | <code>DEFAULT_CASE(100) // 100 because we use the same member variable for SM100 and SM103 → defined(ENABLE_FP4) &amp;&amp; defined(COMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS)；模板实参或程序内命名</code> <br> <code>Enables sparse MLA when greater than zero. On SM100/SM103 this selects → 手册、列表或目标标签</code> <br> <code>On SM100/SM103 dense MLA, calling under ``flashinfer.autotune(True)`` with → 手册、列表或目标标签</code> <br> <code>Requires Blackwell SM100/SM103 architecture. The specialized problem-size → 手册、列表或目标标签</code> |
| <a id="decision-d9caf8288756"></a><code>SM100,SM103</code> | <code>Requires Blackwell SM100/SM103 architecture. The specialized → 手册、列表或目标标签</code> <br> <code>Requires SM100 or SM103 architecture. Supported dtypes are → 手册、列表或目标标签</code> <br> <code>SM100/SM103 TRTLLM-GEN sparse MLA it is the usual paged block table. → 手册、列表或目标标签</code> <br> <code>Supported architectures: SM100, SM103. This is the simple functional → 手册、列表或目标标签</code> <br> <code>Supported architectures: SM100, SM103. → 手册、列表或目标标签</code> <br> <code>Test cute_dsl_fp4_block_scale_moe (CuTe DSL NVFP4 MoE on SM100/SM103). → 手册、列表或目标标签</code> |
| <a id="decision-61c2ef3d6a57"></a><code>SM100,SM103</code> | <code>With ``backend="auto"``, SM100/SM103 devices use TRTLLM-GEN for sparse MLA → 手册、列表或目标标签</code> <br> <code>``cum_seq_lens_q`` is provided. SM100/SM103 accepts BF16 or FP8 E4M3 → 手册、列表或目标标签</code> <br> <code>assert DISABLE_SM100 and DISABLE_SM103, ( → not nvcc_supports_blackwell()；Assert @ assert_blackwell_build_env</code> <br> <code>been explicitly disabled via ``CULA_DISABLE_SM100`` / ``CULA_DISABLE_SM103``. → 手册、列表或目标标签</code> <br> <code>chooses ``"trtllm-gen"`` for SM100/SM103 sparse MLA and chooses → 手册、列表或目标标签</code> |
| <a id="decision-557fd3ae1010"></a><code>SM100,SM103</code> | <code>f"TRTLLM-gen ragged attention requires SM100 and SM103 GPUs, got sm{compute_capability&#91;0&#93;}{compute_capability&#91;1&#93;}" → compute_capability&#91;0&#93; != 10；Expr @ test_trtllm_ragged_kv_large_stride_overflow</code> <br> <code>if not DISABLE_SM100 or not DISABLE_SM103 → sm100_arch_flags = &#91;&#93;</code> <br> <code>m.doc() = "cuLA SM100/SM103 kernels" → 模板实参或程序内命名</code> <br> <code>print("ERROR: Requires SM100 family GPU (Blackwell: SM100, SM103)") → not is_sm100_family()；Expr @ main</code> |
| <a id="decision-b9a6e98526d5"></a><code>SM100,SM103</code> | <code>pytest.skip("DSv3 Router GEMM is only supported on SM100 and SM103") → compute_capability_number != 100 and compute_capability_number != 103；Expr @ 〈x〉；x 取 test_dsv3_router_gemm_op、test_dsv3_router_gemm_op_negative</code> <br> <code>pytest.skip("Only work on SM100 / SM103.") → get_compute_capability(torch.device(device='cuda'))&#91;0&#93; not in &#91;10&#93;；Expr @ 〈x〉；x 取 test_trtllm_fp4_routed_moe_all_tactics_correctness、test_trtllm_fp8_routed_moe_all_tactics_correctness</code> |
| <a id="decision-e58becb8701c"></a><code>SM100,SM103</code> | <code>pytest.skip("TGV GEMM requires SM100, SM103 architecture") → not _match_sm_version(A.device, &#91;'100', '103'&#93;)；Expr @ test_tgv_gemm_sm100</code> <br> <code>pytest.skip("TRTLLM-GEN MLA only supports SM100 and SM103 GPUs") → backend == 'trtllm-gen' ∧ compute_capability&#91;0&#93; != 10；Expr @ 〈x〉；x 取 trtllm_batch_decode_mla、trtllm_batch_decode_mla_sparse</code> |
| <a id="decision-d69b59422901"></a><code>SM100,SM103</code> | <code>pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.") → (major, minor) not in ((10, 0), (10, 3))；Expr @ _skip_if_not_sm100_or_103</code> <br> <code>pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.") → compute_capability&#91;0&#93; != 10；Expr @ 〈x〉；x 取 _test_trtllm_batch_prefill、test_blackwell_trtllm_gen_context_attention_sink、test_trtllm_gen_prefill、test_trtllm_gen_prefill_fp8、test_trtllm_gen_prefill_glm5</code> |
| <a id="decision-66b1e3f58267"></a><code>SM100,SM103</code> | <code>pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.") → compute_capability&#91;0&#93; not in &#91;10&#93;；Expr @ 〈x〉；x 取 skip_checks、test_fp8_block_scale_moe_routing_replay、test_fp8_block_scale_moe_routing_replay_custom_routing、test_fp8_block_scale_routed_activation_type_relu2_smoke、test_mxfp8_block_scale_moe_swiglu_oa_activation_params、test_routed_fused_moe、test_trtllm_gen_bf16_routed_fused_moe、test_trtllm_gen_fp8_mxfp8_routed_activation_parity、test_trtllm_gen_fp8_routed_fused_moe、test_trtllm_gen_mxint4_routed_fused_moe、test_trtllm_gen_routed_fused_moe</code> |
| <a id="decision-af79868e0026"></a><code>SM100,SM103</code> | <code>pytest.skip("This test requires an SM100/SM103 (Blackwell) GPU.") → compute_capability&#91;0&#93; not in &#91;10&#93;；Expr @ _require_sm100</code> <br> <code>pytest.skip("cute_dsl backend only supports SM100/SM103 GPUs.") → backend == 'cute-dsl' ∧ compute_capability&#91;0&#93; not in &#91;10&#93;；Expr @ _test_mm_fp4</code> <br> <code>pytest.skip("cute_dsl backend only supports SM100/SM103 GPUs.") → get_compute_capability(device)&#91;0&#93; != 10；Expr @ test_mm_fp4_cute_dsl_misaligned_n_raises</code> |
| <a id="decision-b49a5077147f"></a><code>SM100,SM103</code> | <code>pytest.skip("topk_clusters_exact requires SM100 or SM103 (Blackwell)") → cc not in &#91;100, 103&#93;；Expr @ _require_sm100_or_sm103</code> <br> <code>pytest.skip("trtllm-gen MLA requires SM100/SM103") → cc&#91;0&#93; != 10；Expr @ test_trtllm_batch_decode_mla_preallocated_out</code> <br> <code>pytest.skip("trtllm-gen backend requires SM100 and SM103 GPUs.") → backend == 'trtllm-gen' and compute_capability&#91;0&#93; != 10；Expr @ _test_trtllm_batch_decode</code> |
| <a id="decision-e43ef826ef26"></a><code>SM100,SM103</code> | <code>pytest.skip("trtllm-gen only supports SM100 and SM103 GPUs.") → compute_capability&#91;0&#93; != 10；Expr @ test_blackwell_trtllm_gen_decode_attention_sink</code> <br> <code>raise RuntimeError(f'Only Blackwell GPUs (SM100/SM103) are supported, got compute capability sm_{major}{minor}.') → not (major == 10 and minor in (0, 3))；异常退出</code> <br> <code>raise ValueError('TGV GEMM requires SM100, SM103 architecture') → not _match_sm_version(a.device, &#91;'100', '103'&#93;)；异常退出</code> |
| <a id="decision-7bcd3893d275"></a><code>SM100,SM103</code> | <code>raise ValueError(f'Blockscaled contiguous gather grouped GEMM with SwiGLU requires SM100 family (Blackwell: SM100, SM103). Got SM{major}{minor}.') → major != 10；异常退出</code> <br> <code>raise ValueError(f'Blockscaled contiguous grouped GEMM with finalize fusion requires SM100 family (Blackwell: SM100, SM103). Got SM{major}{minor}.') → major != 10；异常退出</code> |
| <a id="decision-90470972d2df"></a><code>SM100,SM103</code> | <code>raise ValueError(f'trtllm_batch_decode_sparse_mla_dsv4 supports SM100/SM103 via TRTLLM-GEN or SM120/SM121 via sparse backend, got SM{cc&#91;0&#93;}{cc&#91;1&#93;}') → 异常退出</code> <br> <code>reason="Unified NVFP4 MoE requires SM100 family (Blackwell SM100/SM103)", → 赋给 sm100_required</code> <br> <code>required for compiling SM100/SM103 (Blackwell) kernels. → 手册、列表或目标标签</code> |
| <a id="decision-833a26746e43"></a><code>SM100,sm_103a</code> | <code>an architecture-specific/family-specific SM100+ target such as ``sm_103a``. → 手册、列表或目标标签</code> |
| <a id="decision-9bfa737686ff"></a><code>SM103</code> | <code>"-DCOMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS", → 赋给 nvcc_flags</code> <br> <code>"CuteDSL NVFP4 fused MoE (SM100/SM103). Accepts NvFP4-packed input + " → 赋给 cute_dsl_fused_moe_nvfp4_trace</code> <br> <code>"Dynamic tokensPerPage tests require SM100 or SM103 Blackwell GPUs." → compute_capability&#91;0&#93; != 10；Expr @ _skip_if_not_blackwell</code> |
| <a id="decision-72ba8e02180a"></a><code>SM103</code> | <code>"Note(jimmzhou): Make MxFP4xBf16 nonfunctional on SM103 to avoid B200 regression" → is_fp4_moe and moe_impl.quant_mode == QuantMode.FP4_MXFP4_Bf16 and (compute_capability&#91;0&#93; == 10) and (compute_capability&#91;1&#93; == 3)；Expr @ skip_checks</code> <br> <code>"Please set CULA_DISABLE_SM100=1 and CULA_DISABLE_SM103=1 to disable them, " → 手册、列表或目标标签</code> <br> <code>"SM103 should support both epilogue schedules") → 模板实参或程序内命名</code> |
| <a id="decision-95b3de789738"></a><code>SM103</code> | <code>"batch_deepgemm_fp8_nt_groupwise is only supported on SM100, SM103." → compute_capability&#91;0&#93; != 10；Expr @ test_fp8_groupwise_batch_deepgemm_masked</code> <br> <code>"gemm_fp8_nt_groupwise is only supported on SM100, SM103 in trtllm backend." → backend == 'trtllm' ∧ compute_capability&#91;0&#93; != 10；Expr @ test_fp8_groupwise_gemm</code> <br> <code>"group_deepgemm_fp8_nt_groupwise is only supported on SM100, SM103 in trtllm backend." → compute_capability&#91;0&#93; != 10；Expr @ test_fp8_groupwise_group_deepgemm</code> |
| <a id="decision-805b07d224d5"></a><code>SM103</code> | <code># → 编译分支/入口</code> <br> <code>#if defined(ENABLE_FP4) &amp;&amp; defined(COMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS) → 编译分支/入口</code> <br> <code>#ifndef COMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS → 编译分支/入口</code> <br> <code>(defined(__CUDA_ARCH_FEAT_SM103_ALL) &#124;&#124; CUDA_ARCH_FAMILY(1030))) &#124;&#124; \ → !defined(CUTLASS_GDC_ENABLED)；模板实参或程序内命名</code> <br> <code>- SM100 vs SM103 architecture dispatch for TMEM load (plain vs fused-reduce) → 手册、列表或目标标签</code> <br> <code>- ``backend="cute-dsl"`` (SM100/SM103 ``CuteDslMoEWrapper``): gated SwiGLU only, → 手册、列表或目标标签</code> |
| <a id="decision-67db0ac80f8d"></a><code>SM103</code> | <code>:return: A tiled MMA atom configured for SM103 blockscaled operations → 手册、列表或目标标签</code> <br> <code>All tests run on SM100/SM103 only (Blackwell). → 手册、列表或目标标签</code> <br> <code>Basic scale-factor atom layout decided by tcgen05 BlockScaled MMA Ops on SM103. → 手册、列表或目标标签</code> <br> <code>BlockScaled MMA Ops on SM103. The layout is determined by the instruction → 手册、列表或目标标签</code> |
| <a id="decision-f2b8aa3ed7e6"></a><code>SM103</code> | <code>CC_MAJOR != 10, reason="DiT attention tests require SM100/SM103 (Blackwell)." → FunctionDef @ 〈x〉；x 取 test_trtllm_ragged_dit_qk_bf16_v_fp8、test_trtllm_ragged_dit_qkv_fp8</code> <br> <code>Contains the SM100 vs SM103 architecture dispatch for TMEM load, → 手册、列表或目标标签</code> <br> <code>DEFAULT_CASE(100) // 100 because we use the same member variable for SM100 and SM103 → defined(ENABLE_FP4) &amp;&amp; defined(COMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS)；模板实参或程序内命名</code> |
| <a id="decision-6ad513ac85c1"></a><code>SM103</code> | <code>Enables sparse MLA when greater than zero. On SM100/SM103 this selects → 手册、列表或目标标签</code> <br> <code>On SM100/SM103 dense MLA, calling under ``flashinfer.autotune(True)`` with → 手册、列表或目标标签</code> <br> <code>On SM103: uses both SM100 kernel and the SM103-specific 3xFP4 kernel. → 手册、列表或目标标签</code> <br> <code>Primary targets: SM90 (Hopper), SM100/SM103 (Blackwell). → 手册、列表或目标标签</code> <br> <code>Requires Blackwell SM100/SM103 architecture. The specialized problem-size → 手册、列表或目标标签</code> |
| <a id="decision-6652cffa5dcd"></a><code>SM103</code> | <code>Requires Blackwell SM100/SM103 architecture. The specialized → 手册、列表或目标标签</code> <br> <code>Requires SM100 or SM103 architecture. Supported dtypes are → 手册、列表或目标标签</code> <br> <code>SM100/SM103 TRTLLM-GEN sparse MLA it is the usual paged block table. → 手册、列表或目标标签</code> <br> <code>SM103 requires separate stage counts for AB and SF pipelines. → 手册、列表或目标标签</code> <br> <code>SM103_TMEM_CAPACITY_COLUMNS = 512 → 赋给 SM103_TMEM_CAPACITY_COLUMNS</code> <br> <code>Supported architectures: SM100, SM103. This is the simple functional → 手册、列表或目标标签</code> |
| <a id="decision-8e53f88a29f6"></a><code>SM103</code> | <code>Supported architectures: SM100, SM103. → 手册、列表或目标标签</code> <br> <code>TLLM_THROW("Unsupported SM103 configuration requested") → defined(ENABLE_FP4) &amp;&amp; defined(COMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS)；模板实参或程序内命名</code> <br> <code>Test cute_dsl_fp4_block_scale_moe (CuTe DSL NVFP4 MoE on SM100/SM103). → 手册、列表或目标标签</code> <br> <code>With ``backend="auto"``, SM100/SM103 devices use TRTLLM-GEN for sparse MLA → 手册、列表或目标标签</code> <br> <code>``cum_seq_lens_q`` is provided. SM100/SM103 accepts BF16 or FP8 E4M3 → 手册、列表或目标标签</code> |
| <a id="decision-a8bbb83764d8"></a><code>SM103</code> | <code>and architectural features specific to Blackwell SM103 GPUs with persistent tile scheduling and warp specialization. → 手册、列表或目标标签</code> <br> <code>assert DISABLE_SM100 and DISABLE_SM103, ( → not nvcc_supports_blackwell()；Assert @ assert_blackwell_build_env</code> <br> <code>been explicitly disabled via ``CULA_DISABLE_SM100`` / ``CULA_DISABLE_SM103``. → 手册、列表或目标标签</code> <br> <code>chooses ``"trtllm-gen"`` for SM100/SM103 sparse MLA and chooses → 手册、列表或目标标签</code> |
| <a id="decision-1c45a3117378"></a><code>SM103</code> | <code>constexpr static bool IsSM103 = ArchTag::kMinComputeCapability == 103; \ → 模板实参或程序内命名</code> <br> <code>f"Only sm90a (Hopper) and Blackwell (SM100/SM103) are supported." → 手册、列表或目标标签</code> <br> <code>f"TRTLLM-gen ragged attention requires SM100 and SM103 GPUs, got sm{compute_capability&#91;0&#93;}{compute_capability&#91;1&#93;}" → compute_capability&#91;0&#93; != 10；Expr @ test_trtllm_ragged_kv_large_stride_overflow</code> <br> <code>if not DISABLE_SM100 or not DISABLE_SM103 → sm100_arch_flags = &#91;&#93;</code> |
| <a id="decision-1a90c61e7833"></a><code>SM103</code> | <code>if not DISABLE_SM103 → not DISABLE_SM100 or not DISABLE_SM103；sm100_arch_flags.extend(&#91;'-gencode', 'arch=compute_103a,code=sm_103a'&#93;)</code> <br> <code>m.doc() = "cuLA SM100/SM103 kernels" → 模板实参或程序内命名</code> <br> <code>mma_op = tcgen05.SM103MmaMXF4NVF4Op( → ¬(sf_vec_size == 32) ∧ sf_vec_size == 16；赋给 mma_op</code> <br> <code>mma_op = tcgen05.SM103MmaMXF4Op( → sf_vec_size == 32；赋给 mma_op</code> <br> <code>print("ERROR: Requires SM100 family GPU (Blackwell: SM100, SM103)") → not is_sm100_family()；Expr @ main</code> |
| <a id="decision-3cf931fa07ce"></a><code>SM103</code> | <code>printf("%s : This kernel shall only run on SM103 devices.\n", __PRETTY_FUNCTION__); \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名</code> <br> <code>pytest.skip("DSv3 Router GEMM is only supported on SM100 and SM103") → compute_capability_number != 100 and compute_capability_number != 103；Expr @ 〈x〉；x 取 test_dsv3_router_gemm_op、test_dsv3_router_gemm_op_negative</code> |
| <a id="decision-ea11133497ff"></a><code>SM103</code> | <code>pytest.skip("Only work on SM100 / SM103.") → get_compute_capability(torch.device(device='cuda'))&#91;0&#93; not in &#91;10&#93;；Expr @ 〈x〉；x 取 test_trtllm_fp4_routed_moe_all_tactics_correctness、test_trtllm_fp8_routed_moe_all_tactics_correctness</code> <br> <code>pytest.skip("TGV GEMM requires SM100, SM103 architecture") → not _match_sm_version(A.device, &#91;'100', '103'&#93;)；Expr @ test_tgv_gemm_sm100</code> |
| <a id="decision-1cde1e8a5d2e"></a><code>SM103</code> | <code>pytest.skip("TRTLLM-GEN MLA only supports SM100 and SM103 GPUs") → backend == 'trtllm-gen' ∧ compute_capability&#91;0&#93; != 10；Expr @ 〈x〉；x 取 trtllm_batch_decode_mla、trtllm_batch_decode_mla_sparse</code> <br> <code>pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.") → (major, minor) not in ((10, 0), (10, 3))；Expr @ _skip_if_not_sm100_or_103</code> |
| <a id="decision-3167e63bd85a"></a><code>SM103</code> | <code>pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.") → compute_capability&#91;0&#93; != 10；Expr @ 〈x〉；x 取 _test_trtllm_batch_prefill、test_blackwell_trtllm_gen_context_attention_sink、test_trtllm_gen_prefill、test_trtllm_gen_prefill_fp8、test_trtllm_gen_prefill_glm5</code> |
| <a id="decision-2b779a73cdd2"></a><code>SM103</code> | <code>pytest.skip("These tests are only guaranteed to work on SM100 and SM103 GPUs.") → compute_capability&#91;0&#93; not in &#91;10&#93;；Expr @ 〈x〉；x 取 skip_checks、test_fp8_block_scale_moe_routing_replay、test_fp8_block_scale_moe_routing_replay_custom_routing、test_fp8_block_scale_routed_activation_type_relu2_smoke、test_mxfp8_block_scale_moe_swiglu_oa_activation_params、test_routed_fused_moe、test_trtllm_gen_bf16_routed_fused_moe、test_trtllm_gen_fp8_mxfp8_routed_activation_parity、test_trtllm_gen_fp8_routed_fused_moe、test_trtllm_gen_mxint4_routed_fused_moe、test_trtllm_gen_routed_fused_moe</code> |
| <a id="decision-e59ca8d62d4c"></a><code>SM103</code> | <code>pytest.skip("This test requires an SM100/SM103 (Blackwell) GPU.") → compute_capability&#91;0&#93; not in &#91;10&#93;；Expr @ _require_sm100</code> <br> <code>pytest.skip("cuDNN bf16 GEMM with fp16 output not supported on SM103.") → backend == 'cudnn' and compute_capability_number == 103 and (res_dtype == torch.float16)；Expr @ 〈x〉；x 取 test_bmm_bf16、test_mm_bf16</code> <br> <code>pytest.skip("cute_dsl backend only supports SM100/SM103 GPUs.") → backend == 'cute-dsl' ∧ compute_capability&#91;0&#93; not in &#91;10&#93;；Expr @ _test_mm_fp4</code> |
| <a id="decision-257788fbeb86"></a><code>SM103</code> | <code>pytest.skip("cute_dsl backend only supports SM100/SM103 GPUs.") → get_compute_capability(device)&#91;0&#93; != 10；Expr @ test_mm_fp4_cute_dsl_misaligned_n_raises</code> <br> <code>pytest.skip("topk_clusters_exact requires SM100 or SM103 (Blackwell)") → cc not in &#91;100, 103&#93;；Expr @ _require_sm100_or_sm103</code> <br> <code>pytest.skip("trtllm-gen MLA requires SM100/SM103") → cc&#91;0&#93; != 10；Expr @ test_trtllm_batch_decode_mla_preallocated_out</code> |
| <a id="decision-09452baab55b"></a><code>SM103</code> | <code>pytest.skip("trtllm-gen backend requires SM100 and SM103 GPUs.") → backend == 'trtllm-gen' and compute_capability&#91;0&#93; != 10；Expr @ _test_trtllm_batch_decode</code> <br> <code>pytest.skip("trtllm-gen only supports SM100 and SM103 GPUs.") → compute_capability&#91;0&#93; != 10；Expr @ test_blackwell_trtllm_gen_decode_attention_sink</code> <br> <code>raise RuntimeError(f'Only Blackwell GPUs (SM100/SM103) are supported, got compute capability sm_{major}{minor}.') → not (major == 10 and minor in (0, 3))；异常退出</code> |
| <a id="decision-3cac0530b992"></a><code>SM103</code> | <code>raise ValueError('TGV GEMM requires SM100, SM103 architecture') → not _match_sm_version(a.device, &#91;'100', '103'&#93;)；异常退出</code> <br> <code>raise ValueError(f'Blockscaled contiguous gather grouped GEMM with SwiGLU requires SM100 family (Blackwell: SM100, SM103). Got SM{major}{minor}.') → major != 10；异常退出</code> <br> <code>raise ValueError(f'Blockscaled contiguous grouped GEMM with finalize fusion requires SM100 family (Blackwell: SM100, SM103). Got SM{major}{minor}.') → major != 10；异常退出</code> |
| <a id="decision-a378fef90c21"></a><code>SM103</code> | <code>raise ValueError(f'trtllm_batch_decode_sparse_mla_dsv4 supports SM100/SM103 via TRTLLM-GEN or SM120/SM121 via sparse backend, got SM{cc&#91;0&#93;}{cc&#91;1&#93;}') → 异常退出</code> <br> <code>reason="Unified NVFP4 MoE requires SM100 family (Blackwell SM100/SM103)", → 赋给 sm100_required</code> <br> <code>required for compiling SM100/SM103 (Blackwell) kernels. → 手册、列表或目标标签</code> <br> <code>self.num_tmem_alloc_cols = SM103_TMEM_CAPACITY_COLUMNS → 赋给 self.num_tmem_alloc_cols</code> |
| <a id="decision-30186f9b5d73"></a><code>SM103,B200</code> | <code>"Note(jimmzhou): Make MxFP4xBf16 nonfunctional on SM103 to avoid B200 regression" → is_fp4_moe and moe_impl.quant_mode == QuantMode.FP4_MXFP4_Bf16 and (compute_capability&#91;0&#93; == 10) and (compute_capability&#91;1&#93; == 3)；Expr @ skip_checks</code> |
| <a id="decision-7996bf9bc2d8"></a><code>SM103,B300</code> | <code>- On SM103 (B300) - use cutlass (faster based on benchmarks). → 手册、列表或目标标签</code> <br> <code>Returns ``True`` for SM100 (e.g. B200) and SM103 (e.g. B300). → 手册、列表或目标标签</code> |
| <a id="decision-3e96d78e972b"></a><code>SM103,SM100</code> | <code>On SM103: uses both SM100 kernel and the SM103-specific 3xFP4 kernel. → 手册、列表或目标标签</code> |
| <a id="decision-4d6b17af3922"></a><code>SM103,sm103</code> | <code>DISABLE_SM103 = resolve_disable_flag("CULA_DISABLE_SM103", _has_sm103) → 赋给 DISABLE_SM103</code> |
| <a id="decision-19c5711b15d6"></a><code>SM90,SM100,SM103</code> | <code>Primary targets: SM90 (Hopper), SM100/SM103 (Blackwell). → 手册、列表或目标标签</code> |
| <a id="decision-3745c77f4f25"></a><code>SM_103</code> | <code>FLASHINFER_CHECK(mSM == kSM_100 &#124;&#124; mSM == kSM_103, "Unsupported architecture") → 模板实参或程序内命名</code> <br> <code>constexpr int32_t kSM_103 = 103 → 模板实参或程序内命名</code> <br> <code>if ((sm1 == kSM_100f &amp;&amp; (sm2 == kSM_100 &#124;&#124; sm2 == kSM_103)) &#124;&#124; → 模板实参或程序内命名</code> <br> <code>if (gpuSM == kSM_103) { → 模板实参或程序内命名</code> <br> <code>return kernelSM == kSM_100f &#124;&#124; kernelSM == kSM_103 → 模板实参或程序内命名</code> <br> <code>them to -0.0 on SM_103+ and falsely match the sentinel 0x80000000, → 手册、列表或目标标签</code> |
| <a id="decision-6a4697aec464"></a><code>Schedule = cutlass::gemm::KernelTmaWarpSpecialized1SmSm100</code> | <code>using Schedule = cutlass::gemm::KernelTmaWarpSpecialized1SmSm100 → 显式类型/枚举或初值</code> |
| <a id="decision-5bb14268174b"></a><code>Scheduler = cutlass::gemm::KernelTmaWarpSpecializedCooperative</code> | <code>using Scheduler = cutlass::gemm::KernelTmaWarpSpecializedCooperative → 显式类型/枚举或初值</code> |
| <a id="decision-dd9a00aa003b"></a><code>Sm100,Sm103</code> | <code>(Sm100 or Sm103). It is only invoked on a cache miss. → 手册、列表或目标标签</code> |
| <a id="decision-c115bf7d1b2e"></a><code>Sm103</code> | <code>(Sm100 or Sm103). It is only invoked on a cache miss. → 手册、列表或目标标签</code> <br> <code>1) Sm103BlockScaledBasicChunk, 2) MMA tiler, 3) sf_vec_size, 4) stages. → 手册、列表或目标标签</code> <br> <code>&gt;&gt;&gt; gemm = Sm103BlockScaledPersistentDenseGemmKernel( → 手册、列表或目标标签</code> <br> <code>DeviceGemmFp4GemmSm103_##T##_##CTA_M_##_##CTA_N_##_##CTA_K_##_##CGA_M_##_##CGA_N_##_##CGA_K_##XSM_:: \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名</code> <br> <code>Sm103Kernel = None → 赋给 Sm103Kernel</code> |
| <a id="decision-5dd6c0fccef5"></a><code>Sm103</code> | <code>Sm103Only&lt;cutlass::gemm::kernel::GemmUniversal&lt;cute::Shape&lt;int, int, int, int&gt;, \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名</code> <br> <code>cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103&gt;; \ → 模板实参或程序内命名</code> <br> <code>cutlass::gemm::KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103, \ → 模板实参或程序内命名</code> <br> <code>cutlass::gemm::KernelTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103 → 模板实参或程序内命名</code> |
| <a id="decision-b51989ed4d6b"></a><code>Sm103</code> | <code>cutlass::gemm::KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103 → 模板实参或程序内命名</code> <br> <code>if not Sm103BlockScaledPersistentDenseGemmKernel.is_valid_dtypes_and_scale_factor_vec_size(ab_dtype, sf_dtype, sf_vec_size, c_dtype) → can_implement = False</code> <br> <code>if not Sm103BlockScaledPersistentDenseGemmKernel.is_valid_layouts(ab_dtype, c_dtype, a_major, b_major, c_major) → can_implement = False</code> |
| <a id="decision-a83bd1da6959"></a><code>Sm103</code> | <code>if not Sm103BlockScaledPersistentDenseGemmKernel.is_valid_mma_tiler_and_cluster_shape(mma_tiler_mn, cluster_shape_mn) → can_implement = False</code> <br> <code>if not Sm103BlockScaledPersistentDenseGemmKernel.is_valid_tensor_alignment(m, n, k, l, ab_dtype, c_dtype, a_major, b_major, c_major) → can_implement = False</code> |
| <a id="decision-547d350c6244"></a><code>Sm103</code> | <code>if not Sm103Kernel.can_implement(ab_dtype, sf_dtype, sf_vec_size, c_cutlass_dtype, mma_tiler_mn, cluster_shape_mn, kernel_m, kernel_n, real_k, batch_size, 'k', 'k', c_major, use_tma_store) → sm_version == 103 and Sm103Kernel is not None ∧ mma_tiler_mn ∈ sm103_mma_tiler_candidates ∧ cluster_shape_mn ∈ _SM100_CLUSTER_SHAPE_MN_CANDIDATES ∧ swap_ab ∈ (False, True) ∧ use_tma_store ∈ (True, False)；continue</code> |
| <a id="decision-7d30714a2282"></a><code>Sm103</code> | <code>make_kernel = lambda: Sm103Kernel( → kernel_type == 'sm103' and Sm103Kernel is not None；赋给 make_kernel</code> <br> <code>prepareGemmArgsSm103_##T##_##CTA_M_##_##CTA_N_##_##CTA_K_##_##CGA_M_##_##CGA_N_##_##CGA_K_##XSM_( \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名</code> <br> <code>prepareGemmArgsSm103_##T##_##CTA_M_##_##CTA_N_##_##CTA_K_##_##CGA_M_##_##CGA_N_##_##CGA_K_##XSM_&lt; \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名</code> |
| <a id="decision-8d5b3bf6181c"></a><code>Sm103</code> | <code>return dispatchNVFP4xNVFP4GemmClusterShapeSm103&lt;T, cute::Int&lt;128&gt;, cute::Int&lt;128&gt;, → 模板实参或程序内命名</code> <br> <code>return dispatchNVFP4xNVFP4GemmClusterShapeSm103&lt;T, cute::Int&lt;128&gt;, cute::Int&lt;〈x〉&gt;, → 模板实参或程序内命名；x 取 192、256</code> <br> <code>self.sf_atom = self.Sm103BlockScaledBasicChunk( → 赋给 self.sf_atom</code> <br> <code>sf_atom = Sm103BlockScaledPersistentDenseGemmKernel.Sm103BlockScaledBasicChunk( → 赋给 sf_atom</code> <br> <code>size_t dispatchNVFP4xNVFP4GemmClusterShapeSm103(T* D, void const* A, void const* B, → 模板实参或程序内命名</code> |
| <a id="decision-9553d1a846bd"></a><code>Sm103,sm103</code> | <code>Sm103BlockScaledPersistentDenseGemmKernel.sm103_make_smem_layout_a( → 手册、列表或目标标签</code> <br> <code>Sm103BlockScaledPersistentDenseGemmKernel.sm103_make_smem_layout_b( → 手册、列表或目标标签</code> <br> <code>Sm103BlockScaledPersistentDenseGemmKernel.sm103_make_smem_layout_sfa( → 手册、列表或目标标签</code> <br> <code>Sm103BlockScaledPersistentDenseGemmKernel.sm103_make_smem_layout_sfb( → 手册、列表或目标标签</code> |
| <a id="decision-e0983cc96b39"></a><code>Sm103a</code> | <code>if (config.mSm != tg::CudaArch::Sm103a) continue → 模板实参或程序内命名</code> |
| <a id="decision-4bd2660466b8"></a><code>USE_SM90_MHA</code> | <code>#if USE_SM90_MHA → else of (MLA_WRAPPER)；if (run_sm90_fp8_mha) {</code> |
| <a id="decision-1b9346cf5984"></a><code>__CUDA_ARCH_FEAT_SM90_ALL</code> | <code>#ifndef __CUDA_ARCH_FEAT_SM90_ALL → IS_IN_IDE_PARSER ∧ __CUDA_ARCH__ == 900；#define __CUDA_ARCH_FEAT_SM90_ALL</code> |
| <a id="decision-e983ca76f3b3"></a><code>__CUDA_ARCH__ == 900</code> | <code>#if __CUDA_ARCH__ == 900 → IS_IN_IDE_PARSER；#ifndef __CUDA_ARCH_FEAT_SM90_ALL</code> |
| <a id="decision-cfa4b259f569"></a><code>compute_103,sm_103</code> | <code>"-gencode=arch=compute_103,code=sm_103", → 赋给 nccl_ep_gencode</code> |
| <a id="decision-16574beb82f3"></a><code>compute_103a,sm_103a</code> | <code>"target, e.g. -gencode arch=compute_103a,code=sm_103a.\n") → else of (GPU_PIPE_ENABLE_REDUX_F32)；模板实参或程序内命名</code> <br> <code>-gencode arch=compute_103a,code=sm_103a \ → 构建编译参数</code> <br> <code>// nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a \ → 模板实参或程序内命名</code> <br> <code>sm100_arch_flags.extend(&#91;"-gencode", "arch=compute_103a,code=sm_103a"&#93;) → not DISABLE_SM100 or not DISABLE_SM103 ∧ not DISABLE_SM103；Expr @ 模块</code> |
| <a id="decision-cd27c23c4607"></a><code>gemm0CtaTileNbTokens == gemm1CtaTileNbTokens</code> | <code>gemm0CtaTileNbTokens == gemm1CtaTileNbTokens / gemm0CtaTileNbTokens == gemm1CtaTileNbTokens → !(IS_MLA) ∧ defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；编译断言须为真 / !(IS_MLA) ∧ defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；编译断言须为真</code> |
| <a id="decision-92a875fc29e0"></a><code>sm100,compute_103a,sm_103a</code> | <code>sm100_arch_flags.extend(&#91;"-gencode", "arch=compute_103a,code=sm_103a"&#93;) → not DISABLE_SM100 or not DISABLE_SM103 ∧ not DISABLE_SM103；Expr @ 模块</code> |
| <a id="decision-daaca2307abb"></a><code>sm100,sm103</code> | <code>"sm100/sm103 compilation requires NVCC 12.9 or higher. " → not nvcc_supports_blackwell()；Assert @ assert_blackwell_build_env</code> <br> <code>- kernel_type: "sm100" or "sm103" → 手册、列表或目标标签</code> <br> <code>- sm100/sm103 (Blackwell) → cula.kda.blackwell_fused_fwd.flash_kda_prefill → 手册、列表或目标标签</code> <br> <code>- use_tma_store: None for sm100, True/False for sm103 → 手册、列表或目标标签</code> |
| <a id="decision-f01829b0756a"></a><code>sm100,sm103</code> | <code>_require_sm100_or_sm103() → Expr @ 〈x〉；x 取 test_topk_clusters_exact_correctness、test_topk_clusters_exact_variable_seq_lens、test_topk_clusters_page_table_transform、test_topk_clusters_ragged_transform</code> <br> <code>_skip_unless_sm100_or_sm103() → Expr @ test_trtllm_gen_sparse_mla_dsv4</code> <br> <code>if has_sm100 or has_sm103 → add_moe；jit_specs.append(gen_mm_bf16_cublaslt_module())</code> |
| <a id="decision-8fc196d0af35"></a><code>sm100,sm103,SM100</code> | <code>- sm100/sm103 (Blackwell) → cula.ops.cp.pre_scan (CuTeDSL SM100 kernel) → 手册、列表或目标标签</code> |
| <a id="decision-e44fcd1b0618"></a><code>sm100,sm103,sm110,sm120,sm121</code> | <code>if has_sm100 or has_sm103 or has_sm110 or has_sm120 or has_sm121 → add_misc；jit_specs.append(gen_fp4_kv_quantization_module())</code> |
| <a id="decision-fbb2eda079ba"></a><code>sm100,sm103,sm90</code> | <code>return (has_sm100, has_sm103, has_sm90) → 返回给 detect_gpu_archs</code> |
| <a id="decision-7bd9bcbf7526"></a><code>sm103</code> | <code>"103": gen_fp4_quantization_sm103_module, → 赋给 backend_modules</code> <br> <code>"gen_cutlass_fused_moe_sm103_module", → 赋给 __all__</code> <br> <code>"gen_fp4_quantization_sm103_module", → 赋给 __all__</code> <br> <code>"gen_gemm_sm103_module_cutlass_fp4", → 赋给 __all__</code> <br> <code>"sm100/sm103 compilation requires NVCC 12.9 or higher. " → not nvcc_supports_blackwell()；Assert @ assert_blackwell_build_env</code> |
| <a id="decision-787c80b2f22a"></a><code>sm103</code> | <code>"sm103", → sm_version == 103 and Sm103Kernel is not None ∧ mma_tiler_mn ∈ sm103_mma_tiler_candidates ∧ cluster_shape_mn ∈ _SM100_CLUSTER_SHAPE_MN_CANDIDATES ∧ swap_ab ∈ (False, True) ∧ use_tma_store ∈ (True, False)；Expr @ _cute_dsl_gemm_fp4_runner.CuteDSLFp4GemmRunner.get_valid_tactics</code> <br> <code>) and not is_sm103 → 手册、列表或目标标签</code> <br> <code>- has_sm103: major version numbers == 10 with minor == 3 (sm103) → 手册、列表或目标标签</code> <br> <code>- kernel_type: "sm100" or "sm103" → 手册、列表或目标标签</code> |
| <a id="decision-6c571818dd1c"></a><code>sm103</code> | <code>- sm100/sm103 (Blackwell) → cula.kda.blackwell_fused_fwd.flash_kda_prefill → 手册、列表或目标标签</code> <br> <code>- sm100/sm103 (Blackwell) → cula.ops.cp.pre_scan (CuTeDSL SM100 kernel) → 手册、列表或目标标签</code> <br> <code>- use_tma_store: None for sm100, True/False for sm103 → 手册、列表或目标标签</code> <br> <code>Sm103BlockScaledPersistentDenseGemmKernel.sm103_make_smem_layout_a( → 手册、列表或目标标签</code> <br> <code>Sm103BlockScaledPersistentDenseGemmKernel.sm103_make_smem_layout_b( → 手册、列表或目标标签</code> |
| <a id="decision-1a8a093348ce"></a><code>sm103</code> | <code>Sm103BlockScaledPersistentDenseGemmKernel.sm103_make_smem_layout_sfa( → 手册、列表或目标标签</code> <br> <code>Sm103BlockScaledPersistentDenseGemmKernel.sm103_make_smem_layout_sfb( → 手册、列表或目标标签</code> <br> <code>_default_enable_ex2_emu = (self.head_dim_padded &lt;= 128 or (self.head_dim_padded == 192 and self.use_2cta_instrs and not self.is_causal and not self.is_local)) and not is_sm103 → 赋给 _default_enable_ex2_emu</code> |
| <a id="decision-40f7f07e8166"></a><code>sm103</code> | <code>_require_sm100_or_sm103() → Expr @ 〈x〉；x 取 test_topk_clusters_exact_correctness、test_topk_clusters_exact_variable_seq_lens、test_topk_clusters_page_table_transform、test_topk_clusters_ragged_transform</code> <br> <code>_skip_unless_sm100_or_sm103() → Expr @ test_trtllm_gen_sparse_mla_dsv4</code> <br> <code>_tune_key = (True, is_causal, 256, False) # hd256: always 2cta, no sm103 variant → 赋给 _tune_key</code> <br> <code>_tune_key = (self.use_2cta_instrs, self.is_causal, self.head_dim_padded, self.is_sm103) → 赋给 _tune_key</code> |
| <a id="decision-0b360eccf211"></a><code>sm103</code> | <code>a_op = sm103_utils.cluster_shape_to_tma_atom_A( → 赋给 a_op</code> <br> <code>b_op = sm103_utils.cluster_shape_to_tma_atom_B( → 赋给 b_op</code> <br> <code>c_smem_layout_staged_one = sm103_utils.make_smem_layout_epi( → 赋给 c_smem_layout_staged_one</code> <br> <code>constexpr auto always_false_sm103 = false → 模板实参或程序内命名</code> <br> <code>cute::Int&lt;1&gt;, cute::Int&lt;1&gt;, _1SM_sm103&gt;( → 模板实参或程序内命名</code> <br> <code>cute::Int&lt;1&gt;, cute::Int&lt;1&gt;, _2SM_sm103&gt;( → 模板实参或程序内命名</code> <br> <code>cute::Int&lt;2&gt;, cute::Int&lt;1&gt;, _1SM_sm103&gt;( → 模板实参或程序内命名</code> |
| <a id="decision-67cdafcc1444"></a><code>sm103</code> | <code>cute::Int&lt;2&gt;, cute::Int&lt;1&gt;, _2SM_sm103&gt;( → 模板实参或程序内命名</code> <br> <code>cute::Int&lt;4&gt;, cute::Int&lt;1&gt;, _1SM_sm103&gt;( → 模板实参或程序内命名</code> <br> <code>cute::Int&lt;4&gt;, cute::Int&lt;1&gt;, _2SM_sm103&gt;( → 模板实参或程序内命名</code> <br> <code>dummy_tiled_mma_sfb = self.sm103_make_blockscaled_trivial_tiled_mma( → 赋给 dummy_tiled_mma_sfb</code> <br> <code>for mma_tiler_mn in sm103_mma_tiler_candidates: → sm_version == 103 and Sm103Kernel is not None；For @ _cute_dsl_gemm_fp4_runner.CuteDSLFp4GemmRunner.get_valid_tactics</code> <br> <code>gen_cutlass_fused_moe_sm103_module, → 手册、列表或目标标签</code> |
| <a id="decision-e3808ae02f7d"></a><code>sm103</code> | <code>gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / "gen_gemm_sm103_cutlass_fp4" → 赋给 gen_directory</code> <br> <code>gen_fp4_quantization_sm103_module, → 手册、列表或目标标签</code> <br> <code>gen_gemm_sm103_module_cutlass_fp4, → 手册、列表或目标标签</code> <br> <code>has_sm103 = False → 赋给 has_sm103</code> <br> <code>has_sm103 = True → i ∈ range(torch.cuda.device_count()) ∧ major == 10 and minor == 3；赋给 has_sm103</code> <br> <code>has_sm103 = sm_capabilities.get("sm103", False) → 赋给 has_sm103</code> |
| <a id="decision-a503b05f53ce"></a><code>sm103</code> | <code>if has_sm100 or has_sm103 or has_sm110 or has_sm120 or has_sm121 → add_misc；jit_specs.append(gen_fp4_kv_quantization_module())</code> <br> <code>if has_sm100 or has_sm103 → add_moe；jit_specs.append(gen_mm_bf16_cublaslt_module())</code> <br> <code>if has_sm103 → add_moe；jit_specs.append(gen_fp4_quantization_sm103_module())</code> <br> <code>if is_sm103 → (key, val) ∈ config.items()；label_parts.append('sm103')</code> |
| <a id="decision-a6ebae659889"></a><code>sm103</code> | <code>if is_sm103 → CUDNN_AVAILABLE and cuda_major &gt;= 13 and (cudnn.backend_version() &gt;= 91500)；candidate_backends = ('cutlass', 'cudnn')</code> <br> <code>if kernel_type == 'sm103' and Sm103Kernel is not None → make_kernel = lambda: Sm103Kernel(sf_vec_size, mma_tiler_mn, cluster_shape_mn, use_tma_store, enable_pdl)</code> <br> <code>is_sm103 = detect_sm103() → 赋给 is_sm103</code> <br> <code>is_sm103 = major == 10 and minor == 3 → 赋给 is_sm103</code> <br> <code>jit_env.FLASHINFER_CSRC_DIR / "fp4_gemm_cutlass_sm103.cu", → 赋给 source_paths</code> |
| <a id="decision-fd9a1bf5ee6b"></a><code>sm103</code> | <code>jit_specs.append(〈x〉()) → add_moe ∧ has_sm103；Expr @ gen_all_modules；x 取 gen_cutlass_fused_moe_sm103_module、gen_fp4_quantization_sm103_module</code> <br> <code>keys_to_tune = &#91;k for k in config if k&#91;2&#93; == hdim_padded and k&#91;3&#93; == is_sm103&#93; → 赋给 keys_to_tune</code> <br> <code>label_parts.append("sm103") → (key, val) ∈ config.items() ∧ is_sm103；Expr @ serialize_tuning_config</code> |
| <a id="decision-51b5868e4cee"></a><code>sm103</code> | <code>module = gen_cutlass_fused_moe_sm103_module(use_fast_build).build_and_load() → ¬(backend in ('120', '121')) ∧ backend == '103'；赋给 module</code> <br> <code>module = gen_gemm_sm103_module_cutlass_fp4().build_and_load() → 赋给 module</code> <br> <code>operations += generate_sm103_operations(has_arch(103)) → AugAssign @ generate_gemm_operations</code> <br> <code>operator_args.hw_info.cluster_shape_fallback = dim3(SMTypeAdapter_sm103&lt;XSM_&gt;::Scale, 1, 1); \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名</code> |
| <a id="decision-74dd986f6e96"></a><code>sm103</code> | <code>return (has_sm100, has_sm103, has_sm90) → 返回给 detect_gpu_archs</code> <br> <code>return gen_jit_spec('fp4_gemm_cutlass_sm103', source_paths, extra_cuda_cflags=nvcc_flags + &#91;'-DENABLE_BF16', '-DENABLE_FP4', '-DCUTLASS_ENABLE_GDC_FOR_SM100=1'&#93;, extra_cflags=&#91;'-DFAST_BUILD'&#93;) → 返回给 gen_gemm_sm103_module_cutlass_fp4</code> <br> <code>return get_gemm_sm103_module_cutlass_fp4() → sm_major in &#91;10, 11&#93; ∧ sm_minor == 3；返回给 get_cutlass_fp4_gemm_module</code> <br> <code>return is_sm103 → 返回给 detect_sm103</code> |
| <a id="decision-607496924a91"></a><code>sm103</code> | <code>self.a_smem_layout_staged = self.sm103_make_smem_layout_a( → 赋给 self.a_smem_layout_staged</code> <br> <code>self.a_smem_layout_staged_tma = self.sm103_make_smem_layout_a( → 赋给 self.a_smem_layout_staged_tma</code> <br> <code>self.b_smem_layout_staged = self.sm103_make_smem_layout_b( → 赋给 self.b_smem_layout_staged</code> <br> <code>self.b_smem_layout_staged_tma = self.sm103_make_smem_layout_b( → 赋给 self.b_smem_layout_staged_tma</code> |
| <a id="decision-fe688a66ae00"></a><code>sm103</code> | <code>self.c_smem_layout_staged = sm103_utils.make_smem_layout_epi( → self.use_tma_store；赋给 self.c_smem_layout_staged</code> <br> <code>self.enable_ex2_emu = not is_sm103 → 赋给 self.enable_ex2_emu</code> <br> <code>self.is_sm103 = is_sm103 → 赋给 self.is_sm103</code> <br> <code>self.sfa_smem_layout_staged = self.sm103_make_smem_layout_sfa( → 赋给 self.sfa_smem_layout_staged</code> <br> <code>self.sfb_smem_layout_staged = self.sm103_make_smem_layout_sfb( → 赋给 self.sfb_smem_layout_staged</code> <br> <code>sfa_op = sm103_utils.cluster_shape_to_tma_atom_A( → 赋给 sfa_op</code> |
| <a id="decision-c39d04337301"></a><code>sm103</code> | <code>sfb_op = sm103_utils.cluster_shape_to_tma_atom_SFB( → 赋给 sfb_op</code> <br> <code>std::string errMsg = "Failed to 〈x〉 cutlass FP4 gemm on sm103. Error: " + \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名；x 取 initialize、run</code> <br> <code>tiled_mma = self.sm103_make_blockscaled_trivial_tiled_mma( → 赋给 tiled_mma</code> <br> <code>use_2cta, is_causal, hdim, is_sm103 = key → (key, val) ∈ config.items()；赋给 (use_2cta, is_causal, hdim, is_sm103)</code> |
| <a id="decision-12420cac5307"></a><code>sm103</code> | <code>with open(jit_env.FLASHINFER_CSRC_DIR / "fp4_gemm_cutlass_sm103.jinja") as f: → With @ gen_gemm_sm103_module_cutlass_fp4</code> |
| <a id="decision-38442ae873e8"></a><code>sm103,Sm103</code> | <code>if kernel_type == 'sm103' and Sm103Kernel is not None → make_kernel = lambda: Sm103Kernel(sf_vec_size, mma_tiler_mn, cluster_shape_mn, use_tma_store, enable_pdl)</code> |
| <a id="decision-b2e3536543a7"></a><code>sm103,compute_103</code> | <code>return {'sm80': has_any_sm8x and get_cuda_version() &gt;= Version('11.0'), 'sm90': has_sm('compute_90', '12.3'), 'sm100': has_sm('compute_100', '12.8'), 'sm100f': has_sm('compute_100', '12.9'), 'sm103': has_sm('compute_103', '12.9'), 'sm110': has_sm('compute_110', '13.0'), 'sm120': has_sm('compute_120', '12.8'), 'sm120f': has_sm('compute_120f', '12.9'), 'sm121': has_sm('compute_121', '12.9')} → 返回给 detect_sm_capabilities</code> |
| <a id="decision-bcb335e22f7f"></a><code>sm103,sm_103,sm_103f</code> | <code>is_sm103 = self.arch &gt;= Arch.sm_103 and self.arch &lt;= Arch.sm_103f → 赋给 is_sm103</code> <br> <code>is_sm103 = sm &gt;= 103 and sm &lt;= 103 # sm_103 to sm_103f → 赋给 is_sm103</code> |
| <a id="decision-69fc7dc47d4a"></a><code>sm103,sm_103f</code> | <code>is_sm103 = self.arch.is_family_of(Arch.sm_103f) → 赋给 is_sm103</code> |
| <a id="decision-06a65e545fe5"></a><code>sm103a</code> | <code>return gen_fp4_quantization_module(sm103a_nvcc_flags, '103') → 返回给 gen_fp4_quantization_sm103_module</code> <br> <code>sm103a_nvcc_flags, → 构建编译参数</code> |
| <a id="decision-bbc3ac8e0eb2"></a><code>sm103a,compute_103a,sm_103a</code> | <code>sm103a_nvcc_flags = &#91;"-gencode=arch=compute_103a,code=sm_103a"&#93; + common_nvcc_flags → 赋给 sm103a_nvcc_flags</code> |
| <a id="decision-e4259a2184c0"></a><code>sm90a,SM100,SM103</code> | <code>f"Only sm90a (Hopper) and Blackwell (SM100/SM103) are supported." → 手册、列表或目标标签</code> |
| <a id="decision-b76d1e0f19b2"></a><code>sm_100,sm_103</code> | <code>For sm_100 and sm_103 (blackwell architecture), ``auto`` will choose ``trtllm-gen`` backend. → 手册、列表或目标标签</code> <br> <code>config.addinivalue_line("markers", "arch_blackwell: requires sm_100 or sm_103") → Expr @ pytest_configure</code> |
| <a id="decision-50aa7ffedb57"></a><code>sm_100,sm_103,sm_110,sm_120,sm_121</code> | <code>``"cutile"`` (sm_100 / sm_103 / sm_110 / sm_120 / sm_121) is a pure → 手册、列表或目标标签</code> |
| <a id="decision-84cfd268bda2"></a><code>sm_100,sm_103,sm_90</code> | <code>raise RuntimeError(f'Unsupported CUDA compute capability {sm_label}. Supported architectures: sm_100, sm_103, sm_90.') → 异常退出</code> |
| <a id="decision-7cc58ddf69b3"></a><code>sm_103</code> | <code>"sm_103": 512, → 赋给 _TMEM_MAX_ALLOC_COLUMNS_MAP</code> <br> <code>For sm_100 and sm_103 (blackwell architecture), ``auto`` will choose ``trtllm-gen`` backend. → 手册、列表或目标标签</code> <br> <code>NVIDIA/CUDA -&gt; 'sm_&lt;cap&gt;' (e.g. 'sm_103'); AMD/ROCm -&gt; the gfx arch (e.g. 'gfx942'). → 手册、列表或目标标签</code> <br> <code>``"cutile"`` (sm_100 / sm_103 / sm_110 / sm_120 / sm_121) is a pure → 手册、列表或目标标签</code> <br> <code>arch: str = "" # real runtime GPU arch e.g. "sm_103" / "gfx942"; auto-detected → 赋给 arch</code> |
| <a id="decision-ca552d96bb00"></a><code>sm_103</code> | <code>config.addinivalue_line("markers", "arch_blackwell: requires sm_100 or sm_103") → Expr @ pytest_configure</code> <br> <code>raise RuntimeError(f'Unsupported CUDA compute capability {sm_label}. Supported architectures: sm_100, sm_103, sm_90.') → 异常退出</code> <br> <code>self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_103") → 赋给 self.smem_capacity</code> <br> <code>so only Hopper / server Blackwell (sm_90/sm_100/sm_103/sm_110 with ~228KB) → 手册、列表或目标标签</code> |
| <a id="decision-c7203f09d0c2"></a><code>sm_103,sm_103f</code> | <code>if cutlass.const_expr(arch &gt;= Arch.sm_103 and arch &lt;= Arch.sm_103f) → ¬(cutlass.const_expr(arch &gt;= Arch.sm_100 and arch &lt;= Arch.sm_100f))；tmem_load_red_atom = cute.make_copy_atom(tcgen05.copy.LdRed32x32bOp(tcgen05.copy.Repetition(64), redOp=tcgen05.TmemLoadRedOp.MAX), self.acc_dtype)</code> <br> <code>or (arch &gt;= Arch.sm_103 and arch &lt;= Arch.sm_103f) → 手册、列表或目标标签</code> |
| <a id="decision-83ef83e8c19f"></a><code>sm_103a</code> | <code>"sm_103a": "2418ee60ced8eec216af5a44682151173c1ed63d5296c92c185bc3bef92f91cd", → 赋给 DSL_FMHA_CHECKSUMS</code> <br> <code>"sm_103a": "f57abef4c65968c99e93faa051d9b98cf789c82c805bd3a177fb3f2a426dac4f", → 赋给 DSL_FMHA_CHECKSUMS</code> <br> <code>an architecture-specific/family-specific SM100+ target such as ``sm_103a``. → 手册、列表或目标标签</code> |
| <a id="decision-a18b1a2b3e68"></a><code>sm_90,sm_100,sm_103,sm_110</code> | <code>so only Hopper / server Blackwell (sm_90/sm_100/sm_103/sm_110 with ~228KB) → 手册、列表或目标标签</code> |
| <a id="decision-67b1d11c84f9"></a><code>sm_version == 103</code> | <code>else if (gemm_config.sm_version == 103 &amp;&amp; std::is_same_v&lt;T, __nv_fp4_e2m1&gt; &amp;&amp; → defined(ENABLE_FP4) &amp;&amp; defined(COMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS)；模板实参或程序内命名</code> |
| <a id="decision-e20425a71dd0"></a><code>sm_version == 103,Sm103</code> | <code>if sm_version == 103 and Sm103Kernel is not None → batch_size = 1</code> |
| <a id="decision-060c5d13fe4c"></a><code>目标选择、编译或名称登记</code> | <code>1) Sm103BlockScaledBasicChunk, 2) MMA tiler, 3) sf_vec_size, 4) stages. → 手册、列表或目标标签</code> <br> <code>&gt;&gt;&gt; gemm = Sm103BlockScaledPersistentDenseGemmKernel( → 手册、列表或目标标签</code> <br> <code>DeviceGemmFp4GemmSm103_##T##_##CTA_M_##_##CTA_N_##_##CTA_K_##_##CGA_M_##_##CGA_N_##_##CGA_K_##XSM_:: \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名</code> <br> <code>FLASHINFER_CHECK(mSM == kSM_100 &#124;&#124; mSM == kSM_103, "Unsupported architecture") → 模板实参或程序内命名</code> <br> <code>Sm103Kernel = None → 赋给 Sm103Kernel</code> |
| <a id="decision-3f200ac33ef0"></a><code>目标选择、编译或名称登记</code> | <code>Sm103Only&lt;cutlass::gemm::kernel::GemmUniversal&lt;cute::Shape&lt;int, int, int, int&gt;, \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名</code> <br> <code>constexpr int32_t kSM_103 = 103 → 模板实参或程序内命名</code> <br> <code>constexpr static bool IsSM103 = ArchTag::kMinComputeCapability == 103; \ → 模板实参或程序内命名</code> <br> <code>cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103&gt;; \ → 模板实参或程序内命名</code> <br> <code>cutlass::gemm::KernelPtrArrayTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103, \ → 模板实参或程序内命名</code> |
| <a id="decision-ae158c69881c"></a><code>目标选择、编译或名称登记</code> | <code>cutlass::gemm::KernelTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103 → 模板实参或程序内命名</code> <br> <code>cutlass::gemm::KernelTmaWarpSpecialized2SmBlockScaledMxNvf4UltraVs16Sm103 → 模板实参或程序内命名</code> <br> <code>else if (gemm_config.sm_version == 103 &amp;&amp; std::is_same_v&lt;T, __nv_fp4_e2m1&gt; &amp;&amp; → defined(ENABLE_FP4) &amp;&amp; defined(COMPILE_BLACKWELL_SM103_TMA_GROUPED_GEMMS)；模板实参或程序内命名</code> <br> <code>if ((sm1 == kSM_100f &amp;&amp; (sm2 == kSM_100 &#124;&#124; sm2 == kSM_103)) &#124;&#124; → 模板实参或程序内命名</code> <br> <code>if (gpuSM == kSM_103) { → 模板实参或程序内命名</code> |
| <a id="decision-8ab5ec157de6"></a><code>目标选择、编译或名称登记</code> | <code>if not Sm103BlockScaledPersistentDenseGemmKernel.is_valid_dtypes_and_scale_factor_vec_size(ab_dtype, sf_dtype, sf_vec_size, c_dtype) → can_implement = False</code> <br> <code>if not Sm103BlockScaledPersistentDenseGemmKernel.is_valid_layouts(ab_dtype, c_dtype, a_major, b_major, c_major) → can_implement = False</code> <br> <code>if not Sm103BlockScaledPersistentDenseGemmKernel.is_valid_mma_tiler_and_cluster_shape(mma_tiler_mn, cluster_shape_mn) → can_implement = False</code> |
| <a id="decision-80ae2f0bf22f"></a><code>目标选择、编译或名称登记</code> | <code>if not Sm103BlockScaledPersistentDenseGemmKernel.is_valid_tensor_alignment(m, n, k, l, ab_dtype, c_dtype, a_major, b_major, c_major) → can_implement = False</code> |
| <a id="decision-f2cabac9888f"></a><code>目标选择、编译或名称登记</code> | <code>if not Sm103Kernel.can_implement(ab_dtype, sf_dtype, sf_vec_size, c_cutlass_dtype, mma_tiler_mn, cluster_shape_mn, kernel_m, kernel_n, real_k, batch_size, 'k', 'k', c_major, use_tma_store) → sm_version == 103 and Sm103Kernel is not None ∧ mma_tiler_mn ∈ sm103_mma_tiler_candidates ∧ cluster_shape_mn ∈ _SM100_CLUSTER_SHAPE_MN_CANDIDATES ∧ swap_ab ∈ (False, True) ∧ use_tma_store ∈ (True, False)；continue</code> <br> <code>if sm_version == 103 and Sm103Kernel is not None → batch_size = 1</code> |
| <a id="decision-4f81e49f2980"></a><code>目标选择、编译或名称登记</code> | <code>make_kernel = lambda: Sm103Kernel( → kernel_type == 'sm103' and Sm103Kernel is not None；赋给 make_kernel</code> <br> <code>mma_op = tcgen05.SM103MmaMXF4NVF4Op( → ¬(sf_vec_size == 32) ∧ sf_vec_size == 16；赋给 mma_op</code> <br> <code>mma_op = tcgen05.SM103MmaMXF4Op( → sf_vec_size == 32；赋给 mma_op</code> <br> <code>prepareGemmArgsSm103_##T##_##CTA_M_##_##CTA_N_##_##CTA_K_##_##CGA_M_##_##CGA_N_##_##CGA_K_##XSM_( \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名</code> |
| <a id="decision-f29c1083644d"></a><code>目标选择、编译或名称登记</code> | <code>prepareGemmArgsSm103_##T##_##CTA_M_##_##CTA_N_##_##CTA_K_##_##CGA_M_##_##CGA_N_##_##CGA_K_##XSM_&lt; \ → ∧ else of (defined(PLACEHOLDER_KERNELS))；模板实参或程序内命名</code> <br> <code>return dispatchNVFP4xNVFP4GemmClusterShapeSm103&lt;T, cute::Int&lt;128&gt;, cute::Int&lt;128&gt;, → 模板实参或程序内命名</code> <br> <code>return dispatchNVFP4xNVFP4GemmClusterShapeSm103&lt;T, cute::Int&lt;128&gt;, cute::Int&lt;〈x〉&gt;, → 模板实参或程序内命名；x 取 192、256</code> <br> <code>return kernelSM == kSM_100f &#124;&#124; kernelSM == kSM_103 → 模板实参或程序内命名</code> |
| <a id="decision-3a3017e70682"></a><code>目标选择、编译或名称登记</code> | <code>self.sf_atom = self.Sm103BlockScaledBasicChunk( → 赋给 self.sf_atom</code> <br> <code>sf_atom = Sm103BlockScaledPersistentDenseGemmKernel.Sm103BlockScaledBasicChunk( → 赋给 sf_atom</code> <br> <code>size_t dispatchNVFP4xNVFP4GemmClusterShapeSm103(T* D, void const* A, void const* B, → 模板实参或程序内命名</code> |

固定源码示例。[benchmark_gemm.py L208](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/benchmarks/benchmark_gemm.py#L208) · [gpu_pipe_microbench.py L27](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/gpu_pipe_microbench.py#L27)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-0d43422e262d"></a><code>(__CUDACC_VER_MAJOR__ &gt;= 12 &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900))</code> | <code>#if (__CUDACC_VER_MAJOR__ &gt;= 12 &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900)) → asm volatile("griddepcontrol.wait;")</code> |

固定源码示例。[activation.cuh L36](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/activation.cuh#L36)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-f9c0f92297a2"></a><code>(3072 / 2) % block_size == 0</code> | <code>(3072 / 2) % block_size == 0 → 编译断言须为真</code> |
| <a id="decision-96a1d96015d5"></a><code>(defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 800) &amp;&amp; defined(ENABLE_BF16))</code> | <code>#if (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 800) &amp;&amp; defined(ENABLE_BF16)) → template &lt;&gt;</code> |
| <a id="decision-718e178c2712"></a><code>10.3a</code> | <code>arches.append("10.3a") → 手册、列表或目标标签</code> |
| <a id="decision-484501c6e83e"></a><code>10.3f</code> | <code>std::printf("%-6s %5d %5d %-10s %9d %14llu %14.2f %14.2f %14.2f %10.3f %10.3f\n", → 模板实参或程序内命名</code> |
| <a id="decision-3f76ffd25cde"></a><code>B200,B300</code> | <code>compatible with both B200 and B300 GPUs. However, it's only available with CUDA 12.9+. → 手册、列表或目标标签</code> |
| <a id="decision-0164bdc33068"></a><code>B300</code> | <code>"B300": 2.25e15, → 赋给 _PEAK_BF16_FLOPS</code> <br> <code>"B300": 8.0e12, → 赋给 _PEAK_BW</code> <br> <code>compatible with both B200 and B300 GPUs. However, it's only available with CUDA 12.9+. → 手册、列表或目标标签</code> |
| <a id="decision-7ac39ce6cdfb"></a><code>BLOCK_SIZE_M</code> | <code>static constexpr int BLOCK_SIZE_M = 64 → 显式类型/枚举或初值</code> |
| <a id="decision-0ffb1216fdbe"></a><code>ComputeMode</code> | <code>enum class ComputeMode { FP8, BF16 } → 显式类型/枚举或初值</code> |
| <a id="decision-605cd8408658"></a><code>GB300</code> | <code>"GB300": 2.5e15, → 赋给 _PEAK_BF16_FLOPS</code> <br> <code>"GB300": 8.0e12, → 赋给 _PEAK_BW</code> |
| <a id="decision-50fa1a48f157"></a><code>MT == ModelType::DSV4</code> | <code>MT == ModelType::DSV4 / MT == ModelType::DSV4 → 编译断言须为真 / 编译断言须为真</code> |
| <a id="decision-2c7f5d328eea"></a><code>MaskMode</code> | <code>enum class MaskMode { kNone = 0U, // No mask kCausal = 1U, // Causal mask kCustom = 2U, // Custom mask kMultiItemScoring = 3U, } → 显式类型/枚举或初值</code> <br> <code>enum class MaskMode { kNone = 0U, // No mask kCausal = 1U, // Causal mask kCustom = 2U, // Custom mask } → 显式类型/枚举或初值</code> |
| <a id="decision-fc619ec99c9a"></a><code>MaxNumGroups = 8</code> | <code>static constexpr int MaxNumGroups = 8 → 显式类型/枚举或初值</code> |
| <a id="decision-de1355e9fad7"></a><code>MaxNumTopGroups = 4</code> | <code>static constexpr int MaxNumTopGroups = 4 → 显式类型/枚举或初值</code> |
| <a id="decision-a0efc6f48bd1"></a><code>ModelType</code> | <code>enum class ModelType { DSV3_2, DSV4, GLM_NSA } → 显式类型/枚举或初值</code> |
| <a id="decision-7fb82e4f15f2"></a><code>NUM_COMPUTE_GROUPS = 3</code> | <code>static constexpr int NUM_COMPUTE_GROUPS = 3 → 显式类型/枚举或初值</code> |
| <a id="decision-9625a27db9d8"></a><code>NumConsumerGroups = 2</code> | <code>static constexpr int NumConsumerGroups = 2 → 显式类型/枚举或初值</code> |
| <a id="decision-f832b78d7214"></a><code>NumTopGroupScores = 2</code> | <code>static constexpr int NumTopGroupScores = 2 → 显式类型/枚举或初值</code> |
| <a id="decision-e9049dc93b59"></a><code>PAGE_BLOCK_SIZE</code> | <code>static constexpr int PAGE_BLOCK_SIZE = 64 → 显式类型/枚举或初值</code> |
| <a id="decision-3a978224a92e"></a><code>SFVectorSize = 16</code> | <code>static constexpr auto SFVectorSize = 16; → 16（SFVectorSize） → 该 constexpr 将 SFVectorSize 绑定到 16，单位和消费者仍沿本特化。</code> |
| <a id="decision-4724ce40c168"></a><code>SF_VEC_SIZE == 16</code> | <code>SF_VEC_SIZE == 16 → defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)；编译断言须为真</code> |
| <a id="decision-50617892a7da"></a><code>VECTORIZED_READ_SIZE = 16</code> | <code>constexpr int VECTORIZED_READ_SIZE = 16 → 显式类型/枚举或初值</code> |
| <a id="decision-6946832ccfb0"></a><code>__CUDACC_VER_MAJOR__</code> | <code>#ifndef __CUDACC_VER_MAJOR__ → IS_IN_IDE_PARSER；#define __CUDACC_VER_MAJOR__ 12</code> |
| <a id="decision-37c0e10e1cfd"></a><code>__CUDACC_VER_MINOR__</code> | <code>#ifndef __CUDACC_VER_MINOR__ → IS_IN_IDE_PARSER；#define __CUDACC_VER_MINOR__ 9</code> |
| <a id="decision-4983114d4748"></a><code>__CUDA_ARCH__</code> | <code>#ifdef __CUDA_ARCH__ → #ifdef __CUDA_ARCH_SPECIFIC__</code> <br> <code>#ifdef __CUDA_ARCH__ → asm("mul.hi.s32 %0, %1, %2;" : "=r"(q) : "r"(divisor.mMagicM), "r"(dividend))</code> <br> <code>#ifdef __CUDA_ARCH__ → log2_n = __ffs(n) - 1</code> <br> <code>#ifndef __CUDA_ARCH__ → IS_IN_IDE_PARSER；#define __CUDA_ARCH__ 900</code> |
| <a id="decision-d331cad3a991"></a><code>__CUDA_ARCH__ == 1030</code> | <code>#elif __CUDA_ARCH__ == 900 &#124;&#124; __CUDA_ARCH__ == 1000 &#124;&#124; __CUDA_ARCH__ == 1030 &#124;&#124; \ → defined(__CUDA_ARCH__) ∧ else of (__CUDA_ARCH__ == 860 &#124;&#124; __CUDA_ARCH__ == 890 &#124;&#124; __CUDA_ARCH__ == 1200 &#124;&#124; __CUDA_ARCH__ == 1210) and (__CUDA_ARCH__ == 800 &#124;&#124; __CUDA_ARCH__ == 870)；编译分支/入口</code> <br> <code>(__CUDA_ARCH__ == 1030 &amp;&amp; \ → !defined(CUTLASS_GDC_ENABLED)；模板实参或程序内命名</code> |
| <a id="decision-d9e71134b7a8"></a><code>__CUDA_ARCH__ == 1030</code> | <code>__CUDA_ARCH__ == 1000 &#124;&#124; __CUDA_ARCH__ == 1030 &#124;&#124; __CUDA_ARCH__ == 1100 → !(IS_MLA) ∧ else of (!defined(__CUDA_ARCH__)) ∧ __CUDA_ARCH__ == 860 &#124;&#124; __CUDA_ARCH__ == 890 &#124;&#124; __CUDA_ARCH__ == 1200 &#124;&#124; __CUDA_ARCH__ == 1210；模板实参或程序内命名</code> |
| <a id="decision-7ac233b5fc0f"></a><code>__CUDA_ARCH__ &gt;= 900</code> | <code>#if __CUDA_ARCH__ &gt;= 900 → #if CUDA_VERSION &gt;= 12090</code> |
| <a id="decision-46000fbdad2e"></a><code>ctaNbValidQHeads &lt;= 32</code> | <code>ctaNbValidQHeads &lt;= 32 → !(IS_MLA) ∧ else of (SPEC_DEC &amp;&amp; !SWAP_AB) and (SPEC_DEC &amp;&amp; SWAP_AB)；编译断言须为真</code> |
| <a id="decision-ed5973858f36"></a><code>defined(__CUDA_ARCH__)</code> | <code>#if defined(__CUDA_ARCH__) → current_work_linear_idx_ = blockIdx.x</code> |
| <a id="decision-b3c899845f32"></a><code>elemSizeBytes % 4 == 0</code> | <code>elemSizeBytes % 4 == 0 → 编译断言须为真</code> |
| <a id="decision-841b3ee3203f"></a><code>kColumnGroup0Size = 4</code> | <code>constexpr int kColumnGroup0Size = 4 → 显式类型/枚举或初值</code> |
| <a id="decision-56d42394d2c7"></a><code>kMaxBeamWidth = 1</code> | <code>inline constexpr int kMaxBeamWidth = 1 → 显式类型/枚举或初值</code> |
| <a id="decision-8b47085e0601"></a><code>kMaxCtaSize = 1024</code> | <code>static constexpr int kMaxCtaSize = 1024 → 显式类型/枚举或初值</code> |
| <a id="decision-f9814a11bae5"></a><code>kMaxIdx = 65535</code> | <code>static constexpr int kMaxIdx = 65535; → 65535（kMaxIdx） → 该 constexpr 将 kMaxIdx 绑定到 65535，单位和消费者仍沿本特化。</code> |
| <a id="decision-fb24d27fb8e9"></a><code>kMaxKIters = 16</code> | <code>static constexpr int kMaxKIters = 16 → 显式类型/枚举或初值</code> |
| <a id="decision-da632c3f25c9"></a><code>kMaxPayloads = 6</code> | <code>static constexpr int kMaxPayloads = 6 → 显式类型/枚举或初值</code> |
| <a id="decision-76ad97631501"></a><code>kMaxTopK = 22</code> | <code>static constexpr int kMaxTopK = 22 → 显式类型/枚举或初值</code> |
| <a id="decision-9c9fdbe2dd0a"></a><code>kNeedsAux = true</code> | <code>static constexpr bool kNeedsAux = true; → true（kNeedsAux） → 该 constexpr 将 kNeedsAux 绑定到 true，单位和消费者仍沿本特化。</code> |
| <a id="decision-67b16c537f4c"></a><code>kRowGroup0Size = 32</code> | <code>constexpr int kRowGroup0Size = 32 → 显式类型/枚举或初值</code> |
| <a id="decision-34342af73655"></a><code>sm_version == 103</code> | <code>if (options.mPatchF2fp &amp;&amp; sm_version == 103) { → 模板实参或程序内命名</code> |
| <a id="decision-f3fe57c50b3a"></a><code>specDecQLen * headGrpSize &lt;= 32</code> | <code>specDecQLen * headGrpSize &lt;= 32 → !(IS_MLA) ∧ defined(SPEC_Q_SEQ_LEN)；编译断言须为真</code> |
| <a id="decision-f86d6eb3acab"></a><code>目标选择、编译或名称登记</code> | <code>#elif __CUDA_ARCH__ == 900 &#124;&#124; __CUDA_ARCH__ == 1000 &#124;&#124; __CUDA_ARCH__ == 1030 &#124;&#124; \ → defined(__CUDA_ARCH__) ∧ else of (__CUDA_ARCH__ == 860 &#124;&#124; __CUDA_ARCH__ == 890 &#124;&#124; __CUDA_ARCH__ == 1200 &#124;&#124; __CUDA_ARCH__ == 1210) and (__CUDA_ARCH__ == 800 &#124;&#124; __CUDA_ARCH__ == 870)；编译分支/入口</code> <br> <code>(__CUDA_ARCH__ == 1030 &amp;&amp; \ → !defined(CUTLASS_GDC_ENABLED)；模板实参或程序内命名</code> |
| <a id="decision-f832b8c42219"></a><code>目标选择、编译或名称登记</code> | <code>__CUDA_ARCH__ == 1000 &#124;&#124; __CUDA_ARCH__ == 1030 &#124;&#124; __CUDA_ARCH__ == 1100 → !(IS_MLA) ∧ else of (!defined(__CUDA_ARCH__)) ∧ __CUDA_ARCH__ == 860 &#124;&#124; __CUDA_ARCH__ == 890 &#124;&#124; __CUDA_ARCH__ == 1200 &#124;&#124; __CUDA_ARCH__ == 1210；模板实参或程序内命名</code> <br> <code>arches.append("10.3a") → 手册、列表或目标标签</code> <br> <code>if (options.mPatchF2fp &amp;&amp; sm_version == 103) { → 模板实参或程序内命名</code> <br> <code>std::printf("%-6s %5d %5d %-10s %9d %14llu %14.2f %14.2f %14.2f %10.3f %10.3f\n", → 模板实参或程序内命名</code> |

固定源码示例。[gpu_pipe_microbench.cu L1073](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/gpu_pipe_microbench.cu#L1073) · [grid_dependency_control.h L44](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/arch/grid_dependency_control.h#L44)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-75433db358e1"></a><code>is_rmem&lt;FrgTensorO&gt;::value</code> | <code>is_rmem&lt;FrgTensorO&gt;::value → 编译断言须为真</code> |
| <a id="decision-20f505347eec"></a><code>kAlignBytes = 128</code> | <code>constexpr int kAlignBytes = 128 → 显式类型/枚举或初值</code> |
| <a id="decision-dea08771209e"></a><code>num_utccp_aligned_elems = 128</code> | <code>constexpr int num_utccp_aligned_elems = 128 → 显式类型/枚举或初值</code> |
| <a id="decision-508c42fd9f4b"></a><code>sizeof(BYTES_PER_LDG) == 4</code> | <code>sizeof(BYTES_PER_LDG) == 4 → 编译断言须为真</code> |
| <a id="decision-d8748440f0f4"></a><code>sizeof(PackedVecT) == sizeof(Type) * ELTS_PER_THREAD</code> | <code>sizeof(PackedVecT) == sizeof(Type) * ELTS_PER_THREAD / sizeof(PackedVecT) == sizeof(Type) * ELTS_PER_THREAD → defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)；编译断言须为真 / defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 1000)；编译断言须为真</code> |
| <a id="decision-18cb534657bd"></a><code>sizeof(TraceBufferHeader) == 64</code> | <code>sizeof(TraceBufferHeader) == 64 → 编译断言须为真</code> |
| <a id="decision-93d87b8c0dc7"></a><code>sizeof(TraceRecord) == 16</code> | <code>sizeof(TraceRecord) == 16 → 编译断言须为真</code> |
| <a id="decision-67667fa56702"></a><code>sizeof...(Ts) &gt; 0</code> | <code>sizeof...(Ts) &gt; 0 → 编译断言须为真</code> |
| <a id="decision-58802dffa12a"></a><code>smemSize &lt;= kSmemLimitBytes</code> | <code>smemSize &lt;= kSmemLimitBytes → IS_MLA；编译断言须为真</code> |

固定源码示例。[ln_kernel_traits.h L62](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/ln_kernel_traits.h#L62) · [gpu_pipe_microbench.cu L76](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/gpu_pipe_microbench.cu#L76)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4f9c2461bbaf"></a><code>(__CUDACC_VER_MAJOR__ &gt;= 12 &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900))</code> | <code>#if (__CUDACC_VER_MAJOR__ &gt;= 12 &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900)) → asm volatile("griddepcontrol.launch_dependents;")</code> |
| <a id="decision-00524a171c5c"></a><code>Base::THREADS_PER_CTA == ROWS_PER_CTA * Base::THREADS_PER_WARP</code> | <code>Base::THREADS_PER_CTA == ROWS_PER_CTA * Base::THREADS_PER_WARP → 编译断言须为真</code> |
| <a id="decision-e2929e70f117"></a><code>CuTe make_shape</code> | <code>原函数入口 → moe_gemm_tma_warp_specialized_input.cu</code> |
| <a id="decision-1f6efde15098"></a><code>HEAD_DIM_K</code> | <code>static constexpr int HEAD_DIM_K = 576 → 显式类型/枚举或初值</code> |
| <a id="decision-708c9e71362c"></a><code>HEAD_DIM_QK == HEAD_DIM_VO</code> | <code>static_assert(HEAD_DIM_QK == HEAD_DIM_VO, "head_dim_qk and head_dim_vo should be the same"); / static_assert(HEAD_DIM_QK == HEAD_DIM_VO, "head_dim_qk and head_dim_vo should be the same") → 该实例要求 QK 和 VO 的 head dimension 相等。</code> |
| <a id="decision-53f149105c5c"></a><code>HEAD_DIM_V</code> | <code>static constexpr int HEAD_DIM_V = 512 → 显式类型/枚举或初值</code> |
| <a id="decision-5c47438519c2"></a><code>arch == 103</code> | <code>if op.arch == 103 → return op.act_type == e2m1 and op.weight_type == e2m1 and (tile_m == 128) and (tile_n in &#91;128, 256&#93;)</code> |
| <a id="decision-a7bfb2f01ff4"></a><code>ctaShapeInWarps.y == 1</code> | <code>ctaShapeInWarps.y == 1 / ctaShapeInWarps.y == 1 → !(IS_MLA)；编译断言须为真 / !(IS_MLA)；编译断言须为真</code> |
| <a id="decision-cdd3456f1858"></a><code>kMaxGridDimY = 65535</code> | <code>static constexpr int kMaxGridDimY = 65535 → 显式类型/枚举或初值</code> |
| <a id="decision-1502a53f2aaa"></a><code>kMaxRanks = 64</code> | <code>static constexpr int kMaxRanks = 64 → 显式类型/枚举或初值</code> |
| <a id="decision-110b0a414396"></a><code>kSwizzlePdS = 3</code> | <code>static constexpr int kSwizzlePdS = 3; → 3（kSwizzlePdS） → 该 constexpr 将 kSwizzlePdS 绑定到 3，单位和消费者仍沿本特化。</code> |
| <a id="decision-a32fe953db7c"></a><code>numElemsPerThread % 2 == 0</code> | <code>numElemsPerThread % 2 == 0 → 编译断言须为真</code> |
| <a id="decision-ba29d8937bfe"></a><code>qkSwizzle = true</code> | <code>constexpr bool qkSwizzle = true → !(IS_MLA)；显式类型/枚举或初值</code> |
| <a id="decision-0957ac92abe0"></a><code>rank(D) == Int&lt;3&gt;{}</code> | <code>CUTE_STATIC_ASSERT_V(rank(D) == Int&lt;3&gt;{}) → 按该检查宏判断</code> |
| <a id="decision-08a82e236d50"></a><code>rank(S) == Int&lt;3&gt;{}</code> | <code>CUTE_STATIC_ASSERT_V(rank(S) == Int&lt;3&gt;{}) → 按该检查宏判断</code> |
| <a id="decision-137ed7ecdccd"></a><code>size&lt;0&gt;(S) == size&lt;0&gt;(D)</code> | <code>CUTE_STATIC_ASSERT_V(size&lt;0&gt;(S) == size&lt;0&gt;(D)) → 按该检查宏判断</code> |
| <a id="decision-30e2dc27f5ed"></a><code>size&lt;1&gt;(S) == size&lt;1&gt;(D)</code> | <code>CUTE_STATIC_ASSERT_V(size&lt;1&gt;(S) == size&lt;1&gt;(D)) → 按该检查宏判断</code> |
| <a id="decision-112cb1e76b67"></a><code>size&lt;2&gt;(S) == size&lt;2&gt;(D)</code> | <code>CUTE_STATIC_ASSERT_V(size&lt;2&gt;(S) == size&lt;2&gt;(D)) → 按该检查宏判断</code> |
| <a id="decision-bd454b980d96"></a><code>vSwizzle = true</code> | <code>constexpr bool vSwizzle = true → !(IS_MLA)；显式类型/枚举或初值</code> |
| <a id="decision-a40d2b782ea2"></a><code>warpTile.x &gt;= cacheVTileSeqLen</code> | <code>warpTile.x &gt;= cacheVTileSeqLen → !(IS_MLA)；编译断言须为真</code> |
| <a id="decision-7d528d6108f0"></a><code>目标选择、编译或名称登记</code> | <code>if op.arch == 103 → return op.act_type == e2m1 and op.weight_type == e2m1 and (tile_m == 128) and (tile_n in &#91;128, 256&#93;)</code> |

固定源码示例。[generate_kernels.py L386](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/jit/gemm/cutlass/generate_kernels.py#L386) · [kernel_traits.h L241](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/kernel_traits.h#L241)
