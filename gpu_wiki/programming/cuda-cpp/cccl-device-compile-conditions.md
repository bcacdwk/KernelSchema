# CCCL 设备接口的编译准入与类型性质

[编译问题入口](../cute-cpp/diagnosing-instantiation-errors.md) · [GPU Wiki](../../README.md#by-problem)

<a id="decide-predicates"></a>

## 哪些输入会触发编译或运行门禁

先把输入代入右列的布尔式。编译期约束要求表达式为真；条件中出现的 mode 序号依照这个特化的张量布局。

### 通信端点、请求与连接

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-0a60052613a3"></a><code>(__default_domain_like&lt;_Domains, _OpTag, _Sndr, _Env&gt; &amp;&amp; ...)</code> | <code>cuda::experimental::execution::indeterminate_domain::transform_sender</code> |

固定源码示例。[domain.cuh L177-L178](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__execution/domain.cuh#L177-L178)

### 元素类型、数值与转换

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-0cb84fe661df"></a><code>!::cuda::std::is_same_v&lt;InitValueT, NullType&gt;</code> | <code>struct DeviceSegmentedScan::cudaError_t InclusiveSegmentedScanInit</code> |
| <a id="decision-6d37bd757a5f"></a><code>!::cuda::std::is_same_v&lt;agent_t, void&gt;</code> | <code>detail::batched_topk::device_segmented_topk_kernel</code> |
| <a id="decision-d7ef726fa662"></a><code>!::cuda::std::is_same_v&lt;decltype(__conf.hierarchy()), no_init_t&gt;</code> | <code>__launch_impl</code> <br> <code>cuda::experimental::__launch_impl</code> |
| <a id="decision-b0f40a79494d"></a><code>!::cuda::std::is_same_v&lt;requested_determinism_t, ::cuda::execution::determinism::gpu_to_gpu_t&gt;</code> | <code>DeviceSegmentedReduce::cudaError_t Sum</code> <br> <code>cudaError_t ArgMax</code> <br> <code>cudaError_t ArgMin</code> <br> <code>cudaError_t Max</code> <br> <code>cudaError_t Min</code> |
| <a id="decision-6699d0f02e11"></a><code>!::std::is_same_v&lt;T, T&gt;</code> | <code>exec_place_guard::exec_place_guard</code> |
| <a id="decision-f57039e0651c"></a><code>::cuda::is_floating_point&lt;T&gt;::value</code> | <code>BaseTraits&lt;FLOATING_POINT,true,_UnsignedBits&gt;</code> |
| <a id="decision-1aecd3e07648"></a><code>::cuda::is_floating_point_v&lt;T&gt;</code> | <code>/ floating_point_to_comparable_int</code> <br> <code>BaseTraits&lt;FLOATING_POINT,true,_UnsignedBits&gt;</code> |
| <a id="decision-21321a0fd6c3"></a><code>::cuda::std::__always_false_v&lt;T&gt;</code> | <code>SimdMul&lt;__nv_bfloat162&gt;::CudaOperatorToSimdX2</code> <br> <code>SimdMul&lt;__nv_bfloat162&gt;::VectorTypeX2</code> |
| <a id="decision-4f6573bc638b"></a><code>::cuda::std::__always_false_v&lt;_AttrEnum&gt;</code> | <code>cuda::experimental::cufile_driver_t::cufile_driver_attribute_range&lt;_Attr&gt; attribute_range 当 (::cuda::std::is_same_v&lt;_AttrEnum, ::CUFileSizeTConfigParameter_t&gt;)</code> <br> <code>cuda::experimental::cufile_driver_t::set_attribute 当 (is_open()) / (::cuda::std::is_same_v&lt;_AttrEnum, ::CUFileSizeTConfigParameter_t&gt;) / (::cuda::std::is_same_v&lt;_AttrEnum, ::CUFileBoolConfigParameter_t&gt;)</code> |
| <a id="decision-d2363d74f80e"></a><code>::cuda::std::__always_false_v&lt;_AttrEnum&gt;</code> | <code>cuda::experimental::cufile_driver_t::typename _Attr::type attribute 当 (::cuda::std::is_same_v&lt;_AttrEnum, ::CUFileSizeTConfigParameter_t&gt;) / (::cuda::std::is_same_v&lt;_AttrEnum, ::CUFileBoolConfigParameter_t&gt;) / (::cuda::std::is_same_v&lt;_AttrEnum, ::CUfileDriverStatusFlags_t&gt; &#124;&#124; ::cuda::std::is_same_v&lt;_AttrEnum, ::CUfileFeatureFlags_t&gt;)</code> |
| <a id="decision-f9049a578d99"></a><code>::cuda::std::__always_false_v&lt;_ParamEnum&gt;</code> | <code>cuda::experimental::cufile_driver_attributes::__attr_from_param_type 当 (::cuda::std::is_same_v&lt;_ParamEnum, ::CUFileSizeTConfigParameter_t&gt;) / (::cuda::std::is_same_v&lt;_ParamEnum, ::CUFileBoolConfigParameter_t&gt;)</code> |
| <a id="decision-3a36eea82361"></a><code>::cuda::std::__cccl_is_integer_v&lt;IntegerType&gt;</code> | <code>/ comparable_int_to_floating_point</code> |
| <a id="decision-18fcb942b72b"></a><code>::cuda::std::is_convertible_v&lt;CommonT, int&gt;</code> | <code>detail::histogram::Transforms::ScaleTransform</code> |
| <a id="decision-ccae98495565"></a><code>::cuda::std::is_integral_v&lt;NumItemsT&gt; &amp;&amp; !::cuda::std::is_same_v&lt;::cuda::std::remove_cv_t&lt;NumItemsT&gt;, bool&gt;</code> | <code>/ choose_offset</code> <br> <code>/ choose_signed_offset</code> <br> <code>/ promote_small_offset</code> |
| <a id="decision-c2291bb452d9"></a><code>::cuda::std::is_same_v&lt;Offset, ::cuda::std::int32_t&gt; &#124;&#124; ::cuda::std::is_same_v&lt;Offset, ::cuda::std::int64_t&gt;</code> | <code>detail::transform</code> |
| <a id="decision-65c68e410331"></a><code>::cuda::std::is_same_v&lt;Predicate, always_true_predicate&gt;</code> | <code>detail::transform::transform_kernel 当 (policy.algorithm == Algorithm::prefetch) / (policy.algorithm == Algorithm::vectorized)</code> |
| <a id="decision-b341a236a22f"></a><code>::cuda::std::is_same_v&lt;_Ret, ::cuda::std::invoke_result_t&lt;_DecayFn&amp;, _As...&gt;&gt;</code> | <code>/ __return_type_wrapper::operator</code> |
| <a id="decision-723dbf6153cc"></a><code>::cuda::std::is_same_v&lt;_Ret, ::cuda::std::invoke_result_t&lt;_DecayFn, _As...&gt;&gt;</code> | <code>/ __return_type_wrapper::operator</code> |
| <a id="decision-e7a60562c103"></a><code>::cuda::std::is_same_v&lt;_Ret, ::cuda::std::invoke_result_t&lt;const _DecayFn&amp;, _As...&gt;&gt;</code> | <code>/ __return_type_wrapper::operator</code> |
| <a id="decision-b54526c4ee86"></a><code>::cuda::std::is_same_v&lt;_Ret, ::cuda::std::invoke_result_t&lt;const _DecayFn, _As...&gt;&gt;</code> | <code>/ __return_type_wrapper::operator</code> |
| <a id="decision-81f2b3d768e6"></a><code>::cuda::std::is_same_v&lt;_SrcLayout, _DstLayout&gt;</code> | <code>__detail::__copy_bytes_impl</code> |
| <a id="decision-be7d70a0c205"></a><code>::cuda::std::is_same_v&lt;int, OutputKeyT&gt;</code> | <code>DeviceSegmentedReduce::cudaError_t ArgMax</code> <br> <code>DeviceSegmentedReduce::cudaError_t ArgMin</code> |
| <a id="decision-00fcfe76f0f7"></a><code>::cuda::std::is_same_v&lt;int, output_key_t&gt;</code> | <code>DeviceSegmentedReduce::cudaError_t ArgMax</code> <br> <code>DeviceSegmentedReduce::cudaError_t ArgMin</code> |
| <a id="decision-17384515cf08"></a><code>::cuda::std::is_trivially_copyable_v&lt;CommonT&gt;</code> | <code>detail::histogram::Transforms::ScaleTransform</code> |
| <a id="decision-ff8a0804c989"></a><code>::cuda::std::numeric_limits&lt;T&gt;::is_specialized</code> | <code>BaseTraits&lt;FLOATING_POINT,true,_UnsignedBits&gt;</code> |
| <a id="decision-72b75673ae39"></a><code>::std::is_same_v&lt;T, Data...&gt;</code> | <code>cuda::experimental::stf::task_dep_vector::task_dep_vector</code> |
| <a id="decision-4d312f8678c4"></a><code>::std::is_same_v&lt;T, cudaError_t&gt;</code> | <code>cuda::experimental::stf::cuda_exception::cuda_exception 当 (::std::is_same_v&lt;T, cublasStatus_t&gt;) / (::std::is_same_v&lt;T, cudaOccError&gt;) / (::std::is_same_v&lt;T, CUresult&gt;)</code> |
| <a id="decision-6d4a223447b2"></a><code>::std::is_same_v&lt;T, typename U::element_type&gt;</code> | <code>cuda::experimental::stf::logical_data::logical_data</code> |
| <a id="decision-0e91cfaff2bb"></a><code>::std::is_same_v&lt;array_tuple&lt;size_t, 3&gt;, ::std::tuple&lt;size_t, size_t, size_t&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-88f3a49f221c"></a><code>::std::is_same_v&lt;decltype(A), slice&lt;const double&gt;&gt;</code> | <code>cuda::experimental::stf::reserved</code> |
| <a id="decision-d64d4d1df7c4"></a><code>::std::is_same_v&lt;decltype(s), box&lt;2&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-844d4cee8973"></a><code>::std::is_same_v&lt;decltype(s), box&lt;3&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-c4bcb7164511"></a><code>::std::is_same_v&lt;decltype(shape), box&lt;1&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-427ff65f2319"></a><code>::std::is_same_v&lt;decltype(shape), box&lt;3&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-589e0c0127de"></a><code>::std::is_same_v&lt;decltype(t1), ::std::tuple&lt;double, double, double&gt;&gt;</code> | <code>unittest</code> |
| <a id="decision-25620f9c0909"></a><code>::std::is_same_v&lt;decltype(t1), ::std::tuple&lt;int, int&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-fa66072e68d9"></a><code>::std::is_same_v&lt;decltype(t2), ::std::tuple&lt;int, int&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-a82ab0694bd5"></a><code>::std::is_same_v&lt;decltype(x), T&gt;</code> | <code>unittest</code> |
| <a id="decision-f32404479640"></a><code>::std::is_same_v&lt;decltype(x), bool&gt;</code> | <code>cuda::experimental::stf::inner::thread_hierarchy</code> |
| <a id="decision-7c7a6b15f540"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;false, size_t(0), false, size_t(0)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-df6515982f62"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;false, size_t(0), false, size_t(256)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-faa24d09cb51"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;false, size_t(0)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-2295d919fde4"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;false, size_t(1024), false, size_t(0)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-9bef7b8f82b9"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;false, size_t(1024)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-75fcccf2edb1"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;false, size_t(256), false, size_t(0)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-1650da10e28a"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;true, size_t(0), true, size_t(0)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-f4cd266e7502"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;true, size_t(0), true, size_t(256)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-e8428f493a8a"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;true, size_t(0)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-99cf34445229"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;true, size_t(1024), true, size_t(0)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-e258402e6e63"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;true, size_t(1024)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-61d94001d574"></a><code>::std::is_same_v&lt;decltype(x), thread_hierarchy_spec&lt;true, size_t(256), true, size_t(0)&gt;&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-2a4bc4a6aa2e"></a><code>::std::is_same_v&lt;decltype(y), size_t&gt;</code> | <code>cuda::experimental::stf::inner::thread_hierarchy</code> |
| <a id="decision-2bcd3981a866"></a><code>::std::is_same_v&lt;reserved::first_param&lt;test1&gt;, int&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-df634e2c6885"></a><code>::std::is_same_v&lt;reserved::first_param&lt;test2&gt;, double&gt;</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-f7abfd24eee1"></a><code>::std::is_same_v&lt;shape_of&lt;T&gt;, typename U::shape_t&gt;</code> | <code>cuda::experimental::stf::logical_data::logical_data</code> |
| <a id="decision-13d57d9f698e"></a><code>::std::is_same_v&lt;typename deduce_execution_policy&lt;b, s, Ts...&gt;::type, thread_hierarchy_spec&lt;b, s&gt;&gt;</code> | <code>cuda::experimental::stf::reserved::deduce_execution_policy&lt;b, s, thread_hierarchy_spec&lt;P...&gt;, Ts...&gt;</code> |
| <a id="decision-9daa1a52800c"></a><code>::std::is_same_v&lt;typename op_is::second_type, ::std::false_type&gt;</code> | <code>cuda::experimental::stf::fill_results 当 (!::std::is_same_v&lt;typename op_is::first_type, ::std::monostate&gt;) / (::std::is_same_v&lt;typename op_is::second_type, ::std::true_type&gt;)</code> |
| <a id="decision-186bb41bd180"></a><code>cuda::std::is_floating_point_v&lt;FloatingPointT&gt;</code> | <code>inclusive_scan</code> |
| <a id="decision-822d08fc4387"></a><code>hierarchy::has_level&lt;_OtherBottomLevel&gt;() &amp;&amp; (!_OtherHierarchy::template has_level&lt;_BottomLevel&gt;() &#124;&#124; ::cuda::std::is_same_v&lt;_BottomLevel, _OtherBottomLevel&gt;)</code> | <code>hierarchy::combine 当 (__detail::__can_rhs_stack_on_lhs&lt;_OtherTopLevel, _BottomLevel&gt;) / (_OtherHierarchy::template has_level&lt;_BottomLevel&gt;() &amp;&amp; (!_OtherHierarchy::template has_level&lt;top_level_type&gt;() &#124;&#124; ::cuda::std::is_same_v&lt;top_level_type, _OtherTopLevel&gt;) ) / (__detail::__can_rhs_stack_on_lhs&lt;top_level_type, _OtherBottomLevel&gt;)</code> |
| <a id="decision-a8bf5152c70a"></a><code>is_cuda_minimum_maximum_v&lt;MinMaxOp, T&gt;</code> | <code>/ floating_point_to_comparable_int</code> |

固定源码示例。[log-cdf-from-log-pdfs.cu L118-L118](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/scan/applications/P1/log-cdf-from-log-pdfs.cu#L118-L118) · [choose_offset.cuh L38-L40](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/detail/choose_offset.cuh#L38-L40)

### 参考值与误差

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-6f7a7ac30425"></a><code>!is_determinism_required &#124;&#124; is_safe_integral_op</code> | <code>DeviceScan::cudaError_t scan_impl_env</code> |
| <a id="decision-070e1664c6bb"></a><code>::cuda::std::_IsSame&lt;decltype(__node.__add_to_graph(__graph_, __deps)), graph_node_ref&gt;::value</code> | <code>cuda::experimental::graph_builder_ref::add</code> |
| <a id="decision-6bf3e8d479b2"></a><code>::cuda::std::is_invocable_v&lt;Generator&gt;</code> | <code>DeviceTransform::cudaError_t Generate</code> |
| <a id="decision-808ff9c199b9"></a><code>::cuda::std::is_pointer_v&lt;cub::detail::it_value_t&lt;InputBufferIt&gt;&gt;</code> | <code>DeviceMemcpy::cudaError_t Batched</code> |
| <a id="decision-f640846c6461"></a><code>::cuda::std::is_pointer_v&lt;cub::detail::it_value_t&lt;OutputBufferIt&gt;&gt;</code> | <code>DeviceMemcpy::cudaError_t Batched</code> |
| <a id="decision-9ce4345ee584"></a><code>_Tag{} == set_stopped</code> | <code>select 当 (_Tag{} == set_value) / (_Tag{} == set_error)</code> |
| <a id="decision-3f7e36a67b2e"></a><code>cudaSuccess == 0 &amp;&amp; CUDA_SUCCESS == 0 #if __has_include(&lt;cublas_v2.h&gt;) &amp;&amp; CUBLAS_STATUS_SUCCESS == 0 #endif #if __has_include(&lt;cusolverDn.h&gt;) &amp;&amp; CUSOLVER_STATUS_SUCCESS == 0 #endif</code> | <code>cuda::experimental::stf::cuda_exception::cuda_exception</code> |
| <a id="decision-d074eb5c13f6"></a><code>decomposer_check_t::value</code> | <code>::cuda::std::enable_if_t&lt; !::cuda::std::is_convertible_v&lt;int&gt;, cudaError_t&gt; 〈x〉；x 取 SortKeys、SortKeysDescending、SortPairs、SortPairsDescending</code> |
| <a id="decision-298b7aa6bf45"></a><code>fun_invocable_task_deps &#124;&#124; fun_invocable_task_non_void_deps</code> | <code>cuda::experimental::stf::reserved::host_launch_scope::operator-&gt;*</code> |
| <a id="decision-81d199e6d724"></a><code>limits_t::is_specialized</code> | <code>cudaError_t Max</code> <br> <code>cudaError_t Min</code> |

固定源码示例。[device_memcpy.cuh L156-L158](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/device_memcpy.cuh#L156-L158) · [device_memcpy.cuh L159-L161](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/device_memcpy.cuh#L159-L161)

### 调度、目标与后端

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-b08aadd19d84"></a><code>!params::is_per_segment_param_v&lt;NumSegmentsParameterT&gt;</code> | <code>detail::batched_topk::dispatch_batched_topk::cudaError_t invoke_fixed_segment_size</code> |
| <a id="decision-516cadccf103"></a><code>!params::is_per_segment_param_v&lt;SegmentSizeParameterT&gt;</code> | <code>detail::batched_topk::dispatch_batched_topk::cudaError_t invoke_fixed_segment_size</code> |
| <a id="decision-86bd4f69ca1a"></a><code>::cuda::std::is_empty_v&lt;PolicySelector&gt;</code> | <code>cudaError_t dispatch_arch</code> |
| <a id="decision-4b776e68cdd8"></a><code>::cuda::std::is_integral_v&lt;OffsetT&gt; &amp;&amp; sizeof(OffsetT) &gt;= 4 &amp;&amp; sizeof(OffsetT) &lt;= 8</code> | <code>detail::segmented_scan::dispatch_segmented_scan</code> |
| <a id="decision-8a9e4255b79a"></a><code>::cuda::std::is_same_v&lt;OffsetT, ::cuda::std::uint32_t&gt; &#124;&#124; ::cuda::std::is_same_v&lt;OffsetT, unsigned long long&gt;</code> | <code>detail::topk::DispatchTopK</code> |
| <a id="decision-fca47801102b"></a><code>::cuda::std::is_same_v&lt;OutOffsetT, ::cuda::std::uint32_t&gt; &#124;&#124; ::cuda::std::is_same_v&lt;OutOffsetT, unsigned long long&gt;</code> | <code>detail::topk::DispatchTopK</code> |
| <a id="decision-d17bda746578"></a><code>::cuda::std::is_unsigned_v&lt;OffsetT&gt; &amp;&amp; sizeof(OffsetT) &gt;= 4</code> | <code>DispatchScan</code> <br> <code>DispatchScanByKey</code> |
| <a id="decision-4d25da9cddea"></a><code>::std::is_base_of_v&lt;backend_ctx&lt;Engine&gt;, Engine&gt;</code> | <code>cuda::experimental::stf::backend_ctx::&amp; self</code> |
| <a id="decision-3c1db4818713"></a><code>NUM_ACTIVE_CHANNELS &lt;= NUM_CHANNELS</code> | <code>DispatchHistogram</code> |
| <a id="decision-d155b0fe60bd"></a><code>NUM_CHANNELS &lt;= 4</code> | <code>DispatchHistogram</code> |
| <a id="decision-06548cfbf9a8"></a><code>is_determinism_not_guaranteed &amp;&amp; is_output_order_unsorted</code> | <code>/ cudaError_t dispatch_topk_hub</code> |
| <a id="decision-cae70cd320f0"></a><code>max_num_buffers_per_invocation &lt;= ::cuda::std::numeric_limits&lt;per_invocation_buffer_offset_t&gt;::max()</code> | <code>detail::DispatchBatchMemcpy::cudaError_t Invoke</code> |
| <a id="decision-dc67b2a3006f"></a><code>sizeof(*this) == sizeof(backend_ctx_untyped)</code> | <code>cuda::experimental::stf::backend_ctx::backend_ctx</code> |

固定源码示例。[arch_dispatch.cuh L139-L139](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/detail/arch_dispatch.cuh#L139-L139) · [device_topk.cuh L77-L79](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/device_topk.cuh#L77-L79)

### 生产者、消费者与完成

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-c6ae5bc043d2"></a><code>!::cuda::std::is_convertible_v&lt;::cuda::stream_ref, cudaStream_t&gt;</code> | <code>DeviceTransform</code> |
| <a id="decision-54199947c598"></a><code>!cuda::std::is_same_v&lt;AccumT, double&gt;</code> | <code>detail::reduce::NondeterministicDeviceReduceAtomicKernel</code> |
| <a id="decision-735ec985240d"></a><code>::std::is_move_assignable_v&lt;stream_adapter&gt;</code> | <code>cuda::experimental::stf::stream_adapter::~stream_adapter</code> |
| <a id="decision-b86ebdfa6bb9"></a><code>::std::is_move_constructible_v&lt;stream_adapter&gt;</code> | <code>cuda::experimental::stf::stream_adapter::~stream_adapter</code> |
| <a id="decision-faca9bf6cb76"></a><code>RANK_ALGORITHM == RADIX_RANK_MATCH &#124;&#124; RANK_ALGORITHM == RADIX_RANK_MATCH_EARLY_COUNTS_ANY &#124;&#124; RANK_ALGORITHM == RADIX_RANK_MATCH_EARLY_COUNTS_ATOMIC_OR</code> | <code>detail::radix_sort_runtime_policies</code> |
| <a id="decision-59770250b67b"></a><code>detail::is_cuda_std_plus_v&lt;ReductionOpT&gt;</code> | <code>detail::reduce::NondeterministicDeviceReduceAtomicKernel</code> |
| <a id="decision-c7b03182efd8"></a><code>dimensions == 0</code> | <code>cuda::experimental::stf::slice_stream_interface::slice_stream_interface</code> |
| <a id="decision-7926aa84caec"></a><code>fun_invocable_graph_deps &#124;&#124; fun_invocable_graph_non_void_deps</code> | <code>cuda::experimental::stf::graph_task::operator-&gt;* 当 (fun_invocable_stream_deps &#124;&#124; fun_invocable_stream_non_void_deps)</code> |
| <a id="decision-104b0f50fb82"></a><code>fun_invocable_task_deps &#124;&#124; fun_invocable_task_non_void_deps</code> | <code>cuda::experimental::stf::stream_task::operator-&gt;* 当 (::std::is_invocable_v&lt;Fun, cudaStream_t, Data...&gt;) / (reserved::is_applicable_v&lt;Fun, reserved::remove_void_interface_from_pack_t&lt;cudaStream_t, Data...&gt;&gt;)</code> |
| <a id="decision-a53b31e31b2c"></a><code>startA == (startA + startB + startScalar * startC)</code> | <code>babelstream</code> |

固定源码示例。[babelstream.cu L47-L47](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/transform/babelstream.cu#L47-L47) · [agent_radix_sort_onesweep.cuh L167-L169](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/agent/agent_radix_sort_onesweep.cuh#L167-L169)

### 返回值、状态与作用域

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-537152b7e44a"></a><code>!::cuda::std::is_const_v&lt;_DstTy&gt;</code> | <code>__detail::__copy_bytes_impl</code> |
| <a id="decision-5235659ee7ed"></a><code>!::cuda::std::is_const_v&lt;typename __base_type::value_type&gt;</code> | <code>_CCCL_DECLSPEC_EMPTY_BASES</code> |
| <a id="decision-3c1826621cb4"></a><code>!::cuda::std::is_reference_v&lt;typename __base_type::value_type&gt;</code> | <code>_CCCL_DECLSPEC_EMPTY_BASES</code> |
| <a id="decision-548d19017115"></a><code>!::cuda::std::is_trivially_copyable&lt;non_trivial&gt;::value</code> | <code>non_trivial</code> |
| <a id="decision-a99467bcf09d"></a><code>!::cuda::std::is_trivially_copyable_v&lt;no_copy&gt;</code> | <code>no_copy</code> |
| <a id="decision-96549efa54db"></a><code>!::cuda::std::is_trivially_default_constructible_v&lt;no_construct&gt;</code> | <code>no_construct</code> |
| <a id="decision-0342cb485a47"></a><code>!thrust::is_trivially_relocatable&lt;non_trivial&gt;::value</code> | <code>non_trivial</code> |
| <a id="decision-1ad38151eb5c"></a><code>!thrust::is_trivially_relocatable_v&lt;no_copy&gt;</code> | <code>no_copy</code> |
| <a id="decision-dfe2a3b9e101"></a><code>(::cuda::std::is_base_of_v&lt;__detail::launch_option, Rest&gt; &amp;&amp; ...)</code> | <code>__process_config_args 当 (::cuda::std::is_base_of_v&lt;__detail::launch_option, Arg&gt;)</code> |
| <a id="decision-7deff3010460"></a><code>(true &amp;&amp; ... &amp;&amp; ::cuda::std::is_trivially_copyable_v&lt;_Args&gt;)</code> | <code>cuda::experimental::kernel_ref&lt;void</code> |
| <a id="decision-07d59a44335f"></a><code>44 * v1 == 42UL * 44UL</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-00e557da4c3b"></a><code>::cuda::is_power_of_two(Bytes)</code> | <code>detail::transform::load_store_type</code> |
| <a id="decision-ebab575c14c7"></a><code>::cuda::std::_And&lt;::cuda::std::is_base_of&lt;__detail::launch_option, Options&gt;...&gt;::value</code> | <code>kernel_config</code> |
| <a id="decision-beda7adf1e31"></a><code>::cuda::std::__always_false_v&lt;T&gt;</code> | <code>SimdMax</code> <br> <code>SimdMin</code> <br> <code>SimdMul</code> <br> <code>SimdSum</code> |
| <a id="decision-67127963bb59"></a><code>::cuda::std::__always_false_v&lt;_Signature&gt;</code> | <code>cuda::experimental::kernel_ref</code> |
| <a id="decision-94e19ca323f2"></a><code>::cuda::std::__always_false_v&lt;decltype(_Attr)&gt;</code> | <code>__pointer_attribute_value_type_t_impl 当 (_Attr == ::CU_POINTER_ATTRIBUTE_CONTEXT) / (_Attr == ::CU_POINTER_ATTRIBUTE_MEMORY_TYPE) / (_Attr == ::CU_POINTER_ATTRIBUTE_DEVICE_POINTER &#124;&#124; _Attr == ::CU_POINTER_ATTRIBUTE_HOST_POINTER) / (_Attr == ::CU_POINTER_ATTRIBUTE_IS_MANAGED &#124;&#124; _Attr == ::CU_POINTER_ATTRIBUTE_MAPPED) / (_Attr == ::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL) / (_Attr == ::CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE)</code> |
| <a id="decision-84a28bfa919c"></a><code>::cuda::std::__cccl_is_cv_unsigned_integer_v&lt;_Tp&gt;</code> | <code>bit_reverse</code> |
| <a id="decision-51a22a8aeebf"></a><code>::cuda::std::__is_cuda_std_extents_v&lt;_Exts&gt;</code> | <code>__hierarchy_level_desc_base</code> |
| <a id="decision-6e6195ddeeb8"></a><code>::cuda::std::is_constructible_v&lt;_DstExtents, _SrcExtents&gt;</code> | <code>__detail::__copy_bytes_impl</code> |
| <a id="decision-d9489795d284"></a><code>::cuda::std::is_convertible_v&lt;::cuda::std::invoke_result_t&lt;CompareOp, key_t, key_t&gt;, bool&gt;</code> | <code>detail::merge::device_merge_kernel</code> |
| <a id="decision-669425cf16fa"></a><code>::cuda::std::is_convertible_v&lt;__query_result_t&lt;_Attrs, get_completion_behavior_t, const _Env&amp;&gt;, __completion_behavior::completion_behavior&gt;</code> | <code>cuda::experimental::execution::get_completion_behavior_t::operator</code> |
| <a id="decision-7fe7272a9433"></a><code>::cuda::std::is_convertible_v&lt;__query_result_t&lt;_Attrs, get_completion_behavior_t&gt;, __completion_behavior::completion_behavior&gt;</code> | <code>cuda::experimental::execution::get_completion_behavior_t::operator</code> |
| <a id="decision-ce6a278044d6"></a><code>::cuda::std::is_copy_constructible_v&lt;::cuda::std::decay_t&lt;_Resource&gt;&gt;</code> | <code>buffer</code> |
| <a id="decision-b9a25eb0d82c"></a><code>::cuda::std::is_empty_v&lt;PolicySelector&gt;</code> | <code>detail::radix_sort::DeviceRadixSortKernelSource</code> <br> <code>detail::reduce::DeviceReduceKernelSource</code> <br> <code>detail::segmented_reduce::DeviceSegmentedReduceKernelSource</code> |
| <a id="decision-28c974312ba8"></a><code>::cuda::std::is_integral_v&lt;T&gt;</code> | <code>/ reduce_op_sync</code> |
| <a id="decision-1c21ba6f51ad"></a><code>::cuda::std::is_invocable_v&lt;CompareOp, key_t, key_t&gt;</code> | <code>detail::merge::device_merge_kernel</code> |
| <a id="decision-e2a991488a07"></a><code>::cuda::std::is_invocable_v&lt;_Kernel, ::cuda::std::decay_t&lt;transformed_device_argument_t&lt;_Args&gt;&gt;...&gt;</code> | <code>&amp; if _CCCL_HAS_CTK() &amp;&amp; !_CCCL_COMPILER(NVRTC)</code> |
| <a id="decision-435ac0f4bfa2"></a><code>::cuda::std::is_trivially_copyable_v&lt;_SrcTy&gt; &amp;&amp; ::cuda::std::is_trivially_copyable_v&lt;_DstTy&gt;</code> | <code>__detail::__copy_bytes_impl</code> |
| <a id="decision-e308937dc96b"></a><code>::cuda::std::is_trivially_copyable_v&lt;_Tp&gt;</code> | <code>buffer</code> <br> <code>memcpy_async_tx</code> |
| <a id="decision-36ff193af1a3"></a><code>::cuda::std::is_trivially_copyable_v&lt;no_construct&gt;</code> | <code>no_construct</code> |
| <a id="decision-b463fa32b469"></a><code>::cuda::std::is_trivially_default_constructible_v&lt;no_copy&gt;</code> | <code>no_copy</code> |
| <a id="decision-d6bc231d51c7"></a><code>::cuda::std::numeric_limits&lt;T&gt;::is_specialized</code> | <code>BaseTraits&lt;SIGNED_INTEGER,true,_UnsignedBits&gt;</code> <br> <code>BaseTraits&lt;UNSIGNED_INTEGER,true,_UnsignedBits&gt;</code> |
| <a id="decision-e4593b5dd079"></a><code>::std::is_default_constructible&lt;async_resources_handle&gt;::value</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-0296349ebbab"></a><code>::std::is_invocable_v&lt;Fun, context_t, size_t&gt;</code> | <code>cuda::experimental::stf::reserved::repeat_scope::operator-&gt;* 当 next()</code> |
| <a id="decision-0dc9467fed5a"></a><code>::std::is_move_assignable_v&lt;dot_section&gt;</code> | <code>cuda::experimental::stf::reserved::dot_section::dot_section</code> |
| <a id="decision-f31d3d9d3646"></a><code>::std::is_move_constructible_v&lt;dot_section&gt;</code> | <code>cuda::experimental::stf::reserved::dot_section::dot_section</code> |
| <a id="decision-77fbe95d7611"></a><code>CUB_MAJOR_VERSION == CCCL_MAJOR_VERSION</code> | <code>version</code> |
| <a id="decision-1f5afe760b33"></a><code>CUB_MAX_DEVICES &gt; 0</code> | <code>ifndef _CCCL_DOXYGEN_INVOKED // Do not document</code> |
| <a id="decision-c0f73a749b4a"></a><code>CUB_MINOR_VERSION == CCCL_MINOR_VERSION</code> | <code>version</code> |
| <a id="decision-b3b6ed2cbb17"></a><code>CUB_SUBMINOR_VERSION == CCCL_PATCH_VERSION</code> | <code>version</code> |
| <a id="decision-29008e763ebf"></a><code>LoadModifier() != CacheLoadModifier::LOAD_LDG</code> | <code>detail::scan::ScanPolicyWrapper&lt;StaticPolicyT, ::cuda::std::void_t&lt;decltype::CheckLoadModifier</code> <br> <code>detail::segmented_scan::segmented_scan_policy_wrapper&lt; StaticPolicyT, ::cuda::std::void_t&lt;decltype::CheckLoadModifier</code> |
| <a id="decision-05d3d03f7468"></a><code>Min &lt;= Max</code> | <code>detail::params::static_bounds_mixin</code> |
| <a id="decision-fecc983e3266"></a><code>N == (0 + ... + string_part_len&lt;cuda::std::remove_cvref_t&lt;Ts&gt;&gt;) +1</code> | <code>ptx_json::string::string</code> |
| <a id="decision-bf85d8746c8a"></a><code>V &gt;= 0</code> | <code>ptx_json::value::emit</code> |
| <a id="decision-6f7b88a270e5"></a><code>_Attr::__can_be_set_when_closed &#124;&#124; _Attr::__can_be_set_when_opened</code> | <code>cuda::experimental::cufile_driver_t::set_attribute</code> |
| <a id="decision-0bbec9d473cd"></a><code>_Size != 0</code> | <code>cuda::experimental::execution::__detail::__lazy_box_</code> |
| <a id="decision-e72fc83d7949"></a><code>__cccl_is_integer_v&lt;Input&gt;</code> | <code>/ merge_integers</code> <br> <code>/ split_integer</code> |
| <a id="decision-ea77d7fc1ed9"></a><code>__completions.count(set_value) == 1</code> | <code>const 当 (!__valid_completion_signatures&lt;__completions_t&gt;) / (__completions.count(set_value) != 1)</code> |
| <a id="decision-9898e38c05c5"></a><code>__has_bottom_unit_or_level_v&lt;_Unit, hierarchy&lt;_BottomUnit, _LevelDescs...&gt;&gt;</code> | <code>hierarchy::__levels_range_static</code> |
| <a id="decision-d172a3391240"></a><code>__is_hierarchy_level_v&lt;_BottomUnit&gt;</code> | <code>hierarchy</code> |
| <a id="decision-b0bd5056b558"></a><code>__is_hierarchy_level_v&lt;_Level&gt;</code> | <code>__hierarchy_level_desc_base</code> |
| <a id="decision-8f14c1f0dbc6"></a><code>__is_natively_reachable_hierarchy_level_v&lt;_Level, _InLevel&gt;</code> | <code>hierarchy_level_base&lt;_Level&gt;::extents_as</code> <br> <code>hierarchy_level_base&lt;_Level&gt;::index_as</code> |
| <a id="decision-de15a7aa6aed"></a><code>__new_index != __npos</code> | <code>cuda::experimental::execution::__variant::__emplace</code> <br> <code>cuda::experimental::execution::__variant::__emplace_from</code> |
| <a id="decision-13af312bd62c"></a><code>con() != par()</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-efb731af4cc5"></a><code>count_convertibilty&lt;T&gt; == 1</code> | <code>cuda::experimental::stf::reserved::check_initialization::from</code> |
| <a id="decision-fac03e69b8e7"></a><code>count_convertibilty&lt;T&gt; &gt; 0</code> | <code>cuda::experimental::stf::reserved::check_initialization::from</code> |
| <a id="decision-d40f71828c88"></a><code>cub_rfa_max_jump &lt;= 5</code> | <code>detail::rfa</code> |
| <a id="decision-0a6bb6bca899"></a><code>cuda::std::is_integral_v&lt;T&gt; &amp;&amp; cuda::std::is_unsigned_v&lt;T&gt;</code> | <code>impl::ChunkToMat</code> <br> <code>inclusive_scan</code> |
| <a id="decision-42e85998d24e"></a><code>cuda::std::is_integral_v&lt;UnsignedIntegralT&gt;</code> | <code>impl::bicyclic_monoid_op</code> |
| <a id="decision-e8fb0430cb0c"></a><code>cuda::std::is_unsigned_v&lt;UnsignedIntegralT&gt;</code> | <code>impl::bicyclic_monoid_op</code> |
| <a id="decision-5d996e54cbdc"></a><code>h.static_width(0) == 0</code> | <code>inner_t</code> |
| <a id="decision-9c28f5e71aa6"></a><code>h.static_width(1) == 0</code> | <code>inner_t</code> |
| <a id="decision-dfe7e9d54f51"></a><code>is_extended_device_lambda_closure_type &#124;&#124; is_extended_host_device_lambda_closure_type</code> | <code>cuda::experimental::stf::reserved::launch_scope::operator-&gt;*</code> |
| <a id="decision-4c0fc0e33d95"></a><code>is_extended_host_device_lambda_closure_type &#124;&#124; is_extended_device_lambda_closure_type</code> | <code>cuda::experimental::stf::reserved::launch::operator-&gt;*</code> |
| <a id="decision-406a39f0583d"></a><code>n_bits &gt;= 1</code> | <code>impl::ChunkToMat::operator</code> |
| <a id="decision-4132655cf521"></a><code>pdepth == 3</code> | <code>interpreted_execution_policy&lt;spec...&gt;::interpreted_execution_policy 当 (pdepth == 1) / (pdepth == 2) / (pdepth == 3)</code> |
| <a id="decision-9863f1ce95be"></a><code>reserved::is_cufunction_or_cukernel_v&lt;Fun&gt; &#124;&#124; ::std::is_invocable_v&lt;Fun, Args...&gt;</code> | <code>cuda::experimental::stf::cuda_kernel_desc::configure</code> |
| <a id="decision-5d1d496be58d"></a><code>static_bounds_mixin&lt;T, Value, Value&gt;::is_exact</code> | <code>detail::params::static_constant_param::get_param</code> |
| <a id="decision-edddd3b59890"></a><code>supported_integral&lt;R&gt;::value</code> | <code>/ fast_div_mod::operator</code> <br> <code>/ multiply_extract_higher_bits</code> |
| <a id="decision-1691442cd7e3"></a><code>supported_integral&lt;T1&gt;::value</code> | <code>/ fast_div_mod</code> |
| <a id="decision-949afe9569b5"></a><code>supported_integral&lt;T&gt;::value</code> | <code>/ multiply_extract_higher_bits</code> |
| <a id="decision-d212912a8bb0"></a><code>thrust::is_trivially_relocatable_v&lt;no_construct&gt;</code> | <code>no_construct</code> |
| <a id="decision-58360c00fea3"></a><code>transform_policy_selector&lt;policy_selector&lt;1&gt;&gt;</code> | <code>detail::transform</code> |
| <a id="decision-aad3a8326a27"></a><code>v1 * 44 == 42UL * 44UL</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-bfe8fb155ae7"></a><code>v1 * v1 == 42UL * 42UL</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-3cdc9238367b"></a><code>v1 * v2 == 42UL * 43UL</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-60f51eca998a"></a><code>v1 == 42UL</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-d4e04642553c"></a><code>v1 == v1</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-a5a9ef65507c"></a><code>v1.get() == 42</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-1bcd18829413"></a><code>v2.get() == 43UL</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-d49f7e9bab40"></a><code>v4 * v5 == (optionally_static&lt;18, 18&gt;(18))</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-c8f21c458ca8"></a><code>v4 * v5 == 18UL</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-03c0106dd945"></a><code>x.depth() == 1</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-43d856c3dd06"></a><code>x.depth() == 2</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-60a50f84d33e"></a><code>x.static_width(0) == 0</code> | <code>cuda::experimental::stf</code> |

固定源码示例。[non-commutative-bicyclic-monoid.cu L106-L106](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/scan/applications/P1/non-commutative-bicyclic-monoid.cu#L106-L106) · [non-commutative-bicyclic-monoid.cu L77-L77](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/scan/applications/P1/non-commutative-bicyclic-monoid.cu#L77-L77)

### 存储空间、地址与对齐

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-5c8691b24402"></a><code>!::cuda::std::is_same_v&lt;_Opt, __detail::option_not_found&gt;</code> | <code>dynamic_shared_memory</code> |
| <a id="decision-7b461310e41f"></a><code>!sizeof(Offset)</code> | <code>detail::transform::transform_kernel 当 (policy.algorithm == Algorithm::prefetch) / (policy.algorithm == Algorithm::vectorized) / (policy.algorithm == Algorithm::memcpy_async) / (policy.algorithm == Algorithm::ublkcp)</code> |
| <a id="decision-b09321c7ecb3"></a><code>!sizeof(T)</code> | <code>CubVector</code> |
| <a id="decision-0cb68af89fa4"></a><code>16 &lt;= _Alignment</code> | <code>memcpy_async_tx</code> |
| <a id="decision-70e1ecaa0caa"></a><code>4 &lt;= _Alignment</code> | <code>__cp_async_shared_global_mechanism</code> |
| <a id="decision-1698c0c97b82"></a><code>::cuda::is_power_of_two(LOGICAL_WARP_THREADS)</code> | <code>/ WarpExchangeSmem</code> |
| <a id="decision-d048cfbf3e9a"></a><code>::cuda::std::__always_false_v&lt;_Tp&gt;</code> | <code>__memsetAsync 当 (sizeof(_Tp) == 1) / (sizeof(_Tp) == 2) / (sizeof(_Tp) == 4)</code> |
| <a id="decision-bb685ecf94c6"></a><code>::cuda::std::has_single_bit(unsigned{GmemAlign})</code> | <code>/ BlockLoadToShared::CopyAsync</code> <br> <code>/ BlockLoadToShared::SharedBufferSizeBytes</code> |
| <a id="decision-400682351eee"></a><code>::cuda::std::is_pointer_v&lt;Iterator&gt;</code> | <code>detail::find::agent_t::is_aligned_and_full_tile 当 (CanVectorize)</code> |
| <a id="decision-e017da21fe3c"></a><code>::cuda::std::is_trivial_v&lt;decltype(aligned_ptr)&gt;</code> | <code>detail::transform::kernel_arg</code> |
| <a id="decision-0b0ff5816812"></a><code>GmemAlign &gt;= int{alignof(T)}</code> | <code>/ BlockLoadToShared::CopyAsync</code> <br> <code>/ BlockLoadToShared::SharedBufferSizeBytes</code> |
| <a id="decision-458a1c852cfa"></a><code>Idx &lt; sizeof...(spec) / 2</code> | <code>cuda::experimental::stf::may_sync_impl</code> |
| <a id="decision-48db8f0b9ce5"></a><code>THRUST_NS_QUALIFIER::is_trivially_relocatable_v&lt;T&gt;</code> | <code>/ BlockLoadToShared::CopyAsync</code> |
| <a id="decision-7008a77a8f84"></a><code>_Alignment &gt;= alignof(_Tp)</code> | <code>memcpy_async_tx</code> |
| <a id="decision-d08ecdd13aec"></a><code>_Copy_size == 4 &#124;&#124; _Copy_size == 8 &#124;&#124; _Copy_size == 16</code> | <code>__cp_async_shared_global</code> |
| <a id="decision-7d589430dd22"></a><code>_Ny &lt; sizeof...(_Ts)</code> | <code>cuda::experimental::execution::__variant::__emplace_at</code> |
| <a id="decision-ee02ce0b30af"></a><code>alignof(aligned32_t) == 32</code> | <code>detail::transform::load_store_type 当 (Bytes == 1) / (Bytes == 2) / (Bytes == 4) / (Bytes == 8) / (Bytes == 16) / (Bytes == 32)</code> |
| <a id="decision-c5789b693833"></a><code>alignof(int4) == 16</code> | <code>detail::transform::load_store_type 当 (Bytes == 1) / (Bytes == 2) / (Bytes == 4) / (Bytes == 8) / (Bytes == 16)</code> |
| <a id="decision-efdbb9a2620a"></a><code>block_threads % cub::detail::warp_threads == 0</code> | <code>/ BlockLoadToShared::__elect_thread</code> |
| <a id="decision-76731b3309ac"></a><code>block_threads &gt;= 2 * (minimum_align - 1)</code> | <code>/ BlockLoadToShared::CopyAsync 当 (bulk_aligned)</code> |
| <a id="decision-359ed5523adc"></a><code>dimensions &lt;= 4</code> | <code>cuda::experimental::stf::slice_graph_interface::data_allocate</code> <br> <code>cuda::experimental::stf::slice_stream_interface::data_allocate</code> |
| <a id="decision-a1e534c87a0f"></a><code>ldgsts_size_and_align &lt;= 16</code> | <code>detail::transform::transform_kernel_ldgsts</code> |
| <a id="decision-0ee152ded32d"></a><code>reserved::kEmpty == 0xffffffff</code> | <code>cuda::experimental::stf::hashtable_stream_interface::stream_data_allocate 当 (memory_node.is_host())</code> |
| <a id="decision-3a1d5e0773c4"></a><code>sizeof(*this) == sizeof(graph_task&lt;&gt;)</code> | <code>cuda::experimental::stf::graph_task::graph_task</code> |
| <a id="decision-763a081f7a2f"></a><code>sizeof(*this) == sizeof(stream_task&lt;&gt;)</code> | <code>cuda::experimental::stf::stream_task::stream_task</code> |
| <a id="decision-e8179b8c46c0"></a><code>sizeof(OffsetT) == 0</code> | <code>c2h::detail::init_key_segments</code> |
| <a id="decision-a12a1966d1fd"></a><code>sizeof(OffsetT) &gt;= 4</code> | <code>/ safe_add_bound_to_max</code> |
| <a id="decision-459774360f04"></a><code>sizeof(RandomAccessIteratorTupleIn) == 0</code> | <code>detail::transform::policy_selector_from_types</code> |
| <a id="decision-489e29b5a2a9"></a><code>sizeof(S1) == sizeof(int)</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-b09e6ae72634"></a><code>sizeof(T) &lt;= sizeof(unsigned)</code> | <code>/ reduce_op_sync</code> |
| <a id="decision-942d9c92f70d"></a><code>sizeof(T) == sizeof(U)</code> | <code>c2h::SafeBitCast</code> |
| <a id="decision-ff891dbbb009"></a><code>sizeof(_Key) == 4</code> | <code>cuda::experimental::cuco::__fmix32</code> |
| <a id="decision-b8edf9d082f4"></a><code>sizeof(_Key) == 8</code> | <code>cuda::experimental::cuco::__fmix64</code> |
| <a id="decision-53b160799a75"></a><code>sizeof(_Tp) &lt;= 4</code> | <code>buffer 当 (_Accessability == mr::__memory_accessibility ::__host_device) / (_Accessability == mr::__memory_accessibility ::__host) / (sizeof(_Tp) &lt;= 4)</code> |
| <a id="decision-6a0bf1e59bde"></a><code>sizeof(_Tp) &lt;= __max_portable_dyn_smem_size</code> | <code>_CCCL_DECLSPEC_EMPTY_BASES</code> |
| <a id="decision-7e289d4625c2"></a><code>sizeof(_Tp) == 4 &#124;&#124; sizeof(_Tp) == 8</code> | <code>cuda::experimental::cuco::__load_chunk</code> |
| <a id="decision-01a010b979ff"></a><code>sizeof(event_vector) == 120</code> | <code>cuda::experimental::stf::reserved</code> |
| <a id="decision-0d8dc38720a0"></a><code>sizeof(exec_place) == sizeof(exec_place_host)</code> | <code>exec_place_host::exec_place_host</code> |
| <a id="decision-53d769929ee2"></a><code>sizeof(exec_place_cuda_stream) == sizeof(exec_place)</code> | <code>cuda::experimental::stf::exec_place_cuda_stream::exec_place_cuda_stream</code> |
| <a id="decision-d3e324ed83e6"></a><code>sizeof(exec_place_green_ctx) &lt;= sizeof(exec_place)</code> | <code>cuda::experimental::stf::exec_place_green_ctx::exec_place_green_ctx</code> |
| <a id="decision-39cd1628ef27"></a><code>sizeof(float) == sizeof(std::uint32_t)</code> | <code>half_t::operator float</code> |
| <a id="decision-0e6207c127df"></a><code>sizeof(input) == sizeof(output)</code> | <code>/ unsafe_bitcast</code> |
| <a id="decision-4dd2b9d746d0"></a><code>sizeof(logical_data) == sizeof(logical_data_untyped)</code> | <code>cuda::experimental::stf::logical_data::logical_data</code> |
| <a id="decision-33965a823fec"></a><code>sizeof(reserved::event_vector) == sizeof(reserved::stream_and_event_vector)</code> | <code>cuda::experimental::stf::stream_and_event::factorize</code> |
| <a id="decision-a95d332e2687"></a><code>sizeof(size_t) &lt;= 8</code> | <code>cuda::experimental::stf::reserved::buddy_allocator_metadata::next_power_of_two</code> |
| <a id="decision-5a25220918ed"></a><code>sizeof(task_dep&lt;T&gt;) == sizeof(task_dep_untyped)</code> | <code>cuda::experimental::stf::task_dep&lt;void,false&gt;::task_dep</code> |
| <a id="decision-2e084adeaca8"></a><code>sizeof(task_dep_vector) == sizeof(task_dep_vector_untyped)</code> | <code>cuda::experimental::stf::task_dep_vector::task_dep_vector</code> |
| <a id="decision-a07d37718ff3"></a><code>sizeof(typename AgentReduceT::TempStorage) &lt;= max_smem_per_block</code> | <code>detail::reduce::DeviceReduceKernel</code> <br> <code>detail::reduce::DeviceReduceSingleTileKernel</code> |
| <a id="decision-62dcb3219364"></a><code>sizeof(typename agent_t::TempStorage) &lt;= max_smem_per_block</code> | <code>detail::batched_topk::device_segmented_topk_kernel</code> |
| <a id="decision-dc9d77fa8c9c"></a><code>sizeof...(Ai) == sizeof...(Oi)</code> | <code>cuda::experimental::stf::reserved::else::redux_vars::redux_buffer_tup&lt;::std::tuple&lt;Ai...&gt;, ::std::tuple&lt;Oi...&gt;&gt;</code> |
| <a id="decision-a2829e863db8"></a><code>sizeof...(CudaArches) == sizeof...(Is)</code> | <code>lowest_arch_resolver&lt;ArchMult, ::cuda::std::integer_sequence&lt;int,CudaArches...&gt;, PolicySelector, Is...&gt;</code> |
| <a id="decision-088cf9aaf526"></a><code>sizeof...(Data) == 1</code> | <code>cuda::experimental::stf::task_dep_vector::task_dep_vector</code> |
| <a id="decision-3ea970429652"></a><code>sizeof...(E) == dimensions</code> | <code>cuda::experimental::stf::box::box</code> |
| <a id="decision-eed9ec83ef2a"></a><code>sizeof...(Extents) == Result::rank()</code> | <code>cuda::experimental::stf::make_slice</code> |
| <a id="decision-f2730fec56ca"></a><code>sizeof...(Extents) == sizeof...(Strides) + 1</code> | <code>cuda::experimental::stf::make_slice</code> |
| <a id="decision-630932d71fd4"></a><code>sizeof...(Int) == dimensions</code> | <code>cuda::experimental::stf::box::box</code> |
| <a id="decision-c6870bfd6688"></a><code>sizeof...(Ts) != 0</code> | <code>cuda::experimental::stf::hash_all 当 (sizeof...(Ts) == 1)</code> |
| <a id="decision-86818b7a2896"></a><code>sizeof...(_Env) &lt;= 1</code> | <code>cuda::experimental::execution::get_completion_signatures</code> |
| <a id="decision-9679ed11e580"></a><code>sizeof...(_Ts) == 0</code> | <code>cuda::experimental::execution::__just_t&lt;just_stopped_t,set_stopped_t&gt;::__sndr_base_t&lt;_Ts...&gt;</code> |
| <a id="decision-a1d414e6a53e"></a><code>sizeof...(_Ts) == 1</code> | <code>cuda::experimental::execution::__just_t&lt;just_error_t,set_error_t&gt;::__sndr_base_t&lt;_Ts...&gt;</code> |
| <a id="decision-96a4170a3a3f"></a><code>sizeof...(events) &gt; 0</code> | <code>cuda::experimental::stf::event_list::merge</code> |
| <a id="decision-4403c2d5b080"></a><code>sizeof...(lower_levels) % 2 == 0</code> | <code>cuda::experimental::stf::thread_hierarchy_spec&lt;can_sync,width,lower_levels...&gt;</code> |
| <a id="decision-5d99bf83ff09"></a><code>sizeof...(sizes) + 1 == rank()</code> | <code>cuda::experimental::stf::shape_of&lt;mdspan&lt;P...&gt;&gt;::shape_of</code> |
| <a id="decision-02a9775b5a78"></a><code>sizeof...(spec) % 2 == 0</code> | <code>cuda::experimental::stf::interpreted_execution_policy</code> |
| <a id="decision-3a22178a18a3"></a><code>std::is_move_assignable&lt;buddy_allocator&gt;::value</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-ce7fc8afab7d"></a><code>std::is_move_constructible&lt;buddy_allocator&gt;::value</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-ce36a7db8590"></a><code>tile_padding &gt;= sizeof(uint64_t)</code> | <code>detail::transform::transform_kernel_ublkcp</code> |

固定源码示例。[generators.cu L256-L256](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c2h/generators.cu#L256-L256) · [catch2_test_helper.h L107-L107](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c2h/include/c2h/catch2_test_helper.h#L107-L107)

### 坐标、布局与分块

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-864d5ff38048"></a><code>(BLOCK_THREADS % WARP_THREADS) == 0</code> | <code>detail</code> |
| <a id="decision-b6427c9a759d"></a><code>::cuda::is_power_of_two(LOGICAL_WARP_THREADS)</code> | <code>/ WarpExchangeShfl</code> <br> <code>/ WarpReduceShfl</code> <br> <code>WarpLoad</code> <br> <code>WarpStore</code> |
| <a id="decision-6cb65c2f0096"></a><code>::cuda::is_power_of_two(NumThreads)</code> | <code>BlockMergeSortStrategy</code> |
| <a id="decision-a919f34f5d1f"></a><code>::cuda::std::is_assignable_v&lt;detail::it_reference_t&lt;RandomAccessIteratorOut&gt;, ::cuda::std::invoke_result_t&lt;Generator&gt;&gt;</code> | <code>DeviceTransform::cudaError_t Generate</code> |
| <a id="decision-1e107a97d00d"></a><code>::cuda::std::is_assignable_v&lt;detail::it_reference_t&lt;RandomAccessIteratorOut&gt;, Value&gt;</code> | <code>DeviceTransform::cudaError_t Fill</code> |
| <a id="decision-19c64d1f6f51"></a><code>::cuda::std::is_empty_v&lt;PolicySelector&gt;</code> | <code>detail::transform::TransformKernelSource&lt;PolicySelector, Offset, ::cuda::std::tuple&lt;RandomAccessIteratorsIn...&gt;, RandomAccessIteratorOut, Predic</code> |
| <a id="decision-38d0006e554b"></a><code>::cuda::std::is_integral_v&lt;OffsetT&gt;</code> | <code>/ safe_add_bound_to_max</code> <br> <code>DeviceSegmentedReduce::cudaError_t Max</code> <br> <code>DeviceSegmentedReduce::cudaError_t Min</code> <br> <code>DeviceSegmentedReduce::cudaError_t Reduce</code> <br> <code>DeviceSegmentedReduce::cudaError_t Sum</code> |
| <a id="decision-ac106fb7d9fe"></a><code>::cuda::std::is_integral_v&lt;OverrideOffsetT&gt;</code> | <code>DeviceSegmentedReduce::cudaError_t ArgMax</code> <br> <code>DeviceSegmentedReduce::cudaError_t ArgMin</code> |
| <a id="decision-18dbd8eccdef"></a><code>::cuda::std::is_integral_v&lt;ShapeT&gt;</code> | <code>DeviceFor::cudaError_t Bulk</code> |
| <a id="decision-f5b19b483162"></a><code>::cuda::std::is_invocable_v&lt;_Kernel, ::cuda::std::decay_t&lt;transformed_device_argument_t&lt;_Args&gt;&gt;...&gt;</code> | <code>cuda::experimental::launch 当 (::cuda::std::is_invocable_v&lt;_Kernel, kernel_config&lt;_Dimensions, _Config...&gt;, ::cuda::std::decay_t&lt;transformed_device_argument_t&lt;_Args&gt;&gt;...&gt;)</code> |
| <a id="decision-d8bd8ee0a708"></a><code>::cuda::std::rank_v&lt;_Tp&gt; &lt;= 1</code> | <code>_CCCL_DECLSPEC_EMPTY_BASES</code> |
| <a id="decision-30f9a92b526f"></a><code>BLOCK_THREADS * KEYS_PER_THREAD &lt;= max_tile_size</code> | <code>BlockRadixRank::RankKeys</code> |
| <a id="decision-5c1c37ae954d"></a><code>BlockThreads % WARP_THREADS == 0</code> | <code>LoadInternal</code> |
| <a id="decision-cc8b1de37d13"></a><code>ITEMS_PER_THREAD == LOGICAL_WARP_THREADS</code> | <code>/ WarpExchangeShfl</code> |
| <a id="decision-54aeb0fd3add"></a><code>LogicalWarpThreads &gt;= 1 &amp;&amp; LogicalWarpThreads &lt;= detail::warp_threads</code> | <code>WarpReduce</code> |
| <a id="decision-62e25dbb505b"></a><code>RAKING_THREADS &lt;= warp_threads</code> | <code>/ BlockReduceRaking::Reduce 当 (WARP_SYNCHRONOUS) / (linear_tid &lt; RAKING_THREADS)</code> |
| <a id="decision-d342805e02db"></a><code>TLEV_BUFFERS_PER_THREAD &gt;= BUFFERS_PER_THREAD</code> | <code>detail::batch_memcpy::AgentBatchMemcpy::BatchMemcpyTLEVBuffers</code> |
| <a id="decision-0fea8bafff2c"></a><code>__block_threads != ::cuda::std::dynamic_extent</code> | <code>cuda::experimental::execution::__opstate_t</code> |
| <a id="decision-f4b309bdb88a"></a><code>__is_natively_reachable_hierarchy_level_v&lt;_Level, _InLevel&gt;</code> | <code>hierarchy_level_base&lt;_Level&gt;::rank_as</code> |
| <a id="decision-e3f99429b4a9"></a><code>agent_t::tile_size &gt;= params::static_max_value_v&lt;SegmentSizeParameterT&gt;</code> | <code>detail::batched_topk::device_segmented_topk_kernel</code> |
| <a id="decision-b39d3c27492e"></a><code>dependent_false&lt;OffsetT&gt;::value</code> | <code>/ WarpExchangeShfl::ScatterToStriped</code> |
| <a id="decision-b8d1047266e9"></a><code>dimensions &lt;= 3 &amp;&amp; dimensions &gt; 0</code> | <code>cuda::experimental::stf::mdspan_print</code> |
| <a id="decision-37328967f134"></a><code>dimensions == 1 &#124;&#124; dimensions == 2</code> | <code>cuda::experimental::stf::slice_reduction_op::〈x〉 当 (e.affine_data_place().is_host()) / (dimensions == 1) / (dimensions == 2)；x 取 init_op、op</code> <br> <code>cuda::experimental::stf::〈x〉 当 (dimensions == 1) / (dimensions == 2)；x 取 slice_reduction_op_init_kernel、slice_reduction_op_kernel</code> |
| <a id="decision-6cf195478b19"></a><code>has_binary_call_operator&lt;ReductionOp, ValueT&gt;::value</code> | <code>ThreadReduce</code> <br> <code>detail::ThreadReducePartial</code> |
| <a id="decision-5ac741b69b13"></a><code>has_binary_call_operator&lt;ScanOp, ValueT&gt;::value</code> | <code>/ ThreadScanExclusivePartial</code> <br> <code>/ ThreadScanInclusivePartial</code> |
| <a id="decision-b88df998357d"></a><code>int(BLOCK_THREADS) % int(WARP_THREADS) == 0</code> | <code>StoreInternal</code> |
| <a id="decision-2b63f17424ae"></a><code>integral_offset_check::value</code> | <code>struct DeviceSegmentedScan::cudaError_t 〈x〉；x 取 ExclusiveSegmentedScan、ExclusiveSegmentedSum、InclusiveSegmentedScan、InclusiveSegmentedScanInit、InclusiveSegmentedSum</code> |
| <a id="decision-fe1daaef4bd4"></a><code>is_fixed_size_random_access_range_v&lt;Input&gt;</code> | <code>/ ThreadScanExclusivePartial</code> <br> <code>/ ThreadScanInclusivePartial</code> <br> <code>ThreadReduce</code> <br> <code>detail::ThreadReducePartial</code> |
| <a id="decision-6245b6051591"></a><code>is_fixed_size_random_access_range_v&lt;Output&gt;</code> | <code>/ ThreadScanExclusivePartial</code> <br> <code>/ ThreadScanInclusivePartial</code> |
| <a id="decision-e523a46db59f"></a><code>is_valid_logical_warp_size_v&lt;LogicalWarpSize&gt;</code> | <code>namespace</code> |
| <a id="decision-b5510d91093f"></a><code>items_per_thread % vec_size == 0</code> | <code>detail::transform::transform_kernel_vectorized</code> |
| <a id="decision-87fa8090b931"></a><code>rank == 3</code> | <code>cuda::experimental::stf::〈x〉 当 (rank == 0) / (rank == 1) / (rank == 2)；x 取 pin、unpin</code> |
| <a id="decision-66706cac1c60"></a><code>rank() &lt; 5</code> | <code>cuda::experimental::stf::shape_of&lt;mdspan&lt;P...&gt;&gt;::get_data_dims</code> |
| <a id="decision-f58380f81ec7"></a><code>s.rank() &lt;= 3 &amp;&amp; s.rank() &gt; 0</code> | <code>cuda::experimental::stf::mdspan_to_vtk</code> |
| <a id="decision-c796c586e493"></a><code>s::rank() == 3</code> | <code>cuda::experimental::stf</code> |
| <a id="decision-73fbd74cedb0"></a><code>simd_ratio == 2</code> | <code>detail::ThreadReduceSimd</code> |
| <a id="decision-c47417fc0603"></a><code>static_size_v&lt;Output&gt; == length</code> | <code>/ ThreadScanExclusivePartial</code> <br> <code>/ ThreadScanInclusivePartial</code> |
| <a id="decision-fe571ecd2548"></a><code>tile_size &gt; 0</code> | <code>cuda::experimental::stf::tiled_partition</code> |

固定源码示例。[agent_batch_memcpy.cuh L871-L874](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/agent/agent_batch_memcpy.cuh#L871-L874) · [agent_reduce.cuh L83-L130](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/agent/agent_reduce.cuh#L83-L130)
