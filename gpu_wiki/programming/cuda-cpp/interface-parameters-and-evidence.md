# 哪些接口、返回或枚举是实际可验证的源码条件

旧选择器有时只记函数名或前缀。先按原语法区分 Python 数组接口、PTX、宿主返回、CUDA/数学库操作和 C++ 类型。真实运行依赖相应构建与调用结果。

[类型、构建目标与状态](target-selection.md) · [Wiki 入口](../../README.md#by-problem)

<a id="fixed-dependent_false"></a>

### 何时才能触发依赖类型的断言

旧名被截到 dependent_。完整的 inline constexpr bool dependent_false 是 dependent_bool_value<false, Args...>。在以模板参数为条件的 static_assert 中，拒绝点是所选实例的实例化。

[固定来源 1](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/detail/dependent_false.hpp#L81-L86) · [固定来源 2](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/detail/dependent_false.hpp#L81-L86)

<a id="fixed-graph-exec-owner"></a>

### 缓存更新失败后，谁销毁新 executable graph

两条缓存路径先尝试更新已有的 executable graph。找不到可用对象才创建 shared_ptr<cudaGraphExec_t> 并安装 deleter，最后一份共享所有权释放时，deleter 向 cudaGraphExecDestroy 传入 *p 或 *pGraphExec。随后实例化、入队与复用各有自己的调用点。

[固定来源 1](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/algorithm.cuh#L275-L283) · [固定来源 2](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/algorithm.cuh#L328-L336)

<a id="fixed-graph-dot"></a>

### 导出的是哪种图，如何命名

诊断分支将记录中的 *gctx_graph 写入由 symbol 和递增序号命名的 .dot，最后一个参数显式为 cudaGraphDebugDotFlags(0)。原件注释注明该计数器没有线程保护。

[固定来源 1](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/algorithm.cuh#L353-L361)

<a id="fixed-peer-pool"></a>

### 设备对等访问与池访问分哪两步

以 cudaDeviceCanAccessPeer(&can_access_peer,d,peer_d) 探测这个方向。若非零，调用 cudaDeviceEnablePeerAccess(peer_d,0)，测试接受 cudaSuccess 与 cudaErrorPeerAccessAlreadyEnabled；对远端内存池另以设备位置和读写权限设置访问描述。

[固定来源 1](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/machine.cuh#L90-L98)

<a id="fixed-pdl-sync"></a>

### CCCL 在何处等待前驱数据

该版本用 CCCL_DISABLE_PDL 控制展开；允许时，NV_PROVIDES_SM_90 分支将等待宏展开为 cudaGridDependencySynchronize()。依赖前驱写入的全局读应在等待后。禁用时宏为空。

[固定来源 1](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__cccl/cuda_capabilities.h#L39-L47)

<a id="fixed-pdl-next"></a>

### 何时允许后继 kernel 开始

允许 PDL 且目标提供 SM90 能力时，触发宏展开为 cudaTriggerProgrammaticLaunchCompletion()。原件把最后一次 load 之后列为放置触发点的经验选项；后继若要读取前驱结果，仍要等待相应依赖。禁用时宏为空。

[固定来源 1](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__cccl/cuda_capabilities.h#L42-L50)

<a id="fixed-pointer-attrs"></a>

### 为什么同一测试的两个 devicePointer 断言不一样

宿主测试先对 addressof(object) 查询属性并要求 cudaSuccess，只有非空 devicePointer 才比较它与 host_address。随后对 get_device_address(object) 的结果再查询，要求成功并无条件比较 devicePointer 与 device_address。测试受 !TEST_COMPILER(NVRTC) 控制。

[固定来源 1](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/memory/get_device_address.pass.cpp#L27-L35) · [固定来源 2](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/memory/get_device_address.pass.cpp#L40-L48)

<a id="fixed-stream-conversion"></a>

### 转换成 cudaStream_t 会创建流吗

测试类型保存 ::cudaStream_t stream_；它的 __host__ __device__ 隐式转换为 const noexcept，直接返回 stream_。此路径传递已有句柄。

[固定来源 1](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/stream_ref/get_stream.pass.cpp#L30-L38)

<a id="fixed-cupy-arguments"></a>

### 这里的 cp.ndarray 表示什么

A、B、C、D 的字符串类型注解都列出 cp.ndarray 与 CUdeviceptr、NumPy、Torch 类型。 这个位置表达 CuPy 数组类型；没有设备端 cp.async 指令。

[固定来源 1](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/cutlass_cppgen/backend/arguments.py#L52-L63) · [固定来源 2](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/python/cutlass_cppgen/backend/arguments.py#L52-L63) · [固定来源 3](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/python/cutlass/backend/arguments.py#L49-L60)

<a id="fixed-cupy-frontend"></a>

### 这里的 cp.ndarray 表示什么

CupyFrontend.argument 从 cupy_ndarray.data.ptr 取整数地址，再包成 cuda.CUdeviceptr。 这个位置表达 CuPy 数组类型；没有设备端 cp.async 指令。

[固定来源 1](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/cutlass_cppgen/backend/frontend.py#L88-L96) · [固定来源 2](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/python/cutlass_cppgen/backend/frontend.py#L88-L96) · [固定来源 3](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/python/cutlass/backend/frontend.py#L86-L94)

<a id="fixed-cupy-type_hint"></a>

### 这里的 cp.ndarray 表示什么

Tensor 是一个带引号的 Union 类型名，列出 cp.ndarray 等可表示的输入。 这个位置表达 CuPy 数组类型；没有设备端 cp.async 指令。

[固定来源 1](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/cutlass_cppgen/backend/type_hint.py#L32-L35) · [固定来源 2](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/python/cutlass_cppgen/backend/type_hint.py#L32-L35)

<a id="fixed-packed-stride"></a>

### 生成器为 A/B/C/D 使用哪三个 extent

Python 里的 C++ 模板生成 make_cute_packed_stride(StrideX{}, shape)。A 用 (M,K,L)，B 用 (N,K,L)，C 和 D 都用 (M,N,L)；L 是批轴。生成字符串后还需选模板、编译和调用。

[固定来源 1](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/cutlass_cppgen/emit/common.py#L120-L137) · [固定来源 2](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/python/cutlass_cppgen/emit/common.py#L120-L137) · [固定来源 3](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/python/cutlass/emit/common.py#L120-L137)

<a id="fixed-narrow-reorder"></a>

### 混合输入生成器怎样定义窄矩阵布局

被生成的 C++ 对 LayoutAtomQuant 与由 Shape<int,int,int> 和 StrideNarrow 构成的 layout 取 tile_to_shape 的 decltype，将结果用作 LayoutNarrowReordered。这里构造类型，执行重排需另查消费者。

[固定来源 1](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/cutlass_library/gemm_operation.py#L1093-L1101) · [固定来源 2](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/python/cutlass_library/gemm_operation.py#L1075-L1083) · [固定来源 3](https://github.com/NVIDIA/cutlass/blob/7127592069c2fe01b041e174ba4345ef9b279671/python/cutlass_library/gemm_operation.py#L1093-L1101) · [固定来源 4](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/python/cutlass_library/gemm_operation.py#L996-L1004)

<a id="fixed-gtest-emitter"></a>

### SM50 脚本如何把验证写进 C++

Python 用 out.write 生成 EXPECT_TRUE(test::gemm::device::TestAllGemm<Gemm>())。生成文件只说明测试将要求驱动返回真，驱动是否被编译执行要由测试记录确认。

[固定来源 1](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/gemm/device/simt_sm50.py#L332-L340) · [固定来源 2](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/test/unit/gemm/device/simt_sm50.py#L332-L340)

<a id="decide-interfaces"></a>

## 调用如何选择重载、返回值与执行范围

用实参的类型、顺序、执行策略和返回对象匹配重载。storage、identity、输入与输出迭代器即使都能写成指针，也各占不同的参数槽。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-c1dbd0925207"></a><code>作用域和接口 · EXPECT_LE</code> | <code>(cosize(result), cute::round_up(size(cotarget), cosize(layout)))</code> |
| <a id="decision-e97b4e37f303"></a><code>作用域和接口 · cuTensorMapEncodeTiled</code> | <code>(&amp;local_tensor_map, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_INT32, rank, tensor_ptr, size, stride, box_size, elem_stride, CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE, CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE, CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)</code> |
| <a id="decision-dd1c6fae9260"></a><code>作用域和接口 · cublasCgemm</code> | <code>(handle, transA, transB, m, n, k, reinterpret_cast&lt;const cuFloatComplex*&gt;(alpha), reinterpret_cast&lt;const cuFloatComplex*&gt;(A), ldA, reinterpret_cast&lt;const cuFloatComplex*&gt;(B), ldB, reinterpret_cast&lt;const cuFloatComplex*&gt;(beta), reinterpret_cast&lt;cuFloatComplex*&gt;(C), ldC)</code> |
| <a id="decision-5567fb4db9ca"></a><code>作用域和接口 · cublasCgemmBatched</code> | <code>(handle, transA, transB, m, n, k, reinterpret_cast&lt;const cuFloatComplex*&gt;(alpha), const_cast&lt;const cuFloatComplex**&gt;(reinterpret_cast&lt;const cuFloatComplex* const *&gt;(A)), ldA, const_cast&lt;const cuFloatComplex**&gt;(reinterpret_cast&lt;const cuFloatComplex* const *&gt;(B)), ldB, reinterpret_cast&lt;const cuFloatComplex*&gt;(beta), const_cast&lt;cuFloatComplex**&gt;(reinterpret_cast&lt;cuFloatComplex* const *&gt;(C)), ldC, batch_size)</code> |
| <a id="decision-15e50c046778"></a><code>作用域和接口 · cublasCgemmStridedBatched</code> | <code>(handle, transA, transB, m, n, k, reinterpret_cast&lt;const cuFloatComplex*&gt;(alpha), reinterpret_cast&lt;const cuFloatComplex*&gt;(A), ldA, loA, reinterpret_cast&lt;const cuFloatComplex*&gt;(B), ldB, loB, reinterpret_cast&lt;const cuFloatComplex*&gt;(beta), reinterpret_cast&lt;cuFloatComplex*&gt;(C), ldC, loC, batch_size)</code> |
| <a id="decision-055987fe035d"></a><code>作用域和接口 · cublasDgemmBatched</code> | <code>(handle, transA, transB, m, n, k, alpha, const_cast&lt;const double**&gt;(A), ldA, const_cast&lt;const double**&gt;(B), ldB, beta, const_cast&lt;double**&gt;(C), ldC, batch_size)</code> |
| <a id="decision-e9fe8d5693db"></a><code>作用域和接口 · cublasHgemmBatched</code> | <code>(handle, transA, transB, m, n, k, reinterpret_cast&lt;const __half*&gt;(alpha), reinterpret_cast&lt;const __half**&gt;(const_cast&lt;const Half**&gt;(A)), ldA, reinterpret_cast&lt;const __half**&gt;(const_cast&lt;const Half**&gt;(B)), ldB, reinterpret_cast&lt;const __half*&gt;(beta), reinterpret_cast&lt;__half**&gt;(const_cast&lt;Half**&gt;(C)), ldC, batch_size)</code> |
| <a id="decision-ff8892e0e34f"></a><code>作用域和接口 · cublasHgemmStridedBatched</code> | <code>(handle, transA, transB, m, n, k, reinterpret_cast&lt;const __half*&gt;(alpha), reinterpret_cast&lt;const __half*&gt;(A), ldA, loA, reinterpret_cast&lt;const __half*&gt;(B), ldB, loB, reinterpret_cast&lt;const __half*&gt;(beta), reinterpret_cast&lt;__half*&gt;(C), ldC, loC, batch_size)</code> |
| <a id="decision-8b5669796536"></a><code>作用域和接口 · cublasSgemmBatched</code> | <code>(handle, transA, transB, m, n, k, alpha, const_cast&lt;const float**&gt;(A), ldA, const_cast&lt;const float**&gt;(B), ldB, beta, const_cast&lt;float**&gt;(C), ldC, batch_size)</code> |
| <a id="decision-2ad353251cdb"></a><code>作用域和接口 · cublasZgemm</code> | <code>(handle, transA, transB, m, n, k, reinterpret_cast&lt;const cuDoubleComplex*&gt;(alpha), reinterpret_cast&lt;const cuDoubleComplex*&gt;(A), ldA, reinterpret_cast&lt;const cuDoubleComplex*&gt;(B), ldB, reinterpret_cast&lt;const cuDoubleComplex*&gt;(beta), reinterpret_cast&lt;cuDoubleComplex*&gt;(C), ldC)</code> |
| <a id="decision-efd631bf54e1"></a><code>作用域和接口 · cublasZgemmBatched</code> | <code>(handle, transA, transB, m, n, k, reinterpret_cast&lt;const cuDoubleComplex*&gt;(alpha), const_cast&lt;const cuDoubleComplex**&gt;(reinterpret_cast&lt;const cuDoubleComplex* const *&gt;(A)), ldA, const_cast&lt;const cuDoubleComplex**&gt;(reinterpret_cast&lt;const cuDoubleComplex* const *&gt;(B)), ldB, reinterpret_cast&lt;const cuDoubleComplex*&gt;(beta), const_cast&lt;cuDoubleComplex**&gt;(reinterpret_cast&lt;cuDoubleComplex* const *&gt;(C)), ldC, batch_size)</code> |
| <a id="decision-cdf5f1e835eb"></a><code>作用域和接口 · cublasZgemmStridedBatched</code> | <code>(handle, transA, transB, m, n, k, reinterpret_cast&lt;const cuDoubleComplex*&gt;(alpha), reinterpret_cast&lt;const cuDoubleComplex*&gt;(A), ldA, loA, reinterpret_cast&lt;const cuDoubleComplex*&gt;(B), ldB, loB, reinterpret_cast&lt;const cuDoubleComplex*&gt;(beta), reinterpret_cast&lt;cuDoubleComplex*&gt;(C), ldC, loC, batch_size)</code> |
| <a id="decision-044387d2f996"></a><code>作用域和接口 · cudaFuncGetAttributes</code> | <code>(&amp;attrib, arrive_on_kernel&lt;int4&gt;)</code> |
| <a id="decision-d3cf8a70ef37"></a><code>作用域和接口 · cudaOccupancyMaxPotentialBlockSize</code> | <code>(&amp;grid_size, &amp;block_size, reinterpret_cast&lt;void const *&gt;(kernel::BlockForEach&lt;Element, Func&gt;))</code> <br> <code>(&amp;grid_size, &amp;block_size, reinterpret_cast&lt;void const *&gt;(kernel::TensorForEach&lt;Func, Rank, Params&gt;))</code> <br> <code>(&amp;grid_size, &amp;block_size, reinterpret_cast&lt;void const *&gt;(kernel::〈x〉&lt;Element&gt;))；x 取 BlockCompareEqual、BlockCompareRelativelyEqual</code> |
| <a id="decision-b5e0469a5156"></a><code>作用域和接口 · cute::common_type_t</code> | <code>return static_cast&lt;cute::common_type_t&lt;T,U&gt;&gt;(t) &lt; static_cast&lt;cute::common_type_t&lt;T,U&gt;&gt;(u) ? t : u</code> |
| <a id="decision-6d0de857b47b"></a><code>函数返回 · _get_template_parameter_specializations(dtype, dim, items_per_thread)</code> | <code>specialization</code> |
| <a id="decision-f5a74825ad60"></a><code>函数返回 · _numba_type_to_type_descriptor(numba_type)</code> | <code>numba_type；numba_type.python_type._type_descriptor；cccl_types.from_numpy_dtype(dtype)</code> |
| <a id="decision-166833da42ff"></a><code>函数返回 · accumulator_type(self)</code> | <code>get_complex_from_real(accum)；accum</code> |
| <a id="decision-367440faaefd"></a><code>函数返回 · generate_random_data(typingctx, dtype_type)</code> | <code>(sig, codegen)</code> |
| <a id="decision-c2984206a589"></a><code>枚举的实际选择值 · ComplexTransform</code> | <code>kNone, kConjugate, kInvalid</code> |
| <a id="decision-3fa8fed16bbf"></a><code>枚举的实际选择值 · EpilogueKind</code> | <code>kUnknown, kConversion, kLinearCombination, kLinearCombinationClamp, kLinearCombinationPlanarComplex, kLinearCombinationRelu, kLinearCombinationSigmoid, kInvalid</code> |
| <a id="decision-200a248229a5"></a><code>枚举的实际选择值 · GemmKind</code> | <code>kGemm, kBlockScaledGemm, kSparse, kUniversal, kPlanarComplex, kPlanarComplexArray, kGrouped, kBlockScaledSparseGemm, kInvalid</code> <br> <code>kGemm, kBlockScaledGemm, kSparse, kUniversal, kPlanarComplex, kPlanarComplexArray, kGrouped, kInvalid</code> |
| <a id="decision-31ddacfde8f2"></a><code>枚举的实际选择值 · MathOperationID</code> | <code>kAdd, kMultiplyAdd, kMultiplyAddSaturate, kMultiplyAddMixedInputUpcast, kMultiplyAddFastBF16, kMultiplyAddFastF16, kMultiplyAddFastF32, kMultiplyAddComplex, kMultiplyAddComplexFastF32, kMultiplyAddGaussianComplex, kXorPopc, kInvalid</code> |
| <a id="decision-cd59d2a07696"></a><code>枚举的实际选择值 · OpcodeClassID</code> | <code>kSimt, kTensorOp, kWmmaTensorOp, kSparseTensorOp, kBlockScaledOp, kInvalid</code> |
| <a id="decision-03778a39f336"></a><code>枚举的实际选择值 · OperationKind</code> | <code>kGemm, kBlockScaledGemm, kBlockwiseGemm, kRankK, kRank2K, kTrmm, kSymm, kConv2d, kConv3d, kEqGemm, kSparseGemm, kReduction, kGroupedGemm, kInvalid</code> <br> <code>kGemm, kBlockScaledGemm, kRankK, kRank2K, kTrmm, kSymm, kConv2d, kConv3d, kEqGemm, kSparseGemm, kReduction, kGroupedGemm, kInvalid</code> |
| <a id="decision-423994671661"></a><code>正常调用/生成 · __init__(self, cc, visitor, element_compute)</code> | <code>getattr；self.graph.get_node_meta；hasattr</code> |
| <a id="decision-db46f94e6d36"></a><code>正常调用/生成 · _codegen_void_ptr_wrapper(context, builder, args, arg_specs, func_device, inner_sig)</code> | <code>enumerate；zip；context.get_value_type；builder.bitcast；llvm_type.as_pointer；builder.load；input_vals.append；_unpack_state_arrays；state_array_vals.extend；ValueError；context.compile_subroutine；context.call_internal；builder.store；context.get_dummy_value</code> |
| <a id="decision-b4b3a0f92c6d"></a><code>正常调用/生成 · _make_advance_op(self)</code> | <code>self._indices.get_advance_op；self._make_advance_symbol；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {child_op.name}(void* state, void* offset);\n\n extern "C" __device__ void {symbol}(void* state, void* offset) {{\n char* indices_state = static_cast&lt;char*&gt;(state) + {self._indices_offset};\n {child_op.name}(indices_state, offset);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-77b39b9fd377"></a><code>正常调用/生成 · _make_advance_op(self)</code> | <code>self._make_advance_symbol；cpp_type_from_descriptor；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void* state, void* offset) {{\n auto* s = static_cast&lt;{cpp_type}**&gt;(state);\n auto dist = *static_cast&lt;uint64_t*&gt;(offset);\n *s += dist;\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-2ffd82146b60"></a><code>正常调用/生成 · _make_advance_op(self)</code> | <code>self._make_advance_symbol；cpp_type_from_descriptor；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void* state, void* offset) {{\n auto* s = static_cast&lt;{cpp_type}*&gt;(state);\n auto dist = *static_cast&lt;uint64_t*&gt;(offset);\n *s += static_cast&lt;{cpp_type}&gt;(dist);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-bdac16a0e874"></a><code>正常调用/生成 · _make_advance_op(self)</code> | <code>self._make_advance_symbol；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void* state, void* offset) {{\n auto* ptr_state = static_cast&lt;{self._cpp_type}**&gt;(state);\n auto dist = *static_cast&lt;int64_t*&gt;(offset);\n *ptr_state += dist;\n }}\n ').strip；dedent；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void* state, void* offset) {{\n auto* ptr_state = static_cast&lt;char**&gt;(state);\n auto dist = *static_cast&lt;int64_t*&gt;(offset);\n *ptr_state += dist * {self._element_size};\n }}\n ').strip；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-95554958bd6e"></a><code>正常调用/生成 · _make_advance_op(self)</code> | <code>self._underlying.get_advance_op；self._make_advance_symbol；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {child_op.name}(void* state, void* offset);\n\n extern "C" __device__ void {symbol}(void* state, void* offset) {{\n int64_t neg_offset = -static_cast&lt;int64_t&gt;(*static_cast&lt;uint64_t*&gt;(offset));\n {child_op.name}(state, &amp;neg_offset);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-de16f052f43b"></a><code>正常调用/生成 · _make_input_deref_op(self)</code> | <code>self._make_input_deref_symbol；cpp_type_from_descriptor；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void* state, void* result) {{\n *static_cast&lt;{cpp_type}*&gt;(result) = *static_cast&lt;{cpp_type}*&gt;(state);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-f48846522115"></a><code>正常调用/生成 · _make_input_deref_op(self)</code> | <code>self._make_input_deref_symbol；cpp_type_from_descriptor；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void* state, void* result) {{\n auto* ptr = *static_cast&lt;{cpp_type}**&gt;(state);\n *static_cast&lt;{cpp_type}*&gt;(result) = {intrinsic}(ptr);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-45ef77f13832"></a><code>正常调用/生成 · _make_input_deref_op(self)</code> | <code>self._make_input_deref_symbol；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void* state, void* result) {{\n auto* ptr_state = static_cast&lt;{self._cpp_type}**&gt;(state);\n *static_cast&lt;{self._cpp_type}*&gt;(result) = **ptr_state;\n }}\n ').strip；dedent；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void* state, void* result) {{\n auto* ptr_state = static_cast&lt;char**&gt;(state);\n memcpy(result, *ptr_state, {self._element_size});\n }}\n ').strip；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-d116293ee3b8"></a><code>正常调用/生成 · _make_output_deref_op(self)</code> | <code>self._make_output_deref_symbol；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void* state, void* value) {{\n auto* ptr_state = static_cast&lt;{self._cpp_type}**&gt;(state);\n **ptr_state = *static_cast&lt;{self._cpp_type}*&gt;(value);\n }}\n ').strip；dedent；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void* state, void* value) {{\n auto* ptr_state = static_cast&lt;char**&gt;(state);\n memcpy(*ptr_state, value, {self._element_size});\n }}\n ').strip；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-0127b94cee04"></a><code>正常调用/生成 · bench_warp_reduce(state)</code> | <code>state.get_string；state.skip；numba.from_dtype；make_unrolled_kernel；cuda.device_array；get_grid_size；state.get_device；state.exec</code> |
| <a id="decision-5e39176b2220"></a><code>正常调用/生成 · call(self)</code> | <code>self.dag_ir.nodes_topological_order；self.dag_ir.get_node_meta；self.dag_ir.get_all_inputs_meta；node_meta.type_propagation；node_meta.shape_propagation；reversed；node_meta.broadcast_propagation</code> |
| <a id="decision-2cb62315ad91"></a><code>正常调用/生成 · get_activation_epilogue(activation, element_output, elements_per_access, element_accumulator, element_compute)</code> | <code>Exception；epilogue.LinearCombination；epilogue.LinearCombinationGeneric</code> |
| <a id="decision-899cc45f6826"></a><code>正常调用/生成 · make_unrolled_kernel(block_size, algorithm_name, unroll_factor, numba_dtype)</code> | <code>'\n '.join；range；coop.warp.sum；coop.warp.reduce；exec</code> |
| <a id="decision-cd0a4b22c112"></a><code>误归的 CuPy 名字 · cp.array</code> | <code>d_input = cp.array(&#91;-5, 0, 2, -3, 2, 4, 0, -1, 2, 8&#93;, dtype="int32")</code> <br> <code>d_input = cp.array(&#91;1, 2, 3, 4, 5&#93;, dtype="int32")</code> |
| <a id="decision-08b73568e20c"></a><code>误归的 CuPy 名字 · cp.asarray</code> | <code>ary1 = cp.asarray(&#91;0, 1, 2&#93;, dtype="int32")</code> <br> <code>ary1 = cp.asarray(&#91;0, 1, 2&#93;, dtype="int64")</code> <br> <code>ary2 = cp.asarray(&#91;0, 1&#93;, dtype="int64")</code> <br> <code>ary2 = cp.asarray(&#91;3, 4, 5&#93;, dtype="int32")</code> <br> <code>ary3 = cp.asarray(&#91;0, 1, 2&#93;, dtype="int64")</code> <br> <code>d_values2 = cp.asarray(&#91;1, 2, 3, 4, 5&#93;, dtype="int32")</code> <br> <code>d_values2 = cp.asarray(&#91;100, 200, 300, 400, 500&#93;, dtype="int32")</code> |
| <a id="decision-5ca336fb858f"></a><code>误归的 CuPy 名字 · cp.asarray</code> | <code>indices = cp.asarray(&#91;2, 0, 4, 1, 3, 5&#93;, dtype="int32")</code> <br> <code>indices = cp.asarray(&#91;2, 0, 4, 1&#93;, dtype="int32")</code> <br> <code>indices = cp.asarray(&#91;2, 0, 4&#93;, dtype="int32")</code> <br> <code>indices1 = cp.asarray(&#91;0, 2, 1&#93;, dtype="int32")</code> <br> <code>indices1 = cp.asarray(&#91;4, 1, 3, 0&#93;, dtype="int32")</code> <br> <code>indices2 = cp.asarray(&#91;1, 0, 2&#93;, dtype="int32")</code> <br> <code>indices2 = cp.asarray(&#91;2, 4, 0, 1&#93;, dtype="int32")</code> |
| <a id="decision-5efb6b8f7aa2"></a><code>误归的 CuPy 名字 · cp.asarray</code> | <code>indices3 = cp.asarray(&#91;0, 2, 1&#93;, dtype="int64")</code> <br> <code>values = cp.asarray(&#91;10, 20, 30, 40, 50, 60, 70&#93;, dtype="int32")</code> <br> <code>values2 = cp.asarray(&#91;100, 200, 300&#93;, dtype="int32")</code> <br> <code>values3 = cp.asarray(&#91;10, 20, 30, 40, 50&#93;, dtype="int64")</code> <br> <code>〈x〉 = cp.asarray(&#91;10, 20, 30, 40, 50&#93;, dtype="int32")；x 取 d_values1、values、values1</code> |
| <a id="decision-c66d0cd75f68"></a><code>误归的 CuPy 名字 · cp.empty</code> | <code>d_histogram = cp.empty(num_levels - 1, dtype="int32")</code> <br> <code>d_out = cp.empty(1, dtype="int64")</code> <br> <code>d_output = cp.empty(1, dtype="int32")</code> |
| <a id="decision-f8b7135daa58"></a><code>误归的 CuPy 名字 · cp.empty_like</code> | <code>d_output = cp.empty_like(d_input, dtype="int32")</code> |
| <a id="decision-8c1859107777"></a><code>误归的 CuPy 名字 · cp.zeros</code> | <code>cp.zeros(1, dtype="int32"),</code> <br> <code>cp.zeros(1, dtype="int64"),</code> <br> <code>cp.zeros(3, dtype="int32"),</code> <br> <code>cp.zeros(3, dtype="int64"),</code> <br> <code>cp.zeros(5, dtype="int64"),</code> <br> <code>d_histogram = cp.zeros(num_levels - 1, dtype="int32")</code> <br> <code>h_offsets = cp.zeros(n_segments + 1, dtype="int64")</code> |

固定源码示例。[cp_async_bulk_tensor.pass.cpp L197-L209](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/barrier/cp_async_bulk_tensor.pass.cpp#L197-L209) · [pipeline_arrive_on.pass.cpp L174-L174](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/pipeline/pipeline_arrive_on.pass.cpp#L174-L174)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-a11f6ffc34c5"></a><code>作用域和接口 · ASSERT_EQ</code> | <code>(cudaGetLastError(), cudaSuccess)</code> <br> <code>(global_value.sync_to_host(), 0.1f)</code> <br> <code>(global_value.sync_to_host(), 1.2f)</code> <br> <code>(global_value.sync_to_host(), 2.3f)</code> <br> <code>(global_value.sync_to_host(), 3.4f)</code> <br> <code>(h_result_tensor(i), h_out_tensor(i))</code> <br> <code>(result, cudaSuccess)</code> |
| <a id="decision-14560f666336"></a><code>作用域和接口 · ASSERT_EQ</code> | <code>(status, cutlass::Status::kSuccess)</code> |
| <a id="decision-979c6b405797"></a><code>作用域和接口 · EXPECT_FALSE</code> | <code>(test_evenly_divides(a , a1))</code> <br> <code>(test_evenly_divides(a , a2))</code> <br> <code>(test_evenly_divides(a , a3))</code> <br> <code>(test_evenly_divides(a, b))</code> <br> <code>(test_evenly_divides(a0, a1))</code> <br> <code>(test_evenly_divides(a0, a2))</code> <br> <code>(test_evenly_divides(a0, a3))</code> |
| <a id="decision-5563fc551e9b"></a><code>作用域和接口 · EXPECT_FALSE</code> | <code>(test_evenly_divides(a0, b ))</code> <br> <code>(test_evenly_divides(a1, a0))</code> <br> <code>(test_evenly_divides(a2, a3))</code> <br> <code>(test_evenly_divides(b , a0))</code> <br> <code>(test_evenly_divides(c , a0))</code> <br> <code>(test_evenly_divides(c , a2))</code> <br> <code>(test_evenly_divides(c , a3))</code> |
| <a id="decision-162db7ed568e"></a><code>作用域和接口 · EXPECT_FALSE</code> | <code>(test_evenly_divides(c, a))</code> |
| <a id="decision-804f0f9feea9"></a><code>作用域和接口 · EXPECT_GT</code> | <code>(cutlass::reference::host::TensorNorm(〈x〉()), 0)；x 取 underlying_testbed.tensor_A.host_view、underlying_testbed.tensor_B.host_view、underlying_testbed.tensor_C.host_view、underlying_testbed.tensor_D.host_view</code> |
| <a id="decision-9a93a126b4b6"></a><code>作用域和接口 · EXPECT_LT</code> | <code>(std::abs(rel_error), tolerance)</code> <br> <code>(std::abs(rel_error), tolerance_override)</code> |
| <a id="decision-3b52a09f1b78"></a><code>作用域和接口 · cudaLaunchKernelExC</code> | <code>(&amp;config, (const void*) test_kernel, pargs)</code> <br> <code>(&amp;launch_config, (const void*) test_kernel, args)</code> |
| <a id="decision-f083f22d2398"></a><code>作用域和接口 · nvrtcCreateProgram</code> | <code>(&amp;prog, testCu.c_str(), "test.cu", 0, nullptr, nullptr)</code> |
| <a id="decision-082b10e7742a"></a><code>函数返回 · get_summary_stats(summary, skip_avg)</code> | <code>stats</code> |
| <a id="decision-a4853d82bff4"></a><code>函数返回 · struct_getitem(struct_val, idx)</code> | <code>None；error_impl；namespace&#91;'impl'&#93;</code> |
| <a id="decision-4a70c007e8c2"></a><code>正常调用/生成 · _make_input_deref_op(self)</code> | <code>self._underlying.get_input_deref_op；ValueError；self._get_compiled_op；self._make_input_deref_symbol；make_variable_declaration；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {child_op.name}(void* state, void* result);\n extern "C" __device__ void {compiled_op.name}(void* input, void* output);\n\n extern "C" __device__ void {symbol}(void* state, void* result) {{\n {temp_decl}\n {child_op.name}(state, &amp;temp);\n {compiled_op.name}(&amp;temp, result);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-018a13008a32"></a><code>正常调用/生成 · _make_output_deref_op(self)</code> | <code>self._underlying.get_output_deref_op；ValueError；self._get_compiled_op；self._make_output_deref_symbol；make_variable_declaration；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {child_op.name}(void* state, void* value);\n extern "C" __device__ void {compiled_op.name}(void* input, void* output);\n\n extern "C" __device__ void {symbol}(void* state, void* value) {{\n {temp_decl}\n {compiled_op.name}(value, &amp;temp);\n {child_op.name}(state, &amp;temp);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-0fbaa7c3350f"></a><code>正常调用/生成 · _transform_function_ast(func, state_names)</code> | <code>inspect.getsource；ValueError；textwrap.dedent；ast.parse；_AddStateParameters；transformer.visit；ast.fix_missing_locations；func.__globals__.copy；zip；exec；compile</code> |
| <a id="decision-870956d5e227"></a><code>正常调用/生成 · call(self)</code> | <code>self.dag_ir.nodes_topological_order；self.dag_ir.out_degree；multi_parent_nodes.append；self.dag_ir.has_node；self.dag_ir.get_users；reachable_nodes.append；set；self.dag_ir.all_reachable_nodes；set.intersection；len；topo_order.index；set.union(*reachable_nodes).difference；set.union；node_to_fuse.add；all_input_nodes.append；self.dag_ir.get_all_inputs；all_output_nodes.append；self.dag_ir._graph.subgraph；DAGIR；deepcopy；self.dag_ir.get_node_meta；subgraph.add_node；subgraph.add_edge；self.dag_ir.get_edge_weight；TopoVisitorNode；self.dag_ir.add_node；enumerate；self.dag_ir.add_edge；self.dag_ir.replace_all_uses_with；node_to_fuse.remove；self.dag_ir.remove_node；NotImplementedError</code> |
| <a id="decision-03fd6ce1e465"></a><code>正常调用/生成 · call(self)</code> | <code>self.dag_ir.nodes_topological_order；self.dag_ir.out_degree；multi_parent_nodes.append；self.dag_ir.has_node；self.dag_ir.get_users；reachable_nodes.append；set；self.dag_ir.all_reachable_nodes；set.intersection；set.union(*reachable_nodes).difference；set.union；len；topo_order.index；potential_output_nodes.append；RuntimeError；self.dag_ir.get_all_inputs；node_to_fuse.remove；node_to_fuse.add；all_input_nodes.append；all_output_nodes.append；self.dag_ir._graph.subgraph；DAGIR；deepcopy；self.dag_ir.get_node_meta；subgraph.add_node；subgraph.add_edge；self.dag_ir.get_edge_weight；TopoVisitorNode；self.dag_ir.add_node；enumerate；self.dag_ir.add_edge；self.dag_ir.replace_all_uses_with；self.dag_ir.remove_node</code> |
| <a id="decision-6ffde58f26a2"></a><code>正常调用/生成 · sync(self)</code> | <code>hasattr；getattr；cuda.cuMemcpyDtoH；RuntimeError；str</code> |
| <a id="decision-591e50619c56"></a><code>正常调用/生成 · trace(fn, example_tensors)</code> | <code>callable；setattr；staticmethod；EpilogueFunctor；epilogue_functor.trace；NotImplementedError</code> <br> <code>callable；setattr；staticmethod；EpilogueFunctor；epilogue_functor.trace；isinstance；NotImplementedError</code> |
| <a id="decision-9726c294b088"></a><code>误归的 CuPy 名字 · cp.testing.assert_allclose</code> | <code>cp.testing.assert_allclose(result&#91;"second"&#93;, expected_second, rtol=1e-6)</code> |
| <a id="decision-cc73afef7f03"></a><code>误归的 CuPy 名字 · cp.testing.assert_array_equal</code> | <code>cp.testing.assert_array_equal(result&#91;"first"&#93;, expected_first)</code> <br> <code>cp.testing.assert_array_equal(result&#91;"third"&#93;, expected_third)</code> |

固定源码示例。[prepare-execution-summary.py L218-L230](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/.github/actions/workflow-results/prepare-execution-summary.py#L218-L230) · [native_hierarchy_queries.pass.cpp L114-L114](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/hierarchy/block_level/native_hierarchy_queries.pass.cpp#L114-L114)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-f1dde5dafb6c"></a><code>作用域和接口 · __atomic_cas_128b_unsupported_before_SM_90</code> | <code>extern "C" _CCCL_DEVICE void __atomic_cas_128b_unsupported_before_SM_90()</code> |
| <a id="decision-0f5339062e5d"></a><code>作用域和接口 · __atomic_exchange_128b_unsupported_before_SM_90</code> | <code>extern "C" _CCCL_DEVICE void __atomic_exchange_128b_unsupported_before_SM_90()</code> |
| <a id="decision-bd9fea369ac3"></a><code>作用域和接口 · __atomic_ldst_128b_unsupported_before_SM_70</code> | <code>extern "C" _CCCL_DEVICE void __atomic_ldst_128b_unsupported_before_SM_70()</code> |
| <a id="decision-8f7f50131bdd"></a><code>作用域和接口 · cuda::device_attributes::compute_capability_major</code> | <code>(__dev_id)</code> |
| <a id="decision-27eb094527b9"></a><code>正常调用/生成 · __init__(self, operation, graph)</code> | <code>FusionCallbacks；Sm100CollectiveEpilogue；fusion_callbacks.dag_ir.get_node_meta</code> |
| <a id="decision-1fc996af2413"></a><code>正常调用/生成 · schedule(self)</code> | <code>self.get_callable；self.add_edge；type；list；nx.topological_sort</code> |
| <a id="decision-99ef2ad37b21"></a><code>正常调用/生成 · sm100_epilogue_smem_size(self, tile_description)</code> | <code>self.sm100_epilogue_tile；self.sm90_or_sm100_epilogue_smem_size</code> |
| <a id="decision-e89c16b27278"></a><code>正常调用/生成 · sm80_set_argument_type(self)</code> | <code>self.dag_ir.nodes_topological_order</code> |
| <a id="decision-6a019c086764"></a><code>正常调用/生成 · sm90_epilogue_smem_size(self, tile_description)</code> | <code>self.sm90_epilogue_tile；self.dag_ir.nodes_topological_order；self.dag_ir.get_node_meta；meta.underlying_impl.get_smem_size；isinstance；self.get_dag_smem_type；self.get_evt_smem_type；self.dag_ir.get_all_inputs；product；tensors.append；self.get_struct_size</code> <br> <code>self.sm90_epilogue_tile；self.sm90_or_sm100_epilogue_smem_size</code> |
| <a id="decision-de2925f36266"></a><code>正常调用/生成 · sm90_or_sm100_epilogue_smem_size(self, tile_description)</code> | <code>self.dag_ir.nodes_topological_order；self.dag_ir.get_node_meta；meta.underlying_impl.get_smem_size；isinstance；self.get_dag_smem_type；self.get_evt_smem_type；self.dag_ir.get_all_inputs；product；tensors.append；self.get_struct_size</code> |

固定源码示例。[header.h L63-L63](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/codegen/generators/header.h#L63-L63) · [header.h L64-L64](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/codegen/generators/header.h#L64-L64)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d6407a882220"></a><code>作用域和接口 · __atomic_always_lock_free</code> | <code>(__VA_ARGS__)</code> |
| <a id="decision-b22736845f77"></a><code>作用域和接口 · __atomic_notify_all</code> | <code>(&amp;__a, _Sco{})</code> |
| <a id="decision-37383e4be22b"></a><code>作用域和接口 · __atomic_notify_one</code> | <code>(&amp;__a, _Sco{})</code> |
| <a id="decision-47fd681dbc49"></a><code>作用域和接口 · __atomic_wait</code> | <code>(&amp;__a, __v, __m, _Sco{})</code> |
| <a id="decision-6a4f606f56fa"></a><code>作用域和接口 · atomicExch</code> | <code>(result, 1)</code> |
| <a id="decision-2dcc25bef597"></a><code>作用域和接口 · atomicInc</code> | <code>(&amp;counter-&gt;finished_block_cnt, gridDim.x - 1)</code> |
| <a id="decision-f4084fcab329"></a><code>作用域和接口 · atomicMax</code> | <code>(&amp;error(0), block_max&#91;0&#93;)</code> |
| <a id="decision-bc8a2f5b7070"></a><code>作用域和接口 · atomicMin</code> | <code>(&amp;temp_storage.block_result, index)</code> <br> <code>(found_pos_ptr, temp_storage.block_result)</code> |
| <a id="decision-718d5c525989"></a><code>作用域和接口 · atomicOr</code> | <code>(&amp;d_correctness_flags&#91;uint_index&#93;, bit_flag)</code> <br> <code>(&amp;d_flags&#91;uint_index&#93;, bit_flag)</code> <br> <code>(p_match_mask, lane_mask)</code> |
| <a id="decision-e77321cadf4d"></a><code>作用域和接口 · atomic_i</code> | <code>(*i)</code> <br> <code>cuda::atomic_ref atomic_i(*i)</code> |
| <a id="decision-d503489c853a"></a><code>作用域和接口 · cublasSetStream</code> | <code>(get_cublas_handle(), s)</code> |
| <a id="decision-f193cfc20744"></a><code>作用域和接口 · cuda::__call_or</code> | <code>(::cuda::get_stream, invalid_stream, str)</code> <br> <code>(::cuda::get_stream, invalid_stream, stream)</code> |
| <a id="decision-1acd8b0d8c89"></a><code>作用域和接口 · cuda::memory_pool_attributes::release_threshold</code> | <code>(__pool)</code> |
| <a id="decision-2c6787bbe6fd"></a><code>作用域和接口 · cuda::std::__atomic_impl</code> | <code>&lt;_Tp, _Sco&gt;(__d)</code> |
| <a id="decision-45f9950ad4ec"></a><code>作用域和接口 · cuda::std::__atomic_ref_impl</code> | <code>&lt;_Tp, _Sco&gt;(__ref)</code> |
| <a id="decision-eddfb18baacc"></a><code>作用域和接口 · cudaLaunchKernelExC</code> | <code>(&amp;cluster_launch_config.launch_config, kernel, kernel_params)</code> |
| <a id="decision-baccc585cfef"></a><code>作用域和接口 · cudaMallocAsync</code> | <code>(&amp;ptr, 33 &lt;&lt; 20, get, stream)</code> |
| <a id="decision-f5303dcf3881"></a><code>函数返回 · gen_func(func_name, arg_lists, code_body, only_declare, with_cudaStream)</code> | <code>code</code> |
| <a id="decision-dcb463042c6c"></a><code>枚举的实际选择值 · DecompositionMode</code> | <code>Heuristic, DataParallel, SplitK, StreamK</code> |

固定源码示例。[agent_find.cuh L127-L127](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/agent/agent_find.cuh#L127-L127) · [agent_find.cuh L202-L202](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/agent/agent_find.cuh#L202-L202)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-2b4e53727159"></a><code>PTX 源形式 · shfl.sync.bfly.b32</code> | <code>"shfl.sync.bfly.b32 %0&#124;p, %2, %3, %4, %5; \n\t\t" "selp.s32 %1, 1, 0, p; \n\t" "}" : "=r"(__ret), "=r"(__pred1)</code> |
| <a id="decision-13e8d08b2a3c"></a><code>PTX 源形式 · shfl.sync.down.b32</code> | <code>"shfl.sync.down.b32 %0&#124;p, %2, %3, %4, %5; \n\t\t" "selp.s32 %1, 1, 0, p; \n\t" "}" : "=r"(__ret), "=r"(__pred1)</code> |
| <a id="decision-e57e9190b593"></a><code>PTX 源形式 · shfl.sync.idx.b32</code> | <code>"shfl.sync.idx.b32 %0&#124;p, %2, %3, %4, %5; \n\t\t" "selp.s32 %1, 1, 0, p; \n\t" "}" : "=r"(__ret), "=r"(__pred1)</code> |
| <a id="decision-63986479b85a"></a><code>PTX 源形式 · shfl.sync.up.b32</code> | <code>"shfl.sync.up.b32 %0&#124;p, %2, %3, %4, %5; \n\t\t" "selp.s32 %1, 1, 0, p; \n\t" "}" : "=r"(__ret), "=r"(__pred1)</code> |
| <a id="decision-d217ce25a484"></a><code>Python API 输入 · compiler.nvrtc</code> | <code>compiler.nvrtc()</code> |
| <a id="decision-36bbe550bef4"></a><code>Python API 输入 · cp.cuda.runtime.deviceSynchronize</code> | <code>cp.cuda.runtime.deviceSynchronize()</code> |
| <a id="decision-709a3fed9c64"></a><code>Python API 输入 · cuda.synchronize</code> | <code>cuda.synchronize()</code> |
| <a id="decision-c6b88909271f"></a><code>Python API 输入 · cudart.cudaDeviceSynchronize</code> | <code>cudart.cudaDeviceSynchronize()</code> |
| <a id="decision-226d98371970"></a><code>Python API 输入 · cutlass.get_memory_pool</code> | <code>cutlass.get_memory_pool()</code> |
| <a id="decision-7b854a347749"></a><code>Python API 输入 · cutlass.initialize_cuda_context</code> | <code>cutlass.initialize_cuda_context()</code> |
| <a id="decision-e476713cc251"></a><code>Python API 输入 · cutlass.nvcc_version</code> | <code>cutlass.nvcc_version()</code> |
| <a id="decision-13ec96f0d098"></a><code>Python API 输入 · cutlass_cppgen.get_memory_pool</code> | <code>cutlass_cppgen.get_memory_pool()</code> |
| <a id="decision-4ea2384eff13"></a><code>Python API 输入 · cutlass_cppgen.initialize_cuda_context</code> | <code>cutlass_cppgen.initialize_cuda_context()</code> |
| <a id="decision-c1fe2c26a20d"></a><code>Python API 输入 · cutlass_cppgen.nvcc_version</code> | <code>cutlass_cppgen.nvcc_version()</code> |
| <a id="decision-81323780acec"></a><code>Python API 输入 · cutlass_library.generator.define_parser</code> | <code>cutlass_library.generator.define_parser()</code> |
| <a id="decision-76fb55fb1317"></a><code>Python API 输入 · self.gen_CUTLASS_irrelevant_API</code> | <code>self.gen_CUTLASS_irrelevant_API()</code> |
| <a id="decision-bfeedccd2cd1"></a><code>Python API 输入 · self.gen_default_b2b_gemm.gen_code</code> | <code>self.gen_default_b2b_gemm.gen_code()</code> |
| <a id="decision-b87bf5eeb5ea"></a><code>Python API 输入 · torch.cuda.empty_cache</code> | <code>torch.cuda.empty_cache()</code> |
| <a id="decision-075b34b95ced"></a><code>Python API 输入 · torch.cuda.is_available</code> | <code>torch.cuda.is_available()</code> |
| <a id="decision-ac0938c3247f"></a><code>Python API 输入 · torch.cuda.synchronize</code> | <code>torch.cuda.synchronize()</code> |
| <a id="decision-60dc289a083c"></a><code>作用域和接口 · EXPECT_FALSE</code> | <code>(ptr_host&#91;i&#93;)</code> <br> <code>(weakly_congruent(a0, a ))</code> <br> <code>(weakly_congruent(a0, a1))</code> <br> <code>(weakly_congruent(a0, a2))</code> <br> <code>(weakly_congruent(a0, b ))</code> <br> <code>(weakly_congruent(a0, b3))</code> <br> <code>(weakly_congruent(a2, a1))</code> |
| <a id="decision-440d4f085061"></a><code>作用域和接口 · EXPECT_FALSE</code> | <code>(weakly_congruent(a2, b0))</code> <br> <code>(weakly_congruent(b0, a ))</code> <br> <code>(weakly_congruent(b0, b ))</code> <br> <code>(weakly_congruent(b0, b1))</code> |
| <a id="decision-8ee6d306dd0d"></a><code>作用域和接口 · EXPECT_GT</code> | <code>(cutlass::reference::host::TensorNorm(〈x〉()), 0)；x 取 abs_max_Aux.host_view、abs_max_D.host_view、bias.host_view、destination.host_view、destination_reference.host_view、impl_.collective_epilogue.reference_D.host_view、impl_.collective_epilogue.tensor_D.host_view、impl_.collective_mma_inputs.tensor_A.host_view、impl_.collective_mma_inputs.tensor_B.host_view、matrix_C_computed.host_view、matrix_C_reference.host_view、reference_Aux.host_view、reference_D.host_view、reference_dbias.host_view、tensor_A.host_view、tensor_Aux.host_view、tensor_B.host_view、tensor_C.host_view、tensor_D.host_view、tensor_D1.host_view、tensor_D2.host_view、tensor_Reduction.host_view、tensor_SFA.host_view、tensor_SFB.host_view、tensor_T.host_view、tensor_T_ref.host_view、tensor_Y.host_view、tensor_Y_ref.host_view、tensor_Z.host_view、tensor_Z_ref.host_view</code> |
| <a id="decision-e105f2d19031"></a><code>作用域和接口 · EXPECT_GT</code> | <code>(cutlass::reference::host::TensorNorm(〈x〉), 0)；x 取 view_A、view_B、view_C、view_D、view_Ref</code> <br> <code>(cutlass::reference::host::TensorNorm(〈x〉&#91;batch&#93;.host_view()), 0)；x 取 references_Aux、references_D、tensors_A、tensors_Aux、tensors_B、tensors_C、tensors_D、tensors_SFA、tensors_SFB</code> |
| <a id="decision-c4b6fd3b3daa"></a><code>作用域和接口 · EXPECT_LT</code> | <code>(norm_diff, 0.1f)</code> <br> <code>(result(i-1), result(i))</code> |
| <a id="decision-2cf0a618d44d"></a><code>作用域和接口 · __GLIBC_PREREQ</code> | <code>(major, minor)</code> |
| <a id="decision-9cc8c1b39baa"></a><code>作用域和接口 · __NV_STD_MAX</code> | <code>(__NV_STD_MIN(idx&#91;i&#93;, max.idx&#91;i&#93;), min.idx&#91;i&#93;)</code> |
| <a id="decision-2b76fc543629"></a><code>作用域和接口 · __THRUST_DEFINE_IS_CALL_POSSIBLE</code> | <code>(trait_name, member_function_name)</code> |
| <a id="decision-ba53be933e9d"></a><code>作用域和接口 · __ballot_sync</code> | <code>(member_mask, (pred_key != inclusive_output.key))</code> <br> <code>(member_mask, flag)</code> <br> <code>(want_mask, (value_j &amp; LOOKBACK_GLOBAL_MASK) == 0)</code> |
| <a id="decision-a863a4dbb155"></a><code>作用域和接口 · cuDeviceGetAttribute</code> | <code>(&amp;sm_count, ::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device)</code> |
| <a id="decision-5e7069965277"></a><code>作用域和接口 · cublasCreate</code> | <code>(&amp;cublas_handle&#91;d&#93;)</code> |
| <a id="decision-39393843ec2b"></a><code>作用域和接口 · cublasDgemm</code> | <code>(handle, transA, transB, m, n, k, alpha, A, ldA, B, ldB, beta, C, ldC)</code> |
| <a id="decision-864138509ff5"></a><code>作用域和接口 · cublasSgemm</code> | <code>(handle, transA, transB, m, n, k, alpha, A, ldA, B, ldB, beta, C, ldC)</code> |
| <a id="decision-53182f4b19ee"></a><code>作用域和接口 · cuda::device_attributes::host_memory_pools_supported</code> | <code>(cuda::device_ref{0})</code> |
| <a id="decision-c4ddf4a320ce"></a><code>作用域和接口 · cuda::device_attributes::host_numa_memory_pools_supported</code> | <code>(cuda::device_ref{0})</code> |
| <a id="decision-bbad8d94030b"></a><code>作用域和接口 · cuda::device_attributes::memory_pools_supported</code> | <code>(__device)</code> |
| <a id="decision-f42267ca22d3"></a><code>作用域和接口 · cuda::execution::__get_requirements</code> | <code>(cuda::execution::require(cuda::execution::determinism::not_guaranteed))</code> <br> <code>(cuda::execution::require(cuda::execution::determinism::run_to_run))</code> <br> <code>(cuda::execution::require(cuda::execution::output_ordering::〈x〉))；x 取 sorted、unsorted</code> |
| <a id="decision-d06b0e4f058b"></a><code>作用域和接口 · cuda::execution::determinism::__get_determinism</code> | <code>(cuda::execution::__get_requirements( cuda::execution::require(cuda::execution::determinism::〈x〉)))；x 取 not_guaranteed、run_to_run</code> |
| <a id="decision-aa42f6246add"></a><code>作用域和接口 · cuda::execution::output_ordering::__get_output_ordering</code> | <code>(cuda::execution::__get_requirements(cuda::execution::require(cuda::execution::output_ordering::〈x〉)))；x 取 sorted、unsorted</code> |
| <a id="decision-5e9109199ff2"></a><code>作用域和接口 · cuda::mr::__is_device_accessible</code> | <code>::cuda::mr::__is_device_accessible&lt;_Properties...&gt;&gt;()</code> |
| <a id="decision-fab5ce86e96d"></a><code>作用域和接口 · cuda::mr::any_resource</code> | <code>&lt;cuda::mr::device_accessible, other_property&gt;(cuda::device_default_memory_pool(cuda::device_ref{0}))</code> <br> <code>&lt;cuda::mr::device_accessible&gt;(mr)</code> |
| <a id="decision-78002b5455ef"></a><code>作用域和接口 · cudaLaunchKernelExC</code> | <code>(&amp;launch_config, kernel, kernel_params)</code> <br> <code>(config, (const void*) kernel, pArgs)</code> |
| <a id="decision-97282feda601"></a><code>作用域和接口 · cudnnCreate</code> | <code>(&amp;handle)</code> |
| <a id="decision-90d07c2e3466"></a><code>作用域和接口 · cudnnCreateConvolutionDescriptor</code> | <code>(&amp;conv_desc)</code> |
| <a id="decision-cf4e1fec6c33"></a><code>作用域和接口 · cudnnCreateFilterDescriptor</code> | <code>(&amp;filter_desc)</code> |
| <a id="decision-a948eeeacccd"></a><code>作用域和接口 · cudnnDestroy</code> | <code>(handle)</code> |
| <a id="decision-3b42d7a50136"></a><code>作用域和接口 · cudnnSetConvolutionGroupCount</code> | <code>(conv_desc, configuration.problem_size.groups)</code> |
| <a id="decision-9e321b2aa9a6"></a><code>作用域和接口 · cudnnSetConvolutionMathType</code> | <code>(conv_desc, math_type)</code> |
| <a id="decision-2dfc5b4e9662"></a><code>作用域和接口 · nvJitLinkComplete</code> | <code>(context.jit.handle)</code> |
| <a id="decision-ea9520605be8"></a><code>作用域和接口 · nvJitLinkCreate</code> | <code>(&amp;handle, numOpts, opts)</code> |
| <a id="decision-964be592a825"></a><code>作用域和接口 · nvJitLinkDestroy</code> | <code>(&amp;handle)</code> |
| <a id="decision-fe0b006b21f0"></a><code>作用域和接口 · nvJitLinkGetLinkedCubinSize</code> | <code>(context.jit.handle, &amp;link_result.size)</code> |
| <a id="decision-83f4511c7246"></a><code>作用域和接口 · nvrtcDestroyProgram</code> | <code>(&amp;prog)</code> |
| <a id="decision-d287f06beb97"></a><code>作用域和接口 · nvrtcGetCUBIN</code> | <code>(prog, code.data())</code> |
| <a id="decision-65149979b679"></a><code>作用域和接口 · nvrtcGetCUBINSize</code> | <code>(prog, &amp;codeSize)</code> |
| <a id="decision-c30f6ed0d848"></a><code>作用域和接口 · nvrtcGetPTX</code> | <code>(prog, code.data())</code> |
| <a id="decision-b180196b4c9a"></a><code>作用域和接口 · nvrtcGetPTXSize</code> | <code>(prog, &amp;codeSize)</code> |
| <a id="decision-c5484b8f1a66"></a><code>作用域和接口 · nvrtcGetProgramLog</code> | <code>(prog, log.get())</code> |
| <a id="decision-55636113c629"></a><code>作用域和接口 · nvrtcGetProgramLogSize</code> | <code>(prog, &amp;log_size)</code> |
| <a id="decision-ea0480295810"></a><code>作用域和接口 · thrust::detail::is_call_possible_detail::void_exp_result</code> | <code>&lt;T&gt;()</code> |
| <a id="decision-74df7ebe11dc"></a><code>函数返回 · __enter__(self)</code> | <code>self</code> |
| <a id="decision-a1a26cc753db"></a><code>函数返回 · _clone_with_pointer(self, pointer_value)</code> | <code>clone</code> |
| <a id="decision-b74b4d39fdd6"></a><code>函数返回 · _detect_device_array_closures(func)</code> | <code>state_arrays</code> |
| <a id="decision-96a5c1948545"></a><code>函数返回 · _detect_device_array_globals(func)</code> | <code>state_arrays</code> |
| <a id="decision-8fc137fb1c9e"></a><code>函数返回 · _extract_state(func)</code> | <code>(state_names, state_arrays)</code> |
| <a id="decision-efabdad25179"></a><code>函数返回 · _get_arrays(d_in_keys, d_out_keys, d_in_values, d_out_values)</code> | <code>(d_in_keys_array, d_out_keys_array, d_in_values_array, d_out_values_array)</code> |
| <a id="decision-d9562a2da6c9"></a><code>函数返回 · _get_node_label(self, node)</code> | <code>label</code> |
| <a id="decision-175ae0028615"></a><code>函数返回 · _get_node_style(self, node)</code> | <code>template</code> |
| <a id="decision-cb0f76c5c76a"></a><code>函数返回 · _to_dot(self, graph, name)</code> | <code>dot_graph</code> |
| <a id="decision-bd2a7e696c19"></a><code>函数返回 · _unpack_state_arrays(context, builder, packed_ptr, type_info_pairs)</code> | <code>result</code> |
| <a id="decision-d5fedae8e103"></a><code>函数返回 · add_imm(self, value)</code> | <code>name</code> |
| <a id="decision-cc8acfdc38e3"></a><code>函数返回 · append_word(word)</code> | <code>code</code> |
| <a id="decision-7eb92642a39e"></a><code>函数返回 · argument_type(self)</code> | <code>_Argument</code> |
| <a id="decision-e0831c212d5c"></a><code>函数返回 · cacher()</code> | <code>out；func(*args, **kwargs)</code> |
| <a id="decision-0a4e72a1d318"></a><code>函数返回 · children(self)</code> | <code>()</code> |
| <a id="decision-fa4d338f397e"></a><code>函数返回 · create_memory_pool(init_pool_size, max_pool_size)</code> | <code>memory_pool；None</code> |
| <a id="decision-8aa35f0dc7e2"></a><code>函数返回 · disk_cache(func)</code> | <code>cacher</code> |
| <a id="decision-cd95d2188ebb"></a><code>函数返回 · emit(self)</code> | <code>(callback_name, callback_decl)</code> |
| <a id="decision-a10dfe489d6c"></a><code>函数返回 · emit_evt(self, node)</code> | <code>''；evt_tmp</code> |
| <a id="decision-ef691c328490"></a><code>函数返回 · export_template_args(args)</code> | <code>code_gen</code> |
| <a id="decision-e2431ba15ea6"></a><code>函数返回 · extended_name(self)</code> | <code>extended_name</code> |
| <a id="decision-ead7ae67332e"></a><code>函数返回 · extract_jobs(workflow)</code> | <code>jobs</code> |
| <a id="decision-b94e74404719"></a><code>函数返回 · filtered_param(params, name_and_value_pair, keep_)</code> | <code>(rtn_template_args, specialized_template_arg_str)</code> |
| <a id="decision-2f8071171cd5"></a><code>函数返回 · gen_class(name, codeBody, inheritance_code)</code> | <code>code_gen</code> |
| <a id="decision-33536c2104c7"></a><code>函数返回 · gen_declare_template_struct(name)</code> | <code>code</code> |
| <a id="decision-3ad1b7b61289"></a><code>函数返回 · gen_expression(type, lval, rval)</code> | <code>code_gen</code> |
| <a id="decision-662875243125"></a><code>函数返回 · gen_namespace(namespace, codeBody)</code> | <code>code_gen</code> |
| <a id="decision-782500ad439d"></a><code>函数返回 · gen_struct(name, codeBody, specialized)</code> | <code>code_gen</code> |
| <a id="decision-8efd455132a4"></a><code>函数返回 · gen_template_arg(arg_type, arg_name, default_val)</code> | <code>code_gen</code> |
| <a id="decision-a7dc83499d42"></a><code>函数返回 · gen_template_args(args, set_default)</code> | <code>code_gen</code> |
| <a id="decision-fd77cb92f2ea"></a><code>函数返回 · gen_template_class(class_name, args, codeBody, set_default, inheritance_code)</code> | <code>code_gen</code> |
| <a id="decision-c0250d21c055"></a><code>函数返回 · gen_template_head(args, set_default)</code> | <code>code_gen</code> |
| <a id="decision-e97aeeacdc0b"></a><code>函数返回 · gen_template_struct(struct_name, args, codeBody, speicalized, set_default, export_args)</code> | <code>code_gen</code> |
| <a id="decision-441a76b3d3e6"></a><code>函数返回 · get_activations()</code> | <code>_activations</code> |
| <a id="decision-681cf9128037"></a><code>函数返回 · get_smid(typingctx)</code> | <code>(sig, codegen)</code> |
| <a id="decision-bdb2b3c67ef1"></a><code>函数返回 · get_tensor_ptr(self, tensor_name, kwargs, is_output)</code> | <code>0；tensor；int(buffer_or_ptr.ptr)；int(buffer_or_ptr)</code> |
| <a id="decision-9b5b8dcfc822"></a><code>函数返回 · indent_level(code, level)</code> | <code>rtn_code</code> |
| <a id="decision-4a959aeb999c"></a><code>函数返回 · list_2_string(input_list)</code> | <code>rtn_string</code> |
| <a id="decision-096fdd77fb58"></a><code>函数返回 · make_op_adapter(op)</code> | <code>op；_WellKnownOp(op)；to_jit_op_adapter(op)</code> |
| <a id="decision-29d2efe997fc"></a><code>函数返回 · type_descriptor_to_numba(td)</code> | <code>td；types.CPointer(type_descriptor_to_numba(td.pointee))；_convert_type_descriptor_to_numba(td)</code> |
| <a id="decision-c7a9f5d77749"></a><code>函数返回 · typeof_struct(val, c)</code> | <code>numba_type</code> |
| <a id="decision-e7ff4a2d5b97"></a><code>函数返回 · update_summary_entry(entry, job, job_times)</code> | <code>entry</code> |
| <a id="decision-797dd5237129"></a><code>函数返回 · visit_Assign(self, node)</code> | <code>target</code> |
| <a id="decision-0fcaf5dcc526"></a><code>函数返回 · visit_AsyncFunctionDef(self, node)</code> | <code>node</code> |
| <a id="decision-e3c012bdc2da"></a><code>函数返回 · visit_BinOp(self, node)</code> | <code>name</code> |
| <a id="decision-31cb786659e0"></a><code>函数返回 · visit_Constant(self, node)</code> | <code>node.value；name</code> |
| <a id="decision-85107970062c"></a><code>函数返回 · visit_FunctionDef(self, node)</code> | <code>node</code> |
| <a id="decision-69480e9b0fb1"></a><code>枚举的实际选择值 · BlasMode</code> | <code>kGemm, kSymmetric, kHermitian, kTriangular, kInvalid</code> |
| <a id="decision-c7c13e66de91"></a><code>枚举的实际选择值 · ConvKind</code> | <code>kUnknown, kFprop, kDgrad, kWgrad, kInvalid</code> |
| <a id="decision-c895a12a8d61"></a><code>枚举的实际选择值 · ConvModeID</code> | <code>kCrossCorrelation, kConvolution, kInvalid</code> |
| <a id="decision-79c27e828889"></a><code>枚举的实际选择值 · DiagType</code> | <code>kNonUnit, kUnit, kZero, kInvalid</code> |
| <a id="decision-7deff399f342"></a><code>枚举的实际选择值 · DualGemmMode</code> | <code>kGemm, kBatched, kInvalid</code> |
| <a id="decision-16c766403a5b"></a><code>枚举的实际选择值 · FillMode</code> | <code>kFull, kLower, kUpper, kDiagonal, kNone, kInvalid</code> |
| <a id="decision-2abced2033c9"></a><code>枚举的实际选择值 · KernelPrefetchType</code> | <code>TmaPrefetch, Disable</code> |
| <a id="decision-cc0b4facd709"></a><code>枚举的实际选择值 · NumericTypeID</code> | <code>kUnknown, kVoid, kB1, kU2, kU4, kU8, kU16, kU32, kU64, kS2, kS4, kS8, kS16, kS32, kS64, kFE4M3, kFE5M2, kFE2M3, kFE3M2, kFE2M1, kFUE8M0, kFUE4M3, kF8, kF6, kF4, kF16, kBF16, kTF32, kF32, kF64, kCF16, kCBF16, kCF32, kCTF32, kCF64, kCS2, kCS4, kCS8, kCS16, kCS32, kCS64, kCU2, kCU4, kCU8, kCU16, kCU32, kCU64, kInvalid</code> |
| <a id="decision-12179e43b1ae"></a><code>枚举的实际选择值 · Provider</code> | <code>kNone, kCUTLASS, kReferenceHost, kReferenceDevice, kCUBLAS, kCUDNN, kInvalid</code> |
| <a id="decision-87d0b11e5449"></a><code>枚举的实际选择值 · RasterOrder</code> | <code>AlongM, AlongN</code> <br> <code>kAlongN, kAlongM, kHeuristic, kInvalid</code> |
| <a id="decision-e1dcf2f9cb50"></a><code>枚举的实际选择值 · RasterOrderOptions</code> | <code>Heuristic, AlongM, AlongN</code> |
| <a id="decision-52964149d6cc"></a><code>枚举的实际选择值 · ReductionMode</code> | <code>Deterministic, Nondeterministic</code> |
| <a id="decision-ab09d0ae24e0"></a><code>枚举的实际选择值 · RuntimeDatatype</code> | <code>kStatic, kE4M3, kE5M2, kE3M2, kE2M3, kE2M1, kInvalid</code> |
| <a id="decision-73f1cd5d12bb"></a><code>枚举的实际选择值 · ScalarPointerMode</code> | <code>kHost, kDevice, kInvalid</code> |
| <a id="decision-9032bc1a4bf5"></a><code>枚举的实际选择值 · SideMode</code> | <code>kLeft, kRight, kInvalid</code> |
| <a id="decision-64d31b9eeae8"></a><code>枚举的实际选择值 · SplitKMode</code> | <code>kNone, kSerial, kParallel, kParallelSerial, kInvalid</code> |
| <a id="decision-bac5c66543e2"></a><code>枚举的实际选择值 · SymmKind</code> | <code>kUniversal, kInvalid</code> |
| <a id="decision-1b680c4471b9"></a><code>枚举的实际选择值 · TrmmKind</code> | <code>kUniversal, kInvalid</code> |
| <a id="decision-a2aaeb6797d7"></a><code>正常调用/生成 · __init__(self, init_pool_size, max_pool_size)</code> | <code>rmm.mr.PoolMemoryResource；rmm.mr.CudaMemoryResource；rmm.mr.TrackingResourceAdaptor；rmm.mr.set_current_device_resource</code> |
| <a id="decision-6858587f1cfe"></a><code>正常调用/生成 · __init__(self, operation, graph)</code> | <code>FusionCallbacks；CollectiveEpilogue</code> |
| <a id="decision-6714b9784860"></a><code>正常调用/生成 · _cached_compile(func, sig, abi_name)</code> | <code>numba.cuda.compile；functools.lru_cache</code> |
| <a id="decision-fa42b243f64c"></a><code>正常调用/生成 · _create_void_ptr_wrapper(func, name, arg_specs, inner_sig)</code> | <code>cuda_jit(device=True)；cuda_jit；range；len；', '.join；types.void；sanitize_identifier；next；textwrap.dedent；exec；wrapper_func.__globals__.update</code> |
| <a id="decision-0156e727020b"></a><code>正常调用/生成 · _get_compiled_op(self)</code> | <code>self._transform_op.compile</code> |
| <a id="decision-dda223971331"></a><code>正常调用/生成 · _make_advance_op(self)</code> | <code>self._make_advance_symbol；compile_cpp_to_ltoir；Op</code> <br> <code>self._make_advance_symbol；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {symbol}(void*, void*) {{\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-1ce74603e5e8"></a><code>正常调用/生成 · _make_input_deref_op(self)</code> | <code>it.get_input_deref_op；all；self._make_input_deref_symbol；'\n'.join；'\n '.join；zip；dedent(f'\n {CUDA_PREAMBLE}\n\n {externs}\n\n extern "C" __device__ void {symbol}(void* state, void* result) {{\n {calls}\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> <br> <code>self._make_input_deref_symbol；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-588830b02d94"></a><code>正常调用/生成 · _make_input_deref_op(self)</code> | <code>self._underlying.get_input_deref_op；self._make_input_deref_symbol；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {child_op.name}(void* state, void* result);\n\n extern "C" __device__ void {symbol}(void* state, void* result) {{\n {child_op.name}(state, result);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-286ee6a5ac86"></a><code>正常调用/生成 · _make_output_deref_op(self)</code> | <code>it.get_output_deref_op；all；self._make_output_deref_symbol；'\n'.join；'\n '.join；zip；dedent(f'\n {CUDA_PREAMBLE}\n\n {externs}\n\n extern "C" __device__ void {symbol}(void* state, void* value) {{\n {calls}\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> <br> <code>self._make_output_deref_symbol；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-9d0c1748e689"></a><code>正常调用/生成 · _make_output_deref_op(self)</code> | <code>self._underlying.get_output_deref_op；self._make_output_deref_symbol；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {child_op.name}(void* state, void* value);\n\n extern "C" __device__ void {symbol}(void* state, void* value) {{\n {child_op.name}(state, value);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-ed7879368ba5"></a><code>正常调用/生成 · _todevice(host_data)</code> | <code>rmm.DeviceBuffer.to_device；host_data.tobytes；len；device_mem_alloc；cudart.cudaMemcpy；Exception</code> |
| <a id="decision-0e731e1af0de"></a><code>正常调用/生成 · build_summary(jobs, job_times)</code> | <code>update_summary_entry；matrix_job.keys；str；projects.items；project_summary&#91;'tags'&#93;.items；dict；sorted；tag_summary&#91;'values'&#93;.items</code> |
| <a id="decision-7d18b6ec7c35"></a><code>正常调用/生成 · call(self)</code> | <code>self.dag_ir.get_node_meta；self.dag_ir.node_metas_topological_order；node_meta.get_underlying_impl</code> <br> <code>self.dag_ir.nodes_topological_order；self.dag_ir.get_node_meta；isinstance；self.dag_ir.replace_all_uses_with；self.dag_ir.get_all_inputs</code> <br> <code>self.dag_ir.nodes_topological_order；self.dag_ir.get_node_meta；isinstance；self.get_dag_argument_type；self.get_evt_argument_type；self.cc_specific_method(self.set_argument_type)；self.cc_specific_method</code> |
| <a id="decision-01059e6a0211"></a><code>正常调用/生成 · compile(self, input_types, output_type)</code> | <code>_transform_function_ast；_compile_stateful_op</code> <br> <code>compile_op</code> |
| <a id="decision-f8bd744e86c7"></a><code>正常调用/生成 · compile_cpp_to_ltoir(source, arch)</code> | <code>_get_arch_string；_get_include_paths；ProgramOptions；Program；program.compile；functools.lru_cache</code> |
| <a id="decision-fc203c9c3b6f"></a><code>正常调用/生成 · compile_op(op, input_types, output_type)</code> | <code>CachableFunction；_compile_op_impl；tuple</code> |
| <a id="decision-a6eb44a6b9b0"></a><code>正常调用/生成 · device_mem_alloc(size)</code> | <code>rmm.DeviceBuffer；cudart.cudaMalloc；Exception；DevicePtrWrapper</code> |
| <a id="decision-807c91d47031"></a><code>正常调用/生成 · emit(self)</code> | <code>self.collective_epilogue.emit</code> <br> <code>self.dag_ir.node_metas_topological_order；self.emit_node；isinstance；self.emit_dag；self.emit_evt；self.dag_ir.has_node；self.dag_ir.get_all_inputs；self.get_visitor_name</code> |
| <a id="decision-94de85000743"></a><code>正常调用/生成 · emit_dag(self, node)</code> | <code>subgraph.nodes_topological_order；subgraph.in_edges；subgraph.get_edge_weight；sorted；zip；str；subgraph_nodes.index；', '.join；subgraph.get_node_meta；dag_node_strs.append；self.get_visitor_name；',\n'.join</code> |
| <a id="decision-368c3a7669e6"></a><code>正常调用/生成 · emit_node(self, node)</code> | <code>isinstance；node.subgraph.node_metas_topological_order；self.emit_node</code> |
| <a id="decision-91131ce9a897"></a><code>正常调用/生成 · get_dag_argument_type(self, node)</code> | <code>self.dag_ir.get_node_meta；subgraph.nodes_topological_order；subgraph.get_node_meta；len；visitor_factory</code> |
| <a id="decision-be34ca577811"></a><code>正常调用/生成 · get_epilogue_add_bias_or_not(layer_info)</code> | <code>get_epilogue_info</code> |
| <a id="decision-703f999562d9"></a><code>正常调用/生成 · get_epilogue_add_bias_tp(layer_info)</code> | <code>get_epilogue_info</code> |
| <a id="decision-2aa2bef37308"></a><code>正常调用/生成 · get_epilogue_args(layer_info)</code> | <code>get_epilogue_info</code> |
| <a id="decision-d0d62c45ee5b"></a><code>正常调用/生成 · get_epilogue_bias_ldm(layer_info)</code> | <code>get_epilogue_add_bias_tp(layer_info).lower；get_epilogue_add_bias_tp；layer_info&#91;'C_format'&#93;.lower</code> |
| <a id="decision-80d65f8528a7"></a><code>正常调用/生成 · get_epilogue_tp(layer_info)</code> | <code>get_epilogue_info</code> |
| <a id="decision-ac060210f18c"></a><code>正常调用/生成 · get_project_heading(project, project_summary)</code> | <code>get_summary_stats</code> |
| <a id="decision-59cb6238d8d0"></a><code>正常调用/生成 · get_summary_heading(summary, walltime)</code> | <code>get_summary_stats</code> |
| <a id="decision-dd82d1648737"></a><code>正常调用/生成 · get_value_line(value, value_summary, tag_summary)</code> | <code>len；get_summary_stats</code> |
| <a id="decision-ae6d3bcfd5ea"></a><code>正常调用/生成 · main()</code> | <code>argparse.ArgumentParser；parser.add_argument；argparse.FileType；parser.parse_args；json.load；write_workflow_summary</code> |
| <a id="decision-5212ae46ed0f"></a><code>正常调用/生成 · node_metas_topological_order(self)</code> | <code>self.get_node_meta；self.nodes_topological_order</code> |
| <a id="decision-5634b070242b"></a><code>正常调用/生成 · nodes_topological_order(self)</code> | <code>list；nx.lexicographical_topological_sort</code> |
| <a id="decision-7ed5c05b51ad"></a><code>正常调用/生成 · sink(value, sink_buffer)</code> | <code>get_smid；cuda.jit</code> |
| <a id="decision-c08190b7d79a"></a><code>正常调用/生成 · write_project_summary(idx, project, project_summary)</code> | <code>get_project_heading；get_project_summary_body；write_json</code> |
| <a id="decision-3d9504a24d23"></a><code>正常调用/生成 · write_workflow_summary(workflow, job_times)</code> | <code>build_summary；extract_jobs；format_seconds；get_walltime；os.makedirs；write_text；get_summary_heading；enumerate；sorted；summary&#91;'projects'&#93;.items；write_project_summary</code> |

固定源码示例。[require.pass.cpp L17-L18](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/execution/require.pass.cpp#L17-L18) · [require.pass.cpp L22-L23](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/execution/require.pass.cpp#L22-L23)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-742bb64e2cbf"></a><code>PTX 源形式 · elect.sync</code> | <code>"elect.sync _&#124;p, %2;\n\t" "@p mbarrier.init.shared::cta.b64 &#91;%1&#93;, 1;\n\t" // `try_cancel` access the mbarrier using generic-proxy, so no cross-proxy fence required here "@p clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 &#91;%0&#93;, &#91;%1&#93;;\n\t"</code> |
| <a id="decision-c2c0b9e7190b"></a><code>PTX 源形式 · elect.sync</code> | <code>"elect.sync _&#124;p, %2;\n\t" // generic-&gt;async release + acquire synchronization of prior reads: // use bi-directional cross-proxy acq_rel fence instead of uni-dir rel; acq; fences. "@p fence.proxy.async.shared::cta;\n\t"</code> |
| <a id="decision-e9b5cbc7d1d4"></a><code>PTX 源形式 · mbarrier.try_wait.parity.relaxed.cta.shared.b64</code> | <code>"mbarrier.try_wait.parity.relaxed.cta.shared.b64 p, &#91;%0&#93;, %1;\n\t\t" "@!p bra waitLoop;\n\t" "}" :</code> |
| <a id="decision-e154fa6bab88"></a><code>作用域和接口 · ASSERT_EQ</code> | <code>(cudaFuncSetAttribute(coop_copy, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast&lt;int&gt;(shared_memory_bytes)), cudaSuccess)</code> <br> <code>(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast&lt;int&gt;(shared_memory_size)), 0)</code> |
| <a id="decision-e38b90eeb56a"></a><code>作用域和接口 · atomicMax</code> | <code>(double* address, double val)</code> |
| <a id="decision-171a267ede66"></a><code>作用域和接口 · cosize</code> | <code>static constexpr int kTransactionsBytesLoadDO = cutlass::bits_to_bytes(cosize(take&lt;0,3&gt;(SmemLayoutDO{})) * cute::sizeof_bits_v&lt;Element&gt;)</code> <br> <code>static constexpr int kTransactionsBytesLoadK = cutlass::bits_to_bytes(cosize(take&lt;0,3&gt;(SmemLayoutK{})) * cute::sizeof_bits_v&lt;Element&gt;)</code> <br> <code>static constexpr int kTransactionsBytesLoadQ = cutlass::bits_to_bytes(cosize(take&lt;0,3&gt;(SmemLayoutQ{})) * cute::sizeof_bits_v&lt;Element&gt;)</code> |
| <a id="decision-89dfe0da2084"></a><code>作用域和接口 · cosize</code> | <code>static constexpr int kTransactionsBytesLoadV = cutlass::bits_to_bytes(cosize(take&lt;0,3&gt;(SmemLayoutV{})) * cute::sizeof_bits_v&lt;Element&gt;)</code> |
| <a id="decision-0e34bc583913"></a><code>作用域和接口 · cuDeviceGetAttribute</code> | <code>(&amp;max_shared_memory, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, device)</code> <br> <code>(&amp;supportsVMM, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED, dev)</code> |
| <a id="decision-01b11acf35de"></a><code>作用域和接口 · cuTensorMapEncodeTiled</code> | <code>(&amp;tensor_map, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_INT32, num_dims, tensor_ptr, gmem_dims.data(), stride.data(), smem_dims.data(), elem_stride.data(), CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE, CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE, CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)</code> |
| <a id="decision-c50d85728bcc"></a><code>作用域和接口 · cudnnConvolutionBackwardData</code> | <code>(handle, &amp;alpha, filter_desc, filter(), output_desc, output(), conv_desc, dgrad_algo, workspace.get(), workspace_size_in_bytes, &amp;beta, activation_desc, arguments.D)</code> |
| <a id="decision-2a296638c735"></a><code>作用域和接口 · cudnnConvolutionBackwardFilter</code> | <code>(handle, &amp;alpha, activation_desc, activation(), output_desc, output(), conv_desc, wgrad_algo, workspace.get(), workspace_size_in_bytes, &amp;beta, filter_desc, arguments.D)</code> |
| <a id="decision-55a72e7b3d0b"></a><code>作用域和接口 · cudnnConvolutionForward</code> | <code>(handle, &amp;alpha, activation_desc, activation(), filter_desc, filter(), conv_desc, fprop_algo, workspace.get(), workspace_size_in_bytes, &amp;beta, output_desc, arguments.D)</code> |
| <a id="decision-b4c8007d9a27"></a><code>作用域和接口 · cudnnGetConvolutionBackwardDataWorkspaceSize</code> | <code>(handle, filter_desc, output_desc, conv_desc, activation_desc, dgrad_algo, &amp;workspace_size_in_bytes)</code> |
| <a id="decision-b1e7da18d0f0"></a><code>作用域和接口 · cudnnGetConvolutionBackwardFilterWorkspaceSize</code> | <code>(handle, activation_desc, output_desc, conv_desc, filter_desc, wgrad_algo, &amp;workspace_size_in_bytes)</code> |
| <a id="decision-b27f6d5172ae"></a><code>作用域和接口 · cudnnGetConvolutionForwardWorkspaceSize</code> | <code>(handle, activation_desc, filter_desc, conv_desc, output_desc, fprop_algo, &amp;workspace_size_in_bytes)</code> |
| <a id="decision-d33b5c09dd12"></a><code>作用域和接口 · cutlass::device_memory::allocation</code> | <code>&lt;char&gt;(workspace_size_in_bytes)</code> |
| <a id="decision-08dff5cc8dd8"></a><code>作用域和接口 · make_layout_like</code> | <code>(append(gmem_tile, make_layout(Int&lt;Stages&gt;{}, 0)))</code> |
| <a id="decision-a01b9f92a3a8"></a><code>作用域和接口 · make_shape</code> | <code>(M, KAlignedAC, L)</code> <br> <code>(MAlignedE, KAlignedE, L)</code> |
| <a id="decision-765e84bbadcb"></a><code>函数返回 · compose_iterator_states(iterators)</code> | <code>(b'', 1, &#91;&#93;)；(combined, max_alignment, offsets)</code> |
| <a id="decision-ab49e0d9e0d2"></a><code>函数返回 · get_smem_size(self, tile_description)</code> | <code>smem_size</code> |
| <a id="decision-d1a2fbfa94e9"></a><code>函数返回 · get_visitor_size(members, ebo)</code> | <code>(offset, max_alignment)；(1, 1)</code> |
| <a id="decision-a45e29627236"></a><code>正常调用/生成 · _compile_op_impl(cachable_op, input_types_tuple, output_type)</code> | <code>_ensure_function_structs_registered；tuple；isinstance；type_descriptor_to_numba；numba_output_type；create_op_void_ptr_wrapper；numba.cuda.compile；Op；functools.lru_cache</code> |
| <a id="decision-969b3753b470"></a><code>正常调用/生成 · _compile_stateful_op(op, input_types, state_arrays, output_type)</code> | <code>_ensure_function_structs_registered；enumerate；is_contiguous；ValueError；tuple；type_descriptor_to_numba；numba.types.Array；numba.from_dtype；get_dtype；sanitize_identifier；hex；id；numba.cuda.compile；cccl_types.from_numpy_dtype；numba.np.numpy_support.as_dtype；numba_output_type；get_data_pointer；state_info.append；len；np.dtype；create_stateful_op_void_ptr_wrapper；struct.pack；Op</code> |
| <a id="decision-ccfd7786b40b"></a><code>正常调用/生成 · _convert_type_descriptor_to_numba(td)</code> | <code>isinstance；tuple；td.layout_key；new_class；dict；_get_struct_type_descriptor；_get_struct_record_dtype；as_numba_type；_register_struct_with_numba；numba.from_dtype</code> |
| <a id="decision-f83e8acaa598"></a><code>正常调用/生成 · _infer_return_type(py_func, input_types)</code> | <code>_ensure_function_structs_registered；sanitize_identifier；hex；id；tuple；type_descriptor_to_numba；numba.cuda.compile；_numba_type_to_type_descriptor</code> |
| <a id="decision-3d3704f65c80"></a><code>正常调用/生成 · _make_input_deref_op(self)</code> | <code>self._indices.get_input_deref_op；ValueError；self._values.get_input_deref_op；self._values.get_advance_op；self._make_input_deref_symbol；make_variable_declaration；len；bytes；memoryview；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {indices_deref_op.name}(void* state, void* result);\n extern "C" __device__ void {values_advance_op.name}(void* state, void* offset);\n extern "C" __device__ void {values_deref_op.name}(void* state, void* result);\n\n extern "C" __device__ void {symbol}(void* state, void* result) {{\n char* values_state = static_cast&lt;char*&gt;(state) + {self._values_offset};\n char* indices_state = static_cast&lt;char*&gt;(state) + {self._indices_offset};\n\n {idx_decl}\n {indices_deref_op.name}(indices_state, &amp;idx);\n\n alignas({self._values.state_alignment}) char temp_values&#91;{values_state_size}&#93;;\n memcpy(temp_values, values_state, {values_state_size});\n\n uint64_t offset = static_cast&lt;uint64_t&gt;(idx);\n {values_advance_op.name}(temp_values, &amp;offset);\n {values_deref_op.name}(temp_values, result);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-469d792673aa"></a><code>正常调用/生成 · _make_output_deref_op(self)</code> | <code>self._indices.get_input_deref_op；ValueError；self._values.get_output_deref_op；self._values.get_advance_op；self._make_output_deref_symbol；make_variable_declaration；len；bytes；memoryview；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {indices_deref_op.name}(void* state, void* result);\n extern "C" __device__ void {values_advance_op.name}(void* state, void* offset);\n extern "C" __device__ void {values_deref_op.name}(void* state, void* value);\n\n extern "C" __device__ void {symbol}(void* state, void* value) {{\n char* values_state = static_cast&lt;char*&gt;(state) + {self._values_offset};\n char* indices_state = static_cast&lt;char*&gt;(state) + {self._indices_offset};\n\n {idx_decl}\n {indices_deref_op.name}(indices_state, &amp;idx);\n\n alignas({self._values.state_alignment}) char temp_values&#91;{values_state_size}&#93;;\n memcpy(temp_values, values_state, {values_state_size});\n\n uint64_t offset = static_cast&lt;uint64_t&gt;(idx);\n {values_advance_op.name}(temp_values, &amp;offset);\n {values_deref_op.name}(temp_values, value);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-d9ab1a2e1161"></a><code>正常调用/生成 · _make_struct_type(struct_class_or_name, field_names, field_types)</code> | <code>isinstance；new_class；type_descriptor_to_numba；dict；zip；all；_is_struct_type；raw_field_spec.values；as_numba_type；raw_field_spec.items；hasattr；StructType；as_numba_type.register；make_attribute_wrapper；list；field_spec.keys；cuda_registry.register_global；numba.types.Function；lower_builtin(struct_class, *list(field_spec.values()))；lower_builtin；field_spec.values；functools.lru_cache</code> |
| <a id="decision-60173ca20e07"></a><code>正常调用/生成 · get_dag_smem_type(self, node)</code> | <code>self.dag_ir.get_node_meta；subgraph.nodes_topological_order；subgraph.get_node_meta；m.underlying_impl.get_smem_size；len；self.get_visitor_size</code> |

固定源码示例。[cuda_driver.cuh L141-L141](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/detail/launcher/cuda_driver.cuh#L141-L141) · [jacobi.cu L25-L25](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/examples/stf/jacobi.cu#L25-L25)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-5aa9859894b6"></a><code>PTX 源形式 · shfl.sync.bfly.b32</code> | <code>"shfl.sync.bfly.b32 %0, %1, %2, %3, %4; \n\t\t" "}" : "=r"(__ret) : "r"(__data1), "r"(__lane_idx_offset), "r"(__clamp_segmask), "r"(__lane_mask))</code> |
| <a id="decision-77c88e506195"></a><code>PTX 源形式 · shfl.sync.down.b32</code> | <code>"shfl.sync.down.b32 %0, %1, %2, %3, %4; \n\t\t" "}" : "=r"(__ret) : "r"(__data1), "r"(__lane_idx_offset), "r"(__clamp_segmask), "r"(__lane_mask))</code> |
| <a id="decision-82f051a1e5e4"></a><code>PTX 源形式 · shfl.sync.idx.b32</code> | <code>"shfl.sync.idx.b32 %0, %1, %2, %3, %4; \n\t\t" "}" : "=r"(__ret) : "r"(__data1), "r"(__lane_idx_offset), "r"(__clamp_segmask), "r"(__lane_mask))</code> |
| <a id="decision-c15e7ebf7378"></a><code>PTX 源形式 · shfl.sync.up.b32</code> | <code>"shfl.sync.up.b32 %0, %1, %2, %3, %4; \n\t\t" "}" : "=r"(__ret) : "r"(__data1), "r"(__lane_idx_offset), "r"(__clamp_segmask), "r"(__lane_mask))</code> |
| <a id="decision-6afa402b1e56"></a><code>作用域和接口 · ASSERT_EQ</code> | <code>(rank(layoutR), 2)</code> <br> <code>(size(coalesce_layout), size(layout))</code> |
| <a id="decision-01d616c5cd69"></a><code>作用域和接口 · EXPECT_FALSE</code> | <code>(test_evenly_divides(a, Tile&lt;Layout&lt;_8,_3&gt;, _32&gt;{}))</code> <br> <code>(test_evenly_divides(a1, Shape&lt;_2,Shape&lt;_2,_4&gt;&gt;{}))</code> <br> <code>(test_evenly_divides(a1, make_shape(2,make_shape(2,4))))</code> |
| <a id="decision-ae45c6ea54ae"></a><code>作用域和接口 · EXPECT_GE</code> | <code>(cosize(completed), size(cotarget))</code> <br> <code>(cosize(result), size(cotarget) / size(filter(layout)))</code> <br> <code>(size(result), size(cotarget) / size(filter(layout)))</code> |
| <a id="decision-c8cf8df92f9e"></a><code>作用域和接口 · EXPECT_LE</code> | <code>(cosize(completed), cosize(result) + cosize(layout))</code> <br> <code>(size(result), cosize(result))</code> |
| <a id="decision-babc5201e915"></a><code>作用域和接口 · EXPECT_NE</code> | <code>(result(i), layout(j))</code> |
| <a id="decision-03fec747af68"></a><code>作用域和接口 · __ballot_sync</code> | <code>(0xffffffff, linear_idx &lt; group_info.start_linear_idx + group_info.total_tiles)</code> |
| <a id="decision-ae915c307a88"></a><code>作用域和接口 · cooperative_groups::this_thread_block</code> | <code>()</code> |
| <a id="decision-d28f1cc50853"></a><code>作用域和接口 · cuDeviceGetAttribute</code> | <code>(&amp;max_grid_dim_x, ::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device)</code> |
| <a id="decision-c1ad213a0fb2"></a><code>作用域和接口 · cublasDgemm</code> | <code>(get_cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &amp;one, a.data_handle(), a.stride(1), b.data_handle(), b.stride(1), &amp;zero, c.data_handle(), c.stride(1))</code> |
| <a id="decision-dbda18bcf63c"></a><code>作用域和接口 · cublasDgemmStridedBatched</code> | <code>(handle, transA, transB, m, n, k, alpha, A, ldA, loA, B, ldB, loB, beta, C, ldC, loC, batch_size)</code> |
| <a id="decision-5e9a06626792"></a><code>作用域和接口 · cublasSgemmStridedBatched</code> | <code>(handle, transA, transB, m, n, k, alpha, A, ldA, loA, B, ldB, loB, beta, C, ldC, loC, batch_size)</code> |
| <a id="decision-e9253b431d76"></a><code>作用域和接口 · cuda::std::is_trivially_constructible_v</code> | <code>append&lt;/* SkipInit = */ ::cuda::std::is_trivially_constructible_v&lt;T&gt;&gt;(new_size - size())</code> |
| <a id="decision-acf02e23e0ad"></a><code>作用域和接口 · cudaOccupancyMaxPotentialBlockSize</code> | <code>(&amp;_, &amp;block_threads, kernel)</code> |
| <a id="decision-0a41f2f029d6"></a><code>作用域和接口 · cudnnSetConvolutionNdDescriptor</code> | <code>(conv_desc, op_desc.conv_dim, padding.data(), stride.data(), dilation.data(), conv_mode, compute_type)</code> |
| <a id="decision-c61f97991d3b"></a><code>作用域和接口 · cudnnSetFilter4dDescriptor</code> | <code>(filter_desc, data_type_filter, layout_filter, configuration.problem_size.K, configuration.problem_size.C / configuration.problem_size.groups, configuration.problem_size.R, configuration.problem_size.S)</code> |
| <a id="decision-2c31df944288"></a><code>作用域和接口 · cudnnSetFilterNdDescriptor</code> | <code>(filter_desc, data_type_filter, layout_filter, op_desc.conv_dim + 2, filter_extent.data())</code> |
| <a id="decision-4b6777fcc852"></a><code>作用域和接口 · cutlass::reference::detail::LinearToCoordinate</code> | <code>&lt;Layout::kRank&gt;()</code> |
| <a id="decision-8971ab36e496"></a><code>作用域和接口 · make_shape</code> | <code>(IsRowBiasEnabled ? M : N)</code> <br> <code>(M, K, L)</code> <br> <code>(M, N, L)</code> <br> <code>(M, N, cute::product(K), L)</code> <br> <code>(M_xformed, N_xformed, K_xformed, L_xformed)</code> <br> <code>(N, K, L)</code> <br> <code>(cute::product(M), N, K, cute::product(L))</code> |
| <a id="decision-a078c4464525"></a><code>作用域和接口 · make_shape</code> | <code>(cute::reverse(take&lt;0, RankT - 1&gt;(shape_A)), shape_A&#91;RankT - 1&#93;)</code> <br> <code>(reverse(take&lt;0, RankT - 1&gt;(shape_C)), shape_C&#91;RankT - 1&#93;)</code> <br> <code>(shape_A&#91;RankT - 1&#93;, cute::product(take&lt;0, RankT - 1&gt;(shape_A)))</code> <br> <code>(shape_B&#91;0&#93;, reverse(take&lt;1, RankT&gt;(shape_B)))</code> <br> <code>(shape_B&#91;RankT - 1&#93;, cute::insert&lt;0&gt;( reverse(take&lt;1, RankT - 1&gt;(shape_B)), shape_B&#91;0&#93;))</code> <br> <code>(shape_B&#91;RankT - 1&#93;, reverse(take&lt;0, RankT - 1&gt;(shape_B)))</code> <br> <code>(shape_C&#91;0&#93;, reverse(take&lt;1, RankT&gt;(shape_C)))</code> |
| <a id="decision-5a07ca918a17"></a><code>作用域和接口 · nvrtcCompileProgram</code> | <code>(prog, optList.size(), optList.data())</code> |
| <a id="decision-19ecb6acb84e"></a><code>函数返回 · __add__(self, offset)</code> | <code>out</code> |
| <a id="decision-207447513e3c"></a><code>函数返回 · cvt_2_cutlass_shape(gemm_shape)</code> | <code>val</code> |
| <a id="decision-14355d73ec53"></a><code>函数返回 · get_non_constant_stride(self, py_tuple)</code> | <code>py_tuple；None；tuple(non_constant_stride)</code> |
| <a id="decision-069cc2cb1908"></a><code>函数返回 · get_stride_mnl(self)</code> | <code>stride</code> |
| <a id="decision-607b45327f63"></a><code>枚举的实际选择值 · IteratorAlgorithmID</code> | <code>kNone, kAnalytic, kOptimized, kFixedChannels, kFewChannels, kInvalid</code> |
| <a id="decision-b6f90062fa26"></a><code>枚举的实际选择值 · LayoutTypeID</code> | <code>kUnknown, kColumnMajor, kRowMajor, kBlockScalingTensor, kColumnMajorInterleavedK2, kRowMajorInterleavedK2, kColumnMajorInterleavedK4, kRowMajorInterleavedK4, kColumnMajorInterleavedK16, kRowMajorInterleavedK16, kColumnMajorInterleavedK32, kRowMajorInterleavedK32, kColumnMajorInterleavedK64, kRowMajorInterleavedK64, kTensorNCHW, kTensorNCDHW, kTensorNHWC, kTensorNDHWC, kTensorNC32HW32, kTensorC32RSK32, kTensorNC64HW64, kTensorC64RSK64, kInvalid</code> |
| <a id="decision-6e185b0eb3d7"></a><code>枚举的实际选择值 · RankKKind</code> | <code>kUniversal, kInvalid</code> |
| <a id="decision-f9553871653c"></a><code>正常调用/生成 · _make_advance_op(self)</code> | <code>it.get_advance_op；self._make_advance_symbol；'\n'.join；'\n '.join；zip；dedent(f'\n {CUDA_PREAMBLE}\n\n {externs}\n\n extern "C" __device__ void {symbol}(void* state, void* offset) {{\n {calls}\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-ef044cdbb8b0"></a><code>正常调用/生成 · _make_advance_op(self)</code> | <code>self._underlying.get_advance_op；self._make_advance_symbol；dedent(f'\n {CUDA_PREAMBLE}\n\n extern "C" __device__ void {child_op.name}(void* state, void* offset);\n\n extern "C" __device__ void {symbol}(void* state, void* offset) {{\n {child_op.name}(state, offset);\n }}\n ').strip；dedent；compile_cpp_to_ltoir；Op</code> |
| <a id="decision-023346433828"></a><code>正常调用/生成 · add_copy_after(self, layout_node_meta, target)</code> | <code>deepcopy；self.dag_ir.add_node；self.dag_ir.get_users；self.dag_ir.remove_edge；self.dag_ir.add_edge；self.layout_nodes_worklist.append</code> |
| <a id="decision-7271b960f520"></a><code>正常调用/生成 · add_copy_before(self, layout_node_meta, target)</code> | <code>deepcopy；self.dag_ir.add_node；self.dag_ir.get_all_inputs；self.dag_ir.remove_edge；self.dag_ir.add_edge；self.layout_nodes_worklist.append</code> |
| <a id="decision-42aff9a38d69"></a><code>正常调用/生成 · add_layout_node(self, op, kwargs, name)</code> | <code>LayoutNode；self.add_node</code> |
| <a id="decision-b0f1fa092394"></a><code>正常调用/生成 · call(self)</code> | <code>self.get_all_layout_nodes；len；self.layout_nodes_worklist.pop；self.get_propagation_direction；getattr(self, f'propagate_to_{direction}')；getattr；self.dag_ir.get_node_meta；self.dag_ir.get_all_inputs；self.dag_ir.replace_all_uses_with</code> |
| <a id="decision-badcf2cca0f5"></a><code>正常调用/生成 · configuration_name(self)</code> | <code>self.tile_description.procedural_name；SubstituteTemplate；self.extended_name；self.layout_name</code> |
| <a id="decision-fcf5796d2d89"></a><code>正常调用/生成 · get_all_layout_nodes(self)</code> | <code>reversed；self.dag_ir.node_metas_topological_order；isinstance；layout_nodes.append</code> |
| <a id="decision-ba6b27cd5541"></a><code>正常调用/生成 · get_epilogue_bias_shape(layer_info)</code> | <code>get_epilogue_add_bias_tp(layer_info).lower；get_epilogue_add_bias_tp</code> |
| <a id="decision-c2d0592030b0"></a><code>正常调用/生成 · propagate_to_inputs(self, layout_node_meta, node)</code> | <code>self.visited.append；self.dag_ir.get_node_meta；isinstance；self.add_copy_after；layout_node_meta.apply_to_input；self.dag_ir.get_all_inputs；input_users.append；set；self.dag_ir.get_users；self.propagate_to_inputs；len；set.union；input_users.remove；self.propagate_to_users；layout_node_meta.get_inverse_node</code> |
| <a id="decision-b268d0d5ee91"></a><code>正常调用/生成 · propagate_to_users(self, layout_node_meta, node)</code> | <code>self.visited.append；self.dag_ir.get_node_meta；isinstance；self.add_copy_before；layout_node_meta.apply_to_user；self.dag_ir.get_users；user_inputs.append；set；self.dag_ir.get_all_inputs；self.propagate_to_users；len；set.union；user_inputs.remove；self.propagate_to_inputs；layout_node_meta.get_inverse_node</code> |
| <a id="decision-fcb9f2b3face"></a><code>正常调用/生成 · visit_Call(self, node)</code> | <code>SyntaxError；self.visit；self.layout_fns.keys；kwargs.update；self.add_layout_node；self.ast_op_to_bindings；self.add_compute_node；enumerate；self.add_edge</code> |

固定源码示例。[cuda_driver.cuh L121-L121](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/detail/launcher/cuda_driver.cuh#L121-L121) · [dispatch_for.cuh L59-L59](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/dispatch/dispatch_for.cuh#L59-L59)
