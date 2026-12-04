# 版本化工程说明中哪些条件可以用于当前接口

先核文档中给出的实际接口/作用域、适用条件和版本。以原文为准；同名 CUDA 对象或一个开发工具说明不足以证明某目标硬件执行了相应操作。

[架构、接口与目标标签](target-selection.md) · [GPU Wiki](../../README.md#by-problem)

<details>
<summary>2.x device GEMM 由至少 A/B/C 的元素布局、threadblock/warp/instruction tile、epilogue 与设备架构参数选择。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-88942e1880a92"></a><code>Warp-level Matrix Multiply API</code> | <code>The usage model is also similar. The following example computes a warp-level GEMM operation, accumulating a series of matrix products in a register-backed array. The input to a warp-level GEMM operation in CUTLASS _must_ be data in shared memory loaded by iterators or on register-backed fragments.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/gemm_api.md?plain=1#L218-L221) |

</details>

<details>
<summary>3.x GEMM 把 collective mainloop 和 epilogue 交给 kernel 层，再由 device adapter 组织 Arguments/workspace。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-9410ff1bb4d60"></a><code>CUTLASS GEMM Components</code> | <code>1. assemble the required collective mainloop and epilogues,</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/gemm_api_3x.md?plain=1#L109-L109) |

</details>

<details>
<summary>CUB 各级算法的协作域由接口决定；warp、block 与全设备算法的参与线程、临时空间和调用位置不同。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-83862394058c2"></a><code>device_scope</code> | <code>Device-scope facilities always return cudaError_t and accept stream as the last parameter (NULL stream by default) and the first two parameters are always void *d_temp_storage, size_t &amp;temp_storage_bytes.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cub/developer/device_scope.rst#L25-L26) |
| <a id="doc-7089ff7faa575"></a><code>warp_level</code> | <code>These algorithms may only be invoked by 1 &lt;= n &lt;= 32 *consecutive* threads in the same warp.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cub/developer/warp_level.rst#L7-L7) |
| <a id="doc-a99f1cffbc26d"></a><code>block_scope</code> | <code>While warp-scope algorithms only provide a single constructor that requires the user to provide temporary storage, block-scope algorithms provide two constructors:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cub/developer/block_scope.rst#L32-L33) |

</details>

<details>
<summary>CUDA runtime 包装将 stream、event、device、memory resource 或 launch config 表示为独立对象；资源归属和异步生命周期以该 API 定义核。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-b77233fe87a7f"></a><code>properties</code> | <code>A library can constrain interfaces with cuda::has_property to require that a passed memory resource provides the right kind of memory</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory_resource/properties.rst#L20-L21) |
| <a id="doc-4e51dffdcf697"></a><code>stream</code> | <code>It can be constructed for a specific cuda::device_ref, moved (but not copied), and converted from or to a cudaStream_t via from_native_handle/release().</code> | <code>CUDA 12.3</code>, <code>CUDA 13.1</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/runtime/stream.rst#L46-L47) |
| <a id="doc-dd6840a11ea65"></a><code>legacy_resources</code> | <code>Provides pinned (page-locked) host allocations using cudaMallocHost and cudaFreeHost. This resource is synchronous-only* and is intended as a compatibility fallback. For CUDA 12.9 and later, prefer cuda::pinned_memory_resource.</code> | <code>CUDA 12.9</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/runtime/legacy_resources.rst#L18-L20) |
| <a id="doc-624deeebc5d13"></a><code>cudart_interactions</code> | <code>The current device can still be set via the CUDA Runtime, but cccl-runtime APIs ignore that global state and require an explicit device argument. cccl-runtime also does not provide APIs that read or mutate the current device, by design.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/runtime/cudart_interactions.rst#L49-L50) |
| <a id="doc-ae017fc22f41c"></a><code>algorithm</code> | <code>The runtime part of the cuda/algorithm header provides stream-ordered, byte-wise primitives that operate on cuda::std::span and cuda::std::mdspan-compatible types. They require a cuda::stream_ref to enqueue work.</code> | <code>CUDA 13.1</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/runtime/algorithm.rst#L6-L7) |
| <a id="doc-e8a666fd78e86"></a><code>buffer</code> | <code>cuda::buffer is a container that manages typed storage allocated from a given :ref:memory resource &lt;libcudacxx-extended-api-memory-resources-resource&gt; in stream order using a provided :ref:stream_ref &lt;cccl-runtime-stream-stream-ref&gt;. The elements are initialized during construction, which may require a kernel launch. The stream provided during construction is stored and later used for deallocation of the buffer, either explicitly or when the buffer destructor is called.</code> | <code>CUDA 13.2</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/runtime/buffer.rst#L12-L12) |
| <a id="doc-503de04e8c0f7"></a><code>memory_pools</code> | <code>cuda::device_memory_pool_ref is a non-owning reference to a device memory pool. It does not own the underlying cudaMemPool_t, so the user must ensure the pool&#x27;s lifetime exceeds the reference&#x27;s lifetime.</code> | <code>CUDA 12.9</code>, <code>CUDA 13.0</code>, <code>CUDA 13.2</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/runtime/memory_pools.rst#L47-L47) |
| <a id="doc-b6dad119b8ad2"></a><code>hierarchy</code> | <code>cuda::hierarchy_add_level() returns a new hierarchy that is a copy of the supplied hierarchy with a new level added. The function automatically determines whether to add the level at the top or bottom based on the existing levels.</code> | <code>CUDA 13.2</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/runtime/hierarchy.rst#L134-L134) |
| <a id="doc-1dfc23a15a669"></a><code>launch</code> | <code>cuda::launch(stream, config, kernel, args...) launches a kernel function or a device callable object on the specified stream with a given configuration. The kernel can accept the configuration as its first argument to enable some device-side functionality, but it is not required. If the kernel does accept the configuration as its first argument, cuda::launch() will automatically pass it into the kernel without the need to pass the configuration as an argument twice.</code> | <code>CUDA 13.2</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/runtime/launch.rst#L12-L12) |
| <a id="doc-efee4aa4b52a0"></a><code>resource_utilities</code> | <code>cuda::mr::shared_resource holds a reference-counted instance of a memory resource, allowing resources to be passed around with shared ownership semantics while avoiding lifetime issues. This is useful when multiple objects, like cuda::buffer &lt;libcudacxx-runtime-buffer-buffer&gt; must share the same resource instance.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory_resource/resource_utilities.rst#L14-L16) |
| <a id="doc-65bf4df9d0c91"></a><code>event</code> | <code>cuda::std::optional&lt;cuda::event&gt; query_and_record_on_stream(cuda::stream_ref stream) { if (stream.is_done()) { return cuda::std::nullopt;</code> | <code>CUDA 13.1</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/runtime/event.rst#L49-L51) |
| <a id="doc-eff4f5607c7ba"></a><code>device</code> | <code>int get_max_blocks_on_device(cuda::device_ref dev) { return cuda::device_attributes::multiprocessor_count(dev) * cuda::device_attributes::blocks_per_multiprocessor(dev);</code> | <code>CUDA 13.1</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/runtime/device.rst#L66-L67) |
| <a id="doc-150076d6bd996"></a><code>resource</code> | <code>struct valid_resource { void* allocate_sync(std::size_t, std::size_t) { return nullptr; } void deallocate_sync(void*, std::size_t, std::size_t) noexcept {} void* allocate(cuda::stream_ref, std::size_t, std::size_t) { return nullptr; } void deallocate(cuda::stream_ref, void*, std::size_t, std::size_t) {} bool operator==(const valid_resource&amp;) const { return true; } bool operator!=(const valid_resource&amp;) const { return false; } };</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory_resource/resource.rst#L80-L87) |
| <a id="doc-734f1dc5af954"></a><code>wrappers</code> | <code>void* do_allocate_with_alignment(cuda::mr::resource_ref&lt;required_alignment&gt; resource, cuda::stream_ref stream, std::size_t size) { return resource.allocate(stream, size, cuda::mr::get_property(resource, required_alignment));</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory_resource/wrappers.rst#L70-L71) |

</details>

<details>
<summary>DLPack 转换后的 tensor 带 layout 与对齐证明；动态形状/stride 约束决定同一编译体能否覆盖下一次调用。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-bc70a925877a6"></a><code>framework_integration</code> | <code>2. If multiple dimensions have stride 1, deduction succeeds only when exactly one of them has size &gt; 1 (that dimension is used). If none or more than one has size &gt; 1, an error is raised.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/framework_integration.rst#L185-L186) |
| <a id="doc-ae6de235e82ca"></a><code>dsl_dynamic_layout</code> | <code>For the second call, the JIT function foo is compiled with a &#124;DLAY&#124; (?):(1) hence the tensor size is only evaluated at runtime. &#124;DSL&#124; automatically generates the code to handle the &#124;DLAY&#124; and the if condition at runtime.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/dsl_dynamic_layout.rst#L169-L170) |
| <a id="doc-e8389244e6040"></a><code>framework_integration</code> | <code>The tensor&#x27;s base address must be divisible by assumed_align. When not provided explicitly, the alignment is set to the natural alignment of the tensor&#x27;s element type. Note that the alignment information is part of the pointer type in the generated IR. Therefore, programs with different alignments have a different IR and identical IRs are required for hitting the kernel caching mechanism of &#124;DSL&#124;.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/pythonDSL/cute_dsl_general/framework_integration.rst#L69-L73) |
| <a id="doc-206e52c6186d8"></a><code>framework_integration</code> | <code>def from_dlpack(tensor, assumed_align=None, use_32bit_stride=False):</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/147f5673d0c1c3dcf66f78d677fd647e4a020219/media/docs/pythonDSL/cute_dsl_general/framework_integration.rst#L66-L66) |

</details>

<details>
<summary>Python 元编程追踪构造 device IR；依赖动态值的控制流与编译期展开分别核，不能把 host 条件当设备分支。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-b58e1c02b56a5"></a><code>dsl_control_flow</code> | <code>.. &#124;Constexpr&#124; replace:: Constexpr (compile-time Python value)</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/dsl_control_flow.rst#L5-L5) |
| <a id="doc-b925349f84087"></a><code>dsl_code_generation</code> | <code>Requires a well-defined Python subset that the rewriter understands.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/dsl_code_generation.rst#L40-L40) |

</details>

<details>
<summary>Windows 使用 Visual Studio/CMake 的编译步骤是宿主平台配置；不单独证明 device target。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-fb0d7913c6cf4"></a><code>Software prerequisites</code> | <code>Visual Studio must be installed *before* the CUDA Toolkit.</code> | <code>CUTLASS 3.0</code>, <code>CUTLASS 3.2</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/build/building_in_windows_with_visual_studio.md?plain=1#L24-L24) |

</details>

<details>
<summary>clang 作为 host compiler 的构建配置与 nvcc device target 分开。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-4a143feefacc0"></a><code>Required CMake options</code> | <code>One must set both! It&#x27;s not enough just to set the CXX environment variable, for example. Symptoms of only setting CMAKE_CXX_COMPILER (or only setting the CXX environment variable) include cc1plus (GCC&#x27;s compiler executable) reporting build errors due to it not understanding Clang&#x27;s command-line options.</code> | <code>CUTLASS 3.2</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/build/building_with_clang_as_host_compiler.md?plain=1#L45-L49) |

</details>

<details>
<summary>core headers、tools/util、examples 和测试各自负责库接口、参考设施与演示，不能从测试目录名推断已执行。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-ba8ec4b9528cd"></a><code>CUTLASS Code Organization</code> | <code>CuTe Template Library - CUTLASS&#x27;s core vocabulary layout type and associated algebra (header only)</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/code_organization.md?plain=1#L10-L10) |

</details>

<details>
<summary>cuda::std 的标准库覆盖、版本差异或 header 入口，在原条目的版本限定内查；本表不将标准 API 自身作为 GPU 设备实测。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-a0a9ffba979a4"></a><code>numeric</code> | <code>Algorithms that return a value and not an iterator have been marked [[nodiscard]]</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/numerics_library/numeric.rst#L17-L17) |
| <a id="doc-dc4db60e1f4a0"></a><code>variant</code> | <code>All features are available at compile time if the different value types support it.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/utility_library/variant.rst#L12-L12) |
| <a id="doc-b78e4b8c04213"></a><code>algorithms_library</code> | <code>All supported algorithms are available from C++17 onwards.</code> | <code>CUDA 13.2</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/algorithms_library.rst#L20-L20) |
| <a id="doc-cabacaa2e1fef"></a><code>synchronization_library</code> | <code>Any Standard C++ header not listed below is omitted.</code> | <code>CUDA 10.2</code>, <code>CUDA 11.0</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/synchronization_library.rst#L6-L6) |
| <a id="doc-e154ff91c89e3"></a><code>execution_library</code> | <code>At present, only the following features are implemented:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/execution_library.rst#L21-L21) |
| <a id="doc-7a28f8281f00a"></a><code>tuple</code> | <code>Before version 1.4.0, tuple is not available when using NVCC with MSVC as a host compiler, due to compiler bugs.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/utility_library/tuple.rst#L11-L12) |
| <a id="doc-e7bb31be66971"></a><code>mdspan</code> | <code>C++26 std::aligned_accessor is made available in C++17 onwards</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/container_library/mdspan.rst#L11-L11) |
| <a id="doc-a97f855b69b07"></a><code>time_library</code> | <code>C1 denotes a clock type. t1 and t2 are values returned by C1::now() where the call returning t1 happens before &lt;http://eel.is/c++draft/intro.multithread#def:happens_before&gt;_ the call returning t2 and both of these calls occur before C1::time_point::max().</code> | <code>CUDA 12.3</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/time_library.rst#L59-L62) |
| <a id="doc-c142d424c9bf2"></a><code>bit</code> | <code>Given an unsigned integer with N bits and N &lt;= 32, the functions translate into the following SASS instructions. For some functions, the results is decorated with a compile-time assumption to restrict its range and allowing further optimizations.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/numerics_library/bit.rst#L9-L9) |
| <a id="doc-cdecc89d39aa3"></a><code>linalg</code> | <code>MSVC is only supported with C++20</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/numerics_library/linalg.rst#L31-L31) |
| <a id="doc-43ae15635d88b"></a><code>utility</code> | <code>Prior to version 2.3.0 only pair is available.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/utility_library/utility.rst#L16-L16) |
| <a id="doc-7ced516535814"></a><code>numbers</code> | <code>Specializations for CUDA extended floating point types __half and __nvbfloat16 are provided only on Linux systems</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/numerics_library/numbers.rst#L10-L10) |
| <a id="doc-fa33bedd70f9c"></a><code>cstring</code> | <code>The following preconditions are only enabled with CCCL 3.2 or later:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/c_library/cstring.rst#L18-L18) |
| <a id="doc-860ef37161d01"></a><code>span</code> | <code>The range based constructors are emulated but not 100% equivalent.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/container_library/span.rst#L16-L16) |
| <a id="doc-9d23582d3685d"></a><code>inplace_vector</code> | <code>The range based interface is only available with ranges support in C++17</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/container_library/inplace_vector.rst#L14-L14) |
| <a id="doc-c6d86950f4e1e"></a><code>complex</code> | <code>This is detected automatically when compiling through NVCC. If you are compiling a host-only translation unit directly with the host compiler, you must define the macro LIBCUDACXX_ENABLE_HOST_NVFP16 prior to including any libcu++ headers, and you must ensure that the &lt;cuda_fp16.h&gt; header that&#x27;s found by the compiler comes from a CUDA toolkit version</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/numerics_library/complex.rst#L33-L35) |
| <a id="doc-1874708eb8559"></a><code>version</code> | <code>When using NVCC, the definition of C++ feature test macros is provided by the host Standard Library, not libcu++.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/utility_library/version.rst#L24-L25) |
| <a id="doc-f7351cd0504a0"></a><code>random</code> | <code>cuda::pcg64 is provided in the non-standard &lt;cuda/random&gt; header. See :ref:cuda::pcg64 &lt;libcudacxx-extended-api-random-pcg64&gt;.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/numerics_library/random.rst#L18-L19) |
| <a id="doc-af0b8d7eba075"></a><code>memory</code> | <code>cuda::std::align. See the C++ documentation of std::align &lt;https://en.cppreference.com/w/cpp/memory/align&gt;_</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/utility_library/memory.rst#L10-L10) |
| <a id="doc-2c1b729ba653b"></a><code>optional</code> | <code>defining CCCL_ENABLE_OPTIONAL_REF</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/utility_library/optional.rst#L15-L15) |
| <a id="doc-5d8fef0acf1ac"></a><code>functional</code> | <code>std::bind &lt;https://en.cppreference.com/w/cpp/utility/functional/bind&gt;_ is a general-purpose function object binder / lambda facility. It relies on constexpr global variables for placeholders, which presents heterogeneous implementation challenges today due to how global variables work in NVCC. E.g. We cannot easily ensure the placeholders are the same object with the same address in host and device code.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/utility_library/functional.rst#L36-L41) |
| <a id="doc-4f160a01c4030"></a><code>concepts_library</code> | <code>template&lt;class Integer, cuda::std::enable_if_t&lt;cuda::std::integral&lt;Integer&gt;, int&gt; = 0&gt; void do_something_with_integers_in_cpp17(Integer&amp;&amp; i) {...}</code> | <code>CUDA 12.2</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/concepts_library.rst#L28-L29) |
| <a id="doc-1f17dde7f159b"></a><code>ranges_library</code> | <code>template&lt;class Range, cuda::std::enable_if_t&lt;cuda::std::contiguous_range&lt;Range&gt;, int&gt; = 0&gt; void do_something_with_ranges_in_cpp17(Range&amp;&amp; range) {...}</code> | <code>CUDA 12.4</code>, <code>CUDA 12.5</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/standard_api/ranges_library.rst#L33-L34) |

</details>

<details>
<summary>implicit GEMM 的 activation/filter iterator 将 convolution 坐标映到 GEMM 的 M/N/K；实际 stride、padding、dilation 在 problem shape 中提供。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-ca2797671d9ea"></a><code>Loading Activations and Filters</code> | <code>This allows only a simple lookup from the _delta table_ performed in device code in Conv2dFpropActivationTileAccessIteratorOptimized::advance().</code> | <code>CUDA 10.2</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/implicit_gemm_convolution.md?plain=1#L490-L490) |

</details>

<details>
<summary>iterator 的访问宽度、坐标步进与 predication 决定如何读 tile，边界逐取数位置检查。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-33831a8e59783"></a><code>Tile Iterator Concepts</code> | <code>Various data structures may make operations such as random access to tiles inexpensive, while data structures may not offer random access at all. For example, iterating over a linked list of matrices requires sequential traversal. Algorithms implemented in terms of sequences of tiles should require only the minimum set of operators be defined for tile iterators.</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/tile_iterator_concept.md?plain=1#L17-L20) |

</details>

<details>
<summary>layout object 将逻辑坐标映成 linear offset，stride 与元素存储方式共同决定访问。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-a96daa7a76ba8"></a><code>CUTLASS Layout Concept</code> | <code>/// Helper returns a layout to a tightly packed tensor CUTLASS_HOST_DEVICE static LayoutConcept packed(TensorCoord const &amp;extent);</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/layout.md?plain=1#L68-L70) |

</details>

<details>
<summary>libcu++ 在 device 的异常路径映到 terminate；不要依靠 host 式栈展开处理 kernel 内错误。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-70a71cdd64097"></a><code>exceptions</code> | <code>Standard C++ exception handling (try, catch, throw) is not supported in CUDA device code, while it is enabled by default in host code.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/exceptions.rst#L6-L6) |

</details>

<details>
<summary>libcu++ 对启用 shared memory spilling 的编译 pragma 有定版封装；是否 spill、资源用量和速度需查最终 ptxas 与设备运行。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-fdd59970279d4"></a><code>enable_smem_spilling</code> | <code>.. _libcudacxx-ptx-pragma-enable_smem_spilling:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/ptx/pragmas/enable_smem_spilling.rst#L2-L2) |

</details>

<details>
<summary>persistent worker 先处理当前 block id，再向 CLC 请求取消未发射 cluster；只有响应成功才消费取得的工作。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-adc67d9f6122b"></a><code>Overview</code> | <code>Consider a GEMM that has 20x20x1 output tiles, running on a GPU with 100 SMs. There is another kernel occupying all the resources of 20 SMs so only 80 SMs can be used. Assume cluster shape is 1x1x1. The following diagram shows how the schedule would look like for such a kernel.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/blackwell_cluster_launch_control.md?plain=1#L7-L7) |

</details>

<details>
<summary>scheduler 为 threadblock 解析属于哪个 group 和该组局部 tile；visitor 的预计算/设备计算方案改变调度工作量。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-be1835323830d"></a><code>Computing the schedule for a given block</code> | <code>To do this, the threadblock&#x27;s ProblemVisitor maintains a thread_idx member that is initialized to blockIdx.x and is incremented by gridDim.x between each tile computed (only the x dimension is used) in the launch configuration for grouped kernels). The scheduler must then figure out which GEMM in the group tile_idx belongs to, and which tile within that problem it maps to.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/grouped_scheduler.md?plain=1#L73-L78) |

</details>

<details>
<summary>tensor map、cluster shared 地址和异步 store 是不同操作；按 descriptor 的 dtype、rank、地址空间与 completion 选择。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-63481aae3be21"></a><code>mapa</code> | <code>This instruction can currently not be implemented &lt;https://github.com/NVIDIA/cccl/issues/1414&gt;__ by libcu++.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/ptx/instructions/mapa.rst#L9-L10) |
| <a id="doc-a1579854fe292"></a><code>st.async</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/ptx/examples/st.async.rst#L82-L82) |
| <a id="doc-5a814320fcb0b"></a><code>make_tma_descriptor</code> | <code>none, bytes32, bytes64, bytes128, bytes128_atom_32B, // only CUDA Toolkit 12.8 and later, compute capability &gt;= 10 bytes128_atom_32B_flip_8B,// only CUDA Toolkit 12.8 and later, compute capability &gt;= 10 bytes128_atom_64B // only CUDA Toolkit 12.8 and later, compute capability &gt;= 10 };</code> | <code>CUDA Toolkit 12.8</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/tma/make_tma_descriptor.rst#L48-L55) |

</details>

<details>
<summary>threadblock tile、warp-level operation、MMA instruction 与 epilogue 表示不同层次，陈述 MNK 时应注明所属层。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-d93b096a2f41c"></a><code>CUTLASS Terminology</code> | <code>Residue: partial tile or matrix computation which may require special accommodation for functional correctness or performance</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/terminology.md?plain=1#L46-L46) |

</details>

<details>
<summary>threadblock/warp/instruction 分层切 tile；K 循环的 staging 可与计算重叠，尾波、寄存器与 shared 影响有效吞吐。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-870c7dba230eb"></a><code>Threadblock-level GEMM</code> | <code>If either the GEMM _M_ or _N_ dimension is small, some threads within the threadblock may not perform meaningful work, as the threadblock may be partially outside the bounds of the problem.</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/efficient_gemm.md?plain=1#L74-L79) |

</details>

<details>
<summary>view 或 DLPack 跨接口转换需保存 extents、stride、element type 与内存归属；restrict 和 shared 是各自的 accessor 合同。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-3710153636364"></a><code>restrict_accessor</code> | <code>Accessor data_handle_type must be a pointer type.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/mdspan/restrict_accessor.rst#L43-L43) |
| <a id="doc-8003315be07fc"></a><code>mdspan_to_dlpack</code> | <code>If any extent(i) or stride(i) cannot be represented in int64_t, the conversion raises an std::invalid_argument exception.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/mdspan/mdspan_to_dlpack.rst#L94-L94) |
| <a id="doc-55d307beb995f"></a><code>dlpack_to_mdspan</code> | <code>LayoutPolicy must be one of cuda::std::layout_right, cuda::std::layout_left, or cuda::std::layout_stride.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/mdspan/dlpack_to_mdspan.rst#L68-L68) |
| <a id="doc-7b91a5b63c001"></a><code>shared_memory_accessor</code> | <code>shared_memory mdspan and accessor allow to express multi-dimensional views of the CUDA shared memory space and provide additional safety checks and performance optimizations.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/mdspan/shared_memory_accessor.rst#L6-L6) |
| <a id="doc-2aa0725716d57"></a><code>host_device_accessor</code> | <code>using cuda::std::aligned_accessor;</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/mdspan/host_device_accessor.rst#L195-L195) |

</details>

<details>
<summary>warp collective 的结果依赖参与 lane mask；对参与者以外的源 lane 不可推断合法值。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-e409ee0ab4e3f"></a><code>warp_match_all</code> | <code>The functionality provides a generalized and safe alternative to CUDA warp match all intrinsic __match_all_sync.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/warp/warp_match_all.rst#L18-L18) |
| <a id="doc-04fdf149ea887"></a><code>warp_shuffle</code> | <code>The functionality provides a generalized and safe alternative to CUDA warp shuffle intrinsics.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/warp/warp_shuffle.rst#L108-L108) |
| <a id="doc-f591e29fcbee0"></a><code>lane_mask</code> | <code>all_active() returns a mask with all currently active lanes in the warp, equivalent to the result __activemask(), and finally</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/warp/lane_mask.rst#L64-L64) |
| <a id="doc-a33d0553b264d"></a><code>shfl_sync</code> | <code>clamp_segmask must use the bit positions [0:4] and [8:12])</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/ptx/instructions/manual/shfl_sync.rst#L77-L77) |

</details>

<details>
<summary>为每个 pipeline stage 配对 acquire/commit/wait/release。参与线程组、生产/消费角色以及 shared_state 的初始化均由该实例限定。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-37d938a629aaa"></a><code>consumer_wait_prior</code> | <code>.. _libcudacxx-extended-api-synchronization-pipeline-pipeline-consumer-wait-prior:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/pipeline/consumer_wait_prior.rst#L1-L1) |
| <a id="doc-55f6f4d3867cf"></a><code>consumer_wait</code> | <code>.. _libcudacxx-extended-api-synchronization-pipeline-pipeline-consumer-wait:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/pipeline/consumer_wait.rst#L1-L1) |
| <a id="doc-b41ab845e52c1"></a><code>producer_acquire</code> | <code>.. _libcudacxx-extended-api-synchronization-pipeline-pipeline-producer-acquire:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/pipeline/producer_acquire.rst#L1-L1) |
| <a id="doc-a1e0437b607a4"></a><code>producer_commit</code> | <code>.. _libcudacxx-extended-api-synchronization-pipeline-pipeline-producer-commit:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/pipeline/producer_commit.rst#L1-L1) |
| <a id="doc-85da1a1ba584d"></a><code>make_pipeline</code> | <code>1. Creates a *unified pipeline* such that the calling thread is the only participating thread and performs both producer and consumer actions.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/pipeline/make_pipeline.rst#L43-L44) |
| <a id="doc-b9507fc882775"></a><code>destructor</code> | <code>Destructs the pipeline. Calls :ref:cuda::pipeline::quit &lt;libcudacxx-extended-api-synchronization-pipeline-pipeline-quit&gt; if it was not called by the current thread and destructs the pipeline.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/pipeline/destructor.rst#L14-L15) |
| <a id="doc-5b4cb04c4e04d"></a><code>quit</code> | <code>Quits the current thread&#x27;s participation in the collective ownership of the corresponding :ref:cuda::pipeline_shared_state &lt;libcudacxx-extended-api-synchronization-pipeline-pipeline-shared-state&gt;.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/pipeline/quit.rst#L14-L15) |
| <a id="doc-446b96efdd92d"></a><code>role</code> | <code>See the :ref:cuda::make_pipeline example &lt;libcudacxx-extended-api-synchronization-pipeline-pipeline-make-pipeline-example&gt;.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/pipeline/role.rst#L32-L32) |
| <a id="doc-15f35a9b654cc"></a><code>thread_groups</code> | <code>cuda::std::size_t size() const { return 1; } cuda::std::size_t thread_rank() const { return 0; } void sync() const {} };</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/thread_groups.rst#L59-L62) |
| <a id="doc-1879ce692c381"></a><code>shared_state</code> | <code>the threads participating in the cuda::pipeline. Scope cannot be cuda::thread_scope_thread.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/pipeline/shared_state.rst#L35-L35) |

</details>

<details>
<summary>主、次 kernel 通过设备依赖信号和消费者等待配合；可提前调度并不允许提前读尚未发布的数据。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-42ee3ac7fca87"></a><code>Using dependent launch in CUTLASS</code> | <code>Note that this only adds PDL-related instructions to the _kernels_, but to actually allow a dependent launch, you must also run your GEMM kernel with PDL:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/dependent_kernel_launch.md?plain=1#L28-L29) |

</details>

<details>
<summary>从 start 生成 width 位的掩码。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-5ef03c94f0ad3"></a><code>bitmask</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/bit/bitmask.rst#L70-L70) |

</details>

<details>
<summary>以运行时领取后续工作减少静态末波；领取者、分工粒度、返回值和安全终止按原接口。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-0bf7e5ebbbc3b"></a><code>work_stealing</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/work_stealing.rst#L103-L103) |

</details>

<details>
<summary>倒转位序。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-7f6130d53fb58"></a><code>bit_reverse</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/bit/bit_reverse.rst#L68-L68) |

</details>

<details>
<summary>候选配置先按可编译性、显存/共享内存和问题形状筛选，再独立校验与实测；保存 shape 与环境以复用调优结果。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-928ef97d252ed"></a><code>autotuning_gemm</code> | <code>Different inputs (shapes, data types, etc.) typically require different kernel parameters to achieve optimal performance.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/autotuning_gemm.rst#L19-L19) |

</details>

<details>
<summary>判定/求输入附近的 2 的幂。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-bcc4c68845f10"></a><code>pow2</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/pow2.rst#L66-L66) |

</details>

<details>
<summary>区分 C++ 数值类型、packed sub-byte reference、array 与位宽；指针加一的对象粒度由具体表示决定。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-5de585074a69b"></a><code>Array</code> | <code>CUTLASS_PRAGMA_UNROLL // required to ensure array remains in registers for (auto x : elements) { printf(&quot;%d, %f&quot;, int64_t(x), double(x)); // explictly convert to int64_t or double }</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/fundamental_types.md?plain=1#L96-L99) |

</details>

<details>
<summary>原子操作和 fence 分别带 memory order 与 thread_scope；host/device 互见性还依内存可访问性与执行顺序。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-67ee8133d84bc"></a><code>memory_model</code> | <code>*val returned from cudaDeviceGetP2PAttribute(&amp;val, cudaDevP2PAttrNativeAtomicSupported, srcDev, dstDev) &lt;https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html#group__CUDART__TYPES_1g2f597e2acceab33f60bd61c41fea0c1b&gt;__ between each accessing srcDev and the GPU where the object resides, dstDev, is 1, or</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory_model.rst#L79-L79) |
| <a id="doc-8316b368e0312"></a><code>fetch_max</code> | <code>.. _libcudacxx-extended-api-synchronization-atomic-atomic-fetch-max:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/atomic/fetch_max.rst#L1-L1) |
| <a id="doc-fb0ae19783e65"></a><code>fetch_min</code> | <code>.. _libcudacxx-extended-api-synchronization-atomic-atomic-fetch-min:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/atomic/fetch_min.rst#L1-L1) |
| <a id="doc-d4375ea4004d7"></a><code>atomic_thread_fence</code> | <code>.. _libcudacxx-extended-api-synchronization-atomic-atomic-thread-fence:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/atomic/atomic_thread_fence.rst#L1-L1) |
| <a id="doc-ed015d88326ed"></a><code>execution_model</code> | <code>A CUDA API call shall eventually either return or ensure at least one device thread makes progress.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/execution_model.rst#L159-L159) |

</details>

<details>
<summary>参考计算、host/device tensor 与测试辅助功能由 tools/util 提供；可用作正确性 oracle 而非库 kernel 计时。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-d788f17508888"></a><code>utilities</code> | <code>Note: This document discusses utilities commonly used with code that targets CUTLASS 2.x.</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/utilities.md?plain=1#L5-L5) |

</details>

<details>
<summary>发行版决定 Python/架构/操作支持；回本文件依赖或功能表的原列逐版核，未列目标不外推。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-cb58972cf8afc"></a><code>overview</code> | <code>By providing Python-based DSLs to the powerful CUTLASS C++ template library, it enables faster iteration, easier prototyping, and a gentler learning curve for high-performance linear algebra on NVIDIA GPUs.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/overview.rst#L7-L9) |
| <a id="doc-dccbebebc5e8c"></a><code>faqs</code> | <code>CuTe DSL will support all NVIDIA GPU architectures starting with NVIDIA Ampere Architecture (SM80).</code> | <code>CUTLASS 4.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/faqs.rst#L77-L77) |
| <a id="doc-294a7f0505447"></a><code>dsl_introduction</code> | <code>False — No automatic expansion; Python flow control must be handled manually or avoided.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.rst#L53-L53) |
| <a id="doc-06c98325d22d6"></a><code>functionality</code> | <code>For dependency version requirements, refer to the :doc:quick_start section.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/functionality.rst#L6-L6) |
| <a id="doc-2746dd05e4838"></a><code>limitations</code> | <code>Only a specific subset of Python types are supported as dynamic values</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/limitations.rst#L49-L49) |
| <a id="doc-fff25d4d46268"></a><code>quick_start</code> | <code>The CUTLASS DSL 4.0 release currently supports Linux and Python 3.12 only. To install CUTLASS DSLs (limited to CuTe DSL for now), use the following command</code> | <code>Python 3.12</code>, <code>CUDA Toolkit 12.9</code> | [原文](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/pythonDSL/quick_start.rst#L6-L6) |
| <a id="doc-3eb6e6a219185"></a><code>functionality</code> | <code>The CUTLASS DSL 4.0 release supports Python 3.12 only. It shares the same driver requirements as the CUDA Toolkit 12.9 &lt;https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html&gt;__.</code> | <code>Python 3.12</code>, <code>CUDA Toolkit 12.9</code> | [原文](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/pythonDSL/functionality.rst#L6-L7) |
| <a id="doc-26bf723dfcd69"></a><code>quick_start</code> | <code>The CUTLASS DSL 4.4 release currently supports Linux and Python 3.10 - 3.13 only. To install CUTLASS DSLs (limited to CuTe DSL for now), use the following command</code> | <code>Python 3.10</code>, <code>CUDA Toolkit 12.9</code>, <code>CUDA Toolkit 13.1</code> | [原文](https://github.com/NVIDIA/cutlass/blob/73c59c055c0fec87792470dbf33325158113db5e/media/docs/pythonDSL/quick_start.rst#L6-L6) |
| <a id="doc-20a0ba457ce9c"></a><code>quick_start</code> | <code>The CUTLASS DSL 4.4 release currently supports Linux and Python 3.10 - 3.14 only.</code> | <code>Python 3.10</code>, <code>CUDA Toolkit 12.9</code>, <code>CUDA Toolkit 13.1</code> | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/quick_start.rst#L9-L9) |
| <a id="doc-e912e3bcc1333"></a><code>quick_start</code> | <code>The CUTLASS DSL 4.4 release currently supports Linux and Python 3.10 - 3.14 only. To install CUTLASS DSLs (limited to CuTe DSL for now), use the following command</code> | <code>Python 3.10</code>, <code>CUDA Toolkit 12.9</code>, <code>CUDA Toolkit 13.1</code> | [原文](https://github.com/NVIDIA/cutlass/blob/b46b16d003484063bca4ed365e44095c4c6ed633/media/docs/pythonDSL/quick_start.rst#L6-L6) |
| <a id="doc-ef1678c8d3d8e"></a><code>Functionality</code> | <code>Note : CUTLASS-3 requires users to use CUDA 11.4 or newer, and SM70 or newer, for the target toolkit and architecture, respectively.</code> | <code>CUDA 11.4</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/functionality.md?plain=1#L7-L7) |

</details>

<details>
<summary>同时计算输入的 sine/cosine。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-cbae1ffeadd8f"></a><code>sincos</code> | <code>If available, the functionality is implemented by compiler builtins, otherwise fallbacks to cuda::std::sin(value) and cuda::std::cos(value).</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/sincos.rst#L46-L46) |

</details>

<details>
<summary>向上取最近的给定倍数。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-27eb3a36898da"></a><code>round_up</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/round_up.rst#L62-L62) |

</details>

<details>
<summary>向下取最近的给定倍数。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-80da1d0d0ba11"></a><code>round_down</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/round_down.rst#L58-L58) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/13_two_tensor_op_fusion。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-ae99f1ab43127"></a><code>Implementation Details</code> | <code>In order to run two GEMM/Convs in a single kernel, the example requires the same number of threadblocks are used across 2 GEMMs/Convs. This also ensures the same threadblock tile M across 2 GEMMs/Convs.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/13_two_tensor_op_fusion/README.md?plain=1#L26-L28) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/40_cutlass_py/customizable。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-a0e79430c3dda"></a><code>Conv2d F32 Fprop</code> | <code>Example 2: SM80_Device_Conv2d_Fprop_Optimized_ImplicitGemm_tf32nhwc_tf32nhwc_f32nhwc_tensor_op_f32_align2</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/examples/40_cutlass_py/customizable/README.md?plain=1#L95-L95) |
| <a id="doc-13eda25d150c9"></a><code>Copyright</code> | <code>1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/40_cutlass_py/customizable/README.md?plain=1#L178-L179) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/40_cutlass_py。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-6b3f2ed193d45"></a><code>Copyright</code> | <code>1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/40_cutlass_py/README.md?plain=1#L15-L16) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/44_multi_gemm_ir_and_codegen。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-6622b99f2153f"></a><code>README</code> | <code>This example provides utilities for generating back-to-back (B2B) GEMMs using CUTLASS.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/44_multi_gemm_ir_and_codegen/README.md?plain=1#L1-L1) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/55_hopper_mixed_dtype_gemm。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-50062acbd7fc2"></a><code>Performance</code> | <code>The scale only mode for fp8 x int4 is significantly slower than direct conversion mode. There is a lookup-table workaround targeting this mode, as shown in 55_hopper_int4_fp8_gemm.cu. To use this feature, use cutlass::Array&lt;ElementScale, 8&gt; as the scale type in the collective builder. However, it requires modifications to the encoding of quantized weights and scale factors. Also, scale with zero point mode is not supported for now.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/55_hopper_mixed_dtype_gemm/README.md?plain=1#L15-L15) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/59_ampere_gather_scatter_conv。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-75dd9915f8774"></a><code>Implementing gather/scatter and dense convolution with the same kernel</code> | <code>Functionality and correctness of the implemented kernel, as a virtue of using CuTe and off the shelf CUTLASS collectives, only relies on the logical consistency of the layouts of input and output tensors.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/59_ampere_gather_scatter_conv/README.md?plain=1#L101-L106) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/63_hopper_gemm_with_weight_prefetch。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-e8209662badcd"></a><code>Copyright</code> | <code>1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/63_hopper_gemm_with_weight_prefetch/README.md?plain=1#L92-L93) |
| <a id="doc-ce9854bdcb209"></a><code>Getting started</code> | <code>As for other GEMM parameters, Thread Block Cluster larger than 1 CTA are not yet supported, and obviously the kernel layer implementation is warp specialized and uses the TMA, and other kernel layers or collectives require reimplementation.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/examples/63_hopper_gemm_with_weight_prefetch/README.md?plain=1#L47-L49) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/65_distributed_gemm。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-db7d914b6db84"></a><code>Minimum software</code> | <code>Like all other CUTLASS examples, the NVIDIA driver, runtime, and CUDA Toolkit are required.</code> | <code>CUDA Toolkit 12.6</code> | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/65_distributed_gemm/REQUIREMENTS.md?plain=1#L16-L16) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/69_hopper_mixed_dtype_grouped_gemm。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-51bf8d68669d9"></a><code>README</code> | <code>This example extends Example 55 to support Grouped GEMMs in CUTLASS.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/69_hopper_mixed_dtype_grouped_gemm/README.md?plain=1#L1-L1) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/77_blackwell_fmha。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-bd8242f5081fa"></a><code>FMHA for Blackwell: Forward</code> | <code>It supports HeadDims of 32, 64, and 128, and fp8, fp16, and bf16 input data types.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/examples/77_blackwell_fmha/README.md?plain=1#L4-L4) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/82_blackwell_distributed_gemm。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-7e8d0fd16c3eb"></a><code>Minimum software</code> | <code>Like all other CUTLASS examples, the NVIDIA driver, runtime, and CUDA Toolkit are required.</code> | <code>CUDA Toolkit 12.8</code> | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/82_blackwell_distributed_gemm/REQUIREMENTS.md?plain=1#L16-L16) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/88_hopper_fmha。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-19a13e8c6e5fb"></a><code>CUTLASS Hopper FMHA Example</code> | <code>Backward pass kernels (fp16 only) support head dims 32, 64, and 128, and all support warp-specialized cooperative schedules.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/88_hopper_fmha/README.md?plain=1#L14-L15) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/93_blackwell_low_latency_gqa。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-6f564f880277d"></a><code>in cutlass top level directory</code> | <code>mkdir build &amp;&amp; cd build cmake .. -DCUTLASS_NVCC_ARCHS=100a -DCUTLASS_ENABLE_TESTS=OFF -DCUTLASS_ENABLE_EXAMPLES=ON -DCUTLASS_ENABLE_LIBRARY=OFF cd examples/93_blackwell_low_latency_gqa make</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/93_blackwell_low_latency_gqa/readme.md?plain=1#L19-L22) |
| <a id="doc-c4a52a35ea2d8"></a><code>in cutlass top level directory</code> | <code>mkdir build &amp;&amp; cd build cmake .. -DCUTLASS_NVCC_ARCHS=100a -DCUTLASS_ENABLE_TESTS=OFF -DCUTLASS_ENABLE_EXAMPLES=ON -DCUTLASS_ENABLE_LIBRARY=OFF cd examples/93_blackwell_low_latency_gqa make ./93_blackwell_low_latency_gqa --kvL 8192 --kvH 8 --qH 64 --BS 1</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/73c59c055c0fec87792470dbf33325158113db5e/examples/93_blackwell_low_latency_gqa/readme.md?plain=1#L7-L11) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/python/deprecated。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-bc98b58dc2597"></a><code>Examples of using the CUTLASS Python interface</code> | <code>Shows how declare, configure, compile, and run a CUTLASS GEMM using the Python interface</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/deprecated/README.md?plain=1#L5-L5) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples/python。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-faeac56b117ad"></a><code>Examples of using the CUTLASS Python interface</code> | <code>Shows how declare, configure, compile, and run a CUTLASS GEMM using the Python interface</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/examples/python/README.md?plain=1#L5-L5) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 examples。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-f0a5cffaadffc"></a><code>CUTLASS - Programming Examples</code> | <code>&gt; [!IMPORTANT] &gt; ### ⚠️ Not for Benchmarking! ⚠️ &gt; &gt; These examples are designed solely for demonstrating CUTLASS functionality and may NOT optimized for performance benchmarking.</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/README.md?plain=1#L3-L6) |
| <a id="doc-88d58750a71e6"></a><code>CUTLASS - Programming Examples</code> | <code>example demonstrating how to run group convolution kernels using functions and data structures provided by CUTLASS using tensor cores</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/examples/README.md?plain=1#L173-L173) |

</details>

<details>
<summary>固定版 CUTLASS 的示例/接口表将具体 variant 放在项目目录 media/docs。按实际章节与列出的类型、构建目标、配置限定；性能文字保留原基线。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-9d0084411861a"></a><code>CUTLASS 3.0</code> | <code>To support a wide variety of applications, CUTLASS provides extensive support for mixed-precision computations, providing specialized data-movement and multiply-accumulate abstractions for 8-bit integer, half-precision floating point (FP16), single-precision floating point (FP32), and double-precision floating point (FP64) types. Furthermore, CUTLASS exploits the _Tensor Cores_ and asynchronous</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/doxygen_mainpage.md?plain=1#L15-L19) |

</details>

<details>
<summary>在相同 target 上缩小触发 shape，按 CLC work id 或 pair/barrier 的各发起组记录进度；编译及 static trace 与实际 hang 分开。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-bb28b4f26f3bc"></a><code>debugging</code> | <code>For users familiar with MLIR and compilers, CuTe DSL supports dumping the Intermediate Representation (IR).</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/pythonDSL/cute_dsl_general/debugging.rst#L66-L66) |
| <a id="doc-bc6f8c0067151"></a><code>debugging</code> | <code>compiled_foo = cute.compile(foo, ...) print(f&quot;PTX: {compiled_foo.__ptx__}&quot;) with open(&quot;foo.cubin&quot;, &quot;wb&quot;) as f:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/debugging.rst#L131-L133) |

</details>

<details>
<summary>多 stage 生产/消费借助 pipeline state 的 idx/phase 区分 full/empty；stage 重用需等待旧消费完成。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-1531058c15abc"></a><code>Asynchronous pipelines</code> | <code>As a result, we have developed asynchronous Pipeline classes.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/pipeline.md?plain=1#L75-L76) |

</details>

<details>
<summary>宿主、设备与两端可调用的函数从修饰符区分。模板与架构门禁需在实际翻译单元验证。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-2d113bb71030c"></a><code>Return multiple values by struct or tuple</code> | <code>(Please note that cute::tuple does not work for all the types that work in std::tuple.</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/programming_guidelines.md?plain=1#L464-L465) |

</details>

<details>
<summary>异步搬运与 barrier 的 arrival 和 transaction 分开记账；tx 型接口按搬运字节完成，consumer 在 phase 完成后读 shared。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-2caa56a5fd570"></a><code>barrier_expect_tx</code> | <code>#if defined(__CUDA_MINIMUM_ARCH__) &amp;&amp; __CUDA_MINIMUM_ARCH__ &lt; 900 static_assert(false, &quot;Insufficient CUDA Compute Capability: cuda::device::memcpy_expect_tx is not available.&quot;);</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/barrier/barrier_expect_tx.rst#L42-L43) |
| <a id="doc-35ae7d1da76aa"></a><code>pipeline_producer_commit</code> | <code>.. _libcudacxx-extended-api-synchronization-pipeline-pipeline-pipeline-producer-commit:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/pipeline/pipeline_producer_commit.rst#L1-L1) |
| <a id="doc-6933302d66028"></a><code>barrier_native_handle</code> | <code>Returns a pointer to the native handle of a :ref:cuda::barrier &lt;libcudacxx-extended-api-synchronization-barrier&gt; if its scope is cuda::thread_scope_block and it is allocated in shared memory.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/barrier/barrier_native_handle.rst#L13-L14) |
| <a id="doc-639e28c7366e9"></a><code>memcpy_async</code> | <code>and destination are both required to be aligned on cuda::aligned_size_t::align, else the behavior is undefined.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/asynchronous_operations/memcpy_async.rst#L98-L99) |
| <a id="doc-3e0cdec1a275a"></a><code>memcpy_async_tx</code> | <code>const unsigned int uniform_warp_id = __shfl_sync(0xFFFFFFFF, warp_id, 0); // broadcast from lane 0 return (uniform_warp_id == 0 &amp;&amp; cuda::ptx::elect_sync(0xFFFFFFFF)); // elect a leader thread among warp 0 }</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/asynchronous_operations/memcpy_async_tx.rst#L65-L67) |
| <a id="doc-bc1cc7218145a"></a><code>barrier_arrive_tx</code> | <code>cuda::device::barrier_arrive_tx returns the constructed arrival_token object.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/barrier/barrier_arrive_tx.rst#L48-L48) |

</details>

<details>
<summary>把给定 bitfield 移到低位返回。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-b91eb70e47945"></a><code>bitfield_extract</code> | <code>The function extracts a bitfield from a value and returns it in the lower bits.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/bit/bitfield_extract.rst#L18-L18) |

</details>

<details>
<summary>指针的数值、所属内存空间、是否可由某处理器访问和可重新绑定的类型分别核；只在该函数声明的范围使用。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-95bd278355e64"></a><code>is_pointer_accessible</code> | <code>A __device__ global array or variable cannot be used directly from host code without first retrieving its address with cudaGetSymbolAddress().</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory/is_pointer_accessible.rst#L41-L41) |
| <a id="doc-4657b81a8ea30"></a><code>discard_memory</code> | <code>Discard modified cache lines without writing back the cached data to memory. The functionality enables using global memory as temporary scratch space. Does not generate any HW store operations.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory/discard_memory.rst#L13-L13) |
| <a id="doc-f0f184ab732ac"></a><code>get_device_address</code> | <code>cuda::get_device_address returns a valid pointer to a device object.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory/get_device_address.rst#L17-L17) |
| <a id="doc-004de3b348338"></a><code>is_address_from</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory/is_address_from.rst#L113-L113) |

</details>

<details>
<summary>按参数的静态/动态信息生成 JIT 签名；显式 compile、缓存选项或 AOT 导出各有 ABI，运行时传参要与导出函数匹配。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-aa0da75b79ce1"></a><code>dsl_jit_arg_generation</code> | <code>1. Static arguments hold values that are known at compile time. It is not included in the generated JIT function signature.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/dsl_jit_arg_generation.rst#L28-L28) |
| <a id="doc-398e6c99dab40"></a><code>dsl_ahead_of_time_compilation</code> | <code>1. cute.Tensor is a dynamic tensor type that only contains dynamic shapes and strides in its ABI representation. As a result, different compilations may produce different tensor ABIs. This is why declarations for each tensor type are included in the generated header file.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/dsl_ahead_of_time_compilation.rst#L217-L217) |
| <a id="doc-861caadd9af84"></a><code>dsl_jit_caching</code> | <code>When cute.compile is called, it compiles the kernel and returns a JIT Executor instance.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/dsl_jit_caching.rst#L14-L14) |
| <a id="doc-54e94a59ea926"></a><code>dsl_jit_compilation_options</code> | <code>jit_executor_with_opt_level_2 = cute.compile(add, 1, 2, options=&quot;--opt-level 2&quot;) jit_executor_with_opt_level_1 = cute.compile(add, 1, 2, options=&quot;--opt-level 1&quot;) jit_executor_with_enable_assertions = cute.compile(add, 1, 2, options=&quot;--enable-assertions&quot;) jit_executor_with_keep_cubin = cute.compile(add, 1, 2, options=&quot;--keep-cubin&quot;) jit_executor_with_keep_ptx = cute.compile(add, 1, 2, options=&quot;--keep-ptx&quot;)</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/dsl_jit_compilation_options.rst#L74-L78) |
| <a id="doc-ad6a9f182f9a4"></a><code>dsl_jit_compilation_options</code> | <code>jit_executor_with_opt_level_2 = cute.compile(add, 1, 2, options=&quot;--opt-level 2&quot;) jit_executor_with_opt_level_1 = cute.compile(add, 1, 2, options=&quot;--opt-level 1&quot;) jit_executor_with_enable_device_assertions = cute.compile(add, 1, 2, options=&quot;--enable-assertions&quot;) jit_executor_with_keep_cubin = cute.compile(add, 1, 2, options=&quot;--keep-cubin&quot;) jit_executor_with_keep_ptx = cute.compile(add, 1, 2, options=&quot;--keep-ptx&quot;)</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/147f5673d0c1c3dcf66f78d677fd647e4a020219/media/docs/pythonDSL/cute_dsl_general/dsl_jit_compilation_options.rst#L74-L78) |
| <a id="doc-17e14b8414bc0"></a><code>dsl_jit_compilation_options</code> | <code>jit_executor_with_opt_level_2 = cute.compile(add, 1, 2, options=&quot;--opt-level 2&quot;) jit_executor_with_opt_level_1 = cute.compile(add, 1, 2, options=&quot;--opt-level 1&quot;) jit_executor_with_enable_device_assertions = cute.compile(add, 1, 2, options=&quot;--enable-device-assertions&quot;)</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/pythonDSL/cute_dsl_general/dsl_jit_compilation_options.rst#L48-L50) |

</details>

<details>
<summary>接受 signed 或 unsigned 整数并按声明的表示求相反数。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-705ebb107c153"></a><code>neg</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/neg.rst#L53-L53) |

</details>

<details>
<summary>支持表的 SM100、SM120 等章节各有自己的 dtype、layout、MMA 与 schedule 条件；保留该版本的明确行。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-b9bbd1a298d4f"></a><code>Building a Block Scaled Kernel</code> | <code>From the valid type and layout combinations Table 3, we see that only row 3 can support mx_float4_txmx_float4_t combination with NT layout. As a result, we need to use the tcgen05.mma.kind:mxf8f6f4 instruction. Additionally, in order to use tcgen05.mma.kind:mxf8f6f4, we see that A and B tensors both should be 128-element aligned.</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/blackwell_functionality.md?plain=1#L395-L397) |

</details>

<details>
<summary>整数/枚举作向上整除。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-28a2fb2b0de92"></a><code>ceil_div</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/ceil_div.rst#L73-L73) |

</details>

<details>
<summary>整数的 base 2/10 对数。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-b38d36d59b94a"></a><code>ilog</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/ilog.rst#L72-L72) |

</details>

<details>
<summary>文中 SM100 的 tcgen05 与 SM90a 的 128-thread WGMMA 使用不同的 D 存储、协作组和完成协议；沿该篇的架构与 atom 查。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-9db0f156e43fe"></a><code>tcgen05_programming</code> | <code>Tcgen05 MMA instructions requires us to stage A input operands in Shared Memory (SMEM) or Tensor Memory (TMEM), and B input operands in SMEM. The accumulator is always stored in TMEM.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/mma_docs/tcgen05_programming.rst#L30-L31) |
| <a id="doc-0555fb672e709"></a><code>wgmma_programming</code> | <code>WGMMA instructions require us to stage B input operands in Shared Memory (SMEM), while A input operands can be sourced from either SMEM or registers (RMEM).</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/mma_docs/wgmma_programming.rst#L42-L43) |

</details>

<details>
<summary>新旧 GEMM 适配器与布局/调用接口有代际边界；迁移时选现版本 device/kernel API。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-875df335e4607"></a><code>Device API design differences</code> | <code>In CUTLASS 2.x, the Device API was more closely tied to the Kernel API. In CUTLASS 3.0, the Device API accepts any kernel type that meets the Kernel API interface requirements. CUTLASS 3.0&#x27;s Device API code is parameterized by the kernel type, but this code is *generic*; the same code works for any kernel type.</code> | <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/cutlass_3x_backwards_compatibility.md?plain=1#L55-L60) |

</details>

<details>
<summary>求整数平方根并向下取整。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-5d689dcec7e40"></a><code>isqrt</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/isqrt.rst#L54-L54) |

</details>

<details>
<summary>用 source 的低 width 位替换 destination 选定区域。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-0b80caf3af1f1"></a><code>bitfield_insert</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/bit/bitfield_insert.rst#L72-L72) |

</details>

<details>
<summary>用接口显式检验或构造指针对齐/范围；提供 aligned_size 承诺前应检查实际地址及长度。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-0b65960e0301f"></a><code>is_aligned</code> | <code>The function is similar to the C++ standard library function cuda::std::is_sufficiently_aligned() &lt;https://en.cppreference.com/w/cpp/memory/is_sufficiently_aligned.html&gt;__ from the &lt;cuda/std/memory&gt; header. The differences are the following:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory/is_aligned.rst#L34-L34) |
| <a id="doc-229faad097784"></a><code>align_down</code> | <code>__global__ void kernel(int* ptr) { auto ptr_align16 = cuda::align_down(ptr, 16);</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory/align_down.rst#L50-L51) |
| <a id="doc-f4b156c43eeb5"></a><code>align_up</code> | <code>__global__ void kernel(int* ptr) { auto ptr_align16 = cuda::align_up(ptr, 16);</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory/align_up.rst#L50-L51) |
| <a id="doc-6732200f786f1"></a><code>ptr_in_range</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory/ptr_in_range.rst#L61-L61) |
| <a id="doc-2570ac20646d4"></a><code>aligned_size</code> | <code>template &lt;cuda::std::size_t Alignment&gt; struct cuda::aligned_size_t { static constexpr cuda::std::size_t align = Align;</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory/aligned_size.rst#L10-L12) |

</details>

<details>
<summary>结构参数的成员需能 lowering 为支持的 DSL 类型；受约束整数可携带 divisibility，普通 Python 对象有不同的 tracing 规则。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-fbbcd98361ead"></a><code>types</code> | <code>get_divisibility() - Returns the divisibility constraint of the value</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/types.rst#L31-L31) |
| <a id="doc-7b9492e8ceae2"></a><code>dsl_struct_types</code> | <code>&#124;DSL&#124; supports several struct-like Python types as JIT function arguments.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/dsl_struct_types.rst#L6-L6) |

</details>

<details>
<summary>给出非负整数乘积的高半部分。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-3d5987b9f225b"></a><code>mul_hi</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/mul_hi.rst#L60-L60) |

</details>

<details>
<summary>给指针或内存区附上访存属性；它是特定访问策略，读写同步和地址有效性仍由调用端保证。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-1725fb61088d8"></a><code>associate_access_property</code> | <code>Associate an :ref:cuda::access_property &lt;libcudacxx-extended-api-memory-access-properties-access-property&gt; to the input pointer, such that subsequent memory operations with the returned pointer *or* pointers derived from it *may* apply the access property.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory_access_properties/associate_access_property.rst#L14-L14) |
| <a id="doc-818af273ba266"></a><code>annotated_ptr</code> | <code>If Property is :ref:cuda::access_property::shared &lt;libcudacxx-extended-api-memory-access-properties-access-property-shared&gt;, then ptr must be a generic pointer that is a valid pointer to the *shared memory* address space.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory_access_properties/annotated_ptr.rst#L157-L157) |
| <a id="doc-f9c5784f97d03"></a><code>apply_access_property</code> | <code>ShapeT is either size_t or :ref:cuda::aligned_size_t &lt;libcudacxx-extended-api-memory-aligned-size&gt;.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory_access_properties/apply_access_property.rst#L22-L22) |
| <a id="doc-7a63067de4b5d"></a><code>access_property</code> | <code>The cuda::access_property::normal hints that the pointer points to the global address space *and* the memory will be accessed with &quot;normal frequency&quot;, while cuda::access_property::global only hints that the pointer points to the global address-space, it does not hint about how frequent the accesses will be.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/memory_access_properties/access_property.rst#L89-L91) |

</details>

<details>
<summary>绝对值用无符号结果表示。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-0fdec4b3a5b16"></a><code>uabs</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/uabs.rst#L52-L52) |

</details>

<details>
<summary>计算整数乘方。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-9f1fd61d8c6dc"></a><code>ipow</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/ipow.rst#L57-L57) |

</details>

<details>
<summary>该 libcudacxx/CUB/Thrust 接口或开发说明中的具名实体见本行；其作用域以原组件为限，通用算法声明不证明该输入的设备运行。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-d7d23ef181b49"></a><code>macro</code> | <code>+----------------------+-------------------------------------------------------------------------------------------------------------------+ &#124; __cccl_ptx_isa &#124; PTX ISA version available with the current CUDA compiler, e.g. PTX ISA 8.4 (840) is available from CUDA 12.4 &#124; +----------------------+-------------------------------------------------------------------------------------------------------------------+</code> | <code>CUDA 12.4</code>, <code>CUDA 12.2</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cccl/development/macro.rst#L82-L84) |
| <a id="doc-97dccf553083e"></a><code>build_and_bisect_tools</code> | <code>--lit-precompile-tests - space separated libcudacxx lit test paths to precompile (no run). Paths are relative to libcudacxx/test/libcudacxx/.</code> | <code>cuda 12.3</code>, <code>cuda 12.9</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cccl/development/build_and_bisect_tools.rst#L22-L23) |
| <a id="doc-f4a1d348f2b1c"></a><code>requirements</code> | <code>.. _libcudacxx-setup-requirements:</code> | <code>CUDA 10.2</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/setup/requirements.rst#L1-L1) |
| <a id="doc-b26f2e1eddd25"></a><code>binary_semaphore</code> | <code>An object of type cuda::binary_semaphore or cuda::std::binary_semaphore, shall not be accessed concurrently by CPU and GPU threads unless:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/binary_semaphore.rst#L26-L27) |
| <a id="doc-4fbd6d0e52dd0"></a><code>counting_semaphore</code> | <code>An object of type cuda::counting_semaphore or cuda::std::counting_semaphore, shall not be accessed concurrently by CPU and GPU threads unless:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/counting_semaphore.rst#L22-L23) |
| <a id="doc-5cd22c6a55afa"></a><code>lower_level_api</code> | <code>CUDA ensures that all kernels synchronized with this CUDA stream will only be executed once all prerequisites have been fulfilled (e.g., preceding tasks, data transfers, etc.).</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cudax/stf/lower_level_api.rst#L63-L70) |
| <a id="doc-8f4c619e78c04"></a><code>tuning</code> | <code>If only the mean or max are larger than 1.0, the variant may perform better in most runtime workloads, but regress in others.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cub/tuning.rst#L454-L454) |
| <a id="doc-195c02eba1c04"></a><code>nvtx</code> | <code>Only the public APIs available in the &lt;cub/device/device_xxx.cuh&gt; headers are annotated, excluding direct calls to the dispatch layer.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cub/developer/nvtx.rst#L11-L12) |
| <a id="doc-4242fb0e67743"></a><code>setup</code> | <code>Operating Systems: Linux (tested on Ubuntu 20.04+) or Windows 10/11 (with WSL2 support)</code> | <code>Python 3.9</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/python/setup.rst#L16-L16) |
| <a id="doc-fce070e9b126f"></a><code>cmake_options</code> | <code>Options applicable only when THRUST_ENABLE_MULTICONFIG is disabled.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/thrust/developer/cmake_options.rst#L38-L39) |
| <a id="doc-8360ad69c339d"></a><code>test_overview</code> | <code>Similarly, any thrust algorithms that executed on the device must be invoked with the c2h::device_policy execution policy (not shown here) to support the same edge cases.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cub/test_overview.rst#L95-L96) |
| <a id="doc-d698c9b2f4da7"></a><code>init</code> | <code>The friend function cuda::barrier::init may be used to initialize an :ref:cuda::barrier &lt;libcudacxx-extended-api-synchronization-barrier&gt; that has not been initialized.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/barrier/init.rst#L22-L23) |
| <a id="doc-afbe1643e899f"></a><code>building_and_testing</code> | <code>This will build and run all tests within RELATIVE_PATH_TO_TEST_OR_SUBFOLDER which must be a valid path within the CCCL.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/setup/building_and_testing.rst#L16-L16) |
| <a id="doc-1bb5d2e4069b8"></a><code>predefined</code> | <code>Thrust provides the following additional function objects:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/thrust/api_docs/function_objects/predefined.rst#L7-L7) |
| <a id="doc-a94cf1a339d21"></a><code>is_floating_point</code> | <code>Users are allowed to specialize the variable template for their own types, but CCCL does not provide support for any issues arising from that.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/type_traits/is_floating_point.rst#L19-L19) |
| <a id="doc-84cafd66f77a3"></a><code>in_range</code> | <code>__global__ void in_range_kernel() { // unsigned integers assert(cuda::in_range(5u, 1u, 10u)); // 5 is in the range [1, 10] assert(!cuda::in_range(15u, 1u, 10u)); // 15 is NOT in the range [1, 10] assert(cuda::in_range(1u, 1u, 10u)); // 1 is in the range [1, 10] assert(cuda::in_range(10u, 1u, 10u)); // 10 is in the range [1, 10] assert(cuda::in_range(10u, 10u, 10u)); // 10 is in the range [10, 10]</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/utility/in_range.rst#L58-L64) |
| <a id="doc-819449c5a2b11"></a><code>README</code> | <code>cmake -S . -B build -DCCCL_ENABLE_EXAMPLES=ON -DCCCL_ENABLE_THRUST=OFF -DCCCL_ENABLE_CUB=OFF -DCCCL_ENABLE_LIBCUDACXX=OFF -DCCCL_ENABLE_TESTING=OFF cmake --build build ctest --test-dir build --output-on-failure</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/examples/README.md?plain=1#L9-L11) |
| <a id="doc-cda99e8389420"></a><code>pcg64</code> | <code>cuda::pcg64 is a 128-bit state PCG XSL RR 128/64 engine that produces 64-bit unsigned integer outputs. It has a period of 2^128 and supports logarithmic-time discard. cuda::pcg64 models the UniformRandomBitGenerator &lt;https://en.cppreference.com/w/cpp/named_req/UniformRandomBitGenerator&gt;_ named requirement.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/random/pcg64.rst#L8-L10) |
| <a id="doc-36b6508d2c3a7"></a><code>proclaim_return_type</code> | <code>cuda::proclaim_return_type ==============================</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/functional/proclaim_return_type.rst#L3-L4) |
| <a id="doc-b7ae1648623e7"></a><code>vector_tuple_protocol</code> | <code>cuda::std::get&lt;I&gt;(v) returns a reference to the element at index I of the vector type v.</code> | <code>CUDA Toolkit 13.0</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/vector_tuple_protocol.rst#L14-L14) |
| <a id="doc-13fc2720aadac"></a><code>operator_properties</code> | <code>cuda::std::minus, cuda::std::divides, and cuda::std::modulus do not have identity elements.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/functional/operator_properties.rst#L206-L206) |
| <a id="doc-0ba845e76ee13"></a><code>static_for</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/utility/static_for.rst#L89-L89) |
| <a id="doc-06de7ab32b9d4"></a><code>custom_data_interface</code> | <code>if (memory_node == data_place::host) { // Fallback to a synchronous method as there is no asynchronous host allocation API cuda_safe_call(cudaStreamSynchronize(stream));</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cudax/stf/custom_data_interface.rst#L180-L182) |
| <a id="doc-33c54e1af5c10"></a><code>latch</code> | <code>is 1, or it is in CPU memory and the hostNativeAtomicSupported property &lt;https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaDeviceProp.html#structcudaDeviceProp_1ef82fd7d1d0413c7d6f33287e5b6306f&gt;_ is 1.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/synchronization_primitives/latch.rst#L24-L26) |
| <a id="doc-d64a300a2d5ec"></a><code>getting</code> | <code>libcu++ is included in the NVIDIA HPC SDK and the CUDA Toolkit. It is on the default include path. Today, there is no shared library component to libcu++; it&#x27;s all header-only. No additional compiler flags are needed.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/setup/getting.rst#L9-L11) |
| <a id="doc-6399251a9b59a"></a><code>vector_types</code> | <code>long1, long2, long3, long4, and alignment variants in CUDA Toolkit 13.0+.</code> | <code>CUDA Toolkit 13.0</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/type_traits/vector_types.rst#L30-L30) |
| <a id="doc-52ae174f8c9ab"></a><code>systems</code> | <code>return thrust::adjacent_difference(select_system(system1, system2), first, last, result);</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/thrust/developer/systems.rst#L249-L249) |
| <a id="doc-0a37e4ddeeeff"></a><code>Algorithm policy wrappers</code> | <code>Also in this specialization, we use the CUB_DEFINE_SUB_POLICY_GETTER macro to easily define functions that return the aforementioned subpolicies using the function style:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c/parallel/src/util/runtime_policy_readme.md?plain=1#L76-L77) |
| <a id="doc-ea149a9b25040"></a><code>CUDA Runtime API</code> | <code>cudaGraphAddMemsetNode, cudaStreamCreateWithFlags, cudaMemcpyAsync, cudaMallocHost, cudaPitchedPtr, cudaGraphCreate, cudaMalloc, cudaPos, cudaGraphAddMemcpyNode, cudaStreamEndCapture, cudaGraphExecDestroy, cudaStreamBeginCapture, cudaGraphExecKernelNodeSetParams, cudaStreamSynchronize, cudaGraphLaunch, cudaFree, cudaGraphInstantiate, cudaExtent, cudaMemsetAsync, cudaFreeHost, cudaGraphAddKernelNode, cudaGraphExecUpdate</code> | <code>CUDA Toolkit 11.6</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/test/stf/cuda-samples/3_CUDA_Features/jacobiCudaGraphs/README.md?plain=1#L26-L26) |
| <a id="doc-4804e295b537c"></a><code>Description</code> | <code>This sample evaluates fair call price for a given set of European options using the Monte Carlo approach, taking advantage of all CUDA-capable GPUs installed in the system. This sample use double precision hardware if a GTX 200 class GPU is present. The sample also takes advantage of CUDA 4.0 capability to supporting using a single CPU thread to control multiple GPUs</code> | <code>CUDA 4.0</code>, <code>CUDA Toolkit 11.6</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/test/stf/cuda-samples/5_Domain_Specific/MonteCarloMultiGPU_cudastf/README.md?plain=1#L5-L5) |
| <a id="doc-af5ab1d065b44"></a><code>How it works</code> | <code>The resulting file is then compiled with NVRTC and stored as a fatbin. This is, in effect, a compilation pass for NVRTC.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/utils/nvidia/nvrtc/README.md?plain=1#L19-L19) |
| <a id="doc-298f80d7af41f"></a><code>Reproducing CI Failures Locally</code> | <code>./ci/build_cub.sh &lt;HOST_COMPILER&gt; &lt;CXX_STANDARD&gt; &lt;GPU_ARCHS&gt; ./ci/test_cub.sh &lt;HOST_COMPILER&gt; &lt;CXX_STANDARD&gt; &lt;GPU_ARCHS&gt;</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/ci-overview.md?plain=1#L90-L91) |
| <a id="doc-34e8a006c273a"></a><code>Short intro to ptx-json</code> | <code>This directory contains a library for embedding a valid JSON string in a CUBIN produced with the CUDA C++ compiler. This tool is useful for transmitting structured information from device TUs compiled with NVRTC to the code compiling said TUs, and is used in c.parallel for figuring out the correct tuning policies for algorithms.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/detail/ptx-json/README.md?plain=1#L3-L5) |
| <a id="doc-0e518043214ed"></a><code>Thrust Flexible Device System Example</code> | <code>This example illustrates best practices for writing generic CMake that supports user-configuration of the Thrust device system via the CCCL_THRUST_DEVICE_SYSTEM CMake option.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/examples/thrust_flexible_device_system/README.md?plain=1#L3-L3) |
| <a id="doc-65f739bd297c5"></a><code>Windows</code> | <code>&gt; Note: Some samples require that the Microsoft DirectX SDK (June 2010 or newer) be installed and that the VC++ directory paths are properly set up (Tools &gt; Options...). Check DirectX Dependencies section for details.&quot;</code> | <code>CUDA Toolkit 11.6</code> | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/test/stf/cuda-samples/0_Introduction/vectorAdd/README.md?plain=1#L42-L42) |

</details>

<details>
<summary>该数学/位接口的输入类型和返回值按下面实际 API 读取。位域操作受 start/width 限制，整数除法/舍入须保留该函数的取整方向。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-dacf8685fbdb4"></a><code>maximum_minimum</code> | <code>Differently from std::plus and other functional operators, cuda::maximum and cuda::minimum specialized for void returns cuda::std::common_type_t and not the implicit promotion</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/functional/maximum_minimum.rst#L38-L38) |
| <a id="doc-819cf61a1bae3"></a><code>fast_mod_div</code> | <code>cudaDeviceSynchronize();</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/math/fast_mod_div.rst#L88-L88) |

</details>

<details>
<summary>该段是将已编译的 CuTe DSL kernel 经 TVM FFI ABI 导出和调用；独立的 TVM 计算语言不并入五栈。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-87e3018179697"></a><code>compile_with_tvm_ffi</code> | <code>1. Use the options argument in cute.compile to specify the TVM FFI option. For example:</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/compile_with_tvm_ffi.rst#L30-L30) |

</details>

<details>
<summary>返回算术值和可表示/溢出状态的 API 需要调用方显式处理状态；带符号与无符号参数须与目标结果类型配对。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-285e8d05b75d1"></a><code>add_overflow</code> | <code>The function cuda::add_overflow performs addition of two values lhs and rhs with overflow checking. The result is the same as if the operands were first promoted to an infinite precision signed type, added together and the result truncated to the type of the return value.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/numeric/add_overflow.rst#L25-L25) |
| <a id="doc-ab9493e407324"></a><code>div_overflow</code> | <code>The function cuda::div_overflow performs integer division of lhs by rhs with overflow and error detection. The result is the same as if the operands were first promoted to an infinite precision signed type, divided, and the result truncated to the type of the return value.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/numeric/div_overflow.rst#L25-L25) |
| <a id="doc-6fffc262197ca"></a><code>sub_overflow</code> | <code>The function cuda::sub_overflow performs subtraction of two values lhs and rhs with overflow detection. The result is the same as if the operands were first promoted to an infinite precision signed type, subtracted, and then the result truncated to the type of the return value.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/numeric/sub_overflow.rst#L25-L25) |
| <a id="doc-82662f9d3c04f"></a><code>overflow_result</code> | <code>The operator bool() returns true if an overflow occurred, and false otherwise.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/numeric/overflow_result.rst#L23-L23) |
| <a id="doc-4af30df44ee26"></a><code>narrow</code> | <code>cuda::narrow_cast does not perform such a check (it&#x27;s a plain cast) and is just intended to show that narrowing and a potential change of the value is intended.</code> | 按固定原件 | [原文](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/libcudacxx/extended_api/numeric/narrow.rst#L24-L25) |

</details>

<details>
<summary>配置 CUDA 与 CUTLASS include、build target 后执行指定示例或 profiler，按是否实际运行与通过 reference 核成功。</summary>

| 原场景 | 实际原条件或返回 | 所列版本 | 原证 |
|---|---|---|---|
| <a id="doc-08cb72adab094"></a><code>Prerequisites</code> | <code>NVIDIA CUDA Toolkit (11.4 or later required, 12.0 recommended)</code> | <code>Python 3.6</code>, <code>CUTLASS 3.0</code> | [原文](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/quickstart.md?plain=1#L10-L10) |

</details>
