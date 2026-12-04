# 跨 lane、原子、位域和 CuTe 边界怎样改变可观察结果

这些名字在测试、模板和真正 kernel 中均可能出现。按具体参与者、地址/数据表示和上游输入控制结果；只登记类型、源调用、完成和计时不相混。

[从运行/验证入口回查](stream-event-and-validation.md) · [Wiki 入口](../../README.md#by-problem)

<a id="native-GemmCoord"></a>

### GemmCoord

坐标/形状类型或它的构造实参描述逻辑轴；步幅给坐标到元素偏移的映射。类型名、坐标值和一次设备搬运分别核。 GemmCoord(2,3,4) 依此接口描述 M/N/K，不是 CUDA grid/block 三维配置。

原使用中的参数/类型为 <code>tile_m, tile_n, split_k_slices</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/conv/threadblock/threadblock_swizzle.h#L113-L116) · [接口定义](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/gemm_coord.h#L109-L118)

<a id="native-Shape"></a>

### Shape

坐标/形状类型或它的构造实参描述逻辑轴；步幅给坐标到元素偏移的映射。类型名、坐标值和一次设备搬运分别核。 GemmCoord(2,3,4) 依此接口描述 M/N/K，不是 CUDA grid/block 三维配置。

原使用中的参数/类型为 <code>_1, _1, TP_, _1&gt;, cute::Shape&lt;TP_, _1, _1, _1&gt;, cute::Layout&lt;cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_1, _0&gt;&gt;, cute::Layout&lt;cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_1, _m1&gt;&gt;, cute::Layout&lt;cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_0, _0&gt;&gt;, cute::Layout&lt;cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_0, _0&gt;&gt;, cute::Layout&lt;cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_0, _0</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/experimental/distributed/schedules/dist_gemm_1d_schedules.hpp#L150-L164) · [接口定义](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout.hpp#L48-L57) · [接口定义](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm_coord.h#L78-L87)

<a id="native-Stride"></a>

### Stride

坐标/形状类型或它的构造实参描述逻辑轴；步幅给坐标到元素偏移的映射。类型名、坐标值和一次设备搬运分别核。 GemmCoord(2,3,4) 依此接口描述 M/N/K，不是 CUDA grid/block 三维配置。

原使用中的参数/类型为 <code>_1, _0&gt;&gt;, cute::Layout&lt;cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_1, _m1&gt;&gt;, cute::Layout&lt;cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_0, _0&gt;&gt;, cute::Layout&lt;cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_0, _0&gt;&gt;, cute::Layout&lt;cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_0, _0&gt;&gt;, _m1, false, false, true, 0, 0, 0, TP_{} - 1</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/experimental/distributed/schedules/dist_gemm_1d_schedules.hpp#L152-L164) · [接口定义](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout.hpp#L51-L60)

<a id="native-bfloat162float"></a>

### __bfloat162float

从函数名分别核源与目标格式。_rn 是舍入到最近偶数，_rz 是向零；__half2float 是扩大已有 FP16，不能恢复之前被舍掉的位。 在 1 附近的 FP16 中点 1+2^-11，RN-even 选 1；扩大结果仍为 1。

原使用中的参数/类型为 <code>x</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/std/language.support/support.limits/limits/numeric.limits.members/common.h#L121-L121) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__HALF.html)

<a id="native-float2bfloat16"></a>

### __float2bfloat16

从函数名分别核源与目标格式。_rn 是舍入到最近偶数，_rz 是向零；__half2float 是扩大已有 FP16，不能恢复之前被舍掉的位。 在 1 附近的 FP16 中点 1+2^-11，RN-even 选 1；扩大结果仍为 1。

原使用中的参数/类型为 <code>::cuda::std::lgammaf(__bfloat162float(__x))</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__cmath/gamma.h#L106-L106) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__HALF.html)

<a id="native-float2half"></a>

### __float2half

从函数名分别核源与目标格式。_rn 是舍入到最近偶数，_rz 是向零；__half2float 是扩大已有 FP16，不能恢复之前被舍掉的位。 在 1 附近的 FP16 中点 1+2^-11，RN-even 选 1；扩大结果仍为 1。

原使用中的参数/类型为 <code>Base::convert_fp8_to_float(x.storage)</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/7127592069c2fe01b041e174ba4345ef9b279671/include/cutlass/float8.h#L453-L453) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__HALF.html)

<a id="native-float2half-rn"></a>

### __float2half_rn

从函数名分别核源与目标格式。_rn 是舍入到最近偶数，_rz 是向零；__half2float 是扩大已有 FP16，不能恢复之前被舍掉的位。 在 1 附近的 FP16 中点 1+2^-11，RN-even 选 1；扩大结果仍为 1。

原使用中的参数/类型为 <code>flt</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/7127592069c2fe01b041e174ba4345ef9b279671/include/cutlass/half.h#L197-L197) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__HALF.html)

<a id="native-half2float"></a>

### __half2float

从函数名分别核源与目标格式。_rn 是舍入到最近偶数，_rz 是向零；__half2float 是扩大已有 FP16，不能恢复之前被舍掉的位。 在 1 附近的 FP16 中点 1+2^-11，RN-even 选 1；扩大结果仍为 1。

原使用中的参数/类型为 <code>x</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/std/language.support/support.limits/limits/numeric.limits.members/common.h#L110-L110) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__HALF.html)

<a id="native-memcpy-async-check-pre"></a>

### __memcpy_async_check_pre

有类型指针的有效对齐取 max(alignof(T), size 类型承诺的对齐)。源和目的地址都须整除该值，两个半开字节区间不得相交。测试宏可在失败时返回 false；普通构建按该版断言配置处理。 对齐 16、大小 16，地址 0x1000 与 0x1010 刚好相邻不重叠；改成 0x1008 会违反对齐且发生重叠。

原使用中的参数/类型为 <code>a, b, size</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/memcpy_async/preconditions.pass.cpp#L35-L35) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__memcpy_async/check_preconditions.h#L48-L57)

<a id="native-shfl-down-sync"></a>

### __shfl_down_sync

只在所给 warp 参与 mask 和有效 width 子组内交换值；直接版指定源 lane，XOR/up/down 分别使用相应 lane 映射。它不是 CTA 的存储可见性屏障。 同一 mask 中读取已退出的 lane 没有可依赖的值；不要以 width=16 代替同步参与 mask。

原使用中的参数/类型为 <code>0xFF, max_accum, 4</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/epilogue/threadblock/epilogue_with_scaling_factor.h#L183-L183) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/cpp-language-extensions.html)

<a id="native-shfl-sync"></a>

### __shfl_sync

只在所给 warp 参与 mask 和有效 width 子组内交换值；直接版指定源 lane，XOR/up/down 分别使用相应 lane 映射。它不是 CTA 的存储可见性屏障。 同一 mask 中读取已退出的 lane 没有可依赖的值；不要以 width=16 代替同步参与 mask。

原使用中的参数/类型为 <code>0xffffffff, threadIdx.x / 32, 0</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/conv/kernel/implicit_gemm_convolution_with_absmax.h#L344-L344) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/cpp-language-extensions.html)

<a id="native-shfl-xor-sync"></a>

### __shfl_xor_sync

只在所给 warp 参与 mask 和有效 width 子组内交换值；直接版指定源 lane，XOR/up/down 分别使用相应 lane 映射。它不是 CTA 的存储可见性屏障。 同一 mask 中读取已退出的 lane 没有可依赖的值；不要以 width=16 代替同步参与 mask。

原使用中的参数/类型为 <code>0xFFFFFFFF, sum_, i</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/epilogue/threadblock/epilogue_visitor_with_softmax.h#L437-L437) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/cpp-language-extensions.html)

<a id="native-syncthreads"></a>

### __syncthreads

CTA barrier 与 warp 内指定 mask 的同步具有不同参与集合；所有应参与的线程必须按对应协议到达。 一个 warp 的 __syncwarp 不能使另一个 warp 生产的 shared 数据自动可读。

原使用中的参数/类型为 <code>无显式实参</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/examples/41_fused_multi_head_attention/transform/tile_smem_loader.h#L88-L88) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/cpp-language-extensions.html)

<a id="native-syncwarp"></a>

### __syncwarp

CTA barrier 与 warp 内指定 mask 的同步具有不同参与集合；所有应参与的线程必须按对应协议到达。 一个 warp 的 __syncwarp 不能使另一个 warp 生产的 shared 数据自动可读。

原使用中的参数/类型为 <code>__mask</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__barrier/barrier_block_scope.h#L176-L176) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/cpp-language-extensions.html)

<a id="native-atomicAdd"></a>

### atomicAdd

返回更新前的值。atomicAdd 原子加上增量；atomicCAS 仅在旧值等于 compare 时写入替代值。满足该地址的原子性不等于任意其他地址已对另一线程可见。 旧值 7，CAS 的 compare=5、replacement=9，只返回7且保持7；compare=7 时返回7并改为9。

原使用中的参数/类型为 <code>error_counter, 1</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/testing/cuda/unique.cu#L39-L39) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/cpp-language-extensions.html)

<a id="native-atomicCAS"></a>

### atomicCAS

返回更新前的值。atomicAdd 原子加上增量；atomicCAS 仅在旧值等于 compare 时写入替代值。满足该地址的原子性不等于任意其他地址已对另一线程可见。 旧值 7，CAS 的 compare=5、replacement=9，只返回7且保持7；compare=7 时返回7并改为9。

原使用中的参数/类型为 <code>lock, count, count</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/kernel/sm100_fmha_mla_tma_warpspecialized.hpp#L1956-L1956) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/cpp-language-extensions.html)

<a id="native-binary-semaphore"></a>

### binary_semaphore

计数型信号量的 acquire 消耗可用计数，release 增加计数；模板最大值、初始计数与同步 scope 分开。一次到零并不等同于 latch 的永久开放。 初始 1 时一次 acquire 后不能让另一个线程无条件取得；先有相应 release 才有新可用量。

原使用中的参数/类型为 <code>cuda::thread_scope_system</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/std/thread/thread.semaphore/max.pass.cpp#L36-L37) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__semaphore/counting_semaphore.h#L45-L51)

<a id="native-bitfield-extract"></a>

### bitfield_extract

从 start 开始抽取 width 位，源类型及区间必须满足原门限。 从 0xF4 的 bit 2 起取两位得到 1。

原使用中的参数/类型为 <code>T{0}, -1, 1</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/bit/bitfield.fail.cpp#L26-L26) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__bit/bitfield.h#L94-L103)

<a id="native-bitfield-insert"></a>

### bitfield_insert

在目标的 [start,start+width) 位段写入源的相应低位，掩码之外的目标位保留。核原 unsigned 整数与区间约束。 目标 0xF0、源 3、start=2、width=2，所得 0xFC。

原使用中的参数/类型为 <code>T{0}, T{0}, -1, 1</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/bit/bitfield.fail.cpp#L20-L20) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__bit/bitfield.h#L69-L78)

<a id="native-ceil-div"></a>

### ceil_div

计算正整数范围的上取整商。原模板类型与负数/溢出的允许范围依对应重载。 n=65，分块为 32 时需 3 个块；余下最后一块只有一个元素。

原使用中的参数/类型为 <code>num_items, sm_count * policy.block_threads * max_occupancy</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/dispatch/dispatch_transform.cuh#L181-L181) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__cmath/ceil_div.h#L87-L96)

<a id="native-ceil-ilog2"></a>

### ceil_ilog2

求整数的向上取整二进制对数，按该固定函数对输入的前提调用。 在合法的正整数域，8 得 3，9 得 4。

原使用中的参数/类型为 <code>value</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/cmath/ilog.pass.cpp#L42-L42) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__cmath/ilog.h#L52-L61)

<a id="native-copy-if"></a>

### copy_if

该形式用谓词或 stencil 决定哪些位置实际复制。Thrust 的压缩写出和 CuTe 的按元素谓词保护是不同的接口；按来源模块和形参判断。 尾 tile 的越界位置必须禁止相应访问。Thrust 的输出尾端则按返回 iterator 判断。

原使用中的参数/类型为 <code>atom, tZpE, zipped_divide(tCgE, vec), zipped_divide(tCrE_copy_view, vec)</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/gemm/collective/sm120_blockscaled_sparse_mma_tma.hpp#L968-L968) · [接口定义](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/algorithm/copy.hpp#L49-L58)

<a id="native-counting-semaphore"></a>

### counting_semaphore

计数型信号量的 acquire 消耗可用计数，release 增加计数；模板最大值、初始计数与同步 scope 分开。一次到零并不等同于 latch 的永久开放。 初始 1 时一次 acquire 后不能让另一个线程无条件取得；先有相应 release 才有新可用量。

原使用中的参数/类型为 <code>cuda::thread_scope_system&gt;::max()</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/std/thread/thread.semaphore/max.pass.cpp#L27-L27) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/semaphore#L28-L31) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__semaphore/counting_semaphore.h#L36-L45)

<a id="native-cp-async-wait"></a>

### cp_async_wait

SM80 异步搬运使用组提交/等待。固定实现 N=0 发 wait_all，其他 N 发 wait_group N；它不代替跨线程的 shared 消费边界。 生产线程 wait 完成后，另一个 warp 要消费仍核 CTA/跨组同步。

原使用中的参数/类型为 <code>&lt;StagesPV - 1&gt;</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/kernel/sm100_fmha_mla_tma_warpspecialized.hpp#L1052-L1052) · [接口定义](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/copy_sm80.hpp#L177-L186)

<a id="native-cudaDeviceGetAttribute"></a>

### cudaDeviceGetAttribute

按输出指针、指定 attribute 和 device ordinal 取得属性。不要把另一设备、当前线程恰好选中的 ordinal 或编译的 SM tag 代替这个显式输入。 同一 device 上查询 max blocks 与 multiprocessor count 返回不同物理量。

原使用中的参数/类型为 <code>&amp;max_SMs, cudaDevAttrMultiProcessorCount, devid</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/places/exec/green_context.cuh#L244-L244) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-runtime-api/group__CUDART__DEVICE.html)

<a id="native-cudaFreeHost"></a>

### cudaFreeHost

按具体资源对象和返回状态使用 CUDA Runtime。页锁定 host 内存的分配/释放与 device allocation 不同；Query 只查询状态，不能当作新的性能测量。 等待事件要区分 cudaErrorNotReady 与实际失败；销毁/复位资源也不是读取 kernel duration。

原使用中的参数/类型为 <code>instance.base</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/examples/stf/custom_data_interface.cu#L206-L206) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-runtime-api/group__CUDART__DEVICE.html)

<a id="native-cudaHostAlloc"></a>

### cudaHostAlloc

按具体资源对象和返回状态使用 CUDA Runtime。页锁定 host 内存的分配/释放与 device allocation 不同；Query 只查询状态，不能当作新的性能测量。 等待事件要区分 cudaErrorNotReady 与实际失败；销毁/复位资源也不是读取 kernel duration。

原使用中的参数/类型为 <code>&amp;addr, sz, cudaHostAllocMapped</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/hashtable_linearprobing.cuh#L185-L185) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-runtime-api/group__CUDART__DEVICE.html)

<a id="native-cudaMallocHost"></a>

### cudaMallocHost

按具体资源对象和返回状态使用 CUDA Runtime。页锁定 host 内存的分配/释放与 device allocation 不同；Query 只查询状态，不能当作新的性能测量。 等待事件要区分 cudaErrorNotReady 与实际失败；销毁/复位资源也不是读取 kernel duration。

原使用中的参数/类型为 <code>&amp;h_ptr, 4</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/containers/views/mdspan/host_accessor/host_accessor.pass.cpp#L21-L21) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-runtime-api/group__CUDART__DEVICE.html)

<a id="native-cudaMallocManaged"></a>

### cudaMallocManaged

按具体资源对象和返回状态使用 CUDA Runtime。页锁定 host 内存的分配/释放与 device allocation 不同；Query 只查询状态，不能当作新的性能测量。 等待事件要区分 cudaErrorNotReady 与实际失败；销毁/复位资源也不是读取 kernel duration。

原使用中的参数/类型为 <code>&amp;a, N * sizeof(int)</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/work_stealing/for_each_canceled/for_each_canceled.pass.cpp#L110-L110) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-runtime-api/group__CUDART__DEVICE.html)

<a id="native-cudaMemGetInfo"></a>

### cudaMemGetInfo

按具体资源对象和返回状态使用 CUDA Runtime。页锁定 host 内存的分配/释放与 device allocation 不同；Query 只查询状态，不能当作新的性能测量。 等待事件要区分 cudaErrorNotReady 与实际失败；销毁/复位资源也不是读取 kernel duration。

原使用中的参数/类型为 <code>&amp;free_bytes, &amp;total_bytes</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/test/catch2_test_c2h_checked_cuda_allocator.cu#L16-L16) · [接口定义](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-runtime-api/group__CUDART__DEVICE.html)

<a id="native-elem-less"></a>

### elem_less

按具体比较函数读取坐标关系。elem_less 递归要求对应元素均较小；lex/colex 按相应次序在首个不同元素作决定。 对 (1,5) 与 (2,4)，逐轴均小为假；按第一轴优先的字典比较为真。

原使用中的参数/类型为 <code>c, Shape_MK</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/gemm/collective/sm120_blockscaled_sparse_mma_tma.hpp#L966-L966) · [接口定义](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/int_tuple.hpp#L750-L759)

<a id="native-equal-to"></a>

### equal_to

该命名对象作为比较器/变换/归约 functor 传给消费者。less/greater 的顺序方向、加法/乘法的单位元及类型转换会改变对应算法。 将 less 换成 greater 可使同一排序范围按反向比较，构造 functor 本身不提交排序。

原使用中的参数/类型为 <code>&lt;InputType1&gt;</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/system/cuda/detail/mismatch.h#L61-L61) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__functional/operations.h#L297-L306) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/functional.h#L128-L137)

<a id="native-get"></a>

### get

从 tuple、坐标或类似对象按实际模板索引/类型取得该成员；这个取值操作本身不是数据搬运。 对二元 (A,B) 的 get<1> 选 B；嵌套元组还要按所列各级索引。

原使用中的参数/类型为 <code>&lt;0&gt; default_constructed</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/utilities/variant/device_only_types.pass.cpp#L21-L21) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__tuple_dir/get.h#L23-L32)

<a id="native-greater"></a>

### greater

该命名对象作为比较器/变换/归约 functor 传给消费者。less/greater 的顺序方向、加法/乘法的单位元及类型转换会改变对应算法。 将 less 换成 greater 可使同一排序范围按反向比较，构造 functor 本身不提交排序。

原使用中的参数/类型为 <code>&lt;T&gt;</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/testing/binary_search_vector_descending.cu#L114-L114) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__functional/operations.h#L427-L436) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/functional.h#L131-L140)

<a id="native-in-range"></a>

### in_range

检查一个整数值能否由所请求目标整数类型表示；有符号负值向 unsigned 和超出上界的值均需按实际目标核。 目标 uint8_t 时 255 可表示，256 和 -1 不可表示。

原使用中的参数/类型为 <code>__precision_, 4, 18</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__cuco/__hyperloglog/finalizer.cuh#L59-L59) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__utility/in_range.h#L39-L48) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__utility/cmp.h#L104-L113)

<a id="native-left-inverse"></a>

### left_inverse

布局代数的逆映射遵守各自的定义域；对 right_inverse，composition(layout,result) 在 result 的域上等价于相应紧致布局。带空洞或广播时不能据此假定任意物理偏移有唯一原坐标。 先在实际 result 域内逐点复合，再检查是否为按逻辑坐标的连续映射。

原使用中的参数/类型为 <code>tile2mma</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cute/atom/copy_atom.hpp#L459-L459) · [接口定义](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cute/layout.hpp#L1289-L1298)

<a id="native-less"></a>

### less

该命名对象作为比较器/变换/归约 functor 传给消费者。less/greater 的顺序方向、加法/乘法的单位元及类型转换会改变对应算法。 将 less 换成 greater 可使同一排序范围按反向比较，构造 functor 本身不提交排序。

原使用中的参数/类型为 <code>&lt;value_type&gt;</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/system/detail/generic/merge.inl#L53-L53) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__functional/operations.h#L349-L358) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/functional.h#L137-L146)

<a id="native-make-layout-like"></a>

### make_layout_like

构造布局时按实际 shape 和所选 mode 顺序确定 stride；生成相容布局和复制底层元素是两回事。 shape=(2,3) 中第0轴或第1轴优先紧致会给不同 offset；先展开实际 stride。

原使用中的参数/类型为 <code>composition(tv_layout_mma, tv_tiler_warp)</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/util/include/cutlass/util/mixed_dtype_utils.hpp#L430-L430) · [接口定义](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout.hpp#L441-L450)

<a id="native-make-ordered-layout"></a>

### make_ordered_layout

构造布局时按实际 shape 和所选 mode 顺序确定 stride；生成相容布局和复制底层元素是两回事。 shape=(2,3) 中第0轴或第1轴优先紧致会给不同 offset；先展开实际 stride。

原使用中的参数/类型为 <code>Shape&lt;_128,_16&gt;{}, Step &lt; _2, _1&gt;{}</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/test/unit/gemm/device/default_gemm_configuration.hpp#L1335-L1336) · [接口定义](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/layout.hpp#L425-L434)

<a id="native-minus"></a>

### minus

该命名对象作为比较器/变换/归约 functor 传给消费者。less/greater 的顺序方向、加法/乘法的单位元及类型转换会改变对应算法。 将 less 换成 greater 可使同一排序范围按反向比较，构造 functor 本身不提交排序。

原使用中的参数/类型为 <code>&lt;input_type&gt;</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/system/cuda/detail/adjacent_difference.h#L187-L187) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__functional/operations.h#L62-L71) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/functional.h#L49-L58)

<a id="native-multiplies"></a>

### multiplies

该命名对象作为比较器/变换/归约 functor 传给消费者。less/greater 的顺序方向、加法/乘法的单位元及类型转换会改变对应算法。 将 less 换成 greater 可使同一排序范围按反向比较，构造 functor 本身不提交排序。

原使用中的参数/类型为 <code>&lt;T&gt;</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/system/cuda/detail/inner_product.h#L49-L49) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__functional/operations.h#L88-L97) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/functional.h#L53-L62)

<a id="native-negate"></a>

### negate

该命名对象作为比较器/变换/归约 functor 传给消费者。less/greater 的顺序方向、加法/乘法的单位元及类型转换会改变对应算法。 将 less 换成 greater 可使同一排序范围按反向比较，构造 functor 本身不提交排序。

原使用中的参数/类型为 <code>&lt;T&gt;</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/testing/max_element.cu#L33-L33) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__functional/operations.h#L166-L175) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/functional.h#L55-L64)

<a id="native-plus"></a>

### plus

该命名对象作为比较器/变换/归约 functor 传给消费者。less/greater 的顺序方向、加法/乘法的单位元及类型转换会改变对应算法。 将 less 换成 greater 可使同一排序范围按反向比较，构造 functor 本身不提交排序。

原使用中的参数/类型为 <code>&lt;T&gt;</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/testing/catch2_test_adjacent_difference.cu#L26-L26) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__functional/operations.h#L36-L45) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/functional.h#L57-L66)

<a id="native-require"></a>

### require

cuda::execution::require 的实参必须都从 __requirement 派生且是空类型；带状态的 requirement 在这份实现尚未实现。 相同名称的普通空 struct 不满足基类门限；有基类但带非空数据也会被第二道断言拒绝。

原使用中的参数/类型为 <code>cuda::execution::determinism::run_to_run</code>。 [真实出现点](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/execution/require.pass.cpp#L18-L18) · [接口定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__execution/require.h#L57-L66)

<a id="native-right-inverse"></a>

### right_inverse

布局代数的逆映射遵守各自的定义域；对 right_inverse，composition(layout,result) 在 result 的域上等价于相应紧致布局。带空洞或广播时不能据此假定任意物理偏移有唯一原坐标。 先在实际 result 域内逐点复合，再检查是否为按逻辑坐标的连续映射。

原使用中的参数/类型为 <code>thr_layout_vmnk</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/gemm/collective/sm120_blockscaled_sparse_mma_tma.hpp#L527-L527) · [接口定义](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/layout.hpp#L1265-L1274)

<a id="native-warpgroup-commit-batch"></a>

### warpgroup_commit_batch

把先前发出的 WGMMA 操作提交为一组、建立寄存器操作次序和等待组退役是不同动作。commit_batch 不是 wait_group。 wait_group<0> 要求已提交组全部退役；只做 commit_batch 时保留未完成的可能。

原使用中的参数/类型为 <code>无显式实参</code>。 [真实出现点](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cutlass/gemm/collective/sm90_sparse_mma_tma_gmma_ss_warpspecialized_fp8.hpp#L616-L616) · [接口定义](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cute/arch/mma_sm90_gmma.hpp#L76-L85)
