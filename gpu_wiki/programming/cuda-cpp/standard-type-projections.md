# 常用 C++ 类型在 CUDA 调用处如何使用

从实际有序参数和原声明/实现读取输入条件、返回值或副作用。给多个兼容重载时，最终选择还要匹配实际类型。源码构造、指针包装和真实 CUDA 提交分别解释。

[回到 CUDA 调用与数据移动](launch-and-data-movement.md) · [GPU Wiki](../../README.md#by-problem)

<a id="decide-interfaces"></a>

## 调用如何选择重载、返回值与执行范围

用实参的类型、顺序、执行策略和返回对象匹配重载。storage、identity、输入与输出迭代器即使都能写成指针，也各占不同的参数槽。

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-949982164b30"></a><code>std::atomic</code> | <code>模板实参：T</code> <br> <code>模板实参：_Tp*</code> <br> <code>模板实参：bool</code> <br> <code>模板实参：char</code> <br> <code>模板实参：char16_t</code> <br> <code>模板实参：char32_t</code> <br> <code>模板实参：cuda::std::int_fast16_t</code> |
| <a id="decision-8899fdaf3b6e"></a><code>std::atomic</code> | <code>模板实参：cuda::std::int_fast32_t</code> <br> <code>模板实参：cuda::std::int_fast64_t</code> <br> <code>模板实参：cuda::std::int_fast8_t</code> <br> <code>模板实参：cuda::std::int_least16_t</code> <br> <code>模板实参：cuda::std::int_least32_t</code> <br> <code>模板实参：cuda::std::int_least64_t</code> <br> <code>模板实参：cuda::std::int_least8_t</code> |
| <a id="decision-d384a86faf7f"></a><code>std::atomic</code> | <code>模板实参：cuda::std::intmax_t</code> <br> <code>模板实参：cuda::std::intptr_t</code> <br> <code>模板实参：cuda::std::ptrdiff_t</code> <br> <code>模板实参：cuda::std::size_t</code> <br> <code>模板实参：cuda::std::uint_fast16_t</code> <br> <code>模板实参：cuda::std::uint_fast32_t</code> <br> <code>模板实参：cuda::std::uint_fast64_t</code> |
| <a id="decision-e946f6c72ffc"></a><code>std::atomic</code> | <code>模板实参：cuda::std::uint_fast8_t</code> <br> <code>模板实参：cuda::std::uint_least16_t</code> <br> <code>模板实参：cuda::std::uint_least32_t</code> <br> <code>模板实参：cuda::std::uint_least64_t</code> <br> <code>模板实参：cuda::std::uint_least8_t</code> <br> <code>模板实参：cuda::std::uintmax_t</code> <br> <code>模板实参：cuda::std::uintptr_t</code> |
| <a id="decision-3838f3ad95f8"></a><code>std::atomic</code> | <code>模板实参：foo_bar_enum</code> <br> <code>模板实参：int</code> <br> <code>模板实参：int*</code> <br> <code>模板实参：int16_t</code> <br> <code>模板实参：int32_t</code> <br> <code>模板实参：int64_t</code> <br> <code>模板实参：int8_t</code> |
| <a id="decision-791100c14c06"></a><code>std::atomic</code> | <code>模板实参：intptr_t</code> <br> <code>模板实参：key</code> <br> <code>模板实参：long</code> <br> <code>模板实参：long long</code> <br> <code>模板实参：non_arithmetic</code> <br> <code>模板实参：short</code> <br> <code>模板实参：signed char</code> |
| <a id="decision-cc27571a1d5a"></a><code>std::atomic</code> | <code>模板实参：terminate_handler</code> <br> <code>模板实参：uint16_t</code> <br> <code>模板实参：uint32_t</code> <br> <code>模板实参：uint64_t</code> <br> <code>模板实参：uint8_t</code> <br> <code>模板实参：uintptr_t</code> <br> <code>模板实参：unsigned long</code> |
| <a id="decision-19c96a819a82"></a><code>std::atomic</code> | <code>模板实参：wchar_t</code> |
| <a id="decision-462d9fcb26e1"></a><code>std::atomic_ref</code> | <code>模板实参：T</code> <br> <code>模板实参：int*</code> |

固定源码示例。[atomic_intrusive_queue.cuh L77-L77](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__execution/atomic_intrusive_queue.cuh#L77-L77) · [stop_token.cuh L182-L182](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__execution/stop_token.cuh#L182-L182)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-46803f8e7514"></a><code>::std::chrono::system_clock</code> | <code>using C = ::std::chrono::system_clock</code> |
| <a id="decision-f5cd36e05453"></a><code>std::size_t</code> | <code>using result_type = std::size_t</code> |
| <a id="decision-475fd067ee47"></a><code>std::unique_ptr&lt;Handle&gt;</code> | <code>模板实参：Handle</code> |

固定源码示例。[to_time_t.pass.cpp L25-L25](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/chrono/to_time_t.pass.cpp#L25-L25) · [Counter.h L87-L87](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/support/Counter.h#L87-L87)
