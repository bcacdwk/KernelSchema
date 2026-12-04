# 固定 fixture 的调用方式与控制输入

从实际有序参数和原声明/实现读取输入条件、返回值或副作用。给多个兼容重载时，最终选择还要匹配实际类型。源码构造、指针包装和真实 CUDA 提交分别解释。

[回到 CUDA 调用与数据移动](launch-and-data-movement.md) · [GPU Wiki](../../README.md#by-problem)

<a id="decide-interfaces"></a>

## 调用如何选择重载、返回值与执行范围

用实参的类型、顺序、执行策略和返回对象匹配重载。storage、identity、输入与输出迭代器即使都能写成指针，也各占不同的参数槽。

### 通信端点、请求与连接

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e38e319edc0d"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{1, 1, 1, minimum_channel_size}、{8, 1, 1, minimum_channel_size}、{1, 0, 1, 0}、{1, 1}、{1, 1}</code> <br> <code>{1, 1, 1, minimum_channel_size}、{8, 1, 1, minimum_channel_size}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{1, 1, 8, minimum_channel_size}、{8, 1, 3, minimum_channel_size}、{1, 0, 1, 0}、{1, 1}、{1, 1}</code> <br> <code>{1, 1, 8, minimum_channel_size}、{8, 1, 3, minimum_channel_size}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{1, 11, 7, minimum_channel_size}、{8, 1, 1, minimum_channel_size}、{0, 0, 0, 0}、{2, 2}、{1, 1}</code> |
| <a id="decision-c138a1b385f7"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{1, 11, 7, minimum_channel_size}、{8, 3, 3, minimum_channel_size}、{1, 1, 1, 1}、{2, 2}、{1, 1}</code> <br> <code>{1, 13, 11, minimum_channel_size}、{8, 1, 1, minimum_channel_size}、{1, 1, 1, 1}、{2, 2}、{1, 1}</code> <br> <code>{1, 15, 19, 32 + minimum_channel_size}、{96, 3, 3, 32 + minimum_channel_size}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{1, 16, 24, 64 + minimum_channel_size}、{96, 3, 3, 64 + minimum_channel_size}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> |
| <a id="decision-aee3e86d8307"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{1, 17, 19, minimum_channel_size}、{16, 2, 2, minimum_channel_size}、{1, 1, 1, 1}、{2, 2}、{1, 1}</code> <br> <code>{1, 23, 5, minimum_channel_size}、{16, 3, 3, minimum_channel_size}、{1, 1, 1, 1}、{2, 2}、{1, 1}</code> <br> <code>{1, 7, 8, minimum_channel_size}、{8, 3, 3, minimum_channel_size}、{1, 0, 1, 0}、{1, 1}、{1, 1}</code> <br> <code>{1, 7, 8, minimum_channel_size}、{8, 3, 3, minimum_channel_size}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{1, 7, 9, minimum_channel_size}、{8, 4, 4, minimum_channel_size}、{1, 0, 1, 0}、{1, 1}、{1, 1}</code> |
| <a id="decision-5ef13ea00fe2"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{1, 7, 9, minimum_channel_size}、{8, 4, 4, minimum_channel_size}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{2, 7, 9, minimum_channel_size}、{8, 5, 5, minimum_channel_size}、{1, 0, 1, 0}、{1, 1}、{1, 1}</code> <br> <code>{2, 7, 9, minimum_channel_size}、{8, 5, 5, minimum_channel_size}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{3, 7, 9, minimum_channel_size}、{8, 6, 5, minimum_channel_size}、{1, 0, 1, 0}、{1, 1}、{1, 1}</code> <br> <code>{3, 7, 9, minimum_channel_size}、{8, 6, 5, minimum_channel_size}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> |
| <a id="decision-452524e9c89e"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{3, 7, 9, minimum_channel_size}、{8, 6, 6, minimum_channel_size}、{1, 0, 1, 0}、{1, 1}、{1, 1}</code> <br> <code>{3, 7, 9, minimum_channel_size}、{8, 6, 6, minimum_channel_size}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{3, 7, 9, minimum_channel_size}、{8, 7, 7, minimum_channel_size}、{1, 0, 1, 0}、{1, 1}、{1, 1}</code> <br> <code>{3, 7, 9, minimum_channel_size}、{8, 7, 7, minimum_channel_size}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> |
| <a id="decision-25a4f87b30c7"></a><code>cutlass::conv::Conv3dProblemSize</code> | <code>{1, 1, 1, 8, minimum_channel_size}、{8, 1, 1, 3, minimum_channel_size}、CUTLASS_STL_NAMESPACE::make_tuple( cutlass::Coord&lt;3&gt;({1, 1, 1}), cutlass::Coord&lt;3&gt;({0, 0, 0}) )、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> <br> <code>{1, 1, 1, 8, minimum_channel_size}、{8, 1, 1, 3, minimum_channel_size}、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> |
| <a id="decision-e57626d2e22c"></a><code>cutlass::conv::Conv3dProblemSize</code> | <code>{1, 1, 3, 3, minimum_channel_size}、{8, 1, 1, 1, minimum_channel_size}、cutlass::Coord&lt;3&gt;({0, 0, 0})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> <br> <code>{1, 1, 7, 7, minimum_channel_size}、{16, 1, 3, 3, minimum_channel_size}、cutlass::Coord&lt;3&gt;({0, 0, 0})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> |
| <a id="decision-26fadcc754d9"></a><code>cutlass::conv::Conv3dProblemSize</code> | <code>{1, 16, 16, 16, minimum_channel_size}、{8, 3, 3, 3, minimum_channel_size}、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> <br> <code>{1, 2, 1, 1, minimum_channel_size}、{8, 2, 1, 1, minimum_channel_size}、cutlass::Coord&lt;3&gt;({0, 0, 0})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> |
| <a id="decision-c44814ea1229"></a><code>cutlass::conv::Conv3dProblemSize</code> | <code>{1, 8, 8, 8, minimum_channel_size}、{8, 3, 3, 3, minimum_channel_size}、CUTLASS_STL_NAMESPACE::make_tuple( cutlass::Coord&lt;3&gt;({1, 1, 1}), cutlass::Coord&lt;3&gt;({0, 0, 0}) )、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> <br> <code>{1, 8, 8, 8, minimum_channel_size}、{8, 3, 3, 3, minimum_channel_size}、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> |

固定源码示例。[conv3d_problems.h L107-L113](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device/conv3d_problems.h#L107-L113) · [conv3d_problems.h L115-L121](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device/conv3d_problems.h#L115-L121)

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-55b604be792c"></a><code>TensorTypeName&lt;ElementA, LayoutA&gt;</code> | <code>无显式实参 → 返回 ss.str()</code> |
| <a id="decision-ac598974ed3d"></a><code>TensorTypeName&lt;ElementA&gt;</code> | <code>无显式实参 → 返回 ss.str()</code> |
| <a id="decision-eff5624a98e6"></a><code>TensorTypeName&lt;ElementB, LayoutB&gt;</code> | <code>无显式实参 → 返回 ss.str()</code> |
| <a id="decision-8b9dea235368"></a><code>TensorTypeName&lt;ElementB&gt;</code> | <code>无显式实参 → 返回 ss.str()</code> |
| <a id="decision-7e6ce9771e9c"></a><code>TensorTypeName&lt;ElementC, LayoutC&gt;</code> | <code>无显式实参 → 返回 ss.str()</code> |
| <a id="decision-d499d0e4abb9"></a><code>TensorTypeName&lt;ElementC&gt;</code> | <code>无显式实参 → 返回 ss.str()</code> |
| <a id="decision-5f10edbf72d7"></a><code>cutlass::Array</code> | <code>模板实参：typename Mma::ElementA, Mma::Shape::kMK</code> <br> <code>模板实参：typename Mma::ElementB, Mma::Shape::kKN</code> <br> <code>模板实参：typename Mma::ElementC, Mma::Shape::kMN</code> |
| <a id="decision-9260b8cbdfce"></a><code>cutlass::Quaternion</code> | <code>模板实参：float</code> |
| <a id="decision-24ab715fc224"></a><code>cutlass::TensorView</code> | <code>模板实参：Element, Layout</code> <br> <code>模板实参：ElementA, LayoutA</code> <br> <code>模板实参：ElementB, LayoutB</code> <br> <code>模板实参：ElementC, LayoutC</code> |
| <a id="decision-f323f6693d67"></a><code>cutlass::complex</code> | <code>模板实参：Element</code> <br> <code>模板实参：cutlass::bfloat16_t</code> <br> <code>模板实参：cutlass::half_t</code> <br> <code>模板实参：cutlass::tfloat32_t</code> <br> <code>模板实参：double</code> <br> <code>模板实参：float</code> |
| <a id="decision-1f70c556460c"></a><code>flat_divide</code> | <code>〈x〉、cta_tiler → 返回 composition(a.layout_a(), a.offset(), flat_divide(a.layout_b(), b))；返回 make_tensor(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data(), flat_divide(tensor.layout(), tiler))；返回 result(repeat&lt;R0&gt;(_), repeat&lt;R1&gt;(_))；x 取 mA、mB</code> <br> <code>〈x〉、cta_tiler → 返回 make_tensor(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data(), flat_divide(tensor.layout(), tiler))；返回 composition(a.layout_a(), a.offset(), flat_divide(a.layout_b(), b))；返回 result(repeat&lt;R0&gt;(_), repeat&lt;R1&gt;(_))；x 取 mA、mB</code> |
| <a id="decision-d64ebedbcdc7"></a><code>flat_divide</code> | <code>〈x〉、cta_tiler → 返回 result(repeat&lt;R0&gt;(_), repeat&lt;R1&gt;(_))；返回 make_tensor(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data(), flat_divide(tensor.layout(), tiler))；返回 composition(a.layout_a(), a.offset(), flat_divide(a.layout_b(), b))；x 取 mA、mB</code> |

固定源码示例。[complex.h L138-L139](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/complex.h#L138-L139) · [cache_testbed_output.h L485-L485](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/test/unit/conv/cache_testbed_output.h#L485-L485)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-3ffe3e97b5cb"></a><code>cutlass::Coord</code> | <code>{0, 0, 0} → 形参 Index value = Index(0)</code> <br> <code>{1, 1, 1} → 形参 Index value = Index(0)</code> <br> <code>{2, 1, 3} → 形参 Index value = Index(0)</code> <br> <code>{2, 2, 2} → 形参 Index value = Index(0)</code> <br> <code>模板实参：3</code> |
| <a id="decision-debaa067f8f9"></a><code>cutlass::Coord&lt;3&gt;</code> | <code>{0, 0, 0} → 形参 Index value = Index(0)</code> <br> <code>{1, 1, 1} → 形参 Index value = Index(0)</code> <br> <code>{2, 1, 3} → 形参 Index value = Index(0)</code> <br> <code>{2, 2, 2} → 形参 Index value = Index(0)</code> |
| <a id="decision-3ade69eb9bfa"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>&#91;1, 224, 224, 3&#93;、&#91;64, 7, 7, 3&#93;、&#91;3, 3, 3, 3&#93;、&#91;2, 2&#93;、&#91;1, 1&#93;、</code> <br> <code>{1, 124, 224, 96}、{24, 7, 7, 96}、{1, 229, 129, 32}</code> <br> <code>{1, 13, 16, 288}、{160, 5, 5, 288}、{2, 2, 2, 2}、{2, 2}、{1, 1}</code> <br> <code>{1, 13, 17, 8}、{24, 3, 3, 8}、{0, 0, 0, 0}、{2, 2}、{1, 1}</code> <br> <code>{1, 14, 14, 1392}、{1536, 3, 3, 232}、{1, 1, 1, 1}、{1, 1}、{1, 1}、cutlass::conv::Mode::kCrossCorrelation、1、3</code> <br> <code>{1, 15, 19, 160}、{224, 1, 1, 160}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> <br> <code>{1, 16, 16, 160}、{224, 2, 3, 160}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> |
| <a id="decision-3307b29ea8a9"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{1, 19, 37, 160}、{224, 3, 3, 160}、{1, 1, 1, 1}、{2, 2}、{1, 1}</code> <br> <code>{1, 20, 24, 8}、{40, 3, 3, 8}、{3, 3, 3, 3}、{3, 3}、{1, 1}</code> <br> <code>{1, 224, 224, 8}、{64, 7, 7, 8}、{3, 3, 3, 3}、{2, 2}、{1, 1}</code> <br> <code>{1, 23, 21, 128}、{224, 3, 3, 128}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{1, 23, 21, 8}、{24, 3, 3, 8}、{1, 1, 1, 1}、{3, 3}、{1, 1}</code> <br> <code>{1, 233, 35, 48}、{24, 7, 5, 48}、{1, 233, 35, 24}</code> <br> <code>{1, 27, 23, 256}、{512, 3, 3, 256}、{0, 0, 0, 0}、{3, 3}、{1, 1}</code> |
| <a id="decision-ba3d22abba41"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{1, 27, 27, 256}、{512, 3, 3, 256}、{1, 1, 1, 1}、{1, 2}、{1, 1}</code> <br> <code>{1, 27, 27, 256}、{512, 3, 3, 256}、{1, 1, 1, 1}、{2, 1}、{1, 1}</code> <br> <code>{1, 27, 31, 256}、{512, 3, 3, 256}、{5, 5, 7, 7}、{3, 4}、{1, 1}</code> <br> <code>{1, 27, 35, 256}、{512, 7, 5, 256}、{11, 11, 7, 7}、{3, 5}、{1, 1}</code> <br> <code>{1, 29, 37, 160}、{224, 5, 5, 160}、{2, 2, 2, 2}、{1, 1}、{1, 1}</code> <br> <code>{1, 32, 32, 16}、{32, 3, 3, 16}、{1, 1, 1, 1}、{6, 2}、{1, 1}</code> <br> <code>{1, 55, 51, 256}、{512, 1, 1, 256}、{0, 0, 0, 0}、{2, 2}、{1, 1}</code> |
| <a id="decision-b2e69b6e10a0"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{1, 56, 56, 696}、{768, 3, 3, 232}、{1, 1, 1, 1}、{2, 2}、{1, 1}、cutlass::conv::Mode::kCrossCorrelation、1、3</code> <br> <code>{1, 71, 80, 32}、{64, 5, 5, 32}、{2, 2, 2, 2}、{2, 2}、{1, 1}</code> <br> <code>{3, 28, 28, 256}、{256, 2, 2, 256}、{0, 0, 0, 0}、{2, 2}、{1, 1}</code> <br> <code>{32, 24, 32, 32}、{32, 1, 2, 32}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> <br> <code>{4, 2, 3, 256}、{328, 3, 5, 256}、{1, 1, 1, 1}、{1, 1}、{1, 1}、{4, 1, 1, 328}</code> <br> <code>{4, 4, 5, 128}、{256, 3, 6, 128}、{0, 0, 0, 0}、{1, 1}、{1, 1}、{4, 3, 3, 256}</code> |
| <a id="decision-957aa7c89a1a"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{batch_size, 14, 14, 1024}、{256, 1, 1, 1024}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> <br> <code>{batch_size, 14, 14, 1024}、{〈x〉, 1, 1, 1024}、{0, 0, 0, 0}、{2, 2}、{1, 1}；x 取 2048、512</code> <br> <code>{batch_size, 14, 14, 256}、{1024, 1, 1, 256}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> <br> <code>{batch_size, 14, 14, 256}、{256, 3, 3, 256}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{batch_size, 28, 28, 128}、{128, 3, 3, 128}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{batch_size, 28, 28, 128}、{512, 1, 1, 128}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> |
| <a id="decision-f6988883abf9"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{batch_size, 28, 28, 512}、{128, 1, 1, 512}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> <br> <code>{batch_size, 28, 28, 512}、{〈x〉, 1, 1, 512}、{0, 0, 0, 0}、{2, 2}、{1, 1}；x 取 1024、256</code> <br> <code>{batch_size, 56, 56, 256}、{64, 1, 1, 256}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> <br> <code>{batch_size, 56, 56, 256}、{〈x〉, 1, 1, 256}、{0, 0, 0, 0}、{2, 2}、{1, 1}；x 取 128、512</code> <br> <code>{batch_size, 56, 56, 64}、{256, 1, 1, 64}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> <br> <code>{batch_size, 56, 56, 64}、{64, 1, 1, 64}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> |
| <a id="decision-7fbb33882649"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{batch_size, 56, 56, 64}、{64, 3, 3, 64}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> <br> <code>{batch_size, 7, 7, 2048}、{512, 1, 1, 2048}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> <br> <code>{batch_size, 7, 7, 512}、{2048, 1, 1, 512}、{0, 0, 0, 0}、{1, 1}、{1, 1}</code> <br> <code>{batch_size, 7, 7, 512}、{512, 3, 3, 512}、{1, 1, 1, 1}、{1, 1}、{1, 1}</code> |
| <a id="decision-017c620ebced"></a><code>cutlass::conv::Conv3dProblemSize</code> | <code>{1, 1, 15, 19, 160}、{224, 1, 3, 6, 160}、cutlass::Coord&lt;3&gt;({0, 0, 0})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> <br> <code>{1, 11, 15, 19, 64}、{32, 4, 3, 6, 64}、cutlass::Coord&lt;3&gt;({2, 1, 3})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> <br> <code>{batch_size, 16, 16, 16, 32}、{32, 3, 3, 3, 32}、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> |
| <a id="decision-31421cb5f58b"></a><code>cutlass::conv::Conv3dProblemSize</code> | <code>{batch_size, 16, 16, 16, 32}、{〈x〉, 2, 2, 2, 32}、cutlass::Coord&lt;3&gt;({0, 0, 0})、cutlass::Coord&lt;3&gt;({2, 2, 2})、cutlass::Coord&lt;3&gt;({1, 1, 1})；x 取 128、64</code> <br> <code>{batch_size, 32, 32, 32, 16}、{32, 2, 2, 2, 16}、cutlass::Coord&lt;3&gt;({0, 0, 0})、cutlass::Coord&lt;3&gt;({2, 2, 2})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> <br> <code>{batch_size, 32, 32, 32, 16}、{64, 2, 2, 2, 16}、cutlass::Coord&lt;3&gt;({0, 0, 0})、cutlass::Coord&lt;3&gt;({2, 2, 2})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> |
| <a id="decision-e55e2416c558"></a><code>cutlass::conv::Conv3dProblemSize</code> | <code>{batch_size, 8, 8, 8, 64}、{128, 2, 2, 2, 64}、cutlass::Coord&lt;3&gt;({0, 0, 0})、cutlass::Coord&lt;3&gt;({2, 2, 2})、cutlass::Coord&lt;3&gt;({1, 1, 1})</code> <br> <code>{batch_size, 〈x〉, 〈x〉, 〈x〉, 128}、{128, 3, 3, 3, 128}、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})；x 取 4、8</code> <br> <code>{batch_size, 〈x〉, 〈x〉, 〈x〉, 64}、{64, 3, 3, 3, 64}、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})、cutlass::Coord&lt;3&gt;({1, 1, 1})；x 取 16、8</code> |

固定源码示例。[coord.h L87-L87](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/coord.h#L87-L87) · [conv3d_problems.h L110-L110](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device/conv3d_problems.h#L110-L110)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-086326ee7571"></a><code>TensorHash</code> | <code>〈x〉、crc_hash → 返回 hash(tensor.data().get(), tensor.size() * cutlass::sizeof_bits&lt;Element&gt;::value / 8, crc)；返回 hash(view.data(), view.capacity() * cutlass::sizeof_bits&lt;Element&gt;::value / 8, crc)；x 取 A、B、C</code> |
| <a id="decision-04c1da49f9f2"></a><code>make_tensor</code> | <code>make_gmem_ptr(reinterpret_cast&lt;uint32_t*&gt;(〈x〉))、gmem_layout → 返回 MakeTensor&lt;T&gt;{}(args...)；返回 MakeTensor&lt;Iterator&gt;{}(iter, args...)；返回 make_tensor(make_smem_ptr(ptr.get(), layout.layout_a()), layout.layout_b())；返回 make_tensor(make_swizzle_ptr(ptr, layout.layout_a()), layout.layout_b())；x 取 g_in、g_out</code> |

固定源码示例。[cache_testbed_output.h L550-L554](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/test/unit/conv/cache_testbed_output.h#L550-L554) · [tensor_impl.hpp L398-L398](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/tensor_impl.hpp#L398-L398)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e11e20d981a6"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{1, 8, 8, threadblock_k * 2 * groups}、{conv_k, 3, 3, threadblock_k * 2}、{1, 1, 1, 1}、{1, 1}、{1, 1}、cutlass::conv::Mode::kCrossCorrelation、1、groups → cta_per_group_k &lt; 4 / groups &lt; 5</code> <br> <code>{1, 8, 8, threadblock_k * 2}、{threadblock_n / 2, 3, 3, threadblock_k / 2}、{1, 1, 1, 1}、{1, 1}、{1, 1}、cutlass::conv::Mode::kCrossCorrelation、1、4</code> <br> <code>{1, 8, 8, threadblock_k * 4}、{threadblock_n, 3, 3, threadblock_k * 2}、{1, 1, 1, 1}、{1, 1}、{1, 1}、cutlass::conv::Mode::kCrossCorrelation、1、2</code> |
| <a id="decision-545efe44fc95"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>{1, 8, 8, threadblock_k * 8}、{threadblock_n / 2, 3, 3, threadblock_k * 2}、{1, 1, 1, 1}、{1, 1}、{1, 1}、cutlass::conv::Mode::kCrossCorrelation、1、4</code> <br> <code>{1, 8, 8, threadblock_k}、{threadblock_n * 2, 3, 3, threadblock_k / 2}、{1, 1, 1, 1}、{1, 1}、{1, 1}、cutlass::conv::Mode::kCrossCorrelation、1、2</code> <br> <code>{1, 8, 8, threadblock_k}、{threadblock_n, 3, 3, threadblock_k / 2}、{1, 1, 1, 1}、{1, 1}、{1, 1}、cutlass::conv::Mode::kCrossCorrelation、1、2</code> |
| <a id="decision-473e5fbf71b5"></a><code>cutlass::layout::TensorCxRSKx</code> | <code>模板实参：32</code> <br> <code>模板实参：64</code> |
| <a id="decision-90ce46dcd890"></a><code>cutlass::layout::TensorNCxHWx</code> | <code>模板实参：32</code> <br> <code>模板实参：64</code> |
| <a id="decision-90ce8f298c4e"></a><code>layout::TensorCxRSKx</code> | <code>模板实参：32</code> <br> <code>模板实参：64</code> |
| <a id="decision-2302b15ea698"></a><code>layout::TensorNCxHWx</code> | <code>模板实参：32</code> <br> <code>模板实参：64</code> |

固定源码示例。[tensor.h L300-L301](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/layout/tensor.h#L300-L301) · [tensor.h L409-L410](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/layout/tensor.h#L409-L410)

<a id="decide-predicates"></a>

## 哪些输入会触发编译或运行门禁

先把输入代入右列的布尔式。编译期约束要求表达式为真；条件中出现的 mode 序号依照这个特化的张量布局。

### 元素类型、数值与转换

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-6b5790a3b0f6"></a><code>(not passed) / (IsPerChannelScaleEnabled) / i &lt; size_t(size(tensor_alpha))</code> | <code>testbed_conv.hpp</code> |
| <a id="decision-7c86f7d3ee64"></a><code>(not passed) / (IsPerChannelScaleEnabled) / i &lt; size_t(size(tensor_beta))</code> | <code>testbed_conv.hpp</code> |

固定源码示例。[mma_atom.hpp L637-L637](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_atom.hpp#L637-L637) · [tensor_zip.hpp L189-L189](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/tensor_zip.hpp#L189-L189)

### 调度、目标与后端

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-179c074d537e"></a><code>(DispatchPolicy::ArchTag::kMinComputeCapability &gt;= 90)</code> | <code>gemm_testbed_3x.hpp</code> |
| <a id="decision-93654dfbad4a"></a><code>batch_idx &lt; l / m_idx &lt; m / tiler_k_idx &lt; size&lt;1,1&gt;(tensorATiled)</code> | <code>sm90_sparse_gemm_compressor_legacy.hpp</code> |

固定源码示例。[mma_atom.hpp L637-L637](https://github.com/NVIDIA/cutlass/blob/147f5673d0c1c3dcf66f78d677fd647e4a020219/include/cute/atom/mma_atom.hpp#L637-L637) · [gemm_testbed_3x.hpp L3238-L3238](https://github.com/NVIDIA/cutlass/blob/147f5673d0c1c3dcf66f78d677fd647e4a020219/test/unit/gemm/device/gemm_testbed_3x.hpp#L3238-L3238)

### 生产者、消费者与完成

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-fde1acfafdff"></a><code>stage &lt; size&lt;1&gt;(tAgA)</code> | <code>tma_load_testbed.hpp</code> <br> <code>tma_mcast_load_testbed.hpp</code> |
| <a id="decision-e6431309a17e"></a><code>stage &lt; size&lt;1&gt;(tBgB)</code> | <code>tma_store_testbed.hpp</code> |

固定源码示例。[mma_atom.hpp L637-L637](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_atom.hpp#L637-L637) · [tensor_zip.hpp L189-L189](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/tensor_zip.hpp#L189-L189)

### 存储空间、地址与对齐

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-fd29527370d7"></a><code>i &lt; size(t_smem)</code> | <code>stsm.cu</code> |

固定源码示例。[mma_atom.hpp L637-L637](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_atom.hpp#L637-L637) · [stsm.cu L111-L111](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/cute/hopper/stsm.cu#L111-L111)

### 坐标、布局与分块

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-908ccac67c35"></a><code>(cute::rank(ProblemShapeType{}) == 4)</code> | <code>gemm_testbed_3x.hpp</code> |
| <a id="decision-46f46e894dd3"></a><code>(epsilon == 0.0f) / i &lt; size_t(size(reference))</code> | <code>testbed_conv.hpp</code> |
| <a id="decision-00cd5f196b74"></a><code>(not passed) / (IsBiasEnabled) / i &lt; size_t(size(tensor_bias))</code> | <code>testbed_conv.hpp</code> |
| <a id="decision-5ff78a1f918b"></a><code>(not passed) / i &lt; size_t(size(A))</code> | <code>testbed_conv.hpp</code> |
| <a id="decision-1a2386f0a211"></a><code>(not passed) / i &lt; size_t(size(B))</code> | <code>testbed_conv.hpp</code> |
| <a id="decision-79f28d746995"></a><code>(not passed) / i &lt; size_t(size(reference))</code> | <code>testbed_conv.hpp</code> |
| <a id="decision-a89d898f30ec"></a><code>(size(reference) != size(computed))</code> | <code>testbed_conv.hpp</code> |
| <a id="decision-18fd6ed29e77"></a><code>i &lt; int(size(hA_out)) &amp;&amp; count &gt; 0</code> | <code>tma_store_testbed.hpp</code> |
| <a id="decision-00acc7b7c66d"></a><code>i &lt; size(h_c_ref_tensor)</code> | <code>cooperative_gemm_common.hpp</code> |
| <a id="decision-fa2fd2365e79"></a><code>i &lt; size(sA)</code> | <code>bulk_load.cu</code> <br> <code>bulk_store.cu</code> |
| <a id="decision-66790c705705"></a><code>i &lt; size(tXrD)</code> | <code>movm.cu</code> |
| <a id="decision-e5274e723190"></a><code>i &lt; size(tXrS)</code> | <code>movm.cu</code> |

固定源码示例。[mma_atom.hpp L637-L637](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_atom.hpp#L637-L637) · [tensor_zip.hpp L189-L189](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/tensor_zip.hpp#L189-L189)

<a id="decide-values"></a>

## 输入怎样改变输出、偏移或容量

先选生效的入口和分支，再用这一行的式子换算返回值、容量或索引。涉及元素、字节、tile 和线程的量各按所写操作数计算。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-35d8f268fc1b"></a><code>CuTe make_layout</code> | <code>sA.layout()、Layout&lt;_1&gt;{} → tma_mcast_load_testbed.hpp</code> |

固定源码示例。[layout.hpp L366-L366](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout.hpp#L366-L366) · [tma_mcast_load_testbed.hpp L100-L100](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/cute/hopper/tma_mcast_load_testbed.hpp#L100-L100)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-1c7eb463ce77"></a><code>CuTe make_layout</code> | <code>cute::make_shape(M, N, L)、stride_d → gemm_testbed_3x.hpp</code> |
| <a id="decision-e4731cb244d0"></a><code>CuTe make_shape</code> | <code>M、N、L → gemm_testbed_3x.hpp</code> |

固定源码示例。[gemm_testbed_3x.hpp L2269-L2269](https://github.com/NVIDIA/cutlass/blob/147f5673d0c1c3dcf66f78d677fd647e4a020219/test/unit/gemm/device/gemm_testbed_3x.hpp#L2269-L2269) · [layout.hpp L366-L366](https://github.com/NVIDIA/cutlass/blob/147f5673d0c1c3dcf66f78d677fd647e4a020219/include/cute/layout.hpp#L366-L366)
