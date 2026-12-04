# CUTLASS 工具与原生算法的输入和返回

区分类型化入口、host 侧 can_implement 和真正执行 GEMM 的调用。

固定 M=N=128、E2M1/UE8M0 与 VS32 时，普通路径 K=768 通过主机谓词，769 被拒绝。分组路径还要检查主机端是否拿得到各组 shape。 [分组 FP4 的主机谓词](../cute-cpp/b300-blockscaled-gemm-layout.md#host-shape-and-vector)

从实际有序参数和原声明/实现读取输入条件、返回值或副作用。给多个兼容重载时，最终选择还要匹配实际类型。源码构造、指针包装和真实 CUDA 提交分别解释。

[回到 CUDA 调用与数据移动](launch-and-data-movement.md) · [GPU Wiki](../../README.md#by-problem)

<details>
<summary>Base{}.before_softmax</summary>

<a id="returns-78865e7096cd"></a>

**按形参类型选择**　<code>AccQK&amp; acc_qk, IndexQK const&amp; index_qk, ProblemSize const&amp; problem_size</code> → <code>ScaledBasis&lt;decltype(elem.value()), 1&gt;(elem.value()) / ScaledBasis&lt;decltype(elem.value()), 0&gt;(elem.value()) / elem</code>

</details>

<details>
<summary>TensorEquals</summary>

<a id="returns-812b333fd968"></a>

**按形参类型选择**　<code>TensorView&lt;Element, Layout&gt; const &amp;lhs, TensorView&lt;Element, Layout&gt; const &amp;rhs</code> → <code>false / bool(func)</code>；<code>TensorViewPlanarComplex&lt;Element, Layout&gt; const &amp;lhs, TensorViewPlanarComplex&lt;Element, Layout&gt; const &amp;rhs</code> → <code>false / false / bool(imag_func)</code>

</details>

<details>
<summary>TensorViewPlanarComplex_WriteLeastSignificantRank</summary>

<a id="returns-ecef1fd61fea"></a>

**按形参类型选择**　<code>std::ostream&amp; out, TensorViewPlanarComplex&lt;Element, Layout&gt; const&amp; view, Coord&lt;Layout::kRank&gt; const &amp;start_coord, int rank, std::streamsize width</code> → <code>out</code>

</details>

<details>
<summary>TensorView_WriteLeastSignificantRank</summary>

<a id="returns-e9d244a71201"></a>

**按形参类型选择**　<code>std::ostream&amp; out, TensorView&lt;Element, Layout&gt; const&amp; view, Coord&lt;Layout::kRank&gt; const &amp;start_coord, int rank, std::streamsize width</code> → <code>out</code>

</details>

<details>
<summary>coalesce</summary>

只对不改坐标到地址映射的 mode 合并；给 profile 时保留其子结构。

<a id="returns-041b902adbd0"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout, Shape const&amp; trg_profile</code> → <code>composition(layout.layout_a(), layout.offset(), coalesce(layout.layout_b(), trg_profile))</code>
<a id="returns-fedf3123cfb7"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>composition(layout.layout_a(), layout.offset(), coalesce(layout.layout_b()))</code>
<a id="returns-5c46872af4fe"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout, IntTuple const&amp; trg_profile</code> → <code>transform_layout(layout, trg_profile, &#91;&#93;(auto const&amp; l, auto const&amp; t) { return coalesce(l,t) / coalesce(layout)</code>
<a id="returns-f1b51c2e6391"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>detail::bw_coalesce&lt;R-2&gt;(flat_shape, flat_stride, get&lt;R-1&gt;(flat_shape), get&lt;R-1&gt;(flat_stride))</code>；<code>Shape const&amp; shape</code> → <code>cute::fold_first(flatten(shape), &#91;&#93;(auto const&amp; init, auto const&amp; a) { if constexpr (is_static&lt;decltype(back(init))&gt;::value == is_static&lt;decltype(a)&gt;::value) { return replace_back(init, back(init) * a) / append(init, a)</code>
<a id="returns-8460e31b1cbd"></a>

**按形参类型选择**　<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor, Profile const&amp; profile = {}</code> → <code>make_tensor(tensor.data(), coalesce(tensor.layout(), profile))</code>；<code>Tensor&lt;Engine,Layout&gt;&amp; tensor, Profile const&amp; profile = {}</code> → <code>make_tensor(tensor.data(), coalesce(tensor.layout(), profile))</code>；<code>Tensor&lt;Engine,Layout&gt;&amp;&amp; tensor, Profile const&amp; profile = {}</code> → <code>make_tensor(tensor.data(), coalesce(tensor.layout(), profile))</code>
<a id="returns-15ecd3cd812b"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>composition(layout.layout_a(), layout.offset(), coalesce(layout.layout_b()))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>detail::bw_coalesce&lt;R-2&gt;(flat_shape, flat_stride, get&lt;R-1&gt;(flat_shape), get&lt;R-1&gt;(flat_stride))</code>；<code>Shape const&amp; shape</code> → <code>cute::fold_first(flatten(shape), &#91;&#93;(auto const&amp; init, auto const&amp; a) { if constexpr (is_static&lt;decltype(back(init))&gt;::value == is_static&lt;decltype(a)&gt;::value) { return replace_back(init, back(init) * a) / append(init, a)</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor, Profile const&amp; profile = {}</code> → <code>make_tensor(tensor.data(), coalesce(tensor.layout(), profile))</code>；<code>Tensor&lt;Engine,Layout&gt;&amp; tensor, Profile const&amp; profile = {}</code> → <code>make_tensor(tensor.data(), coalesce(tensor.layout(), profile))</code>；<code>Tensor&lt;Engine,Layout&gt;&amp;&amp; tensor, Profile const&amp; profile = {}</code> → <code>make_tensor(tensor.data(), coalesce(tensor.layout(), profile))</code>
<a id="returns-bdf3669a9bc9"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout, Shape const&amp; trg_profile</code> → <code>composition(layout.layout_a(), layout.offset(), coalesce(layout.layout_b(), trg_profile))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout, IntTuple const&amp; trg_profile</code> → <code>transform_layout(layout, trg_profile, &#91;&#93;(auto const&amp; l, auto const&amp; t) { return coalesce(l,t) / coalesce(layout)</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor, Profile const&amp; profile = {}</code> → <code>make_tensor(tensor.data(), coalesce(tensor.layout(), profile))</code>；<code>Tensor&lt;Engine,Layout&gt;&amp; tensor, Profile const&amp; profile = {}</code> → <code>make_tensor(tensor.data(), coalesce(tensor.layout(), profile))</code>；<code>Tensor&lt;Engine,Layout&gt;&amp;&amp; tensor, Profile const&amp; profile = {}</code> → <code>make_tensor(tensor.data(), coalesce(tensor.layout(), profile))</code>

</details>

<details>
<summary>complement</summary>

<a id="returns-c5c3a0f121be"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout, CoTarget const&amp; cotarget</code> → <code>complement(layout.layout_b(), cotarget)</code>
<a id="returns-51244a3986a2"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout, CoTarget const&amp; cotarget</code> → <code>detail::complement(filter_layout.shape(), filter_layout.stride(), shape(cotarget))</code>
<a id="returns-4398048fc706"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>detail::complement(filter_layout.shape(), filter_layout.stride(), cosize(filter_layout))</code>
<a id="returns-45c70d7dbf67"></a>

**按形参类型选择**　<code>Shape const&amp; shape, Stride const&amp; stride, CoTarget const&amp; cotarget</code> → <code>make_layout(coalesce(cotarget)) / cute::make_tuple(remove&lt;min_idx&gt;(shape), remove&lt;min_idx&gt;(stride), append(result_shape , new_shape ), append(result_stride, new_stride)) / coalesce(make_layout(make_shape (result_shape , rest_shape ), make_stride(result_stride, rest_stride)))</code>

</details>

<details>
<summary>composition</summary>

外布局先保留，坐标先经过内布局，按 A(B(c)) 映射。

<a id="returns-771afddb6732"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; a, Tiler const&amp; b</code> → <code>composition(a.layout_a(), a.offset(), composition(a.layout_b(), b))</code>；<code>Layout&lt;ShapeA,StrideA&gt; const&amp; a, ComposedLayout&lt;A,O,B&gt; const&amp; b</code> → <code>composition(composition(a, b.layout_a()), b.layout_b())</code>
<a id="returns-31c55b6028ff"></a>

**按形参类型选择**　<code>Layout&lt;LShape,LStride&gt; const&amp; lhs, Layout&lt;RShape,RStride&gt; const&amp; rhs</code> → <code>detail::composition_impl(flat_lhs.shape(), flat_lhs.stride(), rhs.shape(), rhs.stride())</code>；<code>Layout&lt;LShape,LStride&gt; const&amp; lhs, Tiler const&amp; rhs</code> → <code>detail::transform_layout(lhs, rhs, &#91;&#93;(auto const&amp; l, auto const&amp; r) { return composition(l,r) / lhs / detail::composition_impl(flat_lhs.shape(), flat_lhs.stride(), rhs, Int&lt;1&gt;{})</code>
<a id="returns-e9229e14dbad"></a>

**按形参类型选择**　<code>Layout&lt;ShapeA,StrideA&gt; const&amp; a, Swizzle&lt;B,M,S&gt; const&amp; b</code> → <code>composition(make_swizzle&lt;active_Y,active_Z&gt;(), a)</code>；<code>Swizzle&lt;B,M,S&gt; const&amp; sxor, Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>composition(sxor, Int&lt;0&gt;{}, layout)</code>
<a id="returns-4cdcc46d9207"></a>

**按形参类型选择**　<code>LayoutA const&amp; layoutA, Offset const&amp; offset, LayoutB const&amp; layoutB</code> → <code>ComposedLayout&lt;LayoutA, Offset, LayoutB&gt;{layoutA, offset, layoutB}</code>
<a id="returns-b094e2ccc5ba"></a>

**按形参类型选择**　<code>Swizzle&lt;0,M,S&gt; const&amp;, Int&lt;0&gt; const&amp;, Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>layout</code>
<a id="returns-a638a6596a56"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; a, Tiler const&amp; b</code> → <code>composition(a.layout_a(), a.offset(), composition(a.layout_b(), b))</code>；<code>Layout&lt;LShape,LStride&gt; const&amp; lhs, Layout&lt;RShape,RStride&gt; const&amp; rhs</code> → <code>detail::composition_impl(flat_lhs.shape(), flat_lhs.stride(), rhs.shape(), rhs.stride())</code>；<code>Layout&lt;LShape,LStride&gt; const&amp; lhs, Tiler const&amp; rhs</code> → <code>detail::transform_layout(lhs, rhs, &#91;&#93;(auto const&amp; l, auto const&amp; r) { return composition(l,r) / lhs / detail::composition_impl(flat_lhs.shape(), flat_lhs.stride(), rhs, Int&lt;1&gt;{})</code>；<code>Layout&lt;ShapeA,StrideA&gt; const&amp; a, ComposedLayout&lt;A,O,B&gt; const&amp; b</code> → <code>composition(composition(a, b.layout_a()), b.layout_b())</code>；<code>Layout&lt;ShapeA,StrideA&gt; const&amp; a, Swizzle&lt;B,M,S&gt; const&amp; b</code> → <code>composition(make_swizzle&lt;active_Y,active_Z&gt;(), a)</code>；<code>Swizzle&lt;B,M,S&gt; const&amp; sxor, Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>composition(sxor, Int&lt;0&gt;{}, layout)</code>；<code>Swizzle&lt;B0,M0,S0&gt;, Swizzle&lt;B1,M1,S1&gt;</code> → <code>make_swizzle&lt;Y,Z&gt;()</code>；<code>Tensor &amp;&amp; tensor, Tiler const&amp; tiler</code> → <code>make_tensor(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data(), composition(tensor.layout(), tiler))</code>
<a id="returns-2b4ba6e56988"></a>

**按形参类型选择**　<code>LayoutA const&amp; layoutA, Offset const&amp; offset, LayoutB const&amp; layoutB</code> → <code>ComposedLayout&lt;LayoutA, Offset, LayoutB&gt;{layoutA, offset, layoutB}</code>；<code>Swizzle&lt;0,M,S&gt; const&amp;, Int&lt;0&gt; const&amp;, Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>layout</code>
<a id="returns-537c41b7c5ba"></a>

**按形参类型选择**　<code>Tensor &amp;&amp; tensor, Tiler const&amp; tiler</code> → <code>make_tensor(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data(), composition(tensor.layout(), tiler))</code>

</details>

<details>
<summary>consumer_release</summary>

以原声明的形参位置和实参类型选择可绑定的重载；返回值或设备执行不由单个源码调用点自行证明。 在原实现的相应重载中，输入映到下列返回或动作。若形参有多种兼容类型，各重载单列。

<a id="returns-a27b679568ad"></a>

**按形参类型选择**　<code>PipelineState state</code> → <code>impl_.consumer_release(state)</code>

</details>

<details>
<summary>consumer_wait</summary>

以原声明的形参位置和实参类型选择可绑定的重载；返回值或设备执行不由单个源码调用点自行证明。 在原实现的相应重载中，输入映到下列返回或动作。若形参有多种兼容类型，各重载单列。

<a id="returns-8669cd8a689a"></a>

**按形参类型选择**　<code>PipelineState state, ConsumerToken barrier_token = {BarrierStatus::WaitAgain}</code> → <code>impl_.consumer_wait(state, barrier_token)</code>

</details>

<details>
<summary>copy_if</summary>

以原声明的形参位置和实参类型选择可绑定的重载；返回值或设备执行不由单个源码调用点自行证明。 在原实现的相应重载中，输入映到下列返回或动作。若形参有多种兼容类型，各重载单列。

<a id="returns-ca04f209ad70"></a>

**按形参类型选择**　<code>AutoCopyAsync const&amp; cpy, PrdTensor const&amp; pred, Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src, Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> → <code>SM80_CP_ASYNC_CACHEGLOBAL&lt;SrcType,DstType&gt;{} / SM80_CP_ASYNC_CACHEALWAYS&lt;SrcType,DstType&gt;{} / UniversalCopy&lt;SrcType,DstType&gt;{} / UniversalCopy&lt;SrcType,DstType&gt;{} / UniversalCopy&lt;SrcType,DstType&gt;{}</code>；<code>CopyPolicy const&amp; copy_policy, PrdTensor const&amp; pred, Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src, Tensor&lt;DstEngine, DstLayout&gt; &amp;&amp; dst</code> → <code>copy_if(copy_policy, pred, src, dst)</code>；<code>Copy_Atom&lt;CopyArgs...&gt; const&amp; copy_atom, PredTensor const&amp; pred, Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src, Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> → <code>copy_if(copy_atom, tpred, src, dst)</code>；<code>TiledCopy&lt;CopyAtom, TV, Tiler&gt; const&amp; tiled_copy, PrdTensor const&amp; pred, Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src, Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> → <code>copy_if(static_cast&lt;CopyAtom const&amp;&gt;(tiled_copy), pred, src, dst)</code>
<a id="returns-d3cfe45bc39a"></a>

**按形参类型选择**　<code>AutoCopyAsync const&amp; cpy, PrdTensor const&amp; pred, Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src, Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> → <code>SM80_CP_ASYNC_CACHEGLOBAL&lt;SrcType,DstType&gt;{} / SM80_CP_ASYNC_CACHEALWAYS&lt;SrcType,DstType&gt;{} / UniversalCopy&lt;SrcType,DstType&gt;{} / UniversalCopy&lt;SrcType,DstType&gt;{} / UniversalCopy&lt;SrcType,DstType&gt;{}</code>；<code>CopyPolicy const&amp; copy_policy, PrdTensor const&amp; pred, Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src, Tensor&lt;DstEngine, DstLayout&gt; &amp;&amp; dst</code> → <code>copy_if(copy_policy, pred, src, dst)</code>；<code>TiledCopy&lt;CopyAtom, TV, Tiler&gt; const&amp; tiled_copy, PrdTensor const&amp; pred, Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src, Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> → <code>copy_if(static_cast&lt;CopyAtom const&amp;&gt;(tiled_copy), pred, src, dst)</code>
<a id="returns-48b8b8219a01"></a>

**按形参类型选择**　<code>Copy_Atom&lt;CopyArgs...&gt; const&amp; copy_atom, PredTensor const&amp; pred, Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src, Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> → <code>copy_if(copy_atom, tpred, src, dst)</code>；<code>PrdTensor const&amp; pred, Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src, Tensor&lt;DstEngine, DstLayout&gt; &amp;&amp; dst</code> → <code>copy_if(pred, src, dst)</code>
<a id="returns-4440021099cf"></a>

**按形参类型选择**　<code>PrdTensor const&amp; pred, Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src, Tensor&lt;DstEngine, DstLayout&gt; &amp;&amp; dst</code> → <code>copy_if(pred, src, dst)</code>

</details>

<details>
<summary>cosize</summary>

Layout 对相应 mode 取 coshape 大小。固定算例 (2,3):(1,4) 的 size 为 6，cosize 为 10；若用于分配，还要换成实际存储类型的字节数。

<a id="returns-d1e18def70ca"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>cosize&lt;Is...&gt;(layout.layout_b())</code>
<a id="returns-f8dd1c88583c"></a>

**按形参类型选择**　<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,LayoutB&gt; const&amp; layout</code> → <code>cosize&lt;Is...&gt;(layout.layout_b())</code>
<a id="returns-a994e9b76863"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(coshape&lt;Is...&gt;(layout))</code>
<a id="returns-fbd22f8e6620"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>cosize&lt;Is...&gt;(layout.layout_b())</code>；<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,LayoutB&gt; const&amp; layout</code> → <code>cosize&lt;Is...&gt;(layout.layout_b())</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(coshape&lt;Is...&gt;(layout))</code>
<a id="returns-914e4233aacc"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>cosize&lt;Is...&gt;(layout.layout_b())</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(coshape&lt;Is...&gt;(layout))</code>
<a id="returns-b5a450538e70"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>cosize&lt;Is...&gt;(layout.layout_b())</code>；<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,LayoutB&gt; const&amp; layout</code> → <code>cosize&lt;Is...&gt;(layout.layout_b())</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(coshape&lt;Is...&gt;(layout))</code>；<code>ZipLayout&lt;Layouts...&gt; const&amp; layouts</code> → <code>size(coshape&lt;Is...&gt;(layouts))</code>

</details>

<details>
<summary>cute::make_shape</summary>

<a id="returns-858930989d4f"></a>

**按形参类型选择**　<code>Ts const&amp;... t</code> → <code>{t...}</code>

</details>

<details>
<summary>cute::move</summary>

<a id="returns-dd28e3ba5089"></a>

**按形参类型选择**　<code>T&amp;&amp; t</code> → <code>static_cast&lt;remove_reference_t&lt;T&gt;&amp;&amp;&gt;(t)</code>

</details>

<details>
<summary>cute::size</summary>

size<I...> 选择相应 mode，未选 mode 时按该类型的逻辑域求大小。

<a id="returns-770dc3dfcf6c"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>size&lt;Is...&gt;(layout.layout_b())</code>；<code>IntTuple const&amp; a</code> → <code>product(a) / size(get&lt;Is...&gt;(a))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(shape&lt;Is...&gt;(layout))</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>size&lt;Is...&gt;(tensor.layout())</code>；<code>TiledMMA&lt;Args...&gt; const&amp; mma</code> → <code>size&lt;I...&gt;(mma.get_thr_layout_vmnk())</code>；<code>ZipLayout&lt;Layouts...&gt; const&amp; layouts</code> → <code>size&lt;Is...&gt;(get&lt;0&gt;(layouts.layouts_))</code>

</details>

<details>
<summary>cute::size&lt;0&gt;</summary>

<a id="returns-cedbddfdfa77"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>size&lt;Is...&gt;(layout.layout_b())</code>；<code>IntTuple const&amp; a</code> → <code>product(a) / size(get&lt;Is...&gt;(a))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(shape&lt;Is...&gt;(layout))</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>size&lt;Is...&gt;(tensor.layout())</code>；<code>TiledMMA&lt;Args...&gt; const&amp; mma</code> → <code>size&lt;I...&gt;(mma.get_thr_layout_vmnk())</code>；<code>ZipLayout&lt;Layouts...&gt; const&amp; layouts</code> → <code>size&lt;Is...&gt;(get&lt;0&gt;(layouts.layouts_))</code>

</details>

<details>
<summary>cutlass::conj</summary>

<a id="returns-0b04966f4a27"></a>

**按形参类型选择**　<code>T const&amp; z</code> → <code>detail::conj_impl(z)</code>；<code>complex&lt;T&gt; const&amp; z</code> → <code>{z.real(), -z.imag()}</code>；<code>cuDoubleComplex const&amp; z</code> → <code>make_cuDoubleComplex(z.x, -z.y)</code>；<code>cuFloatComplex const&amp; z</code> → <code>make_cuFloatComplex(z.x, -z.y)</code>

</details>

<details>
<summary>cutlass::constants::half</summary>

<a id="returns-d68655b7dce8"></a>

**按形参类型选择**　<code></code> → <code>complex&lt;bfloat16_t&gt;(half&lt;bfloat16_t&gt;(), bfloat16_t())</code>；<code></code> → <code>complex&lt;double&gt;(half&lt;double&gt;(), double())</code>；<code></code> → <code>complex&lt;float&gt;(half&lt;float&gt;(), float())</code>；<code></code> → <code>complex&lt;half_t&gt;(half&lt;half_t&gt;(), half_t())</code>；<code></code> → <code>complex&lt;tfloat32_t&gt;(half&lt;tfloat32_t&gt;(), tfloat32_t())</code>；<code></code> → <code>reinterpret_cast&lt;bfloat16_t const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;double const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;float const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;half_t const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;tfloat32_t const &amp;&gt;(bits)</code>

</details>

<details>
<summary>cutlass::constants::half_root_two</summary>

<a id="returns-1afd800f0506"></a>

**按形参类型选择**　<code></code> → <code>complex&lt;bfloat16_t&gt;(half_root_two&lt;bfloat16_t&gt;(), bfloat16_t())</code>；<code></code> → <code>complex&lt;double&gt;(half_root_two&lt;double&gt;(), double())</code>；<code></code> → <code>complex&lt;float&gt;(half_root_two&lt;float&gt;(), float())</code>；<code></code> → <code>complex&lt;half_t&gt;(half_root_two&lt;half_t&gt;(), half_t())</code>；<code></code> → <code>complex&lt;tfloat32_t&gt;(half_root_two&lt;tfloat32_t&gt;(), tfloat32_t())</code>；<code></code> → <code>reinterpret_cast&lt;bfloat16_t const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;double const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;float const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;half_t const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;tfloat32_t const &amp;&gt;(bits)</code>

</details>

<details>
<summary>cutlass::constants::one</summary>

<a id="returns-e3a73a2228ce"></a>

**按形参类型选择**　<code></code> → <code>complex&lt;bfloat16_t&gt;(one&lt;bfloat16_t&gt;(), bfloat16_t())</code>；<code></code> → <code>complex&lt;double&gt;(one&lt;double&gt;(), double())</code>；<code></code> → <code>complex&lt;float&gt;(one&lt;float&gt;(), float())</code>；<code></code> → <code>complex&lt;half_t&gt;(one&lt;half_t&gt;(), half_t())</code>；<code></code> → <code>complex&lt;tfloat32_t&gt;(one&lt;tfloat32_t&gt;(), tfloat32_t())</code>；<code></code> → <code>reinterpret_cast&lt;bfloat16_t const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;double const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;float const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;half_t const &amp;&gt;(bits)</code>；<code></code> → <code>reinterpret_cast&lt;tfloat32_t const &amp;&gt;(bits)</code>

</details>

<details>
<summary>cutlass::conv::implicit_gemm_problem_size</summary>

<a id="returns-d18b18051bdf"></a>

**按形参类型选择**　<code>Operator conv_operator, Conv2dProblemSize const &amp;problem_size</code> → <code>gemm::GemmCoord( problem_size.N * problem_size.P * problem_size.Q, problem_size.K, problem_size.R * problem_size.S * problem_size.C / problem_size.groups ) / gemm::GemmCoord( problem_size.N * problem_size.H * problem_size.W, problem_size.C, problem_size.R * problem_size.S * problem_size.K ) / gemm::GemmCoord( problem_size.K, problem_size.R * problem_size.S * problem_size.C, problem_size.N * problem_size.P * problem_size.Q ) / gemm::GemmCoord()</code>；<code>Operator conv_operator, Conv3dProblemSize const &amp;problem_size</code> → <code>gemm::GemmCoord( problem_size.N * problem_size.Z * problem_size.P * problem_size.Q, problem_size.K, problem_size.T * problem_size.R * problem_size.S * problem_size.C ) / gemm::GemmCoord( problem_size.N * problem_size.D * problem_size.H * problem_size.W, problem_size.C, problem_size.T * problem_size.R * problem_size.S * problem_size.K ) / gemm::GemmCoord( problem_size.K, problem_size.T * problem_size.R * problem_size.S * problem_size.C, problem_size.N * problem_size.Z * problem_size.P * problem_size.Q ) / gemm::GemmCoord()</code>

</details>

<details>
<summary>cutlass::conv::implicit_gemm_tensor_c_size</summary>

<a id="returns-d765275890d4"></a>

**按形参类型选择**　<code>Operator conv_operator, Conv2dProblemSize const &amp;problem_size</code> → <code>problem_size.output_size() / problem_size.activation_size() / problem_size.filter_size() / 0</code>；<code>Operator conv_operator, Conv3dProblemSize const &amp;problem_size</code> → <code>problem_size.output_size() / problem_size.activation_size() / problem_size.filter_size() / 0</code>

</details>

<details>
<summary>cutlass::fast_max</summary>

<a id="returns-1f5c2315835a"></a>

**按形参类型选择**　<code>T a, T b</code> → <code>(a &lt; b ? b : a)</code>；<code>float a, float b</code> → <code>fmaxf(a, b)</code>

</details>

<details>
<summary>cutlass::make_Coord</summary>

按参数的逻辑次序组成坐标。N/P/Q/K 的排列来自真实调用者，不因元素总数相等而可互换。

<a id="returns-c4cbc74776a6"></a>

**按形参类型选择**　<code>T _0, T _1, T _2, T _3</code> → <code>Coord&lt;4, T&gt;(values)</code>
<a id="returns-5619b88f5d17"></a>

**按形参类型选择**　<code>T _0, T _1, T _2, T _3, T _4</code> → <code>Coord&lt;5, T&gt;(values)</code>

</details>

<details>
<summary>cutlass::reduction::thread::detail::ApplyArrayOperator</summary>

<a id="returns-bac0934eba4f"></a>

**按形参类型选择**　<code>ReductionOp const &amp;reduction_op, Array&lt;Element, N&gt; const &amp;lhs, Array&lt;Element, N&gt; const &amp;rhs</code> → <code>vectorize_op(reduction_op, lhs, rhs)</code>

</details>

<details>
<summary>cutlass::round_up</summary>

<a id="returns-6448998ad733"></a>

**按形参类型选择**　<code>int a, int b</code> → <code>((a + b - 1) / b) * b</code>

</details>

<details>
<summary>cutlass::sm90_make_gated_shape</summary>

<a id="returns-69631eb043d9"></a>

**按形参类型选择**　<code>InputShape const&amp; shape</code> → <code>replace&lt;ModeIndex&gt;(shape, append(Tiler{}, shape_div(get&lt;ModeIndex&gt;(shape), Tiler{})))</code>

</details>

<details>
<summary>elem_less</summary>

<a id="returns-f3c9218ba3cb"></a>

**按形参类型选择**　<code>IntTupleA const&amp; a, IntTupleB const&amp; b</code> → <code>detail::elem_less_impl&lt;0&gt;(a, b) / a &lt; b</code>

</details>

<details>
<summary>flat_divide</summary>

按 tiler 对各 mode 分块，再按 flat_divide 合同展开 tile 与剩余 mode；不能用拼成的一维大小恢复原分片。

<a id="returns-fd49fcbd8e8c"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; a, Tiler const&amp; b</code> → <code>composition(a.layout_a(), a.offset(), flat_divide(a.layout_b(), b))</code>
<a id="returns-f34158ae0896"></a>

**按形参类型选择**　<code>Tensor &amp;&amp; tensor, Tiler const&amp; tiler</code> → <code>make_tensor(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data(), flat_divide(tensor.layout(), tiler))</code>
<a id="returns-a96eff8d8a89"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; a, Tiler const&amp; b</code> → <code>composition(a.layout_a(), a.offset(), flat_divide(a.layout_b(), b))</code>；<code>Layout&lt;LShape,LStride&gt; const&amp; layout, Tiler const&amp; tiler</code> → <code>result(repeat&lt;R0&gt;(_), repeat&lt;R1&gt;(_))</code>；<code>Tensor &amp;&amp; tensor, Tiler const&amp; tiler</code> → <code>make_tensor(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data(), flat_divide(tensor.layout(), tiler))</code>

</details>

<details>
<summary>left_inverse</summary>

<a id="returns-f42432d4256f"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>composition(left_inverse(layout.layout_b()), left_inverse(layout.offset()), left_inverse(layout.layout_a()))</code>
<a id="returns-76012d303fc9"></a>

**按形参类型选择**　<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,Layout&gt; const&amp; layout</code> → <code>composition(left_inverse(layout.layout_b()), layout.layout_a()) / composition(left_inverse(layout.layout_b()), left_inverse(layout.offset()), left_inverse(layout.layout_a()))</code>；<code>Swizzle&lt;B,M,S&gt; const&amp; sw</code> → <code>sw</code>；<code>T const&amp; t</code> → <code>-t</code>
<a id="returns-8fe1f43da5e8"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>append(c, vi*back(c)) / init / make_tuple(append(result_shape, istride / size(result_shape)), append(result_stride, get&lt;i&gt;(preprod_shape))) / coalesce(make_layout(append(result_shape, get&lt;decltype(back(sorted_seq))::value&gt;(lshape)), result_stride))</code>；<code>Underscore const&amp; _</code> → <code>_</code>
<a id="returns-aa15d9ba33e5"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>right_inverse(make_layout(layout, complement(layout)))</code>；<code>Underscore const&amp; _</code> → <code>_</code>
<a id="returns-d3c8c354fddc"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>composition(left_inverse(layout.layout_b()), left_inverse(layout.offset()), left_inverse(layout.layout_a()))</code>；<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,Layout&gt; const&amp; layout</code> → <code>composition(left_inverse(layout.layout_b()), layout.layout_a()) / composition(left_inverse(layout.layout_b()), left_inverse(layout.offset()), left_inverse(layout.layout_a()))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>append(c, vi*back(c)) / init / make_tuple(append(result_shape, istride / size(result_shape)), append(result_stride, get&lt;i&gt;(preprod_shape))) / coalesce(make_layout(append(result_shape, get&lt;decltype(back(sorted_seq))::value&gt;(lshape)), result_stride))</code>；<code>Swizzle&lt;B,M,S&gt; const&amp; sw</code> → <code>sw</code>；<code>T const&amp; t</code> → <code>-t</code>；<code>Underscore const&amp; _</code> → <code>_</code>
<a id="returns-e31b757f2131"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>composition(left_inverse(layout.layout_b()), left_inverse(layout.offset()), left_inverse(layout.layout_a()))</code>；<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,Layout&gt; const&amp; layout</code> → <code>composition(left_inverse(layout.layout_b()), layout.layout_a()) / composition(left_inverse(layout.layout_b()), left_inverse(layout.offset()), left_inverse(layout.layout_a()))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>right_inverse(make_layout(layout, complement(layout)))</code>；<code>Swizzle&lt;B,M,S&gt; const&amp; sw</code> → <code>sw</code>；<code>T const&amp; t</code> → <code>-t</code>；<code>Underscore const&amp; _</code> → <code>_</code>

</details>

<details>
<summary>make_fragment_A</summary>

<a id="returns-f967f894a4d1"></a>

**按形参类型选择**　<code>ATensor&amp;&amp; atensor</code> → <code>make_tensor&lt;FrgTypeA&gt;(static_cast&lt;ATensor&amp;&amp;&gt;(atensor)) / make_fragment_like&lt;FrgTypeA&gt;(atensor)</code>

</details>

<details>
<summary>make_fragment_B</summary>

<a id="returns-2b0b96bef2dc"></a>

**按形参类型选择**　<code>BTensor&amp;&amp; btensor</code> → <code>make_tensor&lt;FrgTypeB&gt;(static_cast&lt;BTensor&amp;&amp;&gt;(btensor)) / make_fragment_like&lt;FrgTypeB&gt;(btensor)</code>

</details>

<details>
<summary>make_fragment_C</summary>

<a id="returns-b13f6293731e"></a>

**按形参类型选择**　<code>CTensor&amp;&amp; ctensor</code> → <code>make_tensor&lt;FrgTypeC&gt;(shape(ctensor))</code>

</details>

<details>
<summary>make_fragment_like</summary>

<a id="returns-a649b8b66f23"></a>

**按形参类型选择**　<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,Layout&gt; const&amp; layout</code> → <code>make_fragment_like(layout.layout_b())</code>
<a id="returns-e6c601a3d365"></a>

**按形参类型选择**　<code>Layout const&amp; layout</code> → <code>make_tensor&lt;NewT&gt;(make_fragment_like(layout))</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>make_fragment_like&lt;NewT&gt;(tensor.layout())</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>make_fragment_like&lt;typename Engine::value_type&gt;(tensor.layout())</code>
<a id="returns-4f515b3e34c3"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>tiled_product(make_layout(get&lt;0&gt;(layout.shape()), compact_major&lt;LayoutLeft&gt;(filter_zeros(get&lt;0&gt;(layout.stride()), get&lt;0&gt;(layout.shape())))), make_ordered_layout(take&lt;1,R&gt;(layout.shape()), take&lt;1,R&gt;(layout.stride()))) / make_layout(layout.shape())</code>；<code>Shape const&amp; shape</code> → <code>make_layout(shape)</code>
<a id="returns-a6482edd29fe"></a>

**按形参类型选择**　<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,Layout&gt; const&amp; layout</code> → <code>make_fragment_like(layout.layout_b())</code>；<code>Layout const&amp; layout</code> → <code>make_tensor&lt;NewT&gt;(make_fragment_like(layout))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>tiled_product(make_layout(get&lt;0&gt;(layout.shape()), compact_major&lt;LayoutLeft&gt;(filter_zeros(get&lt;0&gt;(layout.stride()), get&lt;0&gt;(layout.shape())))), make_ordered_layout(take&lt;1,R&gt;(layout.shape()), take&lt;1,R&gt;(layout.stride()))) / make_layout(layout.shape())</code>；<code>Shape const&amp; shape</code> → <code>make_layout(shape)</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>make_fragment_like&lt;NewT&gt;(tensor.layout())</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>make_fragment_like&lt;typename Engine::value_type&gt;(tensor.layout())</code>

</details>

<details>
<summary>make_identity_tensor</summary>

<a id="returns-c1a74e5cacba"></a>

**按形参类型选择**　<code>Shape const&amp; shape</code> → <code>make_coord_tensor(make_identity_layout(shape))</code>
<a id="returns-dc06bd0485e3"></a>

**按形参类型选择**　<code>Shape const&amp; shape</code> → <code>make_counting_tensor(make_identity_layout(shape))</code>

</details>

<details>
<summary>make_layout</summary>

输入显式 shape 和 stride 时保留二者构造映射。仅给 shape 默认用 LayoutLeft；给 LayoutRight 时从另一端生成紧凑 stride；输入两个 Layout 时把 shape 和 stride 分别成对组合。

<a id="returns-ba7e0515eb46"></a>

**按形参类型选择**　<code>Layout&lt;Shape0,Stride0&gt; const&amp; layout0</code> → <code>make_layout(make_shape (layout0.shape() ), make_stride(layout0.stride()))</code>；<code>Shape const&amp; shape</code> → <code>make_layout(shape, compact_major&lt;LayoutLeft&gt;(shape))</code>；<code>Swizzle&lt;B,M,S&gt; const&amp; sxor</code> → <code>composition(sxor, Layout&lt;Int&lt;M+B+abs(S)&gt;,Int&lt;1&gt;&gt;{})</code>
<a id="returns-e04663ebb71a"></a>

**按形参类型选择**　<code>Layout&lt;Shape0,Stride0&gt; const&amp; layout0, Layout&lt;Shape1,Stride1&gt; const&amp; layout1</code> → <code>make_layout(make_shape (layout0.shape() , layout1.shape() ), make_stride(layout0.stride(), layout1.stride()))</code>；<code>Layout&lt;Shape0,Stride0&gt; const&amp; layout0, Layout&lt;Shape1,Stride1&gt; const&amp; layout1, Layout&lt;Shapes,Strides&gt; const&amp;... layouts</code> → <code>make_layout(make_shape (layout0.shape() , layout1.shape() , layouts.shape()... ), make_stride(layout0.stride(), layout1.stride(), layouts.stride()...))</code>；<code>Shape const&amp; shape, LayoutLeft</code> → <code>make_layout(shape, compact_major&lt;LayoutLeft&gt;(shape))</code>；<code>Shape const&amp; shape, LayoutRight</code> → <code>make_layout(shape, compact_major&lt;LayoutRight&gt;(shape))</code>；<code>Shape const&amp; shape, Stride const&amp; stride</code> → <code>Layout&lt;Shape,Stride&gt;(shape, stride)</code>
<a id="returns-452b948b377a"></a>

**按形参类型选择**　<code>Layout&lt;Shape0,Stride0&gt; const&amp; layout0, Layout&lt;Shape1,Stride1&gt; const&amp; layout1, Layout&lt;Shapes,Strides&gt; const&amp;... layouts</code> → <code>make_layout(make_shape (layout0.shape() , layout1.shape() , layouts.shape()... ), make_stride(layout0.stride(), layout1.stride(), layouts.stride()...))</code>
<a id="returns-1724b2cdf620"></a>

**按形参类型选择**　<code>Layout&lt;Shape0,Stride0&gt; const&amp; layout0</code> → <code>make_layout(make_shape (layout0.shape() ), make_stride(layout0.stride()))</code>；<code>Shape const&amp; shape</code> → <code>make_layout(shape, compact_major&lt;LayoutLeft&gt;(shape))</code>
<a id="returns-6058dd0d68e9"></a>

**按形参类型选择**　<code>Shape const &amp;shape, CustomStride const &amp;stride</code> → <code>Layout&lt;Shape, CustomStride&gt;(shape, stride)</code>

</details>

<details>
<summary>make_layout_like</summary>

<a id="returns-a828836b0901"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>make_layout(layout.shape(), compact_order(filter_zeros(layout.stride(), layout.shape()), layout.stride()))</code>

</details>

<details>
<summary>make_ordered_layout</summary>

<a id="returns-8086acd6f601"></a>

**按形参类型选择**　<code>Shape const&amp; shape, Order const&amp; order</code> → <code>make_layout(shape, compact_order(shape, order))</code>

</details>

<details>
<summary>make_shape</summary>

以实参原顺序组合 extent，不分配储存。M,K,L 与 N,K,L 适用于不同输入。

<a id="returns-0ea5d73460da"></a>

**按形参类型选择**　<code>Ts const&amp;... t</code> → <code>{t...}</code>

</details>

<details>
<summary>make_stride</summary>

以原顺序组合步长；0 允许广播，1 表示每个该轴单位推进一个地址单位。

<a id="returns-85fc2fcb0068"></a>

**按形参类型选择**　<code>Ts const&amp;... t</code> → <code>{t...}</code>

</details>

<details>
<summary>make_tensor</summary>

首项是指针或迭代器时以该数据引擎和后续布局建视图；显式元素类型及静态 shape 的 owning 形式另有存储。swizzle 指针特化可把布局的 swizzle 部分移到 engine。

<a id="returns-eb649a5e4f79"></a>

**按形参类型选择**　<code>Args const&amp;... args</code> → <code>MakeTensor&lt;T&gt;{}(args...)</code>；<code>Iterator const&amp; iter, Args const&amp;... args</code> → <code>MakeTensor&lt;Iterator&gt;{}(iter, args...)</code>；<code>Iterator const&amp; ptr, ComposedLayout&lt;SwizzleFn,smem_ptr_flag_bits&lt;B&gt;,Layout&gt; const&amp; layout</code> → <code>make_tensor(make_smem_ptr(ptr.get(), layout.layout_a()), layout.layout_b())</code>；<code>Iterator const&amp; ptr, ComposedLayout&lt;SwizzleFn,smem_sparse_ptr_flag_bits&lt;S,B&gt;,Layout&gt; const&amp; layout</code> → <code>make_tensor(make_swizzle_ptr(ptr, layout.layout_a()), layout.layout_b())</code>
<a id="returns-912a7a030602"></a>

**按形参类型选择**　<code>Args const&amp;... args</code> → <code>MakeTensor&lt;T&gt;{}(args...)</code>；<code>Iterator const&amp; iter, Args const&amp;... args</code> → <code>MakeTensor&lt;Iterator&gt;{}(iter, args...)</code>
<a id="returns-00dfd6e815f3"></a>

**按形参类型选择**　<code>Iterator const&amp; ptr, ComposedLayout&lt;SwizzleFn,smem_ptr_flag_bits&lt;B&gt;,Layout&gt; const&amp; layout</code> → <code>make_tensor(make_smem_ptr(ptr.get(), layout.layout_a()), layout.layout_b())</code>；<code>Iterator const&amp; ptr, ComposedLayout&lt;SwizzleFn,smem_sparse_ptr_flag_bits&lt;S,B&gt;,Layout&gt; const&amp; layout</code> → <code>make_tensor(make_swizzle_ptr(ptr, layout.layout_a()), layout.layout_b())</code>

</details>

<details>
<summary>make_tensor_like</summary>

<a id="returns-6664cfff5eac"></a>

**按形参类型选择**　<code>Layout const&amp; layout</code> → <code>make_tensor&lt;NewT&gt;(make_layout_like(layout))</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>make_tensor_like&lt;NewT&gt;(tensor.layout())</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>make_tensor_like&lt;typename Engine::value_type&gt;(tensor.layout())</code>

</details>

<details>
<summary>make_tma_copy</summary>

<a id="returns-f14e2c356b56"></a>

**按形参类型选择**　<code>CopyOp const&amp; copy_op, Tensor&lt;GEngine,GLayout&gt; const&amp; gtensor, SLayout const&amp; slayout, CTA_Tiler const&amp; cta_tiler, Cluster_Size const&amp; cluster_size</code> → <code>make_im2col_tma_copy(copy_op, gtensor, slayout, cta_tiler, cluster_size) / detail::make_tma_copy_tiled&lt;TmaType&gt;(copy_op, gtensor, slayout, cta_t_tile, cta_v_tile)</code>

</details>

<details>
<summary>partition_fragment_C</summary>

<a id="returns-d987feee3c96"></a>

**按形参类型选择**　<code>TiledMMA&lt;Args...&gt; const&amp; mma, Shape_MN const&amp; shapeMN</code> → <code>make_tensor&lt;typename TiledMMA&lt;Args...&gt;::FrgTypeC&gt;(partition_shape_C(mma, shapeMN))</code>

</details>

<details>
<summary>producer_commit</summary>

以原声明的形参位置和实参类型选择可绑定的重载；返回值或设备执行不由单个源码调用点自行证明。 在原实现的相应重载中，输入映到下列返回或动作。若形参有多种兼容类型，各重载单列。

<a id="returns-4fb56ef0eb68"></a>

**按形参类型选择**　<code>uint32_t stage, uint32_t phase</code> → <code>cs.x * cs.y</code>

</details>

<details>
<summary>right_inverse</summary>

<a id="returns-1c29e0e658c2"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>composition(right_inverse(layout.layout_b()), right_inverse(layout.offset()), right_inverse(layout.layout_a()))</code>
<a id="returns-7ba5fc2dd94b"></a>

**按形参类型选择**　<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,Layout&gt; const&amp; layout</code> → <code>composition(right_inverse(layout.layout_b()), layout.layout_a()) / composition(right_inverse(layout.layout_b()), right_inverse(layout.offset()), right_inverse(layout.layout_a()))</code>；<code>Swizzle&lt;B,M,S&gt; const&amp; sw</code> → <code>sw</code>；<code>T const&amp; t</code> → <code>-t</code>
<a id="returns-107d94906e4d"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>Layout&lt;_1,_0&gt;{} / make_layout(unwrap(transform(iseq, &#91;&amp;&#93;(auto i) { return shape&lt;i&gt;(flat_layout) / signum(stride&lt;i&gt;(flat_layout)) * get&lt;i&gt;(rstride)</code>；<code>Underscore const&amp; _</code> → <code>_</code>
<a id="returns-68a03cd87abb"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>append(c, vi*back(c)) / conditional_return&lt;is_static_v&lt;decltype(d)&gt;&gt;(cute::tuple{i}, cute::tuple&lt;&gt;{}) / get&lt;i&gt;(lstride) / make_tuple(append(get&lt;0&gt;(init), ishape), append(get&lt;1&gt;(init), get&lt;i&gt;(preprod_shape)), ishape * istride) / init / coalesce(make_layout(result_shape, result_stride))</code>；<code>Underscore const&amp; _</code> → <code>_</code>
<a id="returns-19efc4e36790"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>composition(right_inverse(layout.layout_b()), right_inverse(layout.offset()), right_inverse(layout.layout_a()))</code>；<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,Layout&gt; const&amp; layout</code> → <code>composition(right_inverse(layout.layout_b()), layout.layout_a()) / composition(right_inverse(layout.layout_b()), right_inverse(layout.offset()), right_inverse(layout.layout_a()))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>append(c, vi*back(c)) / conditional_return&lt;is_static_v&lt;decltype(d)&gt;&gt;(cute::tuple{i}, cute::tuple&lt;&gt;{}) / get&lt;i&gt;(lstride) / make_tuple(append(get&lt;0&gt;(init), ishape), append(get&lt;1&gt;(init), get&lt;i&gt;(preprod_shape)), ishape * istride) / init / coalesce(make_layout(result_shape, result_stride))</code>；<code>Swizzle&lt;B,M,S&gt; const&amp; sw</code> → <code>sw</code>；<code>T const&amp; t</code> → <code>-t</code>；<code>Underscore const&amp; _</code> → <code>_</code>
<a id="returns-e07eec4e0d1b"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>composition(right_inverse(layout.layout_b()), right_inverse(layout.offset()), right_inverse(layout.layout_a()))</code>；<code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,Layout&gt; const&amp; layout</code> → <code>composition(right_inverse(layout.layout_b()), layout.layout_a()) / composition(right_inverse(layout.layout_b()), right_inverse(layout.offset()), right_inverse(layout.layout_a()))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>Layout&lt;_1,_0&gt;{} / make_layout(unwrap(transform(iseq, &#91;&amp;&#93;(auto i) { return shape&lt;i&gt;(flat_layout) / signum(stride&lt;i&gt;(flat_layout)) * get&lt;i&gt;(rstride)</code>；<code>Swizzle&lt;B,M,S&gt; const&amp; sw</code> → <code>sw</code>；<code>T const&amp; t</code> → <code>-t</code>；<code>Underscore const&amp; _</code> → <code>_</code>

</details>

<details>
<summary>size</summary>

以原声明的形参位置和实参类型选择可绑定的重载；返回值或设备执行不由单个源码调用点自行证明。 在原实现的相应重载中，输入映到下列返回或动作。若形参有多种兼容类型，各重载单列。

size 依输入类型取逻辑大小。对 IntTuple 默认将 extents 连乘；size<I...> 只求所选嵌套 mode。Tensor 委托其 layout，TiledMMA 使用线程布局，ZipLayout 取第一个已约束相容的 layout。

<a id="returns-d751650c8447"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>size&lt;Is...&gt;(layout.layout_b())</code>；<code>IntTuple const&amp; a</code> → <code>product(a) / size(get&lt;Is...&gt;(a))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(shape&lt;Is...&gt;(layout))</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>size&lt;Is...&gt;(tensor.layout())</code>；<code>TiledMMA&lt;Args...&gt; const&amp; mma</code> → <code>size&lt;I...&gt;(mma.get_thr_layout_vmnk())</code>；<code>ZipLayout&lt;Layouts...&gt; const&amp; layouts</code> → <code>size&lt;Is...&gt;(get&lt;0&gt;(layouts.layouts_))</code>
<a id="returns-33a4f5c40f44"></a>

**按形参类型选择**　<code>TiledMMA&lt;Args...&gt; const&amp; mma</code> → <code>size&lt;I...&gt;(mma.get_thr_layout_vmnk())</code>
<a id="returns-b7db0225c078"></a>

**按形参类型选择**　<code>TiledCopy&lt;Args...&gt; const&amp;</code> → <code>typename TiledCopy&lt;Args...&gt;::TiledNumThr{}</code>
<a id="returns-a41ac157eb07"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>size&lt;Is...&gt;(layout.layout_b())</code>；<code>IntTuple const&amp; a</code> → <code>product(a) / size(get&lt;Is...&gt;(a))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(shape&lt;Is...&gt;(layout))</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>size&lt;Is...&gt;(tensor.layout())</code>；<code>TiledMMA&lt;Args...&gt; const&amp; mma</code> → <code>size&lt;I...&gt;(mma.get_thr_layout_vmnk())</code>；<code>ZipLayout&lt;Layouts...&gt; const&amp; layouts</code> → <code>size&lt;Is...&gt;(get&lt;0&gt;(layouts.layouts_))</code>
<a id="returns-5feae9a93c0c"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>size&lt;Is...&gt;(layout.layout_b())</code>
<a id="returns-866f7f83e925"></a>

**按形参类型选择**　<code>IntTuple const&amp; a</code> → <code>product(a) / size(get&lt;Is...&gt;(a))</code>
<a id="returns-a3200f38a84d"></a>

**按形参类型选择**　<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(shape&lt;Is...&gt;(layout))</code>
<a id="returns-01262756d3ca"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>size&lt;Is...&gt;(layout.layout_b())</code>；<code>IntTuple const&amp; a</code> → <code>product(a) / size(get&lt;Is...&gt;(a))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(shape&lt;Is...&gt;(layout))</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>size&lt;Is...&gt;(tensor.layout())</code>；<code>TiledCopy&lt;Args...&gt; const&amp;</code> → <code>typename TiledCopy&lt;Args...&gt;::TiledNumThr{}</code>；<code>TiledMMA&lt;Args...&gt; const&amp; mma</code> → <code>size&lt;I...&gt;(mma.get_thr_layout_vmnk())</code>；<code>ZipLayout&lt;Layouts...&gt; const&amp; layouts</code> → <code>size&lt;Is...&gt;(get&lt;0&gt;(layouts.layouts_))</code>
<a id="returns-8f7c52de46bc"></a>

**按形参类型选择**　<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>size&lt;Is...&gt;(tensor.layout())</code>
<a id="returns-9d469d6614a5"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> → <code>size&lt;Is...&gt;(layout.layout_b())</code>；<code>IntTuple const&amp; a</code> → <code>product(a) / size(get&lt;Is...&gt;(a))</code>；<code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> → <code>size(shape&lt;Is...&gt;(layout))</code>；<code>Tensor&lt;Engine,Layout&gt; const&amp; tensor</code> → <code>size&lt;Is...&gt;(tensor.layout())</code>；<code>TiledMMA&lt;Args...&gt; const&amp; mma</code> → <code>size&lt;I...&gt;(mma.get_thr_layout_vmnk())</code>；<code>ZipLayout&lt;Layouts...&gt; const&amp; layouts</code> → <code>size&lt;Is...&gt;(get&lt;0&gt;(layouts.layouts_))</code>
<a id="returns-bbfb882d3e5e"></a>

**按形参类型选择**　<code>ZipLayout&lt;Layouts...&gt; const&amp; layouts</code> → <code>size&lt;Is...&gt;(get&lt;0&gt;(layouts.layouts_))</code>
<a id="returns-70f19921337d"></a>

**按形参类型选择**　<code>TiledCopy&lt;Args...&gt; const&amp;</code> → <code>typename TiledCopy&lt;Args...&gt;::TiledNumThr{}</code>；<code>TiledMMA&lt;Args...&gt; const&amp; mma</code> → <code>size&lt;I...&gt;(mma.get_thr_layout_vmnk())</code>
<a id="returns-4aa819442482"></a>

**按形参类型选择**　<code>TensorExtent const&amp; extents</code> → <code>size</code>
<a id="returns-25b234dcd5d6"></a>

**按形参类型选择**　<code></code> → <code>0</code>；<code></code> → <code>N</code>

</details>

<details>
<summary>tensor</summary>

<a id="returns-04345c83204c"></a>

**按形参类型选择**　<code>Tensor&amp;&amp; tensor</code> → <code>tensor / make_tensor(tensor.data(), get&lt;Is...&gt;(tensor.layout()))</code>

</details>

<details>
<summary>tensor_B.at</summary>

<a id="returns-655d6cdd76b8"></a>

**按形参类型选择**　<code>int dim</code> → <code>idx&#91;dim&#93;</code>

</details>

<details>
<summary>tensor_B.extent</summary>

<a id="returns-b94d455eb898"></a>

**按形参类型选择**　<code></code> → <code>extent_</code>

</details>

<details>
<summary>tensor_B.extent().h</summary>

<a id="returns-e11ed0d7adbf"></a>

**按形参类型选择**　<code></code> → <code>this-&gt;at(kH)</code>

</details>

<details>
<summary>tensor_B.extent().w</summary>

<a id="returns-2b4a76f63f28"></a>

**按形参类型选择**　<code></code> → <code>this-&gt;at(kW)</code>

</details>

<details>
<summary>tensor_C.extent</summary>

<a id="returns-e0401f6f05ba"></a>

**按形参类型选择**　<code></code> → <code>extent_</code>

</details>

<details>
<summary>tensor_a.at</summary>

<a id="returns-8a6e071e41b0"></a>

**按形参类型选择**　<code>TensorCoord const&amp; coord</code> → <code>host_data(offset(coord))</code>

</details>

<details>
<summary>tensor_tokens.at</summary>

<a id="returns-71b1b0afd3d8"></a>

**按形参类型选择**　<code>std::string const &amp;name</code> → <code>*allocations_.at(name)</code>

</details>

<details>
<summary>tiled_divide</summary>

<a id="returns-b75d7e729587"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; a, Tiler const&amp; b</code> → <code>composition(a.layout_a(), a.offset(), tiled_divide(a.layout_b(), b))</code>
<a id="returns-c4587ab0772a"></a>

**按形参类型选择**　<code>Layout&lt;LShape,LStride&gt; const&amp; layout, Tiler const&amp; tiler</code> → <code>result(_, repeat&lt;R1&gt;(_))</code>
<a id="returns-5bee581093eb"></a>

**按形参类型选择**　<code>ComposedLayout&lt;A,O,B&gt; const&amp; a, Tiler const&amp; b</code> → <code>composition(a.layout_a(), a.offset(), tiled_divide(a.layout_b(), b))</code>；<code>Layout&lt;LShape,LStride&gt; const&amp; layout, Tiler const&amp; tiler</code> → <code>result(_, repeat&lt;R1&gt;(_))</code>；<code>Tensor &amp;&amp; tensor, Tiler const&amp; tiler</code> → <code>make_tensor(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data(), tiled_divide(tensor.layout(), tiler))</code>
<a id="returns-ecc6c65ae563"></a>

**按形参类型选择**　<code>Tensor &amp;&amp; tensor, Tiler const&amp; tiler</code> → <code>make_tensor(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data(), tiled_divide(tensor.layout(), tiler))</code>

</details>

<details>
<summary>uncompressed_tensor_a.at</summary>

<a id="returns-b828d4960db1"></a>

**按形参类型选择**　<code>TensorCoord const&amp; coord</code> → <code>host_data(offset(coord))</code>

</details>

<a id="decide-historic"></a>

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-f20c88e3f96c"></a><code>hopper-cutedsl-sm90 · Copy Operation Classes</code> | <code>赋型/赋值 (copy_atom, tma_tensor) ← make_tiled_tma_atom(op=CopyBulkTensorTileG2SOp, gmem_tensor=mA, smem_layout_=smem_layout, cta_tiler=cta_tiler, num_multicast=1, internal_type=None)</code> |
| <a id="decision-acebe0ec48b4"></a><code>hopper-cutedsl-sm90 · MmaF16BF16Op — FP16/BF16 WGMMA</code> | <code>赋型/赋值 mma_op ← MmaF16BF16Op(ab_dtype=cutlass.Float16, acc_dtype=cutlass.Float32, instruction_shape=(64, 128, 16), a_src=OperandSource.smem, a_major_mode=OperandMajorMode.K, b_major_mode=OperandMajorMode.K)</code> |
| <a id="decision-59e5672f5048"></a><code>hopper-cutedsl-sm90 · MmaF8Op — FP8 WGMMA</code> | <code>赋型/赋值 mma_op ← MmaF8Op(a_dtype=cutlass.Float8E4M3, b_dtype=cutlass.Float8E5M2, acc_dtype=cutlass.Float32, instruction_shape=(64, 128, 32), a_src=OperandSource.smem, a_major_mode=OperandMajorMode.K, b_major_mode=OperandMajorMode.K)</code> |
| <a id="decision-df5914f93bd1"></a><code>hopper-cutedsl-sm90 · SMEM Layout Construction</code> | <code>赋型/赋值 smem_a ← make_smem_layout_a(a_layout=LayoutEnum.ColumnMajor, mma_tiler_mnk=(128, 128, 32), a_dtype=cutlass.Float16, num_stages=4)</code> <br> <code>赋型/赋值 smem_b ← make_smem_layout_b(b_layout, mma_tiler_mnk, b_dtype, num_stages)；赋型/赋值 smem_epi ← make_smem_layout_epi(epi_dtype, epi_layout, epi_tile, epi_stage)</code> |
| <a id="decision-aa25ac060a66"></a><code>nvidia-cutedsl-arch-primitives · TMEM (Tensor Memory)</code> | <code>调用 alloc_tmem(num_columns, smem_ptr_to_write_address, arch='sm_100')；调用 dealloc_tmem(tmem_ptr, num_columns)</code> |
| <a id="decision-9d74c0592df5"></a><code>tma-tensor-memory-accelerator · Mode: TMA Store (Epilogue Write-back)</code> | <code>赋型/赋值 tma_store_c ← cute.make_tma_copy(cute.SM90_TMA_STORE, c_tensor, smem_layout_c, tile_shape_c)</code> |

固定源码示例。[nvidia-cutedsl-arch-primitives.md L333-L334](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/nvidia-cutedsl-arch-primitives.md?plain=1#L333-L334) · [tma-tensor-memory-accelerator.md L37-L38](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/hands-on/tma-tensor-memory-accelerator.md?plain=1#L37-L38)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-3bf1228f1dc7"></a><code>nvidia-cutedsl-arch-primitives · Load</code> | <code>赋型/赋值 val ← load(ptr, dtype=cutlass.Float32, cop='ca', level1_eviction_priority='evict_normal', level_prefetch_size='size_128b', sem='acquire', scope='gpu')</code> |

固定源码示例。[nvidia-cutedsl-arch-primitives.md L214-L220](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/nvidia-cutedsl-arch-primitives.md?plain=1#L214-L220)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b313c50a7da7"></a><code>cute-dsl · TMEM as CuTe Locale</code> | <code>调用 copy(tmem_tensor, reg_tensor)</code> |
| <a id="decision-bae73616ca6d"></a><code>cutedsl-nvfp4-gemm-tutorial · 6. TMEM Layout: Accumulator + SFA + SFB Compact Packing</code> | <code>赋型/赋值 acc_tmem_ptr ← tmem.retrieve_ptr(cutlass.Float32)；赋型/赋值 tCtAcc ← cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)</code> |
| <a id="decision-553e20b761ac"></a><code>gemm-optimization-guide · 5.1 Vectorized Memory Access</code> | <code>声明值/类型 float a0 = smem&#91;idx&#93;, a1 = smem&#91;idx+1&#93;, a2 = smem&#91;idx+2&#93;, a3 = smem&#91;idx+3&#93;;</code> <br> <code>声明值/类型 float4 a = *reinterpret_cast&lt;float4*&gt;(&amp;smem&#91;idx&#93;);</code> |
| <a id="decision-0e8b8a3e10fc"></a><code>gemm-optimization-guide · 7.2 Using the WMMA API</code> | <code>调用或更新 load_matrix_sync(FragA&#91;i&#93;, smem_a + offset, leading_dim);；调用或更新 mma_sync(Accum&#91;idx&#93;, FragA&#91;i&#93;, FragB&#91;j&#93;, Accum&#91;idx&#93;);</code> |
| <a id="decision-f29b0b1904c0"></a><code>tma-tensor-memory-accelerator · Mode: Creating TMA Descriptors on the Host Side</code> | <code>调用 cute.copy(tma_a, tma_a.get_slice(coord), smem_a)</code> |
| <a id="decision-2778e6465b06"></a><code>tma-tensor-memory-accelerator · Mode: TMA Store (Epilogue Write-back)</code> | <code>调用 cute.copy(tma_store_c, smem_c, tma_store_c.get_slice(coord))</code> |
| <a id="decision-71d75ca194b5"></a><code>two-cta-cooperation · Pattern: Two CTAs Cooperating on One Tile</code> | <code>赋型/赋值 acc ← cute.gemm(mma, smem_a_remote, smem_b_local, acc)</code> |

固定源码示例。[gemm-optimization-guide.md L206-L207](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L206-L207) · [gemm-optimization-guide.md L209-L210](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L209-L210)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-481fafdbb4f0"></a><code>cutedsl-nvfp4-gemm-tutorial · 8. Mainloop (Single-Warp Producer, warp_idx == 0)</code> | <code>调用 cute.copy(tiled_copy_s2t_sfa, tCsSFA_compact_s2t&#91;None, None, None, None, ab_full.index&#93;, tCtSFA_compact_s2t)；调用 cute.copy(tiled_copy_s2t_sfb, tCsSFB_compact_s2t&#91;None, None, None, None, ab_full.index&#93;, tCtSFB_compact_s2t)</code> |
| <a id="decision-580d569bc356"></a><code>cutlass-gemm-optimization · Copy Partitioning (Data Movement)</code> | <code>调用或更新 copy(tAgA(_,_,k_tile), tAsA);</code> |

固定源码示例。[cutedsl-nvfp4-gemm-tutorial.md L174-L176](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cutedsl-nvfp4-gemm-tutorial.md?plain=1#L174-L176) · [cutlass-gemm-optimization.md L81](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-gemm-optimization.md?plain=1#L81)

<a id="decide-interfaces"></a>

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b80a2b73457c"></a><code>CUTE_STL_NAMESPACE::tuple_element</code> | <code>模板实参：I, CUTE_STL_NAMESPACE::tuple&lt;T...&gt;</code> |
| <a id="decision-d38b8def09f1"></a><code>DefaultMmaComplexTensorOp</code> | <code>模板实参：WarpShape_, GemmShape&lt;16, 8, 4&gt;, complex&lt;RealElementA&gt;, LayoutA, complex&lt;RealElementB&gt;, LayoutB, complex&lt;RealElementC&gt;, LayoutC, TransformA, TransformB, arch::〈x〉；x 取 OpMultiplyAddComplex、OpMultiplyAddGaussianComplex</code> <br> <code>模板实参：WarpShape_, InstructionShape_, complex&lt;RealElementA&gt;, LayoutA, complex&lt;RealElementB&gt;, LayoutB, complex&lt;RealElementC&gt;, LayoutC, TransformA, TransformB, arch::〈x〉；x 取 OpMultiplyAddComplex、OpMultiplyAddGaussianComplex</code> |
| <a id="decision-c1f1517082e5"></a><code>DefaultMmaComplexTensorOp</code> | <code>模板实参：WarpShape_, InstructionShape_, complex&lt;float&gt;, LayoutA, complex&lt;float&gt;, LayoutB, complex&lt;float&gt;, LayoutC, TransformA, TransformB, arch::〈x〉；x 取 OpMultiplyAddComplex、OpMultiplyAddComplexFastF32、OpMultiplyAddFastBF16、OpMultiplyAddFastF16</code> |
| <a id="decision-24101acd6344"></a><code>DefaultSparseMmaTensorOp</code> | <code>模板实参：WarpShape_, InstructionShape_, float, LayoutA, float, LayoutB, float, LayoutC, arch::OpMultiplyAdd, PartitionsK, AccumulatorsInRowMajor</code> |
| <a id="decision-ec7454e5111a"></a><code>LinearCombinationGeneric&lt;GELU, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round, true&gt;</code> | <code>模板实参：GELU, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round, true</code> |
| <a id="decision-91412c2ed093"></a><code>LinearCombinationGeneric&lt;HardSwish, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round&gt;</code> | <code>模板实参：HardSwish, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round</code> |
| <a id="decision-63d9f3ea6f5c"></a><code>LinearCombinationGeneric&lt;SiLu, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round, true&gt;</code> | <code>模板实参：SiLu, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round, true</code> |
| <a id="decision-08b44f2361b4"></a><code>LinearCombinationGeneric&lt;Sigmoid, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round, true&gt;</code> | <code>模板实参：Sigmoid, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round, true</code> |
| <a id="decision-adb0399b52b2"></a><code>OutputTileThreadMapDesc</code> | <code>ThreadMap::kThreads、ThreadMap::kElementsPerAccess、make_OutputTileShapeDesc&lt;typename ThreadMap::Shape&gt;()、make_OutputTileShapeDesc&lt;typename ThreadMap::Iterations&gt;()、make_OutputTileShapeDesc&lt;typename ThreadMap::Delta&gt;()、make_OutputTileShapeDesc&lt;typename ThreadMap::Count&gt;() → 形参 int threads_, int elements_per_access_, OutputTileShapeDesc shape_, OutputTileShapeDesc iterations_, OutputTileShapeDesc delta_, OutputTileShapeDesc count_</code> |
| <a id="decision-bfbb598b0629"></a><code>TensorAdd</code> | <code>d、d、a → 形参 TensorView&lt;ElementD, LayoutD&gt; d, TensorRef&lt;ElementA, LayoutA&gt; a, TensorRef&lt;ElementB, LayoutB&gt; b</code> |
| <a id="decision-4814cd80540d"></a><code>TensorDiv</code> | <code>d、d、a → 形参 TensorView&lt;ElementD, LayoutD&gt; d, TensorRef&lt;ElementA, LayoutA&gt; a, TensorRef&lt;ElementB, LayoutB&gt; b</code> |
| <a id="decision-7a9005f9a734"></a><code>TensorForEachHelper&lt;Func, Rank, RankRemaining-1&gt;</code> | <code>func、size、coord、remaining；显式模板 &lt;Func, Rank, RankRemaining-1&gt; → 形参 Func &amp;func, Coord&lt;Rank&gt; const &amp;size, Coord&lt;Rank&gt; &amp;coord, int64_t index</code> |
| <a id="decision-b9407f018a00"></a><code>TensorMul</code> | <code>d、d、a → 形参 TensorView&lt;ElementD, LayoutD&gt; d, TensorRef&lt;ElementA, LayoutA&gt; a, TensorRef&lt;ElementB, LayoutB&gt; b</code> |
| <a id="decision-4cc3336cdc16"></a><code>TensorReductionAffineContiguousParams</code> | <code>模板实参：Rank, ReducedRank, ElementOutput, ElementSource, ReductionOp, VectorLength, ElementCompute, Threads, BatchSize</code> |
| <a id="decision-1dcc83e0b426"></a><code>TensorReductionAffineStridedParams</code> | <code>模板实参：Rank, ReducedRank, ElementOutput, ElementSource, ReductionOp, VectorLength, ElementCompute, Threads, BatchSize</code> |
| <a id="decision-caa3a19c8870"></a><code>TensorRef</code> | <code>模板实参：ElementA, LayoutA</code> <br> <code>模板实参：ElementB, LayoutB</code> <br> <code>模板实参：ElementC, LayoutC</code> <br> <code>模板实参：ElementD, LayoutC</code> <br> <code>模板实参：ElementE, LayoutE</code> |
| <a id="decision-e6fcfac1dbc7"></a><code>TensorSub</code> | <code>d、d、a → 形参 TensorView&lt;ElementD, LayoutD&gt; d, TensorRef&lt;ElementA, LayoutA&gt; a, TensorRef&lt;ElementB, LayoutB&gt; b</code> |
| <a id="decision-458486c25312"></a><code>TensorView</code> | <code>模板实参：Element, Layout</code> <br> <code>模板实参：ElementD, LayoutD</code> |
| <a id="decision-89cd950482f1"></a><code>TensorViewPlanarComplex</code> | <code>模板实参：Element, Layout</code> |
| <a id="decision-6a051f99a292"></a><code>TensorViewPlanarComplex_WriteLeastSignificantRank</code> | <code>out、view、coord、rank + 1、width → idx &lt; view.extent(rank) / (rank + 2 == Layout::kRank)</code> <br> <code>out、view、start_coord、rank、width → (rank + 1 == Layout::kRank)</code> |
| <a id="decision-35a233e78f14"></a><code>TensorViewPlanarComplex_WriteRank</code> | <code>out、view、coord、rank + 1、width → idx &lt; view.extent(rank) / (rank + 2 == Layout::kRank)；返回 TensorViewPlanarComplex_WriteLeastSignificantRank(out, view, start_coord, rank, width) / out</code> |
| <a id="decision-2c0aeefc66b1"></a><code>TensorViewWrite</code> | <code>out、view → 返回 detail::TensorView_WriteRank(out, view, Coord&lt;Layout::kRank&gt;(), 0, out.width())；返回 detail::TensorViewPlanarComplex_WriteRank(out, view, Coord&lt;Layout::kRank&gt;(), 0, out.width())</code> |
| <a id="decision-65779f833f6a"></a><code>WmmaFragmentArray</code> | <code>模板实参：nvcuda::wmma::fragment&lt;Use, m, n, k, ElementT, Layout&gt;, kFragments</code> |
| <a id="decision-8a9ee523f8e7"></a><code>arch::Mma</code> | <code>模板实参：GemmShape&lt;16, 8, 4&gt;, 32, RealElementA, cutlass::layout::RowMajor, RealElementB, cutlass::layout::ColumnMajor, RealElementC, cutlass::layout::RowMajor, arch::OpMultiplyAdd</code> <br> <code>模板实参：InstructionShape_, 32, ElementA, cutlass::layout::RowMajor, ElementB, cutlass::layout::ColumnMajor, ElementC, cutlass::layout::RowMajor, Operator_</code> |
| <a id="decision-fcb3ee981956"></a><code>arch::Mma</code> | <code>模板实参：InstructionShape_, 32, RealElementA, cutlass::layout::RowMajor, RealElementB, cutlass::layout::ColumnMajor, RealElementC, cutlass::layout::RowMajor, arch::OpMultiplyAdd</code> <br> <code>模板实参：InstructionShape_, 32, 〈x〉, cutlass::layout::RowMajor, 〈x〉, cutlass::layout::ColumnMajor, float, cutlass::layout::RowMajor, arch::OpMultiplyAdd；x 取 bfloat16_t、half_t、tfloat32_t</code> |
| <a id="decision-e1014f7f7d92"></a><code>arch::SparseMma</code> | <code>模板实参：InstructionShape_, 32, ElementA, cutlass::layout::RowMajor, ElementB, cutlass::layout::ColumnMajor, ElementC, cutlass::layout::RowMajor, Operator_</code> <br> <code>模板实参：InstructionShape_, 32, tfloat32_t, cutlass::layout::RowMajor, tfloat32_t, cutlass::layout::ColumnMajor, float, cutlass::layout::RowMajor, arch::OpMultiplyAdd</code> |
| <a id="decision-077a81f26df9"></a><code>arch::Wmma</code> | <code>模板实参：InstructionShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, Operator_</code> |
| <a id="decision-0e1ac3801fde"></a><code>complex&lt;double&gt;</code> | <code>模板实参：double</code> |
| <a id="decision-0dbd1ed49a1b"></a><code>complex&lt;float&gt;</code> | <code>模板实参：float</code> |
| <a id="decision-5df5f23bf8df"></a><code>complex&lt;half&gt;</code> | <code>模板实参：half</code> |
| <a id="decision-4e5a23dd4654"></a><code>complex&lt;half_t&gt;</code> | <code>模板实参：half_t</code> |
| <a id="decision-3f7c816c4ea4"></a><code>copy_if</code> | <code>scale_copy_a、thr_tile_pSFA、filter_zeros(tSFAgSFA(_,_,_,*k_tile_iter))、filter_zeros(tSFAsSFA(_,_,_,mainloop_sf_pipe_producer_state.index()))</code> <br> <code>scale_copy_b、thr_tile_pSFB、filter_zeros(tSFBgSFB(_,_,_,*k_tile_iter))、filter_zeros(tSFBsSFB(_,_,_,mainloop_sf_pipe_producer_state.index()))</code> <br> <code>static_cast&lt;CopyAtom const&amp;&gt;(tiled_copy)、pred、src、dst</code> |
| <a id="decision-e1170cc43e61"></a><code>cute::fma</code> | <code>d01、a01、make_float2(b0, b0)、c01 → 形参 float2 &amp; d01, float2 const&amp; a01, float const&amp; b0, float2 const&amp; c01</code> <br> <code>d01、make_float2(a0, a0)、b01、c01 → 形参 float2 &amp; d01, float2 const&amp; a01, float const&amp; b0, float2 const&amp; c01</code> |
| <a id="decision-d2be040a121e"></a><code>cute::is_valid</code> | <code>&#91;&#93;(auto t) -&gt; decltype(pretty_print_float_exmy_base(t)) {}、t → 返回 detail::is_valid_impl&lt;F&amp;&amp;, Args&amp;&amp;...&gt;(int{})</code> |
| <a id="decision-996c6c37b381"></a><code>cutlass::PitchLinearCoord</code> | <code>stride_upcast、int(num_elems_upcast/stride_upcast) → 形参 〈x〉 contiguous_, 〈x〉 strided_；x 取 Index、LongIndex</code> |
| <a id="decision-b6cdda508bf5"></a><code>cutlass::Quaternion</code> | <code>float(r)；显式模板 &lt;float&gt; → 形参 Element w_</code> <br> <code>half_t(r)；显式模板 &lt;half_t&gt; → 形参 Element w_</code> <br> <code>r；显式模板 &lt;double&gt; → 形参 Element w_</code> <br> <code>模板实参：float</code> <br> <code>模板实参：half_t</code> |
| <a id="decision-cc9b9cda3cf0"></a><code>cutlass::TensorRef</code> | <code>〈x〉()、layout()；显式模板 &lt;Element, Layout&gt; → 形参 NonConstTensorRef const &amp;ref, _Magic magic = (typename platform::enable_if&lt; ! platform::is_same&lt;NonConstTensorRef, TensorRef&lt;Element_, Layout_&gt; &gt;::value, _Magic&gt;::type)0；x 取 data、imaginary_data</code> |
| <a id="decision-47b7fcdd3de7"></a><code>cutlass::TensorRef</code> | <code>〈x〉()、layout_；显式模板 &lt;Element, Layout&gt; → 形参 NonConstTensorRef const &amp;ref, _Magic magic = (typename platform::enable_if&lt; ! platform::is_same&lt;NonConstTensorRef, TensorRef&lt;Element_, Layout_&gt; &gt;::value, _Magic&gt;::type)0；x 取 device_data、host_data</code> |
| <a id="decision-9760cbbd3851"></a><code>cutlass::TensorRef</code> | <code>〈x〉(imaginary_stride())、layout_；显式模板 &lt;Element, Layout&gt; → 形参 NonConstTensorRef const &amp;ref, _Magic magic = (typename platform::enable_if&lt; ! platform::is_same&lt;NonConstTensorRef, TensorRef&lt;Element_, Layout_&gt; &gt;::value, _Magic&gt;::type)0；x 取 device_data_ptr_offset、host_data_ptr_offset</code> |
| <a id="decision-1577fecb3ba0"></a><code>cutlass::TensorView</code> | <code>this-&gt;〈x〉()、this-&gt;layout()、extent_；显式模板 &lt;Element, Layout&gt; → 形参 Element *ptr, Layout const &amp;layout, TensorCoord const &amp;extent；x 取 data、imaginary_data</code> <br> <code>〈x〉()、layout_、extent_；显式模板 &lt;Element, Layout&gt; → 形参 Element *ptr, Layout const &amp;layout, TensorCoord const &amp;extent；x 取 device_data、host_data</code> <br> <code>〈x〉(imaginary_stride())、layout_、extent_；显式模板 &lt;Element, Layout&gt; → 形参 Element *ptr, Layout const &amp;layout, TensorCoord const &amp;extent；x 取 device_data_ptr_offset、host_data_ptr_offset</code> |
| <a id="decision-a0ac3625d5e4"></a><code>cutlass::TensorView</code> | <code>模板实参：Element, Layout</code> <br> <code>模板实参：ElementA, LayoutA</code> <br> <code>模板实参：ElementB, LayoutB</code> <br> <code>模板实参：ElementC, LayoutC</code> <br> <code>模板实参：ElementD, LayoutC</code> |
| <a id="decision-bbebe5220c99"></a><code>cutlass::bfloat16_t</code> | <code>无显式实参 → (type) / (x-&gt;imag() != cutlass::bfloat16_t())</code> |
| <a id="decision-1711cbf9c3b5"></a><code>cutlass::complex</code> | <code>0；显式模板 &lt;Element&gt; → 形参 T r</code> <br> <code>0；显式模板 &lt;Element&gt; → 形参 complex&lt;A&gt; const &amp;z</code> <br> <code>模板实参：ElementCompute → (arguments-&gt;pointer_mode == ScalarPointerMode::kHost) / (arguments-&gt;pointer_mode == ScalarPointerMode::kDevice)</code> <br> <code>模板实参：T</code> <br> <code>模板实参：bfloat16_t → (type)</code> <br> <code>模板实参：cutlass::bfloat16_t → (type)</code> <br> <code>模板实参：cutlass::half_t</code> |
| <a id="decision-66808398b8d5"></a><code>cutlass::complex</code> | <code>模板实参：cutlass::half_t → (type)</code> <br> <code>模板实参：cutlass::tfloat32_t → (type)</code> <br> <code>模板实参：double</code> <br> <code>模板实参：double → (type)</code> <br> <code>模板实参：float</code> <br> <code>模板实参：float → (type)</code> <br> <code>模板实参：half_t</code> |
| <a id="decision-b2efef2b49b5"></a><code>cutlass::complex</code> | <code>模板实参：half_t → (type)</code> <br> <code>模板实参：tfloat32_t → (type)</code> |
| <a id="decision-5d30c5ef0a44"></a><code>cutlass::complex&lt;double&gt;</code> | <code>double(src)、double(0)；显式模板 &lt;double&gt; → (type)；形参 T r, T i</code> <br> <code>r；显式模板 &lt;double&gt; → 形参 T r</code> <br> <code>r；显式模板 &lt;double&gt; → 形参 complex&lt;A&gt; const &amp;z</code> <br> <code>r；显式模板 &lt;double&gt; → 形参 cuDoubleComplex const &amp;z</code> <br> <code>src、double()；显式模板 &lt;double&gt; → (type)；形参 T r, T i</code> |
| <a id="decision-f451832cbd2d"></a><code>cutlass::complex&lt;float&gt;</code> | <code>float(r)；显式模板 &lt;float&gt; → 形参 T r</code> <br> <code>float(r)；显式模板 &lt;float&gt; → 形参 complex&lt;A&gt; const &amp;z</code> <br> <code>float(r)；显式模板 &lt;float&gt; → 形参 cuDoubleComplex const &amp;z</code> <br> <code>float(src)、float()；显式模板 &lt;float&gt; → (type)；形参 T r, T i</code> <br> <code>float(src)、float(0)；显式模板 &lt;float&gt; → (type)；形参 T r, T i</code> |
| <a id="decision-843492a85dd6"></a><code>cutlass::complex&lt;half_t&gt;</code> | <code>half_t(r)；显式模板 &lt;half_t&gt; → 形参 T r</code> <br> <code>half_t(r)；显式模板 &lt;half_t&gt; → 形参 complex&lt;A&gt; const &amp;z</code> <br> <code>half_t(r)；显式模板 &lt;half_t&gt; → 形参 cuDoubleComplex const &amp;z</code> |
| <a id="decision-096f346a752f"></a><code>cutlass::complex&lt;tfloat32_t&gt;</code> | <code>tfloat32_t(src)、tfloat32_t()；显式模板 &lt;tfloat32_t&gt; → (type)；形参 T r, T i</code> |
| <a id="decision-2263f6294cb3"></a><code>cutlass::constants::half</code> | <code>无显式实参</code> |
| <a id="decision-95e07ab45d3a"></a><code>cutlass::constants::half_root_two</code> | <code>无显式实参</code> |
| <a id="decision-c320ea3ce924"></a><code>cutlass::detail::fp_encoding_selector&lt;cutlass::detail::FpEncoding::E8M23&gt;</code> | <code>无显式实参 → 返回 cutlass::detail::FpBitRepresentation&lt;uint64_t, 64, 11, 52, cutlass::detail::NanInfEncoding::IEEE_754&gt;{} / cutlass::detail::FpBitRepresentation&lt;uint32_t, 32, 8, 23, cutlass::detail::NanInfEncoding::IEEE_754&gt;{} / cutlass::detail::FpBitRepresentation&lt;uint8_t, 8, 5, 2, cutlass::detail::NanInfEncoding::IEEE_754&gt;{}</code> |
| <a id="decision-94872fb45aa8"></a><code>cutlass::divides</code> | <code>模板实参：ElementD</code> |
| <a id="decision-842f81d5e674"></a><code>cutlass::fast_exp</code> | <code>convert_norm(fetch_n) - max_val → 返回 ::exp(x) / std::exp(x)；返回 (half_t)(::hexp(x.to_half())) / (half_t)(fast_exp(float(x)))；返回 ::expf(x) / std::exp(x)</code> |
| <a id="decision-515e82e21973"></a><code>cutlass::float_e2m1_t</code> | <code>float(x) → 形参 Base x</code> <br> <code>float(x) → 形参 double x</code> <br> <code>float(x) → 形参 float x</code> <br> <code>int(x) → 形参 Base x</code> <br> <code>int(x) → 形参 double x</code> <br> <code>int(x) → 形参 float x</code> <br> <code>无显式实参</code> |
| <a id="decision-8aded79c0e52"></a><code>cutlass::float_e2m3_t</code> | <code>float(x) → 形参 float_e3m2_t x</code> <br> <code>int(x) → 形参 float_e3m2_t x</code> <br> <code>无显式实参</code> |
| <a id="decision-08856264d309"></a><code>cutlass::float_e3m2_t</code> | <code>float(x) → 形参 float_e2m3_t x</code> <br> <code>int(x) → 形参 float_e2m3_t x</code> <br> <code>无显式实参</code> |
| <a id="decision-4b9651e73736"></a><code>cutlass::float_exmy_base</code> | <code>模板实参：Encoding, Derived</code> <br> <code>模板实参：T, Derived</code> |
| <a id="decision-682ab57715f6"></a><code>cutlass::float_exmy_base&lt;T, Derived&gt;</code> | <code>h.raw()；显式模板 &lt;T, Derived&gt; → 形参 float x</code> <br> <code>h.raw()；显式模板 &lt;T, Derived&gt; → 形参 unsigned x</code> |
| <a id="decision-1dbd1531b843"></a><code>cutlass::half_t</code> | <code>无显式实参 → (type) / (x-&gt;imag() != cutlass::half_t())</code> |
| <a id="decision-0ab81dee38b3"></a><code>cutlass::int4b_t</code> | <code>using int4_t = cutlass::int4b_t</code> |
| <a id="decision-b0a39d6c1129"></a><code>cutlass::make_Coord</code> | <code>k、r、s、c → k &lt; problem_size.K / r &lt; problem_size.R / s &lt; problem_size.S / c &lt; problem_size.C / (beta != ElementCompute())</code> <br> <code>k、t、r、s、c → k &lt; problem_size.K / t &lt; problem_size.T / r &lt; problem_size.R / s &lt; problem_size.S / c &lt; problem_size.C / (beta != ElementCompute())</code> <br> <code>n、d、h、w、c → n &lt; problem_size.N / d &lt; problem_size.D / h &lt; problem_size.H / w &lt; problem_size.W / c &lt; problem_size.C / (beta != ElementCompute())</code> |
| <a id="decision-ff7f5af90eef"></a><code>cutlass::make_Coord</code> | <code>n、h、w、c → n &lt; problem_size.N / h &lt; problem_size.H / w &lt; problem_size.W / c &lt; problem_size.C / (beta != ElementCompute())</code> <br> <code>n、p、q、k → n &lt; problem_size.N / p &lt; problem_size.P / q &lt; problem_size.Q / k &lt; problem_size.K / (beta != ElementCompute())</code> <br> <code>n、z、p、q、k → n &lt; problem_size.N / z &lt; problem_size.Z / p &lt; problem_size.P / q &lt; problem_size.Q / k &lt; problem_size.K / (beta != ElementCompute())</code> |
| <a id="decision-3a47d2ceaede"></a><code>cutlass::make_Quaternion</code> | <code>x、y、z、w → 返回 Quaternion&lt;Element&gt;(x, y, z, w)</code> |
| <a id="decision-cc5394a94735"></a><code>cutlass::minus</code> | <code>模板实参：ElementD</code> |
| <a id="decision-1af720a33c04"></a><code>cutlass::multiplies</code> | <code>模板实参：ElementD</code> |
| <a id="decision-8d3eb18225d3"></a><code>cutlass::reduction::thread::detail::ApplyArrayOperator</code> | <code>reduction_op、accumulator、cvt → (not_done) / (guards&#91;b&#93;)</code> <br> <code>reduction_op、accumulator、frag → (blockDim.z &gt; 1) / (threadIdx.z == 0) / z &lt; blockDim.z</code> |
| <a id="decision-ad5147fc01a8"></a><code>cutlass::reference::host::BlockFillSequential</code> | <code>view.data()、view.capacity() → (dist_kind == cutlass::Distribution::Uniform) / (dist_kind == cutlass::Distribution::AllZeros) / (dist_kind == cutlass::Distribution::Identity) / (dist_kind == cutlass::Distribution::Gaussian) / (dist_kind == cutlass::Distribution::Sequential)；形参 Element *ptr, int64_t capacity, Element v = Element(1), Element s = Element(0)</code> |
| <a id="decision-a9a06f51c939"></a><code>cutlass::reference::host::TensorFill</code> | <code>view → (dist_kind == cutlass::Distribution::Uniform) / (dist_kind == cutlass::Distribution::AllZeros)；形参 TensorViewPlanarComplex&lt;Element, Layout&gt; dst, cutlass::complex&lt;Element&gt; val = cutlass::complex&lt;Element&gt;(0)</code> |
| <a id="decision-5022b5c1e7ca"></a><code>cutlass::reference::host::TensorFillIdentity</code> | <code>view → (dist_kind == cutlass::Distribution::Uniform) / (dist_kind == cutlass::Distribution::AllZeros) / (dist_kind == cutlass::Distribution::Identity)；形参 TensorView&lt;Element, Layout&gt; dst</code> |
| <a id="decision-c9175fc0eb06"></a><code>cutlass::reference::host::TensorFillRandomGaussian</code> | <code>view、seed、0、0.5 → (dist_kind == cutlass::Distribution::Uniform) / (dist_kind == cutlass::Distribution::AllZeros) / (dist_kind == cutlass::Distribution::Identity) / (dist_kind == cutlass::Distribution::Gaussian)；形参 Tensor dst, uint64_t seed, double mean = 0, double stddev = 1, int bits = -1</code> |
| <a id="decision-39f35a70a139"></a><code>cutlass::reference::host::TensorFillRandomUniform</code> | <code>view、seed、scope_max、scope_min、0 → (dist_kind == cutlass::Distribution::Uniform)；形参 Tensor dst, uint64_t seed, double max = 1, double min = 0, int bits = -1</code> <br> <code>view、seed、scope_max、scope_min、0 → (dist_kind == cutlass::Distribution::Uniform)；形参 TensorView&lt;Quaternion&lt;Element&gt;, Layout&gt; dst, uint64_t seed, double max = 1, double min = 0, int bits = -1</code> |
| <a id="decision-7ab18240d0d1"></a><code>cutlass::round_up</code> | <code>CLCQueryResponseStorage、16</code> <br> <code>EpilogueThrottleStorage、8</code> |
| <a id="decision-d869727b7f81"></a><code>cutlass::tfloat32_t</code> | <code>0.5f → 形参 double x</code> <br> <code>0.5f → 形参 int x</code> <br> <code>float(x) → 形参 double x</code> <br> <code>float(x) → 形参 int x</code> <br> <code>int(x) → 形参 double x</code> <br> <code>int(x) → 形参 int x</code> <br> <code>sqrtf(float(h)) → 形参 double x</code> |
| <a id="decision-8c1aac3c4c25"></a><code>cutlass::tfloat32_t</code> | <code>sqrtf(float(h)) → 形参 int x</code> <br> <code>std::sqrt(float(h)) → 形参 double x</code> <br> <code>std::sqrt(float(h)) → 形参 int x</code> |
| <a id="decision-0daba87af066"></a><code>cutlass::uint4b_t</code> | <code>using uint4_t = cutlass::uint4b_t</code> |
| <a id="decision-e21a0c7323de"></a><code>detail::TensorContainsFunc</code> | <code>模板实参：Element, Layout</code> |
| <a id="decision-1efa59869a34"></a><code>detail::TensorEqualsFunc</code> | <code>模板实参：Element, Layout</code> |
| <a id="decision-ee784910fd31"></a><code>detail::TensorForEachHelper&lt;Func, Rank, Rank - 1&gt;</code> | <code>func、size、coord、index；显式模板 &lt;Func, Rank, Rank - 1&gt; → 形参 Func &amp;func, Coord&lt;Rank&gt; const &amp;size, Coord&lt;Rank&gt; &amp;coord, int64_t index</code> |
| <a id="decision-b3b88b00884f"></a><code>detail::TensorFuncBinaryOp</code> | <code>模板实参：ElementD, LayoutD, ElementA, LayoutA, ElementB, LayoutB, cutlass::〈x〉&lt;ElementD&gt;；x 取 divides、minus、multiplies、plus</code> |
| <a id="decision-f9c107c5295e"></a><code>detail::TensorGreatestErrorFunc</code> | <code>模板实参：Element, Layout</code> |
| <a id="decision-b4f7b26e51ee"></a><code>detail::TensorMREFunc</code> | <code>模板实参：Element, Layout</code> |
| <a id="decision-fe1aeb58e4a7"></a><code>detail::TensorMSEFunc</code> | <code>模板实参：Element, Layout</code> |
| <a id="decision-a5ba607af38e"></a><code>detail::TensorRelativelyEqualsFunc</code> | <code>模板实参：Element, Layout</code> |
| <a id="decision-47d592de83a9"></a><code>detail::TensorViewPlanarComplex_WriteRank</code> | <code>out、view、Coord&lt;Layout::kRank&gt;()、0、out.width() → 返回 TensorViewPlanarComplex_WriteLeastSignificantRank(out, view, start_coord, rank, width) / out</code> |
| <a id="decision-9ce963ac0f4f"></a><code>exponent_bias_cxx11&lt;NumExpBits, NumMantissaBits&gt;</code> | <code>无显式实参 → 返回 exponent_bias_cxx17&lt;NumExpBits, NumMantissaBits&gt;() / (NumExpBits == 0) ? -1 * static_cast&lt;int&gt;(NumMantissaBits) : impl::inner_shift_expression_cxx11&lt;NumExpBits - 1u&gt;()</code> |
| <a id="decision-9618f270d2c6"></a><code>exponent_bias_cxx17&lt;NumExpBits, NumMantissaBits&gt;</code> | <code>无显式实参 → 返回 -1 * static_cast&lt;int&gt;(NumMantissaBits) / static_cast&lt;int&gt;((1 &lt;&lt; (NumExpBits - 1))) - 1</code> |
| <a id="decision-e3b9033f02ba"></a><code>flat_divide</code> | <code>accumulators(make_coord(_,_),_0{},_0{}, _)、EpilogueTile{}</code> <br> <code>accumulators(make_coord(_,_),_0{},_0{},_)、EpilogueTile{}</code> |
| <a id="decision-00fbce2035c3"></a><code>float</code> | <code>typedef float device_type</code> <br> <code>typedef float host_type</code> |
| <a id="decision-3f73b44b20a7"></a><code>half_t</code> | <code>typedef half_t device_type</code> <br> <code>typedef half_t host_type</code> |
| <a id="decision-f18d99d99d81"></a><code>initialize_block_scaled_gemm_reference_operations_fp4a_vs16</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-703e0de5ab82"></a><code>initialize_block_scaled_gemm_reference_operations_fp4a_vs32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-1a5e7d7184e1"></a><code>initialize_block_scaled_gemm_reference_operations_mixed8bitsa</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-b36563cea47f"></a><code>initialize_blockwise_gemm_reference_operations_given_C_and_D&lt;bfloat16_t, bfloat16_t&gt;</code> | <code>manifest；显式模板 &lt;bfloat16_t, bfloat16_t&gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-12a10cea9b88"></a><code>initialize_blockwise_gemm_reference_operations_given_C_and_D&lt;float, float&gt;</code> | <code>manifest；显式模板 &lt;float, float&gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-1c0384dd442c"></a><code>initialize_blockwise_gemm_reference_operations_given_C_and_D&lt;half_t, half_t&gt;</code> | <code>manifest；显式模板 &lt;half_t, half_t&gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-64ef553be50b"></a><code>initialize_blockwise_gemm_reference_operations_given_C_and_D&lt;void, bfloat16_t&gt;</code> | <code>manifest；显式模板 &lt;void, bfloat16_t&gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-023086bdf3cb"></a><code>initialize_blockwise_gemm_reference_operations_given_C_and_D&lt;void, float&gt;</code> | <code>manifest；显式模板 &lt;void, float&gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-e33d57ed0777"></a><code>initialize_blockwise_gemm_reference_operations_given_C_and_D&lt;void, half_t&gt;</code> | <code>manifest；显式模板 &lt;void, half_t&gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-959d9a84a1f8"></a><code>initialize_gemm_reference_operations_int4</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-bd2a45a01fcc"></a><code>initialize_gemm_reference_operations_int8_interleaved_32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-067275c67862"></a><code>initialize_gemm_reference_operations_int8_interleaved_64</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-4da86d537b67"></a><code>int16_t</code> | <code>template &lt;&gt; struct int_bit&lt; 16&gt; { using type = int16_t; }</code> <br> <code>typedef int16_t integer_type</code> |
| <a id="decision-deae9040c871"></a><code>int32_t</code> | <code>template &lt;&gt; struct int_bit&lt; 32&gt; { using type = int32_t; }</code> <br> <code>typedef int32_t integer_type</code> |
| <a id="decision-59d633ced978"></a><code>int64_t</code> | <code>template &lt;&gt; struct int_bit&lt; 64&gt; { using type = int64_t; }</code> <br> <code>typedef int64_t device_type</code> <br> <code>typedef int64_t host_type</code> <br> <code>typedef int64_t integer_type</code> |
| <a id="decision-4a773ecc7492"></a><code>int8_t</code> | <code>template &lt;&gt; struct int_bit&lt; 8&gt; { using type = int8_t; }</code> <br> <code>typedef int8_t device_type</code> <br> <code>typedef int8_t host_type</code> <br> <code>typedef int8_t integer_type</code> |
| <a id="decision-62af52a07223"></a><code>make_OutputTileThreadMapDesc&lt;ThreadMap&gt;</code> | <code>无显式实参 → 返回 OutputTileThreadMapDesc( ThreadMap::kThreads, ThreadMap::kElementsPerAccess, make_OutputTileShapeDesc&lt;typename ThreadMap::Shape&gt;(), make_OutputTileShapeDesc&lt;typename ThreadMap::Iterations&gt;(), make_OutputTileShapeDesc&lt;typename ThreadMap::Delta&gt;(), make_OutputTileShapeDesc&lt;typename ThreadMap::Count&gt;() )</code> |
| <a id="decision-82d14e60db97"></a><code>make_gemm_complex_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; complex&lt;〈x〉&gt;, complex&lt;〈x〉&gt;, complex&lt;〈x〉&gt;, complex&lt;〈x〉&gt;, complex&lt;〈x〉&gt; &gt; → 形参 Manifest &amp;manifest；x 取 double、float</code> <br> <code>manifest；显式模板 &lt; complex&lt;〈x〉&gt;, complex&lt;〈x〉&gt;, void, complex&lt;〈x〉&gt;, complex&lt;〈x〉&gt;, complex&lt;〈x〉&gt; &gt; → 形参 Manifest &amp;manifest；x 取 double、float</code> |
| <a id="decision-559d227e3816"></a><code>make_gemm_interleaved_layouts&lt;</code> | <code>manifest；显式模板 &lt; 32, uint8_t, uint8_t, int8_t, float, int32_t, int8_t, NumericConverterClamp&lt;int8_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; 32, uint8_t, uint8_t, void, float, int32_t, int8_t, NumericConverterClamp&lt;int8_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; 32, 〈x〉, 〈x〉, int32_t, float, int32_t, int32_t, NumericConverterClamp&lt;int32_t, float&gt; &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> |
| <a id="decision-d7d6e8411996"></a><code>make_gemm_interleaved_layouts&lt;</code> | <code>manifest；显式模板 &lt; 32, 〈x〉, 〈x〉, int32_t, int32_t, int32_t &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 32, 〈x〉, 〈x〉, void, float, int32_t, int32_t, NumericConverterClamp&lt;int32_t, float&gt; &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 32, 〈x〉, 〈x〉, void, float, int32_t, 〈x〉, NumericConverterClamp&lt;〈x〉, float&gt; &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> |
| <a id="decision-2d6659cb0623"></a><code>make_gemm_interleaved_layouts&lt;</code> | <code>manifest；显式模板 &lt; 32, 〈x〉, 〈x〉, void, int32_t, int32_t, int32_t &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 32, 〈x〉, 〈x〉, 〈x〉, float, int32_t, 〈x〉, NumericConverterClamp&lt;〈x〉, float&gt; &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 64, uint4b_t, uint4b_t, int4b_t, float, int32_t, int4b_t, NumericConverterClamp&lt;int4b_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-5ea9b97ec812"></a><code>make_gemm_interleaved_layouts&lt;</code> | <code>manifest；显式模板 &lt; 64, uint4b_t, uint4b_t, void, float, int32_t, int4b_t, NumericConverterClamp&lt;int4b_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; 64, 〈x〉, 〈x〉, int32_t, float, int32_t, int32_t, NumericConverterClamp&lt;int32_t, float&gt; &gt; → 形参 Manifest &amp;manifest；x 取 int4b_t、uint4b_t</code> <br> <code>manifest；显式模板 &lt; 64, 〈x〉, 〈x〉, int32_t, int32_t, int32_t &gt; → 形参 Manifest &amp;manifest；x 取 int4b_t、uint4b_t</code> |
| <a id="decision-6928fc762804"></a><code>make_gemm_interleaved_layouts&lt;</code> | <code>manifest；显式模板 &lt; 64, 〈x〉, 〈x〉, void, float, int32_t, int32_t, NumericConverterClamp&lt;int32_t, float&gt; &gt; → 形参 Manifest &amp;manifest；x 取 int4b_t、uint4b_t</code> <br> <code>manifest；显式模板 &lt; 64, 〈x〉, 〈x〉, void, float, int32_t, 〈x〉, NumericConverterClamp&lt;〈x〉, float&gt; &gt; → 形参 Manifest &amp;manifest；x 取 int4b_t、uint4b_t</code> <br> <code>manifest；显式模板 &lt; 64, 〈x〉, 〈x〉, void, int32_t, int32_t, int32_t &gt; → 形参 Manifest &amp;manifest；x 取 int4b_t、uint4b_t</code> |
| <a id="decision-0f65f75165b9"></a><code>make_gemm_interleaved_layouts&lt;</code> | <code>manifest；显式模板 &lt; 64, 〈x〉, 〈x〉, 〈x〉, float, int32_t, 〈x〉, NumericConverterClamp&lt;〈x〉, float&gt; &gt; → 形参 Manifest &amp;manifest；x 取 int4b_t、uint4b_t</code> |
| <a id="decision-dd71a2718048"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; bfloat16_t, 〈x〉, bfloat16_t, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; bfloat16_t, 〈x〉, float, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; bfloat16_t, 〈x〉, void, float, float, bfloat16_t &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; bfloat16_t, 〈x〉, void, float, float, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> |
| <a id="decision-8583efd8a0c5"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; half_t, half_t, float, half_t, half_t &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; half_t, half_t, half_t, half_t, half_t &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; half_t, half_t, void, half_t, half_t, half_t &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; half_t, 〈x〉, float, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; half_t, 〈x〉, half_t, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> |
| <a id="decision-a4a414ae1f3d"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; half_t, 〈x〉, half_t, half_t &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; half_t, 〈x〉, void, float, float, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; half_t, 〈x〉, void, float, float, half_t &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; half_t, 〈x〉, void, half_t, half_t, half_t &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> |
| <a id="decision-a9b01bb2d9c5"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; int4b_t, int8_t, int32_t, float, int32_t, int32_t, NumericConverterClamp&lt;int32_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int4b_t, int8_t, int32_t, int32_t &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int4b_t, int8_t, int8_t, float, int32_t, int8_t, NumericConverterClamp&lt;int8_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int4b_t, int8_t, int8_t, int32_t, int32_t, int8_t, NumericConverterClamp&lt;int8_t, int32_t&gt; &gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-b027ffda4c61"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; int4b_t, int8_t, void, float, int32_t, int32_t, NumericConverterClamp&lt;int32_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int4b_t, int8_t, void, float, int32_t, int8_t, NumericConverterClamp&lt;int8_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int4b_t, int8_t, void, int32_t, int32_t, int32_t &gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-ea7c5c6edf72"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; int4b_t, int8_t, void, int32_t, int32_t, int8_t, NumericConverterClamp&lt;int8_t, int32_t&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int8_t, int4b_t, int32_t, float, int32_t, int32_t, NumericConverterClamp&lt;int32_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int8_t, int4b_t, int32_t, int32_t &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int8_t, int4b_t, int8_t, float, int32_t, int8_t, NumericConverterClamp&lt;int8_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-c168229acc7d"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; int8_t, int4b_t, int8_t, int32_t, int32_t, int8_t, NumericConverterClamp&lt;int8_t, int32_t&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int8_t, int4b_t, void, float, int32_t, int32_t, NumericConverterClamp&lt;int32_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int8_t, int4b_t, void, float, int32_t, int8_t, NumericConverterClamp&lt;int8_t, float&gt; &gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-7a5c8aa84897"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; int8_t, int4b_t, void, int32_t, int32_t, int32_t &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; int8_t, int4b_t, void, int32_t, int32_t, int8_t, NumericConverterClamp&lt;int8_t, int32_t&gt; &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; 〈x〉, bfloat16_t, bfloat16_t, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 〈x〉, bfloat16_t, float, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> |
| <a id="decision-c8cd2bafadc3"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; 〈x〉, bfloat16_t, void, float, float, bfloat16_t &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 〈x〉, bfloat16_t, void, float, float, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 〈x〉, half_t, float, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 〈x〉, half_t, half_t, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> |
| <a id="decision-3af667b1c6f1"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; 〈x〉, half_t, half_t, half_t &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 〈x〉, half_t, void, float, float, float &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 〈x〉, half_t, void, float, float, half_t &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> <br> <code>manifest；显式模板 &lt; 〈x〉, half_t, void, half_t, half_t, half_t &gt; → 形参 Manifest &amp;manifest；x 取 int8_t、uint8_t</code> |
| <a id="decision-0179813918d8"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; 〈x〉, 〈x〉, float, float, float &gt; → 形参 Manifest &amp;manifest；x 取 bfloat16_t、half_t、tfloat32_t</code> <br> <code>manifest；显式模板 &lt; 〈x〉, 〈x〉, float, float, float, 〈x〉 &gt; → 形参 Manifest &amp;manifest；x 取 bfloat16_t、half_t</code> <br> <code>manifest；显式模板 &lt; 〈x〉, 〈x〉, void, float, float, float &gt; → 形参 Manifest &amp;manifest；x 取 bfloat16_t、half_t、tfloat32_t</code> <br> <code>manifest；显式模板 &lt; 〈x〉, 〈x〉, void, float, float, 〈x〉 &gt; → 形参 Manifest &amp;manifest；x 取 bfloat16_t、half_t、tfloat32_t</code> |
| <a id="decision-677f3a3d4567"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; 〈x〉, 〈x〉, 〈x〉, float, float &gt; → 形参 Manifest &amp;manifest；x 取 bfloat16_t、half_t、tfloat32_t</code> |
| <a id="decision-0ed57691741f"></a><code>make_identity_tensor</code> | <code>mScaleA_mkl.shape()</code> <br> <code>mScaleB_nkl.shape()</code> |
| <a id="decision-d631af4694e7"></a><code>make_layout</code> | <code>〈x〉(shape, Int&lt;N&gt;{})、〈x〉(stride, Int&lt;N&gt;{}) → (is_tuple&lt;Shape&gt;::value) / (is_scaled_basis&lt;Stride&gt;::value) / (Stride::mode() == I)；x 取 ceil_div、shape_div</code> |
| <a id="decision-1e724e7ea445"></a><code>max_pos_normal_value_cxx11&lt;Storage, NumExpBits, NumMantissaBits, NaNEncoding&gt;</code> | <code>无显式实参 → 返回 ((NumExpBits == 0) ? Storage(0) : ((NumMantissaBits == 0) ? 0 : (((NaNEncoding == NanInfEncoding::IEEE_754 &#124;&#124; NaNEncoding == NanInfEncoding::NONE) ? ((1ull &lt;&lt; NumMantissaBits) - 1) : ((1ull &lt;&lt; NumMantissaBits) - 2))) ) &#124; (static_cast&lt;Storage&gt;( maximum_exponent_cxx11&lt;NumExpBits, NumMantissaBits, NaNEncoding&gt;() + exponent_bias_cxx11&lt;NumExpBits, NumMa</code> |
| <a id="decision-d2c5f6a74ada"></a><code>maximum_exponent_cxx11&lt;NumExpBits, NumMantissaBits, NaNEncoding&gt;</code> | <code>无显式实参 → 返回 ((NumExpBits == 0) ? (0 - exponent_bias_cxx11&lt;NumExpBits, NumMantissaBits&gt;()) : ((NaNEncoding == NanInfEncoding::IEEE_754) ? ((static_cast&lt;int&gt;((1 &lt;&lt; NumExpBits)) - 2) - exponent_bias_cxx11&lt;NumExpBits, NumMantissaBits&gt;()) : ((NaNEncoding == NanInfEncoding::CANONICAL_ONLY) ? ((NumMantissaBits &gt; 0) ? static_cast&lt;int&gt;((1 &lt;&lt; NumExpBits)) - 1 - exponent</code> |
| <a id="decision-c4cac606db05"></a><code>tensor_a.at</code> | <code>MatrixCoord(r, compressed_col + 1) → r &lt; row / c &lt; (col / DecompressedElementsPerElementE) / i &lt; DecompressedElementsPerElementE / ii &lt; step / (ii == (idx0 * ElementsPerE)) / (ElementsPerE == 2)</code> <br> <code>MatrixCoord(r, compressed_col + ElementsPerE + 1) → r &lt; row / c &lt; (col / DecompressedElementsPerElementE) / i &lt; DecompressedElementsPerElementE / ii &lt; step / (ii == (idx0 * ElementsPerE)) / ((ii == (idx1 * ElementsPerE)) &amp;&amp; (a != 1)) / (ElementsPerE == 2)</code> |
| <a id="decision-183ffbd38e63"></a><code>tensor_a.at</code> | <code>MatrixCoord(r, compressed_col + ElementsPerE) → r &lt; row / c &lt; (col / DecompressedElementsPerElementE) / i &lt; DecompressedElementsPerElementE / ii &lt; step / (ii == (idx0 * ElementsPerE)) / ((ii == (idx1 * ElementsPerE)) &amp;&amp; (a != 1))</code> <br> <code>MatrixCoord(r, compressed_col) → r &lt; row / c &lt; (col / DecompressedElementsPerElementE) / i &lt; DecompressedElementsPerElementE / ii &lt; step / (ii == (idx0 * ElementsPerE))</code> |
| <a id="decision-bf8cef41d97c"></a><code>tensor_description_satisfies</code> | <code>tensor_desc、static_cast&lt;TensorArgument::TensorValue const *&gt;(value_ptr) → (value_ptr-&gt;argument-&gt;description-&gt;type == ArgumentTypeID::kTensor)；返回 false / false / true</code> |
| <a id="decision-1319ecbda916"></a><code>tensor_e.at</code> | <code>MatrixCoord(r, c) → r &lt; row / c &lt; (col / DecompressedElementsPerElementE)；返回 host_data(offset(coord))</code> |
| <a id="decision-5278ad166c94"></a><code>thread::Gemm</code> | <code>模板实参：TensorRefA, TensorRefB, TensorRefC, ScalarType, AccumulatorType, OutputTile, InnerProductOp, ConvertOp</code> <br> <code>模板实参：typename TensorRefCollectionA::TensorRef, typename TensorRefCollectionB::TensorRef, typename TensorRefCollectionC::TensorRef, ScalarType, AccumulatorType, OutputTile, InnerProductOp, ConvertOp</code> |
| <a id="decision-c94c1f4dc05d"></a><code>thread::Identity</code> | <code>模板实参：float → (cute::is_same_v&lt;cutlass::epilogue::thread::ReLu&lt;float&gt;, ActFn&lt;float&gt;&gt;) / (cute::is_same_v&lt;cutlass::epilogue::thread::SiLu&lt;float&gt;, ActFn&lt;float&gt;&gt;)</code> |
| <a id="decision-cebf1b14dfbf"></a><code>thread::ReLu</code> | <code>模板实参：float → (cute::is_same_v&lt;cutlass::epilogue::thread::ReLu&lt;float&gt;, ActFn&lt;float&gt;&gt;)</code> |
| <a id="decision-2011ef24fdf1"></a><code>thread::SiLu</code> | <code>模板实参：float → (cute::is_same_v&lt;cutlass::epilogue::thread::ReLu&lt;float&gt;, ActFn&lt;float&gt;&gt;)</code> |
| <a id="decision-b913d637ff31"></a><code>tuple_element&lt;I, CUTE_STL_NAMESPACE::tuple&lt;T...&gt;&gt;::tuple_element</code> | <code>模板实参：I, CUTE_STL_NAMESPACE::tuple&lt;T...&gt;</code> |
| <a id="decision-3735b693a9da"></a><code>uint16_t</code> | <code>template &lt;&gt; struct uint_bit&lt; 16&gt; { using type = uint16_t; }</code> <br> <code>typedef uint16_t unsigned_type</code> |
| <a id="decision-25e4e138d20c"></a><code>uint32_t</code> | <code>template &lt;&gt; struct uint_bit&lt; 32&gt; { using type = uint32_t; }</code> <br> <code>typedef uint32_t integer_type</code> <br> <code>typedef uint32_t unsigned_type</code> |
| <a id="decision-b661f6737bc0"></a><code>uint64_t</code> | <code>template &lt;&gt; struct uint_bit&lt; 64&gt; { using type = uint64_t; }</code> <br> <code>typedef uint64_t device_type</code> <br> <code>typedef uint64_t host_type</code> <br> <code>typedef uint64_t integer_type</code> <br> <code>typedef uint64_t unsigned_type</code> |
| <a id="decision-afbf84675dac"></a><code>uint8_t</code> | <code>template &lt;&gt; struct uint_bit&lt; 8&gt; { using type = uint8_t; }</code> <br> <code>typedef uint8_t device_type</code> <br> <code>typedef uint8_t host_type</code> <br> <code>typedef uint8_t integer_type</code> <br> <code>typedef uint8_t unsigned_type</code> <br> <code>using Storage = uint8_t</code> |
| <a id="decision-ae1ce98a44da"></a><code>uncompressed_tensor_a.at</code> | <code>MatrixCoord(r, real_col + 1) → r &lt; row / c &lt; (col / DecompressedElementsPerElementE) / i &lt; DecompressedElementsPerElementE / ii &lt; step / (ii == (idx0 * ElementsPerE)) / ((ii == (idx1 * ElementsPerE)) &amp;&amp; (a != 1)) / (ElementsPerE == 2)</code> <br> <code>MatrixCoord(r, real_col + 1) → r &lt; row / c &lt; (col / DecompressedElementsPerElementE) / i &lt; DecompressedElementsPerElementE / ii &lt; step / (ii == (idx0 * ElementsPerE)) / (ElementsPerE == 2)</code> |
| <a id="decision-3e854427db95"></a><code>uncompressed_tensor_a.at</code> | <code>MatrixCoord(r, real_col) → r &lt; row / c &lt; (col / DecompressedElementsPerElementE) / i &lt; DecompressedElementsPerElementE / ii &lt; step / (ii == (idx0 * ElementsPerE))</code> <br> <code>MatrixCoord(r, real_col) → r &lt; row / c &lt; (col / DecompressedElementsPerElementE) / i &lt; DecompressedElementsPerElementE / ii &lt; step / (ii == (idx0 * ElementsPerE)) / ((ii == (idx1 * ElementsPerE)) &amp;&amp; (a != 1))</code> |
| <a id="decision-9107ef92647f"></a><code>warp::MmaComplexTensorOp</code> | <code>模板实参：WarpShape_, complex&lt;RealElementA&gt;, LayoutA, complex&lt;RealElementB&gt;, LayoutB, complex&lt;RealElementC&gt;, LayoutC, Policy, TransformA, TransformB</code> <br> <code>模板实参：WarpShape_, complex&lt;RealElementA&gt;, LayoutA, complex&lt;RealElementB&gt;, LayoutB, complex&lt;RealElementC&gt;, LayoutC, Policy, TransformA, TransformB, true</code> <br> <code>模板实参：WarpShape_, complex&lt;float&gt;, LayoutA, complex&lt;float&gt;, LayoutB, complex&lt;float&gt;, LayoutC, Policy, TransformA, TransformB</code> |
| <a id="decision-3af9f8d130c5"></a><code>warp::MmaComplexTensorOpFastF32</code> | <code>模板实参：WarpShape_, complex&lt;float&gt;, LayoutA, complex&lt;float&gt;, LayoutB, complex&lt;float&gt;, LayoutC, Policy, TransformA, TransformB</code> |
| <a id="decision-153c978db60b"></a><code>warp::MmaGaussianComplexTensorOp</code> | <code>模板实参：WarpShape_, complex&lt;RealElementA&gt;, LayoutA, complex&lt;RealElementB&gt;, LayoutB, complex&lt;RealElementC&gt;, LayoutC, Policy, TransformA, TransformB</code> <br> <code>模板实参：WarpShape_, complex&lt;RealElementA&gt;, LayoutA, complex&lt;RealElementB&gt;, LayoutB, complex&lt;RealElementC&gt;, LayoutC, Policy, TransformA, TransformB, true</code> |
| <a id="decision-331ffade48af"></a><code>warp::MmaTensorOp</code> | <code>模板实参：WarpShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, Policy, PartitionsK, AccumulatorsInRowMajor</code> |
| <a id="decision-61cb8bf7a096"></a><code>warp::MmaTensorOpPolicy</code> | <code>模板实参：cutlass::arch::Mma&lt; GemmShape&lt;16, 8, 4&gt;, 32, RealElementA, cutlass::layout::RowMajor, RealElementB, cutlass::layout::ColumnMajor, RealElementC, cutlass::layout::RowMajor, arch::OpMultiplyAdd&gt;, cutlass::MatrixShape&lt;1, 1&gt;</code> <br> <code>模板实参：cutlass::arch::Mma&lt; InstructionShape_, 32, RealElementA, cutlass::layout::RowMajor, RealElementB, cutlass::layout::ColumnMajor, RealElementC, cutlass::layout::RowMajor, arch::OpMultiplyAdd&gt;, cutlass::MatrixShape&lt;1, 1&gt;</code> |
| <a id="decision-5ed5de390fa0"></a><code>warp::MmaTensorOpPolicy</code> | <code>模板实参：cutlass::arch::Mma&lt; InstructionShape_, 32, 〈x〉, cutlass::layout::RowMajor, 〈x〉, cutlass::layout::ColumnMajor, float, cutlass::layout::RowMajor, arch::OpMultiplyAdd&gt;, cutlass::MatrixShape&lt;1, 1&gt;；x 取 bfloat16_t、half_t、tfloat32_t</code> <br> <code>模板实参：cutlass::arch::SparseMma&lt; InstructionShape_, 32, tfloat32_t, cutlass::layout::RowMajor, tfloat32_t, cutlass::layout::ColumnMajor, float, cutlass::layout::RowMajor, arch::OpMultiplyAdd &gt;, cutlass::MatrixShape&lt;1, 1&gt;</code> |
| <a id="decision-5d5330775a73"></a><code>warp::MmaTensorOpPolicy</code> | <code>模板实参：cutlass::arch::Wmma&lt; InstructionShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, Operator_&gt;, cutlass::MatrixShape&lt;1, 1&gt;</code> <br> <code>模板实参：cutlass::arch::〈x〉&lt;InstructionShape_, 32, ElementA, cutlass::layout::RowMajor, ElementB, cutlass::layout::ColumnMajor, ElementC, cutlass::layout::RowMajor, Operator_&gt;, cutlass::MatrixShape&lt;1, 1&gt;；x 取 Mma、SparseMma</code> |
| <a id="decision-b869eda371a9"></a><code>warp::MmaTensorOpWmma</code> | <code>模板实参：WarpShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, Policy, PartitionsK</code> |
| <a id="decision-527295abd034"></a><code>warp::MmaWithReductionTensorOp</code> | <code>模板实参：WarpShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, Policy, ReduceKForA_, PartitionsK, AccumulatorsInRowMajor</code> |
| <a id="decision-8fd464c47798"></a><code>warp::SparseMmaTensorOp</code> | <code>模板实参：WarpShape_, ElementA, LayoutA, ElementB, LayoutB, ElementC, LayoutC, Policy, PartitionsK, AccumulatorsInRowMajor</code> <br> <code>模板实参：WarpShape_, float, LayoutA, float, LayoutB, float, LayoutC, Policy, PartitionsK, AccumulatorsInRowMajor</code> |

固定源码示例。[gemm_reference_operation.h L466-L466](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/tools/library/src/reference/gemm_reference_operation.h#L466-L466) · [gemm_reference_operation.h L467-L467](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/src/reference/gemm_reference_operation.h#L467-L467)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b5b8b49382e0"></a><code>TensorEquals</code> | <code>lhs、rhs</code> <br> <code>lhs、rhs → 返回 false / false / true</code> |
| <a id="decision-bed248f29713"></a><code>e.cudaError</code> | <code>无显式实参 → 返回 err</code> |
| <a id="decision-4a42019b7385"></a><code>get_cutlass_status</code> | <code>cudnnCreateConvolutionDescriptor(&amp;conv_desc) → 形参 cudnnStatus_t cudnn_status</code> <br> <code>cudnnCreateFilterDescriptor(&amp;filter_desc) → 形参 cudnnStatus_t cudnn_status</code> <br> <code>cudnnCreateTensorDescriptor(&amp;〈x〉) → 形参 cudnnStatus_t cudnn_status；x 取 activation_desc、output_desc</code> <br> <code>cudnnSetConvolutionGroupCount(conv_desc, configuration.problem_size.groups) → 形参 cudnnStatus_t cudnn_status</code> <br> <code>cudnnSetConvolutionMathType(conv_desc, math_type) → 形参 cudnnStatus_t cudnn_status</code> |
| <a id="decision-3330d593cdf7"></a><code>get_cutlass_status</code> | <code>cudnn_status → 返回 Status::kSuccess / Status::kErrorInvalidProblem / Status::kErrorNotSupported</code> |
| <a id="decision-a8c196cdc704"></a><code>max_pos_denormal_value_cxx11&lt;Storage, NumExpBits, NumMantissaBits, NaNEncoding&gt;</code> | <code>无显式实参 → 返回 (!(NumMantissaBits &gt; 0) ? Storage(0) : Storage((1ull &lt;&lt; NumMantissaBits) - 1))</code> |
| <a id="decision-90f75ab74a5b"></a><code>max_pos_denormal_value_cxx17&lt;Storage, NumExpBits, NumMantissaBits, NaNEncoding&gt;</code> | <code>无显式实参 → (has_normal)；返回 Storage(0) / Storage((1ull &lt;&lt; NumMantissaBits) - 1)</code> |
| <a id="decision-e0324c9a7d44"></a><code>max_pos_normal_value_cxx17&lt;Storage, NumExpBits, NumMantissaBits, NaNEncoding&gt;</code> | <code>无显式实参 → (has_normal)；返回 Storage(0) / val / val</code> |
| <a id="decision-cec8ba634608"></a><code>max_value_cxx11&lt;Storage, NumExpBits, NumMantissaBits, NaNEncoding&gt;</code> | <code>无显式实参 → 返回 ((NumExpBits &gt; 0) ? max_pos_normal_value_cxx11&lt;Storage, NumExpBits, NumMantissaBits, NaNEncoding&gt;() : max_pos_denormal_value_cxx11&lt;Storage, NumExpBits, NumMantissaBits, NaNEncoding&gt;() )</code> |
| <a id="decision-ed632f97ca7d"></a><code>max_value_cxx17&lt;Storage, NumExpBits, NumMantissaBits, NaNEncoding&gt;</code> | <code>无显式实参 → (IsSigned)；返回 max_pos_normal_value_cxx17&lt;Storage, NumExpBits, NumMantissaBits, NaNEncoding&gt;() / max_pos_denormal_value_cxx17&lt;Storage, NumExpBits, NumMantissaBits, NaNEncoding&gt;()</code> |
| <a id="decision-1f472e884905"></a><code>maximum_exponent_cxx17&lt;NumExpBits, NumMantissaBits, NaNEncoding&gt;</code> | <code>无显式实参 → 返回 0 - exp_bias / max_exp_bits - exp_bias / max_exp_bits - exp_bias</code> |

固定源码示例。[cudnn_helpers.h L53-L53](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/profiler/include/cutlass/profiler/cudnn_helpers.h#L53-L53) · [tensor_compare.h L151-L153](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/tools/util/include/cutlass/util/reference/host/tensor_compare.h#L151-L153)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-7afe95861bce"></a><code>PersistentTileSchedulerSm90GroupParams&lt;int&gt;::PersistentTileSchedulerSm90GroupParams</code> | <code>模板实参：int</code> |
| <a id="decision-b0fb95ec79a9"></a><code>cudnnConvDispatcher</code> | <code>library::ConvDescription const &amp;op_desc、library::Conv2dConfiguration configuration、library::ConvArguments arguments_、cudnnHandle_t handle → 形参 library::ConvDescription const &amp;op_desc, library::Conv3dConfiguration configuration, library::ConvArguments arguments_, cudnnHandle_t handle</code> |
| <a id="decision-29a5596fe508"></a><code>cudnnConvDispatcher</code> | <code>library::ConvDescription const &amp;op_desc、library::Conv3dConfiguration configuration、library::ConvArguments arguments_、cudnnHandle_t handle → 形参 library::ConvDescription const &amp;op_desc, library::Conv2dConfiguration configuration, library::ConvArguments arguments_, cudnnHandle_t handle</code> |
| <a id="decision-020581381272"></a><code>cudnnConvDispatcher</code> | <code>library::ConvDescription const &amp;op_desc、library::〈x〉 configuration、library::ConvArguments arguments_、cudnnHandle_t handle → 形参 library::ConvDescription const &amp;op_desc, library::〈x〉 configuration, library::ConvArguments arguments_, cudnnHandle_t handle；x 取 Conv2dConfiguration、Conv3dConfiguration</code> |
| <a id="decision-fea38e849043"></a><code>cutlass::sm90_make_gated_shape</code> | <code>EpilogueTile_MN{}；显式模板 &lt;0&gt;</code> <br> <code>TileShape_MNK_{}；显式模板 &lt;0&gt;</code> <br> <code>TileShape_MNK{}；显式模板 &lt;0&gt;</code> |
| <a id="decision-ca0d3d0c1457"></a><code>kernel::GemmUniversal</code> | <code>模板实参：ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_</code> |
| <a id="decision-515b23279903"></a><code>sm90_get_smem_store_op_for_accumulator&lt;GmemStrideTypeC, ElementC, EpilogueTile_MN&gt;</code> | <code>无显式实参 → 返回 SM90_U16x8_STSM_T{} / SM90_U16x4_STSM_T{} / SM90_U32x4_STSM_N{}</code> |
| <a id="decision-fe850eddc634"></a><code>sm90_get_smem_store_op_for_accumulator&lt;GmemStrideTypeC, ElementC&gt;</code> | <code>无显式实参 → 返回 SM90_U16x8_STSM_T{} / SM90_U32x4_STSM_N{} / AutoVectorizingCopyWithAssumedAlignment{}</code> |

固定源码示例。[gated_stride.hpp L46-L46](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/113_hopper_gemm_activation_fusion/gated_stride.hpp#L46-L46) · [cudnn_helpers.h L168-L173](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/profiler/include/cutlass/profiler/cudnn_helpers.h#L168-L173)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-07e4ab1d9df1"></a><code>atomic_add</code> | <code>模板实参：complex&lt;T&gt;</code> |
| <a id="decision-2961ad6d7119"></a><code>composition</code> | <code>return composition(layout, make_tuple(_, _, _, make_layout(stages)))</code> |
| <a id="decision-cb10dcb355ac"></a><code>consumer_release</code> | <code>PipelineState state</code> <br> <code>PipelineState state → 形参 PipelineState state</code> <br> <code>PipelineState state → 形参 uint32_t stage</code> <br> <code>PipelineState state、uint32_t skip = false → 形参 PipelineState state, uint32_t skip = false</code> <br> <code>PipelineState state、uint32_t skip = false → 形参 uint32_t stage, uint32_t skip = false</code> <br> <code>state.index()</code> <br> <code>state.index() → 形参 PipelineState state</code> |
| <a id="decision-adf885381496"></a><code>consumer_release</code> | <code>state.index() → 形参 uint32_t stage</code> <br> <code>state.index()、false → 形参 PipelineState state, uint32_t skip = false</code> <br> <code>state.index()、false → 形参 uint32_t stage, uint32_t skip</code> <br> <code>state.index()、false → 形参 uint32_t stage, uint32_t skip = false</code> <br> <code>uint32_t stage</code> <br> <code>uint32_t stage → 形参 PipelineState state</code> <br> <code>uint32_t stage → 形参 uint32_t stage</code> |
| <a id="decision-f58faa2d8ef0"></a><code>consumer_release</code> | <code>uint32_t stage、uint32_t skip = false → 形参 PipelineState state, uint32_t skip = false</code> <br> <code>uint32_t stage、uint32_t skip = false → 形参 uint32_t stage, uint32_t skip = false</code> <br> <code>uint32_t stage、uint32_t skip → 形参 PipelineState state, uint32_t skip = false</code> <br> <code>uint32_t stage、uint32_t skip → 形参 uint32_t stage, uint32_t skip</code> <br> <code>uint32_t stage、uint32_t skip → 形参 uint32_t stage, uint32_t skip = false</code> |
| <a id="decision-adacaeb75939"></a><code>consumer_wait</code> | <code>PipelineState state → 形参 PipelineState state</code> <br> <code>PipelineState state → 形参 PipelineState state；返回 impl_.consumer_wait(state, barrier_token)</code> <br> <code>PipelineState state、ConsumerToken barrier_token</code> <br> <code>PipelineState state、ConsumerToken barrier_token = {BarrierStatus::WaitAgain}</code> <br> <code>PipelineState state、ConsumerToken barrier_token = {BarrierStatus::WaitAgain} → 形参 PipelineState state, ConsumerToken barrier_token = {BarrierStatus::WaitAgain}</code> |
| <a id="decision-bdcb788ec80e"></a><code>consumer_wait</code> | <code>PipelineState state、ConsumerToken barrier_token → 形参 PipelineState state, ConsumerToken barrier_token = {BarrierStatus::WaitAgain}</code> <br> <code>state.index()、state.phase() → 形参 PipelineState state, ConsumerToken barrier_token = {BarrierStatus::WaitAgain}</code> <br> <code>state.index()、state.phase()、barrier_token → 形参 uint32_t stage, uint32_t phase, ConsumerToken barrier_token</code> <br> <code>uint32_t stage、uint32_t phase → 形参 PipelineState state, ConsumerToken barrier_token = {BarrierStatus::WaitAgain}</code> |
| <a id="decision-0ce125ee8f19"></a><code>consumer_wait</code> | <code>uint32_t stage、uint32_t phase、ConsumerToken barrier_token → 形参 uint32_t stage, uint32_t phase, ConsumerToken barrier_token</code> |
| <a id="decision-65ab4b7a4dc5"></a><code>copy_if</code> | <code>scale_copy_a、tApA_SFA、tAgA_SFA(_,_,*k_tile_iter)、tAsA_SFA(_,_,write_stage)</code> <br> <code>scale_copy_a、tApA_ScaleA、tAgA_ScaleA(_,_,*k_tile_iter)、tAsA_ScaleA(_,_,write_stage)</code> <br> <code>scale_copy_a、tSFApSFA、filter_zeros(tSFAgSFA_k(_,_,_,*k_tile_iter))、filter_zeros(tSFAsSFA(_,_,_,write_stage))</code> <br> <code>scale_copy_a、tSFApSFA、filter_zeros(tSFAgSFA_k(_,_,_,*k_tile_iter))、filter_zeros(tSFAsSFA(_,_,_,write_stage)) → (!IsTmaLoadSFA)</code> <br> <code>scale_copy_b、tBpB_SFB、tBgB_SFB(_,_,*k_tile_iter)、tBsB_SFB(_,_,write_stage)</code> |
| <a id="decision-15b6a820fb73"></a><code>copy_if</code> | <code>scale_copy_b、tBpB_ScaleB、tBgB_ScaleB(_,_,*k_tile_iter)、tBsB_ScaleB(_,_,write_stage)</code> <br> <code>scale_copy_b、tSFBpSFB、filter_zeros(tSFBgSFB_k(_,_,_,*k_tile_iter))、filter_zeros(tSFBsSFB(_,_,_,write_stage))</code> <br> <code>scale_copy_b、tSFBpSFB、filter_zeros(tSFBgSFB_k(_,_,_,*k_tile_iter))、filter_zeros(tSFBsSFB(_,_,_,write_stage)) → (!IsTmaLoadSFB)</code> |
| <a id="decision-538006f50a5d"></a><code>cp_async_wait</code> | <code>无显式实参</code> |
| <a id="decision-d70a3d2cd717"></a><code>cute::block_id_in_cluster</code> | <code>无显式实参 → 返回 {x, y, z} / {0,0,0}</code> |
| <a id="decision-711597e4ecc5"></a><code>cute::cluster_shape</code> | <code>无显式实参 → (cute::is_static_v&lt;ClusterShape&gt;)；返回 {x, y, z} / {1,1,1}</code> |
| <a id="decision-fd9504a6db0d"></a><code>cutlass::atomic_add</code> | <code>模板实参：ElementT</code> <br> <code>模板实参：T</code> <br> <code>模板实参：half2</code> |
| <a id="decision-bad9aa333dd8"></a><code>cutlass::const_min</code> | <code>Stages、(kMaxK + int(Shape::kK) - 1) / int(Shape::kK) → 返回 (b &lt; a ? b : a)</code> |
| <a id="decision-06d473bc4d99"></a><code>cutlass::round_up</code> | <code>AccumulatorPipelineStorage、16</code> <br> <code>CLCPipelineStorage、16</code> <br> <code>CLCThrottlePipelineStorage、16</code> <br> <code>LoadOrderBarrierStorage、16</code> <br> <code>ceil_div(size&lt;0&gt;(problem_size), size&lt;0&gt;(tile_shape))、size&lt;0&gt;(cluster_shape)</code> <br> <code>ceil_div(size&lt;2&gt;(problem_size), size&lt;0&gt;(tile_shape))、size&lt;0&gt;(cluster_shape)</code> |
| <a id="decision-1b2dc142fe02"></a><code>make_OutputTileShapeDesc&lt;typename ThreadMap::Count&gt;</code> | <code>无显式实参 → 返回 OutputTileShapeDesc( Shape::kColumn, Shape::kRow, Shape::kGroup, Shape::kCluster, Shape::kTile )</code> |
| <a id="decision-7df1236b7416"></a><code>make_OutputTileShapeDesc&lt;typename ThreadMap::Delta&gt;</code> | <code>无显式实参 → 返回 OutputTileShapeDesc( Shape::kColumn, Shape::kRow, Shape::kGroup, Shape::kCluster, Shape::kTile )</code> |
| <a id="decision-e985ca2113b1"></a><code>make_OutputTileShapeDesc&lt;typename ThreadMap::Iterations&gt;</code> | <code>无显式实参 → 返回 OutputTileShapeDesc( Shape::kColumn, Shape::kRow, Shape::kGroup, Shape::kCluster, Shape::kTile )</code> |
| <a id="decision-09c5af13390a"></a><code>make_OutputTileShapeDesc&lt;typename ThreadMap::Shape&gt;</code> | <code>无显式实参 → 返回 OutputTileShapeDesc( Shape::kColumn, Shape::kRow, Shape::kGroup, Shape::kCluster, Shape::kTile )</code> |
| <a id="decision-1631e88399de"></a><code>make_tma_copy</code> | <code>CopyOp const&amp; copy_op、Tensor&lt;GEngine,GLayout&gt; const&amp; gtensor、SLayout const&amp; slayout、CTA_Tiler const&amp; cta_tiler、Cluster_Size const&amp; cluster_size</code> <br> <code>CopyOp const&amp; copy_op、Tensor&lt;GEngine,GLayout&gt; const&amp; gtensor、SLayout const&amp; slayout、Cluster_Size const&amp; cluster_size → 返回 make_tma_copy(copy_op, gtensor, slayout, product_each(shape(slayout)), cluster_size)</code> <br> <code>copy_op、gtensor、slayout、product_each(shape(slayout))、cluster_size</code> |
| <a id="decision-2e6943caf7a7"></a><code>producer_acquire</code> | <code>PipelineState state → 形参 PipelineState state</code> <br> <code>PipelineState state、ProducerToken barrier_token = {BarrierStatus::WaitAgain} → 形参 PipelineState state, ProducerToken barrier_token = {BarrierStatus::WaitAgain}</code> <br> <code>PipelineState state、ProducerToken barrier_token → 形参 PipelineState state, ProducerToken barrier_token = {BarrierStatus::WaitAgain}</code> |
| <a id="decision-0159d98e0980"></a><code>producer_acquire</code> | <code>PipelineState state、bool load_e、ProducerToken barrier_token = {BarrierStatus::WaitAgain} → 形参 PipelineState state, bool load_e, ProducerToken barrier_token = {BarrierStatus::WaitAgain}</code> <br> <code>PipelineState、ThisTemplateParameterExistsOnlyForDependentFalse* = nullptr → 形参 PipelineState state, ProducerToken barrier_token = {BarrierStatus::WaitAgain}</code> <br> <code>&#91;&#91;maybe_unused&#93;&#93; uint32_t stage、uint32_t count → 形参 PipelineState state, ProducerToken barrier_token = {BarrierStatus::WaitAgain}</code> |
| <a id="decision-d5b8eaf3e5fc"></a><code>producer_acquire</code> | <code>state → count &lt; Stages；形参 PipelineState state</code> <br> <code>state.index()、state.phase()、barrier_token → 形参 PipelineState state, bool load_e, ProducerToken barrier_token = {BarrierStatus::WaitAgain}</code> <br> <code>state.index()、state.phase()、barrier_token → 形参 uint32_t stage, uint32_t phase, ProducerToken barrier_token</code> <br> <code>state.index()、state.phase()、load_e、barrier_token → 形参 uint32_t stage, uint32_t phase, bool load_e, ProducerToken barrier_token</code> |
| <a id="decision-d808365e0873"></a><code>producer_acquire</code> | <code>state.index()、〈x〉() → 形参 PipelineState state, ProducerToken barrier_token = {BarrierStatus::WaitAgain}；x 取 state.count、state.phase</code> <br> <code>state、true、barrier_token → 形参 PipelineState state, bool load_e, ProducerToken barrier_token = {BarrierStatus::WaitAgain}</code> <br> <code>uint32_t stage、uint32_t phase → 形参 PipelineState state, ProducerToken barrier_token = {BarrierStatus::WaitAgain}</code> |
| <a id="decision-2952d92fdadc"></a><code>producer_acquire</code> | <code>uint32_t stage、uint32_t phase、ProducerToken barrier_token → 形参 PipelineState state, bool load_e, ProducerToken barrier_token = {BarrierStatus::WaitAgain}</code> <br> <code>uint32_t stage、uint32_t phase、ProducerToken barrier_token → 形参 uint32_t stage, uint32_t phase, ProducerToken barrier_token</code> <br> <code>uint32_t stage、uint32_t phase、bool load_e、ProducerToken barrier_token → 形参 uint32_t stage, uint32_t phase, bool load_e, ProducerToken barrier_token</code> |
| <a id="decision-d9fd2f11ecea"></a><code>producer_commit</code> | <code>PipelineState state → 形参 PipelineState state</code> <br> <code>PipelineState state、UserDefinedArriveOp&amp;&amp; user_defined_arrive_op</code> <br> <code>PipelineState state、UserDefinedArriveOp&amp;&amp; user_defined_arrive_op → 形参 PipelineState state, UserDefinedArriveOp&amp;&amp; user_defined_arrive_op</code> <br> <code>PipelineState state、UserDefinedArriveOp&amp;&amp; user_defined_arrive_op → 形参 PipelineState state, uint32_t bytes</code> <br> <code>PipelineState state、uint32_t bytes</code> |
| <a id="decision-b277c7d27cb5"></a><code>producer_commit</code> | <code>PipelineState state、uint32_t bytes → 形参 PipelineState state, UserDefinedArriveOp&amp;&amp; user_defined_arrive_op</code> <br> <code>PipelineState state、uint32_t bytes → 形参 PipelineState state, uint32_t bytes</code> <br> <code>&#91;&#91;maybe_unused&#93;&#93; uint32_t stage、&#91;&#91;maybe_unused&#93;&#93; uint32_t count → 形参 PipelineState state, UserDefinedArriveOp&amp;&amp; user_defined_arrive_op</code> <br> <code>&#91;&#91;maybe_unused&#93;&#93; uint32_t stage、&#91;&#91;maybe_unused&#93;&#93; uint32_t count → 形参 PipelineState state, uint32_t bytes</code> <br> <code>state → 形参 PipelineState state</code> |
| <a id="decision-e431b495d26f"></a><code>producer_commit</code> | <code>state.index() → 形参 PipelineState state</code> <br> <code>state.index()、bytes → 形参 PipelineState state, UserDefinedArriveOp&amp;&amp; user_defined_arrive_op</code> <br> <code>state.index()、bytes → 形参 PipelineState state, uint32_t bytes</code> <br> <code>state.index()、state.count() → 形参 PipelineState state, UserDefinedArriveOp&amp;&amp; user_defined_arrive_op</code> <br> <code>state.index()、state.count() → 形参 PipelineState state, uint32_t bytes</code> <br> <code>state.index()、state.phase()</code> <br> <code>uint32_t stage → 形参 PipelineState state</code> |
| <a id="decision-5fccfb0bf4d3"></a><code>producer_commit</code> | <code>uint32_t stage、uint32_t bytes → 形参 PipelineState state, UserDefinedArriveOp&amp;&amp; user_defined_arrive_op</code> <br> <code>uint32_t stage、uint32_t bytes → 形参 PipelineState state, uint32_t bytes</code> <br> <code>uint32_t stage、uint32_t phase</code> |
| <a id="decision-dab926e9d46c"></a><code>producer_tail</code> | <code>PipelineState state → 形参 PipelineState state</code> <br> <code>PipelineState state → 形参 PipelineState state；返回 impl_.producer_tail(state)</code> <br> <code>PipelineState state → 形参 &#91;&#91;maybe_unused&#93;&#93; PipelineState state</code> <br> <code>&#91;&#91;maybe_unused&#93;&#93; PipelineState state → 形参 PipelineState state</code> <br> <code>&#91;&#91;maybe_unused&#93;&#93; PipelineState state → 形参 &#91;&#91;maybe_unused&#93;&#93; PipelineState state</code> |

固定源码示例。[sm90_pipeline.hpp L1110-L1110](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/pipeline/sm90_pipeline.hpp#L1110-L1110) · [sm90_pipeline.hpp L435-L435](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/pipeline/sm90_pipeline.hpp#L435-L435)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-9b723748e02f"></a><code>Array&lt;T, N&gt;</code> | <code>模板实参：T, N</code> |
| <a id="decision-990d6747f59e"></a><code>Base{}.before_softmax</code> | <code>acc_qk、index_qk_bwd、problem_size</code> |
| <a id="decision-fcb7fdad8cb5"></a><code>CUTE_FOLD_OP</code> | <code>#undef CUTE_FOLD_OP template &lt;class Fn, class Arg&gt;</code> |
| <a id="decision-f93d42546966"></a><code>Coord&lt;2, Index&gt;</code> | <code>模板实参：2, Index</code> |
| <a id="decision-43e453965362"></a><code>Tensor4DCoord</code> | <code>Base::operator*(b) → 形参 Coord&lt;4&gt; const &amp;coord</code> <br> <code>Base::operator+(b) → 形参 Coord&lt;4&gt; const &amp;coord</code> <br> <code>Base::operator-(b) → 形参 Coord&lt;4&gt; const &amp;coord</code> <br> <code>Base::operator/(b) → 形参 Coord&lt;4&gt; const &amp;coord</code> |
| <a id="decision-980ef93539c0"></a><code>Tensor4DPermute0213ColumnMajor</code> | <code>模板实参：D1, D2</code> <br> <code>模板实参：D2, D1</code> |
| <a id="decision-a0104a6eb062"></a><code>Tensor4DPermute0213ColumnMajorInverse</code> | <code>模板实参：D1, D2</code> |
| <a id="decision-b0658bfb3e6c"></a><code>Tensor4DPermute0213RowMajor</code> | <code>模板实参：D1, D2</code> <br> <code>模板实参：D2, D1</code> |
| <a id="decision-4bc94069783b"></a><code>Tensor4DPermute0213RowMajorInverse</code> | <code>模板实参：D1, D2</code> |
| <a id="decision-9497b7ea14f5"></a><code>Tensor4DPermuteBMM0213RowMajor</code> | <code>模板实参：D1</code> |
| <a id="decision-2df389cd012d"></a><code>Tensor4DPermuteBMM0213RowMajorInverse</code> | <code>模板实参：D1</code> |
| <a id="decision-f0dbeff386fa"></a><code>Tensor4DPermuteBMM0321ColumnMajor</code> | <code>模板实参：D1</code> |
| <a id="decision-ba7cf8313984"></a><code>Tensor4DPermuteBMM0321ColumnMajorInverse</code> | <code>模板实参：D1</code> |
| <a id="decision-589f541b02e1"></a><code>Tensor5DCoord</code> | <code>Base::operator*(b) → 形参 Coord&lt;5&gt; const &amp;coord</code> <br> <code>Base::operator+(b) → 形参 Coord&lt;5&gt; const &amp;coord</code> <br> <code>Base::operator-(b) → 形参 Coord&lt;5&gt; const &amp;coord</code> <br> <code>Base::operator/(b) → 形参 Coord&lt;5&gt; const &amp;coord</code> |
| <a id="decision-a9b090bef3a8"></a><code>Tensor5DPermute02413ColumnMajor</code> | <code>模板实参：T1, T2, T3</code> |
| <a id="decision-b78f7a2cdb98"></a><code>Tensor5DPermute02413ColumnMajorInverse</code> | <code>模板实参：T1, T2, T3</code> |
| <a id="decision-82599d123702"></a><code>Tensor5DPermute20314RowMajor</code> | <code>模板实参：T1, T2, T3</code> |
| <a id="decision-b350b2943521"></a><code>Tensor5DPermute20314RowMajorInverse</code> | <code>模板实参：T1, T2, T3</code> |
| <a id="decision-b4ffdcbe64b2"></a><code>TensorDescription</code> | <code>无显式实参 → (this-&gt;null_argument)</code> |
| <a id="decision-6b13979e8557"></a><code>TensorSumSq</code> | <code>view、identity → 返回 TensorTransformReduce( view, identity, reduce, transform)</code> |
| <a id="decision-07fc6e2fc1f9"></a><code>TensorSumSqDiff</code> | <code>view_A、view_B、identity → 返回 TensorTransformReduce( view_A, view_B, identity, reduce, transform)</code> |
| <a id="decision-8b9cef0aab31"></a><code>TensorTransformReduce</code> | <code>view_A、view_B、identity、reduce、transform → 返回 identity</code> <br> <code>view、identity、reduce、transform → 返回 identity</code> |
| <a id="decision-3384fc37c836"></a><code>__CUTLASS_UNUSED</code> | <code>T const &amp; → 形参 T const &amp;</code> <br> <code>expr → 形参 T const &amp;</code> |
| <a id="decision-036d292886fc"></a><code>copy_if</code> | <code>TrivialPredTensor{}、src_v、dst_v → (common_elem &gt; 1 &amp;&amp; ((vec_bits % 8) == 0))</code> <br> <code>TrivialPredTensor{}、src、dst → (common_elem &gt; 1 &amp;&amp; ((vec_bits % 8) == 0))</code> <br> <code>constant_fn&lt;true_type&gt;{}、src、dst → (common_elem &gt; 1)</code> <br> <code>copy_atom、tpred、src、dst</code> <br> <code>copy_policy、pred、src、dst</code> <br> <code>cpy、TrivialPredTensor{}、src、dst</code> <br> <code>cpy、constant_fn&lt;true_type&gt;{}、src、dst</code> |
| <a id="decision-10f470a05bc8"></a><code>copy_if</code> | <code>dst_view、src、transform → 形参 dst, src, transform</code> <br> <code>dst、src_view、transform → 形参 dst, src, transform</code> <br> <code>dst、src、transform → 形参 dst, src, transform</code> <br> <code>predicate_fn、tC_rAux_vec、tC_gAux_vec → (V &gt; 1 &amp;&amp; V % 8 == 0)</code> <br> <code>predicate_fn、tC_rAux、tC_gAux → (V &gt; 1 &amp;&amp; V % 8 == 0) / (lane_idx == i)</code> <br> <code>pred、src、dst</code> <br> <code>tC_pAux_vec、tC_rAux_vec、tC_gAux_vec → (V &gt; 1 &amp;&amp; V % 8 == 0)</code> |
| <a id="decision-377ae05faafd"></a><code>copy_if</code> | <code>tC_pAux、tC_rAux、tC_gAux → (V &gt; 1 &amp;&amp; V % 8 == 0) / (lane_idx == i)</code> <br> <code>tCpC、tTR_rC_src、tTR_rC_dst → (epilogue_op.is_source_needed())</code> <br> <code>tDpD、tTR_rD_src、tR2G_rD_dst → (epilogue_op.is_source_needed())</code> <br> <code>〈x〉、tSR_gBias_flt、tSR_rBias_flt → (IsEpilogueBiasSupported) / (params.ptr_Bias)；x 取 pred_fn、tSR_pD_flt</code> |
| <a id="decision-92cffb35a251"></a><code>cute::array</code> | <code>模板实参：T,N</code> |
| <a id="decision-0b7222fd7a18"></a><code>cute::make_tuple</code> | <code>frg_inputs... → 返回 {t...}</code> |
| <a id="decision-6618a6a7cf61"></a><code>cute::move</code> | <code>a.x → (I == 0)</code> <br> <code>a.y → (I == 0) / (I == 1)</code> <br> <code>a.z → (I == 0) / (I == 1) / (I == 2)</code> |
| <a id="decision-77ba30b44c5f"></a><code>cutlass::Array</code> | <code>模板实参：FlagType*, Iterations</code> <br> <code>模板实参：IntType*, NP</code> <br> <code>模板实参：TC, N</code> |
| <a id="decision-455779a95dca"></a><code>cutlass::Coord</code> | <code>模板实参：2</code> |
| <a id="decision-973fefb56a15"></a><code>cutlass::Coord&lt;2&gt;</code> | <code>无显式实参 → 形参 Index value = Index(0)</code> |
| <a id="decision-7817e614c175"></a><code>cutlass::MatrixCoord</code> | <code>{dilation_h, dilation_w} → 形参 Coord&lt;2, Index&gt; const &amp;coord</code> |
| <a id="decision-7bae688fe017"></a><code>cutlass::Quaternion</code> | <code>模板实参：double</code> |
| <a id="decision-e396f6fb26b0"></a><code>cutlass::Tensor4DCoord</code> | <code>{C, R, S, K / groups} → 形参 Coord&lt;4&gt; const &amp;coord</code> <br> <code>{K, R, S, C / groups} → 形参 Coord&lt;4&gt; const &amp;coord</code> <br> <code>{N, H, W, C} → 形参 Coord&lt;4&gt; const &amp;coord</code> <br> <code>{N, P, Q, K} → 形参 Coord&lt;4&gt; const &amp;coord</code> <br> <code>{pad_h, pad_h, pad_w, pad_w} → 形参 Coord&lt;4&gt; const &amp;coord</code> <br> <code>无显式实参</code> |
| <a id="decision-fb0e63ed2b31"></a><code>cutlass::Tensor5DCoord</code> | <code>{C, T, R, S, K} → 形参 Coord&lt;5&gt; const &amp;coord</code> <br> <code>{K, T, R, S, C} → 形参 Coord&lt;5&gt; const &amp;coord</code> <br> <code>{N, D, H, W, C} → 形参 Coord&lt;5&gt; const &amp;coord</code> <br> <code>{N, Z, P, Q, K} → 形参 Coord&lt;5&gt; const &amp;coord</code> <br> <code>无显式实参</code> |
| <a id="decision-63d29344921d"></a><code>cutlass::arch::synclog_print</code> | <code>无显式实参</code> |
| <a id="decision-6a872ed8dc11"></a><code>cutlass::conj</code> | <code>a</code> |
| <a id="decision-d3353943adaa"></a><code>cutlass::constants::one</code> | <code>无显式实参</code> |
| <a id="decision-6164c71858f3"></a><code>cutlass::conv::Conv2dProblemSize</code> | <code>无显式实参</code> |
| <a id="decision-fb273bb0cd73"></a><code>cutlass::conv::implicit_gemm_problem_size</code> | <code>conv_operator、problem_size</code> <br> <code>kConvolutionalOperator、args.problem_size</code> |
| <a id="decision-b28b5d584642"></a><code>cutlass::fast_max</code> | <code>max_val、convert_norm(fetch_n)</code> |
| <a id="decision-f96b2b82d7bd"></a><code>cutlass::fast_sqrt</code> | <code>(2*macro_id) + 2.25 → 返回 ::sqrt(theta) / std::sqrt(theta)；返回 ::sqrtf(theta) / std::sqrt(theta)</code> |
| <a id="decision-b9603033075a"></a><code>cutlass::int2b_t</code> | <code>using int2_t = cutlass::int2b_t</code> |
| <a id="decision-59d21c6fc727"></a><code>cutlass::integer_subbyte</code> | <code>模板实参：NumBits, false</code> <br> <code>模板实参：NumBits, true</code> |
| <a id="decision-f8a8335baca9"></a><code>cutlass::make_Coord</code> | <code>g、r、s、0 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)</code> |
| <a id="decision-3c245e12a8b4"></a><code>cutlass::make_Coord</code> | <code>g、tensor_B.extent().h() - r - 1、tensor_B.extent().w() - s - 1、0 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)</code> <br> <code>k、r、s、c → k &lt; problem_size.K / r &lt; problem_size.R / s &lt; problem_size.S / c &lt; problem_size.C</code> |
| <a id="decision-3bccc25754cc"></a><code>cutlass::make_Coord</code> | <code>k、t、r、s、c → k &lt; problem_size.K / t &lt; problem_size.T / r &lt; problem_size.R / s &lt; problem_size.S / c &lt; problem_size.C</code> <br> <code>n、d、h、w、c → n &lt; problem_size.N / d &lt; problem_size.D / h &lt; problem_size.H / w &lt; problem_size.W / c &lt; problem_size.C</code> <br> <code>n、h、w、c → n &lt; problem_size.N / h &lt; problem_size.H / w &lt; problem_size.W / c &lt; problem_size.C</code> |
| <a id="decision-9c7fd6a00dc0"></a><code>cutlass::make_Coord</code> | <code>n、h、w、g → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)</code> <br> <code>n、p、q、g → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c()</code> |
| <a id="decision-cc68843a1afa"></a><code>cutlass::make_Coord</code> | <code>n、p、q、k → k &lt; problem_size.K / r &lt; problem_size.R / s &lt; problem_size.S / c &lt; problem_size.C / n &lt; problem_size.N / p &lt; problem_size.P / q &lt; problem_size.Q / (b_coord.h() &lt; problem_size.H &amp;&amp; b_coord.h() &gt;= 0 &amp;&amp; b_coord.w() &lt; problem_size.W &amp;&amp; b_coord.w() &gt;= 0)</code> <br> <code>n、p、q、k → n &lt; problem_size.N / p &lt; problem_size.P / q &lt; problem_size.Q / k &lt; problem_size.K</code> |
| <a id="decision-d60c9382a907"></a><code>cutlass::make_Coord</code> | <code>n、z、p、q、k → k &lt; problem_size.K / t &lt; problem_size.T / r &lt; problem_size.R / s &lt; problem_size.S / c &lt; problem_size.C / n &lt; problem_size.N / z &lt; problem_size.Z / p &lt; problem_size.P / q &lt; problem_size.Q / (b_coord.d() &lt; problem_size.D &amp;&amp; b_coord.d() &gt;= 0 &amp;&amp; b_coord.h() &lt; problem_size.H &amp;&amp; b_coord.h() &gt;= 0 &amp;&amp; b_coord.w() &lt; problem_size.W &amp;&amp; b_coord.w() &gt;= 0)</code> <br> <code>n、z、p、q、k → n &lt; problem_size.N / z &lt; problem_size.Z / p &lt; problem_size.P / q &lt; problem_size.Q / k &lt; problem_size.K</code> |
| <a id="decision-876051d5970c"></a><code>cutlass::reference::host::TensorNorm</code> | <code>view_B_reference、identity → 返回 std::sqrt(TensorSumSq(view, identity))</code> |
| <a id="decision-c88a58d9279d"></a><code>cutlass::reference::host::TensorNormDiff</code> | <code>view_A_computed、view_B_reference、identity → 返回 std::sqrt(TensorSumSqDiff(view_A, view_B, identity))</code> |
| <a id="decision-0f7afc8f78a3"></a><code>cutlass::swap</code> | <code>macro_row、macro_col → (kFillModeC == cutlass::FillMode::kUpper)；形参 T &amp;lhs, T &amp;rhs</code> |
| <a id="decision-74d7c00b3775"></a><code>cutlass::uint128_t</code> | <code>template &lt;&gt; struct uint_bit&lt;128&gt; { using type = cutlass::uint128_t; }</code> |
| <a id="decision-41496649483a"></a><code>cutlass::uint1b_t</code> | <code>using uint1_t = cutlass::uint1b_t</code> |
| <a id="decision-2ba6f3539925"></a><code>cutlass::uint2b_t</code> | <code>using uint2_t = cutlass::uint2b_t</code> |
| <a id="decision-545776092f2c"></a><code>cutlass::uint6b_t</code> | <code>using uint6_t = cutlass::uint6b_t</code> |
| <a id="decision-848c2da41344"></a><code>double</code> | <code>typedef double device_type</code> <br> <code>typedef double host_type</code> |
| <a id="decision-acebbfa8da8d"></a><code>elem_less</code> | <code>IntTupleA const&amp; a、IntTupleB const&amp; b</code> <br> <code>c、residue_tC_cAux → (V &gt; 1 &amp;&amp; V % 8 == 0)</code> <br> <code>c、take&lt;0,2&gt;(residue_mnk) → (IsEpilogueBiasSupported) / (params.ptr_Bias)</code> <br> <code>get&lt;0&gt;(tAcAk(0,m,0))、M</code> <br> <code>get&lt;0&gt;(tBcBk(0,n,0))、N</code> <br> <code>repeat_like(residue_cD, _0{})、residue_cD → (not elem_less(repeat_like(residue_cD, _0{}), residue_cD))</code> <br> <code>tC_cAux(coords...)、residue_tC_cAux → (V &gt; 1 &amp;&amp; V % 8 == 0)</code> |
| <a id="decision-1aab726d19d1"></a><code>elem_less</code> | <code>tC_cAux_vec(coords...)、residue_tC_cAux → (V &gt; 1 &amp;&amp; V % 8 == 0)</code> <br> <code>tCcD(i)、make_coord(get&lt;0&gt;(residue_mnk), get&lt;1&gt;(residue_mnk)) → (elem_less(tCcD(i), make_coord(get&lt;0&gt;(residue_mnk), get&lt;1&gt;(residue_mnk))))</code> <br> <code>tCcD(i)、make_coord(get&lt;0&gt;(residue_mnk), get&lt;1&gt;(residue_mnk)) → (epilogue_op.is_source_needed()) / (elem_less(tCcD(i), make_coord(get&lt;0&gt;(residue_mnk), get&lt;1&gt;(residue_mnk))))</code> <br> <code>tCcD(i)、residue_tCcD → (epilogue_op.is_source_needed())</code> |
| <a id="decision-f73937a70ab3"></a><code>elem_less</code> | <code>tSR_cD_flt(coords...)、take&lt;0, 2&gt;(residue_mnk) → (IsEpilogueBiasSupported) / (params.ptr_Bias)</code> <br> <code>tSR_cDmn(0,m,n)、take&lt;0,2&gt;(residue_mnk) → (IsEpilogueBiasSupported) / (elem_less(tSR_cDmn(0,m,n), take&lt;0,2&gt;(residue_mnk)))</code> <br> <code>tSR_cDmn(0,m,n)、take&lt;0,2&gt;(residue_mnk) → (IsEpilogueBiasSupported) / (epilogue_op.is_source_needed()) / (elem_less(tSR_cDmn(0,m,n), take&lt;0,2&gt;(residue_mnk)))</code> |
| <a id="decision-63b390d4eb38"></a><code>elem_less</code> | <code>tSR_cDmn(0,m,n)、take&lt;0,2&gt;(residue_mnk) → (epilogue_op.is_source_needed()) / (elem_less(tSR_cDmn(0,m,n), take&lt;0,2&gt;(residue_mnk)))</code> <br> <code>t、u</code> <br> <code>u、t</code> |
| <a id="decision-8b12a9c797ba"></a><code>eq_gemm_size</code> | <code>conv_kind → (conv_kind)；返回 cutlass::gemm::GemmCoord(int(n * p * q), int(k), int(r * s * c / groups)) / cutlass::gemm::GemmCoord(int(n * h * w), int(c), int(k * r * s)) / cutlass::gemm::GemmCoord(int(k), int(r * s * c), int(n * p * q))</code> |
| <a id="decision-62a3c59a174e"></a><code>eq_gemm_size</code> | <code>conv_kind → (conv_kind)；返回 cutlass::gemm::GemmCoord(int(n * z * p * q), int(k), int(t * r * s * c)) / cutlass::gemm::GemmCoord(int(n * d * h * w), int(c), int(t * r * s * k)) / cutlass::gemm::GemmCoord(int(k), int(t * r * s * c), int(n * z * p * q))</code> |
| <a id="decision-397e431c3eb7"></a><code>gemm.run</code> | <code>无显式实参</code> |
| <a id="decision-2a95e69e1d5c"></a><code>gemm_coord.k</code> | <code>无显式实参 → 返回 this-&gt;at(kK)</code> |
| <a id="decision-3d067b081edd"></a><code>gemm_coord.m</code> | <code>无显式实参 → 返回 this-&gt;at(kM)</code> |
| <a id="decision-c184ab63380e"></a><code>gemm_coord.n</code> | <code>无显式实参 → 返回 this-&gt;at(kN)</code> |
| <a id="decision-4b2521eefe7e"></a><code>index_sequence&lt;0, Next...&gt;</code> | <code>模板实参：0, Next...</code> |
| <a id="decision-b897cfe52768"></a><code>initialize_blockwise_gemm_reference_operations_bf16out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-f96ed1fa5c0f"></a><code>initialize_blockwise_gemm_reference_operations_fp16out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-a013b46e2134"></a><code>initialize_blockwise_gemm_reference_operations_fp32out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-4cf6f28d72e2"></a><code>initialize_gemm_reference_operations_e4m3a_e4m3out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-0885860f67cb"></a><code>initialize_gemm_reference_operations_e4m3a_e5m2out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-aca3a9ff61ea"></a><code>initialize_gemm_reference_operations_e5m2a_e4m3out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-ff76aa9dc9e9"></a><code>initialize_gemm_reference_operations_e5m2a_e5m2out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-be298aa75656"></a><code>initialize_gemm_reference_operations_f4_f4_f32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-10a89bb2e526"></a><code>initialize_gemm_reference_operations_f4_f6_f32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-f22f9d8a68ad"></a><code>initialize_gemm_reference_operations_f4_f8_f32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-c0ee983b8684"></a><code>initialize_gemm_reference_operations_f6_f4_f32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-49aec9692f70"></a><code>initialize_gemm_reference_operations_f6_f6_f32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-be23f755328f"></a><code>initialize_gemm_reference_operations_f6_f8_f32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-817f0696518b"></a><code>initialize_gemm_reference_operations_f8_f4_f32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-ba8145d1a5fc"></a><code>initialize_gemm_reference_operations_f8_f6_f32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-4bf3e4725612"></a><code>initialize_gemm_reference_operations_fp32out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-50fbcf55e19a"></a><code>initialize_gemm_reference_operations_fp8in_bf16out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-80b1fa8cfaf6"></a><code>initialize_gemm_reference_operations_fp8in_fp16out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-be1754aa63ae"></a><code>initialize_gemm_reference_operations_fp8in_fp32out</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-b7559d5ab02a"></a><code>initialize_gemm_reference_operations_fp_mixed_input</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-a96ae4dd80d5"></a><code>initialize_gemm_reference_operations_fp_other</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-283810b1b335"></a><code>initialize_gemm_reference_operations_int_mixed_input</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-4ad205152906"></a><code>initialize_gemm_reference_operations_s8_s8_s32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-f222985d5856"></a><code>initialize_gemm_reference_operations_u8_u8_s32</code> | <code>manifest → 形参 Manifest &amp;manifest</code> |
| <a id="decision-d70ff16b905c"></a><code>left_inverse</code> | <code>T const&amp; t</code> <br> <code>Underscore const&amp; _</code> |
| <a id="decision-bb83dc4fdfd4"></a><code>make_fragment_A</code> | <code>ATensor&amp;&amp; atensor</code> <br> <code>partition_A(atensor)</code> |
| <a id="decision-5a1ec85d8aff"></a><code>make_fragment_B</code> | <code>BTensor&amp;&amp; btensor</code> <br> <code>partition_B(btensor)</code> |
| <a id="decision-51448f899b80"></a><code>make_fragment_C</code> | <code>CTensor&amp;&amp; ctensor</code> <br> <code>partition_C(ctensor)</code> |
| <a id="decision-16a02f0b999a"></a><code>right_inverse</code> | <code>T const&amp; t</code> <br> <code>Underscore const&amp; _</code> <br> <code>b</code> |
| <a id="decision-18f79e6b92e2"></a><code>tensor</code> | <code>i</code> |
| <a id="decision-65aafff65117"></a><code>tensor_A.extent</code> | <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)；返回 extent_</code> |
| <a id="decision-23733a170d67"></a><code>tensor_A.extent().h</code> | <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)；返回 this-&gt;at(kH)</code> |
| <a id="decision-4518ed2767c8"></a><code>tensor_A.extent().w</code> | <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)；返回 this-&gt;at(kW)</code> |
| <a id="decision-fadb9dc5b4c7"></a><code>tensor_B.at</code> | <code>cutlass::make_Coord( g, tensor_B.extent().h() - r - 1, tensor_B.extent().w() - s - 1, 0) → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)</code> |
| <a id="decision-57eeffc317b0"></a><code>tensor_B.at</code> | <code>cutlass::make_Coord(g, r, s, 0) → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)</code> |
| <a id="decision-6bcfc4dcab29"></a><code>tensor_B.extent</code> | <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h()</code> <br> <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w()</code> |
| <a id="decision-06bac4c5230d"></a><code>tensor_B.extent</code> | <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)</code> |
| <a id="decision-8a2baafbf419"></a><code>tensor_B.extent().h</code> | <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h()</code> <br> <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)</code> |
| <a id="decision-db719fa39292"></a><code>tensor_B.extent().w</code> | <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w()</code> <br> <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)</code> |
| <a id="decision-ab4937542daa"></a><code>tensor_C.extent</code> | <code>无显式实参 → n &lt; tensor_C.extent().n()</code> <br> <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h()</code> <br> <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w()</code> <br> <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c()</code> |
| <a id="decision-ecf9616abaad"></a><code>tensor_C.extent().c</code> | <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c()；返回 this-&gt;at(kC)</code> |
| <a id="decision-bb519e069eb0"></a><code>tensor_C.extent().h</code> | <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h()；返回 this-&gt;at(kH)</code> |
| <a id="decision-fbae81a433e4"></a><code>tensor_C.extent().n</code> | <code>无显式实参 → n &lt; tensor_C.extent().n()；返回 this-&gt;at(kN)</code> |
| <a id="decision-b32ffc1df9a1"></a><code>tensor_C.extent().w</code> | <code>无显式实参 → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w()；返回 this-&gt;at(kW)</code> |
| <a id="decision-24e0018681b9"></a><code>tensor_a.at</code> | <code>MatrixCoord(row_begin + i, col_begin +j) → r &lt; rows / ell_blocksize / c &lt; ell_num_cols / ell_blocksize / (idx != -1) / i &lt; ell_blocksize / j &lt; ell_blocksize</code> |
| <a id="decision-a1f2f9270ead"></a><code>typename Array::const_reference</code> | <code>using const_reference = typename Array::const_reference</code> |
| <a id="decision-9c76706d16d6"></a><code>typename Array::reference</code> | <code>using reference = typename Array::reference</code> |
| <a id="decision-976b3264a344"></a><code>typename Base::LongIndex</code> | <code>using LongIndex = typename Base::LongIndex</code> |
| <a id="decision-87c0df007cd9"></a><code>typename find_option&lt;kTag, Default, Options...&gt;::option_value</code> | <code>using find_option_t = typename find_option&lt;kTag, Default, Options...&gt;::option_value</code> |
| <a id="decision-a46f8664eeee"></a><code>typename index_sequence_helper&lt;N&gt;::type</code> | <code>using make_index_sequence = typename index_sequence_helper&lt;N&gt;::type</code> |
| <a id="decision-33260bc5e68a"></a><code>typename int_bit&lt;N&gt;::type</code> | <code>using int_bit_t = typename int_bit&lt;N&gt;::type</code> |
| <a id="decision-07423329097e"></a><code>typename int_byte&lt;N&gt;::type</code> | <code>using int_byte_t = typename int_byte&lt;N&gt;::type</code> |
| <a id="decision-65ed73f9775a"></a><code>typename uint_bit&lt;N&gt;::type</code> | <code>using uint_bit_t = typename uint_bit&lt;N&gt;::type</code> |
| <a id="decision-772f82950246"></a><code>typename uint_byte&lt;N&gt;::type</code> | <code>using uint_byte_t = typename uint_byte&lt;N&gt;::type</code> |
| <a id="decision-b3a342239e59"></a><code>uncompressed_tensor_a.at</code> | <code>MatrixCoord(row_begin + i, col_begin_real + j) → r &lt; rows / ell_blocksize / c &lt; ell_num_cols / ell_blocksize / (idx != -1) / i &lt; ell_blocksize / j &lt; ell_blocksize</code> |
| <a id="decision-9fb25e76b14e"></a><code>value_type</code> | <code>typedef value_type *pointer</code> <br> <code>typedef value_type const * const_pointer</code> |
| <a id="decision-94fc88e3c1c9"></a><code>这里只前向声明 GemmUniversal</code> | <code>class GemmUniversal</code> |

固定源码示例。[int_tuple.hpp L750-L750](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/int_tuple.hpp#L750-L750) · [tensor_coord.h L77-L77](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/tensor_coord.h#L77-L77)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-1b7787b06662"></a><code>Gemm::get_workspace_size</code> | <code>arguments → 返回 bytes</code> |
| <a id="decision-288de2139332"></a><code>TensorDescription</code> | <code>无显式实参 → 形参 NumericTypeID element = NumericTypeID::kInvalid, LayoutTypeID layout = LayoutTypeID::kInvalid, int alignment = 1, int log_extent_range = 24, int log_stride_range = 24</code> |
| <a id="decision-9e0643d7c395"></a><code>__nvvm_get_smem_pointer</code> | <code>ptr → 形参 void*</code> |
| <a id="decision-7c78ab6f83bf"></a><code>allocate_tensor</code> | <code>options、name、type、layout_id、extent、stride、batch_count、device_index → 返回 allocation</code> |
| <a id="decision-fb73a8a32953"></a><code>composition</code> | <code>inv_tmem_layout、atom_t_layout</code> <br> <code>recast_layout&lt;uint8_t,uint_bit_t&lt;B&gt;&gt;(layout.layout_a())、Int&lt;0&gt;{}、layout.layout_b()</code> |
| <a id="decision-da586ba6d49e"></a><code>copy_if</code> | <code>constant_fn&lt;true_type&gt;{}、src_v、dst_v → (common_elem &gt; 1) / ((vec_bits % 8) == 0 &amp;&amp; sizeof_bits_v&lt;typename DstEngine::value_type&gt; &lt; Int&lt;vec_bits&gt;{})</code> <br> <code>constant_fn&lt;true_type&gt;{}、src、dst → (common_elem &gt; 1) / ((vec_bits % 8) == 0 &amp;&amp; sizeof_bits_v&lt;typename DstEngine::value_type&gt; &lt; Int&lt;vec_bits&gt;{})</code> <br> <code>gmem_to_smem_a_tiled_copy、tApA(_,k)、tAgAk(_,_,k)、tAsA(_,_,k,write_stage) → (k_residue != 0 &amp;&amp; k_tile_count &gt; 0) / ( int(get&lt;1&gt;(tAcAk(0,0,k))) &gt;= 0)</code> |
| <a id="decision-6fa7f575a48d"></a><code>copy_if</code> | <code>gmem_to_smem_a_tiled_copy、tApA、tAgA(_,_,_,*k_tile_iter)、tAsA(_,_,_,write_stage)</code> <br> <code>gmem_to_smem_b_tiled_copy、tBpB(_,k)、tBgB(_,_,k,*k_tile_iter)、tBsB(_,_,k,write_stage) → (k_residue != 0) / (int(get&lt;1&gt;(tBcBk(0,0,k))) &gt;= 0)</code> <br> <code>gmem_to_smem_b_tiled_copy、tBpB(_,k)、tBgBk(_,_,k)、tBsB(_,_,k,write_stage) → (k_residue != 0 &amp;&amp; k_tile_count &gt; 0) / (int(get&lt;1&gt;(tBcBk(0,0,k))) &gt;= 0)</code> <br> <code>gmem_to_smem_b_tiled_copy、tBpB、tBgB(_,_,_,*k_tile_iter)、tBsB(_,_,_,write_stage)</code> |
| <a id="decision-25c7d412d81a"></a><code>cutlass::detail::float_e2m1_unpacksmem_t</code> | <code>无显式实参</code> |
| <a id="decision-e21903b6350b"></a><code>cutlass::detail::float_e2m3_unpacksmem_t</code> | <code>无显式实参</code> |
| <a id="decision-51bbf5f19620"></a><code>cutlass::detail::float_e3m2_unpacksmem_t</code> | <code>无显式实参</code> |
| <a id="decision-01b3f8c12c39"></a><code>cutlass::detail::get_output_alignment_bits&lt;ElementC&gt;</code> | <code>无显式实参 → 返回 96 * 8 / 128</code> |
| <a id="decision-b907cb897b24"></a><code>cutlass::detail::get_output_alignment_bits&lt;ElementD&gt;</code> | <code>无显式实参 → 返回 96 * 8 / 128</code> |
| <a id="decision-36e44595d217"></a><code>cutlass::library::sizeof_bits</code> | <code>type_a → (options.initialization.enabled)；形参 NumericTypeID type</code> <br> <code>type_a → (options.initialization.enabled)；返回 8 / 8 / 8</code> |
| <a id="decision-bd73bb8d6090"></a><code>cutlass::round_up</code> | <code>TmemBasePtrsStorage、16</code> <br> <code>TmemDeallocStorage、16</code> <br> <code>TmemDeallocStorage、8</code> <br> <code>cutlass::round_up(CLCQueryResponseStorage, 16) + cutlass::round_up(TmemBasePtrsStorage, 16)、16</code> <br> <code>cutlass::round_up(LoadOrderBarrierStorage, 16) + cutlass::round_up(CLCPipelineStorage, 16) + cutlass::round_up(AccumulatorPipelineStorage, 16) + cutlass::round_up(CLCThrottlePipelineStorage, 16) + cutlass::round_up(TmemDeallocStorage, 16)、16</code> |
| <a id="decision-274ff85a095d"></a><code>cutlass::round_up</code> | <code>cutlass::round_up(LoadOrderBarrierStorage, 16) + cutlass::round_up(CLCPipelineStorage, 16) + cutlass::round_up(AccumulatorPipelineStorage, 16) + cutlass::round_up(CLCThrottlePipelineStorage, 16) + cutlass::round_up(TmemDeallocStorage, 8) + cutlass::round_up(EpilogueThrottleStorage, 8)、16</code> |
| <a id="decision-c5dfdf2869af"></a><code>cutlass::sizeof_bits</code> | <code>模板实参：T</code> |
| <a id="decision-c40d9ac9b9ee"></a><code>gemm_workspace_.A_ptr_array_device&#91;0&#93;-&gt;data</code> | <code>无显式实参</code> |
| <a id="decision-022e1e965d0a"></a><code>gemm_workspace_.B_ptr_array_device&#91;0&#93;-&gt;data</code> | <code>无显式实参</code> |
| <a id="decision-5185b44d684a"></a><code>gemm_workspace_.C_ptr_array_device&#91;0&#93;-&gt;data</code> | <code>无显式实参</code> |
| <a id="decision-00765b6d517c"></a><code>gemm_workspace_.D_ptr_array_device&#91;0&#93;-&gt;data</code> | <code>无显式实参</code> |
| <a id="decision-dc4716fa865d"></a><code>gemm_workspace_.lda_array_device-&gt;data</code> | <code>无显式实参</code> |
| <a id="decision-89400969d234"></a><code>gemm_workspace_.ldb_array_device-&gt;data</code> | <code>无显式实参</code> |
| <a id="decision-1609ff3136e0"></a><code>gemm_workspace_.ldc_array_device-&gt;data</code> | <code>无显式实参</code> |
| <a id="decision-815f172f8f09"></a><code>gemm_workspace_.problem_sizes_3x_array_device-&gt;data</code> | <code>无显式实参</code> |
| <a id="decision-ce747dbf0e39"></a><code>gemm_workspace_.problem_sizes_array_device-&gt;data</code> | <code>无显式实参</code> |
| <a id="decision-7251186b56b2"></a><code>gemm_workspace_.tokens_per_expert_device-&gt;data</code> | <code>无显式实参 → (is_moe)</code> |
| <a id="decision-0b88f55561c8"></a><code>gemm_workspace_.tokens_per_expert_host.data</code> | <code>无显式实参 → (is_moe)</code> |
| <a id="decision-998b6a94667b"></a><code>get_cutlass_status</code> | <code>cudnnGetConvolutionBackwardDataWorkspaceSize( handle, filter_desc, output_desc, conv_desc, activation_desc, dgrad_algo, &amp;workspace_size_in_bytes ) → (conv_kind)；形参 cudnnStatus_t cudnn_status</code> <br> <code>cudnnGetConvolutionBackwardFilterWorkspaceSize( handle, activation_desc, output_desc, conv_desc, filter_desc, wgrad_algo, &amp;workspace_size_in_bytes ) → (conv_kind)；形参 cudnnStatus_t cudnn_status</code> |
| <a id="decision-4922f26ae318"></a><code>get_cutlass_status</code> | <code>cudnnGetConvolutionForwardWorkspaceSize( handle, activation_desc, filter_desc, conv_desc, output_desc, fprop_algo, &amp;workspace_size_in_bytes ) → (conv_kind)；形参 cudnnStatus_t cudnn_status</code> |
| <a id="decision-df5ed4efda04"></a><code>left_inverse</code> | <code>tile2tmem</code> <br> <code>tmem_layout</code> |
| <a id="decision-d35012f4020e"></a><code>make_InterleavedPredicatedTileIteratorDesc&lt;Element, ThreadMap&gt;</code> | <code>无显式实参 → 返回 InterleavedPredicatedTileIteratorDesc( sizeof_bits&lt;Element&gt;::value, ThreadMap::kElementsPerAccess, ThreadMap::kWarpSize, {ThreadMap::Iterations::kContiguous, ThreadMap::Iterations::kStrided}, {ThreadMap::Delta::kContiguous, ThreadMap::Delta::kStrided} )</code> |
| <a id="decision-8069b800170e"></a><code>make_layout</code> | <code>take&lt;1,R&gt;(tmem_shape) → (Is_SFA &#124;&#124; (!Is_SFA &amp;&amp; TmemAlloc == UMMA::TmemAllocMode::ScaleFactorDuplicated4by1))</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (M_MMA == 32) / (M_MMA == 64) / (M_MMA == 128)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (N_SM == 1) / (M_MMA == 64) / (M_MMA == 128)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (N_SM == 1) / (N_SM == 2) / (M_MMA == 32)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (N_SM == 1) / (N_SM == 2) / (M_MMA == 32) / (M_MMA == 64 &amp;&amp; TmemAlloc == UMMA::TmemAllocMode::Interleaved)</code> |
| <a id="decision-52aa205354f1"></a><code>make_layout</code> | <code>take&lt;1,R&gt;(tmem_shape) → (N_SM == 1) / (N_SM == 2) / (M_MMA == 32) / (M_MMA == 64 &amp;&amp; TmemAlloc == UMMA::TmemAllocMode::Interleaved) / (M_MMA == 64 &amp;&amp; TmemAlloc == UMMA::TmemAllocMode::Duplicated)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (N_SM == 1) / (N_SM == 2) / (M_MMA == 32) / (M_MMA == 64 &amp;&amp; TmemAlloc == UMMA::TmemAllocMode::Interleaved) / (M_MMA == 64 &amp;&amp; TmemAlloc == UMMA::TmemAllocMode::Duplicated) / (M_MMA == 128)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32)</code> |
| <a id="decision-8aa81818cdfb"></a><code>make_layout</code> | <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (M_MMA == 128)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (M_MMA == 128) / (M_MMA == 64)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (M_MMA == 128) / (M_MMA == 64) / (M_MMA == 32)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (sizeof_bits&lt;ValueType&gt;::value == 16)</code> |
| <a id="decision-f89278bb4e92"></a><code>make_layout</code> | <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (sizeof_bits&lt;ValueType&gt;::value == 16) / (M_MMA == 128)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (sizeof_bits&lt;ValueType&gt;::value == 16) / (M_MMA == 128) / (M_MMA == 64)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (sizeof_bits&lt;ValueType&gt;::value == 16) / (M_MMA == 128) / (M_MMA == 64) / (M_MMA == 32)</code> |
| <a id="decision-61fbf571c606"></a><code>make_layout</code> | <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (sizeof_bits&lt;ValueType&gt;::value == 16) / (sizeof_bits&lt;ValueType&gt;::value == 8)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (sizeof_bits&lt;ValueType&gt;::value == 16) / (sizeof_bits&lt;ValueType&gt;::value == 8) / (M_MMA == 128)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (sizeof_bits&lt;ValueType&gt;::value == 16) / (sizeof_bits&lt;ValueType&gt;::value == 8) / (M_MMA == 128) / (M_MMA == 64)</code> |
| <a id="decision-54d205c31337"></a><code>make_layout</code> | <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 32) / (sizeof_bits&lt;ValueType&gt;::value == 16) / (sizeof_bits&lt;ValueType&gt;::value == 8) / (M_MMA == 128) / (M_MMA == 64) / (M_MMA == 32)</code> <br> <code>take&lt;1,R&gt;(tmem_shape) → (sizeof_bits&lt;ValueType&gt;::value == 4)</code> <br> <code>take&lt;1,R&gt;(tmem_shape)、compact_col_major(take&lt;1,R&gt;(tmem_shape), Int&lt;tile_stride&gt;{}) → (M_MMA == 32)</code> <br> <code>take&lt;1,R&gt;(tmem_shape)、compact_col_major(take&lt;1,R&gt;(tmem_shape), Int&lt;tile_stride&gt;{}) → (M_MMA == 32) / (M_MMA == 64)</code> |
| <a id="decision-c9bd86bdcbd9"></a><code>make_layout</code> | <code>take&lt;1,R&gt;(tmem_shape)、compact_col_major(take&lt;1,R&gt;(tmem_shape),Int&lt;tile_stride&gt;{}) → (N_SM == 1) / (M_MMA == 64)</code> |
| <a id="decision-67309d5bff69"></a><code>make_tensor</code> | <code>make_gmem_ptr(recast_ptr&lt;ElementD&gt;(params.ptr_D))、make_shape(M,N,L)、params.dD</code> <br> <code>make_gmem_ptr(recast_ptr&lt;ElementD&gt;(params.ptr_D&#91;l_coord&#93;))、problem_shape_mnl、stride_d</code> <br> <code>recast_ptr&lt;NewType&gt;(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data() )、new_layout → (is_same&lt;NewType, OldType&gt;::value) / (sizeof(OldType) &lt; sizeof(NewType) &amp;&amp; not is_composed_layout&lt;decltype(old_layout)&gt;::value)</code> |
| <a id="decision-56a26d8f0bfc"></a><code>make_tensor</code> | <code>recast_ptr&lt;NewType&gt;(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data() )、new_layout → (sizeof(OldType) &lt; sizeof(NewType) &amp;&amp; not is_composed_layout&lt;decltype(old_layout)&gt;::value)</code> <br> <code>recast_ptr&lt;NewType&gt;(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data() + offset)、new_layout → (is_same&lt;NewType, OldType&gt;::value) / (sizeof(OldType) &lt; sizeof(NewType) &amp;&amp; not is_composed_layout&lt;decltype(old_layout)&gt;::value)</code> |
| <a id="decision-f9960630a4c1"></a><code>make_tensor</code> | <code>recast_ptr&lt;NewType&gt;(static_cast&lt;Tensor&amp;&amp;&gt;(tensor).data() + offset)、new_layout → (sizeof(OldType) &lt; sizeof(NewType) &amp;&amp; not is_composed_layout&lt;decltype(old_layout)&gt;::value)</code> |
| <a id="decision-f91229602db1"></a><code>tile_to_shape</code> | <code>using SmemLayoutDQ = decltype(tile_to_shape(SmemAtomDQ{}, SmemShapeDQ{}, Step&lt;_2, _1, _3&gt;{}))</code> |

固定源码示例。[swizzle_layout.hpp L70-L70](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cute/swizzle_layout.hpp#L70-L70) · [layout.hpp L345-L345](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout.hpp#L345-L345)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-3163fc64013d"></a><code>::cutlass::detail::is_major&lt;ModeIndex&gt;</code> | <code>Stride{}；显式模板 &lt;ModeIndex&gt; → 返回 ::cutlass::detail::is_major&lt;ModeIndex&gt;(Stride{})</code> |
| <a id="decision-853dddcc1f44"></a><code>GemmShape</code> | <code>模板实参：16, 8, 4</code> <br> <code>模板实参：M,N,K</code> |
| <a id="decision-ecca59ec5bdf"></a><code>GemmShape&lt;M,N,K&gt;::GemmShape</code> | <code>模板实参：M,N,K</code> |
| <a id="decision-3527e6290108"></a><code>OutputTileThreadMapDesc</code> | <code>无显式实参</code> |
| <a id="decision-51b5407c24e5"></a><code>RematerializeThreadIdxY</code> | <code>无显式实参 → 返回 threadIdx.y</code> |
| <a id="decision-ea799f18a7fb"></a><code>Tensor</code> | <code>模板实参：Engine, Layout</code> <br> <code>模板实参：Engine,Layout</code> <br> <code>模板实参：EngineIn, LayoutIn</code> <br> <code>模板实参：EngineIn1,LayoutIn1</code> <br> <code>模板实参：EngineIn2,LayoutIn2</code> <br> <code>模板实参：EngineOut,LayoutOut</code> <br> <code>模板实参：XEngine, XLayout</code> |
| <a id="decision-bbb76120f1ec"></a><code>Tensor</code> | <code>模板实参：YEngine, YLayout</code> |
| <a id="decision-2c67f026971c"></a><code>Tensor4DPermute0213ColumnMajor</code> | <code>MatrixCoord(extent.contiguous(), extent.strided())、stride → 形参 MatrixCoord extent, Index stride</code> <br> <code>MatrixCoord(extent.contiguous(), extent.strided())、stride → 形参 PitchLinearCoord extent, Index stride</code> |
| <a id="decision-7050fedee3c3"></a><code>Tensor4DPermute0213RowMajor</code> | <code>MatrixCoord(extent.strided(), extent.contiguous())、stride → 形参 MatrixCoord extent, Index stride</code> |
| <a id="decision-d8b4032e7eff"></a><code>Tensor4DPermuteBMM0213RowMajor</code> | <code>MatrixCoord(extent.strided(), extent.contiguous())、stride → 形参 MatrixCoord extent, Index stride</code> <br> <code>MatrixCoord(extent.strided(), extent.contiguous())、stride → 形参 PitchLinearCoord extent, Index stride</code> |
| <a id="decision-c6f9fbfc1137"></a><code>Tensor4DPermuteBMM0213RowMajorInverse</code> | <code>MatrixCoord(extent.strided(), extent.contiguous())、stride → 形参 MatrixCoord extent, Index stride</code> <br> <code>MatrixCoord(extent.strided(), extent.contiguous())、stride → 形参 PitchLinearCoord extent, Index stride</code> |
| <a id="decision-584399060c1d"></a><code>Tensor4DPermuteBMM0321ColumnMajor</code> | <code>MatrixCoord(extent.contiguous(), extent.strided())、stride → 形参 MatrixCoord extent, Index stride</code> <br> <code>MatrixCoord(extent.contiguous(), extent.strided())、stride → 形参 PitchLinearCoord extent, Index stride</code> |
| <a id="decision-ce8eda628a11"></a><code>Tensor4DPermuteBMM0321ColumnMajorInverse</code> | <code>MatrixCoord(extent.contiguous(), extent.strided())、stride → 形参 MatrixCoord extent, Index stride</code> <br> <code>MatrixCoord(extent.contiguous(), extent.strided())、stride → 形参 PitchLinearCoord extent, Index stride</code> |
| <a id="decision-948ccd5c1e55"></a><code>Tensor5DPermute02413ColumnMajor</code> | <code>MatrixCoord(extent.contiguous(), extent.strided())、stride → 形参 MatrixCoord extent, Index stride</code> <br> <code>MatrixCoord(extent.contiguous(), extent.strided())、stride → 形参 PitchLinearCoord extent, Index stride</code> |
| <a id="decision-fcd49a565286"></a><code>Tensor5DPermute02413ColumnMajorInverse</code> | <code>MatrixCoord(extent.contiguous(), extent.strided())、stride → 形参 MatrixCoord extent, Index stride</code> <br> <code>MatrixCoord(extent.contiguous(), extent.strided())、stride → 形参 PitchLinearCoord extent, Index stride</code> |
| <a id="decision-14ad9dc2f85e"></a><code>Tensor5DPermute20314RowMajor</code> | <code>MatrixCoord(extent.strided(), extent.contiguous())、stride → 形参 MatrixCoord extent, Index stride</code> <br> <code>MatrixCoord(extent.strided(), extent.contiguous())、stride → 形参 PitchLinearCoord extent, Index stride</code> |
| <a id="decision-ce0444fb2a76"></a><code>Tensor5DPermute20314RowMajorInverse</code> | <code>MatrixCoord(extent.strided(), extent.contiguous())、stride → 形参 MatrixCoord extent, Index stride</code> <br> <code>MatrixCoord(extent.strided(), extent.contiguous())、stride → 形参 PitchLinearCoord extent, Index stride</code> |
| <a id="decision-7dc8edfac920"></a><code>Tensor&lt;Engine,Layout&gt;::Tensor</code> | <code>模板实参：Engine,Layout</code> |
| <a id="decision-e682be5d27e1"></a><code>TensorCxRSKx&lt;32&gt;::TensorCxRSKx</code> | <code>模板实参：32 → (layout_id)</code> |
| <a id="decision-5273607c8b7b"></a><code>TensorCxRSKx&lt;64&gt;::TensorCxRSKx</code> | <code>模板实参：64 → (layout_id)</code> |
| <a id="decision-6fab66cf1985"></a><code>TensorForEach</code> | <code>lhs.extent()、imag_func → 形参 Coord&lt;Rank&gt; extent, Func &amp; func</code> <br> <code>lhs.extent()、real_func → 形参 Coord&lt;Rank&gt; extent, Func &amp; func</code> <br> <code>〈x〉()、func → 形参 Coord&lt;Rank&gt; extent, Func &amp; func；x 取 d.extent、lhs.extent、view.extent</code> |
| <a id="decision-2a037d43e998"></a><code>TensorForEachHelper</code> | <code>模板实参：Func, Rank, 0</code> <br> <code>模板实参：Func, Rank, RankRemaining - 1 → i &lt; extent.at(kActiveRank)</code> <br> <code>模板实参：Func, Rank, RankRemaining-1</code> |
| <a id="decision-521b2925b664"></a><code>TensorForEachHelper&lt;Func, Rank, RankRemaining - 1&gt;</code> | <code>func、extent、coord；显式模板 &lt;Func, Rank, RankRemaining - 1&gt; → i &lt; extent.at(kActiveRank)；形参 Func &amp;func, Coord&lt;Rank&gt; const &amp;extent, Coord&lt;Rank&gt; &amp;coord</code> |
| <a id="decision-926cdf169662"></a><code>TensorNCxHWx&lt;32&gt;::TensorNCxHWx</code> | <code>模板实参：32 → (layout_id)</code> |
| <a id="decision-66149fbf8df9"></a><code>TensorNCxHWx&lt;64&gt;::TensorNCxHWx</code> | <code>模板实参：64 → (layout_id)</code> |
| <a id="decision-c69925288181"></a><code>TensorView_WriteLeastSignificantRank</code> | <code>out、view、coord、rank + 1、width → idx &lt; view.extent(rank) / (rank + 2 == Layout::kRank)</code> <br> <code>out、view、start_coord、rank、width → (rank + 1 == Layout::kRank)</code> |
| <a id="decision-34cb64a50106"></a><code>TensorView_WriteRank</code> | <code>out、view、coord、rank + 1、width → idx &lt; view.extent(rank) / (rank + 2 == Layout::kRank)；返回 TensorView_WriteLeastSignificantRank(out, view, start_coord, rank, width) / out</code> |
| <a id="decision-3a4d9e5e0136"></a><code>WmmaTensorOpPolicy</code> | <code>模板实参：WarpShape, OperatorShape, layout::RowMajor</code> |
| <a id="decision-713747f1c89c"></a><code>canonical_warp_idx_sync</code> | <code>无显式实参 → 返回 __shfl_sync(0xffffffff, threadIdx.x / NumThreadsPerWarp, 0) / 0</code> |
| <a id="decision-dc53552609a7"></a><code>coalesce</code> | <code>gtensor.compose(glayout_V)、Shape&lt;Shape&lt;_1,_1&gt;&gt;{}</code> <br> <code>logical_divide(dst, common_layout)、Shape&lt;_1,_1&gt;{}</code> <br> <code>logical_divide(src, common_layout)、Shape&lt;_1,_1&gt;{}</code> <br> <code>stensor.compose(slayout_V)、Shape&lt;Shape&lt;_1,_1&gt;&gt;{}</code> |
| <a id="decision-ee8a26b01d6d"></a><code>complement</code> | <code>ComposedLayout&lt;A,O,B&gt; const&amp; layout → 返回 complement(layout, cosize(layout))</code> <br> <code>ComposedLayout&lt;A,O,B&gt; const&amp; layout、CoTarget const&amp; cotarget</code> <br> <code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> <br> <code>Layout&lt;Shape,Stride&gt; const&amp; layout、CoTarget const&amp; cotarget</code> <br> <code>Shape const&amp; shape、Stride const&amp; stride、CoTarget const&amp; cotarget</code> <br> <code>block、size(block)*cosize(tiler)</code> <br> <code>filter_layout.shape()、filter_layout.stride()、cosize(filter_layout)</code> |
| <a id="decision-7dbb3a255331"></a><code>complement</code> | <code>filter_layout.shape()、filter_layout.stride()、shape(cotarget)</code> <br> <code>layout</code> <br> <code>layout.layout_b()、cotarget</code> <br> <code>layout、cosize(layout)</code> <br> <code>thr_layout_vmnk_ → 返回 complement(layout, cosize(layout))；返回 detail::complement(filter_layout.shape(), filter_layout.stride(), cosize(filter_layout))</code> <br> <code>tiler、shape(coalesce(layout))</code> <br> <code>tiler、shape(layout)</code> |
| <a id="decision-7925e00c1d4d"></a><code>complement</code> | <code>tiler、shape(target)</code> |
| <a id="decision-62dfb68d3e1f"></a><code>composition</code> | <code>Swizzle&lt;0,M,S&gt; const&amp;、Int&lt;0&gt; const&amp;、Layout&lt;Shape,Stride&gt; const&amp; layout</code> <br> <code>Swizzle&lt;3,3,3&gt;{}、Layout&lt;Shape &lt;_8,Shape &lt;_8, _8&gt;&gt;, Stride&lt;_8,Stride&lt;_1,_64&gt;&gt;&gt;{}</code> <br> <code>make_layout(make_shape (size(thr_layout_vmnk_), Int&lt;1&gt;{}), make_stride(Int&lt;1&gt;{}, Int&lt;0&gt;{}))、right_inverse(make_layout(thr_layout_vmnk_, complement(thr_layout_vmnk_)))</code> <br> <code>new_swizzle、Int&lt;0&gt;{}、tensor.layout() → (SwizzleFn::num_bits == 0)</code> <br> <code>sxor、Int&lt;0&gt;{}、layout</code> <br> <code>sxor、Layout&lt;Int&lt;M+B+abs(S)&gt;,Int&lt;1&gt;&gt;{}</code> |
| <a id="decision-d59898bf022c"></a><code>composition</code> | <code>tensor_multimode.layout()、tensor_linear(Int&lt;0&gt;{})、tensor_linear.layout()</code> |
| <a id="decision-9a5293ae76cf"></a><code>copy_if</code> | <code>*this、tensor&lt;0&gt;(prd)、tensor&lt;0&gt;(src)、tensor&lt;0&gt;(dst) → (is_constant&lt;NumValSrc, decltype(size(src))&gt;::value &#124;&#124; is_constant&lt;NumValDst, decltype(size(dst))&gt;::value) / (is_tuple&lt;decltype(shape(prd))&gt;::value &amp;&amp; is_tuple&lt;decltype(shape(src))&gt;::value &amp;&amp; is_tuple&lt;decltype(shape(dst))&gt;::value)</code> <br> <code>AutoCopyAsync const&amp; cpy、PrdTensor const&amp; pred、Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src、Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> |
| <a id="decision-7ceb707f0023"></a><code>copy_if</code> | <code>CopyPolicy const&amp; copy_policy、PrdTensor const&amp; pred、Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src、Tensor&lt;DstEngine, DstLayout&gt; &amp;&amp; dst</code> <br> <code>CopyPolicy const&amp; cpy、PredTensor const&amp; prd、Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src、Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> <br> <code>Copy_Atom&lt;CopyArgs...&gt; const&amp; copy_atom、PredTensor const&amp; pred、Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src、Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> |
| <a id="decision-758332ef7641"></a><code>copy_if</code> | <code>Copy_Atom&lt;CopyArgs...&gt; const&amp; copy_atom、Tensor&lt;PrdEngine, PrdLayout&gt; const&amp; prd、Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src、Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> <br> <code>PrdTensor const&amp; pred、Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src、Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> <br> <code>PrdTensor const&amp; pred、Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src、Tensor&lt;DstEngine, DstLayout&gt; &amp;&amp; dst</code> |
| <a id="decision-34a3aa0caa07"></a><code>copy_if</code> | <code>ThrCopy&lt;TiledCopy, ThrIdx&gt; const&amp; thr_copy、PrdTensor const&amp; pred、Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src、Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> <br> <code>TiledCopy&lt;CopyAtom, TV, Tiler&gt; const&amp; tiled_copy、PrdTensor const&amp; pred、Tensor&lt;SrcEngine, SrcLayout&gt; const&amp; src、Tensor&lt;DstEngine, DstLayout&gt; &amp; dst</code> <br> <code>copy_atom、make_tensor(prd.data(), prepend(prd.layout(), Layout&lt;_1,_0&gt;{}))、src、dst → (PrdLayout::rank == SrcLayout::rank - 1)</code> |
| <a id="decision-6b2fb60f705b"></a><code>cute::Layout</code> | <code>模板实参：cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_0, _0&gt;</code> <br> <code>模板实参：cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_1, _0&gt;</code> <br> <code>模板实参：cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_1, _1&gt;</code> <br> <code>模板实参：cute::Shape&lt;TP_, TP_&gt;, cute::Stride&lt;_1, _m1&gt;</code> |
| <a id="decision-c52e4ea1f252"></a><code>cute::Tensor</code> | <code>模板实参：Engine,Layout</code> |
| <a id="decision-a3a1920b2414"></a><code>cute::elect_one_sync</code> | <code>无显式实参 → 返回 pred / (threadIdx.x % 32) == 0 / true</code> |
| <a id="decision-bacba404aa30"></a><code>cute::make_shape</code> | <code>M、N、cute::product(K)、L → (ConvOp == conv::Operator::kFprop &#124;&#124; ConvOp == conv::Operator::kDgrad) / (ConvOp == conv::Operator::kWgrad)</code> <br> <code>cute::product(M)、N、K、cute::product(L) → (ConvOp == conv::Operator::kFprop &#124;&#124; ConvOp == conv::Operator::kDgrad)</code> |
| <a id="decision-d4ef93b8aa6e"></a><code>cute::make_transform_iter</code> | <code>fn、t.data() → 返回 transform_iter&lt;Fn,Iterator&gt;(fn,ptr)</code> |
| <a id="decision-eb138a5ab906"></a><code>cutlass::MatrixCoord</code> | <code>{stride_h, stride_w} → 形参 Coord&lt;2, Index&gt; const &amp;coord</code> |
| <a id="decision-1a203dfb310b"></a><code>cutlass::MatrixShape</code> | <code>模板实参：1, 1</code> |
| <a id="decision-fa87e328e9ff"></a><code>cutlass::PitchLinearCoord</code> | <code>i、j → k &lt; num_elems；形参 Index contiguous_, Index strided_</code> <br> <code>i、j → k &lt; num_elems；形参 LongIndex contiguous_, LongIndex strided_</code> |
| <a id="decision-56d329fc378f"></a><code>cutlass::arch::ldsm</code> | <code>fetch_ptr&#91;access_idx&#93;、source_byte_ptr；显式模板 &lt;layout::RowMajor, Policy::LdsmShape::kCount&gt; → 形参 Array&lt;unsigned, MatrixCount&gt; &amp; D, void const* ptr</code> |
| <a id="decision-447d9bfa1e9e"></a><code>cutlass::conv::implicit_gemm_tensor_c_size</code> | <code>ConvOperator、params.problem_size → (params.split_k_mode == SplitKMode::kSerial &amp;&amp; params.grid_tiled_shape.k() &gt; 1) / (params.split_k_mode == SplitKMode::kParallel)</code> |
| <a id="decision-341d4964bed3"></a><code>cutlass::detail::is_major</code> | <code>Stride{}；显式模板 &lt;ModeIndex&gt; → 返回 ::cutlass::detail::is_major&lt;ModeIndex&gt;(Stride{})</code> <br> <code>无显式实参 → 返回 cute::is_constant&lt;1, decltype(cute::front(cute::get&lt;ModeIndex&gt;(cute::remove_pointer_t&lt;Stride&gt;{})))&gt;::value</code> |
| <a id="decision-89d8cade907b"></a><code>cutlass::layout::AffineRank2ColumnMajor</code> | <code>{ stride_factor&#91;0&#93;, stride_factor&#91;0&#93; * stride_factor&#91;1&#93; * extent&#91;0&#93; } → 形参 Stride const &amp;stride = Stride()</code> |
| <a id="decision-b0196d616823"></a><code>cutlass::layout::AffineRank2RowMajor</code> | <code>{ stride_factor&#91;0&#93; * stride_factor&#91;1&#93; * extent&#91;1&#93;, stride_factor&#91;1&#93; } → 形参 Stride const &amp;stride = Stride()</code> |
| <a id="decision-f13d7e5a4bbb"></a><code>cutlass::layout::AffineRankN</code> | <code>{ stride_factor&#91;0&#93;, stride_factor&#91;0&#93; * stride_factor&#91;1&#93; * extent&#91;0&#93; }；显式模板 &lt;2&gt; → 形参 Stride const &amp;stride = Stride()</code> |
| <a id="decision-4b21744fae17"></a><code>cutlass::make_Coord</code> | <code>c、r、s、k → n &lt; problem_size.N / h &lt; problem_size.H / w &lt; problem_size.W / c &lt; problem_size.C / r &lt; problem_size.R / s &lt; problem_size.S / k &lt; problem_size.K / (p &gt;= 0 &amp;&amp; (p % problem_size.stride_h) == 0 &amp;&amp; q &gt;= 0 &amp;&amp; (q % problem_size.stride_w) == 0) / (p &lt; problem_size.P &amp;&amp; q &lt; problem_size.Q)</code> |
| <a id="decision-e7e4d62a0387"></a><code>cutlass::make_Coord</code> | <code>c、t、r、s、k → n &lt; problem_size.N / d &lt; problem_size.D / h &lt; problem_size.H / w &lt; problem_size.W / c &lt; problem_size.C / t &lt; problem_size.T / r &lt; problem_size.R / s &lt; problem_size.S / k &lt; problem_size.K / (z &gt;= 0 &amp;&amp; (z % problem_size.stride_d) == 0 &amp;&amp; p &gt;= 0 &amp;&amp; (p % problem_size.stride_h) == 0 &amp;&amp; q &gt;= 0 &amp;&amp; (q % problem_size.stride_w) == 0) / (z &lt; problem_size.Z &amp;&amp; p &lt; problem_size.P &amp;&amp; q &lt; problem_size.Q)</code> |
| <a id="decision-b2869d09851d"></a><code>cutlass::make_Coord</code> | <code>k、r、s、c → n &lt; problem_size.N / h &lt; problem_size.H / w &lt; problem_size.W / c &lt; problem_size.C / r &lt; problem_size.R / s &lt; problem_size.S / k &lt; problem_size.K / (p &gt;= 0 &amp;&amp; (p % problem_size.stride_h) == 0 &amp;&amp; q &gt;= 0 &amp;&amp; (q % problem_size.stride_w) == 0) / (p &lt; problem_size.P &amp;&amp; q &lt; problem_size.Q)</code> |
| <a id="decision-ff62bd71fcb1"></a><code>cutlass::make_Coord</code> | <code>k、t、r、s、c → n &lt; problem_size.N / d &lt; problem_size.D / h &lt; problem_size.H / w &lt; problem_size.W / c &lt; problem_size.C / t &lt; problem_size.T / r &lt; problem_size.R / s &lt; problem_size.S / k &lt; problem_size.K / (z &gt;= 0 &amp;&amp; (z % problem_size.stride_d) == 0 &amp;&amp; p &gt;= 0 &amp;&amp; (p % problem_size.stride_h) == 0 &amp;&amp; q &gt;= 0 &amp;&amp; (q % problem_size.stride_w) == 0) / (z &lt; problem_size.Z &amp;&amp; p &lt; problem_size.P &amp;&amp; q &lt; problem_size.Q)</code> |
| <a id="decision-a80a2de74cf6"></a><code>cutlass::make_Coord</code> | <code>n、p、q、k → n &lt; problem_size.N / h &lt; problem_size.H / w &lt; problem_size.W / c &lt; problem_size.C / r &lt; problem_size.R / s &lt; problem_size.S / k &lt; problem_size.K / (p &gt;= 0 &amp;&amp; (p % problem_size.stride_h) == 0 &amp;&amp; q &gt;= 0 &amp;&amp; (q % problem_size.stride_w) == 0) / (p &lt; problem_size.P &amp;&amp; q &lt; problem_size.Q)</code> |
| <a id="decision-05ce8b55563e"></a><code>cutlass::make_Coord</code> | <code>n、z、p、q、k → n &lt; problem_size.N / d &lt; problem_size.D / h &lt; problem_size.H / w &lt; problem_size.W / c &lt; problem_size.C / t &lt; problem_size.T / r &lt; problem_size.R / s &lt; problem_size.S / k &lt; problem_size.K / (z &gt;= 0 &amp;&amp; (z % problem_size.stride_d) == 0 &amp;&amp; p &gt;= 0 &amp;&amp; (p % problem_size.stride_h) == 0 &amp;&amp; q &gt;= 0 &amp;&amp; (q % problem_size.stride_w) == 0) / (z &lt; problem_size.Z &amp;&amp; p &lt; problem_size.P &amp;&amp; q &lt; problem_size.Q)</code> |
| <a id="decision-ff81be3a7311"></a><code>detail::GemmGroupedProblemSizeHelper</code> | <code>模板实参：ThreadblockShape, Transposed</code> |
| <a id="decision-a60722e01143"></a><code>detail::TensorForEachHelper</code> | <code>模板实参：Func, Rank, Rank - 1</code> |
| <a id="decision-65dc35bbc89c"></a><code>detail::TensorForEachHelper&lt;Func, Rank, Rank - 1&gt;</code> | <code>func、extent、coord；显式模板 &lt;Func, Rank, Rank - 1&gt; → 形参 Func &amp;func, Coord&lt;Rank&gt; const &amp;extent, Coord&lt;Rank&gt; &amp;coord</code> |
| <a id="decision-976dcf94be11"></a><code>detail::TensorView_WriteRank</code> | <code>out、view、Coord&lt;Layout::kRank&gt;()、0、out.width() → 返回 TensorView_WriteLeastSignificantRank(out, view, start_coord, rank, width) / out</code> |
| <a id="decision-da4f77e425fb"></a><code>elem_less</code> | <code>get&lt;0&gt;(tCcA(_,_,Int&lt;0&gt;{})(i))、shape&lt;0&gt;(sA)</code> <br> <code>get&lt;0&gt;(tCcB(_,_,Int&lt;0&gt;{})(i))、shape&lt;0&gt;(sB)</code> <br> <code>get&lt;1&gt;(tCcA(i,m,0))、shape&lt;1&gt;(sA)</code> <br> <code>get&lt;1&gt;(tCcA(i,m,k_next))、shape&lt;1&gt;(sA) → (k_block &lt; K_BLOCK_MAX-1)</code> <br> <code>get&lt;1&gt;(tCcB(i,n,0))、shape&lt;1&gt;(sB)</code> <br> <code>get&lt;1&gt;(tCcB(i,n,k_next))、shape&lt;1&gt;(sB) → (k_block &lt; K_BLOCK_MAX-1)</code> <br> <code>get&lt;I&gt;(a)、get&lt;I&gt;(b) → (I == tuple_size&lt;TupleA&gt;::value) / (I == tuple_size&lt;TupleB&gt;::value)</code> |
| <a id="decision-36b78b3fa666"></a><code>elem_less</code> | <code>tCcC(i)、shape(sC) → (elem_less(tCcC(i), shape(sC)))</code> <br> <code>tCcD(i)、make_shape(M,N) → (epilogue_op.is_source_needed()) / (elem_less(tCcD(i), make_shape(M,N)))</code> <br> <code>tSFAcSFA_compact(i)、SFA_shape</code> <br> <code>tSFBcSFB_compact(i)、SFB_shape</code> <br> <code>tTR_cC_mn_frg(t)、problem_shape_mnl</code> <br> <code>tTR_cD(i)、problem_shape_mnl → (epilogue_op.is_source_needed()) / i &lt; size(tTR_gC_real) / (elem_less(tTR_cD(i), problem_shape_mnl))</code> <br> <code>tTR_cD(i)、problem_shape_mnl → i &lt; size(tTR_gD_real) / (elem_less(tTR_cD(i), problem_shape_mnl))</code> |
| <a id="decision-7107d060910d"></a><code>elem_less</code> | <code>tTR_cD_mn_frg(t)、problem_shape_mnl</code> <br> <code>thr_tile_SFA(i)、shape(filter_zeros(layout_SFA))</code> <br> <code>thr_tile_SFB(i)、shape(filter_zeros(layout_SFB))</code> <br> <code>〈x〉(i)、problem_shape_mnl → (epilogue_op.is_source_needed()) / (elem_less(〈x〉(i), problem_shape_mnl))；x 取 tTR_cCD、tTR_cD</code> |
| <a id="decision-0518c6c386c1"></a><code>flat_divide</code> | <code>ComposedLayout&lt;A,O,B&gt; const&amp; a、Tiler const&amp; b</code> <br> <code>Layout&lt;LShape,LStride&gt; const&amp; layout、Tiler const&amp; tiler → 返回 result(repeat&lt;R0&gt;(_), repeat&lt;R1&gt;(_))</code> <br> <code>Tensor &amp;&amp; tensor、Tiler const&amp; tiler</code> <br> <code>a.layout_b()、b</code> <br> <code>cD_mn、EpilogueTile{}</code> <br> <code>cD、EpilogueTile{}</code> <br> <code>cD、tile</code> |
| <a id="decision-c00318a6e3ef"></a><code>flat_divide</code> | <code>gBias、tile</code> <br> <code>gC_imag、EpilogueTile{}</code> <br> <code>gC_real、EpilogueTile{}</code> <br> <code>gC、EpilogueTile{}</code> <br> <code>gC、tile</code> <br> <code>gD_imag、EpilogueTile{}</code> <br> <code>gD_real、EpilogueTile{}</code> |
| <a id="decision-77b7c55d546a"></a><code>flat_divide</code> | <code>gD、EpilogueTile{}</code> <br> <code>gD、tile</code> <br> <code>gY_mn、EpilogueTile{}</code> <br> <code>sSFA、EpilogueTile{}</code> <br> <code>sSFB、EpilogueTile{}</code> <br> <code>sX_epi、EpilogueTile{}</code> <br> <code>tAcc_imag、EpilogueTile{}</code> |
| <a id="decision-b11109cd62a4"></a><code>flat_divide</code> | <code>tAcc_real、EpilogueTile{}</code> <br> <code>tAcc、EpilogueTile{}</code> <br> <code>tCrA_、mma_tile_shape_A</code> <br> <code>tCrB_、mma_tile_shape_B</code> <br> <code>tDeltaA、EpilogueTile{}</code> <br> <code>tD、EpilogueTile{}</code> <br> <code>tInter、EpilogueTile{}</code> |
| <a id="decision-11b4b63db20e"></a><code>flat_divide</code> | <code>tIntra、EpilogueTile{}</code> <br> <code>tensor.layout()、tiler</code> |
| <a id="decision-721b4df6228d"></a><code>get_cublas_gemm_algo</code> | <code>op_desc.tile_description.threadblock_shape.m()、op_desc.tile_description.threadblock_shape.n()、op_desc.tile_description.threadblock_shape.k()、opcode_class → (options.library.algorithm_mode)；形参 int cta_m, int cta_n, int cta_k, library::OpcodeClassID opcode_class</code> |
| <a id="decision-efb6eb412cd9"></a><code>get_cutlass_status</code> | <code>cudnnSetConvolutionNdDescriptor( conv_desc, op_desc.conv_dim, padding.data(), stride.data(), dilation.data(), conv_mode, compute_type ) → 形参 cudnnStatus_t cudnn_status</code> <br> <code>cudnnSetFilter4dDescriptor( filter_desc, data_type_filter, layout_filter, configuration.problem_size.K, configuration.problem_size.C / configuration.problem_size.groups, configuration.problem_size.R, configuration.problem_size.S ) → 形参 cudnnStatus_t cudnn_status</code> |
| <a id="decision-fe5863eda169"></a><code>get_cutlass_status</code> | <code>cudnnSetFilterNdDescriptor( filter_desc, data_type_filter, layout_filter, op_desc.conv_dim + 2, filter_extent.data() ) → 形参 cudnnStatus_t cudnn_status</code> <br> <code>cudnnSetTensor4dDescriptor( activation_desc, layout_activation, data_type_activation, configuration.problem_size.N, configuration.problem_size.C, configuration.problem_size.H, configuration.problem_size.W ) → 形参 cudnnStatus_t cudnn_status</code> |
| <a id="decision-7440569ebcc7"></a><code>get_cutlass_status</code> | <code>cudnnSetTensor4dDescriptor( output_desc, layout_output, data_type_output, configuration.problem_size.N, configuration.problem_size.K, configuration.problem_size.P, configuration.problem_size.Q ) → 形参 cudnnStatus_t cudnn_status</code> <br> <code>cudnnSetTensorNdDescriptor( activation_desc, data_type_activation, op_desc.conv_dim + 2, activation_extent.data(), activation_stride.data() ) → 形参 cudnnStatus_t cudnn_status</code> |
| <a id="decision-1d5dabe3976b"></a><code>get_cutlass_status</code> | <code>cudnnSetTensorNdDescriptor( output_desc, data_type_output, op_desc.conv_dim + 2, output_extent.data(), output_stride.data() ) → 形参 cudnnStatus_t cudnn_status</code> |
| <a id="decision-ec15ce3fe0ea"></a><code>layout::TensorCxRSKx</code> | <code>模板实参：32</code> <br> <code>模板实参：64</code> |
| <a id="decision-a5e3898e2a1d"></a><code>layout::TensorNCxHWx</code> | <code>模板实参：32</code> <br> <code>模板实参：64</code> |
| <a id="decision-960f1009e3c5"></a><code>layout::TensorOpMultiplicand</code> | <code>模板实参：1, 1024</code> <br> <code>模板实参：1, 256</code> <br> <code>模板实参：1, 512</code> <br> <code>模板实参：16, 32</code> <br> <code>模板实参：16, 64</code> <br> <code>模板实参：32, 16</code> <br> <code>模板实参：32, 32</code> |
| <a id="decision-580eeee5d083"></a><code>layout::TensorOpMultiplicand</code> | <code>模板实参：4, 128</code> <br> <code>模板实参：4, 256</code> <br> <code>模板实参：4, 64</code> <br> <code>模板实参：8, 128</code> <br> <code>模板实参：8, 32</code> <br> <code>模板实参：8, 64</code> |
| <a id="decision-d4ec7045416d"></a><code>layout::TensorOpMultiplicandCongruous</code> | <code>模板实参：128, 4</code> <br> <code>模板实参：32, 32</code> <br> <code>模板实参：64, 16</code> |
| <a id="decision-89b8001e8d7d"></a><code>layout::TensorOpMultiplicandCrosswise</code> | <code>模板实参：128, 4</code> |
| <a id="decision-f6b76d78390f"></a><code>layout::VoltaTensorOpMultiplicandCongruous</code> | <code>模板实参：16</code> |
| <a id="decision-8caffd1d4dbe"></a><code>layout::VoltaTensorOpMultiplicandCrosswise</code> | <code>模板实参：16, 32</code> |
| <a id="decision-f4e889d8dcea"></a><code>left_inverse</code> | <code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> <br> <code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,Layout&gt; const&amp; layout</code> <br> <code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> <br> <code>Swizzle&lt;B,M,S&gt; const&amp; sw</code> <br> <code>layout.layout_a()</code> <br> <code>layout.layout_b()</code> <br> <code>layout.offset()</code> |
| <a id="decision-26347e7b76ad"></a><code>left_inverse</code> | <code>〈x〉() → (is_constant&lt;0, Offset&gt;::value)；x 取 layout.layout_a、layout.layout_b、layout.offset</code> |
| <a id="decision-8e82c1cad92d"></a><code>make_gemm_real_canonical_layouts&lt;</code> | <code>manifest；显式模板 &lt; double, double, double, double, double &gt; → 形参 Manifest &amp;manifest</code> <br> <code>manifest；显式模板 &lt; double, double, void, double, double, double &gt; → 形参 Manifest &amp;manifest</code> |
| <a id="decision-3cdb3b374222"></a><code>make_identity_tensor</code> | <code>Shape const&amp; shape</code> <br> <code>linear_shapes</code> <br> <code>mSFA_mkl.shape()</code> <br> <code>mSFB_nkl.shape()</code> <br> <code>make_shape(M,N)</code> <br> <code>make_shape(size&lt;0&gt;(gD),size&lt;1&gt;(gD))</code> <br> <code>make_shape(unwrap(shape&lt;0&gt;(gD)), unwrap(shape&lt;1&gt;(gD)))</code> |
| <a id="decision-c8e798d007b7"></a><code>make_identity_tensor</code> | <code>problem_shape_mnl</code> <br> <code>select&lt;0,1&gt;(tile_mnk)</code> <br> <code>select&lt;0,2&gt;(tile_mnk)</code> <br> <code>select&lt;1,2&gt;(tile_mnk)</code> <br> <code>shape(layoutSFA)</code> <br> <code>shape(layoutSFB)</code> <br> <code>shape(mainloop_params.layout_SFA)</code> |
| <a id="decision-a03b7882bc04"></a><code>make_identity_tensor</code> | <code>shape(mainloop_params.layout_SFB)</code> <br> <code>shape(sA)</code> <br> <code>shape(sB)</code> <br> <code>shape(sC)</code> <br> <code>shape(tAcc_epi)</code> <br> <code>shape_MN</code> <br> <code>take&lt;0,2&gt;(cta_tile_mnk)</code> |
| <a id="decision-bff9214d15af"></a><code>make_identity_tensor</code> | <code>tile_mn</code> |
| <a id="decision-cd28bfc92e1c"></a><code>make_layout</code> | <code>unwrap(transform(iseq, &#91;&amp;&#93;(auto i) { return shape&lt;i&gt;(flat_layout); }))、unwrap(transform(iseq, &#91;&amp;&#93;(auto i) { return get&lt;i&gt;(rstride); })) → (iseq.size() == 0)</code> <br> <code>unwrap(transform(iseq, &#91;&amp;&#93;(auto i) { return shape&lt;i&gt;(flat_layout); }))、unwrap(transform(iseq, &#91;&amp;&#93;(auto i) { return signum(stride&lt;i&gt;(flat_layout)) * get&lt;i&gt;(rstride); })) → (iseq.size() == 0)</code> |
| <a id="decision-220d4628d24f"></a><code>make_layout_like</code> | <code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> <br> <code>layout</code> |
| <a id="decision-5c222fe8608d"></a><code>make_tensor</code> | <code>sSFA_.data()、make_layout( make_shape(get&lt;0&gt;(sSFA_.shape()), get&lt;1&gt;(CtaShape_MNK{}), get&lt;1&gt;(sSFA_.shape()), get&lt;2&gt;(sSFA_.shape())), make_stride(get&lt;0&gt;(sSFA_.stride()), _0{}, get&lt;1&gt;(sSFA_.stride()), get&lt;2&gt;(sSFA_.stride())) )</code> <br> <code>sSFB_.data()、make_layout( make_shape(get&lt;0&gt;(CtaShape_MNK{}), get&lt;0&gt;(sSFB_.shape()), get&lt;1&gt;(sSFB_.shape()), get&lt;2&gt;(sSFB_.shape())), make_stride(_0{}, get&lt;0&gt;(sSFB_.stride()), get&lt;1&gt;(sSFB_.stride()), get&lt;2&gt;(sSFB_.stride())) )</code> |
| <a id="decision-9dbf5a013652"></a><code>make_tma_copy</code> | <code>CopyOp const&amp; copy_op、Tensor&lt;GEngine,GLayout&gt; const&amp; gtensor、SLayout const&amp; slayout → 返回 make_tma_copy(copy_op, gtensor, slayout, product_each(shape(slayout)), Int&lt;1&gt;{})</code> <br> <code>copy_op、gtensor、slayout、product_each(shape(slayout))、Int&lt;1&gt;{}</code> |
| <a id="decision-c966df449c56"></a><code>num_gemm_k_filter_r</code> | <code>r → 返回 ((R - r + stride_h - 1) / stride_h)</code> |
| <a id="decision-43923af118ee"></a><code>num_gemm_k_filter_s</code> | <code>s → 返回 ((S - s + stride_w - 1) / stride_w)</code> |
| <a id="decision-2aa7b026935c"></a><code>right_inverse</code> | <code>ComposedLayout&lt;A,O,B&gt; const&amp; layout</code> <br> <code>ComposedLayout&lt;Swizzle&lt;B,M,S&gt;,Offset,Layout&gt; const&amp; layout</code> <br> <code>Layout&lt;Shape,Stride&gt; const&amp; layout</code> <br> <code>Swizzle&lt;B,M,S&gt; const&amp; sw</code> <br> <code>filter_layout</code> <br> <code>get_nonswizzle_portion(a.layout())</code> <br> <code>get_nonswizzle_portion(b.layout())</code> |
| <a id="decision-736c1a7a8d64"></a><code>right_inverse</code> | <code>get_nonswizzle_portion(layout&lt;0&gt;(stensor))</code> <br> <code>get_nonswizzle_portion(slayout)</code> <br> <code>layout.layout_a()</code> <br> <code>layout.layout_b()</code> <br> <code>layout.offset()</code> <br> <code>layoutA_TV</code> <br> <code>layoutB_TV</code> |
| <a id="decision-e91e8648b77c"></a><code>right_inverse</code> | <code>layoutC_TV</code> <br> <code>make_layout(layout, complement(layout))</code> <br> <code>make_layout(thr_layout_vmnk_, complement(thr_layout_vmnk_))</code> <br> <code>thr_layout_vmnk_</code> <br> <code>〈x〉() → (is_constant&lt;0, Offset&gt;::value)；x 取 layout.layout_a、layout.layout_b、layout.offset</code> |
| <a id="decision-4f11a112c473"></a><code>tensor</code> | <code>i → i &lt; cute::size(tensor)</code> |
| <a id="decision-c6e7f412093d"></a><code>tensor_A.at</code> | <code>cutlass::make_Coord(n, h, w, g) → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c() / r &lt; tensor_B.extent().h() / s &lt; tensor_B.extent().w() / (h &lt; tensor_A.extent().h() &amp;&amp; h &gt;= 0 &amp;&amp; w &lt; tensor_A.extent().w() &amp;&amp; w &gt;= 0)；返回 idx&#91;dim&#93;</code> |
| <a id="decision-748e3f685dcf"></a><code>tensor_C.at</code> | <code>cutlass::make_Coord(n, p, q, g) → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c()；返回 idx&#91;dim&#93;</code> |
| <a id="decision-8251139a79be"></a><code>tensor_D.at</code> | <code>cutlass::make_Coord(n, p, q, g) → n &lt; tensor_C.extent().n() / p &lt; tensor_C.extent().h() / q &lt; tensor_C.extent().w() / g &lt; tensor_C.extent().c()；返回 idx&#91;dim&#93;</code> |
| <a id="decision-789e068b28fa"></a><code>tensor_tokens.at</code> | <code>1 → (arg-&gt;description-&gt;type) / (cmdline.check_cmd_line_flag(alias.c_str())) / (!tensor_tokens.empty()) / (tensor_tokens.size() &gt; 1)</code> <br> <code>i → (arg-&gt;description-&gt;type) / (cmdline.check_cmd_line_flag(alias.c_str())) / (!tensor_tokens.empty()) / i &lt; tensor_tokens.size()</code> |
| <a id="decision-27c20adc0fdc"></a><code>threadblock::GemmIdentityThreadblockSwizzle</code> | <code>模板实参：N</code> |
| <a id="decision-e6795359d18c"></a><code>tiled_divide</code> | <code>*this、make_tile(layouts...)</code> <br> <code>*this、other</code> <br> <code>ComposedLayout&lt;A,O,B&gt; const&amp; a、Tiler const&amp; b</code> <br> <code>D、TileShape{}</code> <br> <code>Layout&lt;LShape,LStride&gt; const&amp; layout、Tiler const&amp; tiler</code> <br> <code>Tensor &amp;&amp; tensor、Tiler const&amp; tiler</code> <br> <code>a.layout_b()、b</code> |
| <a id="decision-f92e437b2089"></a><code>tiled_divide</code> | <code>mn_tiled、product_each(shape&lt;0&gt;(mma_tile_shape))</code> <br> <code>tensor.layout()、tiler</code> |

固定源码示例。[layout_composed.hpp L484-L485](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout_composed.hpp#L484-L485) · [tensor_impl.hpp L961-L962](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/tensor_impl.hpp#L961-L962)

<a id="decide-operations"></a>

### 通信端点、请求与连接

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-5d841e4c413c"></a><code>cudaFreeHost</code> | <code>cudaFreeHost(rec_data) → (dynamic_tokens &amp;&amp; recv_expert_counter_tensor != nullptr) ∧ (rec_data) → main</code> <br> <code>cudaFreeHost(recv_counter_data) → (disable_max_tokens &amp;&amp; handle_local_tensors&#91;0&#93; != nullptr) → main</code> |

固定源码示例。[ep_bench.cu L2275](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/ep_bench.cu#L2275) · [ep_test.cu L926](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/ep_test.cu#L926)

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-0691a85eda33"></a><code>CHECK_TORCH_TENSOR_DTYPE</code> | <code>CHECK_TORCH_TENSOR_DTYPE(〈x〉, torch::kBFloat16) → → 返回状态交由调用者检查；x 取 K、Q、V</code> <br> <code>CHECK_TORCH_TENSOR_DTYPE(〈x〉, torch::kHalf) → → 返回状态交由调用者检查；x 取 K、Q、V</code> |
| <a id="decision-b2091b4761dd"></a><code>FLASHINFER_CUBLAS_CHECK</code> | <code>FLASHINFER_CUBLAS_CHECK(cublasLtMatmulDescCreate(&amp;raw_descriptor, compute_type, scale_type)) → → 返回状态交由调用者检查</code> |
| <a id="decision-b62d9d92660c"></a><code>FLASHINFER_WARN</code> | <code>FLASHINFER_WARN("For Llama routing method, nGroup/topkGroup is ignored, got ", nGroup, "/", topkGroup) → (routingMethodType == RoutingMethodType::DeepSeekV3 &amp;&amp; nGroup &lt;= 1) / (routingMethodType == RoutingMethodType::MiniMax2) / (routingMethodType == RoutingMethodType::DeepSeekV3) / (routingMethodType == RoutingMethodType::Llama4) / (nGroup &gt; 0 &#124;&#124; topkGroup &gt; 0)</code> |
| <a id="decision-0b34a272407b"></a><code>Gemm2::Runner</code> | <code>Runner(dtypeAct, dtypeWeights, btg::Dtype::Bfloat16, useDeepSeekFp8, tileTokensDim, useShuffledMatrix, weightLayout, usePerTokenScalingGemm2, usePerChannelScalingGemm2)</code> |
| <a id="decision-c13f0477cf32"></a><code>KU_ASSERT</code> | <code>KU_ASSERT(strides.size() == (uint32_t)dim-1 &amp;&amp; box_size.size() == (uint32_t)dim &amp;&amp; element_strides.size() == (uint32_t)dim)</code> |
| <a id="decision-b9e106870ca3"></a><code>PermuteGemm1::Runner</code> | <code>Runner( dtypeAct, dtypeWeights, usePerTokenScalingGemm2 ? btg::Dtype::Bfloat16 : dtypeAct, useDeepSeekFp8, tileTokensDim, activationType, useShuffledMatrix, weightLayout, gemm1BiasType, usePerTokenScalingGemm1, usePerChannelScalingGemm1)</code> |
| <a id="decision-a6670b037d48"></a><code>alloc_tensor</code> | <code>alloc_tensor(tvm::ffi::Shape(po_shape), partial_o.dtype(), partial_o.device())</code> <br> <code>alloc_tensor(tvm::ffi::Shape(ss_shape), softmax_stats.dtype(), softmax_stats.device())</code> <br> <code>alloc_tensor({1}, dl_int32, hidden_states.device()) → → num_non_exiting_ctas</code> <br> <code>alloc_tensor({1}, dl_int32, hidden_states.device()) → → total_num_padded_tokens</code> <br> <code>alloc_tensor({2 * args-&gt;intermediate_size / 128, max_num_padded_tokens_gemm1}, dl_float32, hidden_states.device())</code> |
| <a id="decision-c48441320198"></a><code>alloc_tensor</code> | <code>alloc_tensor({args-&gt;intermediate_size / 128, max_num_padded_tokens_gemm1}, dl_float32, hidden_states.device())</code> <br> <code>alloc_tensor({args-&gt;intermediate_size / 128, max_num_padded_tokens_gemm1}, dl_float32, hidden_states.device()) → (quantization_type == Fp8QuantizationType::DeepSeekFp8)</code> <br> <code>alloc_tensor({args-&gt;num_experts}, dl_int32, hidden_states.device()) → → num_tokens_per_expert</code> <br> <code>alloc_tensor({args-&gt;num_tokens * args-&gt;top_k}, dl_int32, hidden_states.device())</code> |
| <a id="decision-82244fd9955a"></a><code>alloc_tensor</code> | <code>alloc_tensor({args-&gt;num_tokens, args-&gt;hidden_size}, dl_bfloat16, hidden_states.device()) → (args-&gt;output == nullptr)</code> <br> <code>alloc_tensor({args-&gt;num_tokens, args-&gt;top_k}, ew_dtype, hidden_states.device()) → (!has_precomputed_weights)</code> <br> <code>alloc_tensor({args-&gt;num_tokens, args-&gt;top_k}, ew_dtype, hidden_states.device()) → (has_precomputed_weights)</code> <br> <code>alloc_tensor({args-&gt;num_tokens, args-&gt;top_k}, 〈x〉, hidden_states.device())；x 取 dl_int32、expert_weights_dtype</code> |
| <a id="decision-0e3eb649d215"></a><code>alloc_tensor</code> | <code>alloc_tensor({max_num_ctas}, dl_int32, hidden_states.device()) → → 〈x〉；x 取 cta_idx_xy_to_batch_idx、cta_idx_xy_to_mn_limit</code> <br> <code>alloc_tensor({max_num_padded_tokens, args-&gt;intermediate_size}, dl_bfloat16, hidden_states.device()) → → 〈x〉；x 取 activation_output、gemm1_output</code> <br> <code>alloc_tensor({max_num_padded_tokens_gemm1, 2 * args-&gt;intermediate_size}, dl_uint8, hidden_states.device()) → → gemm1_output</code> |
| <a id="decision-2096b25c9a75"></a><code>alloc_tensor</code> | <code>alloc_tensor({max_num_padded_tokens_gemm1, args-&gt;intermediate_size}, dl_bfloat16, hidden_states.device()) → (!per_token_scales.has_value()) → gemm1_output</code> <br> <code>alloc_tensor({max_num_padded_tokens_gemm1, args-&gt;intermediate_size}, dl_uint8, hidden_states.device()) → (quantization_type == Fp8QuantizationType::DeepSeekFp8) → activation_output</code> <br> <code>alloc_tensor({max_num_padded_tokens_gemm1, args-&gt;intermediate_size}, dl_uint8, hidden_states.device()) → → activation_output</code> |
| <a id="decision-602b67089aa2"></a><code>alloc_tensor</code> | <code>alloc_tensor({max_num_padded_tokens_gemm1, gemm1_output_hidden}, dl_uint8, hidden_states.device()) → (!per_token_scales.has_value()) → activation_output</code> <br> <code>alloc_tensor({max_num_padded_tokens_gemm1, gemm1_output_hidden}, mDtypeAct == btg::Dtype::Bfloat16 ? dl_bfloat16 : dl_uint8, hidden_states.device()) → (!per_token_scales.has_value()) → gemm1_output</code> |
| <a id="decision-40bfb75acb79"></a><code>alloc_tensor</code> | <code>alloc_tensor({max_num_padded_tokens_gemm1, gemm1_output_hidden}, 〈x〉, hidden_states.device()) → → gemm1_output；x 取 dl_bfloat16、dl_uint8</code> <br> <code>alloc_tensor({max_num_padded_tokens_gemm1}, dl_float32, hidden_states.device()) → (!per_token_scales.has_value())</code> <br> <code>alloc_tensor({max_num_padded_tokens}, dl_int32, hidden_states.device())</code> <br> <code>alloc_tensor({max_num_padded_tokens}, dl_int32, hidden_states.device()) → (gemm1_bias_type == batchedGemm::gemm::BiasType::Mn)</code> |
| <a id="decision-a7f69dc350b6"></a><code>alloc_tensor</code> | <code>alloc_tensor({sf_size}, dl_uint8, hidden_states.device()) → (mDtypeAct == btg::Dtype::E2m1 &#124;&#124; mDtypeAct == btg::Dtype::MxE4m3) → gemm1_output_scale</code> <br> <code>alloc_tensor({sf_size}, dl_uint8, hidden_states.device()) → (quantization_type == Fp8QuantizationType::DeepSeekFp8) / (quantization_type == Fp8QuantizationType::MxFp8) → gemm1_output_scale</code> |
| <a id="decision-02aee7f1f3d5"></a><code>alloc_tensor</code> | <code>alloc_tensor({size_of_expert_count_histogram}, dl_int32, // 256 is the max number of threads per block // and max number of experts hidden_states.device()) → → expert_count_histogram</code> <br> <code>alloc_tensor({size_of_expert_count_histogram}, dl_int32, hidden_states.device())</code> <br> <code>alloc_tensor({〈x〉, args-&gt;hidden_size}, dl_bfloat16, hidden_states.device()) → → gemm2_output；x 取 max_num_padded_tokens、max_num_padded_tokens_gemm2</code> |
| <a id="decision-594b948446c6"></a><code>buf.dtype</code> | <code>buf.dtype != datatype → ¬(isinstance(scalar, (int, float))) ∧ ¬(isinstance(scalar, _np.ndarray)) ∧ ¬(datatype is None) → 决定真/假分支</code> |
| <a id="decision-afb630a6ecb9"></a><code>check_optional_per_expert_float_tensor</code> | <code>check_optional_per_expert_float_tensor(〈x〉, "〈x〉")；x 取 gemm1_alpha、gemm1_beta、gemm1_clamp_limit</code> |
| <a id="decision-2cff164a638f"></a><code>cuTensorMapEncodeTiled</code> | <code>cuTensorMapEncodeTiled(&amp;tensorMap, dataType, 4, const_cast&lt;void*&gt;(addr), globalDims, globalStrides, boxDims, elemStrides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)</code> |
| <a id="decision-967beac8ec28"></a><code>cublasGemmEx</code> | <code>cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &amp;alpha, (half *)d_b, CUDA_R_16F, N, (half *)d_a, CUDA_R_16F, K, &amp;beta, (half *)d_c_ref, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)</code> |
| <a id="decision-7b8c0c5edebf"></a><code>flashinfer::TrtllmGenGemmRunner</code> | <code>TrtllmGenGemmRunner(flashinfer::TrtllmGenGemmRunnerOptions{ .eltType = input_dtype, .outputType = output_dtype, .transposeMmaOutput = true, .sfLayoutB = use_8x4_sf_layout ? gemm::trtllm::gen::SfLayout::R8c4 : gemm::trtllm::gen::SfLayout::R128c4, .layoutA = gemm::gemm::MatrixLayout::MajorK, // currently only support major k layout }) → → runner</code> |
| <a id="decision-8d8c3209d8b0"></a><code>flashinfer::TrtllmLowLatencyGemmRunner</code> | <code>TrtllmLowLatencyGemmRunner(flashinfer::TrtllmLowLatencyGemmRunnerOptions{ .eltType = gemm::trtllm::gen::Dtype::E4m3, .outputType = gemm::trtllm::gen::Dtype::Bfloat16, })</code> |
| <a id="decision-6ba6afcd057e"></a><code>float_tensor.data_ptr</code> | <code>data_ptr() → ti &lt; static_cast&lt;size_t&gt;(data_shape&#91;0&#93;) / group &lt; groups_per_hidden_dim</code> |
| <a id="decision-e4ad36c9e2f2"></a><code>fp8_tensor.data_ptr</code> | <code>data_ptr() → ti &lt; static_cast&lt;size_t&gt;(data_shape&#91;0&#93;) / group &lt; groups_per_hidden_dim</code> |
| <a id="decision-9a4227d3bb20"></a><code>gamma.dtype</code> | <code>dtype() → → 返回状态交由调用者检查</code> |
| <a id="decision-1a53102051b5"></a><code>gemm1_lora_delta.has_value</code> | <code>has_value() → (gemm1_lora_delta.has_value() &amp;&amp; quantization_type != Fp8QuantizationType::MxFp8)</code> |
| <a id="decision-370a4018cbc0"></a><code>gemm1_weights_scale.dtype</code> | <code>dtype() → (quantization_type == Fp8QuantizationType::DeepSeekFp8) / (quantization_type == Fp8QuantizationType::MxFp8) → 返回状态交由调用者检查</code> <br> <code>dtype() → (quantization_type == Fp8QuantizationType::DeepSeekFp8) → 返回状态交由调用者检查</code> |
| <a id="decision-3ebb42f7997d"></a><code>gemm1_weights_scale.size</code> | <code>size(〈x〉) → (quantization_type == Fp8QuantizationType::DeepSeekFp8) → 返回状态交由调用者检查；x 取 0、1、2</code> |
| <a id="decision-14f2c956aa82"></a><code>gemm2_weights_scale.dtype</code> | <code>dtype() → (quantization_type == Fp8QuantizationType::DeepSeekFp8) / (quantization_type == Fp8QuantizationType::MxFp8) → 返回状态交由调用者检查</code> <br> <code>dtype() → (quantization_type == Fp8QuantizationType::DeepSeekFp8) → 返回状态交由调用者检查</code> |
| <a id="decision-ddb6d36f1397"></a><code>gemm2_weights_scale.size</code> | <code>size(〈x〉) → (quantization_type == Fp8QuantizationType::DeepSeekFp8) → 返回状态交由调用者检查；x 取 0、1、2</code> |
| <a id="decision-5ba815ef91dc"></a><code>gemm::gemm::GemmInterface</code> | <code>GemmInterface() → (mOptions.eltType == gemm::trtllm::gen::Dtype::E4m3)</code> |
| <a id="decision-cc5af3cb2cd8"></a><code>kvScaleTensor.has_value</code> | <code>has_value() → else of (MLA_WRAPPER)</code> |
| <a id="decision-76c27d8fccdd"></a><code>kvScaleTensor.value</code> | <code>data_ptr() → else of (MLA_WRAPPER)</code> <br> <code>value() → else of (MLA_WRAPPER)</code> |
| <a id="decision-da9f45e9e97d"></a><code>make_tma_2d_desc</code> | <code>make_tma_2d_desc(l1_acts, hidden, config.num_ring_tokens, config.block_k, config.load_block_m, static_cast&lt;int&gt;(l1_acts.stride(-2)), config.swizzle_acts_mode) → → tensor_map_l1_acts</code> <br> <code>make_tma_2d_desc(l1_weights, hidden, num_experts_per_rank * intermediate_hidden * 2, config.block_k, config.load_block_n, static_cast&lt;int&gt;(l1_weights.stride(-2)), config.swizzle_weights_mode) → → tensor_map_l1_weights</code> |
| <a id="decision-b88a65525f93"></a><code>make_tma_2d_desc</code> | <code>make_tma_2d_desc(l2_acts, intermediate_hidden, config.num_ring_tokens, config.block_k, config.load_block_m, static_cast&lt;int&gt;(l2_acts.stride(-2)), config.swizzle_acts_mode) → → tensor_map_l2_acts</code> <br> <code>make_tma_2d_desc(l2_acts, intermediate_hidden, config.num_ring_tokens, config.block_n / 2, config.store_block_m, static_cast&lt;int&gt;(l2_acts.stride(-2)), config.swizzle_acts_mode / 2) → → tensor_map_l1_output</code> |
| <a id="decision-b6f3b4c23c18"></a><code>make_tma_2d_desc</code> | <code>make_tma_2d_desc(l2_weights, intermediate_hidden, num_experts_per_rank * hidden, config.block_k, config.load_block_n, static_cast&lt;int&gt;(l2_weights.stride(-2)), config.swizzle_weights_mode) → → tensor_map_l2_weights</code> |
| <a id="decision-80a75897f33d"></a><code>make_tma_a_desc</code> | <code>make_tma_a_desc(cute::UMMA::Major::MN, a, m, sum_k, config.storage_config.load_block_m, config.layout.block_k, static_cast&lt;int&gt;(a.stride(0)), 1, config.storage_config.swizzle_a_mode) → → tensor_map_a</code> <br> <code>make_tma_a_desc(major_a, a, m, k, config.storage_config.load_block_m, config.layout.block_k, static_cast&lt;int&gt;(a.stride(get_non_contiguous_dim(major_a))), 〈x〉, config.storage_config.swizzle_a_mode) → → tensor_map_a；x 取 1、num_groups</code> |
| <a id="decision-91ff96c1379f"></a><code>make_tma_b_desc</code> | <code>make_tma_b_desc(cute::UMMA::Major::MN, b, n, sum_k, config.storage_config.load_block_n, config.layout.block_k, static_cast&lt;int&gt;(b.stride(0)), 1, config.storage_config.swizzle_b_mode) → → tensor_map_b</code> <br> <code>make_tma_b_desc(major_b, b, n, k, config.storage_config.load_block_n, config.layout.block_k, static_cast&lt;int&gt;(b.stride(get_non_contiguous_dim(major_b))), 〈x〉, config.storage_config.swizzle_b_mode) → → tensor_map_b；x 取 1、num_groups</code> |
| <a id="decision-ef76b8cc4bb6"></a><code>make_tma_cd_desc</code> | <code>make_tma_cd_desc(d, m, n, config.storage_config.store_block_m, config.storage_config.store_block_n, static_cast&lt;int&gt;(d.stride(-2)), 1, 0) → → tensor_map_cd</code> <br> <code>make_tma_cd_desc(d, m, n, config.storage_config.store_block_m, config.storage_config.store_block_n, static_cast&lt;int&gt;(d.stride(-2)), 〈x〉, config.storage_config.swizzle_cd_mode) → → tensor_map_cd；x 取 1、num_groups</code> |
| <a id="decision-0ed9e6972c2a"></a><code>make_tma_cd_desc</code> | <code>make_tma_cd_desc(d, m, n, config.storage_config.store_block_m, config.storage_config.store_block_n, static_cast&lt;int&gt;(d.stride(1)), num_groups, config.storage_config.swizzle_cd_mode) → → tensor_map_cd</code> |
| <a id="decision-0c71756ede25"></a><code>np_dtype.name</code> | <code>np_dtype.name == 'bfloat16' → 决定真/假分支</code> |
| <a id="decision-1dfef6e72ff8"></a><code>qScaleTensor.has_value</code> | <code>has_value() → else of (MLA_WRAPPER)</code> |
| <a id="decision-d7d207197815"></a><code>qScaleTensor.value</code> | <code>data_ptr() → else of (MLA_WRAPPER)</code> <br> <code>value() → else of (MLA_WRAPPER)</code> |
| <a id="decision-7ef4b4e38b21"></a><code>r.dtype</code> | <code>r.dtype != s.dtype → r is not None → 决定真/假分支</code> |
| <a id="decision-44ef8d26529b"></a><code>runGemm</code> | <code>runGemm(input, weight, output, scales_a, scales_b) → (name == "run_gemm")</code> |
| <a id="decision-2ebdfa255fa2"></a><code>s.dtype</code> | <code>s.dtype != r.dtype → r is not None → 决定真/假分支</code> <br> <code>s.dtype != r.dtype → s is not None → 决定真/假分支</code> <br> <code>s.dtype != r.dtype → 决定真/假分支</code> |
| <a id="decision-45c1ee192986"></a><code>scale_tensor.data_ptr</code> | <code>data_ptr() → ti &lt; static_cast&lt;size_t&gt;(data_shape&#91;0&#93;) / group &lt; groups_per_hidden_dim</code> |
| <a id="decision-b2e4993bb4de"></a><code>self._datatype</code> | <code>self._datatype not in _dtype_to_numpy → 决定真/假分支</code> |
| <a id="decision-216799b8ac0d"></a><code>skip_softmax_threshold_scale_factor.value_or</code> | <code>value_or(0.0f)</code> |
| <a id="decision-53dd7869a364"></a><code>tensor</code> | <code>tensor is not None and tensor.device != input.device → (tensor, name) ∈ ((residual_in, 'residual_in'), (gamma, 'gamma'), (output, 'output'), (residual_out, 'residual_out'), (quant_out, 'quant_out'), (scale_out, 'scale_out')) → 决定真/假分支</code> |
| <a id="decision-acbb4700ad33"></a><code>tensorrt_llm::common::getEnvNVFP44Over6E4M3Use256</code> | <code>getEnvNVFP44Over6E4M3Use256() → (args.mDtypeElt == btg::Dtype::E4m3 &amp;&amp; args.mUseDeepSeekFp8) / (mUsePerTokenScalingGemm2) / (tensorrt_llm::common::getEnvNVFP4Use4Over6() &amp;&amp; tensorrt_llm::common::getEnvNVFP44Over6E4M3Use256())</code> |
| <a id="decision-b049c8d46077"></a><code>tensorrt_llm::common::getEnvNVFP4Use4Over6</code> | <code>getEnvNVFP4Use4Over6() → (args.mDtypeElt == btg::Dtype::E4m3 &amp;&amp; args.mUseDeepSeekFp8) / (mUsePerTokenScalingGemm2) / (tensorrt_llm::common::getEnvNVFP4Use4Over6() &amp;&amp; tensorrt_llm::common::getEnvNVFP44Over6E4M3Use256())</code> |
| <a id="decision-b33ee16d32cf"></a><code>tensorrt_llm::computeSwizzledLayoutSFSize</code> | <code>computeSwizzledLayoutSFSize( max_num_padded_tokens_gemm1, args-&gt;intermediate_size / sf_vec_size) → (mDtypeAct == btg::Dtype::E2m1 &#124;&#124; mDtypeAct == btg::Dtype::MxE4m3) → sf_size</code> <br> <code>computeSwizzledLayoutSFSize(max_num_padded_tokens_gemm1, args-&gt;intermediate_size / 32) → (quantization_type == Fp8QuantizationType::DeepSeekFp8) / (quantization_type == Fp8QuantizationType::MxFp8) → sf_size</code> |
| <a id="decision-428ce1f4edbd"></a><code>torch.cuda.graphs.graph_pool_handle</code> | <code>torch.cuda.graphs.graph_pool_handle() → (device, dtype) != (cache.device, cache.dtype) or batch_size &gt; cache.max_batch_size or max_seqlen &gt; cache.max_seqlen → cache.mempool</code> |
| <a id="decision-c1afd69dad93"></a><code>torch.cuda.nvtx.range</code> | <code>torch.cuda.nvtx.range(f'fused_add_rmsnorm batch_size={batch_size}, hidden_size={hidden_size}, dtype={dtype_str}') → main.fn</code> |
| <a id="decision-f193ee6c506f"></a><code>torch::TensorOptions</code> | <code>dtype(torch::kFloat32)</code> <br> <code>dtype(torch::kInt)</code> <br> <code>dtype(torch::kInt64)</code> <br> <code>dtype(with_sf ? torch::kFloat8_e4m3fn : torch::kBFloat16)</code> |
| <a id="decision-030e166dc258"></a><code>torch_dtype</code> | <code>torch_dtype in _unsupported_dtypes → 决定真/假分支</code> |
| <a id="decision-c3800e707f80"></a><code>validateFp8BlockScaleGemm1ActivationParams</code> | <code>validateFp8BlockScaleGemm1ActivationParams(gemm1_alpha, gemm1_beta, gemm1_clamp_limit, quantization_type, activation_type)</code> |
| <a id="decision-e0e4b8a5a1b4"></a><code>x.is_cuda</code> | <code>x.is_cuda and weight.is_cuda and (bias is None or bias.is_cuda) and dtype_eligible → 决定真/假分支</code> |

固定源码示例。[tvm_ffi_utils.h L356-L358](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/tvm_ffi_utils.h#L356-L358) · [logging.cuh L20-L25](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/csrc/cuffpa/logging.cuh#L20-L25)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-569d26bb89bb"></a><code>cublasGetStatusString</code> | <code>cublasGetStatusString(status) → bmm_fp8</code> |
| <a id="decision-487c23510075"></a><code>cublasLtMatmulAlgoGetHeuristic</code> | <code>cublasLtMatmulAlgoGetHeuristic( ltHandle, &amp;operationDesc, &amp;Adesc, &amp;Bdesc, &amp;Cdesc, &amp;Cdesc, &amp;preference, 1, &amp;heuristicResult, &amp;returnedResults) → status</code> |
| <a id="decision-d7ea8c005125"></a><code>cublasLtMatmulDescInit</code> | <code>cublasLtMatmulDescInit(&amp;operationDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) → status</code> |
| <a id="decision-9acc06e1faa4"></a><code>torch.cuda.graph</code> | <code>torch.cuda.graph(graph) → hasattr(torch.cuda, 'CUDAGraph') → TestAPILogging.test_cuda_graph_compatibility</code> <br> <code>torch.cuda.graph(〈x〉) → TestAPILogging.test_level_10_cuda_graph_replay_flushes_only_matching_graph；x 取 g1、g2</code> |
| <a id="decision-bce0ac71ccc4"></a><code>torch.cuda.manual_seed</code> | <code>torch.cuda.manual_seed(10086) → test_kvcache_blocksparse_qkpertoken_perhead_vperhead_prefill_fp8</code> <br> <code>torch.cuda.manual_seed(20260423) → test_qkpertoken_perhead_vperhead_prep_paged_kv</code> <br> <code>torch.cuda.manual_seed(20260424) → test_qkpertoken_perhead_vperhead_fp8_view</code> <br> <code>torch.cuda.manual_seed(20260425) → test_qkpertoken_perhead_vperhead_e2e</code> |
| <a id="decision-5ba6a274996c"></a><code>torch.cuda.nvtx.range_pop</code> | <code>torch.cuda.nvtx.range_pop() → i ∈ range(2) ∧ _ ∈ range(num_tests) ∧ enable_nvtx_range → bench_kineto</code> |
| <a id="decision-7eaf4f352892"></a><code>torch.cuda.nvtx.range_push</code> | <code>torch.cuda.nvtx.range_push('profile_target') → i ∈ range(2) ∧ _ ∈ range(num_tests) ∧ enable_nvtx_range → bench_kineto</code> <br> <code>torch.cuda.nvtx.range_push('step') → _ ∈ range(iters) → run_nsys_steps</code> |

固定源码示例。[fused_dense_cuda.cu L144](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/fused_dense_lib/fused_dense_cuda.cu#L144) · [fused_dense_cuda.cu L358-L359](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/fused_dense_lib/fused_dense_cuda.cu#L358-L359)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-22a8b6b2ce55"></a><code>CutlassFp4GemmRunner</code> | <code>dispatchToArch( nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, n, k, batch_count, gemmConfig, nullptr, 0, 0)</code> <br> <code>dispatchToArch( reinterpret_cast&lt;T*&gt;(D), A, B, input_sf, weight_sf, global_sf, m, n, k, batch_count, gemmConfig, workspace, workspaceBytes, stream)</code> |
| <a id="decision-405a10271b0b"></a><code>CutlassMxfp8GemmRunner</code> | <code>dispatchToArch( nullptr, nullptr, nullptr, nullptr, nullptr, m, n, k, batch_count, gemmConfig, nullptr, 0, nullptr, nullptr)</code> <br> <code>dispatchToArch( reinterpret_cast&lt;T*&gt;(D), A, B, input_sf, weight_sf, m, n, k, batch_count, gemmConfig, workspace, workspaceBytes, stream)</code> |
| <a id="decision-98ef901b60b3"></a><code>DISPATCH_ALLREDUCE_DTYPE</code> | <code>DISPATCH_ALLREDUCE_DTYPE(dtype, c_type, { cudaStream_t raw_stream = get_current_stream(); auto status = lamportInitialize&lt;c_type&gt;(reinterpret_cast&lt;void*&gt;(buffer_ptr), static_cast&lt;size_t&gt;(size), raw_stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "lamportInitialize failed with error code " &lt;&lt; cudaGetErrorString(status); })</code> |
| <a id="decision-2eb9cc47d50e"></a><code>DISPATCH_ALLREDUCE_DTYPE</code> | <code>DISPATCH_ALLREDUCE_DTYPE(dtype, c_type, { cudaStream_t raw_stream = get_current_stream(); auto status = lamportInitializeAll&lt;c_type&gt;( reinterpret_cast&lt;void*&gt;(buffer_0_ptr), reinterpret_cast&lt;void*&gt;(buffer_1_ptr), reinterpret_cast&lt;void*&gt;(buffer_2_ptr), static_cast&lt;size_t&gt;(size), raw_stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "lamportInitializeAll failed with error code " &lt;&lt; cudaGetErrorString(status); })</code> |
| <a id="decision-dae5a83e8c36"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE(ckv_cache.dtype(), c_type, &#91;&amp;&#93; { paged_kv_mla_t&lt;c_type, int32_t&gt; paged_mla_kv( page_size, ckv_dim, kpe_dim, batch_size, static_cast&lt;c_type*&gt;(ckv_cache.data_ptr()), ckv_strides.data(), static_cast&lt;c_type*&gt;(kpe_cache.data_ptr()), kpe_strides.data(), static_cast&lt;int32_t*&gt;(kv_indices.data_ptr()), static_cast&lt;int32_t*&gt;(kv_indptr.data_ptr()), static_cast&lt;int32_t*&gt;(kv_last_page_len.data_ptr())); cudaError_t status = AppendPagedKVMlaCache(paged_mla_kv, static_cast&lt;c_type*&gt;(append_ckv.data_ptr()), static_cast&lt;c_type*&gt;(append_kpe.data_ptr()), static_cast&lt;int32_t*&gt;(batch_indices.data_ptr()), static_cast&lt;int32_t*&gt;(positions.data_ptr()), nnz, append_ckv_stride_n, append_kpe_stride_n, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "AppendPagedKVMlaCache failed with error: " &lt;&lt; cudaGetErrorString(status); return true; }) → → success</code> |
| <a id="decision-6adeea6a9b31"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE(paged_k_cache.dtype(), c_type, &#91;&amp;&#93; { paged_kv_t&lt;c_type, int32_t&gt; paged_kv( num_heads, page_size, head_dim, batch_size, kv_layout, static_cast&lt;c_type*&gt;(paged_k_cache.data_ptr()), static_cast&lt;c_type*&gt;(paged_v_cache.data_ptr()), k_strides.data(), static_cast&lt;int32_t*&gt;(kv_indices.data_ptr()), static_cast&lt;int32_t*&gt;(kv_indptr.data_ptr()), static_cast&lt;int32_t*&gt;(kv_last_page_len.data_ptr())); cudaError_t status = AppendPagedKVCache(paged_kv, static_cast&lt;c_type*&gt;(append_key.data_ptr()), static_cast&lt;c_type*&gt;(append_value.data_ptr()), static_cast&lt;int32_t*&gt;(batch_indices.data_ptr()), static_cast&lt;int32_t*&gt;(positions.data_ptr()), nnz, append_k_stride_n, append_k_stride_h, append_v_stride_n, append_v_stride_h, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "AppendPagedKVCache failed with error: " &lt;&lt; cudaGetErrorString(status); return true; }) → → success</code> |
| <a id="decision-960811439f83"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(empty_x_data.dtype(), c_type, &#91;&amp;&#93; { using cutlass_t = cutlass_dtype_t&lt;c_type&gt;; auto status = CutlassSegmentGEMMRun&lt;cutlass_t&gt;( workspace_buffer.data_ptr(), get_element_size(workspace_buffer) * workspace_buffer.size(0), all_problems.data_ptr(), batch_size, x_ptr.data_ptr(), w_ptr.data_ptr(), y_ptr.data_ptr(), x_ld.data_ptr(), w_ld.data_ptr(), y_ld.data_ptr(), weight_column_major, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "Failed to run CutlassSegmentGEMM: " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-aeb3bca9e4fd"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(in_dtype, c_type, &#91;&amp;&#93; { using cutlass_t = cutlass_dtype_t&lt;c_type&gt;; RunCutlassMLAPagedAttention&lt;cutlass_t, cutlass_t&gt;( workspace, out, lse, q_nope_pe, ckv_kpe_cache, kv_lens, page_table, batches, page_count_per_seq, page_count_total, page_size, device_index, stream, inv_o_scale); return true; }) → (encode_dlpack_dtype(in_dtype) == encode_dlpack_dtype(out_dtype))</code> |
| <a id="decision-923f156695e4"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(in_dtype, c_type_in, &#91;&amp;&#93; { return DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8(out_dtype, c_type_out, &#91;&amp;&#93; { using cutlass_in = cutlass_dtype_t&lt;c_type_in&gt;; using cutlass_out = cutlass_dtype_t&lt;c_type_out&gt;; RunCutlassMLAPagedAttention&lt;cutlass_in, cutlass_out&gt;( workspace, out, lse, q_nope_pe, ckv_kpe_cache, kv_lens, page_table, batches, page_count_per_seq, page_count_total, page_size, device_index, stream, inv_o_scale); return true; }); }) → (encode_dlpack_dtype(in_dtype) == encode_dlpack_dtype(out_dtype))</code> |
| <a id="decision-dbf1ff6242e8"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, &#91;&amp;&#93; { cudaError_t status = norm::GemmaRMSNorm( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;c_type*&gt;(weight.data_ptr()), static_cast&lt;c_type*&gt;(output.data_ptr()), batch_size, hidden_size, input.stride(0), output.stride(0), eps, enable_pdl, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "GemmaRMSNorm failed with error code " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-aa71605cb354"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, &#91;&amp;&#93; { cudaError_t status = norm::LayerNorm( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;float*&gt;(gamma.data_ptr()), static_cast&lt;float*&gt;(beta.data_ptr()), static_cast&lt;c_type*&gt;(output.data_ptr()), batch_size, hidden_size, eps, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "LayerNorm failed with error code " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-af141340c987"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, &#91;&amp;&#93; { cudaError_t status = norm::QKRMSNorm( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;c_type*&gt;(weight.data_ptr()), static_cast&lt;c_type*&gt;(output.data_ptr()), batch_size, num_heads, hidden_size, input.stride(0), input.stride(1), output.stride(0), output.stride(1), eps, enable_pdl, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "QKRMSNorm failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }) → (input_ndim == 2) / (input_ndim == 3)</code> |
| <a id="decision-330c88ba14cd"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, &#91;&amp;&#93; { cudaError_t status = norm::RMSNorm( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;c_type*&gt;(weight.data_ptr()), static_cast&lt;c_type*&gt;(output.data_ptr()), batch_size, hidden_size, input.stride(0), output.stride(0), eps, enable_pdl, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "RMSNorm failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }) → (input_ndim == 2)</code> |
| <a id="decision-668f27a411ec"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, &#91;&amp;&#93; { cudaError_t status = norm::〈x〉( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;c_type*&gt;(residual.data_ptr()), static_cast&lt;c_type*&gt;(weight.data_ptr()), batch_size, hidden_size, input.stride(0), residual.stride(0), eps, enable_pdl, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "〈x〉 failed with error code " &lt;&lt; cudaGetErrorString(status); return true; })；x 取 FusedAddRMSNorm、GemmaFusedAddRMSNorm</code> |
| <a id="decision-699ba3f3d719"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, &#91;&amp;&#93; { return DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8(output.dtype(), o_type, &#91;&amp;&#93; { cudaError_t status = norm::FusedAddRMSNormQuant( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;c_type*&gt;(residual.data_ptr()), static_cast&lt;c_type*&gt;(weight.data_ptr()), static_cast&lt;o_type*&gt;(output.data_ptr()), batch_size, hidden_size, input.stride(0), residual.stride(0), output.stride(0), static_cast&lt;float*&gt;(scale.data_ptr()), eps, enable_pdl, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "FusedAddRMSNormQuant failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }); })</code> |
| <a id="decision-4fb0141ade73"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(input.dtype(), c_type, &#91;&amp;&#93; { return DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8(output.dtype(), o_type, &#91;&amp;&#93; { cudaError_t status = norm::RMSNormQuant( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;c_type*&gt;(weight.data_ptr()), static_cast&lt;o_type*&gt;(output.data_ptr()), batch_size, hidden_size, input.stride(0), output.stride(0), static_cast&lt;float*&gt;(scale.data_ptr()), eps, enable_pdl, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "RMSNormQuant failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }); }) → (input_ndim == 2)</code> |
| <a id="decision-24543cc97bb0"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(mat1.dtype(), c_type, &#91;&amp;&#93; { using cutlass_input_type = flashinfer::cutlass_dtype_t&lt;c_type&gt;; using cutlass_output_type = flashinfer::cutlass_dtype_t&lt;c_type&gt;; cutlass_input_type* mat1_ptr = static_cast&lt;cutlass_input_type*&gt;(mat1.data_ptr()); cutlass_input_type* mat2_ptr = static_cast&lt;cutlass_input_type*&gt;(mat2.data_ptr()); cutlass_output_type* output_ptr = static_cast&lt;cutlass_output_type*&gt;(out.data_ptr()); cutlass_output_type* bias_ptr = bias.has_value() ? static_cast&lt;cutlass_output_type*&gt;(bias.value().data_ptr()) : nullptr; tgv_gemm_impl&lt;cutlass_input_type, cutlass_output_type&gt;( mat1_ptr, mat2_ptr, output_ptr, bias_ptr, M, N, K, stride_A_M, stride_A_K, stride_A_L, stride_B_N, stride_B_K, stride_B_L, stride_C_M, stride_C_N, stride_C_L, cta_m, cta_n, dma_stage, pdl, stream); return true; })</code> |
| <a id="decision-5e96fa2f6272"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(q.dtype(), c_type, &#91;&amp;&#93; { return DISPATCH_DLPACK_IDTYPE_TO_CTYPE(indptr.dtype(), c_idtype, &#91;&amp;&#93; { cudaError_t status = BatchQKApplyLlama31Rotary( static_cast&lt;c_type*&gt;(q.data_ptr()), static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(q_rope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), static_cast&lt;c_idtype*&gt;(indptr.data_ptr()), static_cast&lt;c_idtype*&gt;(offsets.data_ptr()), batch_size, num_qo_heads, num_kv_heads, rotary_dim, head_dim, q_stride_n, q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n, k_rope_stride_h, interleave, rope_scale, rope_theta, low_freq_factor, high_freq_factor, old_context_length, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchQKApplyLlama31Rotary failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }); })</code> |
| <a id="decision-bec0adbb3136"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(q.dtype(), c_type, &#91;&amp;&#93; { return DISPATCH_DLPACK_IDTYPE_TO_CTYPE(indptr.dtype(), c_idtype, &#91;&amp;&#93; { cudaError_t status = BatchQKApplyRotary( static_cast&lt;c_type*&gt;(q.data_ptr()), static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(q_rope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), static_cast&lt;c_idtype*&gt;(indptr.data_ptr()), static_cast&lt;c_idtype*&gt;(offsets.data_ptr()), batch_size, num_qo_heads, num_kv_heads, rotary_dim, head_dim, q_stride_n, q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n, k_rope_stride_h, interleave, rope_scale, rope_theta, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchQKApplyRotary failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }); })</code> |
| <a id="decision-71136392b741"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(q.dtype(), c_type, &#91;&amp;&#93; { return DISPATCH_DLPACK_IDTYPE_TO_CTYPE(pos_ids.dtype(), c_idtype, &#91;&amp;&#93; { cudaError_t status = BatchQKApplyLlama31RotaryPosIds( static_cast&lt;c_type*&gt;(q.data_ptr()), static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(q_rope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), static_cast&lt;c_idtype*&gt;(pos_ids.data_ptr()), nnz, num_qo_heads, num_kv_heads, rotary_dim, head_dim, q_stride_n, q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n, k_rope_stride_h, interleave, rope_scale, rope_theta, low_freq_factor, high_freq_factor, old_context_length, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchQKApplyLlama31RotaryPosIds failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }); })</code> |
| <a id="decision-e0901bda6c02"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(q.dtype(), c_type, &#91;&amp;&#93; { return DISPATCH_DLPACK_IDTYPE_TO_CTYPE(pos_ids.dtype(), c_idtype, &#91;&amp;&#93; { cudaError_t status = BatchQKApplyRotaryPosIds( static_cast&lt;c_type*&gt;(q.data_ptr()), static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(q_rope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), static_cast&lt;c_idtype*&gt;(pos_ids.data_ptr()), nnz, num_qo_heads, num_kv_heads, rotary_dim, head_dim, q_stride_n, q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n, k_rope_stride_h, interleave, rope_scale, rope_theta, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchQKApplyRotaryPosIds failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }); })</code> |
| <a id="decision-ec8f8bbb9bfa"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16(q.dtype(), c_type, &#91;&amp;&#93; { return DISPATCH_DLPACK_IDTYPE_TO_CTYPE(pos_ids.dtype(), c_idtype, &#91;&amp;&#93; { cudaError_t status = BatchQKApplyRotaryPosIdsCosSinCache( static_cast&lt;c_type*&gt;(q.data_ptr()), static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(q_rope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), static_cast&lt;float*&gt;(cos_sin_cache.data_ptr()), static_cast&lt;c_idtype*&gt;(pos_ids.data_ptr()), nnz, num_qo_heads, num_kv_heads, rotary_dim, head_dim, q_stride_n, q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n, k_rope_stride_h, interleave, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchQKApplyRotaryPosIdsCosSinCache failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }); })</code> |
| <a id="decision-5a23501c2ca9"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16_FP8</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP16_FP8(k.dtype(), c_type, &#91;&amp;&#93; { cudaError_t status = ConcatMLAK&lt;c_type&gt;( static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(k_nope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), num_tokens, k_stride_0, k_stride_1, k_nope_stride_0, k_nope_stride_1, k_rope_stride_0, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "ConcatMLAK failed with error: " &lt;&lt; cudaGetErrorString(status); return true; }) → → success</code> |
| <a id="decision-9486bf4c61bf"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, &#91;&amp;&#93; { status = sampling::RadixTopKMaskLogitsMultiCTA&lt;c_type, int&gt;( static_cast&lt;c_type*&gt;(logits.data_ptr()), static_cast&lt;c_type*&gt;(mask_logits.data_ptr()), has_top_k_arr ? static_cast&lt;int*&gt;(maybe_top_k_arr.value().data_ptr()) : nullptr, batch_size, top_k_val, vocab_size, static_cast&lt;sampling::RadixRowState*&gt;(row_states_buffer.data_ptr()), stream); return true; })</code> |
| <a id="decision-85cb9cdbdc3f"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, &#91;&amp;&#93; { status = sampling::RadixTopKRenormProbMultiCTA&lt;c_type, int&gt;( static_cast&lt;c_type*&gt;(probs.data_ptr()), static_cast&lt;c_type*&gt;(renorm_probs.data_ptr()), has_top_k_arr ? static_cast&lt;int*&gt;(maybe_top_k_arr.value().data_ptr()) : nullptr, batch_size, top_k_val, vocab_size, static_cast&lt;sampling::RadixRowState*&gt;(row_states_buffer.data_ptr()), stream); return true; })</code> |
| <a id="decision-d4dbeae0e783"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, &#91;&amp;&#93; { status = sampling::TopKDispatch&lt;c_type, int32_t&gt;( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;int32_t*&gt;(output_indices.data_ptr()), static_cast&lt;c_type*&gt;(output_values.data_ptr()), batch_size, static_cast&lt;uint32_t&gt;(top_k), d, row_states_ptr, sorted_output, deterministic, tie_break_mode, stream, dsa_graph_safe); return true; })</code> |
| <a id="decision-1f16dd08fe5e"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, &#91;&amp;&#93; { status = sampling::TopKPageTableTransformDispatch&lt;c_type, int32_t&gt;( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;int32_t*&gt;(output_page_table.data_ptr()), static_cast&lt;const int32_t*&gt;(src_page_table.data_ptr()), src_stride, static_cast&lt;int32_t*&gt;(lengths.data_ptr()), row_starts_ptr, row_to_batch_ptr, num_rows, static_cast&lt;uint32_t&gt;(top_k), max_len, row_states_ptr, deterministic, tie_break_mode, stream, dsa_graph_safe); return true; })</code> |
| <a id="decision-1b8593a7280a"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(dtype, c_type, &#91;&amp;&#93; { status = sampling::TopKRaggedTransformDispatch&lt;c_type, int32_t&gt;( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;int32_t*&gt;(output_indices.data_ptr()), static_cast&lt;const int32_t*&gt;(offsets.data_ptr()), static_cast&lt;int32_t*&gt;(lengths.data_ptr()), row_starts_ptr, num_rows, static_cast&lt;uint32_t&gt;(top_k), max_len, row_states_ptr, deterministic, tie_break_mode, stream, dsa_graph_safe); return true; })</code> |
| <a id="decision-eff03460bcb4"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8(out_dtype, c_type_out, &#91;&amp;&#93; { using cutlass_in = cutlass_dtype_t&lt;c_type_in&gt;; using cutlass_out = cutlass_dtype_t&lt;c_type_out&gt;; RunCutlassMLAPagedAttention&lt;cutlass_in, cutlass_out&gt;( workspace, out, lse, q_nope_pe, ckv_kpe_cache, kv_lens, page_table, batches, page_count_per_seq, page_count_total, page_size, device_index, stream, inv_o_scale); return true; }) → (encode_dlpack_dtype(in_dtype) == encode_dlpack_dtype(out_dtype)) → 返回给调用者</code> |
| <a id="decision-cd06114965be"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8(output.dtype(), o_type, &#91;&amp;&#93; { cudaError_t status = norm::FusedAddRMSNormQuant( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;c_type*&gt;(residual.data_ptr()), static_cast&lt;c_type*&gt;(weight.data_ptr()), static_cast&lt;o_type*&gt;(output.data_ptr()), batch_size, hidden_size, input.stride(0), residual.stride(0), output.stride(0), static_cast&lt;float*&gt;(scale.data_ptr()), eps, enable_pdl, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "FusedAddRMSNormQuant failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }) → → 返回给调用者</code> |
| <a id="decision-43ff950a7842"></a><code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8</code> | <code>DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP8(output.dtype(), o_type, &#91;&amp;&#93; { cudaError_t status = norm::RMSNormQuant( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;c_type*&gt;(weight.data_ptr()), static_cast&lt;o_type*&gt;(output.data_ptr()), batch_size, hidden_size, input.stride(0), output.stride(0), static_cast&lt;float*&gt;(scale.data_ptr()), eps, enable_pdl, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "RMSNormQuant failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }) → (input_ndim == 2) → 返回给调用者</code> |
| <a id="decision-f5812d73cc47"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(indptr.dtype(), c_idtype, &#91;&amp;&#93; { cudaError_t status = BatchQKApplyLlama31Rotary( static_cast&lt;c_type*&gt;(q.data_ptr()), static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(q_rope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), static_cast&lt;c_idtype*&gt;(indptr.data_ptr()), static_cast&lt;c_idtype*&gt;(offsets.data_ptr()), batch_size, num_qo_heads, num_kv_heads, rotary_dim, head_dim, q_stride_n, q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n, k_rope_stride_h, interleave, rope_scale, rope_theta, low_freq_factor, high_freq_factor, old_context_length, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchQKApplyLlama31Rotary failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }) → → 返回给调用者</code> |
| <a id="decision-74178bd69e62"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(indptr.dtype(), c_idtype, &#91;&amp;&#93; { cudaError_t status = BatchQKApplyRotary( static_cast&lt;c_type*&gt;(q.data_ptr()), static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(q_rope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), static_cast&lt;c_idtype*&gt;(indptr.data_ptr()), static_cast&lt;c_idtype*&gt;(offsets.data_ptr()), batch_size, num_qo_heads, num_kv_heads, rotary_dim, head_dim, q_stride_n, q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n, k_rope_stride_h, interleave, rope_scale, rope_theta, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchQKApplyRotary failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }) → → 返回给调用者</code> |
| <a id="decision-dffb61d1537f"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(output.dtype(), IdType, &#91;&amp;&#93; { cudaError_t status = sampling::MinPSamplingFromProb&lt;float, IdType&gt;( static_cast&lt;float*&gt;(probs.data_ptr()), has_min_p_arr ? static_cast&lt;float*&gt;(maybe_min_p_arr.value().data_ptr()) : nullptr, static_cast&lt;IdType*&gt;(output.data_ptr()), static_cast&lt;bool*&gt;(valid.data_ptr()), maybe_indices.has_value() ? static_cast&lt;IdType*&gt;(maybe_indices.value().data_ptr()) : nullptr, batch_size, min_p_val, vocab_size, deterministic, maybe_seed_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_seed_arr.value().data_ptr()) : nullptr, seed_val, maybe_offset_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_offset_arr.value().data_ptr()) : nullptr, offset_val, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "MinPSamplingFromProb failed with error code " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-05d044239e44"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(output.dtype(), IdType, &#91;&amp;&#93; { cudaError_t status = sampling::SamplingFromLogits&lt;float, IdType&gt;( static_cast&lt;float*&gt;(logits.data_ptr()), static_cast&lt;IdType*&gt;(output.data_ptr()), maybe_indices.has_value() ? static_cast&lt;IdType*&gt;(maybe_indices.value().data_ptr()) : nullptr, batch_size, vocab_size, deterministic, maybe_seed_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_seed_arr.value().data_ptr()) : nullptr, seed_val, maybe_offset_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_offset_arr.value().data_ptr()) : nullptr, offset_val, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "SamplingFromLogits failed with error code " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-a604f29f4eea"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(output.dtype(), IdType, &#91;&amp;&#93; { cudaError_t status = sampling::SamplingFromProb&lt;float, IdType&gt;( static_cast&lt;float*&gt;(probs.data_ptr()), static_cast&lt;IdType*&gt;(output.data_ptr()), static_cast&lt;bool*&gt;(valid.data_ptr()), maybe_indices.has_value() ? static_cast&lt;IdType*&gt;(maybe_indices.value().data_ptr()) : nullptr, batch_size, vocab_size, deterministic, maybe_seed_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_seed_arr.value().data_ptr()) : nullptr, seed_val, maybe_offset_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_offset_arr.value().data_ptr()) : nullptr, offset_val, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "SamplingFromProbs failed with error code " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-330c5b48646c"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(output.dtype(), IdType, &#91;&amp;&#93; { cudaError_t status = sampling::TopKSamplingFromProb&lt;float, IdType&gt;( static_cast&lt;float*&gt;(probs.data_ptr()), static_cast&lt;IdType*&gt;(output.data_ptr()), static_cast&lt;bool*&gt;(valid.data_ptr()), maybe_indices.has_value() ? static_cast&lt;IdType*&gt;(maybe_indices.value().data_ptr()) : nullptr, has_top_k_arr ? static_cast&lt;float*&gt;(maybe_top_k_arr.value().data_ptr()) : nullptr, batch_size, top_k_val, vocab_size, deterministic, maybe_seed_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_seed_arr.value().data_ptr()) : nullptr, seed_val, maybe_offset_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_offset_arr.value().data_ptr()) : nullptr, offset_val, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "TopKSamplingFromProbs failed with error code " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-40f74c3a32d9"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(output.dtype(), IdType, &#91;&amp;&#93; { cudaError_t status = sampling::TopKTopPSamplingFromProb&lt;float, IdType&gt;( static_cast&lt;float*&gt;(probs.data_ptr()), has_top_k_arr ? static_cast&lt;IdType*&gt;(maybe_top_k_arr.value().data_ptr()) : nullptr, has_top_p_arr ? static_cast&lt;float*&gt;(maybe_top_p_arr.value().data_ptr()) : nullptr, static_cast&lt;IdType*&gt;(output.data_ptr()), static_cast&lt;bool*&gt;(valid.data_ptr()), maybe_indices.has_value() ? static_cast&lt;IdType*&gt;(maybe_indices.value().data_ptr()) : nullptr, batch_size, top_k_val, top_p_val, vocab_size, deterministic, maybe_seed_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_seed_arr.value().data_ptr()) : nullptr, seed_val, maybe_offset_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_offset_arr.value().data_ptr()) : nullptr, offset_val, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "TopKTopPSamplingFromProbs failed with error code " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-6722a5a86d66"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(output.dtype(), IdType, &#91;&amp;&#93; { cudaError_t status = sampling::TopPSamplingFromProb&lt;float, IdType&gt;( static_cast&lt;float*&gt;(probs.data_ptr()), static_cast&lt;IdType*&gt;(output.data_ptr()), static_cast&lt;bool*&gt;(valid.data_ptr()), maybe_indices.has_value() ? static_cast&lt;IdType*&gt;(maybe_indices.value().data_ptr()) : nullptr, has_top_p_arr ? static_cast&lt;float*&gt;(maybe_top_p_arr.value().data_ptr()) : nullptr, batch_size, top_p_val, vocab_size, deterministic, maybe_seed_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_seed_arr.value().data_ptr()) : nullptr, seed_val, maybe_offset_arr.has_value() ? static_cast&lt;uint64_t*&gt;(maybe_offset_arr.value().data_ptr()) : nullptr, offset_val, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "TopPSamplingFromProbs failed with error code " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-cb1b263a3bd8"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(pos_ids.dtype(), c_idtype, &#91;&amp;&#93; { cudaError_t status = BatchQKApplyLlama31RotaryPosIds( static_cast&lt;c_type*&gt;(q.data_ptr()), static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(q_rope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), static_cast&lt;c_idtype*&gt;(pos_ids.data_ptr()), nnz, num_qo_heads, num_kv_heads, rotary_dim, head_dim, q_stride_n, q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n, k_rope_stride_h, interleave, rope_scale, rope_theta, low_freq_factor, high_freq_factor, old_context_length, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchQKApplyLlama31RotaryPosIds failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }) → → 返回给调用者</code> |
| <a id="decision-48f375b0f34b"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(pos_ids.dtype(), c_idtype, &#91;&amp;&#93; { cudaError_t status = BatchQKApplyRotaryPosIds( static_cast&lt;c_type*&gt;(q.data_ptr()), static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(q_rope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), static_cast&lt;c_idtype*&gt;(pos_ids.data_ptr()), nnz, num_qo_heads, num_kv_heads, rotary_dim, head_dim, q_stride_n, q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n, k_rope_stride_h, interleave, rope_scale, rope_theta, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchQKApplyRotaryPosIds failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }) → → 返回给调用者</code> |
| <a id="decision-46c8e2f92a41"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(pos_ids.dtype(), c_idtype, &#91;&amp;&#93; { cudaError_t status = BatchQKApplyRotaryPosIdsCosSinCache( static_cast&lt;c_type*&gt;(q.data_ptr()), static_cast&lt;c_type*&gt;(k.data_ptr()), static_cast&lt;c_type*&gt;(q_rope.data_ptr()), static_cast&lt;c_type*&gt;(k_rope.data_ptr()), static_cast&lt;float*&gt;(cos_sin_cache.data_ptr()), static_cast&lt;c_idtype*&gt;(pos_ids.data_ptr()), nnz, num_qo_heads, num_kv_heads, rotary_dim, head_dim, q_stride_n, q_stride_h, k_stride_n, k_stride_h, q_rope_stride_n, q_rope_stride_h, k_rope_stride_n, k_rope_stride_h, interleave, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchQKApplyRotaryPosIdsCosSinCache failed with error code " &lt;&lt; cudaGetErrorString(status); return true; }) → → 返回给调用者</code> |
| <a id="decision-d63669e116e5"></a><code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE</code> | <code>DISPATCH_DLPACK_IDTYPE_TO_CTYPE(seq_idx.dtype(), SeqIdxT, &#91;&amp;&#93; { status = SeqChunkCumsumLauncher(static_cast&lt;const SeqIdxT*&gt;(seq_idx.data_ptr()), static_cast&lt;const int32_t*&gt;(chunk_indices.data_ptr()), static_cast&lt;const int32_t*&gt;(chunk_offsets.data_ptr()), static_cast&lt;int32_t*&gt;(output.data_ptr()), tile_state_ptr, tile_state_size, static_cast&lt;int&gt;(chunk_size), static_cast&lt;int&gt;(num_logical_chunks), static_cast&lt;int&gt;(num_seqs), stream); return true; })</code> |
| <a id="decision-5876e1fa2cc5"></a><code>DISPATCH_DLPACK_INPUT_OUTPUT_DTYPE</code> | <code>DISPATCH_DLPACK_INPUT_OUTPUT_DTYPE( empty_x_data.dtype(), empty_y_data.dtype(), c_type_in, c_type_out, &#91;&amp;&#93; { using cutlass_t_in = cutlass_dtype_t&lt;c_type_in&gt;; using cutlass_t_out = cutlass_dtype_t&lt;c_type_out&gt;; auto status = flashinfer::group_gemm::CutlassSegmentGEMMSM90Run&lt;cutlass_t_in, cutlass_t_out&gt;( float_workspace_buffer.data_ptr(), get_element_size(float_workspace_buffer) * float_workspace_buffer.size(0), int_workspace_buffer.data_ptr(), get_element_size(int_workspace_buffer) * int_workspace_buffer.size(0), all_problems.data_ptr(), batch_size, x_ptr.data_ptr(), w_ptr.data_ptr(), y_ptr.data_ptr(), x_stride.data_ptr(), weight_stride.data_ptr(), y_stride.data_ptr(), weight_column_major, stream); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "Failed to run CutlassSegmentGEMM: " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-933a1669a9b3"></a><code>DISPATCH_GQA_GROUP_SIZE</code> | <code>DISPATCH_GQA_GROUP_SIZE(num_qo_heads / num_kv_heads, GROUP_SIZE, { auto work_estimation_func = BatchDecodeWithPagedKVCacheWorkEstimationDispatched&lt; GROUP_SIZE, HEAD_DIM_QK, POS_ENCODING_MODE, AttentionVariant, Params&gt;; cudaError_t status = DecodePlan&lt;HEAD_DIM_QK, POS_ENCODING_MODE, AttentionVariant, Params&gt;( static_cast&lt;void*&gt;(float_workspace_buffer.data_ptr()), float_workspace_size_in_bytes, static_cast&lt;void*&gt;(int_workspace_buffer.data_ptr()), static_cast&lt;void*&gt;(page_locked_int_workspace_buffer.data_ptr()), int_workspace_size_in_bytes, plan_info, static_cast&lt;IdType*&gt;(indptr.data_ptr()), batch_size, num_qo_heads, page_size, enable_cuda_graph, /*stream=*/stream, work_estimation_func); TVM_FFI_ICHECK(status == cudaSuccess) &lt;&lt; "BatchDecodeWithPagedKVCache failed with error " &lt;&lt; cudaGetErrorString(status); return true; })</code> |
| <a id="decision-e955595e27ea"></a><code>DISPATCH_WITH_SCHEDULER</code> | <code>DISPATCH_WITH_SCHEDULER(128, 128, 128) → (gemmConfig.tile_config_sm120)</code> <br> <code>DISPATCH_WITH_SCHEDULER(128, 128, 256) → (gemmConfig.tile_config_sm120)</code> <br> <code>DISPATCH_WITH_SCHEDULER(128, 〈x〉, 128) → (gemmConfig.tile_config_sm120)；x 取 256、32、64</code> <br> <code>DISPATCH_WITH_SCHEDULER(128, 〈x〉, 256) → (gemmConfig.tile_config_sm120)；x 取 32、64</code> <br> <code>DISPATCH_WITH_SCHEDULER(256, 128, 128) → (gemmConfig.tile_config_sm120)</code> |
| <a id="decision-0b3a101db48e"></a><code>PrefillSM90Plan</code> | <code>PrefillSM90Plan( float_workspace_buffer.data_ptr(), float_workspace_size_in_bytes, int_workspace_buffer.data_ptr(), page_locked_int_workspace_buffer.data_ptr(), int_workspace_size_in_bytes, plan_info, static_cast&lt;IdType*&gt;(qo_indptr.data_ptr()), static_cast&lt;IdType*&gt;(kv_indptr.data_ptr()), static_cast&lt;IdType*&gt;(kv_len_arr.data_ptr()), total_num_rows, batch_size, num_qo_heads, num_kv_heads, head_dim_qk, head_dim_vo, page_size, causal, enable_cuda_graph, /*sizeof_dtype_o=*/2, stream) → → status</code> |
| <a id="decision-6fb50a7c5b56"></a><code>TGVGemmConfig</code> | <code>TGVGemmConfig(TGVGemmConfigSM100::〈x〉)；x 取 CtaShape128x16_DMA6、CtaShape64x16_DMA10、CtaShape64x16_DMA6、CtaShape64x16_DMA8、CtaShape64x32_DMA6、CtaShape64x32_DMA8、CtaShape64x64_DMA6、CtaShape64x8_DMA10、CtaShape64x8_DMA12、CtaShape64x8_DMA6、CtaShape64x8_DMA8</code> |
| <a id="decision-924801e812f9"></a><code>dispatchToArch</code> | <code>dispatchToArch(nullptr, nullptr, nullptr, nullptr, nullptr, m, n, k, batch_count, gemmConfig, nullptr, 0, nullptr, nullptr) → (workspace_hashmap.find(std::make_tuple(m, n, k, batch_count)) == workspace_hashmap.end()) → curr</code> <br> <code>dispatchToArch(reinterpret_cast&lt;T*&gt;(D), A, B, input_sf, weight_sf, m, n, k, batch_count, gemmConfig, workspace, workspaceBytes, stream)</code> |
| <a id="decision-63b0054b72ba"></a><code>flashinfer::group_gemm::CutlassSegmentGEMMSM90Run</code> | <code>CutlassSegmentGEMMSM90Run&lt;cutlass_t_in, cutlass_t_out&gt;( float_workspace_buffer.data_ptr(), get_element_size(float_workspace_buffer) * float_workspace_buffer.size(0), int_workspace_buffer.data_ptr(), get_element_size(int_workspace_buffer) * int_workspace_buffer.size(0), all_problems.data_ptr(), batch_size, x_ptr.data_ptr(), w_ptr.data_ptr(), y_ptr.data_ptr(), x_stride.data_ptr(), weight_stride.data_ptr(), y_stride.data_ptr(), weight_column_major, stream)</code> |
| <a id="decision-0e2b8f5d3a8e"></a><code>get_compute_capability</code> | <code>get_compute_capability(torch.device(device='cuda'))&#91;0&#93; not in &#91;12&#93; → 决定真/假分支</code> <br> <code>get_compute_capability(torch.device(device='cuda'))&#91;0&#93; not in &#91;9, 10, 12&#93; → 决定真/假分支</code> |
| <a id="decision-65faa2a2d682"></a><code>launchHopperF8MHAFlashInfer</code> | <code>launchHopperF8MHAFlashInfer( multiProcessorCount, nbKHeads, slidingWinSize, qScale, qScalePtr, reinterpret_cast&lt;OutputHead*&gt;(output.data_ptr()), #if LOW_PREC_OUTPUT rcpOutScale, #endif reinterpret_cast&lt;InputHead const*&gt;(q.data_ptr()), attentionSinksPtr, reinterpret_cast&lt;GMemCacheHead*&gt;(kCacheVLLM.data_ptr()), reinterpret_cast&lt;GMemCacheHead*&gt;(vCacheVLLM.data_ptr()), reinterpret_cast&lt;KVCachePageIndex const*&gt;(kvCachePageList.data_ptr()), maxSeqLen, reinterpret_cast&lt;uint32_t const*&gt;(seqLen.data_ptr()), batchSize, kvCacheScale, kvScalePtr, #if SPEC_DEC qSeqLen, nullptr, maskPtr, #endif reinterpret_cast&lt;uint32_t*&gt;(semaphores.data_ptr()), reinterpret_cast&lt;void*&gt;(scratch.data_ptr()), enable_pdl, kv_stride_page, kv_stride_token, kv_stride_head, stream) → else of (MLA_WRAPPER) &amp;&amp; USE_SM90_MHA；(run_sm90_fp8_mha)</code> |
| <a id="decision-404606b6c137"></a><code>make_tma_atom</code> | <code>make_tma_atom( SM90_TMA_LOAD{}, make_tensor(make_gmem_ptr&lt;ElementScalar const&gt;(nullptr), repeat_like(StrideMNL{}, int32_t(0)), append&lt;3&gt;(StrideMNL{}, _0{})), take&lt;0,2&gt;(SmemLayout{}), take&lt;0,2&gt;(CtaTileShapeMNK{}))</code> <br> <code>make_tma_atom(SM90_TMA_LOAD{}, tensor_alpha, take&lt;0,2&gt;(SmemLayout{}), take&lt;0,2&gt;(CtaTileShapeMNK{})) → → tma_load_alpha</code> <br> <code>make_tma_atom(SM90_TMA_LOAD{}, tensor_bias, take&lt;0,2&gt;(SmemLayout{}), take&lt;0,2&gt;(CtaTileShapeMNK{})) → → tma_load_bias</code> |
| <a id="decision-3cb4772b94a1"></a><code>make_tma_atom</code> | <code>make_tma_atom(SM90_TMA_LOAD{}, tensor_inv_stddev, take&lt;0,2&gt;(SmemLayout{}), take&lt;0,2&gt;(CtaTileShapeMNK{})) → → tma_load_inv_stddev</code> <br> <code>make_tma_atom(SM90_TMA_LOAD{}, tensor_mean, take&lt;0,2&gt;(SmemLayout{}), take&lt;0,2&gt;(CtaTileShapeMNK{})) → → tma_load_mean</code> |
| <a id="decision-e6c77ec7ff6b"></a><code>ptx::warpgroup_commit_batch</code> | <code>ptx::warpgroup_commit_batch() → (threadIdx.x &gt;= kNumMathThreads) ∧ (block_q_idx &lt; num_q_blocks) ∧ kv_block_idx &lt; num_kv_blocks → deep_gemm::sm90_fp8_mqa_logits</code> <br> <code>ptx::warpgroup_commit_batch() → (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) ∧ (warp_idx &lt; kNumMathThreads / 32) ∧ s &lt; num_total_stages → deep_gemm::sm90_tf32_hc_prenorm_gemm_impl</code> |
| <a id="decision-23f1cf484ab0"></a><code>ptx::warpgroup_commit_batch</code> | <code>ptx::warpgroup_commit_batch() → (warp_idx &gt;= kNumMathThreads / 32) ∧ (scheduler.fetch_next_task(next_q_idx, next_kv_idx, next_num_kv)) → deep_gemm::sm90_fp8_paged_mqa_logits</code> |
| <a id="decision-961959d2ba65"></a><code>ptx::warpgroup_commit_batch</code> | <code>ptx::warpgroup_commit_batch() → (warp_idx &gt;= kNumMathThreads / 32) ∧ (scheduler.get_next_block(m_block_idx, n_block_idx)) ∧ (scheduler.is_computation_valid(m_block_idx, math_wg_idx * WGMMA::M)) ∧ k_block_idx &lt; num_total_k_blocks ∧ local_idx &lt; BLOCK_M / WAVE_BLOCK_M → deep_gemm::sm90_fp8_gemm_1d2d_impl</code> |
| <a id="decision-6e23923b1ffc"></a><code>ptx::warpgroup_commit_batch</code> | <code>ptx::warpgroup_commit_batch() → (warp_idx &gt;= kNumMathThreads / 32) ∧ (scheduler.get_next_block(m_block_idx, n_block_idx)) ∧ k_block_idx &lt; num_k_blocks → deep_gemm::sm90_fp8_gemm_1d1d_impl</code> <br> <code>ptx::warpgroup_commit_batch() → (warp_idx &gt;= kNumMathThreads / 32) ∧ (scheduler.get_next_block(m_block_idx, n_block_idx)) ∧ k_block_idx &lt; num_total_k_blocks → deep_gemm::sm90_bf16_gemm_impl</code> |
| <a id="decision-7061179f5b31"></a><code>ptx::warpgroup_commit_batch</code> | <code>ptx::warpgroup_commit_batch() → (warp_idx &gt;= kNumMathThreads / 32) ∧ s &lt; num_total_stages → deep_gemm::sm90_bmn_bnk_mn_gemm_impl</code> |
| <a id="decision-f0120c8a75ee"></a><code>sampling::TopKPageTableTransformDispatch</code> | <code>TopKPageTableTransformDispatch&lt;c_type, int32_t&gt;( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;int32_t*&gt;(output_page_table.data_ptr()), static_cast&lt;const int32_t*&gt;(src_page_table.data_ptr()), src_stride, static_cast&lt;int32_t*&gt;(lengths.data_ptr()), row_starts_ptr, row_to_batch_ptr, num_rows, static_cast&lt;uint32_t&gt;(top_k), max_len, row_states_ptr, deterministic, tie_break_mode, stream, dsa_graph_safe)</code> |
| <a id="decision-f37a748444db"></a><code>sm100_tf32_hc_prenorm_gemm</code> | <code>sm100_tf32_hc_prenorm_gemm(a, b, d, sqr_sum, m, n, k, num_splits.has_value() ? num_splits.value() : 1) → DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE；(arch_major == 9) / (arch_major == 10)</code> |
| <a id="decision-150223761607"></a><code>sm90_tf32_hc_prenorm_gemm</code> | <code>sm90_tf32_hc_prenorm_gemm(a, b, d, sqr_sum, m, n, k, num_splits.has_value() ? num_splits.value() : 1) → DG_FP8_COMPATIBLE and DG_TENSORMAP_COMPATIBLE；(arch_major == 9)</code> |
| <a id="decision-ac518d8b607c"></a><code>torch.cuda.get_device_name</code> | <code>torch.cuda.get_device_name() → detect_sm103</code> |

固定源码示例。[tvm_ffi_utils.h L84-L95](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/tvm_ffi_utils.h#L84-L95) · [tvm_ffi_utils.h L125-L136](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/tvm_ffi_utils.h#L125-L136)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-aa34c61364d7"></a><code>HandleAlgoKnobUserStream</code> | <code>HandleAlgoKnobUserStream(stream=torch.cuda.current_stream().cuda_stream) → handle_knobs</code> |
| <a id="decision-48fc6d72e2d4"></a><code>capture_stream.wait_stream</code> | <code>capture_stream.wait_stream(torch.cuda.current_stream()) → use_graph → bench_us</code> |
| <a id="decision-5c77dde4e855"></a><code>cp_async_wait</code> | <code>cp_async_wait&lt;0&gt;() → batch_idx &lt; gemm_batch / (idx_row_m &lt; gemm_m) / (total_tiles == 0)</code> |
| <a id="decision-6c3339efbe3c"></a><code>cuda.CUstream</code> | <code>cuda.CUstream(torch.cuda.current_stream().cuda_stream) → 返回给调用方</code> |
| <a id="decision-7fd683f50065"></a><code>cuda_drv.CUstream</code> | <code>cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream) → stream_handle</code> |
| <a id="decision-ca31bd227405"></a><code>group_gemm::group_gemm_blockwise_fp8_async</code> | <code>group_gemm_blockwise_fp8_async( down_output_ptr, down_input_ptr, down_weight_ptr, num_tokens_per_group_ptr, cu_num_tokens_per_group_ptr, down_input_scale_ptr, down_weight_scale_ptr, down_tmas_ptr, tiles_ptr, cu_tiles_ptr, down_task_map_ptr, num_down_waves, num_expert_local, total_num_tokens, hidden_size, intermediate_size / 2, num_padded_tokens, down_weight_scale_lastdim_pad4, num_tokens_per_group_avg, false, use_pdl, stream)</code> |
| <a id="decision-6634d0181f6f"></a><code>group_gemm::group_gemm_blockwise_fp8_async</code> | <code>group_gemm_blockwise_fp8_async( gate_up_output_ptr, gate_up_input_ptr, gate_up_weight_ptr, num_tokens_per_group_ptr, cu_num_tokens_per_group_ptr, gate_up_input_scale_ptr, gate_up_weight_scale_ptr, gate_up_tmas_ptr, tiles_ptr, cu_tiles_ptr, gateup_task_map_ptr, num_gateup_waves, num_expert_local, total_num_tokens, intermediate_size, hidden_size, num_padded_tokens, gate_up_weight_scale_lastdim_pad4, num_tokens_per_group_avg, false, use_pdl, stream)</code> |
| <a id="decision-d404ddb6e4f2"></a><code>group_gemm::group_gemm_fp8_async</code> | <code>group_gemm_fp8_async( down_output_ptr, down_input_ptr, down_weight_ptr, seqlens_ptr, cu_seqlens_ptr, down_scale_ptr, down_tmas_ptr, tiles_ptr, cu_tiles_ptr, down_task_map_ptr, num_down_waves, num_expert_local, total_num_seq, hidden_size, intermediate_size / 2, num_seq_per_group_avg, false, use_pdl, stream)</code> |
| <a id="decision-a405bf3fdab6"></a><code>group_gemm::group_gemm_fp8_async</code> | <code>group_gemm_fp8_async(gate_up_output_ptr, gate_up_input_ptr, gate_up_weight_ptr, seqlens_ptr, cu_seqlens_ptr, gate_up_scale_ptr, gate_up_tmas_ptr, tiles_ptr, cu_tiles_ptr, gateup_task_map_ptr, num_gateup_waves, num_expert_local, total_num_seq, intermediate_size, hidden_size, num_seq_per_group_avg, false, use_pdl, stream)</code> |
| <a id="decision-c7a7aca82bd8"></a><code>norm::GemmaFusedAddRMSNorm</code> | <code>GemmaFusedAddRMSNorm( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;c_type*&gt;(residual.data_ptr()), static_cast&lt;c_type*&gt;(weight.data_ptr()), batch_size, hidden_size, input.stride(0), residual.stride(0), eps, enable_pdl, stream) → → status</code> |
| <a id="decision-34853e648ea8"></a><code>norm::GemmaRMSNorm</code> | <code>GemmaRMSNorm( static_cast&lt;c_type*&gt;(input.data_ptr()), static_cast&lt;c_type*&gt;(weight.data_ptr()), static_cast&lt;c_type*&gt;(output.data_ptr()), batch_size, hidden_size, input.stride(0), output.stride(0), eps, enable_pdl, stream) → → status</code> |
| <a id="decision-f9cf90e5d5de"></a><code>runner-&gt;gemm</code> | <code>gemm(fp8_input, shape_k, // input with leading dimension fp8_weight, shape_k, // weight with leading dimension bf16_output, shape_n, // output with leading dimension shape_m, shape_n, shape_k, scales_a_ptr, scales_b_ptr, stream) → (input_is_fp8 &amp;&amp; weight_is_fp8)</code> <br> <code>gemm(output_ptr, input_ptr, weight_ptr, shape_m, shape_n, shape_k, stream, scales_a_ptr, scales_b_ptr) → (input_is_fp8 &amp;&amp; weight_is_fp8)</code> |
| <a id="decision-10e5aa93deec"></a><code>s.wait_stream</code> | <code>s.wait_stream(torch.cuda.current_stream()) → capture_graph</code> <br> <code>s.wait_stream(torch.cuda.current_stream()) → hasattr(torch.cuda, 'CUDAGraph') → TestAPILogging.test_cuda_graph_compatibility</code> <br> <code>s.wait_stream(torch.cuda.current_stream()) → use_cuda_graph → bench_gpu_time_with_cupti</code> |
| <a id="decision-155dd814b863"></a><code>smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic_async</code> | <code>smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic_async( y_ptr, lse_ptr, split_out_ptr, task_map_ptr, q_ptr, kcache_ptr, vcache_ptr, block_ids_ptr, num_seq_kvcache_ptr, qscale_ptr, kscale_ptr, vscale_ptr, split_flag_ptr, new_kv_included, splitk, splitk_min_len, consumers, num_batch, num_seq_q, num_head_q, num_head_k, num_head_v, num_dim_qk, num_dim_v, num_kvcache_blocks, block_size, num_seq_max_blocks, qscale_pad_stride, ldY, ldQ, kcache_block_stride, kcache_token_stride, kcache_head_stride, vcache_block_stride, vcache_token_stride, vcache_head_stride, stream) → (num_dim_qk == 128) / (quant_type == 0) / (quant_type == 1) / (task_map_ptr) → 返回给调用者</code> |
| <a id="decision-563b45ce4a77"></a><code>smallm_fp8_qpertoken_perhead_kvpertensor_dim128_static_async</code> | <code>smallm_fp8_qpertoken_perhead_kvpertensor_dim128_static_async( y_ptr, lse_ptr, split_out_ptr, task_map_ptr, q_ptr, kcache_ptr, vcache_ptr, block_ids_ptr, num_seq_kvcache_ptr, qscale_ptr, kscale_ptr, vscale_ptr, split_flag_ptr, new_kv_included, splitk, splitk_min_len, consumers, num_batch, num_seq_q, num_head_q, num_head_k, num_head_v, num_dim_qk, num_dim_v, num_kvcache_blocks, block_size, num_seq_max_blocks, qscale_pad_stride, ldY, ldQ, kcache_block_stride, kcache_token_stride, kcache_head_stride, vcache_block_stride, vcache_token_stride, vcache_head_stride, stream) → (num_dim_qk == 128) / (quant_type == 0) / (quant_type == 1) / (task_map_ptr) → 返回给调用者</code> |
| <a id="decision-479425a9d34f"></a><code>streams.append</code> | <code>streams.append(torch.cuda.get_stream_from_external(stream)) → split ∈ resources → create_green_ctx_streams</code> |
| <a id="decision-69100c2b5c21"></a><code>tgv_gemm_impl</code> | <code>tgv_gemm_impl&lt;cutlass_input_type, cutlass_output_type&gt;( mat1_ptr, mat2_ptr, output_ptr, bias_ptr, M, N, K, stride_A_M, stride_A_K, stride_A_L, stride_B_N, stride_B_K, stride_B_L, stride_C_M, stride_C_N, stride_C_L, cta_m, cta_n, dma_stage, pdl, stream)</code> |
| <a id="decision-ef99e3cfe953"></a><code>torch.cuda.Stream</code> | <code>torch.cuda.Stream() → hasattr(torch.cuda, 'CUDAGraph') → s</code> <br> <code>torch.cuda.Stream(stream_id=ts.stream_id, device_index=ts.device_index, device_type=ts.device_type) → 返回给调用方</code> |
| <a id="decision-9398fafce119"></a><code>torch.cuda._sleep</code> | <code>torch.cuda._sleep(int(20000000.0)) → i ∈ range(2) ∧ _ ∈ range(num_tests) ∧ barrier is not None → bench_kineto</code> |
| <a id="decision-5fb5103bda82"></a><code>torch.cuda.current_stream</code> | <code>torch.cuda.current_stream() → hasattr(torch.cuda, 'CUDAGraph') → TestAPILogging.test_cuda_graph_compatibility</code> <br> <code>torch.cuda.current_stream(a.device) → stream</code> <br> <code>torch.cuda.current_stream(q.device) → handle</code> |
| <a id="decision-42568cd57204"></a><code>torch.cuda.graph</code> | <code>torch.cuda.graph(graph, stream=capture_stream) → use_graph → bench_us</code> |
| <a id="decision-ebe2d408635d"></a><code>torch.cuda.is_current_stream_capturing</code> | <code>torch.cuda.is_current_stream_capturing() → cached is _MISSING ∧ torch.cuda.is_current_stream_capturing() → 决定真/假分支</code> <br> <code>torch.cuda.is_current_stream_capturing() → isinstance(value, torch.Tensor) ∧ level &gt;= 5 ∧ value.is_cuda and hasattr(torch.cuda, 'is_current_stream_capturing') → is_capturing</code> <br> <code>torch.cuda.is_current_stream_capturing() → tensor is None ∧ torch.cuda.is_current_stream_capturing() → 决定真/假分支</code> |
| <a id="decision-0c58d214d535"></a><code>torch.cuda.stream</code> | <code>torch.cuda.stream(s) → hasattr(torch.cuda, 'CUDAGraph') → TestAPILogging.test_cuda_graph_compatibility</code> |
| <a id="decision-e5e1d878218d"></a><code>torch.ops.symm_mem.stream_write_value32_</code> | <code>torch.ops.symm_mem.stream_write_value32_(peer_signal_pad&#91;rank&#93;, m_start // chunk_size_m, signal_val) → shift ∈ range(1, world_size) ∧ while m_start &lt; M ∧ ¬(Configs.TRANSFER == 'NVSHMEM') ∧ Configs.TRANSFER == 'CE' → broadcast_input</code> |

固定源码示例。[group_gemm_blockwise_fp8.cu L368-L457](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/group_gemm/group_gemm_blockwise_fp8.cu#L368-L457) · [group_gemm_pertensor_fp8.cu L224-L315](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/group_gemm/group_gemm_pertensor_fp8.cu#L224-L315)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-979e1d93649c"></a><code>CuBlasLtMatmulDescriptor</code> | <code>CuBlasLtMatmulDescriptor(CUBLAS_COMPUTE_32F, CUDA_R_32F) → → matmul_desp</code> |
| <a id="decision-95990c92b2ce"></a><code>FLASHINFER_CUBLAS_CHECK</code> | <code>FLASHINFER_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&amp;raw_descriptor)) → → 返回状态交由调用者检查</code> <br> <code>FLASHINFER_CUBLAS_CHECK(destructor(x)) → (x != nullptr) → 返回状态交由调用者检查</code> |
| <a id="decision-a6382fee4bb8"></a><code>bmm.getNumBatchedGemmConfigs</code> | <code>getNumBatchedGemmConfigs() → i &lt; bmm.getNumBatchedGemmConfigs()</code> |
| <a id="decision-b93e90899caa"></a><code>check_gemm1_bias_mn</code> | <code>check_gemm1_bias_mn(gemm1_bias, gemm1_bias_type, args-&gt;num_tokens, args-&gt;top_k, args-&gt;intermediate_size)</code> |
| <a id="decision-5d75a29fd15d"></a><code>cublasCreate</code> | <code>cublasCreate(&amp;handle) → cublas_sgemm</code> |
| <a id="decision-b3f441b94031"></a><code>cublasGemmEx</code> | <code>cublasGemmEx( handle, transa, transb, m, n, k, alpha, A, 〈x〉, lda, B, 〈x〉, ldb, beta, C, 〈x〉, ldc, CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) → → 返回给调用者；x 取 CUDA_R_16BF、CUDA_R_16F</code> <br> <code>cublasGemmEx(g_handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &amp;alpha, B, CUDA_R_16F, N, A, CUDA_R_16F, K, &amp;beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)</code> |
| <a id="decision-3dbfad6e5414"></a><code>cublasGemmEx</code> | <code>cublasGemmEx(g_handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &amp;alpha, B, CUDA_R_16F, K, A, CUDA_R_16F, K, &amp;beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)</code> <br> <code>cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &amp;alpha, B, CUDA_R_32F, N, A, CUDA_R_32F, K, &amp;beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, 〈x〉) → → 返回状态交由调用者检查；x 取 CUBLAS_GEMM_DEFAULT、CUBLAS_GEMM_DEFAULT_TENSOR_OP</code> |
| <a id="decision-0e04e39d0f92"></a><code>cublasGemmEx</code> | <code>cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &amp;alpha_h, d_b, CUDA_R_16F, N, d_a, CUDA_R_16F, K, &amp;beta_h, d_c, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT)</code> <br> <code>cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &amp;alpha_h, d_b, CUDA_R_16F, N, d_a, CUDA_R_16F, K, &amp;beta_h, d_c, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT) → defined(NOTES_V2_HAS_WGMMA)</code> |
| <a id="decision-b48d795d2f35"></a><code>cublasGemmEx</code> | <code>cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &amp;alpha, B, CUDA_R_16F, K, A, CUDA_R_16F, K, &amp;beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) → !defined(NO_CUBLAS_HGEMM_BIN)</code> |
| <a id="decision-cb5f694b24c9"></a><code>cublasLtMatmulAlgoGetHeuristic</code> | <code>cublasLtMatmulAlgoGetHeuristic( lt_handle, matmul_desp.descriptor(), a_desp.descriptor(), b_desp.descriptor(), d_desp.descriptor(), d_desp.descriptor(), preference.descriptor(), 1, &amp;heuristic_result, &amp;returned_result)</code> |
| <a id="decision-ea66103b2305"></a><code>cublasSetMathMode</code> | <code>cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH) → cublas_sgemm_tf32</code> |
| <a id="decision-0c9445c1bc88"></a><code>device.type</code> | <code>device.type != 'cuda' → ¬(device is None) ∧ isinstance(device, torch.device) → 决定真/假分支</code> |
| <a id="decision-e7614db063b8"></a><code>device_index</code> | <code>device_index != torch.cuda.current_device() → 决定真/假分支</code> |
| <a id="decision-db42f2f9172e"></a><code>device_obj.type</code> | <code>device_obj.type != 'cuda' → ¬(device is None) ∧ ¬(isinstance(device, torch.device)) ∧ isinstance(device, str) → 决定真/假分支</code> |
| <a id="decision-123a4cd00f87"></a><code>gemm.getNumGemmConfigs</code> | <code>getNumGemmConfigs() → i &lt; gemm.getNumGemmConfigs()</code> |
| <a id="decision-e1976bed40e5"></a><code>gemm1_bias.has_value</code> | <code>has_value() → (bias_type == batchedGemm::gemm::BiasType::None) → 返回状态交由调用者检查</code> |
| <a id="decision-3fcf83257620"></a><code>gemm::GemmCoord</code> | <code>GemmCoord( problem_size.K, problem_size.R * problem_size.S * problem_size.C, problem_size.N * problem_size.P * problem_size.Q ) → (conv_operator) → 返回给调用者</code> <br> <code>GemmCoord( problem_size.K, problem_size.T * problem_size.R * problem_size.S * problem_size.C, problem_size.N * problem_size.Z * problem_size.P * problem_size.Q ) → (conv_operator) → 返回给调用者</code> |
| <a id="decision-39cd2d4517f7"></a><code>gemm::GemmCoord</code> | <code>GemmCoord( problem_size.N * problem_size.D * problem_size.H * problem_size.W, problem_size.C, problem_size.T * problem_size.R * problem_size.S * problem_size.K ) → (conv_operator) → 返回给调用者</code> <br> <code>GemmCoord( problem_size.N * problem_size.H * problem_size.W, problem_size.C, problem_size.R * problem_size.S * problem_size.K ) → (conv_operator) → 返回给调用者</code> |
| <a id="decision-2fcc32114e1f"></a><code>gemm::GemmCoord</code> | <code>GemmCoord( problem_size.N * problem_size.P * problem_size.Q, problem_size.K, problem_size.R * problem_size.S * problem_size.C / problem_size.groups ) → (conv_operator) → 返回给调用者</code> <br> <code>GemmCoord( problem_size.N * problem_size.Z * problem_size.P * problem_size.Q, problem_size.K, problem_size.T * problem_size.R * problem_size.S * problem_size.C ) → (conv_operator) → 返回给调用者</code> |
| <a id="decision-17a557f22ccc"></a><code>gemm::gemm::GemmInterface</code> | <code>GemmInterface() → (tactic == -1)</code> |
| <a id="decision-b363ccf94015"></a><code>getBf16GemmConfig</code> | <code>getBf16GemmConfig(m, n, k, tactic) → → config</code> |
| <a id="decision-35a8e595d58c"></a><code>getCutlassBf16GemmConfigs</code> | <code>getCutlassBf16GemmConfigs() → → globalConfigs</code> |
| <a id="decision-4d52eaa1f565"></a><code>getCutlassFp8GemmConfigs</code> | <code>getCutlassFp8GemmConfigs() → → globalConfigs</code> |
| <a id="decision-5712048ec732"></a><code>getFp8GemmConfig</code> | <code>getFp8GemmConfig(m, n, k, tactic) → → config</code> |
| <a id="decision-826883df0810"></a><code>hasOptionalGemm1ActivationParams</code> | <code>hasOptionalGemm1ActivationParams(gemm1_alpha, gemm1_beta, gemm1_clamp_limit) → (!hasOptionalGemm1ActivationParams(gemm1_alpha, gemm1_beta, gemm1_clamp_limit))</code> |
| <a id="decision-b5aaee6201df"></a><code>not</code> | <code>not torch.cuda.is_available() or torch.cuda.device_count() == 0 → 决定真/假分支</code> <br> <code>not torch.cuda.is_available() or torch.device(device).type != 'cuda' → 决定真/假分支</code> |
| <a id="decision-880dc8671513"></a><code>nvrtcGetProgramLog</code> | <code>nvrtcGetProgramLog(program, compilation_log.data()) → (get_env&lt;int&gt;("DG_JIT_DEBUG", 0) or compile_result != NVRTC_SUCCESS) ∧ (log_size &gt; 1) → deep_gemm::NVRTCCompiler::compile</code> |
| <a id="decision-4ade9fa220a8"></a><code>tensor.device</code> | <code>tensor.device != device → 决定真/假分支</code> <br> <code>tensor.device != ref.device → 决定真/假分支</code> |
| <a id="decision-bc89eb478c63"></a><code>tensor.has_value</code> | <code>has_value() → (!tensor.has_value())</code> |
| <a id="decision-87d2f2c273f0"></a><code>tgv_gemm</code> | <code>tgv_gemm(mat1, mat2, bias, tactic, out, pdl)</code> |
| <a id="decision-af4f8caf00a2"></a><code>torch.cuda.CUDAGraph</code> | <code>torch.cuda.CUDAGraph() → g1</code> <br> <code>torch.cuda.CUDAGraph() → g2</code> <br> <code>torch.cuda.CUDAGraph() → hasattr(torch.cuda, 'CUDAGraph') → graph</code> |
| <a id="decision-4c4e2da5a87c"></a><code>torch.cuda.Event</code> | <code>torch.cuda.Event(enable_timing=True) → _ ∈ range(iters) → end</code> <br> <code>torch.cuda.Event(enable_timing=True) → _ ∈ range(iters) → start</code> <br> <code>torch.cuda.Event(enable_timing=True) → 〈x〉；x 取 end_event、end_events、start_event、start_events</code> |
| <a id="decision-c528ee797a8b"></a><code>torch.cuda.cudart</code> | <code>torch.cuda.cudart() → mode_ncu and run_idx == 20 → benchmark_config.execute</code> |
| <a id="decision-a6c71cdd6955"></a><code>torch.cuda.get_device_name</code> | <code>torch.cuda.get_device_name(0) → dev_name</code> <br> <code>torch.cuda.get_device_name(0) → device_name</code> <br> <code>torch.cuda.get_device_name(0) → gpu_name</code> <br> <code>torch.cuda.get_device_name(0) → main</code> <br> <code>torch.cuda.get_device_name(0) → torch.cuda.is_available() → 返回给调用方</code> <br> <code>torch.cuda.get_device_name(torch.cuda.current_device()) → meta&#91;'gpu'&#93;</code> |
| <a id="decision-93ccaa6e94fe"></a><code>torch.cuda.get_rng_state</code> | <code>torch.cuda.get_rng_state() → rng_state is not None → cur_rng_state</code> |
| <a id="decision-1173ad9b341e"></a><code>torch.cuda.graph</code> | <code>torch.cuda.graph(graph, pool=mempool) → capture_graph</code> <br> <code>torch.cuda.graph(timed_graph) → _bench_cuda_graph_l2_rotate</code> |
| <a id="decision-03c32aecdc87"></a><code>torch.cuda.is_initialized</code> | <code>torch.cuda.is_initialized() → not (torch.cuda.is_available() and torch.cuda.is_initialized()) → 决定真/假分支</code> |
| <a id="decision-b9fef90190bd"></a><code>torch.cuda.manual_seed</code> | <code>torch.cuda.manual_seed(41) → make_inputs</code> |
| <a id="decision-8e59c39ac9d4"></a><code>torch.cuda.manual_seed_all</code> | <code>torch.cuda.manual_seed_all(0) → main</code> |
| <a id="decision-745dfc8a11b8"></a><code>torch.cuda.nvtx.range</code> | <code>torch.cuda.nvtx.range(f'append model={model_name}, seqlens={seqlens}') → main.fn</code> <br> <code>torch.cuda.nvtx.range(f'convert model={model_name}, seqlens={seqlens}') → main.fn_convert</code> |
| <a id="decision-138d088c963a"></a><code>torch.cuda.nvtx.range_pop</code> | <code>torch.cuda.nvtx.range_pop() → _ ∈ range(iters) ∧ nvtx_label is not None → bench_us</code> |
| <a id="decision-f5c2b66d5b49"></a><code>torch.cuda.nvtx.range_push</code> | <code>torch.cuda.nvtx.range_push('step') → _ ∈ range(n_timed) → run_method_c</code> <br> <code>torch.cuda.nvtx.range_push(f'step:{nvtx_label}') → _ ∈ range(iters) ∧ nvtx_label is not None → bench_us</code> |
| <a id="decision-3a35fe71f3d1"></a><code>torch.cuda.set_rng_state</code> | <code>torch.cuda.set_rng_state(cur_rng_state) → rng_state is not None → FlashBlocksparseAttnFun.backward</code> <br> <code>torch.cuda.set_rng_state(rng_state) → rng_state is not None → FlashBlocksparseAttnFun.backward</code> |

固定源码示例。[bmm_fp8.cuh L30-L36](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/gemm/bmm_fp8.cuh#L30-L36) · [fused_dense_cuda.cu L34-L53](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/fused_dense_lib/fused_dense_cuda.cu#L34-L53)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-51a762fd33d6"></a><code>::cublasLtMatmulDescSetAttribute</code> | <code>cublasLtMatmulDescSetAttribute(descriptor(), attr, &amp;value, sizeof(T))</code> |
| <a id="decision-b2868b32d921"></a><code>::cublasLtMatmulPreferenceSetAttribute</code> | <code>cublasLtMatmulPreferenceSetAttribute(descriptor(), attr, &amp;value, sizeof(T))</code> |
| <a id="decision-619f54ef1ea9"></a><code>::cublasLtMatrixLayoutSetAttribute</code> | <code>cublasLtMatrixLayoutSetAttribute(descriptor(), attr, &amp;value, sizeof(T))</code> |
| <a id="decision-9c06cd7decd9"></a><code>CutlassFp4GemmRunner</code> | <code>getWorkspaceSizeImpl(m, n, k, batch_count) → (workspace_hashmap.find(std::make_tuple(m, n, k, batch_count)) == workspace_hashmap.end())</code> |
| <a id="decision-b93076256f1a"></a><code>CutlassMxfp8GemmRunner</code> | <code>getWorkspaceSizeImpl(m, n, k, batch_count) → (workspace_hashmap.find(std::make_tuple(m, n, k, batch_count)) == workspace_hashmap.end())</code> |
| <a id="decision-0f8a573b1479"></a><code>CutlassSegmentGEMMRun</code> | <code>CutlassSegmentGEMMRun&lt;cutlass_t&gt;( workspace_buffer.data_ptr(), get_element_size(workspace_buffer) * workspace_buffer.size(0), all_problems.data_ptr(), batch_size, x_ptr.data_ptr(), w_ptr.data_ptr(), y_ptr.data_ptr(), x_ld.data_ptr(), w_ld.data_ptr(), y_ld.data_ptr(), weight_column_major, stream)</code> |
| <a id="decision-2f76e67052f3"></a><code>DG_CUBLASLT_CHECK</code> | <code>DG_CUBLASLT_CHECK(cublasLtMatmul(handle, // Light handle desc, // Operation description &amp;alpha, // Alpha b.data_ptr(), layout_a, // A a.data_ptr(), layout_b, // B &amp;beta, // Beta d.data_ptr(), layout_d, // C d.data_ptr(), layout_d, // D &amp;heuristic.algo, // Algorithm workspace.data_ptr(), workspace_bytes, // Workspace stream)) → → 返回状态交由调用者检查</code> |
| <a id="decision-47ed14f93b63"></a><code>DG_CUBLASLT_CHECK</code> | <code>DG_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &amp;fp8_fast_accumulate, sizeof(fp8_fast_accumulate))) → DG_FP8_COMPATIBLE and DG_CUBLASLT_ADVANCED_FEATURES_COMPATIBLE；(a.scalar_type() == torch::kFloat8_e4m3fn) → 返回状态交由调用者检查</code> <br> <code>DG_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_SCALE_TYPE, &amp;scale_type, sizeof(scale_type))) → → 返回状态交由调用者检查</code> |
| <a id="decision-7b22bb1224ca"></a><code>DG_CUBLASLT_CHECK</code> | <code>DG_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &amp;math_sms, sizeof(math_sms))) → DG_CUBLASLT_ADVANCED_FEATURES_COMPATIBLE → 返回状态交由调用者检查</code> <br> <code>DG_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &amp;trans_a, sizeof(trans_a))) → → 返回状态交由调用者检查</code> <br> <code>DG_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &amp;trans_b, sizeof(trans_b))) → → 返回状态交由调用者检查</code> |
| <a id="decision-b349506d7198"></a><code>DG_CUBLASLT_CHECK</code> | <code>DG_CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &amp;workspace_bytes, sizeof(workspace_bytes))) → → 返回状态交由调用者检查</code> <br> <code>DG_CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &amp;reduction_scheme_mask, sizeof(reduction_scheme_mask))) → → 返回状态交由调用者检查</code> |
| <a id="decision-cb6a555ea6b4"></a><code>DG_CUBLASLT_CHECK</code> | <code>DG_CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &amp;batch_count.value(), sizeof(batch_count.value()))) → (batch_count.has_value()) → 返回状态交由调用者检查</code> <br> <code>DG_CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &amp;batch_offset_int64, sizeof(batch_offset_int64))) → (batch_count.has_value()) → 返回状态交由调用者检查</code> |
| <a id="decision-ac682580642d"></a><code>FLASHINFER_CUBLAS_CHECK</code> | <code>FLASHINFER_CUBLAS_CHECK( ::〈x〉(descriptor(), attr, &amp;value, sizeof(T))) → → 返回状态交由调用者检查；x 取 cublasLtMatmulDescSetAttribute、cublasLtMatmulPreferenceSetAttribute、cublasLtMatrixLayoutSetAttribute</code> |
| <a id="decision-aeaf41a3c152"></a><code>RunCutlassMLAPagedAttention</code> | <code>RunCutlassMLAPagedAttention&lt;cutlass_in, cutlass_out&gt;( workspace, out, lse, q_nope_pe, ckv_kpe_cache, kv_lens, page_table, batches, page_count_per_seq, page_count_total, page_size, device_index, stream, inv_o_scale) → (encode_dlpack_dtype(in_dtype) == encode_dlpack_dtype(out_dtype))</code> |
| <a id="decision-767085b5274a"></a><code>RunCutlassMLAPagedAttention</code> | <code>RunCutlassMLAPagedAttention&lt;cutlass_t, cutlass_t&gt;( workspace, out, lse, q_nope_pe, ckv_kpe_cache, kv_lens, page_table, batches, page_count_per_seq, page_count_total, page_size, device_index, stream, inv_o_scale) → (encode_dlpack_dtype(in_dtype) == encode_dlpack_dtype(out_dtype))</code> |
| <a id="decision-d07f43216495"></a><code>alloc_tensor</code> | <code>alloc_tensor({intermediate_size_factor * args-&gt;intermediate_size / 128, workspace.total_max_padded_tokens}, dl_float32, hidden_states.device()) → (quantization_type == Fp8QuantizationType::DeepSeekFp8) → gemm1_output_scale</code> <br> <code>alloc_tensor({required_workspace_size}, DLDataType{kDLInt, 8, 1}, mat1.device()) → (provided_workspace_size &lt; required_workspace_size)</code> |
| <a id="decision-61cb5d748e9b"></a><code>alloc_tensor</code> | <code>alloc_tensor({required_workspace_size}, dl_int8, a.device()) → (provided_workspace_size &lt; required_workspace_size) → new_workspace</code> <br> <code>alloc_tensor({std::get&lt;0&gt;(workspace_sizes)}, dl_int8, hidden_states.device()) → → workspace_fc1</code> <br> <code>alloc_tensor({std::get&lt;1&gt;(workspace_sizes)}, dl_int8, hidden_states.device()) → → workspace_fc2</code> |
| <a id="decision-e889e07a1eab"></a><code>capture_stream.wait_stream</code> | <code>capture_stream.wait_stream(torch.cuda.current_stream()) → TestMoeOutputMemsetInplace.test_cuda_graph_capture</code> |
| <a id="decision-c11d3d7a5705"></a><code>check_k_grouped_packed_ue8m0_tensor</code> | <code>check_k_grouped_packed_ue8m0_tensor(sf, grouped_layout, ks_cpu, gran_k, k_alignment, use_psum_layout) → DG_TENSORMAP_COMPATIBLE；(sf.scalar_type() == torch::kInt and arch_major == 10) → 返回给调用者</code> |
| <a id="decision-d3425dee5281"></a><code>cuTensorMapEncodeTiled</code> | <code>cuTensorMapEncodeTiled(&amp;desc, tmaDataFormat, /*tensorRank=*/dim, gmemAddr, shapes.data(), stridesInBytes.data(), boxDim.data(), tileStrides.data(), /*interleave=*/CU_TENSOR_MAP_INTERLEAVE_NONE, swizzleType, /*l2Promotion=*/CU_TENSOR_MAP_L2_PROMOTION_L2_128B, /*oobFill=*/oobFill)</code> |
| <a id="decision-284fc82fb434"></a><code>cublasLtMatmul</code> | <code>cublasLtMatmul( lt_handle, desc.matmul_desc.descriptor(), &amp;alpha, A, desc.a_layout.descriptor(), B, desc.b_layout.descriptor(), &amp;beta, nullptr, desc.d_layout.descriptor(), D, desc.d_layout.descriptor(), &amp;algo, workspace, workspace_size_in_bytes, stream)</code> |
| <a id="decision-dbd325a6c1ff"></a><code>cublasLtMatmul</code> | <code>cublasLtMatmul( lt_handle, desc.matmul_desc.descriptor(), &amp;alpha, mat2, desc.a_layout.descriptor(), mat1, desc.b_layout.descriptor(), &amp;beta, nullptr, desc.d_layout.descriptor(), out, desc.d_layout.descriptor(), &amp;algo, workspace, workspace_size_in_bytes, stream)</code> |
| <a id="decision-b213785befbf"></a><code>cublasLtMatmul</code> | <code>cublasLtMatmul( lt_handle, matmul_desp.descriptor(), &amp;alpha, A, a_desp.descriptor(), B, b_desp.descriptor(), &amp;beta, nullptr, d_desp.descriptor(), D, d_desp.descriptor(), &amp;heuristic_result.algo, workspace, workspace_size_in_bytes, stream)</code> |
| <a id="decision-0c6e5b742266"></a><code>cublasLtMatmul</code> | <code>cublasLtMatmul(handle, // Light handle desc, // Operation description &amp;alpha, // Alpha b.data_ptr(), layout_a, // A a.data_ptr(), layout_b, // B &amp;beta, // Beta d.data_ptr(), layout_d, // C d.data_ptr(), layout_d, // D &amp;heuristic.algo, // Algorithm workspace.data_ptr(), workspace_bytes, // Workspace stream) → → 返回状态交由调用者检查</code> |
| <a id="decision-509e31321e9d"></a><code>cublasLtMatmul</code> | <code>cublasLtMatmul(handle, desc, &amp;alpha, b.data_ptr(), layout_a, a.data_ptr(), layout_b, &amp;beta, d.data_ptr(), layout_d, d.data_ptr(), layout_d, &amp;heuristic.algo, workspace.data_ptr(), workspace_bytes, stream) → deep_gemm::call_cublaslt_api</code> <br> <code>cublasLtMatmul(ltHandle, &amp;operationDesc, &amp;alpha, A, &amp;Adesc, B, &amp;Bdesc, &amp;beta, C, &amp;Cdesc, C, &amp;Cdesc, &amp;heuristicResult&#91;heuristic&#93;.algo, lt_workspace, workspaceSize, at::cuda::getCurrentCUDAStream()) → status</code> |
| <a id="decision-fd95e6597fa0"></a><code>cublasLtMatmul</code> | <code>cublasLtMatmul(ltHandle, &amp;operationDesc, &amp;alpha, A, &amp;Adesc, B, &amp;Bdesc, &amp;beta, C, &amp;Cdesc, C, &amp;Cdesc, NULL, lt_workspace, workspaceSize, at::cuda::getCurrentCUDAStream()) → status</code> |
| <a id="decision-6daed0f0df0e"></a><code>cublasLtMatmulDescSetAttribute</code> | <code>cublasLtMatmulDescSetAttribute(&amp;operationDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &amp;bgrad, sizeof(bgrad)) → status</code> <br> <code>cublasLtMatmulDescSetAttribute(&amp;operationDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &amp;〈x〉, sizeof(〈x〉)) → (〈x〉 != nullptr) → status；x 取 bgrad、bias</code> <br> <code>cublasLtMatmulDescSetAttribute(&amp;operationDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &amp;epilogue, sizeof(epilogue)) → status</code> |
| <a id="decision-c86e08e0bda2"></a><code>cublasLtMatmulDescSetAttribute</code> | <code>cublasLtMatmulDescSetAttribute(&amp;operationDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &amp;ldc, sizeof(ldc)) → (save_pre_act) → status</code> <br> <code>cublasLtMatmulDescSetAttribute(&amp;operationDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &amp;ldc, sizeof(ldc)) → status</code> <br> <code>cublasLtMatmulDescSetAttribute(&amp;operationDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &amp;pre_act, sizeof(pre_act)) → (save_pre_act) → status</code> |
| <a id="decision-596fb493efbe"></a><code>cublasLtMatmulDescSetAttribute</code> | <code>cublasLtMatmulDescSetAttribute(&amp;operationDesc, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &amp;pre_act, sizeof(pre_act)) → status</code> <br> <code>cublasLtMatmulDescSetAttribute(&amp;operationDesc, CUBLASLT_MATMUL_DESC_TRANSA, &amp;transa, sizeof(transa)) → status</code> <br> <code>cublasLtMatmulDescSetAttribute(&amp;operationDesc, CUBLASLT_MATMUL_DESC_TRANSB, &amp;transb, sizeof(transa)) → status</code> |
| <a id="decision-c2457ef45c3a"></a><code>cublasLtMatmulDescSetAttribute</code> | <code>cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &amp;fp8_fast_accumulate, sizeof(fp8_fast_accumulate)) → (a.scalar_type() == torch::kFloat8_e4m3fn) → deep_gemm::call_cublaslt_api</code> <br> <code>cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &amp;fp8_fast_accumulate, sizeof(fp8_fast_accumulate)) → DG_FP8_COMPATIBLE and DG_CUBLASLT_ADVANCED_FEATURES_COMPATIBLE；(a.scalar_type() == torch::kFloat8_e4m3fn) → 返回状态交由调用者检查</code> |
| <a id="decision-f1aaf904f67d"></a><code>cublasLtMatmulDescSetAttribute</code> | <code>cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_SCALE_TYPE, &amp;scale_type, sizeof(scale_type)) → deep_gemm::call_cublaslt_api</code> <br> <code>cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_SCALE_TYPE, &amp;scale_type, sizeof(scale_type)) → → 返回状态交由调用者检查</code> <br> <code>cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &amp;math_sms, sizeof(math_sms)) → DG_CUBLASLT_ADVANCED_FEATURES_COMPATIBLE → 返回状态交由调用者检查</code> |
| <a id="decision-00a3ca3d92f4"></a><code>cublasLtMatmulDescSetAttribute</code> | <code>cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &amp;math_sms, sizeof(math_sms)) → deep_gemm::call_cublaslt_api</code> <br> <code>cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &amp;trans_a, sizeof(trans_a)) → deep_gemm::call_cublaslt_api</code> <br> <code>cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &amp;trans_a, sizeof(trans_a)) → → 返回状态交由调用者检查</code> |
| <a id="decision-e820ae73abed"></a><code>cublasLtMatmulDescSetAttribute</code> | <code>cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &amp;trans_b, sizeof(trans_b)) → deep_gemm::call_cublaslt_api</code> <br> <code>cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &amp;trans_b, sizeof(trans_b)) → → 返回状态交由调用者检查</code> |
| <a id="decision-9a6b821e0355"></a><code>cublasLtMatmulPreferenceSetAttribute</code> | <code>cublasLtMatmulPreferenceSetAttribute( &amp;preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &amp;workspaceSize, sizeof(workspaceSize)) → status</code> <br> <code>cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &amp;workspace_bytes, sizeof(workspace_bytes)) → deep_gemm::call_cublaslt_api</code> <br> <code>cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &amp;workspace_bytes, sizeof(workspace_bytes)) → → 返回状态交由调用者检查</code> |
| <a id="decision-bf8d0a19c139"></a><code>cublasLtMatmulPreferenceSetAttribute</code> | <code>cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &amp;reduction_scheme_mask, sizeof(reduction_scheme_mask)) → deep_gemm::call_cublaslt_api</code> <br> <code>cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &amp;reduction_scheme_mask, sizeof(reduction_scheme_mask)) → → 返回状态交由调用者检查</code> |
| <a id="decision-1d5a81f3efa7"></a><code>cublasLtMatrixLayoutSetAttribute</code> | <code>cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &amp;batch_count.value(), sizeof(batch_count.value())) → (batch_count.has_value()) → deep_gemm::get_cublaslt_layout</code> <br> <code>cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &amp;batch_count.value(), sizeof(batch_count.value())) → (batch_count.has_value()) → 返回状态交由调用者检查</code> |
| <a id="decision-bb2cadbe522c"></a><code>cublasLtMatrixLayoutSetAttribute</code> | <code>cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &amp;batch_offset_int64, sizeof(batch_offset_int64)) → (batch_count.has_value()) → deep_gemm::get_cublaslt_layout</code> <br> <code>cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &amp;batch_offset_int64, sizeof(batch_offset_int64)) → (batch_count.has_value()) → 返回状态交由调用者检查</code> |
| <a id="decision-42e535d9ed0a"></a><code>flashinfer::bmm_fp8::bmm_fp8_internal_cublaslt</code> | <code>bmm_fp8_internal_cublaslt( workspace_buffer.data_ptr(), workspace_buffer.numel() * get_element_size(workspace_buffer), static_cast&lt;b_type*&gt;(B.data_ptr()), static_cast&lt;a_type*&gt;(A.data_ptr()), static_cast&lt;d_type*&gt;(D.data_ptr()), batch_size, n, m, k, static_cast&lt;float*&gt;(B_scale.data_ptr()), static_cast&lt;float*&gt;(A_scale.data_ptr()), lt_handle, stream) → → status</code> |
| <a id="decision-433e9b374c27"></a><code>flashinfer::mm_bf16_cublaslt::get_algorithms</code> | <code>get_algorithms( static_cast&lt;int&gt;(m), static_cast&lt;int&gt;(n), static_cast&lt;int&gt;(k), d_type, workspace_buffer.numel() * get_element_size(workspace_buffer), lt_handle, algo_buffer.data_ptr(), max_algos)</code> |
| <a id="decision-1b027140fc11"></a><code>flashinfer::mm_bf16_cublaslt::run_with_algo</code> | <code>run_with_algo( static_cast&lt;__nv_bfloat16*&gt;(mat1.data_ptr()), static_cast&lt;__nv_bfloat16*&gt;(mat2.data_ptr()), out.data_ptr(), static_cast&lt;int&gt;(m), static_cast&lt;int&gt;(n), static_cast&lt;int&gt;(k), d_type, workspace_buffer.data_ptr(), workspace_buffer.numel() * get_element_size(workspace_buffer), lt_handle, stream, algo_buffer.data_ptr(), static_cast&lt;int&gt;(algo_idx)) → → status</code> |
| <a id="decision-b4783a8fc57c"></a><code>gemm.run</code> | <code>run(config, workspace, gemmData, static_cast&lt;void*&gt;(stream), multiProcessorCount, true, 〈x〉) → → 返回状态交由调用者检查；x 取 globalTrtllmGenGemmModuleCache、globalTrtllmLowLatencyGemmModuleCache</code> |
| <a id="decision-292b112701ec"></a><code>gemmRunner.gemm</code> | <code>gemm( static_cast&lt;__nv_fp8_e4m3*&gt;(mat1.data_ptr()), static_cast&lt;__nv_fp8_e4m3*&gt;(mat2.data_ptr()), static_cast&lt;float*&gt;(scale_a.data_ptr()), static_cast&lt;float*&gt;(scale_b.data_ptr()), out.data_ptr(), m, n, k, b, gemmConfig, static_cast&lt;char*&gt;(workspace), required_workspace_size, get_stream(mat1.device()))</code> |
| <a id="decision-17124309189f"></a><code>gemmRunner.gemm</code> | <code>gemm(static_cast&lt;__nv_bfloat16*&gt;(mat1.data_ptr()), static_cast&lt;__nv_bfloat16*&gt;(mat2.data_ptr()), out.data_ptr(), m, n, k, b, gemmConfig, static_cast&lt;char*&gt;(workspace), required_workspace_size, get_stream(mat1.device()))</code> |
| <a id="decision-2f97fa42bd31"></a><code>get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor</code> | <code>get_k_grouped_mn_major_tma_aligned_packed_ue8m0_tensor(sf, grouped_layout, ks_cpu, gran_k, k_alignment, use_psum_layout) → DG_TENSORMAP_COMPATIBLE；(sf.scalar_type() == torch::kFloat and arch_major == 10) → 返回给调用者</code> |
| <a id="decision-34043f58cccc"></a><code>get_mn_major_tma_aligned_packed_ue8m0_tensor</code> | <code>get_mn_major_tma_aligned_packed_ue8m0_tensor(broadcasted, psum_layout) → DG_TENSORMAP_COMPATIBLE；(sf.scalar_type() == torch::kFloat and (gran_k == 32 or gran_k == 128) and arch_major == 10) → 返回给调用者</code> |
| <a id="decision-82f48695ad3b"></a><code>get_mn_major_tma_aligned_tensor</code> | <code>get_mn_major_tma_aligned_tensor(sf) → DG_TENSORMAP_COMPATIBLE；(sf.scalar_type() == torch::kFloat and arch_major == 9) → 返回给调用者</code> <br> <code>get_mn_major_tma_aligned_tensor(sf) → DG_TENSORMAP_COMPATIBLE；(sf.scalar_type() == torch::kFloat and gran_mn == 1 and gran_k == 128 and (arch_major == 9 or disable_ue8m0_cast)) → 返回给调用者</code> |
| <a id="decision-6ba07a8ebc3a"></a><code>launchMLAFlashInfer</code> | <code>launchMLAFlashInfer(multiProcessorCount, 1, qScale, qScalePtr, reinterpret_cast&lt;OutputHead*&gt;(output.data_ptr()), reinterpret_cast&lt;InputHead const*&gt;(q.data_ptr()), reinterpret_cast&lt;GMemCacheHead*&gt;(kCacheVLLM.data_ptr()), reinterpret_cast&lt;GMemCacheHead*&gt;(vCacheVLLM.data_ptr()), reinterpret_cast&lt;KVCachePageIndex const*&gt;(kvCachePageList.data_ptr()), maxSeqLen, reinterpret_cast&lt;uint32_t const*&gt;(seqLen.data_ptr()), batchSize, kvCacheScale, kvScalePtr, reinterpret_cast&lt;uint32_t*&gt;(semaphores.data_ptr()), reinterpret_cast&lt;void*&gt;(scratch.data_ptr()), enable_pdl, kv_stride_page, kv_stride_token, kv_stride_head, stream) → MLA_WRAPPER</code> |
| <a id="decision-8761543f10e4"></a><code>make_tma_sf_desc</code> | <code>make_tma_sf_desc(cute::UMMA::Major::MN, l1_acts_sf, config.num_sf_ring_tokens, hidden, config.sf_block_m, kGranK, 1, 0, 0, false, sf_smem_outer_dim) → → tensor_map_l1_acts_sf</code> <br> <code>make_tma_sf_desc(cute::UMMA::Major::MN, l1_weights_sf, intermediate_hidden * 2, hidden, config.block_n, kGranK, num_experts_per_rank, 0, 0, false, sf_smem_outer_dim) → → tensor_map_l1_weights_sf</code> |
| <a id="decision-fdfd345c2f1d"></a><code>make_tma_sf_desc</code> | <code>make_tma_sf_desc(cute::UMMA::Major::MN, l2_acts_sf, config.num_sf_ring_tokens, intermediate_hidden, config.sf_block_m, kGranK, 1, 0, 0, false, sf_smem_outer_dim) → → tensor_map_l2_acts_sf</code> <br> <code>make_tma_sf_desc(cute::UMMA::Major::MN, l2_weights_sf, hidden, intermediate_hidden, config.block_n, kGranK, num_experts_per_rank, 0, 0, false, sf_smem_outer_dim) → → tensor_map_l2_weights_sf</code> |
| <a id="decision-4d4f2c04b6bc"></a><code>runGemm</code> | <code>runGemm&lt;〈x〉&gt;(out, mat1, mat2, m, n, k, b, config, workspace_buffer) → (encode_dlpack_dtype(out.dtype()))；x 取 __nv_bfloat16、float、half</code> <br> <code>runGemm&lt;〈x〉&gt;(out, mat1, mat2, scale_a, scale_b, m, n, k, b, config, workspace_buffer) → (encode_dlpack_dtype(out.dtype()))；x 取 __nv_bfloat16、half</code> |
| <a id="decision-d2ce08169d14"></a><code>tensorrt_llm::common::calculateTotalWorkspaceSize</code> | <code>calculateTotalWorkspaceSize(buffers.data(), buffers.size()) → → 返回给调用者</code> |
| <a id="decision-8998aa9884bf"></a><code>torch.cuda.graph</code> | <code>torch.cuda.graph(graph, stream=capture_stream) → TestMoeOutputMemsetInplace.test_cuda_graph_capture</code> |

固定源码示例。[tvm_ffi_utils.h L356-L358](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/tvm_ffi_utils.h#L356-L358) · [runtime_utils.hpp L247-L267](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/csrc/jit_kernels/impls/runtime_utils.hpp#L247-L267)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-0a8da95a16a3"></a><code>::cutlass::detail::is_major</code> | <code>is_major&lt;ModeIndex, Stride&gt;()</code> <br> <code>is_major&lt;ModeIndex&gt;(Stride{})</code> |
| <a id="decision-74697aaf422a"></a><code>BatchedGemmCoord</code> | <code>BatchedGemmCoord( 1, // M is always 1 (problem_size.n() + tile_size.n() - 1) / tile_size.n(), (problem_size.k() + tile_size.k() - 1) / tile_size.k(), (problem_size.batch() + tile_size.batch() - 1) / tile_size.batch()) → → 返回给调用者</code> |
| <a id="decision-08ee0fe8db0c"></a><code>DG_CUBLASLT_CHECK</code> | <code>DG_CUBLASLT_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, desc, layout_a, layout_b, layout_d, layout_d, pref, 1, &amp;heuristic, &amp;num_heuristic_results)) → → 返回状态交由调用者检查</code> <br> <code>DG_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&amp;layout, type, rows, cols, ld)) → → 返回状态交由调用者检查</code> <br> <code>DG_CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(〈x〉)) → → 返回状态交由调用者检查；x 取 layout_a、layout_b、layout_d</code> |
| <a id="decision-f0bf06e5c5bb"></a><code>FLASHINFER_CUBLAS_CHECK</code> | <code>FLASHINFER_CUBLAS_CHECK( cublasLtMatrixLayoutCreate(&amp;raw_descriptor, type, t ? cols : rows, t ? rows : cols, ld)) → → 返回状态交由调用者检查</code> |
| <a id="decision-a7e92edc4687"></a><code>GemmCoord</code> | <code>GemmCoord( (problem_size.m() + tile_size.m() - 1) / tile_size.m(), (problem_size.n() + tile_size.n() - 1) / tile_size.n(), batch_count % (1 &lt;&lt; 16)) → → 返回给调用者</code> <br> <code>GemmCoord( (problem_size.m() + tile_size.m() - 1) / tile_size.m(), (problem_size.n() + tile_size.n() - 1) / tile_size.n(), 〈x〉) → → 返回给调用者；x 取 partitions、split_k_slices</code> |
| <a id="decision-ff4123ab4e93"></a><code>buf.device</code> | <code>buf.device != qkv.device → (name, buf, expected_shape) ∈ &#91;('q_out', q_out, out_shape_q), ('k_out', k_out, out_shape_k), ('v_out', v_out, out_shape_v)&#93; → 决定真/假分支</code> |
| <a id="decision-8505b0d010a1"></a><code>cublasLtMatmulAlgoGetHeuristic</code> | <code>cublasLtMatmulAlgoGetHeuristic( lt_handle, desc.matmul_desc.descriptor(), desc.a_layout.descriptor(), desc.b_layout.descriptor(), desc.d_layout.descriptor(), desc.d_layout.descriptor(), preference.descriptor(), request_count, results.data(), &amp;returned_count) → → status</code> <br> <code>cublasLtMatmulAlgoGetHeuristic(handle, desc, layout_a, layout_b, layout_d, layout_d, pref, 1, &amp;heuristic, &amp;num_heuristic_results) → deep_gemm::call_cublaslt_api</code> |
| <a id="decision-e701bb087256"></a><code>cublasLtMatmulAlgoGetHeuristic</code> | <code>cublasLtMatmulAlgoGetHeuristic(handle, desc, layout_a, layout_b, layout_d, layout_d, pref, 1, &amp;heuristic, &amp;num_heuristic_results) → → 返回状态交由调用者检查</code> |
| <a id="decision-99bb280d3dd8"></a><code>cublasLtMatrixLayoutCreate</code> | <code>cublasLtMatrixLayoutCreate(&amp;layout, type, rows, cols, ld) → deep_gemm::get_cublaslt_layout</code> <br> <code>cublasLtMatrixLayoutCreate(&amp;layout, type, rows, cols, ld) → → 返回状态交由调用者检查</code> <br> <code>cublasLtMatrixLayoutCreate(&amp;raw_descriptor, type, t ? cols : rows, t ? rows : cols, ld)</code> |
| <a id="decision-b991ab2a8f8b"></a><code>cublasLtMatrixLayoutInit</code> | <code>cublasLtMatrixLayoutInit( &amp;Adesc, abcType, transa == CUBLAS_OP_N ? m : k, transa == CUBLAS_OP_N ? k : m, lda) → status</code> <br> <code>cublasLtMatrixLayoutInit( &amp;Bdesc, abcType, transb == CUBLAS_OP_N ? k : n, transb == CUBLAS_OP_N ? n : k, ldb) → status</code> <br> <code>cublasLtMatrixLayoutInit(&amp;Cdesc, abcType, m, n, ldc) → status</code> |
| <a id="decision-2702691c20ca"></a><code>cudaGetDriverEntryPoint</code> | <code>cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &amp;cuTensorMapEncodeTiled_ptr, cudaEnableDefault, &amp;driver_status) → deep_gemm::get_cuTensorMapEncodeTiled</code> |
| <a id="decision-a4b545c60cf4"></a><code>cudaGetDriverEntryPointByVersion</code> | <code>cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &amp;cuTensorMapEncodeTiled_ptr, 12000, cudaEnableDefault, &amp;driver_status) → deep_gemm::get_cuTensorMapEncodeTiled</code> |
| <a id="decision-08bddbb785f0"></a><code>cute::Layout</code> | <code>Layout&lt;Shape, CustomStride&gt;(shape, stride)</code> |
| <a id="decision-29e9df8c631e"></a><code>cute::safe_div</code> | <code>safe_div(s.stride_, div)</code> |
| <a id="decision-a51d64e43fa5"></a><code>cutlass.const_expr</code> | <code>cutlass.const_expr(cute.rank(tensor.layout) == 〈x〉) → 决定真/假分支；x 取 3、4、5</code> |
| <a id="decision-d08a4ccb52bb"></a><code>cutlass::gemm::GemmCoord</code> | <code>GemmCoord( ((problem.m() - 1 + ThreadblockShape::kM) / ThreadblockShape::kM), ((problem.n() - 1 + ThreadblockShape::kN) / ThreadblockShape::kN), 1) → → 返回给调用者</code> |
| <a id="decision-c953629394b4"></a><code>cutlass::layout::AffineRank2ColumnMajor</code> | <code>cutlass::layout::AffineRank2ColumnMajor({ stride_factor&#91;0&#93;, stride_factor&#91;0&#93; * stride_factor&#91;1&#93; * extent&#91;0&#93; }) → 返回给调用者</code> |
| <a id="decision-e051e04e3c07"></a><code>cutlass::layout::AffineRank2RowMajor</code> | <code>cutlass::layout::AffineRank2RowMajor({ stride_factor&#91;0&#93; * stride_factor&#91;1&#93; * extent&#91;1&#93;, stride_factor&#91;1&#93; }) → 返回给调用者</code> |
| <a id="decision-489720f1541a"></a><code>gemm::GemmCoord</code> | <code>GemmCoord(1, (implicit_gemm_problem_size.n() + tile_size.n() - 1) / tile_size.n(), split_k_slices) → → 返回给调用者</code> |
| <a id="decision-ab7106ff5d47"></a><code>get_cublaslt_layout</code> | <code>get_cublaslt_layout(CUDA_R_16BF, k, m, rhs.stride(1), h, rhs.stride(0)) → → layout_a</code> <br> <code>get_cublaslt_layout(CUDA_R_16BF, k, n, lhs.stride(0), h, lhs.stride(1)) → → layout_b</code> <br> <code>get_cublaslt_layout(CUDA_R_16BF, m, k, rhs.stride(1), h, rhs.stride(0)) → → layout_a</code> <br> <code>get_cublaslt_layout(CUDA_R_16BF, m, n, out.stride(0), h, out.stride(1)) → → layout_d</code> <br> <code>get_cublaslt_layout(cuda_type_a, k, n, rhs.stride(0))</code> <br> <code>get_cublaslt_layout(cuda_type_a, n, k, rhs.stride(1))</code> |
| <a id="decision-44e9c0cdb41b"></a><code>get_cublaslt_layout</code> | <code>get_cublaslt_layout(cuda_type_b, k, m, lhs.stride(0))</code> <br> <code>get_cublaslt_layout(cuda_type_b, m, k, lhs.stride(1))</code> <br> <code>get_cublaslt_layout(cuda_type_d, n, m, out.stride(0)) → → layout_d</code> |
| <a id="decision-a3f1b65b2f23"></a><code>make_tma_3d_desc</code> | <code>make_tma_3d_desc(tensor_a, 〈x〉, b, h, config.layout.block_k, config.storage_config.load_block_m, 1, tensor_a.stride(0), tensor_a.stride(1), config.storage_config.swizzle_a_mode) → → tensor_map_a；x 取 d、r</code> <br> <code>make_tma_3d_desc(tensor_b, r, d, h, config.layout.block_k, config.storage_config.load_block_n, 1, tensor_b.stride(1), tensor_b.stride(0), config.storage_config.swizzle_b_mode) → → tensor_map_b</code> |
| <a id="decision-62bfad2d2365"></a><code>make_tma_3d_desc</code> | <code>make_tma_3d_desc(tensor_b, r, d, h, config.storage_config.load_block_n, config.layout.block_k, 1, tensor_b.stride(1), tensor_b.stride(0), config.storage_config.swizzle_b_mode) → → tensor_map_b</code> <br> <code>make_tma_3d_desc(tensor_d, 〈x〉, b, h, config.storage_config.store_block_n, config.storage_config.store_block_m, 1, tensor_d.stride(0), tensor_d.stride(1), config.storage_config.swizzle_cd_mode) → → tensor_map_cd；x 取 d、r</code> |
| <a id="decision-f82948739000"></a><code>make_tma_a_desc</code> | <code>make_tma_a_desc(major_a, a, m, first_k, config.storage_config.load_block_m, config.layout.block_k, first_k, 1, config.storage_config.swizzle_a_mode) → → tensor_map_a_base</code> <br> <code>make_tma_a_desc(major_a, a, m, k, config.storage_config.load_block_m, config.layout.block_k, k, 1, config.storage_config.swizzle_a_mode) → → tensor_map_a</code> |
| <a id="decision-d6508f89a265"></a><code>make_tma_b_desc</code> | <code>make_tma_b_desc(major_b, b, n, first_k, config.storage_config.load_block_n, config.layout.block_k, first_k, 1, config.storage_config.swizzle_b_mode) → → tensor_map_b_base</code> <br> <code>make_tma_b_desc(major_b, b, n, k, config.storage_config.load_block_n, config.layout.block_k, k, 1, config.storage_config.swizzle_b_mode) → → tensor_map_b</code> |
| <a id="decision-060ad369298a"></a><code>make_tma_sf_desc</code> | <code>make_tma_sf_desc(cute::UMMA::Major::MN, sfa, m, k, config.layout.block_m, config.layout.block_k, 1, 0) → → tensor_map_sfa</code> <br> <code>make_tma_sf_desc(cute::UMMA::Major::MN, sfa, m, sum_sf_k * 128, config.layout.block_m, config.layout.block_k, 1, 0) → → tensor_map_sfa</code> <br> <code>make_tma_sf_desc(cute::UMMA::Major::MN, sfb, n, k, config.layout.block_n, config.layout.block_k, 1, 0) → → tensor_map_sfb</code> |
| <a id="decision-1e415541263c"></a><code>make_tma_sf_desc</code> | <code>make_tma_sf_desc(cute::UMMA::Major::MN, sfb, n, sum_sf_k * 128, config.layout.block_n, config.layout.block_k, 1, 0) → → tensor_map_sfb</code> |
| <a id="decision-9540972c32f3"></a><code>softmax_stats.size</code> | <code>size(-1)</code> <br> <code>size(-2) → → 返回状态交由调用者检查</code> <br> <code>size(i) → i &lt; softmax_stats.ndim()</code> |
| <a id="decision-42cc41157072"></a><code>torch.cuda._set_rng_state_offset</code> | <code>torch.cuda._set_rng_state_offset(offset + offset_increment) → _reserve_large_d_dropout_rng</code> |
| <a id="decision-22dcbd0a8310"></a><code>torch.cuda.cudart</code> | <code>torch.cuda.cudart() → profile ∧ rank == 0 → run_task</code> |
| <a id="decision-f9ea15cd8677"></a><code>torch.cuda.manual_seed</code> | <code>torch.cuda.manual_seed(seed + r + 1000) → r ∈ range(num_ranks) → test_main</code> <br> <code>torch.cuda.manual_seed(seed + rank + 1000) → test_main</code> <br> <code>torch.cuda.manual_seed(seed + rank) → test_main</code> |
| <a id="decision-c0f21b22bc58"></a><code>torch.cuda.manual_seed_all</code> | <code>torch.cuda.manual_seed_all(42) → (hidden_dim, token_num, group_size) ∈ cases ∧ use_oneshot ∈ &#91;True, False&#93; → _run_batch_worker</code> |
| <a id="decision-b02303a92a77"></a><code>z_tensor.stride</code> | <code>stride(1) → (z.has_value())</code> |

固定源码示例。[smxx_cublaslt.hpp L14-L27](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/csrc/jit_kernels/impls/smxx_cublaslt.hpp#L14-L27) · [runtime_utils.hpp L152-L188](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/csrc/jit_kernels/impls/runtime_utils.hpp#L152-L188)

<a id="decide-predicates"></a>

### 元素类型、数值与转换

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-8496dd1b0b46"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-3745b0b3aa6d"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-391c363607fc"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-0efbab08f77d"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (KernelConversionMode == ConversionMode::ConvertAndScale)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-657a1ce0b423"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-11cff79cfcc6"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero) / (is_same_v&lt;DstType, ElementScale&gt;)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-f47c6d44c662"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (is_same_v&lt;DstType, ElementScale&gt;)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-dbb7d4b91ad8"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (k_block == 0)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-f215af23ddd5"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / (Layout::rank == 4) / p &lt; size&lt;3&gt;(tensor)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-02d5ec910f7c"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / (Layout::rank == 4) / p &lt; size&lt;3&gt;(tensor) / i &lt; 5*size&lt;1&gt;(tensor)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-df5b85223980"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / (Layout::rank == 4) / p &lt; size&lt;3&gt;(tensor) / i &lt; digits*size&lt;1&gt;(tensor)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-454f191ae5ab"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / k &lt; size&lt;2&gt;(tensor)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-97fe7c6126c8"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / k &lt; size&lt;2&gt;(tensor) / i &lt; 5*size&lt;1&gt;(tensor)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-44c48a2217df"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / k &lt; size&lt;2&gt;(tensor) / i &lt; digits*size&lt;1&gt;(tensor)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-79b1541e48fb"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / m &lt; size&lt;0&gt;(tensor)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-ca6360575b0e"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / m &lt; size&lt;0&gt;(tensor) / n &lt; size&lt;1&gt;(tensor)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-5633b614f26c"></a><code>(Layout::rank == 1) / m &lt; size(tensor)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-c02db7bc037e"></a><code>(ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-e071d04fe641"></a><code>(ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero) / (is_same_v&lt;DstType, ElementZero&gt;) / (is_same_v&lt;DstType, cutlass::bfloat16_t&gt;) / i &lt; size&lt;1&gt;(dst_vm)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-6a27933855ae"></a><code>(ModeHasScales) / (is_same_v&lt;DstType, ElementScale&gt;) / (is_same_v&lt;DstType, cutlass::bfloat16_t&gt;) / i &lt; size&lt;1&gt;(dst_vm)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-9eb016c8732d"></a><code>(num_rows != size&lt;0&gt;(scale_layout))</code> | <code>mixed_dtype_utils.hpp</code> |
| <a id="decision-e10e1a8629be"></a><code>ii &lt; num_iters / (thread_offset &lt; cute::size&lt;0&gt;(operand_layout))</code> | <code>mixed_dtype_utils.hpp</code> |
| <a id="decision-1b7e5d2b75ae"></a><code>m &lt; size&lt;0&gt;(layout)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-f8c2cca8f7a1"></a><code>m &lt; size&lt;0&gt;(layout) / n &lt; size&lt;1&gt;(layout)</code> | <code>print_tensor.hpp</code> |
| <a id="decision-8ec0ad18e54a"></a><code>n &lt; size&lt;1&gt;(layout)</code> | <code>print_tensor.hpp</code> |

固定源码示例。[tensor_zip.hpp L189-L189](https://github.com/NVIDIA/cutlass/blob/7127592069c2fe01b041e174ba4345ef9b279671/include/cute/tensor_zip.hpp#L189-L189) · [mma_atom.hpp L637-L637](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_atom.hpp#L637-L637)

### 调度、目标与后端

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-39163a668e2b"></a><code>(!problem_shapes.is_host_problem_shape_available()) / group &lt; groups</code> | <code>sm90_tile_scheduler_group.hpp</code> |
| <a id="decision-09f7f88e31e0"></a><code>(ConvKernel::ArchTag::kMinComputeCapability &gt;= 90)</code> | <code>conv_universal_adapter.hpp</code> |
| <a id="decision-b3c847c2aa38"></a><code>(GemmKernel::ArchTag::kMinComputeCapability &gt;= 90)</code> | <code>gemm_universal_adapter.h</code> |
| <a id="decision-c65ccde82056"></a><code>(HAS_Z) / ii &lt; size(tRS_rZ)</code> | <code>sm90_ssd_epilogue.hpp</code> |
| <a id="decision-6a9fa03036b9"></a><code>(Is2SmMma &amp;&amp; size&lt;0&gt;(MmaTileShape_MNK{}) == 128)</code> | <code>sm100_builder.inl</code> |
| <a id="decision-a0a43c59a822"></a><code>(IsAtomic) / (decltype(size&lt;0&gt;(warp_layout_MN))::value &lt;= 1)</code> | <code>sm90_visitor_store_tma_warpspecialized.hpp</code> |
| <a id="decision-fe3cd505bad9"></a><code>(IsAtomic) / (decltype(size&lt;0&gt;(warp_layout_MN))::value &lt;= 1) / (SwapShuffle)</code> | <code>sm90_visitor_store_tma_warpspecialized.hpp</code> |
| <a id="decision-845667c275a9"></a><code>(IsAtomic) / (decltype(size&lt;1&gt;(warp_layout_MN))::value &lt;= 1)</code> | <code>sm90_visitor_store_tma_warpspecialized.hpp</code> |
| <a id="decision-5941774e60ba"></a><code>(IsOverlappingAccum) / (k_tile_count &gt; 0)</code> | <code>sm100_blockscaled_mma_array_warpspecialized.hpp</code> <br> <code>sm100_blockscaled_mma_array_warpspecialized_rcggemm.hpp</code> <br> <code>sm100_blockscaled_mma_warpspecialized.hpp</code> |
| <a id="decision-18882ab66f50"></a><code>(Kernel::ArchTag::kMinComputeCapability &gt;= 90)</code> | <code>ssd.hpp</code> |
| <a id="decision-154af7ab5d13"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales)</code> | <code>sm100_mma_warpspecialized_mixed_input.hpp</code> <br> <code>sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> |
| <a id="decision-6264738f3269"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> |
| <a id="decision-361c1f9fe175"></a><code>(KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> | <code>sm100_mma_warpspecialized_mixed_input.hpp</code> <br> <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> |
| <a id="decision-4dd68d493593"></a><code>(MajorMode == Major::MN)</code> | <code>mma_traits_sm90_gmma.hpp</code> |
| <a id="decision-007ab6de805c"></a><code>(MajorMode == Major::MN) / (MajorMode == Major::K)</code> | <code>mma_traits_sm90_gmma.hpp</code> |
| <a id="decision-b4d5ef7509ea"></a><code>(MajorMode == UMMA::Major::MN) / (MajorMode == UMMA::Major::K)</code> | <code>mma_traits_sm100.hpp</code> |
| <a id="decision-92b325256ac4"></a><code>(MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm120_common.inl</code> |
| <a id="decision-9c3be8c63d1e"></a><code>(MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm120_common.inl</code> |
| <a id="decision-6c26a7ac0349"></a><code>(MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW32_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm120_common.inl</code> |
| <a id="decision-285e3d904dbc"></a><code>(MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm120_common.inl</code> |
| <a id="decision-3bfc8ac9a335"></a><code>(MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm120_common.inl</code> |
| <a id="decision-3a1f6fb1a59d"></a><code>(MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm120_common.inl</code> |
| <a id="decision-cf8d1c99a897"></a><code>(ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> | <code>sm100_mma_warpspecialized_mixed_input.hpp</code> |
| <a id="decision-f626bf0a881d"></a><code>(NumBuffersA == 0)</code> | <code>dist_gemm_base_schedule.hpp</code> |
| <a id="decision-5f1333830a6e"></a><code>(NumBuffersB == 0)</code> | <code>dist_gemm_base_schedule.hpp</code> |
| <a id="decision-5b10e21a57e0"></a><code>(Operator::ArchTag::kMinComputeCapability == 90)</code> | <code>gemm_operation_3x.hpp</code> |
| <a id="decision-d70b67464ac1"></a><code>(Operator::ArchTag::kMinComputeCapability &gt;= 90)</code> | <code>grouped_gemm_operation_3x.hpp</code> |
| <a id="decision-485ba5d9df9a"></a><code>(ScaleMsPerTile == 1 &amp;&amp; ScaleNsPerTile &gt; 1)</code> | <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> <br> <code>sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-d6e7b4d67576"></a><code>(ScaleMsPerTile &gt; 1 &amp;&amp; ScaleNsPerTile == 1)</code> | <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> <br> <code>sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-455e41ea08e2"></a><code>(ScaleMsPerWave == 1 &amp;&amp; ScaleNsPerTile &gt; 1)</code> | <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-beb7b901191b"></a><code>(ScaleMsPerWave &gt; 1 &amp;&amp; ScaleNsPerTile == 1)</code> | <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-f7fc84ea1907"></a><code>(cute::is_base_of_v&lt;KernelSchedule2Sm, BuilderScheduleTag&gt; ) / (cute::is_base_of_v&lt;KernelSchedule1Sm, BuilderScheduleTag&gt; ) / (cute::is_same_v&lt;BuilderScheduleTag, KernelScheduleAuto&gt;) / (cute::is_static_v&lt;ClusterShape_MNK&gt;) / (cute::get&lt;0&gt;(ClusterShape_MNK{}) % 2 == 0 &amp;&amp; cute::size&lt;0&gt;(TileShape_MNK{}) % 128 == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-7049cf9e2ce1"></a><code>(cute::is_base_of_v&lt;KernelSchedule2Sm, BuilderScheduleTag&gt; ) / (cute::is_base_of_v&lt;KernelSchedule1Sm, BuilderScheduleTag&gt; ) / (cute::is_same_v&lt;BuilderScheduleTag, KernelScheduleAuto&gt;) / (cute::is_static_v&lt;ClusterShape_MNK&gt;) / (cute::size&lt;0&gt;(ClusterShape_MNK{}) % 2 == 0 &amp;&amp; cute::size&lt;0&gt;(TileShape_MNK{}) % 128 == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-9ba48e3c085c"></a><code>(cute::is_base_of_v&lt;KernelSchedule2Sm, BuilderScheduleTag&gt; ) / (cute::is_base_of_v&lt;KernelSchedule1Sm, BuilderScheduleTag&gt; ) / (cute::is_same_v&lt;BuilderScheduleTag, KernelScheduleSm100Blockwise&gt;) / (cute::is_static_v&lt;ClusterShape_MNK&gt;) / (cute::size&lt;0&gt;(ClusterShape_MNK{}) % 2 == 0 &amp;&amp; cute::size&lt;0&gt;(TileShape_MNK{}) % 128 == 0)</code> | <code>sm100_blockwise_umma_builder.inl</code> |
| <a id="decision-d2699512d601"></a><code>(cute::is_base_of_v&lt;KernelSchedule2Sm, KernelScheduleType&gt; ) / (cute::is_base_of_v&lt;KernelSchedule1Sm, KernelScheduleType&gt; ) / (cute::is_same_v&lt;KernelScheduleType, KernelScheduleAuto&gt;) / (cute::is_static_v&lt;ClusterShape_MNK&gt;) / (cute::size&lt;0&gt;(ClusterShape_MNK{}) % 2 == 0 &amp;&amp; cute::size&lt;0&gt;(TileShape_MNK{}) % 128 == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-c6998e17aa98"></a><code>(cute::is_same_v&lt;GmemTiledCopyA, SM90_TMA_LOAD_MULTICAST&gt;) / n &lt; size&lt;1&gt;(block_layout)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> <br> <code>sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> <br> <code>sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-675839b30bde"></a><code>(cute::is_same_v&lt;GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST&gt;) / m &lt; size&lt;0&gt;(block_layout)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> <br> <code>sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> <br> <code>sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-d8500d7560ec"></a><code>(cute::is_same_v&lt;KernelScheduleType, KernelImplicitTmaWarpSpecialized2SmSm100&gt;) / (cute::is_same_v&lt;KernelScheduleType, KernelImplicitTmaWarpSpecialized1SmSm100&gt;) / (cute::is_same_v&lt;KernelScheduleType, KernelScheduleAuto&gt;) / (cute::is_static_v&lt;ClusterShape_MNK&gt;) / (cute::size&lt;0&gt;(ClusterShape_MNK{}) % 2 == 0 &amp;&amp; cute::size&lt;0&gt;(TileShape_MNK{}) % 128 == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-0052135b220f"></a><code>(cute::rank(ProblemShape{}) == 4)</code> | <code>sm70_gemm.hpp</code> |
| <a id="decision-a50dcc313fd5"></a><code>(cute::size(UnimodalClusterShape{}) == 1)</code> | <code>sm90_common.inl</code> |
| <a id="decision-06e0354abb29"></a><code>(cute::size(atom_thr_id) == 2)</code> | <code>sm100_common.inl</code> |
| <a id="decision-f16d07875d59"></a><code>(cute::size(atom_thr_id) == 2) / (!IsDynamicCluster)</code> | <code>sm100_common.inl</code> |
| <a id="decision-f2adf9f3f27f"></a><code>(cute::size(atom_thr_id) == 2) / (!IsDynamicCluster) / (cute::size&lt;0&gt;(cluster_shape_mnk) == 2)</code> | <code>sm100_common.inl</code> |
| <a id="decision-f6318dcf81f7"></a><code>(cute::size(atom_thr_id) == 2) / (!IsDynamicCluster) / (cute::size&lt;1&gt;(cluster_shape_mnk) == 1)</code> | <code>sm100_common.inl</code> |
| <a id="decision-54bf5699cbe1"></a><code>(cute::size(atom_thr_id) == 2) / (size(atom_thr_id) == 1)</code> | <code>sm100_blockscaled_umma_builder.inl</code> |
| <a id="decision-6d90075e881c"></a><code>(cute::size(atom_thr_id) == 2) / (size(atom_thr_id) == 1) / (!IsDynamicCluster)</code> | <code>sm100_common.inl</code> |
| <a id="decision-988433b6b71d"></a><code>(decltype(cute::rank(tC_rAux))::value == 5)</code> | <code>sm90_visitor_compute_tma_warpspecialized.hpp</code> |
| <a id="decision-c1eb575e49cb"></a><code>(driver_version &lt;= 13010) / (cute::bits_to_bytes( cute::cosize(gtensor.layout()) * cute::sizeof_bits&lt;typename GEngine::value_type&gt;::value) &lt; 131072)</code> | <code>copy_traits_sm90_tma.hpp</code> |
| <a id="decision-36077ea25dee"></a><code>(driver_version &lt;= 13010) / (cute::bits_to_bytes( cute::cosize(tensor_cwhdn.layout()) * cute::sizeof_bits&lt;typename EngineA::value_type&gt;::value) &lt; 131072)</code> | <code>copy_traits_sm90_im2col.hpp</code> |
| <a id="decision-9eb2a4445123"></a><code>(epi_m == 0 &amp;&amp; epi_n == 0 &amp;&amp; issue_tma_load)</code> | <code>sm100_visitor_compute_tma_warpspecialized.hpp</code> |
| <a id="decision-b1a1f0dd72fa"></a><code>(epi_m == 0 &amp;&amp; epi_n == 0)</code> | <code>sm100_visitor_compute_tma_warpspecialized.hpp</code> |
| <a id="decision-8c3f11532783"></a><code>(epi_m == 0 &amp;&amp; epi_n == 0) / i &lt; size(tSR_rAlpha_flt)</code> | <code>sm100_visitor_compute_tma_warpspecialized.hpp</code> |
| <a id="decision-c5f86ae7594c"></a><code>(epi_m == 0 &amp;&amp; epi_n == 0) / i &lt; size(tSR_rAlpha_flt) / (get&lt;1&gt;(tSR_cAlpha_flt(i)) &gt;= size&lt;1&gt;(CtaTileShapeMNK{}))</code> | <code>sm100_visitor_compute_tma_warpspecialized.hpp</code> |
| <a id="decision-33575042920c"></a><code>(epi_m == 0)</code> | <code>sm90_visitor_load_tma_warpspecialized.hpp</code> |
| <a id="decision-9f4df40c0960"></a><code>(epi_tile_m * epi_tile_n &gt; mma_tile_m * mma_tile_n)</code> | <code>sm90_epilogue_array_tma_warpspecialized.hpp</code> <br> <code>sm90_epilogue_tma_warpspecialized.hpp</code> |
| <a id="decision-877f69032181"></a><code>(epilogue_op.is_source_needed()) / i &lt; size(tTR_gC_real)</code> | <code>sm100_epilogue_array_planar_complex_nosmem.hpp</code> |
| <a id="decision-43dda4b1355a"></a><code>(group_info.start_linear_idx + group_info.total_tiles &lt;= linear_idx) / (is_tuple&lt;decltype(cute::shape&lt;0&gt;(problem_shapes&#91;group_info.group_idx&#93;))&gt;::value &#124;&#124; is_tuple&lt;decltype(cute::shape&lt;1&gt;(problem_shapes&#91;group_info.group_idx&#93;))&gt;::value)</code> | <code>sm90_tile_scheduler_group.hpp</code> |
| <a id="decision-d1a053c9a0fb"></a><code>(i == size(tTMEM_LOADrS) - kReleasePipeCount)</code> | <code>sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp</code> |
| <a id="decision-7f5baa1fa513"></a><code>(is_2sm_mma) / (!skip) / (cute::is_static_v&lt;ClusterShape&gt; and size(ClusterShape{}) == 1)</code> | <code>sm100_pipeline.hpp</code> |
| <a id="decision-6a5886f36f3e"></a><code>(is_initializing_warp) / (cute::size(cluster_shape) &gt; 1)</code> | <code>sm90_pipeline.hpp</code> |
| <a id="decision-b589b4a022f7"></a><code>(is_last_tile) / i &lt; size(tTR_rAcc)</code> | <code>sm100_fmha_mla_tma_warpspecialized.hpp</code> |
| <a id="decision-b1d23186e894"></a><code>(is_participant.main_load) / (is_participant.sched) / (is_participant.tensor_map_updater) / (is_participant.mma) / (is_participant.epi_load) / (IsOverlappingAccum) / (size&lt;2&gt;(problem_shape_MNKL) &gt; 0)</code> | <code>sm100_gemm_array_tma_warpspecialized.hpp</code> |
| <a id="decision-6e68483f5dea"></a><code>(is_same_v&lt;OpClass, arch::OpClassBlockScaledTensorOp&gt; &amp;&amp; is_same_v&lt;EpilogueTileType, EpilogueTileAuto&gt; &amp;&amp; size&lt;1&gt;(CtaTileShape_MNK{}) == 256)</code> | <code>sm100_builder.inl</code> |
| <a id="decision-6f67c460ebbe"></a><code>(is_same_v&lt;OpClass, arch::OpClassBlockScaledTensorOp&gt; &amp;&amp; is_same_v&lt;EpilogueTileType, EpilogueTileAuto&gt; &amp;&amp; size&lt;1&gt;(CtaTileShape_MNK{}) == 256) / (is_same_v&lt;EpilogueTileType, EpilogueTileAuto&gt;)</code> | <code>sm100_builder.inl</code> |
| <a id="decision-fbbc15be4410"></a><code>(iter_count &gt; 0)</code> | <code>sm100_fmha_bwd_mla_kernel_tma_warpspecialized.hpp</code> |
| <a id="decision-523ae4f10895"></a><code>(k_block == size&lt;2&gt;(tCrA) - 1)</code> | <code>sm90_mma_multistage_gmma_rs_warpspecialized.hpp</code> |
| <a id="decision-85e7476b7518"></a><code>(k_residue != 0 &amp;&amp; k_tile_count &gt; 0)</code> | <code>sm100_mma_cpasync_warpspecialized.hpp</code> |
| <a id="decision-c6e6acf32721"></a><code>(k_residue != 0)</code> | <code>sm100_blockscaled_mma_mixed_tma_cpasync_warpspecialized.hpp</code> <br> <code>sm100_mma_mixed_tma_cpasync_warpspecialized.hpp</code> |
| <a id="decision-7ce385511e28"></a><code>(k_tile_count &gt; 0)</code> | <code>sm100_blockscaled_mma_array_warpspecialized.hpp</code> <br> <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-8e92644513ee"></a><code>(k_tile_count &gt; 0) / (ScaleMsPerTile == 1 &amp;&amp; ScaleNsPerTile &gt; 1)</code> | <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-fd97b0faac78"></a><code>(k_tile_count &gt; 0) / (ScaleMsPerTile &gt; 1 &amp;&amp; ScaleNsPerTile == 1)</code> | <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-f46d5dcd8ce4"></a><code>(k_tile_count &gt; 0) / (ScaleMsPerWave == 1 &amp;&amp; ScaleNsPerTile &gt; 1)</code> | <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-df7e9d6489be"></a><code>(k_tile_count &gt; 0) / (ScaleMsPerWave &gt; 1 &amp;&amp; ScaleNsPerTile == 1)</code> | <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-f2aa7c681de4"></a><code>(lane_predicate == 1) / (cute::is_same_v&lt;typename CollectiveMmaQK::GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST&gt;) / m &lt; size&lt;0&gt;(block_layout)</code> | <code>fmha_collective_tma_warpspecialized.hpp</code> |
| <a id="decision-a3ac6815c427"></a><code>(lane_predicate) / (cute::is_same_v&lt;GmemTiledCopyA, SM90_TMA_LOAD_IM2COL_MULTICAST&gt; &#124;&#124; cute::is_same_v&lt;GmemTiledCopyA, SM90_TMA_LOAD_MULTICAST&gt;) / n &lt; size&lt;1&gt;(block_layout)</code> | <code>sm90_implicit_gemm_gmma_ss_warpspecialized.hpp</code> |
| <a id="decision-295410fb0837"></a><code>(lane_predicate) / (cute::is_same_v&lt;GmemTiledCopyA, SM90_TMA_LOAD_MULTICAST&gt;) / n &lt; size&lt;1&gt;(block_layout)</code> | <code>sm120_mma_tma.hpp</code> <br> <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> <br> <code>sm90_mma_tma_gmma_rs_warpspecialized.hpp</code> <br> <code>sm90_mma_tma_gmma_ss_warpspecialized.hpp</code> <br> <code>sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp</code> <br> <code>sm90_mma_tma_gmma_ss_warpspecialized_with_prefetch.hpp</code> |
| <a id="decision-9cb86b1c647b"></a><code>(lane_predicate) / (cute::is_same_v&lt;GmemTiledCopyB, SM90_TMA_LOAD_IM2COL_MULTICAST&gt; &#124;&#124; cute::is_same_v&lt;GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST&gt;) / m &lt; size&lt;0&gt;(block_layout)</code> | <code>sm90_implicit_gemm_gmma_ss_warpspecialized.hpp</code> |
| <a id="decision-4fdec172d537"></a><code>(lane_predicate) / (cute::is_same_v&lt;GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST&gt;) / m &lt; size&lt;0&gt;(block_layout)</code> | <code>sm120_mma_tma.hpp</code> <br> <code>sm90_mma_array_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> <br> <code>sm90_mma_tma_gmma_rs_warpspecialized.hpp</code> <br> <code>sm90_mma_tma_gmma_ss_warpspecialized.hpp</code> <br> <code>sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp</code> <br> <code>sm90_mma_tma_gmma_ss_warpspecialized_with_prefetch.hpp</code> |
| <a id="decision-47101b455d1e"></a><code>(linear_idx &gt;= group_info.total_tiles + group_info.start_linear_idx) / (group_info.group_idx &lt; total_problem_groups) / (is_tuple&lt;decltype(cute::shape&lt;0&gt;(cached_problem_shapes&#91;0&#93;))&gt;::value &#124;&#124; is_tuple&lt;decltype(cute::shape&lt;1&gt;(cached_problem_shapes&#91;0&#93;))&gt;::value)</code> | <code>sm90_tile_scheduler_group.hpp</code> |
| <a id="decision-77858a5461f9"></a><code>(major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-7687a2b662b6"></a><code>(major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-45174def7a8a"></a><code>(major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-3c8fec5b32b0"></a><code>(major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-70b8c97b8bf3"></a><code>(major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (size(BLK_MN{}) % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-21e9820e2400"></a><code>(major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-5ea328db8488"></a><code>(major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-8b66236a7bb1"></a><code>(major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-01a2ec59b2e3"></a><code>(major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-c0ec9aa903b6"></a><code>(major == GMMA::Major::MN) / (major == GMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-5718325511ac"></a><code>(major == GMMA::Major::MN) / (major == GMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-689e8dcb6d60"></a><code>(major == GMMA::Major::MN) / (major == GMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW32_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-86573bb2f615"></a><code>(major == GMMA::Major::MN) / (major == GMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-ee3bfe967e76"></a><code>(major == GMMA::Major::MN) / (major == GMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-21b6e1c51a5d"></a><code>(major == GMMA::Major::MN) / (major == GMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-e5115878651b"></a><code>(major == GMMA::Major::MN) / (major == GMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-87c2e2612137"></a><code>(major == GMMA::Major::MN) / (major == GMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-196e8a2f39ae"></a><code>(major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-50071ad7bfdc"></a><code>(major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-6a59c54838f2"></a><code>(major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (sizeof(ElementType) == 1 &#124;&#124; sizeof(ElementType) == 2) / (sizeof(ElementType) == 1 &amp;&amp; is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-bf64b61b5216"></a><code>(major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (sizeof(ElementType) == 1 &#124;&#124; sizeof(ElementType) == 2) / (sizeof(ElementType) == 1 &amp;&amp; is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-5ba91fae8034"></a><code>(major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (sizeof(ElementType) == 1 &#124;&#124; sizeof(ElementType) == 2) / (sizeof(ElementType) == 1 &amp;&amp; is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-59890dade4be"></a><code>(major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (sizeof(ElementType) == 1 &#124;&#124; sizeof(ElementType) == 2) / (sizeof(ElementType) == 1 &amp;&amp; is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-68a0bec8fb44"></a><code>(major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4 &amp;&amp; (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_32B_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)))</code> | <code>sm100_common.inl</code> |
| <a id="decision-d1a0b48415fd"></a><code>(major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4 &amp;&amp; (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_32B_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0))) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-e5d5d0777ef2"></a><code>(major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4 &amp;&amp; (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_32B_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0))) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-fb8efed6cf94"></a><code>(major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4 &amp;&amp; (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_32B_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0))) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-868db7a6ddaf"></a><code>(major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4 &amp;&amp; (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_32B_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0))) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-26e57ae4142d"></a><code>(major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4))</code> | <code>sm100_common.inl</code> |
| <a id="decision-8a867aa896cd"></a><code>(major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4)) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-93568240d0e4"></a><code>(major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4)) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-adcd4bde208a"></a><code>(major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4)) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-9861911a44ef"></a><code>(major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4)) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-0dcff2234f19"></a><code>(major == cute::UMMA::Major::MN) / (major == cute::UMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-82541f7d9a1b"></a><code>(major == cute::UMMA::Major::MN) / (major == cute::UMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-8266f8a33158"></a><code>(major == cute::UMMA::Major::MN) / (major == cute::UMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW32_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-ac2d3e24e643"></a><code>(major == cute::UMMA::Major::MN) / (major == cute::UMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-09a20916b8bd"></a><code>(major == cute::UMMA::Major::MN) / (major == cute::UMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-191f925a68c1"></a><code>(major == cute::UMMA::Major::MN) / (major == cute::UMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-12e9f2c77c9d"></a><code>(major == cute::UMMA::Major::MN) / (major == cute::UMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-90743415ef4a"></a><code>(major == cute::UMMA::Major::MN) / (major == cute::UMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> | <code>sm100_common.inl</code> |
| <a id="decision-878649312187"></a><code>(not IsAtomic &amp;&amp; FinalReduction) / (size&lt;2&gt;(stride(gCol_l)) == 0)</code> | <code>sm90_visitor_store_tma_warpspecialized.hpp</code> |
| <a id="decision-2f3b1307f7ca"></a><code>(not IsAtomic &amp;&amp; FinalReduction) / (size&lt;2&gt;(stride(gRow_l)) == 0)</code> | <code>sm90_visitor_store_tma_warpspecialized.hpp</code> |
| <a id="decision-fb636b6b5171"></a><code>(params_.role == ThreadCategory::Consumer)</code> | <code>sm100_pipeline.hpp</code> |
| <a id="decision-cb719aff94bf"></a><code>(params_ptr-&gt;scalar_ptr_arrays&#91;i&#93; != nullptr)</code> | <code>sm90_visitor_load_tma_warpspecialized.hpp</code> |
| <a id="decision-5a18e0128040"></a><code>(params_ptr-&gt;scalar_ptr_arrays&#91;i&#93; != nullptr) / (params_ptr-&gt;scalar_ptrs&#91;i&#93; != nullptr)</code> | <code>sm90_visitor_load_tma_warpspecialized.hpp</code> |
| <a id="decision-988d3a554367"></a><code>(params_ptr-&gt;scalar_ptrs&#91;i&#93; != nullptr)</code> | <code>sm90_visitor_load_tma_warpspecialized.hpp</code> |
| <a id="decision-46b3a04f2e3c"></a><code>(problem_shapes.is_host_problem_shape_available()) / i &lt; problem_shapes.groups()</code> | <code>sm120_mma_array_tma_blockwise_scaling.hpp</code> |
| <a id="decision-1dc36d2e58d2"></a><code>(problem_shapes.is_host_problem_shape_available()) / i &lt; problem_shapes.groups() / (KernelConversionMode == ConversionMode::DirectConvert) / (ModeHasScales)</code> | <code>sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input.hpp</code> |
| <a id="decision-bcc8a4cc0b86"></a><code>(rank_v&lt;decltype(cta_layout)&gt; == 0) / (rank_v&lt;decltype(cta_layout)&gt; == 1 and depth_v&lt;decltype(cta_layout)&gt; &lt;= 1 and not is_static&lt;decltype(cta_layout)&gt;::value) / i &lt; size(cta_layout)</code> | <code>copy_traits_sm90_tma.hpp</code> |
| <a id="decision-b386b12ab72b"></a><code>(rank_v&lt;decltype(cta_layout)&gt; == 1 and depth_v&lt;decltype(cta_layout)&gt; &lt;= 1 and not is_static&lt;decltype(cta_layout)&gt;::value) / i &lt; size(cta_layout)</code> | <code>copy_traits_sm90_tma.hpp</code> |
| <a id="decision-d5a2ace18987"></a><code>(scale != 1.0f)</code> | <code>sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp</code> <br> <code>sm100_fmha_mla_fwd_mainloop_tma_warpspecialized.hpp</code> |
| <a id="decision-3feef9b3ed49"></a><code>(size(ClusterShape{}) &gt; 1)</code> | <code>sm90_ssd_kernel_tma_warpspecialized.hpp</code> |
| <a id="decision-0521fa8f974a"></a><code>(size(typename DispatchPolicy::ClusterShape{}) &gt; 1)</code> | <code>sm90_mma_tma_gmma_ss.hpp</code> |
| <a id="decision-e498355a9110"></a><code>(size&lt;0,1&gt;(LayoutSFA{}.stride()) == 1)</code> | <code>sm100_blockwise_umma_builder.inl</code> |
| <a id="decision-8a7b13889d63"></a><code>(size&lt;0,1&gt;(LayoutSFB{}.stride()) == 1)</code> | <code>sm100_blockwise_umma_builder.inl</code> |
| <a id="decision-f021eb105c7a"></a><code>(size&lt;2&gt;(params_ptr-&gt;dScalar&#91;0&#93;) != 0)</code> | <code>sm90_visitor_load_tma_warpspecialized.hpp</code> |
| <a id="decision-9cd018938d3e"></a><code>(size&lt;2&gt;(params_ptr-&gt;dScalar&#91;0&#93;) == 0)</code> | <code>sm90_visitor_load_tma_warpspecialized.hpp</code> |
| <a id="decision-6b558f04d304"></a><code>(size&lt;2&gt;(tTMEM_STORErS_x4) == _2{})</code> | <code>sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp</code> |
| <a id="decision-b7dc49304a63"></a><code>(size&lt;2&gt;(tTMEM_STORErS_x4) == _2{}) / (i == size(tTMEM_LOADrS) - 6)</code> | <code>sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp</code> |
| <a id="decision-6a9f001cffe4"></a><code>(sizeof(ElementC) == 2) / (size&lt;0&gt;(GmemStrideTypeC{}) == 1)</code> | <code>sm120_common.inl</code> |
| <a id="decision-c3d19658cd15"></a><code>(sizeof(ElementD) == 2 &amp;&amp; size&lt;0&gt;(GmemStrideTypeD{}) == 1)</code> | <code>sm90_common.inl</code> |
| <a id="decision-f861755ffe44"></a><code>(sizeof(ElementD) == 2 &amp;&amp; size&lt;0&gt;(GmemStrideTypeD{}) == 1) / (size&lt;1&gt;(EpilogueTile_MN{}) % 16 == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-2e81fa0ea32c"></a><code>(sizeof(ElementD) == 2 &amp;&amp; size&lt;0&gt;(GmemStrideTypeD{}) == 1) / (sizeof(ElementD) == 2 &amp;&amp; size&lt;1&gt;(GmemStrideTypeD{}) == 1) / (size&lt;1&gt;(EpilogueTile_MN{}) % 16 == 0)</code> | <code>sm90_common.inl</code> |
| <a id="decision-15aa4dd65a2e"></a><code>(sm_count &lt;= 1 &#124;&#124; sm_count % size&lt;0&gt;(cluster_shape) != 0)</code> | <code>sm100_mla_tile_scheduler.hpp</code> |
| <a id="decision-d921d0616644"></a><code>(split_kv &gt; 1)</code> | <code>sm100_fmha_mla_tma_warpspecialized.hpp</code> |
| <a id="decision-7b08017f672f"></a><code>(step &lt; StepsPerWarpGroup)</code> | <code>sm90_wgmma_transpose.hpp</code> |
| <a id="decision-7dc5a9e9f545"></a><code>(step == 0)</code> | <code>sm90_wgmma_transpose.hpp</code> |
| <a id="decision-f8c652182a50"></a><code>(subtile_idx != -1 &amp;&amp; (epi_n * static_cast&lt;int&gt;(size&lt;2&gt;(gC_epi)) + epi_m) != subtile_idx)</code> | <code>sm90_epilogue_array_tma_warpspecialized.hpp</code> <br> <code>sm90_epilogue_tma_warpspecialized.hpp</code> |
| <a id="decision-ceb858a5811a"></a><code>(subtile_idx != -1 &amp;&amp; (epi_n * static_cast&lt;int&gt;(size&lt;2&gt;(gD_epi)) + epi_m) != subtile_idx)</code> | <code>sm90_epilogue_array_tma_warpspecialized.hpp</code> <br> <code>sm90_epilogue_tma_warpspecialized.hpp</code> |
| <a id="decision-fc26ced13fbd"></a><code>(subtile_idx != -1 &amp;&amp; (epi_n * static_cast&lt;int&gt;(size&lt;2&gt;(gY_epi)) + epi_m) != subtile_idx)</code> | <code>sm90_ssd_epilogue.hpp</code> |
| <a id="decision-25c4b916808a"></a><code>(warp_group_role == WarpGroupRole::Producer)</code> | <code>sm90_gemm_warpspecialized.hpp</code> |
| <a id="decision-92b7ee0396ba"></a><code>(warp_group_role == WarpGroupRole::Producer) / (work_tile_info.is_valid())</code> | <code>sm90_gemm_warpspecialized_cooperative.hpp</code> |
| <a id="decision-15bae643569e"></a><code>(warp_idx == 0 &amp;&amp; lane_predicate == 1) / (cute::is_same_v&lt;GmemTiledCopyA, SM90_TMA_LOAD_MULTICAST&gt;) / n &lt; size&lt;1&gt;(block_layout)</code> | <code>sm90_mma_tma_gmma_ss.hpp</code> |
| <a id="decision-a4a46043a9ea"></a><code>(warp_idx == 0 &amp;&amp; lane_predicate == 1) / (cute::is_same_v&lt;GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST&gt;) / m &lt; size&lt;0&gt;(block_layout)</code> | <code>sm90_mma_tma_gmma_ss.hpp</code> |
| <a id="decision-ebc54844c592"></a><code>(warp_idx == 0 &amp;&amp; lane_predicate == 1) / (cute::is_same_v&lt;typename CollectiveMmaQK::GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST&gt;) / m &lt; size&lt;0&gt;(block_layout)</code> | <code>fmha_collective_tma.hpp</code> |
| <a id="decision-7c13d8c282a6"></a><code>(warp_idx == params.initializing_warp)</code> | <code>sm100_pipeline.hpp</code> |
| <a id="decision-23924a44c2be"></a><code>i &lt; IterationsPV_K / j &lt; IterationsPV_N</code> | <code>sm100_fmha_mla_tma_warpspecialized.hpp</code> |
| <a id="decision-452844ebc7a6"></a><code>i &lt; size(gDK)</code> | <code>sm100_fmha_bwd_mla_kernel_tma_warpspecialized.hpp</code> |
| <a id="decision-4f890a66ae1c"></a><code>i &lt; size(gDV)</code> | <code>sm100_fmha_bwd_mla_kernel_tma_warpspecialized.hpp</code> |
| <a id="decision-a41565d9f0aa"></a><code>i &lt; size(tApA_ScaleA)</code> | <code>sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-e8d2d750fcee"></a><code>i &lt; size(tBpB_ScaleB)</code> | <code>sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp</code> |
| <a id="decision-bdd5122727ed"></a><code>i &lt; size(tGS_gRow_flt)</code> | <code>sm90_visitor_load_tma_warpspecialized.hpp</code> |
| <a id="decision-9f9f13cf3622"></a><code>i &lt; size(tGS_gRow_flt) / (get&lt;1&gt;(tGS_cRow_flt(i)) &gt;= size&lt;1&gt;(CtaTileShapeMNK{}))</code> | <code>sm90_visitor_load_tma_warpspecialized.hpp</code> |
| <a id="decision-bc422734dd91"></a><code>i &lt; size(tTR_gD_real)</code> | <code>sm100_epilogue_array_planar_complex_nosmem.hpp</code> |
| <a id="decision-c7ecf67fe844"></a><code>ii &lt; size(tInter1)</code> | <code>sm90_ssd_gemm_tma_warpspecialized.hpp</code> |
| <a id="decision-39a6141655f2"></a><code>ii &lt; size(tIntra1)</code> | <code>sm90_ssd_gemm_tma_warpspecialized.hpp</code> |
| <a id="decision-b2827d9a88ea"></a><code>ii &lt; size(tSR_DeltaA_col)</code> | <code>sm90_ssd_gemm_tma_warpspecialized.hpp</code> |
| <a id="decision-df751615f964"></a><code>ii &lt; size(tTR_rP_compute)</code> | <code>sm100_ssd_gemm_tma_warpspecialized.hpp</code> |
| <a id="decision-3d902a931529"></a><code>ii &lt; size(tTR_rQ)</code> | <code>sm100_ssd_gemm_tma_warpspecialized.hpp</code> |
| <a id="decision-dbd3be18cb2f"></a><code>iter_n &lt; NumEpiSubtilesN / iter_m &lt; NumEpiSubtilesM</code> | <code>sm100_epilogue_array_tma_warpspecialized.hpp</code> |

固定源码示例。[mixed_dtype_utils.hpp L495-L495](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/util/include/cutlass/util/mixed_dtype_utils.hpp#L495-L495) · [mixed_dtype_utils.hpp L438-L438](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/tools/util/include/cutlass/util/mixed_dtype_utils.hpp#L438-L438)

### 返回值、状态与作用域

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-4479db03bdde"></a><code>(EnableNullptr) / (params_ptr-&gt;ptr_row == nullptr)</code> | <code>visitor_load.hpp</code> |
| <a id="decision-6cc7442f2b1f"></a><code>(KernelConversionMode == ConversionMode::DirectConvert)</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-a59ae6481169"></a><code>(V &gt; 1)</code> | <code>prefetch.hpp</code> |
| <a id="decision-0b619df65e47"></a><code>(args.mode == GemmUniversalMode::kGemmSplitKParallel)</code> | <code>gemm_universal_adapter.h</code> |
| <a id="decision-f9c434754e7a"></a><code>(get&lt;1&gt;(tOcO(_0{})) == 0)</code> | <code>fmha_epilogue.hpp</code> |
| <a id="decision-c1211d975f0f"></a><code>(k_block &lt; K_BLOCK_MAX-1)</code> | <code>cooperative_gemm.hpp</code> |
| <a id="decision-959e181903a2"></a><code>(mismatches &gt; 0)</code> | <code>tgv_gqa.cu</code> |
| <a id="decision-2735a86caae0"></a><code>(rA == 2 &amp;&amp; rB == 2 &amp;&amp; rC == 1)</code> | <code>fmha_common.hpp</code> |

固定源码示例。[mma_atom.hpp L637-L637](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_atom.hpp#L637-L637) · [tensor_zip.hpp L189-L189](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cute/tensor_zip.hpp#L189-L189)

### 存储空间、地址与对齐

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-e1b5558b3237"></a><code>(decltype(size&lt;0&gt;(A))::value * sizeof(typename TA::value_type) == 8 &amp;&amp; decltype(size&lt;0&gt;(B))::value * sizeof(typename TB::value_type) == 8)</code> | <code>gemm.hpp</code> |
| <a id="decision-9de6a0a2a639"></a><code>(decltype(size&lt;0&gt;(A))::value * sizeof(typename TA::value_type) == 8 &amp;&amp; decltype(size&lt;0&gt;(B))::value * sizeof(typename TB::value_type) == 8) / (decltype(size&lt;0&gt;(A))::value * sizeof(typename TA::value_type) == 4 &amp;&amp; decltype(size&lt;0&gt;(B))::value * sizeof(typename TB::value_type) == 4)</code> | <code>gemm.hpp</code> |
| <a id="decision-ee4444cad36e"></a><code>(decltype(size&lt;0&gt;(A))::value * sizeof(typename TA::value_type) == 8 &amp;&amp; decltype(size&lt;0&gt;(B))::value * sizeof(typename TB::value_type) == 8) / (decltype(size&lt;0&gt;(A))::value * sizeof(typename TA::value_type) == 4 &amp;&amp; decltype(size&lt;0&gt;(B))::value * sizeof(typename TB::value_type) == 4) / (decltype(size&lt;0&gt;(A))::value * sizeof(typename TA::value_type) == 8 &amp;&amp; decltype(size&lt;0&gt;(B))::value * sizeof(typename TB::value_type) == 4)</code> | <code>gemm.hpp</code> |
| <a id="decision-9bc385ec43b5"></a><code>(decltype(size&lt;0&gt;(A))::value * sizeof(typename TA::value_type) == 8 &amp;&amp; decltype(size&lt;0&gt;(B))::value * sizeof(typename TB::value_type) == 8) / (decltype(size&lt;0&gt;(A))::value * sizeof(typename TA::value_type) == 4 &amp;&amp; decltype(size&lt;0&gt;(B))::value * sizeof(typename TB::value_type) == 4) / (decltype(size&lt;0&gt;(A))::value * sizeof(typename TA::value_type) == 8 &amp;&amp; decltype(size&lt;0&gt;(B))::value * sizeof(typename TB::value_type) == 4) / (decltype(size&lt;0&gt;(A))::value * sizeof(typename TA::value_type) == 4 &amp;&amp; decltype(size&lt;0&gt;(B))::value * sizeof(typename TB::value_type) == 8)</code> | <code>gemm.hpp</code> |
| <a id="decision-c72c920fb57d"></a><code>(sizeof(Element) == 1)</code> | <code>fmha_common.hpp</code> |
| <a id="decision-60d5db5c24d2"></a><code>(sizeof...(Is) == 0)</code> | <code>int_tuple.hpp</code> |

固定源码示例。[mma_atom.hpp L637-L637](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_atom.hpp#L637-L637) · [tensor_zip.hpp L189-L189](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/tensor_zip.hpp#L189-L189)

### 坐标、布局与分块

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-46ce7937d87a"></a><code>(!NoSink) / (rank &lt; NumReductionCTA) / (tid &lt; size(sSink))</code> | <code>tgv_gqa.cuh</code> |
| <a id="decision-83df4275da11"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / (Layout::rank == 4) / p &lt; size&lt;3&gt;(tensor)</code> | <code>tensor_impl.hpp</code> |
| <a id="decision-8db5f1036e11"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / (Layout::rank == 4) / p &lt; size&lt;3&gt;(tensor) / i &lt; 5*size&lt;1&gt;(tensor)</code> | <code>tensor_impl.hpp</code> |
| <a id="decision-6a92270b602e"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / (Layout::rank == 4) / p &lt; size&lt;3&gt;(tensor) / i &lt; digits*size&lt;1&gt;(tensor)</code> | <code>tensor_impl.hpp</code> |
| <a id="decision-97ad282b6bb3"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / k &lt; size&lt;2&gt;(tensor)</code> | <code>tensor_impl.hpp</code> |
| <a id="decision-9adf9f3e76b5"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / k &lt; size&lt;2&gt;(tensor) / i &lt; 5*size&lt;1&gt;(tensor)</code> | <code>tensor_impl.hpp</code> |
| <a id="decision-f691c648583f"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / (Layout::rank == 3) / k &lt; size&lt;2&gt;(tensor) / i &lt; digits*size&lt;1&gt;(tensor)</code> | <code>tensor_impl.hpp</code> |
| <a id="decision-ec55120697f6"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / m &lt; size&lt;0&gt;(tensor)</code> | <code>tensor_impl.hpp</code> |
| <a id="decision-c03d5b9ea9d3"></a><code>(Layout::rank == 1) / (Layout::rank == 2) / m &lt; size&lt;0&gt;(tensor) / n &lt; size&lt;1&gt;(tensor)</code> | <code>tensor_impl.hpp</code> |
| <a id="decision-2a372552d76a"></a><code>(Layout::rank == 1) / m &lt; size(tensor)</code> | <code>tensor_impl.hpp</code> |
| <a id="decision-92c0cc7d81c0"></a><code>(PrdLayout::rank == SrcLayout::rank - 1) / (SrcLayout::rank == 1)</code> | <code>copy.hpp</code> |
| <a id="decision-acdfdbc543e4"></a><code>(SrcLayout::rank == 1)</code> | <code>copy.hpp</code> |
| <a id="decision-140fbfdbd8e6"></a><code>(SrcLayout::rank == 1) / (is_static&lt;decltype(shape(src_v))&gt;::value &amp;&amp; is_static&lt;decltype(shape(dst_v))&gt;::value)</code> | <code>copy.hpp</code> |
| <a id="decision-e827db5961bd"></a><code>(base &lt; size(common))</code> | <code>swizzle_layout.hpp</code> |
| <a id="decision-b8c1a1d0622a"></a><code>(cute::rank(tuple) &lt;= 3)</code> | <code>gemm_coord.hpp</code> |
| <a id="decision-8ea62ce48b60"></a><code>(cute::size(lhs) != cute::size(rhs))</code> | <code>tensor_compare.hpp</code> |
| <a id="decision-eca728e739b7"></a><code>(cute::size(view_A) != cute::size(view_B))</code> | <code>tensor_reduce.hpp</code> |
| <a id="decision-64e5f1ad53ed"></a><code>(decltype(size(t) % _2{} == _0{})::value)</code> | <code>fmha_common.hpp</code> |
| <a id="decision-1102527a0a56"></a><code>(epsilon == 0.0f) / i &lt; size_t(size(reference))</code> | <code>111_hopper_ssd.cu</code> |
| <a id="decision-034168a45eff"></a><code>(get&lt;0&gt;(tSR_cRows(j)) &lt; get&lt;1&gt;(typename ThreadMap::CtaShapeMNL{}) &amp;&amp; get&lt;1&gt;(tC_cRow(j)) &lt; n)</code> | <code>visitor_store.hpp</code> |
| <a id="decision-985f9167de80"></a><code>(inner_tile_count &gt; 0)</code> | <code>fmha_collective_bwd_tma_warpspecialized.hpp</code> |
| <a id="decision-3c64b906aca1"></a><code>(inner_tile_count &gt; 0) / (decltype(get&lt;0&gt;(TileShape{}) != _128{})::value) / i &lt; size(reg_ODO)</code> | <code>fmha_collective_bwd_tma_warpspecialized.hpp</code> |
| <a id="decision-5534497bc654"></a><code>(inner_tile_count &gt; 0) / (decltype(get&lt;0&gt;(TileShape{}) == _128{})::value) / i &lt; size(reg_ODO)</code> | <code>fmha_collective_bwd_tma_warpspecialized.hpp</code> |
| <a id="decision-e88e2deb2df8"></a><code>(inner_tile_count &gt; 0) / (wg_idx == 1)</code> | <code>fmha_collective_bwd_tma_warpspecialized.hpp</code> |
| <a id="decision-f84e2f357835"></a><code>(inner_tile_count &gt; 0) / i &lt; size(reg_LSE)</code> | <code>fmha_collective_bwd_tma_warpspecialized.hpp</code> |
| <a id="decision-1cedf803f491"></a><code>(is_constant&lt;true, decltype(size(src) == size(dst))&gt;::value)</code> | <code>copy.hpp</code> |
| <a id="decision-f03c06554632"></a><code>(kIsVarlen) / i &lt; size&lt;3,1&gt;(problem_shape)</code> | <code>77_blackwell_fmha.cu</code> |
| <a id="decision-9e20955dd0d6"></a><code>(linear_idx &lt; size(tensor_source))</code> | <code>device_copy.h</code> |
| <a id="decision-3aa42173a7f4"></a><code>(rank &lt; NumReductionCTA) / (!NoSink) / (tid &lt; size(sSink))</code> | <code>tgv_gqa.cuh</code> |
| <a id="decision-6c19a82166b7"></a><code>(size(input) != size(other))</code> | <code>tgv_gqa.cu</code> |
| <a id="decision-dd82b0bdbc07"></a><code>(size(reference) != size(computed))</code> | <code>111_hopper_ssd.cu</code> |
| <a id="decision-123cc3dfa0fb"></a><code>(size&lt;0&gt;(typename TiledMma::AtomShape_MNK{}) == 64)</code> | <code>gather_gemm.hpp</code> |
| <a id="decision-77245a66a340"></a><code>(total_elem % NumThreads != 0)</code> | <code>cooperative_copy.hpp</code> |
| <a id="decision-0ef1b4f0831e"></a><code>(warp_group_role == WarpGroupRole::Producer)</code> | <code>gather_gemm.hpp</code> |
| <a id="decision-86620a2f3382"></a><code>i &lt; cute::size(tensor)</code> | <code>example_utils.hpp</code> |
| <a id="decision-7854c0533d55"></a><code>i &lt; size()</code> | <code>array.hpp</code> |
| <a id="decision-6f6300fa7327"></a><code>i &lt; size(dst)</code> | <code>tensor_reduce.hpp</code> |
| <a id="decision-3b1d5d15cfb8"></a><code>i &lt; size(input)</code> | <code>tgv_gqa.cu</code> |
| <a id="decision-9a1e05b5e4f7"></a><code>i &lt; size(src)</code> | <code>tensor_reduce.hpp</code> |
| <a id="decision-87ca7899d154"></a><code>i &lt; size(val)</code> | <code>tgv_gqa.cuh</code> |
| <a id="decision-af02552cd288"></a><code>i &lt; size&lt;0&gt;(D)</code> | <code>copy_atom.hpp</code> |
| <a id="decision-a360a22e088f"></a><code>i &lt; size&lt;0&gt;(D) / j &lt; size&lt;1&gt;(D)</code> | <code>copy_atom.hpp</code> |
| <a id="decision-e0b00459e13c"></a><code>i &lt; size&lt;0&gt;(S)</code> | <code>copy_atom.hpp</code> |
| <a id="decision-3fb8ea7c43c5"></a><code>i &lt; size&lt;0&gt;(S) / j &lt; size&lt;1&gt;(S)</code> | <code>copy_atom.hpp</code> |
| <a id="decision-9bc36c624f0d"></a><code>i &lt; size&lt;0&gt;(layout)</code> | <code>layout.hpp</code> |
| <a id="decision-e4126306a12f"></a><code>i &lt; size&lt;0&gt;(layout) / j &lt; size&lt;1&gt;(layout)</code> | <code>layout.hpp</code> |
| <a id="decision-b85b7facd3c6"></a><code>idx &lt; cute::size(dst)</code> | <code>tensor_fill.hpp</code> |
| <a id="decision-59ad17c2e583"></a><code>idx &lt; cute::size(lhs)</code> | <code>tensor_compare.hpp</code> |
| <a id="decision-d800bc44955b"></a><code>idx &lt; cute::size(view)</code> | <code>tensor_reduce.hpp</code> |
| <a id="decision-bc605a82c6d4"></a><code>idx &lt; cute::size(view_A)</code> | <code>tensor_reduce.hpp</code> |
| <a id="decision-983f4da2b7ba"></a><code>iter != cute::ForwardCoordIteratorSentinel{} / c &lt; size&lt;0&gt;(gA_chunk)</code> | <code>sparse_gemm_compressor.hpp</code> |
| <a id="decision-4b5b66804d96"></a><code>j &lt; size&lt;1&gt;(D)</code> | <code>copy_atom.hpp</code> |
| <a id="decision-344c93a8e7f5"></a><code>j &lt; size&lt;1&gt;(S)</code> | <code>copy_atom.hpp</code> |
| <a id="decision-832f4ef2cb61"></a><code>j &lt; size&lt;1&gt;(layout)</code> | <code>layout.hpp</code> |
| <a id="decision-9ee757a77c3d"></a><code>k &lt; cute::size&lt;1&gt;(mainloop_params.A.layout())</code> | <code>gemm_with_groupwise_scaling.h</code> <br> <code>gett.hpp</code> |
| <a id="decision-0ed75803ee33"></a><code>k &lt; cute::size&lt;1&gt;(mainloop_params.A.layout()) / m_b &lt; kBlockM / (m + m_b &lt; cute::size&lt;0&gt;(mainloop_params.A.layout()))</code> | <code>gett.hpp</code> |
| <a id="decision-b2f60db91cb8"></a><code>k &lt; cute::size&lt;1&gt;(mainloop_params.A.layout()) / n_b &lt; kBlockN / (n + n_b &lt; cute::size&lt;0&gt;(mainloop_params.B.layout()))</code> | <code>gett.hpp</code> |
| <a id="decision-a873a2836d85"></a><code>k &lt; size&lt;1&gt;(A)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-0bb40d91812b"></a><code>k &lt; size&lt;1&gt;(B)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-0387cfde3495"></a><code>k &lt; size&lt;1&gt;(B) / n &lt; size&lt;0&gt;(B)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-ca2a0a8b78ac"></a><code>k_block &lt; size&lt;2&gt;(tCrA)</code> | <code>tgv_gqa.cuh</code> |
| <a id="decision-76091cf77684"></a><code>l &lt; cute::size&lt;2&gt;(mainloop_params.A.layout())</code> | <code>gett.hpp</code> |
| <a id="decision-9d0594506f49"></a><code>l &lt; cute::size&lt;2&gt;(mainloop_params.A.layout()) / m &lt; cute::size&lt;0&gt;(mainloop_params.A.layout())</code> | <code>gett.hpp</code> |
| <a id="decision-fbc053ecc1f7"></a><code>l &lt; cute::size&lt;2&gt;(mainloop_params.A.layout()) / m &lt; cute::size&lt;0&gt;(mainloop_params.A.layout()) / n &lt; cute::size&lt;0&gt;(mainloop_params.B.layout())</code> | <code>gett.hpp</code> |
| <a id="decision-d9eedeea944f"></a><code>m &lt; cute::size&lt;0&gt;(C)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-b60dd5ae0be7"></a><code>m &lt; cute::size&lt;0&gt;(C) / n &lt; cute::size&lt;1&gt;(C)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-368bd9082b90"></a><code>m &lt; size&lt;0&gt;(A)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-a39e6ce1171b"></a><code>m &lt; size&lt;0&gt;(A) / k &lt; size&lt;1&gt;(A)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-126cf1bbbf9e"></a><code>m &lt; size&lt;0&gt;(A) / n &lt; size&lt;1&gt;(C)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-8f72b11848e2"></a><code>m &lt; size&lt;0&gt;(C)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-07c82d23d452"></a><code>m &lt; size&lt;0&gt;(C) / n &lt; size&lt;1&gt;(C)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-6e84e5fd8321"></a><code>m &lt; size&lt;0&gt;(layout)</code> | <code>layout.hpp</code> |
| <a id="decision-0993b74af3ec"></a><code>m &lt; size&lt;0&gt;(layout) / n &lt; size&lt;1&gt;(layout)</code> | <code>layout.hpp</code> |
| <a id="decision-f152c3262a71"></a><code>m_b &lt; kBlockM / (m + m_b &lt; cute::size&lt;0&gt;(epilogue_params.D.layout()) &amp;&amp; n &lt; cute::size&lt;1&gt;(epilogue_params.D.layout()))</code> | <code>gett.hpp</code> |
| <a id="decision-f2eb17f6d702"></a><code>m_b &lt; kBlockM / n_b &lt; kBlockN / (m + m_b &lt; cute::size&lt;0&gt;(epilogue_params.D.layout()) &amp;&amp; n + n_b &lt; cute::size&lt;1&gt;(epilogue_params.D.layout()))</code> | <code>gett.hpp</code> |
| <a id="decision-ca014ee2651b"></a><code>n &lt; size&lt;0&gt;(B)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-ee32bfb59486"></a><code>n &lt; size&lt;0&gt;(B) / k &lt; size&lt;1&gt;(B)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-13ea50b7b11e"></a><code>n &lt; size&lt;1&gt;(C)</code> | <code>mma_atom.hpp</code> |
| <a id="decision-ead4ce1d0c7e"></a><code>n &lt; size&lt;1&gt;(layout)</code> | <code>layout.hpp</code> |
| <a id="decision-55f92243b6dc"></a><code>tid &lt; size(D)</code> | <code>gett.hpp</code> |
| <a id="decision-ca9aba4fbcef"></a><code>tid &lt; size(D) / k &lt; size&lt;1&gt;(A)</code> | <code>gett.hpp</code> |
| <a id="decision-482a61d070bc"></a><code>tid &lt; size&lt;0&gt;(A)</code> | <code>print_latex.hpp</code> <br> <code>print_svg.hpp</code> |
| <a id="decision-bb594ae50dda"></a><code>tid &lt; size&lt;0&gt;(A) / vid &lt; size&lt;1&gt;(A)</code> | <code>print_latex.hpp</code> <br> <code>print_svg.hpp</code> |
| <a id="decision-13a84c59c5ca"></a><code>tid &lt; size&lt;0&gt;(B)</code> | <code>print_latex.hpp</code> <br> <code>print_svg.hpp</code> |
| <a id="decision-7d5a12d177fa"></a><code>tid &lt; size&lt;0&gt;(B) / vid &lt; size&lt;1&gt;(B)</code> | <code>print_latex.hpp</code> <br> <code>print_svg.hpp</code> |
| <a id="decision-cfbb8e56ea1f"></a><code>tid &lt; size&lt;0&gt;(C)</code> | <code>print_latex.hpp</code> <br> <code>print_svg.hpp</code> |
| <a id="decision-f14dd6c382da"></a><code>tid &lt; size&lt;0&gt;(C) / vid &lt; size&lt;1&gt;(C)</code> | <code>print_latex.hpp</code> <br> <code>print_svg.hpp</code> |
| <a id="decision-9fccdbd9c54a"></a><code>tid &lt; size&lt;0&gt;(D)</code> | <code>print_latex.hpp</code> |
| <a id="decision-a2c2b6c175f9"></a><code>tid &lt; size&lt;0&gt;(D) / vid &lt; size&lt;1&gt;(D)</code> | <code>print_latex.hpp</code> |
| <a id="decision-ab87e0415285"></a><code>tid &lt; size&lt;0&gt;(S)</code> | <code>print_latex.hpp</code> |
| <a id="decision-b3459e19bd7b"></a><code>tid &lt; size&lt;0&gt;(S) / vid &lt; size&lt;1&gt;(S)</code> | <code>print_latex.hpp</code> |
| <a id="decision-418f1be5a340"></a><code>tid &lt; size&lt;0&gt;(layout_tv)</code> | <code>print_latex.hpp</code> |
| <a id="decision-9e839cbbf484"></a><code>tid &lt; size&lt;0&gt;(layout_tv) / vid &lt; size&lt;1&gt;(layout_tv)</code> | <code>print_latex.hpp</code> |

固定源码示例。[mma_atom.hpp L637-L637](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_atom.hpp#L637-L637) · [tensor_zip.hpp L189-L189](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/tensor_zip.hpp#L189-L189)

<a id="decide-values"></a>

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-713067bcf5bc"></a><code>--routine &#124; --batch_size &#124; --hidden_size &#124; --input_dtype &#124; --enable_pdl &#124; --refcheck &#124; --generate_repro_command &#124; --case_tag</code> | <code>--routine fused_add_rmsnorm --batch_size 32 --hidden_size 4096 --input_dtype bfloat16 --enable_pdl --refcheck -vv --generate_repro_command --case_tag "fused_add_rmsnorm_pdl" → 作者调用/选项范例</code> <br> <code>--routine gemma_fused_add_rmsnorm --batch_size 32 --hidden_size 4096 --input_dtype bfloat16 --enable_pdl --refcheck -vv --generate_repro_command --case_tag "gemma_fused_add_rmsnorm_pdl" → 作者调用/选项范例</code> |
| <a id="decision-36238c6cc69a"></a><code>--routine &#124; --batch_size &#124; --hidden_size &#124; --input_dtype &#124; --enable_pdl &#124; --refcheck &#124; --generate_repro_command &#124; --case_tag</code> | <code>--routine rmsnorm --batch_size 32 --hidden_size 4096 --input_dtype bfloat16 --enable_pdl --refcheck -vv --generate_repro_command --case_tag "rmsnorm_pdl" → 作者调用/选项范例</code> <br> <code>&#91;INFO&#93; To reproduce this test case, run the following command: python3 flashinfer_benchmark.py --routine rmsnorm --batch_size 32 --hidden_size 4096 --input_dtype bfloat16 --enable_pdl --refcheck -vv --generate_repro_command --case_tag rmsnorm_pdl → 作者调用/选项范例</code> |
| <a id="decision-4cca83b08b05"></a><code>--routine &#124; --batch_size &#124; --hidden_size &#124; --input_dtype &#124; --out_dtype &#124; --scale &#124; --enable_pdl &#124; --refcheck &#124; --generate_repro_command &#124; --case_tag</code> | <code>--routine fused_add_rmsnorm_quant --batch_size 32 --hidden_size 4096 --input_dtype bfloat16 --out_dtype fp8_e4m3 --scale 1.0 --enable_pdl --refcheck -vv --generate_repro_command --case_tag "fused_add_rmsnorm_quant_pdl" → 作者调用/选项范例</code> |
| <a id="decision-747396cb3eb5"></a><code>--routine &#124; --batch_size &#124; --hidden_size &#124; --input_dtype &#124; --out_dtype &#124; --scale &#124; --enable_pdl &#124; --refcheck &#124; --generate_repro_command &#124; --case_tag</code> | <code>&#91;INFO&#93; To reproduce this test case, run the following command: python3 flashinfer_benchmark.py --routine fused_add_rmsnorm_quant --batch_size 32 --hidden_size 4096 --input_dtype bfloat16 --out_dtype fp8_e4m3 --scale 1.0 --enable_pdl --refcheck -vv --generate_repro_command --case_tag fused_add_rmsnorm_quant_pdl → 作者调用/选项范例</code> |
| <a id="decision-79c49ccef6c6"></a><code>--routine &#124; --m &#124; --k &#124; --input_dtype &#124; --enable_pdl &#124; --generate_repro_command &#124; --case_tag</code> | <code>--routine mxfp8_quantize --m 2048 --k 8192 --input_dtype bfloat16 --enable_pdl -vv --generate_repro_command --case_tag "mxfp8_quantize_pdl" → 作者调用/选项范例</code> <br> <code>&#91;INFO&#93; To reproduce this test case, run the following command: python3 flashinfer_benchmark.py --routine mxfp8_quantize --m 2048 --k 8192 --input_dtype bfloat16 --enable_pdl -vv --generate_repro_command --case_tag mxfp8_quantize_pdl → 作者调用/选项范例</code> |
| <a id="decision-d3b0684dfef9"></a><code>--routine &#124; --m &#124; --k &#124; --input_dtype &#124; --global_scale &#124; --enable_pdl &#124; --generate_repro_command &#124; --case_tag</code> | <code>--routine nvfp4_quantize --m 1024 --k 4096 --input_dtype bfloat16 --global_scale 1.0 --enable_pdl -vv --generate_repro_command --case_tag "nvfp4_quantize_pdl" → 作者调用/选项范例</code> <br> <code>&#91;INFO&#93; To reproduce this test case, run the following command: python3 flashinfer_benchmark.py --routine nvfp4_quantize --m 1024 --k 4096 --input_dtype bfloat16 --global_scale 1.0 --enable_pdl -vv --generate_repro_command --case_tag nvfp4_quantize_pdl → 作者调用/选项范例</code> |
| <a id="decision-6531d5481354"></a><code>CuTe make_layout</code> | <code>make_shape(Int&lt;1&gt;{}, Int&lt;N&gt;{})、GenRowMajor{} → mixed_dtype_utils.hpp</code> <br> <code>make_shape(Int&lt;1&gt;{}, Int&lt;NumThreads&gt;{}) → mixed_dtype_utils.hpp</code> <br> <code>make_shape(Int&lt;N&gt;{}, Int&lt;1&gt;{})、GenColMajor{} → mixed_dtype_utils.hpp</code> <br> <code>repeat_like(stride, _1{})、replace&lt;I&gt;(stride, CustomStride{static_cast&lt;Func&amp;&amp;&gt;(func), get&lt;I&gt;(stride)}) → gather_tensor.hpp</code> |
| <a id="decision-de527f6043bd"></a><code>CuTe make_shape</code> | <code>Int&lt;1&gt;{}、Int&lt;N&gt;{} → mixed_dtype_utils.hpp</code> <br> <code>Int&lt;1&gt;{}、Int&lt;NumThreads&gt;{} → mixed_dtype_utils.hpp</code> <br> <code>Int&lt;N&gt;{}、Int&lt;1&gt;{} → mixed_dtype_utils.hpp</code> |
| <a id="decision-1197faa007d1"></a><code>_alloc_symm_buffer_bytes(size_bytes,world_size,dtype,device,group_name)</code> | <code>_alloc_symm_buffer_bytes(size_bytes: int, world_size: int, dtype: torch.dtype, device: torch.device, group_name: str) → (ptrs, tensor, handle)</code> |
| <a id="decision-b6435d558d25"></a><code>benchmark(provider,head_size,rotary_dim,max_position_embeddings,base,is_neox_style,dtype,device,batch_size,seq_len,num_q_heads,num</code> | <code>benchmark(provider, head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype, device, batch_size, seq_len, num_q_heads, num_kv_heads) → (ms, min_ms, max_ms)</code> |
| <a id="decision-655c604ca2d8"></a><code>create_block(config,layer_idx,process_group,device,dtype)</code> | <code>create_block(config, layer_idx=None, process_group=None, device=None, dtype=None) → block</code> |
| <a id="decision-5628e40a002d"></a><code>create_mixer_cls(config,layer_idx,process_group,device,dtype)</code> | <code>create_mixer_cls(config, layer_idx=None, process_group=None, device=None, dtype=None) → mixer_cls</code> |
| <a id="decision-72e75345e588"></a><code>create_mlp_cls(config,layer_idx,process_group,device,dtype)</code> | <code>create_mlp_cls(config, layer_idx=None, process_group=None, device=None, dtype=None) → mlp_cls</code> |
| <a id="decision-e830c47a5e59"></a><code>cuda::CUDAGuard</code> | <code>at::cuda::CUDAGuard(static_cast&lt;c10::DeviceIndex&gt;(t.get_device())) → make_cuda_guard_from_tensor(const at::Tensor&amp; t)</code> |
| <a id="decision-f2633c4ea0f6"></a><code>cuda::ScalarTypeToCudaDataType</code> | <code>at::cuda::ScalarTypeToCudaDataType(〈x〉()) → cublaslt_gemm(const torch::Tensor&amp; lhs, const torch::Tensor&amp; rhs, const torch::Tensor&amp; out, const int&amp; m, const int&amp; n, const int&amp; k, const cute::UMMA::Major&amp; a_major, const cute::UMMA::Major&amp; b_major, const bool&amp; accumulate)；x 取 lhs.scalar_type、out.scalar_type、rhs.scalar_type</code> |
| <a id="decision-03841d5516fb"></a><code>cuda::getCurrentCUDABlasHandle</code> | <code>at::cuda::getCurrentCUDABlasHandle() → defined(CUBLAS_VERSION) &amp;&amp; CUBLAS_VERSION &gt;= 11600；传入 reinterpret_cast&lt;cublasLtHandle_t&gt;</code> |
| <a id="decision-421d280bc86d"></a><code>cuda::philox::unpack</code> | <code>at::cuda::philox::unpack(params.philox_args) → mha_bwd(const at::Tensor &amp;dout, // batch_size x seqlen_q x num_heads, x multiple_of(head_size_og, 8) const at::Tensor &amp;q, // batch_size x seqlen_q x num_heads x head_size const at::Tensor &amp;k, // batch_size x seqlen_k x num_heads_k x head_size const at::Tensor &amp;v, // batch_size x seqlen_k x num_heads_k x head_size const at::Tensor &amp;out, // batch_size x seqlen_q x num_heads x head_size const at::Tensor &amp;softmax_lse, // b x h x seqlen_q std::optional&lt;at::Tensor&gt; &amp;dq_, // batch_size x seqlen_q x num_heads x head_size std::optional&lt;at::Tensor&gt; &amp;dk_, // batch_size x seqlen_k x num_heads_k x head_size std::optional&lt;at::Tensor&gt; &amp;dv_, // batch_size x seqlen_k x num_heads_k x head_size std::optional&lt;at::Tensor&gt; &amp;alibi_slopes_, // num_heads or batch_size x num_heads const float p_dropout, // probability to drop const float softmax_scale, const bool is_causal, int window_size_left, int window_size_right, const float softcap, const bool deterministic, std::optional&lt;at::Generator&gt; gen_, std::optional&lt;at::Tensor&gt; &amp;rng_state)</code> |
| <a id="decision-d1c4593678f4"></a><code>mnnvl_moe_alltoallv_prepare(gathered_target_rank_ids,real_rank_token_count_cumsum,gathered_expert_ids,gathered_scales,max_token_co</code> | <code>mnnvl_moe_alltoallv_prepare(gathered_target_rank_ids: torch.Tensor, real_rank_token_count_cumsum: torch.Tensor, gathered_expert_ids: torch.Tensor, gathered_scales: torch.Tensor, max_token_count_per_rank: int, expert_count: int, top_k: int, ep_rank: int, ep_size: int) → (alltoall_info, local_expert_ids, local_scales)</code> |
| <a id="decision-9296e7d203ad"></a><code>sf.dtype == torch.float and gran == (1, 128) and (get_device_arch() == &lt;literal&gt;)</code> | <code>sf.dtype == torch.float and gran == (1, 128) and (get_device_arch() == '90a') → raise NotImplementedError</code> |
| <a id="decision-71832ca2f644"></a><code>sf.dtype == torch.float and gran == (128, 128) and (get_device_arch() == &lt;literal&gt;)</code> | <code>sf.dtype == torch.float and gran == (128, 128) and (get_device_arch() == '90a') → raise NotImplementedError</code> |

固定源码示例。[layout.hpp L65-L65](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout.hpp#L65-L65) · [layout.hpp L335-L335](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cute/layout.hpp#L335-L335)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-163edb0fc699"></a><code>get_cuda_version()</code> | <code>get_cuda_version() → Version(matches&#91;0&#93;)；若 捕获 (RuntimeError, FileNotFoundError, subprocess.CalledProcessError) 则 Version(torch.version.cuda)</code> |

固定源码示例。[cpp_ext.py L68-L87](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/jit/cpp_ext.py#L68-L87)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4cbb8e828b6d"></a><code>CuTe make_layout</code> | <code>basis_get(stride&lt;0,0&gt;(tma_layout_vt), gtensor.shape())、basis_get(stride&lt;0,0&gt;(tma_layout_vt), gtensor.stride()) → copy_traits_sm90_im2col.hpp</code> <br> <code>basis_get(stride&lt;0,1&gt;(tma_layout_vt), gtensor.shape())、basis_get(stride&lt;0,1&gt;(tma_layout_vt), gtensor.stride()) → copy_traits_sm90_im2col.hpp</code> <br> <code>left_inverse(tmem_layout)、Layout&lt;_1,_0&gt;{} → copy_traits_sm100.hpp</code> |
| <a id="decision-d7fb11e85071"></a><code>CuTe make_layout</code> | <code>make_layout(basis_get(stride&lt;0,0&gt;(tma_layout_vt), gtensor.shape()), basis_get(stride&lt;0,0&gt;(tma_layout_vt), gtensor.stride()))、make_layout(basis_get(stride&lt;0,1&gt;(tma_layout_vt), gtensor.shape()), basis_get(stride&lt;0,1&gt;(tma_layout_vt), gtensor.stride())) → copy_traits_sm90_im2col.hpp</code> <br> <code>make_shape ( ts0, Int&lt;StagesInput&gt;{})、make_stride(_1{}, ts0) → sm100_ssd_gemm_tma_warpspecialized.hpp</code> |
| <a id="decision-2198bf8a2e38"></a><code>CuTe make_layout</code> | <code>make_shape ( ts0, ts0, Int&lt;StagesInput&gt;{})、make_stride(_0{}, _1{}, ts0) → sm100_ssd_gemm_tma_warpspecialized.hpp</code> <br> <code>make_shape ( ts0, ts0, Int&lt;StagesInput&gt;{})、make_stride(_1{}, _0{}, ts0) → sm100_ssd_gemm_tma_warpspecialized.hpp</code> <br> <code>make_shape ( ts0, ts1, Int&lt;StagesInput&gt;{})、make_stride(_0{}, _1{}, ts1) → sm100_ssd_epilogue.hpp</code> <br> <code>make_shape ( ts0, ts1, Int&lt;StagesInput&gt;{})、make_stride(_1{}, _0{}, ts0) → sm100_ssd_epilogue.hpp</code> |
| <a id="decision-6b738fe32d78"></a><code>CuTe make_layout</code> | <code>make_shape(Int&lt;size&lt;1&gt;(TileShapeSFB{}) / size&lt;1&gt;(TileShape{})&gt;{}, Int&lt;cute::numeric_limits&lt;int&gt;::max()&gt;{})、make_stride(_0{}, size&lt;1&gt;(TileShapeSFB{}) / size&lt;1&gt;(TileShape{})) → sm120_blockscaled_mma_tma.hpp</code> <br> <code>make_shape(M,N,L)、params_aux.dAux → sm90_visitor_compute_tma_warpspecialized.hpp</code> |
| <a id="decision-3b6409b3f883"></a><code>CuTe make_layout</code> | <code>make_shape(get&lt;0&gt;(CtaShape_MNK{}), get&lt;0&gt;(sSFB_.shape()), get&lt;1&gt;(sSFB_.shape()), get&lt;2&gt;(sSFB_.shape()))、make_stride(_0{}, get&lt;0&gt;(sSFB_.stride()), get&lt;1&gt;(sSFB_.stride()), get&lt;2&gt;(sSFB_.stride())) → 〈x〉；x 取 sm100_mma_array_warpspecialized_blockwise_scaling.hpp、sm100_mma_warpspecialized_blockwise_scaling.hpp</code> <br> <code>make_shape(get&lt;0&gt;(TileShape{}), Int&lt;StagesInput&gt;{}) → sm100_ssd_gemm_tma_warpspecialized.hpp</code> |
| <a id="decision-5168eea42541"></a><code>CuTe make_layout</code> | <code>make_shape(get&lt;0&gt;(sSFA_.shape()), get&lt;1&gt;(CtaShape_MNK{}), get&lt;1&gt;(sSFA_.shape()), get&lt;2&gt;(sSFA_.shape()))、make_stride(get&lt;0&gt;(sSFA_.stride()), _0{}, get&lt;1&gt;(sSFA_.stride()), get&lt;2&gt;(sSFA_.stride())) → 〈x〉；x 取 sm100_mma_array_warpspecialized_blockwise_scaling.hpp、sm100_mma_warpspecialized_blockwise_scaling.hpp</code> <br> <code>return composition(layout, make_tuple(_, _, _, make_layout(stages))) → sm100_fmha_bwd_mla_kernel_tma_warpspecialized.hpp</code> |
| <a id="decision-ed8b1928abca"></a><code>CuTe make_layout</code> | <code>sSFA_shape{}、sSFA_stride{} → sm120_blockscaled_mma_builder.inl</code> <br> <code>sSFB_shape{}、sSFB_stride{} → sm120_blockscaled_mma_builder.inl</code> <br> <code>size(typename Traits::ThrID{})、Int&lt;0&gt;{} → copy_traits_sm100.hpp</code> <br> <code>stride&lt;2&gt;(get_nonswizzle_portion(SmemLayoutD{}))、_1{} → sm100_epilogue_array_tma_warpspecialized.hpp</code> <br> <code>tTR_sSFA_epi(_,_,_,_,_,_,_0{}).shape()、tTR_rSFA_compact.stride() → 〈x〉；x 取 sm100_mma_array_warpspecialized_blockwise_scaling.hpp、sm100_mma_warpspecialized_blockwise_scaling.hpp</code> |
| <a id="decision-7b7952acd7c9"></a><code>CuTe make_layout</code> | <code>tTR_sSFB_epi(_,_,_,_,_,_,_0{}).shape()、tTR_rSFB_compact.stride() → 〈x〉；x 取 sm100_mma_array_warpspecialized_blockwise_scaling.hpp、sm100_mma_warpspecialized_blockwise_scaling.hpp</code> <br> <code>take&lt;0,2&gt;(TileShape{})、GenRowMajor{} → sm100_tile_scheduler_stream_k.hpp</code> <br> <code>take&lt;0,3&gt;(shape(thread_r2s.partition_S(sD_epi))) → sm90_epilogue_array_tma_warpspecialized.hpp</code> <br> <code>take&lt;0,3&gt;(shape(thread_r2s.partition_S(sD_epi))) → sm90_epilogue_tma_warpspecialized.hpp</code> |
| <a id="decision-8731ad6efda9"></a><code>CuTe make_shape</code> | <code>Int&lt;1&gt;{}、stride_whd、Int&lt;1&gt;{}、stride_srt → copy_traits_sm90_im2col.hpp</code> <br> <code>Int&lt;size&lt;1&gt;(TileShapeSFB{}) / size&lt;1&gt;(TileShape{})&gt;{}、Int&lt;cute::numeric_limits&lt;int&gt;::max()&gt;{} → sm120_blockscaled_mma_tma.hpp</code> <br> <code>L、D、C、B*EH → sm100_ssd_epilogue.hpp</code> <br> <code>M、K、1 → sm70_gemm_array.hpp</code> <br> <code>M、K、L → sm90_gemm_warpspecialized_cooperative.hpp</code> <br> <code>M、N → sm100_epilogue_array_tma_warpspecialized.hpp</code> <br> <code>M、N、L → sm90_epilogue_tma_warpspecialized.hpp</code> |
| <a id="decision-cc3a23ff0145"></a><code>CuTe make_shape</code> | <code>N、K、1 → sm70_gemm_array.hpp</code> <br> <code>N、K、L → sm90_gemm_warpspecialized_cooperative.hpp</code> <br> <code>basis_get(stride&lt;0,1&gt;(tma_layout_vt), 〈x〉)、basis_get(stride&lt;0,0&gt;(tma_layout_vt), 〈x〉) → copy_traits_sm90_im2col.hpp；x 取 gemm_shapes_common、linear_shapes_common</code> <br> <code>ceil_div(size&lt;0&gt;(TileShape_MNK{}), Blk_MN{}) * Blk_MN{}、ceil_div(size&lt;1&gt;(TileShape_MNK{}), Blk_MN{}) * Blk_MN{}、shape&lt;2&gt;(TileShape_MNK{}) → sm120_blockscaled_sparse_mma_builder.inl</code> |
| <a id="decision-8a052c6c8d0d"></a><code>CuTe make_shape</code> | <code>cute::size&lt;〈x〉&gt;(TileShape_MNK{})、cute::size&lt;2&gt;(TileShape_MNK{}) → sm100_blockwise_umma_builder.inl；x 取 0、1</code> <br> <code>get&lt;0&gt;(CtaShape_MNK{})、get&lt;0&gt;(sSFB_.shape())、get&lt;1&gt;(sSFB_.shape())、get&lt;2&gt;(sSFB_.shape()) → sm100_mma_warpspecialized_blockwise_scaling.hpp</code> <br> <code>get&lt;0&gt;(TileShape{})、Int&lt;StagesInput&gt;{} → sm100_ssd_gemm_tma_warpspecialized.hpp</code> <br> <code>get&lt;0&gt;(TileShape{})、get&lt;0&gt;(TileShape{}) → sm100_ssd_gemm_tma_warpspecialized.hpp</code> |
| <a id="decision-8fbd28485e94"></a><code>CuTe make_shape</code> | <code>get&lt;0&gt;(sSFA_.shape())、get&lt;1&gt;(CtaShape_MNK{})、get&lt;1&gt;(sSFA_.shape())、get&lt;2&gt;(sSFA_.shape()) → sm100_mma_warpspecialized_blockwise_scaling.hpp</code> <br> <code>get&lt;0&gt;(shape(〈x〉()))、get&lt;1&gt;(shape(〈x〉()))、Int&lt;K_BLOCK_MMAS_PER_SCALE_K&gt;{}、_1{} → sm100_mma_array_warpspecialized_blockwise_scaling.hpp；x 取 tCrA_.layout、tCrB_.layout</code> <br> <code>get&lt;〈x〉&gt;(cluster_tile)、get&lt;2&gt;(cluster_tile) → copy_traits_sm100_im2col.hpp；x 取 0、1</code> <br> <code>get&lt;〈x〉&gt;(mma_tiler)、get&lt;2&gt;(mma_tiler) → copy_traits_sm100_im2col.hpp；x 取 0、1</code> |
| <a id="decision-5c3ab1102ebe"></a><code>CuTe make_shape</code> | <code>m_coord、n_coord → sm100_epilogue_array_tma_warpspecialized.hpp</code> <br> <code>m_coord、n_coord、mock_l_coord → sm100_epilogue_array_planar_complex_nosmem.hpp</code> <br> <code>sSFA_shapeM{}、sSF_shapeK{} → sm120_blockscaled_mma_builder.inl</code> <br> <code>sSFB_shapeN{}、sSF_shapeK{} → sm120_blockscaled_mma_builder.inl</code> <br> <code>shape&lt;〈x〉&gt;(TileShape_MNK{})、shape&lt;2&gt;(TileShape_MNK{})、Int&lt;PipelineStages&gt;{} → sm90_gmma_builder.inl；x 取 0、1</code> <br> <code>size&lt;0&gt;(gD)、size&lt;1&gt;(gD) → sm70_epilogue_vectorized.hpp</code> |
| <a id="decision-5daf4f6d5c59"></a><code>CuTe make_shape</code> | <code>size&lt;0&gt;(sAcc)、size&lt;1&gt;(sAcc) → sm70_epilogue_vectorized.hpp</code> <br> <code>size&lt;1&gt;(tAsA)、size&lt;2&gt;(tAsA) → sm100_mma_cpasync_warpspecialized.hpp</code> <br> <code>size&lt;1&gt;(tBsB)、size&lt;2&gt;(tBsB) → sm100_blockscaled_mma_mixed_tma_cpasync_warpspecialized.hpp</code> <br> <code>transform_leaf(gemm_mn, &#91;&#93;(auto s) { return conditional_return(cute::is_static&lt;decltype(s)&gt;{}, s, cutlass::FastDivmod(s)); })、gemm_k → copy_traits_sm90_im2col.hpp</code> <br> <code>ts0、Int&lt;StagesInput&gt;{} → sm100_ssd_gemm_tma_warpspecialized.hpp</code> |
| <a id="decision-26a6535bbe7d"></a><code>CuTe make_shape</code> | <code>ts0、ts0、Int&lt;StagesInput&gt;{} → sm100_ssd_gemm_tma_warpspecialized.hpp</code> <br> <code>ts0、ts1、Int&lt;StagesInput&gt;{} → sm100_ssd_epilogue.hpp</code> |
| <a id="decision-08b0fed66518"></a><code>CuTe make_stride</code> | <code>Int&lt;1&gt;{}、ldC → sgemm_sm80.cu</code> <br> <code>Int&lt;MMA_NSF&gt;{}、sSFBTileShape_N{} / Blk_MN{} * Blk_Elems{} → sm120_blockscaled_mma_builder.inl</code> <br> <code>Int&lt;MMA_NSF&gt;{}、size&lt;1&gt;(TileShapeSf_MNK{}) / Blk_MN{} * Blk_Elems{} → sm120_blockscaled_sparse_mma_builder.inl</code> <br> <code>Int&lt;MMA_NSF&gt;{}、size&lt;〈x〉&gt;(TileShape_MNK{}) / Blk_MN{} * Blk_Elems{} → sm120_blockscaled_mma_builder.inl；x 取 0、1</code> <br> <code>_0{}、_1{}、ts0 → sm100_ssd_gemm_tma_warpspecialized.hpp</code> <br> <code>_0{}、_1{}、ts1 → sm100_ssd_epilogue.hpp</code> |
| <a id="decision-5c3f1bb0a8af"></a><code>CuTe make_stride</code> | <code>_0{}、get&lt;0&gt;(sSFB_.stride())、get&lt;1&gt;(sSFB_.stride())、get&lt;2&gt;(sSFB_.stride()) → sm100_mma_warpspecialized_blockwise_scaling.hpp</code> <br> <code>_0{}、size&lt;1&gt;(TileShapeSFB{}) / size&lt;1&gt;(TileShape{}) → sm120_blockscaled_mma_tma.hpp</code> <br> <code>_1{}、_0{}、ts0 → sm100_ssd_gemm_tma_warpspecialized.hpp</code> <br> <code>_1{}、ts0 → sm100_ssd_gemm_tma_warpspecialized.hpp</code> <br> <code>append(get&lt;1&gt;(tma_basis), get&lt;2&gt;(tma_basis))、prepend(get&lt;3&gt;(tma_basis), get&lt;0&gt;(tma_basis)) → copy_traits_sm90_im2col.hpp</code> |
| <a id="decision-f915d3b442ea"></a><code>CuTe make_stride</code> | <code>basis_get(stride&lt;0,1&gt;(tma_layout_vt), gbasis_strides_common)、basis_get(stride&lt;0,0&gt;(tma_layout_vt), gbasis_strides_common) → copy_traits_sm90_im2col.hpp</code> <br> <code>get&lt;0&gt;(sSFA_.stride())、_0{}、get&lt;1&gt;(sSFA_.stride())、get&lt;2&gt;(sSFA_.stride()) → sm100_mma_warpspecialized_blockwise_scaling.hpp</code> <br> <code>ldA、Int&lt;1&gt;{} → sgemm_sm80.cu</code> <br> <code>ldB、Int&lt;1&gt;{} → sgemm_sm80.cu</code> <br> <code>sSFA_strideM{}、sSFA_strideK{} → sm120_blockscaled_mma_builder.inl</code> <br> <code>sSFB_strideN{}、sSFB_strideK{} → sm120_blockscaled_mma_builder.inl</code> |

固定源码示例。[layout.hpp L65-L65](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout.hpp#L65-L65) · [layout.hpp L366-L366](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout.hpp#L366-L366)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-deaecbc4ab4d"></a><code>_ffpa_attn_forward_cuda(Q,K,V,O,attn_bias,stages,acc,causal,softmax_scale,dropout_p,philox_seed,philox_offset,tma)</code> | <code>_ffpa_attn_forward_cuda(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, O: torch.Tensor &#124; None=None, attn_bias: torch.Tensor &#124; None=None, stages: int=2, acc: int=1, causal: int=0, softmax_scale: float=0.0, dropout_p: float=0.0, philox_seed: int=0, philox_offset: int=0, tma: int=0) → (O_storage, softmax_lse_storage&#91;..., :Q.size(2)&#93;)</code> |
| <a id="decision-9a8d07e75ba3"></a><code>_fwd_cuda_fake(Q,K,V,attn_bias,stages,acc,causal,softmax_scale,dropout_p,philox_seed,philox_offset,tma)</code> | <code>_fwd_cuda_fake(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, attn_bias: torch.Tensor, stages: int, acc: int, causal: int, softmax_scale: float, dropout_p: float, philox_seed: int, philox_offset: int, tma: int) → (O, softmax_lse)</code> |
| <a id="decision-bc8990249efd"></a><code>_fwd_cuda_torch_op(Q,K,V,attn_bias,stages,acc,causal,softmax_scale,dropout_p,philox_seed,philox_offset,tma)</code> | <code>_fwd_cuda_torch_op(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, attn_bias: torch.Tensor, stages: int, acc: int, causal: int, softmax_scale: float, dropout_p: float, philox_seed: int, philox_offset: int, tma: int) → (O, softmax_lse)</code> |

固定源码示例。[__init__.py L32-L78](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cuda/__init__.py#L32-L78) · [__init__.py L82-L101](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cuda/__init__.py#L82-L101)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-8ba2ddb95dc8"></a><code>mnnvl_moe_alltoallv(x,alltoall_info,workspace,ep_rank,ep_size)</code> | <code>mnnvl_moe_alltoallv(x: torch.Tensor, alltoall_info: MoEAlltoallInfo, workspace: torch.Tensor, ep_rank: int, ep_size: int) → output_tensor</code> |
| <a id="decision-d8903f7cdc43"></a><code>mnnvl_moe_alltoallv_prepare_without_allgather(expert_ids,scales,expert_statics,workspace,max_token_count_per_rank,ep_rank,ep_size,</code> | <code>mnnvl_moe_alltoallv_prepare_without_allgather(expert_ids: torch.Tensor, scales: torch.Tensor, expert_statics: Optional&#91;torch.Tensor&#93;, workspace: torch.Tensor, max_token_count_per_rank: int, ep_rank: int, ep_size: int, expert_count: int, slot_count: int, top_k: int) → (alltoall_info, prepared_local_experts, prepared_local_scales, gathered_expert_statics)</code> |
| <a id="decision-7632684c42b8"></a><code>moe_prepare(experts_ids,scales,experts_statics,workspace,max_token_count_per_rank,ep_rank,ep_size,expert_count,slot_count,top_k)</code> | <code>moe_prepare(experts_ids: torch.Tensor, scales: Optional&#91;torch.Tensor&#93;, experts_statics: Optional&#91;torch.Tensor&#93;, workspace: torch.Tensor, max_token_count_per_rank: int, ep_rank: int, ep_size: int, expert_count: int, slot_count: int, top_k: int) → (prepared_local_expert_ids, prepared_local_scales, send_rank_count_cum_sum, gather_send_rank_indices, recv_rank_count_cum_sum, gather_recv_rank_indices, gather_backward_recv_rank_indices, gathered_expert_statics)</code> |

固定源码示例。[trtllm_alltoall.py L189-L282](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/comm/trtllm_alltoall.py#L189-L282) · [trtllm_alltoall.py L486-L539](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/comm/trtllm_alltoall.py#L486-L539)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-7f8e6450f172"></a><code>CuTe make_layout</code> | <code>Shape&lt;_1,_1&gt;{} → print_latex.hpp</code> <br> <code>Swizzle&lt;B,M,S&gt; const&amp; sxor → swizzle_layout.hpp</code> <br> <code>ceil_div(shape, ceil_div(Int&lt;N&gt;{}, abs(stride)))、signum(stride) * ceil_div(abs(stride), Int&lt;N&gt;{}) → layout.hpp</code> <br> <code>dice(c, layout.shape())、dice(c, layout.stride()) → layout.hpp</code> <br> <code>f(get&lt;I&gt;(t))... → layout.hpp</code> <br> <code>get&lt;0&gt;(layout.shape())、compact_major&lt;LayoutLeft&gt;(filter_zeros(get&lt;0&gt;(layout.stride()), get&lt;0&gt;(layout.shape()))) → layout.hpp</code> |
| <a id="decision-67576f44895a"></a><code>CuTe make_layout</code> | <code>make_shape (size(thr_layout_vmnk_), Int&lt;1&gt;{})、make_stride(Int&lt;1&gt;{}, Int&lt;0&gt;{}) → mma_atom.hpp</code> <br> <code>make_shape (size&lt;1&gt;(thr_layout_vmnk_), size&lt;2&gt;(thr_layout_vmnk_))、make_stride( Int&lt;0&gt;{} , Int&lt;1&gt;{} ) → mma_atom.hpp</code> <br> <code>make_shape (size&lt;1&gt;(thr_layout_vmnk_), size&lt;2&gt;(thr_layout_vmnk_))、make_stride( Int&lt;1&gt;{} , Int&lt;0&gt;{} ) → mma_atom.hpp</code> <br> <code>make_shape(tile_size_mnk&lt;0&gt;(), tile_size_mnk&lt;1&gt;()) → mma_atom.hpp</code> <br> <code>make_shape(tile_size_mnk&lt;〈x〉&gt;(), tile_size_mnk&lt;2&gt;()) → mma_atom.hpp；x 取 0、1</code> |
| <a id="decision-727f03148b4f"></a><code>CuTe make_layout</code> | <code>shape * Int&lt;N&gt;{}、stride → layout.hpp</code> <br> <code>shape(sw)、make_stride( Int&lt;0&gt;{}, stride&lt;1&gt;(sw), Int&lt;0&gt;{}, stride&lt;3&gt;(sw), Int&lt;0&gt;{}) → swizzle_layout.hpp</code> <br> <code>shape(sw)、make_stride(stride&lt;0&gt;(sw), Int&lt;0&gt;{}, stride&lt;2&gt;(sw), Int&lt;0&gt;{}, size(sw)) → swizzle_layout.hpp</code> <br> <code>shape&lt;Is...&gt;(layout)、transform_leaf(stride&lt;Is...&gt;(layout), abs_fn{}) → layout.hpp</code> <br> <code>shape_div(shape, shape_div(Int&lt;N&gt;{}, abs(stride)))、shape_div(stride, Int&lt;N&gt;{}) → layout.hpp</code> <br> <code>shape、safe_div(stride, Int&lt;N&gt;{}) → layout.hpp</code> |
| <a id="decision-fa01d1a06590"></a><code>CuTe make_layout</code> | <code>shape、stride * Int&lt;N&gt;{} → layout.hpp</code> <br> <code>size&lt;0&gt;(AtomShape_MNK{}) → mma_atom.hpp</code> <br> <code>size&lt;1&gt;(AtomShape_MNK{}) → mma_atom.hpp</code> <br> <code>size&lt;1&gt;(thr_layout_vmnk_) → mma_atom.hpp</code> <br> <code>slice(c, layout.shape())、slice(c, layout.stride()) → layout.hpp</code> <br> <code>〈x〉&lt;N&gt;(layout.shape(), x.shape())、〈x〉&lt;N&gt;(layout.stride(), x.stride()) → layout.hpp；x 取 append、prepend、replace</code> |
| <a id="decision-90d8cfbcbae4"></a><code>CuTe make_ordered_layout</code> | <code>take&lt;1,R&gt;(layout.shape())、take&lt;1,R&gt;(layout.stride()) → layout.hpp</code> |
| <a id="decision-7c3943dd24eb"></a><code>CuTe make_shape</code> | <code>M、N → default_epilogue_array.hpp</code> <br> <code>M、N、K → print_svg.hpp</code> <br> <code>M、N、mock_L → default_epilogue_array.hpp</code> <br> <code>Ts const&amp;... t → layout.hpp</code> <br> <code>size(thr_layout_vmnk_)、Int&lt;1&gt;{} → mma_atom.hpp</code> <br> <code>size&lt;0&gt;(sA)、size&lt;0&gt;(sB) → cooperative_gemm.hpp</code> <br> <code>size&lt;0&gt;(sA)、size&lt;0&gt;(sB)、size&lt;1&gt;(sA) → cooperative_gemm.hpp</code> |
| <a id="decision-83ec46f14f82"></a><code>CuTe make_shape</code> | <code>size&lt;0&gt;(tCsA)、size&lt;1&gt;(tCsA) → cooperative_gemm.hpp</code> <br> <code>size&lt;0&gt;(tCsB)、size&lt;1&gt;(tCsB) → cooperative_gemm.hpp</code> <br> <code>size&lt;1&gt;(thr_layout_vmnk_)、size&lt;2&gt;(thr_layout_vmnk_) → mma_atom.hpp</code> <br> <code>tile_size&lt;0&gt;(mma)、tile_size&lt;1&gt;(mma)、tile_size&lt;2&gt;(mma) → mma_atom.hpp</code> <br> <code>tile_size_mnk&lt;0&gt;()、tile_size_mnk&lt;1&gt;() → mma_atom.hpp</code> <br> <code>tile_size_mnk&lt;0&gt;()、tile_size_mnk&lt;2&gt;() → mma_atom.hpp</code> <br> <code>tile_size_mnk&lt;1&gt;()、tile_size_mnk&lt;2&gt;() → mma_atom.hpp</code> |
| <a id="decision-680d7dbe441e"></a><code>CuTe make_shape</code> | <code>unwrap(shape&lt;0&gt;(gD))、unwrap(shape&lt;1&gt;(gD)) → scatter_epilogue.hpp</code> |
| <a id="decision-975b0df8d3b2"></a><code>CuTe make_stride</code> | <code>D、_1{}、make_stride(H*Q*D, Q*D) → 88_hopper_fmha.cu</code> <br> <code>H*Q*D、Q*D → 88_hopper_fmha.cu</code> <br> <code>H*Q、Q → 88_hopper_fmha.cu</code> <br> <code>Int&lt;0&gt;{}、Int&lt;1&gt;{} → mma_atom.hpp</code> <br> <code>Int&lt;0&gt;{}、stride&lt;1&gt;(sw)、Int&lt;0&gt;{}、stride&lt;3&gt;(sw)、Int&lt;0&gt;{} → swizzle_layout.hpp</code> <br> <code>Int&lt;1&gt;{}、Int&lt;0&gt;{} → mma_atom.hpp</code> <br> <code>Ts const&amp;... t → layout.hpp</code> |
| <a id="decision-93b656bbfd8d"></a><code>CuTe make_stride</code> | <code>_1{}、Q、make_stride(H*Q*D, Q*D) → 88_hopper_fmha.cu</code> <br> <code>_1{}、make_stride(H*Q, Q) → 88_hopper_fmha.cu</code> <br> <code>stride&lt;0&gt;(sw)、Int&lt;0&gt;{}、stride&lt;2&gt;(sw)、Int&lt;0&gt;{}、size(sw) → swizzle_layout.hpp</code> |
| <a id="decision-95047050cd57"></a><code>compute_target_rank_id(token_selected_experts,expert_count,ep_size)</code> | <code>compute_target_rank_id(token_selected_experts: torch.Tensor, expert_count: int, ep_size: int) → token_target_rank_ids</code> |
| <a id="decision-a128ed49c827"></a><code>forward_cuda(self,positions,query,key,offsets)</code> | <code>forward_cuda(self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor, offsets: Optional&#91;torch.Tensor&#93;=None) → (query, key)</code> |
| <a id="decision-9063bf84523b"></a><code>moe_comm_prepare_indices(gathered_target_rank_ids,real_rank_token_count_cum_sum,max_token_count_per_rank,expert_count,top_k,ep_ran</code> | <code>moe_comm_prepare_indices(gathered_target_rank_ids: torch.Tensor, real_rank_token_count_cum_sum: Optional&#91;torch.Tensor&#93;, max_token_count_per_rank: int, expert_count: int, top_k: int, ep_rank: int, ep_size: int) → (local_gather_indices, send_rank_count_cum_sum, send_rank_local_indices, recv_rank_count_cum_sum, recv_rank_local_indices, backward_recv_rank_local_indice)</code> |

固定源码示例。[layout.hpp L335-L335](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cute/layout.hpp#L335-L335) · [layout.hpp L366-L366](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout.hpp#L366-L366)
