# 固定 CUDA 示例对迭代器、分片和流水的检查

把诊断栈中最先失败的表达式代入当前实例，然后分别改一个形状、数据类型或架构开关。

例如一个依赖类型的 always_false 只在走进不支持的 fallback 时实例化。改变后端或恢复所需扩展后重新编译。 [依赖断言的失败路径](partition-and-stage-checks.md#fallback)

[编译问题入口](../cute-cpp/diagnosing-instantiation-errors.md) · [GPU Wiki](../../README.md#by-problem)

<a id="decide-predicates"></a>

### 元素类型、数值与转换

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-fbaf4ce4f8ba"></a><code>!(ThreadMap::kElementsPerAccess % AccessType::kElements)</code> | <code>cutlass::transform::threadblock::PredicatedTileAccessIteratorResidualLast&lt; Shape_, Element_, layout::AffineRankN&lt;2&gt;, AdvanceRank, ThreadMap_, AccessType_, fal</code> <br> <code>cutlass::transform::threadblock::PredicatedTileAccessIteratorResidualLast&lt; Shape_, Element_, layout::PitchLinear, AdvanceRank, ThreadMap_, AccessType_, Gather</code> |
| <a id="decision-e8e5db21782f"></a><code>(std::is_same_v&lt;Args, T&gt; &amp;&amp; ...)</code> | <code>hpc::store</code> |
| <a id="decision-98e729e4ab82"></a><code>AdvanceRank == 0 &#124;&#124; AdvanceRank == 1</code> | <code>cutlass::transform::threadblock::PredicatedTileAccessIteratorResidualLast&lt; Shape_, Element_, layout::AffineRank2ColumnMajor, AdvanceRank, ThreadMap_, AccessTy</code> <br> <code>cutlass::transform::threadblock::PredicatedTileAccessIteratorResidualLast&lt; Shape_, Element_, layout::AffineRank2RowMajor, AdvanceRank, ThreadMap_, AccessType_</code> |
| <a id="decision-9ca52bad2a90"></a><code>AdvanceRank == 0 &#124;&#124; AdvanceRank == 1</code> | <code>cutlass::transform::threadblock::PredicatedTileAccessIteratorResidualLast&lt; Shape_, Element_, layout::AffineRankN&lt;2&gt;, AdvanceRank, ThreadMap_, AccessType_, fal</code> <br> <code>cutlass::transform::threadblock::PredicatedTileAccessIteratorResidualLast&lt; Shape_, Element_, layout::ColumnMajorInterleaved, AdvanceRank, Thread</code> <br> <code>cutlass::transform::threadblock::PredicatedTileAccessIteratorResidualLast&lt; Shape_, Element_, layout::RowMajorInterleaved, AdvanceRank, ThreadMap</code> |
| <a id="decision-2b989ca5d5d4"></a><code>AdvanceRank == 0 &#124;&#124; AdvanceRank == 1</code> | <code>cutlass::transform::threadblock::PredicatedTileAccessIteratorResidualLast&lt; Shape_, Element_, layout::〈x〉, AdvanceRank, ThreadMap_, AccessType_, Gather；x 取 ColumnMajor、PitchLinear</code> <br> <code>cutlass::transform::threadblock::PredicatedTileIteratorResidualLast&lt; Shape_, Element_, layout::AffineRank2ColumnMajor, AdvanceRank, ThreadMap_, AccessSize, fa</code> |
| <a id="decision-4aa42bac366e"></a><code>AdvanceRank == 0 &#124;&#124; AdvanceRank == 1</code> | <code>cutlass::transform::threadblock::PredicatedTileIteratorResidualLast&lt; Shape_, Element_, layout::AffineRank2RowMajor, AdvanceRank, ThreadMap_, AccessSize, false</code> <br> <code>cutlass::transform::threadblock::PredicatedTileIteratorResidualLast&lt; Shape_, Element_, layout::AffineRankN&lt;2&gt;, AdvanceRank, ThreadMap_, AccessSize, false&gt;</code> <br> <code>cutlass::transform::threadblock::PredicatedTileIteratorResidualLast&lt; Shape_, Element_, layout::ColumnMajorInterleaved, AdvanceRank, ThreadMap_,</code> |
| <a id="decision-8b64813e6245"></a><code>AdvanceRank == 0 &#124;&#124; AdvanceRank == 1</code> | <code>cutlass::transform::threadblock::PredicatedTileIteratorResidualLast&lt; Shape_, Element_, layout::RowMajorInterleaved, AdvanceRank, ThreadMap_, Acc</code> |
| <a id="decision-f75885ccac59"></a><code>CUTE_STATIC_V(size&lt;0&gt;(acc_o_rowcol)) == kNRows</code> | <code>flash::Softmax::rescale_o</code> |
| <a id="decision-f3caec2013fd"></a><code>CUTE_STATIC_V(size&lt;0&gt;(scores)) == kNRows</code> | <code>flash::Softmax::max_get_scale</code> |
| <a id="decision-b6a78fea373e"></a><code>I == 0 &#124;&#124; I == 1</code> | <code>flashinfer::mamba::checkpointing::Pair&lt;int8_t&gt;::operator&#91;&#93;</code> |
| <a id="decision-74634ef808af"></a><code>Layout0::rank == 2</code> | <code>FLASH_NAMESPACE::max_scale_exp2_sum</code> <br> <code>FLASH_NAMESPACE::scale_apply_exp2</code> <br> <code>flash::scale_apply_exp2</code> <br> <code>flashinfer::scale_apply_exp2</code> |
| <a id="decision-63db194b15d6"></a><code>Layout1::rank == 1</code> | <code>FLASH_NAMESPACE::max_scale_exp2_sum</code> <br> <code>FLASH_NAMESPACE::scale_apply_exp2</code> <br> <code>flash::scale_apply_exp2</code> <br> <code>flashinfer::scale_apply_exp2</code> |
| <a id="decision-e48c538ab181"></a><code>N % 2 == 0</code> | <code>hpc::to 当 (std::is_same_v&lt;T, float&gt; &amp;&amp; std::is_same_v&lt;U, __nv_bfloat16&gt;) / (std::is_same_v&lt;T, float&gt; &amp;&amp; std::is_same_v&lt;U, __half2&gt;) / (std::is_same_v&lt;T, __nv_bfloat16&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, __nv_bfloat162&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, __half2&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, float&gt; &amp;&amp; std::is_same_v&lt;U, __nv_fp8x4_e4m3&gt;) / (std::is_same_v&lt;T, __nv_fp8x4_e4m3&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, __nv_fp8_e4m3&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, __nv_bfloat162&gt; &amp;&amp; std::is_same_v&lt;U, __nv_fp8x4_e4m3&gt;)</code> |
| <a id="decision-a2769083c857"></a><code>N % 4 == 0</code> | <code>hpc::to 当 (std::is_same_v&lt;T, float&gt; &amp;&amp; std::is_same_v&lt;U, __nv_bfloat16&gt;) / (std::is_same_v&lt;T, float&gt; &amp;&amp; std::is_same_v&lt;U, __half2&gt;) / (std::is_same_v&lt;T, __nv_bfloat16&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, __nv_bfloat162&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, __half2&gt; &amp;&amp; std::is_same_v&lt;U, float&gt;) / (std::is_same_v&lt;T, float&gt; &amp;&amp; std::is_same_v&lt;U, __nv_fp8x4_e4m3&gt;)</code> |
| <a id="decision-62b8aac96975"></a><code>N &gt; 0</code> | <code>cute::make_int_tuple</code> |
| <a id="decision-db4b77f05c90"></a><code>T::kElements == U::kElements</code> | <code>array_convert</code> |
| <a id="decision-ed017aea81e0"></a><code>complex&lt;bfloat16_t&gt;(e&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-e3d9d267602c"></a><code>complex&lt;bfloat16_t&gt;(four_minus_pi&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-296dc1d8c2df"></a><code>complex&lt;bfloat16_t&gt;(half&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-abfd0bc85e4b"></a><code>complex&lt;bfloat16_t&gt;(half_pi&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-505d1304a0f2"></a><code>complex&lt;bfloat16_t&gt;(half_root_two&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-94bc57a1da80"></a><code>complex&lt;bfloat16_t&gt;(ln_ln_two&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-f00d9ad30aef"></a><code>complex&lt;bfloat16_t&gt;(ln_two&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-623bf5dd87d5"></a><code>complex&lt;bfloat16_t&gt;(one&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-50767d743e2c"></a><code>complex&lt;bfloat16_t&gt;(pi&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-bc2d8f053cc7"></a><code>complex&lt;bfloat16_t&gt;(pi_minus_three&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-611eadc0e786"></a><code>complex&lt;bfloat16_t&gt;(root_half_pi&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-8946da320f9d"></a><code>complex&lt;bfloat16_t&gt;(root_ln_four&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-2bf95f87e33c"></a><code>complex&lt;bfloat16_t&gt;(root_pi&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-532934b1cbd0"></a><code>complex&lt;bfloat16_t&gt;(root_two&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-385794437c03"></a><code>complex&lt;bfloat16_t&gt;(root_two_pi&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-76af2c3a9136"></a><code>complex&lt;bfloat16_t&gt;(third&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-6ab9a80cb22d"></a><code>complex&lt;bfloat16_t&gt;(two&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-c34382707a7b"></a><code>complex&lt;bfloat16_t&gt;(two_pi&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-fdd1d891ed32"></a><code>complex&lt;bfloat16_t&gt;(twothirds&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-4b10ad82da0c"></a><code>complex&lt;bfloat16_t&gt;(zero&lt;bfloat16_t&gt;(), bfloat16_t())</code> | <code>constants.h</code> |
| <a id="decision-2d9f7ade21de"></a><code>complex&lt;double&gt;(e&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-fff24fb176f4"></a><code>complex&lt;double&gt;(four_minus_pi&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-adfd17564f01"></a><code>complex&lt;double&gt;(half&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-4b15089d7e14"></a><code>complex&lt;double&gt;(half_pi&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-2aec2d5e1360"></a><code>complex&lt;double&gt;(half_root_two&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-04c1d895e718"></a><code>complex&lt;double&gt;(ln_ln_two&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-ef5e52811af4"></a><code>complex&lt;double&gt;(ln_two&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-62dcaec2fc6b"></a><code>complex&lt;double&gt;(one&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-43a8b2266e21"></a><code>complex&lt;double&gt;(pi&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-6ca798c38185"></a><code>complex&lt;double&gt;(pi_minus_three&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-ec5d2a95b0b1"></a><code>complex&lt;double&gt;(root_half_pi&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-ff2ec354038f"></a><code>complex&lt;double&gt;(root_ln_four&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-e6e0a62b3c48"></a><code>complex&lt;double&gt;(root_pi&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-b2bdc31a0ae8"></a><code>complex&lt;double&gt;(root_two&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-d0813cadb2af"></a><code>complex&lt;double&gt;(root_two_pi&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-4db6e82723d6"></a><code>complex&lt;double&gt;(third&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-448cc9ed89a3"></a><code>complex&lt;double&gt;(two&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-ed5111f3394b"></a><code>complex&lt;double&gt;(two_pi&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-435b85970c3d"></a><code>complex&lt;double&gt;(twothirds&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-e9b1497e351b"></a><code>complex&lt;double&gt;(zero&lt;double&gt;(), double())</code> | <code>constants.h</code> |
| <a id="decision-0aab84c40bd6"></a><code>complex&lt;float&gt;(e&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-6596a3e1c977"></a><code>complex&lt;float&gt;(four_minus_pi&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-8cee47c83473"></a><code>complex&lt;float&gt;(half&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-45826d7cba19"></a><code>complex&lt;float&gt;(half_pi&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-fe3e4f805ddc"></a><code>complex&lt;float&gt;(half_root_two&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-d171ada5c5b1"></a><code>complex&lt;float&gt;(ln_ln_two&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-08a8ec7b476a"></a><code>complex&lt;float&gt;(ln_two&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-2a318736ef21"></a><code>complex&lt;float&gt;(one&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-8fee36e0d38d"></a><code>complex&lt;float&gt;(pi&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-c0e2f419329f"></a><code>complex&lt;float&gt;(pi_minus_three&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-6570fdafeebb"></a><code>complex&lt;float&gt;(root_half_pi&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-3ccfd0852aa0"></a><code>complex&lt;float&gt;(root_ln_four&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-93848d7169c1"></a><code>complex&lt;float&gt;(root_pi&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-326500c57486"></a><code>complex&lt;float&gt;(root_two&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-4e468402a785"></a><code>complex&lt;float&gt;(root_two_pi&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-dbb86317ca12"></a><code>complex&lt;float&gt;(third&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-0e5768287f7a"></a><code>complex&lt;float&gt;(two&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-cc52dfa39309"></a><code>complex&lt;float&gt;(two_pi&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-13cd09a8180c"></a><code>complex&lt;float&gt;(twothirds&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-1010aeed12db"></a><code>complex&lt;float&gt;(zero&lt;float&gt;(), float())</code> | <code>constants.h</code> |
| <a id="decision-6d67f92a63d9"></a><code>complex&lt;half_t&gt;(e&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-2b518afab6ef"></a><code>complex&lt;half_t&gt;(four_minus_pi&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-c31f65ecc5c0"></a><code>complex&lt;half_t&gt;(half&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-65925eabb0fe"></a><code>complex&lt;half_t&gt;(half_pi&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-7d5ae1b4e1f2"></a><code>complex&lt;half_t&gt;(half_root_two&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-04dce68f76c7"></a><code>complex&lt;half_t&gt;(ln_ln_two&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-b0b35bfd9ebd"></a><code>complex&lt;half_t&gt;(ln_two&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-6608a6935723"></a><code>complex&lt;half_t&gt;(one&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-be068c2828be"></a><code>complex&lt;half_t&gt;(pi&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-9c36873618ba"></a><code>complex&lt;half_t&gt;(pi_minus_three&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-d03cb6c40e48"></a><code>complex&lt;half_t&gt;(root_half_pi&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-bb39b3f142a5"></a><code>complex&lt;half_t&gt;(root_ln_four&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-fc5291aab514"></a><code>complex&lt;half_t&gt;(root_pi&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-7579e49fe19d"></a><code>complex&lt;half_t&gt;(root_two&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-abc9306a7f51"></a><code>complex&lt;half_t&gt;(root_two_pi&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-dd06994bd36a"></a><code>complex&lt;half_t&gt;(third&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-6af8ccbe8e65"></a><code>complex&lt;half_t&gt;(two&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-6bf21d972045"></a><code>complex&lt;half_t&gt;(two_pi&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-2a0fb6d26df3"></a><code>complex&lt;half_t&gt;(twothirds&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-dd2c396becd1"></a><code>complex&lt;half_t&gt;(zero&lt;half_t&gt;(), half_t())</code> | <code>constants.h</code> |
| <a id="decision-d0e464ac15a7"></a><code>complex&lt;tfloat32_t&gt;(e&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-62f598848668"></a><code>complex&lt;tfloat32_t&gt;(four_minus_pi&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-3229dd2998b6"></a><code>complex&lt;tfloat32_t&gt;(half&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-8ba55d685e71"></a><code>complex&lt;tfloat32_t&gt;(half_pi&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-f82320e7e06b"></a><code>complex&lt;tfloat32_t&gt;(half_root_two&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-2337c0f2d624"></a><code>complex&lt;tfloat32_t&gt;(ln_ln_two&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-c08745eaa801"></a><code>complex&lt;tfloat32_t&gt;(ln_two&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-a918cb04b321"></a><code>complex&lt;tfloat32_t&gt;(one&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-1b268fbbc47b"></a><code>complex&lt;tfloat32_t&gt;(pi&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-6e0324071fcf"></a><code>complex&lt;tfloat32_t&gt;(pi_minus_three&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-617efde31962"></a><code>complex&lt;tfloat32_t&gt;(root_half_pi&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-ee9dafd03da4"></a><code>complex&lt;tfloat32_t&gt;(root_ln_four&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-5f162afa63cf"></a><code>complex&lt;tfloat32_t&gt;(root_pi&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-ccc4e293c00f"></a><code>complex&lt;tfloat32_t&gt;(root_two&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-21e36ab74e0b"></a><code>complex&lt;tfloat32_t&gt;(root_two_pi&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-1e285c70e68a"></a><code>complex&lt;tfloat32_t&gt;(third&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-6a4ca69b5b47"></a><code>complex&lt;tfloat32_t&gt;(two&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-6c2bf8a30c50"></a><code>complex&lt;tfloat32_t&gt;(two_pi&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-326b359256fa"></a><code>complex&lt;tfloat32_t&gt;(twothirds&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-e2aba9645c54"></a><code>complex&lt;tfloat32_t&gt;(zero&lt;tfloat32_t&gt;(), tfloat32_t())</code> | <code>constants.h</code> |
| <a id="decision-4b3f9f274244"></a><code>conjunction&lt;bool_constant&lt;tuple_size&lt;tuple_element_t&lt;0,T&gt;&gt;::value == tuple_size&lt;tuple_element_t&lt;Is,T&gt;&gt;::value&gt;...&gt;::value</code> | <code>cute::detail::zip</code> |
| <a id="decision-16dd4eefc83e"></a><code>cute::is_same_v&lt;ElementAccumulator, ElementBlockScale&gt;</code> | <code>GroupScaleGemm</code> |
| <a id="decision-5bfcf3db0ff4"></a><code>cute::is_same_v&lt;F4Type,cutlass::float_e2m1_t&gt; &#124;&#124; cute::is_same_v&lt;F4Type,type_erased_dynamic_float4_t&gt;</code> | <code>cutlass::mx_float4_t</code> <br> <code>cutlass::nv_float4_t</code> |
| <a id="decision-d0d4f76a4c58"></a><code>cute::is_same_v&lt;F6Type,cutlass::float_e2m3_t&gt; &#124;&#124; cute::is_same_v&lt;F6Type,cutlass::float_e3m2_t&gt; &#124;&#124; cute::is_same_v&lt;F6Type,type_erased_dynamic_float6_t&gt;</code> | <code>cutlass::mx_float6_t</code> |
| <a id="decision-ebe65734861a"></a><code>cute::is_same_v&lt;F8Type,cutlass::float_e5m2_t&gt; &#124;&#124; cute::is_same_v&lt;F8Type,cutlass::float_e4m3_t&gt; &#124;&#124; cute::is_same_v&lt;F8Type,type_erased_dynamic_float8_t&gt;</code> | <code>cutlass::mx_float8_t</code> |
| <a id="decision-ddbbea94e329"></a><code>cute::is_same_v&lt;cutlass::float_e5m2_t, typename EngineIn::value_type&gt; &amp;&amp; cute::is_same_v&lt;cutlass::half_t, typename EngineOut::value_type&gt;</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-1ace530b6f10"></a><code>cutlass::detail::dependent_false&lt;T_&gt;</code> | <code>functional.h，(cute::is_same_v&lt;T_, float&gt;) / (cute::is_same_v&lt;T_, double&gt;)</code> |
| <a id="decision-23466ba5ecf9"></a><code>cutlass::is_same_v&lt;ElementA, ElementB&gt;</code> | <code>TestbedGemvFp4SFDBase</code> |
| <a id="decision-bb929553fb0c"></a><code>cutlass::is_same_v&lt;ElementCompute, float&gt;</code> | <code>TestbedGemvFp4SFDBase</code> |
| <a id="decision-b2dac496222a"></a><code>cutlass::is_same_v&lt;LayoutA, cutlass::layout::RowMajor&gt;</code> | <code>TestbedGemvFp4SFDBase</code> |
| <a id="decision-89204e801880"></a><code>cutlass::is_same_v&lt;LayoutC, cutlass::layout::ColumnMajor&gt;</code> | <code>TestbedGemvFp4SFDBase</code> |
| <a id="decision-cf6f9be3c4ff"></a><code>cutlass::is_same_v&lt;LayoutD, cutlass::layout::ColumnMajor&gt;</code> | <code>TestbedGemvFp4SFDBase</code> |
| <a id="decision-2e03b642da04"></a><code>cutlass::is_same_v&lt;LayoutSFD, cutlass::layout::ColumnMajor&gt;</code> | <code>TestbedGemvFp4SFDBase</code> |
| <a id="decision-f5d7c6fd5d5d"></a><code>decltype(size&lt;0&gt;(acc_o_rowcol))::value == NUM_ROWS_PER_THREAD</code> | <code>flashinfer::OnlineSoftmax::rescale_o</code> |
| <a id="decision-87a77db67db6"></a><code>decltype(size&lt;0&gt;(acc_o_rowcol))::value == kNRows</code> | <code>FLASH_NAMESPACE::Softmax::softmax_rescale_o 当 (Is_first)</code> |
| <a id="decision-3fb6abc72538"></a><code>decltype(size&lt;0&gt;(scores))::value == kNRows</code> | <code>FLASH_NAMESPACE::Softmax::softmax_rescale_o</code> |
| <a id="decision-ef3788375305"></a><code>dependent_false&lt;IntTupleA&gt;</code> | <code>int_tuple.hpp，(is_tuple&lt;IntTupleA&gt;::value &#124;&#124; is_tuple&lt;IntTupleB&gt;::value)</code> |
| <a id="decision-461f9ae21765"></a><code>detail::relatively_equal_float(a, b, epsilon, nonzero_floor)</code> | <code>relatively_equal.h</code> |
| <a id="decision-11164c6304d3"></a><code>detail::relatively_equal_float&lt;float&gt;(a, b, epsilon, nonzero_floor)</code> | <code>relatively_equal.h</code> |
| <a id="decision-0d70a1b3b164"></a><code>fma(c, a, b, c)</code> | <code>complex.hpp</code> |
| <a id="decision-cb741462bc92"></a><code>has_single_bit(uint32_t(S1))</code> | <code>swizzle.hpp</code> |
| <a id="decision-ad3736d0394c"></a><code>is_same_v&lt;T_, element_type&gt;</code> | <code>cute::subbyte_reference::operator=</code> |
| <a id="decision-8b8782e5b231"></a><code>is_static&lt;LayoutAccum&gt;::value</code> | <code>fp8_accumulation.hpp</code> |
| <a id="decision-27fb1bd8813a"></a><code>is_static&lt;LayoutScale&gt;::value</code> | <code>fp8_accumulation.hpp</code> |
| <a id="decision-db0253ca2eac"></a><code>is_static&lt;LayoutScaleA&gt;::value</code> | <code>fp8_accumulation.hpp</code> |
| <a id="decision-6a2d1161cb77"></a><code>is_static&lt;LayoutScaleB&gt;::value</code> | <code>fp8_accumulation.hpp</code> |
| <a id="decision-59cf5f8e78d7"></a><code>is_static_v&lt;AtomLayout&gt;</code> | <code>mixed_dtype_utils.hpp</code> |
| <a id="decision-d50d36840ef5"></a><code>is_static_v&lt;ValLayout&gt;</code> | <code>mixed_dtype_utils.hpp</code> |
| <a id="decision-9c35fb5c0ec7"></a><code>kContainerTypeNumLogicalElements != 0</code> | <code>cutlass::detail::StorageContainerCalculator</code> |
| <a id="decision-9af3e16c7a74"></a><code>os &lt;&lt; float(v)</code> | <code>bfloat.hpp，!defined(__CUDACC_RTC__)</code> |
| <a id="decision-795ef7152ca9"></a><code>reinterpret_cast&lt;bfloat16_t const &amp;&gt;(bits)</code> | <code>constants.h</code> |
| <a id="decision-653dcaa73c1a"></a><code>reinterpret_cast&lt;double const &amp;&gt;(bits)</code> | <code>constants.h</code> |
| <a id="decision-169b388f03cc"></a><code>reinterpret_cast&lt;float const &amp;&gt;(bits)</code> | <code>constants.h</code> |
| <a id="decision-9daede0cbfaf"></a><code>reinterpret_cast&lt;half_t const &amp;&gt;(bits)</code> | <code>constants.h</code> |
| <a id="decision-95ac2bd564e5"></a><code>reinterpret_cast&lt;tfloat32_t const &amp;&gt;(bits)</code> | <code>constants.h</code> |
| <a id="decision-fcda76d29960"></a><code>size(acc_dq) == size(tdQgdQaccum)</code> | <code>FLASH_NAMESPACE::compute_dq_dk_dv_1colblock 当 m_block &gt;= m_block_min / (!Is_last) / (!Seq_parallel)</code> |
| <a id="decision-0359c594f485"></a><code>size&lt;0&gt;(TileShape{}) == ScaleGranularityM * ScaleMsPerTile</code> | <code>GroupScaleConfig</code> |
| <a id="decision-ba1065e9ad6e"></a><code>size&lt;0&gt;(max) == size&lt;0&gt;(tensor)</code> | <code>FLASH_NAMESPACE::max_scale_exp2_sum</code> <br> <code>FLASH_NAMESPACE::scale_apply_exp2</code> <br> <code>flash::scale_apply_exp2</code> <br> <code>flashinfer::scale_apply_exp2</code> |
| <a id="decision-9d6129242aa7"></a><code>size&lt;1&gt;(TileShape{}) == ScaleGranularityN * ScaleNsPerTile</code> | <code>GroupScaleConfig</code> |
| <a id="decision-a5fb4f1cceb4"></a><code>static_cast&lt;T&gt;(x)</code> | <code>real.h</code> |
| <a id="decision-fb11e42ffb74"></a><code>std::is_same&lt;typename TiledMmaInter1::AtomLayoutA_TV, GMMA::ALayout_64x16&gt;::value</code> | <code>cutlass::ssd::collective::SsdMainloopTmaWarpSpecialized::pre_inter_1</code> |
| <a id="decision-1c5246f6435d"></a><code>std::is_same_v&lt;InputT, cutlass::bfloat16_t&gt; &#124;&#124; std::is_same_v&lt;InputT, cutlass::half_t&gt;</code> | <code>Traits</code> |
| <a id="decision-b7a9c5050b8c"></a><code>std::is_same_v&lt;T, half_t&gt; &#124;&#124; std::is_same_v&lt;T, bfloat16_t&gt;</code> | <code>FlashAttnConfig</code> |
| <a id="decision-3e8b05770a43"></a><code>tuple_size&lt;IntTupleA&gt;::value &gt;= tuple_size&lt;IntTupleB&gt;::value</code> | <code>cute::round_up 当 (is_tuple&lt;IntTupleA&gt;::value &amp;&amp; is_tuple&lt;IntTupleB&gt;::value)</code> |
| <a id="decision-1f104f580914"></a><code>tuple_size&lt;remove_cvref_t&lt;decltype(init)&gt;&gt;::value &gt; 0</code> | <code>cute::fill_int_tuple_from 当 (is_static&lt;remove_cvref_t&lt;decltype(r)&gt;&gt;::value) / (is_tuple&lt;remove_cvref_t&lt;decltype(r)&gt;&gt;::value)</code> |
| <a id="decision-a0498b93d1fe"></a><code>uint128_t( (hilo_.lo &lt;&lt; sh), (hilo_.hi &lt;&lt; sh) &#124; uint64_t(hilo_.lo &gt;&gt; (storage_bits_ - sh)) )</code> | <code>uint128.hpp，(sh == 0) / (sh &gt;= storage_bits_)</code> |
| <a id="decision-fd72bd51abf3"></a><code>using LinearCombinationGELU = LinearCombinationGeneric&lt;GELU, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round, true&gt;</code> | <code>linear_combination_gelu.h</code> |
| <a id="decision-b74ab8c62ec0"></a><code>using LinearCombinationHardSwish = LinearCombinationGeneric&lt;HardSwish, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round&gt;</code> | <code>linear_combination_hardswish.h</code> |
| <a id="decision-da19387171c4"></a><code>using LinearCombinationSigmoid = LinearCombinationGeneric&lt;Sigmoid, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round, true&gt;</code> | <code>linear_combination_sigmoid.h</code> |
| <a id="decision-e3f16807993e"></a><code>using LinearCombinationSilu = LinearCombinationGeneric&lt;SiLu, ElementOutput_, Count, ElementAccumulator_, ElementCompute_, Scale, Round, true&gt;</code> | <code>linear_combination_silu.h</code> |
| <a id="decision-675e8537967a"></a><code>using int4b_t = integer_subbyte&lt;4, true&gt;</code> | <code>integer_subbyte.h</code> |
| <a id="decision-a998721ad291"></a><code>using uint4b_t = integer_subbyte&lt;4, false&gt;</code> | <code>integer_subbyte.h</code> |

固定源码示例。[flash_bwd_kernel.h L676](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/flash_bwd_kernel.h#L676) · [softmax.h L140](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/softmax.h#L140)

### 参考值与误差

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-837ff9c9d3c6"></a><code>(Dividend % Divisor == 0)</code> | <code>cutlass::divide_assert</code> |
| <a id="decision-e7d2b51e6bcd"></a><code>(a == b)</code> | <code>relatively_equal.h</code> |
| <a id="decision-37e2aa9f1e76"></a><code>diff &lt; epsilon * (abs_A + abs_B)</code> | <code>relatively_equal.h</code> |
| <a id="decision-635f196d1bc4"></a><code>diff &lt; epsilon * nonzero_floor</code> | <code>relatively_equal.h，(a == b) / (a == zero &#124;&#124; b == zero &#124;&#124; diff &lt; nonzero_floor)</code> |
| <a id="decision-c0247f8b3346"></a><code>kVectorSize == 16</code> | <code>TestbedGemvFp4SFDBase</code> |

固定源码示例。[91_fp4_gemv.cu L177-L177](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/91_fp4_gemv/91_fp4_gemv.cu#L177-L177) · [fast_math.h L140](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/fast_math.h#L140)

### 调度、目标与后端

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-d15e652f98b6"></a><code>!detail::is_use_rmem_A&lt;ElementA, GmemLayoutA, ElementB, GmemLayoutB&gt;()</code> | <code>sm90_common.inl</code> |
| <a id="decision-3ef27a4a1e1c"></a><code>!detail::is_use_rmem_A&lt;ElementA, GmemLayoutATag, ElementB, GmemLayoutBTag&gt;()</code> | <code>cutlass::gemm::collective::CollectiveBuilder&lt; arch::Sm90, arch::OpClassTensorOp, ElementA, GmemLayoutATag, AlignmentA, ElementB, GmemLayoutBTag, Alignme</code> <br> <code>sm90_common.inl</code> |
| <a id="decision-7961604e6104"></a><code>!kPreload &#124;&#124; (kIsHalf &amp;&amp; ArchTag::kMinComputeCapability &gt;= 80 &amp;&amp; kOutputInRF)</code> | <code>AttentionBackwardKernel</code> |
| <a id="decision-5da0a21ee20c"></a><code>((SfVectorSize == 32 &amp;&amp; cute::is_same_v&lt;KernelScheduleAuto, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelTmaWarpSpecializedPingpong, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelTmaWarpSpecializedCooperative, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledGemmSm100, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelSchedulePtrArrayBlockScaledGemmSm100, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 64 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledSparseGemmSm100, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledGemmSm120, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 64 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledSparseGemmSm120, BuilderScheduleTag&gt;) )</code> | <code>sm1xx_common.inl，(cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm120, BuilderScheduleTag&gt;) / (cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm120, BuilderScheduleTag&gt;) / ((sizeof_bits_v&lt;ElementA&gt; &gt;= 6 &amp;&amp; sizeof_bits_v&lt;ElementA&gt; &lt;= 8) &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; &gt;= 6 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; &lt;= 8)) / (( sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 8)) &#124;&#124; ((sizeof_bits_v&lt;ElementA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 8) &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4)) / (sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4) / (UmmaMajorA == UMMA::Major::K &amp;&amp; UmmaMajorB == UMMA::Major::K)</code> |
| <a id="decision-1c03f88819ee"></a><code>((SfVectorSizeA == 32 &amp;&amp; cute::is_same_v&lt;KernelScheduleAuto, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSizeA == 32 &amp;&amp; cute::is_same_v&lt;KernelTmaWarpSpecializedPingpong, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSizeA == 32 &amp;&amp; cute::is_same_v&lt;KernelTmaWarpSpecializedCooperative, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSizeA == 32 &amp;&amp; cute::is_same_v&lt;KernelPtrArrayTmaWarpSpecializedPingpong, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSizeA == 32 &amp;&amp; cute::is_same_v&lt;KernelPtrArrayTmaWarpSpecializedCooperative, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSizeA == 32 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledGemmSm100, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSizeA == 32 &amp;&amp; cute::is_base_of_v&lt;KernelSchedulePtrArrayBlockScaledGemmSm100, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSizeA == 64 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledSparseGemmSm100, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSizeA == 32 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledGemmSm120, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSizeA == 64 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledSparseGemmSm120, BuilderScheduleTag&gt;) )</code> | <code>sm1xx_common.inl，(((sizeof_bits_v&lt;ElementA&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 8) &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 8) ) &amp;&amp; (!(sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4) ) )</code> |
| <a id="decision-84f8c48d49d1"></a><code>(H_Q/2)*D_Q*sizeof(bf16) &gt;= NUM_EPI_SPLITKV_BUFS*(H_Q/2)*(B_EPI_SPLITKV*2)*sizeof(float)</code> | <code>sm100::fwd_for_small_topk::head128::KernelTemplate</code> |
| <a id="decision-b29cdbdc3ee9"></a><code>(SfVectorSize == 32 &amp;&amp; cute::is_same_v&lt;KernelScheduleAuto, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledGemmSm100, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelTmaWarpSpecializedPingpong, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelPtrArrayTmaWarpSpecializedCooperative, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelPtrArrayTmaWarpSpecializedPingpong, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelTmaWarpSpecializedCooperative, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelSchedulePtrArrayBlockScaledGemmSm100, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 64 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledSparseGemmSm100, BuilderScheduleTag&gt; &#124;&#124; (SfVectorSize == 32 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledGemmSm120, BuilderScheduleTag&gt;) &#124;&#124; (SfVectorSize == 64 &amp;&amp; cute::is_base_of_v&lt;KernelScheduleBlockScaledSparseGemmSm120, BuilderScheduleTag&gt;) )</code> | <code>sm1xx_common.inl，(cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm120, BuilderScheduleTag&gt;) / (cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm120, BuilderScheduleTag&gt;) / ((sizeof_bits_v&lt;ElementA&gt; &gt;= 6 &amp;&amp; sizeof_bits_v&lt;ElementA&gt; &lt;= 8) &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; &gt;= 6 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; &lt;= 8))</code> |
| <a id="decision-8cf634e55fc1"></a><code>(UmmaMajorA == UMMA::Major::K &amp;&amp; UmmaMajorB == UMMA::Major::K)</code> | <code>sm1xx_common.inl，(((sizeof_bits_v&lt;ElementA&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 8) &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 8) ) &amp;&amp; (!(sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4) ) ) / ((sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4)) / (cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm120, BuilderScheduleTag&gt;) / (cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm120, BuilderScheduleTag&gt;)</code> |
| <a id="decision-0e35b2e73e64"></a><code>(UmmaMajorA == UMMA::Major::K &amp;&amp; UmmaMajorB == UMMA::Major::K)</code> | <code>sm1xx_common.inl，(((sizeof_bits_v&lt;ElementA&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 8) &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 8) ) &amp;&amp; (!(sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4) ) ) / ((sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4)) / (cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm120, BuilderScheduleTag&gt;) / (cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm120, BuilderScheduleTag&gt;) / (SfVectorSizeA == 16 &#124;&#124; SfVectorSizeB == 16 &#124;&#124; cute::is_same_v&lt;ElementSFA, cutlass::float_ue4m3_t&gt; )</code> |
| <a id="decision-7a62bf1ae573"></a><code>(cute::is_same_v&lt;ElementA, cutlass::type_erased_dynamic_float4_t&gt; &amp;&amp; cute::is_same_v&lt;ElementB, cutlass::type_erased_dynamic_float4_t&gt;) &#124;&#124; (cute::is_same_v&lt;ElementA, cutlass::float_e2m1_t&gt; &amp;&amp; cute::is_same_v&lt;ElementB, cutlass::float_e2m1_t&gt;)</code> | <code>sm1xx_common.inl，(((sizeof_bits_v&lt;ElementA&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 8) &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 8) ) &amp;&amp; (!(sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4) ) ) / ((sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4)) / (cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm120, BuilderScheduleTag&gt;)</code> |
| <a id="decision-ef5f7941dbb2"></a><code>(size&lt;0&gt;(TileShape{}) % size&lt;0&gt;(SmemLayoutAtomA{})) == 0</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-561513c758b0"></a><code>(size&lt;1&gt;(TileShape{}) % size&lt;0&gt;(SmemLayoutAtomB{})) == 0</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-955ca2b06dfd"></a><code>(size&lt;2&gt;(TileShape{}) % size&lt;1&gt;(SmemLayoutAtomA{})) == 0</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-3599bb534ec1"></a><code>(size&lt;2&gt;(TileShape{}) % size&lt;1&gt;(SmemLayoutAtomB{})) == 0</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-9908ea78cac4"></a><code>ArchTag::kMinComputeCapability &gt;= 75</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-406cb15625ae"></a><code>ArchTag::kMinComputeCapability &gt;= 80</code> | <code>flash::FlashAttnBwdSm80</code> <br> <code>flash::FlashAttnFwdSm80</code> |
| <a id="decision-cc33731a6bbe"></a><code>ArchTag::kMinComputeCapability &gt;= 90</code> | <code>cutlass::gemm::kernel::GemmGather</code> <br> <code>cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, cute::enable_if_t&lt; cute::is_same_v&lt;ty</code> <br> <code>flash::FlashAttnBwdSm90</code> <br> <code>flash::FlashAttnFwdSm90</code> |
| <a id="decision-45ad178a7816"></a><code>BARRIER_WARP13_SYNC_ID == BARRIER_WARP02_SYNC_ID+1</code> | <code>sm100::retrieve_mask_and_reduce_p</code> |
| <a id="decision-a3a0bb028d3c"></a><code>CUTE_STATIC_V(rank&lt;0&gt;(shape)) == 3</code> | <code>cutlass::epilogue::fusion::Sm90GatedActivation::to_output_shape</code> |
| <a id="decision-29500f44b76e"></a><code>CollectiveMainloop::LargeHeadDimV == CollectiveEpilogue::LargeHeadDimV</code> | <code>flash::FlashAttnFwdSm90</code> |
| <a id="decision-5bd4dbdf5312"></a><code>CollectiveMainloop::Varlen == CollectiveEpilogue::Varlen</code> | <code>flash::FlashAttnFwdSm80</code> <br> <code>flash::FlashAttnFwdSm90</code> |
| <a id="decision-5bed5e80e34c"></a><code>CollectiveMainloop_::Varlen == CollectiveEpilogue_::Varlen</code> | <code>flash::FlashAttnBwdSm80</code> <br> <code>flash::FlashAttnBwdSm90</code> |
| <a id="decision-4a7bf4bdd9bb"></a><code>D_NOPE + D_ROPE == D_Q</code> | <code>sm100::decode::head64::KernelTemplate</code> |
| <a id="decision-5804ec0b7289"></a><code>D_NOPE%8 == 0</code> | <code>sm100::decode::head64::KernelTemplate&lt;MODEL_TYPE&gt;::run</code> |
| <a id="decision-3c3e7db5cfd3"></a><code>D_Q == 512</code> | <code>sm100::fwd_for_small_topk::head128::KernelTemplate&lt;FWD_MODE,D_QK&gt;::run</code> |
| <a id="decision-2792d7ec9fca"></a><code>D_QK == 512</code> | <code>sm100::fwd_for_small_topk::head128::KernelTemplate</code> |
| <a id="decision-9839057daccf"></a><code>D_QK == 576 &#124;&#124; D_QK == 512</code> | <code>sm100::fwd::head128::run_fwd_phase1_kernel</code> <br> <code>sm100::fwd::head64::run_fwd_phase1_kernel</code> <br> <code>sm100::fwd_for_small_topk::head128::KernelTemplate&lt;FWD_MODE,D_QK&gt;::run</code> |
| <a id="decision-37918854451d"></a><code>D_Q_SW128 + D_Q_SW64 == D_Q</code> | <code>sm100::decode::head64::KernelTemplate</code> |
| <a id="decision-b6ca4fd2334a"></a><code>D_V == 512</code> | <code>sm100::decode::head64::KernelTemplate</code> |
| <a id="decision-75a3d1389b0c"></a><code>D_sQ%64 == 0 &amp;&amp; D_tQ%64 == 0 &amp;&amp; D_sQ + D_tQ == D_Q</code> | <code>sm100::fwd::head128::KernelTemplate</code> |
| <a id="decision-c05efc5c2574"></a><code>DispatchPolicy::Stages &gt;= 2</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-df40fb5b4a1c"></a><code>FragmentSize % 4 == 0</code> | <code>cutlass::epilogue::fusion::Sm90GatedActivation::ConsumerStoreCallbacks::visit</code> |
| <a id="decision-aff8c4a7f032"></a><code>HEAD_DIM == 64 &#124;&#124; HEAD_DIM == 128 &#124;&#124; HEAD_DIM == 256</code> | <code>flashinfer::BatchFP8PrefillWithPagedKVCacheDispatched</code> <br> <code>flashinfer::BatchFP8PrefillWithRaggedKVCacheDispatched</code> <br> <code>flashinfer::SingleFP8PrefillWithKVCacheDispatched</code> |
| <a id="decision-9121ebd81bd6"></a><code>HEAD_DIM_VO == 64 &#124;&#124; HEAD_DIM_VO == 128 &#124;&#124; HEAD_DIM_VO == 256</code> | <code>flashinfer::BatchPrefillWithPagedKVCacheDispatched</code> <br> <code>flashinfer::BatchPrefillWithRaggedKVCacheDispatched</code> <br> <code>flashinfer::SinglePrefillWithKVCacheDispatched</code> |
| <a id="decision-4c5cf4e1a556"></a><code>Int&lt;DispatchPolicy::Stages&gt;{} == size&lt;2&gt;(sA)</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-a00f12762ba3"></a><code>Int&lt;DispatchPolicy::Stages&gt;{} == size&lt;2&gt;(sB)</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-5bdc5db1aa9a"></a><code>Is1SmMma ^ Is2SmMma</code> | <code>sm100_builder.inl</code> |
| <a id="decision-17ff872ebcb3"></a><code>NUM_ELEMS_PER_THREAD == 32</code> | <code>sm100::retrieve_mask_and_reduce_p</code> |
| <a id="decision-c185da2016fb"></a><code>NUM_HEADS == 64 &#124;&#124; NUM_HEADS == 128</code> | <code>sm90::decode::sparse_fp8::KernelTemplate</code> |
| <a id="decision-ffcba3671d08"></a><code>NumMmaWarpGroups == 1 &#124;&#124; NumMmaWarpGroups == 2 &#124;&#124; NumMmaWarpGroups == 3</code> | <code>flash::FlashAttnFwdSm90</code> |
| <a id="decision-3f37976d6995"></a><code>NumMmaWarpGroups == 2 &#124;&#124; NumMmaWarpGroups == 3</code> | <code>flash::FlashAttnBwdSm90</code> |
| <a id="decision-356dac6a8e44"></a><code>NumWarpsCorrection == 1</code> | <code>cutlass::fmha::kernel::〈x〉::operator 当 (role == WarpRole::Softmax0 &#124;&#124; role == WarpRole::Softmax1) / (role == WarpRole::Correction) / (NumWarpsEpilogue == 0)；x 取 Sm100FmhaFwdKernelTmaWarpspecialized、Sm100FmhaGenKernelWarpspecialized</code> |
| <a id="decision-d36e3f1b0574"></a><code>NumWarpsEpilogue &lt;= 1</code> | <code>cutlass::fmha::kernel::〈x〉::operator 当 (role == WarpRole::Softmax0 &#124;&#124; role == WarpRole::Softmax1) / (role == WarpRole::Correction) / (role == WarpRole::MMA) / (role == WarpRole::Load) / (role == WarpRole::Epilogue)；x 取 Sm100FmhaFwdKernelTmaWarpspecialized、Sm100FmhaGenKernelWarpspecialized</code> |
| <a id="decision-4653ab674a84"></a><code>NumWarpsEpilogue == CollectiveEpilogue::NumWarpsEpilogue</code> | <code>cutlass::fmha::kernel::Sm100FmhaFwdKernelTmaWarpspecialized</code> |
| <a id="decision-e2bc0f4f107d"></a><code>NumWarpsLoad == CollectiveEpilogue::NumWarpsLoad</code> | <code>cutlass::fmha::kernel::Sm100FmhaFwdKernelTmaWarpspecialized</code> |
| <a id="decision-5086f35871c1"></a><code>SharedStorageSize &lt;= cutlass::arch::sm100_smem_capacity_bytes</code> | <code>cutlass::fmha::kernel::Sm100FmhaBwdKernelTmaWarpSpecialized</code> <br> <code>cutlass::fmha::kernel::Sm100FmhaBwdMlaKernelTmaWarpSpecialized</code> <br> <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized</code> |
| <a id="decision-fb831dc2fb6a"></a><code>StageCountK == 1 &amp;&amp; StageCountV == 1</code> | <code>cutlass::fmha::collective::Sm100MlaFwdMainloopTmaWarpspecialized</code> |
| <a id="decision-0d3fd920a854"></a><code>Stages &gt;= 2</code> | <code>fused_moe::Fused_Moe_Kernel_traits_sm80</code> |
| <a id="decision-581067d51c07"></a><code>StagesQK == StagesPV</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized</code> |
| <a id="decision-bbb0ef497820"></a><code>TileK_ % 32 == 0</code> | <code>fused_moe::Fused_Moe_Kernel_traits_sm80</code> |
| <a id="decision-56b7da5763a8"></a><code>TileM_ % 16 == 0</code> | <code>fused_moe::Fused_Moe_Kernel_traits_sm80</code> |
| <a id="decision-b9981ac4657c"></a><code>TileN_ % 32 == 0</code> | <code>fused_moe::Fused_Moe_Kernel_traits_sm80</code> |
| <a id="decision-a39b96a11614"></a><code>TileShapeH{} == 128</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized</code> |
| <a id="decision-a2fa8369ec4e"></a><code>TileShapeL{} % TileShapeR{} == 0</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized</code> |
| <a id="decision-2e8af39bb84d"></a><code>TileShapeQ{} % NumThreadsPerWarp == 0</code> | <code>cutlass::fmha::kernel::Sm100FmhaBwdMlaKernelTmaWarpSpecialized</code> |
| <a id="decision-a1f73bc6cd2a"></a><code>TransactionBytesLoadK == TransactionBytesLoadV</code> | <code>cutlass::fmha::collective::Sm100FmhaFwdMainloopTmaWarpspecialized</code> |
| <a id="decision-9c502f39d5da"></a><code>V_HAVE_ROPE ? (D_NOPE + D_ROPE == D_V) : (D_NOPE == D_V)</code> | <code>sm100::decode::head64::KernelTemplate</code> |
| <a id="decision-85b009c36c70"></a><code>WarpSpecialized &#124;&#124; NumProducerThreads == NumMmaThreads</code> | <code>flash::DynamicPersistentTileScheduler</code> <br> <code>flash::VarlenDynamicPersistentTileScheduler</code> |
| <a id="decision-f6c2ea4a4e5c"></a><code>cosize_v&lt;SmemLayoutQTiles&lt;D_Q/64&gt;&gt; &lt;= cosize_v&lt;SmemLayoutQTiles&lt;NUM_sQ_TILES&gt;&gt; + cosize_v&lt;SmemLayoutV&gt;</code> | <code>sm100::fwd::head128::KernelTemplate::SharedMemoryPlan</code> |
| <a id="decision-16c1d64453a0"></a><code>cute::is_base_of&lt;cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA&gt;::value &amp;&amp; cute::is_base_of&lt;cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeB&gt;::value</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-6c6ae402f821"></a><code>cute::is_same_v&lt;ElementAcc, float&gt;</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized::softmax</code> |
| <a id="decision-b2c723e83353"></a><code>cute::is_same_v&lt;ElementAccumulator, ElementBlockScale&gt;</code> | <code>if defined(CUTLASS_ARCH_MMA_SM90_SUPPORTED)</code> <br> <code>if defined(CUTLASS_ARCH_MMA_SM90_SUPPORTED) &amp;&amp; defined(CUTLASS_ARCH_MMA_MODIFIABLE_TMA_SM90_SUPPORTED)</code> |
| <a id="decision-a21b4ca4a5e8"></a><code>cute::is_same_v&lt;ElementSF, cutlass::float_ue8m0_t&gt; &amp;&amp; (cute::is_same_v&lt;ElementA, cutlass::float_e2m1_t&gt; &amp;&amp; cute::is_same_v&lt;ElementB, cutlass::float_e2m1_t&gt; &#124;&#124; cute::is_same_v&lt;ElementA, cutlass::type_erased_dynamic_float4_t&gt; &amp;&amp; cute::is_same_v&lt;ElementB, cutlass::type_erased_dynamic_float4_t&gt;)</code> | <code>sm1xx_common.inl，(cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm120, BuilderScheduleTag&gt;) / (cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm120, BuilderScheduleTag&gt;) / ((sizeof_bits_v&lt;ElementA&gt; &gt;= 6 &amp;&amp; sizeof_bits_v&lt;ElementA&gt; &lt;= 8) &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; &gt;= 6 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; &lt;= 8)) / (( sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 8)) &#124;&#124; ((sizeof_bits_v&lt;ElementA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 8) &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4)) / (sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4) / (UmmaMajorA == UMMA::Major::K &amp;&amp; UmmaMajorB == UMMA::Major::K)</code> |
| <a id="decision-64ae78783597"></a><code>cute::is_same_v&lt;ElementSFA, cutlass::float_ue8m0_t&gt;</code> | <code>sm1xx_common.inl，(((sizeof_bits_v&lt;ElementA&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 8) &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 8) ) &amp;&amp; (!(sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4) ) ) / ((sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4)) / (cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm120, BuilderScheduleTag&gt;)</code> |
| <a id="decision-2eaf939c58a0"></a><code>cute::is_same_v&lt;GmemTiledCopyA, SM90_TMA_LOAD&gt; &#124;&#124; cute::is_same_v&lt;GmemTiledCopyA, SM90_TMA_LOAD_MULTICAST&gt;</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-5dfb5e6767b7"></a><code>cute::is_same_v&lt;GmemTiledCopyB, SM90_TMA_LOAD&gt; &#124;&#124; cute::is_same_v&lt;GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST&gt;</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-ed734354ab20"></a><code>cute::is_same_v&lt;typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFA, LayoutSFA&gt;</code> | <code>if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)</code> <br> <code>if defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) &#124;&#124; defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)</code> |
| <a id="decision-0b4fdd4ff67b"></a><code>cute::is_same_v&lt;typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFB, LayoutSFB&gt;</code> | <code>if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)</code> <br> <code>if defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) &#124;&#124; defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)</code> |
| <a id="decision-5e58866e3f4c"></a><code>cute::is_static_v&lt;TileShape&gt;</code> | <code>PersistentTileSchedulerSm90GroupTileShapeDependent</code> |
| <a id="decision-613fdbba4415"></a><code>cute::is_void_v&lt;SmemCopyAtomA&gt;</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-2c8057d28c2d"></a><code>cute::is_void_v&lt;SmemCopyAtomB&gt;</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-f8c75583af2c"></a><code>cute::is_void_v&lt;TileScheduler_&gt; or cute::is_same_v&lt;TileScheduler_, PersistentScheduler&gt;</code> | <code>cutlass::gemm::kernel::GemmGather</code> <br> <code>cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, cute::enable_if_t&lt; cute::is_same_v&lt;ty</code> |
| <a id="decision-4017ba3f34f9"></a><code>cute::rank(ProblemShape{}) == 3 or cute::rank(ProblemShape{}) == 4</code> | <code>cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, cute::enable_if_t&lt; cute::is_same_v&lt;ty</code> |
| <a id="decision-59f12f4ae87d"></a><code>cute::rank(SmemLayoutAtomA{}) == 2</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> <br> <code>fused_moe::Fused_Moe_Kernel_traits_sm80</code> |
| <a id="decision-a7a8bae678f3"></a><code>cute::rank(SmemLayoutAtomB{}) == 2</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> <br> <code>fused_moe::Fused_Moe_Kernel_traits_sm80</code> |
| <a id="decision-b8ae5c170db7"></a><code>cute::rank(SmemLayoutA{}) == 3</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-69a18bc5b6a8"></a><code>cute::rank(SmemLayoutB{}) == 3</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-4c20a276cf40"></a><code>cute::rank(StrideA{}) == 3</code> | <code>cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, cute::enable_if_t&lt; cute::is_same_v&lt;ty::operator</code> |
| <a id="decision-62907b8d00cb"></a><code>cute::rank(StrideB{}) == 3</code> | <code>cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, cute::enable_if_t&lt; cute::is_same_v&lt;ty::operator</code> |
| <a id="decision-8524f6fabd67"></a><code>cute::rank(StrideC{}) == 3</code> | <code>cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, cute::enable_if_t&lt; cute::is_same_v&lt;ty::operator</code> |
| <a id="decision-f1f71ff8b116"></a><code>cute::rank(StrideD{}) == 3</code> | <code>cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, cute::enable_if_t&lt; cute::is_same_v&lt;ty::operator</code> |
| <a id="decision-5a6094bf94de"></a><code>cute::size(gmem_tiled_copy_A) == cute::size(tiled_mma)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-73c1a82199c3"></a><code>cute::size(gmem_tiled_copy_B) == cute::size(tiled_mma)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-f3653ba6fbd6"></a><code>cute::size&lt;0&gt;(TileShape{}) % cute::size&lt;0&gt;(SmemLayoutAtomA{}) == 0</code> | <code>fused_moe::Fused_Moe_Kernel_traits_sm80</code> |
| <a id="decision-2df55b537257"></a><code>cute::size&lt;1&gt;(TileShape{}) % cute::size&lt;0&gt;(SmemLayoutAtomB{}) == 0</code> | <code>fused_moe::Fused_Moe_Kernel_traits_sm80</code> |
| <a id="decision-ec99be4b1668"></a><code>cute::size&lt;1&gt;(tOrInput) == cute::size&lt;1&gt;(accum)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-7427400484c4"></a><code>cute::size&lt;1&gt;(tOrInput) == cute::size&lt;1&gt;(accum_gate)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-d6480819eb71"></a><code>cute::size&lt;1&gt;(tOrfc1) == cute::size&lt;2&gt;(accum)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-7b4ab82a2000"></a><code>cute::size&lt;1&gt;(tOrfc1) == cute::size&lt;2&gt;(accum_gate)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-ab89b10207bb"></a><code>cute::size&lt;1&gt;(tOrfc1g) == cute::size&lt;2&gt;(accum)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-fa7a608283a0"></a><code>cute::size&lt;1&gt;(tOrfc1g) == cute::size&lt;2&gt;(accum_gate)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-2d42771b135f"></a><code>cute::size&lt;1&gt;(tOsInput) == cute::size&lt;1&gt;(tOrInput_copy_view)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-f36908538523"></a><code>cute::size&lt;1&gt;(tOsfc1) == cute::size&lt;1&gt;(tOrfc1_copy_view)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-2ea9b1002c18"></a><code>cute::size&lt;1&gt;(tOsfc1g) == cute::size&lt;1&gt;(tOrfc1g_copy_view)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-567e3bb28d14"></a><code>cute::size&lt;2&gt;(CtaShape_MNK{}) == 16</code> | <code>sm100_simt_builder.inl</code> |
| <a id="decision-7e1142198e38"></a><code>cute::size&lt;2&gt;(TileShape{}) % cute::size&lt;1&gt;(SmemLayoutAtomA{}) == 0</code> | <code>fused_moe::Fused_Moe_Kernel_traits_sm80</code> |
| <a id="decision-ebf1fda08861"></a><code>cute::size&lt;2&gt;(TileShape{}) % cute::size&lt;1&gt;(SmemLayoutAtomB{}) == 0</code> | <code>fused_moe::Fused_Moe_Kernel_traits_sm80</code> |
| <a id="decision-805121e13009"></a><code>cute::size&lt;2&gt;(tOrInput) == cute::size&lt;2&gt;(tOrfc1)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-e7c0210053fd"></a><code>cute::size&lt;2&gt;(tOrInput) == cute::size&lt;2&gt;(tOrfc1g)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-d8eae20cc281"></a><code>cute::size&lt;2&gt;(tOsInput) == cute::size&lt;2&gt;(tOrInput_copy_view)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-87735701c5bd"></a><code>cute::size&lt;2&gt;(tOsfc1) == cute::size&lt;2&gt;(tOrfc1_copy_view)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-aecd09387199"></a><code>cute::size&lt;2&gt;(tOsfc1g) == cute::size&lt;2&gt;(tOrfc1g_copy_view)</code> | <code>fused_moe::Fused_Moe_Kernel_routine_sm80&lt;ElementInput_, ElementWeight_, ElementOutput_, TileM_, TileN_, TileK_, Stages_, activation_type::run_routine</code> |
| <a id="decision-852b2af807e4"></a><code>cute::tuple_size_v&lt;decltype(load_inputs)&gt; &gt;= 2</code> | <code>cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape_, CollectiveMainloop_, CollectiveEpilogue_, TileScheduler_, cute::enable_if_t&lt; cute::is_same_v&lt;ty::operator</code> |
| <a id="decision-0904373e3a48"></a><code>cutlass::bits_to_bytes(cosize(take&lt;0,3&gt;(SmemLayoutK{})) * cute::sizeof_bits_v&lt;Element&gt;) == cutlass::bits_to_bytes(cosize(take&lt;0,3&gt;(SmemLayoutV{})) * cute::sizeof_bits_v&lt;Element&gt;)</code> | <code>cutlass::fmha::collective::Sm100FmhaFwdMainloopTmaWarpspecialized</code> <br> <code>cutlass::fmha::collective::Sm100FmhaGenMainloopWarpspecialized</code> |
| <a id="decision-ffe448c90b67"></a><code>cutlass::detail::dependent_false&lt;ArchTag&gt;</code> | <code>tile_scheduler.hpp</code> |
| <a id="decision-ed0ced5ab313"></a><code>cutlass::detail::dependent_false&lt;DispatchPolicy, Operation&gt;</code> | <code>callbacks.hpp</code> |
| <a id="decision-506ed1a951fc"></a><code>cutlass::detail::dependent_false&lt;ElementA&gt;</code> | <code>cutlass::gemm::collective::CollectiveBuilder&lt; arch::Sm90, arch::OpClassTensorOp, ElementA, GmemLayoutATag, AlignmentA, ElementB, GmemLayoutBTag, Alignme</code> |
| <a id="decision-ca67c2b75b0a"></a><code>cutlass::detail::dependent_false&lt;ElementType&gt;</code> | <code>sm120_common.inl，(MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW32_Atom&lt;ElementType&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-c658c6a9e341"></a><code>cutlass::detail::dependent_false&lt;ElementType&gt;</code> | <code>sm120_common.inl，(MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (MajorSize{} % size&lt;1&gt;(UMMA::Layout_K_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> |
| <a id="decision-f0429083a140"></a><code>cutlass::detail::dependent_false&lt;ElementType&gt;</code> | <code>sm90_common.inl，(major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (sizeof(ElementType) == 1 &#124;&#124; sizeof(ElementType) == 2)</code> <br> <code>sm90_common.inl，(major == GMMA::Major::MN) / (sizeof(ElementType) == 4) / (sizeof(ElementType) == 1 &#124;&#124; sizeof(ElementType) == 2)</code> |
| <a id="decision-ceacf5dcb340"></a><code>cutlass::detail::dependent_false&lt;EpilogueTileType&gt;</code> | <code>sm90_builder.inl，(cute::is_same_v&lt;EpilogueTileType, EpilogueTileAuto&gt;) / (cute::is_tuple&lt;EpilogueTileType&gt;::value)</code> |
| <a id="decision-49b552b1afcc"></a><code>cutlass::detail::dependent_false&lt;GmemLayoutTagA&gt;</code> | <code>sm90_common.inl，(cute::is_same_v&lt;GmemLayoutTagA, cutlass::layout::TensorNWC&gt;) / (cute::is_same_v&lt;GmemLayoutTagA, cutlass::layout::TensorNHWC&gt;) / (cute::is_same_v&lt;GmemLayoutTagA, cutlass::layout::TensorNDHWC&gt;)</code> |
| <a id="decision-0f138b1d3b91"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>mixed_input_utils.hpp，(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> <br> <code>mixed_input_utils.hpp，(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (ModeHasScales)</code> |
| <a id="decision-f6c017a3ba78"></a><code>cutlass::detail::dependent_false&lt;KernelSchedule&gt;</code> | <code>mixed_input_utils.hpp，(KernelConversionMode == ConversionMode::DirectConvert) / (UseScaleLookupTable) / (ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> <br> <code>mixed_input_utils.hpp，(ModeHasScales) / (KernelConversionMode == ConversionMode::ConvertAndScale) / (KernelConversionMode == ConversionMode::ConvertAndScaleWithZero)</code> |
| <a id="decision-b7e8754a8f0d"></a><code>cutlass::detail::dependent_false&lt;ThisTemplateParameterExistsOnlyForDependentFalse&gt;</code> | <code>sm90_pipeline.hpp</code> |
| <a id="decision-ff5a406df9f4"></a><code>cutlass::gemm::collective::detail::is_aligned&lt;ElementA, AlignmentA, ElementB, AlignmentB, cutlass::gemm::collective::detail::tma_alignment_bytes&gt;()</code> | <code>sm90_common.inl</code> |
| <a id="decision-78cf6425cd27"></a><code>cutlass::sizeof_bits_v&lt;typename Params::DTypeKV&gt; == 8</code> | <code>flashinfer::SingleFP8PrefillWithKVCacheDispatched</code> |
| <a id="decision-08750d792e02"></a><code>cutlass::sizeof_bits_v&lt;typename Params::DTypeQ&gt; == 8</code> | <code>flashinfer::SingleFP8PrefillWithKVCacheDispatched</code> |
| <a id="decision-c190dbeffcde"></a><code>decltype(stage == _1{})::value</code> | <code>cutlass::fmha::collective::〈x〉::correction_epilogue 当 (decltype(stage == _0{})::value)；x 取 Sm100FmhaFwdMainloopTmaWarpspecialized、Sm100MlaFwdMainloopTmaWarpspecialized</code> |
| <a id="decision-cce48253762e"></a><code>detail::find_vector_size&lt;BuilderScheduleTag&gt;() == SfVectorSizeA</code> | <code>sm1xx_common.inl，(((sizeof_bits_v&lt;ElementA&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 8) &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 8) ) &amp;&amp; (!(sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4) ) ) / ((sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4)) / (cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm120, BuilderScheduleTag&gt;)</code> |
| <a id="decision-62811fbaabdb"></a><code>detail::find_vector_size&lt;BuilderScheduleTag&gt;() == SfVectorSizeA</code> | <code>sm1xx_common.inl，(((sizeof_bits_v&lt;ElementA&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementA&gt; == 8) &amp;&amp; (sizeof_bits_v&lt;ElementB&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ElementB&gt; == 8) ) &amp;&amp; (!(sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4) ) ) / ((sizeof_bits_v&lt;ElementA&gt; == 4 &amp;&amp; sizeof_bits_v&lt;ElementB&gt; == 4)) / (cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxf8f6f4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxf8f6f4Sm120, BuilderScheduleTag&gt;) / (cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelSchedulePtrArrayMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm100, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleMxNvf4Sm120, BuilderScheduleTag&gt; &#124;&#124; cute::is_base_of_v&lt;KernelScheduleSparseMxNvf4Sm120, BuilderScheduleTag&gt;)</code> |
| <a id="decision-2ad23d6bee59"></a><code>detail::is_aligned&lt;ElementA, AlignmentA, ElementB, AlignmentB, detail::cp_async_min_alignment_bytes&gt;()</code> | <code>sm90_common.inl</code> |
| <a id="decision-111c6d9152c4"></a><code>detail::is_aligned&lt;ElementA, AlignmentA, ElementB, AlignmentB, detail::tma_alignment_bytes&gt;()</code> | <code>cutlass::gemm::collective::CollectiveBuilder&lt; arch::Sm90, arch::OpClassTensorOp, ElementA, GmemLayoutATag, AlignmentA, ElementB, GmemLayoutBTag, Alignme</code> <br> <code>sm90_common.inl</code> |
| <a id="decision-31f442e6c554"></a><code>detail::is_input_fp8&lt;ElementA, ElementB&gt;()</code> | <code>cutlass::gemm::collective::CollectiveBuilder&lt; arch::Sm90, arch::OpClassTensorOp, ElementA, GmemLayoutATag, AlignmentA, ElementB, GmemLayoutBTag, Alignme</code> <br> <code>sm90_common.inl</code> |
| <a id="decision-f982245ee560"></a><code>get&lt;0&gt;(args.problem_shape) == _1{}</code> | <code>cutlass::fmha::kernel::Sm100FmhaGenKernelWarpspecialized::to_underlying_arguments</code> |
| <a id="decision-92ebf055a8da"></a><code>is_2sm_mma</code> | <code>sm100_pipeline.hpp</code> |
| <a id="decision-5df8f29776c7"></a><code>is_rmem&lt;FrgTensorC&gt;::value</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-dbe7ae1e320e"></a><code>is_same_v&lt;PipelineParamsK, PipelineParamsV&gt;</code> | <code>flash::FlashAttnFwdSm90::operator 当 (!Transpose_V)</code> |
| <a id="decision-b0561e71c1ac"></a><code>is_same_v&lt;PipelineParamsK, PipelineParamsVt&gt;</code> | <code>flash::FlashAttnFwdSm90::operator</code> |
| <a id="decision-29b8214bf605"></a><code>is_static&lt;ClusterShape&gt;::value</code> | <code>sm100_static_tile_scheduler.hpp</code> |
| <a id="decision-6e2cdaf5d093"></a><code>is_static&lt;ClusterShape_MNK&gt;::value</code> | <code>cutlass::gemm::collective::CollectiveBuilder&lt; arch::Sm90, arch::OpClassTensorOp, ElementA, GmemLayoutATag, AlignmentA, ElementB, GmemLayoutBTag, Alignme</code> |
| <a id="decision-143b0558e3df"></a><code>is_static&lt;TileShape&gt;::value</code> | <code>sm100_static_tile_scheduler.hpp</code> |
| <a id="decision-540e553e4f47"></a><code>is_static&lt;TileShape_MNK&gt;::value</code> | <code>cutlass::gemm::collective::CollectiveBuilder&lt; arch::Sm90, arch::OpClassTensorOp, ElementA, GmemLayoutATag, AlignmentA, ElementB, GmemLayoutBTag, Alignme</code> |
| <a id="decision-ea9d7c925fa5"></a><code>kBytesLoadKC == kBytesLoadVC</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized</code> |
| <a id="decision-2d5a7b4e7caf"></a><code>kHeadDimLatent % MaxThreadsPerBlock == 0</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaReductionKernel</code> |
| <a id="decision-3b4d9d79785d"></a><code>kWarpgroup0 + 2 * kWarpgroup1 + kWarpgroup2 &lt;= 512</code> | <code>cutlass::fmha::kernel::Sm100FmhaBwdKernelTmaWarpSpecialized::RegisterAllocation</code> <br> <code>cutlass::fmha::kernel::Sm100FmhaBwdMlaKernelTmaWarpSpecialized::RegisterAllocation</code> |
| <a id="decision-e030a6ccadf3"></a><code>not (cute::is_same_v&lt;EpilogueScheduleType, EpiloguePtrArraySimtVectorized&gt; &amp;&amp; not IsDefaultFusionOp&lt;FusionOp&gt;::value)</code> | <code>sm100_builder.inl</code> |
| <a id="decision-3e753f603b68"></a><code>not UseCustomEVT &#124;&#124; (cute::is_same_v&lt;EpilogueScheduleType, cutlass::epilogue::TmaWarpSpecialized&gt; &#124;&#124; cute::is_same_v&lt;EpilogueScheduleType, cutlass::epilogue::TmaWarpSpecializedCooperative&gt;)</code> | <code>ExampleRunner</code> |
| <a id="decision-1beaadfe3e5b"></a><code>rank(SmemLayoutA{}) == 3 &amp;&amp; size&lt;2&gt;(SmemLayoutA{}) == DispatchPolicy::Stages</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-4c77945b349d"></a><code>rank(SmemLayoutB{}) == 3 &amp;&amp; size&lt;2&gt;(SmemLayoutB{}) == DispatchPolicy::Stages</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-41a804a129ea"></a><code>rank(UnimodalClusterShape{}) == 1</code> | <code>sm90_common.inl</code> |
| <a id="decision-9a3bded928e6"></a><code>rank(cluster_shape_mnk) == 3</code> | <code>sm100_common.inl</code> |
| <a id="decision-6c179427e422"></a><code>rank(t) == _2{}</code> | <code>cutlass::fmha::collective::Sm100FmhaLoadCpAsyncWarpspecialized::transpose</code> |
| <a id="decision-b2c4e543b8f4"></a><code>rank(unimodal_cluster_shape) == 1</code> | <code>sm90_common.inl</code> |
| <a id="decision-85a7d3d9899a"></a><code>shape(tTMEM_STOREcO) == shape(tTMEM_LOADcO)</code> | <code>cutlass::fmha::collective::〈x〉::correction_rescale；x 取 Sm100FmhaFwdMainloopTmaWarpspecialized、Sm100FmhaGenMainloopWarpspecialized、Sm100MlaFwdMainloopTmaWarpspecialized</code> |
| <a id="decision-a1714947fab4"></a><code>shape&lt;1&gt;(tOtO) == _1{}</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized::〈x〉；x 取 epilogue、epilogue_reduction、rescale</code> |
| <a id="decision-6adca4ae3471"></a><code>shape&lt;1&gt;(tStS) == _1{}</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized::softmax</code> |
| <a id="decision-15f2fde92700"></a><code>shape&lt;2&gt;(tOtO) == _1{}</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized::〈x〉；x 取 epilogue、epilogue_reduction、rescale</code> |
| <a id="decision-7670cfde3bb7"></a><code>shape&lt;2&gt;(tStS) == _1{}</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized::softmax</code> |
| <a id="decision-e944dd00fafc"></a><code>size(tTR_rAcc_float2) % size(sums) == 0</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized::softmax</code> |
| <a id="decision-8417c48bd126"></a><code>size&lt;1&gt;(ClusterShape{}) == 1</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S</code> |
| <a id="decision-46bdddcdcb92"></a><code>size&lt;1&gt;(tCsA) == size&lt;1&gt;(accum)</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-c38286c17732"></a><code>size&lt;1&gt;(tCsB) == size&lt;2&gt;(accum)</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-18793266fe41"></a><code>size&lt;1&gt;(tTMEM_STORErS_x4) == _1{}</code> | <code>cutlass::fmha::collective::〈x〉::softmax_step；x 取 Sm100FmhaFwdMainloopTmaWarpspecialized、Sm100FmhaGenMainloopWarpspecialized、Sm100MlaFwdMainloopTmaWarpspecialized</code> |
| <a id="decision-bf69148c3503"></a><code>size&lt;2&gt;(tCsA) == size&lt;2&gt;(tCsB)</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-315d08db5f86"></a><code>size&lt;2&gt;(tTMEM_STORErS_x4) &lt;= _2{}</code> | <code>cutlass::fmha::collective::〈x〉::softmax_step；x 取 Sm100FmhaFwdMainloopTmaWarpspecialized、Sm100FmhaGenMainloopWarpspecialized、Sm100MlaFwdMainloopTmaWarpspecialized</code> |
| <a id="decision-064866e0f9a1"></a><code>size&lt;3&gt;(tCsA) == size&lt;3&gt;(tCsB)</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmmaWarpSpecializedWithPrefetch, TileShape_, ElementA_, S::mma</code> |
| <a id="decision-ebbd0c232784"></a><code>sizeof(dequant) &gt;= sizeof(bf16) * (B_H*D_Q)</code> | <code>sm100::decode::head64::KernelTemplate::SharedMemoryPlan</code> |
| <a id="decision-c13d6f8fc3d8"></a><code>smem_size &lt; 227*1024</code> | <code>sm100::decode::head64::KernelTemplate&lt;MODEL_TYPE&gt;::run</code> |
| <a id="decision-3728deebb173"></a><code>static_cast&lt;int&gt;(TmemAllocation::kTotal) &lt;= TmemAllocator::Sm100TmemCapacityColumns</code> | <code>cutlass::fmha::kernel::Sm100FmhaBwdKernelTmaWarpSpecialized</code> <br> <code>cutlass::fmha::kernel::Sm100FmhaBwdMlaKernelTmaWarpSpecialized</code> <br> <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized</code> |
| <a id="decision-c375ebd334e8"></a><code>std::is_integral_v&lt;StrideIntT&gt;</code> | <code>cutlass::sm90_make_gated_packed_stride</code> |
| <a id="decision-ba05602b43cb"></a><code>std::is_same&lt;typename Params::DTypeKV, half&gt;::value</code> | <code>flashinfer::BatchDecodeWithPagedKVCacheKernelMlaCuteSM80</code> |
| <a id="decision-d5740f2dbc10"></a><code>std::is_same&lt;typename Params::DTypeO, half&gt;::value</code> | <code>flashinfer::BatchDecodeWithPagedKVCacheKernelMlaCuteSM80</code> |
| <a id="decision-d19ac1f75cb7"></a><code>std::is_same&lt;typename Params::DTypeQ, half&gt;::value</code> | <code>flashinfer::BatchDecodeWithPagedKVCacheKernelMlaCuteSM80</code> |
| <a id="decision-8522f2ae45f9"></a><code>std::is_same_v&lt;Element, cutlass::half_t&gt; &amp;&amp; ArchTag::kMinComputeCapability &gt;= 75 &#124;&#124; std::is_same_v&lt;Element, cutlass::bfloat16_t&gt; &amp;&amp; ArchTag::kMinComputeCapability &gt;= 80 &#124;&#124; std::is_same_v&lt;Element, cutlass::float_e4m3_t&gt; &amp;&amp; ArchTag::kMinComputeCapability &gt;= 89</code> | <code>flash::FlashAttnBwdPreprocess</code> |
| <a id="decision-d20ddfed2e2f"></a><code>std::is_same_v&lt;TQKV, TO&gt;</code> | <code>kda::sm90::launch_kda_fwd_prefill_kernel_gbai 当 (HopperSupported)</code> |
| <a id="decision-413c7cb9c928"></a><code>std::is_same_v&lt;ThreadShape, Shape&lt;_2, _1, _1&gt;&gt;</code> | <code>cutlass::fmha::collective::Sm100MlaFwdMainloopTmaWarpspecialized</code> |
| <a id="decision-793125942525"></a><code>std::is_same_v&lt;TileShapeK, _128&gt;</code> | <code>cutlass::fmha::kernel::Sm100FmhaBwdKernelTmaWarpSpecialized</code> |
| <a id="decision-2a76cfb4d312"></a><code>std::is_same_v&lt;TileShapeQ, _128&gt;</code> | <code>cutlass::fmha::kernel::Sm100FmhaBwdKernelTmaWarpSpecialized</code> |
| <a id="decision-715f570d0326"></a><code>std::is_same_v&lt;TransposeTensorStride, typename CollectiveMmaPV::StrideB&gt;</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized</code> |
| <a id="decision-6e094d3a9e85"></a><code>typename CollectiveMmaQK::AtomThrShapeMNK{} == typename CollectiveMmaPV::AtomThrShapeMNK{}</code> | <code>cutlass::fmha::kernel::Sm100FmhaMlaKernelTmaWarpspecialized</code> |
| <a id="decision-f5bbb2900974"></a><code>using bf16 = cute::bfloat16_t</code> | <code>kda_fwd_sm90.cu</code> |

固定源码示例。[sm90_common.inl L433-L437](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/gemm/collective/builders/sm90_common.inl#L433-L437) · [sm90_common.inl L345-L349](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cutlass/gemm/collective/builders/sm90_common.inl#L345-L349)

### 生产者、消费者与完成

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-ec4a8c89ca55"></a><code>(Base::kStages==2)</code> | <code>cutlass::conv::threadblock::B2bImplicitGemmPipelined</code> <br> <code>cutlass::gemm::threadblock::B2bMmaPipelined</code> |
| <a id="decision-880c237b84c3"></a><code>BMM1_DMA_Stage &gt;= BMM2_DMA_Stage</code> | <code>TGV::gqa::gqa_host</code> <br> <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-a0924783174f"></a><code>Base::kWarpGemmIterations0 &gt; 1</code> | <code>cutlass::conv::threadblock::B2bImplicitGemmMultistage::Detail</code> <br> <code>cutlass::gemm::threadblock::B2bMmaMultistage::Detail</code> |
| <a id="decision-f9b7c5725824"></a><code>Base::kWarpGemmIterations1 &gt; 1</code> | <code>cutlass::conv::threadblock::B2bImplicitGemmMultistage::Detail</code> <br> <code>cutlass::gemm::threadblock::B2bMmaMultistage::Detail</code> |
| <a id="decision-f993a5752435"></a><code>DSTATE % INPUT_PACK == 0</code> | <code>flashinfer::mamba::checkpointing::load_post_pdl_wait_data</code> <br> <code>flashinfer::mamba::checkpointing::load_pre_pdl_wait_data</code> |
| <a id="decision-a0f02ecf4dba"></a><code>D_PER_CTA % INPUT_PACK == 0</code> | <code>flashinfer::mamba::checkpointing::load_post_pdl_wait_data</code> <br> <code>flashinfer::mamba::checkpointing::load_pre_pdl_wait_data</code> |
| <a id="decision-18d0c8465481"></a><code>MAX_WINDOW &lt;= warpSize</code> | <code>flashinfer::mamba::checkpointing::load_pre_pdl_wait_data</code> |
| <a id="decision-6c34ed66afb8"></a><code>Num_Page_Idx_Per_Stage % NumPagePerCTATile == 0</code> | <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-cf19fe6fc447"></a><code>Page_Idx_Stage == 2</code> | <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-09b5420e2f38"></a><code>Stages::value &gt;= 2</code> | <code>cutlass::fmha::collective::FmhaMainloopTmaWarpSpecialized</code> |
| <a id="decision-79af2cc35da1"></a><code>Stages::value &gt;= 2 * NumMmaWarpGroups</code> | <code>cutlass::fmha::collective::FmhaBwdMainloopTmaWarpSpecialized</code> |
| <a id="decision-0916883f38da"></a><code>StagesQ::value &gt;= 2</code> | <code>cutlass::fmha::collective::FmhaBwdMainloopTmaWarpSpecialized</code> |
| <a id="decision-b66fe651a60e"></a><code>StagesQ::value &gt;= NumMmaWarpGroups</code> | <code>cutlass::fmha::collective::FmhaMainloopTmaWarpSpecialized</code> |
| <a id="decision-0356197030e1"></a><code>Stages_ &gt; 0</code> | <code>cutlass::PipelineTmaStore</code> |
| <a id="decision-f20b054128e7"></a><code>Tiles_Per_Pi_Stage_Host &gt;= 2</code> | <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-ae7640c80351"></a><code>UnacquiredStages_ &gt;= 0</code> | <code>cutlass::PipelineTmaStore</code> |
| <a id="decision-6661f65adec6"></a><code>cluster_size &lt;= MaxClusterSize</code> | <code>cutlass::PipelineTmaAsync::PipelineTmaAsync</code> |
| <a id="decision-042ea0d7f292"></a><code>cute::is_same_v&lt;InitBarriers, cute::true_type&gt; &#124;&#124; cute::is_same_v&lt;InitBarriers, cute::false_type&gt;</code> | <code>PipelineAsync::PipelineAsync</code> <br> <code>PipelineTransactionAsync::PipelineTransactionAsync</code> <br> <code>cutlass::PipelineTmaAsync::PipelineTmaAsync</code> <br> <code>cutlass::PipelineTmaAsyncMla::PipelineTmaAsyncMla</code> <br> <code>cutlass::PipelineTmaAsyncNoCluster::PipelineTmaAsyncNoCluster</code> <br> <code>cutlass::PipelineTmaMultiConsumersAsync::PipelineTmaMultiConsumersAsync</code> <br> <code>cutlass::PipelineTmaTransformAsync::PipelineTmaTransformAsync</code> |
| <a id="decision-a72c0ee52323"></a><code>cute::is_same_v&lt;InitMasks, cute::true_type&gt; &#124;&#124; cute::is_same_v&lt;InitMasks, cute::false_type&gt;</code> | <code>cutlass::PipelineTmaAsync::PipelineTmaAsync</code> <br> <code>cutlass::PipelineTmaAsyncMla::PipelineTmaAsyncMla</code> <br> <code>cutlass::PipelineTmaAsyncNoCluster::PipelineTmaAsyncNoCluster</code> <br> <code>cutlass::PipelineTmaMultiConsumersAsync::PipelineTmaMultiConsumersAsync</code> <br> <code>cutlass::PipelineTmaTransformAsync::PipelineTmaTransformAsync</code> |
| <a id="decision-216bd67d90f9"></a><code>size(cluster_shape) == 1</code> | <code>cutlass::PipelineTmaMultiConsumersAsync::PipelineTmaMultiConsumersAsync</code> |

固定源码示例。[sm90_pipeline_no_cluster.hpp L60](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/sm90_pipeline_no_cluster.hpp#L60) · [sm90_pipeline_no_cluster.hpp L61](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/sm90_pipeline_no_cluster.hpp#L61)

### 返回值、状态与作用域

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-567f8f2c54f7"></a><code>! is_lvalue_reference_v&lt;T&gt;</code> | <code>cute::&amp;&amp; forward</code> |
| <a id="decision-ba20b38f4aab"></a><code>!(*this &lt; rhs)</code> | <code>integer_subbyte.h</code> |
| <a id="decision-f7b38b17fded"></a><code>!(*this &lt;= rhs)</code> | <code>integer_subbyte.h</code> |
| <a id="decision-d8d50beb6bca"></a><code>!(AppendKV &amp;&amp; !Varlen)</code> | <code>run_flash_fwd</code> |
| <a id="decision-32cd98821ba5"></a><code>!(AppendKV &amp;&amp; V_colmajor)</code> | <code>run_flash_fwd</code> |
| <a id="decision-2317e7b80d33"></a><code>!(Causal_mask &amp;&amp; Is_local)</code> | <code>FLASH_NAMESPACE::Mask::apply_mask</code> |
| <a id="decision-2337603b69e1"></a><code>!(Causal_mask &amp;&amp; Local_mask)</code> | <code>flash::Mask::apply</code> |
| <a id="decision-534c2555722d"></a><code>!(Is_causal &amp;&amp; Is_local)</code> | <code>run_flash_bwd</code> <br> <code>run_flash_fwd</code> |
| <a id="decision-7b5a79d064a4"></a><code>!(PackGQA &amp;&amp; SwapAB)</code> | <code>flash::Mask</code> |
| <a id="decision-8fdf3b2fd185"></a><code>!(rhs.storage &lt; storage)</code> | <code>integer_subbyte.h，(kSigned) / (storage &amp; (1 &lt;&lt; (kBits - 1)))</code> |
| <a id="decision-621c413fdf74"></a><code>!(rhs.storage &lt;= storage)</code> | <code>integer_subbyte.h，(kSigned) / (storage &amp; (1 &lt;&lt; (kBits - 1)))</code> |
| <a id="decision-5c42d23e5b13"></a><code>"@CUTLASS_REVISION@"</code> | <code>version.h</code> |
| <a id="decision-889c6036e711"></a><code>(('0' &lt;= digits &amp;&amp; digits &lt;= '9') &amp;&amp; ...)</code> | <code>cute::operator""_c</code> |
| <a id="decision-3685b542ef9d"></a><code>((CTA_qHLocal * CTA_qL) % 8) == 0</code> | <code>TGV::gqa::gqa_host</code> <br> <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-063b461967e7"></a><code>((CTA_qHLocal * CTA_qL) % NumReductionCTA) == 0</code> | <code>TGV::gqa::gqa_host</code> <br> <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-b2bdf43c2aac"></a><code>(CTA_dH == 128) &#124;&#124; (CTA_dH == 64)</code> | <code>TGV::gqa::gqa_host</code> <br> <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-5cd02d3fd62a"></a><code>(MAX_WINDOW_PAD_MMA_K == 16 &amp;&amp; FRAG_A_SIZE == 8) &#124;&#124; (MAX_WINDOW_PAD_MMA_K == 8 &amp;&amp; FRAG_A_SIZE == 4)</code> | <code>flashinfer::mamba::checkpointing::apply_dA_coeff</code> |
| <a id="decision-3af5d05eaeea"></a><code>(SizeInBytes == 4 &#124;&#124; SizeInBytes == 8 &#124;&#124; SizeInBytes == 16)</code> | <code>cutlass::arch::〈x〉&lt;CacheOperation::Always&gt;::〈x〉 当 CUDA_CP_ASYNC_ACTIVATED；x 取 cp_async、cp_async_zfill</code> |
| <a id="decision-1b7927825e31"></a><code>(StaticInt &amp; StaticFlags) == 0</code> | <code>cute::MixedBits</code> |
| <a id="decision-608ea3b29d45"></a><code>(bits + 7) / 8</code> | <code>numeric_size.h</code> |
| <a id="decision-f0fbc3a4244c"></a><code>(x &lt; 10 ? 1 : (x &lt; 100 ? 2 : (x &lt; 1000 ? 3 : (x &lt; 10000 ? 4 : (x &lt; 100000 ? 5 : (x &lt; 1000000 ? 6 : (x &lt; 10000000 ? 7 : (x &lt; 100000000 ? 8 : (x &lt; 1000000000 ? 9 : 10)))))))))</code> | <code>print.hpp</code> |
| <a id="decision-e90d912176b9"></a><code>0 &lt; NumBits &amp;&amp; NumBits &lt;= 64</code> | <code>cute::bit_field</code> |
| <a id="decision-a5a11c70c9a0"></a><code>7</code> | <code>integer_subbyte.h</code> |
| <a id="decision-f57ab7a8f94a"></a><code>B &lt;= E</code> | <code>cute::group 当 (not is_tuple&lt;T&gt;::value) / (E == -1) / (B &lt;= E)</code> <br> <code>cute::take 当 (E == -1) / (B &lt;= E)</code> |
| <a id="decision-3da687506f38"></a><code>BM % 4 == 0</code> | <code>mat_transpose_cute_row_cvectorized</code> <br> <code>mat_transpose_cute_row_rvectorized</code> |
| <a id="decision-a8b7e5e8b6fa"></a><code>BN % 4 == 0</code> | <code>mat_transpose_cute_row_cvectorized</code> <br> <code>mat_transpose_cute_row_rvectorized</code> |
| <a id="decision-7553fb9c1b65"></a><code>CTA_Q % 64 == 0</code> | <code>flashinfer::AttentionKernelTraits</code> <br> <code>flashinfer::FP8AttentionKernelTraits</code> |
| <a id="decision-803557a3d4ce"></a><code>CTA_kvL % Page_Size == 0</code> | <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-8316d9804e98"></a><code>CTA_kvL == 128</code> | <code>TGV::gqa::gqa_host</code> <br> <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-bfe3d8f5f662"></a><code>CUTLASS_BUILD + 0</code> | <code>version.h</code> |
| <a id="decision-d9a8609a7cf2"></a><code>DB_COEFFS_PER_LANE == 2 &#124;&#124; DB_COEFFS_PER_LANE == 4</code> | <code>flashinfer::mamba::checkpointing::precompute_dB_coeff</code> |
| <a id="decision-cfeb6f1184f9"></a><code>DSTATE % INPUT_PACK == 0</code> | <code>flashinfer::mamba::checkpointing::load_data</code> |
| <a id="decision-54fd7beb0c5f"></a><code>D_PER_CTA % INPUT_PACK == 0</code> | <code>flashinfer::mamba::checkpointing::load_data</code> |
| <a id="decision-f24c57f7f3e4"></a><code>D_PER_CTA % THR_ROWS == 0</code> | <code>flashinfer::mamba::checkpointing::load_state_cta</code> |
| <a id="decision-0260df1092ca"></a><code>GatherModeM &amp;&amp; !GatherModeN &amp;&amp; !GatherModeK &#124;&#124; !GatherModeM &amp;&amp; GatherModeN &amp;&amp; !GatherModeK &#124;&#124; !GatherModeM &amp;&amp; !GatherModeN &amp;&amp; GatherModeK</code> | <code>example::ExampleRunner</code> |
| <a id="decision-b94db271b507"></a><code>I &lt; 3</code> | <code>cute::&amp; get</code> <br> <code>cute::&amp;&amp; get</code> |
| <a id="decision-83df6d309059"></a><code>I &lt; N</code> | <code>array.hpp</code> |
| <a id="decision-7e17466b4a88"></a><code>I == 0</code> | <code>cute::get</code> |
| <a id="decision-fdcb3702e43f"></a><code>I == 0 &#124;&#124; I == 1</code> | <code>flashinfer::mamba::checkpointing::Pair::operator&#91;&#93;</code> <br> <code>flashinfer::mamba::checkpointing::Pair&lt;__nv_fp8_e4m3&gt;::operator&#91;&#93;</code> |
| <a id="decision-546b5702ca41"></a><code>M &gt; N</code> | <code>arithmetic_tuple.hpp</code> |
| <a id="decision-d6b8afa207cd"></a><code>MMA_N_SdP % 2 == 0</code> | <code>FLASH_NAMESPACE::compute_dq_dk_dv_1colblock 当 m_block &gt;= m_block_min / (Is_dropout)</code> |
| <a id="decision-1073d91a1084"></a><code>MaxNumExperts &lt;= 1024</code> | <code>moe::dev::routing::routingIndicesCoopKernel 当 (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900))</code> |
| <a id="decision-8de7c158b64e"></a><code>N % First == 0</code> | <code>hpc::traits_vec_t&lt;Rest...&gt;</code> |
| <a id="decision-55e6fdc61902"></a><code>N == 0</code> | <code>cute::replace 当 (is_tuple&lt;T&gt;::value)</code> |
| <a id="decision-339dc86eba58"></a><code>N &gt; 1</code> | <code>cute::prepend 当 (is_tuple&lt;T&gt;::value) / (N == 1)</code> |
| <a id="decision-e9b29caffa6a"></a><code>R&lt;a,b&gt;::den &gt; 0</code> | <code>cute::log_2</code> |
| <a id="decision-66347b56c75f"></a><code>R&lt;a,b&gt;::num &gt; 0</code> | <code>cute::log_2</code> |
| <a id="decision-3db58967b6ac"></a><code>S0 == S1</code> | <code>cute::composition</code> |
| <a id="decision-013a2ce8216b"></a><code>SizeInBytes == 16</code> | <code>cutlass::arch::〈x〉&lt;CacheOperation::Global&gt;::〈x〉 当 CUDA_CP_ASYNC_ACTIVATED；x 取 cp_async、cp_async_zfill</code> |
| <a id="decision-0ff6544df2e2"></a><code>StaticFlags != 0</code> | <code>cute::MixedBits</code> |
| <a id="decision-6d578f00bb4e"></a><code>T(r)</code> | <code>real.h</code> |
| <a id="decision-a62b133aa618"></a><code>T(storage)</code> | <code>integer_subbyte.h</code> |
| <a id="decision-eea34a99fca6"></a><code>T(storage) &#124; ~T(kMask)</code> | <code>integer_subbyte.h，(kSigned) / (storage &amp; Storage(1 &lt;&lt; (kBits - 1)))</code> |
| <a id="decision-599de30a16eb"></a><code>TR &gt;= GR</code> | <code>cute::zip2_by 当 (is_tuple&lt;TG&gt;::value)</code> |
| <a id="decision-16f142ce3ebe"></a><code>TopKUnrollFactor == 1 &#124;&#124; TopKUnrollFactor == 2 &#124;&#124; TopKUnrollFactor == 4</code> | <code>moe::dev::finalize::finalizeKernelVecLoad</code> |
| <a id="decision-4be7daa186e2"></a><code>Y &gt; 0 &amp;&amp; (Y &amp; (Y - 1)) == 0</code> | <code>flashinfer::mamba::checkpointing::next_multiple_of</code> |
| <a id="decision-44f02f022fba"></a><code>d != 0</code> | <code>cute::R</code> |
| <a id="decision-1452a61b11a3"></a><code>dependent_false&lt;T_&gt;</code> | <code>pointer.hpp</code> |
| <a id="decision-39c081602a11"></a><code>is_integral&lt;DynamicType&gt;::value</code> | <code>cute::make_mixed_bits</code> |
| <a id="decision-db4a504a144e"></a><code>is_sparse&lt;value_type&gt;::value</code> | <code>cute::sparse_ptr</code> |
| <a id="decision-0c0d7c321c1a"></a><code>is_static&lt;Indices&gt;::value</code> | <code>tuple_algorithms.hpp</code> |
| <a id="decision-e04f1ce684e8"></a><code>is_unsigned&lt;T&gt;::value</code> | <code>cute::bit_width</code> <br> <code>cute::log_2</code> |
| <a id="decision-98d1598dd2bb"></a><code>kBlockK % 32 == 0</code> | <code>run_mha_fwd_combine_</code> |
| <a id="decision-bf32ded29700"></a><code>kBlockM % 8 == 0</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-59cf0dfeb889"></a><code>kBlockM == 4 &#124;&#124; kBlockM == 8 &#124;&#124; kBlockM == 16 &#124;&#124; kBlockM == 32</code> | <code>FLASH_NAMESPACE::combine_attn_seqk_parallel</code> |
| <a id="decision-f917848e9f50"></a><code>kBlockM == 64 &#124;&#124; kBlockM == 128</code> | <code>nvfp4_attention::Flash_fwd_kernel_traits</code> |
| <a id="decision-f04a35e370cc"></a><code>kBlockN &gt;= 32</code> | <code>Flash_bwd_kernel_traits</code> |
| <a id="decision-038a45507021"></a><code>kBytes == 1 &#124;&#124; kBytes == 2 &#124;&#124; kBytes == 4 &#124;&#124; kBytes == 8 &#124;&#124; kBytes == 16</code> | <code>hpc::load</code> <br> <code>hpc::store</code> |
| <a id="decision-f8bc1ea31a0a"></a><code>kBytes == 8 &#124;&#124; kBytes == 16</code> | <code>hpc::multi_store</code> |
| <a id="decision-12c9f07fc1bf"></a><code>kContainerTypeNumBits != 0</code> | <code>cutlass::detail::StorageContainerCalculator</code> |
| <a id="decision-11d1aab31b22"></a><code>kContainerTypeNumBytes != 0</code> | <code>cutlass::detail::StorageContainerCalculator</code> |
| <a id="decision-5ce4b2f79280"></a><code>kConvolutionalOperator == Conv2d1::kConvolutionalOperator</code> | <code>B2bInterleavedNonFusedConv2dRun</code> <br> <code>B2bNonFusedConv2dRun</code> |
| <a id="decision-52331134c5f0"></a><code>kKeysPerBlock % 32 == 0</code> | <code>AttentionKernel</code> |
| <a id="decision-763f87675df7"></a><code>kMaxSplits &lt;= 128</code> | <code>FLASH_NAMESPACE::combine_attn_seqk_parallel</code> |
| <a id="decision-b3dcb2e59ab5"></a><code>kPBlockN == 16 &#124;&#124; kPBlockN == 32 &#124;&#124; kPBlockN == 64</code> | <code>Flash_bwd_kernel_traits</code> |
| <a id="decision-c0ad8f9434e6"></a><code>kQueriesPerBlock % 32 == 0</code> | <code>AttentionKernel</code> |
| <a id="decision-80f2dcf4ed81"></a><code>kRowsPerLoadTranspose &lt;= 32</code> | <code>FLASH_NAMESPACE::combine_attn_seqk_parallel</code> |
| <a id="decision-951e2a2e7fca"></a><code>kSamplePerBlock &gt;= 1 &amp;&amp; kSamplePerBlock &lt;= 32</code> | <code>hpc::stem::kernels::stem_prep_varlen_kv_kernel</code> <br> <code>hpc::stem::kernels::stem_prep_varlen_q_kernel</code> |
| <a id="decision-787263e422a5"></a><code>kWPR == 1 &#124;&#124; kWPC == kWPR</code> | <code>hpc::stem::kernels::stem_tpd_kernel</code> |
| <a id="decision-2e704f69e31f"></a><code>numel % 2 == 0</code> | <code>FLASH_NAMESPACE::relu_</code> |
| <a id="decision-fa015ad47d70"></a><code>rA == 3 &amp;&amp; rB == 3 &amp;&amp; rC == 3</code> | <code>cutlass::fmha::collective::gemm_reset_zero_acc</code> <br> <code>cutlass::〈x〉::collective::gemm_reset_zero_acc 当 (rA == 2 &amp;&amp; rB == 2 &amp;&amp; rC == 1)；x 取 fmha、ssd</code> |
| <a id="decision-c295865026c2"></a><code>storage != rhs.storage</code> | <code>integer_subbyte.h</code> |
| <a id="decision-77a0c5cedfbf"></a><code>storage &lt; rhs.storage</code> | <code>integer_subbyte.h</code> |
| <a id="decision-1f985dec3504"></a><code>storage &lt;= rhs.storage</code> | <code>integer_subbyte.h</code> |
| <a id="decision-311e1a3d810d"></a><code>storage == rhs.storage</code> | <code>integer_subbyte.h</code> |
| <a id="decision-fe57cbd7c9ca"></a><code>t % u == 0</code> | <code>cute::safe_div</code> |
| <a id="decision-bf59705f9ad1"></a><code>t == 0</code> | <code>cute::&amp; operator+</code> <br> <code>cute::operator+</code> <br> <code>cute::operator-</code> |
| <a id="decision-92fb7012c8e3"></a><code>u == 0</code> | <code>cute::&amp; operator+</code> <br> <code>cute::operator+</code> <br> <code>cute::operator-</code> |
| <a id="decision-bf802937d587"></a><code>uint128_t( (hilo_.lo &gt;&gt; sh) &#124; (hilo_.hi &lt;&lt; (storage_bits_ - sh)), (hilo_.hi &gt;&gt; sh) )</code> | <code>uint128.hpp，(sh == 0) / (sh &gt;= storage_bits_)</code> |
| <a id="decision-4fb5e7980e0a"></a><code>uint128_t((hilo_.hi &gt;&gt; (sh - storage_bits_)), 0)</code> | <code>uint128.hpp，(sh == 0) / (sh &gt;= storage_bits_)</code> |
| <a id="decision-2408e2422b0d"></a><code>uint128_t(0, hilo_.lo &lt;&lt; (sh - storage_bits_))</code> | <code>uint128.hpp，(sh == 0) / (sh &gt;= storage_bits_)</code> |
| <a id="decision-401f9c3575dc"></a><code>using T = typename platform::conditional&lt;kSigned, int, unsigned&gt;::type</code> | <code>integer_subbyte.h</code> |
| <a id="decision-89343740d72e"></a><code>using int2b_t = integer_subbyte&lt;2, true&gt;</code> | <code>integer_subbyte.h</code> |
| <a id="decision-e2982b5e1bbe"></a><code>using make_index_sequence = typename index_sequence_helper&lt;N&gt;::type</code> | <code>numeric_types.h</code> |
| <a id="decision-7f434322a6db"></a><code>using type = index_sequence&lt;0, Next...&gt;</code> | <code>numeric_types.h</code> |
| <a id="decision-80bcfe747a73"></a><code>using uint1b_t = integer_subbyte&lt;1, false&gt;</code> | <code>integer_subbyte.h</code> |
| <a id="decision-68fce6d69030"></a><code>using uint2b_t = integer_subbyte&lt;2, false&gt;</code> | <code>integer_subbyte.h</code> |

固定源码示例。[flash_bwd_kernel.h L541](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/flash_bwd_kernel.h#L541) · [flash_fwd_kernel.h L1119](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/flash_fwd_kernel.h#L1119)

### 存储空间、地址与对齐

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-39f5d9f328d2"></a><code>! std::is_rvalue_reference_v&lt;Arg&gt; &#124;&#124; ! std::is_const_v&lt;Arg&gt;</code> | <code>ClusterLauncher::detail::* checked_addressof</code> |
| <a id="decision-f04da9f7e070"></a><code>!(sizeof_bits&lt;Storage&gt;::value % sizeof_bits&lt;Element&gt;::value)</code> | <code>cutlass::ConstSubbyteReference</code> <br> <code>cutlass::SubbyteReference</code> |
| <a id="decision-21cfb7aa76a5"></a><code>!(sizeof_bits&lt;StorageVec&gt;::value % sizeof_bits&lt;Element&gt;::value)</code> | <code>cutlass::ConstSubbyteReference&lt;Element_, Storage_, typename platform::enable_if&lt;sizeof_bits::value % sizeof_bits::</code> <br> <code>cutlass::SubbyteReference&lt;Element_, Storage_, typename platform::enable_if&lt;sizeof_bits::value % sizeof_bits::value</code> |
| <a id="decision-8386504ac87d"></a><code>!kCount</code> | <code>aligned_buffer.h</code> |
| <a id="decision-4bc58eef78fb"></a><code>((kM == 16) &amp;&amp; (kN == 32)) &#124;&#124; ((kM == 32) &amp;&amp; (kN == 16))</code> | <code>hpc::smem_trans_and_interleave0189_mn_mn</code> |
| <a id="decision-a90167c5c5dc"></a><code>(Base::kStages==2)</code> | <code>cutlass::conv::threadblock::B2bImplicitGemmPipelinedSmemAccumulator</code> <br> <code>cutlass::gemm::threadblock::B2bMmaPipelinedSmemAccumulator</code> |
| <a id="decision-1757734f0916"></a><code>(kBlockM * kHeadDim / kGmemElemsPerLoadAccum) % MaxThreadsPerBlock == 0</code> | <code>flash::FlashAttnBwdPreprocess</code> |
| <a id="decision-5f8166f426fe"></a><code>(kBlockM * kMaxSplits * AlignmentLSE) % kNThreads == 0</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-878a80f21017"></a><code>(sizeof_bits&lt;Element&gt;::value &gt;= 8 &amp;&amp; !(sizeof_bits&lt;Element&gt;::value % 8)) &#124;&#124; (sizeof_bits&lt;Element&gt;::value &lt; 8 &amp;&amp; !(8 % sizeof_bits&lt;Element&gt;::value))</code> | <code>cutlass::OffsetBytes</code> |
| <a id="decision-096e974c8022"></a><code>AlignmentLSE &gt;= 1</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-e7d766e03b95"></a><code>Base::kWarpGemmIterations0 &gt; 1</code> | <code>cutlass::conv::threadblock::B2bImplicitGemmMultistageSmemAccumulator::Detail</code> <br> <code>cutlass::gemm::threadblock::B2bMmaMultistageSmemAccumulator::Detail</code> |
| <a id="decision-35929ade9110"></a><code>Base::kWarpGemmIterations1 &gt; 1</code> | <code>cutlass::conv::threadblock::B2bImplicitGemmMultistageSmemAccumulator::Detail</code> <br> <code>cutlass::gemm::threadblock::B2bMmaMultistageSmemAccumulator::Detail</code> |
| <a id="decision-dfd625ebe828"></a><code>Bits &lt;= 8*sizeof(Storage)</code> | <code>cute::integer_subbyte</code> |
| <a id="decision-e85ab35eb70d"></a><code>Copy_prop::vec_bytes % sizeof(Elem) == 0</code> | <code>flashinfer::mamba::checkpointing::SmemSwizzle</code> |
| <a id="decision-180d8dad11ab"></a><code>FragmentType::kElements % AccessType::kElements == 0</code> | <code>GmemTile</code> |
| <a id="decision-225c02baf150"></a><code>I &lt; sizeof...(Ints)</code> | <code>cute::get</code> |
| <a id="decision-67f5a689ed99"></a><code>InstructionCount::kColumn * kAccessesInner == 4</code> | <code>cutlass::gemm::warp::WarpIteratorFromSmem::WarpIteratorFromSmem 当 (kOperand == Operand::kA)</code> |
| <a id="decision-64e7e9c3ccb7"></a><code>InstructionCount::kRow * kTilesPerInstruction == 4</code> | <code>cutlass::gemm::warp::WarpIteratorFromSmem::WarpIteratorFromSmem 当 (kOperand == Operand::kA)</code> |
| <a id="decision-6c8b3938f4b5"></a><code>InstructionShape::kColumn == 8 &#124;&#124; InstructionShape::kColumn == 16</code> | <code>cutlass::gemm::warp::WarpIteratorFromSmem</code> |
| <a id="decision-b1b18020c181"></a><code>InstructionShape::kRow == 16</code> | <code>cutlass::gemm::warp::WarpIteratorFromSmem</code> |
| <a id="decision-d9fd0811cf4c"></a><code>Int&lt;NumThreads / GmemThreadsPerRow&gt;::value &lt;= BlockQO</code> | <code>FlashAttnConfig</code> |
| <a id="decision-76e9225d19cc"></a><code>M &gt;= sizeof...(T)</code> | <code>cute::as_arithmetic_tuple</code> |
| <a id="decision-6f368067a50c"></a><code>MaxThreadsPerBlock % kBlockMSmem == 0</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-104a9ee7e5f6"></a><code>MaxThreadsPerBlock % kGmemThreadsPerRow == 0</code> | <code>flash::FlashAttnBwdPreprocess</code> <br> <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-c38fe067ffc2"></a><code>MaxThreadsPerBlock % kGmemThreadsPerRowLSE == 0</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-3d025a786b14"></a><code>N &gt; 0 &amp;&amp; (N &amp; (N - 1)) == 0</code> | <code>cute::is_byte_aligned</code> |
| <a id="decision-300535949cb2"></a><code>NumMmaThreads % kGmemThreadsPerRow == 0</code> | <code>nvfp4_attention::OutputWriter::store_zero</code> |
| <a id="decision-6e024063d29d"></a><code>NumThreads % kGmemThreadsPerRow == 0</code> | <code>flash::PackGQAManager</code> <br> <code>flash::PagedKVManager</code> <br> <code>flash::Rotary</code> |
| <a id="decision-7d4d9396ac84"></a><code>SMEM_COLS % VAL_COLS_PER_THREAD == 0</code> | <code>flashinfer::mamba::checkpointing::load_tile_async</code> |
| <a id="decision-5651a5e2fb56"></a><code>STensor::rank == 2</code> | <code>hpc::smem_trans_and_interleave0189_mn_mn</code> |
| <a id="decision-10294cc6ab0a"></a><code>cute::size(GmemTiledCopyA{}) == cute::size(GmemTiledCopyB{})</code> | <code>cutlass::gemm::kernel::GemmGather</code> |
| <a id="decision-046db3e00a50"></a><code>cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0</code> | <code>flash::PackGQAManager</code> <br> <code>flash::PagedKVManager</code> <br> <code>flash::Rotary</code> |
| <a id="decision-3d00fffce1a3"></a><code>cutlass::NumThreadsPerWarp % kSmemThreadsPerColLSEt == 0</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-cdcac0eaca8c"></a><code>cutlass::platform::is_integral&lt;T&gt;::value &amp;&amp; sizeof(T) == 4</code> | <code>cutlass::bfloat16_t::bfloat16_t</code> |
| <a id="decision-5a9c5b7ec4b1"></a><code>cutlass::sizeof_bits&lt;ElementSFA&gt;::value == 8</code> | <code>TestbedGemvFp4SFDBase</code> |
| <a id="decision-1dbbd6eb6793"></a><code>cutlass::sizeof_bits&lt;ElementSFB&gt;::value == 8</code> | <code>TestbedGemvFp4SFDBase</code> |
| <a id="decision-538f758c3c08"></a><code>cutlass::sizeof_bits&lt;ElementSFD&gt;::value</code> | <code>TestbedGemvFp4SFDBase</code> |
| <a id="decision-b310b062e877"></a><code>cutlass::sizeof_bits_v&lt;Element&gt; == 8</code> | <code>flashinfer::SmemTransposeFP8_64x64</code> |
| <a id="decision-1ff1f7d5b36e"></a><code>cutlass::sizeof_bits_v&lt;TransElement&gt; == 8</code> | <code>flashinfer::TranposeTraits_64x64</code> |
| <a id="decision-f528aafdaf8b"></a><code>decltype(size(tPrKPtr))::value == cute::ceil_div(size&lt;1&gt;(tKcK), kGmemThreadsPerRow)</code> | <code>flash::Rotary::apply_K_contiguous 当 (PagedKVNonTMA)</code> <br> <code>flash::Rotary::apply_K_interleaved 当 (PagedKVNonTMA)</code> |
| <a id="decision-69d44a3541e9"></a><code>detail::sm1xx_gemm_check_for_f8f6f4_mix8bit_requirement&lt;ElementAMma, ElementBMma, TileShape_MNK, ClusterShape_MNK, GmemLayoutATag, GmemLayoutBTag, false /*IsSparse*/&gt;()</code> | <code>sm1xx_common.inl</code> |
| <a id="decision-ae990801eb35"></a><code>detail::sm1xx_gemm_check_for_f8f6f4_mix8bit_requirement&lt;ElementAMma, ElementBMma, TileShape_MNK, ClusterShape_MNK, GmemLayoutATag, GmemLayoutBTag, false /*is_sparse*/, is_2sm&gt;()</code> | <code>sm1xx_common.inl</code> |
| <a id="decision-46b39d599aa0"></a><code>detail::sm1xx_gemm_check_for_f8f6f4_mix8bit_requirement&lt;ElementAMmaRaw, ElementBMma, TileShape_MNK, ClusterShape_MNK, GmemLayoutATag, GmemLayoutBTag, true /*IsSparse*/&gt;()</code> | <code>sm1xx_common.inl</code> |
| <a id="decision-0c2cd6d8dcb4"></a><code>detail::sm1xx_gemm_check_for_f8f6f4_mix8bit_requirement&lt;ElementAMmaRaw, ElementBMma, TileShape_MNK, ClusterShape_MNK, GmemLayoutATag, GmemLayoutBTag, true /*is_sparse*/, is_2sm&gt;()</code> | <code>sm1xx_common.inl</code> |
| <a id="decision-4815b35127f1"></a><code>get&lt;1&gt;(TileShape_MK{}) % kGmemElemsPerLoad == 0</code> | <code>flash::FlashAttnBwdPreprocess</code> |
| <a id="decision-959a002be32f"></a><code>has_single_bit(N)</code> | <code>alignment.hpp</code> |
| <a id="decision-ddb66148e5eb"></a><code>is_gmem&lt;GEngine&gt;::value</code> | <code>cute::cooperative_prefetch</code> |
| <a id="decision-151ad52325b9"></a><code>is_rmem&lt;EngineIn&gt;::value</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-744f7a587f5e"></a><code>is_rmem&lt;EngineOut&gt;::value</code> | <code>mixed_input_utils.hpp</code> |
| <a id="decision-129ef7377172"></a><code>is_rmem&lt;TD&gt;::value</code> | <code>TGV::gqa::tmem_load</code> <br> <code>TGV::tmem_load</code> |
| <a id="decision-6322f4a19789"></a><code>is_rmem&lt;TS&gt;::value</code> | <code>TGV::gqa::tmem_store</code> <br> <code>TGV::tmem_store</code> |
| <a id="decision-05bfd4a29c31"></a><code>is_rmem&lt;TensorAccum&gt;::value</code> | <code>fp8_accumulation.hpp</code> |
| <a id="decision-080d09b014bb"></a><code>is_rmem&lt;TensorScale&gt;::value</code> | <code>fp8_accumulation.hpp</code> |
| <a id="decision-74b5a5c98270"></a><code>is_rmem&lt;TensorScaleA&gt;::value</code> | <code>fp8_accumulation.hpp</code> |
| <a id="decision-7ba2419d797d"></a><code>is_rmem&lt;TensorScaleB&gt;::value</code> | <code>fp8_accumulation.hpp</code> |
| <a id="decision-01db05dca3f0"></a><code>is_smem&lt;Iterator&gt;::value</code> | <code>pointer_flagged.hpp</code> |
| <a id="decision-3b66018d015f"></a><code>is_static&lt;ASmemLayout&gt;::value</code> | <code>gemm_device</code> |
| <a id="decision-32bcc66b700a"></a><code>is_static&lt;BSmemLayout&gt;::value</code> | <code>gemm_device</code> |
| <a id="decision-6c7c65671ec4"></a><code>is_static&lt;CSmemLayout&gt;::value</code> | <code>gemm_device</code> |
| <a id="decision-c460d75c331a"></a><code>kAlignmentA == 128 / sizeof_bits&lt;ElementA&gt;::value</code> | <code>cutlass::gemm::threadblock::DefaultB2bMma&lt;ElementA, LayoutA, kAlignmentA, ElementB, LayoutB, kAlignmentB, ElementAccumulator, layout::ColumnMajorInterlea</code> |
| <a id="decision-ec2dfed1e566"></a><code>kAlignmentB ==128 / sizeof_bits&lt;ElementB&gt;::value</code> | <code>cutlass::gemm::threadblock::DefaultB2bMma&lt;ElementA, LayoutA, kAlignmentA, ElementB, LayoutB, kAlignmentB, ElementAccumulator, layout::ColumnMajorInterlea</code> |
| <a id="decision-92d1cf184b88"></a><code>kBlockK % kGmemElemsPerLoad == 0</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-bcdd56bbe1fe"></a><code>kBlockM % CUTE_STATIC_V(shape&lt;0&gt;(GmemLayoutAtom{})) == 0</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-8ba2d670311d"></a><code>kBlockM % kGmemElemsPerLoadLSE == 0</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-7705bcb28989"></a><code>kBlockSizeJ % kParallelKeys == 0</code> | <code>SharedStorageNoPrologue::zfillGradKV</code> |
| <a id="decision-fd814824d2c2"></a><code>kContainerTypeNumBits % sizeof_bits&lt;Element&gt;::value == 0</code> | <code>cutlass::detail::StorageContainerCalculator</code> |
| <a id="decision-ae27881bc5e4"></a><code>kHeadDim % kGmemElemsPerLoad == 0</code> | <code>Flash_bwd_kernel_traits</code> <br> <code>Flash_fwd_kernel_traits</code> <br> <code>flash::PackGQAManager</code> <br> <code>flash::Rotary</code> <br> <code>nvfp4_attention::OutputWriter::store_zero</code> |
| <a id="decision-a77ba2e4ef72"></a><code>kHeadDimGCD % kGmemElemsPerLoad == 0</code> | <code>flash::PagedKVManager</code> |
| <a id="decision-2f2a679fb977"></a><code>kMaxSplits % CUTE_STATIC_V(shape&lt;0&gt;(GmemLayoutAtomLSE{})) == 0</code> | <code>flash::FlashAttnFwdCombine</code> |
| <a id="decision-ed07e998de08"></a><code>kNThreads % kGmemThreadsPerRow == 0</code> | <code>Flash_bwd_kernel_traits</code> <br> <code>Flash_fwd_kernel_traits</code> |
| <a id="decision-67ceee82dca6"></a><code>kNumThreads &gt;= kBlockSizeI</code> | <code>SharedStorageNoPrologue::computeDelta</code> |
| <a id="decision-4b2e8b4a0427"></a><code>kNumThreadsPerLine == 1 &#124;&#124; kNumThreadsPerLine == 2 &#124;&#124; kNumThreadsPerLine == 4</code> | <code>SharedStorageNoPrologue::computeDelta</code> |
| <a id="decision-f9cbd72bf322"></a><code>kOperand == Operand::kA</code> | <code>cutlass::gemm::warp::WarpIteratorFromSmem</code> |
| <a id="decision-45e463ef10d3"></a><code>kOperand == Operand::kA &#124;&#124; kOperand == Operand::kB</code> | <code>cutlass::gemm::warp::WarpIteratorFromSmem</code> |
| <a id="decision-2e83c03ba43d"></a><code>kTilesPerInstruction == 2</code> | <code>cutlass::gemm::warp::WarpIteratorFromSmem</code> |
| <a id="decision-4a72264f7243"></a><code>not is_sparse&lt;NewT&gt;::value</code> | <code>cute::recast_ptr</code> |
| <a id="decision-e90c02905fe1"></a><code>reinterpret_cast&lt;pointer&gt;(storage)</code> | <code>aligned_buffer.h</code> |
| <a id="decision-53defd07eb1e"></a><code>size(rD) == Int&lt;RegNumDst&gt;{}</code> | <code>TGV::gqa::tmem_load</code> <br> <code>TGV::tmem_load</code> |
| <a id="decision-164d0519a1ed"></a><code>size(rS) == Int&lt;RegNumSrc&gt;{}</code> | <code>TGV::gqa::tmem_store</code> <br> <code>TGV::tmem_store</code> |
| <a id="decision-d46e1e8856e4"></a><code>size(tA) == size(tB)</code> | <code>mat_transpose_cute_col_smem</code> <br> <code>mat_transpose_cute_col_smem_swizzled</code> <br> <code>mat_transpose_cute_row_smem</code> <br> <code>mat_transpose_cute_row_smem_swizzled</code> |
| <a id="decision-3a568839ebd2"></a><code>size&lt;0&gt;(ASmemLayout{}) == size&lt;0&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-f1d82fbca276"></a><code>size&lt;0&gt;(BSmemLayout{}) == size&lt;1&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-d5a4e39ee040"></a><code>size&lt;0&gt;(CSmemLayout{}) == size&lt;0&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-140fb0f03f3a"></a><code>size&lt;1&gt;(ASmemLayout{}) == size&lt;2&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-47631d32c73e"></a><code>size&lt;1&gt;(BSmemLayout{}) == size&lt;2&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-e163d0fddbf3"></a><code>size&lt;1&gt;(CSmemLayout{}) == size&lt;1&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-e1aee650728c"></a><code>size&lt;1&gt;(ThrLayout{}) * VAL_COLS_PER_THREAD == SmemSwizzle&lt;input_t&gt;::ATOM_COLS</code> | <code>flashinfer::mamba::checkpointing::load_tile_async</code> |
| <a id="decision-7c1e90c52899"></a><code>size&lt;1&gt;(tSsQ) == size&lt;1&gt;(tSrQ_copy_view)</code> | <code>FLASH_NAMESPACE::compute_attn_1rowblock 当 (Kernel_traits::Is_Q_in_regs &amp;&amp; !Kernel_traits::Share_Q_K_smem)</code> <br> <code>FLASH_NAMESPACE::compute_attn_1rowblock 当 (Kernel_traits::Share_Q_K_smem)</code> |
| <a id="decision-7b10d71ab9dc"></a><code>sizeof(ElementT) == 2</code> | <code>smxx::decode::flash_fwd_mla_combine_kernel</code> |
| <a id="decision-300a61e8a08c"></a><code>sizeof(OtherValueType) == sizeof(value_type) &#124;&#124; is_same&lt;OtherValueType,dummy_type&gt;::value</code> | <code>cute::bit_field</code> |
| <a id="decision-adfa4bcacce5"></a><code>sizeof(T) == 0</code> | <code>flashinfer::compileTimeDebug</code> |
| <a id="decision-60a75d619f09"></a><code>sizeof(T) == 1</code> | <code>hpc::smem_trans_and_interleave0189_mn_mn</code> |
| <a id="decision-97ee20360179"></a><code>sizeof(T) == 16</code> | <code>kerutils::store_128b</code> |
| <a id="decision-4095a2b161c9"></a><code>sizeof(T) == 2 &#124;&#124; sizeof(T) == 1</code> | <code>run_mha_fwd_</code> |
| <a id="decision-cb53ac30a852"></a><code>sizeof(T) == 4 &#124;&#124; sizeof(T) == 2 &#124;&#124; sizeof(T) == 1</code> | <code>cutlass::fill_workspace 当 !defined(__CUDACC_RTC__)</code> |
| <a id="decision-08476b2cf805"></a><code>sizeof(To) == sizeof(From)</code> | <code>cutlass::platform::bit_cast</code> |
| <a id="decision-573dff90fce0"></a><code>sizeof(input_t) == 2</code> | <code>flashinfer::mamba::checkpointing::add_D_skip</code> |
| <a id="decision-dbf9edce0762"></a><code>sizeof(state_t) != 1</code> | <code>flashinfer::mamba::checkpointing::add_init_out</code> |
| <a id="decision-38f75e031978"></a><code>sizeof(state_t) == 4</code> | <code>flashinfer::mamba::checkpointing::make_state_b_s2r 当 (sizeof(state_t) == 2)</code> |
| <a id="decision-f226fd08046f"></a><code>sizeof(typename Fragment::value_type) == 2 &#124;&#124; sizeof(typename Fragment::value_type) == 4</code> | <code>flash::permute_output_fp8_Vcolmajor</code> |
| <a id="decision-1e7d61cbbb0a"></a><code>sizeof(typename Fragment::value_type) == 4</code> | <code>flash::permute_Cregs_fp8</code> <br> <code>flash::permute_output_fp8</code> |
| <a id="decision-579e752fb9dc"></a><code>sizeof...(Ks) == sizeof...(Is)</code> | <code>cute::detail::SortByKey&lt;seq&lt;Ks...&gt;, seq&lt;Vs...&gt;, seq&lt;Is...&gt;&gt;</code> |
| <a id="decision-736cdaf89fbf"></a><code>sizeof...(Ks) == sizeof...(Vs)</code> | <code>cute::detail::SortByKey&lt;seq&lt;Ks...&gt;, seq&lt;Vs...&gt;, seq&lt;Is...&gt;&gt;</code> |
| <a id="decision-98f443314c4e"></a><code>sizeof...(T) &lt; 0</code> | <code>cute::print_type</code> |
| <a id="decision-98f4a35d36f1"></a><code>sizeof...(Vs) == sizeof...(Is)</code> | <code>cute::detail::Sort&lt;seq&lt;Vs...&gt;, seq&lt;Is...&gt;&gt;</code> |
| <a id="decision-9941f6640270"></a><code>sizeof_bits&lt;Element&gt;::value &lt;= sizeof_bits&lt;Storage&gt;::value</code> | <code>cutlass::ConstSubbyteReference</code> <br> <code>cutlass::SubbyteReference</code> |
| <a id="decision-db2cb9a14b42"></a><code>sizeof_bits&lt;Element&gt;::value &lt;= sizeof_bits&lt;StorageVec&gt;::value</code> | <code>cutlass::ConstSubbyteReference&lt;Element_, Storage_, typename platform::enable_if&lt;sizeof_bits::value % sizeof_bits::</code> <br> <code>cutlass::SubbyteReference&lt;Element_, Storage_, typename platform::enable_if&lt;sizeof_bits::value % sizeof_bits::value</code> |
| <a id="decision-39a4b59bcd51"></a><code>sizeof_bits&lt;Element&gt;::value == 16</code> | <code>cutlass::gemm::warp::WarpIteratorFromSmem</code> |
| <a id="decision-cfbdabf6bdc7"></a><code>sizeof_bits_v&lt;element_type&gt; &lt;= sizeof_bits_v&lt;storage_type&gt;</code> | <code>cute::subbyte_reference</code> |
| <a id="decision-a77b7835c8c7"></a><code>sizeof_bits_v&lt;storage_type&gt; % 8 == 0</code> | <code>cute::array_subbyte</code> <br> <code>cute::subbyte_reference</code> |
| <a id="decision-0ce919ee0cfc"></a><code>t == 0</code> | <code>cute::operator+ 当 (sizeof...(Ms) == 0)</code> |
| <a id="decision-aedfaf941cb9"></a><code>typedef value_type *pointer</code> | <code>aligned_buffer.h</code> |
| <a id="decision-69ee84855689"></a><code>typedef value_type const * const_pointer</code> | <code>aligned_buffer.h</code> |
| <a id="decision-b8daa45ecb31"></a><code>u == 0</code> | <code>cute::operator+ 当 (sizeof...(Ns) == 0)</code> |
| <a id="decision-cc12efa2fba6"></a><code>using Array = Array&lt;T, N&gt;</code> | <code>aligned_buffer.h</code> |
| <a id="decision-7ee51e752a0e"></a><code>using Storage = uint8_t</code> | <code>aligned_buffer.h</code> |

固定源码示例。[sm1xx_common.inl L203-L365](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/gemm/collective/builders/sm1xx_common.inl#L203-L365) · [flash_fwd_kernel.h L262](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/flash_fwd_kernel.h#L262)

### 坐标、布局与分块

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-525d7e203ee2"></a><code>!PackGQA &#124;&#124; CUTE_STATIC_V(size&lt;0&gt;(tSrS_rowcol)) &lt;= kMmaThreadsPerRow</code> | <code>flash::Mask::apply 当 (!Causal_mask &amp;&amp; !Local_mask) / (!SwapAB)</code> |
| <a id="decision-5c148bceada7"></a><code>( shape(tCrA) == take&lt;0,3&gt;(shape(tCsA)))</code> | <code>gemm_device</code> |
| <a id="decision-52b16a2c5fbf"></a><code>( shape(tCrB) == take&lt;0,3&gt;(shape(tCsB)))</code> | <code>gemm_device</code> |
| <a id="decision-75e956422576"></a><code>( shape(tCrC) == take&lt;0,3&gt;(shape(tCgC)))</code> | <code>gemm_device</code> |
| <a id="decision-c66d7ee00473"></a><code>(Acc1_col_max &amp; (Acc1_col_max - 1)) == 0</code> | <code>TGV::gqa::MMA_warp</code> |
| <a id="decision-1dd3abc5c04a"></a><code>(Acc2_col_max &amp; (Acc2_col_max - 1)) == 0</code> | <code>TGV::gqa::MMA_warp</code> |
| <a id="decision-3ad895ee5d69"></a><code>(CTA_kvL / (CTA_qHLocal * CTA_qL)) &lt;= 32</code> | <code>TGV::gqa::EPILOG_warp</code> |
| <a id="decision-1a86df6d3ff1"></a><code>(Y &#124; Z) == Swizzle&lt;BZ,M,S&gt;::swizzle_code</code> | <code>cute::make_swizzle</code> |
| <a id="decision-1f2a01b34a98"></a><code>(size&lt;1&gt;(tCgC) == size&lt;1&gt;(tCrA))</code> | <code>gemm_device</code> |
| <a id="decision-1017d6aa4552"></a><code>(size&lt;1&gt;(tCgC) == size&lt;1&gt;(tCsA))</code> | <code>gemm_device</code> |
| <a id="decision-0b923c1347b4"></a><code>(size&lt;2&gt;(tCgC) == size&lt;1&gt;(tCrB))</code> | <code>gemm_device</code> |
| <a id="decision-3f7d7a180c0a"></a><code>(size&lt;2&gt;(tCgC) == size&lt;1&gt;(tCsB))</code> | <code>gemm_device</code> |
| <a id="decision-373c5d4670b4"></a><code>(size&lt;2&gt;(tCsA) == size&lt;2&gt;(tCsB))</code> | <code>gemm_device</code> |
| <a id="decision-24fe792b8df7"></a><code>16 * NWarpsPerSM &lt;= BlockQO &amp;&amp; 16 &lt;= BlockKV &amp;&amp; 16 &lt;= HeadDim</code> | <code>FlashAttnConfig</code> |
| <a id="decision-8021cba5cf6c"></a><code>AdvanceRank == 0 &#124;&#124; AdvanceRank == 1</code> | <code>cutlass::transform::threadblock::PredicatedTileAccessIteratorResidualLast&lt;layout::RowMajor&gt;</code> <br> <code>cutlass::transform::threadblock::PredicatedTileIteratorResidualLast&lt;layout::〈x〉&gt;；x 取 ColumnMajor、PitchLinear、RowMajor</code> |
| <a id="decision-0399da817145"></a><code>B2bMma::IteratorA0::kConvDim == B2bMma::IteratorB0::kConvDim</code> | <code>cutlass::conv::kernel::B2bImplicitGemmConvolution</code> |
| <a id="decision-787d67d23f8f"></a><code>BM % 4 == 0</code> | <code>mat_transpose_cute_row_cvectorized_swizzled</code> <br> <code>mat_transpose_cute_row_rvectorized_swizzled</code> <br> <code>mat_transpose_cute_row_rvectorized_swizzled_optimized</code> |
| <a id="decision-3fc3216ca98a"></a><code>BN % 4 == 0</code> | <code>mat_transpose_cute_row_cvectorized_swizzled</code> <br> <code>mat_transpose_cute_row_rvectorized_swizzled</code> <br> <code>mat_transpose_cute_row_rvectorized_swizzled_optimized</code> |
| <a id="decision-1c76657a6a7e"></a><code>BZ == BY</code> | <code>cute::make_swizzle</code> |
| <a id="decision-55ab5221b130"></a><code>CTA_dH &lt;= (NumEpilogWarps * 32)</code> | <code>TGV::gqa::EPILOG_warp</code> |
| <a id="decision-7d37ddc531b6"></a><code>CTA_kvL % (CTA_qHLocal * CTA_qL) == 0</code> | <code>TGV::gqa::EPILOG_warp</code> |
| <a id="decision-21c06cf16fa7"></a><code>CTA_qHLocal * CTA_qL % NumReductionCTA == 0</code> | <code>TGV::gqa::EPILOG_warp</code> |
| <a id="decision-eacbcef21c68"></a><code>CUTE_STATIC_V(size(tLSErLSE)) &lt;= kMmaThreadsPerRow</code> | <code>flash::PackGQAManager::store_LSE</code> |
| <a id="decision-60e0788392c1"></a><code>CUTE_STATIC_V(size(tPrLSEPtr)) == 1</code> | <code>flash::PackGQAManager::store_LSE</code> |
| <a id="decision-f59ed94b07fd"></a><code>CUTE_STATIC_V(size(tPrOPtr)) == 1</code> | <code>flash::PackGQAManager::store_O_direct</code> |
| <a id="decision-87b384da2ef3"></a><code>CUTE_STATIC_V(size(taccOcO_row)) &lt;= kMmaThreadsPerRow</code> | <code>flash::PackGQAManager::store_LSE</code> <br> <code>flash::PackGQAManager::store_O_direct</code> |
| <a id="decision-e8b8ce9aadcd"></a><code>CUTE_STATIC_V(size&lt;0&gt;(scores)) == kNRows</code> | <code>flash::Softmax::online_softmax</code> |
| <a id="decision-d0916eb3fa84"></a><code>CUTE_STATIC_V(size&lt;0&gt;(ts2rrLSE)) == 1</code> | <code>flash::FlashAttnFwdCombine::operator</code> |
| <a id="decision-5c8989893d37"></a><code>CUTE_STATIC_V(size&lt;1&gt;(TensortKcK{})) == CUTE_STATIC_V(size&lt;1&gt;(TensortVcV{}))</code> | <code>flash::PagedKVManager</code> |
| <a id="decision-facabc3eb6e0"></a><code>HEAD_DIM % 32 == 0</code> | <code>flashinfer::FP8AttentionKernelTraits</code> |
| <a id="decision-cf503d421c3f"></a><code>HEAD_DIM_QK % 32 == 0</code> | <code>flashinfer::AttentionKernelTraits</code> |
| <a id="decision-d86443ca13ae"></a><code>HEAD_DIM_QK == 192 &amp;&amp; HEAD_DIM_VO == 128</code> | <code>flashinfer::getCTATileSize 当 (HEAD_DIM_QK == HEAD_DIM_VO)</code> |
| <a id="decision-9aff2ab13bcf"></a><code>HEAD_DIM_V % (32*4) == 0</code> | <code>smxx::decode::flash_fwd_mla_combine_kernel</code> |
| <a id="decision-5e7f2d85d645"></a><code>HEAD_DIM_VO % 32 == 0</code> | <code>flashinfer::AttentionKernelTraits</code> |
| <a id="decision-91ac7e25bad6"></a><code>Headdim == 64 &#124;&#124; Headdim == 128</code> | <code>nvfp4_attention::run_mha_fwd_ 当 (Headdim == 64 &#124;&#124; Headdim == 128)</code> |
| <a id="decision-e07b37110c86"></a><code>I &lt; tuple_size_v&lt;TargetShape&gt;</code> | <code>example::reshape 当 (is_tuple&lt;Shape&gt;::value)</code> |
| <a id="decision-f0b8dddbf8d3"></a><code>K_BLOCK_MAX == size&lt;2&gt;(tXrA)</code> | <code>gemm_device</code> |
| <a id="decision-624091d16a30"></a><code>Layout0::rank == 2</code> | <code>FLASH_NAMESPACE::apply_mask_causal_w_idx</code> <br> <code>FLASH_NAMESPACE::thread_reduce_</code> <br> <code>flash::thread_reduce_</code> <br> <code>flashinfer::apply_exp2</code> <br> <code>flashinfer::thread_reduce_</code> |
| <a id="decision-efa8a0019db7"></a><code>Layout0::rank == 3</code> | <code>FLASH_NAMESPACE::dot_do_o</code> |
| <a id="decision-18b44042d263"></a><code>Layout1::rank == 1</code> | <code>FLASH_NAMESPACE::dot_do_o</code> <br> <code>FLASH_NAMESPACE::thread_reduce_</code> <br> <code>flash::thread_reduce_</code> <br> <code>flashinfer::apply_exp2</code> <br> <code>flashinfer::thread_reduce_</code> |
| <a id="decision-da9c2c910fb6"></a><code>Layout1::rank == 2</code> | <code>FLASH_NAMESPACE::apply_mask_causal_w_idx</code> |
| <a id="decision-a3c60b80e4ab"></a><code>Layout::kRank == Coord::kRank</code> | <code>permute_host_impl</code> |
| <a id="decision-e606c998f103"></a><code>Layout::rank == 2</code> | <code>FLASH_NAMESPACE::Alibi::apply_alibi</code> <br> <code>FLASH_NAMESPACE::apply_mask</code> <br> <code>FLASH_NAMESPACE::apply_mask_local</code> |
| <a id="decision-eaed8b904434"></a><code>Layout::rank == 3</code> | <code>FLASH_NAMESPACE::Mask::apply_mask</code> <br> <code>flash::Mask::apply</code> |
| <a id="decision-c5f77b2dd33d"></a><code>MAX_WINDOW &lt;= warpSize</code> | <code>flashinfer::mamba::checkpointing::load_data</code> |
| <a id="decision-2ce41dbb6695"></a><code>MaxExpandedIdxPerThread % IterStride == 0</code> | <code>moe::dev::routing::routingIndicesCoopKernel 当 (defined(__CUDA_ARCH__) &amp;&amp; (__CUDA_ARCH__ &gt;= 900))</code> <br> <code>moe::dev::routing::routingIndicesOffsetsKernel 当 tileIdx &lt; numTiles / (tileIdx &lt; numTiles - 1)</code> |
| <a id="decision-c39cff4cc3bb"></a><code>MaxNumExperts % NumThreadsBlock == 0</code> | <code>moe::dev::routing::routingIndicesHistogramKernel</code> <br> <code>moe::dev::routing::routingIndicesOffsetsKernel</code> |
| <a id="decision-5c3710263607"></a><code>MaxNumExperts &lt;= NumThreads &#124;&#124; MaxNumExperts % NumThreads == 0</code> | <code>moe::dev::routing::routingPermutation</code> |
| <a id="decision-eb44885242bf"></a><code>MaxSplits &lt;= 32</code> | <code>TGV::gqa::EPILOG_warp</code> |
| <a id="decision-1b334eaef5d1"></a><code>MmaCore::WarpCount::kM * MmaCore::WarpCount::kN * MmaCore::WarpCount::kK == kNumWarpsPerBlock</code> | <code>MM0</code> |
| <a id="decision-eba710d46313"></a><code>N == Dim</code> | <code>hpc::traits_vec_t</code> |
| <a id="decision-e9e0d317b58b"></a><code>N &gt; tuple_size&lt;T&gt;::value</code> | <code>cute::append 当 (is_tuple&lt;T&gt;::value) / (N == tuple_size&lt;T&gt;::value)</code> <br> <code>cute::prepend 当 (is_tuple&lt;T&gt;::value) / (N == tuple_size&lt;T&gt;::value)</code> |
| <a id="decision-af497c22030d"></a><code>NUM_THREADS/32 == BLOCK_SIZE_M</code> | <code>smxx::decode::flash_fwd_mla_combine_kernel</code> |
| <a id="decision-69e84b9f6a6c"></a><code>NUM_WARPS == 4</code> | <code>flashinfer::mamba::checkpointing::load_state_cta</code> |
| <a id="decision-3502a17072b3"></a><code>NumEpilogWarps == 4</code> | <code>TGV::gqa::EPILOG_warp 当 (work_tile_info.is_valid())</code> |
| <a id="decision-6ae82cf72f45"></a><code>NumWarpGroups == 2 &#124;&#124; NumWarpGroups == 3</code> | <code>cutlass::gemm::kernel::GemmGather</code> |
| <a id="decision-8512d696b351"></a><code>R &gt;= 3</code> | <code>hpc::retile_fragment</code> |
| <a id="decision-19c3776a9737"></a><code>Rank &gt; 1</code> | <code>example::make_stride_tuple</code> |
| <a id="decision-188941ced2fd"></a><code>Sparsity == iter_value_t&lt;Iterator&gt;::sparsity</code> | <code>cute::sparse_ptr</code> |
| <a id="decision-8ff1341c3c46"></a><code>THREADS == 32 &#124;&#124; THREADS == 16 &#124;&#124; THREADS == 8 &#124;&#124; THREADS == 4</code> | <code>FLASH_NAMESPACE::Allreduce</code> <br> <code>flash::Allreduce</code> <br> <code>flashinfer::Allreduce</code> |
| <a id="decision-56b9446543d7"></a><code>WarpCount::kM * WarpCount::kN * WarpCount::kK == kNumWarpsPerBlock</code> | <code>MM1</code> |
| <a id="decision-ec2223caf80d"></a><code>abs(num_shft) &gt;= num_bits</code> | <code>cute::Swizzle</code> |
| <a id="decision-2ea724c45dc5"></a><code>congruent(select&lt;0,1&gt;(shape_MNK), dC)</code> | <code>gemm_device</code> |
| <a id="decision-882d77c1226a"></a><code>congruent(select&lt;0,2&gt;(shape_MNK), dA)</code> | <code>gemm_device</code> |
| <a id="decision-d82782e109b9"></a><code>congruent(select&lt;1,2&gt;(shape_MNK), dB)</code> | <code>gemm_device</code> |
| <a id="decision-d076d0b28065"></a><code>cute::cosize_v&lt;decltype(sK_paged_layout)&gt; == cute::cosize_v&lt;decltype(sK_layout)&gt;</code> | <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-74ca23a2723e"></a><code>cute::cosize_v&lt;decltype(sV_paged_layout)&gt; == cute::cosize_v&lt;decltype(sV_layout)&gt;</code> | <code>TGV::gqa_paged::gqa_paged_host</code> |
| <a id="decision-d580a761adef"></a><code>cute::rank(BatModeStridesA{}) == cute::rank(BatModeStridesC{})</code> | <code>main</code> |
| <a id="decision-3745f5e797eb"></a><code>cute::rank(BatModeStridesB{}) == cute::rank(BatModeStridesC{})</code> | <code>main</code> |
| <a id="decision-8c78774bed9a"></a><code>cute::rank(ColModeStridesB{}) == cute::rank(RowModeStridesC{})</code> | <code>main</code> |
| <a id="decision-80791955f787"></a><code>cute::rank(ProblemShape{}) == 3 or cute::rank(ProblemShape{}) == 4</code> | <code>cutlass::gemm::kernel::GemmGather</code> |
| <a id="decision-bcffbef1b0bf"></a><code>cute::rank(RedModeStridesA{}) == cute::rank(RedModeStridesB{})</code> | <code>main</code> |
| <a id="decision-45659591fd24"></a><code>cute::rank(RowModeStridesA{}) == cute::rank(RowModeStridesC{})</code> | <code>main</code> |
| <a id="decision-a9591bdb5fe1"></a><code>cute::rank(Shape{}) == 3</code> | <code>example::make_original_layout</code> <br> <code>example::make_permute_layout</code> |
| <a id="decision-9c4df2ab0b33"></a><code>cute::rank(StrideA{}) == 3</code> | <code>cutlass::gemm::kernel::GemmGather::operator</code> |
| <a id="decision-c440def7bca9"></a><code>cute::rank(StrideB{}) == 3</code> | <code>cutlass::gemm::kernel::GemmGather::operator</code> |
| <a id="decision-0e3acd6e5e71"></a><code>cute::rank(StrideC{}) == 3</code> | <code>cutlass::gemm::kernel::GemmGather::operator</code> |
| <a id="decision-a81b343fad8b"></a><code>cute::rank(StrideD{}) == 3</code> | <code>cutlass::gemm::kernel::GemmGather::operator</code> |
| <a id="decision-ee52a8e05097"></a><code>cute::rank(tSR_DeltaA) == Int&lt;3&gt;{}</code> | <code>cutlass::ssd::collective::SsdMainloopTmaWarpSpecialized::pre_inter_1</code> |
| <a id="decision-0901a9445d95"></a><code>cute::rank(typename EpilogueParams::LayoutC{}) == 3</code> | <code>cutlass::reference::host::gett_epilogue</code> |
| <a id="decision-c92e90abb340"></a><code>cute::rank(typename EpilogueParams::LayoutC{}) == cute::rank(typename EpilogueParams::LayoutD{})</code> | <code>cutlass::reference::host::Gemm3x</code> |
| <a id="decision-477313f23805"></a><code>cute::rank(typename EpilogueParams::LayoutD{}) == 3</code> | <code>cutlass::reference::host::gett_epilogue</code> |
| <a id="decision-5caff798b381"></a><code>cute::rank(typename MainloopParams::LayoutA{}) == 3</code> | <code>cutlass::reference::host::Gemm3x</code> <br> <code>cutlass::reference::host::gett_mainloop</code> |
| <a id="decision-fc3a7ae517d6"></a><code>cute::rank(typename MainloopParams::LayoutA{}) == cute::rank(typename EpilogueParams::LayoutC{})</code> | <code>cutlass::reference::host::Gemm3x</code> |
| <a id="decision-c9d83bb96790"></a><code>cute::rank(typename MainloopParams::LayoutA{}) == cute::rank(typename MainloopParams::LayoutB{})</code> | <code>cutlass::reference::host::Gemm3x</code> |
| <a id="decision-1f0a13776310"></a><code>cute::rank(typename MainloopParams::LayoutB{}) == 3</code> | <code>cutlass::reference::host::gett_mainloop</code> |
| <a id="decision-348e3a8aa890"></a><code>cute::rank&lt;0&gt;(tSR_DeltaA) == Int&lt;3&gt;{}</code> | <code>cutlass::ssd::collective::SsdMainloopTmaWarpSpecialized::pre_inter_1</code> |
| <a id="decision-fd8a720ee9e8"></a><code>cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0</code> | <code>flash::Mask::apply 当 (!Causal_mask &amp;&amp; !Local_mask) / (!SwapAB)</code> <br> <code>flash::PackGQAManager::store_LSE</code> <br> <code>flash::PackGQAManager::store_O_direct</code> |
| <a id="decision-a47904a6eb36"></a><code>decltype(size&lt;0, 0&gt;(frag))::value == 2</code> | <code>flash::permute_Cregs_fp8</code> <br> <code>flash::permute_output_fp8_Vcolmajor</code> |
| <a id="decision-352cfd372e53"></a><code>decltype(size&lt;0, 0&gt;(out))::value == 2</code> | <code>flash::permute_output_fp8</code> |
| <a id="decision-b06e6ba23f2e"></a><code>decltype(size&lt;0, 0&gt;(taccOcO))::value == 2</code> | <code>nvfp4_attention::LSEWriter::write_lse</code> |
| <a id="decision-8c80d220a88d"></a><code>decltype(size&lt;0, 1&gt;(frag))::value == 2</code> | <code>flash::permute_Cregs_fp8</code> <br> <code>flash::permute_output_fp8_Vcolmajor</code> |
| <a id="decision-65e31e7aa14a"></a><code>decltype(size&lt;0, 1&gt;(out))::value == 2</code> | <code>flash::permute_output_fp8</code> |
| <a id="decision-b628bdac2761"></a><code>decltype(size&lt;0, 1&gt;(taccOcO))::value == 2</code> | <code>nvfp4_attention::LSEWriter::write_lse</code> |
| <a id="decision-47976c69b46d"></a><code>decltype(size&lt;0, 2&gt;(frag))::value % 2 == 0</code> | <code>flash::permute_Cregs_fp8</code> |
| <a id="decision-d94b64bf999b"></a><code>decltype(size&lt;0, 2&gt;(out))::value % 2 == 0</code> | <code>flash::permute_output_fp8</code> |
| <a id="decision-c2d4b5bfb4a3"></a><code>decltype(size&lt;0&gt;(acc_o_rowcol))::value == kNRows</code> | <code>FLASH_NAMESPACE::Softmax::normalize_softmax_lse</code> |
| <a id="decision-b8ed49acabf0"></a><code>decltype(size&lt;0&gt;(rCos))::value % 2 == 0</code> | <code>flash::apply_rotary_contiguous</code> <br> <code>flash::apply_rotary_interleaved</code> |
| <a id="decision-f907dbdb2bbb"></a><code>decltype(size&lt;0&gt;(rK))::value == decltype(size&lt;0&gt;(rCos))::value * 2</code> | <code>flash::apply_rotary_interleaved</code> |
| <a id="decision-80a53dc5b555"></a><code>decltype(size&lt;0&gt;(scores))::value == NUM_ROWS_PER_THREAD</code> | <code>flashinfer::OnlineSoftmax::finalize</code> <br> <code>flashinfer::OnlineSoftmax::update</code> |
| <a id="decision-7fa1e91a1cf8"></a><code>decltype(size&lt;0&gt;(tKsK))::value == decltype(size&lt;0&gt;(tRrCos))::value * 2</code> | <code>flash::Rotary::apply_K_interleaved</code> |
| <a id="decision-727fc3cdf0f6"></a><code>decltype(size&lt;0&gt;(tQsQ))::value == decltype(size&lt;0&gt;(tRrCos))::value * 2</code> | <code>flash::Rotary::apply_Q_interleaved</code> |
| <a id="decision-27300aa19395"></a><code>decltype(size&lt;0&gt;(tRrCos))::value % 2 == 0</code> | <code>flash::Rotary::apply_K_interleaved</code> <br> <code>flash::Rotary::apply_Q_interleaved</code> |
| <a id="decision-a901625905d7"></a><code>decltype(size&lt;0&gt;(tRrCosCont))::value % 2 == 0</code> | <code>flash::Rotary::apply_K_contiguous</code> <br> <code>flash::Rotary::apply_Q_contiguous</code> |
| <a id="decision-b7cd40f9131c"></a><code>decltype(size&lt;0&gt;(taccOcO))::value == 4</code> | <code>FLASH_NAMESPACE::compute_attn_1rowblock</code> <br> <code>FLASH_NAMESPACE::compute_attn_1rowblock_splitkv</code> |
| <a id="decision-16fe1c298799"></a><code>decltype(size&lt;0&gt;(taccScS))::value == 4</code> | <code>FLASH_NAMESPACE::compute_dq_dk_dv_1colblock</code> |
| <a id="decision-aa084971be45"></a><code>decltype(size&lt;0&gt;(tensor_))::value == 4</code> | <code>FLASH_NAMESPACE::Mask::apply_mask</code> |
| <a id="decision-e60c77725ce5"></a><code>decltype(size&lt;1&gt;(layout_qk_input) == _1{})::value</code> | <code>cutlass::fmha::collective::FmhaMainloopTma::compute</code> |
| <a id="decision-dbe83f76bb0a"></a><code>decltype(stride&lt;0, 0&gt;(frag))::value == 1</code> | <code>flash::permute_Cregs_fp8</code> <br> <code>flash::permute_output_fp8_Vcolmajor</code> |
| <a id="decision-c61bcf42f83e"></a><code>decltype(stride&lt;0, 0&gt;(out))::value == 1</code> | <code>flash::permute_output_fp8</code> |
| <a id="decision-251e30c6c949"></a><code>dependent_false&lt;SwizzleFn&gt;</code> | <code>pointer_flagged.hpp</code> |
| <a id="decision-235cd05ce72f"></a><code>do_.layout() == o.layout()</code> | <code>FLASH_NAMESPACE::dot_do_o</code> |
| <a id="decision-806076b0d4f2"></a><code>has_single_bit(N)</code> | <code>swizzle.hpp</code> |
| <a id="decision-be705cae3b05"></a><code>is_static&lt;AThreadLayout&gt;::value</code> | <code>gemm_device</code> |
| <a id="decision-26f144f5606b"></a><code>is_static&lt;BThreadLayout&gt;::value</code> | <code>gemm_device</code> |
| <a id="decision-9368ceb73064"></a><code>is_static&lt;CThreadLayout&gt;::value</code> | <code>gemm_device</code> |
| <a id="decision-baff85fcf170"></a><code>is_static&lt;TileSize&gt;::value</code> | <code>example::select_tile_shape</code> |
| <a id="decision-c3cec69e9719"></a><code>kBlockM &lt;= MaxThreadsPerBlock</code> | <code>flash::FlashAttnBwdPreprocess::operator</code> |
| <a id="decision-32ecc06cc1eb"></a><code>kBlockM &lt;= NumMmaThreads</code> | <code>nvfp4_attention::LSEWriter::write_lse_infinity</code> |
| <a id="decision-882f279d81e5"></a><code>kDenominator &gt; 0</code> | <code>hpc::rope::kernels::ceil_div</code> |
| <a id="decision-7b7561a6108c"></a><code>kDimQK % 32 == 0</code> | <code>hpc::stem::kernels::stem_prep_varlen_kv_kernel</code> <br> <code>hpc::stem::kernels::stem_prep_varlen_q_kernel</code> |
| <a id="decision-3c75231d41d6"></a><code>kDimV % 32 == 0</code> | <code>hpc::stem::kernels::stem_prep_varlen_kv_kernel</code> |
| <a id="decision-61e22ac15b09"></a><code>kElemsPerThread == 4</code> | <code>hpc::stem::kernels::stem_prep_varlen_q_kernel</code> |
| <a id="decision-e9e2636ee364"></a><code>kHeadDim % 32 == 0</code> | <code>Flash_bwd_kernel_traits</code> <br> <code>Flash_fwd_kernel_traits</code> <br> <code>nvfp4_attention::Flash_fwd_kernel_traits</code> |
| <a id="decision-5d0c6bfe418a"></a><code>kHeadDimGCD % LoadsPerRow_LB == 0</code> | <code>flash::PagedKVManager</code> |
| <a id="decision-5b772063199d"></a><code>kNLsePerThread * kRowsPerLoadTranspose &lt;= kMaxSplits</code> | <code>FLASH_NAMESPACE::combine_attn_seqk_parallel</code> |
| <a id="decision-be6fd44212bf"></a><code>kNThreads == 128</code> | <code>FLASH_NAMESPACE::combine_attn_seqk_parallel</code> |
| <a id="decision-d9473275cb8b"></a><code>kNWarps % AtomLayoutMSdP == 0</code> | <code>Flash_bwd_kernel_traits</code> |
| <a id="decision-06869cd29e75"></a><code>kNWarps % AtomLayoutMdQ == 0</code> | <code>Flash_bwd_kernel_traits</code> |
| <a id="decision-17e32eaa223e"></a><code>kNWarps % AtomLayoutNdKV == 0</code> | <code>Flash_bwd_kernel_traits</code> |
| <a id="decision-e7080d74bc12"></a><code>kQueriesPerBlock % kNumWarpsPerBlock == 0</code> | <code>FMHAGrouped::operator::iterative_softmax 当 (problem_visitor.next_tile())</code> <br> <code>iterative_softmax 当 iter_key_start &lt; p.num_keys</code> |
| <a id="decision-56e95c06b273"></a><code>kStemBlockSize % kStride == 0</code> | <code>hpc::stem::kernels::stem_prep_varlen_kv_kernel</code> <br> <code>hpc::stem::kernels::stem_prep_varlen_q_kernel</code> |
| <a id="decision-1394334acbb0"></a><code>kVectorSize == ThreadShape::kM</code> | <code>run_fp4_gemv_device</code> |
| <a id="decision-eb96f3065a69"></a><code>not is_sparse_ptr&lt;Iterator&gt;::value</code> | <code>cute::sparse_ptr</code> |
| <a id="decision-460e738caac7"></a><code>num_base &gt;= 0</code> | <code>cute::Swizzle</code> |
| <a id="decision-756664ce334c"></a><code>num_bits &gt;= 0</code> | <code>cute::Swizzle</code> |
| <a id="decision-19fdc1a8bd1f"></a><code>rank(cta_tiler) == Int&lt;3&gt;{}</code> | <code>gemm_device</code> |
| <a id="decision-157a6fc1890f"></a><code>rank(flat_remainder) == Int&lt;0&gt;{}</code> | <code>cute::unflatten</code> |
| <a id="decision-1b6dc5ae26ea"></a><code>rank(layout_a) &lt;= Int&lt;2&gt;{}</code> | <code>cute::print_latex</code> |
| <a id="decision-dd0d6b94e64e"></a><code>rank(layout_tv) == Int&lt;2&gt;{}</code> | <code>cute::print_latex_tv</code> |
| <a id="decision-cd81fd537399"></a><code>rank(rCos) == _1{}</code> | <code>flash::apply_rotary_contiguous</code> <br> <code>flash::apply_rotary_interleaved</code> |
| <a id="decision-d33183fd320f"></a><code>rank(rK) == _1{}</code> | <code>flash::apply_rotary_interleaved</code> |
| <a id="decision-62fd670db78b"></a><code>rank(rK_left) == _1{}</code> | <code>flash::apply_rotary_contiguous</code> |
| <a id="decision-b744446baa8b"></a><code>rank(rK_right) == _1{}</code> | <code>flash::apply_rotary_contiguous</code> |
| <a id="decision-78d31651af5b"></a><code>rank(rSin) == _1{}</code> | <code>flash::apply_rotary_contiguous</code> <br> <code>flash::apply_rotary_interleaved</code> |
| <a id="decision-8c3bb1ed578e"></a><code>rank(sfatensor) &gt;= Int&lt;2&gt;{}</code> | <code>cute::thrfrg_SFA</code> |
| <a id="decision-2554d74e68d6"></a><code>rank(sfbtensor) &gt;= Int&lt;2&gt;{}</code> | <code>cute::thrfrg_SFB</code> |
| <a id="decision-df5a4b4d7588"></a><code>rank(shape_MNK) == Int&lt;3&gt;{}</code> | <code>gemm_device</code> |
| <a id="decision-a4eeed4cb364"></a><code>rank(tKcK) == _3{}</code> | <code>flash::Rotary::apply_K_contiguous</code> |
| <a id="decision-696f4047caca"></a><code>rank(tKsK) == _3{}</code> | <code>flash::Rotary::apply_K_interleaved</code> |
| <a id="decision-a7dec177c2d1"></a><code>rank(tQcQ) == _3{}</code> | <code>flash::Rotary::apply_Q_contiguous</code> |
| <a id="decision-ed588fb109dc"></a><code>rank(tQsQ) == _3{}</code> | <code>flash::Rotary::apply_Q_interleaved</code> |
| <a id="decision-cc74756d1e3f"></a><code>rank(tRrCos) == _3{}</code> | <code>flash::Rotary::apply_K_interleaved</code> <br> <code>flash::Rotary::apply_Q_interleaved</code> |
| <a id="decision-ef777018ac0f"></a><code>rank(tRrCosCont) == _3{}</code> | <code>flash::Rotary::apply_K_contiguous</code> <br> <code>flash::Rotary::apply_Q_contiguous</code> |
| <a id="decision-28569c94a942"></a><code>rank(tRrSin) == _3{}</code> | <code>flash::Rotary::apply_K_interleaved</code> <br> <code>flash::Rotary::apply_Q_interleaved</code> |
| <a id="decision-af1f5711f89b"></a><code>rank(tRrSinCont) == _3{}</code> | <code>flash::Rotary::apply_K_contiguous</code> <br> <code>flash::Rotary::apply_Q_contiguous</code> |
| <a id="decision-d8f5d34933b0"></a><code>shape(tCrA) == shape(tCsA)</code> | <code>gemm_device</code> |
| <a id="decision-51e30277ec12"></a><code>shape(tCrB) == shape(tCsB)</code> | <code>gemm_device</code> |
| <a id="decision-c990801810d1"></a><code>shape(tCrC) == shape(tCgC)</code> | <code>gemm_device</code> |
| <a id="decision-7b67d9a635c8"></a><code>size(FragB{}) == DB_COEFFS_PER_LANE</code> | <code>flashinfer::mamba::checkpointing::compute_dB_scaling</code> |
| <a id="decision-f2c87d18f5dc"></a><code>size(TiledMMA{}) == NumThreads &amp;&amp; size(TiledMMA{}) &lt;= 1024</code> | <code>HgemvConfig</code> |
| <a id="decision-7f8194180951"></a><code>size(TiledMMA{}) == NumThreads &amp;&amp; size(TiledMMA{}) == size(TiledCopyQKVO{})</code> | <code>FlashAttnConfig</code> |
| <a id="decision-ec3e6c617a61"></a><code>size(TiledMmaNM{}) == size(TiledMmaMD{})</code> | <code>cutlass::fmha::collective::FmhaBwdMainloopTmaWarpSpecialized</code> |
| <a id="decision-ae62fa05e4e7"></a><code>size(TiledMmaNM{}) == size(TiledMmaND{})</code> | <code>cutlass::fmha::collective::FmhaBwdMainloopTmaWarpSpecialized</code> |
| <a id="decision-56b753404a3b"></a><code>size(copy_a) == size(mma)</code> | <code>gemm_device</code> |
| <a id="decision-4a4d79097926"></a><code>size(copy_b) == size(mma)</code> | <code>gemm_device</code> |
| <a id="decision-cd4fa407351d"></a><code>size(dst) == size(src)</code> | <code>FLASH_NAMESPACE::quad_allreduce_</code> <br> <code>flash::quad_allreduce_</code> <br> <code>flashinfer::quad_allreduce_</code> |
| <a id="decision-361d5855541a"></a><code>size(lse) == size(taccOcO_row)</code> | <code>FLASH_NAMESPACE::compute_attn_1rowblock</code> <br> <code>FLASH_NAMESPACE::compute_attn_1rowblock_splitkv</code> |
| <a id="decision-8d8dd10cf2c5"></a><code>size(row_max) == size(taccOcO_row)</code> | <code>nvfp4_attention::LSEWriter::write_lse</code> |
| <a id="decision-694fb9a3b3d6"></a><code>size(tA) == size(tB)</code> | <code>gemm_device</code> <br> <code>mat_transpose_cute_col2row_reg</code> <br> <code>mat_transpose_cute_row2col_reg</code> |
| <a id="decision-30d344dcebce"></a><code>size(tC) == size(tA)</code> | <code>gemm_device</code> |
| <a id="decision-afea50c530ea"></a><code>size(tLSErLSE) == size(taccOcO_row)</code> | <code>flash::PackGQAManager::store_LSE</code> |
| <a id="decision-470e5828c303"></a><code>size(tile_copy_a) == size(tile_copy_b)</code> | <code>mat_transpose_cute_row_cvectorized</code> <br> <code>mat_transpose_cute_row_cvectorized_swizzled</code> <br> <code>mat_transpose_cute_row_rvectorized</code> <br> <code>mat_transpose_cute_row_rvectorized_swizzled</code> <br> <code>mat_transpose_cute_row_rvectorized_swizzled_optimized</code> |
| <a id="decision-adf02eacba21"></a><code>size(typename CollectiveMmaQK::TiledMma{}) == size(typename CollectiveMmaPV::TiledMma{})</code> | <code>cutlass::fmha::collective::FmhaMainloopTma</code> <br> <code>cutlass::fmha::collective::FmhaMainloopTmaWarpSpecialized</code> |
| <a id="decision-7e547803b19f"></a><code>size&lt;0&gt;(acc_dp) == size&lt;0&gt;(acc_s)</code> | <code>FLASH_NAMESPACE::compute_dq_dk_dv_1colblock 当 m_block &gt;= m_block_min</code> |
| <a id="decision-77dde84e2f35"></a><code>size&lt;0&gt;(acc_qk_mn) == size&lt;0&gt;(acc_pv_mn)</code> | <code>cutlass::fmha::collective::CollectiveSoftmax::step</code> <br> <code>cutlass::fmha::collective::CollectiveSoftmax::step_interleave_begin</code> |
| <a id="decision-f9f467802530"></a><code>size&lt;0&gt;(cta_tiler) % size&lt;0&gt;(tA) == Int&lt;0&gt;{}</code> | <code>gemm_device</code> |
| <a id="decision-ee631eef5750"></a><code>size&lt;0&gt;(cta_tiler) % size&lt;0&gt;(tC) == Int&lt;0&gt;{}</code> | <code>gemm_device</code> |
| <a id="decision-25e525905dad"></a><code>size&lt;0&gt;(max) == size&lt;0&gt;(tensor)</code> | <code>flashinfer::apply_exp2</code> |
| <a id="decision-d837a991df16"></a><code>size&lt;0&gt;(rCos) == size&lt;0&gt;(rSin)</code> | <code>flash::apply_rotary_contiguous</code> <br> <code>flash::apply_rotary_interleaved</code> |
| <a id="decision-d8833a352f67"></a><code>size&lt;0&gt;(rK_left) == size&lt;0&gt;(rCos)</code> | <code>flash::apply_rotary_contiguous</code> |
| <a id="decision-1690a95ca5c0"></a><code>size&lt;0&gt;(rK_left) == size&lt;0&gt;(rK_right)</code> | <code>flash::apply_rotary_contiguous</code> |
| <a id="decision-3dbad03f73b4"></a><code>size&lt;0&gt;(summary) == size&lt;0&gt;(tensor)</code> | <code>FLASH_NAMESPACE::thread_reduce_</code> <br> <code>flash::thread_reduce_</code> <br> <code>flashinfer::thread_reduce_</code> |
| <a id="decision-6cdb03f0801f"></a><code>size&lt;0&gt;(tAgA) == size&lt;0&gt;(tAsA)</code> | <code>gemm_device</code> |
| <a id="decision-2533dbccebe5"></a><code>size&lt;0&gt;(tBgB) == size&lt;0&gt;(tBsB)</code> | <code>gemm_device</code> |
| <a id="decision-31dc8a0f9fda"></a><code>size&lt;0&gt;(tCrC) == size&lt;0&gt;(tCgC)</code> | <code>gemm_device</code> |
| <a id="decision-bc139be6eaaa"></a><code>size&lt;0&gt;(tCrC) == size&lt;0&gt;(tCsA)</code> | <code>gemm_device</code> |
| <a id="decision-f2c1fcd91b7a"></a><code>size&lt;0&gt;(tKcK) == size&lt;0&gt;(tRrCosCont)</code> | <code>flash::Rotary::apply_K_contiguous</code> |
| <a id="decision-25c8fbe1c39f"></a><code>size&lt;0&gt;(tQcQ) == size&lt;0&gt;(tRrCosCont)</code> | <code>flash::Rotary::apply_Q_contiguous</code> |
| <a id="decision-73f9c858d58a"></a><code>size&lt;0&gt;(tRrCos) == size&lt;0&gt;(tRrSin)</code> | <code>flash::Rotary::apply_K_interleaved</code> <br> <code>flash::Rotary::apply_Q_interleaved</code> |
| <a id="decision-dc1c6d7f3d18"></a><code>size&lt;0&gt;(tRrCosCont) == size&lt;0&gt;(tRrSinCont)</code> | <code>flash::Rotary::apply_K_contiguous</code> <br> <code>flash::Rotary::apply_Q_contiguous</code> |
| <a id="decision-492fb30d5796"></a><code>size&lt;0&gt;(tensor) == size&lt;0&gt;(idx_rowcol)</code> | <code>FLASH_NAMESPACE::apply_mask_causal_w_idx</code> |
| <a id="decision-55d2467fd81f"></a><code>size&lt;1&gt;(acc_dp) == size&lt;1&gt;(acc_s)</code> | <code>FLASH_NAMESPACE::compute_dq_dk_dv_1colblock 当 m_block &gt;= m_block_min</code> |
| <a id="decision-d95d04dd94a4"></a><code>size&lt;1&gt;(cta_tiler) % size&lt;0&gt;(tB) == Int&lt;0&gt;{}</code> | <code>gemm_device</code> |
| <a id="decision-2fbedb52368c"></a><code>size&lt;1&gt;(cta_tiler) % size&lt;1&gt;(tC) == Int&lt;0&gt;{}</code> | <code>gemm_device</code> |
| <a id="decision-c28ef7489c1d"></a><code>size&lt;1&gt;(tAgA) == size&lt;1&gt;(tArA)</code> | <code>gemm_device</code> |
| <a id="decision-2b2f209388d8"></a><code>size&lt;1&gt;(tAgA) == size&lt;1&gt;(tAsA)</code> | <code>gemm_device</code> |
| <a id="decision-bd054b24cce9"></a><code>size&lt;1&gt;(tBgB) == size&lt;1&gt;(tBrB)</code> | <code>gemm_device</code> |
| <a id="decision-2e8474afb674"></a><code>size&lt;1&gt;(tBgB) == size&lt;1&gt;(tBsB)</code> | <code>gemm_device</code> |
| <a id="decision-96c08dc6f60c"></a><code>size&lt;1&gt;(tCgC) == size&lt;1&gt;(tCsA)</code> | <code>gemm_device</code> |
| <a id="decision-9443a23e5653"></a><code>size&lt;1&gt;(tCrC) == size&lt;0&gt;(tCsB)</code> | <code>gemm_device</code> |
| <a id="decision-5e9c3b4bd21c"></a><code>size&lt;1&gt;(tCrC) == size&lt;1&gt;(tCgC)</code> | <code>gemm_device</code> |
| <a id="decision-efc14753cadd"></a><code>size&lt;1&gt;(tCsA) == size&lt;1&gt;(tCsB)</code> | <code>gemm_device</code> |
| <a id="decision-48e6123e888b"></a><code>size&lt;1&gt;(tKcK) == size&lt;1&gt;(tRrCosCont)</code> | <code>flash::Rotary::apply_K_contiguous</code> |
| <a id="decision-4edf78cc69bc"></a><code>size&lt;1&gt;(tKcK) == size&lt;1&gt;(tRrSinCont)</code> | <code>flash::Rotary::apply_K_contiguous</code> |
| <a id="decision-0e404d222d18"></a><code>size&lt;1&gt;(tKsK) == size&lt;1&gt;(tRrCos)</code> | <code>flash::Rotary::apply_K_interleaved</code> |
| <a id="decision-14129a124336"></a><code>size&lt;1&gt;(tKsK) == size&lt;1&gt;(tRrSin)</code> | <code>flash::Rotary::apply_K_interleaved</code> |
| <a id="decision-51c402c0bbd3"></a><code>size&lt;1&gt;(tQcQ) == size&lt;1&gt;(tRrCosCont)</code> | <code>flash::Rotary::apply_Q_contiguous</code> |
| <a id="decision-c44351cd5318"></a><code>size&lt;1&gt;(tQcQ) == size&lt;1&gt;(tRrSinCont)</code> | <code>flash::Rotary::apply_Q_contiguous</code> |
| <a id="decision-78f078334105"></a><code>size&lt;1&gt;(tQsQ) == size&lt;1&gt;(tRrCos)</code> | <code>flash::Rotary::apply_Q_interleaved</code> |
| <a id="decision-29143f68b3ee"></a><code>size&lt;1&gt;(tQsQ) == size&lt;1&gt;(tRrSin)</code> | <code>flash::Rotary::apply_Q_interleaved</code> |
| <a id="decision-35c2373622c7"></a><code>size&lt;1&gt;(tdPsV) == size&lt;1&gt;(tdPrV_copy_view)</code> | <code>FLASH_NAMESPACE::compute_dq_dk_dv_1colblock 当 (Kernel_traits::Is_V_in_regs)</code> |
| <a id="decision-b5e02a2d6ebd"></a><code>size&lt;1&gt;(tensor) == size&lt;1&gt;(idx_rowcol)</code> | <code>FLASH_NAMESPACE::apply_mask_causal_w_idx</code> |
| <a id="decision-661df8bd4fba"></a><code>size&lt;2&gt;(acc_dp) == size&lt;2&gt;(acc_s)</code> | <code>FLASH_NAMESPACE::compute_dq_dk_dv_1colblock 当 m_block &gt;= m_block_min</code> |
| <a id="decision-7885b50dda5f"></a><code>size&lt;2&gt;(cta_tiler) % size&lt;1&gt;(tA) == Int&lt;0&gt;{}</code> | <code>gemm_device</code> |
| <a id="decision-b6f58fcd3bbf"></a><code>size&lt;2&gt;(cta_tiler) % size&lt;1&gt;(tB) == Int&lt;0&gt;{}</code> | <code>gemm_device</code> |
| <a id="decision-ceded1900095"></a><code>size&lt;2&gt;(tAgA) == size&lt;2&gt;(tArA)</code> | <code>gemm_device</code> |
| <a id="decision-359b99c7cf4d"></a><code>size&lt;2&gt;(tAgA) == size&lt;2&gt;(tAsA)</code> | <code>gemm_device</code> |
| <a id="decision-6a6197c0d311"></a><code>size&lt;2&gt;(tBgB) == size&lt;2&gt;(tBrB)</code> | <code>gemm_device</code> |
| <a id="decision-c739faae8e64"></a><code>size&lt;2&gt;(tBgB) == size&lt;2&gt;(tBsB)</code> | <code>gemm_device</code> |
| <a id="decision-26ae59cec463"></a><code>size&lt;2&gt;(tCgC) == size&lt;1&gt;(tCsB)</code> | <code>gemm_device</code> |
| <a id="decision-5f9d49a00712"></a><code>size&lt;2&gt;(tCsA) == size&lt;2&gt;(tCsB)</code> | <code>gemm_device</code> |
| <a id="decision-0bd07fd22c1c"></a><code>size&lt;2&gt;(tKcK) == size&lt;2&gt;(tRrCosCont)</code> | <code>flash::Rotary::apply_K_contiguous</code> |
| <a id="decision-19fbc5b4bc06"></a><code>size&lt;2&gt;(tKcK) == size&lt;2&gt;(tRrSinCont)</code> | <code>flash::Rotary::apply_K_contiguous</code> |
| <a id="decision-72ccc85267cb"></a><code>size&lt;2&gt;(tKsK) == size&lt;2&gt;(tRrCos)</code> | <code>flash::Rotary::apply_K_interleaved</code> |
| <a id="decision-983a04cee126"></a><code>size&lt;2&gt;(tKsK) == size&lt;2&gt;(tRrSin)</code> | <code>flash::Rotary::apply_K_interleaved</code> |
| <a id="decision-fa84d01d4e4d"></a><code>size&lt;2&gt;(tQcQ) == size&lt;2&gt;(tRrCosCont)</code> | <code>flash::Rotary::apply_Q_contiguous</code> |
| <a id="decision-8c7ea4bc89bd"></a><code>size&lt;2&gt;(tQcQ) == size&lt;2&gt;(tRrSinCont)</code> | <code>flash::Rotary::apply_Q_contiguous</code> |
| <a id="decision-7f078e0ce17d"></a><code>size&lt;2&gt;(tQsQ) == size&lt;2&gt;(tRrCos)</code> | <code>flash::Rotary::apply_Q_interleaved</code> |
| <a id="decision-5a2f13ad7eea"></a><code>size&lt;2&gt;(tQsQ) == size&lt;2&gt;(tRrSin)</code> | <code>flash::Rotary::apply_Q_interleaved</code> |
| <a id="decision-501ef55f7669"></a><code>threadIdx.x</code> | <code>index_remat.h</code> |
| <a id="decision-ba28d2bc5cfb"></a><code>threadIdx.y</code> | <code>index_remat.h</code> |
| <a id="decision-393df943e025"></a><code>threadIdx.z</code> | <code>index_remat.h</code> |
| <a id="decision-f1153f4bda36"></a><code>tiled_mma.get_layoutA_TV() == tiled_mma.get_layoutC_TV()</code> | <code>flash_attn_cute_kernel 当 blkKVIdx &lt; size&lt;2&gt;(gK)</code> |
| <a id="decision-197af95e1f99"></a><code>tuple_size&lt;A&gt;::value == tuple_size&lt;B&gt;::value</code> | <code>cute::detail::lift_dice 当 (is_tuple&lt;A&gt;::value)</code> <br> <code>cute::detail::lift_slice 当 (is_tuple&lt;A&gt;::value)</code> <br> <code>cute::dice 当 (is_tuple&lt;A&gt;::value)</code> <br> <code>cute::slice 当 (is_tuple&lt;A&gt;::value)</code> |
| <a id="decision-53eeb50d30af"></a><code>tuple_size&lt;IntTupleA&gt;::value == tuple_size&lt;IntTupleB&gt;::value</code> | <code>cute::inner_product 当 (is_tuple&lt;IntTupleA&gt;::value &amp;&amp; is_tuple&lt;IntTupleB&gt;::value)</code> |
| <a id="decision-0e6abbba31a1"></a><code>tuple_size&lt;IntTupleA&gt;::value &gt;= tuple_size&lt;IntTupleB&gt;::value</code> | <code>cute::ceil_div 当 (is_tuple&lt;IntTupleA&gt;::value &amp;&amp; is_tuple&lt;IntTupleB&gt;::value)</code> <br> <code>cute::ceil_div 当 (is_tuple&lt;IntTupleA&gt;::value) / (is_tuple&lt;IntTupleB&gt;::value)</code> |
| <a id="decision-f70223ca241e"></a><code>tuple_size&lt;T0&gt;::value == tuple_size&lt;T1&gt;::value</code> | <code>cute::transform 当 (is_tuple&lt;T0&gt;::value)</code> |
| <a id="decision-7e04ab8d0975"></a><code>tuple_size&lt;T0&gt;::value == tuple_size&lt;T2&gt;::value</code> | <code>cute::transform 当 (is_tuple&lt;T0&gt;::value)</code> |
| <a id="decision-01fbe82b9363"></a><code>tuple_size&lt;T&gt;::value == 2</code> | <code>cute::zip2_by 当 (is_tuple&lt;TG&gt;::value)</code> |

固定源码示例。[alibi.h L36](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/alibi.h#L36) · [flash_bwd_kernel.h L404](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/flash_bwd_kernel.h#L404)

<a id="decide-values"></a>

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-971e4a17ee7e"></a><code>(__CUDACC_VER_MAJOR__ &lt; 11) &#124;&#124; (__CUDA_ARCH__ &lt; 750)</code> | <code>#if (__CUDACC_VER_MAJOR__ &lt; 11) &#124;&#124; (__CUDA_ARCH__ &lt; 750) → float const exp_val = -1.f * fabs(2 * x)</code> |
| <a id="decision-e97acd7ede1a"></a><code>AccumType = float</code> | <code>using AccumType = float → 显式类型/枚举或初值</code> |
| <a id="decision-0da6b1886512"></a><code>WeightOnlyQuantOp</code> | <code>enum class WeightOnlyQuantOp { UNDEFINED, PER_COLUMN_SCALE_ONLY, FINEGRAINED_SCALE_ONLY, FINEGRAINED_SCALE_AND_ZEROS } → 显式类型/枚举或初值</code> |
| <a id="decision-b8613b4bc372"></a><code>cuuint64_t</code> | <code>using cuuint64_t = unsigned long long → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-ab4cf4197a9b"></a><code>int16_t</code> | <code>using int16_t = signed short → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-d5c12930dbef"></a><code>int32_t</code> | <code>using int32_t = signed int → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-a082fa120225"></a><code>int4_group_size = 128</code> | <code>constexpr int int4_group_size = 128 → 显式类型/枚举或初值</code> |
| <a id="decision-16bfd42bfa85"></a><code>int64_t</code> | <code>using int64_t = signed long long → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-a9a86208e7ca"></a><code>int8_t</code> | <code>using int8_t = signed char → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-83f4e472c488"></a><code>kNumBankGroupBytes = 16</code> | <code>constexpr uint32_t kNumBankGroupBytes = 16 → (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)；显式类型/枚举或初值</code> <br> <code>constexpr uint32_t kNumBankGroupBytes = 16 → 显式类型/枚举或初值</code> |
| <a id="decision-61126b25562b"></a><code>kNumChunkSlots = 3</code> | <code>constexpr uint32_t kNumChunkSlots = 3 → (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)；显式类型/枚举或初值</code> |
| <a id="decision-553be473f034"></a><code>kSwizzleAMode = 128</code> | <code>constexpr uint32_t kSwizzleAMode = 128 → (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)；显式类型/枚举或初值</code> |
| <a id="decision-21b4a3dc44a6"></a><code>kSwizzleBMode = 128</code> | <code>constexpr uint32_t kSwizzleBMode = 128 → (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)；显式类型/枚举或初值</code> |
| <a id="decision-a7d9de1dd14d"></a><code>kSwizzleCDMode = 128</code> | <code>constexpr uint32_t kSwizzleCDMode = 128 → (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) or defined(__CLION_IDE__)；显式类型/枚举或初值</code> |
| <a id="decision-58e13028bf1f"></a><code>uint16_t</code> | <code>using uint16_t = unsigned short → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-b6df1003942c"></a><code>uint32_t</code> | <code>using uint32_t = unsigned int → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-7a3549e72aae"></a><code>uint64_t</code> | <code>using uint64_t = unsigned long long → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-85d5a46dec1f"></a><code>uint8_t</code> | <code>using uint8_t = unsigned char → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |

固定源码示例。[sm100_store_cd.cuh L30](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/epilogue/sm100_store_cd.cuh#L30) · [sm100_bf16_mega_moe.cuh L1110](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/impls/sm100_bf16_mega_moe.cuh#L1110)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-657ad89e7ea6"></a><code>(defined(CUTLASS_ENABLE_GDC_FOR_SM90) &amp;&amp; __CUDACC_VER_MAJOR__ &gt;= 12 &amp;&amp; \</code> | <code>#if (defined(CUTLASS_ENABLE_GDC_FOR_SM90) &amp;&amp; __CUDACC_VER_MAJOR__ &gt;= 12 &amp;&amp; \ → !defined(CUTLASS_GDC_ENABLED)；defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ &gt;= 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL))</code> |
| <a id="decision-81fcc47797e7"></a><code>SM120_DEFAULT_NUM_SMS</code> | <code>#ifndef SM120_DEFAULT_NUM_SMS → #define SM120_DEFAULT_NUM_SMS 188</code> |

固定源码示例。[scheduler.cuh L43](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/cute_sm120_mxfp8_groupwise/sm120_blockscaled/scheduler.cuh#L43) · [grid_dependency_control.h L30](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/arch/grid_dependency_control.h#L30)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-71ae587c571f"></a><code>defined(__CUDA_ARCH__) or defined(__CLION_IDE__)</code> | <code>#if defined(__CUDA_ARCH__) or defined(__CLION_IDE__) → template &lt;typename ptr_t = void*&gt;</code> |
| <a id="decision-a05da2cfcb04"></a><code>false_type</code> | <code>using false_type = integral_constant&lt;bool, false&gt; → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-7aefe8dd4982"></a><code>kMaxAlgorithms = 100</code> | <code>static constexpr int kMaxAlgorithms = 100 → 显式类型/枚举或初值</code> |
| <a id="decision-a9dd312d8ee0"></a><code>kMaxFp8Algorithms = 100</code> | <code>static constexpr int kMaxFp8Algorithms = 100 → 显式类型/枚举或初值</code> |
| <a id="decision-cacaeba6e892"></a><code>mxfp4_group_size = 32</code> | <code>constexpr int mxfp4_group_size = 32 → 显式类型/枚举或初值</code> |
| <a id="decision-6e49cf99857b"></a><code>true_type</code> | <code>using true_type = integral_constant&lt;bool, true&gt; → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-36ba5df2088b"></a><code>type</code> | <code>using type = integral_constant → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |
| <a id="decision-02a9d8826ca8"></a><code>value_type</code> | <code>using value_type = T → defined(NVRTC_JIT_COMPILATION)；显式类型/枚举或初值</code> |

固定源码示例。[sym_buffer.cuh L27](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/layout/sym_buffer.cuh#L27) · [mixed_input_utils.hpp L37](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/detail/collective/mixed_input_utils.hpp#L37)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-30f7735f2704"></a><code>kNumUTCCPAlignedElems = 128</code> | <code>static constexpr uint32_t kNumUTCCPAlignedElems = 128 → 显式类型/枚举或初值</code> <br> <code>static constexpr uint32_t kNumUTCCPAlignedElems = 128; → 128（kNumUTCCPAlignedElems） → 该 constexpr 将 kNumUTCCPAlignedElems 绑定到 128，单位和消费者仍沿本特化。</code> |

固定源码示例。[sm100_mqa_logits.cuh L84](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh#L84) · [mqa_logits.cuh L19](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/layout/mqa_logits.cuh#L19)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-37cdbef14a28"></a><code>ELEM_PER_THREAD == 8</code> | <code>ELEM_PER_THREAD == 8 → 编译断言须为真</code> |

固定源码示例。[cutlass_fused_moe_kernels.cuh L1524](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh#L1524)
