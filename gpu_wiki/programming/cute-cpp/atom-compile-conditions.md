# MMA 与 Copy Atom 的源操作数条件

copy 或 MMA atom 只接受规定的空间、类型、位宽和参与者。

若接口要求源与目的 value_type 相同，half 和 BF16 同为 16-bit 仍应失败。要换类型需显式转换。 [cooperative_copy 两端](partition-and-stage-checks.md#cooperative-copy)

[编译问题入口](../cute-cpp/diagnosing-instantiation-errors.md) · [GPU Wiki](../../README.md#by-problem)

<a id="decide-operations"></a>

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-bb1ac7ef626e"></a><code>make_tma_atom</code> | <code>原函数入口 → 原函数入口</code> |

固定源码示例。[tgv_gemm.cuh L1227-L1234](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/gemm/tgv_gemm.cuh#L1227-L1234) · [tgv_gemm.cuh L1240-L1247](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/gemm/tgv_gemm.cuh#L1240-L1247)

<a id="decide-predicates"></a>

### 元素类型、数值与转换

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-f179bcd0a113"></a><code>DimM &gt; 0</code> | <code>cutlass::communication::collective::CollectiveAllReduceMulticastWarpSpecialized::make_AR_tiled_copy 当 (is_m_major)</code> |
| <a id="decision-55e91c2ae779"></a><code>DimN &gt; 0</code> | <code>cutlass::communication::collective::CollectiveAllReduceMulticastWarpSpecialized::make_AR_tiled_copy 当 (is_m_major)</code> |
| <a id="decision-f2a147b11cc0"></a><code>ThreadCount % DimM == 0</code> | <code>cutlass::communication::collective::CollectiveAllReduceMulticastWarpSpecialized::make_AR_tiled_copy 当 (is_m_major)</code> |
| <a id="decision-9c441f6e0702"></a><code>ThreadCount % DimN == 0</code> | <code>cutlass::communication::collective::CollectiveAllReduceMulticastWarpSpecialized::make_AR_tiled_copy 当 (is_m_major)</code> |
| <a id="decision-197586b1aedc"></a><code>cute::is_same&lt;SrcType, DstType&gt;::value</code> | <code>cute::copy</code> |
| <a id="decision-12e2d28fab4c"></a><code>cute::is_same_v&lt;ShapeType, cutlass::FastDivmod&gt; &#124;&#124; cute::is_integral&lt;ShapeType&gt;::value</code> | <code>cute::UMMA::make_column_zero_mask</code> |
| <a id="decision-c616f8120c99"></a><code>is_same&lt;ValTypeA, typename remove_cvref_t&lt;ATensor&gt;::value_type&gt;::value</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_A 当 (has_dereference&lt;FrgTypeA&gt;::value)</code> |
| <a id="decision-a546e7735240"></a><code>is_same&lt;ValTypeB, typename remove_cvref_t&lt;BTensor&gt;::value_type&gt;::value</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_B 当 (has_dereference&lt;FrgTypeB&gt;::value)</code> |
| <a id="decision-4c6866a68b82"></a><code>is_same&lt;uint128_t, typename Engine::value_type&gt;::value</code> | <code>cute::UMMA::layout_type</code> |

固定源码示例。[copy.hpp L381-L381](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/algorithm/copy.hpp#L381-L381) · [mma_sm100_desc.hpp L293-L293](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm100_desc.hpp#L293-L293)

### 调度、目标与后端

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-6eaefe95f3ba"></a><code>((VS == 32) &amp; (is_same_v&lt;a_type, cutlass::float_e2m1_t&gt; &amp;&amp; is_same_v&lt;sf_type, cutlass::float_ue8m0_t&gt;)) &#124;&#124; (VS == 16)</code> | <code>cute::SM103::SM103_MXF4_ULTRA_2x1SM_SS_VS</code> <br> <code>cute::SM103::SM103_MXF4_ULTRA_SS_VS</code> |
| <a id="decision-1b057022f4ff"></a><code>((b_major == UMMA::Major::K) &amp;&amp; ((N % 16 == 0) &amp;&amp; (16 &lt;= N) &amp;&amp; (N &lt;= 256))) &#124;&#124; ((b_major == UMMA::Major::MN) &amp;&amp; ((N % 32 == 0) &amp;&amp; (32 &lt;= N) &amp;&amp; (N &lt;= 256)))</code> | <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_2x1SM_SS, a_type, b_type, c_type, cute::C, cute::C, cute::integral_constant&lt;UMMA::Major, a_</code> <br> <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_2x1SM_SS&lt;a_type,b_type,c_type,a_major,b_major,a_neg,b_neg&gt;&gt;</code> |
| <a id="decision-0b049735daf2"></a><code>((b_major == UMMA::Major::K) &amp;&amp; ((N % 8 == 0) &amp;&amp; (8 &lt;= N) &amp;&amp; (N &lt;= 256))) &#124;&#124; ((b_major == UMMA::Major::MN) &amp;&amp; ((N % 16 == 0) &amp;&amp; (16 &lt;= N) &amp;&amp; (N &lt;= 256)))</code> | <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_SS, a_type, b_type, c_type, cute::C, cute::C, cute::integral_constant&lt;UMMA::Major,a_major&gt;</code> <br> <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_SS&lt;a_type,b_type,c_type,a_major,b_major,a_neg,b_neg&gt;&gt;</code> |
| <a id="decision-b00aad35b943"></a><code>(M == 64 &amp;&amp; (N % 8 == 0) &amp;&amp; (8 &lt;= N) &amp;&amp; (N &lt;= 256)) &#124;&#124; (M == 128 &amp;&amp; (N % 16 == 0) &amp;&amp; (16 &lt;= N) &amp;&amp; (N &lt;= 256))</code> | <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_SS, a_type, b_type, c_type, cute::C, cute::C, cute::integral_constant&lt;UMMA::Major,a_major&gt;</code> <br> <code>cute::SM100_MMA_F16BF16_SS</code> <br> <code>cute::SM100_MMA_F16BF16_SS_SCALED</code> <br> <code>cute::SM100_MMA_TF32_SS</code> |
| <a id="decision-5e48c8933583"></a><code>(N % 16 == 0) &amp;&amp; (16 &lt;= N) &amp;&amp; (N &lt;= 256)</code> | <code>cute::SM100_MMA_MXF4NVF4_2x1SM_SS_SPARSE</code> |
| <a id="decision-58892803e9e2"></a><code>(N % 32 == 0) &amp;&amp; (32 &lt;= N) &amp;&amp; (N &lt;= 256)</code> | <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_2x1SM_SS, a_type, b_type, c_type, cute::C, cute::C, cute::integral_constant&lt;UMMA::Major, a_</code> <br> <code>cute::SM100_MMA_F16BF16_2x1SM_SS</code> <br> <code>cute::SM100_MMA_F16BF16_2x1SM_SS_SCALED</code> <br> <code>cute::SM100_MMA_TF32_2x1SM_SS</code> |
| <a id="decision-689382a86240"></a><code>(VS == 16) &#124;&#124; (VS == 32)</code> | <code>cute::SM100_MMA_MXF4_2x1SM_SS</code> <br> <code>cute::SM100_MMA_MXF4_SS</code> |
| <a id="decision-096b3f143d55"></a><code>(VS == 32 &amp;&amp; ((is_same_v&lt;a_type, cutlass::float_e2m1_t&gt; &#124;&#124; is_same_v&lt;a_type, cutlass::type_erased_dynamic_float4_t&gt;) &amp;&amp; (is_same_v&lt;b_type, cutlass::float_e2m1_t&gt; &#124;&#124; is_same_v&lt;b_type, cutlass::type_erased_dynamic_float4_t&gt;)) &amp;&amp; is_same_v&lt;sf_type, cutlass::float_ue8m0_t&gt;) &#124;&#124; (VS == 16)</code> | <code>cute::MMA_Traits&lt;SM100_MMA_MXF4_SS&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;&gt;</code> |
| <a id="decision-c2007d09ec01"></a><code>(VS == 32) &#124;&#124; (VS == 64)</code> | <code>cute::SM100_MMA_MXF4NVF4_2x1SM_SS_SPARSE</code> |
| <a id="decision-6744f5107440"></a><code>(VS == 64 &amp;&amp; ((is_same_v&lt;a_type, cutlass::float_e2m1_t&gt; &#124;&#124; is_same_v&lt;a_type, cutlass::type_erased_dynamic_float4_t&gt;) &amp;&amp; (is_same_v&lt;b_type, cutlass::float_e2m1_t&gt; &#124;&#124; is_same_v&lt;b_type, cutlass::type_erased_dynamic_float4_t&gt;)) &amp;&amp; is_same_v&lt;sf_type, cutlass::float_ue8m0_t&gt;) &#124;&#124; (VS == 32)</code> | <code>cute::MMA_Traits&lt;SM100_MMA_MXF4NVF4_2x1SM_SS_SPARSE&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;, spa</code> <br> <code>cute::MMA_Traits&lt;SM100_MMA_MXF4NVF4_SS_SPARSE&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;, sparse_ar</code> |
| <a id="decision-7e923948dfe4"></a><code>(coalesce(layout(dst)) == coalesce(upcast&lt;sizeof_bits&lt;DstType&gt;::value&gt;(typename Copy_Traits&lt;CopyOp&gt;::ValID{})))</code> | <code>cute::SM100::TMEM::STORE::copy_unpack</code> |
| <a id="decision-62835506821f"></a><code>(coalesce(layout(src)) == coalesce(upcast&lt;sizeof_bits&lt;SrcType&gt;::value&gt;(typename Copy_Traits&lt;CopyOp&gt;::ValID{})))</code> | <code>cute::SM100::TMEM::LOAD::copy_unpack</code> <br> <code>cute::SM100::TMEM::LOAD_STAT::copy_unpack</code> |
| <a id="decision-7c0494275bc6"></a><code>(is_gmem&lt;SrcEngine&gt;::value &amp;&amp; is_smem&lt;DstEngine&gt;::value) &#124;&#124; (is_smem&lt;SrcEngine&gt;::value &amp;&amp; is_gmem&lt;DstEngine&gt;::value)</code> | <code>cute::copy 当 defined(CUTE_COPY_ATOM_TMA_SM90_ENABLED)</code> |
| <a id="decision-0f5519a0699e"></a><code>0 &lt;= B &amp;&amp; B &lt;= 3</code> | <code>cute::SM90::GMMA::layout_type</code> |
| <a id="decision-5156e0452c1c"></a><code>BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_INTER_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::sm100_smem_selector 当 (major == cute::UMMA::Major::MN) / (major == cute::UMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-291b01488362"></a><code>BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::sm100_smem_selector_sparse 当 (major == cute::UMMA::Major::MN) / (major == cute::UMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(UMMA::Layout_K_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> |
| <a id="decision-1c6ed6895e3a"></a><code>BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::sm100_smem_selector 当 (major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4)) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-343fac3e6bae"></a><code>BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::sm100_smem_selector_sparse 当 (major == cute::UMMA::Major::MN) / ((sizeof(ElementType) == 4 &amp;&amp; (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_32B_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0))) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(UMMA::Layout_MN_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> |
| <a id="decision-7abc5af710fe"></a><code>M == 128 &#124;&#124; M == 256</code> | <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_2x1SM_SS, a_type, b_type, c_type, cute::C, cute::C, cute::integral_constant&lt;UMMA::Major, a_</code> <br> <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_2x1SM_SS&lt;a_type,b_type,c_type,a_major,b_major,a_neg,b_neg&gt;&gt;</code> <br> <code>cute::SM100_MMA_F16BF16_2x1SM_SS</code> <br> <code>cute::SM100_MMA_F16BF16_2x1SM_SS_SCALED</code> <br> <code>cute::SM100_MMA_TF32_2x1SM_SS</code> |
| <a id="decision-5084c02f934c"></a><code>M == 4</code> | <code>cute::SM90::GMMA::layout_type</code> |
| <a id="decision-197959bf6eba"></a><code>M == 64 &#124;&#124; M == 128</code> | <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_SS, a_type, b_type, c_type, cute::C, cute::C, cute::integral_constant&lt;UMMA::Major,a_major&gt;</code> <br> <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_SS&lt;a_type,b_type,c_type,a_major,b_major,a_neg,b_neg&gt;&gt;</code> <br> <code>cute::SM100_MMA_F16BF16_SS</code> <br> <code>cute::SM100_MMA_F16BF16_SS_SCALED</code> <br> <code>cute::SM100_MMA_TF32_SS</code> |
| <a id="decision-aa1fa8fea13c"></a><code>MajorMode != Major::MN &amp;&amp; MajorMode != Major::K</code> | <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN) / (MajorMode == Major::K)</code> |
| <a id="decision-f5c6b7d6bc91"></a><code>NUM_MMA_THREADS == 2 * cutlass::NumThreadsPerWarpGroup &#124;&#124; NUM_MMA_THREADS == 3 * cutlass::NumThreadsPerWarpGroup</code> | <code>flashinfer::WarpScheduler::barrier_arrive</code> <br> <code>flashinfer::WarpScheduler::mma_init</code> |
| <a id="decision-cb4c896a89cd"></a><code>NumMmaWarpGroups == 2 &#124;&#124; NumMmaWarpGroups == 3</code> | <code>flash::CollectiveMainloopFwdSm90::mma_init 当 (UseSchedulerBarrier)</code> <br> <code>flash::CollectiveMainloopFwdSm90::warp_scheduler_barrier_arrive 当 (UseSchedulerBarrier)</code> |
| <a id="decision-ebafab35d6a2"></a><code>S == 3</code> | <code>cute::SM90::GMMA::layout_type</code> |
| <a id="decision-3ae50b8cca9b"></a><code>TLayout::rank == 2</code> | <code>cute::SM90::GMMA::make_gmma_desc</code> |
| <a id="decision-931184ebc7d6"></a><code>a_major == UMMA::Major::K</code> | <code>cute::MMA_Traits&lt;SM100_MMA_TF32_2x1SM_TS_INTERLEAVED_CF32CTF32CTF32CF32_TN&lt;a_major,b_major,a_neg,b_neg,c_sat&gt;&gt;</code> <br> <code>cute::MMA_Traits&lt;SM100_MMA_TF32_TS_INTERLEAVED_CF32CTF32CTF32CF32_TN&lt;a_major,b_major,a_neg,b_neg,c_sat&gt;&gt;</code> <br> <code>cute::SM100_MMA_F16BF16_2x1SM_TS</code> <br> <code>cute::SM100_MMA_F16BF16_2x1SM_TS_SCALED</code> <br> <code>cute::SM100_MMA_F16BF16_TS</code> <br> <code>cute::SM100_MMA_F16BF16_TS_SCALED</code> <br> <code>cute::SM100_MMA_F8F6F4_2x1SM_TS</code> |
| <a id="decision-1a988a5a88f9"></a><code>a_major == UMMA::Major::K</code> | <code>cute::SM100_MMA_F8F6F4_TS</code> <br> <code>cute::SM100_MMA_S8_2x1SM_TS</code> <br> <code>cute::SM100_MMA_S8_TS</code> <br> <code>cute::SM100_MMA_TF32_2x1SM_TS</code> <br> <code>cute::SM100_MMA_TF32_2x1SM_TS_INTERLEAVED_CF32CTF32CTF32CF32_TN</code> <br> <code>cute::SM100_MMA_TF32_2x1SM_TS_SCALED</code> <br> <code>cute::SM100_MMA_TF32_TS</code> |
| <a id="decision-3a645ad56a88"></a><code>a_major == UMMA::Major::K</code> | <code>cute::SM100_MMA_TF32_TS_INTERLEAVED_CF32CTF32CTF32CF32_TN</code> <br> <code>cute::SM100_MMA_TF32_TS_SCALED</code> |
| <a id="decision-c1d22e06a425"></a><code>a_major == UMMA::Major::K &amp;&amp; b_major == UMMA::Major::K</code> | <code>cute::MMA_Traits&lt;SM103::〈x〉&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;&gt;；x 取 SM103_MXF4_ULTRA_2x1SM_SS_VS、SM103_MXF4_ULTRA_SS_VS</code> |
| <a id="decision-e285d36ac64c"></a><code>b_major == UMMA::Major::K</code> | <code>cute::MMA_Traits&lt;SM100_MMA_TF32_2x1SM_TS_INTERLEAVED_CF32CTF32CTF32CF32_TN&lt;a_major,b_major,a_neg,b_neg,c_sat&gt;&gt;</code> <br> <code>cute::MMA_Traits&lt;SM100_MMA_TF32_TS_INTERLEAVED_CF32CTF32CTF32CF32_TN&lt;a_major,b_major,a_neg,b_neg,c_sat&gt;&gt;</code> <br> <code>cute::SM100_MMA_TF32_2x1SM_TS_INTERLEAVED_CF32CTF32CTF32CF32_TN</code> <br> <code>cute::SM100_MMA_TF32_TS_INTERLEAVED_CF32CTF32CTF32CF32_TN</code> |
| <a id="decision-abb1d0782d29"></a><code>cute::is_same&lt;SrcType, DstType&gt;::value</code> | <code>cute::copy 当 defined(CUTE_COPY_ATOM_TMA_SM90_ENABLED)</code> |
| <a id="decision-33199c56791f"></a><code>cute::is_tmem_v&lt;AccEngine&gt;</code> | <code>cutlass::gemm::kernel::detail::PersistentTileSchedulerSm100StreamK::tmem_fixup</code> |
| <a id="decision-58d95443e0b4"></a><code>cute::size&lt;0&gt;(cluster_shape_mnk) % 2 == 0</code> | <code>cutlass::conv::collective::detail::〈x〉 当 (cute::size(atom_thr_id) == 2) / (!IsDynamicCluster)；x 取 sm100_cluster_shape_to_im2col_tma_atom_A、sm100_cluster_shape_to_im2col_tma_atom_B</code> <br> <code>cutlass::gemm::collective::detail::〈x〉 当 (cute::size(atom_thr_id) == 2) / (!IsDynamicCluster)；x 取 sm100_cluster_shape_to_tma_atom_A、sm100_cluster_shape_to_tma_atom_B</code> |
| <a id="decision-6f6ea7545a6e"></a><code>cute::sizeof_bits_v&lt;a_type&gt; == 4 &amp;&amp; cute::sizeof_bits_v&lt;b_type&gt; == 4</code> | <code>cute::MMA_Traits&lt;SM100_MMA_MXF4NVF4_2x1SM_SS_SPARSE&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;, spa</code> <br> <code>cute::MMA_Traits&lt;SM100_MMA_MXF4NVF4_SS_SPARSE&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;, sparse_ar</code> <br> <code>cute::MMA_Traits&lt;〈x〉&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;&gt;；x 取 SM100_MMA_MXF4_2x1SM_SS、SM100_MMA_MXF4_SS</code> |
| <a id="decision-900486552200"></a><code>cute::sizeof_bits_v&lt;ab_vtype&gt; == 16</code> | <code>cute::MMA_Traits&lt;〈x〉&lt;cutlass::complex&lt;ab_vtype&gt;, cutlass::complex&lt;ab_vtype&gt;, float, M, N, a_major, b_major,；x 取 SM100_MMA_F16BF16_SS_SCALED、SM100_MMA_F16BF16_TS_SCALED</code> <br> <code>cute::MMA_Traits&lt;〈x〉&lt;cutlass::complex&lt;ab_vtype&gt;, cutlass::complex&lt;ab_vtype&gt;, float, M, N, a_major, b_；x 取 SM100_MMA_F16BF16_2x1SM_SS_SCALED、SM100_MMA_F16BF16_2x1SM_TS_SCALED</code> |
| <a id="decision-b66c60c349ff"></a><code>cutlass::detail::dependent_false&lt;a_type&gt;</code> | <code>cute::SM120::BLOCKSCALED::SM120_16x8x32_TN_VS</code> <br> <code>cute::SM120::BLOCKSCALED::SM120_16x8x64_TN_VS</code> <br> <code>cute::SM120::BLOCKSCALED::SPARSE::SM120_SPARSE_16x8x128_TN_VS</code> <br> <code>cute::SM120::BLOCKSCALED::SPARSE::SM120_SPARSE_16x8x64_TN_VS</code> <br> <code>cute::SM120::SPARSE::SM120_SPARSE_16x8x64_TN</code> <br> <code>cute::SM120_16x8x32_TN</code> |
| <a id="decision-673dfdc2ae3a"></a><code>dependent_false&lt;CopyOp&gt;</code> | <code>copy_traits_sm100.hpp，(cute::is_same_v&lt;CopyOp, SM100_TMEM_LOAD_16dp256b1x&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_LOAD_16dp256b1x_16b&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_LOAD_16dp128b1x&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_LOAD_16dp128b1x_16b&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_LOAD_16dp64b1x&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_LOAD_16dp64b1x_16b&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_LOAD_16dp32b1x&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_LOAD_16dp32b1x_16b&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_LOAD_32dp32b1x&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_LOAD_32dp32b1x_16b&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_STORE_16dp256b1x&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_STORE_16dp256b1x_16b&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_STORE_16dp128b1x&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_STORE_16dp128b1x_16b&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_STORE_16dp64b1x&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_STORE_16dp64b1x_16b&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_STORE_16dp32b1x&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_STORE_16dp32b1x_16b&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_STORE_32dp32b1x&gt;) / (cute::is_same_v&lt;CopyOp, SM100_TMEM_STORE_32dp32b1x_16b&gt;)</code> |
| <a id="decision-006fb30792fd"></a><code>int32_t(NumBitsPerTMA::value / 8) % 16 == 0</code> | <code>cute::Copy_Traits&lt;SM90_BULK_COPY_G2S,OpArgs...&gt;</code> <br> <code>cute::Copy_Traits&lt;SM90_BULK_COPY_S2G&gt;</code> |
| <a id="decision-8334db6447f7"></a><code>is_congruent&lt;decltype(g_shape), decltype(aux_params_.g_stride_)&gt;::value</code> | <code>cute::Copy_Traits&lt;〈x〉&gt;::get_tma_tensor；x 取 SM100_TMA_2SM_LOAD、SM100_TMA_2SM_LOAD_MULTICAST、SM100_TMA_2SM_LOAD_NOSPLIT、SM100_TMA_LOAD_2D_GATHER4、SM100_TMA_LOAD_MULTICAST_2D_GATHER4、SM100_TMA_STORE_2D_SCATTER4、SM90_TMA_LOAD、SM90_TMA_LOAD_MULTICAST、SM90_TMA_REDUCE_ADD、SM90_TMA_STORE</code> |
| <a id="decision-c2055eda5767"></a><code>is_gmem&lt;EngineA&gt;::value</code> | <code>copy_traits_sm90_im2col.hpp</code> |
| <a id="decision-69947401cfe0"></a><code>is_gmem&lt;SrcEngine&gt;::value</code> | <code>cute::prefetch 当 defined(CUTE_COPY_ATOM_TMA_SM90_ENABLED)</code> |
| <a id="decision-8cd8c93f7905"></a><code>is_gmem&lt;TD&gt;::value</code> | <code>cute::Copy_Traits&lt;SM90_BULK_COPY_S2G&gt;::copy_unpack</code> |
| <a id="decision-af15d005d204"></a><code>is_gmem&lt;TS&gt;::value</code> | <code>cute::Copy_Traits&lt;SM80_CP_ASYNC_CACHEALWAYS_ZFILL&gt;::copy_unpack</code> <br> <code>cute::Copy_Traits&lt;SM80_CP_ASYNC_CACHEGLOBAL_ZFILL&gt;::copy_unpack</code> <br> <code>cute::Copy_Traits&lt;SM90_BULK_COPY_G2S,OpArgs...&gt;::copy_unpack</code> <br> <code>cute::Copy_Traits&lt;SM90_BULK_COPY_G2S::PREFETCH,Args...&gt;::copy_unpack</code> |
| <a id="decision-2f15e64ccb32"></a><code>is_gmem&lt;TensorA&gt;::value</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm70TwoStage, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLa::operator</code> <br> <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm80CpAsync, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_,::operator</code> |
| <a id="decision-39538bb3b4e5"></a><code>is_gmem&lt;TensorB&gt;::value</code> | <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm70TwoStage, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLa::operator</code> <br> <code>cutlass::gemm::collective::CollectiveMma&lt; MainloopSm80CpAsync, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_,::operator</code> |
| <a id="decision-bd83b0eed171"></a><code>is_rmem&lt;TS&gt;::value</code> | <code>copy_traits_sm100.hpp</code> |
| <a id="decision-23b0970f41b2"></a><code>is_rmem_v&lt;TA&gt;</code> | <code>cute::SM120::BLOCKSCALED::SPARSE::mma_unpack</code> <br> <code>cute::SM120::SPARSE::mma_unpack</code> <br> <code>cute::SM90::GMMA::SPARSE::mma_unpack</code> |
| <a id="decision-099aa91598ad"></a><code>is_rmem_v&lt;TB&gt;</code> | <code>cute::SM120::BLOCKSCALED::SPARSE::mma_unpack</code> <br> <code>cute::SM120::SPARSE::mma_unpack</code> <br> <code>cute::SM90::GMMA::SPARSE::mma_unpack</code> |
| <a id="decision-ecaae983b87e"></a><code>is_rmem_v&lt;TC&gt;</code> | <code>cute::SM120::BLOCKSCALED::SPARSE::mma_unpack</code> <br> <code>cute::SM120::SPARSE::mma_unpack</code> <br> <code>cute::SM90::GMMA::SPARSE::mma_unpack</code> |
| <a id="decision-0407335fc669"></a><code>is_rmem_v&lt;TD&gt;</code> | <code>cute::SM120::BLOCKSCALED::SPARSE::mma_unpack</code> <br> <code>cute::SM120::SPARSE::mma_unpack</code> <br> <code>cute::SM90::GMMA::SPARSE::mma_unpack</code> |
| <a id="decision-fdf5f6e37f38"></a><code>is_same&lt;DLayout, CLayout&gt;::value</code> | <code>cute::SM90::GMMA::SPARSE::mma_unpack</code> <br> <code>cute::SM90::GMMA::mma_unpack</code> |
| <a id="decision-30ce8dc06dc3"></a><code>is_same&lt;NewT, uint64_t&gt;::value</code> | <code>cute::SM90::GMMA::recast_ptr</code> |
| <a id="decision-79dbfa249e58"></a><code>is_same&lt;RegTypeD, void&gt;::value</code> | <code>cute::SM90::GMMA::SPARSE::mma_unpack</code> |
| <a id="decision-41ae26ffe389"></a><code>is_same&lt;cute::tuple&lt;OpArgs...&gt;, cute::tuple&lt;uint64_t*&gt;&gt;::value</code> | <code>cute::Copy_Traits&lt;SM90_BULK_COPY_G2S,OpArgs...&gt;::copy_unpack</code> |
| <a id="decision-7561f3edc909"></a><code>is_same&lt;typename TD::value_type, typename TC::value_type&gt;::value</code> | <code>cute::SM90::GMMA::SPARSE::mma_unpack</code> <br> <code>cute::SM90::GMMA::mma_unpack</code> |
| <a id="decision-1e8d3475b497"></a><code>is_same&lt;uint128_t, typename Engine::value_type&gt;::value</code> | <code>cute::SM90::GMMA::layout_type</code> |
| <a id="decision-8ba83c5c88db"></a><code>is_same_v&lt;CopyOp, SM90_TMA_LOAD&gt; &#124;&#124; is_same_v&lt;CopyOp, SM90_TMA_STORE&gt; &#124;&#124; is_same_v&lt;CopyOp, SM100_TMA_2SM_LOAD&gt;</code> | <code>cute::make_tma_copy_C_sm100</code> <br> <code>cute::make_tma_copy_C_sm100 当 !defined(__CUDACC_RTC__)</code> |
| <a id="decision-e9e15c386f19"></a><code>is_same_v&lt;c_type, int32_t&gt;</code> | <code>cute::SM100_MMA_S8_SS</code> <br> <code>cute::SM100_MMA_S8_SS_SPARSE</code> |
| <a id="decision-226fefd708aa"></a><code>is_smem&lt;TD&gt;::value</code> | <code>copy_traits_sm100_tma.hpp</code> |
| <a id="decision-3648d195151e"></a><code>is_smem&lt;TS&gt;::value</code> | <code>copy_traits_sm90_tma.hpp</code> |
| <a id="decision-70dd322a5f72"></a><code>is_sparse&lt;typename TEngine::value_type&gt;::value</code> | <code>cute::MakeTensor&lt;SM90::GMMA::sparse_smem_desc&gt;::operator</code> |
| <a id="decision-fac744584be6"></a><code>is_sparse_ptr&lt;TEngine&gt;::value</code> | <code>cute::MakeTensor&lt;SM90::GMMA::sparse_smem_desc&gt;::operator</code> |
| <a id="decision-9297f55688c0"></a><code>is_static&lt;TmaGmemBasis&gt;::value</code> | <code>copy_traits_sm90_tma.hpp</code> |
| <a id="decision-c6e65b120895"></a><code>is_static&lt;TmaSwizzle&gt;::value</code> | <code>copy_traits_sm90_tma.hpp</code> |
| <a id="decision-fb9e82a2f206"></a><code>is_tmem&lt;TEngine&gt;::value</code> | <code>copy_traits_sm100.hpp</code> |
| <a id="decision-2371a193b0cc"></a><code>is_tmem&lt;TS&gt;::value</code> | <code>copy_traits_sm100.hpp</code> |
| <a id="decision-085c12b8dafd"></a><code>p+64 &lt;= q</code> | <code>sm100::fwd::head128::KernelTemplate::tmem_cols</code> |
| <a id="decision-b0b040649583"></a><code>product_each(shape(slayout)) == product_each(shape(cta_v_map))</code> | <code>copy_traits_sm90_im2col.hpp</code> |
| <a id="decision-350c79417713"></a><code>rank(dsc_coord) == 2</code> | <code>copy_traits_sm100_tma.hpp</code> |
| <a id="decision-497e84d68bb9"></a><code>rank(src_coord) == 2</code> | <code>copy_traits_sm100_tma.hpp</code> |
| <a id="decision-6c4190d6ef12"></a><code>rank&lt;0&gt;(canonical_layout) == Int&lt;2&gt;{}</code> | <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN)</code> <br> <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN) / (MajorMode == Major::K)</code> |
| <a id="decision-2bddc224b538"></a><code>rank&lt;1&gt;(canonical_layout) == Int&lt;2&gt;{}</code> | <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN)</code> <br> <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN) / (MajorMode == Major::K)</code> |
| <a id="decision-7f904b47b381"></a><code>size(SFA) == size&lt;2&gt;(Shape_MNK{})</code> | <code>cute::SM120::BLOCKSCALED::mma_unpack</code> |
| <a id="decision-e5ae4e67b1e3"></a><code>size(SFB) == size&lt;2&gt;(Shape_MNK{})</code> | <code>cute::SM120::BLOCKSCALED::mma_unpack</code> |
| <a id="decision-4a013439cfad"></a><code>size(filter_zeros(rSFA)) == Int&lt;RegNumSFA&gt;{}</code> | <code>cute::SM120::BLOCKSCALED::SPARSE::mma_unpack</code> |
| <a id="decision-5ceaff760400"></a><code>size(filter_zeros(rSFB)) == Int&lt;RegNumSFB&gt;{}</code> | <code>cute::SM120::BLOCKSCALED::SPARSE::mma_unpack</code> |
| <a id="decision-13a286a004fa"></a><code>size(idx) == 4</code> | <code>cute::Copy_Traits&lt;SM100_TMA_LOAD_2D_GATHER4_OP::PREFETCH,Args...&gt;::copy_unpack</code> <br> <code>cute::Copy_Traits&lt;SM100_TMA_STORE_2D_SCATTER4&gt;::copy_unpack</code> |
| <a id="decision-acfd353f4404"></a><code>size(rD) == Int&lt;1&gt;{}</code> | <code>cute::Copy_Traits&lt;SM80_CP_ASYNC_CACHEALWAYS_ZFILL&gt;::copy_unpack</code> <br> <code>cute::Copy_Traits&lt;SM80_CP_ASYNC_CACHEGLOBAL_ZFILL&gt;::copy_unpack</code> |
| <a id="decision-ff0449a83a33"></a><code>size(rD) == Int&lt;RegNumDst&gt;{}</code> | <code>cute::SM100::TMEM::LOAD::copy_unpack</code> <br> <code>cute::SM100::TMEM::LOAD_STAT::copy_unpack</code> |
| <a id="decision-b68496271bda"></a><code>size(rS) == Int&lt;1&gt;{}</code> | <code>cute::Copy_Traits&lt;SM80_CP_ASYNC_CACHEALWAYS_ZFILL&gt;::copy_unpack</code> <br> <code>cute::Copy_Traits&lt;SM80_CP_ASYNC_CACHEGLOBAL_ZFILL&gt;::copy_unpack</code> |
| <a id="decision-fa90c1c038b4"></a><code>size(rS) == Int&lt;RegNumSrc&gt;{}</code> | <code>cute::SM100::TMEM::STORE::copy_unpack</code> |
| <a id="decision-b19dd04892ec"></a><code>size(rSFA) == Int&lt;RegNumSFA&gt;{}</code> | <code>cute::SM120::BLOCKSCALED::mma_unpack</code> |
| <a id="decision-d9f1944ee4da"></a><code>size(rSFB) == Int&lt;RegNumSFB&gt;{}</code> | <code>cute::SM120::BLOCKSCALED::mma_unpack</code> |
| <a id="decision-86967b1f1a06"></a><code>size(slayout) % cosize(cta_t_map) == Int&lt;0&gt;{}</code> | <code>copy_traits_sm90_im2col.hpp</code> |
| <a id="decision-359fcf7b7dc1"></a><code>size&lt;0&gt;(stensor) == size&lt;0&gt;(gtensor)</code> | <code>copy_traits_sm90_tma.hpp</code> |
| <a id="decision-bb4267a8031a"></a><code>size&lt;0&gt;(stensor) == size&lt;0&gt;(tensor)</code> | <code>copy_traits_sm90_tma.hpp</code> |
| <a id="decision-b1dddf136819"></a><code>size&lt;0&gt;(u128_tensor) % Int&lt;8&gt;{} == Int&lt;0&gt;{}</code> | <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN) / (MajorMode == Major::K)</code> |
| <a id="decision-22acd2b6a50a"></a><code>size&lt;1&gt;(u128_tensor) == Int&lt;(256 / cute::sizeof_bits&lt;value_type&gt;::value)&gt;{} &#124;&#124; size&lt;1&gt;(u128_tensor) == Int&lt;(128 / cute::sizeof_bits&lt;value_type&gt;::value)&gt;{} &#124;&#124; size&lt;1&gt;(u128_tensor) == Int&lt;(512 / cute::sizeof_bits&lt;value_type&gt;::value)&gt;{}</code> | <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN)</code> |
| <a id="decision-442a1970d6ea"></a><code>size&lt;1&gt;(u128_tensor) == Int&lt;2&gt;{} &#124;&#124; size&lt;1&gt;(u128_tensor) == Int&lt;4&gt;{}</code> | <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN) / (MajorMode == Major::K)</code> |
| <a id="decision-48efcd848f77"></a><code>sizeof(TS) == 16</code> | <code>cute::SM80_CP_ASYNC_CACHEGLOBAL</code> <br> <code>cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL</code> |
| <a id="decision-c2a2f8df6105"></a><code>sizeof(TS) == 4 &#124;&#124; sizeof(TS) == 8 &#124;&#124; sizeof(TS) == 16</code> | <code>cute::SM80_CP_ASYNC_CACHEALWAYS</code> <br> <code>cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL</code> <br> <code>cute::SM80_CP_ASYNC_CACHEGLOBAL</code> <br> <code>cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL</code> |
| <a id="decision-c22ab0f619da"></a><code>sizeof(TS) == sizeof(TD)</code> | <code>cute::SM80_CP_ASYNC_CACHEALWAYS</code> <br> <code>cute::SM80_CP_ASYNC_CACHEALWAYS_ZFILL</code> <br> <code>cute::SM80_CP_ASYNC_CACHEGLOBAL</code> <br> <code>cute::SM80_CP_ASYNC_CACHEGLOBAL_ZFILL</code> |
| <a id="decision-2629cd33655a"></a><code>sizeof(a_type) == 1</code> | <code>cute::MMA_Traits&lt;SM100_MMA_MXF8F6F4_2x1SM_SS_SPARSE&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;, sparse_</code> <br> <code>cute::MMA_Traits&lt;〈x〉&lt;a_type,b_type,c_type,a_major,b_major,a_neg,b_neg&gt;, sparse_args...&gt;；x 取 SM100_MMA_F8F6F4_2x1SM_SS_SPARSE、SM100_MMA_F8F6F4_SS_SPARSE</code> <br> <code>cute::MMA_Traits&lt;〈x〉&lt;a_type,b_type,c_type,a_major,b_major,c_sat&gt;, sparse_args...&gt;；x 取 SM100_MMA_S8_2x1SM_SS_SPARSE、SM100_MMA_S8_SS_SPARSE</code> |
| <a id="decision-684c8b1b998b"></a><code>sizeof(a_type) == 2</code> | <code>cute::MMA_Traits&lt;〈x〉&lt;a_type,b_type,c_type,a_major,b_major,a_neg,b_neg&gt;, sparse_args...&gt;；x 取 SM100_MMA_F16BF16_2x1SM_SS_SPARSE、SM100_MMA_F16BF16_SS_SPARSE</code> |
| <a id="decision-1ba775a38456"></a><code>sizeof(a_type) == 4</code> | <code>cute::MMA_Traits&lt;〈x〉&lt;a_type,b_type,c_type,a_major,b_major,a_neg,b_neg&gt;, sparse_args...&gt;；x 取 SM100_MMA_TF32_2x1SM_SS_SPARSE、SM100_MMA_TF32_SS_SPARSE</code> |
| <a id="decision-b31297c339c9"></a><code>sizeof_bits&lt;SrcType&gt;::value == sizeof_bits&lt;DstType&gt;::value</code> | <code>cute::copy 当 defined(CUTE_COPY_ATOM_TMA_SM90_ENABLED)</code> |
| <a id="decision-19ee36302e3c"></a><code>sizeof_bits_v&lt;ValTypeA&gt; &lt;= sizeof_bits_v&lt;uint8_t&gt; &amp;&amp; sizeof_bits_v&lt;ValTypeB&gt; &lt;= sizeof_bits_v&lt;uint8_t&gt;</code> | <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_2x1SM_SS, a_type, b_type, c_type, cute::C, cute::C, cute::integral_constant&lt;UMMA::Major, a_</code> <br> <code>cute::MMA_Traits&lt;SM100_MMA_F8F6F4_SS, a_type, b_type, c_type, cute::C, cute::C, cute::integral_constant&lt;UMMA::Major,a_major&gt;</code> <br> <code>cute::MMA_Traits&lt;SM100_MMA_MXF8F6F4_2x1SM_SS_SPARSE&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;, sparse_</code> |
| <a id="decision-6a7ea8d9b821"></a><code>sizeof_bits_v&lt;ValTypeA&gt; &lt;= sizeof_bits_v&lt;uint8_t&gt; &amp;&amp; sizeof_bits_v&lt;ValTypeB&gt; &lt;= sizeof_bits_v&lt;uint8_t&gt;</code> | <code>cute::MMA_Traits&lt;SM100_MMA_MXF8F6F4_SS_SPARSE&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;, sparse_args..</code> <br> <code>cute::MMA_Traits&lt;〈x〉&lt;a_type,b_type,c_type,a_major,b_major,a_neg,b_neg,c_sat&gt;&gt;；x 取 SM100_MMA_F8F6F4_2x1SM_TS、SM100_MMA_F8F6F4_TS</code> <br> <code>cute::MMA_Traits&lt;〈x〉&lt;a_type,b_type,c_type,a_major,b_major,a_neg,b_neg&gt;&gt;；x 取 SM100_MMA_F8F6F4_2x1SM_SS、SM100_MMA_F8F6F4_SS</code> |
| <a id="decision-5462078bcbc3"></a><code>sizeof_bits_v&lt;ValTypeA&gt; &lt;= sizeof_bits_v&lt;uint8_t&gt; &amp;&amp; sizeof_bits_v&lt;ValTypeB&gt; &lt;= sizeof_bits_v&lt;uint8_t&gt;</code> | <code>cute::MMA_Traits&lt;〈x〉&lt;a_type,b_type,c_type,sf_type,a_major,b_major,a_neg,b_neg&gt;&gt;；x 取 SM100_MMA_MXF8F6F4_2x1SM_SS、SM100_MMA_MXF8F6F4_SS</code> |
| <a id="decision-7b9571e70527"></a><code>smem_rank &gt;= 2</code> | <code>copy_traits_sm90_im2col.hpp</code> |
| <a id="decision-3c4cae3536ea"></a><code>stride_00 == expected_stride_00</code> | <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN)</code> <br> <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN) / (MajorMode == Major::K)</code> |
| <a id="decision-deef4f2d6576"></a><code>stride_10 == expected_stride_10</code> | <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN)</code> <br> <code>cute::SM90::GMMA::make_gmma_desc 当 (MajorMode == Major::MN) / (MajorMode == Major::K)</code> |
| <a id="decision-2c3c9fce98e5"></a><code>vec_bits &gt;= 128</code> | <code>cute::copy 当 defined(CUTE_COPY_ATOM_TMA_SM90_ENABLED)</code> <br> <code>cute::prefetch 当 defined(CUTE_COPY_ATOM_TMA_SM90_ENABLED)</code> |

固定源码示例。[mainloop_fwd_sm90_tma_gmma_ws.hpp L924](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L924) · [mainloop_fwd_sm90_tma_gmma_ws.hpp L945](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L945)

### 生产者、消费者与完成

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-8ef9af1323bd"></a><code>IsDynamicCluster or ((cute::size&lt;0&gt;(cluster_shape) % cute::size&lt;0&gt;(atom_thr_shape) == 0) &amp;&amp; (cute::size&lt;1&gt;(cluster_shape) % cute::size&lt;1&gt;(atom_thr_shape) == 0))</code> | <code>cutlass::PipelineTmaTransformAsync::init_barriers 当 (warp_idx == params.initializing_warp)</code> |
| <a id="decision-4ef20678e7d9"></a><code>MaxNumNamedBarriers + Offset &lt;= arch::NamedBarrier::HardwareMaxNumNamedBarriers</code> | <code>cutlass::NamedBarrierManager</code> |
| <a id="decision-e33dd59c61e7"></a><code>MaxNumNamedBarriers &lt;= arch::NamedBarrier::HardwareMaxNumNamedBarriers</code> | <code>cutlass::NamedBarrierManager</code> |
| <a id="decision-c908fa0a485b"></a><code>N &gt;= 0 &amp;&amp; N &lt;= 7</code> | <code>cute::warpgroup_wait</code> |

固定源码示例。[mma_sm90_gmma.hpp L64-L64](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90_gmma.hpp#L64-L64) · [barrier.h L231](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/barrier.h#L231)

### 返回值、状态与作用域

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-6ced529b0f68"></a><code>!(Clear_OOB_MN &amp;&amp; !Clear_OOB_K)</code> | <code>FLASH_NAMESPACE::copy</code> <br> <code>kerutils::copy_pred</code> <br> <code>nvfp4_attention::OutputWriter::copy_with_predicate</code> <br> <code>nvfp4_attention::copy</code> |
| <a id="decision-ea03db7dc538"></a><code>FLT_S == 3</code> | <code>cute::UMMA::make_column_zero_mask</code> |
| <a id="decision-608a15783cd9"></a><code>MajorMode != UMMA::Major::MN &amp;&amp; MajorMode != UMMA::Major::K</code> | <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN) / (MajorMode == UMMA::Major::K)</code> |
| <a id="decision-9796f6d07d2b"></a><code>dependent_false&lt;CopyPolicy&gt;</code> | <code>copy.hpp</code> |
| <a id="decision-d1899edaad86"></a><code>is_static&lt;PermutationMNK&gt;::value</code> | <code>mma_atom.hpp</code> |
| <a id="decision-885f4e3f77c1"></a><code>vec_bits &gt;= 128</code> | <code>cute::copy</code> |

固定源码示例。[utils.h L308](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/utils.h#L308) · [copy.hpp L394-L394](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/algorithm/copy.hpp#L394-L394)

### 存储空间、地址与对齐

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-2b89926a733e"></a><code>!Is_SFA and TmemAlloc == UMMA::TmemAllocMode::ScaleFactorDuplicated2by2</code> | <code>cute::UMMA::tmem_sf_frg::make 当 (Is_SFA &#124;&#124; (!Is_SFA &amp;&amp; TmemAlloc == UMMA::TmemAllocMode::ScaleFactorDuplicated4by1))</code> |
| <a id="decision-365e89ee81e6"></a><code>(coalesce(layout(dst)) == coalesce(upcast&lt;sizeof_bits&lt;DstType&gt;::value&gt;(typename Copy_Traits&lt;CopyOp&gt;::ValID{})))</code> | <code>cute::TMEM_STORE_Unpack::copy_unpack</code> |
| <a id="decision-00c293a14ccf"></a><code>(coalesce(layout(src)) == coalesce(upcast&lt;sizeof_bits&lt;SrcType&gt;::value&gt;(typename Copy_Traits&lt;CopyOp&gt;::ValID{})))</code> | <code>cute::TMEM_LOAD_Unpack::copy_unpack</code> |
| <a id="decision-815299381997"></a><code>(is_gmem&lt;SrcEngine&gt;::value &amp;&amp; is_smem&lt;DstEngine&gt;::value) &#124;&#124; (is_smem&lt;SrcEngine&gt;::value &amp;&amp; is_gmem&lt;DstEngine&gt;::value)</code> | <code>cute::copy</code> |
| <a id="decision-057ed734a882"></a><code>BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_INTER_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::〈x〉 当 (major == GMMA::Major::MN) / (major == GMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_INTER_Atom&lt;ElementType&gt;{}) == 0)；x 取 rs_smem_selector、ss_smem_selector</code> |
| <a id="decision-e7613e24fe6a"></a><code>BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::ss_smem_selector_sparse 当 (major == GMMA::Major::MN) / (major == GMMA::Major::K) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_K0 % size&lt;1&gt;(GMMA::Layout_K_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> |
| <a id="decision-1e1ae53c2e4e"></a><code>BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::rs_smem_selector 当 (major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-8eede0f0b1aa"></a><code>BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::rs_smem_selector 当 (major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (sizeof(ElementType) == 1 &#124;&#124; sizeof(ElementType) == 2) / (sizeof(ElementType) == 1 &amp;&amp; is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-2ba35ec89039"></a><code>BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::rs_smem_selector 当 (major == GMMA::Major::MN) / (sizeof(ElementType) == 4) / (is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-e93e05c75a34"></a><code>BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::rs_smem_selector 当 (major == GMMA::Major::MN) / (sizeof(ElementType) == 4) / (sizeof(ElementType) == 1 &#124;&#124; sizeof(ElementType) == 2) / (sizeof(ElementType) == 1 &amp;&amp; is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-5fbcc448090e"></a><code>BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::ss_smem_selector 当 (major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-90868fb6e5f5"></a><code>BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::ss_smem_selector_sparse 当 (major == GMMA::Major::MN) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW64_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_INTER_SpAtom&lt;ElementType, Sparsity{}&gt;{}) == 0)</code> |
| <a id="decision-ee087fe016f9"></a><code>BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::rs_smem_selector 当 (major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (sizeof(ElementType) == 1 &#124;&#124; sizeof(ElementType) == 2) / (sizeof(ElementType) == 1 &amp;&amp; is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-0bb31202ea9d"></a><code>BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::rs_smem_selector 当 (major == GMMA::Major::MN) / (sizeof(ElementType) == 4) / (sizeof(ElementType) == 1 &#124;&#124; sizeof(ElementType) == 2) / (sizeof(ElementType) == 1 &amp;&amp; is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW128_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-1da9410c3c0c"></a><code>BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0</code> | <code>cutlass::gemm::collective::detail::rs_smem_selector 当 (major == GMMA::Major::MN) / (sizeof(ElementType) % 4 == 0) / (is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0)</code> <br> <code>cutlass::gemm::collective::detail::rs_smem_selector 当 (major == GMMA::Major::MN) / (sizeof(ElementType) == 4) / (is_ws_transposed_B) / (BLK_MN0 % size&lt;0&gt;(GMMA::Layout_MN_SW32_Atom&lt;ElementType&gt;{}) == 0)</code> |
| <a id="decision-0ef637344cd6"></a><code>IteratorScale::Shape::kRow == 1</code> | <code>cutlass::gemm::threadblock::DqMmaMultistage&lt;Shape_, IteratorA_, SmemIteratorA_, CacheOpA, IteratorB_, SmemIteratorB_, CacheOpB, IteratorScale_, SmemItera::copy_scales_and_advance</code> |
| <a id="decision-a0ec46d33f66"></a><code>M_MMA == 128</code> | <code>cute::UMMA::tmem_e_frg::make</code> |
| <a id="decision-9de7d6c8692c"></a><code>M_MMA == 128 &#124;&#124; M_MMA == 64 &#124;&#124; M_MMA == 32</code> | <code>cute::UMMA::tmem_e_frg_ws::make</code> |
| <a id="decision-4d4b95224aaf"></a><code>M_MMA == 32 &#124;&#124; M_MMA == 64 &#124;&#124; M_MMA == 128</code> | <code>cute::UMMA::tmem_frg::make 当 (N_SM == 1) / (N_SM == 2)</code> <br> <code>cute::UMMA::tmem_frg_ws::make</code> |
| <a id="decision-7a6abb6dae83"></a><code>M_MMA == 64 &#124;&#124; M_MMA == 128</code> | <code>cute::UMMA::tmem_frg::make 当 (N_SM == 1)</code> |
| <a id="decision-53a82f88a1bb"></a><code>MaxVecBits == 8 &#124;&#124; MaxVecBits == 16 &#124;&#124; MaxVecBits == 32 &#124;&#124; MaxVecBits == 64 &#124;&#124; MaxVecBits == 128</code> | <code>cute::AutoVectorizingCopyWithAssumedAlignment</code> |
| <a id="decision-dca796487aef"></a><code>N_MMA == 128</code> | <code>cute::UMMA::tmem_e_frg::make 当 (sizeof_bits&lt;ValueType&gt;::value == 4)</code> |
| <a id="decision-8b621f3b1cce"></a><code>N_MMA == 16</code> | <code>cute::UMMA::tmem_e_frg::make 当 (sizeof_bits&lt;ValueType&gt;::value == 32)</code> <br> <code>cute::UMMA::tmem_e_frg_ws::make 当 (sizeof_bits&lt;ValueType&gt;::value == 32)</code> |
| <a id="decision-b2e05952144e"></a><code>N_MMA == 32</code> | <code>cute::UMMA::〈x〉::make 当 (sizeof_bits&lt;ValueType&gt;::value == 32) / (sizeof_bits&lt;ValueType&gt;::value == 16)；x 取 tmem_e_frg、tmem_e_frg_ws</code> |
| <a id="decision-b10bcac4c7f3"></a><code>N_MMA == 64</code> | <code>cute::UMMA::〈x〉::make 当 (sizeof_bits&lt;ValueType&gt;::value == 32) / (sizeof_bits&lt;ValueType&gt;::value == 16) / (sizeof_bits&lt;ValueType&gt;::value == 8)；x 取 tmem_e_frg、tmem_e_frg_ws</code> |
| <a id="decision-8c04c4458811"></a><code>N_MMA == 64 &#124;&#124; N_MMA == 128 &#124;&#124; N_MMA == 256</code> | <code>cute::UMMA::tmem_frg_ws::make</code> |
| <a id="decision-f8f38ff8f397"></a><code>N_SM == 1</code> | <code>cute::UMMA::tmem_frg_ws::make</code> |
| <a id="decision-7cb463905367"></a><code>N_SM == 1 &#124;&#124; N_SM == 2</code> | <code>cute::UMMA::tmem_frg::make</code> |
| <a id="decision-2b57d2261750"></a><code>N_SM == 2</code> | <code>cute::UMMA::tmem_sf_frg::make 当 (Is_SFA &#124;&#124; (!Is_SFA &amp;&amp; TmemAlloc == UMMA::TmemAllocMode::ScaleFactorDuplicated4by1))</code> |
| <a id="decision-505b54180412"></a><code>R &gt;= 3</code> | <code>cute::UMMA::tmem_sf_frg::make</code> |
| <a id="decision-81efdc313ed0"></a><code>R_MMA_K == 2</code> | <code>cute::UMMA::tmem_sf_frg::make</code> |
| <a id="decision-a5cb830cfd4a"></a><code>Shape::kK == 0</code> | <code>cutlass::gemm::threadblock::DqMmaMultistage&lt;Shape_, IteratorA_, SmemIteratorA_, CacheOpA, IteratorB_, SmemIteratorB_, CacheOpB, IteratorScale_, SmemItera::copy_scales_and_advance 当 (iterator_scale.group_size_ == 64) / (iterator_scale.group_size_ == 128) / (Shape::kK == 128) / (Shape::kK == 64)</code> |
| <a id="decision-bfef5e2dabef"></a><code>Shape::kK == 0</code> | <code>cutlass::gemm::threadblock::DqMmaPipelined&lt;Shape_, IteratorA_, SmemIteratorA_, IteratorB_, SmemIteratorB_, IteratorScale_, SmemIteratorScale_, ElementC_,::copy_scales_and_advance 当 (iterator_scale.group_size_ == 64) / (iterator_scale.group_size_ == 128) / (Shape::kK == 128) / (Shape::kK == 64)</code> |
| <a id="decision-b9d822356bfa"></a><code>ThreadCount % threads_major == 0</code> | <code>cutlass::gemm::collective::detail::〈x〉 当 (cutlass::gemm::detail::is_k_major&lt;StrideType&gt;()) / (cutlass::gemm::detail::is_mn_major&lt;StrideType&gt;())；x 取 make_cp_async_gmem_tiled_copy、make_simt_gmem_tiled_copy</code> <br> <code>cutlass::gemm::collective::detail::〈x〉 当 (cutlass::gemm::detail::is_k_major&lt;StrideType&gt;())；x 取 make_cp_async_gmem_tiled_copy、make_simt_gmem_tiled_copy</code> |
| <a id="decision-d14175512b79"></a><code>TmaRank &gt;= tma_rank</code> | <code>cute::detail::fill_tma_gmem_shape_stride</code> |
| <a id="decision-8a339082b184"></a><code>TmemAlloc == UMMA::TmemAllocMode::Interleaved</code> | <code>cute::UMMA::tmem_frg::make 当 (N_SM == 1) / (N_SM == 2) / (M_MMA == 32)</code> |
| <a id="decision-651e07a1e3ba"></a><code>TmemAlloc == UMMA::TmemAllocMode::Interleaved &#124;&#124; TmemAlloc == UMMA::TmemAllocMode::Duplicated</code> | <code>cute::UMMA::tmem_frg::make 当 (N_SM == 1) / (N_SM == 2)</code> |
| <a id="decision-2332a2791f42"></a><code>TmemAlloc == UMMA::TmemAllocMode::Interleaved &#124;&#124; TmemAlloc == UMMA::TmemAllocMode::NonInterleaved</code> | <code>cute::UMMA::tmem_frg::make 当 (N_SM == 1)</code> |
| <a id="decision-a266d8be1fd6"></a><code>VecLayout::rank == 2 &amp;&amp; shape&lt;1&gt;(VecLayout{}) == 1</code> | <code>cute::get_utccp_smem_desc_tensor</code> |
| <a id="decision-1d3555d70190"></a><code>cute::is_void_v&lt;CopyAtom&gt;</code> | <code>cutlass::gemm::collective::detail::make_simt_gmem_tiled_copy 当 (cutlass::gemm::detail::is_k_major&lt;StrideType&gt;()) / (cutlass::gemm::detail::is_mn_major&lt;StrideType&gt;())</code> |
| <a id="decision-2606c7545ff2"></a><code>cute::is_void_v&lt;Element&gt;</code> | <code>cutlass::gemm::collective::detail::make_cp_async_gmem_tiled_copy 当 (cutlass::gemm::detail::is_k_major&lt;StrideType&gt;()) / (cutlass::gemm::detail::is_mn_major&lt;StrideType&gt;())</code> |
| <a id="decision-c127abb439f3"></a><code>is_gmem&lt;EngineA&gt;::value</code> | <code>cute::detail::make_im2col_tma_copy_desc</code> |
| <a id="decision-01c0c4a081a1"></a><code>is_integral&lt;decltype(Int&lt;common_elem&gt;{} * sizeof_bits_v&lt;typename DstEngine::value_type&gt;)&gt;::value</code> | <code>cute::copy</code> |
| <a id="decision-672d7d00fd09"></a><code>is_integral&lt;decltype(Int&lt;common_elem&gt;{} * sizeof_bits_v&lt;typename SrcEngine::value_type&gt;)&gt;::value</code> | <code>cute::copy</code> |
| <a id="decision-28efcb3eb727"></a><code>is_rmem&lt;TS&gt;::value</code> | <code>cute::MULTIMEM_LDREDUCE_Unpack::copy_unpack</code> <br> <code>cute::MULTIMEM_RED_Unpack::copy_unpack</code> |
| <a id="decision-ebefb9cf9c64"></a><code>is_same&lt;ValTypeA, typename remove_cvref_t&lt;ATensor&gt;::value_type&gt;::value &#124;&#124; (sizeof_bits_v&lt;typename remove_cvref_t&lt;ATensor&gt;::value_type&gt; == 8 &amp;&amp; (sizeof_bits_v&lt;ValTypeA&gt; == 8 &#124;&#124; sizeof_bits_v&lt;ValTypeA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ValTypeA&gt; == 4))</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_A 当 (has_dereference&lt;FrgTypeA&gt;::value)</code> |
| <a id="decision-5e84597fbec1"></a><code>is_same&lt;ValTypeA, typename remove_cvref_t&lt;ATensor&gt;::value_type&gt;::value &#124;&#124; (sizeof_bits_v&lt;typename remove_cvref_t&lt;ATensor&gt;::value_type&gt; == 8 &amp;&amp; (sizeof_bits_v&lt;ValTypeA&gt; == 8 &#124;&#124; sizeof_bits_v&lt;ValTypeA&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ValTypeA&gt; == 4)) &#124;&#124; (sizeof_bits_v&lt;typename remove_cvref_t&lt;ATensor&gt;::value_type&gt; == 4 &amp;&amp; (sizeof_bits_v&lt;ValTypeA&gt; == 4 &#124;&#124; sizeof_bits_v&lt;ValTypeA&gt; == 3 &#124;&#124; sizeof_bits_v&lt;ValTypeA&gt; == 2))</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_A 当 (has_dereference&lt;FrgTypeA&gt;::value)</code> |
| <a id="decision-97c6b37c3bb1"></a><code>is_same&lt;ValTypeB, typename remove_cvref_t&lt;BTensor&gt;::value_type&gt;::value &#124;&#124; (sizeof_bits_v&lt;typename remove_cvref_t&lt;BTensor&gt;::value_type&gt; == 8 &amp;&amp; (sizeof_bits_v&lt;ValTypeB&gt; == 8 &#124;&#124; sizeof_bits_v&lt;ValTypeB&gt; == 6 &#124;&#124; sizeof_bits_v&lt;ValTypeB&gt; == 4))</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_B 当 (has_dereference&lt;FrgTypeB&gt;::value)</code> |
| <a id="decision-e4516455df7b"></a><code>is_same&lt;uint32_t, ShapeT&gt;::value &#124;&#124; is_same&lt;uint64_t, ShapeT&gt;::value</code> | <code>cute::detail::fill_tma_gmem_shape_stride</code> |
| <a id="decision-3c89b048c1da"></a><code>is_sparse&lt;typename TEngine::value_type&gt;::value</code> | <code>cute::MakeTensor&lt;UMMA::sparse_smem_desc&gt;::operator</code> |
| <a id="decision-5d32c8c6c36d"></a><code>is_sparse_ptr&lt;TEngine&gt;::value</code> | <code>cute::MakeTensor&lt;UMMA::sparse_smem_desc&gt;::operator</code> |
| <a id="decision-d37a17f7f957"></a><code>is_static&lt;ASmemLayout&gt;::value</code> | <code>gemm_device</code> |
| <a id="decision-1c90105963fb"></a><code>is_static&lt;BSmemLayout&gt;::value</code> | <code>gemm_device</code> |
| <a id="decision-2ad0d5f6edb7"></a><code>is_static&lt;SmemLayoutA&gt;::value</code> | <code>gemm_device</code> |
| <a id="decision-f8c661ee2b94"></a><code>is_static&lt;SmemLayoutB&gt;::value</code> | <code>gemm_device</code> |
| <a id="decision-531c3df3d911"></a><code>is_tuple&lt;TmaGmemBasisStride&gt;::value</code> | <code>cute::detail::fill_tma_gmem_shape_stride</code> |
| <a id="decision-692684311feb"></a><code>kNumElements == 1 &#124;&#124; kNumElements == 2 &#124;&#124; kNumElements == 4 &#124;&#124; kNumElements == 8 &#124;&#124; kNumElements == 16 &#124;&#124; kNumElements == 32 &#124;&#124; kNumElements == 64 &#124;&#124; kNumElements == 128</code> | <code>kerutils::tmem_ld_32dp32bNx</code> <br> <code>kerutils::tmem_st_32dp32bNx</code> |
| <a id="decision-4dd0ecac3347"></a><code>rank&lt;0&gt;(tmem_shape) == Int&lt;2&gt;{}</code> | <code>cute::UMMA::tmem_e_frg::make</code> <br> <code>cute::UMMA::tmem_e_frg_ws::make</code> <br> <code>cute::UMMA::tmem_frg::make</code> <br> <code>cute::UMMA::tmem_frg_ws::make</code> <br> <code>cute::UMMA::tmem_sf_frg::make</code> |
| <a id="decision-33604d1ab491"></a><code>size(rD) == Int&lt;RegNumDst&gt;{}</code> | <code>cute::TMEM_LOAD_Unpack::copy_unpack</code> |
| <a id="decision-284c427a0674"></a><code>size(rS) == Int&lt;RegNumSrc&gt;{}</code> | <code>cute::TMEM_STORE_Unpack::copy_unpack</code> |
| <a id="decision-323c796f39d2"></a><code>size(tmem_shape)*Int&lt;int(sizeof_bits_v&lt;StorageType&gt;)&gt;{} &lt;= TMEM::MAX_CAPACITY_BITS{}</code> | <code>cute::UMMA::tmem_frg::make</code> <br> <code>cute::UMMA::tmem_frg_ws::make</code> |
| <a id="decision-c9d99680281a"></a><code>size&lt;0&gt;(ASmemLayout{}) == size&lt;0&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-b9abb31cc77b"></a><code>size&lt;0&gt;(BSmemLayout{}) == size&lt;1&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-b95927ae23a0"></a><code>size&lt;0&gt;(SmemLayoutA{}) == size&lt;0&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-da452b5a3ceb"></a><code>size&lt;0&gt;(SmemLayoutB{}) == size&lt;1&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-984c44535771"></a><code>size&lt;1&gt;(ASmemLayout{}) == size&lt;2&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-1753920c5d2c"></a><code>size&lt;1&gt;(BSmemLayout{}) == size&lt;2&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-b46b2ddf55d4"></a><code>size&lt;1&gt;(SmemLayoutA{}) == size&lt;2&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-e6be8cb295b8"></a><code>size&lt;1&gt;(SmemLayoutB{}) == size&lt;2&gt;(cta_tiler)</code> | <code>gemm_device</code> |
| <a id="decision-c3d6c029eb66"></a><code>sizeof(ElementA) == 0</code> | <code>TileShape_MNK</code> |
| <a id="decision-140df011255f"></a><code>sizeof(ElementA) == 0</code> | <code>TileShape_MNK 当 (is_same_v&lt;ElementC, float&gt;) / (is_same_v&lt;ElementA, bfloat16_t&gt; &amp;&amp; is_same_v&lt;ElementB, bfloat16_t&gt;) / (is_same_v&lt;ElementA, tfloat32_t&gt; &amp;&amp; is_same_v&lt;ElementB, tfloat32_t&gt;) / (is_same_v&lt;ElementA, float_e4m3_t&gt; &amp;&amp; is_same_v&lt;ElementB, float_e4m3_t&gt;) / (is_same_v&lt;ElementA, float_e4m3_t&gt; &amp;&amp; is_same_v&lt;ElementB, float_e5m2_t&gt;) / (is_same_v&lt;ElementA, float_e5m2_t&gt; &amp;&amp; is_same_v&lt;ElementB, float_e4m3_t&gt;) / (is_same_v&lt;ElementA, float_e5m2_t&gt; &amp;&amp; is_same_v&lt;ElementB, float_e5m2_t&gt;)</code> |
| <a id="decision-f7a7e6f804ad"></a><code>sizeof(ElementC) == 0</code> | <code>TileShape_MNK</code> |
| <a id="decision-f307ac77c747"></a><code>sizeof(MMAOperation) == 0</code> | <code>cute::MMA_Traits</code> |
| <a id="decision-13cf4521dd92"></a><code>sizeof(T) &lt; 0</code> | <code>cute::TMA::to_CUtensorMapDataType</code> <br> <code>cute::TMA::to_CUtensorMapDataType 当 (__CUDACC_VER_MAJOR__ &gt;= 12) &amp;&amp; !defined(__CUDACC_RTC__)</code> |
| <a id="decision-35ef77e8cb86"></a><code>sizeof(T) &lt; 0</code> | <code>cute::TMA::to_CUtensorMapDataType 当 (__CUDACC_VER_MAJOR__ &gt;= 12) &amp;&amp; !defined(__CUDACC_RTC__) ∧ (is_same_v&lt;T, int8_t&gt;) / (is_same_v&lt;T, uint8_t&gt;) / (is_same_v&lt;T, float_e4m3_t&gt;) / (is_same_v&lt;T, float_e5m2_t&gt;) / (is_same_v&lt;T, uint16_t&gt;) / (is_same_v&lt;T, uint32_t&gt;) / (is_same_v&lt;T, uint64_t&gt;) / (is_same_v&lt;T, int32_t&gt;) / (is_same_v&lt;T, int64_t&gt;) / (is_same_v&lt;T, half_t&gt;) / (is_same_v&lt;T, float&gt;) / (is_same_v&lt;T, double&gt;) / (is_same_v&lt;T, bfloat16_t&gt;) / (is_same_v&lt;T, tfloat32_t&gt;)</code> |
| <a id="decision-2adac3caa152"></a><code>sizeof(T) == 4 &#124;&#124; sizeof(T) == 8 &#124;&#124; sizeof(T) == 16</code> | <code>cute::〈x〉 当 (sizeof(T) == 4) / (sizeof(T) == 8) / (sizeof(T) == 16)；x 取 copy_ldsm、copy_ldsm_trans、copy_stsm、copy_stsm_trans</code> |
| <a id="decision-ffee2d9802ae"></a><code>sizeof_bits_v&lt;CopyT&gt; == sizeof_bits_v&lt;T&gt;</code> | <code>cute::make_tmem_copy</code> |
| <a id="decision-75f1c88c7422"></a><code>sizeof_bits_v&lt;D&gt; &gt;= 8</code> | <code>cute::UniversalCopy</code> |
| <a id="decision-76c6b0e30b55"></a><code>sizeof_bits_v&lt;S&gt; &gt;= 8</code> | <code>cute::UniversalCopy</code> |
| <a id="decision-7bf2aa52d395"></a><code>sizeof_bits_v&lt;ValueType&gt; &lt;= sizeof_bits_v&lt;StorageType&gt;</code> | <code>cute::UMMA::tmem_frg</code> <br> <code>cute::UMMA::tmem_frg_ws</code> |
| <a id="decision-1f75bffe8e97"></a><code>sizeof_bits_v&lt;VecType&gt; &gt;= 8 &amp;&amp; sizeof_bits_v&lt;VecType&gt; % 8 == 0</code> | <code>cute::copy_vec</code> |
| <a id="decision-a47b05040a97"></a><code>smem_rank &gt; 0</code> | <code>cute::detail::construct_tma_gbasis</code> |
| <a id="decision-d2e598cedc06"></a><code>smem_rank &gt;= 2</code> | <code>cute::detail::make_tma_atom_im2col</code> |
| <a id="decision-d1a464820b62"></a><code>threads_major &gt; 0</code> | <code>cutlass::gemm::collective::detail::〈x〉 当 (cutlass::gemm::detail::is_k_major&lt;StrideType&gt;()) / (cutlass::gemm::detail::is_mn_major&lt;StrideType&gt;())；x 取 make_cp_async_gmem_tiled_copy、make_simt_gmem_tiled_copy</code> <br> <code>cutlass::gemm::collective::detail::〈x〉 当 (cutlass::gemm::detail::is_k_major&lt;StrideType&gt;())；x 取 make_cp_async_gmem_tiled_copy、make_simt_gmem_tiled_copy</code> |
| <a id="decision-befdafbadfa9"></a><code>threads_minor == 0 &#124;&#124; (TileSizeK % threads_minor == 0)</code> | <code>cutlass::gemm::collective::detail::〈x〉 当 (cutlass::gemm::detail::is_k_major&lt;StrideType&gt;()) / (cutlass::gemm::detail::is_mn_major&lt;StrideType&gt;())；x 取 make_cp_async_gmem_tiled_copy、make_simt_gmem_tiled_copy</code> |
| <a id="decision-5cc6a1af3cc2"></a><code>threads_minor == 0 &#124;&#124; (TileSizeMN % threads_minor == 0)</code> | <code>cutlass::gemm::collective::detail::〈x〉 当 (cutlass::gemm::detail::is_k_major&lt;StrideType&gt;())；x 取 make_cp_async_gmem_tiled_copy、make_simt_gmem_tiled_copy</code> |

固定源码示例。[copy.hpp L238-L238](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cute/algorithm/copy.hpp#L238-L238) · [copy_traits_sm100.hpp L257-L258](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cute/atom/copy_traits_sm100.hpp#L257-L258)

### 坐标、布局与分块

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-fa06e2750848"></a><code>(cosize&lt;0,1&gt;(dst_n.layout()) == Int&lt;1&gt;{})</code> | <code>cute::copy 当 (SrcLayout::rank == 1) / (is_static&lt;decltype(shape(src_v))&gt;::value &amp;&amp; is_static&lt;decltype(shape(dst_v))&gt;::value)</code> |
| <a id="decision-769d13a0086a"></a><code>(cosize&lt;0,1&gt;(src_n.layout()) == Int&lt;1&gt;{})</code> | <code>cute::copy 当 (SrcLayout::rank == 1) / (is_static&lt;decltype(shape(src_v))&gt;::value &amp;&amp; is_static&lt;decltype(shape(dst_v))&gt;::value)</code> |
| <a id="decision-4dd5ed241f90"></a><code>(size&lt;1,0&gt;(dst_n) == Int&lt;1&gt;{})</code> | <code>cute::copy 当 (SrcLayout::rank == 1) / (is_static&lt;decltype(shape(src_v))&gt;::value &amp;&amp; is_static&lt;decltype(shape(dst_v))&gt;::value)</code> |
| <a id="decision-4d20d0ceef86"></a><code>(size&lt;1,0&gt;(src_n) == Int&lt;1&gt;{})</code> | <code>cute::copy 当 (SrcLayout::rank == 1) / (is_static&lt;decltype(shape(src_v))&gt;::value &amp;&amp; is_static&lt;decltype(shape(dst_v))&gt;::value)</code> |
| <a id="decision-a84cca3982ed"></a><code>(size&lt;1&gt;(tCgC) == size&lt;1&gt;(tCsA))</code> | <code>gemm_device</code> |
| <a id="decision-471d85c6212e"></a><code>(size&lt;2&gt;(tCgC) == size&lt;1&gt;(tCsB))</code> | <code>gemm_device</code> |
| <a id="decision-560ff692d0f1"></a><code>(size&lt;2&gt;(tCsA) == size&lt;2&gt;(tCsB))</code> | <code>gemm_device</code> |
| <a id="decision-29fb12befe08"></a><code>(vec_bits &gt;= 8)</code> | <code>cute::cooperative_copy 当 (total_elem % NumThreads != 0) / (common_elem &gt; 1 &amp;&amp; MaxVecBits &gt; elem_bits)</code> |
| <a id="decision-d0558117b0f2"></a><code>0 &lt;= B &amp;&amp; B &lt;= 3</code> | <code>cute::detail::get_tma_swizzle_base 当 (M == 4)</code> <br> <code>cute::detail::get_tma_swizzle_bits 当 (M == 4)</code> <br> <code>cute::detail::get_tma_swizzle_bits 当 (M == 4) / (B)</code> |
| <a id="decision-3daf18ee97a8"></a><code>0 &lt;= I &amp;&amp; I &lt; 3</code> | <code>cute::TiledMMA::permutation_mnk</code> <br> <code>cute::TiledMMA::tile_size_mnk</code> |
| <a id="decision-2662099ddfbf"></a><code>4 &lt;= M &amp;&amp; M &lt;= 6</code> | <code>cute::detail::get_tma_swizzle_base</code> <br> <code>cute::detail::get_tma_swizzle_base 当 1</code> |
| <a id="decision-aa42ee8b7047"></a><code>ALayout::rank == 1</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::call</code> |
| <a id="decision-11c7a361b1af"></a><code>B == 2</code> | <code>cute::UMMA::layout_type 当 (M == 4) / (M == 5)</code> <br> <code>cute::detail::get_tma_swizzle_base 当 (M == 4) / (M == 5)</code> <br> <code>cute::detail::get_tma_swizzle_base 当 (M == 4) / (M == 5) / (M == 6)</code> <br> <code>cute::detail::get_tma_swizzle_bits 当 (M == 4) / (M == 5 &#124;&#124; M == 6)</code> |
| <a id="decision-34dd0ae05eb4"></a><code>BLayout::rank == 1</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::call</code> |
| <a id="decision-3b820e3c8719"></a><code>CLayout::rank == 1</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::call</code> |
| <a id="decision-e378109a411c"></a><code>DLayout::rank == 1</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::call</code> <br> <code>cute::call</code> |
| <a id="decision-973d28a16ef3"></a><code>LAYOUT_TYPE != UMMA::LayoutType::SWIZZLE_128B_BASE32B</code> | <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN) / (MajorMode == UMMA::Major::K)</code> |
| <a id="decision-2f12a2cdb3e5"></a><code>M &lt; 0</code> | <code>cute::detail::get_tma_swizzle_bits 当 (M == 4)</code> <br> <code>cute::detail::get_tma_swizzle_bits 当 (M == 4) / (M == 5 &#124;&#124; M == 6)</code> |
| <a id="decision-740c1ce359cf"></a><code>M == 4</code> | <code>cute::detail::get_tma_swizzle_base</code> <br> <code>cute::detail::get_tma_swizzle_base 当 else of (1)</code> |
| <a id="decision-89bec54460fa"></a><code>M==5</code> | <code>cute::UMMA::layout_type 当 (M == 4) / (M == 5)</code> |
| <a id="decision-646d468eb92b"></a><code>PLayout::rank == 1</code> | <code>cute::call</code> |
| <a id="decision-427e6bfc630c"></a><code>R &gt;= 2</code> | <code>cute::partition_shape_A</code> <br> <code>cute::partition_shape_B</code> <br> <code>cute::partition_shape_C</code> |
| <a id="decision-7527b7b3b4b6"></a><code>S == 2</code> | <code>cute::UMMA::layout_type 当 (M == 4) / (M == 5)</code> <br> <code>cute::detail::get_tma_swizzle_base 当 (M == 4) / (M == 5)</code> |
| <a id="decision-37a7c50a41df"></a><code>S == 3</code> | <code>cute::UMMA::layout_type 当 (M == 4)</code> <br> <code>cute::UMMA::layout_type 当 (M == 4) / (B)</code> <br> <code>cute::detail::get_tma_swizzle_base 当 (M == 4)</code> |
| <a id="decision-88e513db3a8a"></a><code>SLayout::rank == 1</code> | <code>cute::call</code> |
| <a id="decision-476fd5ffd586"></a><code>SrcLayout::rank == DstLayout::rank</code> | <code>cute::copy</code> <br> <code>cute::copy_if</code> <br> <code>cute::copy_if 当 (PrdLayout::rank == SrcLayout::rank - 1)</code> |
| <a id="decision-7b7f99bfd661"></a><code>SrcLayout::rank == PrdLayout::rank</code> | <code>cute::copy_if 当 (PrdLayout::rank == SrcLayout::rank - 1)</code> |
| <a id="decision-73a680964450"></a><code>TLayout::rank == 2</code> | <code>cute::UMMA::make_umma_desc</code> |
| <a id="decision-00f73e6621ff"></a><code>TiledNumThr{} % AtomNumThr{} == Int&lt;0&gt;{}</code> | <code>TiledCopy::</code> |
| <a id="decision-02659382e310"></a><code>TiledNumVal{} % AtomNumVal{} == Int&lt;0&gt;{}</code> | <code>TiledCopy</code> <br> <code>copy_atom.hpp</code> |
| <a id="decision-ee523ec5b322"></a><code>coalesce(composition(data_layout, layout&lt;1&gt;(layout_tv_data))) == coalesce(layout&lt;1&gt;(atom_tv_layout))</code> | <code>make_cotiled_copy</code> |
| <a id="decision-898dd699896f"></a><code>coalesce(composition(make_layout(data_layout, Layout&lt;_1,_0&gt;{}), layout&lt;1&gt;(layout_tv_data))) == coalesce(layout&lt;1&gt;(atom_tv_layout))</code> | <code>make_cotiled_copy</code> |
| <a id="decision-cde1851c516a"></a><code>compatible(common_domain_src, common_domain_dst) &#124;&#124; compatible(common_domain_dst, common_domain_src)</code> | <code>cute::cooperative_copy 当 (total_elem % NumThreads != 0)</code> |
| <a id="decision-80dad45b6864"></a><code>congruent(select&lt;0,1&gt;(shape_MNK), dC)</code> | <code>gemm_device</code> |
| <a id="decision-314f8717a18f"></a><code>congruent(select&lt;0,2&gt;(shape_MNK), dA)</code> | <code>gemm_device</code> |
| <a id="decision-fb5d7f9f8359"></a><code>congruent(select&lt;1,2&gt;(shape_MNK), dB)</code> | <code>gemm_device</code> |
| <a id="decision-92fac71011b9"></a><code>copy_V &lt;= size&lt;1&gt;(layoutC_TV)</code> | <code>make_tiled_copy_C_atom</code> |
| <a id="decision-77167a29f0e2"></a><code>cosize&lt;0&gt;(dst_n.layout()) == Int&lt;1&gt;{}</code> | <code>cute::copy 当 (is_constant&lt;true, decltype(size(src) == size(dst))&gt;::value)</code> |
| <a id="decision-28af993f7f31"></a><code>cosize&lt;0&gt;(src_n.layout()) == Int&lt;1&gt;{}</code> | <code>cute::copy 当 (is_constant&lt;true, decltype(size(src) == size(dst))&gt;::value)</code> |
| <a id="decision-3c83e55ff0d7"></a><code>cute::rank(D) == cute::Int&lt;3&gt;{}</code> | <code>util_copy</code> |
| <a id="decision-a20f42f19ad0"></a><code>cute::rank(S) == cute::Int&lt;3&gt;{}</code> | <code>util_copy</code> |
| <a id="decision-d7cf7eff1c3d"></a><code>cute::size&lt;0&gt;(S) == cute::size&lt;0&gt;(D)</code> | <code>util_copy</code> |
| <a id="decision-63766c422fd3"></a><code>cute::size&lt;1&gt;(S) == cute::size&lt;1&gt;(D)</code> | <code>util_copy</code> |
| <a id="decision-34ff3255c023"></a><code>cute::size&lt;2&gt;(S) == cute::size&lt;2&gt;(D)</code> | <code>util_copy</code> |
| <a id="decision-e5a8009fefd7"></a><code>decltype(size&lt;0&gt;(Cos))::value % 2 == 0</code> | <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> |
| <a id="decision-b839ae1f8186"></a><code>decltype(size&lt;0&gt;(S))::value == decltype(size&lt;0&gt;(Cos))::value * 2</code> | <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> |
| <a id="decision-6b6d66029a09"></a><code>dependent_false&lt;SEngine&gt;</code> | <code>copy_atom.hpp，(is_constant&lt;NumValSrc, decltype(size(src))&gt;::value &#124;&#124; is_constant&lt;NumValDst, decltype(size(dst))&gt;::value) / (is_tuple&lt;decltype(shape(prd))&gt;::value &amp;&amp; is_tuple&lt;decltype(shape(src))&gt;::value &amp;&amp; is_tuple&lt;decltype(shape(dst))&gt;::value)</code> <br> <code>copy_atom.hpp，(is_constant&lt;NumValSrc, decltype(size(src))&gt;::value &#124;&#124; is_constant&lt;NumValDst, decltype(size(dst))&gt;::value) / (is_tuple&lt;decltype(shape(src))&gt;::value &amp;&amp; is_tuple&lt;decltype(shape(dst))&gt;::value)</code> |
| <a id="decision-f830a3a3f35a"></a><code>is_static&lt;AtomTVLayout&gt;::value</code> | <code>copy_atom.hpp</code> |
| <a id="decision-7f55759084ae"></a><code>is_static&lt;DataLayout&gt;::value</code> | <code>copy_atom.hpp</code> |
| <a id="decision-1e62724e9667"></a><code>is_static&lt;decltype(shape(src))&gt;{} &amp;&amp; is_static&lt;decltype(shape(dst))&gt;{}</code> | <code>cute::cooperative_copy</code> |
| <a id="decision-b4962a448852"></a><code>is_tile&lt;PermutationMNK&gt;::value</code> | <code>cute::TiledMMA</code> |
| <a id="decision-4aa51e9b06b9"></a><code>is_tuple&lt;PermutationMNK&gt;::value</code> | <code>cute::TiledMMA</code> |
| <a id="decision-ed86f5e7de57"></a><code>num_consumer_warp_groups == 2 &#124;&#124; num_consumer_warp_groups == 3</code> | <code>flashinfer::get_next_consumer_warp_group_idx</code> <br> <code>flashinfer::get_prev_consumer_warp_group_idx</code> |
| <a id="decision-b9183f5855c5"></a><code>product_each(shape(slayout)) == product_each(shape(cta_v_map))</code> | <code>cute::detail::construct_tma_gbasis</code> <br> <code>cute::detail::make_tma_atom_im2col</code> |
| <a id="decision-e67d4821ca5e"></a><code>rank(A) == Int&lt;2&gt;{}</code> | <code>cute::print_latex_mma</code> <br> <code>cute::print_layout_mma</code> |
| <a id="decision-5d50830b9436"></a><code>rank(B) == Int&lt;2&gt;{}</code> | <code>cute::print_latex_mma</code> <br> <code>cute::print_layout_mma</code> |
| <a id="decision-5127bd3114a8"></a><code>rank(C) == Int&lt;2&gt;{}</code> | <code>cute::print_latex_mma</code> <br> <code>cute::print_layout_mma</code> |
| <a id="decision-c2a857f8b9ba"></a><code>rank(D) == Int&lt;2&gt;{}</code> | <code>cute::detail::print_latex_copy</code> <br> <code>print_copy</code> <br> <code>print_latex_copy</code> |
| <a id="decision-413f5a668da4"></a><code>rank(D) == Int&lt;3&gt;{}</code> | <code>FLASH_NAMESPACE::copy</code> <br> <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> <br> <code>FLASH_NAMESPACE::copy_w_min_idx</code> <br> <code>kerutils::copy_pred</code> <br> <code>nvfp4_attention::copy</code> |
| <a id="decision-5ed8abd8bf64"></a><code>rank(S) == Int&lt;2&gt;{}</code> | <code>cute::detail::print_latex_copy</code> <br> <code>print_copy</code> <br> <code>print_latex_copy</code> |
| <a id="decision-4b829487ae1f"></a><code>rank(S) == Int&lt;3&gt;{}</code> | <code>FLASH_NAMESPACE::copy</code> <br> <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> <br> <code>FLASH_NAMESPACE::copy_w_min_idx</code> <br> <code>kerutils::copy_pred</code> <br> <code>nvfp4_attention::copy</code> |
| <a id="decision-c7286590a782"></a><code>rank(atensor) &gt;= Int&lt;2&gt;{}</code> | <code>cute::TiledMMA::thrfrg_A</code> |
| <a id="decision-800e98447aa3"></a><code>rank(atensor) &gt;= Int&lt;3&gt;{}</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_A</code> |
| <a id="decision-0c9af20c8f1d"></a><code>rank(btensor) &gt;= Int&lt;2&gt;{}</code> | <code>cute::TiledMMA::thrfrg_B</code> |
| <a id="decision-21e6e19c8aeb"></a><code>rank(btensor) &gt;= Int&lt;3&gt;{}</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_B</code> |
| <a id="decision-f483ced7759f"></a><code>rank(cta_tiler) == Int&lt;3&gt;{}</code> | <code>gemm_device</code> |
| <a id="decision-17b9aa080d02"></a><code>rank(ctensor) &gt;= Int&lt;2&gt;{}</code> | <code>cute::TiledMMA::thrfrg_C</code> |
| <a id="decision-0b237cd88121"></a><code>rank(ctensor) &gt;= Int&lt;3&gt;{}</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_C</code> |
| <a id="decision-195c29f3f789"></a><code>rank(dst) == Int&lt;3&gt;{}</code> | <code>nvfp4_attention::OutputWriter::copy_with_predicate</code> |
| <a id="decision-8a7efa17ea4c"></a><code>rank(dtensor) &gt;= rank(Tiler_MN{})</code> | <code>tidfrg_D</code> |
| <a id="decision-1d682abfb9ce"></a><code>rank(shape_MNK) == Int&lt;3&gt;{}</code> | <code>gemm_device</code> |
| <a id="decision-03bcf743d3de"></a><code>rank(src) == Int&lt;3&gt;{}</code> | <code>nvfp4_attention::OutputWriter::copy_with_predicate</code> |
| <a id="decision-35be8dd5ae9b"></a><code>rank(src_coord_offset) == _4{}</code> | <code>cute::TMA_LOAD_IM2COL_Unpack::copy_unpack</code> |
| <a id="decision-2470b571edf5"></a><code>rank(stensor) &gt;= rank(Tiler_MN{})</code> | <code>tidfrg_S</code> |
| <a id="decision-27e930ccdda7"></a><code>rank&lt;0&gt;(canonical_layout) == Int&lt;2&gt;{}</code> | <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN)</code> <br> <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN) / (MajorMode == UMMA::Major::K)</code> |
| <a id="decision-ecddb354c1a3"></a><code>rank&lt;1&gt;(canonical_layout) == Int&lt;2&gt;{}</code> | <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN)</code> <br> <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN) / (MajorMode == UMMA::Major::K)</code> |
| <a id="decision-0745f18e360d"></a><code>rank&lt;1&gt;(src_coord_offset) == rank&lt;3&gt;(src_coord_offset)</code> | <code>cute::TMA_LOAD_IM2COL_Unpack::copy_unpack</code> |
| <a id="decision-3c6c9c53854d"></a><code>rank_v&lt;AtomLayoutMNK&gt; == 3</code> | <code>cute::TiledMMA</code> |
| <a id="decision-adc9a65df182"></a><code>rank_v&lt;PermutationMNK&gt; == 3</code> | <code>cute::TiledMMA</code> |
| <a id="decision-dcbc3f2287b0"></a><code>rank_v&lt;decltype(tma_gbasis)&gt; == 2</code> | <code>cute::detail::make_tma_copy_atom</code> |
| <a id="decision-1aee703f51ee"></a><code>shape&lt;0&gt;(dst_c) == shape&lt;0&gt;(dst)</code> | <code>cute::copy 当 (SrcLayout::rank == 1) / (is_static&lt;decltype(shape(src_v))&gt;::value &amp;&amp; is_static&lt;decltype(shape(dst_v))&gt;::value)</code> |
| <a id="decision-844a01886469"></a><code>shape&lt;0&gt;(src_c) == shape&lt;0&gt;(src)</code> | <code>cute::copy 当 (SrcLayout::rank == 1) / (is_static&lt;decltype(shape(src_v))&gt;::value &amp;&amp; is_static&lt;decltype(shape(dst_v))&gt;::value)</code> |
| <a id="decision-f5b10b4be642"></a><code>size(common_domain_src) == Int&lt;vec_elem*vec_thrs&gt;{}</code> | <code>cute::cooperative_copy 当 (total_elem % NumThreads != 0)</code> |
| <a id="decision-6a549dc315fb"></a><code>size(copy_a) == size(mma)</code> | <code>gemm_device</code> |
| <a id="decision-a0fa8affa89d"></a><code>size(copy_b) == size(mma)</code> | <code>gemm_device</code> |
| <a id="decision-e459434ecfc4"></a><code>size(idx) == 4</code> | <code>cute::TMA_LOAD_GATHER_Unpack::copy_unpack</code> |
| <a id="decision-5ffb606ff1e8"></a><code>size(rD) == Int&lt;RegNumD&gt;{}</code> | <code>cute::MULTIMEM_LDREDUCE_Unpack::copy_unpack</code> |
| <a id="decision-98fe13041907"></a><code>size(rD) == Int&lt;RegNumDst&gt;{}</code> | <code>cute::copy_unpack</code> |
| <a id="decision-52256f3bebac"></a><code>size(rS) == Int&lt;RegNumS&gt;{}</code> | <code>cute::MULTIMEM_RED_Unpack::copy_unpack</code> |
| <a id="decision-1ab310171175"></a><code>size(rS) == Int&lt;RegNumSrc&gt;{}</code> | <code>cute::copy_unpack</code> |
| <a id="decision-c4338ed58c19"></a><code>size(slayout) % cosize(cta_t_map) == Int&lt;0&gt;{}</code> | <code>cute::detail::make_tma_copy_im2col</code> |
| <a id="decision-d05f60d74fa8"></a><code>size(slayout) == size(cta_v_map)</code> | <code>cute::detail::construct_tma_gbasis</code> |
| <a id="decision-0517dfc72983"></a><code>size(src) == size(dst)</code> | <code>cute::cooperative_copy</code> |
| <a id="decision-fce24fb0a4c8"></a><code>size&lt;0&gt;(Cos) == size&lt;0&gt;(Sin)</code> | <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> |
| <a id="decision-8d81fa61bf54"></a><code>size&lt;0&gt;(S) == size&lt;0&gt;(Cos)</code> | <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> |
| <a id="decision-55445b7e1809"></a><code>size&lt;0&gt;(S) == size&lt;0&gt;(D)</code> | <code>FLASH_NAMESPACE::copy</code> <br> <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> <br> <code>FLASH_NAMESPACE::copy_w_min_idx</code> <br> <code>kerutils::copy_pred</code> <br> <code>nvfp4_attention::copy</code> |
| <a id="decision-fa1616544c9b"></a><code>size&lt;0&gt;(ValLayoutDst{}) == size(ThrID{})</code> | <code>copy_atom.hpp</code> <br> <code>cute</code> |
| <a id="decision-fa5eeb709ff1"></a><code>size&lt;0&gt;(ValLayoutRef{}) == size(ThrID{})</code> | <code>copy_atom.hpp</code> <br> <code>cute</code> |
| <a id="decision-c519d0106b6b"></a><code>size&lt;0&gt;(ValLayoutSrc{}) == size(ThrID{})</code> | <code>copy_atom.hpp</code> <br> <code>cute</code> |
| <a id="decision-9a42e497c5a2"></a><code>size&lt;0&gt;(atensor) == size&lt;1&gt;(LayoutA_TV{})</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_A</code> |
| <a id="decision-7cfcc6c20df4"></a><code>size&lt;0&gt;(btensor) == size&lt;1&gt;(LayoutB_TV{})</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_B</code> |
| <a id="decision-744c36f1449f"></a><code>size&lt;0&gt;(ctensor) == size&lt;1&gt;(LayoutC_TV{})</code> | <code>cute::MMA_Atom&lt;MMA_Traits&lt;Args...&gt;&gt;::make_fragment_C</code> |
| <a id="decision-c6c106b019c8"></a><code>size&lt;0&gt;(src) == size&lt;0&gt;(dst)</code> | <code>nvfp4_attention::OutputWriter::copy_with_predicate</code> |
| <a id="decision-a25b95f501f4"></a><code>size&lt;0&gt;(u128_tensor) % Int&lt;8&gt;{} == Int&lt;0&gt;{}</code> | <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN) / (MajorMode == UMMA::Major::K)</code> |
| <a id="decision-9c739a9c7148"></a><code>size&lt;1&gt;(S) == size&lt;1&gt;(Cos)</code> | <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> |
| <a id="decision-9dd536eeac0a"></a><code>size&lt;1&gt;(S) == size&lt;1&gt;(D)</code> | <code>FLASH_NAMESPACE::copy</code> <br> <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> <br> <code>FLASH_NAMESPACE::copy_w_min_idx</code> <br> <code>kerutils::copy_pred</code> <br> <code>nvfp4_attention::copy</code> |
| <a id="decision-8b4773628301"></a><code>size&lt;1&gt;(S) == size&lt;1&gt;(Sin)</code> | <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> |
| <a id="decision-9defe663d9b4"></a><code>size&lt;1&gt;(src) == size&lt;1&gt;(dst)</code> | <code>nvfp4_attention::OutputWriter::copy_with_predicate</code> |
| <a id="decision-52f0d0011d8e"></a><code>size&lt;1&gt;(src_c) == size&lt;1&gt;(dst_c)</code> | <code>copy.hpp</code> |
| <a id="decision-1903e69ce8d5"></a><code>size&lt;1&gt;(src_n) == size&lt;1&gt;(dst_n)</code> | <code>copy.hpp</code> |
| <a id="decision-f866b9b19df4"></a><code>size&lt;1&gt;(src_v) == size&lt;1&gt;(dst_v)</code> | <code>copy.hpp</code> |
| <a id="decision-a4de5c9f3cfd"></a><code>size&lt;1&gt;(tAgA) == size&lt;1&gt;(tAsA)</code> | <code>gemm_device</code> |
| <a id="decision-7729675f4363"></a><code>size&lt;1&gt;(tBgB) == size&lt;1&gt;(tBsB)</code> | <code>gemm_device</code> |
| <a id="decision-5a714e7c2a9e"></a><code>size&lt;2&gt;(S) == size&lt;2&gt;(Cos)</code> | <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> |
| <a id="decision-80e95cd92e4b"></a><code>size&lt;2&gt;(S) == size&lt;2&gt;(D)</code> | <code>FLASH_NAMESPACE::copy</code> <br> <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> <br> <code>FLASH_NAMESPACE::copy_w_min_idx</code> <br> <code>kerutils::copy_pred</code> <br> <code>nvfp4_attention::copy</code> |
| <a id="decision-48821f19bb01"></a><code>size&lt;2&gt;(S) == size&lt;2&gt;(Sin)</code> | <code>FLASH_NAMESPACE::copy_rotary_contiguous</code> <br> <code>FLASH_NAMESPACE::copy_rotary_interleaved</code> |
| <a id="decision-f55c6638f173"></a><code>size&lt;2&gt;(src) == size&lt;2&gt;(dst)</code> | <code>nvfp4_attention::OutputWriter::copy_with_predicate</code> |
| <a id="decision-657c50873698"></a><code>size&lt;2&gt;(tAgA) == size&lt;2&gt;(tAsA)</code> | <code>gemm_device</code> |
| <a id="decision-39a03a0abf48"></a><code>size&lt;2&gt;(tBgB) == size&lt;2&gt;(tBsB)</code> | <code>gemm_device</code> |
| <a id="decision-a5c65e8e083c"></a><code>stride_00 == expected_stride_00</code> | <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN)</code> <br> <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN) / (MajorMode == UMMA::Major::K)</code> |
| <a id="decision-a80e04639c6f"></a><code>stride_10 == expected_stride_10</code> | <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN)</code> <br> <code>cute::UMMA::make_umma_desc 当 (MajorMode == UMMA::Major::MN) / (MajorMode == UMMA::Major::K)</code> |
| <a id="decision-5e4451732125"></a><code>vec_bits % elem_bits == 0</code> | <code>cute::cooperative_copy 当 (total_elem % NumThreads != 0)</code> <br> <code>cute::cooperative_copy 当 (total_elem % NumThreads != 0) / (common_elem &gt; 1 &amp;&amp; MaxVecBits &gt; elem_bits)</code> |
| <a id="decision-5c7d2de2b73d"></a><code>vec_bits &gt;= 8</code> | <code>cute::cooperative_copy 当 (total_elem % NumThreads != 0)</code> |

固定源码示例。[rotary.h L100](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/rotary.h#L100) · [rotary.h L101](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/rotary.h#L101)

<a id="decide-values"></a>

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b58f79151dc8"></a><code>kNumSwizzleAtomRows = 8</code> | <code>constexpr uint32_t kNumSwizzleAtomRows = 8 → 显式类型/枚举或初值</code> |

固定源码示例。[sm100_store_cd_swap_ab.cuh L37](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/epilogue/sm100_store_cd_swap_ab.cuh#L37)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-095ccc0374e6"></a><code>(CUDA_BARRIER_ENABLED &amp;&amp; defined(CUTLASS_ENABLE_GDC_FOR_SM100) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; \</code> | <code>#if (CUDA_BARRIER_ENABLED &amp;&amp; defined(CUTLASS_ENABLE_GDC_FOR_SM100) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; \ → !defined(CUTLASS_GDC_ENABLED)；((__CUDA_ARCH__ == 1000 &amp;&amp; \</code> |

固定源码示例。[grid_dependency_control.h L37](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/arch/grid_dependency_control.h#L37)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-70bc442b08a1"></a><code>(defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000))</code> | <code>#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ &gt;= 1000)) → #pragma unroll</code> |

固定源码示例。[tma_copy.cuh L37](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/common/tma_copy.cuh#L37)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-6bee7d35d5ca"></a><code>size&lt;1&gt;(tCsA) == size&lt;1&gt;(tCrA_copy_view)</code> | <code>CUTE_STATIC_ASSERT_V(size&lt;1&gt;(tCsA) == size&lt;1&gt;(tCrA_copy_view)) → 按该检查宏判断</code> |
| <a id="decision-1b4b3bc8040e"></a><code>size&lt;2&gt;(tCsA) == size&lt;2&gt;(tCrA_copy_view)</code> | <code>CUTE_STATIC_ASSERT_V(size&lt;2&gt;(tCsA) == size&lt;2&gt;(tCrA_copy_view)) → 按该检查宏判断</code> |

固定源码示例。[sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp L960](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/gemm/collective/sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp#L960) · [sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp L961](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/gemm/collective/sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp#L961)
