# FlashInfer 输入、布局和后端的拒绝条件

同一版 FlashInfer 的 plan、run 和内部校验器分别处理哪些条件，可从下列八组真实调用回查。每行对应一个调用者，展开后可看到该分支先决条件、同种失败的输入组合与最短源区间。各谓词以执行到该处为前提，任一成立即触发该项异常。assert 项则列调用者必须满足的条件。通过局部检查后仍需验证后端和设备结果。

[注意力和 GEMM 分发](attention-and-gemm-dispatch.md) · [Wiki 入口](../../README.md#by-problem)

## decode 与 paged KV

输入 cache 是 uint8 时先确认随块 scale、后端与返回的 LSE 约定；普通半精度 KV 的路径不提供这些信息。

<details>
<summary>TrtllmGenDecodeModule._paged_run</summary>

-  若 <code>isinstance(bmm1_scale, torch.Tensor)</code>，须分别满足。<a id="guard-868254f7a3fe"></a><code>bmm1_scale.dtype == torch.float32</code> [原行 2286](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2284-L2286)。
-  若 <code>isinstance(bmm2_scale, torch.Tensor)</code>，须分别满足。<a id="guard-43b9bce4d655"></a><code>bmm2_scale.dtype == torch.float32</code> [原行 2289](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2287-L2289)。
- 须分别满足。<a id="guard-9ee8c65657ef"></a><code>len(query.size()) == 4</code> [原行 2291](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2289-L2291)。

</details>

<details>
<summary>paged_run</summary>

- 须分别满足。<a id="guard-ca6c6a017a40"></a><code>paged_kv_cache is not None</code> [原行 2403](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2401-L2403)；<a id="guard-e8b2c6290669"></a><code>num_qo_heads is not None</code> [原行 2404](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2402-L2404)；<a id="guard-f7c78d7ed8c4"></a><code>num_kv_heads is not None</code> [原行 2405](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2403-L2405)；<a id="guard-8f99e19e58d4"></a><code>block_tables is not None</code> [原行 2406](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2404-L2406)；<a id="guard-8fa2b7e8be44"></a><code>kv_lens_buffer is not None</code> [原行 2407](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2405-L2407)；<a id="guard-389931c9ef4e"></a><code>page_size is not None</code> [原行 2408](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2406-L2408)；<a id="guard-05e729dae96e"></a><code>max_kv_len is not None</code> [原行 2409](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2407-L2409)；<a id="guard-938fe8d9a083"></a><code>workspace_size &gt; 0</code> [原行 2411](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2409-L2411)。

</details>

<details>
<summary>trtllm_batch_decode_with_kv_cache</summary>

-  若 <code>not (isinstance(kv_cache, tuple))</code> 且 <code>not (kv_cache.shape[1] == 1)</code>，须分别满足。<a id="guard-21180c5e46e1"></a><code>kv_cache.shape[1] == 2</code> [原行 2690](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2688-L2692)。
-  若 <code>is_nvfp4_kvcache</code>，须分别满足。<a id="guard-571d18ca6d6e"></a><code>k_block_scales.dtype == torch.float8_e4m3fn and v_block_scales.dtype == torch.float8_e4m3fn</code> [原行 2719](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2717-L2722)。
-  若 <code>not (backend == &#x27;xqa&#x27;)</code> 且 <code>backend == &#x27;trtllm-gen&#x27;</code> 且 <code>out_dtype == &#x27;nvfp4&#x27; or (out_dtype is None and isinstance(out, FP4Tensor))</code>，须分别满足。<a id="guard-6c09a4faa06e"></a><code>query.dtype == torch.float8_e4m3fn</code> [原行 2798](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2796-L2800)；<a id="guard-e5d0376de028"></a><code>o_sf_scale is not None</code> [原行 2801](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2799-L2801)；<a id="guard-46a3a28c1718"></a><code>out_dtype == &#x27;nvfp4&#x27;</code> [原行 2830](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2828-L2830)；<a id="guard-71db74cb41b2"></a><code>isinstance(out, torch.Tensor)</code> [原行 2831](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2829-L2831)。
-  若 <code>not (backend == &#x27;xqa&#x27;)</code> 且 <code>backend == &#x27;trtllm-gen&#x27;</code> 且 <code>not (out_dtype == &#x27;nvfp4&#x27; or (out_dtype is None and isinstance(out, FP4Tensor)))</code> 且 <code>isinstance(out_dtype, torch.dtype) or out_dtype is None</code>，须分别满足。<a id="guard-d6609a95205d"></a><code>o_sf_scale is None</code> [原行 2858](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2856-L2858)。
-  若 <code>not (backend == &#x27;xqa&#x27;)</code> 且 <code>backend == &#x27;trtllm-gen&#x27;</code> 且 <code>isinstance(bmm1_scale, torch.Tensor)</code>，须分别满足。<a id="guard-b184b24f5765"></a><code>bmm1_scale.dtype == torch.float32</code> [原行 2872](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2870-L2872)。
-  若 <code>not (backend == &#x27;xqa&#x27;)</code> 且 <code>backend == &#x27;trtllm-gen&#x27;</code> 且 <code>isinstance(bmm2_scale, torch.Tensor)</code>，须分别满足。<a id="guard-57c3099b82b5"></a><code>bmm2_scale.dtype == torch.float32</code> [原行 2875](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L2873-L2875)。

</details>

<details>
<summary>xqa_batch_decode_with_kv_cache</summary>

-  若 <code>not (isinstance(kv_cache, tuple))</code> 且 <code>not (kv_cache.shape[1] == 1)</code>，须分别满足。<a id="guard-76a3314888a1"></a><code>kv_cache.shape[1] == 2</code> [原行 3042](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L3040-L3044)。
-  若 <code>kv_cache_sf is not None</code> 且 <code>not (isinstance(kv_cache_sf, tuple))</code>，须分别满足。<a id="guard-f7c88dacbcb2"></a><code>kv_cache_sf.shape[1] == 2</code> [原行 3055](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/decode.py#L3053-L3057)。

</details>

## prefill 与 paged/ragged KV

分别确认 Q、K/V 是 packed tensor、分开的张量还是分页缓存。paged 路径还需要页表和最后一页长度等元数据；不要把 decode 的单 token 维度套在 prefill 上。

<details>
<summary>BatchPrefillWithPagedKVCacheWrapper.__init__</summary>

- 以下任一条件会抛 <code>NotImplementedError</code>。<a id="guard-abefbc054367"></a><code>backend == &#x27;cute-dsl&#x27;</code> [原行 1650](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1648-L1653)。
-  若 <code>backend == &#x27;cudnn&#x27;</code>，须分别满足。<a id="guard-f213f919be79"></a><code>kv_layout == &#x27;NHD&#x27;</code> [原行 1670](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1668-L1670)。
-  若 <code>use_cuda_graph</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-20450103eb3a"></a><code>not torch.is_tensor(qo_indptr_buf)</code> [原行 1694](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1692-L1696)；<a id="guard-c2508a0110ec"></a><code>not torch.is_tensor(paged_kv_indptr_buf)</code> [原行 1698](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1696-L1700)；<a id="guard-d14a1505fbf9"></a><code>not torch.is_tensor(paged_kv_indices_buf)</code> [原行 1702](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1700-L1704)；<a id="guard-f2da1f3e2f56"></a><code>not torch.is_tensor(paged_kv_last_page_len_buf)</code> [原行 1706](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1704-L1708)；<a id="guard-16ebe9305e1f"></a><code>len(paged_kv_indptr_buf) != self._fixed_batch_size + 1</code> [原行 1711](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1709-L1713)；<a id="guard-dacaf869fc94"></a><code>len(paged_kv_last_page_len_buf) != self._fixed_batch_size</code> [原行 1715](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1713-L1717)。

</details>

<details>
<summary>BatchPrefillWithPagedKVCacheWrapper.plan</summary>

-  若 <code>self.is_cuda_graph_enabled</code> 且 <code>not (self._max_total_num_rows is None)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-490f7e23e64e"></a><code>total_num_rows &gt; self._max_total_num_rows</code> [原行 1996](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1994-L2001)。
-  若 <code>self.is_cuda_graph_enabled</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-2d5312c708c4"></a><code>len(paged_kv_indices) &gt; len(self._paged_kv_indices_buf)</code> [原行 2012](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2010-L2014)。
-  若 <code>self.is_cuda_graph_enabled</code> 且 <code>packed_custom_mask is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-8b930e2931a5"></a><code>not torch.is_tensor(self._custom_mask_buf)</code> [原行 2028](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2026-L2030)；<a id="guard-ad262447fb31"></a><code>not torch.is_tensor(self._mask_indptr_buf)</code> [原行 2032](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2030-L2034)。
-  若 <code>self._backend == &#x27;trtllm-gen&#x27;</code>，以下任一条件会抛 <code>NotImplementedError</code>。<a id="guard-793925c31f7d"></a><code>not causal and window_left &gt;= 0</code> [原行 2105](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2103-L2108)。

</details>

<details>
<summary>BatchPrefillWithPagedKVCacheWrapper.run</summary>

-  若 <code>not (self._backend == &#x27;cudnn&#x27;)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-2f3de236b8f2"></a><code>q.size(0) != self._qo_indptr_last</code> [原行 2357](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2355-L2361)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-f29a1fb5a762"></a><code>(k_cache.dtype == torch.uint8 or v_cache.dtype == torch.uint8) and kv_cache_sf is None</code> [原行 2366](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2364-L2366)；<a id="guard-ead43a6fa2b7"></a><code>out is not None and out.dtype != o_dtype</code> [原行 2375](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2373-L2377)。

</details>

<details>
<summary>BatchPrefillWithRaggedKVCacheWrapper.__init__</summary>

-  若 <code>use_cuda_graph</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-c1eb4b1e234b"></a><code>not torch.is_tensor(qo_indptr_buf)</code> [原行 2817](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2815-L2819)；<a id="guard-1a6024ddcba8"></a><code>not torch.is_tensor(kv_indptr_buf)</code> [原行 2821](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2819-L2823)；<a id="guard-370bfb12c31e"></a><code>len(kv_indptr_buf) != self._fixed_batch_size + 1</code> [原行 2826](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2824-L2830)。

</details>

<details>
<summary>BatchPrefillWithRaggedKVCacheWrapper.plan</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-651858c84881"></a><code>len(kv_indptr) != batch_size + 1</code> [原行 3040](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3038-L3042)。
-  若 <code>self.is_cuda_graph_enabled</code> 且 <code>not (self._max_total_num_rows is None)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-fc924e995d2b"></a><code>total_num_rows &gt; self._max_total_num_rows</code> [原行 3064](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3062-L3069)。
-  若 <code>self.is_cuda_graph_enabled</code> 且 <code>packed_custom_mask is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-061ba6db29b8"></a><code>not torch.is_tensor(self._custom_mask_buf)</code> [原行 3082](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3080-L3084)；<a id="guard-4df8b8da9735"></a><code>not torch.is_tensor(self._mask_indptr_buf)</code> [原行 3086](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3084-L3088)。
-  若 <code>self._backend == &#x27;cute-dsl&#x27;</code>，以下任一条件会抛 <code>NotImplementedError</code>。<a id="guard-bc67486fbd2a"></a><code>custom_mask is not None or packed_custom_mask is not None</code> [原行 3130](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3128-L3132)；<a id="guard-82b655f43f61"></a><code>head_dim_vo is not None and head_dim_vo != head_dim_qk</code> [原行 3134](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3132-L3136)；<a id="guard-6d52b931d3d8"></a><code>self._kv_layout == &#x27;HND&#x27;</code> [原行 3138](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3136-L3138)。

</details>

<details>
<summary>BatchPrefillWithRaggedKVCacheWrapper.run</summary>

-  若 <code>not (self._backend == &#x27;cudnn&#x27;)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-2f68ca105596"></a><code>q.size(0) != self._qo_indptr_last</code> [原行 3394](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3392-L3398)。
-  若 <code>self._backend == &#x27;cute-dsl&#x27;</code>，以下任一条件会抛 <code>NotImplementedError</code>。<a id="guard-44e2babf2945"></a><code>return_lse</code> [原行 3459](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3457-L3461)；<a id="guard-f46315f1faff"></a><code>any((s is not None for s in (q_scale, k_scale, v_scale, o_scale)))</code> [原行 3463](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3461-L3465)。

</details>

<details>
<summary>_compute_mask_indptr</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-d81ed4efe70d"></a><code>len(qo_indptr) != len(kv_indptr)</code> [原行 2612](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L2610-L2612)。

</details>

<details>
<summary>_compute_page_mask_indptr</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-04d7337ffa62"></a><code>len(qo_indptr) != len(paged_kv_indptr)</code> [原行 1450](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1448-L1452)。

</details>

<details>
<summary>_paged_run</summary>

-  若 <code>isinstance(bmm1_scale, torch.Tensor)</code>，须分别满足。<a id="guard-01cccd317533"></a><code>bmm1_scale.dtype == torch.float32</code> [原行 251](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L249-L251)。
-  若 <code>isinstance(bmm2_scale, torch.Tensor)</code>，须分别满足。<a id="guard-e466c4ac647c"></a><code>bmm2_scale.dtype == torch.float32</code> [原行 254](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L252-L254)。

</details>

<details>
<summary>fmha_v2_prefill_deepseek</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-11d11c1447d8"></a><code>not is_sm12x_supported(query.device)</code> [原行 4485](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4483-L4485)。
- 须分别满足。<a id="guard-20d5ffd8ade7"></a><code>query.shape[3] == 192 and key.shape[3] == 192 and (value.shape[3] == 128)</code> [原行 4486](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4484-L4488)。

</details>

<details>
<summary>get_fmha_module</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-d98b9d92f429"></a><code>not (is_sm100a_supported(device) or is_sm110a_supported(device))</code> [原行 131](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L129-L135)。

</details>

<details>
<summary>paged_run</summary>

-  若 <code>backend == &#x27;trtllm-gen&#x27;</code>，须分别满足。<a id="guard-032df7fbf99a"></a><code>num_qo_heads is not None</code> [原行 681](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L679-L681)；<a id="guard-db8e7e3fcbb0"></a><code>num_kv_heads is not None</code> [原行 682](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L680-L682)；<a id="guard-255bf068631d"></a><code>block_tables is not None</code> [原行 683](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L681-L683)；<a id="guard-b02bc0dce025"></a><code>kv_lens_buffer is not None</code> [原行 684](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L682-L684)；<a id="guard-3a83b2597078"></a><code>page_size is not None</code> [原行 685](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L683-L685)；<a id="guard-f7892652071e"></a><code>max_kv_len is not None</code> [原行 686](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L684-L686)；<a id="guard-000c79931b5e"></a><code>workspace_size &gt; 0</code> [原行 691](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L689-L691)。
-  若 <code>not (backend == &#x27;trtllm-gen&#x27;)</code> 且 <code>backend == &#x27;fa2&#x27;</code>，须分别满足。<a id="guard-343cfb8137ae"></a><code>not is_float8(q)</code> [原行 719](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L717-L719)。

</details>

<details>
<summary>single_prefill_with_kv_cache</summary>

-  若 <code>is_float8(q)</code>，须分别满足。<a id="guard-904391aefb4f"></a><code>q.dtype == k.dtype == v.dtype</code> [原行 1341](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1339-L1341)；<a id="guard-19afdd39c821"></a><code>q.shape[-1] == k.shape[-1] == v.shape[-1]</code> [原行 1342](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L1340-L1342)。

</details>

<details>
<summary>trtllm_batch_context_with_kv_cache</summary>

- 以下任一条件会抛 <code>NotImplementedError</code>。<a id="guard-19e932b78071"></a><code>not causal and window_left &gt;= 0</code> [原行 4247](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4245-L4250)。
-  若 <code>not (isinstance(kv_cache, tuple))</code> 且 <code>not (kv_cache.shape[1] == 1)</code>，须分别满足。<a id="guard-bf7d2837fe84"></a><code>kv_cache.shape[1] == 2</code> [原行 4258](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4256-L4260)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-4cf824134eb6"></a><code>(k_cache.dtype == torch.uint8 or v_cache.dtype == torch.uint8) and kv_cache_sf is None</code> [原行 4268](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4266-L4268)。
-  若 <code>out_dtype == &#x27;nvfp4&#x27; or (out_dtype is None and isinstance(out, FP4Tensor))</code>，须分别满足。<a id="guard-5d54ea5e291b"></a><code>query.dtype == torch.float8_e4m3fn</code> [原行 4294](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4292-L4296)；<a id="guard-696526fe56c0"></a><code>o_sf_scale is not None</code> [原行 4297](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4295-L4297)；<a id="guard-99e3392a16d9"></a><code>out_dtype == &#x27;nvfp4&#x27;</code> [原行 4326](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4324-L4326)；<a id="guard-daf918e7ca8b"></a><code>isinstance(out, torch.Tensor)</code> [原行 4327](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4325-L4327)。
-  若 <code>out_dtype == &#x27;nvfp4&#x27; or (out_dtype is None and isinstance(out, FP4Tensor))</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-2648095ae917"></a><code>o_sf_start_index &lt; 0 or o_sf_start_index + out.shape[0] &gt; out_scale_factor.shape[0]</code> [原行 4345](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4343-L4349)。
-  若 <code>not (out_dtype == &#x27;nvfp4&#x27; or (out_dtype is None and isinstance(out, FP4Tensor)))</code> 且 <code>isinstance(out_dtype, torch.dtype) or out_dtype is None</code>，须分别满足。<a id="guard-85fbef534a98"></a><code>o_sf_scale is None</code> [原行 4352](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4350-L4352)。
-  若 <code>not (out_dtype == &#x27;nvfp4&#x27; or (out_dtype is None and isinstance(out, FP4Tensor)))</code> 且 <code>isinstance(out_dtype, torch.dtype) or out_dtype is None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-817be45cb2cd"></a><code>out_dtype not in (query.dtype, torch.float16, torch.bfloat16)</code> [原行 4360](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4358-L4360)。
-  若 <code>not (out_dtype == &#x27;nvfp4&#x27; or (out_dtype is None and isinstance(out, FP4Tensor)))</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-fc7b7d08129d"></a><code>not (isinstance(out_dtype, torch.dtype) or out_dtype is None)</code> [原行 4363](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4361-L4363)。
-  若 <code>isinstance(bmm1_scale, torch.Tensor)</code>，须分别满足。<a id="guard-3df4b041baf3"></a><code>bmm1_scale.dtype == torch.float32</code> [原行 4366](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4364-L4366)。
-  若 <code>isinstance(bmm2_scale, torch.Tensor)</code>，须分别满足。<a id="guard-c35b958e9c1d"></a><code>bmm2_scale.dtype == torch.float32</code> [原行 4369](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4367-L4369)。

</details>

<details>
<summary>trtllm_fmha_v2_prefill</summary>

-  若 <code>input_layout == &#x27;PACKED_QKV&#x27;</code>，须分别满足。<a id="guard-cc515b9cf3be"></a><code>isinstance(qkv, torch.Tensor)</code> [原行 4638](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4636-L4638)。
-  若 <code>input_layout == &#x27;PACKED_QKV&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-a72deefd9c37"></a><code>qkv.dim() != 4 or qkv.shape[1] != 3</code> [原行 4640](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4638-L4642)。
-  若 <code>not (input_layout == &#x27;PACKED_QKV&#x27;)</code> 且 <code>input_layout == &#x27;CONTIGUOUS_Q_KV&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-9c02e7422358"></a><code>kv_cache.dim() != 4 or kv_cache.shape[1] != 2</code> [原行 4649](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4647-L4651)。
-  若 <code>not (input_layout == &#x27;PACKED_QKV&#x27;)</code> 且 <code>not (input_layout == &#x27;CONTIGUOUS_Q_KV&#x27;)</code> 且 <code>input_layout == &#x27;Q_PAGED_KV_NHD&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-80deef31c4b8"></a><code>paged_kv.dim() != 5 or paged_kv.shape[1] != 2</code> [原行 4658](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4656-L4660)。
-  若 <code>not (input_layout == &#x27;PACKED_QKV&#x27;)</code> 且 <code>not (input_layout == &#x27;CONTIGUOUS_Q_KV&#x27;)</code> 且 <code>not (input_layout == &#x27;Q_PAGED_KV_NHD&#x27;)</code> 且 <code>input_layout == &#x27;Q_PAGED_KV_HND&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-990c4ea14d8c"></a><code>paged_kv.dim() != 5 or paged_kv.shape[1] != 2</code> [原行 4666](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4664-L4668)；<a id="guard-1a85cd8ebb98"></a><code>block_tables is None</code> [原行 4671](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4669-L4673)。
-  若 <code>not (input_layout == &#x27;PACKED_QKV&#x27;)</code> 且 <code>not (input_layout == &#x27;CONTIGUOUS_Q_KV&#x27;)</code> 且 <code>not (input_layout == &#x27;Q_PAGED_KV_NHD&#x27;)</code> 且 <code>not (input_layout == &#x27;Q_PAGED_KV_HND&#x27;)</code> 且 <code>input_layout == &#x27;SEPARATE_Q_K_V&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-35bccfc9c83f"></a><code>hasattr(torch, &#x27;float8_e4m3fn&#x27;) and query.dtype == torch.float8_e4m3fn</code> [原行 4678](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4676-L4681)；<a id="guard-30bd87f5e93e"></a><code>logits_soft_cap_scale is not None and logits_soft_cap_scale &gt; 0</code> [原行 4683](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4681-L4686)。
-  若 <code>not (input_layout == &#x27;PACKED_QKV&#x27;)</code> 且 <code>not (input_layout == &#x27;CONTIGUOUS_Q_KV&#x27;)</code> 且 <code>not (input_layout == &#x27;Q_PAGED_KV_NHD&#x27;)</code> 且 <code>not (input_layout == &#x27;Q_PAGED_KV_HND&#x27;)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-f18d99ee9e31"></a><code>not (input_layout == &#x27;SEPARATE_Q_K_V&#x27;)</code> [原行 4688](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4686-L4691)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-091eae05935f"></a><code>(uses_sliding_window or uses_chunked) and is_non_causal</code> [原行 4723](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4721-L4726)；<a id="guard-cec84bd4959d"></a><code>uses_chunked and is_sm12x_supported(query.device)</code> [原行 4734](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4732-L4739)。
-  若 <code>is_e4m3</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-0cc447b4ffe6"></a><code>is_sm12x_supported(query.device)</code> [原行 4764](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4762-L4767)。

</details>

<details>
<summary>trtllm_ragged_attention_deepseek</summary>

-  若 <code>not (out is None)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-9253103e1a99"></a><code>tuple(out.shape) != expected_shape</code> [原行 3967](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3965-L3969)；<a id="guard-85d79766ee93"></a><code>query.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and out.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)</code> [原行 3974](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3972-L3977)。
-  若 <code>backend == &#x27;cute-dsl&#x27;</code>，须分别满足。<a id="guard-750f0db3cd42"></a><code>query.dtype in _SUPPORTED_DTYPES</code> [原行 3992](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3990-L3994)；<a id="guard-61b9ccb93933"></a><code>not isinstance(bmm1_scale, torch.Tensor)</code> [原行 3996](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3994-L3998)；<a id="guard-266bf5a94565"></a><code>not isinstance(bmm2_scale, torch.Tensor)</code> [原行 3999](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L3997-L4001)；<a id="guard-8dc39966eee1"></a><code>sum(num_elts_per_sage_attn_blk) == 0</code> [原行 4002](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4000-L4004)。
-  若 <code>not (backend == &#x27;cute-dsl&#x27;)</code> 且 <code>isinstance(bmm1_scale, torch.Tensor)</code>，须分别满足。<a id="guard-90cbc989a91f"></a><code>bmm1_scale.dtype == torch.float32</code> [原行 4038](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4036-L4038)。
-  若 <code>not (backend == &#x27;cute-dsl&#x27;)</code> 且 <code>isinstance(bmm2_scale, torch.Tensor)</code>，须分别满足。<a id="guard-7628155ab6c8"></a><code>bmm2_scale.dtype == torch.float32</code> [原行 4041](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/prefill.py#L4039-L4041)。

</details>

## MLA 描述符、缓存与分片

DSv4 sparse MLA 校验器要求 head_dim=512，头数在 8、16、32、64、128 内。稀疏索引为 int32，最后一维至少为 128 并能被 4 整除。因此宽 127 与 130 分别会因长度不足与非 4 对齐拒绝；宽 132 只说明这两项通过。

<details>
<summary>BatchMLAPagedAttentionWrapper.plan</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-ab1bd162b08a"></a><code>kv_data_type not in _SUPPORTED_MLA_KV_DTYPES</code> [原行 1605](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1603-L1608)。
-  若 <code>kv_data_type == torch.float8_e4m3fn</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-582949a55496"></a><code>self._backend != &#x27;fa3&#x27;</code> [原行 1611](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1609-L1614)；<a id="guard-7a2d5c255abb"></a><code>q_data_type != torch.bfloat16</code> [原行 1626](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1624-L1629)；<a id="guard-5e569a298897"></a><code>head_dim_ckv != 512 or head_dim_kpe != 64</code> [原行 1632](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1630-L1636)。

</details>

<details>
<summary>BatchMLAPagedAttentionWrapper.run</summary>

-  若 <code>self._backend == &#x27;cutlass&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-f588893a3322"></a><code>return_lse</code> [原行 1793](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1791-L1793)；<a id="guard-a264ba184028"></a><code>ckv_scale is not None or kpe_scale is not None</code> [原行 1799](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1797-L1802)。
-  若 <code>self._backend == &#x27;cutlass&#x27;</code> 且 <code>o_scale is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-caf5cba72e3d"></a><code>not math.isfinite(output_scale) or output_scale &lt;= 0.0</code> [原行 1808](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1806-L1810)；<a id="guard-d237b361a6f0"></a><code>out.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)</code> [原行 1819](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1817-L1821)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-7272b15e7cd4"></a><code>o_scale is not None</code> [原行 1846](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1844-L1848)；<a id="guard-48e9fcf68b8a"></a><code>q_nope.dtype != self._q_data_type</code> [原行 1854](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1852-L1857)；<a id="guard-df01d9b839ce"></a><code>q_pe.dtype != self._q_data_type</code> [原行 1859](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1857-L1862)；<a id="guard-dc8c2a2f2ec1"></a><code>ckv_cache.dtype != self._kv_data_type</code> [原行 1864](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1862-L1867)；<a id="guard-f359cae79a84"></a><code>kpe_cache.dtype != self._kv_data_type</code> [原行 1869](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1867-L1872)。
-  若 <code>kv_is_fp8</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-74ca86d3ef64"></a><code>ckv_scale is None or kpe_scale is None</code> [原行 1878](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1876-L1880)；<a id="guard-7094829ae297"></a><code>not math.isfinite(ckv_scale_f) or ckv_scale_f &lt;= 0.0</code> [原行 1884](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1882-L1886)；<a id="guard-4e62ef1c3349"></a><code>not math.isfinite(kpe_scale_f) or kpe_scale_f &lt;= 0.0</code> [原行 1888](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1886-L1890)。
-  若 <code>not (kv_is_fp8)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-1babd3abbf70"></a><code>ckv_scale is not None or kpe_scale is not None</code> [原行 1893](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1891-L1895)。

</details>

<details>
<summary>_check_cutlass_shape</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-364f94591651"></a><code>q_nope_pe.ndim != 3</code> [原行 51](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L49-L51)；<a id="guard-1b572e8cdc65"></a><code>ckv_kpe_cache.ndim != 3</code> [原行 53](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L51-L53)；<a id="guard-b11833cb4ba7"></a><code>kv_len.ndim != 1</code> [原行 55](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L53-L55)；<a id="guard-8267f0acc9c0"></a><code>page_table.ndim != 2</code> [原行 57](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L55-L57)；<a id="guard-8097d1091de6"></a><code>B_q != B_block_table</code> [原行 69](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L67-L71)。
-  若 <code>block_num % (128</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-b16435e9114b"></a><code>block_num % (128 / block_size) != 0</code> [原行 73](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L71-L75)。

</details>

<details>
<summary>_check_dsv4_sparse_mla_inputs</summary>

-  若 <code>is_varlen_q</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-a50170c06973"></a><code>query.ndim != 3</code> [原行 819](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L817-L822)；<a id="guard-adda47622a2d"></a><code>cum_seq_lens_q.dtype != torch.int32</code> [原行 826](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L824-L828)；<a id="guard-f300d37cc644"></a><code>cum_seq_lens_q.ndim != 1</code> [原行 830](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L828-L832)。
-  若 <code>not (is_varlen_q)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-551a34a644f9"></a><code>query.ndim != 4</code> [原行 857](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L855-L857)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-7e6f90642a47"></a><code>query.dtype not in (torch.bfloat16, torch.float8_e4m3fn)</code> [原行 871](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L869-L874)；<a id="guard-6fbf0a4563c5"></a><code>head_dim != 512</code> [原行 876](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L874-L876)；<a id="guard-650e569a74c8"></a><code>num_heads not in (8, 16, 32, 64, 128)</code> [原行 878](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L876-L878)；<a id="guard-8e7a795c69b0"></a><code>sparse_indices is None or compressed_kv_cache is None or sparse_topk_lens is None</code> [原行 885](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L883-L887)；<a id="guard-16b17405be8e"></a><code>sparse_indices.dtype != torch.int32</code> [原行 889](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L887-L891)；<a id="guard-9cede0418543"></a><code>sparse_indices.ndim != 2</code> [原行 898](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L896-L900)；<a id="guard-582869108b48"></a><code>sparse_indices.shape[:-1] != sparse_indices_prefix_shape</code> [原行 902](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L900-L905)；<a id="guard-e16eb06e0d94"></a><code>sparse_indices.size(-1) &lt; 128</code> [原行 907](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L905-L910)；<a id="guard-14e331239255"></a><code>sparse_indices.size(-1) % 4 != 0</code> [原行 912](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L910-L915)。
-  若 <code>allow_sm120_packed_kv and swa_kv_cache.dtype == torch.uint8</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-91b8f1eeb6dc"></a><code>swa_kv_cache.size(-1) != 584</code> [原行 927](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L925-L930)。
-  若 <code>not (allow_sm120_packed_kv and swa_kv_cache.dtype == torch.uint8)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-b155eb6c1e1c"></a><code>swa_kv_cache.dtype != query.dtype</code> [原行 932](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L930-L935)。
-  若 <code>not (allow_sm120_packed_kv and swa_kv_cache.dtype == torch.uint8)</code> 且 <code>not (swa_kv_cache.dtype != query.dtype)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-36953e3d02cc"></a><code>swa_kv_cache.size(-1) != 512</code> [原行 937](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L935-L939)。
-  若 <code>allow_sm120_packed_kv and compressed_kv_cache.dtype == torch.uint8</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-4324c4dd27d6"></a><code>compressed_kv_cache.size(-1) != 584</code> [原行 951](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L949-L954)。
-  若 <code>not (allow_sm120_packed_kv and compressed_kv_cache.dtype == torch.uint8)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-b784db6e6773"></a><code>compressed_kv_cache.dtype != query.dtype</code> [原行 956](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L954-L959)。
-  若 <code>not (allow_sm120_packed_kv and compressed_kv_cache.dtype == torch.uint8)</code> 且 <code>not (compressed_kv_cache.dtype != query.dtype)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-d4f62da0a3c5"></a><code>compressed_kv_cache.size(-1) != 512</code> [原行 961](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L959-L963)。

</details>

<details>
<summary>_check_sm120_dsv4_kv_cache_layout</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-4b64ad1c443d"></a><code>kv_cache.ndim != 4</code> [原行 738](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L736-L738)。
-  若 <code>kv_layout == &#x27;HND&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-5ed4a8a1f3d0"></a><code>kv_cache.size(1) != 1</code> [原行 741](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L739-L744)。
-  若 <code>not (kv_layout == &#x27;HND&#x27;)</code> 且 <code>kv_layout == &#x27;NHD&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-7088b67f024f"></a><code>kv_cache.size(2) != 1</code> [原行 747](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L745-L750)。
-  若 <code>not (kv_layout == &#x27;HND&#x27;)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-5c83e4e65b48"></a><code>not (kv_layout == &#x27;NHD&#x27;)</code> [原行 752](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L750-L752)。

</details>

<details>
<summary>_check_sm120_sparse_v32_kv_cache</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-4dde5250af11"></a><code>kv_cache.dtype != torch.uint8</code> [原行 468](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L466-L471)。
-  若 <code>kv_cache.ndim == 3</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-7a0c8fad4736"></a><code>kv_cache.size(-1) != 656</code> [原行 474](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L472-L477)。
-  若 <code>kv_cache.ndim == 4</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-e5c6e7bb4262"></a><code>kv_cache.size(1) != 1 or kv_cache.size(-1) != 656</code> [原行 481](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L479-L485)。

</details>

<details>
<summary>_check_trtllm_gen_mla_shape</summary>

-  若 <code>not (query.ndim == 4)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-16a685bc1b97"></a><code>not (query.ndim == 3)</code> [原行 643](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L641-L643)。
-  若 <code>not (kv_cache.ndim == 3)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-26b99733545a"></a><code>kv_cache.ndim != 4</code> [原行 650](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L648-L650)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-07f8e8ef537e"></a><code>qk_head_dim != expected_qk_head_dim or ckv_dim != expected_qk_head_dim</code> [原行 668](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L666-L670)。
-  若 <code>sparse_mla_top_k &gt; 0</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-dceb4dd01e6f"></a><code>page_table_shape != expected_page_table_shape</code> [原行 680](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L678-L683)。
-  若 <code>not (sparse_mla_top_k &gt; 0)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-4caf49f42931"></a><code>num_seqs != B_block_table</code> [原行 690](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L688-L692)。
-  若 <code>not (sparse_mla_top_k &gt; 0)</code> 且 <code>block_num % (128</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-fd1e7792c00b"></a><code>block_num % (128 / block_size) != 0</code> [原行 694](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L692-L696)。

</details>

<details>
<summary>_normalize_dsv4_sparse_mla_kv_cache</summary>

-  若 <code>kv_cache.ndim == 3</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-8e17a8f057be"></a><code>kv_layout == &#x27;NHD&#x27;</code> [原行 708](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L706-L711)。
-  若 <code>not (kv_cache.ndim == 3)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-ba90b8b7656f"></a><code>kv_cache.ndim != 4</code> [原行 714](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L712-L714)。
-  若 <code>kv_layout == &#x27;HND&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-6f71c18833c5"></a><code>kv_cache.size(1) != 1</code> [原行 719](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L717-L719)。
-  若 <code>kv_layout == &#x27;NHD&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-deab281208aa"></a><code>kv_cache.size(2) != 1</code> [原行 724](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L722-L724)。

</details>

<details>
<summary>_normalize_dsv4_topk_lens</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-bbdf5f9cf2e5"></a><code>topk_lens.dtype != torch.int32</code> [原行 766](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L764-L766)；<a id="guard-d0e0b8ab8535"></a><code>topk_lens.ndim != 1</code> [原行 770](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L768-L770)；<a id="guard-d0d7dcd7ac92"></a><code>topk_lens.size(0) != sum_seq_q</code> [原行 772](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L770-L775)。

</details>

<details>
<summary>_normalize_sm120_sparse_v32_topk_length</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-15fdd3a3baf3"></a><code>seq_lens.dtype != torch.int32</code> [原行 500](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L498-L500)。

</details>

<details>
<summary>_normalize_sparse_mla_indices_and_lens</summary>

-  若 <code>indices.ndim == 3</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-1326a734cb76"></a><code>tuple(indices.shape) != expected_shape</code> [原行 189](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L187-L191)。
-  若 <code>not (indices.ndim == 3)</code> 且 <code>indices.ndim == 2</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-56e4a698e5c4"></a><code>tuple(indices.shape) != expected_shape</code> [原行 197](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L195-L200)。
-  若 <code>not (indices.ndim == 3)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-d05c91cb59bf"></a><code>not (indices.ndim == 2)</code> [原行 202](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L200-L202)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-0ffb760d89f9"></a><code>indices.dtype != torch.int32</code> [原行 206](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L204-L206)；<a id="guard-84fab89b01db"></a><code>lens.dtype != torch.int32</code> [原行 213](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L211-L213)。
-  若 <code>lens.ndim == 2</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-48252827bae1"></a><code>tuple(lens.shape) != expected_lens_shape</code> [原行 219](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L217-L222)。
-  若 <code>not (lens.ndim == 2)</code> 且 <code>lens.ndim == 1</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-7d8a9804c730"></a><code>tuple(lens.shape) != expected_lens_shape</code> [原行 227](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L225-L230)。
-  若 <code>not (lens.ndim == 2)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-155ae08c0a3d"></a><code>not (lens.ndim == 1)</code> [原行 232](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L230-L232)。

</details>

<details>
<summary>_trtllm_batch_decode_sparse_mla_dsv4_sm120</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-5d2086c902ab"></a><code>bmm2_scale != 1.0</code> [原行 1040](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1038-L1040)；<a id="guard-b19cd3bd0a24"></a><code>not (query.ndim in (3, 4))</code> [原行 1044](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1042-L1044)；<a id="guard-7a2bf442dd3f"></a><code>query.dtype != torch.bfloat16</code> [原行 1046](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1044-L1048)；<a id="guard-17965c0d9153"></a><code>head_dim != 512</code> [原行 1050](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1048-L1050)；<a id="guard-c1b1de5e133d"></a><code>num_heads not in (8, 16, 32, 64, 128)</code> [原行 1052](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1050-L1055)。
-  若 <code>swa_kv_cache.dtype == torch.uint8</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-1d07ff36a24b"></a><code>swa_kv_cache.size(-1) != 584</code> [原行 1064](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1062-L1067)。
-  若 <code>not (swa_kv_cache.dtype == torch.uint8)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-82ed4caad1dc"></a><code>swa_kv_cache.dtype != query.dtype</code> [原行 1069](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1067-L1072)。
-  若 <code>not (swa_kv_cache.dtype == torch.uint8)</code> 且 <code>not (swa_kv_cache.dtype != query.dtype)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-08375548cae0"></a><code>swa_kv_cache.size(-1) != 512</code> [原行 1074](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1072-L1076)。
-  若 <code>extra_sparse_indices is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-54402efbe779"></a><code>compressed_kv_cache is None</code> [原行 1091](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1089-L1093)。
-  若 <code>extra_sparse_indices is not None</code> 且 <code>compressed_kv_cache.dtype == torch.uint8</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-54455dac7970"></a><code>compressed_kv_cache.size(-1) != 584</code> [原行 1099](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1097-L1102)。
-  若 <code>extra_sparse_indices is not None</code> 且 <code>not (compressed_kv_cache.dtype == torch.uint8)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-51ad603cce7e"></a><code>compressed_kv_cache.dtype != query.dtype</code> [原行 1104](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1102-L1107)。
-  若 <code>extra_sparse_indices is not None</code> 且 <code>not (compressed_kv_cache.dtype == torch.uint8)</code> 且 <code>not (compressed_kv_cache.dtype != query.dtype)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-54a2c2eb164a"></a><code>compressed_kv_cache.size(-1) != 512</code> [原行 1109](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1107-L1112)。

</details>

<details>
<summary>_trtllm_batch_decode_sparse_mla_sm120</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-96650df77222"></a><code>not is_sm12x_supported(query.device)</code> [原行 362](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L360-L364)；<a id="guard-f23f81d3eb14"></a><code>query.ndim != 4</code> [原行 366](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L364-L366)；<a id="guard-2f6c33010713"></a><code>kv_cache.device != query.device</code> [原行 368](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L366-L370)；<a id="guard-4f8947311e4c"></a><code>workspace_buffer.device != query.device</code> [原行 372](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L370-L375)；<a id="guard-71f6816633c8"></a><code>head_dim not in (512, 576)</code> [原行 379](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L377-L382)；<a id="guard-e4d482ff115d"></a><code>num_heads &gt; 128</code> [原行 384](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L382-L384)。
-  若 <code>return_lse and lse is not None</code> 且 <code>not (tuple(lse.shape) == flat_lse_shape)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-01efc725be75"></a><code>not (tuple(lse.shape) == nested_lse_shape)</code> [原行 422](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L420-L425)。

</details>

<details>
<summary>_trtllm_batch_decode_sparse_mla_v32_sm120</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-cec0822ac502"></a><code>skip_softmax_threshold_scale_factor is not None</code> [原行 545](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L543-L545)；<a id="guard-d6f8b5a00e7a"></a><code>not uses_shared_paged_kv_idx</code> [原行 547](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L545-L550)；<a id="guard-3a18f7ebc5b7"></a><code>isinstance(bmm1_scale, torch.Tensor)</code> [原行 552](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L550-L552)；<a id="guard-afe12281f21c"></a><code>isinstance(bmm2_scale, torch.Tensor)</code> [原行 554](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L552-L554)；<a id="guard-8adf2ee45e78"></a><code>float(bmm2_scale) != 1.0</code> [原行 556](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L554-L556)；<a id="guard-934dcdb2ef21"></a><code>query.ndim != 4</code> [原行 558](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L556-L558)；<a id="guard-5c196d5c8082"></a><code>query.dtype != torch.bfloat16</code> [原行 560](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L558-L562)；<a id="guard-79f3a1120851"></a><code>kv_lora_rank != 512 or qk_rope_head_dim != 64 or query.size(-1) != 576</code> [原行 564](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L562-L569)；<a id="guard-be41430e2c38"></a><code>workspace_buffer.device != query.device</code> [原行 571](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L569-L574)；<a id="guard-84ce32c6b220"></a><code>block_tables.dtype != torch.int32</code> [原行 578](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L576-L580)；<a id="guard-69ff9eb7c58d"></a><code>block_tables.device != query.device</code> [原行 582](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L580-L585)；<a id="guard-78f0f9a09458"></a><code>tuple(block_tables.shape) != expected_block_tables_shape</code> [原行 588](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L586-L591)。

</details>

<details>
<summary>trtllm_batch_decode_sparse_mla_dsv4</summary>

-  若 <code>isinstance(bmm1_scale, torch.Tensor)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-9fd07a9048f7"></a><code>backend == &#x27;sparse&#x27;</code> [原行 1239](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1237-L1241)。
-  若 <code>isinstance(bmm1_scale, torch.Tensor)</code>，以下任一条件会抛 <code>TypeError</code>。<a id="guard-8fdc4d85cd1f"></a><code>bmm1_scale.dtype != torch.float32</code> [原行 1243](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1241-L1243)。
-  若 <code>isinstance(bmm2_scale, torch.Tensor)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-66c24908f82e"></a><code>backend == &#x27;sparse&#x27;</code> [原行 1247](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1245-L1249)。
-  若 <code>isinstance(bmm2_scale, torch.Tensor)</code>，以下任一条件会抛 <code>TypeError</code>。<a id="guard-a239afc9ec68"></a><code>bmm2_scale.dtype != torch.float32</code> [原行 1251](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1249-L1251)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-6438172ec516"></a><code>sparse_topk_lens is None or compressed_kv_cache is None or seq_lens is None</code> [原行 1280](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L1278-L1283)。

</details>

<details>
<summary>trtllm_batch_decode_with_kv_cache_mla</summary>

-  若 <code>isinstance(bmm1_scale, torch.Tensor)</code>，以下任一条件会抛 <code>TypeError</code>。<a id="guard-7b466836676c"></a><code>bmm1_scale.dtype != torch.float32</code> [原行 2745](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2743-L2745)。
-  若 <code>isinstance(bmm2_scale, torch.Tensor)</code>，以下任一条件会抛 <code>TypeError</code>。<a id="guard-b8eddbfe9708"></a><code>bmm2_scale.dtype != torch.float32</code> [原行 2748](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2746-L2748)。
-  若 <code>backend == &#x27;xqa&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-7d117c604d3a"></a><code>not is_sm12x_supported(query.device)</code> [原行 2767](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2765-L2769)；<a id="guard-5cb6053b6a90"></a><code>not (fp8_ok or bf16_ok)</code> [原行 2775](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2773-L2777)；<a id="guard-1be67e0622bd"></a><code>query.size(1) != 1</code> [原行 2781](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2779-L2783)；<a id="guard-2fef8276156b"></a><code>skip_softmax_threshold_scale_factor is not None</code> [原行 2785](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2783-L2785)；<a id="guard-62caaf4b4361"></a><code>not uses_shared_paged_kv_idx</code> [原行 2787](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2785-L2789)。
-  若 <code>backend == &#x27;xqa&#x27;</code>，以下任一条件会抛 <code>NotImplementedError</code>。<a id="guard-2aee51908554"></a><code>return_lse or lse is not None</code> [原行 2791](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2789-L2793)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-d98722dfca21"></a><code>backend not in (&#x27;auto&#x27;, &#x27;trtllm-gen&#x27;, &#x27;cute-dsl&#x27;, &#x27;sparse&#x27;)</code> [原行 2811](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2809-L2811)；<a id="guard-1c1df6f0dec4"></a><code>skip_softmax_threshold_scale_factor is not None and sparse_mla_top_k != 0</code> [原行 2859](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2857-L2859)。
-  若 <code>has_var_q</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-54cf243335e8"></a><code>backend == &#x27;cute-dsl&#x27;</code> [原行 2864](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2862-L2864)；<a id="guard-2b7d10a18ec3"></a><code>query.ndim != 3</code> [原行 2870](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2868-L2873)；<a id="guard-c7f5b91fe9c2"></a><code>cum_seq_lens_q.ndim != 1</code> [原行 2882](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2880-L2884)；<a id="guard-3fa1af7dbadc"></a><code>cum_seq_lens_q.size(0) &lt; 2</code> [原行 2886](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2884-L2886)；<a id="guard-f8178a7884f4"></a><code>batch_size != seq_lens.size(0)</code> [原行 2889](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2887-L2892)。
-  若 <code>has_var_q</code>，以下任一条件会抛 <code>NotImplementedError</code>。<a id="guard-f1cde82c97e3"></a><code>return_lse or lse is not None</code> [原行 2866](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2864-L2868)。
-  若 <code>has_var_q</code> 且 <code>max_q_len is None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-6152b47d1d4c"></a><code>cum_seq_lens_q_host[-1].item() != query.size(0)</code> [原行 2898](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2896-L2900)。
-  若 <code>has_var_q</code> 且 <code>not (max_q_len is None)</code> 且 <code>not (max_q_len &lt;= 0)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-24704f56156b"></a><code>max_q_len &gt; query.size(0)</code> [原行 2912](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L2910-L2912)。
-  若 <code>return_lse</code> 且 <code>not (lse is None)</code> 且 <code>not (tuple(lse.shape) == flat_lse_shape)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-bf2c156db05d"></a><code>not (tuple(lse.shape) == nested_lse_shape)</code> [原行 3025](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L3023-L3028)。

</details>

<details>
<summary>xqa_batch_decode_with_kv_cache_mla</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-c9dc840df392"></a><code>not is_sm12x_supported(query.device)</code> [原行 3248](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L3246-L3250)；<a id="guard-38cb4ccb08c6"></a><code>not (fp8_ok or bf16_ok)</code> [原行 3256](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mla/_core.py#L3254-L3258)。

</details>

## GEMM 的布局、类型与后端

SM90 的 fp8_blockscale_gemm_sm90 要求 input、weight 二维且 K 对齐 BLOCK_SIZE。若 input 已是 FP8，缺 input_scale、scale 为 BF16 或不在输入设备会分别被拒绝。另一个 mm_mxfp8 验 A/B 为 E4M3，A/B 的 descale 是 uint8，两个接口对 scale 表示的要求不同。

<details>
<summary>SegmentGEMMWrapper.run</summary>

-  若 <code>not (out is None)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-25c21fe5ec79"></a><code>out.shape != (cumulative_batch_size, d_out)</code> [原行 2004](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L2002-L2006)。
-  若 <code>not (backend == &#x27;sm90&#x27;)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-af291b0a6561"></a><code>not (backend == &#x27;sm80&#x27;)</code> [原行 2080](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L2078-L2080)。

</details>

<details>
<summary>TrtllmMxFp8GemmRunner.unpack_inputs</summary>

- 须分别满足。<a id="guard-e569a85eb46c"></a><code>out_dtype == torch.bfloat16</code> [原行 6995](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L6993-L6995)。

</details>

<details>
<summary>_b12x_gemm_fp4_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-a82b4395a47f"></a><code>use_8x4_sf_layout</code> [原行 5542](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5540-L5542)。

</details>

<details>
<summary>_b12x_gemm_fp4_runner</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-bd3b0113a22e"></a><code>c_cutlass_dtype is None</code> [原行 5871](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5869-L5874)。

</details>

<details>
<summary>_check_bmm_bf16_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-a11e17487eb8"></a><code>A.dtype != torch.bfloat16</code> [原行 704](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L702-L706)；<a id="guard-4a74f87b942d"></a><code>B.dtype != torch.bfloat16</code> [原行 708](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L706-L710)。
-  若 <code>out is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-d11967c131c7"></a><code>out.shape != expected_shape</code> [原行 715](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L713-L717)；<a id="guard-ed43f53646df"></a><code>out.dtype != out_dtype</code> [原行 723](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L721-L725)。

</details>

<details>
<summary>_check_bmm_mxfp8_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-1cf797ffc22e"></a><code>A.ndim != 3 or B.ndim != 3</code> [原行 8735](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8733-L8735)；<a id="guard-5d67d4d33f47"></a><code>A.shape[2] != B.shape[1]</code> [原行 8737](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8735-L8739)。

</details>

<details>
<summary>_check_cudnn_fp4_availability</summary>

- 以下任一条件会抛 <code>RuntimeError</code>。<a id="guard-00a4f7b1b4df"></a><code>backend_version &lt; 91002</code> [原行 2132](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L2130-L2135)。

</details>

<details>
<summary>_check_cudnn_override_shape_availability</summary>

- 以下任一条件会抛 <code>RuntimeError</code>。<a id="guard-5364907ebf9c"></a><code>backend_version &lt; 92100</code> [原行 2170](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L2168-L2174)。

</details>

<details>
<summary>_check_gemm_fp8_nt_groupwise_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-5bbfe1a19cb7"></a><code>a.ndim != 2 or b.ndim != 2</code> [原行 6626](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L6624-L6626)；<a id="guard-0f3c6474684f"></a><code>a.shape[1] != b.shape[1]</code> [原行 6629](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L6627-L6631)。

</details>

<details>
<summary>_check_group_gemm_fp8_nt_groupwise_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-b6c9c538e1e5"></a><code>a.dtype not in [torch.float8_e4m3fn, torch.float8_e5m2]</code> [原行 7127](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7125-L7127)；<a id="guard-1bda505ae2e8"></a><code>b.dtype not in [torch.float8_e4m3fn, torch.float8_e5m2]</code> [原行 7129](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7127-L7129)；<a id="guard-4a560574c33a"></a><code>a_scale.dtype not in [torch.float32]</code> [原行 7131](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7129-L7131)；<a id="guard-d41da7271247"></a><code>b_scale.dtype not in [torch.float32]</code> [原行 7133](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7131-L7133)；<a id="guard-e427e30cb129"></a><code>m_indptr.dtype not in [torch.int32]</code> [原行 7135](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7133-L7135)；<a id="guard-0d77f91ace03"></a><code>scale_major_mode not in [&#x27;MN&#x27;, &#x27;K&#x27;]</code> [原行 7137](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7135-L7139)；<a id="guard-c850798deca0"></a><code>a.shape[1] != k</code> [原行 7165](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7163-L7165)。
-  若 <code>not (out is None)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-c9403c1f15c5"></a><code>out.shape != (a.shape[0], n)</code> [原行 7154](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7152-L7156)；<a id="guard-0a36c0cb007f"></a><code>out.dtype != out_dtype</code> [原行 7158](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7156-L7160)。
-  若 <code>is_sm12x_supported(a.device)</code>，以下任一条件会抛 <code>RuntimeError</code>。<a id="guard-4fae7b2cdfd6"></a><code>num_groups &gt; 1</code> [原行 7175](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7173-L7177)。

</details>

<details>
<summary>_check_group_gemm_mxfp8_mxfp4_nt_groupwise_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-f2772c34368a"></a><code>a.dtype not in [torch.float8_e4m3fn, torch.float8_e5m2]</code> [原行 7348](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7346-L7350)；<a id="guard-e1dc590eb417"></a><code>b.dtype != torch.uint8</code> [原行 7352](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7350-L7352)；<a id="guard-f0ad1334528d"></a><code>a_scale.dtype != torch.uint8</code> [原行 7354](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7352-L7354)；<a id="guard-b40984534c15"></a><code>b_scale.dtype != torch.uint8</code> [原行 7356](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7354-L7356)；<a id="guard-3d778bc4cedd"></a><code>m_indptr.dtype != torch.int32</code> [原行 7358](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7356-L7358)；<a id="guard-dbe8108c6c01"></a><code>out_dtype not in [torch.bfloat16, torch.float16]</code> [原行 7392](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7390-L7394)；<a id="guard-eb2eb9531eee"></a><code>b.shape[0] != num_groups</code> [原行 7398](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7396-L7400)；<a id="guard-f64c3cc48b79"></a><code>a.shape[1] != k</code> [原行 7407](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7405-L7409)。
-  若 <code>out is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-1e89ff9581c5"></a><code>out.shape != out_shape</code> [原行 7421](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7419-L7421)；<a id="guard-671750a2baff"></a><code>out.dtype != out_dtype</code> [原行 7423](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7421-L7423)。

</details>

<details>
<summary>_check_group_gemm_nvfp4_nt_groupwise_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-a415295f4a27"></a><code>a.dtype not in [torch.uint8]</code> [原行 7588](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7586-L7588)；<a id="guard-fda528bb4efc"></a><code>b.dtype != torch.uint8</code> [原行 7590](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7588-L7590)；<a id="guard-37b7dbc89555"></a><code>a_scale.dtype != torch.uint8</code> [原行 7592](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7590-L7592)；<a id="guard-6855aaef7c5e"></a><code>b_scale.dtype != torch.uint8</code> [原行 7594](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7592-L7594)；<a id="guard-ad4391411d2e"></a><code>m_indptr.dtype != torch.int32</code> [原行 7596](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7594-L7596)；<a id="guard-7f8447c5f931"></a><code>alpha is not None and alpha.dtype != torch.float32</code> [原行 7598](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7596-L7600)；<a id="guard-53f5a6a124df"></a><code>out_dtype not in [torch.bfloat16, torch.float16]</code> [原行 7619](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7617-L7621)；<a id="guard-e3904c1c1609"></a><code>b.shape[0] != num_groups</code> [原行 7638](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7636-L7640)；<a id="guard-65f717196bac"></a><code>a_scale.device != a.device</code> [原行 7648](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7646-L7650)；<a id="guard-ba038db67272"></a><code>b_scale.device != b.device</code> [原行 7652](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7650-L7654)；<a id="guard-55a01ca2ae14"></a><code>a.shape[1] * 2 != k</code> [原行 7661](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7659-L7663)。
-  若 <code>alpha is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-6563abc980ac"></a><code>alpha.dtype != torch.float32</code> [原行 7627](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7625-L7627)；<a id="guard-c88152610d72"></a><code>alpha.numel() != 0 and alpha.shape != (num_groups,)</code> [原行 7633](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7631-L7635)。
-  若 <code>out is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-af1c1e18d47e"></a><code>out.shape != out_shape</code> [原行 7675](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7673-L7675)；<a id="guard-390a5cd9ec19"></a><code>out.dtype != out_dtype</code> [原行 7677](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7675-L7677)。

</details>

<details>
<summary>_check_mm_bf16_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-f1d94bf3815f"></a><code>a.dtype != torch.bfloat16</code> [原行 439](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L437-L441)；<a id="guard-1c3a0a178b10"></a><code>b.dtype != torch.bfloat16</code> [原行 443](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L441-L445)；<a id="guard-3f1901097657"></a><code>bias is not None and bias.dtype != torch.bfloat16</code> [原行 448](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L446-L450)。
-  若 <code>out is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-f75c50dee76c"></a><code>out.shape != (a.shape[0], b.shape[1])</code> [原行 454](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L452-L456)；<a id="guard-108597906127"></a><code>out.dtype != out_dtype</code> [原行 462](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L460-L464)。

</details>

<details>
<summary>_check_mm_fp4_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-2898ea357b67"></a><code>a.ndim != 2 or b.ndim != 2</code> [原行 5355](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5353-L5355)；<a id="guard-36a96f5aa1a2"></a><code>a.shape[1] != b.shape[0]</code> [原行 5357](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5355-L5359)；<a id="guard-ccf43441539f"></a><code>a.dtype not in {torch.uint8, get_native_fp4_dtype()} or b.dtype not in {torch.uint8, get_native_fp4_dtype()}</code> [原行 5364](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5362-L5367)；<a id="guard-c784965a57a5"></a><code>a_descale.dtype not in {torch.float8_e4m3fn, torch.uint8} or b_descale.dtype not in {torch.float8_e4m3fn, torch.uint8}</code> [原行 5372](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5370-L5375)；<a id="guard-96512c336943"></a><code>alpha is not None and alpha.dtype != torch.float</code> [原行 5377](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5375-L5377)；<a id="guard-78c0e6d8ce1a"></a><code>out_dtype not in (torch.bfloat16, torch.float16)</code> [原行 5382](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5380-L5385)；<a id="guard-3f4e814b2c38"></a><code>use_nvfp4 and block_size != 16</code> [原行 5388](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5386-L5388)；<a id="guard-2fc894171184"></a><code>not use_nvfp4 and block_size != 32</code> [原行 5390](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5388-L5390)。

</details>

<details>
<summary>_check_mm_mxfp8_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-c15f7b185bdd"></a><code>a.ndim != 2 or b.ndim != 2</code> [原行 4186](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4184-L4186)；<a id="guard-1aeabc7fa940"></a><code>a.shape[1] != b.shape[0]</code> [原行 4190](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4188-L4192)；<a id="guard-e72e8cc8cf1b"></a><code>b.shape[1] &lt; min_n or a.shape[1] &lt; min_k</code> [原行 4198](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4196-L4201)；<a id="guard-bcff443e8f76"></a><code>a.dtype != torch.float8_e4m3fn</code> [原行 4205](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4203-L4205)；<a id="guard-4b9526a5cf05"></a><code>b.dtype != torch.float8_e4m3fn</code> [原行 4208](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4206-L4208)；<a id="guard-88dc877a3a55"></a><code>a_descale.dtype != torch.uint8</code> [原行 4212](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4210-L4212)；<a id="guard-afdd7c5e9c8d"></a><code>b_descale.dtype != torch.uint8</code> [原行 4215](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4213-L4215)。
-  若 <code>a_descale.ndim == 1</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-edabd76431c5"></a><code>a_descale.shape[0] != expected_len</code> [原行 4227](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4225-L4230)。
-  若 <code>not (a_descale.ndim == 1)</code> 且 <code>a_descale.ndim == 2</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-b46ffd5ed594"></a><code>a.shape[1] % sf_vec_size != 0</code> [原行 4233](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4231-L4236)；<a id="guard-ab746930e4b2"></a><code>a_descale.shape != expected_shape</code> [原行 4239](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4237-L4242)。
-  若 <code>not (a_descale.ndim == 1)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-1606ba4dba23"></a><code>not (a_descale.ndim == 2)</code> [原行 4244](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4242-L4246)。
-  若 <code>b_descale.ndim == 1</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-d19ae5c7837e"></a><code>b_descale.shape[0] != expected_len</code> [原行 4251](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4249-L4254)。
-  若 <code>not (b_descale.ndim == 1)</code> 且 <code>b_descale.ndim == 2</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-9f39cfb86087"></a><code>b.shape[0] % sf_vec_size != 0</code> [原行 4257](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4255-L4260)；<a id="guard-1d9f4d2bc770"></a><code>b_descale.shape != expected_shape</code> [原行 4263](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4261-L4266)。
-  若 <code>not (b_descale.ndim == 1)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-32925ba691ff"></a><code>not (b_descale.ndim == 2)</code> [原行 4268](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4266-L4270)。
-  若 <code>out is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-417d0862e383"></a><code>out.shape != expected_shape</code> [原行 4275](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4273-L4277)；<a id="guard-3cfa48c69d43"></a><code>out.dtype != out_dtype</code> [原行 4283](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4281-L4285)。

</details>

<details>
<summary>_cudnn_gemm_fp4_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-4969b5987698"></a><code>use_8x4_sf_layout</code> [原行 5413](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5411-L5413)。

</details>

<details>
<summary>_cute_dsl_gemm_fp4_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-4ef5fb071b01"></a><code>use_8x4_sf_layout</code> [原行 5508](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5506-L5508)；<a id="guard-f2ac6164d639"></a><code>b.shape[1] % 8 != 0</code> [原行 5513](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5511-L5513)。

</details>

<details>
<summary>_cute_dsl_gemm_fp4_runner</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-e02ce748a83e"></a><code>c_cutlass_dtype is None</code> [原行 5606](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5604-L5609)。

</details>

<details>
<summary>_cute_dsl_gemm_mxfp8_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-eeca77fe9fca"></a><code>a_descale.ndim != 1 or b_descale.ndim != 1</code> [原行 4349](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4347-L4351)。

</details>

<details>
<summary>_cute_dsl_gemm_mxfp8_runner</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-4a6c86709a9b"></a><code>out_dtype not in (torch.bfloat16, torch.float16)</code> [原行 4640](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4638-L4643)；<a id="guard-aaefe9fd0df6"></a><code>cutlass_dtype_attr is None</code> [原行 4647](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4645-L4650)。

</details>

<details>
<summary>_cutile_bmm_bf16_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-b8c2d6d92e2b"></a><code>out_dtype not in (torch.bfloat16, torch.float16, torch.float32)</code> [原行 689](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L687-L692)。

</details>

<details>
<summary>_cutile_gemm_fp8_nt_groupwise_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-7ae7590d9553"></a><code>scale_major_mode not in (None, &#x27;K&#x27;)</code> [原行 6657](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L6655-L6660)。

</details>

<details>
<summary>_cutile_mm_bf16_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-135ca2bb1fae"></a><code>out_dtype not in (torch.bfloat16, torch.float16, torch.float32)</code> [原行 378](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L376-L381)。

</details>

<details>
<summary>_cutlass_bmm_fp8_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-1b5789d9a15b"></a><code>A.dtype == torch.float8_e5m2 or B.dtype == torch.float8_e5m2</code> [原行 6425](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L6423-L6425)。

</details>

<details>
<summary>_cutlass_gemm_fp4_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-13c48152ddf2"></a><code>use_8x4_sf_layout</code> [原行 5482](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5480-L5482)。

</details>

<details>
<summary>_cutlass_gemm_fp8_nt_groupwise_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-bec5a6f7bede"></a><code>scale_major_mode is None</code> [原行 6587](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L6585-L6587)。

</details>

<details>
<summary>_expand_block_scale_tensor_shape</summary>

-  若 <code>len(block_scale_shape) == 2</code>，须分别满足。<a id="guard-b64e1e754b67"></a><code>block_scale_shape[expand_dim] % batch_size == 0</code> [原行 3951](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L3949-L3951)。
-  若 <code>not (len(block_scale_shape) == 2)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-e5a1f9c4d8ce"></a><code>not (len(block_scale_shape) == 3)</code> [原行 3959](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L3957-L3961)。

</details>

<details>
<summary>_get_3d_shape_stride_from_vector</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-fda28a7f7a65"></a><code>vector.dim() != 1</code> [原行 3424](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L3422-L3424)。

</details>

<details>
<summary>_get_bf16_3d_shape_stride</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-057cc8ced3db"></a><code>tensor.dim() != 2 and tensor.dim() != 3</code> [原行 3437](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L3435-L3437)。

</details>

<details>
<summary>_mxfp8_swizzled_scale_len</summary>

-  若 <code>not (swizzle_layout == SfLayout.layout_128x4)</code> 且 <code>not (swizzle_layout == SfLayout.layout_8x4)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-ef95475fcf2c"></a><code>not (swizzle_layout == SfLayout.layout_linear)</code> [原行 6124](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L6122-L6124)。

</details>

<details>
<summary>_tgv_gemm_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-6450711dbefa"></a><code>out_dtype != torch.bfloat16</code> [原行 359](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L357-L361)。

</details>

<details>
<summary>_tinygemm_mm_bf16_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-6de26575185e"></a><code>out_dtype != torch.bfloat16</code> [原行 404](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L402-L404)；<a id="guard-8189475d3a88"></a><code>a.dim() != 2</code> [原行 406](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L404-L406)；<a id="guard-b5e1cbe2a8a8"></a><code>b.dim() != 2</code> [原行 408](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L406-L408)；<a id="guard-6518228bb2b4"></a><code>not a.is_contiguous()</code> [原行 410](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L408-L410)；<a id="guard-9aa9b89f5a0d"></a><code>not b.transpose(-2, -1).is_contiguous()</code> [原行 412](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L410-L415)；<a id="guard-8571853ed063"></a><code>b.shape[1] % 16 != 0</code> [原行 417](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L415-L419)；<a id="guard-4381918304b4"></a><code>out is not None and (not out.is_contiguous())</code> [原行 421](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L419-L421)；<a id="guard-c550336dd924"></a><code>bias is not None and (not bias.is_contiguous())</code> [原行 423](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L421-L423)。

</details>

<details>
<summary>_torch_data_type_to_cudnn_data_type</summary>

-  若 <code>not (dtype == torch.bfloat16)</code> 且 <code>not (dtype == torch.float16)</code> 且 <code>not (dtype == torch.float32)</code> 且 <code>not (dtype == torch.float8_e4m3fn)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-38740c61be0c"></a><code>not (dtype == torch.float8_e5m2)</code> [原行 3278](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L3276-L3278)。

</details>

<details>
<summary>_trtllm_gemm_fp4_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-52d99e17030e"></a><code>out_dtype != torch.bfloat16</code> [原行 5457](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5455-L5460)。

</details>

<details>
<summary>_trtllm_gemm_fp8_nt_groupwise_requirement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-b0797c5d7e05"></a><code>scale_granularity_mnk != (1, 128, 128)</code> [原行 6606](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L6604-L6606)；<a id="guard-d1d6c02a1671"></a><code>a.shape[1] &lt; 256</code> [原行 6608](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L6606-L6608)。

</details>

<details>
<summary>_validate_bf16_output_dtype</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-f52ec6de5aa0"></a><code>dtype not in (torch.bfloat16, torch.float16, torch.float32)</code> [原行 2338](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L2336-L2341)。

</details>

<details>
<summary>_validate_fp8_output_dtype</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-0885606f7300"></a><code>dtype not in (torch.bfloat16, torch.float16)</code> [原行 2329](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L2327-L2332)。

</details>

<details>
<summary>_validate_mxfp8_output_dtype</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-bf4d93bd533f"></a><code>dtype not in (torch.bfloat16, torch.float16)</code> [原行 8717](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8715-L8720)。

</details>

<details>
<summary>bmm_mxfp8</summary>

-  若 <code>resolved_backend == &#x27;auto&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-f27c8118e2a1"></a><code>not bmm_mxfp8.suitable_auto_backends</code> [原行 8846](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8844-L8846)。

</details>

<details>
<summary>build_cudnn_gemm_mxfp8_graph</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-209ee84bf807"></a><code>len(a_shape) != 3</code> [原行 8418](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8416-L8418)；<a id="guard-fff251051451"></a><code>len(b_shape) != 3</code> [原行 8420](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8418-L8420)；<a id="guard-da56eecef4dd"></a><code>o_type not in [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF]</code> [原行 8427](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8425-L8427)。

</details>

<details>
<summary>build_cudnn_gemm_mxfp8_graph_override_shape</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-7d0b8e1dd7f5"></a><code>o_type not in [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF]</code> [原行 2798](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L2796-L2798)。

</details>

<details>
<summary>execute_cudnn_gemm_fp4_graph_override_shape</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-910a6f9e4a08"></a><code>real_a_stride[-1] != 1 or real_b_stride[-2] != 1</code> [原行 2675](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L2673-L2678)。

</details>

<details>
<summary>execute_cudnn_gemm_fp8_graph_override_shape</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-e79468020dff"></a><code>a.stride(-1) != 1</code> [原行 3222](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L3220-L3226)；<a id="guard-474bab38c07b"></a><code>b.stride(-2) != 1</code> [原行 3228](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L3226-L3232)。

</details>

<details>
<summary>execute_cudnn_gemm_mxfp8_graph_override_shape</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-d2b93e7f06f1"></a><code>a.stride(-1) != 1</code> [原行 2899](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L2897-L2903)；<a id="guard-ba605b3c5fc3"></a><code>b.stride(-2) != 1</code> [原行 2905](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L2903-L2912)。

</details>

<details>
<summary>fp8_blockscale_gemm_sm90</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-8c8ab93b649b"></a><code>input.ndim != 2</code> [原行 8250](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8248-L8250)；<a id="guard-d48a574e3bcc"></a><code>weight.ndim != 2</code> [原行 8252](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8250-L8252)；<a id="guard-63a4af326a1a"></a><code>K % BLOCK_SIZE != 0</code> [原行 8265](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8263-L8267)；<a id="guard-67e946396cd8"></a><code>input_is_fp8 and weight_is_bf16</code> [原行 8280](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8278-L8282)。
-  若 <code>input_is_fp8</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-0ed96a15342a"></a><code>input_scale is None</code> [原行 8287](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8285-L8287)；<a id="guard-a5e92aace99d"></a><code>input_scale.dtype != torch.float32</code> [原行 8289](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8287-L8289)；<a id="guard-afd9aafb8012"></a><code>input_scale.device != input.device</code> [原行 8291](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8289-L8294)。
-  若 <code>not (input_is_fp8)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-c8419f213dad"></a><code>not input_is_bf16</code> [原行 8297](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8295-L8300)；<a id="guard-758a1d16e7e4"></a><code>input_scale is not None</code> [原行 8302](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8300-L8305)。
-  若 <code>weight_is_fp8</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-b1a9ce46ba7c"></a><code>weight_scale is None</code> [原行 8309](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8307-L8309)；<a id="guard-daef1b3af222"></a><code>not (is_per_token or is_per_block)</code> [原行 8316](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8314-L8320)；<a id="guard-3c38bb82ff52"></a><code>weight_scale.dtype != torch.float32</code> [原行 8322](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8320-L8322)。
-  若 <code>not (weight_is_fp8)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-8d9c1772750a"></a><code>not weight_is_bf16</code> [原行 8325](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8323-L8328)；<a id="guard-e47b5da32468"></a><code>weight_scale is not None</code> [原行 8330](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8328-L8333)。
-  若 <code>out is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-62ff292bd296"></a><code>out.shape != (M, N)</code> [原行 8338](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8336-L8340)；<a id="guard-68928bdf3b51"></a><code>out.dtype not in [torch.bfloat16, torch.float16]</code> [原行 8346](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8344-L8348)；<a id="guard-cb1584742efd"></a><code>out_dtype is not None and out.dtype != out_dtype</code> [原行 8350](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8348-L8352)。
-  若 <code>not (out is not None)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-494d72074b63"></a><code>out_dtype not in [torch.bfloat16, torch.float16]</code> [原行 8358](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L8356-L8360)。

</details>

<details>
<summary>gemm_fp8_nt_groupwise</summary>

-  若 <code>backend == &#x27;cutlass&#x27;</code> 且 <code>not (is_sm12x_supported(a.device))</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-8fe2f1bbdf30"></a><code>not (is_sm100a_supported(a.device))</code> [原行 6810](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L6808-L6810)。

</details>

<details>
<summary>group_gemm_mxfp8_mxfp4_nt_groupwise</summary>

-  若 <code>not (is_sm12x_supported(a.device))</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-90db5ddaf364"></a><code>not (is_sm100a_supported(a.device))</code> [原行 7563](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L7561-L7563)。

</details>

<details>
<summary>mm_fp8</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-1f68723a6444"></a><code>not (backend == &#x27;trtllm_low_latency&#x27;)</code> [原行 4031](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4029-L4034)；<a id="guard-7b05fc488408"></a><code>not (backend == &#x27;trtllm_low_latency&#x27;)</code> [原行 4070](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4068-L4073)。
-  若 <code>out is None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-501afafc4d71"></a><code>out_dtype not in supported_out_dtypes</code> [原行 4039](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4037-L4042)。
-  若 <code>not (out is None)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-0175924b00da"></a><code>out.dtype not in supported_out_dtypes</code> [原行 4050](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4048-L4053)；<a id="guard-68dca445cb6f"></a><code>out.shape != (a.shape[0], b.shape[1])</code> [原行 4055](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4053-L4057)；<a id="guard-299f4d542b4f"></a><code>out_dtype is not None and out.dtype != out_dtype</code> [原行 4063](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L4061-L4065)。

</details>

<details>
<summary>mm_mxfp8</summary>

- 须分别满足。<a id="guard-f6e99173bc6a"></a><code>a.ndim == 2</code> [原行 5005](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5003-L5005)；<a id="guard-950653c8256f"></a><code>b.ndim == 2</code> [原行 5006](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5004-L5006)；<a id="guard-6af3698eb5ff"></a><code>a.shape[1] == b.shape[0]</code> [原行 5007](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5005-L5009)；<a id="guard-5598e455d22d"></a><code>a_descale.ndim in (1, 2)</code> [原行 5011](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5009-L5014)；<a id="guard-5aab42506ffe"></a><code>b_descale.ndim in (1, 2)</code> [原行 5015](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L5013-L5018)。

</details>

<details>
<summary>tgv_gemm_sm100</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-0acca853a96e"></a><code>a.dtype not in [torch.bfloat16, torch.float16]</code> [原行 1568](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L1566-L1570)；<a id="guard-21acea988f07"></a><code>a.dtype != b.dtype</code> [原行 1573](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L1571-L1575)。
-  若 <code>not (out is None)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-24a31abf6536"></a><code>out.shape != (a.shape[0], b.shape[1])</code> [原行 1585](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L1583-L1587)；<a id="guard-7e44d2382a1f"></a><code>out.dtype != a.dtype</code> [原行 1593](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/gemm_base.py#L1591-L1595)。

</details>

## DeepGEMM 输入与形状

同一工程可能启用不同编译后端。先逐矩阵核 rank、输入布局、是否已量化和列式 scale 布局，再核该后端与当前设备的版本门禁。

<details>
<summary>MulticastConfig.get_ab_load_block_m</summary>

- 须分别满足。<a id="guard-eb1040f8e12d"></a><code>get_device_arch() != &#x27;90a&#x27;</code> [原行 320](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L318-L320)。

</details>

<details>
<summary>MulticastConfig.get_ab_load_block_n</summary>

- 须分别满足。<a id="guard-cb268ec3105b"></a><code>get_device_arch() != &#x27;90a&#x27;</code> [原行 325](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L323-L325)。

</details>

<details>
<summary>SM100FP8GemmRuntime.generate</summary>

- 须分别满足。<a id="guard-136dbd1f0df7"></a><code>kwargs[&#x27;CD_DTYPE_T&#x27;] in (torch.bfloat16, torch.float)</code> [原行 840](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L838-L840)。

</details>

<details>
<summary>_check_group_deepgemm_fp8_nt_contiguous_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-74999f259339"></a><code>not m_indices.is_contiguous()</code> [原行 1389](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1387-L1391)；<a id="guard-870c3d92fba3"></a><code>a.dtype != torch.float8_e4m3fn</code> [原行 1406](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1404-L1406)；<a id="guard-bcb6d0cd83a1"></a><code>b.dtype != torch.float8_e4m3fn</code> [原行 1408](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1406-L1408)；<a id="guard-06ed6074cd5e"></a><code>d.dtype != torch.bfloat16</code> [原行 1410](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1408-L1410)；<a id="guard-b0df71e9b2cd"></a><code>m_indices.dtype != torch.int32</code> [原行 1412](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1410-L1412)。

</details>

<details>
<summary>_check_m_grouped_fp8_gemm_nt_masked_problem_size</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-05a26e7e2d2b"></a><code>not masked_m.is_contiguous()</code> [原行 1490](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1488-L1492)；<a id="guard-5631fda4b7b9"></a><code>num_groups != num_groups_ or num_groups != num_groups__ or num_groups != num_groups___</code> [原行 1507](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1505-L1509)；<a id="guard-f354ede0ea21"></a><code>expected_m &lt;= 0 or m &lt;= 0 or n &lt;= 0 or (k &lt;= 0) or (num_groups &lt;= 0)</code> [原行 1515](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1513-L1517)；<a id="guard-05fdd0ba2046"></a><code>a.dtype != torch.float8_e4m3fn</code> [原行 1519](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1517-L1519)；<a id="guard-9423ea6a057a"></a><code>b.dtype != torch.float8_e4m3fn</code> [原行 1521](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1519-L1521)；<a id="guard-3f72975b517e"></a><code>d.dtype != torch.bfloat16</code> [原行 1523](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1521-L1523)；<a id="guard-8755a1b5e8df"></a><code>masked_m.dtype != torch.int32</code> [原行 1525](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1523-L1525)。

</details>

<details>
<summary>check_sf_layout</summary>

-  若 <code>type_check is not None</code>，须分别满足。<a id="guard-d9319bb04ce4"></a><code>sf.dtype == type_check</code> [原行 173](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L171-L173)。
- 须分别满足。<a id="guard-d4fd576a5371"></a><code>sf.dtype in (torch.float, torch.int)</code> [原行 176](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L174-L176)；<a id="guard-526ef41bb613"></a><code>sf.dim() == int(num_groups is not None) + 2</code> [原行 177](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L175-L177)；<a id="guard-3bb7974244f5"></a><code>sf.size(-2) == ceil_div(mn, gran[0])</code> [原行 180](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L178-L180)；<a id="guard-a269348aa751"></a><code>sf.size(-1) == ceil_div(k, gran[1] * (1 if sf.dtype == torch.float else 4))</code> [原行 181](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L179-L181)。
-  若 <code>num_groups is not None</code>，须分别满足。<a id="guard-aa2d55072353"></a><code>sf.size(-3) == num_groups</code> [原行 179](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L177-L179)。
-  若 <code>tma_stride_check</code> 且 <code>num_groups is not None</code>，须分别满足。<a id="guard-6cdd2edfdb53"></a><code>sf.stride(-3) == sf.stride(-1) * sf.size(-1)</code> [原行 186](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L184-L186)。
-  若 <code>tma_stride_check</code>，须分别满足。<a id="guard-ab79d3f9d792"></a><code>sf.stride(-2) == 1</code> [原行 187](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L185-L187)；<a id="guard-4aa931739c0e"></a><code>sf.stride(-1) == get_tma_aligned_size(mn, sf.element_size())</code> [原行 188](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L186-L188)。

</details>

<details>
<summary>get_best_configs</summary>

- 须分别满足。<a id="guard-da2a1b516dbe"></a><code>ab_dtype == torch.float8_e4m3fn</code> [原行 472](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L470-L472)；<a id="guard-0793b307b2c3"></a><code>cd_dtype in (torch.bfloat16, torch.float)</code> [原行 473](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L471-L473)；<a id="guard-739974faafcc"></a><code>best_block_m is not None and best_block_n is not None</code> [原行 533](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L531-L533)；<a id="guard-e150f4e39a10"></a><code>best_num_stages is not None</code> [原行 574](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L572-L574)；<a id="guard-692646b27736"></a><code>num_min_sms &lt;= num_sms</code> [原行 587](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L585-L587)。

</details>

<details>
<summary>get_col_major_tma_aligned_packed_tensor</summary>

- 须分别满足。<a id="guard-0b07deb52f92"></a><code>x.dtype == torch.float and x.dim() in (2, 3)</code> [原行 134](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L132-L134)。

</details>

<details>
<summary>get_default_recipe</summary>

- 须分别满足。<a id="guard-f55cc3426eea"></a><code>sfa_dtype in (torch.float, torch.int)</code> [原行 303](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L301-L303)。

</details>

<details>
<summary>get_sf_aligned_block_sizes</summary>

- 须分别满足。<a id="guard-bd5194f54f73"></a><code>block_m % num_utccp_aligned_elems == 0</code> [原行 376](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L374-L376)。

</details>

<details>
<summary>m_grouped_fp8_gemm_nt_masked</summary>

- 须分别满足。<a id="guard-88d703737474"></a><code>masked_m.is_contiguous()</code> [原行 1554](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1552-L1554)。

</details>

<details>
<summary>m_grouped_fp8_gemm_nt_masked_static_kwargs_gen</summary>

-  若 <code>num_groups &gt; 1</code>，须分别满足。<a id="guard-5dd1b6356dea"></a><code>m % block_m == 0</code> [原行 1197](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L1195-L1197)。

</details>

<details>
<summary>major_check</summary>

- 须分别满足。<a id="guard-578407e7a765"></a><code>t.dim() in (2, 3)</code> [原行 95](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L93-L95)；<a id="guard-24318d83b0e0"></a><code>t.stride(-2) == 1 or t.stride(-1) == 1</code> [原行 100](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L98-L100)。
-  若 <code>t.dim() == 3</code>，须分别满足。<a id="guard-9ee142cacf48"></a><code>t.stride(0) == t.size(-2) * t.size(-1)</code> [原行 97](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L95-L99)。

</details>

<details>
<summary>make_tma_2d_desc</summary>

-  若 <code>swizzle_mode != 0</code>，须分别满足。<a id="guard-dc115f3fe554"></a><code>swizzle_mode % t.element_size() == 0</code> [原行 668](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L666-L668)。

</details>

<details>
<summary>make_tma_xd_desc</summary>

- 须分别满足。<a id="guard-0f91074ce246"></a><code>len(gmem_strides) == num_dims - 1</code> [原行 635](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L633-L635)；<a id="guard-d7a05a9f59eb"></a><code>len(smem_dims) == num_dims</code> [原行 636](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/deep_gemm.py#L634-L636)。

</details>

## CuTe DSL 的 batch decode wrapper

正常 run 调用需要 Q 与 plan 中的 dtype 一致，K 和 V 形状相同、类型匹配，cache 为 rank 4。NHD 视图的后 3 轴依次核所选 page_size、KV 头数、head_dim；交换其中两轴而保持总元素数不变仍会失败。

<details>
<summary>BatchDecodeCuteDSLWrapper.plan</summary>

- 以下任一条件会抛 <code>NotImplementedError</code>。<a id="guard-d4ac5e6f7228"></a><code>kv_data_type is not None and kv_data_type != q_data_type</code> [原行 568](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L566-L570)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-cdc1ed1c0f1d"></a><code>num_qo_heads % num_kv_heads != 0</code> [原行 572](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L570-L575)；<a id="guard-a2a99819cac7"></a><code>head_dim &lt;= 0 or head_dim % 64 != 0</code> [原行 577](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L575-L577)。
-  若 <code>reduction == &#x27;atomic&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-95ca15c37e7f"></a><code>kv_splits not in (1, 2, 4, 8, 16)</code> [原行 602](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L600-L604)；<a id="guard-b9f2d45b4ad6"></a><code>out_dtype not in (cutlass.Float32, cutlass.Float16, cutlass.BFloat16)</code> [原行 606](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L604-L609)。
-  若 <code>not (reduction == &#x27;atomic&#x27;)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-375a36dc7cae"></a><code>reduction == &#x27;none&#x27; and kv_splits != 1</code> [原行 611](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L609-L613)。

</details>

<details>
<summary>BatchDecodeCuteDSLWrapper.run</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-84cec68f38d1"></a><code>q.dtype != self._q_data_type or k.dtype != self._q_data_type or v.dtype != self._q_data_type</code> [原行 718](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L716-L721)；<a id="guard-2d9c73fcbc9b"></a><code>q.dim() != 4 or k.dim() != 4 or v.dim() != 4</code> [原行 723](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L721-L726)；<a id="guard-18a4c3368bcd"></a><code>b != b_k or h_q != self._num_qo_heads or h_k != self._num_kv_heads or (d != d_k) or (d != self._head_dim)</code> [原行 736](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L734-L741)；<a id="guard-d116bb754de1"></a><code>v.shape != k.shape</code> [原行 743](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L741-L745)。
-  若 <code>use_lse</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-a30ccca66794"></a><code>lse.dtype != torch.float32</code> [原行 781](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L779-L783)；<a id="guard-5679ca35846e"></a><code>lse.shape != expected_lse_shape</code> [原行 786](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L784-L788)。

</details>

<details>
<summary>BatchDecodePagedCuteDSLWrapper.plan</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-75b9b9a555a4"></a><code>page_size not in (8, 16, 32, 64)</code> [原行 919](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L917-L921)；<a id="guard-f5cf5d5d7d2b"></a><code>num_qo_heads % num_kv_heads != 0</code> [原行 923](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L921-L926)；<a id="guard-11af3311a2fb"></a><code>head_dim &lt;= 0 or head_dim % 64 != 0</code> [原行 928](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L926-L928)。
- 以下任一条件会抛 <code>NotImplementedError</code>。<a id="guard-5276bd75a041"></a><code>kv_data_type is not None and kv_data_type != q_data_type</code> [原行 930](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L928-L932)。
-  若 <code>reduction == &#x27;atomic&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-d704ae45a009"></a><code>kv_splits not in (1, 2, 4, 8, 16)</code> [原行 982](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L980-L984)；<a id="guard-51d1081af631"></a><code>out_dtype not in (cutlass.Float32, cutlass.Float16, cutlass.BFloat16)</code> [原行 986](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L984-L989)。
-  若 <code>not (reduction == &#x27;atomic&#x27;)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-494db3e9a8be"></a><code>reduction == &#x27;none&#x27; and kv_splits != 1</code> [原行 991](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L989-L993)。

</details>

<details>
<summary>BatchDecodePagedCuteDSLWrapper.run</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-22408f0b31fd"></a><code>q.dtype != self._q_data_type</code> [原行 1116](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1114-L1118)；<a id="guard-1959f1279caf"></a><code>k_cache.dtype != self._q_data_type or v_cache.dtype != self._q_data_type</code> [原行 1120](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1118-L1122)；<a id="guard-cdb7817a234e"></a><code>k_cache.shape != v_cache.shape</code> [原行 1124](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1122-L1127)；<a id="guard-d130bab2f7c9"></a><code>k_cache.dim() != 4</code> [原行 1129](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1127-L1132)；<a id="guard-28a08a28b5c0"></a><code>k_cache.shape[1] != self._page_size or k_cache.shape[2] != self._num_kv_heads or k_cache.shape[3] != self._head_dim</code> [原行 1138](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1136-L1141)；<a id="guard-3912e86d9771"></a><code>q_view.shape[2] != self._num_qo_heads or q_view.shape[3] != self._head_dim</code> [原行 1169](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1167-L1172)。
-  若 <code>not (q_in.dim() == 3)</code> 且 <code>q_in.dim() == 4</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-515a95eb52b2"></a><code>q_view.shape[0] != self._batch_size</code> [原行 1160](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1158-L1163)。
-  若 <code>not (q_in.dim() == 3)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-38bcfb29ffba"></a><code>not (q_in.dim() == 4)</code> [原行 1166](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1164-L1166)。
-  若 <code>not (out is None)</code> 且 <code>not (out.dim() == 3)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-5f368170c90a"></a><code>not (out.dim() == 4)</code> [原行 1199](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1197-L1199)。
-  若 <code>use_threshold</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-8635c7bb49d4"></a><code>not skip_softmax_threshold_scale_factor &gt; 0</code> [原行 1226](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1224-L1229)。
-  若 <code>use_lse</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-7296c00a4aac"></a><code>lse.dtype != torch.float32</code> [原行 1235](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1233-L1237)。
-  若 <code>use_lse</code> 且 <code>not (lse.shape == expected_lse_shape)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-feaa2258a207"></a><code>not (lse.shape == (self._batch_size * q_len_per_req, self._num_qo_heads))</code> [原行 1248](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L1246-L1251)。

</details>

<details>
<summary>_pick_tile_shape</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-470605bd0e32"></a><code>num_qo_heads % num_kv_heads != 0</code> [原行 65](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L63-L68)。

</details>

<details>
<summary>_slice_workspace</summary>

- 以下任一条件会抛 <code>RuntimeError</code>。<a id="guard-e9f15c66c232"></a><code>workspace.numel() &lt; required_elts</code> [原行 153](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L151-L159)。

</details>

<details>
<summary>_torch_to_cutlass</summary>

- 以下任一条件会抛 <code>TypeError</code>。<a id="guard-dc88050e4e9d"></a><code>dtype not in _TORCH_TO_CUTLASS_DTYPE</code> [原行 50](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_decode.py#L48-L53)。

</details>

## CuTe DSL 的 batch MLA wrapper

区分 plan 的静态 head 数、缓存格式与 run 的真实张量。可选 LSE 输出仍须按其自身 dtype 和二维形状核对。

<details>
<summary>BatchMLADecodeCuteDSLWrapper._validate_run_inputs</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-449172d6c9ba"></a><code>q.shape[-1] != expected_D</code> [原行 517](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L515-L520)；<a id="guard-2417c0b877d3"></a><code>q.dtype != self._q_dtype</code> [原行 522](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L520-L524)；<a id="guard-6267ab20f391"></a><code>kv_cache.dtype != self._q_dtype</code> [原行 526](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L524-L529)；<a id="guard-9eb16a0b1e22"></a><code>out is not None and out.dtype != self._o_dtype</code> [原行 531](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L529-L534)。

</details>

<details>
<summary>BatchMLADecodeCuteDSLWrapper.plan</summary>

-  若 <code>self._has_params</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-59cf28cc8868"></a><code>not ep.is_contiguous()</code> [原行 461](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L459-L465)。

</details>

<details>
<summary>BatchMLADecodeCuteDSLWrapper.run</summary>

-  若 <code>kv_cache.dim() == 4</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-3aff3f64c7cd"></a><code>kv_cache.shape[1] != 1</code> [原行 584](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L582-L587)。
-  若 <code>not (kv_cache.dim() == 4)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-d8818618beab"></a><code>kv_cache.dim() != 3</code> [原行 590](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L588-L590)。
-  若 <code>not (is_workspace_size_zero)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-4a693dbd5240"></a><code>self._workspace_buffer.numel() &lt; workspace_size</code> [原行 614](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L612-L617)。

</details>

<details>
<summary>_check_can_implement</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-97c607a4aebb"></a><code>not KernelClass.can_implement(1, seq_len_q, 1, num_heads, kv_lora_rank, qk_rope_head_dim, cutlass_in_dtype, cutlass_out_dtype, cutlass.Float32, cutlass.Float32, mma_qk_tiler_mn, mma_pv_tiler_mn, is_persistent, is_var_seq, is_var_split_kv, page_size)</code> [原行 105](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L103-L109)。

</details>

<details>
<summary>cute_dsl_mla_decode</summary>

- 须分别满足。<a id="guard-70f0b4303196"></a><code>query.dtype in supported_dtypes</code> [原行 766](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L764-L768)；<a id="guard-0992e91b211e"></a><code>kv_cache.dtype == query.dtype</code> [原行 769](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L767-L771)；<a id="guard-d039c47f723e"></a><code>D_qk == kv_lora_rank + qk_rope_head_dim</code> [原行 773](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L771-L773)。
-  若 <code>kv_cache.dim() == 4</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-f5189185af34"></a><code>kv_cache.shape[1] != 1</code> [原行 788](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L786-L791)。
-  若 <code>not (kv_cache.dim() == 4)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-9d33e5cd2b3c"></a><code>kv_cache.dim() != 3</code> [原行 794](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L792-L794)。
- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-20f69985669b"></a><code>workspace_buffer.numel() &lt; workspace_size</code> [原行 819](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L817-L822)。
- 以下任一条件会抛 <code>NotImplementedError</code>。<a id="guard-12020667e511"></a><code>return_lse or lse is not None</code> [原行 843](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L841-L848)。
-  若 <code>sinks is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-2fcd32f77362"></a><code>sinks.ndim != 1 or sinks.shape[0] != H</code> [原行 880](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L878-L883)；<a id="guard-7e1838dd9696"></a><code>not sinks.is_contiguous()</code> [原行 885](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/wrappers/batch_mla.py#L883-L888)。

</details>

## SM12x MoE 路由与量化

根据调用的 SM12x 分发函数核专家、scale、布局和所选 dtype 组合，条件不成立时先按相应入口选择正确的数据表示。

<details>
<summary>_DynamicMoELaunch.__init__</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-5d9b6ea0a797"></a><code>activation_precision == &#x27;bf16&#x27;</code> [原行 1338](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L1336-L1340)。

</details>

<details>
<summary>_get_dynamic_kernel</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-a9c261fbc451"></a><code>activation_precision == &#x27;bf16&#x27;</code> [原行 1514](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L1512-L1516)。

</details>

<details>
<summary>_get_static_kernel</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-79320618205a"></a><code>activation_precision == &#x27;bf16&#x27;</code> [原行 504](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L502-L506)。

</details>

<details>
<summary>_launch_sm120_w4a16_moe</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-b4ac5595cab3"></a><code>int(prepared.num_experts) != int(num_local_experts)</code> [原行 2169](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2167-L2169)。
- 以下任一条件会抛 <code>TypeError</code>。<a id="guard-bd74b221d1d8"></a><code>not isinstance(workspace, Sm120W4A16MoEWorkspace)</code> [原行 2191](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2189-L2191)。

</details>

<details>
<summary>_normalize_source_format_for_quant_mode</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-9a1667c80217"></a><code>quant_mode == &#x27;nvfp4&#x27; and normalized == &#x27;compressed_tensors&#x27;</code> [原行 171](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L169-L173)。

</details>

<details>
<summary>_validate_w4a16_workspace</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-11af4160a651"></a><code>workspace.state_E != int(state_E) or workspace.weight_E != int(weight_E)</code> [原行 2114](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2112-L2114)；<a id="guard-f63716abec2c"></a><code>workspace.k != int(k) or workspace.n != int(n)</code> [原行 2116](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2114-L2116)；<a id="guard-072bf14bff71"></a><code>workspace.num_topk != int(num_topk)</code> [原行 2118](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2116-L2118)；<a id="guard-7b77f6ec857e"></a><code>getattr(workspace, &#x27;activation&#x27;, None) != activation</code> [原行 2120](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2118-L2120)；<a id="guard-7a7c655716d7"></a><code>_canonical_cuda_device(workspace.device) != _canonical_cuda_device(device)</code> [原行 2122](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2120-L2124)；<a id="guard-d95a6a4ff53c"></a><code>workspace.routed_rows_capacity &lt; max(1, int(routed_rows))</code> [原行 2126](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2124-L2129)。

</details>

<details>
<summary>allocate_sm120_dynamic_workspace</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-5ea8646c7fe1"></a><code>activation_precision == &#x27;bf16&#x27;</code> [原行 1258](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L1256-L1261)。

</details>

<details>
<summary>allocate_sm120_moe_workspace</summary>

-  若 <code>mode == &#x27;w4a16&#x27;</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-17b6f73554c3"></a><code>backend not in (None, &#x27;w4a16&#x27;)</code> [原行 2265](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2263-L2265)。

</details>

<details>
<summary>allocate_sm120_static_workspace</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-8f24c8307524"></a><code>activation_precision == &#x27;bf16&#x27;</code> [原行 301](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L299-L304)。

</details>

<details>
<summary>launch_sm120_dynamic_moe</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-b9fe5116cbe9"></a><code>activation_precision == &#x27;bf16&#x27;</code> [原行 1761](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L1759-L1763)。

</details>

<details>
<summary>launch_sm120_moe</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-4100fd1faf58"></a><code>fc2_input_scale is None</code> [原行 2452](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2450-L2452)。
-  若 <code>_workspace is not None</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-6f09fd6d7f2c"></a><code>workspace_activation_precision != activation_precision</code> [原行 2481](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2479-L2484)。
-  若 <code>_workspace is not None</code> 且 <code>isinstance(workspace, Sm120DynamicMoEWorkspace)</code>，以下任一条件会抛 <code>ValueError</code>。<a id="guard-b735ab83e178"></a><code>num_local_experts != num_experts</code> [原行 2487](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L2485-L2491)。

</details>

<details>
<summary>launch_sm120_static_moe</summary>

- 以下任一条件会抛 <code>ValueError</code>。<a id="guard-6ca9a51b9418"></a><code>activation_precision == &#x27;bf16&#x27;</code> [原行 994](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L992-L996)。
-  若 <code>use_micro</code>，须分别满足。<a id="guard-d32dc1fca8fa"></a><code>flat_ids.numel() &lt;= workspace.compact_topk_ids.numel()</code> [原行 1039](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py#L1037-L1042)。

</details>

<a id="decide-reject"></a>

## 怎样从拒绝条件找出需要修改的输入

Python 入口在相应分支检查 shape、dtype、参数组合或可用后端。表中写“触发”时，表达式为真即执行所列异常。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e53a1758ccd4"></a><code>GatedDeltaNetChunkedKernel.can_implement</code> | <code>触发 testing.CantImplementError acc_dtype != cutlass.Float32； f'acc_dtype={acc_dtype} not supported; only Float32 is supported'</code> <br> <code>触发 testing.CantImplementError io_dtype not in &#91;cutlass.Float16, cutlass.BFloat16&#93;； f'io_dtype={io_dtype} not supported; only Float16 and BFloat16 are supported'</code> |
| <a id="decision-f15491a7f008"></a><code>TestAPILogging.test_level_3_inputs_outputs</code> | <code>测试要求 'dtype=torch.float32' in log_contents → log_contents=f.read()</code> |
| <a id="decision-47e7e20f1287"></a><code>TestAPILogging.test_tensor_metadata</code> | <code>测试要求 'dtype=torch.float32' in log_contents → log_contents=f.read()</code> |
| <a id="decision-5dc21c89511a"></a><code>_assert_finite；在 t ∈ tensors</code> | <code>测试要求 torch.isfinite(t.float()).all()； 'init/kernel produced NaN or Inf'</code> |
| <a id="decision-91f9900cabe4"></a><code>convert_sf_to_mma_layout</code> | <code>触发 ValueError actual_elements != expected_elements → actual_elements=sf.numel()；expected_elements=num_groups * m_tiles * k_tiles * 32 * 4 * 4</code> |
| <a id="decision-de0eb3565bfc"></a><code>cutlass_to_torch_dtype</code> | <code>触发 TypeError torch_dtype is None； f'{cutlass_dtype} is not supported by torch'</code> |
| <a id="decision-dd85741626c8"></a><code>get_shuffle_matrix_sf_a_row_indices</code> | <code>入口或内部要求 input_tensor.dtype == torch.uint8 or input_tensor.dtype == torch.bfloat16</code> |
| <a id="decision-0eacd2d01b6b"></a><code>per_block_cast_to_fp8</code> | <code>入口或内部要求 x.dim() == 2</code> |
| <a id="decision-a683b2013123"></a><code>per_token_cast_to_fp8</code> | <code>入口或内部要求 x.dim() == 2 and x.size(1) % 128 == 0</code> |
| <a id="decision-851255183147"></a><code>test_attention_trace_check_tolerances_match_unit_tests</code> | <code>测试要求 not 〈x〉(&#91;ref&#93;, &#91;ref + 0.005&#93;) → ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)；x 取 single_decode_with_kv_cache_trace.check、single_prefill_with_kv_cache_trace.check</code> <br> <code>测试要求 〈x〉(&#91;ref&#93;, &#91;ref + 0.0005&#93;) → ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)；x 取 single_decode_with_kv_cache_trace.check、single_prefill_with_kv_cache_trace.check</code> |
| <a id="decision-2f3096fc850c"></a><code>test_norm_trace_check_tolerances_match_unit_tests</code> | <code>测试要求 fused_add_rmsnorm_quant_trace.check(&#91;ref, residual&#93;, &#91;ref + 0.5, residual + 0.0005&#93;) → ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)；residual=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)</code> <br> <code>测试要求 layernorm_trace.check(&#91;ref&#93;, &#91;ref + 0.005&#93;) → ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)</code> |
| <a id="decision-531975ce6ca8"></a><code>test_norm_trace_check_tolerances_match_unit_tests</code> | <code>测试要求 not fused_add_rmsnorm_quant_trace.check(&#91;ref, residual&#93;, &#91;ref + 0.5, residual + 0.005&#93;) → ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)；residual=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)</code> <br> <code>测试要求 not layernorm_trace.check(&#91;ref&#93;, &#91;ref + 0.05&#93;) → ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)</code> <br> <code>测试要求 not rmsnorm_quant_trace.check(&#91;ref&#93;, &#91;ref + 4.0&#93;) → ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)</code> |
| <a id="decision-5a006fe30c09"></a><code>test_norm_trace_check_tolerances_match_unit_tests</code> | <code>测试要求 not rmsnorm_trace.check(&#91;ref&#93;, &#91;ref + 0.005&#93;) → ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)</code> <br> <code>测试要求 rmsnorm_quant_trace.check(&#91;ref&#93;, &#91;ref + 0.5&#93;) → ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)</code> <br> <code>测试要求 rmsnorm_trace.check(&#91;ref&#93;, &#91;ref + 0.0005&#93;) → ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)</code> |
| <a id="decision-ff205d3e60b4"></a><code>test_rmsnorm_fi_trace</code> | <code>测试要求 defn&#91;'outputs'&#93;&#91;'output'&#93;&#91;'dtype'&#93; == 'bfloat16' → defn=flashinfer.norm.rmsnorm.fi_trace(input=hidden, weight=weight)</code> |
| <a id="decision-3dafbcc92ff2"></a><code>test_top_k_sampling_fi_trace</code> | <code>测试要求 defn&#91;'outputs'&#93;&#91;'samples'&#93;&#91;'dtype'&#93; == 'int64' → defn=flashinfer.sampling.top_k_sampling_from_probs.fi_trace(probs=probs, top_k=top_k)</code> |
| <a id="decision-be9b688118cf"></a><code>test_trace_default_check</code> | <code>测试要求 default_check(&#91;ref_int&#93;, &#91;actual_int&#93;, max_mismatch_pct=34.0) → actual_int=torch.tensor(&#91;1, 2, 0&#93;, dtype=torch.int32)；ref_int=torch.tensor(&#91;1, 2, 3&#93;, dtype=torch.int32)</code> <br> <code>测试要求 default_check({'out': ref}, {'out': actual}) → actual=ref + 1e-06；ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)</code> <br> <code>测试要求 default_tolerances(torch.bfloat16) == (0.01, 0.01)</code> |
| <a id="decision-34eadf6adcee"></a><code>test_trace_default_check</code> | <code>测试要求 not default_check(&#91;ref&#93;, &#91;opposite&#93;, rtol=10.0, atol=10.0, max_mismatch_pct=100.0, min_cos_sim=0.99) → opposite=-ref；ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)</code> <br> <code>测试要求 〈x〉(&#91;ref&#93;, &#91;actual&#93;) → actual=ref + 1e-06；ref=torch.tensor(&#91;1.0, 2.0, 3.0&#93;, dtype=torch.float32)；x 取 default_check、standard_check</code> |
| <a id="decision-92c6a363a157"></a><code>test_trtllm_batch_decode_mla_fi_trace_dense_and_ragged</code> | <code>测试要求 dense&#91;'inputs'&#93;&#91;'query'&#93;&#91;'shape'&#93; == &#91;'batch_size', 'q_len_per_request', 'num_heads', 'head_dim_qk'&#93; → dense=flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla.fi_trace(query=torch.empty(2, 3, 128, 576, dtype=torch.bfloat16), **common)</code> <br> <code>测试要求 dense&#91;'name'&#93;.startswith('trtllm_batch_decode_mla_dense') → dense=flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla.fi_trace(query=torch.empty(2, 3, 128, 576, dtype=torch.bfloat16), **common)</code> |
| <a id="decision-4ff91a0bf13d"></a><code>test_trtllm_batch_decode_mla_fi_trace_dense_and_ragged</code> | <code>测试要求 dense&#91;'outputs'&#93;&#91;'output'&#93;&#91;'shape'&#93; == &#91;'batch_size', 'q_len_per_request', 'num_heads', 'kv_lora_rank'&#93; → dense=flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla.fi_trace(query=torch.empty(2, 3, 128, 576, dtype=torch.bfloat16), **common)</code> |
| <a id="decision-6e5d8c36aba2"></a><code>test_usecase_llama31_decode_step</code> | <code>测试要求 defn&#91;'inputs'&#93;&#91;'k_cache'&#93;&#91;'dtype'&#93; == 'bfloat16' → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))</code> <br> <code>测试要求 defn&#91;'outputs'&#93;&#91;'lse'&#93;&#91;'dtype'&#93; == 'float32' → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))</code> |
| <a id="decision-bb546b002bd5"></a><code>test_usecase_llama31_decode_step</code> | <code>测试要求 defn&#91;'outputs'&#93;&#91;'output'&#93;&#91;'dtype'&#93; == 'bfloat16' → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))</code> |
| <a id="decision-548fb787bd6f"></a><code>test_usecase_sampling_vocab_discovery</code> | <code>测试要求 parsed&#91;'inputs'&#93;&#91;'probs'&#93;&#91;'dtype'&#93; == 'float32' → parsed=json.loads(json.dumps(defn))</code> <br> <code>测试要求 parsed&#91;'outputs'&#93;&#91;'samples'&#93;&#91;'dtype'&#93; == 'int64' → parsed=json.loads(json.dumps(defn))</code> |
| <a id="decision-b78d0eb5d88d"></a><code>time_kernel</code> | <code>入口或内部要求 prev_tokens.dtype == torch.int32； f'prev_tokens dtype must be int32, got {prev_tokens.dtype}'</code> |
| <a id="decision-73debff48eea"></a><code>torch_to_cutlass_dtype</code> | <code>触发 TypeError dtype not in dtype_map； f'{dtype} is not supported by cutlass'</code> |

固定源码示例。[bench_checkpointing_ssu.py L539-L541](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L539-L541) · [utils.py L120](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/utils.py#L120)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-0a95d1b5e8fc"></a><code>&lt;module&gt;</code> | <code>条件满足时跳过测试 not _mpi4py_available()； 'mpi4py not installed (run with: mpirun -np N pytest ...)'</code> |
| <a id="decision-a3e09883bf45"></a><code>TestMnnvlMemory</code> | <code>条件满足时跳过测试 not mnnvl_available()； 'Mnnvl memory is not supported on this platform or container lacks SYS_PTRACE capability'</code> |
| <a id="decision-2c30ebd13db3"></a><code>TestMnnvlMemory.test_mnnvl_memory</code> | <code>条件满足时跳过测试 not mnnvl_available()； 'Mnnvl memory is not supported on this platform or container lacks SYS_PTRACE capability'</code> |
| <a id="decision-beb2e1390e8d"></a><code>find_loaded_library</code> | <code>入口或内部要求 filename.rpartition('.so')&#91;0&#93;.startswith(lib_name)； f'Unexpected filename: {filename} for library {lib_name}' → filename=path.split('/')&#91;-1&#93;</code> |
| <a id="decision-7d51ee140446"></a><code>make_ptr；在 ¬(isinstance(value, int))</code> | <code>触发 TypeError ¬(isinstance(value, ctypes._Pointer))； f'Expect int or ctypes.POINTER for value but got type(value)={type(value)!r}'</code> |
| <a id="decision-ffd215941198"></a><code>test_all_gather_matmul</code> | <code>条件满足时跳过测试 torch.cuda.device_count() &lt; 2； 'Tests require at least 2 CUDA devices'</code> |
| <a id="decision-ef101fa4b02c"></a><code>test_batch_prefill_jit_wellknown_mask_buffers</code> | <code>测试要求 not torch.allclose(o_masked, o_nomask, rtol=0.01, atol=0.01) → o_masked=wrapper_paged.run(q, kv_cache)；o_nomask=wrapper_paged_nomask.run(q, kv_cache)</code> <br> <code>测试要求 not torch.allclose(o_ragged_masked, o_ragged_nomask, rtol=0.01, atol=0.01) → o_ragged_masked=wrapper_ragged.run(q, k_flat, v_flat)；o_ragged_nomask=wrapper_ragged_nomask.run(q, k_flat, v_flat)</code> |
| <a id="decision-5f283c6c758e"></a><code>test_clear_cache_cmd_mocked</code> | <code>测试要求 'Cache cleared successfully' in out → out=_test_cmd_helper(&#91;'clear-cache'&#93;)</code> |
| <a id="decision-007da4713d7c"></a><code>test_clear_cache_cmd_real</code> | <code>测试要求 'Cache cleared successfully' in out → out=_test_cmd_helper(&#91;'clear-cache'&#93;)</code> <br> <code>测试要求 (dummy_module_dir / 'test_module.so').exists() → dummy_module_dir=temp_jit_dir / 'test_module_abc123'</code> <br> <code>测试要求 not temp_jit_dir.exists() → temp_jit_dir=tmp_path / 'cached_ops'</code> <br> <code>测试要求 temp_jit_dir.exists() → temp_jit_dir=tmp_path / 'cached_ops'</code> |
| <a id="decision-704feac8c0b6"></a><code>test_clear_cubin_cmd_mocked</code> | <code>测试要求 'Cubin cleared successfully' in out → out=_test_cmd_helper(&#91;'clear-cubin'&#93;)</code> |
| <a id="decision-1571337cd322"></a><code>test_clear_cubin_cmd_real</code> | <code>测试要求 'Cubin cleared successfully' in out → out=_test_cmd_helper(&#91;'clear-cubin'&#93;)</code> <br> <code>测试要求 (dummy_cubin_subdir / 'test_kernel.cubin').exists() → dummy_cubin_subdir=temp_cubin_dir / 'trtllm_gen_fmha'</code> <br> <code>测试要求 not temp_cubin_dir.exists() → temp_cubin_dir=tmp_path / 'cubins'</code> <br> <code>测试要求 temp_cubin_dir.exists() → temp_cubin_dir=tmp_path / 'cubins'</code> |
| <a id="decision-27eb85136391"></a><code>test_download_cubin_cmd_mocked</code> | <code>测试要求 'All cubin download tasks completed successfully' in out → out=_test_cmd_helper(&#91;'--download-cubin'&#93;)</code> |
| <a id="decision-7d2745f459be"></a><code>test_download_cubin_flag_mocked</code> | <code>测试要求 'All cubin download tasks completed successfully' in out → out=_test_cmd_helper(&#91;'--download-cubin'&#93;)</code> |
| <a id="decision-977c9538cf38"></a><code>test_export_compile_commands_mocked</code> | <code>测试要求 'Successfully exported 2 compile commands' in out → out=_test_cmd_helper(&#91;'export-compile-commands', str(output_file)&#93;)</code> <br> <code>测试要求 commands&#91;0&#93;&#91;'file'&#93; == 'kernel_a.cu' → commands=json.load(f)</code> <br> <code>测试要求 commands&#91;1&#93;&#91;'file'&#93; == 'kernel_b.cu' → commands=json.load(f)</code> <br> <code>测试要求 len(commands) == 2 → commands=json.load(f)</code> <br> <code>测试要求 output_file.exists() → output_file=tmp_path / 'compile_commands.json'</code> |
| <a id="decision-8e95a7966c9d"></a><code>test_export_compile_commands_no_modules</code> | <code>测试要求 'No modules found' in out → out=_test_cmd_helper(&#91;'export-compile-commands', str(output_file)&#93;)</code> <br> <code>测试要求 not output_file.exists() → output_file=tmp_path / 'compile_commands.json'</code> |
| <a id="decision-979f25852e4f"></a><code>test_export_compile_commands_output_option</code> | <code>测试要求 'Successfully exported 1 compile commands' in out → out=_test_cmd_helper(&#91;'export-compile-commands', str(ignored_file), '--output', str(output_file)&#93;)</code> <br> <code>测试要求 not ignored_file.exists() → ignored_file=tmp_path / 'ignored.json'</code> <br> <code>测试要求 output_file.exists() → output_file=tmp_path / 'custom_output.json'</code> |
| <a id="decision-7baa4538d1f2"></a><code>test_fi_trace_creates_nested_save_dir</code> | <code>测试要求 json.loads(files&#91;0&#93;.read_text())&#91;'name'&#93; == defn&#91;'name'&#93; → defn=flashinfer.norm.rmsnorm.fi_trace(save_dir=nested, input=hidden, weight=weight)；files=list(nested.glob('*.json'))</code> <br> <code>测试要求 len(files) == 1 → files=list(nested.glob('*.json'))</code> <br> <code>测试要求 nested.exists() → nested=tmp_path / 'traces' / 'rmsnorm'</code> <br> <code>测试要求 not nested.exists() → nested=tmp_path / 'traces' / 'rmsnorm'</code> |
| <a id="decision-2fbe36bc7e7f"></a><code>test_fi_trace_env_var_writes_json_file</code> | <code>测试要求 expected_file.exists()； f'Expected file {expected_file}' → expected_file=tmp_path / f"{defn&#91;'name'&#93;}.json"</code> <br> <code>测试要求 json.loads(expected_file.read_text())&#91;'op_type'&#93; == 'sampling' → expected_file=tmp_path / f"{defn&#91;'name'&#93;}.json"</code> |
| <a id="decision-4274a458a525"></a><code>test_fi_trace_filename_matches_definition_name</code> | <code>测试要求 expected_file.exists() → expected_file=tmp_path / f'{expected_name}.json'</code> <br> <code>测试要求 json.loads(expected_file.read_text())&#91;'name'&#93; == expected_name → expected_file=tmp_path / f'{expected_name}.json'；expected_name=defn&#91;'name'&#93;</code> |
| <a id="decision-a7af70acfd30"></a><code>test_fi_trace_helper_writes_json_file</code> | <code>测试要求 expected_file.exists() → expected_file=tmp_path / f"{defn&#91;'name'&#93;}.json"</code> <br> <code>测试要求 on_disk&#91;'axes'&#93;&#91;'hidden_size'&#93;&#91;'value'&#93; == 7168 → on_disk=json.loads(expected_file.read_text())</code> |
| <a id="decision-3088413cb8c2"></a><code>test_fi_trace_writes_json_file</code> | <code>测试要求 expected_file.exists()； f'Expected JSON file at {expected_file}' → expected_file=tmp_path / f"{defn&#91;'name'&#93;}.json"</code> <br> <code>测试要求 on_disk == defn → defn=flashinfer.norm.rmsnorm.fi_trace(save_dir=tmp_path, input=hidden, weight=weight)；on_disk=json.loads(expected_file.read_text())</code> |
| <a id="decision-ce1c45cf71fa"></a><code>test_fused_add_rmsnorm_fi_trace</code> | <code>测试要求 'residual' in defn&#91;'〈x〉'&#93; → defn=flashinfer.norm.fused_add_rmsnorm.fi_trace(input=x, residual=res, weight=weight)；x 取 inputs、outputs</code> <br> <code>测试要求 defn&#91;'axes'&#93;&#91;'hidden_size'&#93;&#91;'value'&#93; == 5120 → defn=flashinfer.norm.fused_add_rmsnorm.fi_trace(input=x, residual=res, weight=weight)</code> |
| <a id="decision-3dad664a2fee"></a><code>test_get_available_cubin_files</code> | <code>测试要求 actual_cubin_files == expected_gemm_cubin_files → actual_cubin_files=set(available_cubin_files)</code> <br> <code>测试要求 len(available_cubin_files) == 3 → available_cubin_files=get_available_cubin_files(source, retries=3, delay=0, timeout=5)</code> |
| <a id="decision-ed5d627d86cf"></a><code>test_get_available_cubin_files_non_200_response</code> | <code>测试要求 available_cubin_files == () → available_cubin_files=get_available_cubin_files(source, retries=1, delay=0, timeout=5)</code> |
| <a id="decision-2d1ff5cfa2e5"></a><code>test_get_subdir_file_list</code> | <code>测试要求 len(meta_info_headers) == 3； f'Meta info headers count mismatch. Expected 3, got {len(meta_info_headers)}. Headers found: {meta_info_headers}' → meta_info_headers=&#91;url for url in cubin_file_paths if 'include/flashInferMetaInfo.h' in url or 'include/flashinferMetaInfo.h' in url&#93;</code> |
| <a id="decision-8056fc3711b7"></a><code>test_get_subdir_file_list；在 expected_file_name ∈ expected_bmm_cubin_files</code> | <code>测试要求 any((expected_file_path in url for url in cubin_file_paths)) → cubin_file_paths=&#91;path for path, _ in cubin_files&#93;</code> |
| <a id="decision-8c5b8158e442"></a><code>test_get_subdir_file_list；在 expected_file_name ∈ expected_fmha_cubin_files</code> | <code>测试要求 any((expected_file_path in url for url in cubin_file_paths)) → cubin_file_paths=&#91;path for path, _ in cubin_files&#93;</code> |
| <a id="decision-eafebb9ee285"></a><code>test_gqa_ragged_prefill_fi_trace</code> | <code>测试要求 'constraints' in defn → defn=BatchPrefillWithRaggedKVCacheWrapper.run.fi_trace(q=q, k=k, v=v)</code> <br> <code>测试要求 axes&#91;'num_kv_heads'&#93;&#91;'value'&#93; == num_kv_heads → axes=defn&#91;'axes'&#93;；num_kv_heads=8</code> <br> <code>测试要求 axes&#91;'num_qo_heads'&#93;&#91;'value'&#93; == num_qo_heads → axes=defn&#91;'axes'&#93;；num_qo_heads=32</code> <br> <code>测试要求 axes&#91;'total_kv'&#93;&#91;'type'&#93; == 'var' → axes=defn&#91;'axes'&#93;</code> <br> <code>测试要求 axes&#91;'total_q'&#93;&#91;'type'&#93; == 'var' → axes=defn&#91;'axes'&#93;</code> |
| <a id="decision-2cd4a66c658d"></a><code>test_ipc_distributed</code> | <code>测试要求 result.returncode == 0 → result=subprocess.run(&#91;'torchrun', f'--nproc_per_node={world_size}', script, '--run_ipc_test'&#93;, stdout=sys.stdout, stderr=sys.stderr)</code> |
| <a id="decision-c256a307bbd0"></a><code>test_list_modules_cmd_mocked</code> | <code>测试要求 'Available compilation modules:' in out → out=_test_cmd_helper(&#91;'list-modules'&#93;)</code> |
| <a id="decision-3d210dff13ce"></a><code>test_list_modules_cmd_with_module_name</code> | <code>测试要求 'not found' in out</code> |
| <a id="decision-649a9fa3695b"></a><code>test_mhc_post_matches_reference</code> | <code>条件满足时跳过测试 not torch.cuda.is_available()； 'CUDA required'</code> |
| <a id="decision-f0e7af628a87"></a><code>test_mhc_pre_big_fuse_matches_reference</code> | <code>条件满足时跳过测试 not torch.cuda.is_available()； 'CUDA required'</code> |
| <a id="decision-2db46390f40d"></a><code>test_mhc_pre_big_fuse_with_prenorm_matches_reference</code> | <code>条件满足时跳过测试 not torch.cuda.is_available()； 'CUDA required'</code> |
| <a id="decision-f037b95988a8"></a><code>test_mm_bf16_fi_trace</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'M'&#93;&#91;'type'&#93; == 'var' → defn=flashinfer.gemm.mm_bf16.fi_trace(a=a, b=b)</code> <br> <code>测试要求 defn&#91;'axes'&#93;&#91;'〈x〉'&#93;&#91;'value'&#93; == 4096 → defn=flashinfer.gemm.mm_bf16.fi_trace(a=a, b=b)；x 取 K、N</code> |
| <a id="decision-650ea632b52e"></a><code>test_mnnvl_custom_communicator</code> | <code>条件满足时跳过测试 not MnnvlMemory.supports_mnnvl()； 'Mnnvl memory is not supported on this platform'</code> |
| <a id="decision-7abdaf7b4cd8"></a><code>test_module_status_cmd_with_filters</code> | <code>测试要求 '=== Summary ===' in out → out=_test_cmd_helper(&#91;'module-status', '--filter', 'compiled'&#93;)</code> |
| <a id="decision-b5f92d0c2f51"></a><code>test_nvshmem</code> | <code>测试要求 uid is not None → uid=nvshmem.core.get_unique_id(empty=True)</code> |
| <a id="decision-2fecffc3d629"></a><code>test_nvshmem_1_gpu</code> | <code>测试要求 fi_nvshmem.my_pe() == 0</code> <br> <code>测试要求 fi_nvshmem.n_pes() == 1</code> |
| <a id="decision-2e5125ef29b7"></a><code>test_rmsnorm_fi_trace</code> | <code>测试要求 'check' in defn → defn=flashinfer.norm.rmsnorm.fi_trace(input=hidden, weight=weight)</code> <br> <code>测试要求 'def _norm_check' in defn&#91;'check'&#93; → defn=flashinfer.norm.rmsnorm.fi_trace(input=hidden, weight=weight)</code> <br> <code>测试要求 axes&#91;'batch_size'&#93;&#91;'type'&#93; == 'var' → axes=defn&#91;'axes'&#93;</code> <br> <code>测试要求 axes&#91;'hidden_size'&#93;&#91;'type'&#93; == 'const' → axes=defn&#91;'axes'&#93;</code> <br> <code>测试要求 axes&#91;'hidden_size'&#93;&#91;'value'&#93; == 4096 → axes=defn&#91;'axes'&#93;</code> |
| <a id="decision-7dc221ec8971"></a><code>test_rmsnorm_fi_trace_via_helper</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'hidden_size'&#93;&#91;'value'&#93; == 7168 → defn=fi_trace(flashinfer.norm.rmsnorm, input=hidden, weight=weight)</code> |
| <a id="decision-8993c6b5f2bc"></a><code>test_sanity_check_urllib_behavior</code> | <code>测试要求 joined == 'https://example.com/file.txt'</code> <br> <code>测试要求 joined == 'https://example.com/some/path/file.txt' → joined=safe_urljoin(base_with_trailing_slash, single_segment)</code> <br> <code>测试要求 joined == 'https://example.com/some/path/more/path/file.txt'</code> <br> <code>测试要求 joined == 'more/path/file.txt'</code> |
| <a id="decision-2e1dc7e6ecc5"></a><code>test_show_config_cmd_mocked</code> | <code>测试要求 'Downloaded 1/2 cubins' in out → out=_test_cmd_helper(&#91;'show-config'&#93;)</code> |
| <a id="decision-96ae20727f79"></a><code>test_top_k_sampling_fi_trace</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'vocab_size'&#93;&#91;'value'&#93; == 128256 → defn=flashinfer.sampling.top_k_sampling_from_probs.fi_trace(probs=probs, top_k=top_k)</code> |
| <a id="decision-13b2cf75f900"></a><code>test_top_k_top_p_sampling_fi_trace</code> | <code>测试要求 'top_k' in defn&#91;'inputs'&#93; → defn=flashinfer.sampling.top_k_top_p_sampling_from_probs.fi_trace(probs=probs, top_k=top_k, top_p=top_p)</code> <br> <code>测试要求 'top_p' in defn&#91;'inputs'&#93; → defn=flashinfer.sampling.top_k_top_p_sampling_from_probs.fi_trace(probs=probs, top_k=top_k, top_p=top_p)</code> <br> <code>测试要求 defn&#91;'axes'&#93;&#91;'vocab_size'&#93;&#91;'value'&#93; == 129280 → defn=flashinfer.sampling.top_k_top_p_sampling_from_probs.fi_trace(probs=probs, top_k=top_k, top_p=top_p)</code> |
| <a id="decision-2456a0a409be"></a><code>test_top_p_sampling_fi_trace</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'vocab_size'&#93;&#91;'value'&#93; == 151936 → defn=flashinfer.sampling.top_p_sampling_from_probs.fi_trace(probs=probs, top_p=top_p)</code> |
| <a id="decision-6965f5e3ffea"></a><code>test_trtllm_batch_decode_mla_fi_trace_dense_and_ragged</code> | <code>测试要求 ragged&#91;'name'&#93;.startswith('trtllm_batch_decode_mla_ragged')</code> |
| <a id="decision-2a4867aca917"></a><code>test_usecase_deepseek_mla_decode</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'batch_size'&#93;&#91;'type'&#93; == 'var' → defn=BatchMLAPagedAttentionWrapper.run.fi_trace(q_nope=q_nope, q_pe=q_pe, ckv_cache=ckv_cache, kpe_cache=kpe_cache)</code> <br> <code>测试要求 defn&#91;'axes'&#93;&#91;'num_qo_heads'&#93;&#91;'value'&#93; == num_qo_heads → defn=BatchMLAPagedAttentionWrapper.run.fi_trace(q_nope=q_nope, q_pe=q_pe, ckv_cache=ckv_cache, kpe_cache=kpe_cache)；num_qo_heads=16</code> |
| <a id="decision-1212d6924ceb"></a><code>test_usecase_deepseek_mla_decode</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'page_size'&#93;&#91;'value'&#93; == page_size → defn=BatchMLAPagedAttentionWrapper.run.fi_trace(q_nope=q_nope, q_pe=q_pe, ckv_cache=ckv_cache, kpe_cache=kpe_cache)；page_size=64</code> |
| <a id="decision-9f25448c9779"></a><code>test_usecase_llama31_decode_step</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'num_kv_heads'&#93; == {'type': 'const', 'value': num_kv_heads} → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))；num_kv_heads=8</code> <br> <code>测试要求 defn&#91;'axes'&#93;&#91;'num_qo_heads'&#93; == {'type': 'const', 'value': num_qo_heads} → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))；num_qo_heads=32</code> |
| <a id="decision-7500896883b2"></a><code>test_usecase_llama31_decode_step</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'page_size'&#93; == {'type': 'const', 'value': page_size} → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))；page_size=16</code> <br> <code>测试要求 defn&#91;'axes'&#93;&#91;'〈x〉'&#93;&#91;'type'&#93; == 'var' → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))；x 取 batch_size、num_pages</code> |
| <a id="decision-d14255165c80"></a><code>test_usecase_llama31_decode_step</code> | <code>测试要求 json.loads(json_file.read_text())&#91;'axes'&#93;&#91;'num_qo_heads'&#93;&#91;'value'&#93; == 32 → json_file=traces_dir / f"{defn&#91;'name'&#93;}.json"</code> <br> <code>测试要求 json_file.exists()； f'Expected definition file at {json_file}' → json_file=traces_dir / f"{defn&#91;'name'&#93;}.json"</code> <br> <code>测试要求 on_disk&#91;'axes'&#93;&#91;'num_qo_heads'&#93;&#91;'value'&#93; == num_qo_heads → num_qo_heads=32；on_disk=json.loads(json_file.read_text())</code> |
| <a id="decision-40d905849a29"></a><code>test_usecase_sampling_vocab_discovery</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'vocab_size'&#93;&#91;'type'&#93; == 'const' → defn=flashinfer.sampling.top_k_top_p_sampling_from_probs.fi_trace(probs=probs, top_k=top_k, top_p=top_p)</code> <br> <code>测试要求 defn&#91;'axes'&#93;&#91;'vocab_size'&#93;&#91;'value'&#93; == vocab_size → defn=flashinfer.sampling.top_k_top_p_sampling_from_probs.fi_trace(probs=probs, top_k=top_k, top_p=top_p)；vocab_size=151936</code> |
| <a id="decision-1494bbc53efb"></a><code>test_usecase_sampling_vocab_discovery</code> | <code>测试要求 str(vocab_size) in defn&#91;'name'&#93; → defn=flashinfer.sampling.top_k_top_p_sampling_from_probs.fi_trace(probs=probs, top_k=top_k, top_p=top_p)；vocab_size=151936</code> |

固定源码示例。[cuda_ipc.py L64-L66](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/comm/cuda_ipc.py#L64-L66) · [utils.py L347-L349](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/utils.py#L347-L349)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b1cfe00fa7be"></a><code>&lt;module&gt;</code> | <code>条件满足时跳过测试 not _dcp_alltoall_supported()； 'Requires SM90+ GPU (Hopper or Blackwell family)'</code> <br> <code>条件满足时跳过测试 torch.cuda.is_available() and get_compute_capability(torch.device('cuda:0'))&#91;0&#93; == 11； 'Tests hang indefinitely on SM110 (Thor) devices'</code> |
| <a id="decision-863013fb1a5f"></a><code>backend_requirement.decorator.suitable_auto_backends</code> | <code>入口或内部要求 heuristic_func is not None</code> |
| <a id="decision-f6839c35098e"></a><code>sm120_make_smem_layout_sfa</code> | <code>入口或内部要求 blk_sf % mma_nsf == 0； 'blk_sf must be divisible by mma_nsf' → blk_sf=4；mma_nsf=tiled_mma.shape_mnk&#91;2&#93; // sf_vec_size</code> <br> <code>入口或内部要求 sf_vec_size == 16 or sf_vec_size == 32； 'sf_vec_size must be 16 or 32'</code> <br> <code>入口或内部要求 tile_shape_mnk&#91;0&#93; % (blk_mn // 2) == 0； 'tile_shape_mnk&#91;0&#93; must be divisible by 64' → blk_mn=128</code> |
| <a id="decision-ce6ec7eaa53e"></a><code>sm120_make_smem_layout_sfa</code> | <code>入口或内部要求 tile_shape_mnk&#91;2&#93; % (blk_sf * mma_nsf) == 0； 'tile_shape_mnk&#91;2&#93; must be divisible by blk_sf * mma_nsf' → blk_sf=4；mma_nsf=tiled_mma.shape_mnk&#91;2&#93; // sf_vec_size</code> <br> <code>入口或内部要求 tile_shape_mnk&#91;2&#93; % (sf_vec_size * blk_sf) == 0； 'tile_shape_mnk&#91;2&#93; must be divisible by sf_vec_size * blk_sf' → blk_sf=4</code> |
| <a id="decision-d205008e57b6"></a><code>sm120_make_smem_layout_sfb</code> | <code>入口或内部要求 blk_sf % mma_nsf == 0； 'blk_sf must be divisible by mma_nsf' → blk_sf=4；mma_nsf=tiled_mma.shape_mnk&#91;2&#93; // sf_vec_size</code> <br> <code>入口或内部要求 sf_vec_size == 16 or sf_vec_size == 32； 'sf_vec_size must be 16 or 32'</code> <br> <code>入口或内部要求 tile_shape_mnk&#91;1&#93; % (blk_mn // 8) == 0； 'tile_shape_mnk&#91;1&#93; must be divisible by 16' → blk_mn=128</code> |
| <a id="decision-17e28b85d36b"></a><code>sm120_make_smem_layout_sfb</code> | <code>入口或内部要求 tile_shape_mnk&#91;2&#93; % (blk_sf * mma_nsf) == 0； 'tile_shape_mnk&#91;2&#93; must be divisible by blk_sf * mma_nsf' → blk_sf=4；mma_nsf=tiled_mma.shape_mnk&#91;2&#93; // sf_vec_size</code> <br> <code>入口或内部要求 tile_shape_mnk&#91;2&#93; % (sf_vec_size * blk_sf) == 0； 'tile_shape_mnk&#91;2&#93; must be divisible by sf_vec_size * blk_sf' → blk_sf=4</code> <br> <code>入口或内部要求 tile_shape_mnk&#91;2&#93; % sf_vec_size == 0； 'tile_shape_mnk&#91;2&#93; must be divisible by sf_vec_size'</code> |
| <a id="decision-8cbb3cbff849"></a><code>test_all_gather_matmul</code> | <code>条件满足时跳过测试 get_compute_capability(torch.device('cuda:0'))&#91;0&#93; &lt; 9； 'Tests runs only on SM90+ devices'</code> |
| <a id="decision-9a3c6f500791"></a><code>test_warmpup_llama_sm90</code> | <code>条件满足时跳过测试 torch.cuda.get_device_capability()&#91;0&#93; != 9； 'fa3 backend is only supported on SM90'</code> |
| <a id="decision-71e0038411ed"></a><code>xqa；在 k_cache.dtype == torch.uint8</code> | <code>入口或内部要求 get_compute_capability(torch.device(device='cuda'))&#91;0&#93; in &#91;12&#93;； 'XQA NVFP4 KV is only supported on SM120 GPUs'</code> |

固定源码示例。[utils.py L516](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/utils.py#L516) · [utils.py L528-L530](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/utils.py#L528-L530)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b20cc683e8c4"></a><code>PipelineCpAsyncUmma.create</code> | <code>触发 ValueError not isinstance(barrier_storage, cute.Pointer)； f'Expected barrier_storage to be a cute.Pointer, but got {type(barrier_storage)}'</code> |
| <a id="decision-1def69bbd7a1"></a><code>PipelineTmaUmma._compute_mcast_arrival_mask</code> | <code>入口或内部要求 mcast_mode_mn&#91;0&#93; == 1</code> <br> <code>入口或内部要求 not (mcast_mode_mn&#91;0&#93; == 0 and mcast_mode_mn&#91;1&#93; == 0)</code> |
| <a id="decision-9b063a81faf2"></a><code>PipelineTmaUmma.create</code> | <code>触发 ValueError not isinstance(barrier_storage, cute.Pointer)； f'Expected barrier_storage to be a cute.Pointer, but got {type(barrier_storage)}'</code> |
| <a id="decision-4f04b8c88fa9"></a><code>PipelineUmmaAsync.create</code> | <code>触发 ValueError not isinstance(barrier_storage, cute.Pointer)； f'Expected barrier_storage to be a cute.Pointer, but got {type(barrier_storage)}'</code> |

固定源码示例。[custom_pipeline.py L125](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell/custom_pipeline.py#L125) · [custom_pipeline.py L135](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell/custom_pipeline.py#L135)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-644f2c188d07"></a><code>&lt;module&gt;</code> | <code>条件满足时跳过测试 not mnnvl_available()； 'MNNVL not supported on this platform or container lacks SYS_PTRACE'</code> |
| <a id="decision-0fe8816eeb7e"></a><code>CudaRTLibrary.__init__；在 so_file is None</code> | <code>入口或内部要求 so_file is not None → so_file=find_loaded_library('libcudart')</code> |
| <a id="decision-bc495e1687df"></a><code>GatedDeltaNetChunkedKernel.kernel；在 cutlass.const_expr(self.store_final_state)</code> | <code>入口或内部要求 mS_out is not None</code> |
| <a id="decision-cc67e4dc6986"></a><code>GatedDeltaNetChunkedKernel.kernel；在 cutlass.const_expr(self.use_initial_state)</code> | <code>入口或内部要求 mS_init is not None</code> |
| <a id="decision-ffcdc7cda748"></a><code>GatedDeltaNetChunkedKernel.kernel；在 ¬(cutlass.const_expr(self.store_final_state))</code> | <code>入口或内部要求 mS_out is None</code> |
| <a id="decision-9f5e7bf56f48"></a><code>GatedDeltaNetChunkedKernel.kernel；在 ¬(cutlass.const_expr(self.use_initial_state))</code> | <code>入口或内部要求 mS_init is None</code> |
| <a id="decision-1005780c0619"></a><code>MnnvlMemory.open_mnnvl_memory</code> | <code>入口或内部要求 dev_id == MnnvlMemory.dev_id → dev_id=int(dev)</code> |
| <a id="decision-b30c0b37f551"></a><code>_Pointer.__new_from_mlir_values__</code> | <code>入口或内部要求 len(values) == 1</code> |
| <a id="decision-a17f6b9ce5db"></a><code>_ceil_to_ue8m0</code> | <code>入口或内部要求 x.view(-1).amax().item() &gt; 0</code> |
| <a id="decision-043029debfa0"></a><code>_check</code> | <code>测试要求 template.check(reference_outputs, actual_outputs, **thresholds)； f'{template.name_prefix or template.op_type}.check failed'</code> |
| <a id="decision-73799373218f"></a><code>_check_defn</code> | <code>测试要求 'name' in defn and isinstance(defn&#91;'name'&#93;, str) and defn&#91;'name'&#93;</code> <br> <code>测试要求 '〈x〉' in defn and isinstance(defn&#91;'〈x〉'&#93;, dict)；x 取 axes、inputs、outputs</code> <br> <code>测试要求 any((fi_api_substr in t for t in defn&#91;'tags'&#93;))</code> <br> <code>测试要求 defn&#91;'op_type'&#93; == op_type</code> <br> <code>测试要求 isinstance(defn, dict)； 'fi_trace must return a dict'</code> |
| <a id="decision-02a7d678add9"></a><code>_requires_supported_cc；在 not torch.cuda.is_available()</code> | <code>条件满足时跳过测试 True； 'CUDA is required'</code> |
| <a id="decision-cb7effaf376c"></a><code>_run_benchmark</code> | <code>入口或内部要求 args.ngroups % args.tp_size == 0； f'ngroups ({args.ngroups}) must be divisible by tp_size ({args.tp_size})'</code> <br> <code>入口或内部要求 args.nheads % args.tp_size == 0； f'nheads ({args.nheads}) must be divisible by tp_size ({args.tp_size})'</code> |
| <a id="decision-c855b9948941"></a><code>_run_benchmark</code> | <code>入口或内部要求 max_window &gt;= max(mtp_lengths)； f'--max-window ({max_window}) must be &gt;= max(mtp_lengths) ({max(mtp_lengths)}); the incremental kernel requires npredicted &lt;= max_window' → max_window=args.max_window；mtp_lengths=&#91;int(x) for x in args.mtp_lengths.split(',')&#93;</code> |
| <a id="decision-85cc54602be9"></a><code>bench_kineto</code> | <code>入口或内部要求 all(&#91;isinstance(name, str) for name in kernel_names&#93;) → kernel_names=(kernel_names,) if isinstance(kernel_names, str) else kernel_names</code> <br> <code>入口或内部要求 isinstance(kernel_names, (str, tuple))</code> |
| <a id="decision-0bb0d4698efa"></a><code>bench_kineto；在 not with_multiple_kernels ∧ name ∈ kernel_names</code> | <code>入口或内部要求 sum(&#91;name in line for line in prof_lines&#93;) == 1 → prof_lines=profiler.key_averages().table(sort_by='cuda_time_total', max_name_column_width=100).split('\n')</code> |
| <a id="decision-fffa2ce4df96"></a><code>get_shuffle_matrix_sf_a_row_indices</code> | <code>入口或内部要求 M % 128 == 0</code> <br> <code>入口或内部要求 num_elts_per_sf == 16 or num_elts_per_sf == 32</code> |
| <a id="decision-7acd617c262b"></a><code>ncu_mode</code> | <code>入口或内部要求 args.batch is not None and args.nchunks is not None； '--ncu requires --batch and --nchunks'</code> |
| <a id="decision-ad22aaee81c5"></a><code>profile_mode</code> | <code>入口或内部要求 args.batch is not None and args.nchunks is not None； '--prof requires --batch and --nchunks'</code> |
| <a id="decision-2b1eb8a2db2c"></a><code>requires_gpus.decorator</code> | <code>条件满足时跳过测试 get_available_gpu_count() &lt; min_gpus； f'Requires at least {min_gpus} GPUs, but only {get_available_gpu_count()} available'</code> |
| <a id="decision-1929c98192f2"></a><code>time_kernel</code> | <code>入口或内部要求 prev_tokens.device.type == 'cuda'</code> <br> <code>入口或内部要求 pt_min &gt;= 0 and pt_max &lt;= inputs.max_window → pt_max=int(prev_tokens.max().item()) if prev_tokens.numel() &gt; 0 else 0；pt_min=int(prev_tokens.min().item()) if prev_tokens.numel() &gt; 0 else 0</code> |
| <a id="decision-bed56fddda7f"></a><code>trtllm_allreduce_fusion；在 not use_oneshot</code> | <code>入口或内部要求 token_num &gt; world_size</code> |

固定源码示例。[bench_checkpointing_ssu.py L1227-L1229](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1227-L1229) · [bench_checkpointing_ssu.py L1230-L1232](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1230-L1232)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-ead1c36374e9"></a><code>MnnvlMemory.open_mnnvl_memory</code> | <code>入口或内部要求 MnnvlMemory.current_mem_offset + aligned_size &lt;= MnnvlMemory.current_rank_stride → aligned_size=(size + granularity - 1) // granularity * granularity</code> <br> <code>入口或内部要求 all((x == size for x in all_rank_allocate_sizes)) → all_rank_allocate_sizes=comm.allgather(size)</code> <br> <code>入口或内部要求 len(all_rank_allocate_sizes) == comm_size → all_rank_allocate_sizes=comm.allgather(size)；comm_size=comm.Get_size()</code> |
| <a id="decision-aa94c51b8de6"></a><code>_Pointer.__init__</code> | <code>入口或内部要求 int(self._pointer) % self._assumed_align == 0； f'pointer must be {self._assumed_align} bytes aligned'</code> |
| <a id="decision-9d5865e7f591"></a><code>_as_cute_dsl_workspace_i8</code> | <code>触发 ValueError not workspace_buffer.is_contiguous()； f'{name} must be contiguous'</code> <br> <code>触发 ValueError workspace_buffer.dtype not in (torch.int8, torch.uint8)； f'{name} must be a torch.int8 or torch.uint8 byte tensor, got {workspace_buffer.dtype}'</code> |
| <a id="decision-af1a5ac44b18"></a><code>make_ptr；在 ¬(isinstance(value, int)) ∧ isinstance(value, ctypes._Pointer)</code> | <code>入口或内部要求 address_value is not None</code> |
| <a id="decision-4ebee1da17d4"></a><code>test_all_registered_trace_templates_have_check</code> | <code>测试要求 not missing → missing=&#91;getattr(template, 'name_prefix', None) or template.op_type for _, template, _ in _TRACE_REGISTRY if template.check is None&#93;</code> |

固定源码示例。[mnnvl.py L500](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/comm/mnnvl.py#L500) · [mnnvl.py L501-L503](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/comm/mnnvl.py#L501-L503)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-557085c5b290"></a><code>GatedDeltaNetChunkedKernel.can_implement</code> | <code>触发 testing.CantImplementError mma_tiler_kv != (128, 128, 64)； f'mma_tiler_kv={mma_tiler_kv} not supported; only (128, 128, 64) is supported'</code> <br> <code>触发 testing.CantImplementError mma_tiler_qk != (64, 64, 128)； f'mma_tiler_qk={mma_tiler_qk} not supported; only (64, 64, 128) is supported'</code> <br> <code>触发 testing.CantImplementError mma_tiler_qkv != (128, 64, 64)； f'mma_tiler_qkv={mma_tiler_qkv} not supported; only (128, 64, 64) is supported'</code> |
| <a id="decision-d4384f7d7991"></a><code>GatedDeltaNetChunkedKernel.can_implement</code> | <code>触发 testing.CantImplementError mma_tiler_qs != (128, 64, 128)； f'mma_tiler_qs={mma_tiler_qs} not supported; only (128, 64, 128) is supported'</code> |
| <a id="decision-133fa1a5ee57"></a><code>_run_ipc_test；在 p ∈ pointers ∧ cur_rank ∈ range(world_size) ∧ i ∈ range(buffer_size_in_bytes // world_size)</code> | <code>测试要求 ord(host_data&#91;i&#93;) == cur_rank → host_data=(ctypes.c_char * buffer_size_in_bytes)()；rank=dist.get_rank()</code> |
| <a id="decision-95a0c92b3f68"></a><code>get_shuffle_matrix_a_row_indices</code> | <code>入口或内部要求 M % shuffle_block_size == 0； f'input_tensor.shape&#91;0&#93; must be multiples of {shuffle_block_size}' → shuffle_block_size=get_shuffle_block_size(epilogue_tile_m)</code> <br> <code>入口或内部要求 input_tensor.dim() == 2； f'input_tensor should be a 2D tensor, not {input_tensor.dim()}'</code> |
| <a id="decision-e4bf0904b3c8"></a><code>get_shuffle_matrix_sf_a_row_indices</code> | <code>入口或内部要求 input_tensor.dim() == 2； f'input_tensor should be a 2D tensor, not {input_tensor.dim()}'</code> |
| <a id="decision-0298f7e7a1e7"></a><code>test_batch_decode_jit_wellknown_alibi_buffer</code> | <code>测试要求 o.shape == (batch_size, num_qo_heads, head_dim) → batch_size=4；head_dim=128</code> |
| <a id="decision-8dab98c12cc4"></a><code>test_batch_prefill_jit_wellknown_mask_buffers</code> | <code>测试要求 〈x〉 == (batch_size * seq_len, num_qo_heads, head_dim) → batch_size=1；head_dim=128；x 取 o_masked.shape、o_ragged_masked.shape</code> |
| <a id="decision-8b041cf1a3b6"></a><code>test_gqa_ragged_prefill_fi_trace</code> | <code>测试要求 axes&#91;'head_dim'&#93;&#91;'value'&#93; == head_dim → axes=defn&#91;'axes'&#93;；head_dim=128</code> |
| <a id="decision-fb07d41fa186"></a><code>test_mm_bf16_fi_trace</code> | <code>测试要求 defn&#91;'inputs'&#93;&#91;'A'&#93;&#91;'shape'&#93; == &#91;'M', 'K'&#93; → defn=flashinfer.gemm.mm_bf16.fi_trace(a=a, b=b)</code> <br> <code>测试要求 defn&#91;'inputs'&#93;&#91;'B'&#93;&#91;'shape'&#93; == &#91;'K', 'N'&#93; → defn=flashinfer.gemm.mm_bf16.fi_trace(a=a, b=b)</code> <br> <code>测试要求 defn&#91;'outputs'&#93;&#91;'C'&#93;&#91;'shape'&#93; == &#91;'M', 'N'&#93; → defn=flashinfer.gemm.mm_bf16.fi_trace(a=a, b=b)</code> |
| <a id="decision-4d3e94c2bb3a"></a><code>test_rmsnorm_fi_trace</code> | <code>测试要求 defn&#91;'inputs'&#93;&#91;'hidden_states'&#93;&#91;'shape'&#93; == &#91;'batch_size', 'hidden_size'&#93; → defn=flashinfer.norm.rmsnorm.fi_trace(input=hidden, weight=weight)</code> <br> <code>测试要求 defn&#91;'inputs'&#93;&#91;'weight'&#93;&#91;'shape'&#93; == &#91;'hidden_size'&#93; → defn=flashinfer.norm.rmsnorm.fi_trace(input=hidden, weight=weight)</code> <br> <code>测试要求 defn&#91;'outputs'&#93;&#91;'output'&#93;&#91;'shape'&#93; == &#91;'batch_size', 'hidden_size'&#93; → defn=flashinfer.norm.rmsnorm.fi_trace(input=hidden, weight=weight)</code> |
| <a id="decision-b1783df10fe5"></a><code>test_top_k_sampling_fi_trace</code> | <code>测试要求 defn&#91;'inputs'&#93;&#91;'probs'&#93;&#91;'shape'&#93; == &#91;'batch_size', 'vocab_size'&#93; → defn=flashinfer.sampling.top_k_sampling_from_probs.fi_trace(probs=probs, top_k=top_k)</code> |
| <a id="decision-1acc72692fd1"></a><code>test_trtllm_batch_decode_mla_fi_trace_dense_and_ragged</code> | <code>测试要求 ragged&#91;'inputs'&#93;&#91;'max_q_len'&#93;&#91;'shape'&#93; is None</code> <br> <code>测试要求 ragged&#91;'inputs'&#93;&#91;'query'&#93;&#91;'shape'&#93; == &#91;'num_tokens', 'num_heads', 'head_dim_qk'&#93;</code> <br> <code>测试要求 ragged&#91;'outputs'&#93;&#91;'output'&#93;&#91;'shape'&#93; == &#91;'num_tokens', 'num_heads', 'kv_lora_rank'&#93;</code> |
| <a id="decision-807dabbd0cf8"></a><code>test_usecase_deepseek_mla_decode</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'head_dim_ckv'&#93;&#91;'value'&#93; == head_dim_ckv → defn=BatchMLAPagedAttentionWrapper.run.fi_trace(q_nope=q_nope, q_pe=q_pe, ckv_cache=ckv_cache, kpe_cache=kpe_cache)；head_dim_ckv=512</code> <br> <code>测试要求 defn&#91;'axes'&#93;&#91;'head_dim_kpe'&#93;&#91;'value'&#93; == head_dim_kpe → defn=BatchMLAPagedAttentionWrapper.run.fi_trace(q_nope=q_nope, q_pe=q_pe, ckv_cache=ckv_cache, kpe_cache=kpe_cache)；head_dim_kpe=64</code> |
| <a id="decision-0ed6c0a7fa1e"></a><code>test_usecase_deepseek_mla_decode</code> | <code>测试要求 defn&#91;'outputs'&#93;&#91;'output'&#93;&#91;'shape'&#93; == &#91;'batch_size', 'num_qo_heads', 'head_dim_ckv'&#93; → defn=BatchMLAPagedAttentionWrapper.run.fi_trace(q_nope=q_nope, q_pe=q_pe, ckv_cache=ckv_cache, kpe_cache=kpe_cache)</code> <br> <code>测试要求 json.loads(json.dumps(defn))&#91;'axes'&#93;&#91;'head_dim_ckv'&#93;&#91;'value'&#93; == 512 → defn=BatchMLAPagedAttentionWrapper.run.fi_trace(q_nope=q_nope, q_pe=q_pe, ckv_cache=ckv_cache, kpe_cache=kpe_cache)</code> |
| <a id="decision-0eb085872eb6"></a><code>test_usecase_llama31_decode_step</code> | <code>测试要求 defn&#91;'axes'&#93;&#91;'head_dim'&#93; == {'type': 'const', 'value': head_dim} → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))；head_dim=128</code> <br> <code>测试要求 defn&#91;'inputs'&#93;&#91;'k_cache'&#93;&#91;'shape'&#93; == &#91;'num_pages', 'page_size', 'num_kv_heads', 'head_dim'&#93; → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))</code> |
| <a id="decision-5643827c8c6b"></a><code>test_usecase_llama31_decode_step</code> | <code>测试要求 defn&#91;'inputs'&#93;&#91;'q'&#93;&#91;'shape'&#93; == &#91;'batch_size', 'num_qo_heads', 'head_dim'&#93; → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))</code> <br> <code>测试要求 defn&#91;'outputs'&#93;&#91;'lse'&#93;&#91;'shape'&#93; == &#91;'batch_size', 'num_qo_heads'&#93; → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))</code> |
| <a id="decision-60aa61e5e0d9"></a><code>test_usecase_llama31_decode_step</code> | <code>测试要求 defn&#91;'outputs'&#93;&#91;'output'&#93;&#91;'shape'&#93; == &#91;'batch_size', 'num_qo_heads', 'head_dim'&#93; → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(save_dir=traces_dir, q=q, paged_kv_cache=(k_cache, v_cache))</code> |
| <a id="decision-4e8ebea02894"></a><code>time_kernel</code> | <code>入口或内部要求 prev_tokens.shape == (inputs.batch,)； f'prev_tokens shape mismatch: got {tuple(prev_tokens.shape)}, expected ({inputs.batch},)'</code> |

固定源码示例。[bench_checkpointing_ssu.py L528-L531](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L528-L531) · [gated_delta_net_chunked.py L358-L360](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/blackwell/gated_delta_net_chunked.py#L358-L360)
