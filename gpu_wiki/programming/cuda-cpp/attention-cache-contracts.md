# 页式注意力与 latent cache · 哪个输入决定有效位置

给两个请求分别准备长度 2 和 1，使用不同物理页并让每页 V 不同。先按各自的 block table、cu_seqlens 与 KV 长度重建有效数据，再按 head 映射、mask/sink、缩放计算 softmax。改动只落在无效页时输出应保持；改变有效 V 时主输出改变，LSE 则由 logits 决定。

**受众和回源。** 这是原算子包用户可用的合同摘要，人工输入可自行构造。下文参考位置相对 `kernel_wiki/aka-cuda-operators-20261030/operators/`，固定树 `448ab852500e244b07dff024418c27e6d097f320`。原输入、原始时长和部署字段仍在原权限位置。

<a id="dual-cache-latent-bf16"></a> <a id="acceptance-dual-cache-latent-bf16"></a> **`dual_cache_latent_bf16`**。BF16 存储的 Q 与两份 cache 在参考中采用 FP32 运算，落 BF16 out。输入是已经选好的稀疏位置，RoPE、生成 top-k、写 cache、最终 output projection 不在这个算子边界。 返回输出 tensor。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#dual-cache-latent-bf16)

原包 `sparse_attention/dual_cache_latent_bf16/problem/reference.py:12`，候选 `solution.py:178` → `_run→self.ext.run@123`。

<a id="dual-cache-latent-fp8"></a> <a id="acceptance-dual-cache-latent-fp8"></a> **`dual_cache_latent_fp8`**。Q 和两份 cache 都要求 E4M3；query 最后维 512，head 数在 8/16/32/64/128 中选。该参考只接连续的三维 HND cache、int32 索引/长度；额外稀疏索引分支被禁用。 返回输出 tensor。 原采样验收。

原包 `sparse_attention/dual_cache_latent_fp8/problem/reference.py:12`，候选 `solution.py:40` → `run_cake_dsv4@94；_target_arch@73；_selected_workspace_bytes@72；torch.empty_like@66；seq_lens.numel@78；workspace_buffer.is_contiguous@86；torch.empty@92；workspace_buffer.numel@87；workspace_buffer.element_size@87；workspace_buffer.data_ptr@88`。

<a id="fmha-bf16"></a> <a id="acceptance-fmha-bf16"></a> **`fmha_bf16`**。Q/KV 的 BF16 存储值送到独立 FP32 softmax 参考。若提供 LSE，返回结果的对数底要按此题转换。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#fmha-bf16)

原包 `fmha/fmha_bf16/problem/reference.py:75`，候选 `solution.py:1450` → `self._fast_cache.get@1513；self._dispatch_cache.get@1557；self._plan@1602；self._workspace@1709；self._fast_entry@1814；self._raw_stream@1818；self._launch@1819；self._forward_slow@1464；self._slot_cache.get@1482；self._cnt.data_ptr@1706；self._register_slot@1824；self._ext_run@1490；self._gcache.get@1516；self._lib.fmha_is_capturing@1522；self._lib.fmha_graph_launch@1524`。

<a id="fmha-bf16-fp8"></a> <a id="acceptance-fmha-bf16-fp8"></a> **`fmha_bf16_fp8`**。Q 是 BF16，KV 采用 FP8。把 cache 的类型改对后仍需保留 bmm1 和 bmm2 缩放的位置与可选窗口。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#fmha-bf16-fp8)

原包 `fmha/fmha_bf16_fp8/problem/reference.py:75`，候选 `solution.py:274` → `self._general@393；self._mirror_for@378；self._bind_fast@392；_REPLAY@347；self._pick_scratch@373；_FMHA@379；query.dim@365；locals@392`。

<a id="fmha-fp16"></a> <a id="acceptance-fmha-fp16"></a> **`fmha_fp16`**。FP16 Q/KV 的原输入与输出类型属于这一题。可用同一页表和因果边界验证相邻请求，但误差阈值与输入位型不能照抄 BF16。 原采样验收。

原包 `fmha/fmha_fp16/problem/reference.py:75`，候选 `solution.py:33` → `self._ext.fmha_compat_context@257；_runtime._run_smallm@111；_runtime._run_hd256_context@194；_runtime._run_context@234；_build.build_compat@256；torch.empty@78；query.is_contiguous@90；out.is_contiguous@91；block_tables.is_contiguous@102；seq_lens.is_contiguous@103；runner@151；TypeError@68；key_cache.stride@96；value_cache.stride@96；query.stride@223`。

<a id="fmha-fp8"></a> <a id="acceptance-fmha-fp8"></a> **`fmha_fp8`**。全 FP8 输入，分别复原用于 QK 和 PV 的 scale。输出 buffer 与可选 LSE 各自按要求写回。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#fmha-fp8)

原包 `fmha/fmha_fp8/problem/reference.py:75`，候选 `solution.py:92` → `self._run@146；self._prepare_call@160；self._stream@146；torch.cuda.current_device@167`。

<a id="fmha-fp8-per-token-head"></a> <a id="acceptance-fmha-fp8-per-token-head"></a> **`fmha_fp8_per_token_head`**。Q/K/V 的量化因子与 token、head 对应而非全张量共用。把两 token 的 scale 交错设值，可检出 head/token 维混用；LSE 按本接口的底数检查。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#fmha-fp8-per-token-head)

原包 `fmha/fmha_fp8_per_token_head/problem/reference.py:71`，候选 `solution.py:1787` → `self._cache.get@1836；self._plan@1886；_ext.fmha_run@1881；self._cache.clear@1890；self._pf_call@1893；_ext.fmha_capture@1884；self._capture_pf@1852；q.data_ptr@1835；out.data_ptr@1835；_fastreplay@1872；h.replay@1825；gr.replay@1858；torch.cuda.is_current_stream_capturing@1883`。

<a id="fmha-mxfp8-qkv"></a> <a id="acceptance-fmha-mxfp8-qkv"></a> **`fmha_mxfp8_qkv`**。Q/K/V 各有自己的 scale 张量，沿相应逻辑 K 维按 32 展开；V 还可有独立的页表。只改变 V scale，应先观察输出而非 QK 的归一分母。 原位写指定输出，返回 None。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#fmha-mxfp8-qkv)

原包 `fmha/fmha_mxfp8_qkv/problem/reference.py:120`，候选 `solution.py:213` → `_stream_handle@253；fwd@254；_extension@248；q_tensor.size@242`。

<a id="fmha-nvfp4-kv"></a> <a id="acceptance-fmha-nvfp4-kv"></a> **`fmha_nvfp4_kv`**。分别按 K 和 V 的布局解两侧 NVFP4 和 K16 scale；参考还会在指定路径将量化输入 clamp 到 ±448 并转换 E4M3。不要用 FP4 payload 的字节布局代替 V 的 stride。 原采样验收。

原包 `fmha/fmha_nvfp4_kv/problem/reference.py:106`，候选 `solution.py:33` → `self._ext.fmha_compat_context@191；torch.empty@78；runner@115；TypeError@68；lse.is_contiguous@104；t.is_contiguous@93`。

<a id="fmha-nvfp4-qkpv"></a> <a id="acceptance-fmha-nvfp4-qkpv"></a> **`fmha_nvfp4_qkpv`**。QK、概率的 pv_mode 转换、PV 是不同环节。输出写回/返回 out；该题验收含性能豁免，不提供与其他已认证结果相同的性能保证。 返回输出 tensor。 性能豁免。

原包 `fmha/fmha_nvfp4_qkpv/problem/reference.py:77`，候选 `solution.py:22` → `_runtime.minimax_h3_varlen_nvfp4_attention@35`。

<a id="mla-absorbed-fp8"></a> <a id="acceptance-mla-absorbed-fp8"></a> **`mla_absorbed_fp8`**。吸收表示的参考采用右下对齐的 causal 边界：第 i 个 query 可见 j≤K长−Q长+i。V 使用所存 K 的前 512 个分量；这一题的 LSE 原口径与按 log2 返回的 expanded 题分开。 原采样验收。

原包 `mla/mla_absorbed_fp8/problem/reference.py:83`，候选 `solution.py:96` → `ext.mla_v0_forward@198；ext.mla_v1_forward@160；_REPLAY@155；ext.mla_v1_fast_replay@179；_ext@158；_install_c_call@196`。

<a id="mla-expanded-bf16"></a> <a id="acceptance-mla-expanded-bf16"></a> **`mla_expanded_bf16`**。前向消费 expanded 的 BF16 Q/K/V 表示；用本题页表重建有效 KV，再按本接口位置写回输出及 LSE。不能传入 latent+RoPE 的 absorbed 布局。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#mla-expanded-bf16)

原包 `mla/mla_expanded_bf16/problem/reference.py:78`，候选 `solution.py:1735` → `_build_all@1789；tc_launch@1822；_pick_engine@1792；_current_stream_ptr@1773；fn@1774；_FAST.get@1784；TypeError@1800；_SYNC_CACHE.get@1851；_drv_capture@1763；query.is_contiguous@1801；key.is_contiguous@1801；value.is_contiguous@1801；out.is_contiguous@1802；query.data_ptr@1831；key.data_ptr@1831`。

<a id="mla-expanded-fp8"></a> <a id="acceptance-mla-expanded-fp8"></a> **`mla_expanded_fp8`**。expanded 表示保留各自的 FP8 输入和 bmm scale。提供 LSE 时参考将自然对数转成 log2 后写回；只比较主输出会漏掉底数差异。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#mla-expanded-fp8)

原包 `mla/mla_expanded_fp8/problem/reference.py:78`，候选 `solution.py:2082` → `_build@2114；ext.mla_launch@2134；q.reshape@2123；torch.empty@2129；o.reshape@2125；ls.reshape@2127`。

<a id="mla-nvfp4"></a> <a id="acceptance-mla-nvfp4"></a> **`mla_nvfp4`**。分块 KV 的部分输出和 LSE 需按归一化权重合并。先核 K16 的 NVFP4 解码，再核不同 KV 分片合并时是否重复乘 scale。 原采样验收。

原包 `mla/mla_nvfp4/problem/reference.py:135`，候选 `solution.py:55` → `self.runner@56`。

<a id="paged-indexed-latent-fp8"></a> <a id="acceptance-paged-indexed-latent-fp8"></a> **`paged_indexed_latent_fp8`**。核给定页表、有效长度及稀疏 top-k 长度。消费原 E4M3 值与两项标量 scale；workspace 与多 CTA 计数缓冲属于调用 ABI。 返回输出 tensor。 原采样验收。

原包 `sparse_attention/paged_indexed_latent_fp8/problem/reference.py:19`，候选 `solution.py:70` → `self._call@88；torch.empty@85`。

<a id="paged-latent-mxfp8-nvfp4"></a> <a id="acceptance-paged-latent-mxfp8-nvfp4"></a> **`paged_latent_mxfp8_nvfp4`**。主/附加 cache 各按给定索引取实际量化行，独立字节解码后用 FP32 参考。返回 out 之外还带 LSE；只交还一个 tensor 会破坏调用约定。 性能豁免。

原包 `sparse_attention/paged_latent_mxfp8_nvfp4/problem/reference.py:40`，候选 `solution.py:42` → `_fwd→_EXT.forward@40`。

[按编程问题回目录](../../README.md#by-problem)

<a id="flashinfer-operand-schemas"></a>

## 怎样从 FlashInfer 固定调用描述配准输入轴、类型和输出？

先找实际 routine、输入/输出，再区分固定轴和变长轴。比如当约束为 batch_size_plus_1=batch_size+1 时，batch_size=2 对应长度 3 的前缀索引；它不是 3 个 batch。输出 tensor、就地修改的输入、可选值和量化 scale 分别核。下面是固定工程保存的 trace-schema，不凭“verified”标签推断本次 GPU 已执行。

<details>
<summary>cascade_merge · 3 个实际配置</summary>

<a id="fi-trace-merge-state-h32-d128"></a>

**merge_state_h32_d128**

该原件的轴为 seq_len=可变 · Number of query tokens.；num_heads=固定 · 32；head_dim=固定 · 128。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | v_a | [seq_len, num_heads, head_dim] · bfloat16 · Attention output from KV segment A. |
| 输入 | s_a | [seq_len, num_heads] · float32 · Logsumexp (base-2) from KV segment A. |
| 输入 | v_b | [seq_len, num_heads, head_dim] · bfloat16 · Attention output from KV segment B. |
| 输入 | s_b | [seq_len, num_heads] · float32 · Logsumexp (base-2) from KV segment B. |
| 输出 | v_merged | [seq_len, num_heads, head_dim] · bfloat16 |
| 输出 | s_merged | [seq_len, num_heads] · float32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/merge_state_h32_d128.json)

<a id="fi-trace-merge-state-in-place-h32-d128"></a>

**merge_state_in_place_h32_d128**

该原件的轴为 seq_len=可变 · Number of query tokens.；num_heads=固定 · 32；head_dim=固定 · 128。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | v | [seq_len, num_heads, head_dim] · bfloat16 · Attention output (updated in-place with merged result). |
| 输入 | s | [seq_len, num_heads] · float32 · Logsumexp (base-2) (updated in-place). |
| 输入 | v_other | [seq_len, num_heads, head_dim] · bfloat16 · Other attention output to merge in. |
| 输入 | s_other | [seq_len, num_heads] · float32 · Other logsumexp (base-2) to merge in. |
| 输入 | mask | [seq_len] · unknown · 可省略 · Boolean mask; if set, only merge where mask is True. |
| 输出 | v | [seq_len, num_heads, head_dim] · bfloat16 · Updated v (in-place). |
| 输出 | s | [seq_len, num_heads] · float32 · Updated s (in-place). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/merge_state_in_place_h32_d128.json)

<a id="fi-trace-merge-states-h32-d128"></a>

**merge_states_h32_d128**

该原件的轴为 seq_len=可变 · Number of query tokens.；num_states=可变 · Number of KV segments to merge.；num_heads=固定 · 32；head_dim=固定 · 128。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | v | [seq_len, num_states, num_heads, head_dim] · bfloat16 · Attention outputs from all KV segments. |
| 输入 | s | [seq_len, num_states, num_heads] · float32 · Logsumexp (base-2) values from all KV segments. |
| 输出 | v_merged | [seq_len, num_heads, head_dim] · bfloat16 |
| 输出 | s_merged | [seq_len, num_heads] · float32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/merge_states_h32_d128.json)

</details>

<details>
<summary>gqa_paged · 4 个实际配置</summary>

<a id="fi-trace-gqa-paged-decode-h32-kv8-d128-ps16"></a>

**gqa_paged_decode_h32_kv8_d128_ps16**

该原件的轴为 batch_size=可变 · Total number of query tokens.；num_qo_heads=固定 · 32；num_kv_heads=固定 · 8；head_dim=固定 · 128；num_pages=可变；page_size=固定 · 16；len_indptr=可变 · Length of kv_indptr array.；num_kv_indices=可变 · Total number of KV page indices.。约束为 len_indptr == batch_size + 1；num_kv_indices == kv_indptr[-1].item()。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [batch_size, num_qo_heads, head_dim] · bfloat16 |
| 输入 | k_cache、v_cache | [num_pages, page_size, num_kv_heads, head_dim] · bfloat16 |
| 输入 | kv_indptr | [len_indptr] · unknown · 可省略 · KV page offsets for each sequence. Set during plan(), not run(). |
| 输入 | kv_indices | [num_kv_indices] · unknown · 可省略 · Page IDs for KV cache lookups. Set during plan(), not run(). |
| 输入 | sm_scale | 原 shape=null · float32 · 可省略 · Softmax scale. Default is (1/sqrt(head_dim)). Set during plan(), not run(). |
| 输入 | return_lse | 原 shape=null · int32 · 可省略 · Bool: also return LSE. |
| 输出 | output | [batch_size, num_qo_heads, head_dim] · bfloat16 |
| 输出 | lse | [batch_size, num_qo_heads] · float32 · 可省略 · The 2-based log-sum-exp of attention logits. |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gqa_paged_decode_h32_kv8_d128_ps16.json)

<a id="fi-trace-gqa-paged-decode-h32-kv8-d128-ps64"></a>

**gqa_paged_decode_h32_kv8_d128_ps64**

该原件的轴为 batch_size=可变 · Total number of query tokens.；num_qo_heads=固定 · 32；num_kv_heads=固定 · 8；head_dim=固定 · 128；num_pages=可变；page_size=固定 · 64；len_indptr=可变 · Length of kv_indptr array.；num_kv_indices=可变 · Total number of KV page indices.。约束为 len_indptr == batch_size + 1；num_kv_indices == kv_indptr[-1].item()。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [batch_size, num_qo_heads, head_dim] · bfloat16 |
| 输入 | k_cache、v_cache | [num_pages, page_size, num_kv_heads, head_dim] · bfloat16 |
| 输入 | kv_indptr | [len_indptr] · unknown · 可省略 · KV page offsets for each sequence. Set during plan(), not run(). |
| 输入 | kv_indices | [num_kv_indices] · unknown · 可省略 · Page IDs for KV cache lookups. Set during plan(), not run(). |
| 输入 | sm_scale | 原 shape=null · float32 · 可省略 · Softmax scale. Default is (1/sqrt(head_dim)). Set during plan(), not run(). |
| 输入 | return_lse | 原 shape=null · int32 · 可省略 · Bool: also return LSE. |
| 输出 | output | [batch_size, num_qo_heads, head_dim] · bfloat16 |
| 输出 | lse | [batch_size, num_qo_heads] · float32 · 可省略 · The 2-based log-sum-exp of attention logits. |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gqa_paged_decode_h32_kv8_d128_ps64.json)

<a id="fi-trace-gqa-paged-prefill-h32-kv8-d128-ps16"></a>

**gqa_paged_prefill_h32_kv8_d128_ps16**

该原件的轴为 num_qo_heads=固定 · 32；num_kv_heads=固定 · 8；head_dim=固定 · 128；page_size=固定 · 16；len_indptr=可变 · Length of indptr arrays (batch_size + 1).；total_q=可变 · Total number of query tokens.；num_kv_indices=可变 · Total number of KV page indices.；num_pages=可变。约束为 total_q == qo_indptr[-1].item()；num_kv_indices == kv_indptr[-1].item()。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [total_q, num_qo_heads, head_dim] · bfloat16 |
| 输入 | k_cache、v_cache | [num_pages, page_size, num_kv_heads, head_dim] · bfloat16 |
| 输入 | qo_indptr | [len_indptr] · unknown · 可省略 · Query offsets for each sequence. Set during plan(), not run(). |
| 输入 | kv_indptr | [len_indptr] · unknown · 可省略 · KV page offsets for each sequence. Set during plan(), not run(). |
| 输入 | kv_indices | [num_kv_indices] · unknown · 可省略 · Page IDs for KV cache lookups. Set during plan(), not run(). |
| 输入 | sm_scale | 原 shape=null · float32 · 可省略 · Softmax scale. Default is (1/sqrt(head_dim)). Set during plan(), not run(). |
| 输入 | return_lse | 原 shape=null · int32 · 可省略 · Bool: also return LSE. |
| 输出 | output | [total_q, num_qo_heads, head_dim] · bfloat16 |
| 输出 | lse | [total_q, num_qo_heads] · float32 · 可省略 · The 2-based log-sum-exp of attention logits. |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gqa_paged_prefill_h32_kv8_d128_ps16.json)

<a id="fi-trace-gqa-paged-decode-h32-kv8-d128-ps16-cudagraph"></a>

**gqa_paged_decode_h32_kv8_d128_ps16**

该原件的轴为 batch_size=可变 · Total number of query tokens.；num_qo_heads=固定 · 32；num_kv_heads=固定 · 8；head_dim=固定 · 128；num_pages=可变；page_size=固定 · 16；len_indptr=可变 · Length of kv_indptr array.；num_kv_indices=可变 · Total number of KV page indices.。约束为 len_indptr == batch_size + 1；num_kv_indices == kv_indptr[-1].item()。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [batch_size, num_qo_heads, head_dim] · bfloat16 |
| 输入 | k_cache、v_cache | [num_pages, page_size, num_kv_heads, head_dim] · bfloat16 |
| 输入 | kv_indptr | [len_indptr] · unknown · 可省略 · KV page offsets for each sequence. Set during plan(), not run(). |
| 输入 | kv_indices | [num_kv_indices] · unknown · 可省略 · Page IDs for KV cache lookups. Set during plan(), not run(). |
| 输入 | sm_scale | 原 shape=null · float32 · 可省略 · Softmax scale. Default is (1/sqrt(head_dim)). Set during plan(), not run(). |
| 输出 | output | [batch_size, num_qo_heads, head_dim] · bfloat16 |
| 输出 | lse | [batch_size, num_qo_heads] · float32 · The 2-based log-sum-exp of attention logits. |

含参考函数，无初始化器。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out_cudagraph/gqa_paged_decode_h32_kv8_d128_ps16.json)

</details>

<details>
<summary>gqa_ragged · 1 个实际配置</summary>

<a id="fi-trace-gqa-ragged-h32-kv8-d128"></a>

**gqa_ragged_h32_kv8_d128**

该原件的轴为 num_qo_heads=固定 · 32；num_kv_heads=固定 · 8；head_dim=固定 · 128；len_indptr=可变 · Length of indptr arrays (batch_size + 1).；total_q=可变 · Total number of query tokens.；total_kv=可变 · Total key-value tokens across all sequences.。约束为 total_q == qo_indptr[-1].item()；total_kv == kv_indptr[-1].item()。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [total_q, num_qo_heads, head_dim] · bfloat16 |
| 输入 | k、v | [total_kv, num_kv_heads, head_dim] · bfloat16 |
| 输入 | qo_indptr | [len_indptr] · unknown · 可省略 · Query offsets for each sequence. Set during plan(), not run(). |
| 输入 | kv_indptr | [len_indptr] · unknown · 可省略 · Key-value offsets for each sequence. Set during plan(), not run(). |
| 输入 | sm_scale | 原 shape=null · float32 · 可省略 · Softmax scale. Default is (1/sqrt(head_dim)). Set during plan(), not run(). |
| 输入 | return_lse | 原 shape=null · int32 · 可省略 · Bool: also return LSE. |
| 输出 | output | [total_q, num_qo_heads, head_dim] · bfloat16 · Attention output tensor. |
| 输出 | lse | [total_q, num_qo_heads] · float32 · 可省略 · The 2-based log-sum-exp of attention logits. |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gqa_ragged_h32_kv8_d128.json)

</details>

<details>
<summary>mla_paged · 5 个实际配置</summary>

<a id="fi-trace-concat-mla-k-h128-nope128-rope64-d192"></a>

**concat_mla_k_h128_nope128_rope64_d192**

该原件的轴为 num_tokens=可变；num_heads=固定 · 128；nope_dim=固定 · 128；rope_dim=固定 · 64；total_dim=固定 · 192 · nope_dim + rope_dim.；num_heads_broadcast=固定 · 1 · Always 1 (k_rope is shared across heads).。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | k | [num_tokens, num_heads, total_dim] · bfloat16 · Output buffer (mutated in place). |
| 输入 | k_nope | [num_tokens, num_heads, nope_dim] · bfloat16 |
| 输入 | k_rope | [num_tokens, num_heads_broadcast, rope_dim] · bfloat16 · Shared across heads (broadcast dim = 1). |
| 输出 | k | [num_tokens, num_heads, total_dim] · bfloat16 · Concatenated [k_nope ‖ k_rope] (in-place). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/concat_mla_k_h128_nope128_rope64_d192.json)

<a id="fi-trace-mla-paged-decode-h16-ckv512-kpe64-ps1"></a>

**mla_paged_decode_h16_ckv512_kpe64_ps1**

该原件的轴为 batch_size=可变；num_qo_heads=固定 · 16 · Number of query heads after tensor parallel split.；head_dim_ckv=固定 · 512；head_dim_kpe=固定 · 64；page_size=固定 · 1；num_pages=可变 · Total number of allocated pages in the KV cache.；len_indptr=可变 · Length of kv_indptr array.；num_kv_indices=可变 · Total number of KV page indices.。约束为 len_indptr == batch_size + 1；num_kv_indices == kv_indptr[-1].item()。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q_nope | [batch_size, num_qo_heads, head_dim_ckv] · bfloat16 · Query tensor without positional encoding component. |
| 输入 | q_pe | [batch_size, num_qo_heads, head_dim_kpe] · bfloat16 · Query positional encoding component. |
| 输入 | ckv_cache | [num_pages, page_size, head_dim_ckv] · bfloat16 · Compressed key-value cache. |
| 输入 | kpe_cache | [num_pages, page_size, head_dim_kpe] · bfloat16 · Key positional encoding cache. |
| 输入 | kv_indptr | [len_indptr] · unknown · 可省略 · KV page offsets for each sequence. Set during plan(), not run(). |
| 输入 | kv_indices | [num_kv_indices] · unknown · 可省略 · Page indices for KV cache lookups. Set during plan(), not run(). |
| 输入 | sm_scale | 原 shape=null · float32 · 可省略 · Softmax scale. Default is (1/sqrt(128 + 64) = 1/sqrt(192)), based on head dimensions before matrix absorption. Set during plan(), not run(). |
| 输入 | ckv_scale | 原 shape=null · float32 · 可省略 · Per-tensor dequantization scale for the compressed-KV cache when kv_data_type is FP8 (real = quantized * ckv_scale). Required together with kpe_scale for the FP8 KV cache path on the fa3 backend. Set during run(), not plan(). |
| 输入 | kpe_scale | 原 shape=null · float32 · 可省略 · Per-tensor dequantization scale for the rope-K cache when kv_data_type is FP8 (real = quantized * kpe_scale). Required together with ckv_scale for the FP8 KV cache path on the fa3 backend. Set during run(), not plan(). |
| 输入 | return_lse | 原 shape=null · int32 · 可省略 · Bool: also return LSE. |
| 输出 | output | [batch_size, num_qo_heads, head_dim_ckv] · bfloat16 |
| 输出 | lse | [batch_size, num_qo_heads] · float32 · 可省略 · The 2-based log-sum-exp of attention logits. |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/mla_paged_decode_h16_ckv512_kpe64_ps1.json)

<a id="fi-trace-mla-paged-decode-h16-ckv512-kpe64-ps64"></a>

**mla_paged_decode_h16_ckv512_kpe64_ps64**

该原件的轴为 batch_size=可变；num_qo_heads=固定 · 16 · Number of query heads after tensor parallel split.；head_dim_ckv=固定 · 512；head_dim_kpe=固定 · 64；page_size=固定 · 64；num_pages=可变 · Total number of allocated pages in the KV cache.；len_indptr=可变 · Length of kv_indptr array.；num_kv_indices=可变 · Total number of KV page indices.。约束为 len_indptr == batch_size + 1；num_kv_indices == kv_indptr[-1].item()。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q_nope | [batch_size, num_qo_heads, head_dim_ckv] · bfloat16 · Query tensor without positional encoding component. |
| 输入 | q_pe | [batch_size, num_qo_heads, head_dim_kpe] · bfloat16 · Query positional encoding component. |
| 输入 | ckv_cache | [num_pages, page_size, head_dim_ckv] · bfloat16 · Compressed key-value cache. |
| 输入 | kpe_cache | [num_pages, page_size, head_dim_kpe] · bfloat16 · Key positional encoding cache. |
| 输入 | kv_indptr | [len_indptr] · unknown · 可省略 · KV page offsets for each sequence. Set during plan(), not run(). |
| 输入 | kv_indices | [num_kv_indices] · unknown · 可省略 · Page indices for KV cache lookups. Set during plan(), not run(). |
| 输入 | sm_scale | 原 shape=null · float32 · 可省略 · Softmax scale. Default is (1/sqrt(128 + 64) = 1/sqrt(192)), based on head dimensions before matrix absorption. Set during plan(), not run(). |
| 输入 | ckv_scale | 原 shape=null · float32 · 可省略 · Per-tensor dequantization scale for the compressed-KV cache when kv_data_type is FP8 (real = quantized * ckv_scale). Required together with kpe_scale for the FP8 KV cache path on the fa3 backend. Set during run(), not plan(). |
| 输入 | kpe_scale | 原 shape=null · float32 · 可省略 · Per-tensor dequantization scale for the rope-K cache when kv_data_type is FP8 (real = quantized * kpe_scale). Required together with ckv_scale for the FP8 KV cache path on the fa3 backend. Set during run(), not plan(). |
| 输入 | return_lse | 原 shape=null · int32 · 可省略 · Bool: also return LSE. |
| 输出 | output | [batch_size, num_qo_heads, head_dim_ckv] · bfloat16 |
| 输出 | lse | [batch_size, num_qo_heads] · float32 · 可省略 · The 2-based log-sum-exp of attention logits. |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/mla_paged_decode_h16_ckv512_kpe64_ps64.json)

<a id="fi-trace-trtllm-batch-decode-mla-h128-d-qk576-ckv512-kpe64-nope512-ps64"></a>

**trtllm_batch_decode_mla_h128_d_qk576_ckv512_kpe64_nope512_ps64**

该原件的轴为 batch_size=可变；q_len_per_request=可变 · Query length per request (MTP depth).；num_heads=固定 · 128；head_dim_qk=固定 · 576；kv_lora_rank=固定 · 512；qk_rope_head_dim=固定 · 64；qk_nope_head_dim=固定 · 512；num_pages=可变；kv_pad_dim=固定 · Always 1; backwards-compat singleton dim in the rank-4 kv_cache layout.；page_size=固定 · 64；max_pages_per_seq=可变；workspace_size=可变 · Workspace buffer length in bytes.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | query | [batch_size, q_len_per_request, num_heads, head_dim_qk] · float16 · Concatenated [Q_nope, Q_pe] query. |
| 输入 | kv_cache | [num_pages, kv_pad_dim, page_size, head_dim_qk] · float16 · Paged KV cache [ckv ‖ kpe]. The kernel accepts both the 3D [num_pages, page_size, head_dim_qk] layout and the rank-4 [num_pages, 1, page_size, head_dim_qk] layout for backwards compatibility; this template models the rank-4 form. |
| 输入 | workspace_buffer | [workspace_size] · int8 · Workspace scratch (flat byte buffer). |
| 输入 | qk_nope_head_dim、kv_lora_rank、qk_rope_head_dim、max_seq_len | 原 shape=null · int32 |
| 输入 | block_tables | [batch_size, max_pages_per_seq] · int32 · Page table mapping per sequence. |
| 输入 | seq_lens | [batch_size] · int32 |
| 输入 | bmm1_scale | 原 shape=null · float32 · 可省略 · Fused scale applied after Q @ K^T (includes 1/sqrt(head_dim_qk)). |
| 输入 | bmm2_scale | 原 shape=null · float32 · 可省略 · Scale applied after softmax @ V. |
| 输入 | skip_softmax_threshold_scale_factor | 原 shape=null · float32 · 可省略 · Threshold for skip-softmax sparsity (None disables). |
| 输出 | output | [batch_size, q_len_per_request, num_heads, kv_lora_rank] · float16 |

含参考函数，无初始化器。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/trtllm_batch_decode_mla_h128_d_qk576_ckv512_kpe64_nope512_ps64.json)

<a id="fi-trace-xqa-batch-decode-mla-h128-d-qk576-ckv512-kpe64-nope512-ps64"></a>

**xqa_batch_decode_mla_h128_d_qk576_ckv512_kpe64_nope512_ps64**

该原件的轴为 batch_size=可变；q_len_per_request=可变 · Query length per request (must be 1).；num_heads=固定 · 128；head_dim_qk=固定 · 576；kv_lora_rank=固定 · 512；qk_rope_head_dim=固定 · 64；qk_nope_head_dim=固定 · 512；num_pages=可变；kv_pad_dim=固定 · Always 1; backwards-compat singleton dim in the rank-4 kv_cache layout.；page_size=固定 · 64；max_pages_per_seq=可变；workspace_size=可变 · Workspace buffer length in bytes.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | query | [batch_size, q_len_per_request, num_heads, head_dim_qk] · float8_e4m3fn |
| 输入 | kv_cache | [num_pages, kv_pad_dim, page_size, head_dim_qk] · float8_e4m3fn |
| 输入 | workspace_buffer | [workspace_size] · int8 |
| 输入 | qk_nope_head_dim、kv_lora_rank、qk_rope_head_dim、max_seq_len | 原 shape=null · int32 |
| 输入 | block_tables | [batch_size, max_pages_per_seq] · int32 |
| 输入 | seq_lens | [batch_size] · int32 |
| 输入 | bmm1_scale、bmm2_scale | 原 shape=null · float32 · 可省略 |
| 输出 | output | [batch_size, q_len_per_request, num_heads, kv_lora_rank] · float8_e4m3fn |

含参考函数，无初始化器。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/xqa_batch_decode_mla_h128_d_qk576_ckv512_kpe64_nope512_ps64.json)

</details>

<details>
<summary>page_append · 1 个实际配置</summary>

<a id="fi-trace-append-paged-kv-cache-kv8-d128"></a>

**append_paged_kv_cache_kv8_d128**

该原件的轴为 nnz_kv=可变 · Total K/V tokens to append.；num_kv_heads=固定 · 8；head_dim=固定 · 128；num_pages=可变；page_size=固定；batch_size=可变；batch_size_plus_1=可变 · batch_size + 1.；num_kv_indices=可变 · Flat length of kv_indices.。约束为 batch_size_plus_1 == batch_size + 1。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | append_key、append_value | [nnz_kv, num_kv_heads, head_dim] · bfloat16 |
| 输入 | batch_indices | [nnz_kv] · int32 · Per-token batch index. |
| 输入 | positions | [nnz_kv] · int32 · Per-token absolute position. |
| 输入 | paged_kv_cache | [num_pages, page_size, num_kv_heads, head_dim] · unknown · Paged KV cache (tuple or single tensor). |
| 输入 | kv_indices | [num_kv_indices] · int32 |
| 输入 | kv_indptr | [batch_size_plus_1] · int32 |
| 输入 | kv_last_page_len | [batch_size] · int32 |
| 输出 | paged_kv_cache | [num_pages, page_size, num_kv_heads, head_dim] · bfloat16 · Updated paged KV cache (in-place). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/append_paged_kv_cache_kv8_d128.json)

</details>

<details>
<summary>rope · 15 个实际配置</summary>

<a id="fi-trace-llama31-rope-h32-kv8-d128"></a>

**llama31_rope_h32_kv8_d128**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；batch_size=可变 · Number of sequences in the batch.；num_q_heads=固定 · 32；num_k_heads=固定 · 8；head_dim=固定 · 128；batch_size_plus_1=可变 · batch_size + 1.。约束为 batch_size_plus_1 == batch_size + 1。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输入 | k | [nnz, num_k_heads, head_dim] · bfloat16 |
| 输入 | indptr | [batch_size_plus_1] · int32 · Ragged batch indptr, shape (batch_size + 1). |
| 输入 | offsets | [batch_size] · int32 · Per-sequence starting position offset. |
| 输入 | rotary_dim | 原 shape=null · int32 · 可省略 · If None, uses head_dim. Rotate only the first `rotary_dim` dims. |
| 输入 | interleave | 原 shape=null · int32 · 可省略 · Bool: interleaved (True) vs half-split (False) rotation. |
| 输入 | rope_scale | 原 shape=null · float32 · 可省略 · Scale factor. |
| 输入 | rope_theta | 原 shape=null · float32 · 可省略 · Theta value. |
| 输入 | low_freq_factor | 原 shape=null · float32 · 可省略 · Llama 3.1 low-frequency scaling factor. |
| 输入 | high_freq_factor | 原 shape=null · float32 · 可省略 · Llama 3.1 high-frequency scaling factor. |
| 输入 | old_context_len | 原 shape=null · int32 · 可省略 · Original pretraining context length. |
| 输出 | q_rope | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输出 | k_rope | [nnz, num_k_heads, head_dim] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/llama31_rope_h32_kv8_d128.json)

<a id="fi-trace-llama31-rope-inplace-h32-kv8-d128"></a>

**llama31_rope_inplace_h32_kv8_d128**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；batch_size=可变 · Number of sequences in the batch.；num_q_heads=固定 · 32；num_k_heads=固定 · 8；head_dim=固定 · 128；batch_size_plus_1=可变 · batch_size + 1.。约束为 batch_size_plus_1 == batch_size + 1。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输入 | k | [nnz, num_k_heads, head_dim] · bfloat16 |
| 输入 | indptr | [batch_size_plus_1] · int32 · Ragged batch indptr, shape (batch_size + 1). |
| 输入 | offsets | [batch_size] · int32 · Per-sequence starting position offset. |
| 输入 | rotary_dim | 原 shape=null · int32 · 可省略 · If None, uses head_dim. Rotate only the first `rotary_dim` dims. |
| 输入 | interleave | 原 shape=null · int32 · 可省略 · Bool: interleaved (True) vs half-split (False) rotation. |
| 输入 | rope_scale | 原 shape=null · float32 · 可省略 · Scale factor. |
| 输入 | rope_theta | 原 shape=null · float32 · 可省略 · Theta value. |
| 输入 | low_freq_factor | 原 shape=null · float32 · 可省略 · Llama 3.1 low-frequency scaling factor. |
| 输入 | high_freq_factor | 原 shape=null · float32 · 可省略 · Llama 3.1 high-frequency scaling factor. |
| 输入 | old_context_len | 原 shape=null · int32 · 可省略 · Original pretraining context length. |
| 输出 | q | [nnz, num_q_heads, head_dim] · bfloat16 · Updated q (in-place). |
| 输出 | k | [nnz, num_k_heads, head_dim] · bfloat16 · Updated k (in-place). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/llama31_rope_inplace_h32_kv8_d128.json)

<a id="fi-trace-llama31-rope-pos-ids-h32-kv8-d128"></a>

**llama31_rope_pos_ids_h32_kv8_d128**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads=固定 · 32；num_k_heads=固定 · 8；head_dim=固定 · 128。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输入 | k | [nnz, num_k_heads, head_dim] · bfloat16 |
| 输入 | pos_ids | [nnz] · int32 · Per-token position index. |
| 输入 | rotary_dim、interleave | 原 shape=null · int32 · 可省略 |
| 输入 | rope_scale、rope_theta | 原 shape=null · float32 · 可省略 |
| 输入 | low_freq_factor | 原 shape=null · float32 · 可省略 · Llama 3.1 low-frequency scaling factor. |
| 输入 | high_freq_factor | 原 shape=null · float32 · 可省略 · Llama 3.1 high-frequency scaling factor. |
| 输入 | old_context_len | 原 shape=null · int32 · 可省略 · Original pretraining context length. |
| 输出 | q_rope | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输出 | k_rope | [nnz, num_k_heads, head_dim] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/llama31_rope_pos_ids_h32_kv8_d128.json)

<a id="fi-trace-llama31-rope-pos-ids-inplace-h32-kv8-d128"></a>

**llama31_rope_pos_ids_inplace_h32_kv8_d128**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads=固定 · 32；num_k_heads=固定 · 8；head_dim=固定 · 128。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输入 | k | [nnz, num_k_heads, head_dim] · bfloat16 |
| 输入 | pos_ids | [nnz] · int32 · Per-token position index. |
| 输入 | rotary_dim、interleave | 原 shape=null · int32 · 可省略 |
| 输入 | rope_scale、rope_theta | 原 shape=null · float32 · 可省略 |
| 输入 | low_freq_factor | 原 shape=null · float32 · 可省略 · Llama 3.1 low-frequency scaling factor. |
| 输入 | high_freq_factor | 原 shape=null · float32 · 可省略 · Llama 3.1 high-frequency scaling factor. |
| 输入 | old_context_len | 原 shape=null · int32 · 可省略 · Original pretraining context length. |
| 输出 | q | [nnz, num_q_heads, head_dim] · bfloat16 · Updated q (in-place). |
| 输出 | k | [nnz, num_k_heads, head_dim] · bfloat16 · Updated k (in-place). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/llama31_rope_pos_ids_inplace_h32_kv8_d128.json)

<a id="fi-trace-mla-rope-quantize-fp8-h128-kv64-rope64"></a>

**mla_rope_quantize_fp8_h128_kv64_rope64**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads=固定 · 128；rope_dim=固定 · 64 · Rotary dimension.；no_rope_dim=可变 · Non-rotary dimension (can be 0 if no nope branch).；max_seq_len=可变 · cos_sin_cache length.；rotary_dim=固定 · 64。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q_rope | [nnz, num_q_heads, rope_dim] · bfloat16 · Query rotary part (fp16/bf16). |
| 输入 | k_rope | [nnz, rope_dim] · bfloat16 · Key rotary part. MLA passes a 2D [nnz, rope_dim] tensor (num_k_heads=1 rank-compressed). |
| 输入 | q_nope | [nnz, num_q_heads, no_rope_dim] · bfloat16 · 可省略 · Query non-rotary part; None allowed. |
| 输入 | k_nope | [nnz, no_rope_dim] · bfloat16 · 可省略 · Key non-rotary part. MLA passes a 2D [nnz, no_rope_dim] tensor. |
| 输入 | cos_sin_cache | [max_seq_len, rotary_dim] · float32 · Cos concatenated with sin along the last axis. |
| 输入 | pos_ids | [nnz] · int64 |
| 输入 | is_neox | 原 shape=null · int32 · 可省略 · Bool: Neox half-split (True) vs interleaved (False). |
| 输入 | quant_scale_q、quant_scale_kv | 原 shape=null · float32 · 可省略 |
| 输出 | q_rope_out | [nnz, num_q_heads, rope_dim] · float8_e4m3fn |
| 输出 | k_rope_out | [nnz, rope_dim] · float8_e4m3fn |
| 输出 | q_nope_out | [nnz, num_q_heads, no_rope_dim] · float8_e4m3fn |
| 输出 | k_nope_out | [nnz, no_rope_dim] · float8_e4m3fn |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/mla_rope_quantize_fp8_h128_kv64_rope64.json)

<a id="fi-trace-mla-rope-quantize-fp8-h128-rope64"></a>

**mla_rope_quantize_fp8_h128_rope64**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads=固定 · 128；rope_dim=固定 · 64 · Rotary dimension.；no_rope_dim=可变 · Non-rotary dimension (can be 0 if no nope branch).；max_seq_len=可变 · cos_sin_cache length.；rotary_dim=固定 · 64。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q_rope | [nnz, num_q_heads, rope_dim] · bfloat16 · Query rotary part (fp16/bf16). |
| 输入 | k_rope | [nnz, rope_dim] · bfloat16 · Key rotary part. MLA passes a 2D [nnz, rope_dim] tensor (num_k_heads=1 rank-compressed). |
| 输入 | q_nope | [nnz, num_q_heads, no_rope_dim] · bfloat16 · 可省略 · Query non-rotary part; None allowed. |
| 输入 | k_nope | [nnz, no_rope_dim] · bfloat16 · 可省略 · Key non-rotary part. MLA passes a 2D [nnz, no_rope_dim] tensor. |
| 输入 | cos_sin_cache | [max_seq_len, rotary_dim] · float32 · Cos concatenated with sin along the last axis. |
| 输入 | pos_ids | [nnz] · int64 |
| 输入 | is_neox | 原 shape=null · int32 · 可省略 · Bool: Neox half-split (True) vs interleaved (False). |
| 输入 | quant_scale_q、quant_scale_kv | 原 shape=null · float32 · 可省略 |
| 输出 | q_rope_out | [nnz, num_q_heads, rope_dim] · float8_e4m3fn |
| 输出 | k_rope_out | [nnz, rope_dim] · float8_e4m3fn |
| 输出 | q_nope_out | [nnz, num_q_heads, no_rope_dim] · float8_e4m3fn |
| 输出 | k_nope_out | [nnz, no_rope_dim] · float8_e4m3fn |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/mla_rope_quantize_fp8_h128_rope64.json)

<a id="fi-trace-rope-cos-sin-cache-d128"></a>

**rope_cos_sin_cache_d128**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads_x_head_size=固定 · 4096 · num_q_heads * head_size (flattened query dimension).；num_k_heads_x_head_size=固定 · 1024 · num_k_heads * head_size (flattened key dimension).；head_size=固定 · 128；max_seq_len=可变 · cos_sin_cache length (max supported position).；rotary_dim=固定 · 128 · Rotary dimension (cos+sin concatenated along last axis).。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | positions | [nnz] · int32 · Per-token position index. |
| 输入 | query | [nnz, num_q_heads_x_head_size] · bfloat16 · Flattened query tensor (nnz, num_q_heads * head_size). |
| 输入 | key | [nnz, num_k_heads_x_head_size] · bfloat16 · Flattened key tensor (nnz, num_k_heads * head_size). |
| 输入 | head_size | 原 shape=null · int32 · Head dimension. |
| 输入 | cos_sin_cache | [max_seq_len, rotary_dim] · float32 · Precomputed cos+sin cache; cos first half, sin second half. |
| 输入 | is_neox | 原 shape=null · int32 · 可省略 · Bool: Neox (True) vs interleaved (False). |
| 输出 | query_out | [nnz, num_q_heads_x_head_size] · bfloat16 |
| 输出 | key_out | [nnz, num_k_heads_x_head_size] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rope_cos_sin_cache_d128.json)

<a id="fi-trace-rope-cos-sin-cache-inplace-d128"></a>

**rope_cos_sin_cache_inplace_d128**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads_x_head_size=固定 · 4096 · num_q_heads * head_size (flattened query dimension).；num_k_heads_x_head_size=固定 · 1024 · num_k_heads * head_size (flattened key dimension).；head_size=固定 · 128；max_seq_len=可变 · cos_sin_cache length (max supported position).；rotary_dim=固定 · 128 · Rotary dimension (cos+sin concatenated along last axis).。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | positions | [nnz] · int32 · Per-token position index. |
| 输入 | query | [nnz, num_q_heads_x_head_size] · bfloat16 · Flattened query tensor (nnz, num_q_heads * head_size). |
| 输入 | key | [nnz, num_k_heads_x_head_size] · bfloat16 · Flattened key tensor (nnz, num_k_heads * head_size). |
| 输入 | head_size | 原 shape=null · int32 · Head dimension. |
| 输入 | cos_sin_cache | [max_seq_len, rotary_dim] · float32 · Precomputed cos+sin cache; cos first half, sin second half. |
| 输入 | is_neox | 原 shape=null · int32 · 可省略 · Bool: Neox (True) vs interleaved (False). |
| 输出 | query | [nnz, num_q_heads_x_head_size] · bfloat16 · Updated query (in-place). |
| 输出 | key | [nnz, num_k_heads_x_head_size] · bfloat16 · Updated key (in-place). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rope_cos_sin_cache_inplace_d128.json)

<a id="fi-trace-rope-h32-kv8-d128"></a>

**rope_h32_kv8_d128**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；batch_size=可变 · Number of sequences in the batch.；num_q_heads=固定 · 32；num_k_heads=固定 · 8；head_dim=固定 · 128；batch_size_plus_1=可变 · batch_size + 1.。约束为 batch_size_plus_1 == batch_size + 1。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输入 | k | [nnz, num_k_heads, head_dim] · bfloat16 |
| 输入 | indptr | [batch_size_plus_1] · int32 · Ragged batch indptr, shape (batch_size + 1). |
| 输入 | offsets | [batch_size] · int32 · Per-sequence starting position offset. |
| 输入 | rotary_dim | 原 shape=null · int32 · 可省略 · If None, uses head_dim. Rotate only the first `rotary_dim` dims. |
| 输入 | interleave | 原 shape=null · int32 · 可省略 · Bool: interleaved (True) vs half-split (False) rotation. |
| 输入 | rope_scale | 原 shape=null · float32 · 可省略 · Scale factor. |
| 输入 | rope_theta | 原 shape=null · float32 · 可省略 · Theta value. |
| 输出 | q_rope | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输出 | k_rope | [nnz, num_k_heads, head_dim] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rope_h32_kv8_d128.json)

<a id="fi-trace-rope-inplace-h32-kv8-d128"></a>

**rope_inplace_h32_kv8_d128**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；batch_size=可变 · Number of sequences in the batch.；num_q_heads=固定 · 32；num_k_heads=固定 · 8；head_dim=固定 · 128；batch_size_plus_1=可变 · batch_size + 1.。约束为 batch_size_plus_1 == batch_size + 1。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输入 | k | [nnz, num_k_heads, head_dim] · bfloat16 |
| 输入 | indptr | [batch_size_plus_1] · int32 · Ragged batch indptr, shape (batch_size + 1). |
| 输入 | offsets | [batch_size] · int32 · Per-sequence starting position offset. |
| 输入 | rotary_dim | 原 shape=null · int32 · 可省略 · If None, uses head_dim. Rotate only the first `rotary_dim` dims. |
| 输入 | interleave | 原 shape=null · int32 · 可省略 · Bool: interleaved (True) vs half-split (False) rotation. |
| 输入 | rope_scale | 原 shape=null · float32 · 可省略 · Scale factor. |
| 输入 | rope_theta | 原 shape=null · float32 · 可省略 · Theta value. |
| 输出 | q | [nnz, num_q_heads, head_dim] · bfloat16 · Updated q (in-place). |
| 输出 | k | [nnz, num_k_heads, head_dim] · bfloat16 · Updated k (in-place). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rope_inplace_h32_kv8_d128.json)

<a id="fi-trace-rope-pos-ids-h32-kv8-d128"></a>

**rope_pos_ids_h32_kv8_d128**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads=固定 · 32；num_k_heads=固定 · 8；head_dim=固定 · 128。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输入 | k | [nnz, num_k_heads, head_dim] · bfloat16 |
| 输入 | pos_ids | [nnz] · int32 · Per-token position index. |
| 输入 | rotary_dim、interleave | 原 shape=null · int32 · 可省略 |
| 输入 | rope_scale、rope_theta | 原 shape=null · float32 · 可省略 |
| 输出 | q_rope | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输出 | k_rope | [nnz, num_k_heads, head_dim] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rope_pos_ids_h32_kv8_d128.json)

<a id="fi-trace-rope-pos-ids-inplace-h32-kv8-d128"></a>

**rope_pos_ids_inplace_h32_kv8_d128**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads=固定 · 32；num_k_heads=固定 · 8；head_dim=固定 · 128。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [nnz, num_q_heads, head_dim] · bfloat16 |
| 输入 | k | [nnz, num_k_heads, head_dim] · bfloat16 |
| 输入 | pos_ids | [nnz] · int32 · Per-token position index. |
| 输入 | rotary_dim、interleave | 原 shape=null · int32 · 可省略 |
| 输入 | rope_scale、rope_theta | 原 shape=null · float32 · 可省略 |
| 输出 | q | [nnz, num_q_heads, head_dim] · bfloat16 · Updated q (in-place). |
| 输出 | k | [nnz, num_k_heads, head_dim] · bfloat16 · Updated k (in-place). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rope_pos_ids_inplace_h32_kv8_d128.json)

<a id="fi-trace-rope-quantize-fp8-append-paged-kv-cache-h8-kv2-rope64-ps16"></a>

**rope_quantize_fp8_append_paged_kv_cache_h8_kv2_rope64_ps16**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads=固定 · 8；num_k_heads=固定 · 2；rope_dim=固定 · 64；no_rope_dim=可变；head_dim=可变 · Full KV head_dim (nope + rope); unset for MLA.；max_seq_len=可变；rotary_dim=固定 · 64；num_pages=可变；page_size=固定 · 16；batch_size=可变；batch_size_plus_1=可变；num_kv_indices=可变。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q_rope | [nnz, num_q_heads, rope_dim] · bfloat16 |
| 输入 | k_rope | [nnz, num_k_heads, rope_dim] · bfloat16 |
| 输入 | q_nope | [nnz, num_q_heads, no_rope_dim] · bfloat16 · 可省略 |
| 输入 | k_nope | [nnz, num_k_heads, no_rope_dim] · bfloat16 · 可省略 |
| 输入 | v | [nnz, num_k_heads, head_dim] · bfloat16 · 可省略 · GQA/MHA value tensor (None for MLA). |
| 输入 | cos_sin_cache | [max_seq_len, rotary_dim] · float32 |
| 输入 | pos_ids、batch_indices、positions | [nnz] · int32 |
| 输入 | k_cache | [num_pages, page_size, num_k_heads, head_dim] · float8_e4m3fn · Paged K cache from the paged_kv_cache tuple. |
| 输入 | v_cache | [num_pages, page_size, num_k_heads, head_dim] · float8_e4m3fn · Paged V cache from the paged_kv_cache tuple. |
| 输入 | kv_indices | [num_kv_indices] · int32 |
| 输入 | kv_indptr | [batch_size_plus_1] · int32 |
| 输入 | is_neox | 原 shape=null · int32 · 可省略 |
| 输入 | quant_scale_q、quant_scale_kv | 原 shape=null · float32 · 可省略 |
| 输出 | q_rope_out | [nnz, num_q_heads, rope_dim] · float8_e4m3fn |
| 输出 | q_nope_out | [nnz, num_q_heads, no_rope_dim] · float8_e4m3fn |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rope_quantize_fp8_append_paged_kv_cache_h8_kv2_rope64_ps16.json)

<a id="fi-trace-rope-quantize-fp8-h128-kv64-rope64"></a>

**rope_quantize_fp8_h128_kv64_rope64**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads=固定 · 128；num_k_heads=固定 · 64 · Number of K/V heads for the GQA/MHA path.；rope_dim=固定 · 64 · Rotary dimension.；no_rope_dim=可变 · Non-rotary dimension (can be 0 if no nope branch).；max_seq_len=可变 · cos_sin_cache length.；rotary_dim=固定 · 64。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q_rope | [nnz, num_q_heads, rope_dim] · bfloat16 · Query rotary part (fp16/bf16). |
| 输入 | k_rope | [nnz, num_k_heads, rope_dim] · bfloat16 · Key rotary part. |
| 输入 | q_nope | [nnz, num_q_heads, no_rope_dim] · bfloat16 · 可省略 · Query non-rotary part; None allowed. |
| 输入 | k_nope | [nnz, num_k_heads, no_rope_dim] · bfloat16 · 可省略 · Key non-rotary part; None allowed. |
| 输入 | cos_sin_cache | [max_seq_len, rotary_dim] · float32 · Cos concatenated with sin along the last axis. |
| 输入 | pos_ids | [nnz] · int32 |
| 输入 | is_neox | 原 shape=null · int32 · 可省略 · Bool: Neox half-split (True) vs interleaved (False). |
| 输入 | quant_scale_q、quant_scale_kv | 原 shape=null · float32 · 可省略 |
| 输出 | q_rope_out | [nnz, num_q_heads, rope_dim] · float8_e4m3fn |
| 输出 | k_rope_out | [nnz, num_k_heads, rope_dim] · float8_e4m3fn |
| 输出 | q_nope_out | [nnz, num_q_heads, no_rope_dim] · float8_e4m3fn |
| 输出 | k_nope_out | [nnz, num_k_heads, no_rope_dim] · float8_e4m3fn |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rope_quantize_fp8_h128_kv64_rope64.json)

<a id="fi-trace-rope-quantize-fp8-h8-kv2-rope64"></a>

**rope_quantize_fp8_h8_kv2_rope64**

该原件的轴为 nnz=可变 · Total number of tokens across the batch.；num_q_heads=固定 · 8；num_k_heads=固定 · 2 · Number of K/V heads for the GQA/MHA path.；rope_dim=固定 · 64 · Rotary dimension.；no_rope_dim=可变 · Non-rotary dimension (can be 0 if no nope branch).；max_seq_len=可变 · cos_sin_cache length.；rotary_dim=固定 · 64。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q_rope | [nnz, num_q_heads, rope_dim] · bfloat16 · Query rotary part (fp16/bf16). |
| 输入 | k_rope | [nnz, num_k_heads, rope_dim] · bfloat16 · Key rotary part. |
| 输入 | q_nope | [nnz, num_q_heads, no_rope_dim] · bfloat16 · 可省略 · Query non-rotary part; None allowed. |
| 输入 | k_nope | [nnz, num_k_heads, no_rope_dim] · bfloat16 · 可省略 · Key non-rotary part; None allowed. |
| 输入 | cos_sin_cache | [max_seq_len, rotary_dim] · float32 · Cos concatenated with sin along the last axis. |
| 输入 | pos_ids | [nnz] · int32 |
| 输入 | is_neox | 原 shape=null · int32 · 可省略 · Bool: Neox half-split (True) vs interleaved (False). |
| 输入 | quant_scale_q、quant_scale_kv | 原 shape=null · float32 · 可省略 |
| 输出 | q_rope_out | [nnz, num_q_heads, rope_dim] · float8_e4m3fn |
| 输出 | k_rope_out | [nnz, num_k_heads, rope_dim] · float8_e4m3fn |
| 输出 | q_nope_out | [nnz, num_q_heads, no_rope_dim] · float8_e4m3fn |
| 输出 | k_nope_out | [nnz, num_k_heads, no_rope_dim] · float8_e4m3fn |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rope_quantize_fp8_h8_kv2_rope64.json)

</details>

<details>
<summary>segment_gemm · 1 个实际配置</summary>

<a id="fi-trace-segment-gemm-run-k128-n64"></a>

**segment_gemm_run_k128_n64**

该原件的轴为 total_rows=可变 · Total rows across all segments.；K=固定 · 128；N=固定 · 64；batch_size=可变 · Number of segments.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | x | [total_rows, K] · bfloat16 · Stacked segment inputs, row-concatenated. |
| 输入 | weights | [batch_size, K, N] · bfloat16 · Per-segment weight tensors (may be shared across segments). |
| 输出 | output | [total_rows, N] · bfloat16 |

含参考函数，无初始化器。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/segment_gemm_run_k128_n64.json)

</details>

<details>
<summary>single_decode · 1 个实际配置</summary>

<a id="fi-trace-single-decode-h32-kv8-d128"></a>

**single_decode_h32_kv8_d128**

该原件的轴为 num_qo_heads=固定 · 32；num_kv_heads=固定 · 8；head_dim=固定 · 128；kv_len=可变 · Length of the K/V context.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [num_qo_heads, head_dim] · bfloat16 |
| 输入 | k | [kv_len, num_kv_heads, head_dim] · bfloat16 · Key cache, shape varies with kv_layout (default NHD). |
| 输入 | v | [kv_len, num_kv_heads, head_dim] · bfloat16 · Value cache, shape varies with kv_layout (default NHD). |
| 输出 | output | [num_qo_heads, head_dim] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/single_decode_h32_kv8_d128.json)

</details>

<details>
<summary>single_prefill · 1 个实际配置</summary>

<a id="fi-trace-single-prefill-h32-kv8-d128"></a>

**single_prefill_h32_kv8_d128**

该原件的轴为 num_qo_heads=固定 · 32；num_kv_heads=固定 · 8；head_dim=固定 · 128；qo_len=可变 · Length of the query sequence.；kv_len=可变 · Length of the K/V sequence.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [qo_len, num_qo_heads, head_dim] · bfloat16 |
| 输入 | k、v | [kv_len, num_kv_heads, head_dim] · bfloat16 |
| 输出 | output | [qo_len, num_qo_heads, head_dim] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/single_prefill_h32_kv8_d128.json)

</details>

<details>
<summary>xqa · 3 个实际配置</summary>

<a id="fi-trace-xqa-batch-decode-h8-kv16-d128-ps2"></a>

**xqa_batch_decode_h8_kv16_d128_ps2**

该原件的轴为 num_tokens=可变 · Total query tokens across the batch.；num_heads=固定 · 8；num_kv_heads=固定 · 16；head_dim=固定 · 128；page_size=固定 · 2；num_pages=可变；kv_cache_dim=固定 · 2 · 1 for interleaved (K,V) single tensor; 2 for separate K/V halves.；batch_size=可变；max_pages_per_seq=可变 · Maximum number of pages per sequence (block_tables width).。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | query | [num_tokens, num_heads, head_dim] · bfloat16 |
| 输入 | kv_cache | [num_pages, kv_cache_dim, num_kv_heads, page_size, head_dim] · bfloat16 · Paged KV cache (5-D HND or 2-tuple NHD). |
| 输入 | block_tables | [batch_size, max_pages_per_seq] · int32 |
| 输入 | seq_lens | [batch_size] · int32 |
| 输入 | max_seq_len | 原 shape=null · int32 |
| 输入 | bmm1_scale | 原 shape=null · float32 · 可省略 · Scale applied after Q @ K^T. |
| 输入 | bmm2_scale | 原 shape=null · float32 · 可省略 · Scale applied after softmax @ V. |
| 输出 | output | [num_tokens, num_heads, head_dim] · bfloat16 |

含参考函数，无初始化器。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/xqa_batch_decode_h8_kv16_d128_ps2.json)

<a id="fi-trace-xqa-h1-kv16-d8-ps2"></a>

**xqa_h1_kv16_d8_ps2**

该原件的轴为 batch_size=可变；beam_width=固定 · 1；num_heads_qo=固定 · 1；num_kv_heads=固定 · 16；head_dim=固定 · 8；num_pages=可变；page_size=固定 · 2；max_pages_per_seq=可变；workspace_size=可变；num_semaphores=可变。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q、output | [batch_size, beam_width, num_heads_qo, head_dim] · bfloat16 |
| 输入 | k_cache、v_cache | [num_pages, page_size, num_kv_heads, head_dim] · bfloat16 |
| 输入 | page_table | [batch_size, max_pages_per_seq] · int32 |
| 输入 | seq_lens | [batch_size, beam_width] · uint32 |
| 输入 | workspace_buffer | [workspace_size] · uint8 |
| 输入 | semaphores | [num_semaphores] · uint32 |
| 输入 | num_kv_heads、page_size | 原 shape=null · int32 |
| 输出 | output | [batch_size, beam_width, num_heads_qo, head_dim] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/xqa_h1_kv16_d8_ps2.json)

<a id="fi-trace-xqa-mla-h1-ckv128-kpe1-ps64"></a>

**xqa_mla_h1_ckv128_kpe1_ps64**

该原件的轴为 batch_size=可变；beam_width=固定；num_heads_qo=固定 · 1；head_dim_ckv=固定 · 128；head_dim_qk=固定；num_kv_heads=固定；num_pages=可变；page_size=固定 · 64；max_pages_per_seq=可变；workspace_size=可变；num_semaphores=可变。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [batch_size, beam_width, num_heads_qo, head_dim_qk] · float8_e4m3fn |
| 输入 | k_cache、v_cache | [num_pages, page_size, num_kv_heads, head_dim_qk] · float8_e4m3fn |
| 输入 | page_table | [batch_size, max_pages_per_seq] · int32 |
| 输入 | seq_lens | [batch_size, beam_width] · int32 |
| 输入 | output | [batch_size, beam_width, num_heads_qo, head_dim_ckv] · unknown |
| 输入 | workspace_buffer | [workspace_size] · uint8 |
| 输入 | semaphores | [num_semaphores] · uint32 |
| 输入 | page_size | 原 shape=null · int32 |
| 输出 | output | [batch_size, beam_width, num_heads_qo, head_dim_ckv] · float8_e4m3fn |

含参考函数，无初始化器。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/xqa_mla_h1_ckv128_kpe1_ps64.json)

</details>

<a id="decide-operations"></a>

## 数据传给谁，何时发生可见的效果

先认出操作的真实接收者和作用域，再核对出现非缺省实参、地址空间或控制路径的调用。声明、提交和完成分别使用各自的返回值或事件。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-95d895189e8a"></a><code>aux_tensors</code> | <code>&#91;batch_bias, head_scale, q_pos_bias, kv_pos_bias, rel_pos_scale&#93; → ¬(aux_type == 'kv') ∧ ¬(aux_type == 'q') ∧ ¬(aux_type == 'q_and_kv') ∧ ¬(aux_type == 'q_concat') ∧ ¬(aux_type == 'kv_with_cu') ∧ aux_type == 'multi_buffer' → aux_tensors</code> |
| <a id="decision-862fd7a1bdd2"></a><code>flag_kv_cache_dtype</code> | <code>&#91;'-DCACHE_ELEM_ENUM=1'&#93; → ¬(kv_cache_dtype == torch.float8_e4m3fn) ∧ kv_cache_dtype == torch.int8 → flag_kv_cache_dtype</code> <br> <code>&#91;'-DCACHE_ELEM_ENUM=2'&#93; → 〈x〉 == torch.float8_e4m3fn → flag_kv_cache_dtype；x 取 input_dtype、kv_cache_dtype</code> <br> <code>&#91;'-DCACHE_ELEM_ENUM=3'&#93; → ¬(kv_cache_dtype == torch.float8_e4m3fn) ∧ ¬(kv_cache_dtype == torch.int8) ∧ kv_cache_dtype == torch.uint8 → flag_kv_cache_dtype</code> |
| <a id="decision-8e5a732f3c2c"></a><code>flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla.fi_trace</code> | <code>flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla.fi_trace(query=torch.empty(2, 3, 128, 576, dtype=torch.bfloat16), **common) → dense</code> <br> <code>flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla.fi_trace(query=torch.empty(5, 128, 576, dtype=torch.bfloat16), cum_seq_lens_q=torch.tensor(&#91;0, 2, 5&#93;, dtype=torch.int32), max_q_len=3, **common) → ragged</code> |
| <a id="decision-0d8fb18929c8"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('dtype', &#91;torch.bfloat16&#93;) → 〈x〉；x 取 test_parameterized_masks、test_static_masks、test_varlen_parameterized_masks、test_varlen_static_masks</code> |
| <a id="decision-d3d82bb6c548"></a><code>softmax_scale</code> | <code>1.0 / math.sqrt(headdim) → softmax_scale</code> |
| <a id="decision-d43fa2df226a"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(output.float(), ref.float(), atol=0.001, rtol=0.001) → test_nvfp4_kv_dequant</code> |

固定源码示例。[test_mask_mod.py L670](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L670) · [test_mask_mod.py L711](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L711)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e14453b4f33a"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('mask_name,window_size', &#91;('causal', None), ('block_causal', None), ('sliding_window', 128), ('sliding_window', 256), ('sliding_window', 512), ('document', None)&#93;) → test_parameterized_masks</code> <br> <code>pytest.mark.parametrize('mask_name,window_size', &#91;('causal', None), ('block_causal', None), ('sliding_window', 128), ('sliding_window', 256), ('sliding_window', 512)&#93;) → test_dq_write_order_parameterized_masks</code> |
| <a id="decision-784eebb0c593"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('nheads', &#91;16&#93;) → test_parameterized_masks</code> <br> <code>pytest.mark.parametrize('nheads', &#91;16&#93;) → test_static_masks</code> |
| <a id="decision-9e09eced899f"></a><code>torch.cuda.manual_seed</code> | <code>torch.cuda.manual_seed(10086) → test_stem_oam_prep_paged_kv</code> |
| <a id="decision-29d7553c08bc"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(out, expected, rtol=0.02, atol=0.02) → test_flash_attn_fwd_mask_mod_aux_scalars_matches_flex</code> <br> <code>torch.testing.assert_close(out_tma, out_cpasync, atol=0.03, rtol=0.001) → test_gemm_varlen_k_tma_gather_matches_cpasync</code> |

固定源码示例。[test_mask_mod.py L667](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L667) · [test_mask_mod.py L708](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L708)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-dcb00afb538c"></a><code>flat_divide</code> | <code>flat_divide( tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _, s_q_idx, sched_meta.begin_req_idx), Tile&lt;Int&lt;BLOCK_M&gt;, Int&lt;HEAD_DIM_K&gt;&gt;{} )；flat_divide( tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _, s_q_idx, batch_idx+1), Tile&lt;Int&lt;BLOCK_M&gt;, Int&lt;HEAD_DIM_K&gt;&gt;{} ) → (warp_idx == 0 &amp;&amp; elect_one_sync()) → sm90::decode::sparse_fp8::KernelTemplate&lt;MODEL_TYPE, NUM_HEADS&gt;::devfunc；(warpgroup_idx == 0) ∧ batch_idx &lt;= sched_meta.end_req_idx ∧ (threadIdx.x/32 == 0 &amp;&amp; elect_one_sync()) ∧ (batch_idx != sched_meta.end_req_idx) → sm90::decode::sparse_fp8::KernelTemplate&lt;MODEL_TYPE, NUM_HEADS&gt;::devfunc</code> |
| <a id="decision-365fd653f9bf"></a><code>flat_divide</code> | <code>flat_divide(sQ, Shape&lt;Int&lt;T::BLOCK_SIZE_M&gt;, _64&gt;{})；flat_divide(sKV, Shape&lt;Int&lt;T::PAGE_BLOCK_SIZE&gt;, _64&gt;{})；flat_divide(tma_gO, Shape&lt;Int&lt;T::BLOCK_SIZE_M&gt;, Int&lt;T::HEAD_DIM_V&gt;&gt;{})；flat_divide(tma_gQ, Shape&lt;Int&lt;T::BLOCK_SIZE_M&gt;, Int&lt;T::HEAD_DIM_K&gt;&gt;{})；flat_divide(sV, Shape&lt;Int&lt;T::HEAD_DIM_V/2&gt;, Int&lt;T::PAGE_BLOCK_SIZE&gt;&gt;{})；flat_divide(sQ, Shape&lt;Int&lt;T::BLOCK_SIZE_M&gt;, Int&lt;T::PAGE_BLOCK_SIZE&gt;&gt;{}) → sm90::warpgroup_cooperative_qkt_gemm；(IS_NO_SPLIT) ∧ (threadIdx.x == 0) → sm90::store_o；(threadIdx.x == 0) → sm90::launch_q_copy；sm90::get_half_V；sm90::flash_fwd_splitkv_mla_kernel</code> |
| <a id="decision-b917e4275d05"></a><code>pytest.mark.skipif</code> | <code>pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason='Paged KV cache only supported on SM100') → test_score_mod_with_paged_kvcache</code> <br> <code>pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason='SM100-only test') → test_sm100_block_sparse_q_stage1</code> <br> <code>pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason='Test uses SM100 block mask conventions (2*tile_m)') → test_single_doc_bwd_minimal</code> |
| <a id="decision-3fb9cbfab159"></a><code>pytest.mark.skipif</code> | <code>pytest.mark.skipif(COMPUTE_CAPABILITY != 9, reason='SM90-only test') → test_sm90_block_sparse_score_mod_backward_with_dq_swapab</code> <br> <code>pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason='SM100/SM110 SplitKV forward only') → test_varlen_block_sparse_splitkv_matches_unsplit</code> <br> <code>pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason='SM100/SM110 persistent forward only') → test_persistent_blocksparse_empty_tiles</code> |
| <a id="decision-320cef4636c8"></a><code>sparse_tile_m</code> | <code>2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m → sparse_tile_m</code> <br> <code>2 * tile_m → COMPUTE_CAPABILITY == 10 → sparse_tile_m</code> |

固定源码示例。[test_mask_mod.py L1223](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L1223) · [test_mask_mod.py L1415](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L1415)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-2935b3e1ce1e"></a><code>aux_tensors</code> | <code>&#91;bias&#93; → aux_type == 'batch' → aux_tensors</code> <br> <code>&#91;bias&#93; → aux_type == 'kv' → aux_tensors</code> <br> <code>&#91;bias&#93; → ¬(aux_type == 'kv') ∧ aux_type == 'q' → aux_tensors</code> <br> <code>&#91;bias&#93; → ¬(aux_type == 'kv') ∧ ¬(aux_type == 'q') ∧ ¬(aux_type == 'q_and_kv') ∧ aux_type == 'q_concat' → aux_tensors</code> <br> <code>&#91;buffer&#93; → cute_score_mod == score_mod_10 → aux_tensors</code> <br> <code>&#91;doc_ids&#93; → ¬(mask_name == 'causal') ∧ ¬(mask_name == 'sliding_window') ∧ mask_name == 'document' → aux_tensors</code> |
| <a id="decision-3d3779586553"></a><code>aux_tensors</code> | <code>&#91;doc_ids_q, doc_ids_k&#93; → mask_name == 'global_packed_doc' → aux_tensors</code> <br> <code>&#91;head_bias, pos_bias&#93; → ¬(aux_type == 'batch') ∧ aux_type == 'dual_buffer' → aux_tensors</code> <br> <code>&#91;kv_bias&#93; → ¬(aux_type == 'kv') ∧ ¬(aux_type == 'q') ∧ ¬(aux_type == 'q_and_kv') ∧ ¬(aux_type == 'q_concat') ∧ aux_type == 'kv_with_cu' → aux_tensors</code> <br> <code>&#91;make_packed_mask_aux_tensor(batch_size, max_seqlen_q, max_seqlen_k)&#93; → needs_aux → aux_tensors</code> |
| <a id="decision-ec5b372468dd"></a><code>aux_tensors</code> | <code>&#91;make_packed_mask_aux_tensor(batch_size, seqlen_q, seqlen_k)&#93; → needs_aux → aux_tensors</code> <br> <code>&#91;q_bias, kv_bias&#93; → ¬(aux_type == 'kv') ∧ ¬(aux_type == 'q') ∧ aux_type == 'q_and_kv' → aux_tensors</code> <br> <code>&#91;thresholds&#93; → ¬(mask_name == 'global_packed_doc') ∧ mask_name == 'global_ima' → aux_tensors</code> |
| <a id="decision-aa59c21c7be5"></a><code>aux_tensors_arg</code> | <code>&#91;doc_ids&#93; → mask_name == 'document' → aux_tensors_arg</code> |
| <a id="decision-9024c7227808"></a><code>mask_name</code> | <code>mask_name in STATIC_MASKS → 决定真/假分支</code> <br> <code>mask_name not in PARAMETERIZED_MASK_FACTORIES → 决定真/假分支</code> |
| <a id="decision-dc3dbe727ffe"></a><code>max_blocks</code> | <code>0 → config.use_mask_mod ∧ blocksparse_torch_tensors is not None ∧ config.verbose ∧ config.use_varlen → max_blocks</code> |
| <a id="decision-5e80356ee03e"></a><code>num_sms</code> | <code>num_sms &lt;= 0 → 决定真/假分支</code> |
| <a id="decision-7ee1f41bbd08"></a><code>tensors&#91;'aux_tensors'&#93;</code> | <code>&#91;doc_id.contiguous()&#93; → config.use_mask_mod ∧ config.mask_mod_name == 'document' → tensors&#91;'aux_tensors'&#93;</code> |
| <a id="decision-92a50e568ff6"></a><code>torch.Generator</code> | <code>torch.Generator(device=device).manual_seed(seed) → g</code> |

固定源码示例。[mask_mod_definitions.py L304](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/mask_mod_definitions.py#L304) · [mask_mod_definitions.py L307](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/mask_mod_definitions.py#L307)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-c916c57dd893"></a><code>cute::tiled_divide</code> | <code>cute::tiled_divide(mK_paged_cur, Shape&lt;Int&lt;kGmemElemsPerLoad&gt;&gt;{})；cute::tiled_divide(mV_paged_cur, Shape&lt;Int&lt;kGmemElemsPerLoad&gt;&gt;{}) → m &lt; size&lt;1&gt;(tKsK) → mK_paged_cur_copy；m &lt; size&lt;1&gt;(tVsV) ∧ (EvenN &#124;&#124; m &lt; size&lt;1&gt;(tVsV) - 1 &#124;&#124; get&lt;0&gt;(tVcV(_0{}, m, _0{})) &lt; kBlockN) → mV_paged_cur_copy；m &lt; size&lt;1&gt;(tKrK) → mK_paged_cur_copy；m &lt; size&lt;1&gt;(tVrV) → mV_paged_cur_copy</code> |

固定源码示例。[paged_kv.h L235-L337](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/paged_kv.h#L235-L337)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-c13505728a53"></a><code>cu_block_idx_offsets</code> | <code>None → cu_seqlens_q is not None → cu_block_idx_offsets</code> |
| <a id="decision-5144f0ce5077"></a><code>cu_seqlens.ndim</code> | <code>cu_seqlens.ndim != 1 → 决定真/假分支</code> |
| <a id="decision-a199c8721b25"></a><code>cute::make_identity_tensor</code> | <code>cute::make_identity_tensor(Shape&lt;Int&lt;kBlockN&gt;, Int&lt;kHeadDim&gt;&gt;{})；cute::make_identity_tensor(Shape&lt;Int&lt;kBlockN&gt;, Int&lt;kHeadDimV&gt;&gt;{}) → flash::PagedKVManager；cV；cK</code> |
| <a id="decision-3bcc11442392"></a><code>fp8_kvcache_layout</code> | <code>None → fp8_kvcache_layout</code> |
| <a id="decision-53de61e63e0d"></a><code>kv_len.ndim</code> | <code>kv_len.ndim != 1 → 决定真/假分支</code> |
| <a id="decision-b7fb146d4fa1"></a><code>kv_shape</code> | <code>&#91;total_num_pages, 2, num_kv_heads, page_size_d, head_dim&#93; → kv_layout_d == 'HND' → kv_shape</code> |
| <a id="decision-24e4873b7384"></a><code>paged_kv.dim</code> | <code>paged_kv.dim() != 5 or paged_kv.shape&#91;1&#93; != 2 → ¬(input_layout == 'PACKED_QKV') ∧ ¬(input_layout == 'CONTIGUOUS_Q_KV') ∧ input_layout == 'Q_PAGED_KV_NHD' → 决定真/假分支</code> <br> <code>paged_kv.dim() != 5 or paged_kv.shape&#91;1&#93; != 2 → ¬(input_layout == 'PACKED_QKV') ∧ ¬(input_layout == 'CONTIGUOUS_Q_KV') ∧ ¬(input_layout == 'Q_PAGED_KV_NHD') ∧ input_layout == 'Q_PAGED_KV_HND' → 决定真/假分支</code> |
| <a id="decision-fd1d0d462dfc"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('headdim', &#91;128&#93;) → test_parameterized_masks</code> <br> <code>pytest.mark.parametrize('headdim', &#91;128&#93;) → test_static_masks</code> <br> <code>pytest.mark.parametrize('shape_kwargs', &#91;dict(device='cuda', nnz_kv=4, batch_size=2, head_dim_ckv=512, head_dim_kpe=64, page_size=16, num_pages=4), dict(device='cuda', nnz_kv=7, batch_size=3, head_dim_ckv=512, head_dim_kpe=64, page_size=8, num_pages=6)&#93;) → test_append_paged_mla_kv_cache_reference_correctness</code> |
| <a id="decision-e9350300c70c"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('tile_m,tile_n', &#91;(128, 128), (128, 112), (64, 128)&#93;) → test_parameterized_masks</code> <br> <code>pytest.mark.parametrize('tile_m,tile_n', &#91;(128, 128), (128, 112)&#93;) → test_static_masks</code> |
| <a id="decision-a1c4de5657f3"></a><code>qkv.dim</code> | <code>qkv.dim() != 4 or qkv.shape&#91;1&#93; != 3 → input_layout == 'PACKED_QKV' → 决定真/假分支</code> |
| <a id="decision-f2406fd17004"></a><code>qkv.ndim</code> | <code>qkv.ndim not in (2, 3) → 决定真/假分支</code> |

固定源码示例。[test_mask_mod.py L669](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L669) · [test_mask_mod.py L676](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L676)

<a id="decide-predicates"></a>

## 哪些输入会触发编译或运行门禁

先把输入代入右列的布尔式。编译期约束要求表达式为真；条件中出现的 mode 序号依照这个特化的张量布局。

### 坐标、布局与分块

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-575ceba6d75b"></a><code>hpc::attention::decode::kernels::smallm_attention_decode_fp8_qpertoken_perhead_kvpertensor_dynamic_splitk_kernel；(idx &gt;= kMathThreads) ∧ (true) ∧ (is_leader_in_load) → hpc::attention::decode::kernels::smallm_attention_decode_fp8_qpertoken_perhead_kvpertensor_dynamic_splitk_kernel</code> | <code>smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic_splitk_kernels.cuh</code> |
| <a id="decision-5261156d70b6"></a><code>hpc::attention::decode::kernels::smallm_attention_decode_fp8_qpertoken_perhead_kvpertensor_static_splitk_kernel；(idx &gt;= kMathThreads) ∧ (is_leader_in_load) → hpc::attention::decode::kernels::smallm_attention_decode_fp8_qpertoken_perhead_kvpertensor_static_splitk_kernel</code> | <code>smallm_fp8_qpertoken_perhead_kvpertensor_dim128_static_splitk_kernels.cuh</code> |

固定源码示例。[smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic_splitk_kernels.cuh L62-L166](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/attention/decode/sm90/dynamic/smallm_fp8_qpertoken_perhead_kvpertensor_dim128_dynamic_splitk_kernels.cuh#L62-L166) · [smallm_fp8_qpertoken_perhead_kvpertensor_dim128_static_splitk_kernels.cuh L87-L162](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/attention/decode/sm90/static/smallm_fp8_qpertoken_perhead_kvpertensor_dim128_static_splitk_kernels.cuh#L87-L162)

<a id="decide-reject"></a>

## 怎样从拒绝条件找出需要修改的输入

Python 入口在相应分支检查 shape、dtype、参数组合或可用后端。表中写“触发”时，表达式为真即执行所列异常。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-66a3e19053e4"></a><code>_compute_routing_for_method；在 routing_method_type == RoutingMethodType.DeepSeekV3</code> | <code>触发 ValueError n_group is None or topk_group is None or routed_scaling_factor is None； 'DeepSeekV3 routing requires n_group, topk_group, and routed_scaling_factor'</code> |
| <a id="decision-63e50696c45d"></a><code>test_cute_score_mod_bwd_aux_scalars_matches_flex；在 (cute_out, ref_fp32, pt) ∈ ((out_cute, out_ref_fp32, out_pt), (dq_cute, dq_ref_fp32, dq_pt), (dk_cute, dk_ref_fp32, dk_pt), (dv_cute, dv_ref_fp32, dv_pt))</code> | <code>测试要求 (cute_out - ref).abs().max().item() &lt;= rtol * (pt - ref).abs().max().item() + atol → atol=2 * (ref_fp32 + 0.3 - 0.3 - ref_fp32).abs().max().item()；ref=ref_fp32.to(cute_out.dtype)</code> |
| <a id="decision-b364ea3cd7e2"></a><code>test_cute_score_mod_with_aux_tensors_vectorized；在 cute_score_mod == score_mod_10</code> | <code>测试要求 buffer.shape == (batch_size,) → batch_size=2；buffer=torch.randn(batch_size, device='cuda', dtype=dtype) * 0.1</code> |
| <a id="decision-7ad14ce033ce"></a><code>test_cute_score_mod_with_aux_tensors_vectorized；在 ¬(cute_score_mod == score_mod_10) ∧ cute_score_mod == score_mod_11</code> | <code>测试要求 head_bias.shape == (num_q_heads,) → head_bias=torch.randn(num_q_heads, device='cuda', dtype=dtype) * 0.2；num_q_heads=num_kv_heads * qhead_per_kvhead</code> <br> <code>测试要求 pos_scale.shape == (seqlen_q,) → pos_scale=torch.arange(seqlen_q, device='cuda', dtype=dtype) * 0.01</code> |
| <a id="decision-743589056c1d"></a><code>test_cute_vs_flex_attention</code> | <code>测试要求 not torch.isnan(out_ref_fp32).any() → out_ref_fp32=run_flex_reference(q, k, v, eager_score_mod, dtype=torch.float32)</code> <br> <code>测试要求 torch.isfinite(out_ref_fp32).all() → out_ref_fp32=run_flex_reference(q, k, v, eager_score_mod, dtype=torch.float32)</code> |
| <a id="decision-cff8aaf636a8"></a><code>test_cute_vs_flex_attention_with_aux_tensors</code> | <code>测试要求 not torch.isnan(out_ref_fp32).any() → out_ref_fp32=run_flex_reference(q, k, v, eager_score_mod, dtype=torch.float32)</code> <br> <code>测试要求 torch.isfinite(out_ref_fp32).all() → out_ref_fp32=run_flex_reference(q, k, v, eager_score_mod, dtype=torch.float32)</code> |
| <a id="decision-a2a74fac8b7e"></a><code>test_cute_vs_flex_attention_with_aux_tensors；在 cute_score_mod == score_mod_10</code> | <code>测试要求 buffer.shape == (batch_size,) → batch_size=2；buffer=torch.randn(batch_size, device='cuda', dtype=dtype) * 0.1</code> |
| <a id="decision-9f3010c05070"></a><code>test_cute_vs_flex_attention_with_aux_tensors；在 ¬(cute_score_mod == score_mod_10) ∧ cute_score_mod == score_mod_11</code> | <code>测试要求 head_bias.shape == (num_q_heads,) → head_bias=torch.randn(num_q_heads, device='cuda', dtype=dtype) * 0.2；num_q_heads=num_kv_heads * qhead_per_kvhead</code> <br> <code>测试要求 pos_scale.shape == (seqlen_q,) → pos_scale=torch.arange(seqlen_q, device='cuda', dtype=dtype) * 0.01</code> |
| <a id="decision-d9b1aa7d7752"></a><code>test_gqa_block_sparse_broadcast_pattern_recompilation</code> | <code>测试要求 err_broadcast_dq &lt; 0.1； f'Broadcast dQ error too large: {err_broadcast_dq:.2e}' → err_broadcast_dq=(dq_broadcast - dq_ref).abs().max().item()</code> <br> <code>测试要求 err_no_broadcast_dq &lt; 0.1； f'No-broadcast dQ error too large: {err_no_broadcast_dq:.2e}' → err_no_broadcast_dq=(dq_no_broadcast - dq_ref).abs().max().item()</code> |
| <a id="decision-bfc85a9b1380"></a><code>test_gqa_expand_stride_zero_bug</code> | <code>测试要求 cute_dk_err &lt;= bwd_rtol * pt_dk_err + dk_atol； f'dK error too large: {cute_dk_err:.2e}' → bwd_rtol=2；cute_dk_err=(dk - dk_ref.to(dtype)).abs().max().item()</code> <br> <code>测试要求 cute_dq_err &lt;= bwd_rtol * pt_dq_err + dq_atol； f'dQ error too large: {cute_dq_err:.2e}' → bwd_rtol=2；cute_dq_err=(dq - dq_ref.to(dtype)).abs().max().item()</code> |
| <a id="decision-9f14f4584607"></a><code>test_gqa_expand_stride_zero_bug</code> | <code>测试要求 cute_dv_err &lt;= bwd_rtol * pt_dv_err + dv_atol； f'dV error too large: {cute_dv_err:.2e}' → bwd_rtol=2；cute_dv_err=(dv - dv_ref.to(dtype)).abs().max().item()</code> |
| <a id="decision-cd9b499e8b03"></a><code>test_score_mod_with_paged_kvcache</code> | <code>测试要求 not torch.isnan(out_ref_fp32).any() → out_ref_fp32=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod_fp32, dtype=torch.float32)</code> <br> <code>测试要求 out_cute.shape == out_ref_fp32.shape == out_pt.shape → out_pt=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod)；out_ref_fp32=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod_fp32, dtype=torch.float32)</code> |
| <a id="decision-6f491802073b"></a><code>test_score_mod_with_paged_kvcache</code> | <code>测试要求 torch.isfinite(out_ref_fp32).all() → out_ref_fp32=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod_fp32, dtype=torch.float32)</code> |
| <a id="decision-8fea4ba044e6"></a><code>test_score_mod_with_paged_kvcache_aux_tensors</code> | <code>测试要求 not torch.isnan(out_ref_fp32).any() → out_ref_fp32=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod_fp32, dtype=torch.float32)</code> <br> <code>测试要求 out_cute.shape == out_ref_fp32.shape == out_pt.shape → out_pt=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod)；out_ref_fp32=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod_fp32, dtype=torch.float32)</code> |
| <a id="decision-07261e135180"></a><code>test_score_mod_with_paged_kvcache_aux_tensors</code> | <code>测试要求 torch.isfinite(out_ref_fp32).all() → out_ref_fp32=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod_fp32, dtype=torch.float32)</code> |
| <a id="decision-4923b82b40ed"></a><code>test_single_doc_bwd_minimal</code> | <code>测试要求 dk_err &lt; 0.05； f'dK error too large: {dk_err:.2e}' → dk_err=(dk_cute - dk_ref.to(dtype)).abs().max().item()</code> <br> <code>测试要求 dq_err &lt; 0.05； f'dQ error too large: {dq_err:.2e}' → dq_err=(dq_cute - dq_ref.to(dtype)).abs().max().item()</code> <br> <code>测试要求 dv_err &lt; 0.05； f'dV error too large: {dv_err:.2e}' → dv_err=(dv_cute - dv_ref.to(dtype)).abs().max().item()</code> |
| <a id="decision-def02fbf9434"></a><code>test_varlen_construction</code> | <code>测试要求 〈x〉 is t → args2=VarlenArguments(mCuSeqlensM=t, mCuSeqlensK=None, mAIdx=t)；t=torch.zeros(4, dtype=torch.int32, device='cuda')；x 取 args2.mAIdx、args2.mCuSeqlensM</code> |
| <a id="decision-d139b2e12328"></a><code>test_varlen_score_mod_with_paged_kvcache_global</code> | <code>测试要求 out_cute.shape == out_ref_fp32.shape； f'Shape mismatch: {out_cute.shape} vs {out_ref_fp32.shape}' → out_cute=torch.empty_like(q)；out_ref_fp32=run_flex_varlen_ref(q_ref, k_ref, v_ref, ref_cu_q, ref_cu_k, eager_score_mod, dtype=torch.float32)</code> |

固定源码示例。[test_mask_mod.py L1297](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L1297) · [test_mask_mod.py L1298](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L1298)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-13d03b8862d9"></a><code>TestCLCFallback.test_varlen_mha_uses_static</code> | <code>测试要求 sched_mode == SchedulingMode.STATIC</code> |
| <a id="decision-e823ae9c608f"></a><code>_run_mask_test</code> | <code>测试要求 cute_error &lt;= rtol * pt_error + fwd_atol； f'Kernel error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}' → cute_error=(out_cute - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(out_cute).any() → out_cute=out_tuple&#91;0&#93;</code> <br> <code>测试要求 not torch.isnan(out_ref_fp32).any() → out_ref_fp32=compute_reference_flex_attn(tensors_fp32, mask_mod_flex, block_size)</code> |
| <a id="decision-8716d1e9715a"></a><code>_run_mask_test</code> | <code>测试要求 torch.isfinite(out_cute).all() → out_cute=out_tuple&#91;0&#93;</code> <br> <code>测试要求 torch.isfinite(out_ref_fp32).all() → out_ref_fp32=compute_reference_flex_attn(tensors_fp32, mask_mod_flex, block_size)</code> |
| <a id="decision-4359341e3afa"></a><code>_run_mask_test；在 mask_name == 'sliding_window'</code> | <code>测试要求 window_size is not None</code> |
| <a id="decision-5a1b3a40433b"></a><code>_run_mask_test；在 needs_backward</code> | <code>测试要求 cute_dk_err &lt;= bwd_rtol * pt_dk_err + dk_atol； f'dK error too large: {cute_dk_err:.2e}' → bwd_rtol=2；cute_dk_err=(dk_cute - dk_ref).abs().max().item()</code> <br> <code>测试要求 cute_dq_err &lt;= bwd_rtol * pt_dq_err + dq_atol； f'dQ error too large: {cute_dq_err:.2e}' → bwd_rtol=2；cute_dq_err=(dq_cute - dq_ref).abs().max().item()</code> <br> <code>测试要求 cute_dv_err &lt;= bwd_rtol * pt_dv_err + dv_atol； f'dV error too large: {cute_dv_err:.2e}' → bwd_rtol=2；cute_dv_err=(dv_cute - dv_ref).abs().max().item()</code> |
| <a id="decision-ac725bbd5e25"></a><code>_run_mask_test；在 needs_backward</code> | <code>测试要求 not torch.isnan(dk_cute).any()； 'dK contains NaN'</code> <br> <code>测试要求 not torch.isnan(dq_cute).any()； 'dQ contains NaN'</code> <br> <code>测试要求 not torch.isnan(dv_cute).any()； 'dV contains NaN'</code> |
| <a id="decision-fbdac7e86b6f"></a><code>_run_mask_test；在 ¬(kv_mode == 'mha') ∧ ¬(kv_mode == 'gqa')</code> | <code>触发 ValueError ¬(kv_mode == 'mqa')</code> |
| <a id="decision-5277bf482189"></a><code>_run_varlen_global_mask_test；在 ¬(mask_name == 'global_packed_doc') ∧ ¬(mask_name == 'global_ima')</code> | <code>触发 ValueError ¬(mask_name == 'global_causal_window')</code> |
| <a id="decision-81b49b3f29a0"></a><code>_run_varlen_mask_test；在 ¬(mask_name == 'document') ∧ ¬(mask_name == 'ima') ∧ ¬(mask_name in STATIC_MASKS)</code> | <code>触发 ValueError ¬(mask_name in PARAMETERIZED_MASK_FACTORIES)</code> |
| <a id="decision-ac2d60980f02"></a><code>assert_bwd_matches_reference</code> | <code>测试要求 cute_dk_err &lt;= bwd_rtol * pt_dk_err + dk_atol； f'dK error too large: {cute_dk_err:.2e}' → bwd_rtol=2；cute_dk_err=(dk_cute - dk_ref).abs().max().item()</code> <br> <code>测试要求 cute_dq_err &lt;= bwd_rtol * pt_dq_err + dq_atol； f'dQ error too large: {cute_dq_err:.2e}' → bwd_rtol=2；cute_dq_err=(dq_cute - dq_ref).abs().max().item()</code> <br> <code>测试要求 cute_dv_err &lt;= bwd_rtol * pt_dv_err + dv_atol； f'dV error too large: {cute_dv_err:.2e}' → bwd_rtol=2；cute_dv_err=(dv_cute - dv_ref).abs().max().item()</code> |
| <a id="decision-342adeee59e9"></a><code>assert_bwd_matches_reference</code> | <code>测试要求 not torch.isnan(dk_cute).any()； 'dK contains NaN'</code> <br> <code>测试要求 not torch.isnan(dq_cute).any()； 'dQ contains NaN'</code> <br> <code>测试要求 not torch.isnan(dv_cute).any()； 'dV contains NaN'</code> |
| <a id="decision-5bbd6e28e4f2"></a><code>assert_fwd_matches_reference</code> | <code>测试要求 cute_error &lt;= rtol * pt_error + fwd_atol； f'Kernel error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}' → cute_error=(out_cute - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(out_cute).any()</code> <br> <code>测试要求 not torch.isnan(out_ref_fp32).any()</code> <br> <code>测试要求 torch.isfinite(out_cute).all()</code> <br> <code>测试要求 torch.isfinite(out_ref_fp32).all()</code> |
| <a id="decision-e6b1172f52c2"></a><code>check_results</code> | <code>测试要求 cute_error &lt;= tol； f'{test_name}: CuTE error {cute_error:.2e} exceeds tolerance {tol:.2e}' → tol=rtol * pt_error + fwd_atol + extra_atol</code> <br> <code>测试要求 not torch.isnan(out_cute).any()； f'{test_name}: NaN in output'</code> <br> <code>测试要求 torch.isfinite(out_cute).all()； f'{test_name}: Inf in output'</code> |
| <a id="decision-a90ad1522121"></a><code>check_varlen_output_seqused</code> | <code>测试要求 (out_masked - out_ref_masked).abs().max().item() &lt;= 2 * (out_pt_masked - out_ref_masked).abs().max().item() + fwd_atol → fwd_atol=2 * (out_ref_masked + 0.3 - 0.3 - out_ref_masked).abs().max().item()；out_masked=out.clone().masked_fill_(~q_mask_4d, 0.0)</code> |
| <a id="decision-72fd2298a04e"></a><code>check_varlen_output；在 i ∈ range(len(seqlens))</code> | <code>测试要求 (oi - out_ref_i).abs().max().item() &lt;= 2 * (out_pt_i - out_ref_i).abs().max().item() + fwd_atol → fwd_atol=2 * (out_ref_i + 0.3 - 0.3 - out_ref_i).abs().max().item()</code> |
| <a id="decision-d4c58e48f259"></a><code>check_varlen_results</code> | <code>测试要求 max_cute_error &lt;= tol； f'{test_name}: CuTE error {max_cute_error:.2e} exceeds tolerance {tol:.2e} (rtol={rtol} * pt_err={max_pt_error:.2e} + fwd_atol={fwd_atol:.2e} + extra={extra_atol:.2e})' → fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()；tol=rtol * max_pt_error + fwd_atol + extra_atol</code> <br> <code>测试要求 not torch.isnan(out_cute).any()； f'{test_name}: NaN in output'</code> <br> <code>测试要求 torch.isfinite(out_cute).all()； f'{test_name}: Inf in output'</code> |
| <a id="decision-2447a260e1d1"></a><code>get_mask_pair</code> | <code>触发 ValueError mask_name not in PARAMETERIZED_MASK_FACTORIES</code> <br> <code>触发 ValueError seqlen_q is None or seqlen_k is None； f"Parameterized mask '{mask_name}' requires seqlen_q and seqlen_k"</code> |
| <a id="decision-701b9d93fd72"></a><code>get_mask_pair；在 mask_name == 'sliding_window'</code> | <code>触发 ValueError window_size is None； 'sliding_window mask requires window_size parameter'</code> |
| <a id="decision-5c4ea238c574"></a><code>get_vec_mask；在 kind == 'factory_vec_size'</code> | <code>触发 ValueError vec_size is None； f'{mask_name} vec mask requires vec_size'</code> |
| <a id="decision-d2207571dbfe"></a><code>get_vec_mask；在 kind == 'factory_window'</code> | <code>触发 ValueError window_size is None； 'sliding_window vec mask requires window_size'</code> |
| <a id="decision-63260d3904de"></a><code>test_block_sparse_bwd_deterministic；在 _ ∈ range(num_repeats)</code> | <code>测试要求 torch.equal(dk, dk0)</code> <br> <code>测试要求 torch.equal(dq, dq0)</code> <br> <code>测试要求 torch.equal(dv, dv0)</code> |
| <a id="decision-2009800d163a"></a><code>test_block_sparse_splitkv_matches_unsplit</code> | <code>测试要求 torch.allclose(lse_split, lse_unsplit, atol=0.002, rtol=0.002)</code> |
| <a id="decision-d3438fd72eb9"></a><code>test_block_sparse_splitkv_oversplit_sparse_blocks</code> | <code>测试要求 not torch.isnan(out_split).any()</code> <br> <code>测试要求 torch.allclose(out_split, out_unsplit, atol=0.004, rtol=0.004)</code> <br> <code>测试要求 torch.isfinite(out_split).all()</code> |
| <a id="decision-d82d0e966d14"></a><code>test_compact_block_sparse_indices</code> | <code>测试要求 not torch.isnan(out_compact).any()； 'Compact output has NaN'</code> <br> <code>测试要求 torch.equal(out_compact, out_full)； f'Compact and full block sparse outputs differ: max diff = {(out_compact - out_full).abs().max().item():.2e}'</code> <br> <code>测试要求 torch.isfinite(out_compact).all()； 'Compact output has Inf'</code> |
| <a id="decision-e073a1375225"></a><code>test_cute_mask_mod_vectorized；在 vec_size ∈ VEC_MASK_SIZES_TO_CHECK_EQUALITY</code> | <code>测试要求 torch.equal(out, out_ref)； f'{mask_name} vec_size={vec_size}: output mismatch vs scalar reference' → out=_run_mask_mod_only(q, k, v, vec_mod, aux_tensors, pack_gqa)；out_ref=_run_mask_mod_only(q, k, v, scalar_mod, aux_tensors, pack_gqa)</code> |
| <a id="decision-b33589e6c60b"></a><code>test_cute_score_mod_aux_scalars_matches_flex</code> | <code>测试要求 cute_error &lt;= 2 * pt_error + fwd_atol → cute_error=(out_cute - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> |
| <a id="decision-669165a901c8"></a><code>test_cute_score_mod_aux_tensors_and_scalars_match_flex</code> | <code>测试要求 cute_error &lt;= 2 * pt_error + fwd_atol → cute_error=(out_cute - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> |
| <a id="decision-44b24f06b428"></a><code>test_cute_score_mod_vectorized；在 vec_size ∈ VEC_SIZES_TO_CHECK_EQUALITY</code> | <code>测试要求 torch.equal(out, out_ref) → out=run_cute_flash(q, k, v, cute_vectorized_score_mod, pack_gqa=pack_gqa)；out_ref=run_cute_flash(q, k, v, cute_score_mod, pack_gqa=pack_gqa)</code> |
| <a id="decision-e91ca12a4e93"></a><code>test_cute_score_mod_with_aux_tensors_vectorized；在 vec_size ∈ VEC_SIZES_TO_CHECK_EQUALITY</code> | <code>测试要求 torch.equal(out, out_ref) → out=run_cute_flash(q, k, v, cute_vectorized_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa)；out_ref=run_cute_flash(q, k, v, cute_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa)</code> |
| <a id="decision-0b549d07e5b4"></a><code>test_cute_vs_flex_attention</code> | <code>测试要求 cute_error &lt;= rtol * pt_error + fwd_atol； f'CuTE error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}' → cute_error=(out_cute - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(out_cute).any() → out_cute=run_cute_flash(q, k, v, cute_score_mod, pack_gqa=pack_gqa)</code> <br> <code>测试要求 not torch.isnan(out_pt).any() → out_pt=run_flex_reference(q, k, v, eager_score_mod)</code> |
| <a id="decision-e15f2acae867"></a><code>test_cute_vs_flex_attention</code> | <code>测试要求 torch.isfinite(out_cute).all() → out_cute=run_cute_flash(q, k, v, cute_score_mod, pack_gqa=pack_gqa)</code> <br> <code>测试要求 torch.isfinite(out_pt).all() → out_pt=run_flex_reference(q, k, v, eager_score_mod)</code> |
| <a id="decision-4c995cee1425"></a><code>test_cute_vs_flex_attention_backward</code> | <code>测试要求 cute_dk_err &lt;= rtol * pt_dk_err + dk_atol； f'dK error too large: {cute_dk_err:.2e}' → cute_dk_err=(dk_cute - dk_ref).abs().max().item()；dk_atol=2 * (dk_ref_fp32 + 0.3 - 0.3 - dk_ref_fp32).abs().max().item()</code> <br> <code>测试要求 cute_dq_err &lt;= rtol * pt_dq_err + dq_atol； f'dQ error too large: {cute_dq_err:.2e}' → cute_dq_err=(dq_cute - dq_ref).abs().max().item()；dq_atol=2 * (dq_ref_fp32 + 0.3 - 0.3 - dq_ref_fp32).abs().max().item()</code> |
| <a id="decision-9d5d4dd4b0c5"></a><code>test_cute_vs_flex_attention_backward</code> | <code>测试要求 cute_dv_err &lt;= rtol * pt_dv_err + dv_atol； f'dV error too large: {cute_dv_err:.2e}' → cute_dv_err=(dv_cute - dv_ref).abs().max().item()；dv_atol=2 * (dv_ref_fp32 + 0.3 - 0.3 - dv_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(dk_cute).any()； 'dK contains NaN'</code> <br> <code>测试要求 not torch.isnan(dq_cute).any()； 'dQ contains NaN'</code> <br> <code>测试要求 not torch.isnan(dv_cute).any()； 'dV contains NaN'</code> |
| <a id="decision-deefc6093779"></a><code>test_cute_vs_flex_attention_backward_pack_gqa</code> | <code>测试要求 cute_dk_err &lt;= rtol * pt_dk_err + dk_atol； f'dK error too large: {cute_dk_err:.2e}' → cute_dk_err=(dk_cute - dk_ref).abs().max().item()；dk_atol=2 * (dk_ref_fp32 + 0.3 - 0.3 - dk_ref_fp32).abs().max().item()</code> <br> <code>测试要求 cute_dq_err &lt;= rtol * pt_dq_err + dq_atol； f'dQ error too large: {cute_dq_err:.2e}' → cute_dq_err=(dq_cute - dq_ref).abs().max().item()；dq_atol=2 * (dq_ref_fp32 + 0.3 - 0.3 - dq_ref_fp32).abs().max().item()</code> |
| <a id="decision-44e16c00d2b3"></a><code>test_cute_vs_flex_attention_backward_pack_gqa</code> | <code>测试要求 cute_dv_err &lt;= rtol * pt_dv_err + dv_atol； f'dV error too large: {cute_dv_err:.2e}' → cute_dv_err=(dv_cute - dv_ref).abs().max().item()；dv_atol=2 * (dv_ref_fp32 + 0.3 - 0.3 - dv_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(dk_cute).any()</code> <br> <code>测试要求 not torch.isnan(dq_cute).any()</code> <br> <code>测试要求 not torch.isnan(dv_cute).any()</code> |
| <a id="decision-21660cecc887"></a><code>test_cute_vs_flex_attention_backward_with_aux</code> | <code>测试要求 cute_dk_err &lt;= rtol * pt_dk_err + dk_atol； f'dK error too large: {cute_dk_err:.2e}' → cute_dk_err=(dk_cute - dk_ref).abs().max().item()；dk_atol=2 * (dk_ref_fp32 + 0.3 - 0.3 - dk_ref_fp32).abs().max().item()</code> <br> <code>测试要求 cute_dq_err &lt;= rtol * pt_dq_err + dq_atol； f'dQ error too large: {cute_dq_err:.2e}' → cute_dq_err=(dq_cute - dq_ref).abs().max().item()；dq_atol=2 * (dq_ref_fp32 + 0.3 - 0.3 - dq_ref_fp32).abs().max().item()</code> |
| <a id="decision-c1416d04ee75"></a><code>test_cute_vs_flex_attention_backward_with_aux</code> | <code>测试要求 cute_dv_err &lt;= rtol * pt_dv_err + dv_atol； f'dV error too large: {cute_dv_err:.2e}' → cute_dv_err=(dv_cute - dv_ref).abs().max().item()；dv_atol=2 * (dv_ref_fp32 + 0.3 - 0.3 - dv_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(dk_cute).any()</code> <br> <code>测试要求 not torch.isnan(dq_cute).any()</code> <br> <code>测试要求 not torch.isnan(dv_cute).any()</code> |
| <a id="decision-90524aba6022"></a><code>test_cute_vs_flex_attention_with_aux_tensors</code> | <code>测试要求 cute_error &lt;= rtol * pt_error + fwd_atol； f'CuTE error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}' → cute_error=(out_cute - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(out_cute).any() → out_cute=run_cute_flash(q, k, v, cute_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa)</code> |
| <a id="decision-2a65cf9a8feb"></a><code>test_cute_vs_flex_attention_with_aux_tensors</code> | <code>测试要求 not torch.isnan(out_pt).any() → out_pt=run_flex_reference(q, k, v, eager_score_mod)</code> <br> <code>测试要求 torch.isfinite(out_cute).all() → out_cute=run_cute_flash(q, k, v, cute_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa)</code> <br> <code>测试要求 torch.isfinite(out_pt).all() → out_pt=run_flex_reference(q, k, v, eager_score_mod)</code> |
| <a id="decision-68b1079b72cc"></a><code>test_flash_attn_bwd_mask_mod_aux_scalars_produces_grads</code> | <code>测试要求 〈x〉 is not None and torch.isfinite(〈x〉).all()；x 取 k.grad、q.grad、v.grad</code> |
| <a id="decision-c96237c28a32"></a><code>test_gqa_paged_decode_fi_trace</code> | <code>测试要求 'k_cache' in defn&#91;'inputs'&#93; → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(q=q, paged_kv_cache=(k_cache, v_cache))</code> <br> <code>测试要求 'v_cache' in defn&#91;'inputs'&#93; → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(q=q, paged_kv_cache=(k_cache, v_cache))</code> <br> <code>测试要求 axes&#91;'batch_size'&#93;&#91;'type'&#93; == 'var' → axes=defn&#91;'axes'&#93;</code> <br> <code>测试要求 axes&#91;'num_kv_heads'&#93;&#91;'value'&#93; == num_kv_heads → axes=defn&#91;'axes'&#93;；num_kv_heads=8</code> <br> <code>测试要求 axes&#91;'num_pages'&#93;&#91;'type'&#93; == 'var' → axes=defn&#91;'axes'&#93;</code> |
| <a id="decision-3b1a9b1615aa"></a><code>test_gqa_paged_decode_fi_trace</code> | <code>测试要求 axes&#91;'num_qo_heads'&#93;&#91;'value'&#93; == num_qo_heads → axes=defn&#91;'axes'&#93;；num_qo_heads=32</code> <br> <code>测试要求 axes&#91;'page_size'&#93;&#91;'value'&#93; == page_size → axes=defn&#91;'axes'&#93;；page_size=16</code> |
| <a id="decision-5279aac8185b"></a><code>test_mla_paged_fi_trace</code> | <code>测试要求 axes&#91;'num_qo_heads'&#93;&#91;'value'&#93; == num_qo_heads → axes=defn&#91;'axes'&#93;；num_qo_heads=16</code> <br> <code>测试要求 axes&#91;'page_size'&#93;&#91;'value'&#93; == page_size → axes=defn&#91;'axes'&#93;；page_size=64</code> |
| <a id="decision-ac79c18c765f"></a><code>test_score_mod_with_paged_kvcache</code> | <code>测试要求 cute_error &lt;= rtol * pt_error + fwd_atol； f'CuTE error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}' → cute_error=(out_cute - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(out_cute).any()</code> <br> <code>测试要求 not torch.isnan(out_pt).any() → out_pt=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod)</code> <br> <code>测试要求 torch.isfinite(out_cute).all()</code> |
| <a id="decision-2ec802a42419"></a><code>test_score_mod_with_paged_kvcache</code> | <code>测试要求 torch.isfinite(out_pt).all() → out_pt=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod)</code> |
| <a id="decision-9c13d0c6d0b9"></a><code>test_score_mod_with_paged_kvcache_aux_tensors</code> | <code>测试要求 cute_error &lt;= rtol * pt_error + fwd_atol； f'CuTE error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}' → cute_error=(out_cute - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(out_cute).any()</code> <br> <code>测试要求 not torch.isnan(out_pt).any() → out_pt=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod)</code> <br> <code>测试要求 torch.isfinite(out_cute).all()</code> |
| <a id="decision-452f2f901dc5"></a><code>test_score_mod_with_paged_kvcache_aux_tensors</code> | <code>测试要求 torch.isfinite(out_pt).all() → out_pt=run_flex_reference(q, k_cache_rep, v_cache_rep, masked_score_mod)</code> |
| <a id="decision-528363c84a57"></a><code>test_varlen</code> | <code>测试要求 all_match； f'Mismatch: {error_msg}'</code> |
| <a id="decision-cf38ab13087c"></a><code>test_varlen_block_sparse</code> | <code>测试要求 max_err &lt;= 0.01； f'block-sparse output differs from mask-mod-only by {max_err}' → max_err=(out_with_block_sparsity - out_no_block_sparsity).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(out_with_block_sparsity).any()； 'NaN in block-sparse output'</code> |
| <a id="decision-dc717c21daa9"></a><code>test_varlen_block_sparse_splitkv_matches_unsplit</code> | <code>测试要求 (〈x〉 - out_no_block_sparsity).abs().max().item() &lt;= 0.01 → out_no_block_sparsity=_run_fwd(q, k, v, mask_mod, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, seqused_k=seqused_k)；x 取 out_split、out_unsplit</code> <br> <code>测试要求 not torch.isnan(out_split).any()； 'NaN in SplitKV block-sparse output'</code> <br> <code>测试要求 torch.isfinite(out_split).all()； 'Inf in SplitKV block-sparse output'</code> |
| <a id="decision-cb2e844e175b"></a><code>test_varlen_construction</code> | <code>测试要求 args._fields == ('mCuSeqlensM', 'mCuSeqlensK', 'mAIdx') → args=VarlenArguments()</code> <br> <code>测试要求 args2.mCuSeqlensK is None → args2=VarlenArguments(mCuSeqlensM=t, mCuSeqlensK=None, mAIdx=t)</code> <br> <code>测试要求 hasattr(args, '_fields') → args=VarlenArguments()</code> <br> <code>测试要求 〈x〉 is None → args=VarlenArguments()；x 取 args.mAIdx、args.mCuSeqlensK、args.mCuSeqlensM</code> |
| <a id="decision-87449558350d"></a><code>test_varlen_mask_mod_vectorized；在 vec_size ∈ VEC_MASK_SIZES_TO_CHECK_EQUALITY</code> | <code>测试要求 torch.equal(out, out_ref)； f'{mask_name} vec_size={vec_size}: output mismatch vs scalar reference' → out=_run_varlen_mask_only(q, k, v, cu_seqlens_q, cu_seqlens_k, vec_mod, aux_tensors, pack_gqa)；out_ref=_run_varlen_mask_only(q, k, v, cu_seqlens_q, cu_seqlens_k, scalar_mod, aux_tensors, pack_gqa)</code> |
| <a id="decision-83357a36742f"></a><code>test_varlen_matches_fixed_length；在 b ∈ range(batch_size) ∧ h ∈ range(nheads) ∧ m ∈ range(num_m)</code> | <code>测试要求 vl_full_cnt&#91;h, global_m&#93;.item() == fixed_full_cnt&#91;b, h, m&#93;.item() → global_m=cu_m&#91;b&#93; + m</code> <br> <code>测试要求 vl_full_set == fixed_full_set → fixed_full_set=set(fixed_full_idx&#91;b, h, m, :fc&#93;.tolist())；vl_full_set=set(vl_full_idx&#91;h, n_base:n_base + fc&#93;.tolist())</code> <br> <code>测试要求 vl_mask_cnt&#91;h, global_m&#93;.item() == fixed_mask_cnt&#91;b, h, m&#93;.item() → global_m=cu_m&#91;b&#93; + m</code> |
| <a id="decision-9914b121c327"></a><code>test_varlen_matches_fixed_length；在 b ∈ range(batch_size) ∧ h ∈ range(nheads) ∧ m ∈ range(num_m)</code> | <code>测试要求 vl_mask_set == fixed_mask_set → fixed_mask_set=set(fixed_mask_idx&#91;b, h, m, :mc&#93;.tolist())；vl_mask_set=set(vl_mask_idx&#91;h, n_base:n_base + mc&#93;.tolist())</code> |
| <a id="decision-0e7bf57d0f23"></a><code>test_varlen_parameterized_masks</code> | <code>测试要求 all_match； f'Mismatch: {error_msg}'</code> |
| <a id="decision-63cb292a3cc1"></a><code>test_varlen_score_mod_with_paged_kvcache_global；在 ¬(aux_type == 'kv') ∧ ¬(aux_type == 'q') ∧ ¬(aux_type == 'q_and_kv') ∧ ¬(aux_type == 'q_concat') ∧ ¬(aux_type == 'kv_with_cu')</code> | <code>触发 ValueError ¬(aux_type == 'multi_buffer')</code> |
| <a id="decision-61066a41dcbb"></a><code>test_varlen_with_global_idx_score_mod；在 ¬(aux_type == 'kv') ∧ ¬(aux_type == 'q') ∧ ¬(aux_type == 'q_and_kv') ∧ ¬(aux_type == 'q_concat') ∧ ¬(aux_type == 'kv_with_cu')</code> | <code>触发 ValueError ¬(aux_type == 'multi_buffer')</code> |
| <a id="decision-d05e1f0840bb"></a><code>test_varlen_with_score_mod_vectorized；在 vec_size ∈ VEC_SIZES_TO_CHECK_EQUALITY</code> | <code>测试要求 torch.equal(out, out_ref)</code> |

固定源码示例。[mask_mod_definitions.py L308](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/mask_mod_definitions.py#L308) · [mask_mod_definitions.py L311-L313](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/mask_mod_definitions.py#L311-L313)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-9bd76a2051bc"></a><code>FlashAttentionBenchmark.__init__</code> | <code>测试要求 compute_capability &gt;= (9, 0)； f'Requires SM90+, got SM{compute_capability&#91;0&#93;}{compute_capability&#91;1&#93;}' → compute_capability=torch.cuda.get_device_capability()</code> |
| <a id="decision-2ccfd425c5be"></a><code>TestCLCFallback.test_varlen_mha_uses_static</code> | <code>测试要求 _captured_schedulers； 'No scheduler was captured'</code> <br> <code>测试要求 sched_cls is SingleTileVarlenScheduler</code> |
| <a id="decision-ee196e283ab1"></a><code>VarlenMTileScheduler.Params.create；在 const_expr(args.persistence_mode == PersistenceMode.DYNAMIC)</code> | <code>入口或内部要求 args.tile_count_semaphore is not None</code> |
| <a id="decision-bcfca6e8b1b3"></a><code>VarlenMTileScheduler._delinearize_work_idx</code> | <code>入口或内部要求 bidz is None</code> |
| <a id="decision-74fd3b403eac"></a><code>VarlenMTileScheduler._swizzle_cta；在 ¬(const_expr(params.group_size_fdd is not None and params.group_size_tail_fdd is not None))</code> | <code>入口或内部要求 params.raster_order == RasterOrder.AlongM → params=self.params</code> |
| <a id="decision-939d0290f5f7"></a><code>VarlenMTileScheduler._swizzle_cta；在 ¬(const_expr(params.num_clusters_in_group_fdd is not None))</code> | <code>入口或内部要求 params.raster_order == RasterOrder.AlongN → params=self.params</code> |
| <a id="decision-f4c29e99f095"></a><code>VarlenMTileScheduler.create；在 const_expr(params.persistence_mode in &#91;PersistenceMode.STATIC, PersistenceMode.DYNAMIC, PersistenceMode.CLC&#93;)</code> | <code>入口或内部要求 sched_smem is not None</code> <br> <code>入口或内部要求 scheduler_pipeline is not None</code> |
| <a id="decision-826643bf7d1c"></a><code>_setup_block_sparse_deterministic_validation_case</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY not in (10, 11)； 'deterministic bwd only supported on sm100/sm110'</code> |
| <a id="decision-1f4acc0cec18"></a><code>test_block_sparse_bwd_deterministic</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY not in (10, 11)； 'deterministic bwd only supported on sm100/sm110'</code> |
| <a id="decision-6730a30152a6"></a><code>test_block_sparse_bwd_deterministic_missing_dq_write_order_full_raises</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY not in (10, 11)； 'deterministic bwd only supported on sm100/sm110'</code> |
| <a id="decision-056813382af1"></a><code>test_block_sparse_bwd_deterministic_missing_dq_write_order_raises</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY not in (10, 11)； 'deterministic bwd only supported on sm100/sm110'</code> |
| <a id="decision-cc58c8c52961"></a><code>test_block_sparse_bwd_deterministic_missing_spt_raises</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY not in (10, 11)； 'deterministic bwd only supported on sm100/sm110'</code> |
| <a id="decision-e2a4e1730dff"></a><code>test_block_sparse_splitkv_matches_unsplit</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY not in (10, 11)； 'SM100/SM110 SplitKV block sparse forward only'</code> |
| <a id="decision-9735c8746860"></a><code>test_block_sparse_splitkv_oversplit_sparse_blocks</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY not in (10, 11)； 'SM100/SM110 SplitKV block sparse forward only'</code> |
| <a id="decision-fe600030c3c6"></a><code>test_persistent_blocksparse_empty_tiles</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY not in (10, 11)； 'SM100/SM110 persistent forward only'</code> |
| <a id="decision-ff5a9db06fb1"></a><code>test_score_mod_with_paged_kvcache</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY != 10； 'Paged KV cache only supported on SM100'</code> |
| <a id="decision-eeb78ca02667"></a><code>test_score_mod_with_paged_kvcache_aux_tensors</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY != 10； 'Paged KV cache only supported on SM100'</code> |
| <a id="decision-87f8f0362d1d"></a><code>test_single_doc_bwd_minimal</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY != 10； 'Test uses SM100 block mask conventions (2*tile_m)'</code> |
| <a id="decision-6552f0018bff"></a><code>test_sm100_block_sparse_coarse_blocks</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY != 10； 'SM100-only test'</code> <br> <code>测试要求 cute_error &lt;= rtol * pt_error + fwd_atol； f'Kernel error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}' → cute_error=(out_cute - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(out_cute).any()</code> |
| <a id="decision-b4d9b9b8fdca"></a><code>test_sm100_block_sparse_coarse_blocks</code> | <code>测试要求 not torch.isnan(out_ref_fp32).any() → out_ref_fp32=compute_reference_flex_attn(tensors_fp32, mask_mod_flex, (sparse_tile_m, tile_n))</code> <br> <code>测试要求 out_cute.shape == out_ref_fp32.shape == out_ref.shape → out_ref=compute_reference_flex_attn(tensors, mask_mod_flex, (sparse_tile_m, tile_n))；out_ref_fp32=compute_reference_flex_attn(tensors_fp32, mask_mod_flex, (sparse_tile_m, tile_n))</code> <br> <code>测试要求 torch.isfinite(out_cute).all()</code> |
| <a id="decision-7a81f3e501e2"></a><code>test_sm100_block_sparse_coarse_blocks</code> | <code>测试要求 torch.isfinite(out_ref_fp32).all() → out_ref_fp32=compute_reference_flex_attn(tensors_fp32, mask_mod_flex, (sparse_tile_m, tile_n))</code> |
| <a id="decision-3858903fb294"></a><code>test_sm100_block_sparse_coarse_blocks_mismatch</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY != 10； 'SM100-only test'</code> <br> <code>测试要求 cute_error &lt;= rtol * pt_error + fwd_atol； f'Kernel error {cute_error:.2e} exceeds {rtol}x PyTorch error {pt_error:.2e} + {fwd_atol:.2e}' → cute_error=(out_cute - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> <br> <code>测试要求 not torch.isnan(out_cute).any()</code> |
| <a id="decision-13df84ac014a"></a><code>test_sm100_block_sparse_coarse_blocks_mismatch</code> | <code>测试要求 not torch.isnan(out_ref_fp32).any() → out_ref_fp32=compute_reference_flex_attn(tensors_fp32, mask_mod_flex, (sparse_tile_m, tile_n))</code> <br> <code>测试要求 observed.get('q_subtile_factor') == 2 → observed={}</code> <br> <code>测试要求 out_cute.shape == out_ref_fp32.shape == out_ref.shape → out_ref=compute_reference_flex_attn(tensors, mask_mod_flex, (sparse_tile_m, tile_n))；out_ref_fp32=compute_reference_flex_attn(tensors_fp32, mask_mod_flex, (sparse_tile_m, tile_n))</code> <br> <code>测试要求 torch.isfinite(out_cute).all()</code> |
| <a id="decision-9934736a4d18"></a><code>test_sm100_block_sparse_coarse_blocks_mismatch</code> | <code>测试要求 torch.isfinite(out_ref_fp32).all() → out_ref_fp32=compute_reference_flex_attn(tensors_fp32, mask_mod_flex, (sparse_tile_m, tile_n))</code> |
| <a id="decision-da906f104054"></a><code>test_sm100_block_sparse_q_stage1</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY != 10； 'SM100-only test'</code> <br> <code>测试要求 observed.get('q_stage') == 1 → observed={}</code> |
| <a id="decision-1275804667d9"></a><code>test_sm100_block_sparse_sink_all_masked</code> | <code>测试要求 torch.allclose(lse, expected, atol=0.0, rtol=0.0) → expected=learnable_sink.float()&#91;None, :, None&#93;.expand_as(lse)</code> |
| <a id="decision-a3e2d96a41ec"></a><code>test_sm90_block_sparse_explicit_192_block_size</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY != 9； 'SM90-only test'</code> |
| <a id="decision-756a7ca5419f"></a><code>test_sm90_block_sparse_infers_block_size</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY != 9； 'SM90-only test'</code> |
| <a id="decision-60dd03dd57cb"></a><code>test_sm90_block_sparse_score_mod_backward_with_dq_swapab</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY != 9； 'SM90-only test'</code> <br> <code>测试要求 (dk.transpose(1, 2) - dk_ref).abs().max().item() &lt;= rtol * (dk_pt - dk_ref).abs().max().item() + dk_atol → dk_atol=2 * (dk_ref_fp32 + 0.3 - 0.3 - dk_ref_fp32).abs().max().item()；dk_ref=dk_ref_fp32.to(dtype)</code> |
| <a id="decision-bb60bfb1bbb7"></a><code>test_sm90_block_sparse_score_mod_backward_with_dq_swapab</code> | <code>测试要求 (dq.transpose(1, 2) - dq_ref).abs().max().item() &lt;= rtol * (dq_pt - dq_ref).abs().max().item() + dq_atol → dq_atol=2 * (dq_ref_fp32 + 0.3 - 0.3 - dq_ref_fp32).abs().max().item()；dq_ref=dq_ref_fp32.to(dtype)</code> <br> <code>测试要求 (dv.transpose(1, 2) - dv_ref).abs().max().item() &lt;= rtol * (dv_pt - dv_ref).abs().max().item() + dv_atol → dv_atol=2 * (dv_ref_fp32 + 0.3 - 0.3 - dv_ref_fp32).abs().max().item()；dv_ref=dv_ref_fp32.to(dtype)</code> |
| <a id="decision-963a88c342a3"></a><code>test_sm90_block_sparse_score_mod_backward_with_dq_swapab</code> | <code>测试要求 (out.transpose(1, 2) - out_ref).abs().max().item() &lt;= rtol * (out_pt - out_ref).abs().max().item() + out_atol → out_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()；rtol=2</code> <br> <code>测试要求 cfg.dQ_swapAB → cfg=_tile_size_bwd_sm90(dim, dim, causal=False, local=False, sparse_block_size_q=block_size_q)</code> <br> <code>测试要求 cfg.m_block_size == 80 → cfg=_tile_size_bwd_sm90(dim, dim, causal=False, local=False, sparse_block_size_q=block_size_q)</code> |
| <a id="decision-ad4cb8ee30e1"></a><code>test_varlen_block_sparse_splitkv_matches_unsplit</code> | <code>条件满足时跳过测试 COMPUTE_CAPABILITY not in (10, 11)； 'SM100/SM110 SplitKV forward only'</code> |

固定源码示例。[benchmark_mask_mod.py L92-L94](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/benchmark_mask_mod.py#L92-L94) · [test_mask_mod.py L1023](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L1023)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-c4825a08287f"></a><code>ENV.env_cuda_cflags；在 cls.enable_persist_kv_g2s()</code> | <code>入口或内部要求 cls.enable_persist_q_g2s()； 'PERSIST_Q_G2S must be enable if PERSIST_KV_G2S is enabled.'</code> |
| <a id="decision-8b416fc5a119"></a><code>ENV.env_cuda_cflags；在 ¬(cls.enable_persist_kv_g2s())</code> | <code>入口或内部要求 not all((cls.enable_persist_q_s2r(), cls.enable_persist_q_g2s()))； 'PERSIST_Q_G2S and PERSIST_Q_S2R can not both enabled.'</code> |
| <a id="decision-5d74694e8cdb"></a><code>FlashAttentionBenchmark._validate_config</code> | <code>测试要求 config.nheads % config.nheads_kv == 0； 'nheads must be divisible by nheads_kv' → config=self.config</code> |
| <a id="decision-03f95f59b886"></a><code>FlashAttentionBenchmark._validate_config；在 config.is_local</code> | <code>测试要求 config.window_left is not None or config.window_right is not None → config=self.config</code> <br> <code>测试要求 not config.causal； 'Cannot use both is_local and causal simultaneously' → config=self.config</code> <br> <code>测试要求 not config.use_mask_mod； 'Cannot use both is_local and use_mask_mod simultaneously' → config=self.config</code> |
| <a id="decision-01822427d2ae"></a><code>FlashAttentionBenchmark._validate_config；在 config.use_mask_mod and config.mask_mod_name == 'sliding_window'</code> | <code>测试要求 config.window_size &gt; 0 → config=self.config</code> |
| <a id="decision-7af70e4c8707"></a><code>VarlenManager.to_underlying_arguments</code> | <code>入口或内部要求 not (args.mCuSeqlensM is not None and args.mCuSeqlensK is not None)； 'Only support either varlen_m or varlen_k'</code> |
| <a id="decision-c575567236af"></a><code>_generate_varlen_inputs</code> | <code>测试要求 len(seqlens_k) == batch_size → batch_size=len(seqlens_q)</code> |
| <a id="decision-1b37c2e08b24"></a><code>_verify_deadlock_freedom；在 b ∈ range(B) ∧ h ∈ range(H) ∧ m ∈ range(num_m)</code> | <code>测试要求 found； f'target n_block={target_n} not found in backward lists for m_block={m}' → target_n=contributors&#91;-1&#93;.item() if spt else contributors&#91;0&#93;.item()</code> |
| <a id="decision-b3419ee462f6"></a><code>_verify_deadlock_freedom；在 b ∈ range(B) ∧ h ∈ range(H) ∧ m ∈ range(num_m) ∧ i ∈ range(cnt_partial) ∧ q_mask_idx&#91;b, h, target_n, i&#93;.item() == m</code> | <code>测试要求 dq_wo&#91;b, h, target_n, i&#93;.item() == 0 → target_n=contributors&#91;-1&#93;.item() if spt else contributors&#91;0&#93;.item()</code> |
| <a id="decision-0f5abdb0976a"></a><code>_verify_deadlock_freedom；在 b ∈ range(B) ∧ h ∈ range(H) ∧ m ∈ range(num_m) ∧ not found and full_q_cnt is not None ∧ i ∈ range(cnt_full) ∧ full_q_idx&#91;b, h, target_n, i&#93;.item() == m</code> | <code>测试要求 dq_wo_full&#91;b, h, target_n, i&#93;.item() == 0 → target_n=contributors&#91;-1&#93;.item() if spt else contributors&#91;0&#93;.item()</code> |
| <a id="decision-835fad10bd5a"></a><code>check_results；在 varlen_q</code> | <code>测试要求 seqlens_q is not None； 'varlen_q requires use of seqlens_q'</code> |
| <a id="decision-27a30f263ba4"></a><code>chunk_gla_fwd_o；在 is_varlen</code> | <code>入口或内部要求 cu_seqlens is not None and chunk_indices is not None； 'cu_seqlens and chunk_indices are required for varlen mode' → chunk_indices=prepare_chunk_indices(cu_seqlens, chunk_size)</code> |

固定源码示例。[benchmark_mask_mod.py L117](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/benchmark_mask_mod.py#L117) · [benchmark_mask_mod.py L125-L127](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/benchmark_mask_mod.py#L125-L127)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-ac5753bf800f"></a><code>ENV.env_cuda_cflags；在 cls.enable_persist_kv_g2s() ∧ cls.enable_qkv_smem_share()</code> | <code>入口或内部要求 cls.enable_persist_q_s2r()； 'PERSIST_Q_S2R must be enable if QKV_SMEM_SHARE and '</code> |
| <a id="decision-9f23cf90befb"></a><code>ENV.env_cuda_cflags；在 ¬(cls.enable_persist_kv_g2s())</code> | <code>入口或内部要求 not all((cls.enable_qkv_smem_share(), cls.enable_persist_kv_g2s()))； 'PERSIST_KV_G2S and QKV_SMEM_SHARE can not both enabled.'</code> <br> <code>入口或内部要求 not all((cls.enable_qkv_smem_share(), cls.enable_persist_q_g2s()))； 'PERSIST_Q_G2S and QKV_SMEM_SHARE can not both enabled.'</code> |
| <a id="decision-5fe9011aadd0"></a><code>FlashAttentionBenchmark._validate_config</code> | <code>测试要求 config.headdim % alignment == 0； f'headdim must be divisible by {alignment}' → alignment=16 // config.dtype.itemsize；config=self.config</code> <br> <code>测试要求 config.headdim_v % alignment == 0； f'headdim_v must be divisible by {alignment}' → alignment=16 // config.dtype.itemsize；config=self.config</code> |

固定源码示例。[benchmark_mask_mod.py L120](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/benchmark_mask_mod.py#L120) · [benchmark_mask_mod.py L121](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/benchmark_mask_mod.py#L121)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-314bacb75075"></a><code>ChunkGlaFwdO.__call__；在 cutlass.const_expr(self.is_varlen)</code> | <code>入口或内部要求 self.BT % o_thr_dim0 == 0 → o_thr_dim0=self.threads_per_warp // (self.BV // async_copy_elems)</code> |
| <a id="decision-66ca434085b8"></a><code>FlashAttentionBenchmark._validate_config</code> | <code>测试要求 config.headdim &lt;= 256； 'headdim must be &lt;= 256' → config=self.config</code> <br> <code>测试要求 config.headdim_v &lt;= 256； 'headdim_v must be &lt;= 256' → config=self.config</code> |
| <a id="decision-c3a05d8edec6"></a><code>_run_mask_test</code> | <code>测试要求 out_cute.shape == out_ref_fp32.shape == out_ref.shape → out_cute=out_tuple&#91;0&#93;；out_ref=compute_reference_flex_attn(tensors, mask_mod_flex, block_size)</code> |
| <a id="decision-e2492da41486"></a><code>_verify_unique_ranks_per_m_block；在 b ∈ range(B) ∧ h ∈ range(H) ∧ m ∈ range(num_m)</code> | <code>测试要求 lock_vals == set(range(total))； f'm_block={m}: expected ranks {{0..{total - 1}}}, got {lock_vals}' → lock_vals=set()；total=len(contributors)</code> |
| <a id="decision-d47bb3717253"></a><code>assert_fwd_matches_reference</code> | <code>测试要求 out_cute.shape == out_ref_fp32.shape == out_pt.shape</code> |
| <a id="decision-661f724721d6"></a><code>check_varlen_results</code> | <code>测试要求 out_cute.shape == out_ref_fp32.shape； f'{test_name}: Shape mismatch: {out_cute.shape} vs {out_ref_fp32.shape}'</code> |
| <a id="decision-9e71fe919d95"></a><code>chunk_gated_delta_rule_fwd_h；在 is_varlen</code> | <code>入口或内部要求 B == 1； 'varlen mode requires B=1 (data packed in T dimension)'</code> |
| <a id="decision-b4a192d00557"></a><code>chunk_gla_fwd_o；在 is_varlen</code> | <code>入口或内部要求 h.dim() == 5 and h.shape&#91;0&#93; == 1； f'varlen mode expects &#91;1, NT_total, HV, K, V&#93; for h, got shape {h.shape}'</code> <br> <code>入口或内部要求 q.dim() == 4 and q.shape&#91;0&#93; == 1； f'varlen mode expects &#91;1, T_total, H, K&#93; input, got shape {q.shape}'</code> |
| <a id="decision-d00d1fd400f8"></a><code>test_compute_block_sparsity_mask_mod_aux_scalars_runs</code> | <code>测试要求 blocks.mask_block_cnt.shape == (1, 1, 2)</code> <br> <code>测试要求 blocks.mask_block_idx.shape == (1, 1, 2, 1)</code> |
| <a id="decision-d480e3619e9b"></a><code>test_cute_vs_flex_attention</code> | <code>测试要求 out_cute.shape == out_ref_fp32.shape == out_pt.shape → out_cute=run_cute_flash(q, k, v, cute_score_mod, pack_gqa=pack_gqa)；out_pt=run_flex_reference(q, k, v, eager_score_mod)</code> |
| <a id="decision-289a0497b7e3"></a><code>test_cute_vs_flex_attention_with_aux_tensors</code> | <code>测试要求 out_cute.shape == out_ref_fp32.shape == out_pt.shape → out_cute=run_cute_flash(q, k, v, cute_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa)；out_pt=run_flex_reference(q, k, v, eager_score_mod)</code> |
| <a id="decision-fb52927f3bba"></a><code>test_gqa_expand_stride_zero_bug</code> | <code>测试要求 cute_error &lt;= rtol * pt_error + fwd_atol； f'Forward error {cute_error:.2e} exceeds {rtol}x ref error {pt_error:.2e} + {fwd_atol:.2e}' → cute_error=(out_fwd - out_ref_fp32).abs().max().item()；fwd_atol=2 * (out_ref_fp32 + 0.3 - 0.3 - out_ref_fp32).abs().max().item()</code> <br> <code>测试要求 k.stride()&#91;2&#93; == 0 → k=k_orig.expand(batch_size, seqlen, n_heads, headdim)</code> <br> <code>测试要求 not torch.isnan(dk).any()； 'dK contains NaN'</code> <br> <code>测试要求 not torch.isnan(dq).any()； 'dQ contains NaN'</code> |
| <a id="decision-54ec7423b2f0"></a><code>test_gqa_expand_stride_zero_bug</code> | <code>测试要求 not torch.isnan(dv).any()； 'dV contains NaN'</code> <br> <code>测试要求 not torch.isnan(out_fwd).any()； 'Forward output contains NaN'</code> <br> <code>测试要求 torch.isfinite(out_fwd).all()； 'Forward output contains non-finite values'</code> <br> <code>测试要求 v.stride()&#91;2&#93; == 0 → v=v_orig.expand(batch_size, seqlen, n_heads, headdim)</code> |
| <a id="decision-5b5e8c083e61"></a><code>test_gqa_paged_decode_fi_trace</code> | <code>测试要求 axes&#91;'head_dim'&#93;&#91;'value'&#93; == head_dim → axes=defn&#91;'axes'&#93;；head_dim=128</code> <br> <code>测试要求 defn&#91;'inputs'&#93;&#91;'k_cache'&#93;&#91;'shape'&#93; == &#91;'num_pages', 'page_size', 'num_kv_heads', 'head_dim'&#93; → defn=BatchDecodeWithPagedKVCacheWrapper.run.fi_trace(q=q, paged_kv_cache=(k_cache, v_cache))</code> |
| <a id="decision-1613cf08e9b1"></a><code>test_mla_paged_fi_trace</code> | <code>测试要求 axes&#91;'head_dim_ckv'&#93;&#91;'value'&#93; == head_dim_ckv → axes=defn&#91;'axes'&#93;；head_dim_ckv=512</code> <br> <code>测试要求 axes&#91;'head_dim_kpe'&#93;&#91;'value'&#93; == head_dim_kpe → axes=defn&#91;'axes'&#93;；head_dim_kpe=64</code> |
| <a id="decision-eb514c6e82b4"></a><code>test_persistent_blocksparse_empty_tiles</code> | <code>测试要求 not out.isnan().any()</code> <br> <code>测试要求 out.shape == (batch_size, seqlen_q, nheads_q, headdim)</code> |
| <a id="decision-14053b91ae6e"></a><code>test_varlen_score_mod_kvcache</code> | <code>测试要求 out_cute.shape == out_ref_fp32.shape； f'Shape mismatch: {out_cute.shape} vs {out_ref_fp32.shape}'</code> |
| <a id="decision-e369f3b574f2"></a><code>test_varlen_with_global_idx_score_mod</code> | <code>测试要求 out_cute_final.shape == out_ref_final.shape； f'Shape mismatch: {out_cute_final.shape} vs {out_ref_final.shape}'</code> |
| <a id="decision-f9a2d8ebeda2"></a><code>test_varlen_with_score_mod</code> | <code>测试要求 out_cute.shape == out_ref_fp32.shape； f'Shape mismatch: {out_cute.shape} vs {out_ref_fp32.shape}'</code> |

固定源码示例。[benchmark_mask_mod.py L115](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/benchmark_mask_mod.py#L115) · [benchmark_mask_mod.py L116](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/benchmark_mask_mod.py#L116)

<a id="decide-tests"></a>

## 测试覆盖哪些输入和参考输出

以固定驱动实际消费的输入和比较器为准。生成测试或允许某项 dtype，只能确定测试的覆盖面。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d48e37058027"></a><code>test_cute_score_mod_aux_scalars_matches_flex</code> | <code>score_scale=&#91;2, 3&#93; → 原测试函数；run_flex_reference；实际要求 cute_error &lt;= 2 * pt_error + fwd_atol</code> |
| <a id="decision-40cca55e6d8c"></a><code>test_cute_score_mod_vectorized</code> | <code>seqlen_q,seqlen_kv=&#91;(1, 1), (64, 128), (128, 192), (256, 256), (239, 1), (799, 3), (113, 203), (113, 128), (128, 217), (113, 211), (108, 256), (256, 512), (384, 256), (640, 128), (512, 256), (1024, 1024), (1023, 1024), (1024, 1023), (4096, 4096), (4224, 4224)&#93;；qhead_per_kvhead,num_kv_heads=&#91;(1, 1), (4, 2)&#93;；dtype=&#91;torch.float16, torch.bfloat16&#93; → 原测试函数；torch.equal；实际要求 torch.equal(out, out_ref)</code> |
| <a id="decision-716b9e5e4ab0"></a><code>test_cute_score_mod_with_aux_tensors_vectorized</code> | <code>seqlen_q,seqlen_kv=&#91;(1, 1), (64, 128), (128, 192), (256, 256), (239, 1), (799, 3), (113, 203), (113, 128), (128, 217), (113, 211), (108, 256), (256, 512), (384, 256), (640, 128), (512, 256), (1024, 1024), (1023, 1024), (1024, 1023), (4096, 4096), (4224, 4224)&#93;；qhead_per_kvhead,num_kv_heads=&#91;(1, 1), (4, 2)&#93;；dtype=&#91;torch.float16, torch.bfloat16&#93;；score_mod_vec_pair=TEST_PAIRS_WITH_AUX_TENSORS_VECTORIZED → 原测试函数；torch.equal；实际要求 buffer.shape == (batch_size,)；torch.equal(out, out_ref)</code> |
| <a id="decision-5103ed80ea82"></a><code>test_cute_vs_flex_attention</code> | <code>seqlen_q,seqlen_kv=&#91;(1, 1), (64, 128), (128, 192), (256, 256), (239, 1), (799, 3), (113, 203), (113, 128), (128, 217), (113, 211), (108, 256), (256, 512), (384, 256), (640, 128), (512, 256), (1024, 1024), (1023, 1024), (1024, 1023), (4096, 4096), (4224, 4224)&#93;；qhead_per_kvhead,num_kv_heads=&#91;(1, 2), (4, 2)&#93;；dtype=&#91;torch.float16, torch.bfloat16&#93; → 原测试函数；run_flex_reference；实际要求 out_cute.shape == out_ref_fp32.shape == out_pt.shape；not torch.isnan(out_cute).any()</code> |
| <a id="decision-246917679501"></a><code>test_cute_vs_flex_attention_with_aux_tensors</code> | <code>seqlen_q,seqlen_kv=&#91;(1, 1), (64, 128), (128, 192), (256, 256), (239, 1), (799, 3), (113, 203), (113, 128), (128, 217), (113, 211), (108, 256), (256, 512), (384, 256), (640, 128), (512, 256), (1024, 1024), (1023, 1024), (1024, 1023), (4096, 4096), (4224, 4224)&#93;；qhead_per_kvhead,num_kv_heads=&#91;(1, 1), (4, 2)&#93;；dtype=&#91;torch.float16, torch.bfloat16&#93;；score_mod_pair=TEST_PAIRS_WITH_AUX_TENSORS → 原测试函数；run_flex_reference；实际要求 out_cute.shape == out_ref_fp32.shape == out_pt.shape；not torch.isnan(out_cute).any()</code> |
| <a id="decision-8fff9a2fcb05"></a><code>test_qkpertoken_perhead_vperhead_prep_paged_kv</code> | <code>num_batch=&#91;1&#93;；seq_len=&#91;256&#93;；num_head_q,num_head_kv=&#91;(4, 1)&#93;；kv_block_size=&#91;32, 64&#93; → cuda_kflat&#91;b, :, :valid_kb&#93;.float, (ref_k - cuda_k).abs().max, (ref_k - cuda_k).abs().mean, (ref_vb - cuda_vb).abs().max, (ref_k - cuda_k).abs, (ref_vb - cuda_vb).abs；_kv_prep_reference / torch.allclose；实际要求 cuda_kflat.shape == ref_kflat.shape；cuda_vbias.shape == ref_vbias.shape</code> |
| <a id="decision-719204551f9a"></a><code>test_stem_tpd</code> | <code>num_batch=&#91;1&#93;；seq_len=&#91;1024&#93;；num_head_q=&#91;4&#93; → 原测试函数；原 assert 谓词；实际要求 mask.shape == (num_batch, num_head_q, max_qb, max_kb)；mask.dtype == torch.uint8</code> |
| <a id="decision-202df5225fdf"></a><code>test_varlen_block_sparse</code> | <code>seqlens=&#91;(&#91;128, 192, 256&#93;, &#91;128, 192, 256&#93;), (&#91;64, 128&#93;, &#91;64, 128&#93;), (&#91;256, 512, 256&#93;, &#91;256, 512, 256&#93;), (&#91;128, 192, 256&#93;, &#91;64, 128, 192&#93;)&#93;；mask_name=&#91;'causal', 'block_diagonal', 'mini_causal', 'prefix_lm', 'sliding_window', 'dilated_sliding_window', 'document', 'ima'&#93;；varlen_q=&#91;False, True&#93;；varlen_k=&#91;False, True&#93;；use_seqused_k=&#91;False, True&#93;；head_broadcast=&#91;False, True&#93; → varlen_k and use_seqused_k；not varlen_q and varlen_k 原测试函数；原 assert 谓词；实际要求 not torch.isnan(out_with_block_sparsity).any()；max_err &lt;= 0.01</code> |
| <a id="decision-932981965fba"></a><code>test_varlen_with_global_idx_score_mod</code> | <code>dtype=&#91;torch.float16, torch.bfloat16&#93;；varlen_q=&#91;True, False&#93;；varlen_k=&#91;True, False&#93;；qhead_per_kvhead,num_kv_heads=&#91;(1, 1), (4, 2)&#93; → not varlen_q and (not varlen_k)；requires_global == 'q' and (not varlen_q)；requires_global == 'kv' and (not varlen_k)；requires_global == 'both' and (not varlen_q or not varlen_k) 原测试函数；check_results；实际要求 out_cute_final.shape == out_ref_final.shape</code> |
| <a id="decision-1c600b3b2338"></a><code>test_varlen_with_score_mod</code> | <code>dtype=&#91;torch.float16, torch.bfloat16&#93;；varlen_q=&#91;True, False&#93;；varlen_k=&#91;True, False&#93;；qhead_per_kvhead,num_kv_heads=&#91;(4, 2)&#93; → not varlen_q and (not varlen_k) 原测试函数；check_results；实际要求 out_cute.shape == out_ref_fp32.shape</code> |
| <a id="decision-738d0860e5b8"></a><code>test_varlen_with_score_mod_vectorized</code> | <code>dtype=&#91;torch.float16, torch.bfloat16&#93;；varlen_q=&#91;True, False&#93;；varlen_k=&#91;True, False&#93;；qhead_per_kvhead,num_kv_heads=&#91;(4, 2)&#93; → not varlen_q and (not varlen_k) 原测试函数；torch.equal；实际要求 torch.equal(out, out_ref)</code> |

固定源码示例。[test_score_mod.py L145-L195](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_score_mod.py#L145-L195) · [test_score_mod.py L198-L228](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_score_mod.py#L198-L228)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-28dded11c8b1"></a><code>test_causal_gqa</code> | <code>batch,q_heads,kv_heads,sq=&#91;(3, 6, 2, 513), (7, 8, 1, 259), (5, 12, 4, 1023), (2, 8, 2, 2049), (11, 4, 1, 191)&#93; → 原测试函数；check_output</code> |
| <a id="decision-ffeaf41b56cf"></a><code>test_causal_qk_mismatch</code> | <code>batch,heads,sq,sk=&#91;(3, 7, 127, 513), (5, 3, 259, 1023), (7, 5, 63, 2049), (11, 1, 1, 511), (2, 9, 1, 1025), (9, 3, 33, 4097)&#93; → 原测试函数；check_output</code> |
| <a id="decision-0506a17c3ae2"></a><code>test_causal_square</code> | <code>batch,heads,sq,sk=&#91;(3, 5, 259, 259), (7, 3, 513, 513), (1, 7, 1023, 1023), (5, 11, 2049, 2049), (2, 3, 4097, 4097)&#93; → 原测试函数；check_output</code> |
| <a id="decision-a974ec133582"></a><code>test_cute_score_mod_bwd_aux_scalars_matches_flex</code> | <code>use_autograd=&#91;True, False&#93; → 原测试函数；run_flex_reference_bwd；实际要求 (cute_out - ref).abs().max().item() &lt;= rtol * (pt - ref).abs().max().item() + atol</code> |
| <a id="decision-d8953da02723"></a><code>test_dq_write_order_document_mask</code> | <code>seqlen_q,seqlen_k=&#91;(512, 512), (1024, 1024), (2048, 2048)&#93;；spt=&#91;False, True&#93; → random_doc_id_tensor(H, B, max(seqlen_q, seqlen_k), device='cuda').to；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-7473f30151d0"></a><code>test_varlen_namedtuple_tvm_ffi</code> | <code>N=&#91;8, 32, 64&#93; → 原测试函数；torch.testing.assert_close</code> |

固定源码示例。[test_clc_fuzz.py L497-L505](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/cute/test_clc_fuzz.py#L497-L505) · [test_clc_fuzz.py L507-L516](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/cute/test_clc_fuzz.py#L507-L516)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b8fe557736ae"></a><code>test_block_sparse_bwd_deterministic</code> | <code>seqlen_q,seqlen_k=&#91;(256, 256), (512, 512), (383, 769)&#93;；mask_name,window_size=&#91;('block_diagonal', None), ('causal', None), ('sliding_window', 256), ('document', None)&#93;；spt=&#91;False, True&#93;；kv_mode=&#91;'mha', 'gqa'&#93; → mask_name == 'sliding_window' and seqlen_q &gt; seqlen_k；spt and mask_name not in ('sliding_window', 'causal')；pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason='deterministic bwd only supported on sm100/sm110') _flash_attn_fwd, random_doc_id_tensor(nheads, batch_size, max(seqlen_q, seqlen_k), device='cuda').to；torch.equal；实际要求 torch.equal(dq, dq0)；torch.equal(dk, dk0)</code> |
| <a id="decision-c5026d2e77c9"></a><code>test_cute_mask_mod_vectorized</code> | <code>seqlen_q,seqlen_k=&#91;(128, 128), (256, 256), (113, 203), (256, 512), (1024, 1024)&#93;；qhead_per_kvhead,num_kv_heads=&#91;(1, 4), (4, 2)&#93;；dtype=&#91;torch.float16, torch.bfloat16&#93;；mask_case=&#91;('causal', None, False), ('block_causal', None, False), ('sliding_window', 128, False), ('block_diagonal', None, False), ('prefix_lm', None, False), ('packed_aux', None, True)&#93; → COMPUTE_CAPABILITY not in (10, 11)；vec_size ∈ VEC_MASK_SIZES_TO_CHECK_EQUALITY ∧ vec_mod is None 原测试函数；torch.equal；实际要求 torch.equal(out, out_ref)</code> |
| <a id="decision-64b40c6876d5"></a><code>test_cute_vs_flex_attention_backward</code> | <code>seqlen_q,seqlen_kv=&#91;(64, 64), (128, 128), (256, 256), (512, 512), (799, 3), (3, 799), (128, 256), (256, 128), (113, 203)&#93;；dim=&#91;64, 128&#93;；dtype=&#91;torch.bfloat16, torch.float16&#93; → COMPUTE_CAPABILITY == 9 and dim == 64 原测试函数；run_flex_reference_bwd；实际要求 not torch.isnan(dq_cute).any()；not torch.isnan(dk_cute).any()</code> |
| <a id="decision-fde059dbfe0d"></a><code>test_cute_vs_flex_attention_backward</code> | <code>seqlen_q,seqlen_kv=&#91;(64, 64), (128, 128), (256, 256), (512, 512), (799, 3), (3, 799), (128, 256), (256, 128), (113, 203)&#93;；dim=&#91;64, 128&#93;；dtype=&#91;torch.bfloat16, torch.float16&#93;；use_autograd=&#91;True, False&#93; → COMPUTE_CAPABILITY == 9 and dim == 64 原测试函数；run_flex_reference_bwd；实际要求 not torch.isnan(dq_cute).any()；not torch.isnan(dk_cute).any()</code> |
| <a id="decision-18670104f438"></a><code>test_cute_vs_flex_attention_backward_pack_gqa</code> | <code>seqlen_q,seqlen_kv=&#91;(128, 128), (128, 256)&#93;；dim=&#91;64, 128&#93;；dtype=&#91;torch.bfloat16, torch.float16&#93;；qhead_per_kvhead,num_kv_heads=&#91;(4, 2)&#93;；score_mod_triple=BWD_TEST_PAIRS_PACK_GQA → COMPUTE_CAPABILITY == 9 原测试函数；run_flex_reference_bwd；实际要求 not torch.isnan(dq_cute).any()；not torch.isnan(dk_cute).any()</code> |
| <a id="decision-f30fec79c832"></a><code>test_cute_vs_flex_attention_backward_with_aux</code> | <code>seqlen_q,seqlen_kv=&#91;(64, 64), (128, 128), (256, 128)&#93;；dim=&#91;64, 128&#93;；dtype=&#91;torch.bfloat16, torch.float16&#93;；score_mod_triple=BWD_TEST_PAIRS_WITH_AUX → COMPUTE_CAPABILITY == 9 and dim == 64 原测试函数；run_flex_reference_bwd；实际要求 not torch.isnan(dq_cute).any()；not torch.isnan(dk_cute).any()</code> |
| <a id="decision-a74073bc5a03"></a><code>test_score_mod_with_paged_kvcache</code> | <code>dtype=&#91;torch.float16, torch.bfloat16&#93;；page_size=&#91;None, 1, 4, 128&#93;；qhead_per_kvhead,num_kv_heads=&#91;(1, 2), (4, 2)&#93;；seqlen_q,seqlen_kv=&#91;(1, 128), (64, 256), (64, 800), (256, 256), (113, 203)&#93; → COMPUTE_CAPABILITY == 9；page_size is not None and seqlen_kv % page_size != 0；pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason='Paged KV cache only supported on SM100') _generate_block_kvcache, k_cache.repeat_interleave, v_cache.repeat_interleave, k_cache.transpose, v_cache.transpose, _flash_attn_fwd；run_flex_reference；实际要求 out_cute.shape == out_ref_fp32.shape == out_pt.shape；not torch.isnan(out_cute).any()</code> |
| <a id="decision-ac866937eac1"></a><code>test_score_mod_with_paged_kvcache_aux_tensors</code> | <code>dtype=&#91;torch.float16, torch.bfloat16&#93;；page_size=&#91;None, 128&#93;；qhead_per_kvhead,num_kv_heads=&#91;(1, 1), (4, 2)&#93;；seqlen_q,seqlen_kv=&#91;(64, 128), (128, 256), (256, 256)&#93;；score_mod_pair=TEST_PAIRS_WITH_AUX_TENSORS → COMPUTE_CAPABILITY == 9；page_size is not None and seqlen_kv % page_size != 0；pytest.mark.skipif(COMPUTE_CAPABILITY != 10, reason='Paged KV cache only supported on SM100') _generate_block_kvcache, k_cache.repeat_interleave, v_cache.repeat_interleave, k_cache.transpose, v_cache.transpose, _flash_attn_fwd；run_flex_reference；实际要求 out_cute.shape == out_ref_fp32.shape == out_pt.shape；not torch.isnan(out_cute).any()</code> |
| <a id="decision-eea65cb69c98"></a><code>test_varlen_block_sparse_splitkv_matches_unsplit</code> | <code>use_seqused_k=&#91;False, True&#93;；mask_name=&#91;'all_true', 'causal', 'sliding_window', 'prefix_lm', 'block_diagonal'&#93;；seqlens_q,seqlens_k=&#91;(&#91;128&#93;, &#91;2048&#93;), (&#91;96&#93;, &#91;1536&#93;), (&#91;128, 64&#93;, &#91;2048, 1024&#93;), (&#91;1, 128&#93;, &#91;256, 2048&#93;)&#93; → pytest.mark.skipif(COMPUTE_CAPABILITY not in (10, 11), reason='SM100/SM110 SplitKV forward only') 原测试函数；原 assert 谓词；实际要求 not torch.isnan(out_split).any()；torch.isfinite(out_split).all()</code> |
| <a id="decision-4fbe4c6efa49"></a><code>test_varlen_mask_mod_vectorized</code> | <code>seqlens_q,seqlens_k=&#91;(&#91;128, 128&#93;, &#91;128, 128&#93;), (&#91;64, 128&#93;, &#91;64, 128&#93;), (&#91;113, 203&#93;, &#91;113, 203&#93;), (&#91;256, 512&#93;, &#91;256, 512&#93;), (&#91;64, 128&#93;, &#91;32, 64&#93;)&#93;；dtype=&#91;torch.bfloat16&#93;；kv_mode=&#91;'mha', 'gqa'&#93;；mask_case=&#91;('causal', None, False), ('block_causal', None, False), ('sliding_window', 128, False), ('block_diagonal', None, False), ('prefix_lm', None, False), ('packed_aux', None, True)&#93; → COMPUTE_CAPABILITY not in (10, 11)；mask_name == 'block_causal' ∧ len(set(offsets)) &gt; 1；kv_mode == 'gqa' ∧ COMPUTE_CAPABILITY &lt; 9；vec_size ∈ VEC_MASK_SIZES_TO_CHECK_EQUALITY ∧ vec_mod is None；mask_name == 'sliding_window' ∧ (sq, sk) ∈ zip(seqlens_q, seqlens_k) ∧ sq &gt; sk 原测试函数；torch.equal；实际要求 torch.equal(out, out_ref)</code> |
| <a id="decision-ca336642ab5d"></a><code>test_varlen_score_mod_kvcache</code> | <code>dtype=&#91;torch.float16, torch.bfloat16&#93;；page_size=&#91;None, 128&#93;；varlen_q=&#91;True, False&#93;；varlen_k=&#91;True, False&#93;；qhead_per_kvhead,num_kv_heads=&#91;(4, 2)&#93; → IS_SM90 and page_size is not None；not varlen_q and (not varlen_k)；page_size is not None and varlen_k；page_size is not None and (not varlen_k) ∧ seqlens_k&#91;0&#93; % page_size != 0 _generate_block_kvcache, k_cache_bhsd.transpose, v_cache_bhsd.transpose；check_results；实际要求 out_cute.shape == out_ref_fp32.shape</code> |
| <a id="decision-cb4ab242d190"></a><code>test_varlen_score_mod_with_paged_kvcache_global</code> | <code>dtype=&#91;torch.float16, torch.bfloat16&#93;；page_size=&#91;None, 128&#93;；varlen_q=&#91;True, False&#93;；varlen_k=&#91;True, False&#93;；qhead_per_kvhead,num_kv_heads=&#91;(1, 1), (4, 2)&#93; → IS_SM90 and page_size is not None；page_size is not None and varlen_k；not varlen_q and (not varlen_k)；requires_global == 'q' and (not varlen_q)；requires_global == 'kv' and (not varlen_k)；requires_global == 'both' and (not varlen_q or not varlen_k)；page_size is not None and (not varlen_k) ∧ seqlens_k&#91;0&#93; % page_size != 0 _flash_attn_fwd, _generate_block_kvcache, k_cache_bhsd.transpose, v_cache_bhsd.transpose；check_results；实际要求 out_cute.shape == out_ref_fp32.shape</code> |

固定源码示例。[test_score_mod.py L381-L529](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_score_mod.py#L381-L529) · [test_score_mod.py L532-L690](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_score_mod.py#L532-L690)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-36ca76467b8b"></a><code>test_causal_nonaligned</code> | <code>batch,heads,sq,sk=&#91;(3, 7, 191, 191), (7, 5, 193, 193), (5, 3, 383, 383), (11, 1, 129, 509), (2, 13, 1, 131), (9, 3, 67, 251)&#93; → 原测试函数；check_output</code> |

固定源码示例。[test_clc_fuzz.py L518-L527](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/cute/test_clc_fuzz.py#L518-L527)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4279baae9e6e"></a><code>test_stem_oam_gemm</code> | <code>num_batch=&#91;1&#93;；seq_len=&#91;1024&#93;；num_head_q,num_head_kv=&#91;(4, 1)&#93; → hpc.stem_oam_gemm；原 assert 谓词；实际要求 block_logits.dim() == 4；block_logits.shape&#91;0&#93; == num_batch</code> |
| <a id="decision-8ffd29b34d58"></a><code>test_stem_oam_prep_paged_kv</code> | <code>num_batch=&#91;1&#93;；seq_len=&#91;1024&#93;；num_head_q,num_head_kv=&#91;(4, 1)&#93; → 原测试函数；原 assert 谓词；实际要求 kflat.dim() == 4；kflat.shape&#91;0&#93; == num_batch</code> |
| <a id="decision-dbaa9175750e"></a><code>test_stem_oam_prep_varlen_q</code> | <code>num_batch=&#91;1&#93;；seq_len=&#91;1024&#93;；num_head_q,num_head_kv=&#91;(4, 1)&#93; → 原测试函数；原 assert 谓词；实际要求 qflat.dim() == 4；qflat.shape&#91;0&#93; == num_batch</code> |
| <a id="decision-37a92a6765c8"></a><code>test_stem_paged_kv_e2e</code> | <code>num_batch=&#91;1&#93;；seq_len=&#91;2048&#93;；num_head_q,num_head_kv=&#91;(4, 1)&#93; → 原测试函数；原 assert 谓词；实际要求 mask.dim() == 4；mask.shape&#91;0&#93; == num_batch</code> |
| <a id="decision-0dbb8536175f"></a><code>test_varlen</code> | <code>seqlens_q,seqlens_k=&#91;(&#91;128, 128&#93;, &#91;128, 128&#93;), (&#91;256, 256&#93;, &#91;256, 256&#93;), (&#91;64, 128&#93;, &#91;64, 128&#93;), (&#91;128, 256&#93;, &#91;128, 256&#93;), (&#91;256, 512&#93;, &#91;256, 512&#93;), (&#91;64, 128, 256&#93;, &#91;64, 128, 256&#93;), (&#91;113, 203&#93;, &#91;113, 203&#93;), (&#91;127, 255&#93;, &#91;127, 255&#93;), (&#91;100, 200, 300&#93;, &#91;100, 200, 300&#93;), (&#91;128, 256&#93;, &#91;256, 128&#93;), (&#91;64, 128&#93;, &#91;128, 256&#93;), (&#91;1, 128&#93;, &#91;1, 128&#93;), (&#91;64, 1&#93;, &#91;64, 1&#93;), (&#91;32, 512, 128&#93;, &#91;32, 512, 128&#93;), (&#91;1024, 64&#93;, &#91;1024, 64&#93;)&#93;；tile_m,tile_n=&#91;(64, 64), (128, 128), (64, 128), (128, 64)&#93;；nheads=&#91;1, 4&#93;；mask_name=&#91;'causal', 'block_diagonal'&#93; → 原测试函数；_compare_block_sparsity_varlen；实际要求 all_match</code> |
| <a id="decision-5e5b360c088d"></a><code>test_varlen_matches_fixed_length</code> | <code>nheads=&#91;1, 4&#93;；tile_m,tile_n=&#91;(64, 64), (128, 128)&#93; → 原测试函数；原 assert 谓词；实际要求 vl_mask_cnt&#91;h, global_m&#93;.item() == fixed_mask_cnt&#91;b, h, m&#93;.item()；vl_full_cnt&#91;h, global_m&#93;.item() == fixed_full_cnt&#91;b, h, m&#93;.item()</code> |
| <a id="decision-54b8fa3970c3"></a><code>test_varlen_parameterized_masks</code> | <code>seqlens_q,seqlens_k=&#91;(&#91;128, 128&#93;, &#91;128, 128&#93;), (&#91;64, 128, 256&#93;, &#91;64, 128, 256&#93;), (&#91;100, 200&#93;, &#91;100, 200&#93;)&#93;；tile_m,tile_n=&#91;(64, 64), (128, 128)&#93;；nheads=&#91;1&#93;；mask_name,window_size=&#91;('causal', None), ('sliding_window', 64), ('sliding_window', 256)&#93; → mask_name == 'sliding_window' and any((sq &gt; sk for sq, sk in zip(seqlens_q, seqlens_k))) 原测试函数；_compare_block_sparsity_varlen；实际要求 all_match</code> |

固定源码示例。[test_block_sparsity.py L708-L739](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/cute/test_block_sparsity.py#L708-L739) · [test_block_sparsity.py L742-L792](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/cute/test_block_sparsity.py#L742-L792)

<a id="decide-values"></a>

## 输入怎样改变输出、偏移或容量

先选生效的入口和分支，再用这一行的式子换算返回值、容量或索引。涉及元素、字节、tile 和线程的量各按所写操作数计算。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-90fbbd41599f"></a><code>&lt;module&gt; · dtype_map_kv</code> | <code>{torch.float16: 'half', torch.bfloat16: 'nv_bfloat16', torch.float8_e4m3fn: '__nv_fp8_e4m3', torch.float8_e5m2: '__nv_fp8_e5m2', torch.uint8: '__nv_fp4x2_e2m1'} → dtype_map_kv&#91;torch.float4_e2m1fn_x2&#93; = '__nv_fp4x2_e2m1'</code> |
| <a id="decision-6677491d9152"></a><code>BatchDecodePagedCuteDSLWrapper.plan · sm_scale</code> | <code>sm_scale is None → head_dim ** (-0.5) → self._sm_scale = sm_scale</code> |
| <a id="decision-146d1449ba93"></a><code>BatchDecodePagedCuteDSLWrapper.run · o_scale_val</code> | <code>1.0 if o_scale is None else o_scale → o_scale is None / 1.0 / o_scale / fmha(self._kv_splits, self._seqlens, self._table_offsets, self._page_table, k_cache, v_cache, q_view, out_4d, l_view, m, o_partial</code> |
| <a id="decision-aef98880ef85"></a><code>BatchDecodePagedCuteDSLWrapper.run · scale_s</code> | <code>self._sm_scale if sm_scale is None else sm_scale → sm_scale is None / self._sm_scale / sm_scale / fmha(self._kv_splits, self._seqlens, self._table_offsets, self._page_table, k_cache, v_cache, q_view, out_4d, l_view, m, o_partial</code> |
| <a id="decision-97591578c733"></a><code>BatchMLADecodeCuteDSLWrapper.plan · self._params_shape</code> | <code>tuple(self._params_torch.shape) if self._has_params else None → self._has_params / tuple(self._params_torch.shape) / None / self._compiled_kernel = _compile_mla_kernel(torch_dtype=self._q_dtype, torch_out_dtype=self._o_dtype, page_size=self._page_size, k</code> |
| <a id="decision-d8d307bfbbc7"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__call__ · softmax_scale_log2</code> | <code>softmax_scale * LOG2_E → self.split_kv_kernel(qk_tiled_mma, pv_tiled_mma, tma_atom_q_latent, tma_tensor_q_latent, tma_atom_q_rope, tma_tensor_q_rope, tma_a</code> |
| <a id="decision-52d0f91e6c77"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.reduction_kernel · element_idx</code> | <code>j ∈ cutlass.range_constexpr(elements_per_thread) → tidx + j * self.threads_per_warp * self.num_compute_warps → mO&#91;blk_coord&#91;0&#93;, element_idx, blk_coord&#91;1&#93;, blk_coord&#91;2&#93;&#93; = rO&#91;j&#93;</code> |
| <a id="decision-d9edc9a18a3a"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__call__ · softmax_scale_log2</code> | <code>softmax_scale * LOG2_E → self.split_kv_kernel(qk_tiled_mma, pv_tiled_mma, tma_atom_q_latent, tma_tensor_q_latent, tma_atom_q_rope, tma_tensor_q_rope, tma_a</code> |
| <a id="decision-6dca1590321e"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.reduction_kernel · element_idx</code> | <code>j ∈ cutlass.range_constexpr(elements_per_thread) → tidx + j * self.threads_per_warp * self.num_compute_warps → mO&#91;blk_coord&#91;0&#93;, element_idx, blk_coord&#91;1&#93;, blk_coord&#91;2&#93;&#93; = rO&#91;j&#93;</code> |
| <a id="decision-c064a5cdd623"></a><code>BlackwellMultiLatentAttentionForward.__call__ · softmax_scale_log2</code> | <code>softmax_scale * LOG2_E → self.split_kv_kernel(lp.qk_tiled_mma, lp.pv_tiled_mma, lp.tma_atom_q_latent, lp.tma_tensor_q_latent, lp.tma_atom_q_rope, lp.tma_te</code> |
| <a id="decision-4919afd4d8c5"></a><code>BlackwellMultiLatentAttentionForwardFP8.__call__ · softmax_scale_log2</code> | <code>softmax_scale * LOG2_E → self.split_kv_kernel(lp.qk_tiled_mma, lp.pv_tiled_mma, lp.tma_atom_q_latent, lp.tma_tensor_q_latent, lp.tma_atom_q_rope, lp.tma_te</code> |
| <a id="decision-7852ec144f64"></a><code>BlockSparseAttentionWrapper.plan · num_blocks_row</code> | <code>len(indptr) - 1 → qo_indptr_host = R * torch.arange(num_blocks_row + 1, dtype=torch.int32)</code> |
| <a id="decision-5acb70109615"></a><code>FlashAttentionBenchmark._compile_kernel · dtype_map</code> | <code>{torch.float16: cutlass.Float16, torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32} → cute_dtype = dtype_map&#91;config.dtype&#93;</code> |
| <a id="decision-9eaf76dacb7e"></a><code>FlashAttnVarlenFunc.backward · aux_tensors</code> | <code>aux if aux else None → aux / aux / None / dq, dk, dv = _flash_attn_bwd(q, k, v, out, dout, lse, ctx.softmax_scale, ctx.causal, ctx.softcap, window_size_left=ctx.window_size</code> |
| <a id="decision-3603d3c8ec52"></a><code>GptOss.get_kv_size_per_token · return</code> | <code>int(self.num_layers * self.num_kv_heads * self.query_head_dimension * 2 * get_precision_size(self.model_config.model.model_quant_mode) * token_count)</code> |
| <a id="decision-994fda10df65"></a><code>Llama3_1.get_kv_size_per_token · return</code> | <code>int(self.num_layers * (self.num_query_heads_with_mha / self.gqa_num_queries_in_group) * self.query_head_dimension * 2 * get_precision_size(self.model_config.model.model_quant_mode) * token_count)</code> |
| <a id="decision-196de00b0d69"></a><code>LoaderRole.run · curr_block_coord_kv</code> | <code>while work_tile.is_valid_tile ∧ not continue_cond ∧ cutlass.const_expr(cum_seqlen_k is not None) → (curr_block_coord&#91;0&#93;, curr_block_coord&#91;1&#93;, (curr_block_coord&#91;2&#93;&#91;0&#93;, Int32(0))) → tKgK = tKgK_kdl&#91;None, None, 0, curr_block_coord_kv&#91;2&#93;&#93;</code> |
| <a id="decision-5f9d8999c7b7"></a><code>PODWithPagedKVCacheWrapper.run · rope_scale_d</code> | <code>rope_scale_d is None → 1.0 → module_getter.run_tensor(q_p, k_p, v_p, tmp_p, out_p, lse_p, mask_mode_p, TensorLayout&#91;kv_layout_p&#93;.value, window_left_p, packed_c</code> |
| <a id="decision-800c846d98a5"></a><code>PODWithPagedKVCacheWrapper.run · rope_scale_p</code> | <code>rope_scale_p is None → 1.0 → module_getter.run_tensor(q_p, k_p, v_p, tmp_p, out_p, lse_p, mask_mode_p, TensorLayout&#91;kv_layout_p&#93;.value, window_left_p, packed_c</code> |
| <a id="decision-1f32012c3c9a"></a><code>PODWithPagedKVCacheWrapper.run · sm_scale_p</code> | <code>sm_scale_p is None → 1.0 / math.sqrt(q_p.size(-1)) → module_getter.run_tensor(q_p, k_p, v_p, tmp_p, out_p, lse_p, mask_mode_p, TensorLayout&#91;kv_layout_p&#93;.value, window_left_p, packed_c</code> |
| <a id="decision-890c3d83033f"></a><code>Qwen3.get_kv_size_per_token · return</code> | <code>int(self.num_layers * self.num_kv_heads * self.query_head_dimension * 2 * get_precision_size(self.model_config.model.model_quant_mode) * token_count)</code> |
| <a id="decision-c8bf327941d5"></a><code>SoftmaxRole.step · kv_tile_idx</code> | <code>cS&#91;0&#93;&#91;1&#93; // self.qk_mma_tiler&#91;1&#93; → row_max, row_sum = self.variant.update_statistics(kv_tile_idx, qo_head_idx, row_max, row_sum, scale_softmax_log2)</code> |
| <a id="decision-797bb8dea359"></a><code>_check_can_implement · KernelClass</code> | <code>BlackwellMultiHeadLatentAttentionForwardFP8 if is_fp8 else BlackwellMultiHeadLatentAttentionForwardFP16 → is_fp8 / BlackwellMultiHeadLatentAttentionForwardFP8 / BlackwellMultiHeadLatentAttentionForwardFP16 / not KernelClass.can_implement(1, seq_len_q, 1, num_heads, kv_lora_rank, qk_rope_head_dim, cutlass_in_dtype, cutlass_out_dtype, cut</code> |
| <a id="decision-6f47dfe34746"></a><code>_check_can_implement · KernelClass</code> | <code>BlackwellMultiLatentAttentionForwardFP8 if is_fp8 else BlackwellMultiLatentAttentionForward → is_fp8 / BlackwellMultiLatentAttentionForwardFP8 / BlackwellMultiLatentAttentionForward / not KernelClass.can_implement(1, seq_len_q, 1, num_heads, kv_lora_rank, qk_rope_head_dim, cutlass_in_dtype, cutlass_out_dtype, cut</code> |
| <a id="decision-8a0db04ea880"></a><code>_check_can_implement · mma_pv_tiler_mn</code> | <code>(128, 256) → not KernelClass.can_implement(1, seq_len_q, 1, num_heads, kv_lora_rank, qk_rope_head_dim, cutlass_in_dtype, cutlass_out_dtype, cut</code> |
| <a id="decision-a31adb0942d5"></a><code>_check_can_implement · mma_qk_tiler_mn</code> | <code>(128, 128) → not KernelClass.can_implement(1, seq_len_q, 1, num_heads, kv_lora_rank, qk_rope_head_dim, cutlass_in_dtype, cutlass_out_dtype, cut</code> |
| <a id="decision-3e4d1b180046"></a><code>_flash_attn_bwd · AtomLayoutMSdP</code> | <code>arch // 10 == 9 → 1 → compile_key = (arch, dtype, head_dim, head_dim_v, qhead_per_kvhead, causal, softcap != 0.0, m_block_size, n_block_size, num_thread</code> |
| <a id="decision-7fe3ce36fbec"></a><code>_flash_attn_bwd · AtomLayoutMdQ</code> | <code>¬(arch // 10 == 12) ∧ ¬(arch // 10 == 9) → 1 → compile_key = (arch, dtype, head_dim, head_dim_v, qhead_per_kvhead, causal, window_size_left is not None, window_size_right is not</code> <br> <code>¬(arch // 10 == 9) → 1 → compile_key = (arch, dtype, head_dim, head_dim_v, qhead_per_kvhead, causal, softcap != 0.0, m_block_size, n_block_size, num_thread</code> |
| <a id="decision-138ffb23fcc9"></a><code>_flash_attn_bwd · AtomLayoutNdKV</code> | <code>¬(arch // 10 == 12) ∧ ¬(arch // 10 == 9) → 1 → compile_key = (arch, dtype, head_dim, head_dim_v, qhead_per_kvhead, causal, window_size_left is not None, window_size_right is not</code> <br> <code>¬(arch // 10 == 9) → 1 → compile_key = (arch, dtype, head_dim, head_dim_v, qhead_per_kvhead, causal, softcap != 0.0, m_block_size, n_block_size, num_thread</code> |
| <a id="decision-97cb7a75d2c1"></a><code>_flash_attn_bwd · num_threads_post_dKV</code> | <code>not use_dedicated_hd256_kernel ∧ ¬(arch // 10 == 9) → 128 → _bwd_postprocess_convert(dk_accum, dk, softmax_scale, cu_seqlens_k, seqused_k, arch, dtype, head_dim, n_block_size, num_threads_po</code> <br> <code>¬(arch // 10 == 9) → 128 → _bwd_postprocess_convert(dk_accum, dk, softmax_scale, cu_seqlens_k, seqused_k, arch, dtype, head_dim, n_block_size, num_threads_po</code> |
| <a id="decision-4f4800da3d3d"></a><code>_flash_attn_bwd_sparse_mla · p_shape</code> | <code>¬(cu_seqlens_q is None) → (total_q, nheads, gather_kv_length) → _validate_tensor(p, 'p', p_shape, dtype, device)</code> |
| <a id="decision-8231c758a78e"></a><code>_flash_attn_bwd_sparse_mla · softmax_scale</code> | <code>softmax_scale is None → 1.0 / math.sqrt(head_dim) if qv is None or q is None else 1.0 / math.sqrt(head_dim + head_dim_v) → qv is None or q is None / 1.0 / math.sqrt(head_dim) / 1.0 / math.sqrt(head_dim + head_dim_v) / _bwd_preprocess(out, dout, dpsum, lse, None, None, cu_seqlens_q, seqused_q, None, dtype, head_dim, head_dim_v, m_block_size, row_m</code> |
| <a id="decision-f659816bb360"></a><code>_generate_block_kvcache · num_blocks</code> | <code>math.ceil(seqlen_k / page_size) * batch_size * 3 → k_cache_paged = torch.randn(num_blocks, page_size, nheads_k, d, device=device, dtype=dtype)</code> |
| <a id="decision-7ff5c885986c"></a><code>_get_compiled_mla_kernel · mma_pv_tiler_mn</code> | <code>(128, 256) → kernel_obj = KernelClass(acc_dtype=cutlass.Float32, lse_dtype=cutlass.Float32, mma_qk_tiler_mn=mma_qk_tiler_mn, mma_pv_tiler_mn=mm</code> |
| <a id="decision-f76fb8f77ff5"></a><code>_get_compiled_paged_decode_kernel · softmax_warpgroups</code> | <code>2 if not use_threshold and (in_dtype.width &lt;= 8 and blk_tile_n &gt; 8 or (in_dtype.width == 16 and blk_tile_n &gt; 16)) else 1 → not use_threshold and (in_dtype.width &lt;= 8 and blk_tile_n &gt; 8 or (in_dtype.width == 16 and blk_tile_n &gt; 16)) / 2 / 1 / fmha = GroupedQueryAttentionDecodePaged(page_size, head_dim, grouped_head_tile, prediction_tile=prediction_tile, sequence_tile=seq</code> |
| <a id="decision-07a6601fe6e1"></a><code>_kv_prep_reference · K_scaled</code> | <code>K_dense * kscale_per_token.unsqueeze(-1) → acc += K_scaled&#91;b, :, row, :&#93;</code> |
| <a id="decision-8e142fe5a215"></a><code>_kv_prep_reference · max_num_stem_blocks</code> | <code>max_kv_padded // stem_block_size → kflat = torch.zeros(num_batch, num_head_kv, max_num_stem_blocks, stem_stride * dim_qk, dtype=torch.bfloat16, device=device)</code> |
| <a id="decision-fed6b8935f07"></a><code>_kv_prep_reference · v_scaled</code> | <code>b ∈ range(num_batch) ∧ sb ∈ range(nblock) ∧ g ∈ range(sample_per_block) ∧ s ∈ range(stem_stride) ∧ row &lt; seqlen_b → V_dense&#91;b, :, row, :&#93; * vscale.unsqueeze(-1) → norm = torch.sqrt((v_scaled * v_scaled).sum(dim=-1))</code> |
| <a id="decision-97ab2cbda310"></a><code>_run_mask_test · aux_tensors_arg</code> | <code>¬(mask_name == 'document') ∧ mask_name == 'ima' → &#91;bias&#93; → out_cute, lse_cute = flash_attn_func(q_ag, k_ag, v_ag, softmax_scale=softmax_scale, causal=causal, window_size=(window_left, windo</code> |
| <a id="decision-48af84684c7f"></a><code>_run_mask_test · softmax_scale</code> | <code>1.0 / math.sqrt(headdim) → out_cute, lse_cute = flash_attn_func(q_ag, k_ag, v_ag, softmax_scale=softmax_scale, causal=causal, window_size=(window_left, windo</code> <br> <code>1.0 / math.sqrt(headdim) → out_tuple = _flash_attn_fwd(q=tensors&#91;'q'&#93;, k=tensors&#91;'k'&#93;, v=tensors&#91;'v'&#93;, out=tensors&#91;'out'&#93;, lse=tensors&#91;'lse'&#93;, cu_seqlens_q=N</code> |
| <a id="decision-dff2cfa62f19"></a><code>_run_varlen_global_mask_test · softmax_scale</code> | <code>1.0 / math.sqrt(head_dim) → out_tuple = _flash_attn_fwd(q=q, k=k, v=v, out=out, lse=None, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, seqused_q=None</code> |
| <a id="decision-77a49a8dde92"></a><code>_run_varlen_mask_test · softmax_scale</code> | <code>1.0 / math.sqrt(head_dim) → out_tuple = _flash_attn_fwd(q=q, k=k, v=v, out=out, lse=None, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, seqused_q=None</code> |
| <a id="decision-88e4cee62d95"></a><code>_setup_paged_fp8_data · kscale_fp32</code> | <code>torch.abs(torch.randn(total_blocks, scale_block_size, num_head_kv, num_dim_scale, dtype=torch.float32, device=device)) / 10 → return dict(q_fp8=q_fp8, kcache_fp8=kcache_fp8, vcache_fp8=vcache_fp8, qscale=qscale, kscale_fp32=kscale_fp32, vscale=vscale, kv_i</code> |
| <a id="decision-2548a3652736"></a><code>_setup_paged_fp8_data · num_dim_scale</code> | <code>dim_v // 4 → assert kv_block_size % num_dim_scale == 0, f'kv_block_size={kv_block_size} must be a multiple of num_dim_scale={num_dim_scale}'</code> |
| <a id="decision-bc21a8d3bd10"></a><code>_setup_paged_fp8_data · scale_block_size</code> | <code>kv_block_size // num_dim_scale → kscale_fp32 = torch.abs(torch.randn(total_blocks, scale_block_size, num_head_kv, num_dim_scale, dtype=torch.float32, device=device</code> |
| <a id="decision-5b52230ffa8e"></a><code>_setup_paged_fp8_data · total_blocks</code> | <code>num_batch * num_blocks_per_req → kcache_fp8 = (torch.randn(total_blocks, kv_block_size, num_head_kv, dim_qk, dtype=torch.bfloat16, device=device) / math.sqrt(dim_q</code> |
| <a id="decision-81341f24edd0"></a><code>_try_fast_dense_decode · state_layout_is_kv</code> | <code>¬(normalized_layout == 'vk') ∧ normalized_layout == 'kv' → True → compiled_kernel = _get_compiled_kernel(N, H, HV, K, V, initial_state_source.shape&#91;0&#93;, use_small_batch, False, scale=scale, use_qk_</code> |
| <a id="decision-16eb89998626"></a><code>attention_pytorch · softmax_scale</code> | <code>1.0 / math.sqrt(d) → scores = rearrange(torch.baddbmm(scores, q, k, beta=0, alpha=softmax_scale), '(b h) t s -&gt; b h t s', h=nheads)</code> |
| <a id="decision-04edd34b16de"></a><code>bench_non_varlen · scale</code> | <code>(B, T, H, HV) ∈ configs → K ** (-0.5) → o_fla = chunk_gla_fwd_o_gk(q=q, v=v, g=g, A=A, h=h.flatten(0, 1), scale=scale, chunk_size=BT, use_exp2=True)</code> |
| <a id="decision-e387f64e7d4b"></a><code>bench_varlen · scale</code> | <code>(seq_lens, H, HV) ∈ configs → K ** (-0.5) → o_fla = chunk_gla_fwd_o_gk(q=q_flat, v=v_flat, g=g_flat, A=A_flat, h=h_flat.flatten(0, 1), scale=scale, cu_seqlens=cu_fla, chunk_s</code> |
| <a id="decision-ee8338ee2f9a"></a><code>compute_reference_flex_attn · scale</code> | <code>1.0 / math.sqrt(headdim) → out_ref = F.scaled_dot_product_attention(q, k, v, scale=scale)</code> |
| <a id="decision-7e92935109a7"></a><code>gen_varlen_data · scale</code> | <code>K ** (-0.5) → return dict(q=q, v=v, g=g, h=h, A=A, o=o, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, scale=scale, seq_lens=seq_lens, T_to</code> |
| <a id="decision-315b9b6cb848"></a><code>gen_xqa_module · flag_kv_cache_dtype</code> | <code>¬(kv_cache_dtype == torch.float8_e4m3fn) ∧ ¬(kv_cache_dtype == torch.int8) ∧ ¬(kv_cache_dtype == torch.uint8) → &#91;'-DCACHE_ELEM_ENUM=0'&#93; → return gen_jit_spec(f'xqa_input_{filename_safe_dtype_map&#91;input_dtype&#93;}_kv_cache_{filename_safe_dtype_map&#91;kv_cache_dtype&#93;}_output_{</code> |
| <a id="decision-154a83479532"></a><code>gen_xqa_module_mla · flag_kv_cache_dtype</code> | <code>¬(input_dtype == torch.float8_e4m3fn) → &#91;'-DCACHE_ELEM_ENUM=0', '-DMLA_BF16=1'&#93; → return gen_jit_spec(f'xqa_mla_input_{filename_safe_dtype_map&#91;input_dtype&#93;}_kv_cache_{filename_safe_dtype_map&#91;kv_cache_dtype&#93;}_page</code> |
| <a id="decision-56f559ffa387"></a><code>make_aux_tensors_for_bwd · pos_scale</code> | <code>torch.arange(seqlen_q, device='cuda', dtype=dtype) * 0.01 → return (&#91;head_bias, pos_scale&#93;, eager_factory(head_bias, pos_scale))</code> |
| <a id="decision-4d37455045e3"></a><code>make_varlen_inputs · tile_state</code> | <code>torch.empty(tile_state_bytes, dtype=torch.uint8, device='cuda') if tile_state_bytes &gt; 0 else None → tile_state_bytes &gt; 0 / torch.empty(tile_state_bytes, dtype=torch.uint8, device='cuda') / None / module.seq_chunk_cumsum(seq_idx, chunk_indices, chunk_offsets, seq_chunk_cumsum, tile_state, chunk_size, len(chunk_indices), num_s</code> |
| <a id="decision-efc8aba15701"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('shape_kwargs', &#91;dict(device='cuda', nnz=16, num_q_heads=8, num_k_heads=2, rope_dim=64, no_rope_dim=64, num_pages=4, page_size=16, batch_size=2), dict(device='cuda', nnz=7, num_q_heads=4, num_k_heads=2, rope_dim=64, no_rope_dim=64, num_pages=6, page_size=8, batch_size=3)&#93;) → 修饰 test_rope_quantize_fp8_append_paged_kv_cache_reference_correctness(shape_kwargs)</code> |
| <a id="decision-ab9f1736b867"></a><code>run · blk_tile_n</code> | <code>grouped_head_tile * prediction_tile → blk_tile_n == 1 and qkv_dtype.width == 8</code> |
| <a id="decision-338071207c64"></a><code>run · kv_paged_shape</code> | <code>(virtual_page_count, 2, page_size, heads_k, headdim) → kv_paged_ref = create_tensor(kv_paged_shape, qkv_dtype, init=None, device=False)</code> |
| <a id="decision-ee62e3dad0b0"></a><code>run · kv_ref_shape</code> | <code>(batches, ref_seqlen, heads_k, headdim) → k_ref = create_tensor(kv_ref_shape, qkv_dtype, init=k_init, device=False)</code> |
| <a id="decision-c660fbf23d74"></a><code>run · kv_shape</code> | <code>(batches, min_seqlen, heads_k, headdim) → fmha.can_implement(qo_shape&#91;0&#93;, qo_shape&#91;1:&#93;, kv_shape, qkv_dtype, o_dtype, threshold_scale_factor)</code> <br> <code>(batches, seqlen_k, heads_k, headdim) → fmha.can_implement(qo_shape&#91;0&#93;, qo_shape&#91;1:&#93;, kv_shape, qkv_dtype, o_dtype)</code> |
| <a id="decision-37f028ed4918"></a><code>run · qo_shape</code> | <code>(kv_splits, batches, prediction, heads_q, headdim) → fmha.can_implement(qo_shape&#91;0&#93;, qo_shape&#91;1:&#93;, kv_shape, qkv_dtype, o_dtype, threshold_scale_factor)</code> |
| <a id="decision-21deb7c31be7"></a><code>run · scale_s</code> | <code>scale_s == 0 → headdim ** (-0.5) → compiled_fmha = cute.compile(fmha, kv_splits, seqlens_cute, table_offsets_cute, page_table_cute, k_paged_cute, v_paged_cute, q_cut</code> |
| <a id="decision-6ac8ef04461e"></a><code>run · threshold_scale_factor</code> | <code>threshold_scale_factor == 0 → None → threshold_scale_factor = Float32(threshold_scale_factor)</code> |
| <a id="decision-b215d796b5eb"></a><code>run_flex_per_sequence · scale</code> | <code>i ∈ range(batch_size) → 1.0 / math.sqrt(head_dim) → out = F.scaled_dot_product_attention(q_t, k_t, v_t, scale=scale)</code> |
| <a id="decision-3fc895cce3be"></a><code>score_mod_rel_bias_x2 · scaled</code> | <code>abs_diff * cute.full_like(abs_diff, 2) → return tSrS_ssa + scaled.to(cutlass.Float32)</code> |
| <a id="decision-01cfa744c6b4"></a><code>score_mod_stress_complex_arithmetic · scale</code> | <code>(b_idx + cute.full_like(b_idx, 1)) * (h_idx + cute.full_like(h_idx, 1)) → scale_f32 = scale.to(cutlass.Float32) * 0.001</code> |
| <a id="decision-8dbfd8a67914"></a><code>score_mod_stress_complex_arithmetic · scale_f32</code> | <code>scale.to(cutlass.Float32) * 0.001 → result = tSrS_ssa + rel_bias + bias_q * scale_f32</code> |
| <a id="decision-b4428ffd2777"></a><code>stress_complex_arithmetic_factory.mod · scale</code> | <code>(b + 1) * (h + 1) * 0.001 → return score + rel_bias + bias_q * scale</code> |
| <a id="decision-77b12bb3c944"></a><code>test_cute_score_mod_aux_tensors_and_scalars_match_flex · score_scale</code> | <code>2 → eager_score_mod = tensor_bias_and_scalar_scale_score_eager(batch_bias, score_scale)</code> |
| <a id="decision-c74f1c8fb14a"></a><code>test_cute_score_mod_bwd_aux_scalars_matches_flex · score_scale</code> | <code>2 → out_cute, grad_out, dq_cute, dk_cute, dv_cute = run_cute_flash_bwd(q, k, v, scalar_scale_score, scalar_scale_score_bwd, aux_scalar</code> |
| <a id="decision-ef53ea747b81"></a><code>test_cute_score_mod_with_aux_tensors_vectorized · aux_tensors</code> | <code>¬(cute_score_mod == score_mod_10) ∧ cute_score_mod == score_mod_11 → &#91;head_bias, pos_scale&#93; → out_ref = run_cute_flash(q, k, v, cute_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa)</code> |
| <a id="decision-cdf72f1cc9e5"></a><code>test_cute_score_mod_with_aux_tensors_vectorized · pos_scale</code> | <code>¬(cute_score_mod == score_mod_10) ∧ cute_score_mod == score_mod_11 → torch.arange(seqlen_q, device='cuda', dtype=dtype) * 0.01 → aux_tensors = &#91;head_bias, pos_scale&#93;</code> |
| <a id="decision-e15d3df043f5"></a><code>test_cute_vs_flex_attention_with_aux_tensors · aux_tensors</code> | <code>¬(cute_score_mod == score_mod_10) ∧ cute_score_mod == score_mod_11 → &#91;head_bias, pos_scale&#93; → out_cute = run_cute_flash(q, k, v, cute_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa)</code> |
| <a id="decision-92ab4f834c0b"></a><code>test_cute_vs_flex_attention_with_aux_tensors · pos_scale</code> | <code>¬(cute_score_mod == score_mod_10) ∧ cute_score_mod == score_mod_11 → torch.arange(seqlen_q, device='cuda', dtype=dtype) * 0.01 → aux_tensors = &#91;head_bias, pos_scale&#93;</code> |
| <a id="decision-4dddc042cc97"></a><code>test_gqa_block_sparse_broadcast_pattern_recompilation · tile_n</code> | <code>128 → flex_block_mask = create_block_mask(causal_mask, batch_size, nheads, seqlen, seqlen, device='cuda', BLOCK_SIZE=(tile_m, tile_n))</code> |
| <a id="decision-5ba85ac4c309"></a><code>test_gqa_expand_stride_zero_bug · softmax_scale</code> | <code>1.0 / math.sqrt(headdim) → out_tuple = _flash_attn_fwd(q=q, k=k, v=v, out=out, lse=lse, softmax_scale=softmax_scale, causal=True, tile_mn=(128, 128), return_</code> |
| <a id="decision-fec7551708f2"></a><code>test_gqa_expand_stride_zero_bug · tensors_fp32</code> | <code>{'q': q.float(), 'k': k.float(), 'v': v.float()} → out_ref_fp32 = compute_reference_flex_attn(tensors_fp32, causal_mask)</code> |
| <a id="decision-9336287df5de"></a><code>test_score_mod_with_paged_kvcache_aux_tensors · aux_tensors</code> | <code>¬(cute_score_mod == score_mod_10) ∧ cute_score_mod == score_mod_11 → &#91;head_bias, pos_scale&#93; → _flash_attn_fwd(q_bshd, k_bshd, v_bshd, seqused_k=cache_seqlens, return_lse=True, score_mod=cute_score_mod, out=out_cute, lse=None</code> |
| <a id="decision-66c3bbabc426"></a><code>test_score_mod_with_paged_kvcache_aux_tensors · pos_scale</code> | <code>¬(cute_score_mod == score_mod_10) ∧ cute_score_mod == score_mod_11 → torch.arange(seqlen_q, device=device, dtype=dtype) * 0.01 → aux_tensors = &#91;head_bias, pos_scale&#93;</code> |
| <a id="decision-ac0de6d74288"></a><code>test_varlen_score_mod_with_paged_kvcache_global · head_scale</code> | <code>¬(aux_type == 'kv') ∧ ¬(aux_type == 'q') ∧ ¬(aux_type == 'q_and_kv') ∧ ¬(aux_type == 'q_concat') ∧ ¬(aux_type == 'kv_with_cu') ∧ aux_type == 'multi_buffer' → torch.randn(num_heads, device=device, dtype=dtype) * 0.1 + 1.0 → aux_tensors = &#91;batch_bias, head_scale, q_pos_bias, kv_pos_bias, rel_pos_scale&#93;</code> |
| <a id="decision-c43add59a3b6"></a><code>test_varlen_score_mod_with_paged_kvcache_global · rel_pos_scale</code> | <code>¬(aux_type == 'kv') ∧ ¬(aux_type == 'q') ∧ ¬(aux_type == 'q_and_kv') ∧ ¬(aux_type == 'q_concat') ∧ ¬(aux_type == 'kv_with_cu') ∧ aux_type == 'multi_buffer' → torch.randn(max_rel_pos * 2 + 1, device=device, dtype=dtype) * 0.1 → aux_tensors = &#91;batch_bias, head_scale, q_pos_bias, kv_pos_bias, rel_pos_scale&#93;</code> |
| <a id="decision-8d98a240d927"></a><code>test_varlen_with_global_idx_score_mod · head_scale</code> | <code>¬(aux_type == 'kv') ∧ ¬(aux_type == 'q') ∧ ¬(aux_type == 'q_and_kv') ∧ ¬(aux_type == 'q_concat') ∧ ¬(aux_type == 'kv_with_cu') ∧ aux_type == 'multi_buffer' → torch.randn(num_heads, device='cuda', dtype=dtype) * 0.1 + 1.0 → aux_tensors = &#91;batch_bias, head_scale, q_pos_bias, kv_pos_bias, rel_pos_scale&#93;</code> |
| <a id="decision-0768291c544a"></a><code>test_varlen_with_global_idx_score_mod · rel_pos_scale</code> | <code>¬(aux_type == 'kv') ∧ ¬(aux_type == 'q') ∧ ¬(aux_type == 'q_and_kv') ∧ ¬(aux_type == 'q_concat') ∧ ¬(aux_type == 'kv_with_cu') ∧ aux_type == 'multi_buffer' → torch.randn(max_rel_pos * 2 + 1, device='cuda', dtype=dtype) * 0.1 → aux_tensors = &#91;batch_bias, head_scale, q_pos_bias, kv_pos_bias, rel_pos_scale&#93;</code> |

固定源码示例。[score_mod_definitions.py L335](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/score_mod_definitions.py#L335) · [test_score_mod.py L263](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_score_mod.py#L263)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-3b0075df809b"></a><code>&lt;module&gt; · TEST_PAIRS_WITH_AUX_TENSORS</code> | <code>&#91;(score_mod_10, batch_bias), (score_mod_11, dual_buffer_bias)&#93;</code> |
| <a id="decision-97ca9db6f0b5"></a><code>&lt;module&gt; · TEST_PAIRS_WITH_AUX_TENSORS_VECTORIZED</code> | <code>&#91;(score_mod_10, score_mod_10_vectorized), (score_mod_11, score_mod_11_vectorized)&#93;</code> |
| <a id="decision-76bc4d825509"></a><code>FlashAttentionBenchmark._create_tensors · max_blocks</code> | <code>config.use_mask_mod ∧ blocksparse_torch_tensors is not None ∧ config.verbose ∧ ¬(config.use_varlen) → n_blocks_k * n_blocks_q * config.nheads * config.batch_size → skipped = max_blocks - total_full - total_partial</code> |
| <a id="decision-160a6426b28f"></a><code>_run_mask_test · aux_tensors_arg</code> | <code>¬(mask_name == 'document') ∧ mask_name == 'ima' → &#91;bias&#93; → out_tuple = _flash_attn_fwd(q=tensors&#91;'q'&#93;, k=tensors&#91;'k'&#93;, v=tensors&#91;'v'&#93;, out=tensors&#91;'out'&#93;, lse=tensors&#91;'lse'&#93;, cu_seqlens_q=N</code> |
| <a id="decision-afcf4bfe1a3f"></a><code>_run_varlen_global_mask_test · aux_tensors</code> | <code>¬(mask_name == 'global_packed_doc') ∧ ¬(mask_name == 'global_ima') ∧ mask_name == 'global_causal_window' → &#91;windows&#93; → out_tuple = _flash_attn_fwd(q=q, k=k, v=v, out=out, lse=None, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, seqused_q=None</code> |
| <a id="decision-22c1e9276bf1"></a><code>_run_varlen_mask_test · aux_tensors_arg</code> | <code>mask_name == 'document' → &#91;doc_ids&#93; → out_tuple = _flash_attn_fwd(q=q, k=k, v=v, out=out, lse=None, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, seqused_q=None</code> |
| <a id="decision-9f0a73e2c394"></a><code>test_block_sparse_bwd_deterministic · block_mask_nheads</code> | <code>1 if pack_gqa else nheads → pack_gqa / 1 / nheads / block_sparse_mask_fwd, block_sparse_mask_bwd = _build_block_sparse_masks_for_bwd(mask_mod_flex=mask_mod_flex, batch_size=batch_siz</code> |
| <a id="decision-3f5553f39c9d"></a><code>test_single_doc_bwd_minimal · aux_tensors_arg</code> | <code>&#91;doc_ids&#93; → out_tuple = _flash_attn_fwd(q=q, k=k, v=v, out=out, lse=lse, cu_seqlens_q=None, cu_seqlens_k=None, seqused_q=None, seqused_k=None,</code> |
| <a id="decision-52848d615609"></a><code>test_varlen_block_sparse · aux_tensors</code> | <code>¬(mask_name == 'causal') ∧ ¬(mask_name == 'sliding_window') ∧ ¬(mask_name == 'document') ∧ mask_name == 'ima' → &#91;bias&#93; → block_sparse_tensors = _make_block_sparse_tensors(mask_mod=mask_mod, seqlens_q=seqlens_q, seqlens_k=seqlens_k, num_heads=num_heads</code> |
| <a id="decision-93e9f459704a"></a><code>test_varlen_score_mod_with_paged_kvcache_global · cu_seqlens_k_for_kernel</code> | <code>cu_seqlens_k if varlen_k else None → varlen_k / cu_seqlens_k / None / _flash_attn_fwd(q, k_input, v_input, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k_for_kernel if page_size is None else Non</code> |
| <a id="decision-1bc377f3a113"></a><code>test_varlen_with_global_idx_score_mod · kernel_cu_seqlens_k</code> | <code>cu_seqlens_k if varlen_k else None → varlen_k / cu_seqlens_k / None / out_cute = run_cute_flash(q, k, v, cute_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa, cu_seqlens_q=kernel_cu_seqlens_q, c</code> |
| <a id="decision-98e83275d135"></a><code>test_varlen_with_global_idx_score_mod · kernel_cu_seqlens_q</code> | <code>cu_seqlens_q if varlen_q else None → varlen_q / cu_seqlens_q / None / out_cute = run_cute_flash(q, k, v, cute_score_mod, aux_tensors=aux_tensors, pack_gqa=pack_gqa, cu_seqlens_q=kernel_cu_seqlens_q, c</code> |

固定源码示例。[test_mask_mod.py L239](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L239) · [test_mask_mod.py L359](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L359)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-27c1c818f31c"></a><code>&lt;module&gt; · Sm100MmaPeerBitMask</code> | <code>4278190079</code> |
| <a id="decision-e0fabd12bfab"></a><code>AttentionMask.apply_mask_sm100 · acc_shape</code> | <code>(self.tile_m, self.tile_n) → cS = cute.make_identity_tensor(acc_shape if not self.swap_AB else acc_shape&#91;::-1&#93;)</code> |
| <a id="decision-c87748168502"></a><code>AttentionMask.apply_mask_sm100 · n_block</code> | <code>n_block &lt; 0 → 0 → seqlenk_col_limit = self.seqlen_k - n_block * self.tile_n</code> |
| <a id="decision-08ac11cf6605"></a><code>BlackwellFusedMultiHeadAttentionBackwardDKDVKernel.__call__ · epi_tile_dKV</code> | <code>(self.cta_tiler&#91;1&#93;, epi_cols_dKV) → sdK_epi_layout = sm100_utils.make_smem_layout_epi(dK.element_type, dK_layout_enum, epi_tile_dKV, total_epi_stages)</code> |
| <a id="decision-c383fef9876b"></a><code>BlackwellMultiLatentAttentionForward.reduction_kernel · element_idx</code> | <code>i ∈ range(local_split_kv) ∧ j ∈ cutlass.range_constexpr(elements_per_thread) → tidx + j * self.schedule.threads_per_warp * self.config.num_compute_warps → rAccO&#91;j&#93; += gAccO&#91;i, element_idx&#93; * smem_lse_scale&#91;i&#93;</code> <br> <code>j ∈ cutlass.range_constexpr(elements_per_thread) → tidx + j * self.schedule.threads_per_warp * self.config.num_compute_warps → mO&#91;blk_coord&#91;0&#93;, element_idx, blk_coord&#91;1&#93;, blk_coord&#91;2&#93;&#93; = rO&#91;j&#93;</code> |
| <a id="decision-2087fa40ea18"></a><code>BlackwellMultiLatentAttentionForwardFP8.reduction_kernel · element_idx</code> | <code>i ∈ range(local_split_kv) ∧ j ∈ cutlass.range_constexpr(elements_per_thread) → tidx + j * self.schedule.threads_per_warp * self.config.num_compute_warps → rAccO&#91;j&#93; += gAccO&#91;i, element_idx&#93; * smem_lse_scale&#91;i&#93;</code> <br> <code>j ∈ cutlass.range_constexpr(elements_per_thread) → tidx + j * self.schedule.threads_per_warp * self.config.num_compute_warps → mO&#91;blk_coord&#91;0&#93;, element_idx, blk_coord&#91;1&#93;, blk_coord&#91;2&#93;&#93; = rO&#91;j&#93;</code> |
| <a id="decision-6873ea235241"></a><code>FFPAAttnBwdDKDVSm90SplitD.__init__ · self.AtomLayoutMSdP</code> | <code>1</code> |
| <a id="decision-427cc2f5a939"></a><code>FFPAAttnBwdDKDVSm90SplitD.__init__ · self.AtomLayoutNdKV</code> | <code>1</code> |
| <a id="decision-7ef6f3cfee8e"></a><code>FFPAAttnBwdDKDVSm90SplitD.__init__ · self.mma_dkv_is_rs</code> | <code>False</code> |
| <a id="decision-428c0da7642e"></a><code>FFPAAttnBwdDKDVSm90SplitD.__init__ · self.num_wg_mma_dKV</code> | <code>1</code> |
| <a id="decision-0381838aec29"></a><code>FFPAAttnBwdDKDVSm90SplitD._get_tiled_mma · atom_layout_dKV</code> | <code>(self.AtomLayoutNdKV, self.num_wg_mma // self.AtomLayoutNdKV, 1) → tiler_mn_dV = (self.tile_n // atom_layout_dKV&#91;0&#93;, self.d_chunk // atom_layout_dKV&#91;1&#93;)</code> |
| <a id="decision-c5c80d12a59e"></a><code>FFPAAttnBwdDKDVSm90SplitDD384.__init__ · self.AtomLayoutMSdP</code> | <code>1</code> |
| <a id="decision-c11daa8f8db9"></a><code>FFPAAttnBwdDKDVSm90SplitDD384.__init__ · self.AtomLayoutNdKV</code> | <code>1</code> |
| <a id="decision-2e51f457b889"></a><code>FFPAAttnBwdDKDVSm90SplitDD384.__init__ · self.mma_dkv_is_rs</code> | <code>False</code> |
| <a id="decision-61dcc48deb47"></a><code>FFPAAttnBwdDKDVSm90SplitDD384.__init__ · self.num_wg_mma_dKV</code> | <code>1</code> |
| <a id="decision-7a3e7b3b7e75"></a><code>FFPAAttnBwdDKDVSm90SplitDD384._get_tiled_mma · atom_layout_dKV</code> | <code>(self.AtomLayoutNdKV, self.num_wg_mma // self.AtomLayoutNdKV, 1) → tiler_mn_dV = (self.tile_n // atom_layout_dKV&#91;0&#93;, self.d_chunk // atom_layout_dKV&#91;1&#93;)</code> |
| <a id="decision-85d907ef43ed"></a><code>FFPAAttnBwdDQSm90SplitD.__init__ · self.AtomLayoutMSdP</code> | <code>1</code> |
| <a id="decision-c19685e24e2e"></a><code>FFPAAttnBwdDQSm90SplitD.__init__ · self.AtomLayoutMdQ</code> | <code>1</code> |
| <a id="decision-770163783b39"></a><code>FFPAAttnBwdDQSm90SplitDD384.__init__ · self.AtomLayoutMSdP</code> | <code>1</code> |
| <a id="decision-5d233e192c02"></a><code>FFPAAttnBwdDQSm90SplitDD384.__init__ · self.AtomLayoutMdQ</code> | <code>1</code> |
| <a id="decision-52f77497c15c"></a><code>FFPAAttnFwdSm90SplitD.__call__ · KV_layout_transpose</code> | <code>&#91;1, 3, 2, 0&#93; if const_expr(mCuSeqlensK is None) else &#91;0, 2, 1&#93; → const_expr(mCuSeqlensK is None) / &#91;1, 3, 2, 0&#93; / &#91;0, 2, 1&#93; / mK, mV = &#91;layout_utils.select(t, KV_layout_transpose) for t in (mK, mV)&#93;</code> |
| <a id="decision-36ccd990e169"></a><code>FlashAttentionBackwardSm100.__call__ · KV_layout_transpose</code> | <code>&#91;1, 3, 2, 0&#93; if const_expr(mCuSeqlensK is None) else &#91;0, 2, 1&#93; → const_expr(mCuSeqlensK is None) / &#91;1, 3, 2, 0&#93; / &#91;0, 2, 1&#93; / mK, mV = &#91;layout_utils.select(t, mode=KV_layout_transpose) for t in (mK, mV)&#93;</code> |
| <a id="decision-02d01af09576"></a><code>FlashAttentionBackwardSm100.__call__ · layout_dKV_transpose</code> | <code>¬(const_expr(not self.dKV_postprocess)) → &#91;2, 1, 0&#93; if const_expr(mCuSeqlensK is None) else &#91;1, 0&#93; → const_expr(mCuSeqlensK is None) / &#91;2, 1, 0&#93; / &#91;1, 0&#93; / mdK, mdV = &#91;layout_utils.select(t, mode=layout_dKV_transpose) for t in (mdK, mdV)&#93;</code> |
| <a id="decision-279ba7d7d80e"></a><code>FlashAttentionBackwardSm100._setup_attributes · self.sdKVaccum_stage</code> | <code>2</code> |
| <a id="decision-9d0c7ac4300d"></a><code>FlashAttentionBackwardSm100.apply_score_mod · cluster_n_block</code> | <code>n_block // self.cta_group_size → cS = cute.domain_offset((cluster_n_block * cluster_tile_n, m_block * self.tile_m), cS)</code> |
| <a id="decision-8ba62c3c6e39"></a><code>FlashAttentionBackwardSm100.apply_score_mod · cluster_tile_n</code> | <code>self.tile_n * self.cta_group_size → cS = cute.make_identity_tensor((cluster_tile_n, self.tile_m))</code> |
| <a id="decision-e218824c7b82"></a><code>FlashAttentionBackwardSm80._get_tiled_mma · AtomLayoutSdP</code> | <code>(self.AtomLayoutMSdP, num_mma_warps // self.AtomLayoutMSdP, 1) if cutlass.const_expr(not self.SdP_swapAB) else (num_mma_warps // self.AtomLayoutMSdP, self.AtomLayoutMSdP, 1) → cutlass.const_expr(not self.SdP_swapAB) / (self.AtomLayoutMSdP, num_mma_warps // self.AtomLayoutMSdP, 1) / (num_mma_warps // self.AtomLayoutMSdP, self.AtomLayoutMSdP, 1) / tiled_mma_sdp = cute.make_tiled_mma(warp.MmaF16BF16Op(self.dtype, cutlass.Float32, (16, 8, 16)), AtomLayoutSdP, permutation_mnk=(A</code> |
| <a id="decision-09aab341a370"></a><code>FlashAttentionBackwardSm80._get_tiled_mma · AtomLayoutdKV</code> | <code>(self.AtomLayoutNdKV, num_mma_warps // self.AtomLayoutNdKV, 1) if cutlass.const_expr(not self.dKV_swapAB) else (num_mma_warps // self.AtomLayoutNdKV, self.AtomLayoutNdKV, 1) → cutlass.const_expr(not self.dKV_swapAB) / (self.AtomLayoutNdKV, num_mma_warps // self.AtomLayoutNdKV, 1) / (num_mma_warps // self.AtomLayoutNdKV, self.AtomLayoutNdKV, 1) / tiled_mma_dkv = cute.make_tiled_mma(warp.MmaF16BF16Op(self.dtype, cutlass.Float32, (16, 8, 16)), AtomLayoutdKV, permutation_mnk=(A</code> |
| <a id="decision-e01fad683454"></a><code>FlashAttentionBackwardSm80._get_tiled_mma · AtomLayoutdQ</code> | <code>(self.AtomLayoutMdQ, num_mma_warps // self.AtomLayoutMdQ, 1) if cutlass.const_expr(not self.dQ_swapAB) else (num_mma_warps // self.AtomLayoutMdQ, self.AtomLayoutMdQ, 1) → cutlass.const_expr(not self.dQ_swapAB) / (self.AtomLayoutMdQ, num_mma_warps // self.AtomLayoutMdQ, 1) / (num_mma_warps // self.AtomLayoutMdQ, self.AtomLayoutMdQ, 1) / tiled_mma_dq = cute.make_tiled_mma(warp.MmaF16BF16Op(self.dtype, cutlass.Float32, (16, 8, 16)), AtomLayoutdQ, permutation_mnk=(Ato</code> |
| <a id="decision-8febda389631"></a><code>FlashAttentionBackwardSm80.kernel · blkV_shape</code> | <code>work_tile.is_valid_tile → (self.n_block_size, self.head_dim_v_padded) → gV = cute.local_tile(mV_cur, blkV_shape, (n_block, 0))</code> |
| <a id="decision-49630af629a2"></a><code>FlashAttentionBackwardSm90._get_tiled_mma · atom_layout_dKV</code> | <code>(self.AtomLayoutNdKV, self.num_wg_mma // self.AtomLayoutNdKV, 1) → tiler_mn_dK = (self.tile_n // atom_layout_dKV&#91;0&#93;, self.tile_hdim // atom_layout_dKV&#91;1&#93;)</code> |
| <a id="decision-7773eb3e3dca"></a><code>FlashAttentionBackwardSm90.epilogue_dKV · sdKaccum_shape0</code> | <code>¬(const_expr(self.qhead_per_kvhead == 1)) → self.tile_n * self.tile_hdim // self.num_wg_mma → sdKaccum_layout = cute.make_layout((sdKaccum_shape0, self.num_wg_mma))</code> |
| <a id="decision-c574818025da"></a><code>FlashAttentionBackwardSm90.epilogue_dKV · sdVaccum_shape0</code> | <code>¬(const_expr(self.qhead_per_kvhead == 1)) → self.tile_n * self.tile_hdimv // self.num_wg_mma → sdVaccum_layout = cute.make_layout((sdVaccum_shape0, self.num_wg_mma))</code> |
| <a id="decision-0bc85c90985d"></a><code>FlashAttentionForwardSm100.__call__ · KV_layout_transpose</code> | <code>&#91;1, 3, 2, 0&#93; if const_expr(mCuSeqlensK is None) else &#91;0, 2, 1&#93; → const_expr(mCuSeqlensK is None) / &#91;1, 3, 2, 0&#93; / &#91;0, 2, 1&#93; / mK, mV = &#91;cute.make_tensor(t.iterator, cute.select(t.layout, mode=KV_layout_transpose)) for t in (mK, mV)&#93;</code> |
| <a id="decision-ecd8730ce457"></a><code>FlashAttentionForwardSm100._setup_attributes · kv_stage</code> | <code>(224 * 1024 - smem_size_q_o) // smem_size_kv_per_stage → self.head_dim_padded == 192 and self.head_dim_v_padded == 128 and (kv_stage == 2)</code> <br> <code>self.head_dim_padded == 192 and self.head_dim_v_padded == 128 and (kv_stage == 2) → 3 → self.kv_stage = kv_stage</code> |
| <a id="decision-3c15d0d2c86c"></a><code>FlashAttentionForwardSm100._setup_attributes · smem_size_kv_per_stage</code> | <code>max(smem_size_k_per_stage, smem_size_v_per_stage) // self.cta_group_size → kv_stage = (224 * 1024 - smem_size_q_o) // smem_size_kv_per_stage</code> <br> <code>max(smem_size_k_per_stage, smem_size_v_per_stage) // self.cta_group_size → kv_stage = min((224 * 1024 - smem_size_q_o) // smem_size_kv_per_stage, 32)</code> |
| <a id="decision-f240ac017f0c"></a><code>FlashAttentionForwardSm100.load_KV · (stage, phase)</code> | <code>(producer_state.index, producer_state.phase) → stage == 0</code> |
| <a id="decision-2af1ff246d7d"></a><code>FlashAttentionForwardSm100Simple.__call__ · KV_layout_transpose</code> | <code>&#91;1, 3, 2, 0&#93; → mK, mV = &#91;cute.make_tensor(t.iterator, cute.select(t.layout, mode=KV_layout_transpose)) for t in (mK, mV)&#93;</code> |
| <a id="decision-03ea1237d97f"></a><code>FlashAttentionForwardSm100Simple._setup_attributes · kv_stage</code> | <code>(224 * 1024 - smem_size_q_o) // smem_size_kv_per_stage → self.kv_stage = kv_stage</code> <br> <code>(224 * 1024 - smem_size_q_o) // smem_size_kv_per_stage → self.kv_stage = kv_stage - 3</code> |
| <a id="decision-7aba9dd7a37b"></a><code>FlashAttentionForwardSm100Simple._setup_attributes · self.kv_stage</code> | <code>kv_stage - 3</code> |
| <a id="decision-dfee79bcaaf7"></a><code>FlashAttentionForwardSm100Simple._setup_attributes · smem_size_kv_per_stage</code> | <code>max(smem_size_k_per_stage, smem_size_v_per_stage) // self.cta_group_size → kv_stage = (224 * 1024 - smem_size_q_o) // smem_size_kv_per_stage</code> |
| <a id="decision-89aef356a15a"></a><code>FlashAttentionForwardSm100Simple.load_KV · (stage, phase)</code> | <code>(producer_state.index, producer_state.phase) → tXsX_cur = tXsX&#91;None, stage&#93;</code> |
| <a id="decision-29945149108c"></a><code>FlashAttentionForwardSm80.__call__ · KV_layout_transpose</code> | <code>&#91;1, 3, 2, 0&#93; if const_expr(mCuSeqlensK is None) else &#91;0, 2, 1&#93; → const_expr(mCuSeqlensK is None) / &#91;1, 3, 2, 0&#93; / &#91;0, 2, 1&#93; / mK, mV = &#91;cute.make_tensor(t.iterator, cute.select(t.layout, mode=KV_layout_transpose)) for t in (mK, mV)&#93;</code> |
| <a id="decision-05a0d0024394"></a><code>FlashAttentionForwardSm80.kernel · blkV_shape</code> | <code>(self.tile_n, self.tile_hdimv) → gV = cute.local_tile(mV_cur, blkV_shape, (None, 0))</code> |
| <a id="decision-0876d9ae05cf"></a><code>FlashAttentionForwardSm90.__call__ · KV_layout_transpose</code> | <code>&#91;1, 3, 2, 0&#93; if const_expr(mCuSeqlensK is None) else &#91;0, 2, 1&#93; → const_expr(mCuSeqlensK is None) / &#91;1, 3, 2, 0&#93; / &#91;0, 2, 1&#93; / mK, mV = &#91;layout_utils.select(t, KV_layout_transpose) for t in (mK, mV)&#93;</code> |
| <a id="decision-d90d45f0a0ca"></a><code>FlashAttentionMLAForwardSm100.__call__ · KV_layout_transpose</code> | <code>&#91;1, 3, 2, 0&#93; if const_expr(mCuSeqlensK is None) else &#91;0, 2, 1&#93; → const_expr(mCuSeqlensK is None) / &#91;1, 3, 2, 0&#93; / &#91;0, 2, 1&#93; / mK, mV = &#91;cute.make_tensor(mX.iterator, cute.select(mX.layout, mode=KV_layout_transpose)) if mX is not None else None for mX in (m</code> |
| <a id="decision-04aa01247891"></a><code>FlashAttentionMLAForwardSm100.__call__ · LSE_layout_transpose</code> | <code>&#91;1, 2, 0&#93; if const_expr(mCuSeqlensQ is None) else &#91;0, 1&#93; → const_expr(mCuSeqlensQ is None) / &#91;1, 2, 0&#93; / &#91;0, 1&#93; / mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, mode=LSE_layout_transpose)) if mLSE is not None else None</code> |
| <a id="decision-9640c062b6fa"></a><code>FlashAttentionMLAForwardSm100.__call__ · QO_layout_transpose</code> | <code>&#91;1, 3, 2, 0&#93; if const_expr(mCuSeqlensQ is None) else &#91;0, 2, 1&#93; → const_expr(mCuSeqlensQ is None) / &#91;1, 3, 2, 0&#93; / &#91;0, 2, 1&#93; / mQ, mQv, mO, mP = &#91;cute.make_tensor(mX.iterator, cute.select(mX.layout, mode=QO_layout_transpose)) if mX is not None else None for</code> |
| <a id="decision-6ed4ec4bf61a"></a><code>FlashAttentionMLAForwardSm100.__call__ · V_layout_transpose</code> | <code>&#91;1, 0, 2, 3&#93; if const_expr(mCuSeqlensK is None) else &#91;1, 0, 2&#93; → const_expr(mCuSeqlensK is None) / &#91;1, 0, 2, 3&#93; / &#91;1, 0, 2&#93; / mVt = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=V_layout_transpose))</code> |
| <a id="decision-240f63a5cd40"></a><code>FlashAttentionMLAForwardSm100.__call__ · make_tiled_tma_atom_fn</code> | <code>partial(make_packgqa_tiled_tma_atom, qhead_per_kvhead=self.qhead_per_kvhead, head_idx=2) if const_expr(self.ragged_tma_O) else cpasync.make_tiled_tma_atom → const_expr(self.ragged_tma_O) / partial(make_packgqa_tiled_tma_atom, qhead_per_kvhead=self.qhead_per_kvhead, head_idx=2) / cpasync.make_tiled_tma_atom / tma_atom_P, tma_tensor_P = make_tiled_tma_atom_fn(tma_store_op, mP_tma, cute.select(sP_layout_out, mode=&#91;0, 1&#93;), self.tile_P)</code> |
| <a id="decision-f670a5f69a49"></a><code>FlashAttentionMLAForwardSm100.__call__ · rowmax_layout_transpose</code> | <code>&#91;1, 2, 3, 0&#93; if const_expr(mCuSeqlensQ is None) else &#91;0, 1, 2&#93; → const_expr(mCuSeqlensQ is None) / &#91;1, 2, 3, 0&#93; / &#91;0, 1, 2&#93; / mRowMax = cute.make_tensor(mRowMax.iterator, cute.select(mRowMax.layout, mode=rowmax_layout_transpose))</code> |
| <a id="decision-385d9c2c271e"></a><code>FlashAttentionMLAForwardSm100.__call__ · self.dtype_K</code> | <code>mK.element_type if self.has_qk else cutlass.BFloat16 → self.has_qk / mK.element_type / cutlass.BFloat16 / _smem_layout_specs = &#91;('sQ_layout', sm100_utils.make_smem_layout_a, tiled_mma_QK, self.mma_tiler_QK, self.dtype_Q, self.num_stages</code> |
| <a id="decision-a8c9de935be6"></a><code>FlashAttentionMLAForwardSm100.__call__ · self.dtype_Q</code> | <code>mQ.element_type if self.has_qk else cutlass.BFloat16 → self.has_qk / mQ.element_type / cutlass.BFloat16 / _mma_specs = &#91;('tiled_mma_QK', self.dtype_Q, self.major_mode_Q, self.major_mode_K, self.mma_tiler_QK, self.operand_source_Q), ('ti</code> |
| <a id="decision-57ac4dcfa64c"></a><code>FlashAttentionMLAForwardSm100.__call__ · softmax_scale_log2</code> | <code>softmax_scale * LOG2_E → self.kernel(tma_tensor_Q, tma_tensor_Qv, tma_tensor_K if self.use_tma_KV else mK, tma_tensor_V if self.use_tma_KV else mV, tma_ten</code> |
| <a id="decision-a7dd7d9d7953"></a><code>FlashAttentionMLAForwardSm100.__call__ · topk_layout_transpose</code> | <code>&#91;2, 1, 0&#93; if const_expr(mCuSeqlensQ is None) else &#91;1, 0&#93; → const_expr(mCuSeqlensQ is None) / &#91;2, 1, 0&#93; / &#91;1, 0&#93; / mIndexTopk = cute.make_tensor(mIndexTopk.iterator, cute.select(mIndexTopk.layout, mode=topk_layout_transpose)) if mIndexTopk is no</code> |
| <a id="decision-8c2c198c0fca"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.clc_scheduler_warp_id</code> | <code>10 → self.empty_warp_ids = tuple((w for w, active in &#91;(self.relay_warp_id, not use_cpasync_load_KV), (self.clc_scheduler_warp_id, not s</code> |
| <a id="decision-b7edda851ce8"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.cluster_shape_mn</code> | <code>(2, 1)</code> |
| <a id="decision-8de4b1a5d224"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.cluster_shape_mnk</code> | <code>(2, 1, 1)</code> |
| <a id="decision-c2aa872866f3"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.cluster_tile_m</code> | <code>self.cta_group_size * self.cta_tile_m → assert pack_gqa is False or self.cluster_tile_m % qhead_per_kvhead == 0 or qhead_per_kvhead % self.cluster_tile_m == 0</code> |
| <a id="decision-4e0bf89c3d0e"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.cpasync_load_warp_indices</code> | <code>(12, 13, 14, 15)</code> |
| <a id="decision-33d61e6a197c"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.cta_tile_m</code> | <code>64 → self.cluster_tile_m = self.cta_group_size * self.cta_tile_m</code> |
| <a id="decision-f3d677902b4a"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.epi_tile</code> | <code>(self.cta_tile_m, self.hdimv // self.num_hdimv_splits)</code> |
| <a id="decision-75ac5d39c072"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.epilogue_warp_indices</code> | <code>(4, 5, 6, 7)</code> |
| <a id="decision-11a770a2843d"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.load_warp_id</code> | <code>8</code> |
| <a id="decision-b0d3d8b4ef89"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.mma_tiler_PVt</code> | <code>(self.cluster_tile_m, self.hdimv // self.num_hdimv_splits, self.tile_n)</code> |
| <a id="decision-f95208f257cb"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.mma_tiler_QK</code> | <code>(self.cluster_tile_m, self.tile_n, self.hdim)</code> |
| <a id="decision-dc0223a964ed"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.mma_tiler_QvV</code> | <code>(self.cluster_tile_m, self.tile_n, self.hdimv // self.num_hdimv_splits)</code> |
| <a id="decision-9b8c1a4d5f76"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.mma_warp_id</code> | <code>9</code> |
| <a id="decision-f6c617f48778"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_cpasync_load_threads</code> | <code>128 if use_cpasync_load_KV else 0 → use_cpasync_load_KV / 128 / 0 / self.num_threads = self.num_softmax_threads + self.num_epilogue_threads + self.num_load_threads + self.num_mma_threads + self.num_</code> |
| <a id="decision-f0fa10580c66"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_empty_threads</code> | <code>32 if use_cpasync_load_KV else 64 → use_cpasync_load_KV / 32 / 64 / self.num_threads = self.num_softmax_threads + self.num_epilogue_threads + self.num_load_threads + self.num_mma_threads + self.num_</code> |
| <a id="decision-fb330de58e45"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_epilogue_threads</code> | <code>128 → self.num_threads = self.num_softmax_threads + self.num_epilogue_threads + self.num_load_threads + self.num_mma_threads + self.num_</code> |
| <a id="decision-d1e0556ea707"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_load_threads</code> | <code>32 → self.num_threads = self.num_softmax_threads + self.num_epilogue_threads + self.num_load_threads + self.num_mma_threads + self.num_</code> |
| <a id="decision-12263f85cba3"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_mma_threads</code> | <code>32 → self.num_threads = self.num_softmax_threads + self.num_epilogue_threads + self.num_load_threads + self.num_mma_threads + self.num_</code> |
| <a id="decision-eeb89d814e7e"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_regs_cpasync</code> | <code>self.num_warps == 16 → 80 if self.use_cpasync_load_KV else 0 → self.use_cpasync_load_KV / 80 / 0</code> <br> <code>¬(self.num_warps == 16) → 0 → assert self.num_regs_mma + self.num_regs_softmax + self.num_regs_epilogue + self.num_regs_cpasync &lt;= self.num_regs_total</code> |
| <a id="decision-dc298a88a470"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_regs_epilogue</code> | <code>self.num_warps == 16 → 128</code> <br> <code>¬(self.num_warps == 16) → 168 - 40 → assert self.num_regs_mma + self.num_regs_softmax + self.num_regs_epilogue + self.num_regs_cpasync &lt;= self.num_regs_total</code> |
| <a id="decision-6d3791e64eb3"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_regs_mma</code> | <code>self.num_warps == 16 → 112</code> <br> <code>¬(self.num_warps == 16) → 168 - 40 → assert self.num_regs_mma + self.num_regs_softmax + self.num_regs_epilogue + self.num_regs_cpasync &lt;= self.num_regs_total</code> |
| <a id="decision-46f5a6c51cfd"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_regs_per_thread</code> | <code>168 if self.num_warps == 12 else 128 → self.num_warps == 12 / 168 / 128</code> |
| <a id="decision-f117e5e2b237"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_relay_threads</code> | <code>32 if use_cpasync_load_KV else 0 → use_cpasync_load_KV / 32 / 0 / self.num_threads = self.num_softmax_threads + self.num_epilogue_threads + self.num_load_threads + self.num_mma_threads + self.num_</code> |
| <a id="decision-397274f07e0e"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_softmax_threads</code> | <code>128 → self.num_threads = self.num_softmax_threads + self.num_epilogue_threads + self.num_load_threads + self.num_mma_threads + self.num_</code> |
| <a id="decision-88e5d605a302"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_stages_K</code> | <code>1</code> |
| <a id="decision-f698ff3304da"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_stages_Oi</code> | <code>1</code> |
| <a id="decision-6918798a2f46"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_stages_P</code> | <code>1</code> |
| <a id="decision-6ec5661ad91f"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_stages_Q</code> | <code>1</code> |
| <a id="decision-07bd016ee51c"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_stages_Qv</code> | <code>2</code> |
| <a id="decision-a154a41998c1"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_stages_S</code> | <code>2 → assert self.num_stages_S == 2, 'mainloops expect 2 stages for S'</code> |
| <a id="decision-50f7403432f8"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_stages_V</code> | <code>4</code> |
| <a id="decision-daacb1fba083"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_stages_bitmask</code> | <code>2</code> |
| <a id="decision-a739f70d252a"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_stages_sm_stats</code> | <code>2</code> |
| <a id="decision-534a96480397"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_threads</code> | <code>self.num_softmax_threads + self.num_epilogue_threads + self.num_load_threads + self.num_mma_threads + self.num_empty_threads + self.num_relay_threads + self.num_cpasync_load_threads → self.num_warps = self.num_threads // 32</code> |
| <a id="decision-2c579c4b85df"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.num_warps</code> | <code>self.num_threads // 32 → assert self.num_warps == 12 or self.num_warps == 16</code> |
| <a id="decision-452f154730bd"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.relay_warp_id</code> | <code>11 → self.empty_warp_ids = tuple((w for w, active in &#91;(self.relay_warp_id, not use_cpasync_load_KV), (self.clc_scheduler_warp_id, not s</code> |
| <a id="decision-ff4677425c38"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.sched_stages</code> | <code>1</code> |
| <a id="decision-843b1a72cb10"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.softmax_warp_indices</code> | <code>(0, 1, 2, 3)</code> |
| <a id="decision-4324d8287bbc"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.tile_P</code> | <code>(self.cta_tile_m, self.tile_n)</code> |
| <a id="decision-b27819a1bc7f"></a><code>FlashAttentionMLAForwardSm100.__init__ · self.tile_n</code> | <code>128 → assert self.topk_length % self.tile_n == 0 or not self.is_topk_gather</code> |
| <a id="decision-a120c61e4be4"></a><code>FlashAttentionMLAForwardSm100._get_shared_storage_cls · self.sched_stages</code> | <code>1 → clc_response_size = self.sched_stages * 4 if self.use_clc_scheduler else 0</code> |
| <a id="decision-cff29c31ca07"></a><code>FlashAttentionMLAForwardSm100.correction_loop · cta_m_block</code> | <code>while work_tile.is_valid_tile → cluster_m_block * self.cta_group_size + cta_rank_in_cluster → gO = cute.local_tile(mO_cur, (self.cta_tile_m, self.hdimv // self.num_hdimv_splits), (cta_m_block, None))</code> |
| <a id="decision-4b0e08f59150"></a><code>FlashAttentionMLAForwardSm100.correction_loop · num_n_blocks</code> | <code>while work_tile.is_valid_tile → n_block_max - n_block_min → cutlass.range(num_n_blocks - 1, unroll=1)</code> |
| <a id="decision-829d44371586"></a><code>FlashAttentionMLAForwardSm100.correction_loop · warp_idx</code> | <code>cute.arch.make_warp_uniform(cute.arch.warp_idx()) % (self.num_epilogue_threads // 32) → leader_warp = warp_idx == 0</code> |
| <a id="decision-bd69ee33f640"></a><code>FlashAttentionMLAForwardSm100.cpasync_paged_load_KV · cta_tile_n</code> | <code>self.tile_n if const_expr(transpose) else self.tile_n // self.cta_group_size → const_expr(transpose) / self.tile_n / self.tile_n // self.cta_group_size / sX_nd_layout = cute.make_ordered_layout((cta_tile_n, head_dim), order=order)</code> |
| <a id="decision-845394b80f92"></a><code>FlashAttentionMLAForwardSm100.kernel · mma_tile_coord_v</code> | <code>cta_rank_in_cluster % cute.size(tiled_mma_QvV.thr_id.shape) → is_leader_cta = mma_tile_coord_v == 0</code> |
| <a id="decision-bfd364ce8f08"></a><code>FlashAttentionMLAForwardSm100.kernel · num_clc_consumer_warps</code> | <code>const_expr(self.use_clc_scheduler) → num_clc_consumer_warps_per_cta * self.cta_group_size → clc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, cute.arch.WARP_SIZE * num_clc_consumer_warps)</code> |
| <a id="decision-17ec6bf8bd4f"></a><code>FlashAttentionMLAForwardSm100.kernel · num_clc_consumer_warps_per_cta</code> | <code>const_expr(self.use_clc_scheduler) → self.num_threads // cute.arch.WARP_SIZE → num_clc_consumer_warps = num_clc_consumer_warps_per_cta * self.cta_group_size</code> |
| <a id="decision-cd22bd9bc506"></a><code>FlashAttentionMLAForwardSm100.load · n_block</code> | <code>while work_tile.is_valid_tile ∧ const_expr(self.use_tma_KV) ∧ n_block_group ∈ cutlass.range(num_n_block_groups - 1, unroll=1) ∧ stage ∈ cutlass.range_constexpr(self.num_stages_S) → n_block_max - 1 - n_block_group * self.num_stages_S - stage → block_next = self._get_block_idx(n_block - 1, mPageTable_cur)</code> |
| <a id="decision-50c3b5879d9b"></a><code>FlashAttentionMLAForwardSm100.load · n_block</code> | <code>while work_tile.is_valid_tile ∧ const_expr(self.use_tma_KV) ∧ stage ∈ cutlass.range(num_final_n_blocks, unroll_full=True) → num_final_n_blocks - 1 - stage → block = self._get_block_idx(n_block, mPageTable_cur)</code> |
| <a id="decision-f167bfcee1d7"></a><code>FlashAttentionMLAForwardSm100.load · n_block_first</code> | <code>while work_tile.is_valid_tile ∧ const_expr(self.use_tma_KV) → n_block_max - 1 if n_block_max &gt; 0 else 0 → n_block_max &gt; 0 / n_block_max - 1 / 0 / block = self._get_block_idx(n_block_first, mPageTable_cur)</code> |
| <a id="decision-0fb95ad4b55a"></a><code>FlashAttentionMLAForwardSm100.load · num_final_n_blocks</code> | <code>while work_tile.is_valid_tile ∧ const_expr(self.use_tma_KV) → self.num_stages_S if even_n_blocks else self.num_stages_S - 1 → even_n_blocks / self.num_stages_S / self.num_stages_S - 1 / cutlass.range(num_final_n_blocks, unroll_full=True)</code> |
| <a id="decision-0f69de7dc1c7"></a><code>FlashAttentionMLAForwardSm100.load · num_n_blocks</code> | <code>while work_tile.is_valid_tile → n_block_max - n_block_min → even_n_blocks = num_n_blocks % 2 == 0 and num_n_blocks &gt; 0</code> |
| <a id="decision-f51be1ba8620"></a><code>FlashAttentionMLAForwardSm100.load_cpasync · n_block</code> | <code>while work_tile.is_valid_tile ∧ const_expr(self.is_topk_gather) → n_block_max - 1 → cpasync_gather_kv_manager.load_index_topk(n_block, transpose=False)</code> <br> <code>while work_tile.is_valid_tile ∧ ¬(const_expr(self.is_topk_gather)) ∧ n_block_idx ∈ cutlass.range(num_n_blocks - 1, unroll=2) → n_block_first - n_block_idx → paged_kv_K.load_page_table(n_block - 1)</code> |
| <a id="decision-c4f67030b2a6"></a><code>FlashAttentionMLAForwardSm100.load_cpasync · n_block_first</code> | <code>while work_tile.is_valid_tile ∧ ¬(const_expr(self.is_topk_gather)) → n_block_max - 1 → n_block = n_block_first</code> |
| <a id="decision-f73d9d33271c"></a><code>FlashAttentionMLAForwardSm100.load_cpasync · num_n_blocks</code> | <code>while work_tile.is_valid_tile → n_block_max - n_block_min → cutlass.range(num_n_blocks - 1, unroll=2)</code> |
| <a id="decision-b0596271c124"></a><code>FlashAttentionMLAForwardSm100.load_cpasync · safe_n_block_first</code> | <code>while work_tile.is_valid_tile ∧ ¬(const_expr(self.is_topk_gather)) → n_block_first if num_n_blocks &gt; 0 else 0 → num_n_blocks &gt; 0 / n_block_first / 0 / paged_kv_K.load_page_table(safe_n_block_first)</code> |
| <a id="decision-9364bb95c1dd"></a><code>FlashAttentionMLAForwardSm100.load_cpasync · warp_idx</code> | <code>cute.arch.make_warp_uniform(cute.arch.warp_idx()) % (self.num_cpasync_load_threads // 32) → cpasync_gather_kv_manager = CpasyncGatherKVManager.create(mIndexTopk_cur, cta_rank_in_cluster, tidx, warp_idx, self.topk_length, s</code> |
| <a id="decision-53b457f6cf63"></a><code>FlashAttentionMLAForwardSm100.mma · n_block</code> | <code>while work_tile.is_valid_tile ∧ is_leader_cta ∧ stage ∈ cutlass.range_constexpr(self.num_stages_S) → num_final_n_blocks - 1 - stage → n_block &gt; 0</code> |
| <a id="decision-f97a46d270cf"></a><code>FlashAttentionMLAForwardSm100.mma · num_final_n_blocks</code> | <code>while work_tile.is_valid_tile ∧ is_leader_cta → self.num_stages_S if even_n_blocks else self.num_stages_S - 1 → even_n_blocks / self.num_stages_S / self.num_stages_S - 1 / n_block = num_final_n_blocks - 1 - stage</code> |
| <a id="decision-536d1bed12dd"></a><code>FlashAttentionMLAForwardSm100.mma · num_n_blocks</code> | <code>while work_tile.is_valid_tile → n_block_max - n_block_min → even_n_blocks = num_n_blocks % 2 == 0 and num_n_blocks &gt; 0</code> |
| <a id="decision-c0d6940371dd"></a><code>FlashAttentionMLAForwardSm100.relay · num_n_blocks</code> | <code>while work_tile.is_valid_tile → n_block_max - n_block_min → cutlass.range(num_n_blocks - 1, unroll=2)</code> |
| <a id="decision-18d5ad9e8c7d"></a><code>FlashAttentionMLAForwardSm100.softmax_loop · cta_m_block</code> | <code>while work_tile.is_valid_tile → cluster_m_block * self.cta_group_size + cta_rank_in_cluster → gRowMax = cute.local_tile(mRowMax_cur, (self.cta_tile_m,), (cta_m_block, None))</code> |
| <a id="decision-6a9e0513cf0e"></a><code>FlashAttentionMLAForwardSm100.softmax_loop · n_block</code> | <code>while work_tile.is_valid_tile → n_block_max - 1 → consumer_state_S, producer_state_P, producer_state_sm_stats, consumer_state_bitmask = softmax_step_fn(consumer_state_S, producer_s</code> |
| <a id="decision-7832f6b476e0"></a><code>FlashAttentionMLAForwardSm100.softmax_loop · num_masked_n_blocks</code> | <code>while work_tile.is_valid_tile ∧ const_expr((self.is_causal or self.is_local) and (not self.is_topk_gather)) → n_block_max - 1 - n_block_min_causal_local_mask → num_masked_n_block_groups = min(num_n_block_groups - 1, cute.ceil_div(num_masked_n_blocks, self.num_stages_S))</code> |
| <a id="decision-7b4d67b5738f"></a><code>FlashAttentionMLAForwardSm100.softmax_loop · num_n_blocks</code> | <code>while work_tile.is_valid_tile → n_block_max - n_block_min → even_n_blocks = num_n_blocks % 2 == 0 and num_n_blocks &gt; 0</code> |
| <a id="decision-c059427d9999"></a><code>FlashAttentionMLAForwardSm100.softmax_loop · warp_idx</code> | <code>cute.arch.make_warp_uniform(cute.arch.warp_idx()) % (self.num_softmax_threads // 32) → softmax_step_fn = partial(self.softmax_step, softmax, sRowMax, sScale, sBitmask, tStS_t2r_staged, tSrS_t2r, sP_smem_view, tmem_loa</code> |
| <a id="decision-255f8fd4c3ab"></a><code>FlashAttentionSparseMLABackwardSm100.__call__ · KV_layout_transpose</code> | <code>&#91;1, 3, 2, 0&#93; if const_expr(mCuSeqlensK is None) else &#91;0, 2, 1&#93; → const_expr(mCuSeqlensK is None) / &#91;1, 3, 2, 0&#93; / &#91;0, 2, 1&#93; / mV, mdV = &#91;cute.make_tensor(mX.iterator, cute.select(mX.layout, mode=KV_layout_transpose)) if mX is not None else None for mX in (</code> |
| <a id="decision-6694f2b80d03"></a><code>FlashAttentionSparseMLABackwardSm100.__call__ · QO_layout_transpose</code> | <code>&#91;1, 3, 2, 0&#93; if const_expr(mCuSeqlensQ is None) else &#91;0, 2, 1&#93; → const_expr(mCuSeqlensQ is None) / &#91;1, 3, 2, 0&#93; / &#91;0, 2, 1&#93; / mQv, mdO, mP, mdS = &#91;cute.make_tensor(mX.iterator, cute.select(mX.layout, mode=QO_layout_transpose)) if mX is not None else None f</code> |
| <a id="decision-65c4fa57f7c7"></a><code>FlashAttentionSparseMLABackwardSm100.__call__ · ScaleP_layout_transpose</code> | <code>&#91;1, 2, 3, 0&#93; if const_expr(mCuSeqlensQ is None) else &#91;0, 1, 2&#93; → const_expr(mCuSeqlensQ is None) / &#91;1, 2, 3, 0&#93; / &#91;0, 1, 2&#93; / mScaleP = cute.make_tensor(mScaleP.iterator, cute.select(mScaleP.layout, mode=ScaleP_layout_transpose))</code> |
| <a id="decision-48fe1580716e"></a><code>FlashAttentionSparseMLABackwardSm100.__call__ · block_dim</code> | <code>(self.num_threads, 1, 1) → self.kernel(mV, mdV, tma_tensor_dO, tma_tensor_dOt, tma_tensor_Qvt, tma_tensor_P, tma_tensor_dS, mScaleP, mdPsum, mCuSeqlensQ, mCu</code> |
| <a id="decision-8a1bd80165e9"></a><code>FlashAttentionSparseMLABackwardSm100.__call__ · dPsum_layout_transpose</code> | <code>&#91;1, 2, 0&#93; if const_expr(mCuSeqlensQ is None) else &#91;0, 1&#93; → const_expr(mCuSeqlensQ is None) / &#91;1, 2, 0&#93; / &#91;0, 1&#93; / mdPsum = cute.make_tensor(mdPsum.iterator, cute.select(mdPsum.layout, mode=dPsum_layout_transpose))</code> |
| <a id="decision-2d448fbb2fd9"></a><code>FlashAttentionSparseMLABackwardSm100.__call__ · mma_operand_layout_transpose</code> | <code>&#91;1, 0, 2, 3&#93; if const_expr(mCuSeqlensQ is None) else &#91;1, 0, 2&#93; → const_expr(mCuSeqlensQ is None) / &#91;1, 0, 2, 3&#93; / &#91;1, 0, 2&#93; / mQvt, mdOt = &#91;cute.make_tensor(mX.iterator, cute.select(mX.layout, mode=mma_operand_layout_transpose)) for mX in (mQv, mdO)&#93;</code> |
| <a id="decision-5c118ddc7699"></a><code>FlashAttentionSparseMLABackwardSm100.__call__ · softmax_scale_log2</code> | <code>softmax_scale * LOG2_E → self.kernel(mV, mdV, tma_tensor_dO, tma_tensor_dOt, tma_tensor_Qvt, tma_tensor_P, tma_tensor_dS, mScaleP, mdPsum, mCuSeqlensQ, mCu</code> |
| <a id="decision-1ab2e0271907"></a><code>FlashAttentionSparseMLABackwardSm100.__call__ · topk_layout_transpose</code> | <code>&#91;2, 1, 0&#93; if const_expr(mCuSeqlensQ is None) else &#91;1, 0&#93; → const_expr(mCuSeqlensQ is None) / &#91;2, 1, 0&#93; / &#91;1, 0&#93; / mIndexTopk = cute.make_tensor(mIndexTopk.iterator, cute.select(mIndexTopk.layout, mode=topk_layout_transpose))</code> |
| <a id="decision-61506c453d94"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.clc_scheduler_warp_id</code> | <code>10</code> |
| <a id="decision-fae54cdebfc2"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.cluster_shape_mn</code> | <code>(2, 1)</code> |
| <a id="decision-083834db6e33"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.cluster_shape_mnk</code> | <code>(2, 1, 1)</code> |
| <a id="decision-e33df86eae18"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.cluster_tile_n</code> | <code>self.cta_group_size * self.tile_n → self.mma_tiler_VdO = (self.cluster_tile_n, self.tile_m, self.hdimv // self.num_hdimv_splits)</code> |
| <a id="decision-8ec529820ebe"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.cpasync_load_warp_indices</code> | <code>(12, 13, 14, 15)</code> |
| <a id="decision-e83c7b033815"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.cta_tiler_mn</code> | <code>(self.tile_m // self.cta_group_size, self.tile_n)</code> |
| <a id="decision-af32043a5d54"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.empty_warp_ids</code> | <code>()</code> |
| <a id="decision-305bfcd59c2e"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.epilogue_warp_indices</code> | <code>(4, 5, 6, 7)</code> |
| <a id="decision-fe8601d5ed52"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.load_warp_id</code> | <code>8</code> |
| <a id="decision-1eafa20f60bf"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.mma_tiler_PtdOt</code> | <code>(self.cluster_tile_n, self.hdimv // self.num_hdimv_splits, self.tile_m)</code> |
| <a id="decision-4eef5d199947"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.mma_tiler_VdO</code> | <code>(self.cluster_tile_n, self.tile_m, self.hdimv // self.num_hdimv_splits)</code> |
| <a id="decision-aca764d5d688"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.mma_tiler_dStQvt</code> | <code>(self.cluster_tile_n, self.hdimv // self.num_hdimv_splits, self.tile_m)</code> |
| <a id="decision-068fc4c81946"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.mma_warp_id</code> | <code>9</code> |
| <a id="decision-aa67aadb2f43"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_cpasync_load_threads</code> | <code>128</code> |
| <a id="decision-0146a149874f"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_empty_threads</code> | <code>0</code> |
| <a id="decision-9c171c0065f4"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_epi_stages_dV</code> | <code>8</code> |
| <a id="decision-032b32c2fd04"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_epilogue_threads</code> | <code>128</code> |
| <a id="decision-49fbb917619f"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_load_threads</code> | <code>32</code> |
| <a id="decision-815c606c44a2"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_mma_threads</code> | <code>32</code> |
| <a id="decision-ad23570273fe"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_regs_cpasync</code> | <code>128 → assert self.num_regs_mma + self.num_regs_softmax + self.num_regs_epilogue + self.num_regs_cpasync &lt;= self.num_regs_total</code> |
| <a id="decision-0df5df288ed4"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_regs_epilogue</code> | <code>128 → assert self.num_regs_mma + self.num_regs_softmax + self.num_regs_epilogue + self.num_regs_cpasync &lt;= self.num_regs_total</code> |
| <a id="decision-4ccae85c6f56"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_regs_mma</code> | <code>128 → assert self.num_regs_mma + self.num_regs_softmax + self.num_regs_epilogue + self.num_regs_cpasync &lt;= self.num_regs_total</code> |
| <a id="decision-a0a4cc3a8c60"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_regs_per_thread</code> | <code>128</code> |
| <a id="decision-f9baf9781b3e"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_relay_threads</code> | <code>32</code> |
| <a id="decision-22ee144963ab"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_softmax_threads</code> | <code>128</code> |
| <a id="decision-dfa087cf22df"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_P</code> | <code>1</code> |
| <a id="decision-ecd9cf19ce3b"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_Pt</code> | <code>1</code> |
| <a id="decision-e6f5d6c8df55"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_Qv</code> | <code>2</code> |
| <a id="decision-3ff076fdfe97"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_Qvt</code> | <code>2</code> |
| <a id="decision-f5c7f9aaf057"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_V</code> | <code>2</code> |
| <a id="decision-1a7fa2ebbe99"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_dO</code> | <code>2</code> |
| <a id="decision-fefe608dfdce"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_dOt</code> | <code>2</code> |
| <a id="decision-dc332b5804e9"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_dP</code> | <code>1</code> |
| <a id="decision-4a13bd9449c8"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_dPsum</code> | <code>1</code> |
| <a id="decision-40f7ceaa8b4f"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_dPt</code> | <code>1</code> |
| <a id="decision-a3c327cf8440"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_dS</code> | <code>1</code> |
| <a id="decision-82e7f8218373"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_dSt</code> | <code>1</code> |
| <a id="decision-2132810e48a4"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_dV</code> | <code>2</code> |
| <a id="decision-f9e8e57ae0f9"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_stages_scaleP</code> | <code>1</code> |
| <a id="decision-8b7b88149284"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_threads</code> | <code>512 → self.num_warps = self.num_threads // 32</code> |
| <a id="decision-3aa1112526fd"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.num_warps</code> | <code>self.num_threads // 32 → assert self.num_warps == 16</code> |
| <a id="decision-c20cbfd5f05f"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.relay_warp_id</code> | <code>11</code> |
| <a id="decision-dd631ae49975"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.sched_stages</code> | <code>1</code> |
| <a id="decision-99f354b69379"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.softmax_warp_indices</code> | <code>(0, 1, 2, 3)</code> |
| <a id="decision-7f117ce5f33e"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.tile_P</code> | <code>(self.tile_m, self.tile_n)</code> |
| <a id="decision-8b30ec3f7f32"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.tile_Pt</code> | <code>(self.tile_n, self.tile_m)</code> |
| <a id="decision-af59582ad6ee"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.tile_dS</code> | <code>(self.tile_m, self.tile_n)</code> |
| <a id="decision-17f8f36f9e25"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.tile_dSt</code> | <code>(self.tile_n, self.tile_m)</code> |
| <a id="decision-3fb5af50b6c4"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.tile_dV</code> | <code>(self.tile_n, 32)</code> |
| <a id="decision-93d5d524e87a"></a><code>FlashAttentionSparseMLABackwardSm100.__init__ · self.tile_n</code> | <code>64 → self.cta_tiler_mn = (self.tile_m // self.cta_group_size, self.tile_n)</code> |
| <a id="decision-9c887eb33af1"></a><code>FlashAttentionSparseMLABackwardSm100._get_shared_storage_cls · self.sched_stages</code> | <code>1 → clc_response_size = self.sched_stages * 4 if self.use_clc_scheduler else 0</code> |
| <a id="decision-e53dd5b0741f"></a><code>FlashAttentionSparseMLABackwardSm100.broadcast_tensor_nm_view · num_stages</code> | <code>sX.shape&#91;1&#93; if const_expr(cute.rank(sX) &gt; 1) else 1 → const_expr(cute.rank(sX) &gt; 1) / sX.shape&#91;1&#93; / 1 / sX_2D_cluster = cute.make_tensor(sX.iterator, cute.make_layout((self.tile_m, self.cluster_tile_n, num_stages), stride=(1, 0, self.</code> |
| <a id="decision-3e59dd8e4b57"></a><code>FlashAttentionSparseMLABackwardSm100.compute_loop · n_block</code> | <code>while work_tile.is_valid_tile ∧ n_block_group ∈ cutlass.range(num_n_block_groups, unroll=1) → 2 * n_block_group + cta_rank_in_cluster → store_dS(src_idx=producer_state_dSt.index, dst_idx=n_block)</code> |
| <a id="decision-a6a0ec2071b1"></a><code>FlashAttentionSparseMLABackwardSm100.compute_loop · num_n_block_groups</code> | <code>while work_tile.is_valid_tile → self.topk_length // self.cluster_tile_n → cutlass.range(num_n_block_groups, unroll=1)</code> |
| <a id="decision-f492764e18a5"></a><code>FlashAttentionSparseMLABackwardSm100.compute_loop · warp_idx</code> | <code>cute.arch.make_warp_uniform(cute.arch.warp_idx()) % (self.num_softmax_threads // 32) → leader_warp = warp_idx == 0</code> |
| <a id="decision-0192ee911396"></a><code>FlashAttentionSparseMLABackwardSm100.dVacc_store · n_block</code> | <code>while work_tile.is_valid_tile ∧ n_block_group ∈ cutlass.range(num_n_block_groups, unroll=1) → 2 * n_block_group + cta_rank_in_cluster → n_idx = n_block * self.tile_n + tdVcdV&#91;0, j, 0&#93;&#91;0&#93;</code> |
| <a id="decision-833b5b2ad9f8"></a><code>FlashAttentionSparseMLABackwardSm100.dVacc_store · num_epi_subtiles</code> | <code>while work_tile.is_valid_tile ∧ n_block_group ∈ cutlass.range(num_n_block_groups, unroll=1) ∧ split ∈ cutlass.range_constexpr(self.num_hdimv_splits) → self.hdimv // self.num_hdimv_splits // num_cols_per_store → assert num_epi_subtiles == 4</code> |
| <a id="decision-92ca07b7fe23"></a><code>FlashAttentionSparseMLABackwardSm100.dVacc_store · num_epi_warps</code> | <code>self.num_epilogue_threads // 32 → warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % num_epi_warps</code> |
| <a id="decision-d55cd6bdb2aa"></a><code>FlashAttentionSparseMLABackwardSm100.dVacc_store · num_n_block_groups</code> | <code>while work_tile.is_valid_tile → self.topk_length // self.cluster_tile_n → cutlass.range(num_n_block_groups, unroll=1)</code> |
| <a id="decision-dbed27ff75ce"></a><code>FlashAttentionSparseMLABackwardSm100.dVacc_store · stage</code> | <code>while work_tile.is_valid_tile ∧ n_block_group ∈ cutlass.range(num_n_block_groups, unroll=1) ∧ split ∈ cutlass.range_constexpr(self.num_hdimv_splits) ∧ i ∈ cutlass.range_constexpr(num_epi_subtiles) → 4 * split + 2 * wg_half + i % 2 → cute.copy(tiled_copy_r2s, tRS_rdV_cur, tRS_sdV&#91;None, None, None, stage&#93;)</code> |
| <a id="decision-9501245324a1"></a><code>FlashAttentionSparseMLABackwardSm100.dVacc_store · stage_out</code> | <code>while work_tile.is_valid_tile ∧ n_block_group ∈ cutlass.range(num_n_block_groups, unroll=1) ∧ split ∈ cutlass.range_constexpr(self.num_hdimv_splits) ∧ i ∈ cutlass.range_constexpr(num_epi_subtiles) ∧ w ∈ cutlass.range_constexpr(2) → 4 * split + 2 * w + i % 2 → cute.copy(tiled_copy_s2r, tSR_sdV&#91;None, None, None, stage_out&#93;, tSR_rdV&#91;None, None, None, w&#93;)</code> |
| <a id="decision-81365728ddd7"></a><code>FlashAttentionSparseMLABackwardSm100.dVacc_store · tdVrdV_out_shape</code> | <code>while work_tile.is_valid_tile ∧ n_block_group ∈ cutlass.range(num_n_block_groups, unroll=1) ∧ split ∈ cutlass.range_constexpr(self.num_hdimv_splits) → tSR_sdV&#91;None, None, None, 0&#93;.shape + (2,) → tSR_rdV = cute.make_rmem_tensor(tdVrdV_out_shape, dtype=self.dtype_acc)</code> |
| <a id="decision-764553054808"></a><code>FlashAttentionSparseMLABackwardSm100.dVacc_store · warp_idx</code> | <code>cute.arch.make_warp_uniform(cute.arch.warp_idx()) % num_epi_warps → leader_warp = warp_idx == 0</code> |
| <a id="decision-2a52f20a11a0"></a><code>FlashAttentionSparseMLABackwardSm100.kernel · num_clc_consumer_warps</code> | <code>const_expr(self.use_clc_scheduler) → num_clc_consumer_warps_per_cta * self.cta_group_size → clc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, cute.arch.WARP_SIZE * num_clc_consumer_warps)</code> |
| <a id="decision-ff6f2132f781"></a><code>FlashAttentionSparseMLABackwardSm100.kernel · num_clc_consumer_warps_per_cta</code> | <code>const_expr(self.use_clc_scheduler) → self.num_threads // cute.arch.WARP_SIZE → num_clc_consumer_warps = num_clc_consumer_warps_per_cta * self.cta_group_size</code> |
| <a id="decision-b102356b014c"></a><code>FlashAttentionSparseMLABackwardSm100.load · n_block</code> | <code>while work_tile.is_valid_tile ∧ n_block_group ∈ cutlass.range(num_n_block_groups, unroll=1) → 2 * n_block_group + cta_rank_in_cluster → producer_state_P = load_P(producer_state_P, block=n_block)</code> |
| <a id="decision-e77fe1558ff3"></a><code>FlashAttentionSparseMLABackwardSm100.load · num_n_block_groups</code> | <code>while work_tile.is_valid_tile → self.topk_length // self.cluster_tile_n → cutlass.range(num_n_block_groups, unroll=1)</code> |
| <a id="decision-f069085ac7a9"></a><code>FlashAttentionSparseMLABackwardSm100.load_cpasync · num_n_block_groups</code> | <code>while work_tile.is_valid_tile → self.topk_length // self.cluster_tile_n → cutlass.range(num_n_block_groups, unroll=1)</code> |
| <a id="decision-32b58e221cb3"></a><code>FlashAttentionSparseMLABackwardSm100.load_cpasync · warp_idx</code> | <code>cute.arch.make_warp_uniform(cute.arch.warp_idx()) % (self.num_cpasync_load_threads // 32) → cpasync_gather_kv_manager = CpasyncGatherKVManager.create(mIndexTopk_cur, cta_rank_in_cluster, tidx, warp_idx, self.topk_length, s</code> |
| <a id="decision-2f3068fdc631"></a><code>FlashAttentionSparseMLABackwardSm100.mma · num_n_block_groups</code> | <code>while work_tile.is_valid_tile → topk_length_dynamic // self.cluster_tile_n → cutlass.range(num_n_block_groups, unroll=1)</code> |
| <a id="decision-ea7f9a149e0b"></a><code>FlashAttentionSparseMLABackwardSm100.relay · num_n_block_groups</code> | <code>while work_tile.is_valid_tile → self.topk_length // self.cluster_tile_n → cutlass.range(num_n_block_groups, unroll=1)</code> |
| <a id="decision-e0d7e0b2146b"></a><code>KDAChunkwise.kernel · kv_mma_tiler2</code> | <code>(self.kv_mma_tiler&#91;0&#93;, self.kv_mma_tiler&#91;1&#93; // 2, self.kv_mma_tiler&#91;2&#93;) → fake_kv_tiled_mma_acc32 = sm100_utils.make_trivial_tiled_mma(self.k_dtype, self.v_major_mode, self.k_major_mode_kv, self.acc_dtype</code> |
| <a id="decision-8b5c281bf85c"></a><code>LinearAttentionChunkwise.kernel · kv_mma_tiler2</code> | <code>(self.kv_mma_tiler&#91;0&#93;, self.kv_mma_tiler&#91;1&#93; // 2, self.kv_mma_tiler&#91;2&#93;) → fake_kv_tiled_mma_acc32 = sm100_utils.make_trivial_tiled_mma(self.k_dtype, self.v_major_mode, self.k_major_mode_kv, self.acc_dtype</code> |
| <a id="decision-900d797c6407"></a><code>LinearAttentionChunkwiseDecay.kernel · kv_mma_tiler2</code> | <code>(self.kv_mma_tiler&#91;0&#93;, self.kv_mma_tiler&#91;1&#93; // 2, self.kv_mma_tiler&#91;2&#93;) → fake_kv_tiled_mma_acc32 = sm100_utils.make_trivial_tiled_mma(self.k_dtype, self.v_major_mode, self.k_major_mode_kv, self.acc_dtype</code> |
| <a id="decision-2ad64dbfb24d"></a><code>MLAStaticTileScheduler.get_current_work · (current_work_cluster_batch, cluster_idx)</code> | <code>self.params.is_persistent → (self.current_work_linear_idx // self.params.cluster_shape_mnk&#91;0&#93;, self.current_work_linear_idx % self.params.cluster_shape_mnk&#91;0&#93;) → current_work_s_batch, s_idx = divmod(current_work_cluster_batch, self.params.problem_shape_s_fdd)</code> |
| <a id="decision-76dcba877a00"></a><code>MLAStaticTileScheduler.get_grid_shape · grid_shape</code> | <code>(params.cluster_shape_mnk&#91;0&#93;, params.problem_shape_b * params.problem_shape_s, params.split_kv) → return (cutlass.min(max_active_clusters * cute.size(params.cluster_shape_mnk), cute.size(grid_shape, loc=loc, ip=ip)), 1, 1)</code> |
| <a id="decision-bd315245a2f8"></a><code>SingleTileVarlenScheduler.Params.create · max_kvblock_in_l2</code> | <code>size_l2 // kv_block_size → return SingleTileVarlenScheduler.Params(num_head=args.num_head, num_batch=args.num_batch, total_q=args.total_q, max_kvblock_in_l2=</code> <br> <code>size_l2 // kv_block_size → return SingleTileVarlenScheduler.Params(num_head=args.num_head, num_batch=args.num_batch, total_q=args.total_q, num_splits=args.nu</code> |
| <a id="decision-acc4f4f2d582"></a><code>SingleTileVarlenScheduler.__init__ · self._is_first_block</code> | <code>True</code> |
| <a id="decision-bf0d7009a20f"></a><code>SingleTileVarlenScheduler._varlen_coord_map · block</code> | <code>¬(batch_idx &gt;= params.num_batch) ∧ cutlass.const_expr(params.cluster_shape_m &gt; 1 and (not params.use_cluster_idx)) → block * params.cluster_shape_m + bidx_in_cluster&#91;0&#93; → return WorkTileInfo((Int32(block), Int32(head_idx), Int32(batch_idx), split_idx), is_valid)</code> <br> <code>¬(batch_idx &gt;= params.num_batch) ∧ cutlass.const_expr(params.lpt or params.head_swizzle) → l2_mod // nheads_in_this_section → head_idx_residual = l2_mod - block * nheads_in_this_section</code> |
| <a id="decision-c10ce85ee787"></a><code>SingleTileVarlenScheduler._varlen_coord_map · block</code> | <code>¬(batch_idx &gt;= params.num_batch) ∧ ¬(cutlass.const_expr(params.lpt or params.head_swizzle)) → mh_block - head_idx * num_m_blocks → block = block * params.cluster_shape_m + bidx_in_cluster&#91;0&#93;</code> <br> <code>¬(batch_idx &gt;= params.num_batch) ∧ ¬(cutlass.const_expr(params.lpt or params.head_swizzle)) → mh_block - head_idx * num_m_blocks → return WorkTileInfo((Int32(block), Int32(head_idx), Int32(batch_idx), Int32(0)), is_valid)</code> |
| <a id="decision-d9d00b74bcf3"></a><code>SingleTileVarlenScheduler._varlen_coord_map · group_end_tile</code> | <code>m_blocks_in_group * params.num_head → group_end_tile &lt;= next_tile_idx</code> |
| <a id="decision-008a166360c4"></a><code>SingleTileVarlenScheduler._varlen_coord_map · group_start_tile</code> | <code>¬(batch_idx &gt;= params.num_batch) → group_end_tile - m_blocks_in_group * params.num_head → batch_idx_in_group = cute.arch.popc(cute.arch.vote_ballot_sync(group_start_tile + num_m_blocks_cumulative * params.num_head &lt;= nex</code> |
| <a id="decision-0c32e447f601"></a><code>SingleTileVarlenScheduler._varlen_coord_map · mh_block</code> | <code>¬(batch_idx &gt;= params.num_batch) → next_tile_idx - group_start_tile - num_m_blocks_prev_lane * params.num_head → section_idx = mh_block // mh_in_l2</code> |
| <a id="decision-a3a54120e4dd"></a><code>SingleTileVarlenScheduler._varlen_coord_map · next_tile_idx</code> | <code>self._tile_idx // params.cluster_shape_m → group_end_tile &lt;= next_tile_idx</code> |
| <a id="decision-c5f0cb0d1e1a"></a><code>SingleTileVarlenScheduler._varlen_coord_map · num_m_blocks_prev_lane</code> | <code>¬(batch_idx &gt;= params.num_batch) → 0 if batch_idx_in_group == 0 else cute.arch.shuffle_sync(num_m_blocks_cumulative, batch_idx_in_group - 1) → batch_idx_in_group == 0 / 0 / cute.arch.shuffle_sync(num_m_blocks_cumulative, batch_idx_in_group - 1) / mh_block = next_tile_idx - group_start_tile - num_m_blocks_prev_lane * params.num_head</code> |
| <a id="decision-90ecc96d1e37"></a><code>SingleTileVarlenScheduler._varlen_coord_map · num_n_blocks</code> | <code>¬(batch_idx &gt;= params.num_batch) ∧ cutlass.const_expr(params.lpt or params.head_swizzle) → num_m_blocks * params.tile_shape_mn&#91;0&#93; * params.cluster_shape_m // params.qhead_per_kvhead_packgqa // params.tile_shape_mn&#91;1&#93; → nheads_in_l2 = 16 if num_n_blocks * 16 &lt;= params.max_kvblock_in_l2 else 8 if num_n_blocks * 8 &lt;= params.max_kvblock_in_l2 else 4 i</code> |
| <a id="decision-2de119a485f5"></a><code>SingleTileVarlenScheduler._varlen_coord_map · num_n_blocks</code> | <code>¬(batch_idx &gt;= params.num_batch) ∧ cutlass.const_expr(params.lpt or params.head_swizzle) → num_m_blocks * params.tile_shape_mn&#91;0&#93; // params.qhead_per_kvhead_packgqa // params.tile_shape_mn&#91;1&#93; → nheads_in_l2 = 16 if num_n_blocks * 16 &lt;= params.max_kvblock_in_l2 else 8 if num_n_blocks * 8 &lt;= params.max_kvblock_in_l2 else 4 i</code> |
| <a id="decision-dc6e33cccf2e"></a><code>SingleTileVarlenScheduler.advance_to_next_work · self._is_first_block</code> | <code>False</code> |
| <a id="decision-4261ce7a8437"></a><code>SingleTileVarlenScheduler.get_current_work · block</code> | <code>¬(batch_idx &gt;= params.num_batch) ∧ cutlass.const_expr(params.cluster_shape_m &gt; 1) → block * params.cluster_shape_m + bidx_in_cluster&#91;0&#93; → return WorkTileInfo((Int32(block), Int32(head_idx), Int32(batch_idx), split_idx), is_valid)</code> <br> <code>¬(batch_idx &gt;= params.num_batch) ∧ cutlass.const_expr(params.lpt or params.head_swizzle) → l2_mod // nheads_in_this_section → head_idx_residual = l2_mod - block * nheads_in_this_section</code> |
| <a id="decision-cbf4d77f613b"></a><code>SingleTileVarlenScheduler.get_current_work · block</code> | <code>¬(batch_idx &gt;= params.num_batch) ∧ ¬(cutlass.const_expr(params.lpt or params.head_swizzle)) → mh_block - head_idx * num_m_blocks → block = block * params.cluster_shape_m + bidx_in_cluster&#91;0&#93;</code> |
| <a id="decision-21ad5dfd27e1"></a><code>SingleTileVarlenScheduler.get_current_work · group_end_tile</code> | <code>m_blocks_in_group * params.num_head → group_end_tile &lt;= next_tile_idx</code> |
| <a id="decision-54bb8db27c0c"></a><code>SingleTileVarlenScheduler.get_current_work · group_start_tile</code> | <code>¬(batch_idx &gt;= params.num_batch) → group_end_tile - m_blocks_in_group * params.num_head → batch_idx_in_group = cute.arch.popc(cute.arch.vote_ballot_sync(group_start_tile + num_m_blocks_cumulative * params.num_head &lt;= nex</code> |
| <a id="decision-e300ce5465c7"></a><code>SingleTileVarlenScheduler.get_current_work · mh_block</code> | <code>¬(batch_idx &gt;= params.num_batch) → next_tile_idx - group_start_tile - num_m_blocks_prev_lane * params.num_head → section_idx = mh_block // mh_in_l2</code> |
| <a id="decision-b1495f5220ca"></a><code>SingleTileVarlenScheduler.get_current_work · next_tile_idx</code> | <code>self._tile_idx // params.cluster_shape_m → group_end_tile &lt;= next_tile_idx</code> |
| <a id="decision-fba2c6a730cb"></a><code>SingleTileVarlenScheduler.get_current_work · num_m_blocks_prev_lane</code> | <code>¬(batch_idx &gt;= params.num_batch) → 0 if batch_idx_in_group == 0 else cute.arch.shuffle_sync(num_m_blocks_cumulative, batch_idx_in_group - 1) → batch_idx_in_group == 0 / 0 / cute.arch.shuffle_sync(num_m_blocks_cumulative, batch_idx_in_group - 1) / mh_block = next_tile_idx - group_start_tile - num_m_blocks_prev_lane * params.num_head</code> |
| <a id="decision-bc326441a5ff"></a><code>SingleTileVarlenScheduler.get_current_work · num_n_blocks</code> | <code>¬(batch_idx &gt;= params.num_batch) ∧ cutlass.const_expr(params.lpt or params.head_swizzle) → num_m_blocks * params.tile_shape_mn&#91;0&#93; * params.cluster_shape_m // params.qhead_per_kvhead_packgqa // params.tile_shape_mn&#91;1&#93; → nheads_in_l2 = 16 if num_n_blocks * 16 &lt;= params.max_kvblock_in_l2 else 8 if num_n_blocks * 8 &lt;= params.max_kvblock_in_l2 else 4 i</code> |
| <a id="decision-827946c48d27"></a><code>SingleTileVarlenScheduler.get_grid_shape · total_blocks_max</code> | <code>(params.total_q + params.num_batch * (params.cluster_shape_m * params.tile_shape_mn&#91;0&#93; - 1)) // params.tile_shape_mn&#91;0&#93; → total_blocks_max = total_blocks_max // params.cluster_shape_m * params.cluster_shape_m</code> <br> <code>(params.total_q + params.num_batch * (params.tile_shape_mn&#91;0&#93; - 1)) // params.tile_shape_mn&#91;0&#93; → return (total_blocks_max * params.num_head, Int32(1), Int32(1))</code> |
| <a id="decision-89edc2f25467"></a><code>SingleTileVarlenScheduler.get_grid_shape · total_blocks_max</code> | <code>total_blocks_max // params.cluster_shape_m * params.cluster_shape_m → return (total_blocks_max * params.num_head, params.num_splits, Int32(1))</code> |
| <a id="decision-44ccc1b04b01"></a><code>Sm100FusedMask.get_trip_start · tmp_blocks_k</code> | <code>cutlass.const_expr(mask_type is Sm100MaskEnum.WINDOW_MASK or mask_type is Sm100MaskEnum.WINDOW_MASK_INFERENCE) ∧ cutlass.const_expr(window_size_left is not None) → idx_k // tile_shape&#91;1&#93; → result = max(tmp_blocks_k, result)</code> |
| <a id="decision-f45771356754"></a><code>Sm100FusedMask.get_trip_start · tmp_blocks_q</code> | <code>cutlass.const_expr(mask_type is Sm100MaskEnum.WINDOW_MASK_BWD or mask_type is Sm100MaskEnum.WINDOW_MASK_BWD_INFERENCE) ∧ cutlass.const_expr(window_size_right is not None) → idx_q // tile_shape&#91;0&#93; → result = max(tmp_blocks_q, result)</code> |
| <a id="decision-103537032b0c"></a><code>VarlenMTileScheduler.Params.create · num_clusters_in_group</code> | <code>const_expr(ncluster_slow is not None) → group_size * ncluster_slow → return VarlenMTileScheduler.Params(problem_shape_ncluster_mnl, args.total_m, args.cu_seqlens_m, raster_order, group_size, FastDivm</code> |
| <a id="decision-bbfb001020f6"></a><code>VarlenMTileScheduler.Params.create · problem_shape_ncluster_mn</code> | <code>(None, cute.ceil_div(problem_shape_ntile_mn&#91;1&#93;, args.cluster_shape_mnk&#91;1&#93;)) → problem_shape_ncluster_mnl = problem_shape_ncluster_mn + (args.problem_shape_ntile_mnl&#91;2&#93;,)</code> |
| <a id="decision-4af19ae04707"></a><code>VarlenMTileScheduler.Params.create · problem_shape_ncluster_mnl</code> | <code>problem_shape_ncluster_mn + (args.problem_shape_ntile_mnl&#91;2&#93;,) → return VarlenMTileScheduler.Params(problem_shape_ncluster_mnl, args.total_m, args.cu_seqlens_m, raster_order, group_size, FastDivm</code> |
| <a id="decision-1b3029ec2273"></a><code>VarlenMTileScheduler._delinearize_work_idx · block_size</code> | <code>params.tile_shape_mn&#91;0&#93; * params.cluster_shape_mnk&#91;0&#93; → num_clusters_m = self._get_num_m_blocks(lane_idx, bidb_start=batch_idx, block_size=block_size)</code> |
| <a id="decision-802f531af207"></a><code>VarlenMTileScheduler._delinearize_work_idx · cluster_id_in_problem</code> | <code>is_valid → next_tile_idx - num_work_idx_before_cur_batch → cid_m, cid_n = self._swizzle_cta(cluster_id_in_problem, num_clusters_m, loc=loc, ip=ip)</code> |
| <a id="decision-a5e5b552b94c"></a><code>VarlenMTileScheduler._delinearize_work_idx · num_clusters</code> | <code>is_valid ∧ while problems_end_tile &lt;= next_tile_idx → num_clusters_m * params.problem_shape_ncluster_mnl&#91;1&#93; → num_clusters_cumulative = utils.warp_prefix_sum(num_clusters, lane_idx)</code> |
| <a id="decision-8538eab237be"></a><code>VarlenMTileScheduler._delinearize_work_idx · num_clusters_prev_lane</code> | <code>is_valid → 0 if batch_idx_in_problems == 0 else cute.arch.shuffle_sync(num_clusters_cumulative, batch_idx_in_problems - 1) → batch_idx_in_problems == 0 / 0 / cute.arch.shuffle_sync(num_clusters_cumulative, batch_idx_in_problems - 1) / num_work_idx_before_cur_batch = problems_start_tile + num_clusters_prev_lane</code> |
| <a id="decision-c2b665d05433"></a><code>VarlenMTileScheduler._delinearize_work_idx · problems_end_tile</code> | <code>is_valid ∧ while problems_end_tile &lt;= next_tile_idx ∧ batch_idx &gt;= num_batch → next_tile_idx + 1 → problems_start_tile = problems_end_tile - clusters_in_problems</code> |
| <a id="decision-e28eae5c3a5b"></a><code>VarlenMTileScheduler._delinearize_work_idx · problems_start_tile</code> | <code>is_valid → problems_end_tile - clusters_in_problems → batch_idx_in_problems = cute.arch.popc(cute.arch.vote_ballot_sync(problems_start_tile + num_clusters_cumulative &lt;= next_tile_idx))</code> |
| <a id="decision-9522fc59186d"></a><code>VarlenMTileScheduler._delinearize_work_idx · tile_coord_mnkl</code> | <code>(pid_m, pid_n, None, batch_idx) → return cutlass.utils.WorkTileInfo(tile_coord_mnkl, is_valid)</code> |
| <a id="decision-9142b806661d"></a><code>VarlenMTileScheduler._swizzle_cta · ncluster_slow</code> | <code>group_id % 2 == 1 → params.problem_shape_ncluster_mnl&#91;1&#93; if params.raster_order == RasterOrder.AlongM else num_clusters_m → params.raster_order == RasterOrder.AlongM / params.problem_shape_ncluster_mnl&#91;1&#93; / num_clusters_m / cid_slow = ncluster_slow - 1 - cid_slow</code> |
| <a id="decision-8053dc6cc767"></a><code>VarlenMTileScheduler._swizzle_cta · num_clusters</code> | <code>const_expr(params.group_size_fdd is not None and params.group_size_tail_fdd is not None) → num_clusters_m * params.problem_shape_ncluster_mnl&#91;1&#93; → (group_id + 1) * num_clusters_in_group &lt;= num_clusters</code> |
| <a id="decision-48c505883fbf"></a><code>VarlenMTileScheduler._swizzle_cta · num_clusters_in_group</code> | <code>¬(const_expr(params.num_clusters_in_group_fdd is not None)) → params.group_size * num_clusters_m → group_id = cluster_id_in_problem // num_clusters_in_group</code> |
| <a id="decision-73dd4143c444"></a><code>VarlenMTileScheduler.get_grid_shape · block_size</code> | <code>params.tile_shape_mn&#91;0&#93; * params.cluster_shape_mnk&#91;0&#93; → total_clusters_m_max = (params.total_m + num_batch * (block_size - 1)) // block_size</code> |
| <a id="decision-71ef3396925a"></a><code>VarlenMTileScheduler.get_grid_shape · total_clusters_m_max</code> | <code>(params.total_m + num_batch * (block_size - 1)) // block_size → total_clusters_max = total_clusters_m_max * params.problem_shape_ncluster_mnl&#91;1&#93;</code> |
| <a id="decision-fbf50ac1c4ff"></a><code>VarlenMTileScheduler.get_grid_shape · total_clusters_max</code> | <code>total_clusters_m_max * params.problem_shape_ncluster_mnl&#91;1&#93; → return (params.cluster_shape_mnk&#91;0&#93; * total_clusters_max, params.cluster_shape_mnk&#91;1&#93;, params.cluster_shape_mnk&#91;2&#93;)</code> |
| <a id="decision-ebc4777bccaa"></a><code>_Kernel.kernel · mma_tiler</code> | <code>(M, N, K) → a_smem_layout = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler, TFloat32, 1)</code> |
| <a id="decision-229ba1d9bd2c"></a><code>_build_block_sparse_masks_for_bwd · sparse_tile_m</code> | <code>2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m → COMPUTE_CAPABILITY == 10 / 2 * tile_m / tile_m / bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-64a8680220e0"></a><code>_run_mask_test · sparse_tile_m_bwd</code> | <code>COMPUTE_CAPABILITY == 9 and use_block_sparsity and ((sparse_tile_m, tile_n) != (128, 128)) → 128 → block_sparse_mask_bwd = BlockSparseTensorsTorch(mask_block_cnt=q_mask_cnt, mask_block_idx=q_mask_idx, full_block_cnt=full_q_cnt, f</code> |
| <a id="decision-074726e9dce2"></a><code>_run_mask_test · tile_n_bwd</code> | <code>COMPUTE_CAPABILITY == 9 and use_block_sparsity and ((sparse_tile_m, tile_n) != (128, 128)) → 128 → block_sparse_mask_bwd = BlockSparseTensorsTorch(mask_block_cnt=q_mask_cnt, mask_block_idx=q_mask_idx, full_block_cnt=full_q_cnt, f</code> |
| <a id="decision-9efb70a8ce1f"></a><code>dKGemmKernel.__call__ · cluster_shape_mnl</code> | <code>(*self.cluster_shape_mn, 1) → self.tile_sched_params = utils.ClcDynamicPersistentTileSchedulerParams(num_ctas_mnl, cluster_shape_mnl)</code> |
| <a id="decision-2a1216c59bac"></a><code>dQdQvGemmKernel.__call__ · self.cta_tile_shape_dQv</code> | <code>(self.mma_tiler_dQv&#91;0&#93;, self.mma_tiler_dQv&#91;1&#93;, self.mma_tiler_dQv&#91;2&#93;) → self.epi_tile_dQv = utils.sm100.compute_epilogue_tile_shape(self.cta_tile_shape_dQv, False, self.dq_layout, self.dq_dtype)</code> |
| <a id="decision-7f6201016107"></a><code>self._kv_layout == &lt;literal&gt;</code> | <code>self._kv_layout == 'HND' → self._backend == 'cute-dsl'；raise NotImplementedError('cute-dsl backend only supports NHD layout')</code> |
| <a id="decision-2408d2ee42fc"></a><code>softmax_block_sparse_sm100 · split_mask_block_cnt</code> | <code>mask_end - mask_begin → total_block_cnt = split_mask_block_cnt + split_full_block_cnt</code> |
| <a id="decision-2655561fa805"></a><code>test_compact_block_sparse_indices · sparse_tile_m</code> | <code>2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m → COMPUTE_CAPABILITY == 10 / 2 * tile_m / tile_m / bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-5f27c31bc29f"></a><code>test_compact_block_sparse_indices · tile_m</code> | <code>128 → sparse_tile_m = 2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m</code> |
| <a id="decision-e95aa332ba43"></a><code>test_gqa_block_sparse_broadcast_pattern_recompilation · tile_m</code> | <code>128 → sparse_tile_m = 2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m</code> |
| <a id="decision-bfe6d815d621"></a><code>test_persistent_blocksparse_empty_tiles · (tile_m, tile_n)</code> | <code>(128, 128) → sparse_tile_m = 2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m</code> |
| <a id="decision-38c323fb7288"></a><code>test_persistent_blocksparse_empty_tiles · sparse_tile_m</code> | <code>2 * tile_m if COMPUTE_CAPABILITY == 10 else tile_m → COMPUTE_CAPABILITY == 10 / 2 * tile_m / tile_m / bm = create_block_mask(mask_mod_flex, batch_size, nheads_q, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-e4e1f51c8d53"></a><code>test_sm100_block_sparse_coarse_blocks · sparse_tile_m</code> | <code>512 → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-abe9ae0a8be3"></a><code>test_sm100_block_sparse_coarse_blocks · tile_m</code> | <code>128 → out_cute, _ = _flash_attn_fwd(q=tensors&#91;'q'&#93;, k=tensors&#91;'k'&#93;, v=tensors&#91;'v'&#93;, out=tensors&#91;'out'&#93;, lse=tensors&#91;'lse'&#93;, cu_seqlens_q</code> <br> <code>128 → out_cute, _, *_ = _flash_attn_fwd(q=tensors&#91;'q'&#93;, k=tensors&#91;'k'&#93;, v=tensors&#91;'v'&#93;, out=tensors&#91;'out'&#93;, lse=tensors&#91;'lse'&#93;, cu_seqle</code> |
| <a id="decision-45587b7aaa80"></a><code>test_sm100_block_sparse_coarse_blocks · tile_n</code> | <code>128 → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-8d7b3d286afe"></a><code>test_sm100_block_sparse_coarse_blocks_mismatch · sparse_tile_m</code> | <code>512 → mask_mod_cute, mask_mod_flex = get_coarse_block_mask_pair(sparse_tile_m, tile_n, last_block=3)</code> |
| <a id="decision-58ea4c2b6051"></a><code>test_sm100_block_sparse_coarse_blocks_mismatch · tile_m</code> | <code>128 → out_cute, _ = _flash_attn_fwd(q=tensors&#91;'q'&#93;, k=tensors&#91;'k'&#93;, v=tensors&#91;'v'&#93;, out=tensors&#91;'out'&#93;, lse=tensors&#91;'lse'&#93;, cu_seqlens_q</code> <br> <code>128 → out_cute, _, *_ = _flash_attn_fwd(q=tensors&#91;'q'&#93;, k=tensors&#91;'k'&#93;, v=tensors&#91;'v'&#93;, out=tensors&#91;'out'&#93;, lse=tensors&#91;'lse'&#93;, cu_seqle</code> |
| <a id="decision-e202a7a1475e"></a><code>test_sm100_block_sparse_coarse_blocks_mismatch · tile_n</code> | <code>128 → mask_mod_cute, mask_mod_flex = get_coarse_block_mask_pair(sparse_tile_m, tile_n, last_block=3)</code> |
| <a id="decision-77e5d154a40d"></a><code>test_sm100_block_sparse_sink_all_masked · softmax_scale</code> | <code>1.0 / math.sqrt(headdim) → _, lse = _flash_attn_fwd(q=q, k=k, v=v, softmax_scale=softmax_scale, causal=False, window_size_left=None, window_size_right=None,</code> <br> <code>1.0 / math.sqrt(headdim) → _, lse, *_ = _flash_attn_fwd(q=q, k=k, v=v, softmax_scale=softmax_scale, causal=False, window_size_left=None, window_size_right=No</code> |
| <a id="decision-5bc62661d6d8"></a><code>test_sm90_block_sparse_bwd_mismatched_q_block_granularity_error_message · bad_block_size_q</code> | <code>100 → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(bad_block_size_q, tile_n)</code> |
| <a id="decision-fc5973b1f23a"></a><code>test_sm90_block_sparse_bwd_mismatched_q_block_granularity_error_message · softmax_scale</code> | <code>1.0 / math.sqrt(headdim) → _flash_attn_bwd(q=tensors&#91;'q'&#93;, k=tensors&#91;'k'&#93;, v=tensors&#91;'v'&#93;, out=out, dout=grad_out, lse=lse, softmax_scale=softmax_scale, caus</code> |
| <a id="decision-3c6d89027147"></a><code>test_sm90_block_sparse_bwd_mismatched_q_block_granularity_error_message · tile_m</code> | <code>80 → _flash_attn_bwd(q=tensors&#91;'q'&#93;, k=tensors&#91;'k'&#93;, v=tensors&#91;'v'&#93;, out=out, dout=grad_out, lse=lse, softmax_scale=softmax_scale, caus</code> <br> <code>80 → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(tile_m, tile_n))</code> |
| <a id="decision-1b5bd1cd161d"></a><code>test_sm90_block_sparse_bwd_mismatched_q_block_granularity_error_message · tile_n</code> | <code>128 → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(bad_block_size_q, tile_n)</code> <br> <code>128 → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(tile_m, tile_n))</code> |
| <a id="decision-b96a497fc2ce"></a><code>test_sm90_block_sparse_explicit_192_block_size · block_size_kv</code> | <code>128 → bm = create_block_mask(block_causal, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(block_size_q, block_size_k</code> |
| <a id="decision-ee2c1b230517"></a><code>test_sm90_block_sparse_explicit_192_block_size · block_size_q</code> | <code>192 → bm = create_block_mask(block_causal, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(block_size_q, block_size_k</code> |
| <a id="decision-24d679eb49e0"></a><code>test_sm90_block_sparse_explicit_192_block_size · softmax_scale</code> | <code>1.0 / math.sqrt(headdim) → out, lse, *_ = _flash_attn_fwd(q=q, k=k, v=v, softmax_scale=softmax_scale, causal=True, block_sparse_tensors=block_sparse_mask_fwd</code> |
| <a id="decision-b8e138a4295f"></a><code>test_sm90_block_sparse_infers_block_size · softmax_scale</code> | <code>1.0 / math.sqrt(headdim) → out, lse, *_ = _flash_attn_fwd(q=q, k=k, v=v, softmax_scale=softmax_scale, causal=False, block_sparse_tensors=block_sparse_mask_fw</code> |
| <a id="decision-778973dcc458"></a><code>test_sm90_block_sparse_infers_block_size · tile_m</code> | <code>128 → bm = create_block_mask(block_causal, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(tile_m, tile_n))</code> |
| <a id="decision-65058cdc8b04"></a><code>test_sm90_block_sparse_infers_block_size · tile_n</code> | <code>128 → bm = create_block_mask(block_causal, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(tile_m, tile_n))</code> |
| <a id="decision-2830b73bf809"></a><code>test_sm90_block_sparse_score_mod_backward_with_dq_swapab · block_size_kv</code> | <code>128 → block_mask = create_block_mask(prefix_visible, B=batch_size, H=num_heads, Q_LEN=seqlen_q, KV_LEN=seqlen_kv, device=q.device, BLOCK</code> |
| <a id="decision-2fda0fe438b6"></a><code>test_sm90_block_sparse_score_mod_backward_with_dq_swapab · block_size_q</code> | <code>640 → cfg = _tile_size_bwd_sm90(dim, dim, causal=False, local=False, sparse_block_size_q=block_size_q)</code> |
| <a id="decision-5c862935e51c"></a><code>test_varlen_block_sparse · tile_m</code> | <code>256 if COMPUTE_CAPABILITY &gt;= 10 else 128 → COMPUTE_CAPABILITY &gt;= 10 / 256 / 128 / block_sparse_tensors = _make_block_sparse_tensors(mask_mod=mask_mod, seqlens_q=seqlens_q, seqlens_k=seqlens_k, num_heads=num_heads</code> |

固定源码示例。[flash_fwd_sm100.py L276](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/flash_fwd_sm100.py#L276) · [tile_scheduler.py L586](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/tile_scheduler.py#L586)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-82dd995f39a2"></a><code>BlackwellFusedMultiHeadAttentionBackwardDKDVKernel.__call__ · num_epi_stages_dKV</code> | <code>self.cta_tiler&#91;2&#93; // num_compute_wgs // epi_cols_dKV → total_epi_stages = num_compute_wgs * num_epi_stages_dKV</code> |
| <a id="decision-e250b7694d0d"></a><code>BlackwellFusedMultiHeadAttentionBackwardDKDVKernel.epilogue · num_epi_stages_dKV</code> | <code>self.cta_tiler&#91;2&#93; // num_warp_groups // epi_cols_dKV → total_epi_stages = num_warp_groups * num_epi_stages_dKV</code> |
| <a id="decision-5a242f47959e"></a><code>BlackwellFusedMultiHeadAttentionForward._setup_attributes · self.kv_stage</code> | <code>4</code> |
| <a id="decision-6e8a76564cc6"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.cluster_shape_mnk</code> | <code>(2, 1, 1)</code> |
| <a id="decision-437fbffc7c8d"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16._setup_attributes · self.load_kv_stage</code> | <code>15 if self.seq_len_q == 1 else 7 → self.seq_len_q == 1 / 15 / 7</code> |
| <a id="decision-0745b344d262"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16._setup_attributes · self.load_pt_stage</code> | <code>4</code> |
| <a id="decision-8ae7380e95c6"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16._setup_attributes · self.load_q_stage</code> | <code>1</code> |
| <a id="decision-b860595b909d"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16._setup_attributes · self.mma_o_stage</code> | <code>1</code> |
| <a id="decision-fc68a5258b27"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16._setup_attributes · self.p_cor_stage</code> | <code>2</code> |
| <a id="decision-f12f14e527de"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16._setup_attributes · self.p_mma_stage</code> | <code>2</code> |
| <a id="decision-b06109341f0a"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.epilogue · cta_pv_tiler</code> | <code>iter_n ∈ cutlass.range_constexpr(self.iterations_pv_n) → (self.mma_pv_tiler&#91;0&#93; // self.cluster_shape_mnk&#91;0&#93;, self.mma_pv_tiler&#91;1&#93;, self.mma_pv_tiler&#91;2&#93;) → gLSE = cute.local_tile(epilogue_params.mLSE, (cta_pv_tiler&#91;0&#93;, 1, 1), (common_params.blk_coord&#91;0&#93;, common_params.blk_coord&#91;1&#93;, com</code> |
| <a id="decision-1e72f9fc84ba"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.make_and_init_mma_o_pipeline · consumer_thread_size</code> | <code>self.threads_per_warp * len(self.compute_warp_ids) * self.cluster_shape_mnk&#91;0&#93; → mma_o_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_thread_size)</code> |
| <a id="decision-7c192adcf658"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.make_and_init_mma_s_pipeline · consumer_thread_size</code> | <code>self.threads_per_warp * len(self.compute_warp_ids) * self.cluster_shape_mnk&#91;0&#93; → mma_s_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_thread_size)</code> |
| <a id="decision-00dddc65f812"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.make_and_init_p_cor_pipeline · producer_thread_size</code> | <code>self.threads_per_warp * len(self.compute_warp_ids) → p_cor_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, producer_thread_size)</code> |
| <a id="decision-59e918dc519e"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.make_and_init_p_mma_pipeline · producer_thread_size</code> | <code>self.threads_per_warp * len(self.compute_warp_ids) * self.cluster_shape_mnk&#91;0&#93; → p_mma_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, producer_thread_size)</code> |
| <a id="decision-320e5d892041"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.softmax · cta_qk_tiler</code> | <code>(self.mma_qk_tiler&#91;0&#93; // self.cluster_shape_mnk&#91;0&#93;, self.mma_qk_tiler&#91;1&#93;, self.mma_qk_tiler&#91;2&#93;) → cS = cute.make_identity_tensor(cute.select(cta_qk_tiler, mode=&#91;0, 1&#93;))</code> |
| <a id="decision-c9c94ecc31e5"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.cluster_shape_mnk</code> | <code>(2, 1, 1)</code> |
| <a id="decision-083a0b07f612"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8._setup_attributes · self.load_k_stage</code> | <code>3</code> |
| <a id="decision-bc01aeccddda"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8._setup_attributes · self.load_q_stage</code> | <code>1</code> |
| <a id="decision-abb93f7c5663"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8._setup_attributes · self.load_v_stage</code> | <code>2</code> |
| <a id="decision-2984dbc1692d"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8._setup_attributes · self.mma_o_stage</code> | <code>2</code> |
| <a id="decision-1672a6fde49e"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8._setup_attributes · self.p_cor_stage</code> | <code>2</code> |
| <a id="decision-7cf53a409297"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8._setup_attributes · self.p_mma_stage</code> | <code>2</code> |
| <a id="decision-ae14ffc7fac1"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.epilogue · cta_pv_tiler</code> | <code>iter_n ∈ cutlass.range_constexpr(self.iterations_pv_n) → (self.mma_pv_tiler&#91;0&#93; // self.cluster_shape_mnk&#91;0&#93;, self.mma_pv_tiler&#91;1&#93;, self.mma_pv_tiler&#91;2&#93;) → gLSE = cute.local_tile(epilogue_params.mLSE, (cta_pv_tiler&#91;0&#93;, 1, 1), (common_params.blk_coord&#91;0&#93;, common_params.blk_coord&#91;1&#93;, com</code> |
| <a id="decision-c3f4444135a7"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.load_other_group_metadata · other_stage</code> | <code>(p_cor_producer_state.index + 1) % self.mma_s_stage → cute.copy(load_tiled_copy, tCor_part&#91;None, None, None, other_stage&#93;, rCor)</code> |
| <a id="decision-6beebcf1e55f"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.make_and_init_mma_o_pipeline · consumer_thread_size</code> | <code>self.threads_per_warp * len(self.compute_warp_ids) * self.cluster_shape_mnk&#91;0&#93; → mma_o_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_thread_size)</code> |
| <a id="decision-24f4e731f598"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.make_and_init_mma_s_pipeline · consumer_thread_size</code> | <code>self.threads_per_warp * len(self.compute_warp_ids) * self.cluster_shape_mnk&#91;0&#93; → mma_s_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, consumer_thread_size)</code> |
| <a id="decision-c775311b8e30"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.make_and_init_p_cor_pipeline · producer_thread_size</code> | <code>self.threads_per_warp * len(self.compute_warp_ids) → p_cor_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, producer_thread_size)</code> |
| <a id="decision-cdcce9ffde56"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.make_and_init_p_mma_pipeline · producer_thread_size</code> | <code>self.threads_per_warp * len(self.compute_warp_ids) * self.cluster_shape_mnk&#91;0&#93; → p_mma_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, producer_thread_size)</code> |
| <a id="decision-8355fd6a392c"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.softmax · cta_qk_tiler</code> | <code>(self.mma_qk_tiler&#91;0&#93; // self.cluster_shape_mnk&#91;0&#93;, self.mma_qk_tiler&#91;1&#93;, self.mma_qk_tiler&#91;2&#93;) → cS = cute.make_identity_tensor(cute.select(cta_qk_tiler, mode=&#91;0, 1&#93;))</code> |
| <a id="decision-0defa0e29e52"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.softmax · softmax_exchange_sync_bar</code> | <code>self.softmax_exchange_sync_bar_1 if is_second_compute_warp else self.softmax_exchange_sync_bar_0 → is_second_compute_warp / self.softmax_exchange_sync_bar_1 / self.softmax_exchange_sync_bar_0 / softmax_exchange_sync_bar.arrive_and_wait()</code> |
| <a id="decision-47c4fced7965"></a><code>FlashAttentionBenchmark._compile_kernel · blocksparse_tensors_cute</code> | <code>to_cute_block_sparse_tensors(tensors&#91;'block_sparse_tensors'&#93;) if 'block_sparse_tensors' in tensors else None → 'block_sparse_tensors' in tensors / to_cute_block_sparse_tensors(tensors&#91;'block_sparse_tensors'&#93;) / None / compiled = cute.compile(kernel, q_cute, k_cute, v_cute, out_cute, lse_cute, softmax_scale, current_stream, cu_seqlens_q_cute, cu_s</code> |
| <a id="decision-6eb9c23fcfe3"></a><code>FlashAttentionBenchmark._compile_kernel · softmax_scale</code> | <code>1.0 / math.sqrt(config.headdim) → compiled = cute.compile(kernel, q_cute, k_cute, v_cute, out_cute, lse_cute, softmax_scale, current_stream, cu_seqlens_q_cute, cu_s</code> |
| <a id="decision-c8600e7081b1"></a><code>GatedDeltaNetChunkedKernel.mma_warp · cur_tiled_mma_qkv</code> | <code>tiled_mma_qkv if valid_state else tiled_mma_qkv_ss → valid_state / tiled_mma_qkv / tiled_mma_qkv_ss / cur_tiled_mma_qkv.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)</code> |
| <a id="decision-0edce719b48a"></a><code>LinearAttentionChunkwiseDecay._setup_attributes · self.kv_stage</code> | <code>1</code> |
| <a id="decision-c79e1a266f46"></a><code>MLAComputeRole.softmax · cta_qk_tiler</code> | <code>(self.mma_qk_tiler&#91;0&#93; // self.cluster_shape_mnk&#91;0&#93;, self.mma_qk_tiler&#91;1&#93;, self.mma_qk_tiler&#91;2&#93;) → cS = cute.make_identity_tensor(cute.select(cta_qk_tiler, mode=&#91;0, 1&#93;))</code> |
| <a id="decision-68e6f1a8e744"></a><code>MLAConfig.per_iteration_mma_o · return</code> | <code>self.mma_o_stage &gt; 1</code> |
| <a id="decision-61c5f64900a6"></a><code>MLACorrectionRole._epilogue_one_iter · cta_pv_tiler</code> | <code>(self.mma_pv_tiler&#91;0&#93; // self.cluster_shape_mnk&#91;0&#93;, self.mma_pv_tiler&#91;1&#93;, self.mma_pv_tiler&#91;2&#93;) → gLSE = cute.local_tile(epilogue_params.mLSE, (cta_pv_tiler&#91;0&#93;, 1, 1), (common_params.blk_coord&#91;0&#93;, common_params.blk_coord&#91;1&#93;, com</code> |
| <a id="decision-d6dafd6aa961"></a><code>PipelineCpAsyncUmma._compute_peer_cta_mask · block_in_cluster_coord_vmnk_peer</code> | <code>(cta_in_cluster_coord_vmnk&#91;0&#93; ^ 1, *cta_in_cluster_coord_vmnk&#91;1:&#93;) → mask_peer = cute.nvgpu.cpasync.create_tma_multicast_mask(cta_layout_vmnk, block_in_cluster_coord_vmnk_peer, mcast_mode=0)</code> |
| <a id="decision-6655b77071b5"></a><code>PipelineTmaUmma._compute_mcast_arrival_mask · block_in_cluster_coord_vmnk_peer</code> | <code>(cta_in_cluster_coord_vmnk&#91;0&#93; ^ 1, *cta_in_cluster_coord_vmnk&#91;1:&#93;) → tma_mcast_mask_a_peer = cute.nvgpu.cpasync.create_tma_multicast_mask(cta_layout_vmnk, block_in_cluster_coord_vmnk_peer, mcast_mode</code> |
| <a id="decision-1c9545e94668"></a><code>_define_kernels.kda_kernel_large_batch_varlen · stage</code> | <code>pool_idx &gt;= 0 → 0 → sData&#91;k_load, v_load, stage&#93; = h_val</code> |
| <a id="decision-ae9d67e862f4"></a><code>_define_kernels.kda_kernel_small_batch_varlen · stage</code> | <code>pool_idx &gt;= 0 ∧ v_tile_offset ∈ range(num_v_tiles_per_block) → v_tile_offset % NUM_STAGES → sData&#91;k_load, v_load, stage&#93; = h_val</code> |
| <a id="decision-7efa972248cd"></a><code>_get_compiled_mla_kernel · cluster_shape_mnk</code> | <code>(2, 1, 1) → kernel_obj = KernelClass(acc_dtype=cutlass.Float32, lse_dtype=cutlass.Float32, mma_qk_tiler_mn=mma_qk_tiler_mn, mma_pv_tiler_mn=mm</code> |
| <a id="decision-a8b29f72191e"></a><code>_make_mla_config · cluster_shape_mnk</code> | <code>(2, 1, 1) → return MLAConfig(latent_dim=kv_lora_rank, rope_dim=qk_rope_head_dim, acc_dtype=cutlass.Float32, lse_dtype=cutlass.Float32, mma_qk_</code> |
| <a id="decision-ab69fba714a2"></a><code>dKGemmKernel.__call__ · self.num_Q_stage</code> | <code>1 → assert const_expr(self.mma_tiler_dK&#91;1&#93; * self.num_Q_stage == self.dim)</code> |
| <a id="decision-14a473e2cd1e"></a><code>dKGemmKernel.__call__ · self.num_acc_stage</code> | <code>8 → acc_full_mbar_ptr: cute.struct.MemRange&#91;cutlass.Int64, self.num_acc_stage * 2&#93;</code> |
| <a id="decision-81f9a4839f31"></a><code>dKGemmKernel.__call__ · self.num_c_stage</code> | <code>2 → dK_bytes = dK_bytes_per_stage * self.num_c_stage</code> |
| <a id="decision-738b2e5265f6"></a><code>dKGemmKernel.__call__ · self.num_clc_stage</code> | <code>1 → assert self.num_clc_stage == 1, 'Only single-stage CLC pipeline is supported'</code> |
| <a id="decision-dfed0a81bc9e"></a><code>dKGemmKernel.__init__ · self.cluster_shape_mn</code> | <code>self.topk % 256 == 1 → (2, 1)</code> <br> <code>¬(self.topk % 256 == 1) → (1, 1)</code> |
| <a id="decision-aec909b888e9"></a><code>dKGemmKernel.kernel · mma_tile_coord_mnl</code> | <code>¬(warp_idx == self.tma_warp_id) ∧ ¬(warp_idx == self.sched_warp_id and is_first_cta_in_cluster) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx &lt; self.mma_warp_id ∧ while work_tile.is_valid_tile ∧ m_tile ∈ cutlass.range(m_tile_cnt) ∧ n_tile ∈ cutlass.range_constexpr(n_tile_cnt) → (m_tile, n_tile, token) → acc_consumer_state = self.epilogue_scatter_reduce(tidx, 0 if is_leader_cta else 1, tiled_copy_dK, tCtdK_base, sdK, sI_tile, gdKacc</code> |
| <a id="decision-6e57eee50c7a"></a><code>dKGemmKernel.kernel · num_acc_consumer_threads</code> | <code>len(self.epilogue_warp_id) * (2 if self.use_2cta_instrs else 1) → acc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumer_threads)</code> |
| <a id="decision-0234f159b389"></a><code>dKGemmKernel.kernel · num_clc_consumer_threads</code> | <code>32 * (1 + cluster_size * (1 + len(self.epilogue_warp_id) + 1)) → clc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_clc_consumer_threads)</code> |
| <a id="decision-aae759b6d425"></a><code>dKGemmKernel.kernel · num_subtiles_executed</code> | <code>¬(warp_idx == self.tma_warp_id) ∧ ¬(warp_idx == self.sched_warp_id and is_first_cta_in_cluster) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx &lt; self.mma_warp_id → 0 → acc_consumer_state = self.epilogue_scatter_reduce(tidx, 0 if is_leader_cta else 1, tiled_copy_dK, tCtdK_base, sdK, sI_tile, gdKacc</code> |
| <a id="decision-25038275751f"></a><code>dKGemmKernel.kernel · sI_read_stage</code> | <code>¬(warp_idx == self.tma_warp_id) ∧ ¬(warp_idx == self.sched_warp_id and is_first_cta_in_cluster) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx &lt; self.mma_warp_id ∧ while work_tile.is_valid_tile → 0 → sI_tile = sI&#91;None, sI_read_stage&#93;</code> |
| <a id="decision-1b0ebaaf5470"></a><code>dKGemmKernel.kernel · sI_write_stage</code> | <code>¬(warp_idx == self.tma_warp_id) ∧ ¬(warp_idx == self.sched_warp_id and is_first_cta_in_cluster) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx &lt; self.mma_warp_id ∧ while work_tile.is_valid_tile → 0 → cute.copy(tiled_copy_I, tIgI&#91;None, None, m_tile, token&#93;, tIsI&#91;None, None, sI_write_stage&#93;)</code> |
| <a id="decision-3b52f5ce0f37"></a><code>dKGemmKernel.kernel · sI_write_stage</code> | <code>¬(warp_idx == self.tma_warp_id) ∧ ¬(warp_idx == self.sched_warp_id and is_first_cta_in_cluster) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx &lt; self.mma_warp_id ∧ while work_tile.is_valid_tile ∧ m_tile ∈ cutlass.range_constexpr(min(m_tile_cnt, self.num_I_stage - 1)) → (sI_write_stage + 1) % self.num_I_stage → cute.copy(tiled_copy_I, tIgI&#91;None, None, m_tile + 1, token&#93;, tIsI&#91;None, None, sI_write_stage&#93;)</code> |
| <a id="decision-fb4d0d1dfa30"></a><code>dQdQvGemmKernel.__init__ · self.cluster_shape_mn</code> | <code>(1, 2)</code> |
| <a id="decision-fedd8d1f9231"></a><code>dQdQvGemmKernel.__init__ · self.num_stages_KV</code> | <code>2</code> |
| <a id="decision-5a7045e4aaa1"></a><code>dQdQvGemmKernel.__init__ · self.num_stages_acc</code> | <code>1</code> |
| <a id="decision-08d0564de78f"></a><code>dQdQvGemmKernel.__init__ · self.num_stages_clc</code> | <code>1</code> |
| <a id="decision-d69011c63e47"></a><code>dQdQvGemmKernel.__init__ · self.num_stages_dS</code> | <code>2</code> |
| <a id="decision-231c738005d4"></a><code>dQdQvGemmKernel.kernel · epi_subtile_counter_k</code> | <code>warp_idx &gt;= self.epilogue_warp_ids&#91;0&#93; and warp_idx &lt;= self.epilogue_warp_ids&#91;-1&#93; ∧ while work_tile.is_valid_tile ∧ const_expr(self.compute_dQ) → 0 → epi_buffer_k = epi_subtile_counter_k % self.num_stages_acc</code> |
| <a id="decision-3977cfd1df52"></a><code>dQdQvGemmKernel.kernel · epi_subtile_counter_v</code> | <code>warp_idx &gt;= self.epilogue_warp_ids&#91;0&#93; and warp_idx &lt;= self.epilogue_warp_ids&#91;-1&#93; ∧ while work_tile.is_valid_tile → 0 → epi_buffer = epi_subtile_counter_v % self.num_stages_acc</code> |
| <a id="decision-40fc0beeac53"></a><code>dQdQvGemmKernel.kernel · num_clc_consumer_threads</code> | <code>32 * (1 + cute.size(self.cluster_shape_mn) * (1 + len(self.epilogue_warp_ids) + len(self.kv_load_warp_ids) + 1)) → clc_consumer_group = ThreadCooperativeGroup(num_clc_consumer_threads)</code> |
| <a id="decision-3cf7d6309f57"></a><code>make_mla_fp8_topology · mma</code> | <code>(s.mma_warp_id,) → return PipelineTopology(edges=&#91;PipelineEdge('load_q', PipelineType.TMA_UMMA, stages=load_q_stages, producer_warp_ids=load_k, consu</code> |
| <a id="decision-645391c4fd97"></a><code>make_mla_topology · mma</code> | <code>(s.mma_warp_id,) → return PipelineTopology(edges=&#91;PipelineEdge('load_q', PipelineType.TMA_UMMA, stages=load_q_stages, producer_warp_ids=load_tma, con</code> |
| <a id="decision-48e0f899ee8b"></a><code>test_jit_cache_lock_serializes_redundant_compiles · barrier</code> | <code>tmp_path / 'GO' → child_script.write_text(textwrap.dedent(f"""\n import os, sys, time\n from pathlib import Path\n\n # Stub cute.runtime.load_module</code> |

固定源码示例。[flash_bwd_mla_dk_sm100.py L221](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_bwd_mla_dk_sm100.py#L221) · [flash_bwd_mla_dk_sm100.py L226](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_bwd_mla_dk_sm100.py#L226)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-7e063d22098f"></a><code>&lt;module&gt; · BLOCK_SPARSE_MASK_NAMES</code> | <code>&#91;'causal', 'block_diagonal', 'mini_causal', 'prefix_lm', 'sliding_window', 'dilated_sliding_window', 'document', 'ima'&#93;</code> |
| <a id="decision-1e7e4b95bab5"></a><code>&lt;module&gt; · BLOCK_SPARSE_SEQLEN_CONFIGS</code> | <code>&#91;(&#91;128, 192, 256&#93;, &#91;128, 192, 256&#93;), (&#91;64, 128&#93;, &#91;64, 128&#93;), (&#91;256, 512, 256&#93;, &#91;256, 512, 256&#93;), (&#91;128, 192, 256&#93;, &#91;64, 128, 192&#93;)&#93;</code> |
| <a id="decision-5a56e5c69a33"></a><code>&lt;module&gt; · EXTRA_SCALAR_MASKS</code> | <code>{'packed_aux': cute_packed_mask_aux}</code> |
| <a id="decision-36805b972c67"></a><code>&lt;module&gt; · INITIAL_BLOCKS</code> | <code>4</code> |
| <a id="decision-87a2f0d7115b"></a><code>&lt;module&gt; · K_BLOCK_NUM_BIAS_LARGE</code> | <code>30</code> |
| <a id="decision-7926ba248c4f"></a><code>&lt;module&gt; · K_BLOCK_NUM_BIAS_MEDIUM</code> | <code>30</code> |
| <a id="decision-45da3b720fce"></a><code>&lt;module&gt; · K_BLOCK_NUM_RATE_LARGE</code> | <code>0.1</code> |
| <a id="decision-87c42dd2da21"></a><code>&lt;module&gt; · K_BLOCK_NUM_RATE_MEDIUM</code> | <code>0.2</code> |
| <a id="decision-27abb9a97ddc"></a><code>&lt;module&gt; · STEM_BLOCK_SIZE</code> | <code>128</code> |
| <a id="decision-e0146b8cfba8"></a><code>&lt;module&gt; · VARLEN_BLOCK_SPARSE_SPLITKV_MASKS</code> | <code>&#91;'all_true', 'causal', 'sliding_window', 'prefix_lm', 'block_diagonal'&#93;</code> |
| <a id="decision-08e90d600cdb"></a><code>&lt;module&gt; · VARLEN_BLOCK_SPARSE_SPLITKV_SEQLENS</code> | <code>&#91;(&#91;128&#93;, &#91;2048&#93;), (&#91;96&#93;, &#91;1536&#93;), (&#91;128, 64&#93;, &#91;2048, 1024&#93;), (&#91;1, 128&#93;, &#91;256, 2048&#93;)&#93;</code> |
| <a id="decision-102094b355b5"></a><code>&lt;module&gt; · compiled_kernel_cache</code> | <code>{}</code> |
| <a id="decision-d239a56719bb"></a><code>&lt;module&gt; · compute_block_sparsity.compile_cache</code> | <code>{}</code> |
| <a id="decision-adf5c898c213"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.iterations_qk</code> | <code>self.iterations_qk_latent + self.iterations_qk_rope</code> |
| <a id="decision-c28f9c0e731b"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.iterations_qk</code> | <code>self.iterations_qk_latent + self.iterations_qk_rope</code> |
| <a id="decision-e6f45e100fb6"></a><code>FlashAttentionBenchmark._calculate_flops · block_size</code> | <code>¬(config.is_local) ∧ config.use_mask_mod ∧ ¬(config.mask_mod_name in &#91;'identity', 'identity_partial'&#93;) ∧ ¬(config.mask_mod_name in &#91;'causal', 'block_causal'&#93;) ∧ ¬(config.mask_mod_name == 'sliding_window') ∧ config.mask_mod_name == 'block_diagonal' → 64 → num_blocks = (config.seqlen_k + block_size - 1) // block_size</code> |
| <a id="decision-061da9f74f33"></a><code>FlashAttentionBenchmark._calculate_flops · num_blocks</code> | <code>¬(config.is_local) ∧ config.use_mask_mod ∧ ¬(config.mask_mod_name in &#91;'identity', 'identity_partial'&#93;) ∧ ¬(config.mask_mod_name in &#91;'causal', 'block_causal'&#93;) ∧ ¬(config.mask_mod_name == 'sliding_window') ∧ config.mask_mod_name == 'block_diagonal' → (config.seqlen_k + block_size - 1) // block_size → sparsity_ratio = 1.0 / num_blocks if num_blocks &gt; 1 else 1.0</code> |
| <a id="decision-971bd412ff11"></a><code>FlashAttentionBenchmark._create_tensors · tensors</code> | <code>¬(config.use_varlen) → {'q': q.contiguous(), 'k': k.contiguous(), 'v': v.contiguous(), 'out': out.contiguous(), 'lse': lse.contiguous()} → tensors&#91;'learnable_sink'&#93; = learnable_sink.contiguous()</code> |
| <a id="decision-2e601a4892ea"></a><code>FlashAttnVarlenFunc.forward · aux_scalars</code> | <code>tuple(aux_scalars) if aux_scalars else None → aux_scalars / tuple(aux_scalars) / None / out, lse, p, row_max = _flash_attn_fwd(q, k, v, qv=qv, cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k, seqused_q=seqused_q,</code> |
| <a id="decision-59b2084e3547"></a><code>MLAConfig.correction_reg_num · return</code> | <code>256 if self.is_fp8 else 208 → self.is_fp8 / 256 / 208</code> |
| <a id="decision-25ab9e36cd4c"></a><code>MLAConfig.iterations_qk · return</code> | <code>self.iterations_qk_latent + self.iterations_qk_rope</code> |
| <a id="decision-980a34cfa095"></a><code>MLAConfig.other_reg_num · return</code> | <code>48 if self.is_fp8 else 96 → self.is_fp8 / 48 / 96</code> |
| <a id="decision-91ceb3c30455"></a><code>_compile_mla_kernel · kernel_obj</code> | <code>BlackwellMultiLatentAttentionForwardFP8(config, fusion=fusion) if is_fp8 else BlackwellMultiLatentAttentionForward(config, fusion=fusion) → is_fp8 / BlackwellMultiLatentAttentionForwardFP8(config, fusion=fusion) / BlackwellMultiLatentAttentionForward(config, fusion=fusion) / compiled_kernel = cute.compile(kernel_obj, q_latent_fake, q_rope_fake, c_latent_fake, c_rope_fake, page_table_fake, o_fake, lse_fa</code> |
| <a id="decision-c1162a1f96a3"></a><code>_generate_varlen_inputs · cu_total_m_blocks</code> | <code>&#91;0&#93; → cu_total_m_blocks.append(cu_total_m_blocks&#91;-1&#93; + num_m)</code> |
| <a id="decision-bfd12e473a86"></a><code>_get_compiled_mla_kernel · block_split_kvs_fake</code> | <code>¬(is_var_split_kv) → None → compiled_kernel = cute.compile(kernel_obj, q_latent_fake, q_rope_fake, c_latent_fake, c_rope_fake, page_table_fake, o_fake, lse_fa</code> |
| <a id="decision-c3812f6639af"></a><code>_get_curr_blocksparse_tensors_varlen · curr_full_block_idx</code> | <code>¬(const_expr(full_block_cnt is not None)) → None → return (curr_mask_block_cnt, curr_mask_block_idx, curr_full_block_cnt, curr_full_block_idx)</code> |
| <a id="decision-9532fbcadb43"></a><code>_install_patched_ptx_loader._load_cuda_library · cuda_load_args</code> | <code>&#91;pointer_to_pointer_to_library, pointer_to_device_id, pointer_to_err&#93; → packed_args = (ctypes.c_void_p * len(cuda_load_args))()</code> |
| <a id="decision-597a850ad045"></a><code>_kv_prep_reference · nblock</code> | <code>b ∈ range(num_batch) → (seqlen_b + stem_block_size - 1) // stem_block_size → range(nblock)</code> <br> <code>b ∈ range(num_batch) → k_padded // stem_block_size → range(nblock)</code> |
| <a id="decision-b88ad98ba2d6"></a><code>_make_block_sparse_tensors · cu_total_m_blocks_list</code> | <code>cu_seqlens_q is not None → &#91;0&#93; → cu_total_m_blocks_list.append(cu_total_m_blocks_list&#91;-1&#93; + num_m_blocks)</code> |
| <a id="decision-aae918bd2615"></a><code>_setup_paged_fp8_data · num_blocks_per_req</code> | <code>(seq_len + kv_block_size - 1) // kv_block_size → total_blocks = num_batch * num_blocks_per_req</code> |
| <a id="decision-13299b58c635"></a><code>benchmark_recompute_wu_varlen()</code> | <code>benchmark_recompute_wu_varlen() → 正常落尾返回 None</code> |
| <a id="decision-be1ae0c4ec63"></a><code>call_score_mod · aux_tensors</code> | <code>aux_data.tensors if aux_data.tensors is not None else () → aux_data.tensors is not None / aux_data.tensors / () / return score_mod(score, batch_idx, head_idx, q_idx=q_idx, kv_idx=kv_idx, seqlen_info=seqlen_info, aux_tensors=aux_tensors, aux_sca</code> |
| <a id="decision-83401695c877"></a><code>call_score_mod_bwd · aux_tensors</code> | <code>aux_data.tensors if aux_data.tensors is not None else () → aux_data.tensors is not None / aux_data.tensors / () / return score_mod_bwd(grad, score, batch_idx, head_idx, q_idx=q_idx, kv_idx=kv_idx, seqlen_info=seqlen_info, aux_tensors=aux_tensor</code> |
| <a id="decision-3671850a4ae1"></a><code>compute_reference_flex_attn · block_mask_kwargs</code> | <code>{} → block_mask_kwargs&#91;'BLOCK_SIZE'&#93; = block_size</code> |
| <a id="decision-6f3b997b666e"></a><code>cute_block_diagonal_mask_vec · block_m</code> | <code>m_idx&#91;0&#93; // block_size → lo = block_m * block_size - n_idx&#91;0&#93;</code> |
| <a id="decision-89b95c342850"></a><code>cute_dsl_mla_decode · out_tensor</code> | <code>out if out is not None else o_k → out is not None / out / o_k / return (out_tensor, lse if lse is not None else lse_k)</code> |
| <a id="decision-ad3d4378f6b1"></a><code>flex_block_diagonal_mask · block_size</code> | <code>128 → return q_idx // block_size == kv_idx // block_size</code> |
| <a id="decision-ef577d109646"></a><code>score_mod_block_diagonal · kv_block</code> | <code>kv_idx // 64 → mask = operator.eq(q_block, kv_block)</code> |
| <a id="decision-475f9e51d472"></a><code>score_mod_block_diagonal · q_block</code> | <code>q_idx // 64 → mask = operator.eq(q_block, kv_block)</code> |

固定源码示例。[score_mod_definitions.py L127](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/score_mod_definitions.py#L127) · [benchmark_mask_mod.py L468](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/cute/benchmark_mask_mod.py#L468)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-3f18420cdaa4"></a><code>BatchMLADecodeCuteDSLWrapper.run · block_split_kvs</code> | <code>None → compiled_kernel(q_latent_k, q_rope_k, c_latent_k, c_rope_k, page_table_k, o_k, lse_k, workspace_bytes, Int32(split_kv), cache_seqs</code> |
| <a id="decision-2ce883c1e5b2"></a><code>BatchPODWithPagedKVCacheWrapper.run · rope_scale_d</code> | <code>rope_scale_d is None → 1.0 → module_getter.run_tensor(self._float_workspace_buffer_p, self._int_workspace_buffer_p, self._plan_info_p, q_p, k_cache_p, v_cache_</code> |
| <a id="decision-3cef68eb654d"></a><code>BatchPODWithPagedKVCacheWrapper.run · rope_scale_p</code> | <code>rope_scale_p is None → 1.0 → module_getter.run_tensor(self._float_workspace_buffer_p, self._int_workspace_buffer_p, self._plan_info_p, q_p, k_cache_p, v_cache_</code> |
| <a id="decision-89159741024b"></a><code>BatchPODWithPagedKVCacheWrapper.run · sm_scale_p</code> | <code>sm_scale_p is None → 1.0 / math.sqrt(head_dim) → module_getter.run_tensor(self._float_workspace_buffer_p, self._int_workspace_buffer_p, self._plan_info_p, q_p, k_cache_p, v_cache_</code> |
| <a id="decision-31581b5d6a90"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.num_compute_warps</code> | <code>4 → self.tmem_ptr_sync_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=self.threads_per_warp + self.threads_per_warp * self.num_</code> |
| <a id="decision-8d77f1583e0a"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16._setup_attributes · self.mma_s_stage</code> | <code>2 → self.tmem_o_offset = self.mma_s_stage * self.mma_qk_tiler&#91;1&#93; // self.warps_in_n</code> |
| <a id="decision-c150f9776405"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16._tmem_load_partition · cta_pv_tiler</code> | <code>(self.mma_pv_tiler&#91;0&#93; // self.cluster_shape_mnk&#91;0&#93;, self.mma_pv_tiler&#91;1&#93;, self.mma_pv_tiler&#91;2&#93;) → cta_pv_tiler_mn = cute.select(cta_pv_tiler, mode=&#91;0, 1&#93;)</code> |
| <a id="decision-93d2ccba08ec"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.reduction_kernel · element_idx</code> | <code>i ∈ range(local_split_kv) ∧ j ∈ cutlass.range_constexpr(elements_per_thread) → tidx + j * self.threads_per_warp * self.num_compute_warps → rAccO&#91;j&#93; += gAccO&#91;i, element_idx&#93; * smem_lse_scale&#91;i&#93;</code> |
| <a id="decision-8547788bd970"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.num_total_compute_warps</code> | <code>self.num_compute_warps + len(self.second_compute_warp_ids) → self.tmem_ptr_sync_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=self.threads_per_warp * 2 + self.threads_per_warp * self.</code> |
| <a id="decision-00e0b64b961c"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.tmem_corr_stage_cols</code> | <code>4</code> |
| <a id="decision-b854715cd652"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8._setup_attributes · self.mma_s_stage</code> | <code>2 → self.tmem_o_offset = self.mma_s_stage * self.mma_qk_tiler&#91;1&#93; // self.warps_in_n</code> |
| <a id="decision-239cd752eb90"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8._tmem_load_partition · cta_pv_tiler</code> | <code>(self.mma_pv_tiler&#91;0&#93; // self.cluster_shape_mnk&#91;0&#93;, self.mma_pv_tiler&#91;1&#93;, self.mma_pv_tiler&#91;2&#93;) → cta_pv_tiler_mn = cute.select(cta_pv_tiler, mode=&#91;0, 1&#93;)</code> |
| <a id="decision-a11227188c04"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.reduction_kernel · element_idx</code> | <code>i ∈ range(local_split_kv) ∧ j ∈ cutlass.range_constexpr(elements_per_thread) → tidx + j * self.threads_per_warp * self.num_compute_warps → rAccO&#91;j&#93; += gAccO&#91;i, element_idx&#93; * smem_lse_scale&#91;i&#93;</code> |
| <a id="decision-89f3b5ac65f8"></a><code>BlockSparseAttentionWrapper.run · rope_scale</code> | <code>rope_scale is None → 1.0 → self._cached_module.paged_run(self._float_workspace_buffer, self._int_workspace_buffer, self._plan_info, q, k, v, self._qo_indptr,</code> |
| <a id="decision-1c2dbb4aeda4"></a><code>BlockSparseAttentionWrapper.run · sm_scale</code> | <code>sm_scale is None → 1.0 / math.sqrt(q.size(-1)) → self._cached_module.paged_run(self._float_workspace_buffer, self._int_workspace_buffer, self._plan_info, q, k, v, self._qo_indptr,</code> |
| <a id="decision-6e9bd36473c5"></a><code>CpasyncGatherKVManager.create · async_copy_elems</code> | <code>universal_copy_bits // dtype.width → assert gmem_k_block_size % async_copy_elems == 0</code> |
| <a id="decision-3970a269d7b4"></a><code>CpasyncGatherKVManager.create · dtype_bytes</code> | <code>dtype.width // 8 → gmem_k_block_size = math.gcd(hdim, hdim_v // num_hdimv_splits // cta_group_size, 128 // dtype_bytes)</code> |
| <a id="decision-01248a33a7e5"></a><code>CpasyncGatherKVManager.create · gmem_threads_per_row</code> | <code>gmem_k_block_size // async_copy_elems → assert cute.arch.WARP_SIZE % gmem_threads_per_row == 0</code> |
| <a id="decision-8ab3f3f4fa7d"></a><code>CpasyncGatherKVManager.create · topk_indices_per_thread</code> | <code>tile_n // num_threads → rTopk = cute.make_rmem_tensor((topk_indices_per_thread,), Int32)</code> |
| <a id="decision-4cf3e111de70"></a><code>FlashAttentionBenchmark._validate_config · alignment</code> | <code>16 // config.dtype.itemsize → assert config.headdim % alignment == 0, f'headdim must be divisible by {alignment}'</code> |
| <a id="decision-4b4fb1bd4844"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.tmem_kv_acc_stages</code> | <code>1 → self.tmem_q_state_offset = self.tmem_state_offset + self.tmem_kv_acc_stages * 128</code> |
| <a id="decision-1d8393f23e01"></a><code>MLAConfig.correction_factor_offset · return</code> | <code>self.tmem_o_offset + self.latent_dim // self.warps_in_n</code> |
| <a id="decision-fff47f3fd7b2"></a><code>MLAConfig.tmem_o_offset · return</code> | <code>self.mma_s_stage * self.mma_qk_tiler&#91;1&#93; // self.warps_in_n</code> |
| <a id="decision-a633c5ca618b"></a><code>MLACorrectionRole._tmem_load_partition · cta_pv_tiler</code> | <code>(self.mma_pv_tiler&#91;0&#93; // self.cluster_shape_mnk&#91;0&#93;, self.mma_pv_tiler&#91;1&#93;, self.mma_pv_tiler&#91;2&#93;) → cta_pv_tiler_mn = cute.select(cta_pv_tiler, mode=&#91;0, 1&#93;)</code> |
| <a id="decision-c55f30ad48ec"></a><code>MLALoaderRole._read_v_page_indices · page_per_tile</code> | <code>self.mma_pv_tiler&#91;2&#93; * self.iterations_pv_k // self.page_size → k_idx = cute.make_rmem_tensor(cute.make_layout(page_per_tile), cutlass.Int32)</code> |
| <a id="decision-d77210761fe1"></a><code>PagedKVManager.create · async_copy_elems</code> | <code>universal_copy_bits // dtype.width → assert gmem_k_block_size % async_copy_elems == 0</code> |
| <a id="decision-89a91347fc75"></a><code>PagedKVManager.create · dtype_bytes</code> | <code>dtype.width // 8 → gmem_k_block_size = math.gcd(head_dim_padded, head_dim_v_padded, 128 // dtype_bytes)</code> |
| <a id="decision-c3879d7a5684"></a><code>PagedKVManager.create · gmem_threads_per_row</code> | <code>gmem_k_block_size // async_copy_elems → assert cute.arch.WARP_SIZE % gmem_threads_per_row == 0</code> |
| <a id="decision-b2015bdc1d21"></a><code>PagedKVManager.create · page_entry_per_thread</code> | <code>n_block_size // num_threads → tPrPage = cute.make_rmem_tensor((page_entry_per_thread,), Int32)</code> |
| <a id="decision-046fae1013c9"></a><code>VariableBlockSparseAttentionWrapper.run · rope_scale</code> | <code>rope_scale is None → 1.0 → self._cached_module.paged_run(self._float_workspace_buffer, self._int_workspace_buffer, self._plan_info, q, k, v, self._qo_indptr,</code> |
| <a id="decision-686edc1d76f4"></a><code>VariableBlockSparseAttentionWrapper.run · sm_scale</code> | <code>sm_scale is None → 1.0 / math.sqrt(q.size(-1)) → self._cached_module.paged_run(self._float_workspace_buffer, self._int_workspace_buffer, self._plan_info, q, k, v, self._qo_indptr,</code> |
| <a id="decision-4488e2ecacdd"></a><code>_get_split_kv_and_workspace_size · mma_qk_tile_m</code> | <code>128 → fold_sq_ratio = BlackwellMultiHeadLatentAttentionForwardFP16.compute_fold_sq_ratio(H, q_len, mma_qk_tile_m)</code> |
| <a id="decision-21dd0a4ffb36"></a><code>_make_mla_fake_tensors · block_split_kvs_fake</code> | <code>¬(is_var_split_kv) → None → return (q_latent_fake, q_rope_fake, c_latent_fake, c_rope_fake, page_table_fake, o_fake, lse_fake, workspace_fake, cache_seqs_fake</code> |
| <a id="decision-799e24e2e873"></a><code>cute_dsl_mla_decode · block_split_kvs</code> | <code>None → compiled_kernel(q_latent_k, q_rope_k, c_latent_k, c_rope_k, page_table_k, o_k, lse_k, workspace_bytes, Int32(split_kv), cache_seqs</code> |
| <a id="decision-a067f38a1c7c"></a><code>dKGemmKernel.__call__ · self.num_I_stage</code> | <code>2 → self.I_smem_layout_staged = cute.make_layout((self.mma_tiler_dK&#91;0&#93; // self.atom_thr_size, self.num_I_stage))</code> |
| <a id="decision-f891c272a2bd"></a><code>dKGemmKernel.__call__ · self.num_dS_stage</code> | <code>(smem_capacity // self.occupancy - (mbar_helpers_bytes + dK_bytes + Q_bytes + I_bytes)) // dS_bytes_per_stage → dS_bytes = self.num_dS_stage * dS_bytes_per_stage</code> |
| <a id="decision-e62929f395e9"></a><code>dKGemmKernel.check_can_implement.check_contiguous_16B_alignment · num_contiguous_elements</code> | <code>16 * 8 // dtype.width → return num_major_elements % num_contiguous_elements == 0</code> |

固定源码示例。[paged_kv.py L67](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/paged_kv.py#L67) · [paged_kv.py L68](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/paged_kv.py#L68)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-8aa764567d8d"></a><code>AttentionMask.apply_mask · acc_shape</code> | <code>(self.tile_m, self.tile_n) → cS = cute.make_identity_tensor(acc_shape if not self.swap_AB else acc_shape&#91;::-1&#93;)</code> |
| <a id="decision-42056a1353a7"></a><code>AttentionMask.apply_mask · mma_m_idx</code> | <code>¬(const_expr(not mask_causal and (not mask_local) and (mask_mod is None))) ∧ ¬(const_expr(not mask_causal and (not mask_local) and (mask_mod is not None))) ∧ const_expr(not self.swap_AB) ∧ const_expr(self.qhead_per_kvhead_packgqa != 1) → (m_block * self.tile_m + tScS_mn&#91;tidx % threads_per_row, 0&#93;&#91;0&#93;) // self.qhead_per_kvhead_packgqa → row_idx = 〈x〉(mma_m_idx, r % threads_per_row, width=threads_per_row)；x 取 shuffle_sync、utils.shuffle_sync</code> |
| <a id="decision-9335f3f28e9a"></a><code>AttentionMask.apply_mask · n_block</code> | <code>n_block &lt; 0 → 0 → seqlenk_col_limit = self.seqlen_k - n_block * self.tile_n - thr_col_offset</code> |
| <a id="decision-ce234f0f8ea2"></a><code>BatchDecodePagedCuteDSLWrapper.run · expected_lse_shape</code> | <code>use_lse → (self._batch_size, q_len_per_req, self._num_qo_heads) → lse.shape == expected_lse_shape</code> |
| <a id="decision-070c869d7176"></a><code>BlackwellFusedMultiHeadAttentionBackwardDKDVKernel.epilogue · epi_tile_dKV</code> | <code>(self.cta_tiler&#91;1&#93;, epi_cols_dKV) → gdV_tma_epi = cute.local_tile(gdV_tma, epi_tile_dKV, (0, None))</code> |
| <a id="decision-ba1208ad34e8"></a><code>BlackwellFusedMultiHeadAttentionForward.__call__ · stride_b_kv</code> | <code>0 → k_layout = cute.make_layout((s_k_all, d, ((h_r, h_k), b_kv)), stride=(d * h_k, 1, ((0, d), stride_b_kv)))</code> <br> <code>h_k64 * s_k64 * d64 if cum_seqlen_k is None else 0 → cum_seqlen_k is None / h_k64 * s_k64 * d64 / 0 / k_layout = cute.make_layout((s_k_total, d, ((h_r, h_k), b)), stride=(d64 * h_k64, 1, ((0, d64), stride_b_kv)))</code> |
| <a id="decision-88f76978a2f0"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · mma_qk_tiler_k</code> | <code>self.rope_dim if self.seq_len_q == 1 else self.rope_dim * 2 → self.seq_len_q == 1 / self.rope_dim / self.rope_dim * 2 / self.mma_qk_tiler = (self.mma_qk_tiler_mn&#91;0&#93;, self.mma_qk_tiler_mn&#91;1&#93;, mma_qk_tiler_k)</code> |
| <a id="decision-6be055c6d49a"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.compute_warp_ids</code> | <code>(0, 1, 2, 3) → self.threads_per_cta = self.threads_per_warp * len((self.mma_warp_id, self.load_tma_warp_id, self.load_pt_warp_id, *self.compute_w</code> |
| <a id="decision-ed9f64eef977"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.correction_warp_ids</code> | <code>(4, 5, 6, 7) → self.threads_per_cta = self.threads_per_warp * len((self.mma_warp_id, self.load_tma_warp_id, self.load_pt_warp_id, *self.compute_w</code> |
| <a id="decision-d85f21d86662"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.empty_warp_ids</code> | <code>(11,) → self.threads_per_cta = self.threads_per_warp * len((self.mma_warp_id, self.load_tma_warp_id, self.load_pt_warp_id, *self.compute_w</code> |
| <a id="decision-be131091362a"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.iterations_pv_k</code> | <code>self.mma_qk_tiler&#91;1&#93; // self.mma_pv_tiler&#91;2&#93;</code> |
| <a id="decision-9f20627f4132"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.iterations_pv_n</code> | <code>self.latent_dim // self.mma_pv_tiler&#91;1&#93;</code> |
| <a id="decision-3c15874bedf2"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.iterations_qk_latent</code> | <code>self.latent_dim // self.mma_qk_tiler&#91;2&#93; → self.iterations_qk = self.iterations_qk_latent + self.iterations_qk_rope</code> |
| <a id="decision-ecfa86124be9"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.iterations_qk_rope</code> | <code>mma_qk_tiler_k // self.mma_qk_tiler&#91;2&#93; → self.iterations_qk = self.iterations_qk_latent + self.iterations_qk_rope</code> |
| <a id="decision-1d41a9174196"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.load_pt_warp_id</code> | <code>10 → self.threads_per_cta = self.threads_per_warp * len((self.mma_warp_id, self.load_tma_warp_id, self.load_pt_warp_id, *self.compute_w</code> |
| <a id="decision-0425db0099d5"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.load_tma_warp_id</code> | <code>9 → self.threads_per_cta = self.threads_per_warp * len((self.mma_warp_id, self.load_tma_warp_id, self.load_pt_warp_id, *self.compute_w</code> |
| <a id="decision-ead4629d8d02"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.mma_pv_tiler</code> | <code>(self.mma_pv_tiler_mn&#91;0&#93;, self.mma_pv_tiler_mn&#91;1&#93;, self.mma_qk_tiler&#91;1&#93; * self.mma_qk_tiler&#91;2&#93; // self.mma_pv_tiler_mn&#91;1&#93;) → self.iterations_pv_k = self.mma_qk_tiler&#91;1&#93; // self.mma_pv_tiler&#91;2&#93;</code> |
| <a id="decision-d9b7d3a92e62"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.mma_qk_rope_tiler</code> | <code>(self.mma_qk_tiler_mn&#91;0&#93;, self.mma_qk_tiler_mn&#91;1&#93;, self.rope_dim)</code> |
| <a id="decision-dd087fae8cff"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.mma_qk_tiler</code> | <code>(self.mma_qk_tiler_mn&#91;0&#93;, self.mma_qk_tiler_mn&#91;1&#93;, mma_qk_tiler_k) → self.mma_pv_tiler = (self.mma_pv_tiler_mn&#91;0&#93;, self.mma_pv_tiler_mn&#91;1&#93;, self.mma_qk_tiler&#91;1&#93; * self.mma_qk_tiler&#91;2&#93; // self.mma_pv_</code> |
| <a id="decision-b11eba709c58"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.mma_warp_id</code> | <code>8 → self.threads_per_cta = self.threads_per_warp * len((self.mma_warp_id, self.load_tma_warp_id, self.load_pt_warp_id, *self.compute_w</code> |
| <a id="decision-e8500b2adaf1"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.threads_per_cta</code> | <code>self.threads_per_warp * len((self.mma_warp_id, self.load_tma_warp_id, self.load_pt_warp_id, *self.compute_warp_ids, *self.correction_warp_ids, *self.empty_warp_ids))</code> |
| <a id="decision-53ac1960a44f"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.threads_per_warp</code> | <code>32 → self.threads_per_cta = self.threads_per_warp * len((self.mma_warp_id, self.load_tma_warp_id, self.load_pt_warp_id, *self.compute_w</code> |
| <a id="decision-65ff4616201d"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.__init__ · self.warps_in_n</code> | <code>2</code> |
| <a id="decision-a8e5cc08ef2b"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.compute · first_mask_tile_idx</code> | <code>k_tile_total - mask_tile_count → k_tile_count &gt; 1 and k_index &lt; first_mask_tile_idx</code> |
| <a id="decision-f1cc631d3b9b"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.compute · k_tile_count</code> | <code>while k_tile_count &gt; 1 and k_index &lt; first_mask_tile_idx → k_tile_count - 1 → k_tile_count &gt; 1</code> |
| <a id="decision-4b7d5a4e7c34"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.compute · mask_tile_count</code> | <code>(self.seq_len_q - 2 + tile_n - 1) // tile_n + 1 → first_mask_tile_idx = k_tile_total - mask_tile_count</code> |
| <a id="decision-252beef13e73"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.correction · k_tile_count</code> | <code>while k_tile_count &gt; 0 → k_tile_count - 1 → k_tile_count == 0</code> |
| <a id="decision-e4954cd9cc7f"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.load_page_table · page_per_tile</code> | <code>self.mma_qk_tiler&#91;1&#93; // self.page_size → elem_per_thread = cute.ceil_div(page_per_tile, self.threads_per_warp)</code> |
| <a id="decision-877bd462c63f"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.load_tma_v_one_k_tile · page_per_tile</code> | <code>self.mma_pv_tiler&#91;2&#93; * self.iterations_pv_k // self.page_size → page_per_subtile = ceil_div(page_per_tile, self.iterations_pv_k)</code> |
| <a id="decision-30545611574d"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.make_paged_tiled_tma_atom · page_tile_size</code> | <code>min(self.page_size, cta_mn) if is_k_load else min(self.page_size, mma_tiler&#91;1&#93;) → is_k_load / min(self.page_size, cta_mn) / min(self.page_size, mma_tiler&#91;1&#93;) / cta_v_map = cute.zipped_divide(cta_v_map, (page_tile_size, mma_tiler&#91;1&#93;) if is_k_load else (cta_mn, page_tile_size))</code> |
| <a id="decision-1e2e2a0b6776"></a><code>BlackwellMultiHeadLatentAttentionForwardFP16.split_kv_kernel · mma_tile_coord_v</code> | <code>bidx % cute.size(tiled_mma_qk.thr_id.shape) → is_leader_cta = mma_tile_coord_v == 0</code> |
| <a id="decision-aec6369d04c5"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · mma_qk_tiler_k</code> | <code>self.rope_dim * 2 → self.mma_qk_tiler = (self.mma_qk_tiler_mn&#91;0&#93;, self.mma_qk_tiler_mn&#91;1&#93;, mma_qk_tiler_k)</code> |
| <a id="decision-bab9a9b00aac"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.compute_warp_ids</code> | <code>(0, 1, 2, 3) → self.threads_per_cta = self.threads_per_warp * len((self.mma_qk_warp_id, self.load_tma_k_warp_id, self.load_tma_v_warp_id, *self.c</code> |
| <a id="decision-0b0bfd8c23c3"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.correction_warp_ids</code> | <code>(4, 5, 6, 7) → self.threads_per_cta = self.threads_per_warp * len((self.mma_qk_warp_id, self.load_tma_k_warp_id, self.load_tma_v_warp_id, *self.c</code> |
| <a id="decision-5612fbaac9ee"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.iterations_pv_k</code> | <code>self.mma_qk_tiler&#91;1&#93; // self.mma_pv_tiler&#91;2&#93;</code> |
| <a id="decision-7bfb0b1b9778"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.iterations_pv_n</code> | <code>self.latent_dim // self.mma_pv_tiler&#91;1&#93;</code> |
| <a id="decision-928cf9358d25"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.iterations_qk_latent</code> | <code>self.latent_dim // self.mma_qk_tiler&#91;2&#93; → self.iterations_qk = self.iterations_qk_latent + self.iterations_qk_rope</code> |
| <a id="decision-583cfb09f63c"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.load_tma_k_warp_id</code> | <code>9 → self.threads_per_cta = self.threads_per_warp * len((self.mma_qk_warp_id, self.load_tma_k_warp_id, self.load_tma_v_warp_id, *self.c</code> |
| <a id="decision-50ac2a47ec94"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.load_tma_v_warp_id</code> | <code>10 → self.threads_per_cta = self.threads_per_warp * len((self.mma_qk_warp_id, self.load_tma_k_warp_id, self.load_tma_v_warp_id, *self.c</code> |
| <a id="decision-15936591ee3a"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.mma_pv_tiler</code> | <code>(self.mma_pv_tiler_mn&#91;0&#93;, self.mma_pv_tiler_mn&#91;1&#93;, self.mma_qk_tiler&#91;1&#93; * self.mma_qk_tiler&#91;2&#93; // self.mma_pv_tiler_mn&#91;1&#93;) → self.iterations_pv_k = self.mma_qk_tiler&#91;1&#93; // self.mma_pv_tiler&#91;2&#93;</code> |
| <a id="decision-21b8fa6a4716"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.mma_pv_warp_id</code> | <code>11 → self.threads_per_cta = self.threads_per_warp * len((self.mma_qk_warp_id, self.load_tma_k_warp_id, self.load_tma_v_warp_id, *self.c</code> |
| <a id="decision-d33acf66fb67"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.mma_qk_rope_tiler</code> | <code>(self.mma_qk_tiler_mn&#91;0&#93;, self.mma_qk_tiler_mn&#91;1&#93;, self.rope_dim)</code> |
| <a id="decision-fb6c44262f3c"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.mma_qk_tiler</code> | <code>(self.mma_qk_tiler_mn&#91;0&#93;, self.mma_qk_tiler_mn&#91;1&#93;, mma_qk_tiler_k) → self.mma_pv_tiler = (self.mma_pv_tiler_mn&#91;0&#93;, self.mma_pv_tiler_mn&#91;1&#93;, self.mma_qk_tiler&#91;1&#93; * self.mma_qk_tiler&#91;2&#93; // self.mma_pv_</code> |
| <a id="decision-071aa5f13494"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.mma_qk_warp_id</code> | <code>8 → self.threads_per_cta = self.threads_per_warp * len((self.mma_qk_warp_id, self.load_tma_k_warp_id, self.load_tma_v_warp_id, *self.c</code> |
| <a id="decision-469a026dfdc7"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.num_compute_warps</code> | <code>4 → self.num_total_compute_warps = self.num_compute_warps + len(self.second_compute_warp_ids)</code> |
| <a id="decision-9fd5ec2e5433"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.second_compute_warp_ids</code> | <code>(12, 13, 14, 15) → self.num_total_compute_warps = self.num_compute_warps + len(self.second_compute_warp_ids)</code> |
| <a id="decision-2ced942c8ac8"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.threads_per_warp</code> | <code>32 → self.threads_per_cta = self.threads_per_warp * len((self.mma_qk_warp_id, self.load_tma_k_warp_id, self.load_tma_v_warp_id, *self.c</code> |
| <a id="decision-f051ab0ffe1b"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.__init__ · self.warps_in_n</code> | <code>2</code> |
| <a id="decision-fa92fcb2cc11"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.compute · first_mask_tile_idx</code> | <code>k_tile_total - mask_tile_count → k_tile_count &gt; 0 and k_index &lt; first_mask_tile_idx</code> |
| <a id="decision-68b48f3aa02e"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.compute · is_local_last_tile</code> | <code>while k_tile_count &gt; 0 and k_index &lt; first_mask_tile_idx → False if cutlass.const_expr(common_params.mAccO is None) else k_tile_count == 1 → cutlass.const_expr(common_params.mAccO is None) / False / k_tile_count == 1 / mma_s_consumer_state, p_mma_producer_state, p_cor_producer_state, row_max, row_sum, correction_factor = self.softmax(common_params</code> |
| <a id="decision-a16d0357047a"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.compute · k_tile_count</code> | <code>cutlass.const_expr(is_second_compute_warp) → k_tile_count // 2 → k_tile_count = (k_tile_count + 1) // 2</code> <br> <code>while k_tile_count &gt; 0 and k_index &lt; first_mask_tile_idx → k_tile_count - 1 → k_tile_count &gt; 0</code> <br> <code>while k_tile_count &gt; 0 → k_tile_count - 1 → k_tile_count &gt; 0</code> <br> <code>¬(cutlass.const_expr(is_second_compute_warp)) → (k_tile_count + 1) // 2 → k_tile_count &gt; 0 and k_index &lt; first_mask_tile_idx</code> |
| <a id="decision-033244e8e858"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.compute · mask_tile_count</code> | <code>(self.seq_len_q - 2 + tile_n - 1) // tile_n + 1 → first_mask_tile_idx = k_tile_total - mask_tile_count</code> |
| <a id="decision-f4bd6b131195"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.correction · k_tile_count</code> | <code>while k_tile_count &gt; 0 → k_tile_count - 1 → k_tile_count == 0</code> |
| <a id="decision-8ab86277c3ae"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.load_tma_v_one_k_tile · page_per_tile</code> | <code>self.mma_pv_tiler&#91;2&#93; * self.iterations_pv_k // self.page_size → page_per_subtile = ceil_div(page_per_tile, self.iterations_pv_k)</code> |
| <a id="decision-9d85ad28a42f"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.make_paged_tiled_tma_atom · page_tile_size</code> | <code>min(self.page_size, cta_mn) if is_k_load else min(self.page_size, mma_tiler&#91;1&#93;) → is_k_load / min(self.page_size, cta_mn) / min(self.page_size, mma_tiler&#91;1&#93;) / cta_v_map = cute.zipped_divide(cta_v_map, (page_tile_size, mma_tiler&#91;1&#93;) if is_k_load else (cta_mn, page_tile_size))</code> |
| <a id="decision-cecdc7ce1314"></a><code>BlackwellMultiHeadLatentAttentionForwardFP8.split_kv_kernel · mma_tile_coord_v</code> | <code>bidx % cute.size(tiled_mma_qk.thr_id.shape) → is_leader_cta = mma_tile_coord_v == 0</code> |
| <a id="decision-094dca317357"></a><code>BlackwellMultiLatentAttentionForward.split_kv_kernel · mma_tile_coord_v</code> | <code>bidx % cute.size(tiled_mma_qk.thr_id.shape) → is_leader_cta = mma_tile_coord_v == 0</code> |
| <a id="decision-045327df65c5"></a><code>BlackwellMultiLatentAttentionForwardFP8.split_kv_kernel · mma_tile_coord_v</code> | <code>bidx % cute.size(tiled_mma_qk.thr_id.shape) → is_leader_cta = mma_tile_coord_v == 0</code> |
| <a id="decision-7ce7c8f6d436"></a><code>ChunkDeltaRuleFwdH.__init__ · self.kv_mma_tiler</code> | <code>(self.BV, self.BK, self.BT)</code> |
| <a id="decision-b2530ffe4052"></a><code>ChunkDeltaRulePreScanFused.__init__ · self.kv_mma_tiler</code> | <code>(self.BV, self.BK, self.BT)</code> |
| <a id="decision-4ebc43d27557"></a><code>CpasyncGatherKVManager.load_X · cta_tile_n</code> | <code>self.tile_n if const_expr(transpose) else self.tile_n // self.cta_group_size → const_expr(transpose) / self.tile_n / self.tile_n // self.cta_group_size / sX_nd_layout = cute.make_ordered_layout((cta_tile_n, head_dim), order=order)</code> |
| <a id="decision-e792e9262cf3"></a><code>FlashAttentionBenchmark._compile_kernel · aux_tensors_cute</code> | <code>'aux_tensors' in tensors → &#91;&#93; → aux_tensors_cute.append(buf.mark_layout_dynamic(leading_dim=2))</code> |
| <a id="decision-cfb421eb7813"></a><code>FlashAttentionBenchmark._create_tensors · n_blocks_k</code> | <code>config.use_mask_mod ∧ blocksparse_torch_tensors is not None ∧ config.verbose ∧ config.use_varlen ∧ i ∈ range(config.batch_size) → (seq_len_k + config.tile_n - 1) // config.tile_n → max_blocks += n_blocks_q * n_blocks_k * config.nheads</code> <br> <code>config.use_mask_mod ∧ blocksparse_torch_tensors is not None ∧ config.verbose ∧ ¬(config.use_varlen) → (config.seqlen_k + config.tile_n - 1) // config.tile_n → max_blocks = n_blocks_k * n_blocks_q * config.nheads * config.batch_size</code> |
| <a id="decision-a1132077a886"></a><code>FlashAttentionBenchmark._create_tensors · n_blocks_q</code> | <code>config.use_mask_mod ∧ blocksparse_torch_tensors is not None ∧ config.verbose ∧ config.use_varlen ∧ i ∈ range(config.batch_size) → (seq_len_q + config.tile_m - 1) // config.tile_m → max_blocks += n_blocks_q * n_blocks_k * config.nheads</code> <br> <code>config.use_mask_mod ∧ blocksparse_torch_tensors is not None ∧ config.verbose ∧ ¬(config.use_varlen) → (config.seqlen_q + config.tile_m - 1) // config.tile_m → max_blocks = n_blocks_k * n_blocks_q * config.nheads * config.batch_size</code> |
| <a id="decision-a18fd53de456"></a><code>GatedDeltaNetChunkedKernel.__init__ · self.tma_qkv_warp_id</code> | <code>9 → self.threads_per_cta = 32 * (len((self.mma_warp_id, self.tma_qkv_warp_id, self.load_gate_beta_warp_id, self.epilogue_warp_id)) + l</code> |
| <a id="decision-58b4288d9471"></a><code>KDAChunkwise.__init__ · self.kv_mma_tiler</code> | <code>(D, D, C)</code> |
| <a id="decision-024d9f8a7910"></a><code>LinearAttentionChunkwise.__init__ · self.kv_mma_tiler</code> | <code>(D, D, C)</code> |
| <a id="decision-060f03cc4b7b"></a><code>LinearAttentionChunkwiseDecay.__init__ · self.kv_mma_tiler</code> | <code>(D, D, C)</code> |
| <a id="decision-9c42ab0f5d3e"></a><code>MLAComputeRole.__init__ · self.threads_per_warp</code> | <code>32</code> |
| <a id="decision-74ef1bc8b978"></a><code>MLAConfig.iterations_pv_k · return</code> | <code>self.mma_qk_tiler&#91;1&#93; // self.mma_pv_tiler&#91;2&#93;</code> |
| <a id="decision-f36798ca6078"></a><code>MLAConfig.iterations_pv_n · return</code> | <code>self.latent_dim // self.mma_pv_tiler&#91;1&#93;</code> |
| <a id="decision-31b0579bd5b1"></a><code>MLAConfig.iterations_qk_latent · return</code> | <code>self.latent_dim // self.mma_qk_tiler&#91;2&#93;</code> |
| <a id="decision-81036f5e130f"></a><code>MLAConfig.iterations_qk_rope · return</code> | <code>1 if self.is_fp8 else self.rope_dim // self.mma_qk_tiler&#91;2&#93; → self.is_fp8 / 1 / self.rope_dim // self.mma_qk_tiler&#91;2&#93;</code> |
| <a id="decision-d193a6068619"></a><code>MLAConfig.mma_pv_tiler · return</code> | <code>(self.mma_pv_tiler_mn&#91;0&#93;, self.mma_pv_tiler_mn&#91;1&#93;, self.mma_qk_tiler&#91;1&#93; * self.mma_qk_tiler&#91;2&#93; // self.mma_pv_tiler_mn&#91;1&#93;)</code> |
| <a id="decision-2626091d662e"></a><code>MLAConfig.mma_qk_rope_tiler · return</code> | <code>(self.mma_qk_tiler_mn&#91;0&#93;, self.mma_qk_tiler_mn&#91;1&#93;, self.rope_dim)</code> |
| <a id="decision-8721dd6c12a4"></a><code>MLAConfig.mma_qk_tiler · return</code> | <code>(self.mma_qk_tiler_mn&#91;0&#93;, self.mma_qk_tiler_mn&#91;1&#93;, k)</code> |
| <a id="decision-2c9c48432ae1"></a><code>MLAConfig.num_compute_warps · return</code> | <code>4</code> |
| <a id="decision-0f9ab497e841"></a><code>MLACorrectionRole.__init__ · self.threads_per_warp</code> | <code>32</code> |
| <a id="decision-b07682a5f4ea"></a><code>MLACorrectionRole.run · k_tile_count</code> | <code>while work_tile.is_valid_tile ∧ k_tile_count &gt; 0 ∧ while k_tile_count &gt; 0 → k_tile_count - 1 → k_tile_count == 0</code> |
| <a id="decision-c81c2741b099"></a><code>MLAFP8LoaderVRole._load_v_one_tile · page_per_tile</code> | <code>self.mma_pv_tiler&#91;2&#93; * self.iterations_pv_k // self.page_size → page_per_subtile = ceil_div(page_per_tile, self.iterations_pv_k)</code> |
| <a id="decision-4e8824481c4a"></a><code>MLALoaderRole._load_v_one_iter · page_per_tile</code> | <code>self.mma_pv_tiler&#91;2&#93; * self.iterations_pv_k // self.page_size → page_per_subtile = ceil_div(page_per_tile, self.iterations_pv_k)</code> |
| <a id="decision-b547042e06b3"></a><code>MLAPageTableLoaderRole.__init__ · self.threads_per_warp</code> | <code>32</code> |
| <a id="decision-36d63b50337d"></a><code>MLAPageTableLoaderRole.run · page_per_tile</code> | <code>self.mma_qk_tiler&#91;1&#93; // self.page_size → elem_per_thread = ceil_div(page_per_tile, self.threads_per_warp)</code> |
| <a id="decision-f905a010bfc2"></a><code>VarlenManager.offset_batch_SFA · offset_tile</code> | <code>const_expr(self.varlen_m) → params.cu_seqlens_m&#91;batch_idx&#93; // tile + batch_idx → return cute.domain_offset(((0, offset_tile), None), mSFA_mkl)</code> <br> <code>¬(const_expr(self.varlen_m)) ∧ const_expr(self.varlen_k) → params.cu_seqlens_k&#91;batch_idx&#93; // tile + batch_idx → return cute.domain_offset((None, (0, offset_tile)), mSFA_mkl)</code> |
| <a id="decision-b77161a5efc9"></a><code>VarlenManager.offset_batch_SFA · tile</code> | <code>128 → offset_tile = params.cu_seqlens_m&#91;batch_idx&#93; // tile + batch_idx</code> |
| <a id="decision-a71f1c81933b"></a><code>VarlenManager.offset_batch_SFB · offset_tile</code> | <code>const_expr(self.varlen_k) → params.cu_seqlens_k&#91;batch_idx&#93; // tile + batch_idx → return cute.domain_offset((None, (0, offset_tile)), mSFB_nkl)</code> |
| <a id="decision-4d86d9b761e5"></a><code>VarlenManager.offset_batch_SFB · tile</code> | <code>128 → offset_tile = params.cu_seqlens_k&#91;batch_idx&#93; // tile + batch_idx</code> |
| <a id="decision-8a30206f333c"></a><code>_compare_block_sparsity_varlen · last_m_block</code> | <code>b ∈ range(batch_size) ∧ h ∈ range(nheads) ∧ m ∈ range(num_m) → (sq - 1) // tile_m → m_is_boundary = sq % tile_m != 0 and m == last_m_block</code> |
| <a id="decision-3da509dc4166"></a><code>_define_kernels.kda_kernel_large_batch_varlen · in_warp_tid</code> | <code>tidx % 32 → k_local = in_warp_tid // V_PER_WARP</code> |
| <a id="decision-a6de0c36e959"></a><code>_define_kernels.kda_kernel_large_batch_varlen · v_tile</code> | <code>batch_idx % num_v_tiles → v_global_load = v_tile * TILE_V + v_load</code> |
| <a id="decision-34e134e8ff65"></a><code>_define_kernels.kda_kernel_small_batch_varlen · in_warp_tid</code> | <code>tidx % 32 → k_local = in_warp_tid // V_PER_WARP_SMALL</code> |
| <a id="decision-80cc417206df"></a><code>_define_kernels.kda_kernel_small_batch_varlen · num_v_tiles_per_block</code> | <code>num_v_tiles // num_blocks_per_state_small → start_v_tile = batch_inner * num_v_tiles_per_block</code> |
| <a id="decision-a738a7e44454"></a><code>_define_kernels.kda_kernel_small_batch_varlen · start_v_tile</code> | <code>batch_inner * num_v_tiles_per_block → v_tile = start_v_tile + v_tile_offset</code> |
| <a id="decision-deff28b70174"></a><code>_define_kernels.kda_kernel_small_batch_varlen · v_tile</code> | <code>pool_idx &gt;= 0 ∧ v_tile_offset ∈ range(num_v_tiles_per_block) → start_v_tile + v_tile_offset → v_global_base = v_tile * TILE_V_SMALL</code> |
| <a id="decision-182adb61b269"></a><code>_flash_attn_bwd_sparse_mla · q_shape</code> | <code>q.shape if q is not None else qv.shape → q is not None / q.shape / qv.shape / nheads, head_dim = q_shape&#91;-2:&#93;</code> |
| <a id="decision-3aa842f6d387"></a><code>_generate_varlen_inputs · cu_block_idx_offsets</code> | <code>&#91;0&#93; → cu_block_idx_offsets.append(cu_block_idx_offsets&#91;-1&#93; + num_m * num_n)</code> |
| <a id="decision-844b689cbe1f"></a><code>_get_compiled_mla_kernel · KernelClass</code> | <code>BlackwellMultiHeadLatentAttentionForwardFP8 if is_fp8 else BlackwellMultiHeadLatentAttentionForwardFP16 → is_fp8 / BlackwellMultiHeadLatentAttentionForwardFP8 / BlackwellMultiHeadLatentAttentionForwardFP16 / fold_sq_ratio = KernelClass.compute_fold_sq_ratio(num_heads, seq_len_q, mma_qk_tiler_mn&#91;0&#93;)</code> |
| <a id="decision-bd9ecd4dd715"></a><code>_get_compiled_mla_kernel · mma_qk_tiler_mn</code> | <code>(128, 128) → fold_sq_ratio = KernelClass.compute_fold_sq_ratio(num_heads, seq_len_q, mma_qk_tiler_mn&#91;0&#93;)</code> |
| <a id="decision-d6a51748eefa"></a><code>_get_compiled_paged_decode_kernel · blk_tile_n</code> | <code>grouped_head_tile * prediction_tile → prediction_tile &gt; 1 and blk_tile_n &gt; 8</code> |
| <a id="decision-70e24f73603b"></a><code>_get_compiled_paged_decode_kernel · sequence_tile</code> | <code>¬(use_threshold) ∧ prediction_tile &gt; 1 and blk_tile_n &gt; 8 → 128 → fmha = GroupedQueryAttentionDecodePaged(page_size, head_dim, grouped_head_tile, prediction_tile=prediction_tile, sequence_tile=seq</code> |
| <a id="decision-5eea2b29fc8e"></a><code>_get_curr_blocksparse_tensors_varlen · curr_block_idx_offset</code> | <code>seqlen_info.block_idx_offset + m_block * seqlen_info.num_n_blocks → curr_mask_block_idx = cute.domain_offset(curr_block_idx_offset, mask_block_idx&#91;head_idx, None&#93;)</code> |
| <a id="decision-63ae3d6a51a8"></a><code>_get_curr_blocksparse_tensors_varlen · curr_m_block</code> | <code>seqlen_info.m_block_offset + m_block → curr_mask_block_cnt = mask_block_cnt&#91;head_idx, curr_m_block&#93;</code> |
| <a id="decision-7f300b1997a0"></a><code>_kv_prep_reference · sample_per_block</code> | <code>stem_block_size // stem_stride → range(sample_per_block)</code> |
| <a id="decision-11508ba5518f"></a><code>_make_block_sparse_tensors · cu_block_idx_offsets</code> | <code>¬(cu_seqlens_q is not None) → None → block_sparse_tensors = compute_block_sparsity(tile_m=tile_m, tile_n=tile_n, batch_size=batch_size, num_heads=num_heads, seqlen_q=m</code> |
| <a id="decision-5b8a7ecf945b"></a><code>_make_block_sparse_tensors · cu_block_idx_offsets_list</code> | <code>cu_seqlens_q is not None ∧ cu_seqlens_k is not None or seqused_k is not None → &#91;0&#93; → cu_block_idx_offsets_list.append(cu_block_idx_offsets_list&#91;-1&#93; + num_m_blocks * num_n_blocks)</code> |
| <a id="decision-45b87578e489"></a><code>_make_block_sparse_tensors · cu_total_m_blocks</code> | <code>¬(cu_seqlens_q is not None) → None → block_sparse_tensors = compute_block_sparsity(tile_m=tile_m, tile_n=tile_n, batch_size=batch_size, num_heads=num_heads, seqlen_q=m</code> |
| <a id="decision-1a04c21ee61c"></a><code>_make_block_sparse_tensors · num_m_blocks</code> | <code>cu_seqlens_q is not None ∧ batch_idx ∈ range(batch_size) → (seqlens_q&#91;batch_idx&#93; + tile_m - 1) // tile_m → cu_total_m_blocks_list.append(cu_total_m_blocks_list&#91;-1&#93; + num_m_blocks)</code> <br> <code>cu_seqlens_q is not None ∧ cu_seqlens_k is not None or seqused_k is not None ∧ batch_idx ∈ range(batch_size) → (seqlens_q&#91;batch_idx&#93; + tile_m - 1) // tile_m → cu_block_idx_offsets_list.append(cu_block_idx_offsets_list&#91;-1&#93; + num_m_blocks * num_n_blocks)</code> |
| <a id="decision-e9f27bd9fefa"></a><code>_make_block_sparse_tensors · num_n_blocks</code> | <code>cu_seqlens_q is not None ∧ cu_seqlens_k is not None or seqused_k is not None ∧ batch_idx ∈ range(batch_size) → (seqlens_k&#91;batch_idx&#93; + tile_n - 1) // tile_n → cu_block_idx_offsets_list.append(cu_block_idx_offsets_list&#91;-1&#93; + num_m_blocks * num_n_blocks)</code> |
| <a id="decision-a7fd334707b0"></a><code>_run_mask_test · block_mask_nheads</code> | <code>1 if pack_gqa else nheads → pack_gqa / 1 / nheads / bm = create_block_mask(mask_mod_flex, batch_size, block_mask_nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m,</code> |
| <a id="decision-2075cc0c0161"></a><code>_run_mask_test · block_size</code> | <code>(tile_m, tile_n) → out_ref_fp32 = compute_reference_flex_attn(tensors_fp32, mask_mod_flex, block_size)</code> |
| <a id="decision-93d8c0af2de7"></a><code>_setup_block_sparse_deterministic_validation_case · tile_m</code> | <code>128 → block_sparse_mask_fwd, block_sparse_mask_bwd = _build_block_sparse_masks_for_bwd(mask_mod_flex=mask_mod_flex, batch_size=batch_siz</code> |
| <a id="decision-c04d4082cd32"></a><code>_setup_block_sparse_deterministic_validation_case · tile_n</code> | <code>128 → block_sparse_mask_fwd, block_sparse_mask_bwd = _build_block_sparse_masks_for_bwd(mask_mod_flex=mask_mod_flex, batch_size=batch_siz</code> |
| <a id="decision-3ce634f7287f"></a><code>_validate_qkv_common · expected_k_shape</code> | <code>¬(cu_seqlens_k is None) → (seqlen_k, num_head_kv, head_dim) → k.shape != expected_k_shape</code> |
| <a id="decision-511ad36df1ef"></a><code>_validate_qkv_common · expected_v_shape</code> | <code>¬(cu_seqlens_k is None) → (seqlen_k, num_head_kv, head_dim_v) → v.shape != expected_v_shape</code> |
| <a id="decision-b72cade3fe4c"></a><code>dKGemmKernel.__call__ · mma_inst_tile_k</code> | <code>4 if self.heads == 64 else 8 → self.heads == 64 / 4 / 8 / self.mma_tiler_dK = (self.mma_tiler_dK&#91;0&#93;, self.mma_tiler_dK&#91;1&#93;, mma_inst_shape_k * mma_inst_tile_k)</code> |
| <a id="decision-e904d537f2f6"></a><code>dKGemmKernel.__call__ · self.cta_tile_shape_mnk_dK</code> | <code>(self.mma_tiler_dK&#91;0&#93; // self.atom_thr_size, self.mma_tiler_dK&#91;1&#93;, self.mma_tiler_dK&#91;2&#93;)</code> |
| <a id="decision-211f843457c3"></a><code>dKGemmKernel.__call__ · self.epi_tile_dK</code> | <code>(cute.make_layout(128), cute.make_layout(32)) → self.epi_tile_dK_width = cute.size(self.epi_tile_dK&#91;1&#93;.shape)</code> |
| <a id="decision-e761c3be4ab8"></a><code>dKGemmKernel.__call__ · self.mma_tiler_dK</code> | <code>(self.mma_tiler_dK&#91;0&#93;, self.mma_tiler_dK&#91;1&#93;, mma_inst_shape_k * mma_inst_tile_k) → self.cta_tile_shape_mnk_dK = (self.mma_tiler_dK&#91;0&#93; // self.atom_thr_size, self.mma_tiler_dK&#91;1&#93;, self.mma_tiler_dK&#91;2&#93;)</code> |
| <a id="decision-b5eabfe7e1a2"></a><code>dKGemmKernel.__init__ · self.cta_tile_shape_mnk</code> | <code>(128, 64, 1) → self.mma_tiler_dK = (self.cta_tile_shape_mnk&#91;0&#93; * self.atom_thr_size, self.cta_tile_shape_mnk&#91;1&#93;, 1)</code> |
| <a id="decision-fc6663b1749b"></a><code>dKGemmKernel.__init__ · self.epilogue_warp_id</code> | <code>&#91;0, 1, 2, 3&#93; → self.threads_per_cta = 32 * len(&#91;self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_id&#93;)</code> |
| <a id="decision-d9d2d93339d0"></a><code>dKGemmKernel.__init__ · self.mma_tiler_dK</code> | <code>(self.cta_tile_shape_mnk&#91;0&#93; * self.atom_thr_size, self.cta_tile_shape_mnk&#91;1&#93;, 1)</code> |
| <a id="decision-a5ba50bb7062"></a><code>dKGemmKernel.__init__ · self.mma_warp_id</code> | <code>4 → self.threads_per_cta = 32 * len(&#91;self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_id&#93;)</code> |
| <a id="decision-2194b8f019e0"></a><code>dKGemmKernel.__init__ · self.sched_warp_id</code> | <code>6 → self.threads_per_cta = 32 * len(&#91;self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_id&#93;)</code> |
| <a id="decision-e0ce6d28e10f"></a><code>dKGemmKernel.__init__ · self.threads_per_cta</code> | <code>32 * len(&#91;self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_id&#93;)</code> |
| <a id="decision-9cd79064af26"></a><code>dKGemmKernel.__init__ · self.tma_warp_id</code> | <code>5 → self.threads_per_cta = 32 * len(&#91;self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_id&#93;)</code> |
| <a id="decision-b9b2419430a3"></a><code>dKGemmKernel.kernel · mma_tile_coord_v</code> | <code>bidx % self.atom_thr_size → is_leader_cta = mma_tile_coord_v == 0</code> |
| <a id="decision-28ec4b3c7ca1"></a><code>dQdQvGemmKernel.__call__ · self.epi_tile_dQ</code> | <code>None</code> |
| <a id="decision-05f6dde3d9d2"></a><code>dQdQvGemmKernel.__init__ · self.epilogue_warp_ids</code> | <code>(0, 1, 2, 3) → self.threads_per_cta = 32 * len((self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_ids, *self.kv_load_wa</code> |
| <a id="decision-47c68e48a403"></a><code>dQdQvGemmKernel.__init__ · self.kv_load_warp_ids</code> | <code>(4, 5, 6, 7) → self.threads_per_cta = 32 * len((self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_ids, *self.kv_load_wa</code> |
| <a id="decision-7685c32862b0"></a><code>dQdQvGemmKernel.__init__ · self.mma_tiler_dQ</code> | <code>(self.nheads, self.head_dim_k, self.tile_k)</code> |
| <a id="decision-b9ca899db8ad"></a><code>dQdQvGemmKernel.__init__ · self.mma_tiler_dQv</code> | <code>(self.nheads, self.head_dim_v // 2, self.tile_k)</code> |
| <a id="decision-af1e2ed017fb"></a><code>dQdQvGemmKernel.__init__ · self.mma_warp_id</code> | <code>8 → self.threads_per_cta = 32 * len((self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_ids, *self.kv_load_wa</code> |
| <a id="decision-eaa801be5d8e"></a><code>dQdQvGemmKernel.__init__ · self.num_mainloop_iters</code> | <code>self.top_k // self.tile_k</code> |
| <a id="decision-82c173e04f67"></a><code>dQdQvGemmKernel.__init__ · self.sched_warp_id</code> | <code>10 → self.threads_per_cta = 32 * len((self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_ids, *self.kv_load_wa</code> |
| <a id="decision-29bd1eb40d6d"></a><code>dQdQvGemmKernel.__init__ · self.threads_per_cta</code> | <code>32 * len((self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_ids, *self.kv_load_warp_ids))</code> |
| <a id="decision-e0fcefe0e7d9"></a><code>dQdQvGemmKernel.__init__ · self.tile_k</code> | <code>128 → self.mma_tiler_dQ = (self.nheads, self.head_dim_k, self.tile_k)</code> |
| <a id="decision-52701e807335"></a><code>dQdQvGemmKernel.__init__ · self.tma_warp_id</code> | <code>9 → self.threads_per_cta = 32 * len((self.mma_warp_id, self.tma_warp_id, self.sched_warp_id, *self.epilogue_warp_ids, *self.kv_load_wa</code> |
| <a id="decision-731c0fc0dda7"></a><code>dQdQvGemmKernel.kernel · kv_warp_idx</code> | <code>warp_idx &gt;= self.kv_load_warp_ids&#91;0&#93; and warp_idx &lt;= self.kv_load_warp_ids&#91;-1&#93; → warp_idx % len(self.kv_load_warp_ids) → cpasync_gather_kv_manager = CpasyncGatherKVManager.create(mIdxTopK_cur, 0, kv_tidx, kv_warp_idx, self.top_k, seqlen_k, self.mma_ti</code> |
| <a id="decision-64385ef3dfd4"></a><code>dQdQvGemmKernel.kernel · mma_k_tile_coord_v</code> | <code>const_expr(self.compute_dQ) → bidx % cute.size(tiled_mma_k.thr_id.shape) → thr_mma_k = tiled_mma_k.get_slice(mma_k_tile_coord_v)</code> |
| <a id="decision-82ebbc4fa83b"></a><code>dQdQvGemmKernel.kernel · mma_v_tile_coord_v</code> | <code>bidx % cute.size(tiled_mma_v.thr_id.shape) → thr_mma_v = tiled_mma_v.get_slice(mma_v_tile_coord_v)</code> |
| <a id="decision-cb93225a54b4"></a><code>get_coarse_block_mask_pair._cute_coarse_block_mask · n_block</code> | <code>n_idx // tile_n_ssa → return (q_block == zero) &amp; (n_block == zero) &#124; (q_block == one) &amp; (n_block == last)</code> |
| <a id="decision-467b6882ba4f"></a><code>get_coarse_block_mask_pair._cute_coarse_block_mask · q_block</code> | <code>m_idx // sparse_tile_m_ssa → return (q_block == zero) &amp; (n_block == zero) &#124; (q_block == one) &amp; (n_block == last)</code> |
| <a id="decision-2f0d607f411e"></a><code>get_coarse_block_mask_pair._flex_coarse_block_mask · n_block</code> | <code>kv_idx // tile_n → return (q_block == 0) &amp; (n_block == 0) &#124; (q_block == 1) &amp; (n_block == last_block)</code> |
| <a id="decision-8975fb0de18b"></a><code>get_coarse_block_mask_pair._flex_coarse_block_mask · q_block</code> | <code>q_idx // sparse_tile_m → return (q_block == 0) &amp; (n_block == 0) &#124; (q_block == 1) &amp; (n_block == last_block)</code> |
| <a id="decision-61c04edab63a"></a><code>get_trip_count · start_block</code> | <code>¬(mask_type == MaskType.NO_MASK or mask_type == MaskType.RESIDUAL_MASK) ∧ ¬(mask_type == MaskType.CAUSAL_MASK) ∧ mask_type == MaskType.SLIDING_WINDOW_MASK → min_kv // tile_shape&#91;1&#93; → result = end_block - start_block</code> |
| <a id="decision-0961d9069f99"></a><code>kv_layout == &lt;literal&gt;</code> | <code>kv_layout == 'HND' → x.ndim == 〈x〉 ∧ ¬(kv_layout == 'NHD')；return x.unsqueeze(-2)；x 取 3、4</code> <br> <code>kv_layout == 'NHD' → kv_cache.ndim == 3；raise ValueError(f"{name} with ndim == 3 is only valid for kv_layout='HND'; got kv_layout={kv_layout}")</code> <br> <code>kv_layout == 'NHD' → x.ndim == 3；return x.unsqueeze(-3)</code> <br> <code>kv_layout == 'NHD' → x.ndim == 4；return x.unsqueeze(-3)</code> |
| <a id="decision-e5cc5c1179a6"></a><code>main · blockM</code> | <code>(model_name, nheads_q, nheads_kv, headdim) ∈ model_configs ∧ (context_seqlen, num_requests, query_seqlen) ∈ all_batch_configs → 128 → blockM_div_H = blockM // blockH</code> |
| <a id="decision-2572c64e4205"></a><code>main · blockM_div_H</code> | <code>(model_name, nheads_q, nheads_kv, headdim) ∈ model_configs ∧ (context_seqlen, num_requests, query_seqlen) ∈ all_batch_configs → blockM // blockH → num_work_tiles = nheads_kv * num_requests * math.ceil(query_seqlen / blockM_div_H)</code> |
| <a id="decision-a1e598798603"></a><code>main · num_work_tiles</code> | <code>(model_name, nheads_q, nheads_kv, headdim) ∈ model_configs ∧ (context_seqlen, num_requests, query_seqlen) ∈ all_batch_configs → nheads_kv * num_requests * math.ceil(query_seqlen / blockM_div_H) → efficiency = num_work_tiles * fa3_fastest_num_splits_gqa / num_sms</code> |
| <a id="decision-d4a5bd67a205"></a><code>make_paged_tiled_tma_atom · page_tile_size</code> | <code>min(page_size, cta_mn) if is_k_load else min(page_size, mma_tiler&#91;1&#93;) → is_k_load / min(page_size, cta_mn) / min(page_size, mma_tiler&#91;1&#93;) / cta_v_map = cute.zipped_divide(cta_v_map, (page_tile_size, mma_tiler&#91;1&#93;) if is_k_load else (cta_mn, page_tile_size))</code> |
| <a id="decision-6fd89f477058"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('shape_kwargs', &#91;dict(device='cuda', prefill_len=8, decode_batch_size=1, num_pages=1, num_qo_heads=8, num_kv_heads=2, head_dim=64, page_size=16), dict(device='cuda', prefill_len=4, decode_batch_size=1, num_pages=2, num_qo_heads=4, num_kv_heads=1, head_dim=64, page_size=8)&#93;) → 修饰 test_pod_with_paged_kv_cache_run_reference_correctness(shape_kwargs)</code> |
| <a id="decision-9e07c19bbe18"></a><code>run · sequence_tile</code> | <code>¬(enable_blasst) ∧ prediction_tile &gt; 1 and blk_tile_n &gt; 8 → 128 → fmha = GroupedQueryAttentionDecodePaged(page_size, headdim, grouped_head_tile, prediction_tile=prediction_tile, sequence_tile=sequ</code> |
| <a id="decision-a308ab1fe0c1"></a><code>run · tiles_total</code> | <code>debug_blasst → heads_k * sum((math.ceil(seq / tile_s) for seq in seqlens)) → tiles_fixed = math.ceil(kwargs&#91;'fix_ratio'&#93; * tiles_total)</code> |
| <a id="decision-6924f2e82455"></a><code>test_block_sparse_bwd_deterministic · aux_tensors_arg</code> | <code>mask_name == 'document' → &#91;doc_ids&#93; → out_cute, lse_cute, *_ = _flash_attn_fwd(q=q, k=k, v=v, out=torch.empty(batch_size, seqlen_q, nheads, headdim, device='cuda', dtyp</code> |
| <a id="decision-3bc4b1e5dca1"></a><code>test_block_sparse_bwd_deterministic · tile_m</code> | <code>128 → block_sparse_mask_fwd, block_sparse_mask_bwd = _build_block_sparse_masks_for_bwd(mask_mod_flex=mask_mod_flex, batch_size=batch_siz</code> |
| <a id="decision-925382069769"></a><code>test_block_sparse_bwd_deterministic · tile_n</code> | <code>128 → block_sparse_mask_fwd, block_sparse_mask_bwd = _build_block_sparse_masks_for_bwd(mask_mod_flex=mask_mod_flex, batch_size=batch_siz</code> |
| <a id="decision-899dce983d8c"></a><code>test_block_sparse_splitkv_matches_unsplit · sparse_tile_m</code> | <code>2 * tile_m → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen, seqlen, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-d9faa3cd05b0"></a><code>test_block_sparse_splitkv_matches_unsplit · tile_m</code> | <code>128 → sparse_tile_m = 2 * tile_m</code> |
| <a id="decision-badec8d2fb2c"></a><code>test_block_sparse_splitkv_matches_unsplit · tile_n</code> | <code>128 → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen, seqlen, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-3d24a026c0e0"></a><code>test_block_sparse_splitkv_oversplit_sparse_blocks · sparse_tile_m</code> | <code>2 * tile_m → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-f83c2b6ae216"></a><code>test_block_sparse_splitkv_oversplit_sparse_blocks · tile_m</code> | <code>128 → sparse_tile_m = 2 * tile_m</code> |
| <a id="decision-e7dd5be31f09"></a><code>test_block_sparse_splitkv_oversplit_sparse_blocks · tile_n</code> | <code>128 → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-589148b23e9f"></a><code>test_compact_block_sparse_indices · tile_n</code> | <code>128 → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-f7c737a332fa"></a><code>test_gqa_expand_stride_zero_bug · tensors_for_ref</code> | <code>{'q': q, 'k': k, 'v': v} → out_ref = compute_reference_flex_attn(tensors_for_ref, causal_mask)</code> |
| <a id="decision-bf9a06ba4879"></a><code>test_pod_with_paged_kv_cache · kv_shape</code> | <code>¬(kv_layout_d == 'HND') → &#91;total_num_pages, 2, page_size_d, num_kv_heads, head_dim&#93; → tmp = &#91;kv_shape&#91;0&#93;&#93;</code> |
| <a id="decision-7f8d0eb56fb7"></a><code>test_single_doc_bwd_minimal · sparse_tile_m</code> | <code>2 * tile_m → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-9cb804b91bee"></a><code>test_single_doc_bwd_minimal · tile_m</code> | <code>128 → sparse_tile_m = 2 * tile_m</code> |
| <a id="decision-aeaf53438f42"></a><code>test_single_doc_bwd_minimal · tile_n</code> | <code>128 → bm = create_block_mask(mask_mod_flex, batch_size, nheads, seqlen_q, seqlen_k, device='cuda', BLOCK_SIZE=(sparse_tile_m, tile_n))</code> |
| <a id="decision-ce6e69914dd6"></a><code>test_varlen_block_sparse · tile_n</code> | <code>128 → block_sparse_tensors = _make_block_sparse_tensors(mask_mod=mask_mod, seqlens_q=seqlens_q, seqlens_k=seqlens_k, num_heads=num_heads</code> |
| <a id="decision-6c57ee461491"></a><code>test_varlen_block_sparse_splitkv_matches_unsplit · sparse_tile_m</code> | <code>256 if sum(seqlens_q) &gt; 128 else 128 → sum(seqlens_q) &gt; 128 / 256 / 128 / block_sparse_tensors = _make_block_sparse_tensors(mask_mod=mask_mod, seqlens_q=seqlens_q, seqlens_k=seqlens_k, num_heads=1, tile_m</code> |
| <a id="decision-f2920ab29764"></a><code>test_varlen_block_sparse_splitkv_matches_unsplit · tile_n</code> | <code>128 → block_sparse_tensors = _make_block_sparse_tensors(mask_mod=mask_mod, seqlens_q=seqlens_q, seqlens_k=seqlens_k, num_heads=1, tile_m</code> |

固定源码示例。[test_mask_mod.py L129](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L129) · [test_mask_mod.py L134](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/tests/cute/test_mask_mod.py#L134)
