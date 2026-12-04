# GDN 与 KDA · 当前输出之外要保存什么

用两条请求和不同 initial_state，先在独立副本逐 token 递推，再核所有输出和最终 state。卷积辅助状态、slot 映射、可选 checkpoints 与最后输出属于不同对象。遇到 MTP，分别改 accepted 长度与写回 slot；遇到 prefill，另跑一个有尾块的长度。

**受众和回源。** 这是原算子包用户可用的合同摘要，人工输入可自行构造。下文参考位置相对 `kernel_wiki/aka-cuda-operators-20261030/operators/`，固定树 `448ab852500e244b07dff024418c27e6d097f320`。原输入、原始时长和部署字段仍在原权限位置。

<a id="gdn-conv-mtp-bf16-state-bf16"></a> <a id="acceptance-gdn-conv-mtp-bf16-state-bf16"></a> **`gdn_conv_mtp_bf16_state_bf16`**。卷积历史以 accepted−1 为偏移恢复，更新卷积缓存与 QKV，再进入 postconv 递推。最终状态存为 BF16；对照需要保留旧卷积槽。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#gdn-conv-mtp-bf16-state-bf16)

原包 `linear_attention/gdn_conv_mtp_bf16_state_bf16/problem/reference.py:81`，候选 `solution.py:2149` → `_EXT.gdn_forward@2168；torch.zeros_like@2155`。

<a id="gdn-conv-mtp-bf16-state-fp32"></a> <a id="acceptance-gdn-conv-mtp-bf16-state-fp32"></a> **`gdn_conv_mtp_bf16_state_fp32`**。卷积历史以 accepted−1 为偏移恢复，更新卷积缓存与 QKV，再进入 postconv 递推。最终状态存为 FP32；对照需要保留旧卷积槽。 原采样验收。

原包 `linear_attention/gdn_conv_mtp_bf16_state_fp32/problem/reference.py:81`，候选 `solution.py:50` → `self._conv@64；self._post@72；torch.empty_like@57；state_indices.size@67`。

<a id="gdn-decode-core-bf16-state-fp32"></a> <a id="acceptance-gdn-decode-core-bf16-state-fp32"></a> **`gdn_decode_core_bf16_state_fp32`**。单步更新卷积历史与 FP32 recurrent state，给不同 slot 放不同初值，同时验 gate、输出、下一步能读到的 state。 原位写指定输出，返回 None。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#gdn-decode-core-bf16-state-fp32)

原包 `linear_attention/gdn_decode_core_bf16_state_fp32/problem/reference.py:7`，候选 `solution.py:1150` → `self._cache.get@1157；self._prepare@1159；self._fastrun@1164；self._fn@1166；_raw_stream@1162`。

<a id="gdn-postconv-mtp-bf16-state-bf16"></a> <a id="acceptance-gdn-postconv-mtp-bf16-state-bf16"></a> **`gdn_postconv_mtp_bf16_state_bf16`**。输入已经过卷积。该参考筛 1–8 个有效 token、正 accepted 和正的源 slot，再按 step 只写正目标 slot；state 以 BF16 保存。 返回输出 tensor。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#gdn-postconv-mtp-bf16-state-bf16)

原包 `linear_attention/gdn_postconv_mtp_bf16_state_bf16/problem/reference.py:8`，候选 `solution.py:94` → `_RUN@114；torch.empty_like@113`。

<a id="gdn-postconv-mtp-bf16-state-fp32"></a> <a id="acceptance-gdn-postconv-mtp-bf16-state-fp32"></a> **`gdn_postconv_mtp_bf16_state_fp32`**。输入已经过卷积。该参考筛 1–8 个有效 token、正 accepted 和正的源 slot，再按 step 只写正目标 slot；state 以 FP32 保存。 返回输出 tensor。 原采样验收。

原包 `linear_attention/gdn_postconv_mtp_bf16_state_fp32/problem/reference.py:8`，候选 `solution.py:48` → `self._post@55；torch.empty_like@54`。

<a id="gdn-prefill-bf16-state-bf16"></a> <a id="acceptance-gdn-prefill-bf16-state-bf16"></a> **`gdn_prefill_bf16_state_bf16`**。按 cu_seqlens 的每段从 initial_state 递推，use_qk_l2norm_in_kernel 控制 Q/K 归一；返回的 final state 由 output_final_state 控制，存储精度是 BF16。 同树认证；有同树五窗计数。[窗口结构](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/l20d-capture-accounting.md#gdn-prefill-bf16-state-bf16)

原包 `linear_attention/gdn_prefill_bf16_state_bf16/problem/reference.py:35`，候选 `solution.py:52` → `ext.gdn_forward@66；_get_ext@55；torch.tensor@60；torch.stack@63；torch.zeros@64；torch.arange@65`。

<a id="gdn-prefill-bf16-state-fp32"></a> <a id="acceptance-gdn-prefill-bf16-state-fp32"></a> **`gdn_prefill_bf16_state_fp32`**。按 cu_seqlens 的每段从 initial_state 递推，use_qk_l2norm_in_kernel 控制 Q/K 归一；返回的 final state 由 output_final_state 控制，存储精度是 FP32。 原采样验收。

原包 `linear_attention/gdn_prefill_bf16_state_fp32/problem/reference.py:35`，候选 `solution.py:31` → `_device_facts@65；initial_state.contiguous@49；torch.empty_like@55；torch.cuda.current_stream@78；output.unsqueeze@121；torch.empty@70；cu_seqlens.contiguous@72；tvm_ffi.use_torch_stream@79；chunk_gated_delta_rule_gdn_cp_sm100@102；_noncp@118；_copy_tensor@123；g.squeeze@47；beta.squeeze@48；cu_seqlens.numel@64；x.squeeze@46`。

<a id="kda-raw-prefill-state-bf16"></a> <a id="acceptance-kda-raw-prefill-state-bf16"></a> **`kda_raw_prefill_state_bf16`**。以未经前处理的 gate 开始，核 output 与原位更新的 initial_state；启用 checkpoint_every_n_tokens 时还应验每次保存的位置和数值。 原采样验收。

原包 `linear_attention/kda_raw_prefill_state_bf16/problem/reference.py:44`，候选 `solution.py:28` → `_kda_plan@107；_kda_entry@179；torch.cuda.current_stream@98；torch.cuda.get_device_capability@56；torch.empty_like@83；output.is_contiguous@84；torch.empty@87；cu_seqlens.numel@97；torch.cuda.get_device_properties@100；tvm_ffi.use_torch_stream@125；t.is_contiguous@59；state_checkpoints.is_contiguous@79；checkpoint_cu_starts.is_contiguous@80；beta.is_contiguous@85；beta.data_ptr@85`。

[按编程问题回目录](../../README.md#by-problem)

<a id="frozen-reference-cases-state"></a>

## 在原实现中如何复查递归状态的输入范围与输出误差？

从需要验证的算子名找测试。每项保留原修订中的有限参数、跳过条件、调用/参考和明确写出的期望比较。参数元组是联动输入，多个独立 parametrize 的积仍受跳过条件限制。assert_close 的容差要作用于同一组实际值和参考值，两个输出（例如 logits 和更新后的 state）分别比。这里给出的是源码验收条件，设备支持、测试通过和可达吞吐需要对应运行回执。

<details>
<summary>flashinfer 的递归状态原用例（24 个）</summary>

<a id="test-contract-aeb647016eaa"></a>

*test\_pretranspose\_api\_uses\_gdn\_decode\_bf16\_state*　seq_len=[1, 2, 3, 4]；batch_size=[1, 2, 4]；head_size=[128]；num_q_heads, num_k_heads, num_v_heads=[(16, 16, 32)]。 跳过/提前退出条件：not GDN_DECODE_BF16_STATE_AVAILABLE。

这里执行的具名操作及参考包括 gated_delta_rule_decode_pretranspose。实际断言为 `torch.testing.assert_close(out_api, out_direct, atol=0.01, rtol=0.01)`；`torch.testing.assert_close(state_api, state_direct, atol=0.01, rtol=0.01)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L1835-L1936)

<a id="test-contract-9d5b3afc250a"></a>

*test\_output\_state\_indices*　state_dtype=['bfloat16', 'float32']；batch_size=[1, 4, 16]。

这里执行的具名操作及参考包括 gated_delta_rule_decode_pretranspose。实际断言为 `torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(pool_under_test[write_indices], updated_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(pool_under_test[read_indices], pool_orig[read_indices], atol=atol, rtol=rtol)`；`torch.testing.assert_close(pool_under_test[~used_mask], pool_orig[~used_mask], atol=atol, rtol=rtol)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L2926-L3027)

<a id="test-contract-8515219ca578"></a>

*test\_output\_state\_indices\_same\_as\_input*　state_dtype=['bfloat16', 'float32']；batch_size=[1, 4, 16]。

这里执行的具名操作及参考包括 gated_delta_rule_decode_pretranspose。实际断言为 `torch.testing.assert_close(out1, out2, atol=atol, rtol=rtol)`；`torch.testing.assert_close(pool1, pool2, atol=atol, rtol=rtol)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L3030-L3101)

<a id="test-contract-10d92cd57b47"></a>

*test\_gdn\_decode\_bf16\_state\_mtp\_split\_pool*　batch_size=[1, 8, 32]；seq_len=[2, 4]；cache_intermediate_states=[True, False]。 跳过/提前退出条件：not GDN_DECODE_BF16_STATE_AVAILABLE。 各比较位于如下分支中：not cache_intermediate_states，具体配对见原函数。

这里执行的具名操作及参考包括 gdn_decode_bf16_state_mtp。实际断言为 `torch.testing.assert_close(out_single, out_split, atol=atol, rtol=rtol)`；`torch.testing.assert_close(pool_split[:batch_size], pool_orig[:batch_size], atol=0, rtol=0)`；`torch.testing.assert_close(pool_split[batch_size:2 * batch_size], pool_single[:batch_size], atol=atol, rtol=rtol)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L3109-L3235)

<a id="test-contract-d746245efb1c"></a>

*test\_gdn\_decode\_bf16\_state\_mtp\_pool\_larger\_than\_batch*　pool_size_multiplier=[1, 4]；batch_size=[1, 8, 32]；seq_len=[2, 4]。 跳过/提前退出条件：not GDN_DECODE_BF16_STATE_AVAILABLE。 各比较位于如下分支中：pool_size_multiplier &gt; 1，具体配对见原函数。

这里执行的具名操作及参考包括 gdn_decode_bf16_state_mtp。实际断言为 `torch.testing.assert_close(out_under_test, out_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(cache_under_test, ref_cache, atol=atol, rtol=rtol)`；`torch.testing.assert_close(pool_under_test[untouched_mask], pool[untouched_mask], atol=0, rtol=0)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L3244-L3380)

<a id="test-contract-4c768eb746d4"></a>

*test\_gdn\_decode\_bf16\_state\_fla\_scatter\_vs\_dense*　split_pool=[False, True]；max_T=[2, 4, 8]；batch_size=[1, 4, 16, 64, 256]；num_q_heads, num_k_heads, num_v_heads=[(16, 16, 64)]；head_size=[128]；dtype=['bfloat16']。 跳过/提前退出条件：not GDN_DECODE_BF16_STATE_AVAILABLE。 各比较位于如下分支中：not split_pool，具体配对见原函数。

这里执行的具名操作及参考包括 (out_h_T_fla.float() - out_h_T_ref.float()).abs().max().item、(out_h_T_fla.float() - out_h_T_ref.float()).abs().max、(out_h_T_fla.float() - out_h_T_ref.float()).abs、out_h_T_ref.float。实际断言为 `torch.testing.assert_close(pool_fla[h0_idx.long()], pool_init[h0_idx.long()], atol=0, rtol=0, msg='FLA mode under same_pool must preserve h_0 slots bit-exactly')`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L3393-L3541)

<a id="test-contract-6b146513ed37"></a>

*test\_gdn\_decode\_bf16\_state\_fla\_scatter\_padded\_pool*　max_T=[2, 4, 8]；batch_size=[4, 16]。 跳过/提前退出条件：not GDN_DECODE_BF16_STATE_AVAILABLE。

这里执行的具名操作及参考包括 pool_contig_ref.clone、pool_contig_ref.stride。实际断言为 `torch.testing.assert_close(pool_under_test[slot].contiguous(), pool_ref[slot], atol=0, rtol=0, msg=f'padded-pool fallback diverged at (i={i}, t={t}, slot={slot})')`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L3764-L3853)

<a id="test-contract-7b1d6e67ded5"></a>

*test\_decode\_pretranspose\_packed\_qkv*　state_dtype=['bfloat16', 'float32']；batch_size=[2, 8, 64]。

这里执行的具名操作及参考包括 _packed_qkv、_packed_qkv_params、gated_delta_rule_decode_pretranspose。实际断言为 `torch.testing.assert_close(o_p, o_c, atol=0, rtol=0)`；`torch.testing.assert_close(s_p, s_c, atol=0, rtol=0)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L4053-L4078)

<a id="test-contract-14bf2b55947a"></a>

*test\_decode\_nontranspose\_packed\_qkv*　batch_size=[2, 8, 64]。

这里执行的具名操作及参考包括 _packed_qkv、_packed_qkv_params、gated_delta_rule_decode。实际断言为 `torch.testing.assert_close(o_p, o_c, atol=0, rtol=0)`；`torch.testing.assert_close(s_p, s_c, atol=0, rtol=0)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L4081-L4102)

<a id="test-contract-d9c2278391a1"></a>

*test\_mtp\_packed\_qkv*　batch_size=[2, 8, 64]；seq_len=[2, 4]。

这里执行的具名操作及参考包括 _packed_qkv、_packed_qkv_params。实际断言为 `torch.testing.assert_close(o_p, o_c, atol=0, rtol=0)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L4105-L4140)

<a id="test-contract-052dc4957136"></a>

*test\_decode\_bf16\_pool\_strided*　B,batch_label=[(1, 'mtp_ilp4'), (4, 'mtp_ilp4'), (16, 'wide_vec'), (32, 'wide_vec')]；pool_layout=['tight', 'padded']。

这里执行的具名操作及参考包括 gated_delta_rule_decode_pretranspose、ref_data.clone().contiguous、ref_data.clone。实际断言为 `torch.testing.assert_close(out_under_test, out_reference, atol=atol, rtol=rtol)`；`torch.testing.assert_close(pool_under_test[indices], pool_reference[indices], atol=atol, rtol=rtol)`；`torch.testing.assert_close(pool_under_test[untouched_mask], ref_data[untouched_mask], atol=0.0, rtol=0.0)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_pretranspose_bf16_padded_pool.py#L48-L182)

<a id="test-contract-83e544fb44e9"></a>

*test\_decode\_pretranspose\_pool\_noncontiguous\_state*　page_gap=[2, 3]。

这里执行的具名操作及参考包括 gated_delta_rule_decode_pretranspose。实际断言为 `torch.testing.assert_close(out_pool, out_direct, atol=atol, rtol=rtol)`；`torch.testing.assert_close(pool_under_test[indices], updated_state, atol=atol, rtol=rtol)`；`torch.testing.assert_close(pool_under_test[untouched], pool_source[untouched], atol=0.0, rtol=0.0)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_pretranspose_noncontiguous_pool.py#L36-L115)

<a id="test-contract-8e22c3f1b3fe"></a>

*test\_cp\_delta\_rule\_t\_precompute*　dtype=['float16', 'bfloat16']；seq_lens=[[128], [192, 64], [2048], [1025], [9999, 6553]]；gate_baseline=[1.0, 0.9, 0.9995]。 原测试标记：torch.inference_mode()。

这里执行的具名操作及参考包括 reference.precompute_blockwise_cp_delta_rule_t。实际断言为 `torch.testing.assert_close(our_t[t_start:t_start + ref_t.shape[0]], ref_t, atol=0.005, rtol=0.005)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_prefill_cp_delta_rule.py#L176-L228)

<a id="test-contract-05cb16fd8577"></a>

*test\_cp\_delta\_rule\_mn\_precompute*　dtype=['float16', 'bfloat16']；num_heads=[1, 2]；gate_baseline=[0.9, 0.99, 0.9995]；seq_lens, cp_chunk_len=[([64, 192], 64), ([128, 200], 128), ([1024, 3000], 1024), ([96, 64, 192], 128)]。 原测试标记：torch.inference_mode()。 各比较位于如下分支中：slot not in valid_cp_slots，具体配对见原函数。

这里执行的具名操作及参考包括 reference.blockwise_cp_delta_rule_pre_transposed。实际断言为 `torch.testing.assert_close(our_transfer[slot].transpose(-1, -2), ref_transfer, atol=atol, rtol=rtol)`；`torch.testing.assert_close(our_state[slot].transpose(-1, -2), ref_state, atol=atol, rtol=rtol)`；`torch.testing.assert_close(our_transfer[slot], torch.zeros_like(our_transfer[slot]))`；`torch.testing.assert_close(our_state[slot], torch.zeros_like(our_state[slot]))`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_prefill_cp_delta_rule.py#L268-L368)

<a id="test-contract-74899fa7f09d"></a>

*test\_cp\_delta\_rule\_fixup*　use_initial_state=[False, True]；num_heads=[1, 3]；seq_lens, cp_chunk_len=[([96, 0, 300], 128), ([1], 1), ([2], 1), ([5], 1)]。 原测试标记：torch.inference_mode()。 各比较位于如下分支中：slot not in valid_slots，具体配对见原函数。

这里执行的具名操作及参考包括 reference.cp_delta_rule_fixup_transposed、ref_transfers_by_seq.append、ref_states_by_seq.append、ref_seq_indices.append、ref_initial_states_by_seq.append。实际断言为 `torch.testing.assert_close(our_fixed_state[chunk_start + chunk_idx], seq_fixed[chunk_idx], atol=FIXUP_TF32_ATOL, rtol=FIXUP_TF32_RTOL)`；`torch.testing.assert_close(our_fixed_state[slot], torch.zeros_like(our_fixed_state[slot]))`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_prefill_cp_delta_rule.py#L371-L483)

<a id="test-contract-5549619d03b7"></a>

*test\_cp\_delta\_rule\_prefill\_varlen\_matches\_non\_cp\_prefill*　dtype=['float16', 'bfloat16']；chunk_len=[64, 128]；gate_baseline=[0.9, 0.9995]。 原测试标记：torch.inference_mode()。

这里执行的具名操作及参考包括 cp_delta_rule_prefill_dsl_sm90。实际断言为 `torch.testing.assert_close(our_o, ref_o, atol=0.04, rtol=0.04)`；`torch.testing.assert_close(our_state, ref_state, atol=0.04, rtol=0.04)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_prefill_cp_delta_rule.py#L486-L593)

<a id="test-contract-f2faaf5a80d2"></a>

*test\_cp\_delta\_rule\_prefill\_varlen\_matches\_non\_cp\_prefill\_unequal\_heads*　num_q_heads, num_k_heads, num_v_heads=[(4, 1, 1), (1, 1, 4)]。 原测试标记：torch.inference_mode()。

这里执行的具名操作及参考包括 cp_delta_rule_prefill_dsl_sm90。实际断言为 `torch.testing.assert_close(our_o, ref_o, atol=0.04, rtol=0.04)`；`torch.testing.assert_close(our_state, ref_state, atol=0.04, rtol=0.04)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_prefill_cp_delta_rule.py#L596-L698)

<a id="test-contract-b1050ecc971a"></a>

*test\_cp\_delta\_rule\_e2e\_with\_initial\_state*　dtype=['float16', 'bfloat16']；seq_lens=[[192, 64], [1025]]。 原测试标记：torch.inference_mode()。

这里执行的具名操作及参考包括 _run_non_cp_prefill。实际断言为 `torch.testing.assert_close(our_o, ref_o, atol=0.05, rtol=0.05)`；`torch.testing.assert_close(our_state, ref_state, atol=0.05, rtol=0.05)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_prefill_cp_delta_rule.py#L754-L820)

<a id="test-contract-d9f150a5ecb9"></a>

*test\_cp\_delta\_rule\_e2e*　gate_baseline=[0.9995, 0.99]；num_heads=[(1, 1, 1), (2, 2, 8), (4, 1, 1), (16, 16, 64)]；seq_lens=[[192, 64], [2048], [1025], [9999, 65530]]；dtype=['float16', 'bfloat16']。 原测试标记：torch.inference_mode()。

这里执行的具名操作及参考包括 ref_o.to。实际断言为 `torch.testing.assert_close(our_o, ref_o, atol=atol_o, rtol=rtol_o)`；`torch.testing.assert_close(our_state, ref_state, atol=atol_state, rtol=rtol_state)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_prefill_cp_delta_rule.py#L823-L918)

<a id="test-contract-79045d37f27e"></a>

*test\_checkpointing\_ssu\_int8\_rn\_parity*　nheads,head_dim,d_state,ngroups=[(16, 64, 128, 1), (32, 64, 128, 2)]；paged_cache=[False, True]；T=[6, 16]。

这里执行的具名操作及参考包括 _quantize_state_int8、_dequantize_state_int8、ref_input_state.clone。实际断言为 `torch.testing.assert_close(actual_fp32, expected_state_fp32, rtol=0.05, atol=1.1, msg='int8 RN state mismatch vs fp32 reference (dequantized)')`；`torch.testing.assert_close(test_out, ref_out, rtol=0.02, atol=1.6, msg='int8 RN output mismatch vs fp32 reference')`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L1194-L1377)

<a id="test-contract-b242e4dfb284"></a>

*test\_checkpointing\_ssu\_fp8\_rn\_parity*　nheads,head_dim,d_state,ngroups=[(16, 64, 128, 1), (32, 64, 128, 2)]；paged_cache=[False, True]；T=[6, 16]。 原测试标记：pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] &lt; 8 or (torch.cuda.get_device_capability()[0] == 8 and torch.cuda.get_device_capability()[1] &lt; 9), reason='fp8_e4m3fn requires SM 89+ (Ada Lovelace / Hopper / Blackwell)')。

这里执行的具名操作及参考包括 _quantize_state、_dequantize_state、ref_input_state.clone。实际断言为 `torch.testing.assert_close(actual_fp32, expected_state_fp32, rtol=0.1, atol=2.5, msg='fp8 RN state mismatch vs fp32 reference (dequantized)')`；`torch.testing.assert_close(test_out, ref_out, rtol=0.05, atol=4.0, msg='fp8 RN output mismatch vs fp32 reference')`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L1385-L1579)

<a id="test-contract-cf26c40a9ea9"></a>

*test\_checkpointing\_ssu\_int8\_philox*　nheads,head_dim,d_state,ngroups=[(16, 64, 128, 1), (32, 64, 128, 2)]；paged_cache=[False, True]；T=[6, 16]。

这里执行的具名操作及参考包括 _quantize_state_int8、_dequantize_state_int8。实际断言为 `torch.testing.assert_close(out_rnd, out_nornd, rtol=0.02, atol=1.6, msg='int8+SR output diverged from int8+RN')`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L2240-L2365)

<a id="test-contract-f0e6708c630d"></a>

*test\_checkpointing\_ssu\_fp8\_philox*　nheads,head_dim,d_state,ngroups=[(16, 64, 128, 1), (32, 64, 128, 2)]；paged_cache=[False, True]；T=[6, 16]。 原测试标记：pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] &lt; 8 or (torch.cuda.get_device_capability()[0] == 8 and torch.cuda.get_device_capability()[1] &lt; 9), reason='fp8_e4m3fn requires SM 89+ (Ada Lovelace / Hopper / Blackwell)')。

这里执行的具名操作及参考包括 _quantize_state、_dequantize_state。实际断言为 `torch.testing.assert_close(out_rnd, out_nornd, rtol=0.05, atol=6.0, msg='fp8+SR output diverged from fp8+RN')`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L2599-L2740)

<a id="test-contract-5b1f4541a27b"></a>

*test\_checkpointing\_state\_update\_philox*　state_dtype,paged_cache,T,_cfg_idx=[(torch.float16, True, 6, 0), (torch.float16, False, 16, 1), (torch.float16, True, 32, 0), (torch.int8, True, 6, 1), (torch.int8, False, 16, 0), (torch.int8, True, 32, 1), (torch.int16, False, 6, 0), (torch.int16, True, 16, 1), (torch.int16, False, 32, 0), (torch.float8_e4m3fn, True, 6, 1), (torch.float8_e4m3fn, False, 16, 0), (torch.float8_e4m3fn, True, 32, 1)]。 各比较位于如下分支中：is_quantized，具体配对见原函数。

这里执行的具名操作及参考包括 _QUANT_MAX_BY_DTYPE.get、_quantize_state、_dequantize_state。实际断言为 `torch.testing.assert_close(out_rounded, out_no_round, rtol=out_rtol, atol=out_atol, msg=f'Output diverged with Philox rounding ({state_dtype})')`；`torch.testing.assert_close(state_rounded[slots], state_no_round[slots], rtol=0.002, atol=0.2, msg=f'State diverged with Philox rounding ({state_dtype})')`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L3372-L3521)

</details>

<a id="source-python-conditions-state"></a>

## 递归状态的形状变化会触发哪些入口检查、测试条件或例外？

比较正常调用和失败分支时，首先区分算子运行路径上的 assert/raise 与测试框架的 skip/xfail。下面的条件来自各自固定版的原函数，预处理步骤、可选结果和调用环境决定是否会到达该行。查询一个维度时保留等号、顺序、dtype 与其他参与字段；一个通过该项的输入仍需满足同一路径的其余条件。

<a id="flashinfer-operand-schemas"></a>

## 怎样从 FlashInfer 固定调用描述配准输入轴、类型和输出？

先找实际 routine、输入/输出，再区分固定轴和变长轴。比如当约束为 batch_size_plus_1=batch_size+1 时，batch_size=2 对应长度 3 的前缀索引；它不是 3 个 batch。输出 tensor、就地修改的输入、可选值和量化 scale 分别核。下面是固定工程保存的 trace-schema，不凭“verified”标签推断本次 GPU 已执行。

<details>
<summary>gdn · 3 个实际配置</summary>

<a id="fi-trace-gdn-decode-qk4-v8-d128"></a>

**gdn_decode_qk4_v8_d128**

该原件的轴为 batch_size=可变 · Number of sequences being decoded concurrently.；seq_len=固定 · 1 · Sequence length (always 1 for single-token decode).；num_q_heads=固定 · 4 · Number of query heads (same as key heads in GVA mode).；num_k_heads=固定 · 4 · Number of key heads.；num_v_heads=固定 · 8 · Number of value heads (GVA: more value heads than query heads).；head_size=固定 · 128 · Dimension of each attention head (K dimension in query/key space, V dimension in value space).。约束为 num_v_heads &gt;= num_q_heads；num_v_heads % num_q_heads == 0；num_k_heads == num_q_heads。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [batch_size, seq_len, num_q_heads, head_size] · bfloat16 · Query tensor for single token decode. |
| 输入 | k | [batch_size, seq_len, num_k_heads, head_size] · bfloat16 · Key tensor for single token decode. |
| 输入 | v | [batch_size, seq_len, num_v_heads, head_size] · bfloat16 · Value tensor for single token decode. |
| 输入 | state | [batch_size, num_v_heads, head_size, head_size] · float32 · 可省略 · Recurrent state in k-last layout [B, H, V, K]. |
| 输入 | A_log | [num_v_heads] · float32 · Log decay parameter (learnable). Used to compute g = exp(-exp(A_log) * softplus(a + dt_bias)). |
| 输入 | a | [batch_size, seq_len, num_v_heads] · bfloat16 · Input-dependent decay from projection. |
| 输入 | dt_bias | [num_v_heads] · float32 · Decay bias (learnable). Added to &#x27;a&#x27; before softplus. |
| 输入 | b | [batch_size, seq_len, num_v_heads] · bfloat16 · Update gate input from projection. beta = sigmoid(b). |
| 输入 | scale | 原 shape=null · float32 · 可省略 · Scale factor. Default is 1/sqrt(head_size). |
| 输出 | output | [batch_size, seq_len, num_v_heads, head_size] · bfloat16 · Attention output. Shape follows num_v_heads in GVA mode. |
| 输出 | new_state | [batch_size, num_v_heads, head_size, head_size] · float32 · Updated recurrent state in k-last layout [B, H, V, K]. |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gdn_decode_qk4_v8_d128.json)

<a id="fi-trace-gdn-mtp-qk4-v8-d128"></a>

**gdn_mtp_qk4_v8_d128**

该原件的轴为 batch_size=可变 · Number of sequences being verified concurrently.；seq_len=可变 · Number of tokens to process (T &gt; 1 for MTP).；num_q_heads=固定 · 4 · Number of query heads (same as key heads in GVA mode).；num_k_heads=固定 · 4 · Number of key heads.；num_v_heads=固定 · 8 · Number of value heads (GVA: more value heads than query heads).；head_size=固定 · 128 · Dimension of each attention head (K dimension in query/key space, V dimension in value space).；pool_size=可变 · Size of the state pool for efficient batching.。约束为 num_v_heads &gt;= num_q_heads；num_v_heads % num_q_heads == 0；num_k_heads == num_q_heads；seq_len &gt; 1。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [batch_size, seq_len, num_q_heads, head_size] · bfloat16 · Query tensor for multiple tokens. |
| 输入 | k | [batch_size, seq_len, num_k_heads, head_size] · bfloat16 · Key tensor for multiple tokens. |
| 输入 | v | [batch_size, seq_len, num_v_heads, head_size] · bfloat16 · Value tensor for multiple tokens. |
| 输入 | initial_state | [pool_size, num_v_heads, head_size, head_size] · float32 · Initial recurrent state pool in k-last layout [pool_size, H, V, K]. |
| 输入 | initial_state_indices | [batch_size] · int32 · Indices mapping each batch to its initial state in the pool. |
| 输入 | A_log | [num_v_heads] · float32 · Log decay parameter (learnable). Used to compute g = exp(-exp(A_log) * softplus(a + dt_bias)). |
| 输入 | a | [batch_size, seq_len, num_v_heads] · bfloat16 · Input-dependent decay from projection. |
| 输入 | dt_bias | [num_v_heads] · float32 · Decay bias (learnable). Added to &#x27;a&#x27; before softplus. |
| 输入 | b | [batch_size, seq_len, num_v_heads] · bfloat16 · Update gate input from projection. beta = sigmoid(b). |
| 输入 | scale | 原 shape=null · float32 · 可省略 · Scale factor. Default is 1/sqrt(head_size). |
| 输入 | intermediate_states_buffer | [pool_size, seq_len, num_v_heads, head_size, head_size] · unknown · 可省略 · Optional buffer for caching intermediate states for potential rollback. |
| 输出 | output | [batch_size, seq_len, num_v_heads, head_size] · bfloat16 · Attention output for all T tokens. Shape follows num_v_heads in GVA mode. |
| 输出 | final_state | [pool_size, num_v_heads, head_size, head_size] · float32 · Updated recurrent state pool in k-last layout [pool_size, H, V, K]. |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gdn_mtp_qk4_v8_d128.json)

<a id="fi-trace-gdn-prefill-qk4-v8-d128"></a>

**gdn_prefill_qk4_v8_d128**

该原件的轴为 total_seq_len=可变 · Total number of tokens across all sequences in the batch.；num_seqs=可变 · Number of sequences in the batch.；num_q_heads=固定 · 4 · Number of query heads (same as key heads in GVA mode).；num_k_heads=固定 · 4 · Number of key heads.；num_v_heads=固定 · 8 · Number of value heads (GVA: more value heads than query heads).；head_size=固定 · 128 · Dimension of each attention head (K dimension in query/key space, V dimension in value space).；len_cu_seqlens=可变 · Length of cu_seqlens array (num_seqs + 1).。约束为 num_v_heads &gt;= num_q_heads；num_v_heads % num_q_heads == 0；num_k_heads == num_q_heads；len_cu_seqlens == num_seqs + 1；total_seq_len == cu_seqlens[-1].item()。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | q | [total_seq_len, num_q_heads, head_size] · bfloat16 · Query tensor. |
| 输入 | k | [total_seq_len, num_k_heads, head_size] · bfloat16 · Key tensor. |
| 输入 | v | [total_seq_len, num_v_heads, head_size] · bfloat16 · Value tensor. |
| 输入 | state | [num_seqs, num_v_heads, head_size, head_size] · unknown · 可省略 · Recurrent state in k-last layout [N, H, V, K]. |
| 输入 | A_log | [num_v_heads] · unknown · 可省略 · Log decay parameter (conceptual; not passed directly — precomputed into g). |
| 输入 | a | [total_seq_len, num_v_heads] · unknown · Precomputed gate values (g = exp(-exp(A_log) * softplus(a + dt_bias))). |
| 输入 | dt_bias | [num_v_heads] · unknown · 可省略 · Decay bias (conceptual; not passed directly — precomputed into g). |
| 输入 | b | [total_seq_len, num_v_heads] · unknown · Update gate values (beta = sigmoid(b)). |
| 输入 | cu_seqlens | [len_cu_seqlens] · int64 · Cumulative sequence lengths for variable-length batching. |
| 输入 | scale | 原 shape=null · float32 · 可省略 · Scale factor. Default is 1/sqrt(head_size). |
| 输出 | output | [total_seq_len, num_v_heads, head_size] · bfloat16 · Attention output. Shape follows num_v_heads in GVA mode. |
| 输出 | new_state | [num_seqs, num_v_heads, head_size, head_size] · float32 · Updated recurrent state in k-last layout [N, H, V, K]. |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gdn_prefill_qk4_v8_d128.json)

</details>

<a id="arch-case-238455a9c138"></a>

### Gated DeltaNet 解码为什么受制于状态读写？

一条序列的一步先用门控衰减之前的矩阵状态，以 k 从旧状态取预测值，用 v 与预测的差、更新系数形成 rank-one 更新，再由 q 对更新后的状态读出。要保留该版 gate/scale 的顺序、dtype 与头分组，误把 state 更新前后倒置会改变输出。状态大小是各 (D_k,D_v,heads) 和批的乘积。旧 Qwen3-Next 示例列 36 个 GDN、12 个全 attention 层、512 专家与约 19 活跃，不能把“512K floats”当所有配置常数。 原 80B/每 token 约 3B 激活以及竞赛 qk4_v8_d128_k_last 是不同输入身份。旧文把 state 写作 [Dk,Dv] 却示意 S@k；若采用这个 shape，正确读取为 kᵀS，rank-one 更新为 k·deltaᵀ。TFLA 内层再次分 tile；旧“decode 完成/prefill 在做”是当时工程状态。

[旧章 gated-delta-net L5–213](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/gated-delta-net.md?plain=1#L5-L213) · [旧章 gdn-decode-state-management L23–34](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/hands-on/gdn-decode-state-management.md?plain=1#L23-L34) · [固定源码 gdn_decode_qk4_v8_d128.json L75](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gdn_decode_qk4_v8_d128.json#L75-L83)

<a id="arch-case-8c0b13c47246"></a>

### chunk 并行如何保持跨 chunk 递归等价？

prefill 可在 chunk 中用块内矩阵运算合并三角依赖，再将每块末状态正确传给下一块，解码单 token 无这一级并行。块越大越能摊薄状态 I/O，临时矩阵却按块大小增长；短、不整齐序列必须处理尾部并将状态写回原请求。

[旧章 gated-delta-net L62–112](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/gated-delta-net.md?plain=1#L62-L112) · [旧章 chunk-parallelism L5–48](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/chunk-parallelism.md?plain=1#L5-L48) · [固定源码 gdn_decode.py L23](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_decode.py#L23-L31)

<a id="arch-case-c26c46f36c2c"></a>

### 为什么 GDN 单 token 解码和 chunk prefill 要分别选择计算？

解码的状态矩阵乘向量只沿一个新 token 更新，字节/算术比和可用 batch 通常限制 TC 利用；这不是指令禁止。旧 B200 记录 CuTe 的 B=1/64/256 约 0.3%/19%/95% 带宽，B=256 约 7600 GB/s，相对 8000 为 95%；B=64 另列 Triton 1518、CuTe 1302 GB/s，属各自对照。prefill 可把块内 token 合成 GEMM、块间延续状态。chunk_delta_h 中状态更新有真实依赖，TMA load、MMA 与输出各需对应完成信号。 旧文列 2.25 PFLOP/s（BF16 Tensor）、74.45 TFLOP/s（FP32 CUDA）、8 TB/s HBM，三者分母不同；不能说 B=1 时 tensor core “不能运行”。旧材料的 cuTile/Triton 入口不是此 CuTe 编程实现的直接依据。

[旧章 gdn-decode-kernel-no-tensor-core L3–122](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/gdn-decode-kernel-no-tensor-core.md?plain=1#L3-L122) · [旧章 qwen3.5-gdn-prefill-kernel-optimization L3–43](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/qwen3.5-gdn-prefill-kernel-optimization.md?plain=1#L3-L43) · [固定源码 gdn_decode_qk4_v8_d128.json L75](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gdn_decode_qk4_v8_d128.json#L75-L83)

<a id="arch-case-cd5f9dd5b2b8"></a>

### 变长序列的 scatter 与 state 转置分别省什么？

先依累计长度和 chunk 到 batch 的映射确定合法 token，再将结果 scatter 到原序列/状态槽，空段或末块需显式边界。chunk_o 以因果 bitmask 限制块内后续位置；向量化 cumsum 要处理尾部与前缀传递。若生产/消费的 stride 和 dtype 兼容，可用转置视图复用 state backing；只有真实索引匹配时才省一次物理转置。旧实现的编译选项与目标需单独对照。 该旧作者的 varlen 例以 0x7fffffff 标无效 offset，声称特定 1D scatter 工况 +12%；这只在该 TMA descriptor 与其 OOB 规则下适用，不能作为写入任意非法指针的手段。16 个谓词为一组用于 causal mask，输入 [N,H,K,V] 与 decode 的 [N,H,V,K] 要按实际 strides 判别可否零复制。

[旧章 qwen3.5-gdn-prefill-kernel-optimization L49–102](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/qwen3.5-gdn-prefill-kernel-optimization.md?plain=1#L49-L102)

<a id="decide-operations"></a>

## 数据传给谁，何时发生可见的效果

先认出操作的真实接收者和作用域，再核对出现非缺省实参、地址空间或控制路径的调用。声明、提交和完成分别使用各自的返回值或事件。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e37d5a80b8b1"></a><code>_assert_close</code> | <code>_assert_close('default-vk output', o_ref, o_default.squeeze(1).float()) → test_kda_decode_layout_defaults_to_vk</code> <br> <code>_assert_close('kv output', o_ref, o_v_last.squeeze(1).float()) → test_kda_decode_layout_defaults_to_vk</code> <br> <code>_assert_close('output', o_ref, o_kernel.float()) → test_kda_decode_dense</code> |
| <a id="decision-11a211d3a9e0"></a><code>_dummy_cache&#91;device&#93;</code> | <code>{'f32_1': torch.zeros(1, device=device, dtype=torch.float32), 'i32_1': torch.zeros(1, device=device, dtype=torch.int32)} → device not in _dummy_cache → _dummy_cache&#91;device&#93;</code> |
| <a id="decision-73e01caf9f63"></a><code>b_tensor</code> | <code>torch.ones(batch_size, 〈x〉, num_sab_heads, dtype=dtype_torch, device=device) * 10.0 → ¬(beta) → b_tensor；x 取 1、seq_len</code> <br> <code>torch.randn(B, T, HV, dtype=torch_dtype, device='cuda') * 0.1 if beta else torch.zeros(B, T, HV, dtype=torch_dtype, device='cuda') → b_tensor</code> |
| <a id="decision-d37988e57fe0"></a><code>condition</code> | <code>fp32_values.dtype == torch.float32 → 断言检查</code> <br> <code>offsets.dtype == torch.int64 → 断言检查</code> <br> <code>rand_bits.dtype == torch.int32 → 断言检查</code> |
| <a id="decision-7ab9b1f4f3dc"></a><code>cutlass.Int32</code> | <code>cutlass.Int32(0) → 返回调用者</code> |
| <a id="decision-9ac151ee9206"></a><code>flat_divide</code> | <code>flat_divide(sQqk_curr, tiler_qk)；flat_divide(sKqk_curr, tiler_qk)；flat_divide(sQ_scaled_curr, tiler_qk)；flat_divide(sK_scaled_curr, tiler_qk)；flat_divide(sAqkq_curr, tiler_alpha)；flat_divide(sAlast_curr, tiler_alpha_last)；flat_divide(sQqk_curr, tiler_subchunk_qk)；flat_divide(sKqk_curr, tiler_subchunk_qk)；flat_divide(sAqkq_curr, tiler_subchunk_alpha)；flat_divide(sBeta_curr, tiler_subchunk_beta)；flat_divide(sQK_curr, tiler_acc_qk_kk)；flat_divide(sKK_inv_curr, tiler_acc_qk_kk) → sQqk_slice；sKqk_slice；sQ_scaled_slice；sK_scaled_slice；sAqkq_slice；sAlast_slice；sBeta_slice；sQK_slice；sKK_inv_slice</code> |
| <a id="decision-4a6665cb989a"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor', &#91;(64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True)&#93;) → test_output_correctness</code> <br> <code>pytest.mark.parametrize('batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor', &#91;(64, 64, 64, 128, torch.bfloat16, torch.float32, True)&#93;) → test_output_correctness</code> |
| <a id="decision-eef5c4d82f12"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('dtype', &#91;'bfloat16'&#93;) → 〈x〉；x 取 test_mtp_fp32_state_with_cache_and_state_update、test_prefill_kernel_state_dtype、test_verify_kernel_mtp</code> <br> <code>pytest.mark.parametrize('dtype', &#91;'bfloat16'&#93;) → 函数入口</code> <br> <code>pytest.mark.parametrize('dtype', &#91;'float16', 'bfloat16'&#93;) → 〈x〉；x 取 test_checkpoint_correctness、test_chunked_prefill、test_prefill_kernel_basic、test_prefill_kernel_nonfull</code> <br> <code>pytest.mark.parametrize('head_size', &#91;128&#93;) → test_prefill_kernel_state_dtype</code> |
| <a id="decision-0244181bf63a"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('num_q_heads, num_k_heads, num_v_heads', &#91;(1, 1, 1), (6, 2, 2), (16, 16, 32)&#93;) → test_prefill_kernel_state_dtype</code> <br> <code>pytest.mark.parametrize('scale', &#91;'auto'&#93;) → test_prefill_kernel_state_dtype</code> <br> <code>pytest.mark.parametrize('scale', &#91;1.0, 'auto'&#93;) → 〈x〉；x 取 test_chunked_prefill、test_prefill_kernel_basic、test_prefill_kernel_nonfull</code> <br> <code>pytest.mark.parametrize('scale', &#91;1.0&#93;) → test_verify_kernel_mtp</code> |
| <a id="decision-c95a9be64a05"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('seq_lens', &#91;&#91;64&#93;, &#91;256&#93;, &#91;256, 256&#93;, &#91;64, 128, 512&#93;&#93;) → test_prefill_kernel_state_dtype</code> <br> <code>pytest.mark.parametrize('state_dtype', &#91;torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2&#93;) → test_prefill_kernel_state_dtype</code> <br> <code>pytest.mark.parametrize(('B', 'T', 'H', 'D', 'scale', 'gate_logit_normalizer', 'use_qk_l2norm_in_kernel', 'dtype'), _VS_REFERENCE_PARAMS) → 函数入口</code> |
| <a id="decision-0503fee1ad82"></a><code>scale</code> | <code>1.0 → scale</code> <br> <code>K ** (-0.5) → scale</code> |
| <a id="decision-dfb8f32f9c1a"></a><code>state_scale</code> | <code>1.0 / encode_scale → state_dtype == torch.int16 → state_scale</code> |
| <a id="decision-8bc5f85a323f"></a><code>tScaledB&#91;reg_idx&#93;</code> | <code>0.0 → while work_tile.is_valid_tile ∧ chunk_idx ∈ cutlass.range(C, unroll=1) ∧ cutlass.const_expr(self.has_varlen) ∧ chunk_size_limit &lt; L or chunk_offset &gt; 0 ∧ reg_idx ∈ cutlass.range(cute.size(tScaledB), unroll_full=True) ∧ l_coord &gt;= chunk_size_limit or l_coord &lt; chunk_offset → tScaledB&#91;reg_idx&#93;</code> |
| <a id="decision-304e9c42b29f"></a><code>torch.tensor</code> | <code>torch.tensor(chunk_indices, dtype=torch.int32, device='cuda') → chunk_indices</code> <br> <code>torch.tensor(chunk_offsets, dtype=torch.int32, device='cuda') → chunk_offsets</code> <br> <code>torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int32, device=device) → T ∈ T_vals → cu_seqlens</code> <br> <code>torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int32, device=device) → total_len ∈ total_len_vals → cu_seqlens</code> |
| <a id="decision-8ea60c804d90"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(output_fi.float(), output_tr.float(), rtol=rtol, atol=atol)；torch.testing.assert_close(state_fi.float(), state_tr.float(), rtol=rtol, atol=atol) → verify_correctness；verify_correctness_pretranspose</code> |
| <a id="decision-2287a6338e27"></a><code>total_elements</code> | <code>ssm_state_cache_size * state_cache_batch_stride → total_elements</code> |
| <a id="decision-c582fb9515c0"></a><code>vecs_32&#91;lane_id,</code> | <code>cumprod * scale → i ∈ cutlass.range_constexpr(num_iters) ∧ ¬(cutlass.const_expr(channel2_neg_end_rcp)) → vecs_32&#91;lane_id, i, AlphaProcessor.CUMPROD_SCALE&#93;</code> |

固定源码示例。[test_selective_state_update_mtp.py L317-L320](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_selective_state_update_mtp.py#L317-L320) · [test_selective_state_update_stp.py L232-L235](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_selective_state_update_stp.py#L232-L235)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-308516df6d35"></a><code>_assert_close</code> | <code>_assert_close('state', state_ref, state_kernel) → test_kda_decode_dense</code> |
| <a id="decision-c375fb1ce50e"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('batch_size', &#91;1, 2, 4, 8, 16, 32, 64, 128, 256, 512&#93;) → test_mtp_fp32_state_with_cache_and_state_update</code> <br> <code>pytest.mark.parametrize('batch_size', &#91;1, 2, 4, 8, 16&#93;) → test_verify_kernel_mtp</code> <br> <code>pytest.mark.parametrize('batch_size', &#91;1, 4, 16&#93;) → test_mtp_fp32_state_pool</code> <br> <code>pytest.mark.parametrize('batch_size', &#91;1, 4&#93;) → test_mtp_fp32_state_pool_non_contiguous</code> <br> <code>pytest.mark.parametrize('block_size', &#91;32&#93;) → test_prefill_kernel_nonfull</code> |
| <a id="decision-7684c93149bc"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('block_size', &#91;64&#93;) → test_chunked_prefill</code> <br> <code>pytest.mark.parametrize('block_size', &#91;64&#93;) → test_prefill_kernel_basic</code> <br> <code>pytest.mark.parametrize('checkpoint_every_n_tokens', &#91;64, 128&#93;) → test_checkpoint_correctness</code> <br> <code>pytest.mark.parametrize('head_size', &#91;128&#93;) → 〈x〉；x 取 test_checkpoint_correctness、test_chunked_prefill、test_prefill_kernel_basic、test_prefill_kernel_nonfull、test_verify_kernel_mtp</code> |
| <a id="decision-35e14bbda625"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('num_q_heads, num_k_heads, num_v_heads', &#91;(1, 1, 1), (4, 1, 1), (3, 3, 3), (6, 2, 2), (1, 1, 2), (2, 2, 4), (16, 16, 32), (16, 16, 64)&#93;) → 〈x〉；x 取 test_prefill_kernel_basic、test_prefill_kernel_nonfull</code> <br> <code>pytest.mark.parametrize('num_q_heads, num_k_heads, num_v_heads', &#91;(16, 16, 32)&#93;) → test_verify_kernel_mtp</code> <br> <code>pytest.mark.parametrize('num_q_heads, num_k_heads, num_v_heads', &#91;(16, 16, 64)&#93;) → 函数入口</code> |
| <a id="decision-914efad2157c"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('num_q_heads, num_k_heads, num_v_heads', &#91;(4, 1, 1), (2, 2, 4)&#93;) → test_checkpoint_correctness</code> <br> <code>pytest.mark.parametrize('num_q_heads, num_k_heads, num_v_heads', &#91;(6, 2, 2), (2, 2, 4), (16, 16, 32), (16, 16, 64)&#93;) → test_chunked_prefill</code> <br> <code>pytest.mark.parametrize('seq_len', &#91;2, 3, 4, 5, 6, 7, 8&#93;) → test_mtp_fp32_state_with_cache_and_state_update</code> <br> <code>pytest.mark.parametrize('seq_len', &#91;2, 4, 8&#93;) → test_verify_kernel_mtp</code> |
| <a id="decision-3d20b4e4324b"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('seq_len', &#91;2, 4&#93;) → test_mtp_fp32_state_pool</code> <br> <code>pytest.mark.parametrize('seq_len', &#91;2, 4&#93;) → test_mtp_fp32_state_pool_non_contiguous</code> <br> <code>pytest.mark.parametrize('seq_lens', &#91;&#91;256&#93;, &#91;128, 256, 512&#93;&#93;) → test_checkpoint_correctness</code> <br> <code>pytest.mark.parametrize('seq_lens', &#91;&#91;31&#93;, &#91;61&#93;, &#91;91&#93;, &#91;121&#93;, &#91;251&#93;, &#91;511, 501&#93;, &#91;31, 63, 93, 123, 150, 500&#93;&#93;) → test_prefill_kernel_nonfull</code> |
| <a id="decision-6a41a57a6198"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('seq_lens', &#91;&#91;64&#93;, &#91;128&#93;, &#91;256&#93;, &#91;256, 256&#93;, &#91;64, 128, 512&#93;&#93;) → test_prefill_kernel_basic</code> <br> <code>pytest.mark.parametrize('seq_lens1, seq_lens2', list(zip(&#91;&#91;61&#93;, &#91;128&#93;, &#91;511, 501&#93;, &#91;256, 256&#93;, &#91;123, 150, 500&#93;, &#91;64, 128, 512&#93;&#93;, &#91;&#91;128&#93;, &#91;61&#93;, &#91;256, 256&#93;, &#91;511, 501&#93;, &#91;64, 128, 512&#93;, &#91;123, 150, 500&#93;&#93;, strict=True))) → test_chunked_prefill</code> |
| <a id="decision-fb5ed406b883"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('〈x〉', &#91;False, True&#93;) → test_mtp_fp32_state_pool；x 取 cache_intermediate_states、use_separate_output_indices</code> <br> <code>pytest.mark.parametrize(('H', 'D'), &#91;pytest.param(8, 64, id='H8-D64'), pytest.param(16, 128, id='H16-D128')&#93;) → 函数入口</code> |
| <a id="decision-7a50c9fcdc5d"></a><code>torch.cuda.manual_seed</code> | <code>torch.cuda.manual_seed(0) → test_gdn_decode_bf16_state_mtp_split_pool</code> <br> <code>torch.cuda.manual_seed(42) → test_output_state_indices_same_as_input</code> <br> <code>torch.cuda.manual_seed(seed) → seed is not None → _test_mtp_fp32_state_pool</code> |
| <a id="decision-2cc5f664bfaf"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(out_pool, out_direct, atol=atol, rtol=rtol) → 函数入口</code> <br> <code>torch.testing.assert_close(ref_f, tri_f, atol=atol, rtol=rtol, msg=f'{prefix} diff: {abs_diff:.6f}') → assert_close</code> <br> <code>torch.testing.assert_close(〈x〉&#91;explicit_pool_idx&#93;, updated_state&#91;0&#93;, atol=atol, rtol=rtol) → 函数入口；x 取 pool_storage、pool_under_test</code> |

固定源码示例。[test_decode_delta_rule.py L1224](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L1224) · [test_decode_delta_rule.py L1225](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L1225)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-3f3f82950cb9"></a><code>coalesce</code> | <code>coalesce( tile_to_shape(UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;TileT&gt;, Int&lt;TileK&gt;&gt;{}, Step&lt;_1, _2&gt;{}), Shape&lt;_1, _1&gt;{})；coalesce( tile_to_shape(UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;TileT&gt;, Int&lt;TileT&gt;&gt;{}, Step&lt;_1, _2&gt;{}), Shape&lt;_1, _1&gt;{})；coalesce( tile_to_shape(UMMA::Layout_K_SW128_Atom&lt;float&gt;{}, Shape&lt;Int&lt;TileT&gt;, Int&lt;TileK&gt;&gt;{}, Step&lt;_1, _2&gt;{}), Shape&lt;_1, _1&gt;{})；coalesce( tile_to_shape(UMMA::Layout_MN_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;TileK&gt;, Int&lt;TileT&gt;&gt;{}, Step&lt;_1, _2&gt;{}), Shape&lt;_1, _1&gt;{}) → kda::sm100::KdaChunkFwdRecompWUMainloopSm100</code> |
| <a id="decision-445e8e8973bf"></a><code>coalesce</code> | <code>coalesce( tile_to_shape(UMMA::Layout_K_SW64_Atom&lt;ku::bf16&gt;{}, Shape&lt;Int&lt;TileT&gt;, Int&lt;TileK&gt;&gt;{}, Step&lt;_1, _2&gt;{}), Shape&lt;_1, _1&gt;{})；coalesce( tile_to_shape(UMMA::Layout_K_SW128_Atom&lt;float&gt;{}, Shape&lt;Int&lt;TileT&gt;, Int&lt;TileK&gt;&gt;{}, Step&lt;_1, _2&gt;{}), Shape&lt;_1, _1&gt;{})；coalesce( tile_to_shape( UMMA::Layout_K_SW128_Atom&lt;ku::tf32&gt;{}, Shape&lt;Int&lt;SubTileT * NumTiles&gt;, Int&lt;TileK&gt;&gt;{}, Step&lt;_1, _2&gt;{}), Shape&lt;_1, _1&gt;{}) → kda::sm100::KdaChunkFwdIntraMainloopSm100</code> |
| <a id="decision-05dc087dc934"></a><code>cuda_major</code> | <code>int(torch.version.cuda.split('.')&#91;0&#93;) if torch.version.cuda else 0 → is_sm100a_supported(device) → cuda_major</code> |
| <a id="decision-ae1744ad1341"></a><code>flashinfer.mamba.selective_state_update</code> | <code>flashinfer.mamba.selective_state_update(state, x, dt, A, B, C, D, z=z, dt_bias=dt_bias, dt_softplus=dt_softplus, state_batch_indices=slot_idx, cache_steps=cache_steps, algorithm=algorithm) → ¬(is_varlen) ∧ backend == 'flashinfer' → 返回调用者</code> |
| <a id="decision-be70ce94b266"></a><code>flashinfer.mamba.selective_state_update</code> | <code>flashinfer.mamba.selective_state_update(state, x, dt, A, B, C, D, z=z, dt_bias=dt_bias, dt_softplus=dt_softplus, state_batch_indices=src_indices, algorithm=algorithm, dst_state_batch_indices=dst_indices, num_accepted_tokens=num_accepted, cu_seqlens=cu_seqlens, cache_steps=cache_steps) → is_varlen ∧ backend == 'flashinfer' → 返回调用者</code> |
| <a id="decision-6162e56f5cb0"></a><code>gen_selective_state_update_sm100_module</code> | <code>gen_selective_state_update_sm100_module(*args) → sm_major &gt;= 10 → 返回调用者</code> <br> <code>gen_selective_state_update_sm100_module(*args).build_and_load() → sm_major &gt;= 10 → 返回调用者</code> |
| <a id="decision-781846f14740"></a><code>gen_selective_state_update_sm90_module</code> | <code>gen_selective_state_update_sm90_module(*args) → ¬(sm_major &gt;= 10) ∧ sm_major &gt;= 9 → 返回调用者</code> <br> <code>gen_selective_state_update_sm90_module(*args).build_and_load() → ¬(sm_major &gt;= 10) ∧ sm_major &gt;= 9 → 返回调用者</code> |
| <a id="decision-4f7f18a09e8d"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(Shape&lt;Int&lt;TileT&gt;, Int&lt;TileK&gt;&gt;{}) → kda::sm100::KdaChunkFwdRecompWUMainloopSm100::prologue_loop；(StoreQG) → kda::sm100::KdaChunkFwdRecompWUMainloopSm100::prologue_loop</code> <br> <code>make_identity_tensor(select&lt;0, 1&gt;(TileShapeKK{})) → kda::sm100::KdaChunkFwdIntraMainloopSm100::inverse_loop</code> |
| <a id="decision-a5fc21b6df6d"></a><code>not</code> | <code>not args.allow_output_mismatch → len(tested_backends) &gt; 0 and run_refcheck and has_reference_output ∧ i ∈ range(len(tested_backends)) ∧ num_different_elements_percentage &gt; mismatch_threshold_pct → 决定真/假分支</code> |

固定源码示例。[selective_state_update.py L63](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mamba/selective_state_update.py#L63) · [selective_state_update.py L65](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mamba/selective_state_update.py#L65)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-2492f17773c9"></a><code>k_stage_offset</code> | <code>k_stage_offset + num_chunks_wu → ¬(warp_idx == self.load_warp_id) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx in self.cuda_warp_ids ∧ while should_continue → k_stage_offset</code> |

固定源码示例。[lightning_attn_sm100.py L1972](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/cula/ops/lightning_attn_sm100.py#L1972)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b40e2f32fb27"></a><code>condition</code> | <code>_BF16_OVERFLOW_POOL_IDX == 4096 → 断言检查</code> <br> <code>n % 2 == 0 → 断言检查</code> <br> <code>n % 4 == 0 → 断言检查</code> |
| <a id="decision-7329d63e15e2"></a><code>cuda_major</code> | <code>int(torch.version.cuda.split('.')&#91;0&#93;) if torch.version.cuda else 0 → cuda_major</code> |
| <a id="decision-a2adfcf3b1c0"></a><code>flashinfer.gdn_decode.gated_delta_rule_decode.fi_trace</code> | <code>flashinfer.gdn_decode.gated_delta_rule_decode.fi_trace(q=q, k=k, v=v, state=state, A_log=A_log, a=a, dt_bias=dt_bias, b=b) → defn</code> |
| <a id="decision-880674119e90"></a><code>flashinfer_api</code> | <code>flashinfer_api(trace=selective_state_update_trace) → selective_state_update</code> |
| <a id="decision-44182267bde5"></a><code>kernel_func</code> | <code>run_small_varlen if is_varlen_decode else run_small → use_small_batch → kernel_func</code> |
| <a id="decision-38325f3f341a"></a><code>num_blocks</code> | <code>num_seqs * EH → cutlass.const_expr(self.has_varlen) → num_blocks</code> |
| <a id="decision-cc710b190185"></a><code>sm_major</code> | <code>sm_major &gt;= 10 → 决定真/假分支</code> <br> <code>sm_major &gt;= 9 → ¬(sm_major &gt;= 10) → 决定真/假分支</code> |

固定源码示例。[selective_state_update.py L103](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mamba/selective_state_update.py#L103) · [selective_state_update.py L62](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mamba/selective_state_update.py#L62)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-8347f18862ae"></a><code>V_TILE_ROWS</code> | <code>16 → _v_tile_env == '16' → V_TILE_ROWS</code> |
| <a id="decision-6bd5d465a561"></a><code>_BF16_TIGHT_SLOT_STRIDE</code> | <code>32 * 128 * 128 → _BF16_TIGHT_SLOT_STRIDE</code> |
| <a id="decision-07419e34914a"></a><code>_PADDED_SLOT_STRIDE</code> | <code>540672 → _PADDED_SLOT_STRIDE</code> |
| <a id="decision-80d62d44f9c7"></a><code>_assert_close</code> | <code>_assert_close('default-vk state', state_ref, state_default) → test_kda_decode_layout_defaults_to_vk</code> <br> <code>_assert_close('kv state', state_ref, state_v_last.permute(0, 1, 3, 2).contiguous()) → test_kda_decode_layout_defaults_to_vk</code> |
| <a id="decision-eeafbe8082a4"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(select&lt;0, 2&gt;(TileShapeQK_Quar{}))；make_identity_tensor(select&lt;0, 1&gt;(TileShapeQK{}))；make_identity_tensor(Shape&lt;Int&lt;HeadSizeV&gt;, Int&lt;BlkSeqKV&gt;&gt;{})；make_identity_tensor(Shape&lt;Int&lt;HeadSizeV&gt;, Int&lt;HeadSizeQK&gt;&gt;{})；make_identity_tensor(Shape&lt;Int&lt;HeadSizeQK&gt;, Int&lt;BlkSeqQ&gt;&gt;{})；make_identity_tensor(select&lt;0, 2&gt;(TileShapeQK{}))；make_identity_tensor(select&lt;0, 1&gt;(TileShape_SubChunk{})) → cMq_quar；cMqk；cV；cS；cO；cMq；cMqk_subchunk</code> |
| <a id="decision-67b1ecbc9187"></a><code>non_selected_mask&#91;::stride_multiplier&#93;</code> | <code>False → non_selected_mask&#91;::stride_multiplier&#93;</code> |
| <a id="decision-10f1ecb05a7d"></a><code>pad_shape&#91;1&#93;</code> | <code>shape&#91;1&#93; + pad → pad_shape&#91;1&#93;</code> |
| <a id="decision-bc3ccb8d9132"></a><code>pad_shape&#91;dim&#93;</code> | <code>shape&#91;dim&#93; + pad → pad_shape&#91;dim&#93;</code> |
| <a id="decision-12141f0b5b19"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('stride_multiplier', &#91;2, 3&#93;) → test_mtp_fp32_state_pool_non_contiguous</code> |
| <a id="decision-8dbb35806c5d"></a><code>state_layout_is_kv</code> | <code>False → h0_source is None ∧ state_layout == 'vk' → state_layout_is_kv</code> <br> <code>False → normalized_layout == 'vk' → state_layout_is_kv</code> <br> <code>False → state_layout_is_kv</code> <br> <code>True → h0_source is None ∧ ¬(state_layout == 'vk') → state_layout_is_kv</code> <br> <code>True → ¬(h0_source is None) ∧ h0_source.dim() == 4 and h0_source.shape&#91;1&#93; == HV ∧ state_layout == 'kv' → state_layout_is_kv</code> |
| <a id="decision-75a4f5f22f22"></a><code>tTR_rQ&#91;subtile_idx&#93;</code> | <code>0.0 → while work_tile.is_valid_tile ∧ chunk_idx ∈ cutlass.range(C, unroll=1) ∧ cutlass.const_expr(self.has_varlen) ∧ chunk_size_limit &lt; L or chunk_offset &gt; 0 ∧ subtile_idx ∈ cutlass.range(cute.size(tTR_rQ), unroll_full=True) ∧ m &gt;= chunk_size_limit or m &lt; chunk_offset or n &gt;= chunk_size_limit or (n &lt; chunk_offset) → tTR_rQ&#91;subtile_idx&#93;</code> |
| <a id="decision-b40db20d2c98"></a><code>tiled_s2r_p_io</code> | <code>None → tiled_s2r_p_io</code> |
| <a id="decision-b5c986f0ed2a"></a><code>tiled_s2r_p_state</code> | <code>None → tiled_s2r_p_state</code> |
| <a id="decision-de8ce7ac58dc"></a><code>tiled_s2r_x</code> | <code>None → tiled_s2r_x</code> |
| <a id="decision-d3a6ed7fd770"></a><code>use_vtile</code> | <code>False → ¬(_vtile_env == '1') ∧ _vtile_env == '0' → use_vtile</code> <br> <code>True → _vtile_env == '1' → use_vtile</code> |

固定源码示例。[recurrent_kda.py L2176](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/kda_kernels/recurrent_kda.py#L2176) · [recurrent_kda.py L2178](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/kda_kernels/recurrent_kda.py#L2178)

<a id="decide-predicates"></a>

## 哪些输入会触发编译或运行门禁

先把输入代入右列的布尔式。编译期约束要求表达式为真；条件中出现的 mode 序号依照这个特化的张量布局。

### 调度、目标与后端

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-65b2ccb89296"></a><code>sizeof(Element) == 2</code> | <code>mainloop_kda_fwd.hpp，kda::sm90::collective::FlatMainloopTmaWarpSpecializedKdaFwd::compute；kda::sm90::collective::FlatMainloopTmaWarpSpecializedKdaFwd::compute_aux_safe</code> |
| <a id="decision-00edb2fe0ef3"></a><code>sizeof(InverseType) == sizeof(Element</code> | <code>mainloop_kda_fwd.hpp，kda::sm90::collective::FlatMainloopTmaWarpSpecializedKdaFwd::compute；kda::sm90::collective::FlatMainloopTmaWarpSpecializedKdaFwd::compute_aux_safe</code> |

固定源码示例。[mainloop_kda_fwd.hpp L786-L1434](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/csrc/kda/sm90/collective/mainloop_kda_fwd.hpp#L786-L1434) · [mainloop_kda_fwd.hpp L981-L1519](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/csrc/kda/sm90/collective/mainloop_kda_fwd.hpp#L981-L1519)

<a id="decide-reject"></a>

## 怎样从拒绝条件找出需要修改的输入

Python 入口在相应分支检查 shape、dtype、参数组合或可用后端。表中写“触发”时，表达式为真即执行所列异常。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d09371298776"></a><code>KDAChunkwise.scale_M_inverse_with_beta</code> | <code>入口或内部要求 sM.element_type == cutlass.BFloat16</code> |
| <a id="decision-fbfe04a29f7a"></a><code>SSDCombined.__init__</code> | <code>入口或内部要求 io_dtype == torch.bfloat16； f'io_dtype must be bfloat16, got {io_dtype}'</code> <br> <code>入口或内部要求 state_dtype in _state_dtype_map； f'state_dtype must be one of {list(_state_dtype_map.keys())}, got {state_dtype}' → _state_dtype_map={torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}</code> |
| <a id="decision-ce27dbaadeac"></a><code>SSDCombined.run</code> | <code>入口或内部要求 A.dtype == torch.float32； f'A must be float32, got {A.dtype}'</code> <br> <code>入口或内部要求 B.dtype == io_torch_dtype； f"B dtype {B.dtype} doesn't match {io_torch_dtype}" → io_torch_dtype=self._io_torch_dtype</code> <br> <code>入口或内部要求 C.dtype == io_torch_dtype； f"C dtype {C.dtype} doesn't match {io_torch_dtype}" → io_torch_dtype=self._io_torch_dtype</code> <br> <code>入口或内部要求 dA_cumsum.dtype == cutlass_torch.dtype(self._cumsum_dtype)； f"dA_cumsum dtype {dA_cumsum.dtype} doesn't match cumsum_dtype {self._cumsum_dtype}"</code> |
| <a id="decision-5815ecb47e9a"></a><code>SSDCombined.run</code> | <code>入口或内部要求 out.dtype == io_torch_dtype； f"out dtype {out.dtype} doesn't match {io_torch_dtype}" → io_torch_dtype=self._io_torch_dtype；out=torch.empty(batch, nheads, headdim, nchunks, chunk_size, dtype=x.dtype, device=x.device)</code> <br> <code>入口或内部要求 x.dtype == io_torch_dtype； f"x dtype {x.dtype} doesn't match {io_torch_dtype}" → io_torch_dtype=self._io_torch_dtype</code> |
| <a id="decision-949e666c1227"></a><code>SSDCombined.run；在 chunk_indices is not None</code> | <code>入口或内部要求 chunk_indices.dtype == torch.int32； f'chunk_indices must be int32, got {chunk_indices.dtype}'</code> |
| <a id="decision-4f443b3e1e6b"></a><code>SSDCombined.run；在 chunk_offsets is not None</code> | <code>入口或内部要求 chunk_offsets.dtype == torch.int32； f'chunk_offsets must be int32, got {chunk_offsets.dtype}'</code> |
| <a id="decision-de3e1a2fce30"></a><code>SSDCombined.run；在 out is not None</code> | <code>入口或内部要求 out.dtype == x.dtype； f"out dtype {out.dtype} doesn't match x dtype {x.dtype}"</code> |
| <a id="decision-07e41eaaf1df"></a><code>SSDCombined.run；在 self._has_d and D is not None</code> | <code>入口或内部要求 D.dtype == io_torch_dtype； f"D dtype {D.dtype} doesn't match io_dtype {io_torch_dtype}" → io_torch_dtype=self._io_torch_dtype</code> |
| <a id="decision-9ab2421d5cb9"></a><code>SSDCombined.run；在 self._has_init_states and initial_states is not None</code> | <code>入口或内部要求 initial_states.dtype == self._state_torch_dtype； f"init_states dtype {initial_states.dtype} doesn't match state_dtype {self._state_torch_dtype}"</code> |
| <a id="decision-a76322f547c9"></a><code>SSDCombined.run；在 seq_idx is not None</code> | <code>入口或内部要求 seq_idx.dtype in (torch.int32, torch.int64)； f'seq_idx must be int32 or int64, got {seq_idx.dtype}'</code> |
| <a id="decision-b2cc122e5d64"></a><code>SSDCombined.run；在 z is not None</code> | <code>入口或内部要求 z.dtype == io_torch_dtype； f"z dtype {z.dtype} doesn't match {io_torch_dtype}" → io_torch_dtype=self._io_torch_dtype</code> |
| <a id="decision-2e52869a5aa3"></a><code>SSDKernel.__init__</code> | <code>入口或内部要求 acc_dtype in {cutlass.Float32}</code> <br> <code>入口或内部要求 cumsum_delta_dtype in {cutlass.Float32}</code> <br> <code>入口或内部要求 io_dtype in {cutlass.Float16, cutlass.BFloat16}</code> |
| <a id="decision-ba7120d690b1"></a><code>_prepare_output_tensor</code> | <code>触发 ValueError out.dtype != torch.bfloat16； f'Unexpected out dtype: {out.dtype}; expected torch.bfloat16'</code> |
| <a id="decision-1daa7d9e4a2e"></a><code>checkpointing_ssu；在 D is not None and dt_bias is not None</code> | <code>入口或内部要求 D.dtype == dt_bias.dtype； f'D.dtype ({D.dtype}) and dt_bias.dtype ({dt_bias.dtype}) must match'</code> |
| <a id="decision-f54c028cddba"></a><code>checkpointing_ssu；在 cu_seqlens is not None</code> | <code>入口或内部要求 cu_seqlens.dim() == 1 and cu_seqlens.dtype == torch.int32； f'cu_seqlens must be a 1D int32 CUDA tensor, got shape {tuple(cu_seqlens.shape)} dtype {cu_seqlens.dtype}'</code> |
| <a id="decision-7bc00d4639fd"></a><code>checkpointing_ssu；在 rand_seed is not None</code> | <code>入口或内部要求 isinstance(rand_seed, torch.Tensor)； 'rand_seed must be a CUDA int64 tensor'</code> <br> <code>入口或内部要求 philox_rounds &gt; 0</code> <br> <code>入口或内部要求 rand_seed.dtype == torch.int64； f'rand_seed must be int64, got {rand_seed.dtype}'</code> |
| <a id="decision-1d0fc555a40a"></a><code>checkpointing_ssu；在 state.dtype in _quantized_state_dtypes</code> | <code>入口或内部要求 d_split == 1 or d_split is None； f'8-bit state (int8/fp8) requires d_split=1 (got d_split={d_split}); the M-shard-per-warp layout needs D_PER_CTA / 4 &gt;= 16.'</code> <br> <code>入口或内部要求 state_scale is not None； f'state.dtype={state.dtype} requires a state_scale tensor of shape (cache, nheads, dim) and dtype float32'</code> <br> <code>入口或内部要求 state_scale.dtype == torch.float32； f'state_scale must be float32 (got {state_scale.dtype})'</code> <br> <code>入口或内部要求 state_scale.is_cuda； 'state_scale must be a CUDA tensor'</code> |
| <a id="decision-422070da0fd3"></a><code>checkpointing_ssu；在 state.dtype in _quantized_state_dtypes</code> | <code>入口或内部要求 state_scale.shape == (cache_size, nheads_state, dim_state)； f'state_scale shape mismatch: expected {(cache_size, nheads_state, dim_state)}, got {tuple(state_scale.shape)}'</code> |
| <a id="decision-2eb2a95dc58d"></a><code>checkpointing_ssu；在 ¬(state.dtype in _quantized_state_dtypes)</code> | <code>入口或内部要求 state_scale is None； f'state_scale must be None for non-quantized state.dtype={state.dtype} (allowed quantized dtypes: {_quantized_state_dtypes})' → _quantized_state_dtypes=(torch.int8, torch.float8_e4m3fn)</code> |
| <a id="decision-880c4a8de4f6"></a><code>chunk_kda_bwd_wy_dqkg_fused</code> | <code>入口或内部要求 cu_seqlens is not None and chunk_indices is not None → chunk_indices=prepare_chunk_indices(cu_seqlens, chunk_size)；cu_seqlens=prepare_uniform_cu_seqlens(B, T, device, torch.int32)</code> <br> <code>入口或内部要求 cu_seqlens.dtype == torch.int32； 'cu_seqlens must be int32' → cu_seqlens=prepare_uniform_cu_seqlens(B, T, device, torch.int32)</code> |
| <a id="decision-5f36980d62e7"></a><code>chunk_kda_fwd_intra</code> | <code>入口或内部要求 cu_seqlens.dtype == torch.int32 and chunk_indices.dtype == torch.int32； 'cu_seqlens and chunk_indices must be int32 for cuda impl' → chunk_indices=prepare_chunk_indices(cu_seqlens, BT)；cu_seqlens=prepare_uniform_cu_seqlens(B, T, q.device, torch.int32)</code> |
| <a id="decision-a53b295d4138"></a><code>cula_kda_prefill</code> | <code>入口或内部要求 beta.dtype == torch.bfloat16 or beta.dtype == torch.float32； 'beta must be in bfloat16 or float32.'</code> <br> <code>入口或内部要求 q.dtype == k.dtype == v.dtype == torch.bfloat16； 'q, k, v must be in bfloat16.'</code> |
| <a id="decision-6769412eaba0"></a><code>cula_kda_prefill；在 initial_state is not None</code> | <code>入口或内部要求 initial_state.dtype == torch.float32； 'initial_state must be in float32.'</code> |
| <a id="decision-b35a333bf055"></a><code>delta_rule_prefill_dsl</code> | <code>触发 RuntimeError alpha is not None and alpha.dtype != torch.float32； f'alpha must have dtype torch.float32, got {alpha.dtype}'</code> <br> <code>触发 RuntimeError beta is not None and beta.dtype != torch.float32； f'beta must have dtype torch.float32, got {beta.dtype}'</code> <br> <code>触发 RuntimeError cu_seqlens.dtype != torch.int64； f'cu_seqlens must have dtype torch.int64, got {cu_seqlens.dtype}'</code> |
| <a id="decision-1ff73f2bb8ab"></a><code>delta_rule_prefill_dsl</code> | <code>触发 RuntimeError init_state is not None and init_state.dtype != torch.float32； f'init_state must have dtype torch.float32, got {init_state.dtype}'</code> <br> <code>触发 RuntimeError k.dtype != q.dtype or v.dtype != q.dtype or o.dtype != q.dtype； f'q/k/v/o dtypes must match, got {q.dtype}, {k.dtype}, {v.dtype}, {o.dtype}'</code> <br> <code>触发 RuntimeError kernel_dtype is None； f'DSL kernel only supports fp16/bf16 inputs, got {q.dtype}'</code> |
| <a id="decision-600c3740842c"></a><code>delta_rule_prefill_dsl</code> | <code>触发 RuntimeError state.dtype != torch.float32； f'state must have dtype torch.float32, got {state.dtype}'</code> |
| <a id="decision-01d1361000cc"></a><code>flash_kda_prefill</code> | <code>入口或内部要求 beta.dtype == torch.bfloat16 or beta.dtype == torch.float32； 'beta must be in bfloat16 or float32.'</code> <br> <code>入口或内部要求 q.dtype == k.dtype == v.dtype == torch.bfloat16； 'q, k, v must be in bfloat16.'</code> |
| <a id="decision-03c166a2d345"></a><code>flash_kda_prefill；在 initial_state is not None</code> | <code>入口或内部要求 initial_state.dtype == torch.float32； 'initial_state must be in float32.'</code> |
| <a id="decision-dd92ccb51a45"></a><code>kda_decode；在 ¬(scale is None)</code> | <code>入口或内部要求 scale &gt; 0 → scale=K ** (-0.5)</code> |
| <a id="decision-9f6b64e09ac4"></a><code>run_recurrent_kda</code> | <code>触发 TypeError dt_bias is not None and dt_bias.dtype != torch.float32； f'dt_bias must be float32, got {dt_bias.dtype}'</code> |
| <a id="decision-943de27dceca"></a><code>run_recurrent_kda；在 (name, tensor) ∈ (('q', q), ('k', k), ('v', v), ('g', g), ('beta', beta))</code> | <code>触发 TypeError tensor.dtype != torch.bfloat16； f'{name} must be bfloat16, got {tensor.dtype}'</code> |
| <a id="decision-65a2d595e2ac"></a><code>run_recurrent_kda；在 cu_seqlens is not None ∧ num_spec_tokens is not None</code> | <code>触发 ValueError ssm_state_indices.ndim != 2 or ssm_state_indices.shape&#91;1&#93; != NUM_TOKENS； f'ssm_state_indices must be 2D &#91;N, {NUM_TOKENS}&#93; in spec mode, got shape {list(ssm_state_indices.shape)}' → ssm_state_indices=torch.arange(B * T_spec, dtype=torch.int32, device=device).reshape(B, T_spec)</code> |
| <a id="decision-1251d2bee4e6"></a><code>run_recurrent_kda；在 cu_seqlens is not None ∧ num_spec_tokens is not None</code> | <code>触发 ValueError ssm_state_indices.shape&#91;0&#93; != N； f'ssm_state_indices.shape&#91;0&#93;={ssm_state_indices.shape&#91;0&#93;} must equal N={N} (cu_seqlens.shape&#91;0&#93;-1)' → N=cu_seqlens.shape&#91;0&#93; - 1；ssm_state_indices=torch.arange(B * T_spec, dtype=torch.int32, device=device).reshape(B, T_spec)</code> |
| <a id="decision-dcd4f3fd2f46"></a><code>run_recurrent_kda；在 use_gate_in_kernel</code> | <code>触发 TypeError A_log.dtype != torch.float32； f'A_log must be float32, got {A_log.dtype}'</code> |
| <a id="decision-02e5ec52265f"></a><code>test_decode_pretranspose_pool_int64_offset</code> | <code>测试要求 pool_under_test.shape == (pool_size, HV, V, K) → pool_size=explicit_pool_idx + 1；pool_under_test=pool_storage&#91;:, :HV, :, :&#93;</code> <br> <code>测试要求 pool_under_test.stride() == (_PADDED_SLOT_STRIDE, V * K, K, 1) → pool_under_test=pool_storage&#91;:, :HV, :, :&#93;</code> |
| <a id="decision-7475208a9591"></a><code>test_decode_pretranspose_pool_int64_offset_bf16</code> | <code>测试要求 pool_storage.is_contiguous() → pool_storage=torch.zeros(pool_size, HV, V, K, dtype=torch.bfloat16)</code> <br> <code>测试要求 pool_storage.stride() == (_BF16_TIGHT_SLOT_STRIDE, V * K, K, 1) → pool_storage=torch.zeros(pool_size, HV, V, K, dtype=torch.bfloat16)</code> |
| <a id="decision-a38574d5cd7c"></a><code>test_philox_randint</code> | <code>测试要求 mismatches == 0 → mismatches=(cuda_out != triton_out).sum().item()；n_elements=1024</code> |
| <a id="decision-f4bda0112ba7"></a><code>test_stochastic_rounding</code> | <code>测试要求 mismatches == 0 → mismatches=(cuda_bits != triton_bits).sum().item()；n_elements=1024</code> |
| <a id="decision-f7b6a997119d"></a><code>test_stochastic_rounding_e4m3</code> | <code>测试要求 mismatches == 0 → mismatches=(cuda_bits != triton_bits).sum().item()；n_elements=1024</code> |
| <a id="decision-7d675a701bae"></a><code>test_stochastic_rounding_e4m3_sw</code> | <code>测试要求 mismatches == 0； f'seed={seed}: {mismatches}/{n_elements} mismatches between SW and HW e4m3 SR' → mismatches=(sw_out != hw_out).sum().item()；n_elements=65520</code> |
| <a id="decision-4cf6a17f88d5"></a><code>test_stochastic_rounding_single_vs_pair</code> | <code>测试要求 mismatches == 0 → mismatches=(single_bits != pair_bits).sum().item()；n_elements=1024</code> |
| <a id="decision-3b5e042fb7c3"></a><code>test_stochastic_rounding_sw</code> | <code>测试要求 mismatches == 0 → mismatches=(sw_bits != hw_bits).sum().item()；n_elements=1024</code> |

固定源码示例。[delta_rule_sm120.py L1984](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/delta_rule_dsl/delta_rule_sm120.py#L1984) · [delta_rule_sm120.py L1987-L1989](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/delta_rule_dsl/delta_rule_sm120.py#L1987-L1989)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-db550618ea91"></a><code>KDAChunkwise.__call__</code> | <code>触发 RuntimeError cutlass.const_expr(self.k_major_mode == self.k_major_mode_kv)</code> |
| <a id="decision-b3fda6d5797c"></a><code>LinearAttentionChunkwiseDecay.__call__</code> | <code>触发 RuntimeError cutlass.const_expr(self.k_major_mode == self.k_major_mode_kv)</code> |
| <a id="decision-3aff2fb6b8ca"></a><code>_install_patched_ptx_loader._load_cuda_library</code> | <code>触发 DSLRuntimeError cuda_load_to_device is None</code> <br> <code>触发 DSLRuntimeError self.engine is None</code> |
| <a id="decision-ab0e75d42976"></a><code>_make_e4m3_test_inputs</code> | <code>测试要求 n % 24 == 0； 'n must be a multiple of 24 for 6 bands × fp8x4 packing'</code> |
| <a id="decision-a3c71f5a0398"></a><code>_normalize_state_indices；在 initial_state_indices is None</code> | <code>触发 ValueError pool_size &lt; N； f'initial_state_source only has pool_size={pool_size}, but N={N}'</code> |
| <a id="decision-6c44dec8f705"></a><code>_prepare_output_tensor</code> | <code>触发 ValueError not out.is_contiguous()； 'out must be contiguous'</code> <br> <code>触发 ValueError out.device != q.device</code> |
| <a id="decision-23538a989542"></a><code>check_determinism；在 i ∈ range(iters)</code> | <code>入口或内部要求 torch.equal(dA_out, ref_dA)； f'dA mismatch at iter {i}'</code> <br> <code>入口或内部要求 torch.equal(db_out, ref_db)； f'db mismatch at iter {i}'</code> <br> <code>入口或内部要求 torch.equal(dg_out, ref_dg)； f'dg mismatch at iter {i}'</code> <br> <code>入口或内部要求 torch.equal(dk_out, ref_dk)； f'dk mismatch at iter {i}'</code> <br> <code>入口或内部要求 torch.equal(dq_out, ref_dq)； f'dq mismatch at iter {i}'</code> <br> <code>入口或内部要求 torch.equal(dv_out, ref_dv)； f'dv mismatch at iter {i}'</code> <br> <code>入口或内部要求 torch.equal(out, ref_out)； f'Output mismatch at iter {i}'</code> |
| <a id="decision-0c22bc0cf4ac"></a><code>check_determinism；在 i ∈ range(iters)</code> | <code>入口或内部要求 torch.equal(state, ref_state)； f'State mismatch at iter {i}'</code> <br> <code>入口或内部要求 torch.isfinite(dA_out).all()； f'dA contains infs at iter {i}'</code> <br> <code>入口或内部要求 torch.isfinite(db_out).all()； f'db contains infs at iter {i}'</code> <br> <code>入口或内部要求 torch.isfinite(dg_out).all()； f'dg contains infs at iter {i}'</code> <br> <code>入口或内部要求 torch.isfinite(dk_out).all()； f'dk contains infs at iter {i}'</code> <br> <code>入口或内部要求 torch.isfinite(dq_out).all()； f'dq contains infs at iter {i}'</code> |
| <a id="decision-d786c6028f6a"></a><code>check_determinism；在 i ∈ range(iters)</code> | <code>入口或内部要求 torch.isfinite(dv_out).all()； f'dv contains infs at iter {i}'</code> <br> <code>入口或内部要求 torch.isfinite(out).all()； f'Output contains infs at iter {i}'</code> <br> <code>入口或内部要求 torch.isfinite(state).all()； f'State contains infs at iter {i}'</code> <br> <code>入口或内部要求 torch.isnan(dA_out).sum() == 0</code> <br> <code>入口或内部要求 torch.isnan(db_out).sum() == 0</code> <br> <code>入口或内部要求 torch.isnan(dg_out).sum() == 0</code> <br> <code>入口或内部要求 torch.isnan(dk_out).sum() == 0</code> |
| <a id="decision-a83cfa3b91c6"></a><code>check_determinism；在 i ∈ range(iters)</code> | <code>入口或内部要求 torch.isnan(dq_out).sum() == 0</code> <br> <code>入口或内部要求 torch.isnan(dv_out).sum() == 0</code> <br> <code>入口或内部要求 torch.isnan(out).sum() == 0</code> <br> <code>入口或内部要求 torch.isnan(state).sum() == 0</code> |
| <a id="decision-775dbda5bbf2"></a><code>check_determinism；在 i ∈ range(iters) ∧ name ∈ ('o', 'ht', 'dq', 'dk', 'dv', 'dg', 'dbeta', 'dh0')</code> | <code>入口或内部要求 torch.equal(out&#91;name&#93;, ref&#91;name&#93;)； f'&#91;determinism&#93; cuLA {name} mismatch at iter {i}' → out=run_kda_e2e_with_grads(**common, fn=cula_chunk_kda)；ref=run_kda_e2e_with_grads(**common, fn=cula_chunk_kda)</code> <br> <code>入口或内部要求 torch.isfinite(out&#91;name&#93;).all()； f'&#91;determinism&#93; cuLA {name} has infs at iter {i}' → out=run_kda_e2e_with_grads(**common, fn=cula_chunk_kda)</code> <br> <code>入口或内部要求 torch.isnan(out&#91;name&#93;).sum() == 0 → out=run_kda_e2e_with_grads(**common, fn=cula_chunk_kda)</code> |
| <a id="decision-5c2f49256c3f"></a><code>choose_cp_chunk_len_host</code> | <code>触发 RuntimeError chunk_len_granularity % 64 != 0； f'chunk_len_granularity must be a multiple of 64, got {chunk_len_granularity}'</code> <br> <code>触发 RuntimeError chunk_len_granularity &lt;= 0</code> <br> <code>触发 RuntimeError max_seqlen &lt;= 0</code> <br> <code>触发 RuntimeError num_heads &lt;= 0</code> <br> <code>触发 RuntimeError num_sms &lt;= 0</code> |
| <a id="decision-da9ebb052fe5"></a><code>chunk_bound_host</code> | <code>触发 RuntimeError chunk_size &lt;= 0</code> |
| <a id="decision-dcc4bb0e4e72"></a><code>delta_rule_prefill_dsl；在 (name, tensor) ∈ (('alpha', alpha), ('beta', beta), ('init_state', init_state))</code> | <code>触发 RuntimeError tensor is not None and (not tensor.is_contiguous())</code> |
| <a id="decision-c8bc6e7da0e3"></a><code>delta_rule_prefill_dsl；在 (name, tensor) ∈ (('q', q), ('k', k), ('v', v), ('o', o), ('state', state), ('cu_seqlens', cu_seqlens))</code> | <code>触发 RuntimeError not tensor.is_contiguous()； f'{name} must be contiguous'</code> |
| <a id="decision-ce675f0ba5d5"></a><code>flash_kda_prefill；在 use_gate_in_kernel ∧ safe_gate</code> | <code>触发 ValueError lower_bound is None</code> <br> <code>触发 ValueError not -5 &lt;= lower_bound &lt; 0； f'`lower_bound` must be in the safe range &#91;-5, 0), got {lower_bound}.'</code> |
| <a id="decision-9bc57da559fb"></a><code>fused_sigmoid_gating_delta_rule_update</code> | <code>触发 NotImplementedError not is_kda； 'cuLA fused decode currently supports only is_kda=True mode'</code> |
| <a id="decision-127bbeb7c56d"></a><code>run_recurrent_kda</code> | <code>触发 ValueError HV &lt; H or HV % H != 0； f'HV must be a positive multiple of H, got H={H}, HV={HV}'</code> <br> <code>触发 ValueError K != V</code> <br> <code>触发 ValueError num_spec_tokens is not None and cu_seqlens is not None and (ssm_state_indices is None)； 'ssm_state_indices is required when num_spec_tokens is set with cu_seqlens'</code> |
| <a id="decision-b5e72e635404"></a><code>run_recurrent_kda；在 cu_seqlens is not None</code> | <code>触发 ValueError B != 1； f'Batch size must be 1 with cu_seqlens, got B={B}'</code> |
| <a id="decision-893dc5c72921"></a><code>run_recurrent_kda；在 cu_seqlens is not None ∧ num_spec_tokens is not None</code> | <code>触发 ValueError num_spec_tokens &lt;= 0； f'num_spec_tokens must be &gt;= 1, got {num_spec_tokens}. Use num_spec_tokens=None for standard decode.'</code> |
| <a id="decision-c25033ebf7ea"></a><code>run_recurrent_kda；在 lower_bound is not None</code> | <code>触发 ValueError lower_bound &gt;= 0.0</code> <br> <code>触发 ValueError not use_gate_in_kernel； 'lower_bound requires use_gate_in_kernel=True'</code> |
| <a id="decision-ba067e671cc6"></a><code>run_recurrent_kda；在 use_gate_in_kernel</code> | <code>触发 ValueError A_log is None； 'A_log is required when use_gate_in_kernel=True'</code> |
| <a id="decision-ca1edbd16872"></a><code>run_recurrent_kda；在 ¬(cu_seqlens is not None)</code> | <code>触发 ValueError T != 1； f'Decode only supports T=1 without cu_seqlens, got T={T}. For multi-token decode, use cu_seqlens or num_spec_tokens.'</code> <br> <code>触发 ValueError initial_state is not None and (not initial_state.is_contiguous())； 'non-contiguous initial_state requires cu_seqlens: without cu_seqlens the wrapper calls .contiguous() which copies the state, so in-place updates would be silently lost on the original tensor'</code> |
| <a id="decision-a186e26a533b"></a><code>test_basic_execution</code> | <code>测试要求 O.abs().max() &lt; 100</code> <br> <code>测试要求 not torch.isinf(O).any()； 'Inf in output'</code> <br> <code>测试要求 not torch.isnan(O).any()； 'NaN in output'</code> |
| <a id="decision-d411c8f9e8a3"></a><code>test_decode_pretranspose_pool_noncontiguous_state</code> | <code>测试要求 not pool_source.is_contiguous() → pool_source=pool_storage&#91;:, page_gap - 1&#93;</code> |
| <a id="decision-4f9708dba01e"></a><code>test_different_decay_values</code> | <code>测试要求 diff &gt; 0.0001； f'Decay has no effect (diff={diff:.2e})' → diff=(outputs&#91;0.05&#93; - outputs&#91;0.5&#93;).abs().mean().item()</code> |
| <a id="decision-65af4d52098b"></a><code>test_gdn_decode_fi_trace</code> | <code>测试要求 axes&#91;'batch_size'&#93;&#91;'type'&#93; == 'var' → axes=defn&#91;'axes'&#93;</code> <br> <code>测试要求 axes&#91;'head_size'&#93;&#91;'value'&#93; == K → axes=defn&#91;'axes'&#93;</code> <br> <code>测试要求 axes&#91;'num_q_heads'&#93;&#91;'value'&#93; == H → axes=defn&#91;'axes'&#93;</code> <br> <code>测试要求 axes&#91;'num_v_heads'&#93;&#91;'value'&#93; == HV → axes=defn&#91;'axes'&#93;</code> <br> <code>测试要求 axes&#91;'seq_len'&#93;&#91;'value'&#93; == 1 → axes=defn&#91;'axes'&#93;</code> |
| <a id="decision-e3dc3d13bb72"></a><code>test_recurrent_kda_vs_fla</code> | <code>条件满足时跳过测试 not _has_fla； 'fla package not installed'</code> |

固定源码示例。[custom_compile_cache.py L159](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/delta_rule_dsl/custom_compile_cache.py#L159) · [custom_compile_cache.py L163](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/delta_rule_dsl/custom_compile_cache.py#L163)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-60671c2a67c1"></a><code>&lt;module&gt;</code> | <code>条件满足时跳过测试 not is_cvt_rs_supported()； 'Philox stochastic rounding requires cvt.rs PTX (SM100a/SM110a only — not SM120a / consumer Blackwell)'</code> <br> <code>条件满足时跳过测试 not is_sm100a_supported(torch.device('cuda')) if torch.cuda.is_available() else True； 'Blackwell GPU (SM100+) required for CuTe DSL Mamba2 SSD kernel'</code> <br> <code>条件满足时跳过测试 not is_sm100a_supported(torch.device('cuda'))； 'Vertical/horizontal MTP kernel requires SM100+ (Blackwell)'</code> |
| <a id="decision-292e2ffc108c"></a><code>&lt;module&gt;</code> | <code>条件满足时跳过测试 not torch.cuda.is_available() or _get_sm_version() &lt; 89； 'fp8_e4m3fn requires SM 89+'</code> |
| <a id="decision-3d59c3ee9744"></a><code>KDAChunkwise._plan_tmem_offsets</code> | <code>入口或内部要求 num_tmem_cols_total &lt;= SM100_TMEM_CAPACITY_COLS → SM100_TMEM_CAPACITY_COLS=512；num_tmem_cols_total=1</code> |
| <a id="decision-0ef8cdc4effc"></a><code>LinearAttentionChunkwiseDecay._plan_tmem_offsets</code> | <code>入口或内部要求 num_tmem_cols_total &lt;= SM100_TMEM_CAPACITY_COLS → SM100_TMEM_CAPACITY_COLS=512；num_tmem_cols_total=1</code> |
| <a id="decision-56a3234a81a7"></a><code>Mamba2SSDTileScheduler.__new_from_mlir_values__</code> | <code>入口或内部要求 len(values) == 3</code> |
| <a id="decision-f75a0e10884c"></a><code>SSDCombined.__init__</code> | <code>触发 ValueError major not in (10, 11)； f'SSDCombined requires SM100-SM110 (tcgen05): Blackwell datacenter GPUs (SM100/SM103/SM110). Got SM{major}{minor}.'</code> |
| <a id="decision-82b5be3e9ade"></a><code>SSDKernel._plan_tmem_offsets</code> | <code>入口或内部要求 num_tmem_cols_total &lt;= SM100_TMEM_CAPACITY_COLUMNS → SM100_TMEM_CAPACITY_COLUMNS=512；num_tmem_cols_total=1</code> |
| <a id="decision-48527183074a"></a><code>cp_delta_rule_dsl_sm90</code> | <code>触发 RuntimeError alpha.dtype != torch.float32 or beta.dtype != torch.float32； f'alpha/beta must have dtype torch.float32, got {alpha.dtype} and {beta.dtype}'</code> <br> <code>触发 RuntimeError alpha.ndim != 2 or alpha.shape&#91;0&#93; != q.shape&#91;0&#93;； f'alpha must have shape (total_seqlen, num_sab_heads), got {tuple(alpha.shape)}'</code> |
| <a id="decision-b77a0d9cd53a"></a><code>cp_delta_rule_dsl_sm90</code> | <code>触发 RuntimeError alpha.shape&#91;1&#93; != num_sab_heads； f'alpha heads must equal max(q heads, v heads)={num_sab_heads}, got {alpha.shape&#91;1&#93;}' → num_sab_heads=max(num_q_heads, num_v_heads)</code> <br> <code>触发 RuntimeError beta.ndim != 2 or beta.shape&#91;0&#93; != q.shape&#91;0&#93;； f'beta must have shape (total_seqlen, num_sab_heads), got {tuple(beta.shape)}'</code> |
| <a id="decision-bab345bef6e5"></a><code>cp_delta_rule_dsl_sm90</code> | <code>触发 RuntimeError beta.shape&#91;1&#93; != num_sab_heads； f'beta heads must equal max(q heads, v heads)={num_sab_heads}, got {beta.shape&#91;1&#93;}' → num_sab_heads=max(num_q_heads, num_v_heads)</code> <br> <code>触发 RuntimeError cp_chunk_len % 64 != 0； f'cp_chunk_len must be a multiple of 64, got {cp_chunk_len}' → cp_chunk_len=choose_cp_chunk_len_host(max_seqlen, num_heads, num_sms, chunk_len_granularity=cp_chunk_len_granularity)</code> |
| <a id="decision-421b78831d3e"></a><code>cp_delta_rule_dsl_sm90</code> | <code>触发 RuntimeError cu_seqlens.dtype != torch.int64； f'cu_seqlens must have dtype torch.int64, got {cu_seqlens.dtype}'</code> <br> <code>触发 RuntimeError initial_state is not None and initial_state.dtype != torch.float32； f'initial_state must have dtype torch.float32, got {initial_state.dtype}'</code> |
| <a id="decision-926d0befd2c3"></a><code>cp_delta_rule_dsl_sm90</code> | <code>触发 RuntimeError initial_state is not None and initial_state.shape != expected_state_shape； f'initial_state must have shape {expected_state_shape}, got {tuple(initial_state.shape)}' → expected_state_shape=(num_seqs, num_sab_heads, d, d)</code> <br> <code>触发 RuntimeError k.dtype != q.dtype or v.dtype != q.dtype or o.dtype != q.dtype； f'q/k/v/o dtypes must match, got q={q.dtype}, k={k.dtype}, v={v.dtype}, o={o.dtype}'</code> |
| <a id="decision-cb6867ab382b"></a><code>cp_delta_rule_dsl_sm90</code> | <code>触发 RuntimeError k.ndim != 3 or v.ndim != 3 or o.ndim != 3； f'k, v, and o must have shape (total_seqlen, num_heads, D), got k={tuple(k.shape)}, v={tuple(v.shape)}, o={tuple(o.shape)}'</code> <br> <code>触发 RuntimeError k.shape&#91;0&#93; != q.shape&#91;0&#93; or v.shape&#91;0&#93; != q.shape&#91;0&#93; or o.shape&#91;0&#93; != q.shape&#91;0&#93;</code> <br> <code>触发 RuntimeError k.shape&#91;2&#93; != q.shape&#91;2&#93; or v.shape&#91;2&#93; != q.shape&#91;2&#93; or o.shape&#91;2&#93; != q.shape&#91;2&#93;</code> <br> <code>触发 RuntimeError max_seqlen &lt;= 0 → max_seqlen=total_seqlen</code> |
| <a id="decision-c5db883b1489"></a><code>cp_delta_rule_dsl_sm90</code> | <code>触发 RuntimeError max_seqlen is None； 'max_seqlen must be provided when num_seqs != 1'</code> <br> <code>触发 RuntimeError not _FullyFusedDeltaRuleSm90.can_implement(num_q_heads, num_k_heads, num_v_heads, d, q.element_size())； f'CPDeltaRuleSm90 only supports head counts where q/v heads are positive multiples of k heads, got q={num_q_heads}, k={num_k_heads}, v={num_v_heads}' → num_k_heads=k.shape&#91;1&#93;；num_v_heads=v.shape&#91;1&#93;</code> |
| <a id="decision-a1584a273515"></a><code>cp_delta_rule_dsl_sm90</code> | <code>触发 RuntimeError not cu_seqlens.is_contiguous()； 'cu_seqlens must be contiguous'</code> <br> <code>触发 RuntimeError o.shape&#91;1&#93; != num_sab_heads； f'o heads must equal max(q heads, v heads)={num_sab_heads}, got {o.shape&#91;1&#93;}' → num_sab_heads=max(num_q_heads, num_v_heads)</code> <br> <code>触发 RuntimeError q.dtype not in (torch.float16, torch.bfloat16)； f'CPDeltaRuleSm90 only supports fp16/bf16 inputs, got {q.dtype}'</code> |
| <a id="decision-b0a84417a707"></a><code>cp_delta_rule_dsl_sm90</code> | <code>触发 RuntimeError q.ndim != 3； f'q must have shape (total_seqlen, num_q_heads, D), got {tuple(q.shape)}'</code> <br> <code>触发 RuntimeError q.shape&#91;-1&#93; != 128； f'CPDeltaRuleSm90 only supports D=128, got {q.shape&#91;-1&#93;}'</code> <br> <code>触发 RuntimeError state.shape != expected_state_shape； f'state must have shape {expected_state_shape}, got {tuple(state.shape)}' → expected_state_shape=(num_seqs, num_sab_heads, d, d)</code> |
| <a id="decision-8f3dc3bfb883"></a><code>cp_delta_rule_dsl_sm90；在 (name, tensor) ∈ (('q', q), ('k', k), ('v', v), ('alpha', alpha), ('beta', beta), ('o', o), ('state', state), ('initial_state', initial_state))</code> | <code>触发 RuntimeError not tensor.is_contiguous()； f'{name} must be contiguous'</code> |
| <a id="decision-43e4d2033ef7"></a><code>cp_delta_rule_fixup_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError cp_chunk_len &lt;= 0</code> <br> <code>触发 RuntimeError cu_seqlens.dtype != torch.int64； f'cu_seqlens must have dtype torch.int64, got {cu_seqlens.dtype}'</code> <br> <code>触发 RuntimeError expected_chunks != total_cp_chunks → expected_chunks=workspace_num_chunks_host(cu_seqlens, cp_chunk_len, total_seqlen)</code> <br> <code>触发 RuntimeError local_state.shape != local_transfer.shape； f'local_state shape must match local_transfer shape, got {tuple(local_state.shape)} and {tuple(local_transfer.shape)}'</code> |
| <a id="decision-48418cdb63ee"></a><code>cp_delta_rule_fixup_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError local_transfer.dtype != torch.float32 or local_state.dtype != torch.float32； f'CPDeltaRuleFixupSm90 only supports float32 inputs, got {local_transfer.dtype} and {local_state.dtype}'</code> <br> <code>触发 RuntimeError local_transfer.ndim != 4； f'local_transfer must have shape (num_chunks, num_heads, DimV, DimK), got {tuple(local_transfer.shape)}'</code> |
| <a id="decision-180060199c39"></a><code>cp_delta_rule_fixup_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError local_transfer.shape&#91;-2:&#93; != (128, 128)； f'CPDeltaRuleFixupSm90 only supports D=128, got {tuple(local_transfer.shape&#91;-2:&#93;)}'</code> <br> <code>触发 RuntimeError not cu_seqlens.is_contiguous()； 'cu_seqlens must be contiguous'</code> |
| <a id="decision-99b31e16fc1c"></a><code>cp_delta_rule_fixup_dsl_sm90；在 not _skip_check ∧ (name, tensor) ∈ (('local_transfer', local_transfer), ('local_state', local_state), ('initial_state', initial_state))</code> | <code>触发 RuntimeError not tensor.is_contiguous()； f'{name} must be contiguous'</code> |
| <a id="decision-84b9c23c768b"></a><code>cp_delta_rule_fixup_dsl_sm90；在 not _skip_check ∧ initial_state is not None</code> | <code>触发 RuntimeError initial_state.dtype != torch.float32； f'initial_state must have dtype torch.float32, got {initial_state.dtype}'</code> <br> <code>触发 RuntimeError initial_state.shape != (cu_seqlens.shape&#91;0&#93; - 1, local_transfer.shape&#91;1&#93;, 128, 128)； f'initial_state must have shape {(cu_seqlens.shape&#91;0&#93; - 1, local_transfer.shape&#91;1&#93;, 128, 128)}, got {tuple(initial_state.shape)}'</code> |
| <a id="decision-3787acafc9dd"></a><code>cp_delta_rule_mn_precompute_dsl_sm90</code> | <code>触发 RuntimeError max_seqlen is None</code> <br> <code>触发 RuntimeError not _skip_check and max_seqlen &lt;= 0</code> <br> <code>触发 RuntimeError not _skip_check and t.shape != (total_t_blocks, num_sab_heads, 64, 64)； f't must have shape {(total_t_blocks, num_sab_heads, 64, 64)}, got {tuple(t.shape)}' → num_sab_heads=alpha.shape&#91;1&#93;；total_t_blocks=workspace_num_chunks_host(cu_seqlens, 64, total_seqlen)</code> |
| <a id="decision-088653a76f29"></a><code>cp_delta_rule_mn_precompute_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError alpha.ndim != 2 or alpha.shape&#91;0&#93; != k.shape&#91;0&#93;； f'alpha must have shape (total_seqlen, num_sab_heads), got {tuple(alpha.shape)}'</code> <br> <code>触发 RuntimeError cp_chunk_len % 64 != 0； f'cp_chunk_len must be a multiple of 64, got {cp_chunk_len}'</code> <br> <code>触发 RuntimeError cu_seqlens.dtype != torch.int64； f'cu_seqlens must have dtype torch.int64, got {cu_seqlens.dtype}'</code> |
| <a id="decision-13c6851374e3"></a><code>cp_delta_rule_mn_precompute_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError k.dtype not in (torch.float16, torch.bfloat16)； f'CPDeltaRuleMNPrecomputeSm90 only supports fp16/bf16 inputs, got {k.dtype}'</code> <br> <code>触发 RuntimeError k.ndim != 3； f'k must have shape (total_seqlen, num_k_heads, D), got {tuple(k.shape)}'</code> <br> <code>触发 RuntimeError k.shape&#91;-1&#93; != 128； f'CPDeltaRuleMNPrecomputeSm90 only supports D=128, got {k.shape&#91;-1&#93;}'</code> <br> <code>触发 RuntimeError not cu_seqlens.is_contiguous()； 'cu_seqlens must be contiguous'</code> |
| <a id="decision-9746828c596a"></a><code>cp_delta_rule_mn_precompute_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError num_sab_heads &lt; num_k_heads or num_sab_heads % num_k_heads != 0； f'alpha heads must be a positive multiple of k heads, got alpha heads={num_sab_heads} and k heads={num_k_heads}' → num_sab_heads=alpha.shape&#91;1&#93;</code> |
| <a id="decision-7a3469109a02"></a><code>cp_delta_rule_mn_precompute_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError num_sab_heads &lt; num_v_heads or num_sab_heads % num_v_heads != 0； f'alpha heads must be a positive multiple of v heads, got alpha heads={num_sab_heads} and v heads={num_v_heads}' → num_sab_heads=alpha.shape&#91;1&#93;；num_v_heads=v.shape&#91;1&#93;</code> <br> <code>触发 RuntimeError t.dtype != k.dtype； f't dtype must match k dtype, got {t.dtype} and {k.dtype}'</code> <br> <code>触发 RuntimeError total_seqlen != k.shape&#91;0&#93;； f'total_seqlen must match k.shape&#91;0&#93;, got {total_seqlen} and {k.shape&#91;0&#93;}'</code> |
| <a id="decision-bb7fb1607c75"></a><code>cp_delta_rule_mn_precompute_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError v.ndim != 3 or v.shape&#91;0&#93; != k.shape&#91;0&#93; or v.shape&#91;2&#93; != k.shape&#91;2&#93;； f'v must have shape (total_seqlen, num_v_heads, D), got {tuple(v.shape)}'</code> |
| <a id="decision-676edc523802"></a><code>cp_delta_rule_mn_precompute_dsl_sm90；在 not _skip_check ∧ (name, tensor) ∈ (('k', k), ('v', v), ('t', t), ('alpha', alpha))</code> | <code>触发 RuntimeError not tensor.is_contiguous()； f'{name} must be contiguous'</code> |
| <a id="decision-26d4a29ac1ca"></a><code>cp_delta_rule_prefill_dsl_sm90</code> | <code>触发 RuntimeError max_seqlen is None</code> <br> <code>触发 RuntimeError not _skip_check and max_seqlen &lt;= 0</code> |
| <a id="decision-63b1db53fcce"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError alpha.dtype != torch.float32； f'alpha must have dtype torch.float32, got {alpha.dtype}'</code> <br> <code>触发 RuntimeError alpha.ndim != 2 or alpha.shape&#91;0&#93; != q.shape&#91;0&#93;； f'alpha must have shape (total_seqlen, num_sab_heads), got {tuple(alpha.shape)}'</code> <br> <code>触发 RuntimeError alpha.shape&#91;1&#93; != num_sab_heads； f'alpha heads must equal max(q heads, v heads)={num_sab_heads}, got {alpha.shape&#91;1&#93;}' → num_sab_heads=max(num_q_heads, num_v_heads)</code> |
| <a id="decision-8e276aa33139"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError cp_chunk_len % 64 != 0； f'cp_chunk_len must be a multiple of 64, got {cp_chunk_len}'</code> <br> <code>触发 RuntimeError cu_seqlens.dtype != torch.int64； f'cu_seqlens must have dtype torch.int64, got {cu_seqlens.dtype}'</code> |
| <a id="decision-c56e2e6aecc2"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError fixed_state.shape != expected_fixed_state_shape or state.shape != expected_state_shape； f'fixed_state/state must have shapes {expected_fixed_state_shape} and {expected_state_shape}, got {tuple(fixed_state.shape)} and {tuple(state.shape)}' → expected_fixed_state_shape=(total_cp_chunks, num_sab_heads, d, d)；expected_state_shape=(num_seqs, num_sab_heads, d, d)</code> |
| <a id="decision-7a369f899dce"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError initial_state is not None and initial_state.dtype != torch.float32； f'initial_state must have dtype torch.float32, got {initial_state.dtype}'</code> <br> <code>触发 RuntimeError initial_state is not None and initial_state.shape != expected_state_shape； f'initial_state must have shape {expected_state_shape}, got {tuple(initial_state.shape)}' → expected_state_shape=(num_seqs, num_sab_heads, d, d)</code> |
| <a id="decision-4aa2065da6dc"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError k.dtype != q.dtype or v.dtype != q.dtype or o.dtype != q.dtype or (t.dtype != q.dtype)； f'q/k/v/o/t dtypes must match, got q={q.dtype}, k={k.dtype}, v={v.dtype}, o={o.dtype}, t={t.dtype}'</code> <br> <code>触发 RuntimeError k.ndim != 3 or v.ndim != 3 or o.ndim != 3； f'k, v, and o must have shape (total_seqlen, num_heads, D), got k={tuple(k.shape)}, v={tuple(v.shape)}, o={tuple(o.shape)}'</code> |
| <a id="decision-5ae04e7d9b8a"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError k.shape&#91;0&#93; != q.shape&#91;0&#93; or v.shape&#91;0&#93; != q.shape&#91;0&#93; or o.shape&#91;0&#93; != q.shape&#91;0&#93;</code> <br> <code>触发 RuntimeError k.shape&#91;2&#93; != q.shape&#91;2&#93; or v.shape&#91;2&#93; != q.shape&#91;2&#93; or o.shape&#91;2&#93; != q.shape&#91;2&#93;</code> |
| <a id="decision-b9511d247111"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError not _FullyFusedDeltaRuleSm90.can_implement(num_q_heads, num_k_heads, num_v_heads, d, q.element_size())； f'CPDeltaRulePrefillSm90 only supports head counts where q/v heads are positive multiples of k heads, got q={num_q_heads}, k={num_k_heads}, v={num_v_heads}' → num_k_heads=k.shape&#91;1&#93;；num_v_heads=v.shape&#91;1&#93;</code> <br> <code>触发 RuntimeError not cu_seqlens.is_contiguous()； 'cu_seqlens must be contiguous'</code> |
| <a id="decision-800771d76b9c"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError o.shape&#91;1&#93; != num_sab_heads； f'o heads must equal max(q heads, v heads)={num_sab_heads}, got {o.shape&#91;1&#93;}' → num_sab_heads=max(num_q_heads, num_v_heads)</code> <br> <code>触发 RuntimeError q.dtype not in (torch.float16, torch.bfloat16)； f'CPDeltaRulePrefillSm90 only supports fp16/bf16 inputs, got {q.dtype}'</code> <br> <code>触发 RuntimeError q.ndim != 3； f'q must have shape (total_seqlen, num_q_heads, D), got {tuple(q.shape)}'</code> |
| <a id="decision-07c31d71ca5e"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError q.shape&#91;-1&#93; != 128； f'CPDeltaRulePrefillSm90 only supports D=128, got {q.shape&#91;-1&#93;}'</code> <br> <code>触发 RuntimeError t.shape != (total_t_blocks, num_sab_heads, 64, 64)； f't must have shape {(total_t_blocks, num_sab_heads, 64, 64)}, got {tuple(t.shape)}' → num_sab_heads=max(num_q_heads, num_v_heads)；total_t_blocks=workspace_num_chunks_host(cu_seqlens, 64, total_seqlen)</code> |
| <a id="decision-879c3bda4d67"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError total_seqlen != q.shape&#91;0&#93;； f'total_seqlen must match q.shape&#91;0&#93;, got {total_seqlen} and {q.shape&#91;0&#93;}'</code> |
| <a id="decision-1d0c45d129c0"></a><code>cp_delta_rule_prefill_dsl_sm90；在 not _skip_check ∧ (name, tensor) ∈ (('q', q), ('k', k), ('v', v), ('t', t), ('fixed_state', fixed_state), ('initial_state', initial_state), ('alpha', alpha), ('o', o), ('state', state))</code> | <code>触发 RuntimeError not tensor.is_contiguous()； f'{name} must be contiguous'</code> |
| <a id="decision-56412f05c8f5"></a><code>cp_delta_rule_t_precompute_dsl_sm90</code> | <code>触发 RuntimeError max_seqlen is None</code> <br> <code>触发 RuntimeError not _skip_check and max_seqlen &lt;= 0</code> |
| <a id="decision-d24c91590a33"></a><code>cp_delta_rule_t_precompute_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError beta.dtype != torch.float32； f'beta must have dtype torch.float32, got {beta.dtype}'</code> <br> <code>触发 RuntimeError beta.ndim != 2 or beta.shape&#91;0&#93; != k.shape&#91;0&#93;； f'beta must have shape (total_seqlen, num_sab_heads), got {tuple(beta.shape)}'</code> <br> <code>触发 RuntimeError cu_seqlens.dtype != torch.int64； f'cu_seqlens must have dtype torch.int64, got {cu_seqlens.dtype}'</code> |
| <a id="decision-1d81725aae73"></a><code>cp_delta_rule_t_precompute_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError k.dtype not in (torch.float16, torch.bfloat16)； f'CPDeltaRuleTPrecomputeSm90 only supports fp16/bf16 inputs, got {k.dtype}'</code> <br> <code>触发 RuntimeError k.ndim != 3； f'k must have shape (total_seqlen, num_k_heads, D), got {tuple(k.shape)}'</code> <br> <code>触发 RuntimeError k.shape&#91;-1&#93; != 128； f'CPDeltaRuleTPrecomputeSm90 only supports D=128, got {k.shape&#91;-1&#93;}'</code> <br> <code>触发 RuntimeError not cu_seqlens.is_contiguous()； 'cu_seqlens must be contiguous'</code> |
| <a id="decision-eade00cbce4f"></a><code>cp_delta_rule_t_precompute_dsl_sm90；在 not _skip_check</code> | <code>触发 RuntimeError num_sab_heads &lt; num_k_heads or num_sab_heads % num_k_heads != 0； f'beta heads must be a positive multiple of k heads, got beta heads={num_sab_heads} and k heads={num_k_heads}' → num_sab_heads=beta.shape&#91;1&#93;</code> <br> <code>触发 RuntimeError total_seqlen != k.shape&#91;0&#93;； f'total_seqlen must match k.shape&#91;0&#93;, got {total_seqlen} and {k.shape&#91;0&#93;}'</code> |
| <a id="decision-74ba149cde3f"></a><code>cp_delta_rule_t_precompute_dsl_sm90；在 not _skip_check ∧ (name, tensor) ∈ (('k', k), ('beta', beta))</code> | <code>触发 RuntimeError not tensor.is_contiguous()； f'{name} must be contiguous'</code> |
| <a id="decision-d54d30e85708"></a><code>delta_rule_prefill_dsl</code> | <code>触发 RuntimeError not _FullyFusedDeltaRuleSm120.can_implement(num_q_heads, num_k_heads, num_v_heads, D, q.element_size())； 'can_implement failed'</code> |
| <a id="decision-45a6b68ade2a"></a><code>delta_rule_prefill_dsl_sm90</code> | <code>触发 RuntimeError D != 128； f'DSL kernel only supports D=128, got {D}' → D=q.shape&#91;-1&#93;</code> <br> <code>触发 RuntimeError alpha is not None and alpha.dtype != torch.float32； f'alpha must have dtype torch.float32, got {alpha.dtype}'</code> <br> <code>触发 RuntimeError beta is not None and beta.dtype != torch.float32； f'beta must have dtype torch.float32, got {beta.dtype}'</code> <br> <code>触发 RuntimeError cu_seqlens.dtype != torch.int64； f'cu_seqlens must have dtype torch.int64, got {cu_seqlens.dtype}'</code> |
| <a id="decision-d9fda6c291fe"></a><code>delta_rule_prefill_dsl_sm90</code> | <code>触发 RuntimeError init_state is not None and init_state.dtype != torch.float32； f'init_state must have dtype torch.float32, got {init_state.dtype}'</code> <br> <code>触发 RuntimeError k.dtype != q.dtype or v.dtype != q.dtype or o.dtype != q.dtype； f'q/k/v/o dtypes must match, got {q.dtype}, {k.dtype}, {v.dtype}, {o.dtype}'</code> <br> <code>触发 RuntimeError kernel_dtype is None； f'DSL kernel only supports fp16/bf16 inputs, got {q.dtype}'</code> |
| <a id="decision-17f9446b5805"></a><code>delta_rule_prefill_dsl_sm90</code> | <code>触发 RuntimeError not _FullyFusedDeltaRuleSm90.can_implement(num_q_heads, num_k_heads, num_v_heads, D, q.element_size())； 'can_implement failed'</code> <br> <code>触发 RuntimeError state.dtype != torch.float32； f'state must have dtype torch.float32, got {state.dtype}'</code> |
| <a id="decision-72e922af6caa"></a><code>delta_rule_prefill_dsl_sm90；在 (name, tensor) ∈ (('alpha', alpha), ('beta', beta), ('init_state', init_state))</code> | <code>触发 RuntimeError tensor is not None and (not tensor.is_contiguous())</code> |
| <a id="decision-a668e139d421"></a><code>delta_rule_prefill_dsl_sm90；在 (name, tensor) ∈ (('q', q), ('k', k), ('v', v), ('o', o), ('state', state), ('cu_seqlens', cu_seqlens))</code> | <code>触发 RuntimeError not tensor.is_contiguous()； f'{name} must be contiguous'</code> |
| <a id="decision-0ab0b6273bf9"></a><code>get_kda_fused_fwd；在 ¬(major == 10 and minor in (0, 3))</code> | <code>触发 RuntimeError ¬(major == 9 and minor == 0)； f'Unsupported CUDA compute capability sm_{major}{minor}. Only sm90a (Hopper) and Blackwell (SM100/SM103) are supported.'</code> |
| <a id="decision-10423b21d79e"></a><code>test_checkpointing_ssu_fp8_philox</code> | <code>条件满足时跳过测试 not torch.cuda.is_available() or torch.cuda.get_device_capability()&#91;0&#93; &lt; 8 or (torch.cuda.get_device_capability()&#91;0&#93; == 8 and torch.cuda.get_device_capability()&#91;1&#93; &lt; 9)； 'fp8_e4m3fn requires SM 89+ (Ada Lovelace / Hopper / Blackwell)'</code> |
| <a id="decision-e47b17fc2b0f"></a><code>test_checkpointing_ssu_fp8_philox_unbiased</code> | <code>条件满足时跳过测试 not torch.cuda.is_available() or torch.cuda.get_device_capability()&#91;0&#93; &lt; 8 or (torch.cuda.get_device_capability()&#91;0&#93; == 8 and torch.cuda.get_device_capability()&#91;1&#93; &lt; 9)； 'fp8_e4m3fn requires SM 89+ (Ada Lovelace / Hopper / Blackwell)'</code> |
| <a id="decision-66b53dbbbd08"></a><code>test_checkpointing_ssu_fp8_rn_parity</code> | <code>条件满足时跳过测试 not torch.cuda.is_available() or torch.cuda.get_device_capability()&#91;0&#93; &lt; 8 or (torch.cuda.get_device_capability()&#91;0&#93; == 8 and torch.cuda.get_device_capability()&#91;1&#93; &lt; 9)； 'fp8_e4m3fn requires SM 89+ (Ada Lovelace / Hopper / Blackwell)'</code> |
| <a id="decision-0da55313425e"></a><code>test_checkpointing_ssu_pdl_fp8_philox5</code> | <code>条件满足时跳过测试 not is_cvt_rs_supported()； 'fp8 + Philox SR requires HW cvt.rs (sm_100a+)'</code> |
| <a id="decision-19cd480757f5"></a><code>test_checkpointing_ssu_philox_no_checkpoint</code> | <code>条件满足时跳过测试 not is_cvt_rs_supported()； 'Philox stochastic rounding requires cvt.rs PTX (SM100a/SM110a only — not SM120a / consumer Blackwell)'</code> |
| <a id="decision-485a5287c363"></a><code>test_checkpointing_ssu_philox_with_checkpoint</code> | <code>条件满足时跳过测试 not is_cvt_rs_supported()； 'Philox stochastic rounding requires cvt.rs PTX (SM100a/SM110a only — not SM120a / consumer Blackwell)'</code> |

固定源码示例。[delta_rule_cp_sm90.py L1612-L1614](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/delta_rule_dsl/delta_rule_cp_sm90.py#L1612-L1614) · [delta_rule_cp_sm90.py L1616-L1618](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/delta_rule_dsl/delta_rule_cp_sm90.py#L1616-L1618)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-501d92948a36"></a><code>ChunkKDAFunction.forward；在 is_varlen</code> | <code>入口或内部要求 B == 1； 'For varlen, batch size must be 1. Flatten variable-length inputs first.'</code> |
| <a id="decision-80730f1b4816"></a><code>ChunkKDAFunction.forward；在 use_gate_in_kernel ∧ safe_gate</code> | <code>入口或内部要求 lower_bound is not None</code> |
| <a id="decision-cf9a9a3815e6"></a><code>ChunkKdaBwdWyDqkgFused.__init__</code> | <code>入口或内部要求 chunk_size == 64； 'chunk_size must be 64'</code> |
| <a id="decision-534e19db8234"></a><code>ChunkKdaBwdWyDqkgFused._compute_grid</code> | <code>入口或内部要求 total_nt is not None</code> |
| <a id="decision-87fa7f88e0a1"></a><code>HopperChunkKDAFunction.forward</code> | <code>入口或内部要求 num_qk_heads &gt; 0</code> |
| <a id="decision-d38fdf06a2c6"></a><code>HopperChunkKDAFunction.forward；在 use_gate_in_kernel ∧ safe_gate</code> | <code>入口或内部要求 lower_bound is not None</code> |
| <a id="decision-66e5dd7bfc93"></a><code>KDAChunkwise.__init__</code> | <code>入口或内部要求 self.NK_SC == 2</code> |
| <a id="decision-0e254ceacbd4"></a><code>LinearAttentionChunkwiseDecay.__init__</code> | <code>入口或内部要求 K == 128 and V == 128； f'K and V must both be 128, got K={K}, V={V}'</code> |
| <a id="decision-af49c9bb6e72"></a><code>SSDCombined.run</code> | <code>入口或内部要求 seqlen % chunk_size == 0； f'seqlen ({seqlen}) must be divisible by chunk_size ({chunk_size})' → chunk_size=self.chunk_size</code> |
| <a id="decision-ec9ff77b2d2a"></a><code>checkpointing_ssu</code> | <code>入口或内部要求 d_split in (1, 2)； f'd_split must be in {{1, 2}} for v12 (d_split=4 deferred), got {d_split}' → d_split=1</code> |
| <a id="decision-859c7f0e2798"></a><code>checkpointing_ssu；在 cu_seqlens is not None</code> | <code>入口或内部要求 cu_seqlens.is_cuda； 'cu_seqlens must be a CUDA tensor'</code> |
| <a id="decision-54a942f2bbef"></a><code>checkpointing_ssu；在 rand_seed is not None</code> | <code>入口或内部要求 rand_seed.is_cuda； 'rand_seed must be a CUDA tensor'</code> <br> <code>入口或内部要求 rand_seed.numel() == 1</code> |
| <a id="decision-499b0049a5ec"></a><code>chunk_kda_fwd_intra</code> | <code>入口或内部要求 safe_gate； 'Only safe_gate=True is supported in chunk_kda_fwd_intra for now'</code> |
| <a id="decision-5b342f2a6e33"></a><code>cula_kda_prefill</code> | <code>入口或内部要求 num_qk_heads &gt; 0</code> <br> <code>入口或内部要求 safe_gate； 'Only support safe_gate=True.'</code> |
| <a id="decision-5efe0c63c3a4"></a><code>cula_kda_prefill；在 use_gate_in_kernel</code> | <code>入口或内部要求 'A_log' in kwargs</code> |
| <a id="decision-c437d7ba6637"></a><code>flash_kda_prefill</code> | <code>入口或内部要求 HV % H == 0； f'For GVA, num_v_heads (HV={HV}) must be evenly divisible by num_qk_heads (H={H}), but got HV % H = {HV % H}'</code> |
| <a id="decision-20b4fc3c8827"></a><code>flash_kda_prefill；在 use_gate_in_kernel</code> | <code>入口或内部要求 'A_log' in kwargs</code> |

固定源码示例。[checkpointing_ssu.py L363-L365](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mamba/checkpointing_ssu.py#L363-L365) · [checkpointing_ssu.py L369](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mamba/checkpointing_ssu.py#L369)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-5bac8511e97a"></a><code>KDAChunkwise.epilog_tmem_copy_and_partition</code> | <code>入口或内部要求 epitile&#91;0&#93; == 128 → epitile=mma_tiler&#91;:2&#93;</code> |
| <a id="decision-a0418f1cbde1"></a><code>LinearAttentionChunkwiseDecay.epilog_tmem_copy_and_partition</code> | <code>入口或内部要求 epitile&#91;0&#93; == 128 → epitile=mma_tiler&#91;:2&#93;</code> |
| <a id="decision-1831a314e094"></a><code>SSDKernel.__call__</code> | <code>触发 ValueError cutlass.const_expr(self.shared_storage.size_in_bytes() &gt; self.smem_capacity)</code> |
| <a id="decision-e0118d2585dc"></a><code>SSDKernel._plan_tmem_offsets</code> | <code>入口或内部要求 tile_shape_mnk_inter1&#91;1&#93; * acc_stages == num_inter1_acc_cols → num_inter1_acc_cols=tcgen05.find_tmem_tensor_col_offset(tCtAccInter1_fake)</code> <br> <code>入口或内部要求 tile_shape_mnk_inter2&#91;1&#93; * acc_stages == num_inter2_acc_cols → num_inter2_acc_cols=tcgen05.find_tmem_tensor_col_offset(tCtAccInter2_fake)</code> <br> <code>入口或内部要求 tile_shape_mnk_intra1&#91;1&#93; * intra1_acc_stages == num_intra1_acc_cols → num_intra1_acc_cols=tcgen05.find_tmem_tensor_col_offset(tCtAccIntra1_fake)</code> |
| <a id="decision-a585e6cca206"></a><code>SSDKernel._plan_tmem_offsets</code> | <code>入口或内部要求 tile_shape_mnk_intra2&#91;1&#93; * acc_stages == num_intra2_acc_cols → num_intra2_acc_cols=tcgen05.find_tmem_tensor_col_offset(tCtAccIntra2_fake)</code> <br> <code>入口或内部要求 tile_shape_mnk_intra2&#91;2&#93; * internal_stages * a_dtype.width // BITS_PER_TMEM_COL == num_intra2_a_cols → BITS_PER_TMEM_COL=32；num_intra2_a_cols=tcgen05.find_tmem_tensor_col_offset(tCrQ_fake)</code> |
| <a id="decision-f78dad6944d7"></a><code>workspace_num_chunks_host</code> | <code>触发 RuntimeError cu_seqlens.ndim != 1； f'cu_seqlens must be 1D, got {tuple(cu_seqlens.shape)}'</code> |

固定源码示例。[varlen_helper.py L20](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/delta_rule_dsl/varlen_helper.py#L20) · [ssd_kernel.py L3294](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/mamba/ssd_kernel.py#L3294)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-10881f7fe018"></a><code>ChunkKDAFunction.forward</code> | <code>入口或内部要求 q.shape&#91;-2&#93; == v.shape&#91;-2&#93; == k.shape&#91;-2&#93;</code> |
| <a id="decision-e87278c05fe7"></a><code>ChunkKdaBwdWyDqkgFused.__init__</code> | <code>入口或内部要求 head_dim_k == 128 and head_dim_v == 128； f'head_dim_k and head_dim_v must both be 128, got head_dim_k={head_dim_k}, head_dim_v={head_dim_v}'</code> |
| <a id="decision-8376a6272e19"></a><code>HopperChunkKDAFunction.forward</code> | <code>入口或内部要求 num_v_heads % num_qk_heads == 0； f'num_v_heads ({num_v_heads}) must be a positive multiple of num_qk_heads ({num_qk_heads}).' → num_v_heads=v.shape&#91;-2&#93;</code> <br> <code>入口或内部要求 num_v_heads &gt; 0 → num_v_heads=v.shape&#91;-2&#93;</code> <br> <code>入口或内部要求 q.shape == k.shape； 'q and k must have the same shape.'</code> <br> <code>入口或内部要求 q.shape&#91;:2&#93; == v.shape&#91;:2&#93; == g.shape&#91;:2&#93;</code> |
| <a id="decision-cfc5f004ac26"></a><code>KDAChunkwise.__call__</code> | <code>触发 RuntimeError cutlass.const_expr(self.k_major_mode != tcgen05.OperandMajorMode.K)； 'The layout of k is not supported'</code> <br> <code>触发 RuntimeError cutlass.const_expr(self.o_layout != utils.LayoutEnum.COL_MAJOR)； 'The layout of o is not supported'</code> <br> <code>触发 RuntimeError cutlass.const_expr(self.q_major_mode != tcgen05.OperandMajorMode.K)； 'The layout of q is not supported'</code> |
| <a id="decision-9b0eba4caa2e"></a><code>KDAChunkwise.local_tile_partition_for_mma_operand；在 ¬(cutlass.const_expr(operand_mode == 'A')) ∧ ¬(cutlass.const_expr(operand_mode == 'B'))</code> | <code>触发 RuntimeError ¬(cutlass.const_expr(operand_mode == 'C'))</code> |
| <a id="decision-c56a63592cf8"></a><code>KDAChunkwise.local_tile_partition_for_mma_operand；在 ¬(cutlass.const_expr(operand_mode == 'B')) ∧ ¬(cutlass.const_expr(operand_mode == 'C'))</code> | <code>触发 RuntimeError ¬(cutlass.const_expr(operand_mode == 'A')) → operand_mode=operand_mode.upper()</code> |
| <a id="decision-5b7e2489cb7b"></a><code>LinearAttentionChunkwiseDecay.__call__</code> | <code>触发 RuntimeError cutlass.const_expr(self.k_major_mode != tcgen05.OperandMajorMode.K)； 'The layout of k is not supported'</code> <br> <code>触发 RuntimeError cutlass.const_expr(self.o_layout != utils.LayoutEnum.COL_MAJOR)； 'The layout of o is not supported'</code> <br> <code>触发 RuntimeError cutlass.const_expr(self.q_major_mode != tcgen05.OperandMajorMode.K)； 'The layout of q is not supported'</code> |
| <a id="decision-1ec57c477623"></a><code>LinearAttentionChunkwiseDecay.local_tile_partition_for_mma_operand；在 ¬(cutlass.const_expr(operand_mode == 'A')) ∧ ¬(cutlass.const_expr(operand_mode == 'B'))</code> | <code>触发 RuntimeError ¬(cutlass.const_expr(operand_mode == 'C'))</code> |
| <a id="decision-bb14890b9083"></a><code>LinearAttentionChunkwiseDecay.local_tile_partition_for_mma_operand；在 ¬(cutlass.const_expr(operand_mode == 'B')) ∧ ¬(cutlass.const_expr(operand_mode == 'C'))</code> | <code>触发 RuntimeError ¬(cutlass.const_expr(operand_mode == 'A')) → operand_mode=operand_mode.upper()</code> |
| <a id="decision-6c1386625cb0"></a><code>SSDCombined.run；在 chunk_indices is not None</code> | <code>入口或内部要求 chunk_indices.dim() == 1； f'chunk_indices must be 1D, got {chunk_indices.dim()}D'</code> |
| <a id="decision-520a7bdad987"></a><code>SSDCombined.run；在 chunk_indices is not None and chunk_offsets is not None</code> | <code>入口或内部要求 chunk_indices.shape == chunk_offsets.shape； f'chunk_indices and chunk_offsets must have the same shape, got {chunk_indices.shape} vs {chunk_offsets.shape}'</code> |
| <a id="decision-bc0e2e9319c9"></a><code>SSDCombined.run；在 chunk_offsets is not None</code> | <code>入口或内部要求 chunk_offsets.dim() == 1； f'chunk_offsets must be 1D, got {chunk_offsets.dim()}D'</code> |
| <a id="decision-bebc9b066cd0"></a><code>SSDCombined.run；在 out is not None</code> | <code>入口或内部要求 out.is_contiguous()； 'out must be contiguous in (B, EH, D, C, L) layout'</code> <br> <code>入口或内部要求 out.shape == (batch, nheads, headdim, nchunks, chunk_size)； f"out shape {out.shape} doesn't match expected ({batch}, {nheads}, {headdim}, {nchunks}, {chunk_size})" → chunk_size=self.chunk_size；nchunks=seqlen // chunk_size</code> |
| <a id="decision-789afec84a5d"></a><code>SSDCombined.run；在 seq_idx is not None</code> | <code>入口或内部要求 seq_idx.shape == (batch, seqlen)； f"seq_idx shape {seq_idx.shape} doesn't match (batch={batch}, seqlen={seqlen})"</code> |
| <a id="decision-5d135b2766ae"></a><code>SSDCombined.run；在 seq_idx is not None and chunk_indices is not None and (chunk_offsets is not None)</code> | <code>触发 ValueError initial_states is None</code> |
| <a id="decision-ab22ce3a30d8"></a><code>SSDKernel.__init__</code> | <code>入口或内部要求 not (not has_d and d_has_hdim)； 'D cannot have Hdim if has_d is False'</code> |
| <a id="decision-7c46f1669992"></a><code>WarpMmaTF32Op.__post_init__</code> | <code>触发 ValueError self.shape_mnk != (16, 8, 8)； f'WarpMmaTF32Op only supports (16, 8, 8), got {self.shape_mnk}'</code> |
| <a id="decision-719f9697e648"></a><code>_canonicalize_state_layout</code> | <code>触发 ValueError normalized not in ('vk', 'kv')； f"Unsupported state_layout={state_layout}; expected only 'vk' or 'kv'"</code> |
| <a id="decision-5f2e488a4e0a"></a><code>_normalize_A_log</code> | <code>触发 ValueError A_log.numel() != HV； f'Unexpected A_log shape: {A_log.shape}; expected numel={HV}'</code> |
| <a id="decision-c1c029f48bd6"></a><code>_normalize_dt_bias</code> | <code>触发 ValueError dt_bias.numel() != HV * K； f'Unexpected dt_bias shape: {dt_bias.shape}; expected numel={HV * K}'</code> |
| <a id="decision-842727367aeb"></a><code>_normalize_kda_a</code> | <code>触发 ValueError is_varlen_decode； f'Unexpected a shape for varlen: {a.shape}'</code> <br> <code>触发 ValueError ¬(is_varlen_decode)； f'Unexpected a shape for dense: {a.shape}'</code> |
| <a id="decision-1e7c8f8b1308"></a><code>_normalize_state_indices</code> | <code>触发 ValueError indices.numel() != N； f'Unexpected initial_state_indices shape: {initial_state_indices.shape}; expected numel={N}'</code> |
| <a id="decision-c5b2b5a45bb6"></a><code>_normalize_state_source</code> | <code>触发 ValueError initial_state_source.dim() != 4； f'Unexpected initial_state_source shape: {initial_state_source.shape}; expected a 4D state tensor'</code> <br> <code>触发 ValueError initial_state_source.shape&#91;1&#93; != HV； f'Unexpected initial_state_source shape: {initial_state_source.shape}; expected HV={HV}'</code> <br> <code>触发 ValueError initial_state_source.shape&#91;2:&#93; != (K, V)； f"State layout mismatch for state_layout='kv': got {initial_state_source.shape}, expected (..., {HV}, {K}, {V})"</code> |
| <a id="decision-63182d10b5ce"></a><code>_normalize_state_source；在 state_layout == 'vk'</code> | <code>触发 ValueError initial_state_source.shape&#91;2:&#93; != (V, K)； f"State layout mismatch for state_layout='vk': got {initial_state_source.shape}, expected (..., {HV}, {V}, {K})"</code> |
| <a id="decision-3eaf5309834f"></a><code>_prepare_output_tensor</code> | <code>触发 ValueError out.shape != shape； f'Unexpected out shape: {out.shape}; expected {shape}'</code> |
| <a id="decision-3db261a01bd1"></a><code>checkpointing_ssu</code> | <code>入口或内部要求 dim % d_split == 0； f'dim={dim} must be divisible by d_split={d_split}' → d_split=1；dim=state.size(2)</code> <br> <code>入口或内部要求 dim // d_split &gt;= 32； f'd_split={d_split} gives D_PER_CTA={dim // d_split} &lt; 32 (output MMA m16n8 floor with _1×4 warp layout)' → d_split=1；dim=state.size(2)</code> <br> <code>入口或内部要求 max_window &lt;= 16； f'checkpointing_ssu supports at most 16 cache tokens (max_window), got {max_window}' → max_window=old_x.size(1)</code> |
| <a id="decision-602a14cc4e4e"></a><code>checkpointing_ssu</code> | <code>入口或内部要求 nheads % ngroups == 0； f'nheads ({nheads}) must be divisible by ngroups ({ngroups})' → ngroups=B.size(-2)；nheads=state.size(1)</code> <br> <code>入口或内部要求 npredicted &lt;= max_window → max_window=old_x.size(1)</code> |
| <a id="decision-2397d6d4e21a"></a><code>checkpointing_ssu；在 cu_seqlens is not None</code> | <code>入口或内部要求 x.dim() == 4 and x.size(0) == 1； f'varlen mode: x must be (1, total_tokens, nheads, dim), got shape {tuple(x.shape)}'</code> |
| <a id="decision-ce98317a6468"></a><code>checkpointing_ssu；在 ¬(cu_seqlens is not None)</code> | <code>入口或内部要求 max_seqlen is None； 'max_seqlen is only valid with cu_seqlens (varlen mode); for non-varlen the JIT key is taken from x.size(1)'</code> |
| <a id="decision-4ecc060efac7"></a><code>chunk_kda_bwd</code> | <code>入口或内部要求 transpose_state_layout is False； 'transpose_state_layout=True is not supported for training.'</code> |
| <a id="decision-2694491c5405"></a><code>chunk_kda_fwd_intra</code> | <code>入口或内部要求 H &gt; 0 and HV &gt; 0 and (HV % H == 0)； f'HV ({HV}) must be a positive multiple of HQK ({H})' → HV=v.size(2)</code> |
| <a id="decision-5136d0f35b54"></a><code>cula_kda_prefill</code> | <code>入口或内部要求 beta.shape == (batch_size, seq_len, num_v_heads)； f'beta must have shape (B, T, HV)=({batch_size}, {seq_len}, {num_v_heads}), got {tuple(beta.shape)}.' → num_v_heads=v.shape&#91;-2&#93;</code> <br> <code>入口或内部要求 g.shape == (batch_size, seq_len, num_v_heads, head_dim)； f'g must have shape (B, T, HV, D)=({batch_size}, {seq_len}, {num_v_heads}, {head_dim}), got {tuple(g.shape)}.' → num_v_heads=v.shape&#91;-2&#93;</code> |
| <a id="decision-40a1a229634a"></a><code>cula_kda_prefill</code> | <code>入口或内部要求 num_v_heads % num_qk_heads == 0； f'num_v_heads ({num_v_heads}) must be a positive multiple of num_qk_heads ({num_qk_heads}).' → num_v_heads=v.shape&#91;-2&#93;</code> <br> <code>入口或内部要求 num_v_heads &gt; 0 → num_v_heads=v.shape&#91;-2&#93;</code> <br> <code>入口或内部要求 q.shape == k.shape； 'q and k must have the same shape.'</code> <br> <code>入口或内部要求 q.shape&#91;-1&#93; == k.shape&#91;-1&#93; == v.shape&#91;-1&#93; == 128； 'Currently we only support head dim of 128 for KDA'</code> <br> <code>入口或内部要求 q.shape&#91;:2&#93; == v.shape&#91;:2&#93; == g.shape&#91;:2&#93;</code> |
| <a id="decision-9bd29200a92c"></a><code>cula_kda_prefill</code> | <code>入口或内部要求 v.shape == (batch_size, seq_len, num_v_heads, head_dim)； f'v must have shape (B, T, HV, D)=({batch_size}, {seq_len}, {num_v_heads}, {head_dim}), got {tuple(v.shape)}.' → num_v_heads=v.shape&#91;-2&#93;</code> |
| <a id="decision-15110fbc7b35"></a><code>cula_kda_prefill；在 initial_state is not None</code> | <code>入口或内部要求 initial_state.shape == (expected_num_states, num_v_heads, head_dim, head_dim)； f'initial_state must have shape (N, HV, D, D)=({expected_num_states}, {num_v_heads}, {head_dim}, {head_dim}), got {tuple(initial_state.shape)}.' → expected_num_states=len(cu_seqlens) - 1 if cu_seqlens is not None else batch_size；num_v_heads=v.shape&#91;-2&#93;</code> |
| <a id="decision-89c438b36c23"></a><code>delta_rule_prefill_dsl</code> | <code>触发 RuntimeError D != 128； f'DSL kernel only supports D=128, got {D}' → D=q.shape&#91;-1&#93;</code> |
| <a id="decision-0d4090a5f1c7"></a><code>flash_kda_prefill</code> | <code>入口或内部要求 beta.shape == (B, T, HV)； f'beta must have shape &#91;B, T, HV&#93;={&#91;B, T, HV&#93;}, got {list(beta.shape)}'</code> <br> <code>入口或内部要求 cu_seqlens is None or q.shape&#91;0&#93; == 1； 'For varlen, batch size must be 1. Flatten sequences first.'</code> <br> <code>入口或内部要求 g.shape == (B, T, HV, K)； f'g must have shape &#91;B, T, HV, K&#93;={&#91;B, T, HV, K&#93;}, got {list(g.shape)}'</code> <br> <code>入口或内部要求 q.shape == k.shape； f'q and k must have the same shape, got q={q.shape} vs k={k.shape}'</code> |
| <a id="decision-19f8d37a7a64"></a><code>flash_kda_prefill</code> | <code>入口或内部要求 q.shape&#91;-1&#93; == k.shape&#91;-1&#93; == v.shape&#91;-1&#93; == 128； 'Currently we only support head dim of 128 for KDA'</code> |
| <a id="decision-1c74e42af7b1"></a><code>flash_kda_prefill；在 cu_seqlens is not None</code> | <code>触发 ValueError initial_state is not None and initial_state.shape&#91;0&#93; != len(cu_seqlens) - 1； f'The number of initial states is expected to be equal to the number of input sequences, i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape&#91;0&#93;}.'</code> <br> <code>触发 ValueError q.shape&#91;0&#93; != 1； f'The batch size is expected to be 1 rather than {q.shape&#91;0&#93;} when using `cu_seqlens`.Please flatten variable-length inputs before processing.'</code> |
| <a id="decision-01c013879c0a"></a><code>kda_decode</code> | <code>入口或内部要求 K == TILE_K； f'Current CuTe DSL KDA kernel requires K={TILE_K}, got {K}'</code> <br> <code>入口或内部要求 V % 〈x〉 == 0； f'Current CuTe DSL KDA kernel requires V % {〈x〉} == 0, got V={V}' → V=v.shape&#91;3&#93;；x 取 TILE_V、TILE_V_SMALL</code> <br> <code>入口或内部要求 V // TILE_V_SMALL % num_blocks_per_state_small == 0； f'Small-batch KDA kernel requires num_v_tiles_small divisible by {num_blocks_per_state_small}, got V={V}' → V=v.shape&#91;3&#93;；num_blocks_per_state_small=_select_small_blocks_per_state(N, H, HV, V)</code> |
| <a id="decision-b0e858436fc8"></a><code>kda_decode；在 ¬(h0_source is None) ∧ h0_source.dim() == 4 and h0_source.shape&#91;1&#93; == HV ∧ state_layout == 'kv'</code> | <code>触发 ValueError h0_source.shape&#91;2:&#93; != (K, V)； f"State layout mismatch for state_layout='kv': got {h0_source.shape}, expected (..., {HV}, {K}, {V})" → HV=v.shape&#91;2&#93;；V=v.shape&#91;3&#93;</code> |
| <a id="decision-1ae31a9a5854"></a><code>kda_decode；在 ¬(h0_source is None) ∧ h0_source.dim() == 4 and h0_source.shape&#91;1&#93; == HV ∧ ¬(state_layout == 'kv')</code> | <code>触发 ValueError h0_source.shape&#91;2:&#93; != (V, K)； f"State layout mismatch for state_layout='vk': got {h0_source.shape}, expected (..., {HV}, {V}, {K})" → HV=v.shape&#91;2&#93;；V=v.shape&#91;3&#93;</code> |
| <a id="decision-2b08d6d2d6d8"></a><code>run_recurrent_kda</code> | <code>触发 ValueError K not in (64, 128)； f'HEAD_DIM must be 64 or 128, got K={K}'</code> |
| <a id="decision-43f0b109ec8c"></a><code>run_recurrent_kda；在 cu_seqlens is not None ∧ num_spec_tokens is not None</code> | <code>触发 ValueError initial_state is not None and initial_state.shape&#91;0&#93; == 0； 'initial_state must have at least 1 slot when cu_seqlens is used'</code> |
| <a id="decision-c5f643bde189"></a><code>run_recurrent_kda；在 num_spec_tokens is not None and cu_seqlens is None</code> | <code>触发 ValueError T_spec != T； f'q.shape&#91;1&#93;={T} must equal 1+num_spec_tokens={T_spec} when cu_seqlens is not provided' → T_spec=1 + num_spec_tokens</code> <br> <code>触发 ValueError initial_state is not None and ssm_state_indices is None and (initial_state.shape&#91;0&#93; &lt; B * T_spec)； 'initial_state must have at least B*(1+num_spec_tokens) slots when batched spec decode auto-generates ssm_state_indices'</code> |
| <a id="decision-755403220288"></a><code>test_philox_randint_large_offsets</code> | <code>测试要求 mismatches == 0 → mismatches=diff.sum().item()；n=offsets.numel()</code> |

固定源码示例。[delta_rule_sm120.py L1973](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/delta_rule_dsl/delta_rule_sm120.py#L1973) · [helpers.py L24-L26](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/delta_rule_dsl/helpers.py#L24-L26)

<a id="decide-tests"></a>

## 测试覆盖哪些输入和参考输出

以固定驱动实际消费的输入和比较器为准。生成测试或允许某项 dtype，只能确定测试的覆盖面。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-30f0889f997d"></a><code>test_checkpointing_philox_rounding_unbiased</code> | <code>state_dtype=&#91;torch.float16, torch.int8, torch.int16, torch.float8_e4m3fn&#93; → _QUANT_MAX_BY_DTYPE.get, cache_buf_idx.clone, _quantize_state, _dequantize_state(state_rounded, scales_rounded).flatten, _dequantize_state(det_quant, det_scales).flatten, _dequantize_state；原 assert 谓词；实际要求 num_nonzero &gt; 1000；abs(stochastic_mean) &lt; K * se_sr</code> |
| <a id="decision-bda3a46a784a"></a><code>test_checkpointing_ssu_determinism_across_launches</code> | <code>state_dtype,prev_k,must_checkpoint,tag=&#91;(torch.float16, 4, False, 'fp16-no_checkpoint'), (torch.float16, 12, True, 'fp16-checkpoint'), (torch.float8_e4m3fn, 4, False, 'fp8-no_checkpoint'), (torch.float8_e4m3fn, 12, True, 'fp8-checkpoint')&#93; → (state_fp32 * encode_scale.unsqueeze(-1)).clamp(-quant_max, quant_max).to, cache_buf_idx0&#91;i&#93;.item, checkpointing_ssu, cache_buf_idx0.clone；原 assert 谓词；实际要求 (prev_k + npredicted &gt; max_window) == must_checkpoint；len(state_hashes) == 1</code> |
| <a id="decision-a1c4823b9ab5"></a><code>test_checkpointing_ssu_max_window_gt_npredicted</code> | <code>state_dtype=&#91;torch.float16, torch.bfloat16, torch.float32&#93;；paged_cache=&#91;False, True&#93;；npredicted,max_window=&#91;(4, 8), (10, 16)&#93; → cache_buf_idx&#91;slot&#93;.item, checkpointing_ssu, cache_buf_idx.clone；torch.testing.assert_close；实际要求 nheads % ngroups == 0；npredicted &lt; max_window</code> |
| <a id="decision-2fc6cfc8555f"></a><code>test_checkpointing_ssu_noncontig</code> | <code>state_dtype=&#91;pytest.param(torch.bfloat16, id='bf16'), pytest.param(torch.int8, id='int8')&#93;；varlen=&#91;False, True&#93; → checkpointing_ssu, cache_buf_idx.clone, _quantize_state, _dequantize_state；torch.testing.assert_close；实际要求 x_nc.stride(0) != x_contig.stride(0)；dt_nc.stride(0) != dt_contig.stride(0)</code> |
| <a id="decision-f4bab0d63a3d"></a><code>test_checkpointing_ssu_philox</code> | <code>nheads,head_dim,d_state,ngroups=&#91;(16, 64, 128, 1), (32, 64, 128, 2)&#93;；paged_cache=&#91;False, True&#93;；T=&#91;6, 16&#93; → checkpointing_ssu, cache_buf_idx.clone；torch.testing.assert_close；实际要求 nheads % ngroups == 0；state_rnd.dtype == torch.float16</code> |
| <a id="decision-0301e34ee1e9"></a><code>test_checkpointing_state_update</code> | <code>state_dtype,paged_cache,T,write_checkpoint,_cfg_idx=&#91;(torch.float16, True, 6, True, 0), (torch.float16, False, 16, False, 1), (torch.float16, True, 55, True, 0), (torch.bfloat16, True, 10, True, 1), (torch.bfloat16, False, 16, True, 0), (torch.bfloat16, True, 27, False, 1), (torch.bfloat16, True, 55, True, 0), (torch.float32, False, 6, True, 0), (torch.float32, True, 16, False, 1), (torch.float32, True, 32, True, 0), (torch.int8, True, 6, True, 0), (torch.int8, False, 16, True, 1), (torch.int8, True, 16, False, 0), (torch.int8, True, 32, True, 1), (torch.int8, True, 55, False, 0), (torch.int16, True, 16, True, 0), (torch.int16, False, 16, False, 1), (torch.int16, True, 32, True, 1), (torch.float8_e4m3fn, True, 6, True, 0), (torch.float8_e4m3fn, False, 10, True, 1), (torch.float8_e4m3fn, True, 16, False, 0), (torch.float8_e4m3fn, True, 27, True, 1), (torch.float8_e4m3fn, True, 55, True, 0), (torch.float16, False, 10, True, 0), (torch.bfloat16, False, 6, False, 1), (torch.float32, False, 16, True, 0), (torch.float32, True, 55, False, 1), (torch.int8, False, 10, True, 0), (torch.float8_e4m3fn, False, 16, True, 1), (torch.bfloat16, True, 32, True, 0)&#93; → _QUANT_MAX_BY_DTYPE.get, _quantize_state, _dequantize_state, cache_buf_idx&#91;slot&#93;.item, cache_buf_idx.clone；torch.equal / torch.testing.assert_close；实际要求 nheads % ngroups == 0；test_scales.dtype == torch.float32</code> |
| <a id="decision-eea62ef2b664"></a><code>test_cp_delta_rule_public_wrapper_matches_non_cp_prefill</code> | <code>dtype=&#91;'float16', 'bfloat16'&#93;；seq_lens=&#91;&#91;128&#93;, &#91;256, 64&#93;&#93; → torch.inference_mode() 原测试函数；torch.testing.assert_close</code> |
| <a id="decision-b4d7f7ce1c3a"></a><code>test_decode_kernel_basic_nontranspose</code> | <code>beta=&#91;True&#93;；alpha=&#91;True&#93;；scale=&#91;1.0&#93;；head_size=&#91;128&#93;；num_q_heads, num_k_heads, num_v_heads=&#91;(16, 16, 32)&#93;；batch_size=&#91;1, 2, 4, 8, 16, 32, 64, 128, 256, 512&#93;；dtype=&#91;'bfloat16'&#93; → _test_decode_kernel_nontranspose；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-39d2cea2dcf5"></a><code>test_decode_kernel_basic_pretranspose</code> | <code>beta=&#91;True&#93;；alpha=&#91;True&#93;；scale=&#91;1.0&#93;；head_size=&#91;128&#93;；num_q_heads, num_k_heads, num_v_heads=&#91;(16, 16, 32)&#93;；batch_size=&#91;1, 2, 4, 8, 16, 32, 64, 128, 256, 512&#93;；dtype=&#91;'bfloat16'&#93; → _test_decode_kernel_pretranspose；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-c371fecc3759"></a><code>test_decode_kernel_bf16_padding_indices</code> | <code>scale=&#91;1.0&#93;；head_size=&#91;128&#93;；num_q_heads, num_v_heads=&#91;(16, 32)&#93;；batch_size=&#91;1, 4, 16, 32&#93; → _test_decode_kernel_bf16_padding_indices；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-814889f79d53"></a><code>test_decode_kernel_pretranspose_pool</code> | <code>state_dtype=&#91;'bfloat16', 'float32'&#93;；scale=&#91;1.0&#93;；head_size=&#91;128&#93;；num_q_heads, num_k_heads, num_v_heads=&#91;(16, 16, 32)&#93;；batch_size=&#91;1, 4, 16, 32&#93;；dtype=&#91;'bfloat16'&#93; → _test_decode_kernel_pretranspose_pool；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-7ec8fa6f411c"></a><code>test_decode_kernel_pretranspose_pool_all_padding</code> | <code>scale=&#91;1.0&#93;；head_size=&#91;128&#93;；num_q_heads, num_k_heads, num_v_heads=&#91;(16, 16, 32)&#93;；batch_size=&#91;1, 4, 16, 32&#93;；dtype=&#91;'bfloat16'&#93; → _test_decode_kernel_pretranspose_pool_all_padding；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-178444ff316b"></a><code>test_decode_kernel_pretranspose_pool_negative_indices</code> | <code>scale=&#91;1.0&#93;；head_size=&#91;128&#93;；num_q_heads, num_k_heads, num_v_heads=&#91;(16, 16, 32)&#93;；batch_size=&#91;1, 4, 8, 32, 127&#93;；dtype=&#91;'bfloat16'&#93; → _test_decode_kernel_pretranspose_pool_negative_indices；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-c5b897934b9e"></a><code>test_decode_pretranspose_pool_int64_offset</code> | <code>explicit_pool_idx=&#91;_OVERFLOW_POOL_IDX, 8191&#93; → gated_delta_rule_decode_pretranspose；torch.testing.assert_close；实际要求 pool_under_test.shape == (pool_size, HV, V, K)；pool_under_test.stride() == (_PADDED_SLOT_STRIDE, V * K, K, 1)</code> |
| <a id="decision-43dd8afd7abf"></a><code>test_decode_pretranspose_pool_int64_offset_bf16</code> | <code>explicit_pool_idx=&#91;_BF16_OVERFLOW_POOL_IDX, _BF16_OVERFLOW_POOL_IDX + 100&#93; → gated_delta_rule_decode_pretranspose；torch.testing.assert_close；实际要求 pool_storage.is_contiguous()；pool_storage.stride() == (_BF16_TIGHT_SLOT_STRIDE, V * K, K, 1)</code> |
| <a id="decision-5fefb85cb09f"></a><code>test_gdn_decode_bf16_state_kernel</code> | <code>beta=&#91;True&#93;；alpha=&#91;True&#93;；scale=&#91;'auto'&#93;；seq_len=&#91;1, 2, 3, 4&#93;；head_size=&#91;128&#93;；num_q_heads, num_k_heads, num_v_heads=&#91;(16, 16, 32)&#93;；batch_size=&#91;1, 2, 4, 8, 16, 32, 64, 128&#93;；dtype=&#91;'bfloat16'&#93; → _test_gdn_decode_bf16_state_kernel；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-f1a6a408bdcf"></a><code>test_gdn_decode_bf16_state_mtp_kernel</code> | <code>cache_intermediate_states=&#91;True, False&#93;；seq_len=&#91;2, 4, 8&#93;；scale=&#91;'auto'&#93;；head_size=&#91;128&#93;；num_q_heads, num_k_heads, num_v_heads=&#91;(16, 16, 32)&#93;；batch_size=&#91;1, 2, 4, 8, 16&#93;；dtype=&#91;'bfloat16'&#93; → _test_gdn_decode_bf16_state_mtp_kernel；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-e0bc9695d678"></a><code>test_gdn_decode_bf16_state_t1_kernel</code> | <code>beta=&#91;True&#93;；alpha=&#91;True&#93;；scale=&#91;'auto'&#93;；head_size=&#91;128&#93;；num_q_heads, num_k_heads, num_v_heads=&#91;(16, 16, 32), (16, 16, 64)&#93;；batch_size=&#91;1, 2, 4, 8, 16, 32, 64, 128, 256, 512&#93;；dtype=&#91;'bfloat16'&#93; → _test_gdn_decode_bf16_state_t1_kernel；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-b330b90f0ce8"></a><code>test_gdn_decode_bf16_state_wide_vec_mtp_kernel</code> | <code>tile_v=&#91;32, 64, 128&#93;；cache_intermediate_states=&#91;True, False&#93;；seq_len=&#91;2, 3, 4, 5, 6, 7, 8&#93;；head_size=&#91;128&#93;；num_q_heads, num_k_heads, num_v_heads=&#91;(16, 16, 64)&#93;；batch_size=&#91;1, 2, 4, 8, 16, 32, 64, 128, 256&#93;；dtype=&#91;'bfloat16'&#93; → not GDN_DECODE_BF16_STATE_WIDE_VEC_AVAILABLE _test_gdn_decode_bf16_state_mtp_kernel；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-38eb89bcd8a8"></a><code>test_num_accepted_selects_initial_state</code> | <code>algorithm=&#91;'simple'&#93;；n_seqs=&#91;4, 8, 16&#93;；num_accepted_dtype=&#91;torch.int32, torch.int64&#93; → flashinfer.mamba.selective_state_update；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-0207face591f"></a><code>test_output_correctness</code> | <code>algorithm=&#91;a for a in _get_algorithms() if a != 'horizontal'&#93;；batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor=&#91;(b, nh, d, ds, torch.int16, wd, uo) for b, nh, d, ds, wd, uo in _INT16_PARAMS&#93; → 原测试函数；self.assert_outputs_match / self.assert_states_match / self.make_reference_output；实际要求 y_test.data_ptr() == out.data_ptr()</code> |
| <a id="decision-12a7956acac9"></a><code>test_output_correctness</code> | <code>algorithm=_get_algorithms()；batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor,ngroups=((64, 64, 64, 128, torch.bfloat16, torch.float32, True, 1), (64, 64, 64, 128, torch.bfloat16, torch.float32, True, 2), (64, 64, 64, 128, torch.bfloat16, torch.float32, True, 4), (64, 64, 64, 128, torch.bfloat16, torch.float32, True, 8), (64, 64, 64, 128, torch.bfloat16, torch.float32, True, 16), (64, 64, 64, 128, torch.bfloat16, torch.float32, True, 32), (64, 64, 64, 128, torch.bfloat16, torch.float32, True, 64)) → 原测试函数；self.assert_outputs_match / self.assert_states_match / self.make_reference_output；实际要求 y_test.data_ptr() == out.data_ptr()</code> |
| <a id="decision-04a45e17d77a"></a><code>test_output_correctness</code> | <code>algorithm=_get_algorithms()；batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor=&#91;(64, 64, 64, 128, torch.bfloat16, torch.float32, True), (64, 64, 64, 128, torch.float32, torch.float32, True), (1, 64, 64, 128, torch.bfloat16, torch.float32, True), (64, 8, 64, 128, torch.bfloat16, torch.float32, True), (64, 64, 128, 128, torch.bfloat16, torch.float32, True), (64, 64, 64, 64, torch.bfloat16, torch.float32, True), (64, 64, 64, 96, torch.bfloat16, torch.float32, True), (64, 64, 64, 256, torch.bfloat16, torch.float32, True), (64, 64, 64, 128, torch.float16, torch.float32, True), (64, 64, 64, 128, torch.bfloat16, torch.bfloat16, True), (64, 64, 64, 128, torch.bfloat16, torch.float32, False)&#93; → 原测试函数；self.assert_outputs_match / self.assert_states_match / self.make_reference_output；实际要求 y_test.data_ptr() == out.data_ptr()</code> |
| <a id="decision-b1d0e14e781b"></a><code>test_output_correctness</code> | <code>batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor,ngroups=((64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True, 1), (64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True, 2), (64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True, 4), (64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True, 8)) → 原测试函数；self.assert_outputs_match / self.assert_states_match / self.make_reference_output；实际要求 y_test.data_ptr() == out.data_ptr()</code> |
| <a id="decision-2e3508591df6"></a><code>test_output_correctness</code> | <code>batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor=((64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True), (1, 64, 64, 128, 4, torch.bfloat16, torch.float32, True), (4, 64, 64, 128, 4, torch.bfloat16, torch.float32, True), (64, 8, 64, 128, 4, torch.bfloat16, torch.float32, True), (64, 64, 128, 128, 4, torch.bfloat16, torch.float32, True), (64, 64, 64, 64, 4, torch.bfloat16, torch.float32, True), (64, 64, 64, 96, 4, torch.bfloat16, torch.float32, True), (64, 64, 64, 128, 1, torch.bfloat16, torch.float32, True), (64, 64, 64, 128, 8, torch.bfloat16, torch.float32, True), (64, 64, 64, 128, 4, torch.float32, torch.float32, True), (64, 64, 64, 128, 4, torch.float16, torch.float32, True), (64, 64, 64, 128, 4, torch.bfloat16, torch.float32, False)) → 原测试函数；self.assert_outputs_match / self.assert_states_match / self.make_reference_output；实际要求 y_test.data_ptr() == out.data_ptr()</code> |
| <a id="decision-07a7534dae55"></a><code>test_output_correctness</code> | <code>batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor=((64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True), (64, 64, 64, 64, 4, torch.bfloat16, torch.float32, True), (64, 64, 64, 128, 2, torch.bfloat16, torch.float32, True), (64, 64, 64, 128, 8, torch.bfloat16, torch.float32, True), (64, 64, 64, 128, 4, torch.bfloat16, torch.float32, False), (64, 64, 64, 128, 4, torch.float16, torch.float32, True), (64, 64, 64, 128, 4, torch.float32, torch.float32, True)) → (cached_state_ref - cached_state_test).abs().max().item, (cached_state_ref - cached_state_test).abs().max, (cached_state_ref - cached_state_test).abs；self.assert_outputs_match / self.make_reference_output / torch.allclose；实际要求 y_test.data_ptr() == out.data_ptr()；states_match</code> |
| <a id="decision-0239832a84a8"></a><code>test_output_correctness</code> | <code>batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor=((64, 64, 64, 128, 4, torch.float16, torch.float32, True), (64, 64, 64, 64, 4, torch.float16, torch.float32, True), (64, 64, 64, 96, 4, torch.float16, torch.float32, True)) → 原测试函数；self.make_reference_output / torch.allclose；实际要求 outputs_match；y_test.data_ptr() == out.data_ptr()</code> |
| <a id="decision-1ef7ccdbb421"></a><code>test_output_correctness</code> | <code>batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor=((64, 64, 64, 128, 4, torch.int16, torch.float32, True), (64, 64, 64, 128, 2, torch.int16, torch.float32, True), (64, 64, 64, 128, 8, torch.int16, torch.float32, True)) → 原测试函数；pytest.raises / self.assert_outputs_match / self.make_reference_output / torch.allclose；实际要求 y_test.data_ptr() == out.data_ptr()；states_match</code> |
| <a id="decision-fb6f2f134c28"></a><code>test_output_correctness</code> | <code>batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor=&#91;(64, 64, 64, 128, 4, torch.bfloat16, torch.float32, True)&#93; → inputs&#91;'state_cache'&#93;.clone；self.assert_outputs_match / self.make_reference_output / torch.allclose；实际要求 state_unchanged；y_test.data_ptr() == out.data_ptr()</code> |
| <a id="decision-26db284f8cbd"></a><code>test_output_correctness</code> | <code>batch,nheads,dim,dstate,cache_steps,state_dtype,weight_dtype,use_out_tensor=&#91;(b, nh, d, ds, cs, torch.int16, wd, uo) for b, nh, d, ds, cs, wd, uo in _INT16_MTP_PARAMS&#93; → 原测试函数；pytest.raises / self.assert_outputs_match / self.assert_states_match / self.make_reference_output；实际要求 y_test.data_ptr() == out.data_ptr()</code> |
| <a id="decision-6a2163bc694a"></a><code>test_output_correctness</code> | <code>batch,nheads,dim,dstate,state_dtype,weight_dtype,use_out_tensor=&#91;(64, 64, 64, 128, torch.bfloat16, torch.float32, True)&#93; → inputs&#91;'state_cache'&#93;.clone；self.assert_outputs_match / self.make_reference_output / torch.allclose；实际要求 state_unchanged；y_test.data_ptr() == out.data_ptr()</code> |
| <a id="decision-163948c42604"></a><code>test_philox_randint</code> | <code>n_rounds=&#91;1, 4, 10&#93;；seed=&#91;0, 42, 123456, 2 ** 31 - 1&#93; → philox_module.cuda_philox, (cuda_out != triton_out).sum().item, (cuda_out != triton_out).sum, cuda_out&#91;i&#93;.item；原 assert 谓词；实际要求 mismatches == 0</code> |
| <a id="decision-c39e6dfe3c9c"></a><code>test_philox_randint_large_offsets</code> | <code>n_rounds=&#91;10&#93;；seed=&#91;0, 42, 3735928559&#93; → philox_module.cuda_philox_offsets, (cuda_out != triton_out).any, cuda_out&#91;i, j&#93;.item；原 assert 谓词；实际要求 mismatches == 0</code> |
| <a id="decision-0f84121ce955"></a><code>test_prefill_kernel_zero_length_sequence</code> | <code>use_cp=&#91;False, True&#93;；num_q_heads,num_k_heads,num_v_heads=&#91;(1, 1, 1), (16, 16, 64)&#93;；seq_len=&#91;256, 255&#93;；dtype=&#91;'float16', 'bfloat16'&#93; → 原测试函数；torch.testing.assert_close</code> |
| <a id="decision-ee00ee8303b2"></a><code>test_stochastic_rounding</code> | <code>seed=&#91;0, 42, 99999&#93; → stochastic_round_module.cuda_stochastic_round, cuda_out.view, (cuda_bits != triton_bits).sum().item, (cuda_bits != triton_bits).sum, cuda_out&#91;i&#93;.item, cuda_bits&#91;i&#93;.item；原 assert 谓词；实际要求 mismatches == 0</code> |
| <a id="decision-51d7dbfbff1b"></a><code>test_stochastic_rounding_e4m3</code> | <code>seed=&#91;0, 42, 99999&#93; → stochastic_round_e4m3_module.cuda_stochastic_round_e4m3, (cuda_bits != triton_bits).sum().item, (cuda_bits != triton_bits).sum, cuda_bits&#91;i&#93;.item；原 assert 谓词；实际要求 mismatches == 0</code> |
| <a id="decision-f4c4e89f7480"></a><code>test_stochastic_rounding_e4m3_sw</code> | <code>seed=&#91;0, 42, 99999&#93; → stochastic_round_e4m3_sw_module.cuda_stochastic_round_e4m3, stochastic_round_e4m3_module.cuda_stochastic_round_e4m3；原 assert 谓词；实际要求 mismatches == 0</code> |
| <a id="decision-fe00f028afc5"></a><code>test_stochastic_rounding_single_vs_pair</code> | <code>seed=&#91;0, 42, 99999&#93; → stochastic_round_single_module.cuda_stochastic_round_single, stochastic_round_sw_module.cuda_stochastic_round；原 assert 谓词；实际要求 mismatches == 0</code> |
| <a id="decision-8d5631014db4"></a><code>test_stochastic_rounding_sw</code> | <code>seed=&#91;0, 42, 99999&#93; → stochastic_round_sw_module.cuda_stochastic_round, stochastic_round_module.cuda_stochastic_round；原 assert 谓词；实际要求 mismatches == 0</code> |

固定源码示例。[test_decode_delta_rule.py L1013-L1027](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L1013-L1027) · [test_decode_delta_rule.py L1795-L1832](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L1795-L1832)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4807a7f6b772"></a><code>test_2d_indices_seqlen1</code> | <code>algorithm=&#91;'simple'&#93;；batch=&#91;1, 16, 64&#93; → flashinfer.mamba.selective_state_update；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-751ed340a254"></a><code>test_checkpointing_ssu_rejects_large_T</code> | <code>T=&#91;27, 32, 55&#93; → checkpointing_ssu；pytest.raises</code> |
| <a id="decision-b3cd86b00257"></a><code>test_dst_different_from_src</code> | <code>algorithm=&#91;'simple'&#93;；batch=&#91;1, 4, 32, 64&#93; → flashinfer.mamba.selective_state_update；torch.equal；实际要求 torch.equal(src_orig, src_after)</code> |
| <a id="decision-26926ce25b9c"></a><code>test_gdn_decode_bf16_state_fla_scatter_random_slots</code> | <code>max_T=&#91;4, 8&#93;；batch_size=&#91;4, 16&#93; → not GDN_DECODE_BF16_STATE_AVAILABLE 原测试函数；原 assert 谓词；实际要求 ssm_idx.unique().numel() == B * T；ssm_idx.min().item() &gt;= B</code> |
| <a id="decision-b8ed50a8fecd"></a><code>test_gdn_decode_bf16_state_fla_scatter_state_only</code> | <code>max_T=&#91;4, 8&#93;；batch_size=&#91;4, 64&#93;；head_size=&#91;128&#93; → not GDN_DECODE_BF16_STATE_AVAILABLE 原测试函数；原 assert 谓词；实际要求 diff &lt;= 0.06</code> |
| <a id="decision-8dc54e211ad9"></a><code>test_gdn_decode_bf16_state_fla_scatter_with_accepted_steps</code> | <code>max_T=&#91;4, 8&#93;；batch_size=&#91;1, 4, 64&#93;；head_size=&#91;128&#93; → not GDN_DECODE_BF16_STATE_AVAILABLE 原测试函数；torch.testing.assert_close</code> |
| <a id="decision-1077de1fb5d1"></a><code>test_gdn_decode_bf16_state_fused_per_request_k</code> | <code>max_T=&#91;4, 8&#93;；batch_size=&#91;2, 8, 32&#93;；head_size=&#91;128&#93; → not GDN_DECODE_BF16_STATE_AVAILABLE；捕获 ImportError 原测试函数；原 assert 谓词；实际要求 state_diff &lt;= 0.06；out_diff_max &lt;= 0.06</code> |
| <a id="decision-7aea0bb6f077"></a><code>test_gdn_decode_bf16_state_fused_recovery_decode</code> | <code>recovery_steps=&#91;1, 2, 'T-1'&#93;；T=&#91;4, 8&#93;；batch_size=&#91;2, 8, 32&#93;；head_size=&#91;128&#93; → not GDN_DECODE_BF16_STATE_AVAILABLE；K &gt;= T；捕获 ImportError 原测试函数；原 assert 谓词；实际要求 state_diff &lt;= 0.06；out_diff &lt;= 0.06</code> |
| <a id="decision-5b585aaf6ad8"></a><code>test_gdn_decode_bf16_state_recovery_per_request_k</code> | <code>max_T=&#91;2, 4, 8&#93;；batch_size=&#91;1, 4, 16, 64, 256&#93;；head_size=&#91;128&#93; → not GDN_DECODE_BF16_STATE_AVAILABLE；捕获 ImportError 原测试函数；原 assert 谓词；实际要求 diff &lt;= 0.06</code> |
| <a id="decision-b0b0a7201c89"></a><code>test_gdn_decode_fp32_state_fla_scatter_vs_dense</code> | <code>max_T=&#91;2, 4, 8&#93;；batch_size=&#91;1, 4, 16, 64, 128&#93; → 原测试函数；原 assert 谓词；实际要求 diff == 0</code> |
| <a id="decision-33decc1cf9e6"></a><code>test_kda_decode_dense</code> | <code>N=&#91;1, 4, 16, 32, 64, 128&#93;；H,HV=&#91;(8, 16), (16, 32)&#93; → torch_kda_decode_ref, run_kda_decode_dense；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-2917a2750b9e"></a><code>test_kda_decode_large_v</code> | <code>N=&#91;4, 32&#93; → torch_kda_decode_ref, run_kda_decode_dense；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-8e6356083a72"></a><code>test_kda_decode_varlen</code> | <code>N=&#91;4, 16, 32, 64, 128&#93;；H,HV=&#91;(8, 16), (16, 32)&#93; → torch_kda_decode_ref, run_kda_decode_varlen；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-4534664e78ed"></a><code>test_spec_decode_gate_modes</code> | <code>gate_mode=&#91;pytest.param('precomputed', id='precomputed'), pytest.param('softplus', id='softplus'), pytest.param('lower_bound', id='lower_bound')&#93; → make_spec_decode_inputs, spec_decode_naive_reference；assert_close / assert_spec_states / spec_decode_naive_reference</code> |
| <a id="decision-08ba5f295e30"></a><code>test_spec_decode_nat_gate_modes</code> | <code>gate_mode=&#91;'precomputed', 'softplus', 'lower_bound'&#93; → make_spec_decode_inputs；原 assert 谓词；实际要求 not torch.isnan(tri_out).any()；not torch.isinf(tri_out).any()</code> |
| <a id="decision-ee9a6d99001e"></a><code>test_spec_decode_nat_heterogeneous</code> | <code>D=&#91;64, 128&#93; → make_spec_decode_inputs, spec_decode_naive_reference；assert_close / assert_spec_states / spec_decode_naive_reference</code> |
| <a id="decision-d6e5cb240fa4"></a><code>test_spec_decode_padded_cuda_graph</code> | <code>D=&#91;64, 128&#93; → spec_decode_naive_reference；assert_close / assert_spec_states / spec_decode_naive_reference；实际要求 padded_out.abs().max().item() == 0.0</code> |
| <a id="decision-9cda64006c5e"></a><code>test_varlen_uniform</code> | <code>algorithm=&#91;'simple'&#93;；n_seqs,max_seqlen=&#91;(1, 1), (1, 4), (4, 1), (4, 2), (4, 4), (16, 2), (16, 4)&#93; → flashinfer.mamba.selective_state_update；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-7324cbcfa5ec"></a><code>test_varlen_variable_lengths</code> | <code>algorithm=&#91;'simple'&#93;；n_seqs=&#91;4, 8&#93; → flashinfer.mamba.selective_state_update；函数只列具名调用，未据此确认数值对照</code> |

固定源码示例。[test_decode_delta_rule.py L2399-L2508](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L2399-L2508) · [test_decode_delta_rule.py L2526-L2652](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L2526-L2652)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e0cc192234c8"></a><code>test_checkpointing_ssu_philox_no_checkpoint</code> | <code>nheads,head_dim,d_state,ngroups=&#91;(16, 64, 128, 1), (32, 64, 128, 2)&#93;；paged_cache=&#91;False, True&#93;；npredicted,max_window=&#91;(4, 8)&#93; → pytest.mark.skipif(not is_cvt_rs_supported(), reason='Philox stochastic rounding requires cvt.rs PTX (SM100a/SM110a only — not SM120a / consumer Blackwell)') cache_buf_idx&#91;slot&#93;.item, checkpointing_ssu, cache_buf_idx.clone；torch.testing.assert_close；实际要求 nheads % ngroups == 0；not must_checkpoint</code> |
| <a id="decision-31ddb88e75e9"></a><code>test_checkpointing_ssu_philox_with_checkpoint</code> | <code>npredicted,max_window,prev_k,paged_cache,_cfg_idx=&#91;(10, 16, 7, True, 0), (10, 16, 10, False, 1), (14, 16, 14, True, 1), (14, 16, 3, False, 0)&#93; → pytest.mark.skipif(not is_cvt_rs_supported(), reason='Philox stochastic rounding requires cvt.rs PTX (SM100a/SM110a only — not SM120a / consumer Blackwell)') checkpointing_ssu, cache_buf_idx&#91;slot&#93;.item, cache_buf_idx.clone；torch.equal / torch.testing.assert_close；实际要求 nheads % ngroups == 0；must_checkpoint</code> |

固定源码示例。[test_checkpointing_ssu.py L704-L930](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L704-L930) · [test_checkpointing_ssu.py L939-L1165](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L939-L1165)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-6d1f05169ef1"></a><code>test_checkpointing_ssu_mixed_checkpoint_batch</code> | <code>nheads,head_dim,d_state,ngroups=&#91;(16, 64, 128, 1), (32, 64, 128, 2)&#93;；paged_cache=&#91;False, True&#93;；with_philox=&#91;False, True&#93; → with_philox and (not is_cvt_rs_supported()) checkpointing_ssu, cache_buf_idx&#91;slot&#93;.item, cache_buf_idx.clone；torch.equal / torch.testing.assert_close；实际要求 nheads % ngroups == 0；must_checkpoint_per_batch == &#91;False, False, True, True&#93;</code> |
| <a id="decision-ba341d46c1dd"></a><code>test_non_contiguous_gate_stride</code> | <code>H, D=&#91;pytest.param(8, 64, id='H8-D64'), pytest.param(16, 128, id='H16-D128')&#93; → 原测试函数；assert_close；实际要求 g_noncontiguous.stride()&#91;1&#93; == total_proj_dim；g_nc_cu.stride()&#91;1&#93; == total_proj_dim</code> |

固定源码示例。[test_recurrent_kda.py L750-L897](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/kda/test_recurrent_kda.py#L750-L897) · [test_checkpointing_ssu.py L1689-L1922](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L1689-L1922)

<a id="decide-values"></a>

## 输入怎样改变输出、偏移或容量

先选生效的入口和分支，再用这一行的式子换算返回值、容量或索引。涉及元素、字节、tile 和线程的量各按所写操作数计算。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-c6d6f778866d"></a><code>&lt;module&gt; · _QUANT_MAX_BY_DTYPE</code> | <code>{torch.int8: 127.0, torch.int16: 32767.0, torch.float8_e4m3fn: 448.0}</code> |
| <a id="decision-1d2e24b0530f"></a><code>&lt;module&gt; · _dtype_map</code> | <code>{torch.float16: 'half', torch.bfloat16: 'nv_bfloat16', torch.float32: 'float', torch.int16: 'int16_t', torch.int32: 'int32_t', torch.int64: 'int64_t'}</code> |
| <a id="decision-a4627881477f"></a><code>&lt;module&gt; · _filename_safe_dtype_map</code> | <code>{torch.float16: 'f16', torch.bfloat16: 'bf16', torch.float32: 'f32', torch.int16: 'i16', torch.int32: 'i32', torch.int64: 'i64'}</code> |
| <a id="decision-a385e1b23a81"></a><code>ChunkKdaBwdWyDqkgFused._compute_grid · total_tiles</code> | <code>total_nt * HV → grid_x = cutlass.min(Int32(self.num_sm * self.min_occupancy), total_tiles)</code> |
| <a id="decision-695c1fdf8ac2"></a><code>Constant · SCALE</code> | <code>float(D) ** (-0.5)</code> |
| <a id="decision-9d572ed01768"></a><code>KDAChunkwise.__init__ · self.qk_mma_tiler_half</code> | <code>(C, C, HALF_D)</code> |
| <a id="decision-e5185ec23bc9"></a><code>KDAChunkwise.compute_diagonal_inverse_16x16_to_32x32 · mma_atom_shape</code> | <code>(16, 8, 16) → mma_atom = cute.nvgpu.warp.MmaF16BF16Op(ab_dtype=dtype, acc_dtype=self.acc_dtype, shape_mnk=mma_atom_shape)</code> |
| <a id="decision-9fe5f21c9bb8"></a><code>KDAChunkwise.compute_diagonal_inverse_32x32_to_64x64 · mma_atom_shape</code> | <code>(16, 8, 16) → mma_atom = cute.nvgpu.warp.MmaF16BF16Op(ab_dtype=mat.element_type, acc_dtype=self.acc_dtype, shape_mnk=mma_atom_shape)</code> |
| <a id="decision-6d07e60304a1"></a><code>KDAChunkwise.compute_diagonal_inverse_8x8 · row_scale</code> | <code>src_row ∈ cutlass.range_constexpr(8 - 1) → row&#91;src_row&#93; * cutlass.Float32(-1) → row&#91;i&#93; += row_scale * src_row_value</code> |
| <a id="decision-bec729fb3045"></a><code>KDAChunkwise.compute_diagonal_inverse_8x8_to_16x16 · mma_atom_shape</code> | <code>(16, 8, 8) → mma_atom = cute.nvgpu.warp.MmaF16BF16Op(ab_dtype=dtype, acc_dtype=self.acc_dtype, shape_mnk=mma_atom_shape)</code> |
| <a id="decision-2f1f11f86dce"></a><code>KDAChunkwise.kernel · q_shape_half</code> | <code>¬(warp_idx == self.load_warp_id) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx in self.cuda_warp_ids → (self.qk_mma_tiler_half&#91;0&#93;, self.qk_mma_tiler_half&#91;2&#93;) → cM_half = cute.make_identity_tensor(q_shape_half)</code> |
| <a id="decision-f51b211f54b2"></a><code>KDAChunkwise.make_s2r_partitions_prologue · num_elements_per_thread</code> | <code>1 → num_threads_per_row = shape_x&#91;1&#93; // num_elements_per_thread</code> |
| <a id="decision-62522c81d9a5"></a><code>KDAChunkwise.make_s2r_partitions_prologue · num_threads_per_row</code> | <code>shape_x&#91;1&#93; // num_elements_per_thread → num_threads_per_col = 128 // num_threads_per_row</code> |
| <a id="decision-076ca77e6568"></a><code>KDAChunkwise.make_s2r_partitions_v · num_threads_per_row</code> | <code>shape_x&#91;1&#93; // num_elements_per_thread → num_threads_per_col = 128 // num_threads_per_row</code> |
| <a id="decision-e62d3dcea671"></a><code>KDAChunkwise.scale_M_inverse_with_beta · num_elements_per_thread</code> | <code>32 → num_threads_per_row = shape_x&#91;1&#93; // num_elements_per_thread</code> |
| <a id="decision-434746f868e7"></a><code>KDAChunkwise.scale_M_inverse_with_beta · num_threads_per_col</code> | <code>128 // num_threads_per_row → thread_layout = cute.make_layout((num_threads_per_col, num_threads_per_row), stride=(num_threads_per_row, 1))</code> |
| <a id="decision-6a1c3104364e"></a><code>KDAChunkwise.scale_M_inverse_with_beta · num_threads_per_row</code> | <code>shape_x&#91;1&#93; // num_elements_per_thread → num_threads_per_col = 128 // num_threads_per_row</code> |
| <a id="decision-6559baf75cc3"></a><code>TestChunkScanCombinedVarlen.test_precomputed_seq_chunk_cumsum_with_tile_state · tile_state</code> | <code>torch.empty(tile_state_bytes, dtype=torch.uint8, device='cuda') if tile_state_bytes &gt; 0 else None → tile_state_bytes &gt; 0 / torch.empty(tile_state_bytes, dtype=torch.uint8, device='cuda') / None / ssd.compute_seq_chunk_cumsum(inputs&#91;'seq_idx'&#93;, inputs&#91;'chunk_indices'&#93;, inputs&#91;'chunk_offsets'&#93;, chunk_size, num_seqs, seq_chunk_</code> |
| <a id="decision-02633a520fac"></a><code>TestSelectiveStateUpdateMTPNonContiguous.make_inputs · noncontiguous_batch_stride</code> | <code>2 * nheads * dim * dstate → return create_test_inputs(batch, nheads, dim, dstate, self.NGROUPS, self.INPUT_DTYPE, weight_dtype=weight_dtype, matrixA_dtype=sel</code> |
| <a id="decision-b2c3b641a62f"></a><code>TestSelectiveStateUpdateNonContiguous.make_inputs · noncontiguous_batch_stride</code> | <code>2 * nheads * dim * dstate → return create_test_inputs(batch, nheads, dim, dstate, self.NGROUPS, self.INPUT_DTYPE, weight_dtype=weight_dtype, matrixA_dtype=sel</code> |
| <a id="decision-e0c327652872"></a><code>_gdn_decode_reference · scale</code> | <code>scale is None or scale == 0.0 → 1.0 / math.sqrt(K) → output&#91;b_idx, h_idx&#93; = scale * (q_h @ h_state)</code> |
| <a id="decision-ed9f99bb298c"></a><code>_gdn_mtp_reference · scale</code> | <code>scale is None or scale == 0.0 → 1.0 / math.sqrt(head_size) → output&#91;b_idx, t, h_idx&#93; = (scale * (q_h @ h_state)).to(torch.bfloat16)</code> |
| <a id="decision-0ba748711186"></a><code>_gdn_prefill_reference · scale</code> | <code>scale is None or scale == 0.0 → 1.0 / math.sqrt(head_size) → o_H1V = scale * (q_H1K @ state_HKV)</code> |
| <a id="decision-d7408dadb01f"></a><code>_gen_module · state_scale_type</code> | <code>_dtype_map&#91;state_scale_dtype&#93; if state_scale_dtype is not None else 'void' → state_scale_dtype is not None / _dtype_map&#91;state_scale_dtype&#93; / 'void' / config_str = config_templ.render(state_dtype=_dtype_map&#91;state_dtype&#93;, input_dtype=_dtype_map&#91;input_dtype&#93;, weight_dtype=_dtype_map</code> |
| <a id="decision-3f4e5d5584a0"></a><code>_quantize_state · decode_scale</code> | <code>1.0 / encode_scale → return (state_quant, decode_scale)</code> |
| <a id="decision-5141fd3c4cf6"></a><code>_quantize_state · encode_scale</code> | <code>quant_max / amax.clamp(min=1e-30) → decode_scale = 1.0 / encode_scale</code> |
| <a id="decision-79ebbc788c65"></a><code>_quantize_state · scaled</code> | <code>state_fp32 * encode_scale.unsqueeze(-1) → state_quant = scaled.clamp(-quant_max, quant_max).to(state_dtype)</code> |
| <a id="decision-852c98dd67ea"></a><code>_quantize_state_int8 · decode_scale</code> | <code>1.0 / encode_scale → return (state_q, decode_scale)</code> |
| <a id="decision-b238514c6cb4"></a><code>_quantize_state_int8 · encode_scale</code> | <code>QUANT_MAX / amax.clamp(min=1e-30) → decode_scale = 1.0 / encode_scale</code> |
| <a id="decision-aea3b77cb06d"></a><code>_quantize_state_int8 · scaled</code> | <code>state_fp32 * encode_scale.unsqueeze(-1) → state_q = scaled.round().clamp(-QUANT_MAX, QUANT_MAX).to(torch.int8)</code> |
| <a id="decision-2dd461672a10"></a><code>_run_varlen_and_compare · state_scale_ref</code> | <code>i ∈ range(batch) → s&#91;'state0_scale'&#93;.clone() if s&#91;'is_quantized'&#93; else None → s&#91;'is_quantized'&#93; / s&#91;'state0_scale'&#93;.clone() / None / checkpointing_ssu(state_ref, old_x_ref, old_B_ref, old_dt_ref, old_cumAdt_ref, cbi, pt, x=x_i, dt=dt_i, A=s&#91;'A'&#93;, B=B_i, C=C_i, ou</code> |
| <a id="decision-e193910611c8"></a><code>_run_varlen_and_compare · state_scale_varlen</code> | <code>s&#91;'state0_scale'&#93;.clone() if s&#91;'is_quantized'&#93; else None → s&#91;'is_quantized'&#93; / s&#91;'state0_scale'&#93;.clone() / None / checkpointing_ssu(state_varlen, old_x_varlen, old_B_varlen, old_dt_varlen, old_cumAdt_varlen, s&#91;'cache_buf_idx'&#93;.clone(), s&#91;'prev_</code> |
| <a id="decision-85afcde81ed0"></a><code>_run_varlen_cuda_vs_triton · state_scale_cuda</code> | <code>s&#91;'state0_scale'&#93;.clone() if s&#91;'is_quantized'&#93; else None → s&#91;'is_quantized'&#93; / s&#91;'state0_scale'&#93;.clone() / None / checkpointing_ssu(state_cuda, old_x_cuda, old_B_cuda, old_dt_cuda, old_cumAdt_cuda, s&#91;'cache_buf_idx'&#93;.clone(), s&#91;'prev_tokens'&#93;.c</code> |
| <a id="decision-e5aef02e68ac"></a><code>_run_varlen_cuda_vs_triton · state_scale_tri</code> | <code>s&#91;'state0_scale'&#93;.clone() if s&#91;'is_quantized'&#93; else None → s&#91;'is_quantized'&#93; / s&#91;'state0_scale'&#93;.clone() / None / checkpointing_state_update(state_tri, old_x_tri, old_B_tri, old_dt_tri, old_cumAdt_tri, s&#91;'cache_buf_idx'&#93;.clone(), s&#91;'prev_tokens</code> |
| <a id="decision-75b561c87ac5"></a><code>_setup_varlen_inputs · quant_max</code> | <code>127.0 if state_dtype == torch.int8 else 448.0 → state_dtype == torch.int8 / 127.0 / 448.0 / state0, state0_scale = _quantize_state(state0_fp32, state_dtype, quant_max)</code> |
| <a id="decision-0e58be0f1437"></a><code>_setup_varlen_inputs · state0_scale</code> | <code>¬(is_quantized) → None → return dict(batch=batch, cache_size=cache_size, is_quantized=is_quantized, A=A, D=D, dt_bias=dt_bias, state0=state0, state0_scale=</code> |
| <a id="decision-c1b0154f9c13"></a><code>_testGdnDecodeLike · scale</code> | <code>head_size ** (-0.5) → ref_o, ref_state = decode_delta_rule(q&#91;:, t&#93;.float(), k&#91;:, t&#93;.float(), v&#91;:, t&#93;.float(), ref_state, A_log=A_log, a=a&#91;:, t&#93;.float(),</code> |
| <a id="decision-c6f06c015ae6"></a><code>_test_mtp_fp32_state_pool · scale_val</code> | <code>1.0 / math.sqrt(K) → out_pool, _ = gated_delta_rule_mtp(q=q, k=k, v=v, initial_state=pool_under_test, initial_state_indices=read_indices, A_log=A_log,</code> |
| <a id="decision-088eb4a0791b"></a><code>_test_mtp_fp32_state_pool_non_contiguous · scale_val</code> | <code>1.0 / math.sqrt(K) → out_strided, _ = gated_delta_rule_mtp(q=q, k=k, v=v, initial_state=pool_strided, initial_state_indices=read_indices, A_log=A_log,</code> |
| <a id="decision-ffd7bd0602d7"></a><code>_test_verify_kernel_mtp · dtype_map</code> | <code>{'float16': torch.float16, 'bfloat16': torch.bfloat16} → torch_dtype = dtype_map&#91;dtype&#93;</code> |
| <a id="decision-6966c7b17cd2"></a><code>_test_verify_kernel_mtp · scale_val</code> | <code>1.0 / math.sqrt(K) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(K) / scale / output_kernel, final_state_kernel = gated_delta_rule_mtp(q=q, k=k, v=v, initial_state=initial_state_kernel, initial_state_indices=</code> |
| <a id="decision-f12522312afc"></a><code>_try_fast_dense_decode · scale</code> | <code>scale is None → K ** (-0.5) → scale &lt;= 0</code> |
| <a id="decision-df9ed9d74ab0"></a><code>args.state_layout != &lt;literal&gt;</code> | <code>args.state_layout != 'pretranspose' → is_decode or is_mtp ∧ args.state_dtype == 'bfloat16'；raise ValueError('bfloat16 state requires --state_layout pretranspose')</code> |
| <a id="decision-b020eeb7e3f2"></a><code>bench_fixed · (scale, init_state, lower_bound)</code> | <code>(B, T) ∈ configs → (inputs&#91;'scale'&#93;, inputs&#91;'init_state'&#93;, inputs&#91;'lower_bound'&#93;) → common = dict(q=q, k=k, v=v, g=g, beta=beta, scale=scale, A_log=A_log, dt_bias=dt_bias, init_state=init_state, cu_seqlens=cu_seqle</code> <br> <code>cfg ∈ configs → (inputs&#91;'scale'&#93;, inputs&#91;'init_state'&#93;, inputs&#91;'lower_bound'&#93;) → common = dict(q=q, k=k, v=v, g=g, beta=beta, scale=scale, A_log=A_log, dt_bias=dt_bias, init_state=init_state, cu_seqlens=cu_seqle</code> |
| <a id="decision-87c7e0a938f5"></a><code>bench_recurrent_kda · scale</code> | <code>1.0 / head_size ** 0.5 → kernel_times_ms = bench_gpu_time(lambda: recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, initial_state=state, scale=scale, use_qk_l2n</code> |
| <a id="decision-de068a57d358"></a><code>bench_varlen · (scale, init_state, lower_bound)</code> | <code>(seq_lens, total_len, dist) ∈ configs → (inputs&#91;'scale'&#93;, inputs&#91;'init_state'&#93;, inputs&#91;'lower_bound'&#93;) → common = dict(q=q, k=k, v=v, g=g, beta=beta, scale=scale, A_log=A_log, dt_bias=dt_bias, init_state=init_state, cu_seqlens=cu_seqle</code> <br> <code>cfg ∈ configs → (inputs&#91;'scale'&#93;, inputs&#91;'init_state'&#93;, inputs&#91;'lower_bound'&#93;) → common = dict(q=q, k=k, v=v, g=g, beta=beta, scale=scale, A_log=A_log, dt_bias=dt_bias, init_state=init_state, cu_seqlens=cu_seqle</code> |
| <a id="decision-5d5726131ee1"></a><code>blockwise_cp_delta_rule_pre · block_transfer_HKK</code> | <code>blk_offset ∈ range(0, chunk_len, block_size) → torch.exp(block_gamma_H11) * eye_HKK - matmul(k_decay_HSK.transpose(-2, -1).to(kv_dtype), w_HSK.to(kv_dtype)) → transfer_HKK = torch.bmm(block_transfer_HKK, transfer_HKK)</code> |
| <a id="decision-d11d825fc3a3"></a><code>blockwise_linear_attention · block_decay</code> | <code>(seq_idx, seq_start) ∈ enumerate(seq_offset&#91;:-1&#93;) ∧ while blk_offset &lt; seq_end ∧ ¬((decay_factor == 1.0).all()) → decay_factor ** valid_len → carried_kv = (block_decay * carried_kv.to(torch.float32) + inc_kv).to(state_dtype)</code> |
| <a id="decision-913d5d37797c"></a><code>check_determinism · (scale, init_state, lower_bound)</code> | <code>(inputs&#91;'scale'&#93;, inputs&#91;'init_state'&#93;, inputs&#91;'lower_bound'&#93;) → common = dict(q=q, k=k, v=v, g=g, beta=beta, scale=scale, A_log=A_log, dt_bias=dt_bias, init_state=init_state, cu_seqlens=cu_seqle</code> |
| <a id="decision-969b36856a37"></a><code>checkpointing_ssu · _quantized_state_dtypes</code> | <code>(torch.int8, torch.float8_e4m3fn) → state.dtype in _quantized_state_dtypes</code> |
| <a id="decision-76121f426de2"></a><code>checkpointing_ssu · weight_dtype</code> | <code>D.dtype if D is not None else dt_bias.dtype if dt_bias is not None else dt.dtype → D is not None / D.dtype / dt_bias.dtype if dt_bias is not None else dt.dtype / _checkpointing_ssu(state, x, dt, A, B, C, out, old_x, old_B, old_dt, old_cumAdt, cache_buf_idx, prev_num_accepted_tokens, D, z, dt</code> |
| <a id="decision-5d3efa958d5a"></a><code>chunk_kda · scale</code> | <code>scale is None → k.shape&#91;-1&#93; ** (-0.5) → return ChunkKDAFunction.apply(q, k, v, g, beta, A_log, dt_bias, scale, initial_state, output_final_state, use_qk_l2norm_in_kernel,</code> |
| <a id="decision-6d8b24d23f52"></a><code>chunk_kda_bwd_wy_dqkg_fused · scale</code> | <code>scale is None → K ** (-0.5) → compiled_fn = _get_compiled_bwd_wy(H, HV, K, V, scale, chunk_size, beta_dtype)</code> |
| <a id="decision-55d8acfc1c14"></a><code>create_test_inputs · state_scale</code> | <code>¬(state_dtype == torch.int16) → None → result = {'state_cache': state_cache, 'state_scale': state_scale, 'x': x, 'dt': dt, 'A': A, 'B': B, 'C': C, 'D': D, 'dt_bias': dt_</code> |
| <a id="decision-c43e73948263"></a><code>cula_kda_prefill · scale</code> | <code>scale is None → k.shape&#91;-1&#93; ** (-0.5) → o, final_state = HopperChunkKDAFunction.apply(q, k, v, g, beta, A_log, dt_bias, scale, initial_state, output_final_state, use_qk_l</code> |
| <a id="decision-72d316c221cc"></a><code>flash_kda_prefill · scale</code> | <code>scale is None → k.shape&#91;-1&#93; ** (-0.5) → o, final_state = ChunkKDAFunction.apply(q, k, v, g, beta, A_log, dt_bias, scale, initial_state, output_final_state, use_qk_l2norm_</code> |
| <a id="decision-2aefcc405ccd"></a><code>gated_delta_rule · scale</code> | <code>scale is None → 1.0 / math.sqrt(K) → return gated_delta_rule_t1_wide_vec(A_log=A_log, a=a, dt_bias=dt_bias, softplus_beta=softplus_beta, softplus_threshold=softplus_th</code> |
| <a id="decision-6533665d1069"></a><code>gated_delta_rule_mtp · scale</code> | <code>scale is None → 1.0 / math.sqrt(K) → return gated_delta_rule_mtp_wide_vec(A_log=A_log, a=a, dt_bias=dt_bias, softplus_beta=softplus_beta, softplus_threshold=softplus_t</code> |
| <a id="decision-929649ceea00"></a><code>gated_delta_rule_mtp_wide_vec · scale</code> | <code>scale is None → 1.0 / math.sqrt(K_val) → cache_key = ('v3_mtp_bf16_tiled_dynB', T_val, H_val, HV_val, K_val, V_val, pool_size_key, pool_slot_stride, tile_v, effective_disa</code> |
| <a id="decision-9699afc12fe7"></a><code>gated_delta_rule_t1_wide_vec · scale</code> | <code>scale is None → 1.0 / math.sqrt(K_val) → cache_key = ('v3_mtp_bf16_tiled_dynB', T_val, H_val, HV_val, K_val, V_val, pool_size_key, pool_slot_stride, tile_v, effective_disa</code> |
| <a id="decision-017618ad11ba"></a><code>gdn_decode_bf16state_mtp_ilp4_kernel · inv_norm_q_scaled</code> | <code>cache_idx &gt;= 0 ∧ cutlass.const_expr(T &gt; 1) ∧ pass_idx ∈ cutlass.range_constexpr(num_precompute_passes) ∧ i_t_pre &lt; T ∧ cutlass.const_expr(use_qk_l2norm) ∧ cutlass.const_expr(not disable_output) → cute.rsqrt(sum_q + 1e-06, fastmath=True) * scale → r_q&#91;i&#93; = r_q&#91;i&#93; * inv_norm_q_scaled</code> |
| <a id="decision-9e624c254de9"></a><code>gdn_decode_bf16state_mtp_ilp4_kernel · inv_norm_q_scaled</code> | <code>cache_idx &gt;= 0 ∧ row_quad ∈ cutlass.range(quarter_rows, unroll=1, unroll_full=T &lt;= 1) ∧ i_t ∈ cutlass.range(_loop_limit, unroll=1, unroll_full=T &lt;= 1 and (not per_request_accepted_steps)) ∧ ¬(cutlass.const_expr(T &gt; 1)) ∧ cutlass.const_expr(use_qk_l2norm) → cute.rsqrt(sum_q + 1e-06, fastmath=True) * scale → r_q&#91;i&#93; = r_q&#91;i&#93; * inv_norm_q_scaled</code> |
| <a id="decision-97cf893dd711"></a><code>gdn_verify_kernel_mtp · inv_norm_q_scaled</code> | <code>cache_idx &gt;= 0 ∧ warp_idx == 0 ∧ i_t ∈ cutlass.range_constexpr(T) ∧ cutlass.const_expr(use_qk_l2norm) → cute.rsqrt(sum_q + 1e-06, fastmath=True) * scale → r_q&#91;i&#93; = r_q&#91;i&#93; * inv_norm_q_scaled</code> |
| <a id="decision-4648fe6f9824"></a><code>gdn_verify_kernel_mtp_inline · inv_norm_q_scaled</code> | <code>cache_idx &gt;= 0 ∧ cutlass.const_expr(ilp_rows == 4) ∧ row_quad ∈ cutlass.range_constexpr(quarter_rows) ∧ v_idx_d &lt; V ∧ i_t ∈ cutlass.range_constexpr(T) ∧ cutlass.const_expr(use_qk_l2norm) → cute.rsqrt(sum_sq_q + 1e-06, fastmath=True) * scale → sum_hq_a = sum_hq_a * inv_norm_q_scaled</code> |
| <a id="decision-84e31b34c629"></a><code>gdn_wide_vec_kernel · inv_norm_q_scaled</code> | <code>cache_idx &gt;= 0 ∧ pass_idx ∈ cutlass.range_constexpr(num_precompute_passes) ∧ i_t_pre &lt; T ∧ cutlass.const_expr(use_qk_l2norm) ∧ cutlass.const_expr(do_q_pass) → cute.rsqrt(sum_q + 1e-06, fastmath=True) * scale → r_q&#91;i&#93; = r_q&#91;i&#93; * inv_norm_q_scaled</code> |
| <a id="decision-de401e36d718"></a><code>gdn_wide_vec_kernel_t1 · inv_norm_q_scaled</code> | <code>cache_idx &gt;= 0 ∧ pass_idx ∈ cutlass.range_constexpr(num_precompute_passes) ∧ i_t_pre &lt; T ∧ cutlass.const_expr(use_qk_l2norm) → cute.rsqrt(sum_q + 1e-06, fastmath=True) * scale → r_q&#91;i&#93; = r_q&#91;i&#93; * inv_norm_q_scaled</code> |
| <a id="decision-df36f84de24f"></a><code>gen_checkpointing_ssu_module · state_scale_type</code> | <code>_dtype_map&#91;state_scale_dtype&#93; if state_scale_dtype is not None else 'void' → state_scale_dtype is not None / _dtype_map&#91;state_scale_dtype&#93; / 'void' / config_str = config_templ.render(state_dtype=_dtype_map&#91;state_dtype&#93;, input_dtype=_dtype_map&#91;input_dtype&#93;, dt_dtype=_dtype_map&#91;dt_</code> |
| <a id="decision-2d11ecd2362f"></a><code>kda_decode · scale</code> | <code>scale is None → K ** (-0.5) → assert scale &gt; 0, f'scale must be positive, got {scale}'</code> |
| <a id="decision-2759eb7f81b3"></a><code>main · dtype_map</code> | <code>{'float16': torch.float16, 'bfloat16': torch.bfloat16} → dtype = dtype_map&#91;args.dtype&#93;</code> |
| <a id="decision-b867a8d8ad39"></a><code>make_spec_decode_inputs · scale</code> | <code>D ** (-0.5) → return (q, k, v, g, beta, cu_seqlens, ssm_state_indices, state_pool, scale, T)</code> |
| <a id="decision-3022e91372d9"></a><code>naive_recurrent_kda · scale</code> | <code>scale is None → K ** (-0.5) → q = q * scale</code> |
| <a id="decision-57f7d72d3037"></a><code>precompute_blockwise_cp_delta_rule_t · num_blocks</code> | <code>(chunk_len + block_size - 1) // block_size → t_HSS = torch.empty((num_blocks, num_heads, block_size, block_size), dtype=t_dtype, device=k.device)</code> |
| <a id="decision-c2b078395d66"></a><code>recurrent_kda · return</code> | <code>_run_recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias, scale=scale, initial_state=initial_state, output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, use_gate_in_kernel=use_gate_in_kernel, lower_bound=lower_bound, cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices, num_spec_tokens=num_spec_tokens, num_accepted_tokens=num_accepted_tokens, output=output)</code> |
| <a id="decision-0825c7d0ed94"></a><code>recurrent_kda_bytes · state_dtype_bytes</code> | <code>2 → state_bytes = (batch_size + state_write_slots) * num_v_heads * head_size * head_size * state_dtype_bytes</code> |
| <a id="decision-43b7ff39f8ab"></a><code>ssd_combined_fwd · state_dtype</code> | <code>initial_states.dtype if initial_states is not None else x.dtype → initial_states is not None / initial_states.dtype / x.dtype / ssd = mamba.SSDCombined(chunk_size=chunk_size, nheads=nheads, headdim=headdim, dstate=dstate, ngroups=ngroups, has_d=D is not None</code> |
| <a id="decision-924c6506d1fd"></a><code>testChunkGatedDeltaRule · scale</code> | <code>head_size ** (-0.5) → reference_output = blockwise_delta_rule(q.float(), k.float(), v.float(), seq_lens, alpha=g, beta=beta, scale_factor=scale, state_d</code> |
| <a id="decision-2112fc30b585"></a><code>test_checkpoint_correctness · scale</code> | <code>1.0 / math.sqrt(head_size) → _test_checkpoint(qkv_factory, dtype, num_q_heads, num_k_heads, num_v_heads, head_size, seq_lens, scale, checkpoint_every_n_tokens,</code> |
| <a id="decision-1e93d799c7a8"></a><code>test_checkpoint_noop · scale</code> | <code>1.0 / math.sqrt(head_size) → chunk_gated_delta_rule(q, k, v, alpha, beta, scale, None, True, cu_seq_lens, True, output=o1, output_state=s1, use_cp=False)</code> |
| <a id="decision-672ce063a567"></a><code>test_checkpointing_philox_rounding_unbiased · scales_rounded</code> | <code>¬(is_quantized) → None → checkpointing_state_update(state_rounded, old_x.clone(), old_B.clone(), old_dt.clone(), old_dA_cumsum.clone(), cache_buf_idx.clone</code> |
| <a id="decision-811c6c27a83f"></a><code>test_checkpointing_ssu_determinism_across_launches · encode_scale</code> | <code>is_quantized → quant_max / amax → state_scale0 = (1.0 / encode_scale).to(torch.float32)</code> |
| <a id="decision-8091d35c6465"></a><code>test_checkpointing_ssu_determinism_across_launches · scale_w</code> | <code>_ ∈ range(5) → state_scale0.clone() if state_scale0 is not None else None → state_scale0 is not None / state_scale0.clone() / None / checkpointing_ssu(state_w, old_x0.clone(), old_B0.clone(), old_dt0.clone(), old_cumAdt0.clone(), cache_buf_idx0.clone(), prev, x=x</code> |
| <a id="decision-9ea303dccd99"></a><code>test_checkpointing_ssu_determinism_across_launches · state_scale0</code> | <code>¬(is_quantized) → None → scale_w = state_scale0.clone() if state_scale0 is not None else None</code> |
| <a id="decision-b9ee68d120ac"></a><code>test_checkpointing_ssu_int8_smoke · state_scale</code> | <code>torch.rand(cache_size, nheads, head_dim, device=device, dtype=torch.float32) * 0.1 + 0.01 → state_scale_before = state_scale.clone()</code> |
| <a id="decision-b43624c08ba1"></a><code>test_checkpointing_ssu_noncontig · quant_max</code> | <code>127.0 if state_dtype == torch.int8 else 448.0 → state_dtype == torch.int8 / 127.0 / 448.0 / state0, state0_scale = _quantize_state(state0_fp32, state_dtype, quant_max)</code> |
| <a id="decision-30cf1947e070"></a><code>test_checkpointing_ssu_noncontig · state0_scale</code> | <code>¬(is_quantized) → None → state_scale_ref = state0_scale.clone() if is_quantized else None</code> |
| <a id="decision-cb085e814ecb"></a><code>test_checkpointing_ssu_noncontig · state_scale_ref</code> | <code>state0_scale.clone() if is_quantized else None → is_quantized / state0_scale.clone() / None / checkpointing_ssu(state_ref, old_x_ref, old_B_ref, old_dt_ref, old_ca_ref, cache_buf_idx.clone(), prev_tokens.clone(), x=x_contig,</code> |
| <a id="decision-1d82b79d764d"></a><code>test_checkpointing_ssu_noncontig · state_scale_test</code> | <code>state0_scale.clone() if is_quantized else None → is_quantized / state0_scale.clone() / None / checkpointing_ssu(state_test, old_x_nc, old_B_nc, old_dt_nc, old_ca_nc, cbi_test, pt_test, x=x_nc, dt=dt_nc, B=B_nc, C=C_nc, out=o</code> |
| <a id="decision-c333cc5a1943"></a><code>test_checkpointing_state_update · state0_scales</code> | <code>¬(is_quantized) → None → test_scales = state0_scales.clone() if is_quantized else None</code> |
| <a id="decision-30283c36971c"></a><code>test_checkpointing_state_update · test_scales</code> | <code>k ∈ range(T + 1) → state0_scales.clone() if is_quantized else None → is_quantized / state0_scales.clone() / None / checkpointing_state_update(test_state, old_x_w, old_B_w, old_dt_w, old_dA_cumsum_w, cache_buf_idx.clone(), prev_tokens, x=x2, dt=d</code> |
| <a id="decision-cf53d148ff5d"></a><code>test_checkpointing_state_update_philox · scales_no_round</code> | <code>state0_scales.clone() if is_quantized else None → is_quantized / state0_scales.clone() / None / checkpointing_state_update(state_no_round, old_x.clone(), old_B.clone(), old_dt.clone(), old_dA_cumsum.clone(), cache_buf_idx.clon</code> |
| <a id="decision-cdf85638f131"></a><code>test_checkpointing_state_update_philox · scales_rounded</code> | <code>state0_scales.clone() if is_quantized else None → is_quantized / state0_scales.clone() / None / checkpointing_state_update(state_rounded, old_x.clone(), old_B.clone(), old_dt.clone(), old_dA_cumsum.clone(), cache_buf_idx.clone</code> |
| <a id="decision-b87ca7744604"></a><code>test_checkpointing_state_update_philox · state0_scales</code> | <code>¬(is_quantized) → None → scales_no_round = state0_scales.clone() if is_quantized else None</code> |
| <a id="decision-be9ac265e368"></a><code>test_chunked_prefill · scale</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / _test_chunked_prefill(qkv_factory, dtype, num_q_heads, num_k_heads, num_v_heads, head_size, block_size, seq_lens1, seq_lens2, scal</code> |
| <a id="decision-1fc1aa26da8c"></a><code>test_cp_delta_rule_kernel_chain_long_small_bh_matches_non_cp_prefill · scale</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / our_o, our_state = _run_cp_kernel_chain(q, k, v, alpha, beta, cu_seqlens, total_seqlen, max_seqlen, cp_chunk_len, scale)</code> |
| <a id="decision-69c232de7499"></a><code>test_cp_delta_rule_public_wrapper_matches_non_cp_prefill · scale</code> | <code>1.0 → our_o, our_state = chunk_gated_delta_rule(q, k, v, alpha, beta, scale, None, True, cu_seqlens, True, use_cp=True)</code> |
| <a id="decision-ae2a989dc025"></a><code>test_decode_kernel_basic_nontranspose · scale_val</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / _test_decode_kernel_nontranspose(dtype, batch_size, num_q_heads, num_k_heads, num_v_heads, head_size, scale_val, alpha, beta, seed</code> |
| <a id="decision-ce311acacff4"></a><code>test_decode_kernel_basic_pretranspose · scale_val</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / _test_decode_kernel_pretranspose(dtype, batch_size, num_q_heads, num_k_heads, num_v_heads, head_size, scale_val, alpha, beta, seed</code> |
| <a id="decision-b355cb8dfc8a"></a><code>test_decode_nontranspose_packed_qkv · scale</code> | <code>1.0 / math.sqrt(D) → kw = dict(A_log=A_log, a=a, dt_bias=dt_bias, b=b, scale=scale, use_qk_l2norm=True)</code> |
| <a id="decision-53b80da01aca"></a><code>test_decode_pretranspose_packed_qkv · scale</code> | <code>1.0 / math.sqrt(D) → kw = dict(A_log=A_log, a=a, dt_bias=dt_bias, b=b, scale=scale, use_qk_l2norm=True)</code> |
| <a id="decision-6722d5b280ea"></a><code>test_gdn_decode_bf16_state_kernel · scale_val</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / _test_gdn_decode_bf16_state_kernel(dtype, batch_size, num_q_heads, num_k_heads, num_v_heads, head_size, seq_len, scale_val, alpha,</code> |
| <a id="decision-a1a34b85be7f"></a><code>test_gdn_decode_bf16_state_mtp_kernel · scale_val</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / _test_gdn_decode_bf16_state_mtp_kernel(dtype, batch_size, num_q_heads, num_k_heads, num_v_heads, head_size, seq_len, scale_val, ca</code> |
| <a id="decision-1f98332f1cb3"></a><code>test_gdn_decode_bf16_state_mtp_pool_larger_than_batch · scale</code> | <code>1.0 / math.sqrt(K) → out_under_test = gdn_decode_bf16_state_mtp(A_log=A_log, a=a, dt_bias=dt_bias, q=q, k=k, v=v, b=b_t, initial_state_source=pool_unde</code> |
| <a id="decision-e749718139ae"></a><code>test_gdn_decode_bf16_state_mtp_split_pool · scale</code> | <code>1.0 / math.sqrt(K) → out_single = gdn_decode_bf16_state_mtp(A_log=A_log, a=a, dt_bias=dt_bias, q=q, k=k, v=v, b=b_t, initial_state_source=pool_single,</code> |
| <a id="decision-7875c6351fd7"></a><code>test_gdn_decode_bf16_state_t1_kernel · scale_val</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / _test_gdn_decode_bf16_state_t1_kernel(dtype, batch_size, num_q_heads, num_k_heads, num_v_heads, head_size, scale_val, alpha, beta,</code> |
| <a id="decision-be7d5d00f44b"></a><code>test_gdn_decode_bf16_state_wide_vec_mtp_kernel · scale_val</code> | <code>1.0 / math.sqrt(head_size) → _test_gdn_decode_bf16_state_mtp_kernel(dtype, batch_size, num_q_heads, num_k_heads, num_v_heads, head_size, seq_len, scale_val, ca</code> |
| <a id="decision-ae72be209924"></a><code>test_kda_decode_dense · scale</code> | <code>K ** (-0.5) → o_ref, state_ref = torch_kda_decode_ref(q.float(), k.float(), v.float(), a, b.float(), A_log, dt_bias, state.clone(), scale)</code> |
| <a id="decision-338439b506e5"></a><code>test_kda_decode_large_v · scale</code> | <code>K ** (-0.5) → o_ref, state_ref = torch_kda_decode_ref(q.float(), k.float(), v.float(), a, b.float(), A_log, dt_bias, state.clone(), scale)</code> |
| <a id="decision-30ecb63bedf2"></a><code>test_kda_decode_layout_defaults_to_vk · scale</code> | <code>K ** (-0.5) → o_ref, state_ref = torch_kda_decode_ref(q.float(), k.float(), v.float(), a, b.float(), A_log, dt_bias, state_vk.clone(), scale)</code> |
| <a id="decision-7fcbdadce432"></a><code>test_kda_decode_layout_mismatch_raises · scale</code> | <code>K ** (-0.5) → fused_sigmoid_gating_delta_rule_update(A_log=A_log, a=a.reshape(N, 1, -1).to(torch.bfloat16), dt_bias=dt_bias, softplus_beta=1.0,</code> |
| <a id="decision-6e625f7ed2b6"></a><code>test_kda_decode_varlen · scale</code> | <code>K ** (-0.5) → o_ref, state_ref = torch_kda_decode_ref(q.float(), k.float(), v.float(), a, b.float(), A_log, dt_bias, state.clone(), scale)</code> |
| <a id="decision-c56736ad5350"></a><code>test_kda_decode_zero_state · scale</code> | <code>K ** (-0.5) → o_ref, state_ref = torch_kda_decode_ref(q.float(), k.float(), v.float(), a, b.float(), A_log, dt_bias, state.clone(), scale)</code> |
| <a id="decision-3abde5a1da5b"></a><code>test_mtp_fp32_state_with_cache_and_state_update · scale_val</code> | <code>1.0 / math.sqrt(128) → _test_verify_kernel_mtp(dtype=dtype, batch_size=batch_size, num_q_heads=16, num_k_heads=16, num_v_heads=32, head_size=128, seq_len</code> |
| <a id="decision-3c205d9fc384"></a><code>test_mtp_packed_qkv · scale</code> | <code>1.0 / math.sqrt(D) → kw = dict(A_log=A_log, a=a, dt_bias=dt_bias, b=b, initial_state_indices=idx, scale=scale, disable_state_update=True, use_qk_l2norm</code> |
| <a id="decision-a08ccc45999b"></a><code>test_non_compact_state_stride · padded_stride</code> | <code>compact_stride + PADDING → backing = torch.zeros(B * padded_stride, dtype=dtype, device=device)</code> |
| <a id="decision-e6bcc6a387e4"></a><code>test_non_compact_state_stride · scale</code> | <code>1.0 / D ** 0.5 → out_nc, _ = recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=state_noncompact, cu_seqlens=cu_seqlens, ssm_s</code> |
| <a id="decision-1b47f07b5e0f"></a><code>test_non_contiguous_gate_stride · batch_stride</code> | <code>1 * total_proj_dim → backing = torch.zeros(B * batch_stride + EXTRA, dtype=dtype, device=device)</code> |
| <a id="decision-f75a7d11058e"></a><code>test_non_contiguous_gate_stride · batch_stride_cu</code> | <code>B * total_proj_dim → backing_cu = torch.zeros(batch_stride_cu + EXTRA, dtype=dtype, device=device)</code> |
| <a id="decision-352d6b1ca92b"></a><code>test_non_contiguous_gate_stride · scale</code> | <code>1.0 / D ** 0.5 → out_nc, _ = recurrent_kda(q=q, k=k, v=v, g=g_noncontiguous, beta=beta, scale=scale, initial_state=state_nc)</code> |
| <a id="decision-a7d9ee256287"></a><code>test_prefill_kernel_basic · scale</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / _test_prefill_kernel(qkv_factory, dtype, num_q_heads, num_k_heads, num_v_heads, head_size, block_size, seq_lens, scale, alpha, bet</code> |
| <a id="decision-61c7099bb58b"></a><code>test_prefill_kernel_nonfull · scale</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / _test_prefill_kernel(qkv_factory, dtype, num_q_heads, num_k_heads, num_v_heads, head_size, block_size, seq_lens, scale, alpha, bet</code> |
| <a id="decision-68752e072f76"></a><code>test_prefill_kernel_state_dtype · scale</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / _test_prefill_kernel_state_dtype(qkv_factory, dtype, state_dtype, num_q_heads, num_k_heads, num_v_heads, head_size, seq_lens, scal</code> |
| <a id="decision-22df7acf2b8d"></a><code>test_pretranspose_api_uses_gdn_decode_bf16_state · scale</code> | <code>1.0 / math.sqrt(head_size) → out_api, state_api = gated_delta_rule_decode_pretranspose(q=q, k=k, v=v, state=state_api, A_log=A_log, a=a, dt_bias=dt_bias, b=b_t</code> |
| <a id="decision-89944873d13b"></a><code>test_spec_decode_all_padded · scale</code> | <code>D ** (-0.5) → tri_out, _ = recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=state_pool, cu_seqlens=cu_seqlens, ssm_state_</code> |
| <a id="decision-e8d8ebe88b5d"></a><code>test_spec_decode_batched_auto_ssi · scale</code> | <code>D ** (-0.5) → tri_out, final_state = recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=tri_state_pool, output_final_state=</code> |
| <a id="decision-c75ee71f45f8"></a><code>test_spec_decode_batched_vs_cuseqlens · scale</code> | <code>D ** (-0.5) → out_csl, _ = recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=state_pool_csl, cu_seqlens=cu_seqlens, ssm_st</code> |
| <a id="decision-0e638004b6fa"></a><code>test_spec_decode_nat_with_padding · scale</code> | <code>D ** (-0.5) → ref_out, ref_states = spec_decode_naive_reference(q, k, v, g, beta, ssm_active, state_pool, scale, N_active, T, H, HV, num_accepte</code> |
| <a id="decision-aa02f8148a8e"></a><code>test_spec_decode_non_compact_state · padded_stride</code> | <code>compact_stride + PADDING → backing = torch.zeros(n_slots * padded_stride, dtype=dtype, device=device)</code> |
| <a id="decision-0f9acc8f829b"></a><code>test_spec_decode_padded_cuda_graph · scale</code> | <code>D ** (-0.5) → ref_out_active, ref_states = spec_decode_naive_reference(q, k, v, g, beta, ssm_active, state_pool, scale, N_active, T, H, HV)</code> |
| <a id="decision-55e9f58855ed"></a><code>test_standard_decode_state_indices_update_pool · scale</code> | <code>D ** (-0.5) → ref_out, ref_state = recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=compact_state, output_final_state=Tru</code> |
| <a id="decision-a4e84f76c34c"></a><code>test_t1_cu_seqlens_all_padded · scale</code> | <code>D ** (-0.5) → out_a, _ = recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, scale=scale, initial_state=None, cu_seqlens=cu_seqlens, ssm_state_indices=</code> |
| <a id="decision-f3c68050752b"></a><code>test_verify_kernel_mtp · scale_val</code> | <code>1.0 / math.sqrt(head_size) if scale == 'auto' else scale → scale == 'auto' / 1.0 / math.sqrt(head_size) / scale / _test_verify_kernel_mtp(dtype, batch_size, num_q_heads, num_k_heads, num_v_heads, head_size, seq_len, scale_val, alpha, beta, cach</code> |
| <a id="decision-1b2d51c9808c"></a><code>test_vllm_padded_cuda_graph · scale</code> | <code>1.0 / D ** 0.5 → tri_out, _ = recurrent_kda(q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias, scale=scale, initial_state=state_pool, out</code> |
| <a id="decision-6041f2e439f8"></a><code>triton_philox · BLOCK_SIZE</code> | <code>1024 → grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE,)</code> |
| <a id="decision-db1a234e55f8"></a><code>triton_stochastic_round · BLOCK_SIZE</code> | <code>1024 → grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)</code> |
| <a id="decision-85b4af45038f"></a><code>triton_stochastic_round_e4m3 · BLOCK_SIZE</code> | <code>1024 → grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)</code> |

固定源码示例。[test_checkpointing_ssu.py L1178](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L1178) · [test_checkpointing_ssu.py L2910](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L2910)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-22e5603aaed8"></a><code>_test_gdn_decode_bf16_state_kernel · kernel_fn</code> | <code>gdn_decode_bf16_state if seq_len == 1 else gdn_decode_bf16_state_mtp → seq_len == 1 / gdn_decode_bf16_state / gdn_decode_bf16_state_mtp / our_o = kernel_fn(A_log=A_log, a=a, dt_bias=dt_bias, softplus_beta=1.0, softplus_threshold=20.0, q=q, k=k, v=v, b=b_tensor, initia</code> |
| <a id="decision-3d1c8303cfb4"></a><code>test_cp_delta_rule_mn_precompute · block_size</code> | <code>64 → t_start = chunk_bound_host(seq_idx, seq_start, block_size)</code> |
| <a id="decision-515602625104"></a><code>test_pretranspose_api_uses_gdn_decode_bf16_state · kernel_fn</code> | <code>gdn_decode_bf16_state if seq_len == 1 else gdn_decode_bf16_state_mtp → seq_len == 1 / gdn_decode_bf16_state / gdn_decode_bf16_state_mtp / out_direct = kernel_fn(A_log=A_log, a=a, dt_bias=dt_bias, softplus_beta=1.0, softplus_threshold=20.0, q=q, k=k, v=v, b=b_tensor, i</code> |

固定源码示例。[test_decode_delta_rule.py L1720](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L1720) · [test_decode_delta_rule.py L1721](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/gdn/test_decode_delta_rule.py#L1721)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-433f2e414b42"></a><code>GDNTileSchedulerParams.__init__ · self.total_tiles</code> | <code>total_tiles is None → num_seqs * self.num_o_heads</code> |
| <a id="decision-63158beabca4"></a><code>KDAChunkwise.__call__ · self.epi_tile</code> | <code>(self.vp_mma_tiler&#91;0&#93;, self.vp_mma_tiler&#91;1&#93;) → o_smem_layout_staged = sm100_utils.make_smem_layout_epi(self.o_dtype, self.o_layout, self.epi_tile, self.acc_stage)</code> |
| <a id="decision-6eadd024b99f"></a><code>state_layout == &lt;literal&gt;</code> | <code>state_layout == 'nontranspose' → backend == 'flashinfer'；return gated_delta_rule_decode(q, k, v, state, A_log, a, dt_bias, b, scale, output, use_qk_l2norm)&#91;0&#93;</code> <br> <code>state_layout == 'nontranspose' → ¬(backend == 'flashinfer') ∧ backend == 'triton'；return triton_gdn_decode(q, k, v, state, A_log, a, dt_bias, b, scale, output, use_qk_l2norm)&#91;0&#93;</code> |
| <a id="decision-f3a4f833179a"></a><code>test_cp_delta_rule_e2e · scale</code> | <code>1.0 → cp_delta_rule_dsl_sm90(our_o, our_state, q, k, v, alpha, beta, cu_seqlens, scale, max_seqlen=max(seq_lens))</code> |
| <a id="decision-f05f03c851f0"></a><code>test_cp_delta_rule_e2e_with_initial_state · scale</code> | <code>1.0 → cp_delta_rule_dsl_sm90(our_o, our_state, q, k, v, alpha, beta, cu_seqlens, scale, initial_state=initial_state, max_seqlen=max(seq_</code> |
| <a id="decision-978cac2980e4"></a><code>test_cp_delta_rule_prefill_varlen_matches_non_cp_prefill · scale</code> | <code>1.0 → cp_delta_rule_prefill_dsl_sm90(our_o, our_state, q, k, v, t, fixed_state, alpha, scale, cu_seqlens, total_seqlen, cp_chunk_len=cp_</code> |
| <a id="decision-d38217f94a85"></a><code>test_cp_delta_rule_prefill_varlen_matches_non_cp_prefill_unequal_heads · scale</code> | <code>1.0 → cp_delta_rule_prefill_dsl_sm90(our_o, our_state, q, k, v, t, fixed_state, alpha, scale, cu_seqlens, total_seqlen, cp_chunk_len=cp_</code> |

固定源码示例。[gdn.py L602](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/routines/gdn.py#L602) · [gdn.py L647](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/routines/gdn.py#L647)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4e688b917bd7"></a><code>&lt;module&gt; · NUM_STAGES</code> | <code>1</code> <br> <code>2</code> |
| <a id="decision-417bef64229d"></a><code>&lt;module&gt; · NUM_STAGES_NT</code> | <code>2</code> |
| <a id="decision-58a3c9e83e13"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.a_stage</code> | <code>2</code> |
| <a id="decision-60f05bc21522"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.cluster_shape_mnk</code> | <code>(1, 1, 1)</code> |
| <a id="decision-39971d0da98f"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.kloop_stage</code> | <code>1</code> |
| <a id="decision-d81b1905b3f7"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.mma_stage</code> | <code>1</code> |
| <a id="decision-525375d7fbb6"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.vloop_stage</code> | <code>2</code> |
| <a id="decision-f6c27d5f1e6e"></a><code>ChunkKdaBwdWyDqkgFused.kernel · mma_vloop_phase</code> | <code>¬(warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids) ∧ ¬(warp_idx == self.load_warp_id) ∧ warp_idx == self.mma_warp_id → 0 → mbarrier_wait(bar_mma_done_vloop_ptr + 0, mma_vloop_phase)</code> |
| <a id="decision-5407cf323efb"></a><code>ChunkKdaBwdWyDqkgFused.kernel · num_cuda_warps_total</code> | <code>len(self.cuda_warp_ids) + len(self.cuda2_warp_ids) → mbarrier_init(bar_mma_cuda_h_ptr + i, num_cuda_warps_total * 32 + 1)</code> |
| <a id="decision-a114cf14f7f3"></a><code>ChunkKdaBwdWyDqkgFused.kernel · vloop_stage_idx</code> | <code>warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids → 0 → mbarrier_wait(bar_tma_h_ptr + vloop_stage_idx, vloop_phase)</code> <br> <code>¬(warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids) ∧ warp_idx == self.load_warp_id → 0 → mbarrier_wait(bar_mma_cuda_h_ptr + vloop_stage_idx, vloop_phase)</code> |
| <a id="decision-bdec8ed99676"></a><code>ChunkKdaBwdWyDqkgFused.kernel · vloop_stage_idx</code> | <code>¬(warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids) ∧ ¬(warp_idx == self.load_warp_id) ∧ warp_idx == self.mma_warp_id → 0 → mbarrier_wait(bar_tma_h_ptr + vloop_stage_idx, vloop_phase)</code> |
| <a id="decision-45e2023cb89d"></a><code>GatedDeltaNetChunkedKernel.__init__ · self.cluster_shape_mnk</code> | <code>(1, 1, 1)</code> |
| <a id="decision-557accc3173c"></a><code>KDAChunkwise.__init__ · self.cluster_shape_mnk</code> | <code>(1, 1, 1)</code> |
| <a id="decision-b0e1a544569a"></a><code>KDAChunkwise.__init__ · self.cuda_core_subchunk_threads</code> | <code>self.threads_per_warp * len(self.cuda_subchunk_warp_ids) → self.cuda_subchunk_wg_sync_barrier = pipeline.NamedBarrier(barrier_id=5, num_threads=self.cuda_core_subchunk_threads)</code> |
| <a id="decision-712267a07216"></a><code>KDAChunkwise.__init__ · self.cuda_core_threads</code> | <code>self.threads_per_warp * len(self.cuda_warp_ids) → self.cuda_wg_sync_barrier = pipeline.NamedBarrier(barrier_id=3, num_threads=self.cuda_core_threads)</code> |
| <a id="decision-1b7a18dd5881"></a><code>KDAChunkwise.__init__ · self.mv_acc_stage</code> | <code>1</code> |
| <a id="decision-3c7e89c1acea"></a><code>KDAChunkwise._setup_attributes · self.acc_stage</code> | <code>2</code> |
| <a id="decision-0928daecec82"></a><code>KDAChunkwise._setup_attributes · self.beta_stage</code> | <code>1</code> |
| <a id="decision-eb12f444d7c0"></a><code>KDAChunkwise._setup_attributes · self.epi_stage</code> | <code>2</code> |
| <a id="decision-d5293795bf23"></a><code>KDAChunkwise._setup_attributes · self.g_stage</code> | <code>2</code> |
| <a id="decision-551861adc7b1"></a><code>KDAChunkwise._setup_attributes · self.k_stage</code> | <code>2</code> |
| <a id="decision-30a11be0b776"></a><code>KDAChunkwise._setup_attributes · self.ks_stage</code> | <code>1</code> |
| <a id="decision-7bd01e5750db"></a><code>KDAChunkwise._setup_attributes · self.o_inter_stage</code> | <code>1</code> |
| <a id="decision-3d8e350f5d76"></a><code>KDAChunkwise._setup_attributes · self.o_intra_stage</code> | <code>2</code> |
| <a id="decision-14391cf03bf6"></a><code>KDAChunkwise._setup_attributes · self.o_stage</code> | <code>2</code> |
| <a id="decision-52da0ad01696"></a><code>KDAChunkwise._setup_attributes · self.q_k_scaled_stage</code> | <code>1</code> |
| <a id="decision-b909e7905c41"></a><code>KDAChunkwise._setup_attributes · self.q_stage</code> | <code>2</code> |
| <a id="decision-d2a3803a837f"></a><code>KDAChunkwise._setup_attributes · self.v_stage</code> | <code>1</code> |
| <a id="decision-fc4e4fed7847"></a><code>_define_kernels.kda_kernel_large_batch · stage</code> | <code>pool_idx &gt;= 0 → 0 → sData&#91;k_load, v_load, stage&#93; = h_val</code> |
| <a id="decision-f151c2fa4b8c"></a><code>_define_kernels.kda_kernel_small_batch · stage</code> | <code>pool_idx &gt;= 0 ∧ hv_offset ∈ range(num_hv_iters) ∧ v_tile_offset ∈ range(num_v_tiles_per_block) → v_tile_offset % NUM_STAGES → sData&#91;k_load, v_load, stage&#93; = h_val</code> |
| <a id="decision-4a14e09f65c0"></a><code>gdn_decode_kernel_big_batch_nontranspose · next_stage</code> | <code>pool_idx &gt;= 0 ∧ v_tile ∈ range(num_v_tiles) ∧ next_v_tile &lt; num_v_tiles → next_v_tile % NUM_STAGES_NT → sData_next = sData&#91;None, None, next_stage&#93;</code> |
| <a id="decision-b9ac970f3362"></a><code>gdn_decode_kernel_big_batch_nontranspose · stage</code> | <code>pool_idx &gt;= 0 ∧ v_tile ∈ range(num_v_tiles) → v_tile % NUM_STAGES_NT → h_val = sData&#91;k_idx, v_idx, stage&#93; * r_g</code> <br> <code>pool_idx &gt;= 0 ∧ v_tile ∈ range(prefetch_count) → v_tile % NUM_STAGES_NT → sData_stage = sData&#91;None, None, stage&#93;</code> |
| <a id="decision-516ac48972b2"></a><code>gdn_decode_kernel_big_batch_pretranspose · next_stage</code> | <code>pool_idx &gt;= 0 ∧ v_tiles ∈ range(num_v_tiles) ∧ next_v_tiles &lt; num_v_tiles → next_v_tiles % NUM_STAGES → sData_next = sData&#91;None, None, next_stage&#93;</code> |
| <a id="decision-8ad9203dce51"></a><code>gdn_decode_kernel_big_batch_pretranspose · stage</code> | <code>pool_idx &gt;= 0 ∧ v_tiles ∈ range(num_v_tiles) → v_tiles % NUM_STAGES → sData_tile = cute.local_tile(sData, (1, vec_size, 1), (row + row_offset, lane_id, stage))</code> <br> <code>pool_idx &gt;= 0 ∧ v_tiles ∈ range(prefetch_count) → v_tiles % NUM_STAGES → sData_stage = sData&#91;None, None, stage&#93;</code> |
| <a id="decision-300606634be4"></a><code>gdn_decode_kernel_small_batch_nontranspose · next_stage</code> | <code>pool_idx &gt;= 0 ∧ v_tile_offset ∈ range(num_v_tiles_per_block) ∧ next_v_tile_offset &lt; num_v_tiles_per_block → next_v_tile_offset % NUM_STAGES_NT → sData_next = sData&#91;None, None, next_stage&#93;</code> |
| <a id="decision-501ddbdc67fd"></a><code>gdn_decode_kernel_small_batch_nontranspose · stage</code> | <code>pool_idx &gt;= 0 ∧ v_tile_offset ∈ range(num_v_tiles_per_block) → v_tile_offset % NUM_STAGES_NT → h_val = sData&#91;k_idx, v_idx, stage&#93; * r_g</code> <br> <code>pool_idx &gt;= 0 ∧ v_tile_offset ∈ range(prefetch_count) → v_tile_offset % NUM_STAGES_NT → sData_stage = sData&#91;None, None, stage&#93;</code> |
| <a id="decision-a71708f7f872"></a><code>gdn_decode_kernel_small_batch_pretranspose · next_stage</code> | <code>pool_idx &gt;= 0 ∧ v_tiles ∈ range(start_v_tiles, end_v_tiles) ∧ next_v_tiles &lt; end_v_tiles → (next_v_tiles - start_v_tiles) % NUM_STAGES → sData_next = sData&#91;None, None, next_stage&#93;</code> |
| <a id="decision-1ba3d98a2e24"></a><code>gdn_decode_kernel_small_batch_pretranspose · stage</code> | <code>pool_idx &gt;= 0 ∧ v_tiles ∈ range(start_v_tiles, end_v_tiles) → (v_tiles - start_v_tiles) % NUM_STAGES → sData_tile = cute.local_tile(sData, (1, vec_size, 1), (row + row_offset, lane_id, stage))</code> <br> <code>pool_idx &gt;= 0 ∧ v_tiles ∈ range(start_v_tiles, start_v_tiles + prefetch_count) → (v_tiles - start_v_tiles) % NUM_STAGES → sData_stage = sData&#91;None, None, stage&#93;</code> |
| <a id="decision-5988916bb178"></a><code>kda_decode · (a_kernel, b_kernel)</code> | <code>(a, b) → compiled_kernel(cu_seqlens_to_use, q, k, v, a_kernel, b_kernel, A_log, dt_bias, h0_source, initial_state_indices, o, stream)</code> |

固定源码示例。[gated_delta_net_chunked.py L259](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/blackwell/gated_delta_net_chunked.py#L259) · [gdn_decode_nontranspose.py L124](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/gdn_decode_nontranspose.py#L124)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d4d8b8ea6685"></a><code>&lt;module&gt; · MAX_NUM_BLOCKS_PER_STATE_SMALL</code> | <code>8</code> |
| <a id="decision-63fc316e4990"></a><code>&lt;module&gt; · N4_NUM_BLOCKS_PER_STATE_SMALL</code> | <code>4</code> |
| <a id="decision-0b84e7c565b4"></a><code>&lt;module&gt; · NUM_BLOCKS_PER_STATE</code> | <code>8</code> |
| <a id="decision-b628762385c0"></a><code>&lt;module&gt; · NUM_BLOCKS_PER_STATE_SMALL</code> | <code>1</code> |
| <a id="decision-420ccebbf2de"></a><code>&lt;module&gt; · NUM_BLOCKS_PER_STATE_SMALL_NT</code> | <code>8</code> |
| <a id="decision-63e6348a9058"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.num_regs_cuda</code> | <code>208</code> |
| <a id="decision-5e104bf6ea5a"></a><code>GatedDeltaNetChunkedKernel · num_tensormaps</code> | <code>4</code> |
| <a id="decision-c11b07f49c50"></a><code>KDAChunkwise.compute_diagonal_inverse_8x8 · actual_block_base</code> | <code>block_id % 4 * 8 → target_lane = actual_block_base + src_row</code> |
| <a id="decision-4eac5754da9a"></a><code>_get_compiled_kernel · kernel_func</code> | <code>¬(use_small_batch) → run_large_varlen if is_varlen_decode else run_large → is_varlen_decode / run_large_varlen / run_large / compiled_kernel = cute.compile(kernel_func, cu_seqlens_tensor, q_tensor, k_tensor, v_tensor, a_tensor, b_tensor, A_log_tensor, dt_</code> |
| <a id="decision-06431d362d50"></a><code>_run_checkpointing_ssu_case · kernel_kwargs</code> | <code>k ∈ range(T + 1) → {} → kernel_kwargs&#91;'d_split'&#93; = d_split</code> |
| <a id="decision-5a66cb5cfb41"></a><code>bench_recurrent_kda · kernel_tb_per_sec</code> | <code>bytes_accessed / kernel_median_ms / 1000000000.0 if kernel_median_ms &gt; 0 else 0 → kernel_median_ms &gt; 0 / bytes_accessed / kernel_median_ms / 1000000000.0 / 0 / return {'batch_size': batch_size, 'seq_len': seq_len, 'mode': 'decode' if T == 1 else 'spec', 'kernel_median_us': kernel_median_ms</code> |
| <a id="decision-2cdd37853e29"></a><code>bench_recurrent_kda · kernel_tflops</code> | <code>flops / kernel_median_ms / 1000000000.0 if kernel_median_ms &gt; 0 else 0 → kernel_median_ms &gt; 0 / flops / kernel_median_ms / 1000000000.0 / 0 / return {'batch_size': batch_size, 'seq_len': seq_len, 'mode': 'decode' if T == 1 else 'spec', 'kernel_median_us': kernel_median_ms</code> |
| <a id="decision-3235fd6ffadb"></a><code>chunk_kda_bwd_intra(q,k,g,beta,dAqk,dAkk,dq,dk,db,dg,cu_seqlens,chunk_indices,chunk_size,safe_gate)</code> | <code>chunk_kda_bwd_intra(q: torch.Tensor, k: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, dAqk: torch.Tensor, dAkk: torch.Tensor, dq: torch.Tensor, dk: torch.Tensor, db: torch.Tensor, dg: torch.Tensor, cu_seqlens: torch.IntTensor &#124; None=None, chunk_indices: torch.IntTensor &#124; None=None, chunk_size: int=64, safe_gate: bool=False) → (dq, dk, db, dg)</code> |
| <a id="decision-68533951d2aa"></a><code>flashinfer_api(func)</code> | <code>flashinfer_api(func=None, *, trace=None) → func；若 func is None 则 lambda f: f</code> |
| <a id="decision-c0c31765ffaf"></a><code>gen_seq_chunk_cumsum_module · return</code> | <code>gen_jit_spec('mamba_seq_chunk_cumsum', &#91;jit_env.FLASHINFER_CSRC_DIR / 'seq_chunk_cumsum.cu', jit_env.FLASHINFER_CSRC_DIR / 'seq_chunk_cumsum_jit_binding.cu'&#93;)</code> |
| <a id="decision-5cf3232c78e9"></a><code>recurrent_kda_flops(batch_size,num_q_heads,_num_k_heads,num_v_heads,head_size,seq_len)</code> | <code>recurrent_kda_flops(batch_size: int, num_q_heads: int, _num_k_heads: int, num_v_heads: int, head_size: int, seq_len: int=1) → total_flops</code> |
| <a id="decision-93d66b1951b1"></a><code>run_kda_benchmarks · return</code> | <code>(fixed_res, varlen_res)</code> |
| <a id="decision-fb4f7a7ed272"></a><code>run_kda_benchmarks(heads,hv)</code> | <code>run_kda_benchmarks(heads=None, hv=None) → (fixed_res, varlen_res)</code> |
| <a id="decision-afced225e775"></a><code>run_kda_fused_fwd_benchmarks · return</code> | <code>(fixed_res, varlen_res)</code> |
| <a id="decision-1b1f2eb8d3d2"></a><code>run_kda_fused_fwd_benchmarks(has_init_state,heads,hv)</code> | <code>run_kda_fused_fwd_benchmarks(has_init_state: bool=False, heads=None, hv=None) → (fixed_res, varlen_res)</code> |

固定源码示例。[bench_recurrent_kda.py L212](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_recurrent_kda.py#L212) · [bench_recurrent_kda.py L213-L215](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_recurrent_kda.py#L213-L215)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-0261199b4b55"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.threads_per_cta</code> | <code>self.threads_per_warp * 12 → self.tmem_dealloc_sync_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)</code> |
| <a id="decision-0da6c34f96c9"></a><code>ChunkKdaBwdWyDqkgFused.kernel · a_stage_idx</code> | <code>¬(warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids) ∧ ¬(warp_idx == self.load_warp_id) ∧ warp_idx == self.mma_warp_id → 0 → sA_raw_ptr = cute.make_ptr(self.io_dtype, sA_ptr_base + a_stage_idx * A_bytes_per_stage, cute.AddressSpace.smem)</code> |
| <a id="decision-5460cc274de7"></a><code>GatedDeltaNetChunkedKernel.__init__ · self.threads_per_warp</code> | <code>32 → self.tmem_alloc_barrier = pipeline.NamedBarrier(barrier_id=1, num_threads=self.threads_per_warp * len((self.mma_warp_id, *self.com</code> |
| <a id="decision-cfd01d6c4c8c"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.smem_ainv_stages</code> | <code>1</code> |
| <a id="decision-2a9c9244d7bd"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.smem_beta_stages</code> | <code>1</code> |
| <a id="decision-1c67f873916b"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.smem_gate_stages</code> | <code>1</code> |
| <a id="decision-7e4d355e2810"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.smem_group_order_stages</code> | <code>1</code> |
| <a id="decision-92848ff912b0"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.smem_k_stages</code> | <code>2</code> |
| <a id="decision-f0aea3a02333"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.smem_o_stages</code> | <code>1</code> |
| <a id="decision-884bd83b45e4"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.smem_q_stages</code> | <code>1</code> |
| <a id="decision-9dcd0e85af3d"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.smem_qk_stages</code> | <code>1</code> |
| <a id="decision-d6b0118c514e"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.smem_v_stages</code> | <code>1</code> |
| <a id="decision-92254fc1da22"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.tmem_q_state_acc_stages</code> | <code>1 → self.tmem_state_inp_offset = self.tmem_q_state_offset + self.tmem_q_state_acc_stages * 64</code> |
| <a id="decision-972f143b404f"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.tmem_shared_acc_stages</code> | <code>2 → self.tmem_shared_inp_offset = self.tmem_shared_acc_offset + self.tmem_shared_acc_stages * 64</code> |
| <a id="decision-3f69bf88224e"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.tmem_shared_inp_stages</code> | <code>2</code> |
| <a id="decision-f201b349b1ca"></a><code>GatedDeltaNetChunkedKernel._setup_attributes · self.tmem_state_inp_stages</code> | <code>1 → self.tmem_shared_acc_offset = self.tmem_state_inp_offset + self.tmem_state_inp_stages * 64</code> |
| <a id="decision-ff056a5e3002"></a><code>KDAChunkwise.__init__ · self.threads_per_cta</code> | <code>self.threads_per_warp * len((*self.cuda_warp_ids, *self.cuda_subchunk_warp_ids, self.mma_warp_id, self.load_warp_id, self.epilogue_warp_id, self.load_beta_warp_id)) → self.tmem_dealloc_sync_barrier = pipeline.NamedBarrier(barrier_id=2, num_threads=self.threads_per_cta)</code> |
| <a id="decision-3628673a86ea"></a><code>gdn_verify_kernel_mtp · v_tile_base</code> | <code>cache_idx &gt;= 0 ∧ cutlass.const_expr(use_smem_v) → i_v * tile_v → v_global = v_tile_base + tidx</code> |
| <a id="decision-c2566271ff88"></a><code>gdn_verify_kernel_mtp · v_tile_start</code> | <code>cache_idx &gt;= 0 ∧ warp_idx == 0 ∧ i_t ∈ cutlass.range_constexpr(T) ∧ cutlass.const_expr(use_smem_v) → i_v * tile_v → v_global_idx = v_tile_start + tidx</code> <br> <code>cache_idx &gt;= 0 ∧ ¬(warp_idx == 0) ∧ cutlass.const_expr(use_smem_v) ∧ i_t ∈ cutlass.range_constexpr(T) → i_v * tile_v → v_global_idx = v_tile_start + tidx</code> |
| <a id="decision-1fdd794f1b00"></a><code>gdn_verify_kernel_mtp_inline · v_tile_base</code> | <code>cache_idx &gt;= 0 ∧ cutlass.const_expr(use_smem_v) → i_v * tile_v → v_global = v_tile_base + tidx</code> |
| <a id="decision-6f598b8d0c14"></a><code>gdn_verify_kernel_mtp_inline · v_tile_start</code> | <code>cache_idx &gt;= 0 ∧ cutlass.const_expr(use_smem_v) ∧ i_t ∈ cutlass.range_constexpr(T) → i_v * tile_v → v_global_idx = v_tile_start + tidx</code> |
| <a id="decision-4b9873bafe42"></a><code>normalize_and_store_qk_to_smem · q_scale_factor</code> | <code>USE_QK_L2NORM == 1 → q_norm * scale → q_sh&#91;lane_idx + i * 32&#93; = q_reg&#91;i&#93; * q_scale_factor</code> |

固定源码示例。[gated_delta_net_chunked.py L264](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/blackwell/gated_delta_net_chunked.py#L264) · [gated_delta_net_chunked.py L273](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/blackwell/gated_delta_net_chunked.py#L273)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-0c8ba5d07b56"></a><code>&lt;module&gt; · ENABLE_MMA_WARP_PRINT</code> | <code>False</code> |
| <a id="decision-47429b292df7"></a><code>&lt;module&gt; · MTP_NUM_THREADS</code> | <code>128</code> |
| <a id="decision-4cc0f0750fbc"></a><code>&lt;module&gt; · NUM_THREADS</code> | <code>128</code> <br> <code>NUM_WARPS * 32 → NUM_GROUPS = NUM_THREADS // LANES_PER_ROW</code> |
| <a id="decision-f672c99db601"></a><code>&lt;module&gt; · NUM_THREADS_LARGE</code> | <code>256</code> |
| <a id="decision-390e3b4b9600"></a><code>&lt;module&gt; · NUM_THREADS_LARGE_NT</code> | <code>256</code> |
| <a id="decision-a83e961f95c8"></a><code>&lt;module&gt; · NUM_THREADS_MTP</code> | <code>128</code> |
| <a id="decision-5e6073b45794"></a><code>&lt;module&gt; · NUM_THREADS_NT</code> | <code>128</code> |
| <a id="decision-142d51167428"></a><code>&lt;module&gt; · NUM_WARPS</code> | <code>4 → NUM_THREADS = NUM_WARPS * 32</code> <br> <code>&#91;2, 4&#93; if IS_NVIDIA_HOPPER else &#91;2, 4, 8&#93; → IS_NVIDIA_HOPPER / &#91;2, 4&#93; / &#91;2, 4, 8&#93;</code> |
| <a id="decision-892595485e33"></a><code>&lt;module&gt; · NUM_WARPS_LARGE</code> | <code>8</code> |
| <a id="decision-4d9c9389817a"></a><code>&lt;module&gt; · NUM_WARPS_LARGE_NT</code> | <code>8</code> |
| <a id="decision-a033bb330630"></a><code>&lt;module&gt; · TILE_K</code> | <code>128</code> <br> <code>128 → NUM_K_ITERS = TILE_K // ROWS_PER_ITER</code> |
| <a id="decision-d17043ed9e7d"></a><code>&lt;module&gt; · TILE_K_MTP</code> | <code>128</code> |
| <a id="decision-609fa58b849f"></a><code>&lt;module&gt; · TILE_K_NT</code> | <code>128 → NUM_K_ITERS_NT = TILE_K_NT // ROWS_PER_ITER_NT</code> |
| <a id="decision-c211236c492b"></a><code>&lt;module&gt; · TILE_V</code> | <code>32</code> <br> <code>8</code> |
| <a id="decision-a994b2779240"></a><code>&lt;module&gt; · TILE_V_NT</code> | <code>32</code> |
| <a id="decision-26cd40d8cfba"></a><code>&lt;module&gt; · TILE_V_PADDED</code> | <code>36</code> |
| <a id="decision-5fa9b787bd81"></a><code>&lt;module&gt; · TILE_V_PADDED_NT</code> | <code>36</code> |
| <a id="decision-7c310bca55bb"></a><code>&lt;module&gt; · TILE_V_SMALL</code> | <code>16</code> |
| <a id="decision-b5b680b54739"></a><code>&lt;module&gt; · TILE_V_SMALL_NT</code> | <code>16</code> |
| <a id="decision-133930a92c46"></a><code>&lt;module&gt; · TILE_V_SMALL_PADDED</code> | <code>20</code> |
| <a id="decision-bbf18320ca00"></a><code>&lt;module&gt; · TILE_V_SMALL_PADDED_NT</code> | <code>20</code> |
| <a id="decision-5b712d16c90a"></a><code>&lt;module&gt; · V_PER_WARP</code> | <code>4</code> |
| <a id="decision-f536912f8396"></a><code>&lt;module&gt; · V_PER_WARP_NT</code> | <code>4</code> |
| <a id="decision-423b51671b02"></a><code>&lt;module&gt; · _VTILE_SPEC_D128_MAXRREGCOUNT</code> | <code>72</code> |
| <a id="decision-4c001f66c455"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.aux_warp_ids</code> | <code>(10, 11)</code> |
| <a id="decision-7b9a220def4d"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.cuda2_warp_ids</code> | <code>(4, 5, 6, 7)</code> |
| <a id="decision-5ef2be91e907"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.cuda_warp_ids</code> | <code>(0, 1, 2, 3)</code> |
| <a id="decision-2e80ae2b9872"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.dA_vloop_tiler</code> | <code>(self.BT, self.BT, self.BV)</code> |
| <a id="decision-880d5cac57a4"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.dApost_tiler</code> | <code>(self.BT, self.BT, self.BT)</code> |
| <a id="decision-c40b173786f3"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.dvb_tiler</code> | <code>(self.BT, self.BV, self.BT)</code> |
| <a id="decision-07c36506d821"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.kloop_dA_tiler</code> | <code>(self.BT, self.BT, self.BK)</code> |
| <a id="decision-f2223597a26f"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.kloop_dkgb_tiler</code> | <code>(self.BT, self.BK, self.BT)</code> |
| <a id="decision-2b5d39422999"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.load_warp_id</code> | <code>9</code> |
| <a id="decision-af2fcb489590"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.mma_warp_id</code> | <code>8</code> |
| <a id="decision-c6106bf611f4"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.num_k_tiles</code> | <code>(head_dim_k + self.BK - 1) // self.BK</code> |
| <a id="decision-075711d47f6b"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.num_v_tiles</code> | <code>(head_dim_v + self.BV - 1) // self.BV</code> |
| <a id="decision-b8b69406c074"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.threads_per_warp</code> | <code>32 → self.threads_per_cta = self.threads_per_warp * 12</code> |
| <a id="decision-ad513a35999f"></a><code>ChunkKdaBwdWyDqkgFused.__init__ · self.vloop_gemm_tiler</code> | <code>(self.BT, self.BK, self.BV)</code> |
| <a id="decision-a1280b2a8229"></a><code>ChunkKdaBwdWyDqkgFused.kernel · warp_col_tile</code> | <code>warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids → warp_id // 2 → bv_col_base = warp_col_tile * (self.BV // 2) + wg_idx * bv_num_cols_per_wg</code> |
| <a id="decision-46ef6f47c7d6"></a><code>ChunkKdaBwdWyDqkgFused.kernel · warp_id</code> | <code>warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids → local_tidx // 32 → warp_row_tile = warp_id % 2</code> |
| <a id="decision-8a181a7a4159"></a><code>ChunkKdaBwdWyDqkgFused.kernel · warp_row_tile</code> | <code>warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids → warp_id % 2 → row = warp_row_tile * 32 + lane_idx</code> |
| <a id="decision-e7b953c7808d"></a><code>Constant · WARP_SIZE</code> | <code>32</code> |
| <a id="decision-d60f43cd8d30"></a><code>GatedDeltaNetChunkedKernel.__init__ · self.compute_group_0_warp_ids</code> | <code>&#91;0, 1, 2, 3&#93; → self.threads_per_cta = 32 * (len((self.mma_warp_id, self.tma_qkv_warp_id, self.load_gate_beta_warp_id, self.epilogue_warp_id)) + l</code> |
| <a id="decision-482fbb8119e7"></a><code>GatedDeltaNetChunkedKernel.__init__ · self.compute_group_1_warp_ids</code> | <code>&#91;4, 5, 6, 7&#93; → self.threads_per_cta = 32 * (len((self.mma_warp_id, self.tma_qkv_warp_id, self.load_gate_beta_warp_id, self.epilogue_warp_id)) + l</code> |
| <a id="decision-c69ccdd84464"></a><code>GatedDeltaNetChunkedKernel.__init__ · self.epilogue_warp_id</code> | <code>11 → self.threads_per_cta = 32 * (len((self.mma_warp_id, self.tma_qkv_warp_id, self.load_gate_beta_warp_id, self.epilogue_warp_id)) + l</code> |
| <a id="decision-d2c10eca452f"></a><code>GatedDeltaNetChunkedKernel.__init__ · self.load_gate_beta_warp_id</code> | <code>10 → self.threads_per_cta = 32 * (len((self.mma_warp_id, self.tma_qkv_warp_id, self.load_gate_beta_warp_id, self.epilogue_warp_id)) + l</code> |
| <a id="decision-beb415f5b788"></a><code>GatedDeltaNetChunkedKernel.__init__ · self.mma_warp_id</code> | <code>8 → self.threads_per_cta = 32 * (len((self.mma_warp_id, self.tma_qkv_warp_id, self.load_gate_beta_warp_id, self.epilogue_warp_id)) + l</code> |
| <a id="decision-8ff5728d9305"></a><code>GatedDeltaNetChunkedKernel.__init__ · self.threads_per_cta</code> | <code>32 * (len((self.mma_warp_id, self.tma_qkv_warp_id, self.load_gate_beta_warp_id, self.epilogue_warp_id)) + len(self.compute_group_0_warp_ids) + len(self.compute_group_1_warp_ids))</code> |
| <a id="decision-a3a5ff3016fe"></a><code>GatedDeltaNetChunkedKernel._load_initial_state · num_threads_cg1</code> | <code>self.threads_per_warp * len(self.compute_group_1_warp_ids) → cg1_tidx = tidx % num_threads_cg1</code> |
| <a id="decision-1a471e8eed74"></a><code>GatedDeltaNetChunkedKernel._store_final_state · num_threads_cg1</code> | <code>self.threads_per_warp * len(self.compute_group_1_warp_ids) → cg1_tidx = tidx % num_threads_cg1</code> |
| <a id="decision-c10d3e690d2a"></a><code>GatedDeltaNetChunkedKernel.compute_group_0 · num_threads_cg0</code> | <code>self.threads_per_warp * len(self.compute_group_0_warp_ids) → cg0_tidx = tidx % num_threads_cg0</code> |
| <a id="decision-e8ba5600cba1"></a><code>GatedDeltaNetChunkedKernel.compute_group_0 · sub_tile_size</code> | <code>32 → cutlass.range(sub_tile_size)</code> |
| <a id="decision-04b81141efcc"></a><code>GatedDeltaNetChunkedKernel.compute_group_0 · warp_id</code> | <code>cg0_tidx // 32 → warp_id &lt; 2</code> |
| <a id="decision-387ffba05e67"></a><code>GatedDeltaNetChunkedKernel.compute_group_1 · num_threads_cg1</code> | <code>self.threads_per_warp * len(self.compute_group_1_warp_ids) → cg1_tidx = tidx % num_threads_cg1</code> |
| <a id="decision-1aca08f502f8"></a><code>GatedDeltaNetChunkedKernel.compute_group_1 · sub_tile_size</code> | <code>32 → cutlass.range(sub_tile_size, vectorize=True)</code> |
| <a id="decision-376fa494993c"></a><code>GatedDeltaNetChunkedKernel.transform_partitioned_tensor_layout · new_shape</code> | <code>((shape&#91;0&#93;&#91;0&#93;, shape&#91;1&#93;), (shape&#91;0&#93;&#91;1&#93;, shape&#91;2&#93;), *shape&#91;3:&#93;) → new_layout = cute.make_layout(shape=new_shape, stride=new_stride)</code> |
| <a id="decision-e4bcfe36a702"></a><code>GatedDeltaNetChunkedKernel.transform_partitioned_tensor_layout · new_stride</code> | <code>((stride&#91;0&#93;&#91;0&#93;, stride&#91;1&#93;), (stride&#91;0&#93;&#91;1&#93;, stride&#91;2&#93;), *stride&#91;3:&#93;) → new_layout = cute.make_layout(shape=new_shape, stride=new_stride)</code> |
| <a id="decision-8dbc2e64201c"></a><code>KDAChunkwise.__call__ · self.qk_epi_tile</code> | <code>(self.qk_mma_tiler&#91;0&#93;, self.qk_mma_tiler&#91;1&#93;)</code> |
| <a id="decision-d704c1479383"></a><code>KDAChunkwise.__init__ · self.cuda_subchunk_warp_ids</code> | <code>(4, 5, 6, 7) → self.cuda_core_subchunk_threads = self.threads_per_warp * len(self.cuda_subchunk_warp_ids)</code> |
| <a id="decision-214c896094b8"></a><code>KDAChunkwise.__init__ · self.cuda_warp_ids</code> | <code>(0, 1, 2, 3) → self.cuda_core_threads = self.threads_per_warp * len(self.cuda_warp_ids)</code> |
| <a id="decision-ae9fe05dcb86"></a><code>KDAChunkwise.__init__ · self.epilogue_warp_id</code> | <code>10 → self.threads_per_cta = self.threads_per_warp * len((*self.cuda_warp_ids, *self.cuda_subchunk_warp_ids, self.mma_warp_id, self.load</code> |
| <a id="decision-b3fa1d087467"></a><code>KDAChunkwise.__init__ · self.kk_mma_tiler</code> | <code>(C, C, D)</code> |
| <a id="decision-283c9f6b3042"></a><code>KDAChunkwise.__init__ · self.ks_mma_tiler</code> | <code>(D, C, D)</code> |
| <a id="decision-a92ae99e82fc"></a><code>KDAChunkwise.__init__ · self.load_beta_warp_id</code> | <code>11 → self.threads_per_cta = self.threads_per_warp * len((*self.cuda_warp_ids, *self.cuda_subchunk_warp_ids, self.mma_warp_id, self.load</code> |
| <a id="decision-a4c6cf7aca0c"></a><code>KDAChunkwise.__init__ · self.load_warp_id</code> | <code>9 → self.threads_per_cta = self.threads_per_warp * len((*self.cuda_warp_ids, *self.cuda_subchunk_warp_ids, self.mma_warp_id, self.load</code> |
| <a id="decision-b7b37da81340"></a><code>KDAChunkwise.__init__ · self.mma_warp_id</code> | <code>8 → self.threads_per_cta = self.threads_per_warp * len((*self.cuda_warp_ids, *self.cuda_subchunk_warp_ids, self.mma_warp_id, self.load</code> |
| <a id="decision-bcdcbaf29231"></a><code>KDAChunkwise.__init__ · self.mv_mma_tiler</code> | <code>(D, C, C)</code> |
| <a id="decision-0c901a1380cd"></a><code>KDAChunkwise.__init__ · self.qk_kk_subchunk_mma_tiler</code> | <code>(SC, SC, BK_SC)</code> |
| <a id="decision-ec2f29a6d4d2"></a><code>KDAChunkwise.__init__ · self.qk_mma_tiler</code> | <code>(C, C, D)</code> |
| <a id="decision-2b6e75e1295b"></a><code>KDAChunkwise.__init__ · self.sq_mma_tiler</code> | <code>(D, C, D)</code> |
| <a id="decision-986ae3df83bd"></a><code>KDAChunkwise.__init__ · self.threads_per_warp</code> | <code>32 → self.cuda_core_threads = self.threads_per_warp * len(self.cuda_warp_ids)</code> |
| <a id="decision-2572de0f8b4a"></a><code>KDAChunkwise.__init__ · self.vp_mma_tiler</code> | <code>(D, C, C)</code> |
| <a id="decision-736d43a7f7e8"></a><code>KDAChunkwise.compute_diagonal_inverse_16x16_to_32x32 · mma_tiler</code> | <code>(16, 16, 16) → tiled_mma = cute.make_tiled_mma(mma_atom, atom_layout_mnk=(1, 1, 1), permutation_mnk=mma_tiler)</code> |
| <a id="decision-e5c733c98ad2"></a><code>KDAChunkwise.compute_diagonal_inverse_32x32_to_64x64 · mma_tiler1</code> | <code>(16, 16, 32) → tiled_mma1 = cute.make_tiled_mma(mma_atom, atom_layout_mnk=(1, 1, 1), permutation_mnk=mma_tiler1)</code> |
| <a id="decision-76c253060a77"></a><code>KDAChunkwise.compute_diagonal_inverse_32x32_to_64x64 · mma_tiler2</code> | <code>(16, 32, 16) → tiled_mma2 = cute.make_tiled_mma(mma_atom, atom_layout_mnk=(1, 1, 1), permutation_mnk=mma_tiler2)</code> |
| <a id="decision-aa70b8eefbef"></a><code>KDAChunkwise.compute_diagonal_inverse_32x32_to_64x64 · warp_id_wg</code> | <code>cute.arch.warp_idx() % 4 → x = warp_id_wg // 2</code> |
| <a id="decision-abcc06370057"></a><code>KDAChunkwise.kernel · shape_g</code> | <code>¬(warp_idx == self.load_warp_id) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx in self.cuda_warp_ids → (Constant.C, Constant.D) → tiled_s2r_g, thr_s2r_g, tRS_sG, tRS_rG = self.make_s2r_partitions_prologue(local_tidx, sG_flat, shape_g)</code> |
| <a id="decision-b10e1db1688d"></a><code>KDAChunkwise.kernel · shape_k</code> | <code>¬(warp_idx == self.load_warp_id) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx in self.cuda_warp_ids → (Constant.C, Constant.D) → tiled_s2r_k, thr_s2r_k, tRS_sK, tRS_rK = self.make_s2r_partitions_prologue(local_tidx, sK_flat_s2r, shape_k)</code> |
| <a id="decision-4ca01c550143"></a><code>KDAChunkwise.kernel · shape_q</code> | <code>¬(warp_idx == self.load_warp_id) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx in self.cuda_warp_ids → (Constant.C, Constant.D) → tiled_s2r_q, thr_s2r_q, tRS_sQ, tRS_rQ = self.make_s2r_partitions_prologue(local_tidx, sQ_flat, shape_q)</code> |
| <a id="decision-669ea4afeed1"></a><code>KDAChunkwise.kernel · shape_v</code> | <code>¬(warp_idx == self.load_warp_id) ∧ ¬(warp_idx == self.mma_warp_id) ∧ warp_idx in self.cuda_warp_ids → (Constant.D, Constant.C) → tiled_s2r_v, thr_s2r_v, tRS_sV, tRS_rV = self.make_s2r_partitions_v(local_tidx, sV_flat_s2r, shape_v)</code> |
| <a id="decision-5a4e1581d1a2"></a><code>KDAChunkwise.kernel · tiler_acc_qk_kk</code> | <code>¬(warp_idx == self.load_warp_id) ∧ ¬(warp_idx == self.mma_warp_id) ∧ ¬(warp_idx in self.cuda_warp_ids) ∧ warp_idx in self.cuda_subchunk_warp_ids ∧ cutlass.const_expr(self.safe_gate) ∧ chunk_start ∈ cutlass.range(0, seq_len, C, unroll=0) → (16, 16) → sQK_slice = cute.flat_divide(sQK_curr, tiler_acc_qk_kk)</code> |
| <a id="decision-6f2f2bb0d6be"></a><code>KDAChunkwise.kernel · tiler_subchunk_beta</code> | <code>¬(warp_idx == self.load_warp_id) ∧ ¬(warp_idx == self.mma_warp_id) ∧ ¬(warp_idx in self.cuda_warp_ids) ∧ warp_idx in self.cuda_subchunk_warp_ids ∧ cutlass.const_expr(self.safe_gate) ∧ chunk_start ∈ cutlass.range(0, seq_len, C, unroll=0) → (16,) → sBeta_slice = cute.flat_divide(sBeta_curr, tiler_subchunk_beta)</code> |
| <a id="decision-a4b7b6caf423"></a><code>KDAChunkwise.kernel · tiler_subchunk_g</code> | <code>¬(warp_idx == self.load_warp_id) ∧ ¬(warp_idx == self.mma_warp_id) ∧ ¬(warp_idx in self.cuda_warp_ids) ∧ warp_idx in self.cuda_subchunk_warp_ids ∧ cutlass.const_expr(self.safe_gate) ∧ chunk_start ∈ cutlass.range(0, seq_len, C, unroll=0) → (16, (32, 2)) → sGqkq_slice = cute.flat_divide(sGqkq_curr, tiler_subchunk_g)</code> |
| <a id="decision-267807042217"></a><code>KDAChunkwise.kernel · tiler_subchunk_qk</code> | <code>¬(warp_idx == self.load_warp_id) ∧ ¬(warp_idx == self.mma_warp_id) ∧ ¬(warp_idx in self.cuda_warp_ids) ∧ warp_idx in self.cuda_subchunk_warp_ids ∧ cutlass.const_expr(self.safe_gate) ∧ chunk_start ∈ cutlass.range(0, seq_len, C, unroll=0) → (16, (64, 1)) → sQqk_slice = cute.flat_divide(sQqk_curr, tiler_subchunk_qk)</code> |
| <a id="decision-bf6b5e916c1f"></a><code>KDAChunkwise.make_s2r_partitions_prologue · num_threads_per_col</code> | <code>128 // num_threads_per_row → thread_layout = cute.make_layout((num_threads_per_col, num_threads_per_row), stride=(num_threads_per_row, 1))</code> |
| <a id="decision-94719ecfbd81"></a><code>KDAChunkwise.make_s2r_partitions_v · num_threads_per_col</code> | <code>128 // num_threads_per_row → thread_layout = cute.make_layout((num_threads_per_col, num_threads_per_row), stride=(num_threads_per_row, 1))</code> |
| <a id="decision-a63163c3ed90"></a><code>_define_kernels · NUM_WARPS_SMALL</code> | <code>4 → V_PER_WARP_SMALL = TILE_V_SMALL // NUM_WARPS_SMALL</code> |
| <a id="decision-278f70d35c46"></a><code>_define_kernels · V_PER_WARP_SMALL</code> | <code>TILE_V_SMALL // NUM_WARPS_SMALL → ROWS_PER_ITER_SMALL = 32 // V_PER_WARP_SMALL</code> |
| <a id="decision-fcd13c220dfd"></a><code>_define_kernels.kda_kernel_large_batch · in_warp_tid</code> | <code>tidx % 32 → k_local = in_warp_tid // V_PER_WARP</code> |
| <a id="decision-a68175947eb6"></a><code>_define_kernels.kda_kernel_large_batch · v_tile</code> | <code>batch_idx % num_v_tiles → v_global_load = v_tile * TILE_V + v_load</code> |
| <a id="decision-60474e7c4ea1"></a><code>_define_kernels.kda_kernel_small_batch · in_warp_tid</code> | <code>tidx % 32 → k_local = in_warp_tid // V_PER_WARP_SMALL</code> |
| <a id="decision-1cae9e6bd198"></a><code>_define_kernels.kda_kernel_small_batch · num_v_tiles_per_block</code> | <code>num_v_tiles // num_blocks_per_state_small → start_v_tile = batch_inner * num_v_tiles_per_block</code> |
| <a id="decision-c071a2064bdd"></a><code>_define_kernels.kda_kernel_small_batch · start_v_tile</code> | <code>batch_inner * num_v_tiles_per_block → v_tile = start_v_tile + v_tile_offset</code> |
| <a id="decision-082578cf7cda"></a><code>_define_kernels.kda_kernel_small_batch · v_tile</code> | <code>pool_idx &gt;= 0 ∧ hv_offset ∈ range(num_hv_iters) ∧ v_tile_offset ∈ range(num_v_tiles_per_block) → start_v_tile + v_tile_offset → v_global_base = v_tile * TILE_V_SMALL</code> |
| <a id="decision-d29c0ad1ff36"></a><code>_get_compiled_vtile_kernel · NUM_V_TILES</code> | <code>HEAD_DIM // V_TILE_ROWS → return cute.compile(recurrent_kda_vtile_launch, make_fake((B, T_dim, H, K)), make_fake((B, T_dim, H, K)), make_fake((B, T_dim, HV,</code> |
| <a id="decision-773c9b1d4600"></a><code>_get_compiled_vtile_spec_decode_d128_kernel · NUM_V_TILES</code> | <code>HEAD_DIM // V_TILE_ROWS → return cute.compile&#91;cute.EnableTVMFFI, cute.GenerateLineInfo, cute.PtxasOptions(f'--maxrregcount {_VTILE_SPEC_D128_MAXRREGCOUNT}')</code> |
| <a id="decision-4010ac60266e"></a><code>_select_small_blocks_per_state · num_v_tiles_small</code> | <code>V // TILE_V_SMALL → return min(N4_NUM_BLOCKS_PER_STATE_SMALL, num_v_tiles_small)</code> |
| <a id="decision-db39b8f3f3d3"></a><code>_select_tile_v_for_mtp · num_v_tiles</code> | <code>tv ∈ &#91;128, 64, 32&#93; → V // tv → grid_size = B * HV * num_v_tiles</code> |
| <a id="decision-b36549cc7c91"></a><code>_testGdnDecodeLike · state_layout</code> | <code>args.state_layout if seq_len == 1 else 'pretranspose' → seq_len == 1 / args.state_layout / 'pretranspose' / print(f'&#91;VVERBOSE&#93; state_layout = {state_layout!r}, args.pool_mode = {args.pool_mode!r}')</code> |
| <a id="decision-5e3d8622616d"></a><code>_try_fast_dense_decode · normalized_layout</code> | <code>'vk' if state_layout is None else str(state_layout).strip().lower() → state_layout is None / 'vk' / str(state_layout).strip().lower() / normalized_layout == 'vk'</code> |
| <a id="decision-daeb9d217e21"></a><code>blockwise_cp_delta_rule_pre_transposed · block_state_t_HKV</code> | <code>(blk_idx, blk_offset) ∈ enumerate(range(0, chunk_len, block_size)) → -block_gamma_H11 * matmul(matmul(v_inv_HDS, t_HSS), k_HSD) → state_t_HKV = matmul(state_t_HKV, block_transfer_t_HKK) + block_state_t_HKV</code> |
| <a id="decision-8aaaed9b4a6b"></a><code>blockwise_cp_delta_rule_pre_transposed · block_transfer_t_HKK</code> | <code>(blk_idx, blk_offset) ∈ enumerate(range(0, chunk_len, block_size)) → block_gamma_H11 * eye_HKK + block_gamma_H11 * matmul(matmul(kt_HDS, t_HSS), k_HSD) → state_t_HKV = matmul(state_t_HKV, block_transfer_t_HKK) + block_state_t_HKV</code> |
| <a id="decision-9bdbb1edb535"></a><code>blockwise_cp_delta_rule_pre_transposed · num_blocks</code> | <code>(chunk_len + block_size - 1) // block_size → assert t.shape == (num_blocks, num_heads, block_size, block_size)</code> |
| <a id="decision-7ac84b2aa380"></a><code>create_test_inputs · contiguous_batch_stride</code> | <code>nheads * dim * dstate → state_cache_batch_stride = contiguous_batch_stride</code> |
| <a id="decision-f3814fec2812"></a><code>gated_delta_rule · wv_tile_v</code> | <code>wv_tile_v is not None and wv_tile_v &lt; 64 → None → wv_tile_v is not None</code> |
| <a id="decision-94cba1f11cb2"></a><code>gated_delta_rule_mtp · wv_tile_v</code> | <code>_select_wide_vec_tile_v(B, HV) if T &gt;= 2 else None → T &gt;= 2 / _select_wide_vec_tile_v(B, HV) / None / assert wv_tile_v is not None, f'recovery_steps&gt;0 requires the wide_vec path (B*HV &gt;= 128); got B={B}, HV={HV} which routes to MTP</code> <br> <code>recovery_steps &gt; 0 ∧ recovery_steps == 1 ∧ wv_tile_v == 128 and B &lt;= 32 → 64 → wv_tile_v == 64 and B &lt;= 8</code> <br> <code>recovery_steps &gt; 0 ∧ recovery_steps == 1 ∧ ¬(wv_tile_v == 128 and B &lt;= 32) ∧ wv_tile_v == 64 and B &lt;= 8 → 32 → wv_tile_v is not None</code> |
| <a id="decision-83c549cec706"></a><code>gated_delta_rule_mtp_wide_vec · canonical_pool_stride</code> | <code>(HV_val * V_val * K_val, V_val * K_val, K_val, 1) → per_token_pool_scatter_flat = ssm_state_indices is not None and intermediate_states_buffer is None and (tuple((int(s) for s in h0_</code> |
| <a id="decision-c2e9b4aa362b"></a><code>gdn_decode_kernel_big_batch_nontranspose · in_warp_tid</code> | <code>tidx % 32 → k_local = in_warp_tid // V_PER_WARP_NT</code> |
| <a id="decision-a0778295ad72"></a><code>gdn_decode_kernel_big_batch_nontranspose · next_v_tile</code> | <code>pool_idx &gt;= 0 ∧ v_tile ∈ range(num_v_tiles) → v_tile + prefetch_count → next_v_tile &lt; num_v_tiles</code> |
| <a id="decision-2f804226d7e3"></a><code>gdn_decode_kernel_big_batch_pretranspose · next_v_tiles</code> | <code>pool_idx &gt;= 0 ∧ v_tiles ∈ range(num_v_tiles) → v_tiles + prefetch_count → next_v_tiles &lt; num_v_tiles</code> |
| <a id="decision-5765266b5353"></a><code>gdn_decode_kernel_small_batch_nontranspose · NUM_WARPS_SMALL</code> | <code>4 → V_PER_WARP_SMALL = TILE_V_SMALL_NT // NUM_WARPS_SMALL</code> |
| <a id="decision-9df419b61f16"></a><code>gdn_decode_kernel_small_batch_nontranspose · V_PER_WARP_SMALL</code> | <code>TILE_V_SMALL_NT // NUM_WARPS_SMALL → ROWS_PER_ITER_SMALL = 32 // V_PER_WARP_SMALL</code> |
| <a id="decision-5b39eac97382"></a><code>gdn_decode_kernel_small_batch_nontranspose · in_warp_tid</code> | <code>tidx % 32 → k_local = in_warp_tid // V_PER_WARP_SMALL</code> |
| <a id="decision-177206987063"></a><code>gdn_decode_kernel_small_batch_nontranspose · next_v_tile</code> | <code>pool_idx &gt;= 0 ∧ v_tile_offset ∈ range(num_v_tiles_per_block) ∧ next_v_tile_offset &lt; num_v_tiles_per_block → start_v_tile + next_v_tile_offset → gSrc_next = gSrc&#91;None, None, next_v_tile&#93;</code> |
| <a id="decision-a955c2b2895e"></a><code>gdn_decode_kernel_small_batch_nontranspose · next_v_tile_offset</code> | <code>pool_idx &gt;= 0 ∧ v_tile_offset ∈ range(num_v_tiles_per_block) → v_tile_offset + prefetch_count → next_v_tile_offset &lt; num_v_tiles_per_block</code> |
| <a id="decision-35a97ebe12c1"></a><code>gdn_decode_kernel_small_batch_nontranspose · num_v_tiles_per_block</code> | <code>num_v_tiles // NUM_BLOCKS_PER_STATE_SMALL_NT → start_v_tile = batch_inner * num_v_tiles_per_block</code> |
| <a id="decision-96d69bd71034"></a><code>gdn_decode_kernel_small_batch_nontranspose · start_v_tile</code> | <code>batch_inner * num_v_tiles_per_block → v_tile = start_v_tile + v_tile_offset</code> |
| <a id="decision-f213c3cdee1f"></a><code>gdn_decode_kernel_small_batch_nontranspose · v_tile</code> | <code>pool_idx &gt;= 0 ∧ v_tile_offset ∈ range(num_v_tiles_per_block) → start_v_tile + v_tile_offset → v_global = v_tile * TILE_V_SMALL_NT + v_idx</code> <br> <code>pool_idx &gt;= 0 ∧ v_tile_offset ∈ range(prefetch_count) → start_v_tile + v_tile_offset → gSrc_tile = gSrc&#91;None, None, v_tile&#93;</code> |
| <a id="decision-29ead4bc02f1"></a><code>gdn_decode_kernel_small_batch_pretranspose · end_v_tiles</code> | <code>pool_idx &gt;= 0 → start_v_tiles + num_v_tiles_per_block → range(start_v_tiles, end_v_tiles)</code> <br> <code>¬(pool_idx &gt;= 0) → start_v_tiles + num_v_tiles_per_block → tidx &gt;= start_v_tiles * TILE_V and tidx &lt; end_v_tiles * TILE_V</code> |
| <a id="decision-3fa435f99e06"></a><code>gdn_decode_kernel_small_batch_pretranspose · next_v_tiles</code> | <code>pool_idx &gt;= 0 ∧ v_tiles ∈ range(start_v_tiles, end_v_tiles) → v_tiles + prefetch_count → next_v_tiles &lt; end_v_tiles</code> |
| <a id="decision-ce18d5722157"></a><code>gdn_decode_kernel_small_batch_pretranspose · num_v_tiles_per_block</code> | <code>num_v_tiles // NUM_BLOCKS_PER_STATE → start_v_tiles = batch_inner * num_v_tiles_per_block</code> |
| <a id="decision-4cc8ba5eae0c"></a><code>gdn_decode_kernel_small_batch_pretranspose · start_v_tiles</code> | <code>pool_idx &gt;= 0 → batch_inner * num_v_tiles_per_block → range(start_v_tiles, start_v_tiles + prefetch_count)</code> <br> <code>¬(pool_idx &gt;= 0) → batch_inner * num_v_tiles_per_block → end_v_tiles = start_v_tiles + num_v_tiles_per_block</code> |
| <a id="decision-53cc2472d020"></a><code>gdn_verify_kernel_mtp · group_in_warp</code> | <code>lane_id // threads_per_group → group_idx = warp_idx * groups_per_warp + group_in_warp</code> |
| <a id="decision-3e70c20179e5"></a><code>gdn_verify_kernel_mtp_inline · group_in_warp</code> | <code>lane_id // threads_per_group → group_idx = warp_idx * groups_per_warp + group_in_warp</code> |
| <a id="decision-de1a6cf2a69d"></a><code>gdn_wide_vec_kernel · lane_in_warp</code> | <code>tidx % 32 → member_pre = lane_in_warp % LANES_PER_ROW</code> |
| <a id="decision-86a669230541"></a><code>gdn_wide_vec_kernel_t1 · lane_in_warp</code> | <code>tidx % 32 → member_pre = lane_in_warp % LANES_PER_ROW</code> |
| <a id="decision-b9078fd521dc"></a><code>get_mtp_config · tile_v</code> | <code>¬(work_units &lt;= 64) ∧ ¬(work_units &lt;= 128) ∧ ¬(work_units &lt;= 448) ∧ ¬(work_units &lt;= 1024) → 64 → tile_v = min(tile_v, v_dim)</code> |
| <a id="decision-5b025206dbd8"></a><code>layout == &lt;literal&gt;</code> | <code>layout == 'kv' → return state</code> <br> <code>layout == 'vk' → return state.permute(0, 1, 3, 2).contiguous()</code> |
| <a id="decision-028a2f95a7c5"></a><code>recurrent_kda_decode_kernel · warp_idx</code> | <code>tidx // 32 → k_base = warp_idx * 32</code> |
| <a id="decision-968ad61eeef6"></a><code>recurrent_kda_decode_vtile_kernel · v_tile_idx</code> | <code>bidx % NUM_V_TILES → v_offset = v_tile_idx * V_TILE_ROWS</code> |
| <a id="decision-592532695ded"></a><code>recurrent_kda_decode_vtile_kernel · warp_idx</code> | <code>tidx // 32 → k_base = warp_idx * 32</code> |
| <a id="decision-c27a9ff76f65"></a><code>run_mtp_decode · pool_strides_key</code> | <code>¬(use_pool_indexing) → None → inline_cache_key = (T, H, HV, K, V, cache_steps, disable_state_update, cache_intermediate_states, use_pool_indexing, pool_strides_</code> |
| <a id="decision-586d160ab94c"></a><code>run_recurrent_kda · V_TILE_ROWS</code> | <code>¬(_v_tile_env == '16') → 32 → compiled = _get_compiled_vtile_spec_decode_d128_kernel(USE_QK_NORM, USE_GATE, HAS_BIAS, USE_LB, USE_CU, NUM_TOKENS, V_TILE_ROWS)</code> |
| <a id="decision-34c5450cc601"></a><code>test_cp_delta_rule_mn_precompute · num_t_blocks</code> | <code>(seq_idx, seq_len) ∈ enumerate(seq_lens) ∧ chunk_idx ∈ range(num_cp_chunks) → (chunk_end - chunk_offset + block_size - 1) // block_size → ref_transfer, ref_state = reference.blockwise_cp_delta_rule_pre_transposed(k&#91;seq_start + chunk_offset:seq_start + chunk_end&#93;, v&#91;se</code> |
| <a id="decision-b73a22c61531"></a><code>test_cp_delta_rule_mn_precompute · t_block_offset</code> | <code>(seq_idx, seq_len) ∈ enumerate(seq_lens) ∧ chunk_idx ∈ range(num_cp_chunks) → chunk_idx * (cp_chunk_len // block_size) → ref_transfer, ref_state = reference.blockwise_cp_delta_rule_pre_transposed(k&#91;seq_start + chunk_offset:seq_start + chunk_end&#93;, v&#91;se</code> |
| <a id="decision-bc12d7e9277f"></a><code>test_non_compact_state_stride · compact_stride</code> | <code>HV * D * D → padded_stride = compact_stride + PADDING</code> |
| <a id="decision-9f4a6e465e94"></a><code>test_spec_decode_non_compact_state · compact_stride</code> | <code>HV * D * D → padded_stride = compact_stride + PADDING</code> |
| <a id="decision-023488b82f78"></a><code>triton_philox_offsets · BLOCK_SIZE</code> | <code>1024 → grid = ((n + BLOCK_SIZE - 1) // BLOCK_SIZE,)</code> |

固定源码示例。[gated_delta_net_chunked.py L3677](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/blackwell/gated_delta_net_chunked.py#L3677) · [gdn_decode_bf16_state.py L110](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/gdn_decode_bf16_state.py#L110)
