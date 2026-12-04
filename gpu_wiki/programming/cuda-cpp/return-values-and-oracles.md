# 区分数值常量、比较器与库的状态返回

固定返回式有三种常见用途：给出精确数值位型、在比较器里判输入是否可接受、或将上游状态传给调用者。分别核原类型、分支和消费者。

[验证路径](stream-event-and-validation.md) · [Wiki 入口](../../README.md#by-problem)

<a id="relative-float"></a>

## 靠近零时绝对误差的比较边界在哪里

CUTLASS relatively_equal_float 先以 a==b 接受精确相等。其余输入中，只要一端为零或 |a|+|b| 小于 nonzero_floor，要求 |a−b| 严格小于 epsilon×nonzero_floor；普通分支则严格小于 epsilon×(|a|+|b|)。epsilon=0.125、floor=1 时，0 与 0.125 恰在边界上，判 false；0 与 0.0625 判 true。 [完整分支](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/relatively_equal.h#L57-L79)

<a id="relative-equality"></a>

## 整数应该沿用浮点误差阈值吗

该头的 bool、uint1b_t、int2b_t 等整数特化直接比较 a==b。传入非零 epsilon 不会让两个不同整数通过。[实际整数重载](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/relatively_equal.h#L84-L115)

## 固定数学常量的位型怎样检查

原实现把常量定义为固定整数位型，再解释为 float 或 double。相应的 complex<T> 特化从同精度常量取实部并把虚部构造成零。这里是静态算术身份，和 GPU 指令耗时分开。

| 常量 | FP32 | FP64 | FP16 | BF16 | TF32 | 原位型出处 |
|---|---|---|---|---|---|---|
| <a id="math-constant-e"></a>e | 0x402df854 = 2.718281746 | 0x4005bf0a8b145769 = 2.718281828 | 0x4170 | 0x402e | 0x402e0854 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L230-L233) |
| <a id="math-constant-four-minus-pi"></a>four_minus_pi | 0x3f5bc095 = 0.8584073186 | 0x3feb7812aeef4ba0 = 0.8584073464 | 0x3ade | 0x3f5c | 0x3f5bd095 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L329-L332) |
| <a id="math-constant-half"></a>half | 0x3f000000 = 0.5 | 0x3fe0000000000000 = 0.5 | 0x3800 | 0x3f00 | 0x3f001000 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L241-L244) |
| <a id="math-constant-half-pi"></a>half_pi | 0x3fc90fdb = 1.570796371 | 0x3ff921fb54442d18 = 1.570796327 | 0x3e48 | 0x3fc9 | 0x3fc91fdb | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L175-L178) |
| <a id="math-constant-half-root-two"></a>half_root_two | 0x3f3504f3 = 0.7071067691 | 0x3fe6a09e667f3bcd = 0.7071067812 | 0x39a8 | 0x3f35 | 0x3f3514f3 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L263-L266) |
| <a id="math-constant-ln-ln-two"></a>ln_ln_two | 0xbebba795 = -0.3665129244 | 0xbfd774f29bdd6b9f = -0.3665129206 | 0xb5dd | 0xbebc | 0xbebbb795 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L285-L288) |
| <a id="math-constant-ln-two"></a>ln_two | 0x3f317218 = 0.6931471825 | 0x3fe62e42fefa39ef = 0.6931471806 | 0x398c | 0x3f31 | 0x3f318218 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L274-L277) |
| <a id="math-constant-one"></a>one | 0x3f800000 = 1 | 0x3ff0000000000000 = 1 | 0x3c00 | 0x3f80 | 0x3f801000 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L120-L123) |
| <a id="math-constant-pi"></a>pi | 0x40490fdb = 3.141592741 | 0x400921fb54442d18 = 3.141592654 | 0x4248 | 0x4049 | 0x40491fdb | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L153-L156) |
| <a id="math-constant-pi-minus-three"></a>pi_minus_three | 0x3e10fdaa = 0.1415926516 | 0x3fc21fb54442d180 = 0.1415926536 | 0x3088 | 0x3e11 | 0x3e110daa | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L318-L321) |
| <a id="math-constant-root-half-pi"></a>root_half_pi | 0x3fa06c99 = 1.253314137 | 0x3ff40d931ff62705 = 1.253314137 | 0x3d03 | 0x3fa0 | 0x3fa07c99 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L197-L200) |
| <a id="math-constant-root-ln-four"></a>root_ln_four | 0x3f96b55f = 1.177410007 | 0x3ff2d6abe44afc43 = 1.177410023 | 0x3cb6 | 0x3f97 | 0x3f96c55f | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L219-L222) |
| <a id="math-constant-root-pi"></a>root_pi | 0x3fe2dfc5 = 1.772453904 | 0x3ffc5bf891b4ef6a = 1.772453851 | 0x3f17 | 0x3fe3 | 0x3fe2efc5 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L186-L189) |
| <a id="math-constant-root-two"></a>root_two | 0x3fb504f3 = 1.414213538 | 0x3ff6a09e667f3bcd = 1.414213562 | 0x3da8 | 0x3fb5 | 0x3fb514f3 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L252-L255) |
| <a id="math-constant-root-two-pi"></a>root_two_pi | 0x40206c99 = 2.506628275 | 0x40040d931ff62705 = 2.506628275 | 0x4103 | 0x4020 | 0x40207c99 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L208-L211) |
| <a id="math-constant-third"></a>third | 0x3eaaaaab = 0.3333333433 | 0x3fd5555555555555 = 0.3333333333 | 0x3555 | 0x3eab | 0x3eaabaab | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L296-L299) |
| <a id="math-constant-two"></a>two | 0x40000000 = 2 | 0x4000000000000000 = 2 | 0x4000 | 0x4000 | 0x40001000 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L142-L145) |
| <a id="math-constant-two-pi"></a>two_pi | 0x40c90fdb = 6.283185482 | 0x401921fb54442d18 = 6.283185307 | 0x4648 | 0x40c9 | 0x40c91fdb | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L164-L167) |
| <a id="math-constant-twothirds"></a>twothirds | 0x3f2aaaab = 0.6666666865 | 0x3fe5555555555555 = 0.6666666667 | 0x3955 | 0x3f2b | 0x3f2abaab | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L307-L310) |
| <a id="math-constant-zero"></a>zero | 0x0 = 0 | 0x0 = 0 | 0x0 | 0x0 | 0x1000 | [固定代码](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/constants.h#L131-L134) |

<a id="decide-operations"></a>

## 数据传给谁，何时发生可见的效果

先认出操作的真实接收者和作用域，再核对出现非缺省实参、地址空间或控制路径的调用。声明、提交和完成分别使用各自的返回值或事件。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-08c9c3d7bd6c"></a><code>np.testing.assert_allclose</code> | <code>np.testing.assert_allclose(np.array(out.astype(jnp.float32)), np.array(ref.astype(jnp.float32)), rtol=0.01, atol=0.01)；np.testing.assert_allclose(np.array(got.astype(jnp.float32)), np.array(ref.astype(jnp.float32)), rtol=0.01, atol=0.01)；np.testing.assert_allclose(np.array(out_raw.astype(jnp.float32)), np.array(out_ref), rtol=0.01, atol=0.01)；np.testing.assert_allclose(np.array(ffn_out.astype(jnp.float32)), np.array(ffn_ref.astype(jnp.float32)), rtol=0.01, atol=0.01)；np.testing.assert_allclose(np.array(attn_out.astype(jnp.float32)), np.array(attn_ref.astype(jnp.float32)), rtol=0.01, atol=0.01) → &lt;module&gt;；(name, got, ref) ∈ &#91;('q', q_rot, q_ref), ('k', k_rot, k_ref)&#93; → &lt;module&gt;</code> |
| <a id="decision-9ee8a95ca673"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(o_ref, o_torch.to(torch_ref_dtype), atol=tolerance, rtol=1e-05) → not skip_ref_check → run</code> <br> <code>torch.testing.assert_close(r_fused.float(), r_eager.float(), rtol=0.016, atol=1e-05)；torch.testing.assert_close(n_fused.float(), n_eager.float(), rtol=0.016, atol=1e-05) → args.refcheck → testFusedDitLayernorm</code> |

固定源码示例。[norm.py L1864-L1869](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/routines/norm.py#L1864-L1869) · [flashinfer_jax_tvm_ffi.py L412-L1065](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/jax_tvm_ffi/flashinfer_jax_tvm_ffi.py#L412-L1065)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-81f537fd33e2"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(_c, torch.matmul(_a, _b), atol=0.001, rtol=0.001) → verify → run_sgemm</code> |
| <a id="decision-eb2f17816596"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(output, allreduce_ref, atol=0.05, rtol=0.05)；torch.testing.assert_close(norm_out, ref_norm_out, atol=0.15, rtol=0.05)；torch.testing.assert_close(residual_out, ref_residual_out, atol=0.05, rtol=0.05) → pattern_code == AllReduceFusionPattern.kAllReduce → _validate_allreduce；¬(pattern_code == AllReduceFusionPattern.kAllReduce) ∧ pattern_code == AllReduceFusionPattern.kARResidualRMSNorm → _validate_allreduce</code> |

固定源码示例。[allreduce_comm.py L189-L236](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/routines/allreduce_comm.py#L189-L236) · [mma_atom.py L212](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/cutlass/cute_dsl/sgemm/mma_atom.py#L212)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4294d53fe984"></a><code>ASSERT_EQ</code> | <code>ASSERT_EQ(agent-&gt;createBackend("UCX", {}, backend_handle), NIXL_SUCCESS)；ASSERT_EQ(agent-&gt;registerMem(dlist), NIXL_SUCCESS)；ASSERT_EQ(src.agent-&gt;getLocalMD(md), NIXL_SUCCESS)；ASSERT_EQ(dst.agent-&gt;loadRemoteMD(md, remote_name), NIXL_SUCCESS)；ASSERT_EQ(remote_name, src.name)；ASSERT_EQ(dst.agent-&gt;checkRemoteMD(src.name, dlist), NIXL_SUCCESS)；ASSERT_EQ(dst.agent-&gt;invalidateRemoteMD(src.name), NIXL_SUCCESS)；ASSERT_EQ(dst.agent-&gt;checkRemoteMD(src.name, dlist), NIXL_ERR_NOT_FOUND)；ASSERT_EQ(src.agent-&gt;getLocalPartialMD({DRAM_SEG}, md, nullptr), NIXL_SUCCESS)；ASSERT_EQ(dst.agent-&gt;checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS)；ASSERT_EQ(src.agent-&gt;getLocalPartialMD(valid_descs, md, nullptr), NIXL_SUCCESS)；ASSERT_EQ(dst.agent-&gt;checkRemoteMD(src.name, valid_descs.trim()), NIXL_SUCCESS)；ASSERT_EQ(dst.agent-&gt;checkRemoteMD(src.name, invalid_descs.trim()), NIXL_ERR_NOT_FOUND)；ASSERT_EQ(src.agent-&gt;getLocalPartialMD(valid_descs, md, &amp;extra_params), NIXL_SUCCESS)；ASSERT_EQ(src.agent-&gt;sendLocalMD(&amp;send_args), NIXL_SUCCESS)；ASSERT_EQ(src.agent-&gt;invalidateLocalMD(&amp;send_args), NIXL_SUCCESS)；ASSERT_EQ(dst.agent-&gt;checkRemoteMD(src.name, {DRAM_SEG}), NIXL_ERR_NOT_FOUND)；ASSERT_EQ(dst.agent-&gt;fetchRemoteMD(src.name, &amp;fetch_args), NIXL_SUCCESS)；ASSERT_EQ(src.agent-&gt;invalidateLocalMD(&amp;invalidate_args), NIXL_SUCCESS)；ASSERT_EQ(src.agent-&gt;sendLocalPartialMD({DRAM_SEG}, &amp;send_args), NIXL_SUCCESS)；ASSERT_EQ(src.agent-&gt;sendLocalPartialMD(valid_descs, &amp;send_args), NIXL_SUCCESS)；ASSERT_EQ(NIXL_SUCCESS, dst.agent-&gt;createBackend(backend_name, {}, backend))；ASSERT_EQ(NIXL_SUCCESS, src.agent-&gt;getLocalMD(meta))；ASSERT_EQ(NIXL_SUCCESS, dst.agent-&gt;loadRemoteMD(meta, remote_name))；ASSERT_EQ("agent_0", remote_name)；ASSERT_EQ(dst.agent-&gt;fetchRemoteMD(src.name), NIXL_SUCCESS)；ASSERT_EQ(src.agent-&gt;sendLocalMD(), NIXL_SUCCESS)；ASSERT_EQ(src.agent-&gt;invalidateLocalMD(), NIXL_SUCCESS)；ASSERT_EQ(dst.agent-&gt;fetchRemoteMD("invalid_agent_name"), NIXL_SUCCESS)；ASSERT_EQ(dst.agent-&gt;fetchRemoteMD(src.name, &amp;send_args), NIXL_SUCCESS)；ASSERT_EQ(src.agent-&gt;invalidateLocalMD(nullptr), NIXL_SUCCESS)；ASSERT_EQ(dst.agent-&gt;checkRemoteMD(src.name, valid_descs.trim()), NIXL_ERR_NOT_FOUND) → gtest::metadata_exchange::MetadataExchangeTestFixture::AgentContext::createAgentBackend；gtest::metadata_exchange::MetadataExchangeTestFixture::AgentContext::initAndRegisterBuffers；gtest::metadata_exchange::TEST_F</code> |
| <a id="decision-0b473c24c160"></a><code>ASSERT_NE</code> | <code>ASSERT_NE(backend_handle, nullptr)；ASSERT_NE(dst.agent-&gt;invalidateRemoteMD(src.name), NIXL_SUCCESS)；ASSERT_NE(dst.agent-&gt;loadRemoteMD(md, remote_name), NIXL_SUCCESS)；ASSERT_NE(dst.agent-&gt;checkRemoteMD(src.name, {DRAM_SEG}), NIXL_SUCCESS)；ASSERT_NE(dst.agent-&gt;loadRemoteMD("invalid", remote_name), NIXL_SUCCESS)；ASSERT_NE(src.agent-&gt;getLocalPartialMD(unregistered_descs, md, nullptr), NIXL_SUCCESS)；ASSERT_NE(src.agent-&gt;sendLocalPartialMD(unregistered_descs, &amp;send_args), NIXL_SUCCESS)；ASSERT_NE(src.agent-&gt;sendLocalPartialMD({DRAM_SEG}, nullptr), NIXL_SUCCESS)；ASSERT_NE(src.agent-&gt;sendLocalPartialMD({DRAM_SEG}, &amp;send_args), NIXL_SUCCESS) → gtest::metadata_exchange::MetadataExchangeTestFixture::AgentContext::createAgentBackend；gtest::metadata_exchange::TEST_F</code> |

固定源码示例。[metadata_exchange.cpp L92-L784](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/test/gtest/metadata_exchange.cpp#L92-L784) · [metadata_exchange.cpp L93-L752](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/test/gtest/metadata_exchange.cpp#L93-L752)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-21544915e8d6"></a><code>ASSERT_EQ</code> | <code>ASSERT_EQ(status, NIXL_SUCCESS) → i &lt; 2 → gtest::nixl::gpu::single_write::SingleWriteTest::SetUp；i &lt; agents.size() → gtest::nixl::gpu::single_write::SingleWriteTest::exchangeMD；i &lt; agents.size() ∧ j &lt; agents.size() → gtest::nixl::gpu::single_write::SingleWriteTest::exchangeMD；i &lt; agents.size() ∧ j &lt; agents.size() → gtest::nixl::gpu::single_write::SingleWriteTest::invalidateMD；gtest::nixl::gpu::single_write::TEST_P；worker_id &lt; numWorkers → gtest::nixl::gpu::single_write::TEST_P</code> |
| <a id="decision-81f0cb784b71"></a><code>ASSERT_EQ</code> | <code>ASSERT_EQ(status, NIXL_SUCCESS)；ASSERT_EQ(ret, NIXL_SUCCESS) → i &lt; 2 → DeviceApiTestBase::SetUp；DeviceApiTestBase::completeWireup；i &lt; agents.size() → DeviceApiTestBase::exchangeMD；i &lt; agents.size() ∧ j &lt; agents.size() → DeviceApiTestBase::exchangeMD；i &lt; agents.size() ∧ j &lt; agents.size() → DeviceApiTestBase::invalidateMD</code> |

固定源码示例。[single_write_test.cu L198-L534](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/test/gtest/device_api/single_write_test.cu#L198-L534) · [utils.cu L77-L137](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/test/gtest/device_api/utils.cu#L77-L137)

<a id="decide-values"></a>

## 输入怎样改变输出、偏移或容量

先选生效的入口和分支，再用这一行的式子换算返回值、容量或索引。涉及元素、字节、tile 和线程的量各按所写操作数计算。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-62d06cfd4973"></a><code>array_utils.cuh · to_array_impl</code> | <code>到达此返回位置 → ArrayType{static_cast&lt;CastType&gt;(input&#91;i&#93;)...}；ArrayType=::cuda::std::array&lt;CastType, static_size_v&lt;Input&gt;&gt;</code> |
| <a id="decision-50f0ad888031"></a><code>bfloat16.cuh · bfloat16_t</code> | <code>到达此返回位置 → reinterpret_cast&lt;bfloat16_t&amp;&gt;(max_word)；max_word=0x7F7F</code> |
| <a id="decision-21fd0d0714b6"></a><code>bfloat16.cuh · lowest</code> | <code>到达此返回位置 → bfloat16_t(numeric_limits&lt;__nv_bfloat16&gt;::lowest())</code> <br> <code>到达此返回位置 → reinterpret_cast&lt;bfloat16_t&amp;&gt;(lowest_word)；lowest_word=0xFF7F</code> |
| <a id="decision-e167e8065816"></a><code>bfloat16.cuh · max</code> | <code>到达此返回位置 → bfloat16_t(numeric_limits&lt;__nv_bfloat16&gt;::max())</code> |
| <a id="decision-6910b325d1a3"></a><code>bfloat16.cuh · min</code> | <code>到达此返回位置 → bfloat16_t(numeric_limits&lt;__nv_bfloat16&gt;::min())</code> |
| <a id="decision-4991fca5986f"></a><code>bfloat16.cuh · operator __nv_bfloat16</code> | <code>到达此返回位置 → reinterpret_cast&lt;const __nv_bfloat16&amp;&gt;(__x)</code> |
| <a id="decision-39f5d31d2f0f"></a><code>bfloat16.cuh · operator!=</code> | <code>到达此返回位置 → (a.__x != b.__x)</code> |
| <a id="decision-ce1cd72c62de"></a><code>bfloat16.cuh · operator*</code> | <code>到达此返回位置 → bfloat16_t(float(*this) * float(other))</code> |
| <a id="decision-8243649be504"></a><code>bfloat16.cuh · operator+</code> | <code>到达此返回位置 → bfloat16_t(float(*this) + float(other))</code> |
| <a id="decision-0315c069c293"></a><code>bfloat16.cuh · operator-</code> | <code>到达此返回位置 → bfloat16_t(float(*this) - float(other))</code> |
| <a id="decision-ce311623250e"></a><code>bfloat16.cuh · operator&lt;</code> | <code>到达此返回位置 → float(*this) &lt; float(other)</code> |
| <a id="decision-5f055bdf2898"></a><code>bfloat16.cuh · operator&lt;=</code> | <code>到达此返回位置 → float(*this) &lt;= float(other)</code> |
| <a id="decision-fafad58ecaf8"></a><code>bfloat16.cuh · operator==</code> | <code>到达此返回位置 → (a.__x == b.__x)</code> |
| <a id="decision-eb74145f4746"></a><code>bfloat16.cuh · operator&gt;</code> | <code>到达此返回位置 → float(*this) &gt; float(other)</code> |
| <a id="decision-1972785461f6"></a><code>bfloat16.cuh · operator&gt;=</code> | <code>到达此返回位置 → float(*this) &gt;= float(other)</code> |
| <a id="decision-55fb0b82f476"></a><code>catch2_test_device_select_common.cuh · make_index_to_expected_partition_op</code> | <code>到达此返回位置 → index_to_expected_partition_op&lt;SelectedItT, RejectedItT&gt;{ expected_selected_it, expected_rejected_it, expected_num_selected}；expected_num_selected=调用者参数 std::int64_t expected_num_selected</code> |
| <a id="decision-0ff2e439fbf2"></a><code>catch2_test_device_select_common.cuh · operator</code> | <code>到达此返回位置 → (index &lt; static_cast&lt;OffsetT&gt;(expected_num_selected)) ? expected_selected_it&#91;index&#93; : expected_rejected_it&#91;index - expected_num_selected&#93;</code> <br> <code>到达此返回位置 → static_cast&lt;TargetT&gt;((x % mod) + (x / div))</code> |
| <a id="decision-0178b38b26b2"></a><code>cfd.cu · gettime</code> | <code>到达此返回位置 → duration_cast&lt;duration&lt;double&gt;&gt;(now).count()；now=system_clock::now().time_since_epoch()</code> |
| <a id="decision-551c9e1e76f7"></a><code>common.h · float_eq</code> | <code>到达此返回位置 → __bfloat162float(x) == __bfloat162float(y)</code> <br> <code>到达此返回位置 → __half2float(x) == __half2float(y)</code> |
| <a id="decision-8a725f5f8358"></a><code>complex.hpp · fma</code> | <code>到达此返回位置 → fma(c, a, b, c)</code> |
| <a id="decision-a2268e7f66ee"></a><code>cpu_timer.h · elapsed_ms</code> | <code>到达此返回位置 → static_cast&lt;int&gt;(ms.count())；ms=std::chrono::duration_cast&lt;std::chrono::milliseconds&gt;(duration)</code> |
| <a id="decision-50a3ad882794"></a><code>cpu_timer.h · elapsed_us</code> | <code>到达此返回位置 → static_cast&lt;std::uint64_t&gt;(us.count())；us=std::chrono::duration_cast&lt;std::chrono::microseconds&gt;(duration)</code> |
| <a id="decision-6116637024da"></a><code>definitions.h · operand</code> | <code>到达此返回位置 → op_map&#91;op&#93;；op_map={ std::pair{Operand::Floating, "f"}, std::pair{Operand::Unsigned, "u"}, std::pair{Operand::Signed, "s"}, std::pair{Operand::Bit, "b"}, }</code> |
| <a id="decision-1a62f2a94b4b"></a><code>definitions.h · operand_proxy_type</code> | <code>(op == Operand::Floating) / (sz == 32) → {"double"}</code> <br> <code>(op == Operand::Floating) / (sz == 32) → {"float"}</code> |
| <a id="decision-f561d7ac9a81"></a><code>error_code.inl · make_error_code</code> | <code>到达此返回位置 → error_code(static_cast&lt;int&gt;(e), generic_category())</code> |
| <a id="decision-7517d0875c62"></a><code>error_condition.inl · make_error_condition</code> | <code>到达此返回位置 → error_condition(static_cast&lt;int&gt;(e), generic_category())</code> |
| <a id="decision-6bd214dd9227"></a><code>event_error.h · default_error_condition</code> | <code>(event_errc::last_event_error &gt; static_cast&lt;event_errc&gt;(ev)) → make_error_condition(static_cast&lt;event_errc&gt;(ev))；ev=调用者参数 int ev</code> |
| <a id="decision-8279698138a7"></a><code>event_error.h · make_error_code</code> | <code>到达此返回位置 → error_code(static_cast&lt;int&gt;(e), event_category())</code> |
| <a id="decision-29a375d90d96"></a><code>event_error.h · make_error_condition</code> | <code>到达此返回位置 → error_condition(static_cast&lt;int&gt;(e), event_category())</code> |
| <a id="decision-37ceb8d4eafc"></a><code>event_error.h · message</code> | <code>(static_cast&lt;event_errc&gt;(ev)) → "unknown_event_error: an unknown error with a future " "object has occurred"</code> |
| <a id="decision-defdef758367"></a><code>execution_policy.h · &amp; derived_cast</code> | <code>到达此返回位置 → static_cast&lt;DerivedPolicy&amp;&gt;(x)</code> <br> <code>到达此返回位置 → static_cast&lt;const DerivedPolicy&amp;&gt;(x)</code> |
| <a id="decision-180874ce0162"></a><code>execution_policy.h · &amp; strip_const</code> | <code>到达此返回位置 → const_cast&lt;execution_policy_base&lt;DerivedPolicy&gt;&amp;&gt;(x)</code> |
| <a id="decision-3662a8bcdb1c"></a><code>format_string.h · format_string</code> | <code>到达此返回位置 → format_string_detail::format_string_imp(fmt, format_string_detail::unwrap(const_cast&lt;Args&amp;&gt;(args))...)</code> |
| <a id="decision-36ca4614c526"></a><code>format_string.h · format_string_imp</code> | <code>(static_cast&lt;std::size_t&gt;(ret) &lt; size) → std::string(local_buff.data())</code> |
| <a id="decision-6c9fc6278c32"></a><code>functional_placeholders_arithmetic.cu · operator</code> | <code>到达此返回位置 → static_cast&lt;T&gt;(+x)</code> |
| <a id="decision-e2614f7b9e4d"></a><code>general_copy.h · h</code> | <code>(::cuda::std::is_same_v&lt;thrust::detail::it_reference_t&lt;OI&gt;, void&gt;) → ::cuda::std::is_assignable_v&lt;thrust::detail::it_reference_t&lt;OI&gt;, thrust::detail::it_reference_t&lt;InputIterator&gt;&gt;</code> |
| <a id="decision-04eed907f6f3"></a><code>inner_product.h · apply</code> | <code>到达此返回位置 → static_cast&lt;DstType&gt;(src)</code> <br> <code>到达此返回位置 → static_cast&lt;int8_t&gt;(fmaxf(-128.f, fminf(127.f, src)))</code> <br> <code>到达此返回位置 → static_cast&lt;uint8_t&gt;(fmaxf(0.f, fminf(255.f, src)))</code> |
| <a id="decision-de4d05a7156a"></a><code>inner_product.h · inner_product&lt;Array&lt;bin1_t, 32&gt;, Array&lt;bin1_t, 32&gt;, int&gt;</code> | <code>到达此返回位置 → accum + c；accum=0</code> |
| <a id="decision-952c38087a6f"></a><code>many_read.cu · gettime</code> | <code>到达此返回位置 → duration_cast&lt;duration&lt;double&gt;&gt;(now).count()；now=system_clock::now().time_since_epoch()</code> |
| <a id="decision-1650d286b0c7"></a><code>offset_iterator.h · offset_value</code> | <code>(indirect_offset) → static_cast&lt;difference_type&gt;(*m_offset)</code> <br> <code>(indirect_offset) → static_cast&lt;difference_type&gt;(m_offset)</code> |
| <a id="decision-5777e9c3b0b1"></a><code>real.h · from_real</code> | <code>到达此返回位置 → static_cast&lt;T&gt;(x)</code> |
| <a id="decision-b31b61014e80"></a><code>relatively_equal.h · relatively_equal&lt;bfloat16_t&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-60a84466125a"></a><code>relatively_equal.h · relatively_equal&lt;double&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-54e86c8ed9cc"></a><code>relatively_equal.h · relatively_equal&lt;float&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-1f5f5ddc7b34"></a><code>relatively_equal.h · relatively_equal&lt;float_e2m1_t&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float&lt;float&gt;(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-35821c6f4781"></a><code>relatively_equal.h · relatively_equal&lt;float_e2m3_t&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float&lt;float&gt;(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-f6dbbb94b690"></a><code>relatively_equal.h · relatively_equal&lt;float_e3m2_t&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float&lt;float&gt;(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-e9ee93f2ef66"></a><code>relatively_equal.h · relatively_equal&lt;float_e4m3_t&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float&lt;float&gt;(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-d443e80172ea"></a><code>relatively_equal.h · relatively_equal&lt;float_e5m2_t&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float&lt;float&gt;(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-514e725d4f8b"></a><code>relatively_equal.h · relatively_equal&lt;float_ue4m3_t&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float&lt;float&gt;(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-bffc7934ea49"></a><code>relatively_equal.h · relatively_equal&lt;float_ue8m0_t&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float&lt;float&gt;(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-ffe9805be150"></a><code>relatively_equal.h · relatively_equal&lt;half_t&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-cb69ef3a8628"></a><code>relatively_equal.h · relatively_equal&lt;tfloat32_t&gt;</code> | <code>到达此返回位置 → detail::relatively_equal_float(a, b, epsilon, nonzero_floor)</code> |
| <a id="decision-bdba004cbe68"></a><code>type_traits.h · remove_negative_zero</code> | <code>到达此返回位置 → (x.raw() == 0x8000 ? half_t::bitcast(0) : x)</code> <br> <code>到达此返回位置 → complex&lt;double&gt;( real(x) == -0.0 ? 0.0 : real(x), imag(x) == -0.0 ? 0.0 : imag(x) )</code> <br> <code>到达此返回位置 → complex&lt;float&gt;( real(x) == -0.f ? 0.f : real(x), imag(x) == -0.f ? 0.f : imag(x) )</code> <br> <code>到达此返回位置 → complex&lt;half_t&gt;( real(x) == -0_hf ? 0_hf : real(x), imag(x) == -0_hf ? 0_hf : imag(x) )</code> |
| <a id="decision-f24b45fc9a52"></a><code>type_traits.h · to_device</code> | <code>到达此返回位置 → reinterpret_cast&lt;device_type const &amp;&gt;(x)</code> |
| <a id="decision-a2d5185d6012"></a><code>type_traits.h · to_print</code> | <code>到达此返回位置 → (uint32_t)x</code> |

固定源码示例。[bfloat16.cuh L103-L103](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c2h/include/c2h/bfloat16.cuh#L103-L103) · [bfloat16.cuh L124-L124](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c2h/include/c2h/bfloat16.cuh#L124-L124)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-f3eab47cc2c4"></a><code>boolean_testable.h · operator!</code> | <code>到达此返回位置 → BooleanTestable{!value_}</code> |
| <a id="decision-bde1c00ac6d5"></a><code>boolean_testable.h · operator!=</code> | <code>到达此返回位置 → !(lhs == rhs)</code> |
| <a id="decision-e2ef2085fd0a"></a><code>boolean_testable.h · operator==</code> | <code>到达此返回位置 → (lhs.value_ == rhs.value_)</code> <br> <code>到达此返回位置 → lhs.value_ == rhs.value_</code> |
| <a id="decision-da94457ba988"></a><code>catch2_test_device_scan.cuh · operator</code> | <code>到达此返回位置 → (a % 2) == (b % 2)</code> |
| <a id="decision-89ab822b6014"></a><code>catch2_test_device_select_common.cuh · operator</code> | <code>到达此返回位置 → (x % mod == 0) ? true : false</code> <br> <code>到达此返回位置 → a &lt; compare</code> <br> <code>到达此返回位置 → x * multiplier</code> |
| <a id="decision-6101bb4d99ac"></a><code>core_unit.cpp · main</code> | <code>到达此返回位置 → RUN_ALL_TESTS()</code> |
| <a id="decision-f84ec753e87e"></a><code>error_code.inl · &amp; operator&lt;&lt;</code> | <code>到达此返回位置 → os &lt;&lt; ec.category().name() &lt;&lt; ':' &lt;&lt; ec.value()</code> |
| <a id="decision-305139864666"></a><code>error_code.inl · error_code ::default_error_condition</code> | <code>到达此返回位置 → category().default_error_condition(value())</code> |
| <a id="decision-4e1471633e6e"></a><code>error_code.inl · error_code ::message</code> | <code>到达此返回位置 → category().message(value())</code> |
| <a id="decision-c32101abc249"></a><code>error_code.inl · error_code ::operator bool</code> | <code>到达此返回位置 → value() != 0</code> |
| <a id="decision-55a6f3c1e0be"></a><code>error_code.inl · operator!=</code> | <code>到达此返回位置 → !(lhs == rhs)</code> |
| <a id="decision-fe351cd4c7f7"></a><code>error_code.inl · operator==</code> | <code>到达此返回位置 → lhs.category().equivalent(lhs.value(), rhs) &#124;&#124; rhs.category().equivalent(lhs, rhs.value())</code> <br> <code>到达此返回位置 → lhs.category().operator==(rhs.category()) &amp;&amp; lhs.value() == rhs.value()</code> <br> <code>到达此返回位置 → rhs.category().equivalent(lhs.value(), lhs) &#124;&#124; lhs.category().equivalent(rhs, lhs.value())</code> |
| <a id="decision-e7a11d18888b"></a><code>error_condition.inl · error_condition ::message</code> | <code>到达此返回位置 → category().message(value())</code> |
| <a id="decision-0f857917489c"></a><code>error_condition.inl · error_condition ::operator bool</code> | <code>到达此返回位置 → value() != 0</code> |
| <a id="decision-32fa7221287e"></a><code>error_condition.inl · operator&lt;</code> | <code>到达此返回位置 → lhs.category().operator&lt;(rhs.category()) &#124;&#124; (lhs.category().operator==(rhs.category()) &amp;&amp; (lhs.value() &lt; rhs.value()))</code> |
| <a id="decision-1eadf6bbb8cb"></a><code>event_error.h · * name</code> | <code>到达此返回位置 → "event"</code> |
| <a id="decision-8f6f670cd21a"></a><code>event_error.h · default_error_condition</code> | <code>到达此返回位置 → system_category().default_error_condition(ev)；ev=调用者参数 int ev</code> |
| <a id="decision-0c9725b11d45"></a><code>event_error.h · operator&lt;</code> | <code>到达此返回位置 → lhs.code() &lt; rhs.code()</code> |
| <a id="decision-80520b62914b"></a><code>event_error.h · operator==</code> | <code>到达此返回位置 → lhs.code() == rhs.code()</code> |
| <a id="decision-f6ab272a915f"></a><code>fetch_ops.h · fetch_op_skip_v</code> | <code>到达此返回位置 → "constexpr auto __skip_v = 1</code> |
| <a id="decision-c9083068d8b2"></a><code>manifest.cpp · Manifest::initialize</code> | <code>到达此返回位置 → Status::kSuccess</code> |
| <a id="decision-d05588e59641"></a><code>msir.cuh · status_to_char</code> | <code>(status) → 'I'</code> <br> <code>(status) → 'M'</code> <br> <code>(status) → 'R'</code> <br> <code>(status) → 'S'</code> <br> <code>到达此返回位置 → 'U'</code> |
| <a id="decision-626926e35565"></a><code>msir.cuh · status_to_string</code> | <code>(status) → "REDUCTION"</code> <br> <code>(status) → "msir_state_id::invalid"</code> <br> <code>(status) → "msir_state_id::modified"</code> <br> <code>到达此返回位置 → "UNKNOWN"</code> |
| <a id="decision-563c0eb06f43"></a><code>performance_report.cpp · *disposition_status_color</code> | <code>(disposition) → SHELL_COLOR_GREEN()</code> <br> <code>(disposition) → SHELL_COLOR_RED()</code> <br> <code>到达此返回位置 → SHELL_COLOR_END()</code> |
| <a id="decision-6d3e6769bac2"></a><code>ptx_json_test_general.cu · &amp; fn</code> | <code>到达此返回位置 → ptx_json::id&lt;ptx_json::string("test-json-id")&gt;() = ptx_json::object&lt;(ptx_json::key&lt;"a"&gt;() = ptx_json::value&lt;1&gt;()), (ptx_json::key&lt;"b"&gt;() = ptx_json::value&lt;2&gt;()), (ptx_json::key&lt;"c"&gt;() = ptx_json::array&lt;1, 2, ptx_json::string("a")&gt;())&gt;()</code> |
| <a id="decision-aae5b1bd4486"></a><code>relatively_equal.h · relatively_equal</code> | <code>(a == b) / (a == zero &#124;&#124; b == zero &#124;&#124; abs_diff &lt; abs(nonzero_floor)) → abs_diff &lt; abs(epsilon * nonzero_floor)；abs_diff=abs(diff)</code> <br> <code>到达此返回位置 → abs_diff &lt; abs(epsilon) * (abs_A + abs_B)；abs_diff=abs(diff)；abs_A=abs(a)；abs_B=abs(b)</code> |
| <a id="decision-8917a0bbbc38"></a><code>test2_parallel_for_context.cu · x0</code> | <code>到达此返回位置 → sin((double) (i - j))</code> |
| <a id="decision-e402682c09b3"></a><code>test2_parallel_for_context.cu · y0</code> | <code>到达此返回位置 → cos((double) (i + j))</code> |
| <a id="decision-aef10b0a68d4"></a><code>test_cdp_variant_state.cu · main</code> | <code>到达此返回位置 → (TEST_LAUNCH == 0 &#124;&#124; TEST_LAUNCH == 2) ? EXIT_SUCCESS : EXIT_FAILURE</code> <br> <code>到达此返回位置 → (TEST_LAUNCH == 1) ? EXIT_SUCCESS : EXIT_FAILURE</code> |
| <a id="decision-ce5c4055cc50"></a><code>test_completion_signatures.cu · operator</code> | <code>到达此返回位置 → cuda::experimental::execution::__detail::__signature_disposition&lt;Sig&gt; == cuda::experimental::execution::__disposition::__value</code> |
| <a id="decision-8c955ddfaed4"></a><code>test_unit.cpp · main</code> | <code>到达此返回位置 → RUN_ALL_TESTS()</code> |
| <a id="decision-c732d4a5db9a"></a><code>test_unit_core.cpp · main</code> | <code>到达此返回位置 → RUN_ALL_TESTS()</code> |
| <a id="decision-cbf47d24c8c5"></a><code>test_util_vec.h · operator!=</code> | <code>到达此返回位置 → os</code> |
| <a id="decision-2d38fd96288f"></a><code>test_util_vec.h · operator+</code> | <code>到达此返回位置 → os</code> |
| <a id="decision-aeb5e36b44cd"></a><code>test_util_vec.h · operator&lt;</code> | <code>到达此返回位置 → os</code> |
| <a id="decision-8dd1d3084cf7"></a><code>test_util_vec.h · operator==</code> | <code>到达此返回位置 → os</code> |
| <a id="decision-a79c95597e54"></a><code>test_util_vec.h · operator&gt;</code> | <code>到达此返回位置 → os</code> |
| <a id="decision-a489278971f6"></a><code>testbed_utils.h · *to_string</code> | <code>(status) → "kErrorInternal"</code> <br> <code>(status) → "kErrorInvalidProblem"</code> <br> <code>(status) → "kErrorNotSupported"</code> <br> <code>(status) → "kInvalid"</code> <br> <code>(status) → "kSuccess"</code> <br> <code>到达此返回位置 → "invalid"</code> |
| <a id="decision-d446e596a580"></a><code>uses_alloc_types.h · checkConstruct</code> | <code>(form == UA_None) → value.template checkConstruct&lt;ArgTypes&amp;&amp;...&gt;(form, alloc)；alloc=调用者参数 TestType::CtorAlloc const&amp; alloc</code> |

固定源码示例。[test_util_vec.h L62-L62](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c2h/include/c2h/test_util_vec.h#L62-L62) · [test_util_vec.h L67-L67](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c2h/include/c2h/test_util_vec.h#L67-L67)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-714a0ba6b668"></a><code>cluster_sm100.hpp · initialize_preferred_cluster_launch</code> | <code>(cluster_dims_fallback.x * cluster_dims_fallback.y * cluster_dims_fallback.z &lt;= 0 &#124;&#124; cluster_dims_fallback.x * cluster_dims_fallback.y * cluster_dims_fallback.z &gt; 32) → false</code> <br> <code>(cluster_dims_preferred.x % cluster_dims_fallback.x != 0 &#124;&#124; cluster_dims_preferred.y % cluster_dims_fallback.y != 0 &#124;&#124; cluster_dims_preferred.z % cluster_dims_fallback.z != 0) → false</code> |
| <a id="decision-506492bdc031"></a><code>cluster_sm100.hpp · initialize_preferred_cluster_launch</code> | <code>(cluster_dims_preferred.x * cluster_dims_preferred.y * cluster_dims_preferred.z &lt;= 0 &#124;&#124; cluster_dims_preferred.x * cluster_dims_preferred.y * cluster_dims_preferred.z &gt; 32) → false</code> <br> <code>(cluster_dims_preferred.z != cluster_dims_fallback.z) → false</code> <br> <code>(grid_dims.x % cluster_dims_preferred.x != 0 &#124;&#124; grid_dims.y % cluster_dims_preferred.y != 0 &#124;&#124; grid_dims.z % cluster_dims_preferred.z != 0) → false</code> <br> <code>(grid_dims.y &gt; (1 &lt;&lt; 16) &#124;&#124; grid_dims.z &gt; (1 &lt;&lt; 16)) → false</code> <br> <code>到达此返回位置 → true</code> |
| <a id="decision-0b4b2b41aa8a"></a><code>dummy_scheduler.cuh · connect</code> | <code>到达此返回位置 → _opstate_t&lt;Rcvr&gt;(static_cast&lt;Rcvr&amp;&amp;&gt;(rcvr))</code> |
| <a id="decision-aacb1e140add"></a><code>dummy_scheduler.cuh · get_completion_signatures</code> | <code>到达此返回位置 → ex::completion_signatures&lt;ex::set_value_t()&gt;()</code> |
| <a id="decision-4fde4f7ccc30"></a><code>test_trampoline_scheduler.cu · connect</code> | <code>到达此返回位置 → operation&lt;Receiver&gt;{static_cast&lt;Receiver&amp;&amp;&gt;(rcvr), --*counter_}</code> |

固定源码示例。[dummy_scheduler.cuh L61-L61](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/test/execution/common/dummy_scheduler.cuh#L61-L61) · [dummy_scheduler.cuh L67-L67](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/test/execution/common/dummy_scheduler.cuh#L67-L67)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-aeb2bfe2197a"></a><code>bfloat16.cuh · &amp; operator&lt;&lt;</code> | <code>到达此返回位置 → out &lt;&lt; bfloat16_t(x)；out=调用者参数 std::ostream&amp; out</code> |
| <a id="decision-7632e035512f"></a><code>cfd.cu · deltasq</code> | <code>到达此返回位置 → ctx.wait(ldsq)；ldsq=ctx.logical_data(shape_of&lt;scalar_view&lt;double&gt;&gt;()).set_symbol("tmp_accumulator")</code> |
| <a id="decision-40093d3d43a4"></a><code>custom_type.h · &amp; operator&lt;&lt;</code> | <code>到达此返回位置 → os &lt;&lt; "{ " &lt;&lt; self.key &lt;&lt; ", " &lt;&lt; self.val &lt;&lt; " }"；os=调用者参数 std::ostream&amp; os</code> |
| <a id="decision-36ebeebe91df"></a><code>definitions.h · scope</code> | <code>到达此返回位置 → sco_map&#91;sco&#93;；sco_map={ std::pair{Scope::Thread, ""}, std::pair{Scope::Warp, ""}, std::pair{Scope::CTA, ".cta"}, std::pair{Scope::Cluster, ".cluster"}, std::pair{Scope::GPU, ".gpu"}, std::pair{Scope::System, ".sys"}, }</code> |
| <a id="decision-9071cd5cbdab"></a><code>definitions.h · scope_tag</code> | <code>到达此返回位置 → sco_map&#91;sco&#93;；sco_map={ std::pair{Scope::Thread, "__thread_scope_thread_tag"}, std::pair{Scope::Warp, ""}, std::pair{Scope::CTA, "__thread_scope_block_tag"}, std::pair{Scope::Cluster, "__thread_scope_cluster_tag"}, std::pair{Scope::GPU, "__thread_scope_device_tag"}, std::pair{Scope::System, "__thread_scope_system_tag"}, }</code> |
| <a id="decision-b9178f9b6848"></a><code>definitions.h · semantic</code> | <code>到达此返回位置 → sem_map&#91;sem&#93;；sem_map={ std::pair{Semantic::Relaxed, ".relaxed"}, std::pair{Semantic::Release, ".release"}, std::pair{Semantic::Acquire, ".acquire"}, std::pair{Semantic::Acq_Rel, ".acq_rel"}, std::pair{Semantic::Seq_Cst, ".sc"}, std::pair{Semantic::Volatile, ""}, }</code> |
| <a id="decision-5de886b3bf67"></a><code>definitions.h · semantic_tag</code> | <code>到达此返回位置 → sem_map&#91;sem&#93;；sem_map={ std::pair{Semantic::Relaxed, "__atomic_cuda_relaxed"}, std::pair{Semantic::Release, "__atomic_cuda_release"}, std::pair{Semantic::Acquire, "__atomic_cuda_acquire"}, std::pair{Semantic::Acq_Rel, "__atomic_cuda_acq_rel"}, std::pair{Semantic::Seq_Cst, "__atomic_cuda_seq_cst"}, std::pair{Semantic::Volatile, "__atomic_cuda_volatile"}, }</code> |
| <a id="decision-51e8c229fbbc"></a><code>event_error.h · message</code> | <code>(static_cast&lt;event_errc&gt;(ev)) → "no_content: an operation that requires a future to have content " "has been performed on future without any, e.g. a moved-from, " "default constructed, or `thrust::new_stream` constructed future " "(a future may have been consumed more than once)"</code> |
| <a id="decision-d77aec43216d"></a><code>event_error.h · message</code> | <code>(static_cast&lt;event_errc&gt;(ev)) → "no_state: an operation that requires an event or future to have " "a stream or content has been performed on a event or future " "without either, e.g. a moved-from or default constructed event " "or future (an event or future may have been consumed more than " "once)"</code> |
| <a id="decision-ef127ec03a84"></a><code>fence.h · membar_scope</code> | <code>到达此返回位置 → scope_map&#91;sco&#93;；scope_map=调用者参数 std::map scope_map</code> |
| <a id="decision-0676c7ef2aa7"></a><code>fetch_ops.h · fetch_op_skip_v</code> | <code>(fetch_op == "add") → "constexpr auto __skip_v = __atomic_ptr_skip_t&lt;_Type&gt;::__skip</code> |
| <a id="decision-400c0c4a2018"></a><code>ld_st.h · semantic_ld_st</code> | <code>到达此返回位置 → sem_map&#91;sem&#93;；sem_map={ std::pair{Semantic::Relaxed, ".relaxed"}, std::pair{Semantic::Release, ".release"}, std::pair{Semantic::Acquire, ".acquire"}, std::pair{Semantic::Volatile, ".volatile"}, }</code> |
| <a id="decision-5d38b8712748"></a><code>manifest.cpp · Manifest::release</code> | <code>到达此返回位置 → Status::kSuccess</code> |
| <a id="decision-60d9cc9329d4"></a><code>performance_report.cpp · &amp; print_junit_result_property_</code> | <code>到达此返回位置 → os &lt;&lt; " &lt;property name=\"" &lt;&lt; name &lt;&lt; "\" value=\"" &lt;&lt; property &lt;&lt; "\" /&gt;" &lt;&lt; std::endl；os=调用者参数 std::ostream &amp; os；name=调用者参数 const std::string &amp; name</code> |
| <a id="decision-84cdb47ced84"></a><code>private_constructor.h · &amp; operator&lt;&lt;</code> | <code>到达此返回位置 → os &lt;&lt; foo.get()；os=调用者参数 std::ostream&amp; os</code> |
| <a id="decision-f1de8fdacaec"></a><code>stdexec_stream.cu</code> | <code>到达此返回位置 → i + 1</code> |

固定源码示例。[bfloat16.cuh L211-L211](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c2h/include/c2h/bfloat16.cuh#L211-L211) · [custom_type.h L27-L27](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c2h/include/c2h/custom_type.h#L27-L27)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4ac7b220bf64"></a><code>01-axpy-launch-ranges-cg.cu · X0</code> | <code>到达此返回位置 → sin((double) i)</code> |
| <a id="decision-070707860e02"></a><code>01-axpy-launch-ranges-cg.cu · Y0</code> | <code>到达此返回位置 → cos((double) i)</code> |
| <a id="decision-caef6fb0088f"></a><code>Counter.h · operator</code> | <code>到达此返回位置 → std::hash&lt;T&gt;()(x.get())</code> |
| <a id="decision-5f59cc4ea72f"></a><code>Counter.h · operator&lt;</code> | <code>到达此返回位置 → data_ &lt; x.data_</code> |
| <a id="decision-4114d43e2057"></a><code>Counter.h · operator==</code> | <code>到达此返回位置 → data_ == x.data_</code> |
| <a id="decision-4f9d13219259"></a><code>DefaultOnly.h · operator&lt;</code> | <code>到达此返回位置 → x.data_ &lt; y.data_</code> |
| <a id="decision-97beeda17c2e"></a><code>DefaultOnly.h · operator==</code> | <code>到达此返回位置 → x.data_ == y.data_</code> |
| <a id="decision-8c2ef27afa28"></a><code>MonteCarlo_gold.cu · CPU_endCallValue</code> | <code>到达此返回位置 → (callValue &gt; 0) ? callValue : 0；callValue=S * exp(MuByT + VBySqrtT * r) - X</code> |
| <a id="decision-48b66674321d"></a><code>arithmetic.h · CheckSubsumption</code> | <code>到达此返回位置 → cuda::std::is_signed_v&lt;I&gt;</code> <br> <code>到达此返回位置 → cuda::std::is_unsigned_v&lt;I&gt;</code> |
| <a id="decision-e7b5a32cd422"></a><code>assume_attribute.pass.cpp · f</code> | <code>到达此返回位置 → x &gt; 3</code> |
| <a id="decision-d594353b5eec"></a><code>bernoulli.pass.cpp · operator</code> | <code>(x &lt; 0) → 0.0</code> <br> <code>(x &lt; 1) → 1.0 - p.p()</code> <br> <code>到达此返回位置 → 1.0</code> |
| <a id="decision-f1c57fb68f60"></a><code>binary_fhe.cu · circuit</code> | <code>到达此返回位置 → (~((a &#124; ~b) &amp; (~a &#124; b)))</code> |
| <a id="decision-735d06a77249"></a><code>cfd.cu · colfunc</code> | <code>(absx &gt; x2) / (absx &lt; x1) → 1.0</code> <br> <code>(absx &gt; x2) / (absx &lt; x1) → 1.0 - pow((absx - x1) / (x2 - x1), 2)；absx=fabs(x)；x1=0.2；x2=0.5</code> <br> <code>(absx &gt; x2) → 0.0</code> |
| <a id="decision-0547470e6cbb"></a><code>command_list_mixins.h · operator-&gt;</code> | <code>到达此返回位置 → mixin_all&lt;Types...&gt;{c}</code> |
| <a id="decision-bd88e122f3b1"></a><code>convolution.h · toCoord</code> | <code>到达此返回位置 → make_Coord(kN, kH, kW, kC)</code> <br> <code>到达此返回位置 → make_Coord(kU, kV)</code> |
| <a id="decision-8fa7b3061390"></a><code>coord.h · make_Coord</code> | <code>到达此返回位置 → Coord&lt;1, T&gt;(values)</code> <br> <code>到达此返回位置 → Coord&lt;2, T&gt;(values)</code> <br> <code>到达此返回位置 → Coord&lt;3, T&gt;(values)</code> <br> <code>到达此返回位置 → Coord&lt;4, T&gt;(values)</code> <br> <code>到达此返回位置 → Coord&lt;5, T&gt;(values)</code> |
| <a id="decision-1c8fb1df8fd7"></a><code>coord.h · operator!=</code> | <code>到达此返回位置 → !(*this == b)</code> |
| <a id="decision-72eb59a23244"></a><code>coord.h · operator*</code> | <code>到达此返回位置 → coord</code> |
| <a id="decision-3d70239e0dc1"></a><code>coord.h · operator/</code> | <code>到达此返回位置 → coord</code> |
| <a id="decision-cc6364689a95"></a><code>coord.h · operator&gt;</code> | <code>到达此返回位置 → !(*this &lt;= b)</code> |
| <a id="decision-3522db25917a"></a><code>coord.h · operator&gt;=</code> | <code>到达此返回位置 → !(*this &lt; b)</code> |
| <a id="decision-86132d263a1f"></a><code>copy.h · copy</code> | <code>(::cuda::std::is_convertible_v&lt;traversal, random_access_traversal_tag&gt;) → system::detail::〈x〉::copy(exec, first, last, result)；x 取 generic、sequential</code> |
| <a id="decision-302a81dc8ea6"></a><code>copy.h · copy_n</code> | <code>(::cuda::std::is_convertible_v&lt;traversal, random_access_traversal_tag&gt;) → system::detail::〈x〉::copy_n(exec, first, n, result)；x 取 generic、sequential</code> |
| <a id="decision-842397d3724c"></a><code>coroutine_types.h · &amp; operator*</code> | <code>到达此返回位置 → _Coro.promise().current_value</code> |
| <a id="decision-e8b0b2cab632"></a><code>coroutine_types.h · * operator-&gt;</code> | <code>到达此返回位置 → &amp;(operator*())</code> |
| <a id="decision-0446254a7a8a"></a><code>coroutine_types.h · begin</code> | <code>到达此返回位置 → {p, p.done()}</code> |
| <a id="decision-9de15d6a6ddb"></a><code>coroutine_types.h · end</code> | <code>到达此返回位置 → {p, true}</code> |
| <a id="decision-005f90d36556"></a><code>coroutine_types.h · get_return_object</code> | <code>到达此返回位置 → generator{this}</code> |
| <a id="decision-0bec02add023"></a><code>coroutine_types.h · operator!=</code> | <code>到达此返回位置 → !(*this == _Right)</code> |
| <a id="decision-1cc5b12f03f0"></a><code>coroutine_types.h · operator==</code> | <code>到达此返回位置 → _Done == _Right._Done</code> |
| <a id="decision-38914af7dc5f"></a><code>custom_type.h · operator!=</code> | <code>到达此返回位置 → !(lhs == rhs)</code> |
| <a id="decision-41bfa49ddd41"></a><code>custom_type.h · operator&lt;</code> | <code>到达此返回位置 → lhs.key &lt; rhs.key</code> <br> <code>到达此返回位置 → lhs.key == rhs.key ? lhs.val &lt; rhs.val : lhs.key &lt; rhs.key</code> |
| <a id="decision-3158a6bc3331"></a><code>custom_type.h · operator==</code> | <code>到达此返回位置 → lhs.key == rhs.key &amp;&amp; lhs.val == rhs.val</code> |
| <a id="decision-ad97c007b668"></a><code>custom_type.h · operator&gt;</code> | <code>到达此返回位置 → lhs.key == rhs.key ? lhs.val &gt; rhs.val : lhs.key &gt; rhs.key</code> <br> <code>到达此返回位置 → lhs.key &gt; rhs.key</code> |
| <a id="decision-39ad463151ee"></a><code>cutlass_profiler.cu · CutlassProfiler::operator</code> | <code>(options_.execution_mode == ExecutionMode::kProfile &#124;&#124; options_.execution_mode == ExecutionMode::kDryRun &#124;&#124; options_.execution_mode == ExecutionMode::kTrace) → profile_()</code> |
| <a id="decision-30a91e5d5c80"></a><code>definitions.h · constraints</code> | <code>(sz == 16) → constraint_map&#91;sz&#93;&#91;op&#93;；constraint_map=调用者参数 std::map constraint_map；sz=调用者参数 size_t sz</code> <br> <code>(sz == 16) → {"h"}</code> |
| <a id="decision-90db0f39fb42"></a><code>definitions.h · mmio</code> | <code>到达此返回位置 → mmio_map&#91;std::underlying_type_t&lt;Mmio&gt;(m)&#93;</code> |
| <a id="decision-7d6c7d39e744"></a><code>definitions.h · mmio_tag</code> | <code>到达此返回位置 → mmio_map&#91;std::underlying_type_t&lt;Mmio&gt;(m)&#93;</code> |
| <a id="decision-055712dc432c"></a><code>enumerated_types.cpp · *to_string</code> | <code>到达此返回位置 → pretty ? "Invalid" : "invalid"</code> |
| <a id="decision-1af9b67523bf"></a><code>enumerated_types.cpp · from_string&lt;AlgorithmMode&gt;</code> | <code>到达此返回位置 → AlgorithmMode::kInvalid</code> |
| <a id="decision-e2a6e6f8cda3"></a><code>enumerated_types.cpp · from_string&lt;ArgumentTypeID&gt;</code> | <code>到达此返回位置 → ArgumentTypeID::kInvalid</code> |
| <a id="decision-7a8ecfb10f88"></a><code>enumerated_types.cpp · from_string&lt;Disposition&gt;</code> | <code>到达此返回位置 → Disposition::kInvalid</code> |
| <a id="decision-ef572872ba6d"></a><code>enumerated_types.cpp · from_string&lt;ExecutionMode&gt;</code> | <code>到达此返回位置 → ExecutionMode::kInvalid</code> |
| <a id="decision-dabd8b33238c"></a><code>exec_affinity.cuh · has_affinity</code> | <code>到达此返回位置 → !s.empty()</code> |
| <a id="decision-a12c493a6ae3"></a><code>fdtd.cu · Source</code> | <code>到达此返回位置 → sin(k * x - omega * t)；omega=(2 * pi * freq)</code> |
| <a id="decision-212451374dd5"></a><code>fdtd_acc.cpp · Source</code> | <code>到达此返回位置 → sin(k * x - omega * t)；omega=(2 * pi * freq)</code> |
| <a id="decision-d12cc1e578b0"></a><code>fdtd_mgpu.cu · Source</code> | <code>到达此返回位置 → sin(k * x - omega * t)；omega=(2 * pi * freq)</code> |
| <a id="decision-b18a0fd45a6f"></a><code>fisher_f.pass.cpp · operator</code> | <code>(x &lt;= 0) → 0.0</code> <br> <code>到达此返回位置 → incomplete_beta(m_val / 2.0, n_val / 2.0, z)；m_val=p.m()；n_val=p.n()</code> |
| <a id="decision-6a56908467da"></a><code>format_string.h · format_string_imp</code> | <code>到达此返回位置 → std::string(buff_ptr.get())；buff_ptr=std::unique_ptr&lt;char&#91;&#93;&gt;(new char&#91;size&#93;)</code> |
| <a id="decision-7a15cda5679c"></a><code>freeze_for_graph.cu · X0</code> | <code>到达此返回位置 → 17 * i + 45</code> |
| <a id="decision-dbd7416239ef"></a><code>functional_placeholders_compound_assignment.cu · &amp; operator</code> | <code>到达此返回位置 → ++x</code> <br> <code>到达此返回位置 → --x</code> <br> <code>到达此返回位置 → lhs %= rhs</code> <br> <code>到达此返回位置 → lhs &amp;= rhs</code> <br> <code>到达此返回位置 → lhs *= rhs</code> <br> <code>到达此返回位置 → lhs += rhs</code> <br> <code>到达此返回位置 → lhs -= rhs</code> |
| <a id="decision-326c05b3da37"></a><code>functional_placeholders_compound_assignment.cu · &amp; operator</code> | <code>到达此返回位置 → lhs /= rhs</code> <br> <code>到达此返回位置 → lhs &lt;&lt;= rhs</code> <br> <code>到达此返回位置 → lhs &gt;&gt;= rhs</code> <br> <code>到达此返回位置 → lhs ^= rhs</code> <br> <code>到达此返回位置 → lhs &#124;= rhs</code> |
| <a id="decision-d84508e7b755"></a><code>functional_placeholders_compound_assignment.cu · operator</code> | <code>到达此返回位置 → x++</code> <br> <code>到达此返回位置 → x--</code> |
| <a id="decision-6a5f4df39990"></a><code>gemm_with_weight_prefetch_commandline.hpp · effective_bandwidth</code> | <code>到达此返回位置 → gb_total / runtime_s；gb_total=(bytes_in + bytes_out) / kBytesPerGiB</code> |
| <a id="decision-6d9a9fc92de5"></a><code>gemm_with_weight_prefetch_commandline.hpp · gflops</code> | <code>到达此返回位置 → gflop / runtime_s；gflop=double(flop) / double(1.0e9)</code> |
| <a id="decision-9075f87bf554"></a><code>getenv_cache.cuh · * cached_getenv</code> | <code>(auto it = cache.find(name); it != cache.end()) → it-&gt;second.c_str()</code> |
| <a id="decision-9144a12364cb"></a><code>graph_tmp_data.cu · X0</code> | <code>到达此返回位置 → sin((double) i)</code> |
| <a id="decision-a6c5d9154473"></a><code>green_ctx_view.cuh · operator</code> | <code>到达此返回位置 → hash_all(k.g_ctx, k.pool, k.devid)</code> |
| <a id="decision-4e621905e174"></a><code>green_ctx_view.cuh · operator&lt;</code> | <code>(g_ctx != other.g_ctx) → g_ctx &lt; other.g_ctx</code> <br> <code>(pool.get() != other.pool.get()) → pool.get() &lt; other.pool.get()</code> <br> <code>到达此返回位置 → devid &lt; other.devid</code> |
| <a id="decision-38e330d47c4e"></a><code>green_ctx_view.cuh · operator==</code> | <code>到达此返回位置 → (g_ctx == other.g_ctx) &amp;&amp; (pool.get() == other.pool.get()) &amp;&amp; (devid == other.devid)</code> |
| <a id="decision-d2b1ee57cde7"></a><code>hopper_fp8_commandline.hpp · gflops</code> | <code>到达此返回位置 → gflop / runtime_s；gflop=double(flop) / double(1.0e9)</code> |
| <a id="decision-73030f4d419d"></a><code>inner_product.h · inner_product</code> | <code>到达此返回位置 → Ctype(a) * Ctype(b) + c</code> |
| <a id="decision-5d0339fe3ccd"></a><code>is_transparent.h · operator</code> | <code>到达此返回位置 → std::forward&lt;T&gt;(t) &lt; std::forward&lt;U&gt;(u)</code> |
| <a id="decision-87962070218c"></a><code>is_transparent.h · operator&lt;</code> | <code>到达此返回位置 → rhs &lt; lhs.get()；rhs=调用者参数 int rhs</code> <br> <code>到达此返回位置 → rhs.get() &lt; lhs.get()</code> <br> <code>到达此返回位置 → rhs.get() &lt; lhs；lhs=调用者参数 int lhs</code> |
| <a id="decision-7b797ae3f3af"></a><code>jaccard.cu · binary_search</code> | <code>到达此返回位置 → -1</code> |
| <a id="decision-9133dab30d2c"></a><code>json.cuh · &amp; operator=</code> | <code>到达此返回位置 → reify&lt;string( "\ncccl.ptx_json.begin(", value&lt;Tag&gt;::emit(), ")", V::emit(), "cccl.ptx_json.end(", value&lt;Tag&gt;::emit(), ")\n")&gt;</code> |
| <a id="decision-427094e5e57a"></a><code>ld_st.h · scope_ld_st</code> | <code>到达此返回位置 → scope(sco)</code> |
| <a id="decision-ea14ffd8a4b7"></a><code>main.cpp · main</code> | <code>到达此返回位置 → profiler()；profiler=options</code> |
| <a id="decision-63fbdc1126a6"></a><code>matrix_coord.h · &amp; column</code> | <code>到达此返回位置 → this-&gt;at(kColumn)</code> |
| <a id="decision-91d5118899c6"></a><code>matrix_coord.h · &amp; row</code> | <code>到达此返回位置 → this-&gt;at(kRow)</code> |
| <a id="decision-16d6056ce0eb"></a><code>matrix_coord.h · operator*</code> | <code>到达此返回位置 → MatrixCoord(Base::operator*(b))</code> |
| <a id="decision-e56f2b563c50"></a><code>matrix_coord.h · operator+</code> | <code>到达此返回位置 → MatrixCoord(Base::operator+(b))</code> |
| <a id="decision-c13bf7593e3f"></a><code>matrix_coord.h · operator-</code> | <code>到达此返回位置 → MatrixCoord(Base::operator-(b))</code> |
| <a id="decision-65f7c63ba8f6"></a><code>matrix_coord.h · operator/</code> | <code>到达此返回位置 → MatrixCoord(Base::operator/(b))</code> |
| <a id="decision-35f458e0fdac"></a><code>move.fail.cpp · csource</code> | <code>到达此返回位置 → move_only()</code> |
| <a id="decision-6240b5462448"></a><code>move.fail.cpp · source</code> | <code>到达此返回位置 → move_only()</code> |
| <a id="decision-e8c32585c19c"></a><code>no_specializations.pass.cpp · function</code> | <code>到达此返回位置 → T{0}</code> |
| <a id="decision-22c8714e26af"></a><code>numeric_size.h · bits_to_bytes</code> | <code>到达此返回位置 → (R(bits) + R(7)) / R(8)</code> |
| <a id="decision-d4128cf2a764"></a><code>numeric_size.h · bytes_to_bits</code> | <code>到达此返回位置 → R(bytes) * R(8)</code> |
| <a id="decision-363e1c84331b"></a><code>nvtx_policy.h · should_enable_nvtx_for_policy</code> | <code>到达此返回位置 → !::cuda::std::is_base_of_v&lt;thrust::system::detail::sequential::execution_policy&lt;Policy&gt;, Policy&gt;；Policy=::cuda::std::decay_t&lt;DerivedPolicy&gt;</code> |
| <a id="decision-0518cb24cdad"></a><code>parallel_for_2D.cu · x0</code> | <code>到达此返回位置 → sin((double) (i - j))</code> |
| <a id="decision-896bcefabe5c"></a><code>parallel_for_2D.cu · y0</code> | <code>到达此返回位置 → cos((double) (i + j))</code> |
| <a id="decision-e683a62dba6d"></a><code>performance_report.cpp · operator</code> | <code>到达此返回位置 → (a_flops_per_byte &lt; b_flops_per_byte)；a_flops_per_byte=double(a.flops) / double(a.bytes)；b_flops_per_byte=double(b.flops) / double(b.bytes)</code> <br> <code>到达此返回位置 → a.gflops_per_sec() &gt; b.gflops_per_sec()</code> |
| <a id="decision-aa5ffc246a63"></a><code>performance_result.h · gbytes_per_sec</code> | <code>到达此返回位置 → double(bytes) / double(1 &lt;&lt; 30) / runtime * 1000.0</code> |
| <a id="decision-a69920ab6e30"></a><code>performance_result.h · gflops_per_sec</code> | <code>到达此返回位置 → double(flops) / runtime / 1.0e6</code> |
| <a id="decision-fdcfcded3913"></a><code>performance_result.h · good</code> | <code>到达此返回位置 → runtime &gt; 0</code> |
| <a id="decision-0da6b7c43d63"></a><code>pitch_linear_coord.h · &amp; contiguous</code> | <code>到达此返回位置 → this-&gt;at(kContiguous)</code> |
| <a id="decision-283eb3d4eb85"></a><code>pitch_linear_coord.h · operator*</code> | <code>到达此返回位置 → PitchLinearCoord(Base::operator*(b))</code> |
| <a id="decision-03ebc74983fa"></a><code>pitch_linear_coord.h · operator+</code> | <code>到达此返回位置 → PitchLinearCoord(Base::operator+(b))</code> |
| <a id="decision-0c858ca1b43f"></a><code>pitch_linear_coord.h · operator-</code> | <code>到达此返回位置 → PitchLinearCoord(-at(0), -at(1))</code> <br> <code>到达此返回位置 → PitchLinearCoord(Base::operator-(b))</code> |
| <a id="decision-335d0a356c37"></a><code>pitch_linear_coord.h · operator/</code> | <code>到达此返回位置 → PitchLinearCoord(Base::operator/(b))</code> |
| <a id="decision-cd663179af99"></a><code>platform_support.h · get_wide_temp_file_name</code> | <code>到达此返回位置 → std::wstring_convert&lt;std::codecvt_utf8_utf16&lt;wchar_t&gt;&gt;().from_bytes(get_temp_file_name())</code> |
| <a id="decision-e43d5c0466ae"></a><code>pow_2.hpp · operator *</code> | <code>(N &amp; (N - 1) == 0) → Pow2{n * N}</code> <br> <code>到达此返回位置 → n * N</code> <br> <code>到达此返回位置 → n * b</code> |
| <a id="decision-4065b934e0d2"></a><code>pow_2.hpp · operator%</code> | <code>到达此返回位置 → a &amp; (b.n - 1)</code> |
| <a id="decision-2c24b57fa4d9"></a><code>pow_2.hpp · operator/</code> | <code>到达此返回位置 → a &gt;&gt; b.log2_n</code> |
| <a id="decision-3327e65c51df"></a><code>pow_2.hpp · operator&lt;</code> | <code>到达此返回位置 → a &lt; b.n</code> |
| <a id="decision-073e903cf3d9"></a><code>private_constructor.h · make</code> | <code>到达此返回位置 → PrivateConstructor(v)</code> |
| <a id="decision-3333c494de03"></a><code>private_constructor.h · operator&lt;</code> | <code>到达此返回位置 → lhs &lt; rhs.get()；lhs=调用者参数 int lhs</code> <br> <code>到达此返回位置 → lhs.get() &lt; rhs.get()</code> <br> <code>到达此返回位置 → lhs.get() &lt; rhs；rhs=调用者参数 int rhs</code> |
| <a id="decision-501ab941db55"></a><code>ptx-json-parser.cuh · parse</code> | <code>到达此返回位置 → nlohmann::json::parse(std::ranges::end(open_location), std::ranges::begin(close_location), nullptr, true, true)；parse=调用者参数 nlohmann::json parse</code> |
| <a id="decision-038e09604833"></a><code>real.h · from_real</code> | <code>到达此返回位置 → T(r)</code> |
| <a id="decision-6b60fc5f088f"></a><code>real.hpp · fma</code> | <code>到达此返回位置 → fma(c, a, b, c)</code> |
| <a id="decision-9f120a0bc977"></a><code>retag.h · reinterpret_tag</code> | <code>到达此返回位置 → pointer&lt;T, Tag&gt;(ptr)</code> <br> <code>到达此返回位置 → reinterpret_tag&lt;Tag&gt;(iter.base())</code> <br> <code>到达此返回位置 → reinterpret_tag&lt;Tag&gt;(ptr.get())</code> |
| <a id="decision-d4e267cadf18"></a><code>retag.h · retag</code> | <code>到达此返回位置 → reinterpret_tag&lt;Tag&gt;(iter)</code> <br> <code>到达此返回位置 → reinterpret_tag&lt;Tag&gt;(ptr)</code> |
| <a id="decision-3ac08cea5809"></a><code>source_location.cuh · operator</code> | <code>到达此返回位置 → lhs.file_name() == rhs.file_name() &amp;&amp; lhs.line() == rhs.line() &amp;&amp; lhs.column() == rhs.column() &amp;&amp; lhs.function_name() == rhs.function_name()；lhs=调用者参数 std::source_location&amp; lhs；rhs=调用者参数 std::source_location&amp; rhs</code> |
| <a id="decision-85cdd45040cc"></a><code>student_t.pass.cpp · operator</code> | <code>(x &gt;= 0) → 0.5 + 0.5 * beta_val；beta_val=incomplete_beta(0.5, n / 2.0, ratio)</code> <br> <code>(x &gt;= 0) → 0.5 - 0.5 * beta_val；beta_val=incomplete_beta(0.5, n / 2.0, ratio)</code> |
| <a id="decision-2e4bcb65dd6f"></a><code>tensor_predicate.hpp · operator</code> | <code>到达此返回位置 → fn_(coords...)</code> |
| <a id="decision-9abf2a303bbf"></a><code>tricount.cu · binary_search</code> | <code>到达此返回位置 → -1</code> |
| <a id="decision-d3d97d87113d"></a><code>try_catch_no_exceptions_device.runfail.cpp · * what</code> | <code>到达此返回位置 → "ExceptionBase"</code> |
| <a id="decision-3d2ed47699a0"></a><code>try_catch_no_exceptions_host.runfail.cpp · * what</code> | <code>到达此返回位置 → "ExceptionBase"</code> |
| <a id="decision-9c20a41298e6"></a><code>tuning_merge_sort.cuh · EncodedPolicy</code> | <code>到达此返回位置 → object&lt;key&lt;"MergeSortPolicy"&gt;() = MergeSort().EncodedPolicy()&gt;()</code> |
| <a id="decision-a09ce986ccff"></a><code>tuning_merge_sort.cuh · MakeMergeSortPolicyWrapper</code> | <code>到达此返回位置 → MergeSortPolicyWrapper&lt;PolicyT&gt;{policy}</code> |
| <a id="decision-f82704cb8656"></a><code>type_id.h · name</code> | <code>到达此返回位置 → demangle(m_id)</code> |
| <a id="decision-fecad0c4f386"></a><code>type_id.h · operator!=</code> | <code>到达此返回位置 → LHS.m_id != RHS.m_id</code> |
| <a id="decision-cd1d56e11678"></a><code>type_id.h · operator==</code> | <code>到达此返回位置 → LHS.m_id == RHS.m_id</code> |
| <a id="decision-bc8b6c1e2666"></a><code>type_traits.h · remove_negative_zero</code> | <code>到达此返回位置 → x == -0.0 ? 0.0 : x</code> <br> <code>到达此返回位置 → x == -0.f ? 0.f : x</code> |
| <a id="decision-bede55e1a6b0"></a><code>type_traits.h · to_device</code> | <code>到达此返回位置 → x</code> |
| <a id="decision-c75e88a6f08b"></a><code>type_traits.h · to_print</code> | <code>到达此返回位置 → (int)x</code> |
| <a id="decision-87382b24ef52"></a><code>uniform_real.pass.cpp · operator</code> | <code>(x &lt; a) → 0.0</code> <br> <code>(x &gt; b) → 1.0</code> <br> <code>到达此返回位置 → (x - a) / (b - a)</code> |
| <a id="decision-4adf0a253b05"></a><code>uses_alloc_types.h · * toString</code> | <code>(UA) → "UA_AllocArg"</code> <br> <code>(UA) → "UA_AllocLast"</code> <br> <code>(UA) → "UA_None"</code> |
| <a id="decision-8d12d4d2020c"></a><code>uses_alloc_types.h · checkConstruct</code> | <code>(form == UA_None) → value.template checkConstruct&lt;ArgTypes&amp;&amp;...&gt;(form)</code> <br> <code>到达此返回位置 → COMPARE_ALLOC_TYPE(expectType, constructor_called) &amp;&amp; COMPARE_TYPEID(args_id, ExpectID) &amp;&amp; has_alloc() &amp;&amp; expectAlloc == *get_alloc()；ExpectID=&amp;makeArgumentID&lt;ArgTypes...&gt;()</code> <br> <code>到达此返回位置 → COMPARE_ALLOC_TYPE(expectType, constructor_called) &amp;&amp; COMPARE_TYPEID(args_id, expectArgs)；expectArgs=&amp;makeArgumentID&lt;ArgTypes...&gt;()</code> <br> <code>到达此返回位置 → value.template checkConstruct&lt;ArgTypes&amp;&amp;...&gt;(form)</code> |
| <a id="decision-5cb06e15a3ba"></a><code>uses_alloc_types.h · checkConstructEquiv</code> | <code>到达此返回位置 → COMPARE_ALLOC_TYPE(constructor_called, O.constructor_called) &amp;&amp; COMPARE_TYPEID(args_id, O.args_id) &amp;&amp; (!has_alloc() &#124;&#124; *get_alloc() == *O.get_alloc())</code> |
| <a id="decision-2fcca8e25ed4"></a><code>uses_alloc_types.h · checkConstructionEquiv</code> | <code>到达此返回位置 → T.checkConstructEquiv(U)</code> |
| <a id="decision-d412d8191a4e"></a><code>version.h · getGitRevision</code> | <code>到达此返回位置 → "@CUTLASS_REVISION@"</code> |
| <a id="decision-aa31fb9ba10c"></a><code>version.h · getVersionBuild</code> | <code>到达此返回位置 → CUTLASS_BUILD + 0</code> |
| <a id="decision-db783a916b75"></a><code>void_interface.cuh · remove_void_interface</code> | <code>到达此返回位置 → tuple_transform(tpl, &#91;&#93;(auto&amp;&amp; e) { const auto&amp; probe = e</code> |

固定源码示例。[command_list_mixins.h L71-L71](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c/parallel/src/nvrtc/command_list_mixins.h#L71-L71) · [custom_type.h L108-L108](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c2h/include/c2h/custom_type.h#L108-L108)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-dde2e5eedb70"></a><code>aligned_buffer.h · data</code> | <code>到达此返回位置 → reinterpret_cast&lt;pointer&gt;(storage)</code> |
| <a id="decision-e88f3e82ee10"></a><code>aligned_buffer.h · empty</code> | <code>到达此返回位置 → !kCount</code> |
| <a id="decision-de22e0e7f03a"></a><code>asan_testing.h · is_contiguous_container_asan_correct</code> | <code>(std::is_same&lt;Alloc, std::allocator&lt;T&gt;&gt;::value &amp;&amp; c.data() != nullptr) → __sanitizer_verify_contiguous_container(c.data(), c.data() + c.size(), c.data() + c.capacity()) != 0</code> |
| <a id="decision-4694a1550432"></a><code>block_allocator.cuh · * allocate</code> | <code>到达此返回位置 → pimpl-&gt;allocate(bctx, memory_node, s, prereqs)</code> |
| <a id="decision-28dbcfc9e447"></a><code>block_allocator.cuh · deallocate</code> | <code>到达此返回位置 → pimpl-&gt;deallocate(bctx, memory_node, prereqs, ptr, sz)；sz=调用者参数 size_t sz</code> |
| <a id="decision-99a3ac16fac3"></a><code>block_allocator.cuh · deinit</code> | <code>到达此返回位置 → pimpl-&gt;deinit(bctx)</code> |
| <a id="decision-a9d7cd66ebb5"></a><code>catch2_test_device_select_if_vsmem.cu · operator</code> | <code>到达此返回位置 → a &lt; compare</code> |
| <a id="decision-77b4d767fe37"></a><code>enumerated_types.cpp · from_string&lt;SaveWorkspace&gt;</code> | <code>((str.compare(possible.text) == 0) &#124;&#124; (str.compare(possible.pretty) == 0)) → possible.enumerant</code> <br> <code>到达此返回位置 → SaveWorkspace::kInvalid</code> |
| <a id="decision-741973b9507e"></a><code>iterators.cpp · make_kernel_inout_iterator</code> | <code>到达此返回位置 → make_kernel_inout_iterator( offset_t, iter.alignment, iter.size, input_value_t, iter.dereference.name, iter.advance.name)；make_kernel_inout_iterator=调用者参数 std::string make_kernel_inout_iterator；offset_t=调用者参数 std::string_view offset_t；input_value_t=调用者参数 std::string_view input_value_t</code> |
| <a id="decision-df718f8fdceb"></a><code>iterators.cpp · make_kernel_inout_iterator</code> | <code>到达此返回位置 → std::format(in_out_template, diff_t, alignment, size, value_t, deref, advance)；in_out_template=R"XXX( extern "C" __device__ {1}* {2}(const void *self_ptr)；diff_t=调用者参数 std::string_view diff_t；alignment=调用者参数 size_t alignment；size=调用者参数 size_t size；value_t=调用者参数 std::string_view value_t；deref=调用者参数 std::string_view deref；advance=调用者参数 std::string_view advance</code> |
| <a id="decision-3f57695c673c"></a><code>iterators.cpp · make_kernel_input_iterator</code> | <code>到达此返回位置 → make_kernel_input_iterator( offset_t, iter.alignment, iter.size, iterator_name, input_value_t, iter.dereference.name, iter.advance.name)；make_kernel_input_iterator=调用者参数 std::string make_kernel_input_iterator；offset_t=调用者参数 std::string_view offset_t；iterator_name=调用者参数 std::string_view iterator_name；input_value_t=调用者参数 std::string_view input_value_t</code> |
| <a id="decision-4e322bb0247b"></a><code>iterators.cpp · make_kernel_input_iterator</code> | <code>到达此返回位置 → std::format(format_template, diff_t, alignment, size, value_t, deref, advance, iter_def)；diff_t=调用者参数 std::string_view diff_t；alignment=调用者参数 size_t alignment；size=调用者参数 size_t size；value_t=调用者参数 std::string_view value_t；deref=调用者参数 std::string_view deref；advance=调用者参数 std::string_view advance；iter_def=std::format(R"XXX( extern "C" __device__ void DEREF(const void *self_ptr, void* result)</code> |
| <a id="decision-2521b4daae1a"></a><code>iterators.cpp · make_kernel_output_iterator</code> | <code>到达此返回位置 → make_kernel_output_iterator( offset_t, iter.alignment, iter.size, iterator_name, input_value_t, iter.dereference.name, iter.advance.name)；make_kernel_output_iterator=调用者参数 std::string make_kernel_output_iterator；offset_t=调用者参数 std::string_view offset_t；iterator_name=调用者参数 std::string_view iterator_name；input_value_t=调用者参数 std::string_view input_value_t</code> |
| <a id="decision-8c8b6556a2d2"></a><code>iterators.cpp · make_kernel_output_iterator</code> | <code>到达此返回位置 → std::format(format_template, diff_t, alignment, size, value_t, deref, advance, iter_def)；diff_t=调用者参数 std::string_view diff_t；alignment=调用者参数 size_t alignment；size=调用者参数 size_t size；value_t=调用者参数 std::string_view value_t；deref=调用者参数 std::string_view deref；advance=调用者参数 std::string_view advance；iter_def=std::format(R"XXX( extern "C" __device__ void DEREF(void *self_ptr, const void* x)</code> |
| <a id="decision-953b3883e087"></a><code>msir.cuh · hash</code> | <code>到达此返回位置 → hash_all(allocated, (int) msir)</code> |
| <a id="decision-64a6f828c4bd"></a><code>msir.cuh · status_to_string</code> | <code>(status) → "msir_state_id::shared"</code> |
| <a id="decision-c4c5e0403bb2"></a><code>test_completion_signatures.cu · operator</code> | <code>到达此返回位置 → sizeof...(Sigs)</code> |
| <a id="decision-d0b1a344a5e0"></a><code>testbed_utils.h · *to_string</code> | <code>(status) → "kErrorMisalignedOperand"</code> <br> <code>(status) → "kErrorWorkspaceNull"</code> |
| <a id="decision-6419646ea218"></a><code>uncached_allocator.cuh · * allocate</code> | <code>到达此返回位置 → uncached.allocate(ctx, memory_node, s, prereqs)；uncached=ctx.get_uncached_allocator()</code> |
| <a id="decision-f1a0a0c6c455"></a><code>uncached_allocator.cuh · deinit</code> | <code>到达此返回位置 → event_list()</code> |
| <a id="decision-86d31e2ee953"></a><code>uncached_allocator.cuh · to_string</code> | <code>到达此返回位置 → "uncached block allocator (wrapper)"</code> |
| <a id="decision-5902d6343d68"></a><code>uses_alloc_types.h · getAllocatorFromPack</code> | <code>到达此返回位置 → UsesAllocatorTestBase::getAllocatorFromPackImp&lt;LArgs const&amp;...&gt;(args...)</code> |
| <a id="decision-5423d3755604"></a><code>uses_alloc_types.h · has_alloc</code> | <code>到达此返回位置 → alloc_store.get_allocator() != nullptr</code> |

固定源码示例。[iterators.cpp L140-L140](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c/parallel/src/kernels/iterators.cpp#L140-L140) · [iterators.cpp L151-L152](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c/parallel/src/kernels/iterators.cpp#L151-L152)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-f6b7804ac8b1"></a><code>arg_index_input_iterator.cuh · operator!=</code> | <code>到达此返回位置 → ((itr != rhs.itr) &#124;&#124; (offset != rhs.offset))</code> |
| <a id="decision-534420e15bb9"></a><code>arg_index_input_iterator.cuh · operator-</code> | <code>到达此返回位置 → offset - other.offset</code> |
| <a id="decision-013aae8a0698"></a><code>arg_index_input_iterator.cuh · operator-&gt;</code> | <code>到达此返回位置 → &amp;(*(*this))</code> |
| <a id="decision-e9221470ab37"></a><code>arg_index_input_iterator.cuh · operator==</code> | <code>到达此返回位置 → ((itr == rhs.itr) &amp;&amp; (offset == rhs.offset))</code> |
| <a id="decision-0a0ef30a7bbb"></a><code>command_line.h · parsed_argc</code> | <code>到达此返回位置 → (int)keys.size()</code> |
| <a id="decision-5416fec8566a"></a><code>constant_iterator.h · make_constant_iterator</code> | <code>到达此返回位置 → constant_iterator&lt;V&gt;(x, 0)</code> <br> <code>到达此返回位置 → constant_iterator&lt;ValueT, IndexT&gt;(x, i)</code> |
| <a id="decision-13e7b46f2f88"></a><code>coord.h · &amp; at</code> | <code>到达此返回位置 → idx&#91;Dim&#93;</code> <br> <code>到达此返回位置 → idx&#91;dim&#93;</code> |
| <a id="decision-250d9e319e86"></a><code>coord.h · Coord</code> | <code>到达此返回位置 → idx&#91;dim&#93;</code> |
| <a id="decision-12a87df17296"></a><code>cyclic_shape.cuh · &amp; operator*</code> | <code>(dimensions == 1) → current&#91;0&#93;</code> |
| <a id="decision-e0d60a3a6dd9"></a><code>cyclic_shape.cuh · apply</code> | <code>到达此返回位置 → cyclic_shape&lt;dimensions&gt;(begins, ends, strides)</code> <br> <code>到达此返回位置 → cyclic_shape&lt;dimensions&gt;(bounds)；dimensions=mdspan_shape_t::rank()</code> |
| <a id="decision-c53ea1faaef3"></a><code>cyclic_shape.cuh · begin</code> | <code>到达此返回位置 → iterator(*this)</code> |
| <a id="decision-1b1b3785fcee"></a><code>cyclic_shape.cuh · end</code> | <code>到达此返回位置 → iterator(*this, total_positions)；total_positions=1</code> |
| <a id="decision-f9cee981ab5c"></a><code>cyclic_shape.cuh · get_executor</code> | <code>到达此返回位置 → pos4(0)</code> |
| <a id="decision-c3641d516f11"></a><code>cyclic_shape.cuh · get_rank</code> | <code>到达此返回位置 → dimensions</code> |
| <a id="decision-efab0a7d1f17"></a><code>cyclic_shape.cuh · operator!=</code> | <code>到达此返回位置 → !(*this == other)</code> |
| <a id="decision-621ec34790a8"></a><code>cyclic_shape.cuh · operator==</code> | <code>到达此返回位置 → shape == other.shape &amp;&amp; index == other.index</code> |
| <a id="decision-67a8265985a0"></a><code>degree_centrality.cu · degree_centrality</code> | <code>到达此返回位置 → loffsets&#91;idx + 1&#93; - loffsets&#91;idx&#93;；idx=调用者参数 int idx</code> |
| <a id="decision-1f8d00fe1898"></a><code>discard_iterator.h · make_discard_iterator</code> | <code>到达此返回位置 → discard_iterator&lt;System&gt;{i}</code> |
| <a id="decision-3a0282161a23"></a><code>index_remat.h · RematerializeThreadIdxX</code> | <code>到达此返回位置 → threadIdx.x</code> |
| <a id="decision-4742e6d7ecb0"></a><code>index_remat.h · RematerializeThreadIdxY</code> | <code>到达此返回位置 → threadIdx.y</code> |
| <a id="decision-e5539d4c1b58"></a><code>index_remat.h · RematerializeThreadIdxZ</code> | <code>到达此返回位置 → threadIdx.z</code> |
| <a id="decision-a0cfecf1672f"></a><code>ld_st.h · scope_ld_st</code> | <code>(sem == Semantic::Volatile) → ""</code> |
| <a id="decision-9dbf9856dd68"></a><code>matrix_shape.h · toCoord</code> | <code>到达此返回位置 → make_Coord(kRow, kColumn)</code> |
| <a id="decision-1ce075b5d075"></a><code>offset_iterator.h · dereference</code> | <code>到达此返回位置 → *(this-&gt;base() + offset_value())</code> |
| <a id="decision-3304da20080f"></a><code>offset_iterator.h · difference_type distance_to</code> | <code>到达此返回位置 → (other.base() + other.offset_value()) - (this-&gt;base() + offset_value())</code> |
| <a id="decision-7d9055997b1b"></a><code>offset_iterator.h · equal</code> | <code>到达此返回位置 → this-&gt;base() + offset_value() == other.base() + other.offset_value()</code> |
| <a id="decision-3181603875e4"></a><code>pitch_linear_coord.h · &amp; strided</code> | <code>到达此返回位置 → this-&gt;at(kStrided)</code> |
| <a id="decision-71b29f9f3966"></a><code>retag.h · reinterpret_tag</code> | <code>到达此返回位置 → detail::tagged_iterator&lt;Iterator, Tag&gt;(iter)</code> |
| <a id="decision-dd68daf2cdab"></a><code>tabulate_output_iterator.h · make_tabulate_output_iterator</code> | <code>到达此返回位置 → tabulate_output_iterator&lt;BinaryFunction&gt;(fun)</code> |
| <a id="decision-c0071edc3de8"></a><code>testbed_utils.h · *to_string</code> | <code>(status) → "kErrorInvalidLayout"</code> |
| <a id="decision-dc35e416b741"></a><code>transform_input_output_iterator.h · dereference</code> | <code>到达此返回位置 → detail::transform_input_output_iterator_proxy&lt;InputFunction, OutputFunction, Iterator&gt;( this-&gt;base_reference(), input_function, output_function)</code> |
| <a id="decision-ea1456a7c526"></a><code>transform_input_output_iterator.h · make_transform_input_output_iterator</code> | <code>到达此返回位置 → transform_input_output_iterator&lt;InputFunction, OutputFunction, Iterator&gt;(io, input_function, output_function)</code> |
| <a id="decision-7f22808c724e"></a><code>transform_output_iterator.h · dereference</code> | <code>到达此返回位置 → detail::transform_output_iterator_proxy&lt;UnaryFunction, OutputIterator&gt;(this-&gt;base_reference(), fun)</code> |
| <a id="decision-73130d594504"></a><code>transform_output_iterator.h · make_transform_output_iterator</code> | <code>到达此返回位置 → transform_output_iterator&lt;UnaryFunction, OutputIterator&gt;(out, fun)</code> |
| <a id="decision-b0903f45b9d0"></a><code>tuning.cpp · nominal_4b_items_to_items</code> | <code>到达此返回位置 → std::clamp(nominal_4b_items_per_thread * 4 / key_size, 1, nominal_4b_items_per_thread)；nominal_4b_items_per_thread=调用者参数 int nominal_4b_items_per_thread；key_size=调用者参数 int key_size</code> |
| <a id="decision-eb00bee9751e"></a><code>type_id.h · &amp; makeArgumentID</code> | <code>到达此返回位置 → makeTypeIDImp&lt;ArgumentListID&lt;Args...&gt;&gt;()</code> |
| <a id="decision-4a49a5bf12c2"></a><code>type_id.h · &amp; makeTypeID</code> | <code>到达此返回位置 → makeTypeIDImp&lt;TypeWrapper&lt;T&gt;&gt;()</code> |

固定源码示例。[tuning.cpp L17-L17](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c/parallel/src/util/tuning.cpp#L17-L17) · [arg_index_input_iterator.cuh L191-L191](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/iterator/arg_index_input_iterator.cuh#L191-L191)
