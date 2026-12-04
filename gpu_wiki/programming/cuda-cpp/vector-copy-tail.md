# 四路向量 dot product · 怎样同时避免漏算和越界

同样是 FP32，标量 kernel 先检查 idx<N，再取一个元素；原向量 kernel 把 a[idx]、b[idx] 先作为 float4 读，再判断 idx<N。末尾没有四个可访问元素时，判断点积是否参与归约已经太晚。[标量路径](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/dot-product/dot_product.cu#L35-L55) · [float4 加载发生在谓词前](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/dot-product/dot_product.cu#L63-L86)

## 从公开 wrapper 追到尾块

每个线程取四个连续 FP32。以 source 的非二维 flatten 路径为例，grid 使用 ceil(N/256) 后再整除 4。N=1025 时得到一个 block，只处理 1024 个元素，漏掉第 1025 项。若仅把 grid 改成向上取整，第二个 block 仍会按 float4 读其不完整尾部。应在发出向量读之前保证地址满足对齐且四个元素均有效；再用单独的标量尾部，或者给输入提供并明确验证足够的 padding。两个输入要独立检查。[dtype、维数分支和元素数](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/dot-product/dot_product.cu#L251-L294)

## 一个能复现错误结果的可控输入

用一维长度 1025 的 A、B，前 1024 项均置 0，仅最后一项分别设 2 和 3。正确点积为 6，漏掉尾元素的路径会返回 0。另测相同张量向前偏移一个 float 的视图，以确认到 16 B 边界的真实对齐。作者 README 的 S=1024、K=1024 情况下，标量和四路向量报告分别约为 11.25 和 11.34 µs。那是整函数作者运行，只说明在该形状向量宽度并未带来可见加速；示例编译命令中的 Ada 不是这次采集的设备回显。[原命令和这一形状的计时](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/dot-product/README.md?plain=1#L12-L32)

[返回四路向量 dot product 专题](launch-and-data-movement.md#copy) · [GPU Wiki 目录](../../README.md)

<a id="source-c-sector"></a>

## 按旧示例能否断言第 2 段访问均为跨步？

取 blockDim.x=256，每个 warp 的 t=0…31 各取一个对齐起点的 FP32。旧式 idx=blockIdx.x*t+256 在 block 0 广播单个字、block 1 连续、block 2 步长 2，分别落入 1、4、8 个 32 B sector。先代入 block 和 lane，再判断访存模式；这些计数不含缓存命中或整核时长。 对照 idx=blockIdx.x×blockDim.x+threadIdx.x 时，blockDim.x=256 下三个块都只覆盖四个连续 sector。

[cuda-performance-fundamentals.md L19–30](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L19-L30)

<a id="source-c-aos"></a>

## 读取 Point3D.x 为何仍能合并部分请求？

32 个 lane 只读各点的 x，float x/y/z 连排、结构跨度 12 B、数组起点按 32 B 对齐。128 B 有效数据落在 12 个 sector；分列的 x 数组触及 4 个。读取 y/z、换对齐或改变访问宽度须重新算；一个 warp 发出的内存请求和触及的 sector 含义各异。

[cuda-performance-fundamentals.md L61–78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L61-L78)

<a id="source-c-bank"></a>

## 把 float tile[32][32] 改成 [32][33]，列读和行首向量对齐分别怎样？

按 32 个 4 B bank 的一次 warp 标量读计算，读不同的 tile[lane][c]，行距 32 字时 32 个地址在同一 bank；行距 33 时每个 bank 一个字。行距 2 时每 bank 两个不同字，同一地址则可广播。行距 33 是 132 B，即使行 0 有 16 B 对齐，行 1/2/3 的行首余数也是 4/8/12；移植 float4 行向量前应逐行验地址。

[cuda-performance-fundamentals.md L84–101](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L84-L101)

<a id="source-c-swizzle"></a>

## MMA 加载采用 swizzle 时，A 的生产和消费如何保持一致？

LeetCUDA 的 FP16 16 列 A tile 把每行分成起点 j=0、8 的两组，每组 8 个 half。映射取 ((j/8 XOR i/4) mod 2)×8，行 0–3 保留 (0,8)，4–7 交换到 (8,0)，8–11 保留，12–15 再互换。生产端 128-bit 写入和 ldmatrix 的行指针都用这一映射，B 的对应原子路径另核。它只映射组起点；不能拿返回值作为所有标量 j 的列号。

[hgemm_mma_swizzle.cu L291–305](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/swizzle/hgemm_mma_swizzle.cu#L291-L305)

<a id="source-p-ldsm"></a>

## README 中的 0 bank conflict 和 58.61 TFLOP/s 属于同一个设备窗吗？

原 NCU 文本为 1024³、设备字段仅 Device 0、CC 8.9。同一 grid 128×64、block 32 的 naive/swizzle，ldsm.sum 从 2097152 到 0；同一 grid 8×8、block 256 的 warp-tiled 两核从 2359296 到 0，模板末参也由 0,0 变 0,8。它们提供 LDSM 冲突计数而没有生产版本与两个对应时长。后续明确写 RTX 3080 Laptop 的 4096³、W=1、R=10 时间 0.00392888→0.00234496 s，约 1.68 倍；不能把两个窗口拼为同卡归因。

[README.md L23–69](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/swizzle/README.md?plain=1#L23-L69) · [hgemm_mma.cu L349–366](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/mma/basic/hgemm_mma.cu#L349-L366)

<a id="ldsm-control-windows"></a>

## 怎样用 load/store 两侧的 bank 指标对照 swizzle？

LeetCUDA 固定版示例同时出现采集命令注释、bank 计数和计时。先在采集端 --query-metrics 确认支持的 l1tex 指标名，分开读 shared load、store 和 LDSM 的冲突子项，再依 kernel/launch 的 grid、block、dtype 核计数。同一名称的 load 和 store 聚合列不可代换。保留注释或源码目标 sm_89 的示例没有独立测量值。1024³ 的 CC 8.9 冲突输出和另一个 RTX 3080 Laptop 4096³ 的 W=1、R=10 计时分别解读。

[hgemm_mma.cu L351](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/mma/basic/hgemm_mma.cu#L351-L352) · [hgemm_mma_stage.cu L1942](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/mma/basic/hgemm_mma_stage.cu#L1942-L2618) · [hgemm_mma_stage_swizzle.cu L639](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/mma/swizzle/hgemm_mma_stage_swizzle.cu#L639-L830) · [hgemm_mma_stage_tn_swizzle.cu L491](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/mma/swizzle/hgemm_mma_stage_tn_swizzle.cu#L491) · [hgemm_mma_stage_tn_swizzle_x2.cu L675](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/mma/swizzle/hgemm_mma_stage_tn_swizzle_x2.cu#L675) · [hgemm_mma_stage_tn_swizzle_x4.cu L722](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/mma/swizzle/hgemm_mma_stage_tn_swizzle_x4.cu#L722) · [bank_conflicts.md L1](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/nvidia-nsight/bank_conflicts.md?plain=1#L1-L70) · [README.md L9](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/swizzle/README.md?plain=1#L9-L26) · [hgemm_mma_swizzle.cu L563](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/swizzle/hgemm_mma_swizzle.cu#L563-L564)

<a id="static-swizzle-map"></a>

## 编译期选 swizzle 时，写入和读取需要共享什么？

用模板或 constexpr 决定同一布局的置换参数可省运行时参数计算。先验证写入和读取地址在同一映射上的互逆/对应关系，之后核元素宽度和不同 lane 的 bank；单独改其中一边会改变所读的逻辑元素。 [旧章原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/smem-swizzling-bank-conflicts.md?plain=1#L361-L372)

<a id="frozen-reference-cases-norm"></a>

## 在原实现中如何复查逐行与向量运算的输入范围与输出误差？

从需要验证的算子名找测试。每项保留原修订中的有限参数、跳过条件、调用/参考和明确写出的期望比较。参数元组是联动输入，多个独立 parametrize 的积仍受跳过条件限制。assert_close 的容差要作用于同一组实际值和参考值，两个输出（例如 logits 和更新后的 state）分别比。这里给出的是源码验收条件，设备支持、测试通过和可达吞吐需要对应运行回执。

<details>
<summary>flashinfer 的逐行与向量运算原用例（16 个）</summary>

<a id="test-contract-d7278c6b0b63"></a>

*test\_gate\_residual\_gamma\_beta\_bf16*　batch_size,seq_len=[(1, 1920), (1, 768), (2, 1920), (2, 768), (4, 1920)]。

这里执行的具名操作及参考包括 fused_dit_gate_residual_layernorm_gamma_beta、residual_ref.float、norm_fused.float、norm_ref.float。实际断言为 `torch.testing.assert_close(residual_fused.float(), residual_ref.float(), rtol=0.016, atol=1e-05)`；`torch.testing.assert_close(norm_fused.float(), norm_ref.float(), rtol=0.016, atol=1e-05)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/norm/test_fused_dit_layernorm.py#L134-L181)

<a id="test-contract-cefcddbb791b"></a>

*test\_gate\_residual\_scale\_shift\_bf16*　batch_size,seq_len=[(1, 1920), (1, 768), (2, 1920), (2, 768), (4, 1920)]。

这里执行的具名操作及参考包括 fused_dit_gate_residual_layernorm_scale_shift、residual_ref.float、norm_fused.float、norm_ref.float。实际断言为 `torch.testing.assert_close(residual_fused.float(), residual_ref.float(), rtol=0.016, atol=1e-05)`；`torch.testing.assert_close(norm_fused.float(), norm_ref.float(), rtol=0.016, atol=1e-05)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/norm/test_fused_dit_layernorm.py#L189-L234)

<a id="test-contract-f3aea5f67ef0"></a>

*test\_residual\_scale\_shift\_bf16*　batch_size,seq_len=[(1, 1920), (1, 768), (2, 1920), (2, 768), (4, 1920)]。

这里执行的具名操作及参考包括 fused_dit_residual_layernorm_scale_shift、residual_ref.float、norm_fused.float、norm_ref.float。实际断言为 `torch.testing.assert_close(residual_fused.float(), residual_ref.float(), rtol=0.016, atol=1e-05)`；`torch.testing.assert_close(norm_fused.float(), norm_ref.float(), rtol=0.016, atol=1e-05)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/norm/test_fused_dit_layernorm.py#L242-L285)

<a id="test-contract-f1f063d38a3e"></a>

*test\_norm*　batch_size=[1, 19, 99, 989]；hidden_size=[111, 500, 1024, 3072, 3584, 4096, 8192, 16384]；dtype=[torch.float16]；specify_out=[True, False]；enable_pdl=[True, False]；contiguous=[True, False]。 跳过/提前退出条件：enable_pdl and (not device_support_pdl(x.device))。

这里执行的具名操作及参考包括 llama_rms_norm、flashinfer.norm.rmsnorm。实际断言为 `torch.testing.assert_close(y_ref, y, rtol=0.001, atol=0.001)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_norm.py#L102-L127)

<a id="test-contract-04bcdd5976ed"></a>

*test\_norm\_quant*　batch_size=[1, 19, 99, 989]；hidden_size=[111, 500, 1024, 3072, 3584, 4096, 8192, 16384]；dtype=[torch.float16, torch.bfloat16]；quant_scale=[0.01, 1.0, 10.0]；enable_pdl=[True, False]；contiguous=[True, False]。 跳过/提前退出条件：enable_pdl and (not device_support_pdl(x.device))。

这里执行的具名操作及参考包括 llama_rms_norm_quant、flashinfer.norm.rmsnorm_quant、y_ref.float。实际断言为 `torch.testing.assert_close(y_ref.float(), y.float(), rtol=1, atol=1)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_norm.py#L130-L156)

<a id="test-contract-4bc23c734484"></a>

*test\_qknorm*　batch_size=[1, 19, 99, 989]；num_heads=[4, 7, 16]；head_dim=[64, 128, 256, 512]；dtype=[torch.float16]；specify_out=[True, False]；enable_pdl=[True, False]；contiguous=[True, False]。 跳过/提前退出条件：enable_pdl and (not device_support_pdl(x.device))。

这里执行的具名操作及参考包括 llama_rms_norm、flashinfer.norm.rmsnorm。实际断言为 `torch.testing.assert_close(y_ref, y, rtol=0.001, atol=0.001)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_norm.py#L159-L187)

<a id="test-contract-cc5c69b8e2de"></a>

*test\_fused\_add\_rmsnorm*　batch_size=[1, 19, 99, 989]；hidden_size=[111, 500, 1024, 3072, 3584, 4096, 8192, 16384]；dtype=[torch.float16]；enable_pdl=[True, False]；contiguous=[True, False]。 跳过/提前退出条件：enable_pdl and (not device_support_pdl(x.device))。

这里执行的具名操作及参考包括 fused_add_rms_norm、flashinfer.fused_add_rmsnorm。实际断言为 `torch.testing.assert_close(x_fused, x_native, rtol=0.001, atol=0.001)`；`torch.testing.assert_close(residual_fused, residual_native, rtol=0.001, atol=0.001)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_norm.py#L190-L221)

<a id="test-contract-b2034f396467"></a>

*test\_fused\_add\_rmsnorm\_quant*　batch_size=[1, 19, 99, 989]；hidden_size=[111, 500, 1024, 3072, 3584, 4096, 8192, 16384]；dtype=[torch.float16, torch.bfloat16]；quant_scale=[0.01, 1.0, 10.0]；enable_pdl=[True, False]；contiguous=[True, False]。 跳过/提前退出条件：enable_pdl and (not device_support_pdl(x.device))。

这里执行的具名操作及参考包括 fused_add_rms_norm_quant、flashinfer.norm.fused_add_rmsnorm_quant。实际断言为 `torch.testing.assert_close(y.float(), x_native.float(), rtol=1, atol=1)`；`torch.testing.assert_close(residual_fused, residual_native, rtol=0.001, atol=0.001)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_norm.py#L224-L265)

<a id="test-contract-aa84f42b0828"></a>

*test\_gemma\_norm*　batch_size=[1, 19, 99, 989]；hidden_size=[111, 500, 1024, 3072, 3584, 4096, 8192, 16384]；dtype=[torch.float16]；specify_out=[True, False]；enable_pdl=[True, False]；contiguous=[True, False]。 跳过/提前退出条件：enable_pdl and (not device_support_pdl(x.device))。

这里执行的具名操作及参考包括 gemma_rms_norm、flashinfer.norm.gemma_rmsnorm。实际断言为 `torch.testing.assert_close(y_ref, y, rtol=0.001, atol=0.001)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_norm.py#L268-L295)

<a id="test-contract-458df82a44f6"></a>

*test\_gemma\_fused\_add\_rmsnorm*　batch_size=[1, 19, 99, 989]；hidden_size=[111, 500, 1024, 3072, 3584, 4096, 8192, 16384]；dtype=[torch.float16]；enable_pdl=[True, False]；contiguous=[True, False]。 跳过/提前退出条件：enable_pdl and (not device_support_pdl(x.device))。

这里执行的具名操作及参考包括 gemma_fused_add_rms_norm、flashinfer.gemma_fused_add_rmsnorm。实际断言为 `torch.testing.assert_close(x_fused, x_native, rtol=0.001, atol=0.001)`；`torch.testing.assert_close(residual_fused, residual_native, rtol=0.001, atol=0.001)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_norm.py#L298-L331)

<a id="test-contract-bf9dc3241406"></a>

*test\_layernorm*　batch_size=[1, 2, 3, 128]；hidden_size=[128, 129, 1024, 16384]；dtype=[torch.bfloat16]。

这里执行的具名操作及参考包括 flashinfer.layernorm、F.layer_norm(x.float(), (hidden_size,), gamma, beta, eps).to、F.layer_norm。实际断言为 `torch.testing.assert_close(out, out_ref, rtol=0.01, atol=0.01)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_norm.py#L334-L347)

<a id="test-contract-8287c2b8ee92"></a>

*test\_multi\_cta\_reuses\_dirty\_cached\_row\_states\_buffer\_across\_mode\_transitions*　api_kind=['top_k', 'page_table', 'ragged']。 原测试标记：pytest.mark.parametrize(('first_deterministic', 'second_deterministic'), [(False, True), (True, False)])。 各比较位于如下分支中：api_kind == 'top_k'，具体配对见原函数。

这里执行的具名操作及参考包括 _clear_cached_topk_row_states_buffer、_get_cached_topk_row_states_buffer、flashinfer.top_k。实际断言为 `torch.testing.assert_close(values_a, expected_values)`；`torch.testing.assert_close(values_b, expected_values)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_topk.py#L268-L346)

<a id="test-contract-2312ab6c819d"></a>

*test\_top\_k\_algorithms*　algo=['auto', 'multi_cta', 'filtered']；batch_size=[1, 8]；vocab_size=[4096, 32000]；k=[256, 1024]；dtype=[torch.float32, torch.float16]。 跳过/提前退出条件：k &gt; vocab_size；algo == 'filtered' and (not can_implement_filtered_topk())。

这里执行的具名操作及参考包括 flashinfer.top_k、compute_topk_accuracy、ref_indices.int、can_implement_filtered_topk。实际断言为 `torch.testing.assert_close(values, gathered_values)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_topk.py#L1304-L1345)

<a id="test-contract-b40388d82c6b"></a>

*test\_bf16\_long\_seq\_regression\_across\_algorithms*　algo=['auto', 'multi_cta', 'filtered']。 跳过/提前退出条件：algo == 'filtered' and (not can_implement_filtered_topk())。

这里执行的具名操作及参考包括 flashinfer.top_k、can_implement_filtered_topk。实际断言为 `torch.testing.assert_close(values, ref_values)`；`torch.testing.assert_close(values, gathered_values)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_topk.py#L1530-L1547)

<a id="test-contract-8208c1ec5782"></a>

*test\_top\_k\_deterministic\_trivial\_k\_equals\_length\_by\_algo*　algo=['auto', 'multi_cta']。

这里执行的具名操作及参考包括 flashinfer.top_k。实际断言为 `torch.testing.assert_close(values, logits)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_topk.py#L2190-L2211)

<a id="test-contract-38e5c578d73b"></a>

*test\_topk\_clusters\_exact\_correctness*　batch_size=[1, 16, 64]；seq_len=[4096, 16384, 65536]；k=[256, 1024, 2048]；dtype=[torch.float32, torch.float16, torch.bfloat16]；output_values=[False, True]；out_dtype=[torch.int32, torch.int64]。 跳过/提前退出条件：k &gt; seq_len。 各比较位于如下分支中：output_values，具体配对见原函数。

这里执行的具名操作及参考包括 flashinfer.topk.topk_clusters_exact、compute_topk_accuracy、ref_indices.int、ref_values.min、ref_values.max。实际断言为 `torch.testing.assert_close(values.min(dim=-1).values, ref_values.min(dim=-1).values, rtol=rel_err, atol=abs_err)`；`torch.testing.assert_close(values.max(dim=-1).values, ref_values.max(dim=-1).values, rtol=rel_err, atol=abs_err)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_topk.py#L2532-L2583)

</details>

<details>
<summary>quack 的逐行与向量运算原用例（27 个）</summary>

<a id="test-contract-6b3e06ee2dd8"></a>

*test\_layernorm\_forward*　eps=[1e-05, 1e-06]；input_dtype=[torch.bfloat16, torch.float16, torch.float32]；M=[1, 37, 199]；N=[256, 512, 760, 1024, 1128, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]。 跳过/提前退出条件：major == 12；N &gt; smem_n_limit。

这里执行的具名操作及参考包括 layernorm_fwd、layernorm_ref、layernorm_rstd_ref、layernorm_mean_ref。实际断言为 `torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(rstd, rstd_ref_val, atol=0.0006, rtol=0.0006)`；`torch.testing.assert_close(mean, mean_ref_val, atol=0.0006, rtol=0.0006)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_layernorm.py#L9-L69)

<a id="test-contract-8c1eb43c684a"></a>

*test\_rmsnorm\_noncontiguous\_grad*　use_compile=[False, True]；input_dtype=[torch.bfloat16, torch.float32]。

这里执行的具名操作及参考包括 rmsnorm_ref、out.sum().backward、out_ref.sum().backward、out_ref.sum。实际断言为 `torch.testing.assert_close(out, out_ref, atol=atol, rtol=0.001)`；`torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L99-L117)

<a id="test-contract-91c81d490a9d"></a>

*test\_rmsnorm\_qk*　use_compile=[False, True]；input_dtype=[torch.bfloat16, torch.float16, torch.float32]；use_bias,use_residual=[(False, False), (True, True)]；B,S,H,D=[(2, 16, 4, 64), (1, 1, 32, 128)]。 各比较位于如下分支中：bias is not None；residual is not None，具体配对见原函数。

这里执行的具名操作及参考包括 rmsnorm_ref、out.backward、out_ref.backward。实际断言为 `torch.testing.assert_close(out, out_ref, atol=atol, rtol=0.001)`；`torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=0.001)`；`torch.testing.assert_close(weight.grad, weight_ref.grad, atol=atol, rtol=0.001)`；`torch.testing.assert_close(bias.grad, bias_ref.grad, atol=atol, rtol=0.001)`；`torch.testing.assert_close(residual.grad, residual_ref.grad, atol=atol, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L167-L218)

<a id="test-contract-87869ae78971"></a>

*test\_rmsnorm\_strided\_tensor*　use_compile=[False, True]。

这里执行的具名操作及参考包括 rmsnorm_ref、out.backward、out_ref.backward。实际断言为 `torch.testing.assert_close(out, out_ref, atol=atol, rtol=0.001)`；`torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=0.001)`；`torch.testing.assert_close(weight.grad, weight_ref.grad, atol=atol, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L221-L248)

<a id="test-contract-a21bede46af2"></a>

*test\_rmsnorm\_with\_bias*　use_compile=[False, True]。

这里执行的具名操作及参考包括 rmsnorm_ref、out.backward、out_ref.backward。实际断言为 `torch.testing.assert_close(out, out_ref, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(x.grad, x_ref.grad, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(weight.grad, weight_ref.grad, atol=0.0001, rtol=0.001)`；`torch.testing.assert_close(bias.grad, bias_ref.grad, atol=0.0001, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L378-L411)

<a id="test-contract-99bf9dc7b309"></a>

*test\_rmsnorm\_with\_residual*　backward_type=['only_output', 'both']；use_compile=[False, True]。

这里执行的具名操作及参考包括 rmsnorm_ref、residual_out.backward、residual_out_ref.backward、out.backward、out_ref.backward、(out + residual_out).backward、(out_ref + residual_out_ref).backward。实际断言为 `torch.testing.assert_close(out, out_ref, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(residual_out, residual_out_ref, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(x.grad, x_ref.grad, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(weight.grad, weight_ref.grad, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(residual.grad, residual_ref.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L414-L455)

<a id="test-contract-dee400d68754"></a>

*test\_rmsnorm\_prenorm\_false*　use_compile=[False, True]。

这里执行的具名操作及参考包括 rmsnorm_ref、out.backward、out_ref.backward。实际断言为 `torch.testing.assert_close(out, out_ref, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(x.grad, x_ref.grad, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(weight.grad, weight_ref.grad, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(residual.grad, residual_ref.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L474-L509)

<a id="test-contract-1a04cc803e1f"></a>

*test\_rmsnorm\_residual\_dtype\_override*　use_compile=[False, True]。

这里执行的具名操作及参考包括 rmsnorm_fwd。实际断言为 `torch.testing.assert_close(residual_out, expected_residual_f32, atol=0.0, rtol=0.0)`；`torch.testing.assert_close(residual_out_hl, expected_residual_f32, atol=0.0, rtol=0.0)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L512-L546)

<a id="test-contract-9471166a3e74"></a>

*test\_rmsnorm\_degenerate\_cluster\_config\_is\_clamped*　threads_per_row=[32, 64]。 跳过/提前退出条件：device_capacity &lt; 9。

这里执行的具名操作及参考包括 RmsNormFwdConfig、rmsnorm_fwd_tuned.fn、rmsnorm_ref、RmsNormBwdConfig、rmsnorm_bwd_tuned.fn、rmsnorm_bwd_ref。实际断言为 `torch.testing.assert_close(rstd, rstd_ref, atol=0.01, rtol=0.01)`；`torch.testing.assert_close(out, out_ref, atol=2 * TOLERANCES[dtype], rtol=0.001)`；`torch.testing.assert_close(dx, dx_ref, atol=2 * TOLERANCES[dtype], rtol=0.001)`；`torch.testing.assert_close(dw, dw_ref, atol=2 * TOLERANCES[dtype], rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L597-L681)

<a id="test-contract-390088114f0d"></a>

*test\_rmsnorm\_fwd\_tuned\_config*　reload_from=[None, 'smem', 'gmem']；cluster_n=[1, 2]；num_threads,threads_per_row=[(128, 32), (128, 128), (256, 128)]。 跳过/提前退出条件：device_capacity &lt; 9 and cluster_n &gt; 1；threads_per_row * cluster_n &gt; N。

这里执行的具名操作及参考包括 RmsNormFwdConfig、rmsnorm_fwd_tuned.fn、rmsnorm_ref。实际断言为 `torch.testing.assert_close(out, out_ref, atol=2 * TOLERANCES[dtype], rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L690-L740)

<a id="test-contract-8a71bf12d81b"></a>

*test\_rmsnorm\_bwd\_tuned\_config*　reload_x=[None, 'smem']；reload_wdy=[None, 'smem']；cluster_n=[1, 2]；num_threads,threads_per_row=[(128, 32), (256, 128)]。 跳过/提前退出条件：device_capacity &lt; 9 and cluster_n &gt; 1；threads_per_row * cluster_n &gt; N。

这里执行的具名操作及参考包括 RmsNormBwdConfig、rmsnorm_bwd_tuned.fn、rmsnorm_bwd_ref。实际断言为 `torch.testing.assert_close(dx, dx_ref, atol=2 * TOLERANCES[dtype], rtol=0.001)`；`torch.testing.assert_close(dw, dw_ref, atol=2 * TOLERANCES[dtype], rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L743-L795)

<a id="test-contract-61fa71e293c5"></a>

*test\_rotary\_emb\_func*　dtype=[torch.bfloat16, torch.float32]；seqlen_offsets_type=[None, torch.Tensor]；rotary_fraction=[1.0, 0.5]；interleaved=[False, True]；inplace=[False, True]。

这里执行的具名操作及参考包括 out.backward、out_pt.backward。实际断言为 `torch.testing.assert_close(out, out_pt, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(x.grad, x_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L180-L216)

<a id="test-contract-b8d1502851af"></a>

*test\_rotary\_emb\_inplace\_backward\_no\_copy*　use_compile=[False, True]。 原测试标记：_skip_under_compile_only。

这里执行的具名操作及参考包括 reference、out_pt.backward。实际断言为 `torch.testing.assert_close(out, out_pt, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(dx, x_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L251-L296)

<a id="test-contract-5296d1449e20"></a>

*test\_rotary\_emb\_vector\_width\_selection*　dtype=[torch.bfloat16, torch.float32]。 原测试标记：pytest.mark.parametrize(('headdim', 'rotary_dim', 'x_offset'), [(104, 64, 8), (96, 72, 0)])。

这里执行的具名操作及参考包括 out.backward、out_pt.backward。实际断言为 `torch.testing.assert_close(out, out_pt, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(x.grad, x_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L299-L328)

<a id="test-contract-a49f122442bf"></a>

*test\_rotary\_emb\_strided\_x\_qkv\_view*　dtype=[torch.bfloat16, torch.float32]；inplace=[False, True]；interleaved=[False, True]。 各比较位于如下分支中：inplace，具体配对见原函数。

这里执行的具名操作及参考包括 out.backward、out_pt.backward。实际断言为 `torch.testing.assert_close(out, out_pt, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(qkv, qkv_expected, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(qkv.grad, qkv_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L380-L422)

<a id="test-contract-43f200782404"></a>

*test\_rotary\_emb\_strided\_cos\_sin*　dtype=[torch.bfloat16, torch.float32]；interleaved=[False, True]。

这里执行的具名操作及参考包括 out.backward、out_pt.backward。实际断言为 `torch.testing.assert_close(out, out_pt, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(x.grad, x_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L425-L455)

<a id="test-contract-9c44235ea49f"></a>

*test\_rotary\_emb\_odd\_nheads\_block\_h*　dtype=[torch.bfloat16, torch.float32]。

这里执行的具名操作及参考包括 out.backward、out_pt.backward。实际断言为 `torch.testing.assert_close(out, out_pt, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(x.grad, x_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L458-L479)

<a id="test-contract-3dd25c790a96"></a>

*test\_rotary\_emb\_varlen\_func*　dtype=[torch.bfloat16, torch.float32]；seqlen_offsets_type=[None, torch.Tensor]；rotary_fraction=[1.0, 0.5]；interleaved=[False, True]；inplace=[False, True]。

这里执行的具名操作及参考包括 out.backward、out_pt.backward。实际断言为 `torch.testing.assert_close(out, out_pt, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(x_grad, x_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L482-L528)

<a id="test-contract-0edd489f0f77"></a>

*test\_rotary\_emb\_qkv*　dtype=[torch.bfloat16, torch.float32]；use_compile=[False, True]；gqa=[False, True]；seqlen_offsets_type=[None, torch.Tensor]；rotary_fraction=[1.0, 0.5]；interleaved=[False, True]。

这里执行的具名操作及参考包括 out.backward、out_pt.backward。实际断言为 `torch.testing.assert_close(out, out_pt, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(qkv.grad, qkv_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L531-L612)

<a id="test-contract-3380fa3ccdbd"></a>

*test\_rotary\_emb\_qkv\_compile\_packed\_then\_gqa*　use_compile=[False, True]。 原测试标记：_skip_under_compile_only。

这里执行的具名操作及参考包括 out.backward、out_pt.backward。实际断言为 `torch.testing.assert_close(out, out_pt, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(qkv.grad, qkv_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L615-L695)

<a id="test-contract-ca00170f30db"></a>

*test\_rotary\_emb\_qkv\_inplace\_kernel\_count*　use_compile=[False, True]。 原测试标记：_skip_under_compile_only。

这里执行的具名操作及参考包括 reference、out_pt.backward。实际断言为 `torch.testing.assert_close(out, reference(qkv_pt, cos, sin), atol=0.01, rtol=0.001)`；`torch.testing.assert_close(dqkv, qkv_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L698-L764)

<a id="test-contract-8f39f8ee7caa"></a>

*test\_rotary\_emb\_qkv\_packed\_reshape\_backward\_no\_copy*　use_compile=[False, True]。 原测试标记：_skip_under_compile_only。

这里执行的具名操作及参考包括 assert_packed_qkv_reshape_is_view、reference、out_pt.backward。实际断言为 `torch.testing.assert_close(dqkv, qkv_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L767-L827)

<a id="test-contract-b1759fb52d7c"></a>

*test\_rotary\_emb\_kv*　dtype=[torch.bfloat16, torch.float32]；seqlen_offsets_type=[None, torch.Tensor]；rotary_fraction=[1.0, 0.5]；interleaved=[False, True]。

这里执行的具名操作及参考包括 out.backward、out_pt.backward。实际断言为 `torch.testing.assert_close(out, out_pt, atol=0.01, rtol=0.001)`；`torch.testing.assert_close(kv.grad, kv_pt.grad, atol=0.01, rtol=0.001)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rotary.py#L830-L858)

<a id="test-contract-b6c4826abf25"></a>

*test\_softmax*　input_dtype=[torch.bfloat16, torch.float16, torch.float32]；N=[192, 256, 760, 1024, 1128, 4096, 32768, 131072, 262144]；M=[1, 199]；use_compile=[False, True]。 跳过/提前退出条件：major == 12；N &gt; smem_n_limit。

这里执行的具名操作及参考包括 F.softmax。实际断言为 `torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(sums, torch.ones_like(sums), atol=0.0001, rtol=0.0001)`；`torch.testing.assert_close(dx, dx_ref, atol=atol, rtol=rtol)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_softmax.py#L24-L73)

<a id="test-contract-a562697b7387"></a>

*test\_topk*　input_dtype=[torch.bfloat16, torch.float16, torch.float32]；N, k=[(64, 16), (128, 32), (256, 16), (512, 32), (1024, 32), (4096, 32), (4096, 64), (4096, 128)]；M=[1, 37, 199]；softmax=[False, True]；use_compile=[False, True]。 各比较位于如下分支中：not softmax，具体配对见原函数。

这里执行的具名操作及参考包括 out_val.backward、dx_ref.scatter_、grad_topk.to、out_val_ref.float。实际断言为 `torch.testing.assert_close(out_val, out_val_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(indexed_vals, out_val, atol=atol, rtol=rtol)`；`torch.testing.assert_close(x.grad, dx_ref, atol=0.001, rtol=0.001)`；`torch.testing.assert_close(out_val.float().sum(dim=-1), torch.ones(M, device=device, dtype=torch.float32), atol=0.01, rtol=0.01, msg="Softmax probabilities don't sum to 1")`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_topk.py#L19-L80)

<a id="test-contract-2c1959b2eca7"></a>

*test\_hadamard\_transform\_correctness*　dtype=[torch.bfloat16, torch.float16, torch.float32]；N=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]。

这里执行的具名操作及参考包括 hadamard_transform_ref、out.backward、out_ref.backward。实际断言为 `torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=rtol)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/transform/test_hadamard.py#L44-L63)

<a id="test-contract-f0428f5cc031"></a>

*test\_hadamard\_transform\_non\_power\_of\_two*　dtype=[torch.bfloat16, torch.float16, torch.float32]；N=[24, 137, 1000]。

这里执行的具名操作及参考包括 hadamard_transform_ref、out.backward、out_ref.backward。实际断言为 `torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=rtol)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/transform/test_hadamard.py#L66-L83)

</details>

<a id="source-python-conditions-norm"></a>

## 逐行与向量运算的形状变化会触发哪些入口检查、测试条件或例外？

比较正常调用和失败分支时，首先区分算子运行路径上的 assert/raise 与测试框架的 skip/xfail。下面的条件来自各自固定版的原函数，预处理步骤、可选结果和调用环境决定是否会到达该行。查询一个维度时保留等号、顺序、dtype 与其他参与字段；一个通过该项的输入仍需满足同一路径的其余条件。

<a id="flashinfer-operand-schemas"></a>

## 怎样从 FlashInfer 固定调用描述配准输入轴、类型和输出？

先找实际 routine、输入/输出，再区分固定轴和变长轴。比如当约束为 batch_size_plus_1=batch_size+1 时，batch_size=2 对应长度 3 的前缀索引；它不是 3 个 batch。输出 tensor、就地修改的输入、可选值和量化 scale 分别核。下面是固定工程保存的 trace-schema，不凭“verified”标签推断本次 GPU 已执行。

<details>
<summary>activation · 3 个实际配置</summary>

<a id="fi-trace-gelu-and-mul-h16384"></a>

**gelu_and_mul_h16384**

该原件的轴为 num_tokens=可变 · Total number of tokens.；hidden_size=固定 · 16384 · Gated input width (2 * output hidden size).；hidden_div_2=可变 · Output hidden size, derived as hidden_size // 2.。约束为 hidden_size == 2 * hidden_div_2。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | input | [num_tokens, hidden_size] · bfloat16 · Gated input tensor of shape [num_tokens, hidden_size]. |
| 输出 | output | [num_tokens, hidden_div_2] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gelu_and_mul_h16384.json)

<a id="fi-trace-gelu-tanh-and-mul-h16384"></a>

**gelu_tanh_and_mul_h16384**

该原件的轴为 num_tokens=可变 · Total number of tokens.；hidden_size=固定 · 16384 · Gated input width (2 * output hidden size).；hidden_div_2=可变 · Output hidden size, derived as hidden_size // 2.。约束为 hidden_size == 2 * hidden_div_2。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | input | [num_tokens, hidden_size] · bfloat16 · Gated input tensor of shape [num_tokens, hidden_size]. |
| 输出 | output | [num_tokens, hidden_div_2] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gelu_tanh_and_mul_h16384.json)

<a id="fi-trace-silu-and-mul-h16384"></a>

**silu_and_mul_h16384**

该原件的轴为 num_tokens=可变 · Total number of tokens (batch_size * seq_len).；hidden_size=固定 · 16384 · Gated input width (2 * output hidden size).；hidden_div_2=可变 · Output hidden size, derived as hidden_size // 2.。约束为 hidden_size == 2 * hidden_div_2。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | input | [num_tokens, hidden_size] · bfloat16 · Gated input tensor of shape [num_tokens, hidden_size]. |
| 输出 | output | [num_tokens, hidden_div_2] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/silu_and_mul_h16384.json)

</details>

<details>
<summary>layernorm · 1 个实际配置</summary>

<a id="fi-trace-layernorm-h768"></a>

**layernorm_h768**

该原件的轴为 batch_size=可变；hidden_size=固定 · 768。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | hidden_states | [batch_size, hidden_size] · bfloat16 |
| 输入 | weight | [hidden_size] · float32 · Scale (gamma) tensor, float32. |
| 输入 | bias | [hidden_size] · float32 · Bias (beta) tensor, float32. |
| 输出 | output | [batch_size, hidden_size] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/layernorm_h768.json)

</details>

<details>
<summary>rmsnorm · 7 个实际配置</summary>

<a id="fi-trace-fused-add-rmsnorm-h5120"></a>

**fused_add_rmsnorm_h5120**

该原件的轴为 batch_size=可变；hidden_size=固定 · 5120。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | hidden_states、residual | [batch_size, hidden_size] · bfloat16 |
| 输入 | weight | [hidden_size] · bfloat16 |
| 输出 | output | [batch_size, hidden_size] · bfloat16 · 源参数=input |
| 输出 | residual | [batch_size, hidden_size] · bfloat16 · 源参数=residual · Updated residual (in-place: residual += hidden_states). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/fused_add_rmsnorm_h5120.json)

<a id="fi-trace-fused-add-rmsnorm-quant-h7168"></a>

**fused_add_rmsnorm_quant_h7168**

该原件的轴为 batch_size=可变；hidden_size=固定 · 7168。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | hidden_states、residual | [batch_size, hidden_size] · bfloat16 |
| 输入 | weight | [hidden_size] · bfloat16 |
| 输入 | scale | 原 shape=null · float32 · Per-tensor quantization scale, shape (1,). |
| 输出 | out | [batch_size, hidden_size] · bfloat16 · Quantized output (dtype matches pre-allocated out tensor). |
| 输出 | residual | [batch_size, hidden_size] · bfloat16 · Updated residual (in-place: residual += input). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/fused_add_rmsnorm_quant_h7168.json)

<a id="fi-trace-gemma-fused-add-rmsnorm-h4608"></a>

**gemma_fused_add_rmsnorm_h4608**

该原件的轴为 batch_size=可变；hidden_size=固定 · 4608。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | hidden_states、residual | [batch_size, hidden_size] · bfloat16 |
| 输入 | weight | [hidden_size] · bfloat16 |
| 输出 | output | [batch_size, hidden_size] · bfloat16 |
| 输出 | residual | [batch_size, hidden_size] · bfloat16 · Updated residual (in-place: residual += input). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gemma_fused_add_rmsnorm_h4608.json)

<a id="fi-trace-gemma-rmsnorm-h4608"></a>

**gemma_rmsnorm_h4608**

该原件的轴为 batch_size=可变；hidden_size=固定 · 4608。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | hidden_states | [batch_size, hidden_size] · bfloat16 |
| 输入 | weight | [hidden_size] · bfloat16 |
| 输出 | output | [batch_size, hidden_size] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/gemma_rmsnorm_h4608.json)

<a id="fi-trace-rmsnorm-h4096"></a>

**rmsnorm_h4096**

该原件的轴为 batch_size=可变；hidden_size=固定 · 4096。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | hidden_states | [batch_size, hidden_size] · bfloat16 |
| 输入 | weight | [hidden_size] · bfloat16 |
| 输出 | output | [batch_size, hidden_size] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rmsnorm_h4096.json)

<a id="fi-trace-rmsnorm-h7168"></a>

**rmsnorm_h7168**

该原件的轴为 batch_size=可变；hidden_size=固定 · 7168。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | hidden_states | [batch_size, hidden_size] · bfloat16 |
| 输入 | weight | [hidden_size] · bfloat16 |
| 输出 | output | [batch_size, hidden_size] · bfloat16 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rmsnorm_h7168.json)

<a id="fi-trace-rmsnorm-quant-h7168"></a>

**rmsnorm_quant_h7168**

该原件的轴为 batch_size=可变；hidden_size=固定 · 7168。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | hidden_states | [batch_size, hidden_size] · bfloat16 |
| 输入 | weight | [hidden_size] · bfloat16 |
| 输入 | scale | 原 shape=null · float32 · Per-tensor quantization scale, shape (1,). |
| 输出 | out | [batch_size, hidden_size] · bfloat16 · Quantized output (dtype matches pre-allocated out tensor). |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/rmsnorm_quant_h7168.json)

</details>

<a id="cuda-access-lane-address"></a>

## 线程相邻时，怎样逐地址计算 sector 和向量尾部？

全活跃 32 lanes 连续读 4 B FP32，对齐 32 B sector 时涵盖 4 个 sector；首地址偏移 4 B 涵盖 5 个。Point3D 结构体三项 float 紧排，warp 仅读 x 时 stride=12 B，对齐起点需 12 个 sector，而将 x 分列通常只需 4 个。旧示例 idx=blockIdx.x×threadIdx.x+256 在 block 0/1/2 分别为广播/连续/步长二，不能简单称为全程跨步。float4 每次传 16 B，还应将非四倍数尾部、原始指针与子视图偏移单独处理。社区原汇编的错位百分比缺统一卡型、缓存和采样，不用它作固定罚时。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L1-L81)

<a id="cuda-access-tile-residency"></a>

## 共享 tile 的 padding、归并和拷贝完成条件有何关系？

32 个 4 B bank 的模型里，不同 lane 访问 float tile[lane][c]。行距 32 个 word 时同 bank、不同地址，行距 33 时依次分布于各 bank；相同地址的广播要另算。加一列每行步距 132 B，可能破坏 float4 行首对齐。一个 CTA 先协作装 tile，经 barrier 后使用，下一轮覆盖前再次协调；异步 copy 则按指定 group/phase 等待。shared 容量还会影响可驻留 CTA。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L82-L132)

<a id="cuda-access-resource-guard"></a>

## 怎样使用“每线程 37 个寄存器”的例子？

occupancy 是 active warps / 该 SM 的 warp 上限。37 regs/thread 时，128 threads/block 的裸需求为 4,736 个，320 threads 为 11,840 个。原表称分别可排 12/4 块、75%/63%；要复算必须知道 SM 上限、每 warp 分配粒度、shared 和其他 CTA 限额。128 或 256 threads 是候选，尾 warp 合法但可能闲置。限制寄存器可产生 local spill，CUDA 13 的共享内存 spilling 是专门的编译选项，不自动生效；较高 occupancy 也可能因降低 ILP 而变慢。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L133-L183)

<a id="cuda-access-warp-control"></a>

## 如何区别分歧、predication、vote 与 warp shuffle？

分支按 lane 数据变化可能让不同活跃子集依次执行，按 warp 一致的分支可避免同一 warp 内的路径分裂。短路径是否 predicated 由实际 SASS 判断。shuffle 的 source lane 必须在参与掩码内；跨 warp 的交换还需 shared 和同步。将 not_selected、barrier、scoreboard 与原指令数据流对上再归因。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L184-L230)

<a id="cuda-access-launch-window"></a>

## 短 kernel 应比较 graph、融合还是常驻 worker？

若计算本身约 1 µs，宿主调度可占很大部分。事件对 GPU 同一流内工作计时，API wall 包含提交与等待，两者分开。复用 CUDA Graph 需付首次捕获、实例化并保持地址/依赖可重放；融合可去掉中间写回和 launch，可能增加寄存器/共享占用；persistent worker 可摊销启动，却会改变队列、尾部和其他工作抢占条件。不要把某次图的倍数作为普适收益。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L231-L276)

<a id="cuda-access-hidden-extra"></a>

## 哪些隐式行为会改变同一次 A/B？

浮点字面量或整数运算提升类型、昂贵除法/取余、隐式 host sync 与进程 spin-wait 都可能在不同层消耗时间。用 f 后缀及原类型复核 FP32 路径，带符号负数不能直接用右移复现按零截断的除法。观察 CPU 时间线、高占比 cudaDeviceSynchronize、LDL/STL 与 ptxas spill，不把等待全部算成 kernel，也不从 local 空间一个计数反推出 spill 原因。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L277-L353)

<a id="cuda-access-estimate"></a>

## “关键数字”怎样用于粗算而不当作实机读数？

用同卡同精度峰值和同口径字节推 roofline，算力/带宽的 ridge 与输入 FLOP/byte 对比；原教材列的各级 cycles、容量和带宽缺同工作集命中窗时只作示意。先核正确性与主热点，再测带宽/计算/并行与源代码变化是否一致。重算与读回的选择要同时核 FLOP、流量和依赖；线程 coarsening 可以减重复装载，但可能降低 grid 并行与 occupancy。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L354-L448)

<a id="cuda-access-refs"></a>

## 原参考资料提供哪些入口？

同层硬件表、warp 执行、ISA 与编程工具各自保留实际目标，旧文参考列表只供导航。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L449-L454)

<a id="decide-operations"></a>

## 数据传给谁，何时发生可见的效果

先认出操作的真实接收者和作用域，再核对出现非缺省实参、地址空间或控制路径的调用。声明、提交和完成分别使用各自的返回值或事件。

### 通信端点、请求与连接

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-71a9d9d99262"></a><code>nccl_comm.reduce</code> | <code>nccl_comm.reduce(data, data, nccl.SUM) → main</code> |

固定源码示例。[01_allreduce.py L65](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/bindings/nccl4py/examples/01_basic/01_allreduce.py#L65)

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-8528c75b5788"></a><code>CUDAExtension</code> | <code>CUDAExtension(name='dropout_layer_norm', sources=&#91;'ln_api.cpp', 'ln_fwd_256.cu', 'ln_bwd_256.cu', 'ln_fwd_512.cu', 'ln_bwd_512.cu', 'ln_fwd_768.cu', 'ln_bwd_768.cu', 'ln_fwd_1024.cu', 'ln_bwd_1024.cu', 'ln_fwd_1280.cu', 'ln_bwd_1280.cu', 'ln_fwd_1536.cu', 'ln_bwd_1536.cu', 'ln_fwd_2048.cu', 'ln_bwd_2048.cu', 'ln_fwd_2560.cu', 'ln_bwd_2560.cu', 'ln_fwd_3072.cu', 'ln_bwd_3072.cu', 'ln_fwd_4096.cu', 'ln_bwd_4096.cu', 'ln_fwd_5120.cu', 'ln_bwd_5120.cu', 'ln_fwd_6144.cu', 'ln_bwd_6144.cu', 'ln_fwd_7168.cu', 'ln_bwd_7168.cu', 'ln_fwd_8192.cu', 'ln_bwd_8192.cu', 'ln_parallel_fwd_256.cu', 'ln_parallel_bwd_256.cu', 'ln_parallel_fwd_512.cu', 'ln_parallel_bwd_512.cu', 'ln_parallel_fwd_768.cu', 'ln_parallel_bwd_768.cu', 'ln_parallel_fwd_1024.cu', 'ln_parallel_bwd_1024.cu', 'ln_parallel_fwd_1280.cu', 'ln_parallel_bwd_1280.cu', 'ln_parallel_fwd_1536.cu', 'ln_parallel_bwd_1536.cu', 'ln_parallel_fwd_2048.cu', 'ln_parallel_bwd_2048.cu', 'ln_parallel_fwd_2560.cu', 'ln_parallel_bwd_2560.cu', 'ln_parallel_fwd_3072.cu', 'ln_parallel_bwd_3072.cu', 'ln_parallel_fwd_4096.cu', 'ln_parallel_bwd_4096.cu', 'ln_parallel_fwd_5120.cu', 'ln_parallel_bwd_5120.cu', 'ln_parallel_fwd_6144.cu', 'ln_parallel_bwd_6144.cu', 'ln_parallel_fwd_7168.cu', 'ln_parallel_bwd_7168.cu', 'ln_parallel_fwd_8192.cu', 'ln_parallel_bwd_8192.cu'&#93;, extra_compile_args={'cxx': &#91;'-O3'&#93; + generator_flag, 'nvcc': append_nvcc_threads(&#91;'-O3', '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__', '-U__CUDA_NO_BFLOAT16_OPERATORS__', '-U__CUDA_NO_BFLOAT16_CONVERSIONS__', '-U__CUDA_NO_BFLOAT162_OPERATORS__', '-U__CUDA_NO_BFLOAT162_CONVERSIONS__', '--expt-relaxed-constexpr', '--expt-extended-lambda', '--use_fast_math'&#93; + generator_flag + cc_flag)}, include_dirs=&#91;this_dir&#93;) → 函数入口</code> |
| <a id="decision-8b750bb16933"></a><code>SCALE_FACTOR_RANGE</code> | <code>(-1, 1) → SCALE_FACTOR_RANGE</code> |
| <a id="decision-940702df9b1f"></a><code>TOLERANCES</code> | <code>{'bfloat16': (0.01, 0.01), 'float16': (0.001, 0.001), 'float32': (0.0001, 0.0001)} → TOLERANCES</code> <br> <code>{torch.bfloat16: (0.01, 0.01), torch.float16: (0.001, 0.001), torch.float32: (0.0001, 0.0001)} → TOLERANCES</code> <br> <code>{torch.bfloat16: (0.01, 0.01), torch.float16: (0.001, 0.001), torch.float32: (0.001, 0.0005)} → TOLERANCES</code> <br> <code>{torch.bfloat16: (0.1, 0.02), torch.float16: (0.03, 0.02), torch.float32: (0.0001, 0.0001)} → TOLERANCES</code> |
| <a id="decision-f80b2c3f463d"></a><code>TOLERANCES</code> | <code>{torch.bfloat16: 0.1, torch.float16: 0.01, torch.float32: 0.0001} → TOLERANCES</code> |
| <a id="decision-f67749f1c94a"></a><code>_DIT_LN_MODE_GATE_RESIDUAL_SCALE_SHIFT</code> | <code>2 → _DIT_LN_MODE_GATE_RESIDUAL_SCALE_SHIFT</code> |
| <a id="decision-7376f28bbc16"></a><code>_DIT_LN_MODE_RESIDUAL_SCALE_SHIFT</code> | <code>1 → _DIT_LN_MODE_RESIDUAL_SCALE_SHIFT</code> |
| <a id="decision-68a688efc007"></a><code>_INT64_STRIDE</code> | <code>2 ** 31 → _INT64_STRIDE</code> |
| <a id="decision-8703771dff5b"></a><code>_STRIDE_BUF_BYTES</code> | <code>(_INT64_STRIDE + 128) * 2 → _STRIDE_BUF_BYTES</code> |
| <a id="decision-93edfdd6fc82"></a><code>append_nvcc_threads</code> | <code>append_nvcc_threads(&#91;'-O3', '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__', '-U__CUDA_NO_BFLOAT16_OPERATORS__', '-U__CUDA_NO_BFLOAT16_CONVERSIONS__', '-U__CUDA_NO_BFLOAT162_OPERATORS__', '-U__CUDA_NO_BFLOAT162_CONVERSIONS__', '--expt-relaxed-constexpr', '--expt-extended-lambda', '--use_fast_math'&#93; + generator_flag + cc_flag) → &lt;module&gt;</code> |
| <a id="decision-e58b52b495a0"></a><code>block_size</code> | <code>16 → out_dtype == 'nvfp4' → block_size</code> |
| <a id="decision-f150c37582ae"></a><code>flashinfer_api</code> | <code>flashinfer_api(trace=silu_and_mul_scaled_nvfp4_experts_quantize_trace) → silu_and_mul_scaled_nvfp4_experts_quantize</code> |
| <a id="decision-d87c500da8d9"></a><code>global_scale</code> | <code>None → global_scale</code> |
| <a id="decision-5718e9347e49"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('dtype', &#91;torch.bfloat16&#93;) → test_trtllm_allreduce_fusion_gpu_offset</code> <br> <code>pytest.mark.parametrize('dtype', &#91;torch.float16, torch.bfloat16&#93;) → 〈x〉；x 取 test_allreduce_unified、test_mnnvl_allreduce_legacy、test_mnnvl_allreduce_refactored、test_mnnvl_allreduce_sentinel_patterns、test_trtllm_allreduce_fusion、test_trtllm_custom_allreduce</code> <br> <code>pytest.mark.parametrize('dtype_name', &#91;'bfloat16', 'float16', 'float32'&#93;) → test_jax_softmax</code> |
| <a id="decision-fd1efd71fbf6"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('mode', &#91;'gate_residual_gamma_beta', 'residual_scale_shift'&#93;) → 〈x〉；x 取 test_mxfp8_output、test_nvfp4_output</code> |
| <a id="decision-06e37bdc9bf3"></a><code>scale_out</code> | <code>None → token_num ∈ token_nums ∧ pattern_code ∈ pattern_codes ∧ swizzled_layout_code ∈ swizzled_layout_codes ∧ launch_with_pdl ∈ launch_with_pdls ∧ use_oneshot ∈ use_oneshots ∧ trigger_completion_at_end ∈ trigger_completion_at_ends ∧ fp32_acc ∈ fp32_accs → scale_out</code> |
| <a id="decision-6aba7af27f34"></a><code>sf_scale</code> | <code>global_scaling_factor if global_scaling_factor is not None else torch.ones(1, dtype=torch.float32, device=device) → output_format == _DIT_LN_OUTPUT_NVFP4 → sf_scale</code> |
| <a id="decision-4f3b90cb2423"></a><code>sf_shape&#91;-1&#93;</code> | <code>scaled.shape&#91;-1&#93; // 16 → sf_shape&#91;-1&#93;</code> |
| <a id="decision-863cb338a194"></a><code>tile_bytes</code> | <code>2 * self.rows_per_block * self.cols_per_tile * (self.dtype.width // 8) → self.use_async_copy → tile_bytes</code> <br> <code>self.rows_per_block * self.cols_per_tile * (self.dtype.width // 8) → self.use_async_copy → tile_bytes</code> |
| <a id="decision-b27609d4af4b"></a><code>tolerance</code> | <code>0.01 if dtype == torch.float16 else 0.08 → token_num ∈ token_nums ∧ hidden_size ∈ hidden_sizes ∧ strategy_code ∈ strategy_codes ∧ config_code ∈ config_codes ∧ fusion_op_code ∈ fusion_op_codes ∧ launch_with_pdl ∈ launch_with_pdls ∧ _ ∈ range(test_loop) → tolerance</code> |
| <a id="decision-e21a7afcb746"></a><code>tolerance</code> | <code>0.08 if dtype == torch.float16 else 0.8 → token_num ∈ token_nums ∧ pattern_code ∈ pattern_codes ∧ swizzled_layout_code ∈ swizzled_layout_codes ∧ launch_with_pdl ∈ launch_with_pdls ∧ use_oneshot ∈ use_oneshots ∧ trigger_completion_at_end ∈ trigger_completion_at_ends ∧ fp32_acc ∈ fp32_accs → tolerance</code> |
| <a id="decision-fc85d8254048"></a><code>torch.cuda.nvtx.range</code> | <code>torch.cuda.nvtx.range(f'fused_add_rmsnorm batch_size={batch_size}, hidden_size={hidden_size}, dtype={dtype_str}') → main.fn</code> |
| <a id="decision-93a54d69db16"></a><code>torch.randn</code> | <code>torch.randn((N, K)).cuda().float().contiguous() → x</code> <br> <code>torch.randn((N, K)).cuda().half() → x_f16</code> <br> <code>torch.randn((N, K)).cuda().half().contiguous() → x_f16</code> <br> <code>torch.randn((S, H), device='cuda').cuda().float().contiguous() → x</code> |
| <a id="decision-fa63b4afbeec"></a><code>torch.tensor</code> | <code>torch.tensor(&#91;1&#93;, dtype=torch.float32) → fused_rmsnorm_with_scale</code> <br> <code>torch.tensor(&#91;float(rank)&#93;, dtype=torch.float32, device=device) → data</code> |
| <a id="decision-4bfdacdb6027"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(all_reduce_out.to(torch.float32), ref_allreduce_out, atol=tolerance, rtol=0.01) → token_num ∈ token_nums ∧ pattern_code ∈ pattern_codes ∧ swizzled_layout_code ∈ swizzled_layout_codes ∧ launch_with_pdl ∈ launch_with_pdls ∧ use_oneshot ∈ use_oneshots ∧ trigger_completion_at_end ∈ trigger_completion_at_ends ∧ fp32_acc ∈ fp32_accs ∧ pattern_code == comm.AllReduceFusionPattern.kAllReduce</code> |
| <a id="decision-923e93b7c947"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(norm_out.to(torch.float32), ref_norm_out, atol=tolerance, rtol=0.01) → token_num ∈ token_nums ∧ pattern_code ∈ pattern_codes ∧ swizzled_layout_code ∈ swizzled_layout_codes ∧ launch_with_pdl ∈ launch_with_pdls ∧ use_oneshot ∈ use_oneshots ∧ trigger_completion_at_end ∈ trigger_completion_at_ends ∧ fp32_acc ∈ fp32_accs ∧ ¬(pattern_code == comm.AllReduceFusionPattern.kAllReduce) ∧ pattern_code == comm.AllReduceFusionPattern.kARResidualRMSNormOutFP8Quant or pattern_code == comm.AllReduceFusionPattern.kARResidualRMSNormOutFP4Quant</code> |
| <a id="decision-ab1bdc65ebe5"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(out1, inp1_ref) → test_size ∈ test_sizes ∧ num_cta ∈ num_ctas ∧ dtype ∈ dtypes ∧ _ ∈ range(test_loop)</code> |
| <a id="decision-d73d16e6bc9e"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(residual_out.to(torch.float32), ref_residual_out, atol=tolerance, rtol=0.01) → token_num ∈ token_nums ∧ pattern_code ∈ pattern_codes ∧ swizzled_layout_code ∈ swizzled_layout_codes ∧ launch_with_pdl ∈ launch_with_pdls ∧ use_oneshot ∈ use_oneshots ∧ trigger_completion_at_end ∈ trigger_completion_at_ends ∧ fp32_acc ∈ fp32_accs ∧ ¬(pattern_code == comm.AllReduceFusionPattern.kAllReduce) ∧ pattern_code == comm.AllReduceFusionPattern.kARResidualRMSNormOutFP8Quant or pattern_code == comm.AllReduceFusionPattern.kARResidualRMSNormOutFP4Quant</code> |
| <a id="decision-2e7784821fad"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(y.float(), 〈x〉(), rtol=1, atol=1) → 函数入口；x 取 x_ref.float、y_ref.float</code> <br> <code>torch.testing.assert_close(y&#91;i:i + 1&#93;.float(), y_ref.float(), rtol=1, atol=1) → i ∈ check_rows</code> <br> <code>torch.testing.assert_close(y_actual&#91;r:r + 1&#93;.float(), row_ref.float(), rtol=rtol, atol=atol) → r ∈ rows</code> |
| <a id="decision-f1fb9fbb65b0"></a><code>torch.zeros_like</code> | <code>torch.zeros_like(x).cuda().float().contiguous() → out</code> <br> <code>torch.zeros_like(x_f16).cuda().half() → out_f16</code> <br> <code>torch.zeros_like(x_f16).cuda().half().contiguous() → out_f16</code> |
| <a id="decision-e46643a03c43"></a><code>x0_scaled_pt</code> | <code>x0_pt * colscale_pt → has_colscale → x0_scaled_pt</code> <br> <code>x0_pt * rearrange(rowscale, '... -&gt; ... 1') → has_rowscale → x0_scaled_pt</code> |
| <a id="decision-3578bac75135"></a><code>x0_scaled_ref</code> | <code>x0_ref * colscale_ref → has_colscale → x0_scaled_ref</code> <br> <code>x0_ref * rearrange(rowscale, '... -&gt; ... 1') → has_rowscale → x0_scaled_ref</code> |

固定源码示例。[layer_norm.py L174](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/layer-norm/layer_norm.py#L174) · [layer_norm.py L175](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/layer-norm/layer_norm.py#L175)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-774f9c51641d"></a><code>generator.manual_seed</code> | <code>generator.manual_seed(0) → test_top_k_tie_break_modes</code> |
| <a id="decision-19fc0cfbee5a"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('batch_size,seq_len', &#91;(1, 768), (2, 1920)&#93;) → 〈x〉；x 取 test_mxfp8_output、test_nvfp4_output</code> <br> <code>pytest.mark.parametrize('hidden_size', &#91;2048, 4096, 5120, 7168, 8192, 16384&#93;) → test_mnnvl_allreduce_legacy</code> <br> <code>pytest.mark.parametrize('hidden_size', &#91;2880, 5120, 7168, 8192, 16384&#93;) → test_mnnvl_allreduce_refactored</code> <br> <code>pytest.mark.parametrize('hidden_size', &#91;2880, 7168&#93;) → test_allreduce_unified</code> |
| <a id="decision-08b2ea0dbd6f"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('hidden_size', &#91;2880, 8192&#93;) → test_mnnvl_allreduce_sentinel_patterns</code> <br> <code>pytest.mark.parametrize('seq_lens', &#91;&#91;1&#93;, &#91;4&#93;, &#91;15&#93;, &#91;27, 11, 24, 256&#93;, &#91;127&#93;, &#91;998, 2048&#93;&#93;) → 〈x〉；x 取 test_allreduce_unified、test_mnnvl_allreduce_refactored</code> <br> <code>pytest.mark.parametrize('seq_lens', &#91;&#91;1&#93;, &#91;4&#93;, &#91;15&#93;, &#91;27, 11, 24&#93;, &#91;127&#93;&#93;) → test_mnnvl_allreduce_legacy</code> <br> <code>pytest.mark.parametrize('seq_lens', &#91;&#91;4&#93;, &#91;16, 64&#93;&#93;) → test_mnnvl_allreduce_sentinel_patterns</code> |
| <a id="decision-5f774b2aec46"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('weight_bias', &#91;0.0, 1.0&#93;) → test_trtllm_allreduce_fusion</code> <br> <code>pytest.mark.parametrize('world_size', &#91;2, 4, 8&#93;) → test_trtllm_allreduce_fusion</code> <br> <code>pytest.mark.parametrize('world_size', &#91;2, 4&#93;) → 〈x〉；x 取 test_get_graph_buffer_ipc_meta、test_mnnvl_allreduce_custom_communicator、test_trtllm_custom_allreduce、test_vllm_custom_allreduce</code> <br> <code>pytest.mark.parametrize('world_size', &#91;8&#93;) → test_nvshmem_allreduce</code> |
| <a id="decision-0d961dc1a7a3"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize(('algo', 'batch_size', 'vocab_size', 'k'), &#91;('auto', 4, 16384, 256), ('multi_cta', 4, 4096, 256), ('multi_cta', 1, 131072, 1024), ('filtered', 4, 16384, 256)&#93;) → 函数入口</code> <br> <code>pytest.mark.parametrize(('algo', 'batch_size', 'vocab_size', 'k'), &#91;('filtered', 2, 128 * 1024, 2048), ('filtered', 1, 1024 * 1024, 1024), ('filtered', 74, 16 * 1024, 512)&#93;, ids=&#91;'filtered_b2_l128k_k2048', 'filtered_b1_l1m_k1024', 'filtered_b74_l16k_k512'&#93;) → 函数入口</code> |
| <a id="decision-11a8c9ef7a4d"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize(('algo', 'num_rows', 'max_len', 'k'), &#91;('filtered', 2, 128 * 1024, 2048), ('filtered', 1, 1024 * 1024, 1024), ('filtered', 74, 16 * 1024, 512)&#93;, ids=&#91;'filtered_rows2_l128k_k2048', 'filtered_rows1_l1m_k1024', 'filtered_rows74_l16k_k512'&#93;) → 函数入口</code> <br> <code>pytest.mark.parametrize(('algo', 'vocab_size'), &#91;('auto', 16384), ('multi_cta', 4096), ('multi_cta', 131072), ('filtered', 16384)&#93;) → 函数入口</code> |
| <a id="decision-e115ba12ed60"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize(('algo', 'vocab_size', 'k'), &#91;('auto', 131072, 4096), ('multi_cta', 131072, 4096), ('filtered', 131072, 2048)&#93;, ids=&#91;'auto_k4096', 'multi_cta_k4096', 'filtered_k2048'&#93;) → 函数入口</code> <br> <code>pytest.mark.parametrize(('builder', 'case_name'), &#91;(_build_fp32_long_seq_overflow_inputs, 'refine_overflow'), (_build_fp32_long_seq_pivot_mismatch_inputs, 'pivot_rebuild')&#93;) → 函数入口</code> <br> <code>pytest.mark.parametrize(('pattern', 'k'), &#91;('all_equal', 8), ('pivot_tie', 6)&#93;) → 函数入口</code> |
| <a id="decision-68974edb80cf"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(out1, inp1_ref, rtol=0.001, atol=0.001) → 函数入口</code> <br> <code>torch.testing.assert_close(out2, inp2_ref, rtol=0.001, atol=0.001) → 函数入口</code> <br> <code>torch.testing.assert_close(r, r_ref, rtol=0.001, atol=0.001) → 函数入口</code> <br> <code>torch.testing.assert_close(r&#91;i:i + 1&#93;, r_ref, rtol=0.001, atol=0.001) → i ∈ check_rows</code> <br> <code>torch.testing.assert_close(x.contiguous(), x_ref, rtol=0.001, atol=0.001) → 函数入口</code> <br> <code>torch.testing.assert_close(x&#91;i:i + 1&#93;, x_ref, rtol=0.001, atol=0.001) → i ∈ check_rows</code> |
| <a id="decision-21301d19d306"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(y, y_ref, rtol=0.001, atol=0.001) → 函数入口</code> <br> <code>torch.testing.assert_close(y&#91;r:r + 1&#93;, ref, rtol=0.01, atol=0.01) → r ∈ rows</code> <br> <code>torch.testing.assert_close(y_flat&#91;r:r + 1&#93;, ref, rtol=0.001, atol=0.001) → r ∈ flat_rows</code> |

固定源码示例。[test_allreduce_unified_api.py L284-L287](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/comm/test_allreduce_unified_api.py#L284-L287) · [test_allreduce_unified_api.py L290](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/comm/test_allreduce_unified_api.py#L290)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-1cd0dd33bcd3"></a><code>get_fp4_quantization_module</code> | <code>get_fp4_quantization_module(device_arch).silu_and_mul_scaled_nvfp4_experts_quantize_sm100(a, mask, a_global_sf) → (a_fp4, a_sf)</code> |

固定源码示例。[activation.py L241-L247](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/activation.py#L241-L247)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-91bb42ae2740"></a><code>bytes_per_thread_frag</code> | <code>N // cluster_n // threads_per_row * max_bytes → bytes_per_thread_frag</code> |
| <a id="decision-77c3317f6015"></a><code>cluster_n</code> | <code>1 → arch_major &lt; 9 → cluster_n</code> <br> <code>1 → ¬(row_bytes &gt;= 48 * 1024) ∧ row_bytes &gt; 16 * 1024 → cluster_n</code> <br> <code>1 → ¬(row_bytes &gt;= 48 * 1024) ∧ ¬(row_bytes &gt; 16 * 1024) → cluster_n</code> <br> <code>4 if 0 &lt; T_hint &lt;= 1024 and row_bytes &lt;= 64 * 1024 else 8 → row_bytes &gt;= 48 * 1024 → cluster_n</code> |
| <a id="decision-7f9d6eba5467"></a><code>max_cluster</code> | <code>8 if arch_major == 12 else 16 → ¬(arch_major &lt; 9) → max_cluster</code> |
| <a id="decision-50edf749ba7f"></a><code>reduction_bytes</code> | <code>self.rows_per_block * self.warps_per_row * 4 → self.cluster_n == 1 → reduction_bytes</code> |

固定源码示例。[rmsnorm_config.py L205](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rmsnorm_config.py#L205) · [rmsnorm_config.py L218](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rmsnorm_config.py#L218)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-c2da3b8480d8"></a><code>_DIT_LN_MODE_GATE_RESIDUAL_GAMMA_BETA</code> | <code>0 → _DIT_LN_MODE_GATE_RESIDUAL_GAMMA_BETA</code> |
| <a id="decision-cc2996192988"></a><code>condition</code> | <code>(_OVERFLOW_M - 1) * _OVERFLOW_H &gt; 2 ** 31 → 断言检查</code> <br> <code>max(_EPT_BY_N_PADDED) == _MAX_N → 断言检查</code> |
| <a id="decision-954bce02ca19"></a><code>dist.reduce_scatter_tensor</code> | <code>dist.reduce_scatter_tensor(output, tensor, group=group) → Model.forward</code> |
| <a id="decision-fa87f8ac1962"></a><code>flashinfer_api</code> | <code>flashinfer_api(trace=gelu_and_mul_trace) → gelu_and_mul</code> <br> <code>flashinfer_api(trace=gelu_tanh_and_mul_trace) → gelu_tanh_and_mul</code> <br> <code>flashinfer_api(trace=silu_and_mul_trace) → silu_and_mul</code> |
| <a id="decision-fb6ef6b599f4"></a><code>get_cuda_bare_metal_version</code> | <code>get_cuda_bare_metal_version(CUDA_HOME) → not torch.cuda.is_available() ∧ os.environ.get('TORCH_CUDA_ARCH_LIST', None) is None and CUDA_HOME is not None → (_, bare_metal_version)</code> |
| <a id="decision-582580c3c13b"></a><code>num_benchmark_iterations</code> | <code>50 → __name__ == '__main__' → num_benchmark_iterations</code> |
| <a id="decision-b6d5837636e6"></a><code>num_warmup_iterations</code> | <code>20 → __name__ == '__main__' → num_warmup_iterations</code> |
| <a id="decision-2a4618d0bbaa"></a><code>torch.randn</code> | <code>torch.randn((N, K)).cuda() → x_f16</code> |
| <a id="decision-ef6c4a8e07d3"></a><code>torch.zeros_like</code> | <code>torch.zeros_like(x_f16).cuda() → out_f16</code> |
| <a id="decision-758fe8cca894"></a><code>total_benchmark_time_ms</code> | <code>backward_time_ms * num_iterations → total_benchmark_time_ms</code> |

固定源码示例。[setup.py L16-L22](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/setup.py#L16-L22) · [setup.py L75](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/setup.py#L75)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-269dea051bd7"></a><code>ldgs_to_cause_register_spill</code> | <code>64 // num_elts if num_elts &gt; 0 else 1 → ldgs_to_cause_register_spill</code> |

固定源码示例。[rmsnorm_silu.py L293](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/jit/rmsnorm_silu.py#L293)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-7cec105e6144"></a><code>_AUTOTUNE_THREADS_PER_REDUCTION_DIM</code> | <code>(64, 128, 256) → _AUTOTUNE_THREADS_PER_REDUCTION_DIM</code> |
| <a id="decision-6fd101441907"></a><code>_CTA_THREAD_SIZE</code> | <code>(128, 256) → _CTA_THREAD_SIZE</code> |
| <a id="decision-d96ef02aaf6b"></a><code>_THREADS_PER_REDUCTION_DIM</code> | <code>(8, 16, 32, 64, 128, 256) → _THREADS_PER_REDUCTION_DIM</code> |
| <a id="decision-2ca559732cd7"></a><code>cX_shape</code> | <code>(max_seqlen, cX_cols) → const_expr(self.is_varlen) → cX_shape</code> |
| <a id="decision-e21badaac91a"></a><code>expected_norm_shape</code> | <code>(batch_size, num_rows, hidden_size // 4) → ¬(output_format == _DIT_LN_OUTPUT_NVFP4) ∧ output_format == _DIT_LN_OUTPUT_MXFP8 → expected_norm_shape</code> <br> <code>(batch_size, num_rows, hidden_size // 8) → output_format == _DIT_LN_OUTPUT_NVFP4 → expected_norm_shape</code> |
| <a id="decision-9f65fcce11ed"></a><code>expected_sf_shape</code> | <code>(batch_size, numMTiles, numKTiles, 32, 4, 4) → output_format == _DIT_LN_OUTPUT_NVFP4 → expected_sf_shape</code> <br> <code>(batch_size, numMTiles, numKTiles, 32, 4, 4) → ¬(output_format == _DIT_LN_OUTPUT_NVFP4) ∧ output_format == _DIT_LN_OUTPUT_MXFP8 → expected_sf_shape</code> |
| <a id="decision-c24315f0e5d1"></a><code>gpu_offset</code> | <code>available_gpus - world_size → gpu_offset</code> |
| <a id="decision-52ba8fbfef9e"></a><code>input_shape</code> | <code>(batch_size, num_heads, hidden_size) → num_heads is not None → input_shape</code> |
| <a id="decision-dfb3095f6b9f"></a><code>nccl.Communicator.init</code> | <code>nccl.Communicator.init(nranks=nranks, rank=rank, unique_id=unique_id) → nccl_comm</code> |
| <a id="decision-ded826a849c9"></a><code>out_shape_k</code> | <code>(batch_size, seq_len, num_heads_k, head_dim) → qkv.ndim == 3 → out_shape_k</code> |
| <a id="decision-ef528c9e80cf"></a><code>out_shape_q</code> | <code>(batch_size, seq_len, num_heads_q, head_dim) → qkv.ndim == 3 → out_shape_q</code> |
| <a id="decision-a90a304d993f"></a><code>out_shape_v</code> | <code>(batch_size, seq_len, num_heads_v, head_dim) → qkv.ndim == 3 → out_shape_v</code> |
| <a id="decision-564e14640434"></a><code>pytest.mark.parametrize</code> | <code>pytest.mark.parametrize('hidden_dim', &#91;1024, 2048, 4096, 7168, 8192&#93;) → test_trtllm_allreduce_fusion</code> <br> <code>pytest.mark.parametrize('world_size', &#91;2, 4&#93;) → test_trtllm_allreduce_fusion_gpu_offset</code> <br> <code>pytest.mark.parametrize(('headdim', 'rotary_dim', 'x_offset'), &#91;(104, 64, 8), (96, 72, 0)&#93;) → 函数入口</code> |
| <a id="decision-356dcfcc1538"></a><code>regs_per_thread</code> | <code>32 → regs_per_thread</code> |
| <a id="decision-8c30f605c536"></a><code>threads_per_row</code> | <code>16 → ¬(N &lt;= 64) ∧ N &lt;= 128 → threads_per_row</code> <br> <code>256 → (limit, threads) ∈ &#91;(64, 8), (128, 16), (256, 32), (512, 64), (4096, 128)&#93; → threads_per_row</code> <br> <code>256 → threads_per_row</code> <br> <code>32 → ¬(N &lt;= 64) ∧ ¬(N &lt;= 128) ∧ N &lt;= 256 → threads_per_row</code> <br> <code>64 → ¬(N &lt;= 64) ∧ ¬(N &lt;= 128) ∧ ¬(N &lt;= 256) ∧ N &lt;= 512 → threads_per_row</code> <br> <code>8 → N &lt;= 64 → threads_per_row</code> <br> <code>None → ¬(N &lt;= 64) ∧ ¬(N &lt;= 128) ∧ ¬(N &lt;= 256) ∧ ¬(N &lt;= 512) → threads_per_row</code> |
| <a id="decision-1f193ccdc77d"></a><code>vals&#91;idx</code> | <code>a - b → step ∈ cutlass.range_constexpr(log_n) ∧ j ∈ cutlass.range(1 &lt;&lt; log_n - 1, unroll_full=True) ∧ col ∈ cutlass.range(cute.size(vals, mode=&#91;1&#93;), unroll_full=True) → vals&#91;idx + stride, col&#93;</code> |
| <a id="decision-9ba162a23109"></a><code>这里的实参/绑定只对其真实函数和分支负责。改变外部回调、上游输入或后端后需重走正常入口。</code> | <code>(128, 128) → row_bytes &gt;= 48 * 1024 → (num_threads, threads_per_row)</code> <br> <code>(256, 256) → ¬(row_bytes &gt;= 48 * 1024) ∧ row_bytes &gt; 16 * 1024 → (num_threads, threads_per_row)</code> <br> <code>(ws, rank, num_max_blocks, eps) → (self.ws, self.rank, self.num_max_blocks, self.eps)</code> |

固定源码示例。[rmsnorm_config.py L139](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rmsnorm_config.py#L139) · [rmsnorm_config.py L178](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rmsnorm_config.py#L178)

<a id="decide-reject"></a>

## 怎样从拒绝条件找出需要修改的输入

Python 入口在相应分支检查 shape、dtype、参数组合或可用后端。表中写“触发”时，表达式为真即执行所列异常。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-51c4255b36ea"></a><code>HadamardTransform.__call__</code> | <code>入口或内部要求 mO.element_type == plan.dtype → plan=self.plan</code> <br> <code>入口或内部要求 mX.element_type == plan.dtype → plan=self.plan</code> |
| <a id="decision-f84515e9686a"></a><code>RMSNorm.__call__</code> | <code>入口或内部要求 mX.element_type == self.dtype</code> |
| <a id="decision-7c142c1a6c71"></a><code>RMSNormBackward.__call__</code> | <code>入口或内部要求 mX.element_type == self.dtype</code> |
| <a id="decision-8ae5b09dc14f"></a><code>RMSNormBackward.__init__</code> | <code>触发 ValueError self.N &gt; 128 * 1024 and self.dtype.width &gt;= 32； 'RMSNormBackward does not support N &gt; 128k with dtype &gt;= 32 bits'</code> |
| <a id="decision-dfd7b41243d5"></a><code>RmsFinalReduce.__call__</code> | <code>入口或内部要求 mX.element_type == self.dtype</code> |
| <a id="decision-4df230383073"></a><code>RotaryKernel.__call__</code> | <code>入口或内部要求 mCos.element_type == mSin.element_type</code> <br> <code>入口或内部要求 mO.element_type == self.dtype</code> <br> <code>入口或内部要求 mX.element_type == self.dtype</code> |
| <a id="decision-3a7e323eb086"></a><code>RotaryKernel.__call__；在 ¬(const_expr(not self.interleaved))</code> | <code>入口或内部要求 128 // mCos.element_type.width % vecsize_cs == 0</code> |
| <a id="decision-293e75d054c9"></a><code>Softmax.__call__</code> | <code>入口或内部要求 mX.element_type == self.dtype</code> |
| <a id="decision-07c3c99648bb"></a><code>SoftmaxBackward.__call__</code> | <code>入口或内部要求 mdY.element_type == self.dtype</code> |
| <a id="decision-957759742fef"></a><code>TailDirectStorePlan.build</code> | <code>入口或内部要求 cls.is_feasible(log_n, order, bit_shift, log_copy_vecsize, dtype_width)</code> |
| <a id="decision-6c3f563f9ca7"></a><code>TopK.__call__</code> | <code>入口或内部要求 mIndices.element_type == Int32</code> <br> <code>入口或内部要求 mValues.element_type == self.dtype</code> <br> <code>入口或内部要求 mX.element_type == self.dtype</code> |
| <a id="decision-c0a36b37292c"></a><code>TopK.kernel</code> | <code>入口或内部要求 self.k % vecsize_out == 0 → vecsize_out=const_expr(min(self.k, vecsize, 128 // mIndices.element_type.width))</code> |
| <a id="decision-df4429840a7b"></a><code>TopKBackward.__call__</code> | <code>入口或内部要求 mIndices.element_type == Int32</code> <br> <code>入口或内部要求 mdValues.element_type == self.dtype</code> |
| <a id="decision-047751332a7b"></a><code>TopKBackward.__call__；在 const_expr(mValues is not None)</code> | <code>入口或内部要求 mValues.element_type == self.dtype</code> |
| <a id="decision-4bd5cdd430da"></a><code>TopKBackward._get_tiled_copy</code> | <code>入口或内部要求 N % vecsize == 0； f'Input N {N} is not divisible by vector size {vecsize}' → vecsize=min(N, 128 // self.dtype.width)</code> |
| <a id="decision-0baa59aec706"></a><code>_hadamard_transform_fwd</code> | <code>入口或内部要求 x.dtype == out.dtype； 'Output dtype must match input dtype'</code> <br> <code>入口或内部要求 x.dtype in &#91;torch.float16, torch.bfloat16, torch.float32&#93;； 'Unsupported dtype'</code> |
| <a id="decision-e46a3bbc5cf5"></a><code>_launch_rotary</code> | <code>入口或内部要求 cos.dtype == sin.dtype and cos.shape == sin.shape</code> |
| <a id="decision-a80ca07915fd"></a><code>_rmsnorm_bwd</code> | <code>入口或内部要求 x.dtype in supported_types； 'Unsupported dtype' → supported_types={torch.float16, torch.bfloat16, torch.float32}</code> |
| <a id="decision-77cdf3fe57b1"></a><code>_rmsnorm_bwd；在 dresidual is not None</code> | <code>入口或内部要求 dresidual.dtype in supported_types； 'Residual must be float16, bfloat16, or float32' → supported_types={torch.float16, torch.bfloat16, torch.float32}</code> |
| <a id="decision-84aa2373c517"></a><code>_rmsnorm_bwd；在 dresidual_out is not None</code> | <code>入口或内部要求 dresidual_out.dtype in supported_types； 'Residual must be float16, bfloat16, or float32' → supported_types={torch.float16, torch.bfloat16, torch.float32}</code> |
| <a id="decision-cc7f89b43c50"></a><code>_rmsnorm_bwd；在 weight is not None</code> | <code>入口或内部要求 weight.dtype in supported_types； 'Weight must be float32, float16 or bfloat16' → supported_types={torch.float16, torch.bfloat16, torch.float32}</code> |
| <a id="decision-ea27efa947a0"></a><code>_rmsnorm_fwd</code> | <code>入口或内部要求 x.dtype in supported_types； 'Unsupported dtype' → supported_types={torch.float16, torch.bfloat16, torch.float32}</code> |
| <a id="decision-c445faf5a7af"></a><code>_rmsnorm_fwd；在 residual is not None</code> | <code>入口或内部要求 residual.dtype in supported_types； 'Residual must be float16, bfloat16, or float32' → supported_types={torch.float16, torch.bfloat16, torch.float32}</code> |
| <a id="decision-4e6214250190"></a><code>_rmsnorm_fwd；在 weight is not None</code> | <code>入口或内部要求 weight.dtype in supported_types； 'Weight must be float32, float16 or bfloat16' → supported_types={torch.float16, torch.bfloat16, torch.float32}</code> |
| <a id="decision-4bd3b666b505"></a><code>_softmax_backward</code> | <code>入口或内部要求 dy.dtype in &#91;torch.float16, torch.bfloat16, torch.float32&#93;； 'Unsupported dtype'</code> <br> <code>入口或内部要求 y.dtype == dy.dtype； 'dy and y must have same dtype'</code> |
| <a id="decision-42fa4ffec399"></a><code>_softmax_fwd</code> | <code>入口或内部要求 x.dtype in &#91;torch.float16, torch.bfloat16, torch.float32&#93;； 'Unsupported dtype'</code> |
| <a id="decision-7d1f9204a6a8"></a><code>_topk_bwd</code> | <code>入口或内部要求 dvalues.dtype in &#91;torch.float16, torch.bfloat16, torch.float32&#93;； 'Unsupported dtype'</code> |
| <a id="decision-d690f7abd6e1"></a><code>_topk_fwd</code> | <code>入口或内部要求 x.dtype in &#91;torch.float16, torch.bfloat16, torch.float32&#93;； 'Unsupported dtype'</code> |
| <a id="decision-ffd2985b6598"></a><code>apply_rotary</code> | <code>入口或内部要求 cos.dtype == sin.dtype； 'cos and sin must have the same dtype'</code> <br> <code>入口或内部要求 cos.dtype in supported_types and sin.dtype in supported_types； 'Unsupported cos/sin dtype' → supported_types={torch.float16, torch.bfloat16, torch.float32}</code> <br> <code>入口或内部要求 rotary_dim % 8 == 0； 'rotary_dim must be divisible by 8' → rotary_dim=rotary_dim_half * 2</code> <br> <code>入口或内部要求 rotary_dim &lt;= headdim → rotary_dim=rotary_dim_half * 2</code> |
| <a id="decision-1251dfde2cbf"></a><code>apply_rotary</code> | <code>入口或内部要求 x.dtype in supported_types； 'Unsupported x dtype' → supported_types={torch.float16, torch.bfloat16, torch.float32}</code> |
| <a id="decision-466e22ca73e3"></a><code>apply_rotary；在 ¬(not is_varlen)</code> | <code>入口或内部要求 cu_seqlens.dtype == torch.int32； 'cu_seqlens must have dtype torch.int32'</code> |
| <a id="decision-dfaea75f8a5c"></a><code>layernorm_fwd</code> | <code>入口或内部要求 weight.dtype == torch.float32； 'Weight must be float32'</code> <br> <code>入口或内部要求 x.dtype in &#91;torch.float16, torch.bfloat16, torch.float32&#93;； 'Unsupported dtype'</code> |
| <a id="decision-e3859566c783"></a><code>layernorm_fwd；在 bias is not None</code> | <code>入口或内部要求 bias.dtype == torch.float32； 'Bias must be float32'</code> |
| <a id="decision-d4b07c4fb14f"></a><code>online_softmax_reduce</code> | <code>入口或内部要求 x.dtype == Float32； 'x must be of type Float32'</code> |
| <a id="decision-14e879c215af"></a><code>test_c48_nvfp4_unsupported</code> | <code>条件满足时跳过测试 not has_fp4_dtype； 'torch.float4_e2m1fn_x2 not available'</code> |
| <a id="decision-0fa0100738cc"></a><code>test_fallback_knobs_nvfp4</code> | <code>条件满足时跳过测试 not has_fp4_dtype； 'torch.float4_e2m1fn_x2 not available'</code> |
| <a id="decision-a95b7acbfbf9"></a><code>test_fused_add_rmsnorm_contiguous_overflow</code> | <code>测试要求 x.is_contiguous() and r.is_contiguous() → r=torch.randn(_OVERFLOW_M, _OVERFLOW_H, dtype=_OVERFLOW_DTYPE, device='cuda')；x=torch.randn(_OVERFLOW_M, _OVERFLOW_H, dtype=_OVERFLOW_DTYPE, device='cuda')</code> |
| <a id="decision-105b8942fd3e"></a><code>test_fused_add_rmsnorm_int64_stride</code> | <code>测试要求 not x.is_contiguous() → x=torch.as_strided(buf_x, (2, H), (_INT64_STRIDE, 1))</code> |
| <a id="decision-b32714a6ee0a"></a><code>test_fused_add_rmsnorm_quant_contiguous_overflow</code> | <code>测试要求 x.is_contiguous() and r.is_contiguous() → r=torch.randn(_OVERFLOW_M, _OVERFLOW_H, dtype=_OVERFLOW_DTYPE, device='cuda')；x=torch.randn(_OVERFLOW_M, _OVERFLOW_H, dtype=_OVERFLOW_DTYPE, device='cuda')</code> |
| <a id="decision-0c00cbe19018"></a><code>test_fused_add_rmsnorm_quant_int64_stride</code> | <code>测试要求 not x.is_contiguous() → x=torch.as_strided(buf_x, (2, H), (_INT64_STRIDE, 1))</code> |
| <a id="decision-ca1573d88ff7"></a><code>test_gemma_fused_add_rmsnorm_contiguous_overflow</code> | <code>测试要求 x.is_contiguous() and r.is_contiguous() → r=torch.randn(_OVERFLOW_M, _OVERFLOW_H, dtype=_OVERFLOW_DTYPE, device='cuda')；x=torch.randn(_OVERFLOW_M, _OVERFLOW_H, dtype=_OVERFLOW_DTYPE, device='cuda')</code> |
| <a id="decision-a503d6c27c1f"></a><code>test_gemma_rmsnorm_contiguous_overflow</code> | <code>测试要求 x.is_contiguous() → x=torch.randn(_OVERFLOW_M, _OVERFLOW_H, dtype=_OVERFLOW_DTYPE, device='cuda')</code> |
| <a id="decision-194496bddc42"></a><code>test_layernorm_contiguous_overflow</code> | <code>测试要求 x.is_contiguous() → x=torch.randn(_OVERFLOW_M, _OVERFLOW_H, dtype=dtype, device='cuda')</code> |
| <a id="decision-9a5908321f36"></a><code>test_lut_nvfp4</code> | <code>条件满足时跳过测试 not has_fp4_dtype； 'torch.float4_e2m1fn_x2 not available'</code> |
| <a id="decision-916b273e750d"></a><code>test_nvfp4_roundtrip_dequantize</code> | <code>条件满足时跳过测试 not has_fp4_dtype； 'torch.float4_e2m1fn_x2 not available'</code> |
| <a id="decision-227d2d7cba40"></a><code>test_qk_rmsnorm_contiguous_overflow</code> | <code>测试要求 x.is_contiguous() → x=torch.randn(B, N, head_dim, dtype=dtype, device='cuda')</code> |
| <a id="decision-2fc708f529ad"></a><code>test_rmsnorm_contiguous_overflow</code> | <code>测试要求 x.is_contiguous() → x=torch.randn(_OVERFLOW_M, _OVERFLOW_H, dtype=_OVERFLOW_DTYPE, device='cuda')</code> |
| <a id="decision-9f6bda6eeac3"></a><code>test_rmsnorm_int64_stride</code> | <code>测试要求 not x.is_contiguous() → x=torch.as_strided(buf, (2, H), (_INT64_STRIDE, 1))</code> |
| <a id="decision-e91d61a0fce7"></a><code>test_rmsnorm_quant_contiguous_overflow</code> | <code>测试要求 x.is_contiguous() → x=torch.randn(_OVERFLOW_M, _OVERFLOW_H, dtype=_OVERFLOW_DTYPE, device='cuda')</code> |
| <a id="decision-04c9b2595e9a"></a><code>test_rmsnorm_quant_int64_stride</code> | <code>测试要求 not x.is_contiguous() → x=torch.as_strided(buf, (2, H), (_INT64_STRIDE, 1))</code> |

固定源码示例。[reduce.py L198](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/reduce.py#L198) · [rms_final_reduce.py L55](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rms_final_reduce.py#L55)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-87712bef5f2e"></a><code>_run_graph_buffer_ipc_meta_worker</code> | <code>测试要求 len(handle_bytes) == ipc_handle_size * expected_num_buffers → expected_num_buffers=2；ipc_handle_size=64</code> |
| <a id="decision-51dc6c625d67"></a><code>rmsnorm_bwd_tuned</code> | <code>触发 RuntimeError config is None； 'rmsnorm_bwd_tuned requires a config (provided automatically by the @autotune decorator). Use rmsnorm_bwd for the un-tuned path.'</code> |
| <a id="decision-3e7bb4060ddb"></a><code>rmsnorm_bwd_tuned；在 ¬(dw_partial is not None) ∧ ¬(db_partial is not None)</code> | <code>触发 ValueError sm_count is None； 'rmsnorm_bwd_tuned: sm_count is required when neither dw_partial nor db_partial is provided.'</code> |
| <a id="decision-d345502345d2"></a><code>rmsnorm_fwd_tuned</code> | <code>触发 RuntimeError config is None； 'rmsnorm_fwd_tuned requires a config (provided automatically by the @autotune decorator). Use rmsnorm_fwd for the un-tuned path.'</code> |
| <a id="decision-ff6c7e79b62a"></a><code>test_norm_compilation_without_fp8</code> | <code>测试要求 module is not None → module=spec.build_and_load()</code> |

固定源码示例。[rmsnorm.py L1329-L1332](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rmsnorm.py#L1329-L1332) · [rmsnorm.py L1343-L1346](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rmsnorm.py#L1343-L1346)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-70f42693410b"></a><code>HadamardTransformPlan._compute_bit_orders；在 (stage, bit_shift) ∈ enumerate(self.bit_shifts)</code> | <code>入口或内部要求 bit_shift &lt;= len(order.v) → order=BitOrder.initial(self.log_n, self.log_threads_per_transform, self.log_copy_vecsize)</code> |
| <a id="decision-f41a6f622998"></a><code>online_softmax_reduce；在 const_expr(reduction_buffer is not None)</code> | <code>入口或内部要求 cluster_n == 1 or mbar_ptr is not None</code> |
| <a id="decision-6ee0d582c28f"></a><code>online_softmax_reduce；在 const_expr(reduction_buffer is not None) ∧ const_expr(warps_per_row &gt; 1 or cluster_n &gt; 1)</code> | <code>入口或内部要求 reduction_buffer.element_type == Int64； 'reduction_buffer must be of type cute.Int64'</code> |
| <a id="decision-50e45e87aac8"></a><code>row_reduce；在 const_expr(reduction_buffer is not None)</code> | <code>入口或内部要求 cluster_n == 1 or mbar_ptr is not None</code> |

固定源码示例。[reduce.py L172-L174](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/reduce.py#L172-L174) · [reduce.py L217-L219](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/reduce.py#L217-L219)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-62df5dca8020"></a><code>&lt;module&gt;</code> | <code>条件满足时跳过测试 not torch.cuda.is_available()； 'CUDA is required'</code> |
| <a id="decision-2ea5dfd62d12"></a><code>ApplyRotaryEmbKV_.forward</code> | <code>入口或内部要求 two == 2</code> |
| <a id="decision-0df0a5e603c0"></a><code>BitOrder.exchange</code> | <code>入口或内部要求 0 &lt;= bit_shift &lt;= len(self.v) → bit_shift=len(self.v)</code> |
| <a id="decision-6b04deb24da4"></a><code>HadamardTransformPlan.__init__</code> | <code>入口或内部要求 ept &gt;= 1 and ept &amp; ept - 1 == 0； 'ept must be a power of 2' → ept=self.default_ept_for(self.N_padded)</code> <br> <code>入口或内部要求 self.N_padded &lt;= _MAX_N</code> <br> <code>入口或内部要求 self.copy_vecsize &amp; self.copy_vecsize - 1 == 0</code> <br> <code>入口或内部要求 self.ept % self.vecsize == 0</code> <br> <code>入口或内部要求 self.vecsize &amp; self.vecsize - 1 == 0</code> |
| <a id="decision-4b85cfc6d557"></a><code>HadamardTransformPlan._compute_bit_orders</code> | <code>入口或内部要求 sorted(consumed_bits) == list(range(self.log_n)) → consumed_bits=tuple((bit for order, bit_shift in zip(bit_orders, self.bit_shifts) for bit in order.hadamard_bits(bit_shift)))</code> |
| <a id="decision-140b12088310"></a><code>TailDirectStorePlan.build</code> | <code>入口或内部要求 all((is_value == (i % 2 == 0) for i, (is_value, _, _) in enumerate(runs))) → runs=store_order.owner_runs(log_n)</code> |
| <a id="decision-279723efc3ee"></a><code>TopKBackward.__init__</code> | <code>入口或内部要求 k &lt;= 32768</code> <br> <code>入口或内部要求 k &lt;= N</code> |
| <a id="decision-f345dfab8e2b"></a><code>_log2_exact</code> | <code>入口或内部要求 n &gt;= 1 and n &amp; n - 1 == 0； f'{name} must be a power of 2'</code> |
| <a id="decision-68bbbd480367"></a><code>_rmsnorm_bwd；在 dw_partial is None and db_partial is None</code> | <code>入口或内部要求 sm_count is not None</code> |
| <a id="decision-2a2c76bfb046"></a><code>apply_rotary</code> | <code>入口或内部要求 seqlen_ro &gt;= seqlen → seqlen=max_seqlen</code> |
| <a id="decision-e2649f19d2aa"></a><code>apply_rotary_emb_qkv_</code> | <code>入口或内部要求 num_heads_q is not None</code> |
| <a id="decision-381de84403fd"></a><code>apply_rotary；在 ¬(not is_varlen)</code> | <code>入口或内部要求 max_seqlen is not None</code> |
| <a id="decision-d6533c5dd1d7"></a><code>exchange</code> | <code>入口或内部要求 0 &lt;= bit_shift &lt;= log_ept； 'bit_shift must be in &#91;0, log2(ept)&#93;' → bit_shift=log_ept；log_ept=int(math.log2(ept))</code> |
| <a id="decision-4cd22e321f27"></a><code>multi_process_parallel；在 i ∈ range(world_size)</code> | <code>测试要求 procs&#91;i&#93;.exitcode == 0 → procs=&#91;&#93;</code> |

固定源码示例。[rmsnorm.py L1175](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rmsnorm.py#L1175) · [rotary.py L493](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rotary.py#L493)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-fe865d28c2a7"></a><code>BitOrder.exchange</code> | <code>入口或内部要求 len(new_thread_bits) == len(self.t) → new_thread_bits=address_bits&#91;bit_shift:bit_shift + log_threads&#93;</code> <br> <code>入口或内部要求 len(new_value_bits) == len(self.v) → new_value_bits=l + r if not tail_register_permute else r + l</code> |
| <a id="decision-57d0e41416e6"></a><code>RotaryKernel.kernel；在 ¬(const_expr(not self.interleaved)) ∧ h ∈ cutlass.range_constexpr(self.tile_h)</code> | <code>入口或内部要求 cute.size(tCrX_f32.shape) == cute.size(rCos) * 2 → rCos=cute.make_rmem_tensor(tCSrCos.shape, Float32)；tCrX_f32=tXrX_g2r&#91;None, None, None, h&#93;.to(Float32)</code> |
| <a id="decision-33eeaf982092"></a><code>test_preallocated_block_scale_wrong_dtype</code> | <code>条件满足时跳过测试 not has_fp4_dtype； 'torch.float4_e2m1fn_x2 not available'</code> |
| <a id="decision-a39e935ef7fa"></a><code>test_preallocated_block_scale_wrong_shape</code> | <code>条件满足时跳过测试 not has_fp4_dtype； 'torch.float4_e2m1fn_x2 not available'</code> |
| <a id="decision-4077b207c370"></a><code>test_preallocated_output_nvfp4</code> | <code>条件满足时跳过测试 not has_fp4_dtype； 'torch.float4_e2m1fn_x2 not available'</code> |

固定源码示例。[rotary.py L270](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rotary.py#L270) · [hadamard.py L145](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/transform/hadamard.py#L145)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-f52c518f3d3b"></a><code>BitOrder.initial</code> | <code>入口或内部要求 0 &lt;= log_copy_vecsize &lt;= log_ept → log_ept=log_n - log_threads_per_transform</code> <br> <code>入口或内部要求 len(thread_bits) == log_threads_per_transform → thread_bits=tuple(range(thread_start, thread_stop))</code> <br> <code>入口或内部要求 len(value_bits) == log_ept → log_ept=log_n - log_threads_per_transform；value_bits=tuple(range(log_copy_vecsize)) + tuple(range(thread_stop, log_n))</code> |
| <a id="decision-ad657d4f587d"></a><code>HadamardTransformPlan.__init__</code> | <code>入口或内部要求 2 &lt;= N &lt;= _MAX_N； f'Hadamard requires 2 &lt;= last dim &lt;= {_MAX_N}'</code> <br> <code>入口或内部要求 rows_per_block * self.threads_per_transform &lt;= 1024； 'block size exceeds 1024 threads' → rows_per_block=self.default_rows_per_block(self.threads_per_transform, self.N_padded)</code> <br> <code>入口或内部要求 rows_per_block &gt;= 1 → rows_per_block=self.default_rows_per_block(self.threads_per_transform, self.N_padded)</code> |
| <a id="decision-bf2ca88eda88"></a><code>HadamardTransformPlan.__init__</code> | <code>入口或内部要求 self.N_padded % ept == 0； 'Padded Hadamard dimension must be divisible by ept' → ept=self.default_ept_for(self.N_padded)</code> <br> <code>入口或内部要求 self.log_ept == self.log_n - self.log_threads_per_transform</code> <br> <code>入口或内部要求 self.threads_per_transform &gt;= 1 and self.threads_per_transform &amp; self.threads_per_transform - 1 == 0； 'N_padded / ept must be a power of 2'</code> |
| <a id="decision-d23e538c3e56"></a><code>RotaryKernel.__call__</code> | <code>入口或内部要求 cute.rank(mX) == (3 if const_expr(self.is_varlen) else 4)</code> <br> <code>入口或内部要求 mCos.shape&#91;1&#93; * 2 == self.dim</code> <br> <code>入口或内部要求 mCos.shape&#91;1&#93; == mSin.shape&#91;1&#93;</code> <br> <code>入口或内部要求 tiler_mn&#91;0&#93; % (self.num_threads // threads_per_row_cs) == 0 → threads_per_row_cs=math.gcd(32, vecs_per_row_cs)；tiler_mn=(self.num_threads // threads_per_row * multiple, self.tile_d)</code> |
| <a id="decision-4a3aada09981"></a><code>TailDirectStorePlan.build；在 (is_value, start, width) ∈ runs</code> | <code>入口或内部要求 order_offset is not None → order_offset=store_order.run_offset(start, width, on='v' if is_value else 't')</code> |
| <a id="decision-9fd85c8452af"></a><code>_apply_rotary_qkv_inplace；在 qkv.dim() == 5</code> | <code>入口或内部要求 three == 3</code> |
| <a id="decision-5b371a65a470"></a><code>_apply_rotary_qkv_inplace；在 ¬(qkv.dim() == 5)</code> | <code>入口或内部要求 qkv.dim() == 4</code> <br> <code>入口或内部要求 qkv.shape&#91;2&#93; == num_heads_q + 2 * num_heads_k → num_heads_k=(qkv.shape&#91;2&#93; - num_heads_q) // 2</code> |
| <a id="decision-f9bf08862911"></a><code>_hadamard_thread_col</code> | <code>入口或内部要求 n == 1 &lt;&lt; log_n； 'hadamard_thread_col requires power-of-two size' → log_n=int(math.log2(n))；n=cute.size(vals, mode=&#91;0&#93;)</code> |
| <a id="decision-1e020faf9599"></a><code>_hadamard_transform_fwd</code> | <code>入口或内部要求 2 &lt;= N &lt;= _MAX_N； f'Hadamard transform supports last dimension in &#91;2, {_MAX_N}&#93;' → N=x.size(1)</code> <br> <code>入口或内部要求 out.shape == x.shape； 'Output shape must match input'</code> <br> <code>入口或内部要求 x.dim() == 2； 'Input must be 2D'</code> |
| <a id="decision-dd5103fecb22"></a><code>_launch_rotary</code> | <code>入口或内部要求 x.stride(-1) == 1 and out.stride(-1) == 1； 'Rotary vectorized path requires last-dim stride 1'</code> |
| <a id="decision-798bb3817892"></a><code>_rmsnorm_bwd</code> | <code>入口或内部要求 x.dim() in (2, 3)； 'Input must be 2D or 3D'</code> |
| <a id="decision-700d22c38726"></a><code>_rmsnorm_bwd；在 dresidual is not None</code> | <code>入口或内部要求 dresidual.shape == x.shape</code> |
| <a id="decision-0b522b32fecf"></a><code>_rmsnorm_bwd；在 dresidual_out is not None</code> | <code>入口或内部要求 dresidual_out.shape == x.shape</code> |
| <a id="decision-9b9e4a410f55"></a><code>_rotary_inplace_bwd</code> | <code>入口或内部要求 max_seqlen is not None → max_seqlen=dout.shape&#91;1&#93; if cu_seqlens is None else max_seqlen</code> |
| <a id="decision-77f1ccc693d6"></a><code>_run_correctness_worker；在 token_num ∈ token_nums ∧ pattern_code ∈ pattern_codes ∧ swizzled_layout_code ∈ swizzled_layout_codes ∧ launch_with_pdl ∈ launch_with_pdls ∧ use_oneshot ∈ use_oneshots ∧ trigger_completion_at_end ∈ trigger_completion_at_ends ∧ fp32_acc ∈ fp32_accs</code> | <code>测试要求 hidden_dim % SF_VEC_SIZE == 0； 'hidden_dim must be divisible by SF_VEC_SIZE'</code> |
| <a id="decision-6e909373b0a0"></a><code>_run_graph_buffer_ipc_meta_worker</code> | <code>测试要求 all((isinstance(o, int) and o &gt;= 0 for o in offsets))</code> <br> <code>测试要求 all((len(off) == expected_num_buffers for off in all_offsets)) → all_offsets=&#91;None&#93; * world_size；expected_num_buffers=2</code> <br> <code>测试要求 len(handle_bytes) == 0 and len(offsets) == 0</code> <br> <code>测试要求 len(offsets) == expected_num_buffers → expected_num_buffers=2</code> |
| <a id="decision-012e969827b6"></a><code>_softmax_backward</code> | <code>入口或内部要求 dy.dim() == 2； 'dy must be 2D'</code> <br> <code>入口或内部要求 dy.shape == y.shape； 'dy and y must have same shape'</code> <br> <code>入口或内部要求 y.dim() == 2； 'y must be 2D'</code> |
| <a id="decision-8043f199a4cc"></a><code>_softmax_fwd</code> | <code>入口或内部要求 x.dim() == 2； 'Input must be 2D'</code> |
| <a id="decision-3e507633a2dd"></a><code>_topk_bwd</code> | <code>入口或内部要求 dvalues.dim() == 2； 'dvalues must be 2D'</code> <br> <code>入口或内部要求 indices.dim() == 2； 'indices must be 2D'</code> |
| <a id="decision-9973f6d41cca"></a><code>_topk_bwd；在 values is not None</code> | <code>入口或内部要求 values.dim() == 2； 'values must be 2D'</code> |
| <a id="decision-b0468fcdcfbd"></a><code>_topk_fwd</code> | <code>入口或内部要求 k &gt; 0 and k &lt;= x.shape&#91;1&#93;</code> <br> <code>入口或内部要求 x.dim() == 2； 'Input must be 2D'</code> |
| <a id="decision-4844675a38ba"></a><code>apply_rotary</code> | <code>入口或内部要求 headdim % 8 == 0； 'headdim must be divisible by 8'</code> <br> <code>入口或内部要求 headdim &lt;= 512； 'Only support headdim &lt;= 512'</code> |
| <a id="decision-9680af15480f"></a><code>apply_rotary_emb_qkv_</code> | <code>入口或内部要求 qkv.dim() == 4</code> |
| <a id="decision-de0dccc8b0b0"></a><code>hadamard_transform_fwd</code> | <code>入口或内部要求 1 &lt;= N &lt;= _MAX_N； f'Hadamard transform supports last dimension in &#91;1, {_MAX_N}&#93;' → N=x.size(-1)</code> <br> <code>入口或内部要求 x.dim() &gt;= 1</code> |
| <a id="decision-70ffab75eca1"></a><code>hadamard_transform_ref</code> | <code>入口或内部要求 1 &lt;= N &lt;= _MAX_N； f'Hadamard transform supports last dimension in &#91;1, {_MAX_N}&#93;' → N=x.size(-1)</code> <br> <code>入口或内部要求 x.dim() &gt;= 1</code> |
| <a id="decision-1ae75426079f"></a><code>layernorm_fwd</code> | <code>入口或内部要求 weight.dim() == 1； 'Weight must be 1D'</code> <br> <code>入口或内部要求 x.dim() == 2； 'Input must be 2D'</code> |
| <a id="decision-2e822cacb889"></a><code>layernorm_fwd；在 bias is not None</code> | <code>入口或内部要求 bias.dim() == 1； 'Bias must be 1D'</code> |
| <a id="decision-7ff747b086b8"></a><code>main；在 (rank, code) ∈ enumerate(codes)</code> | <code>入口或内部要求 code == 0</code> |
| <a id="decision-61bf129d008c"></a><code>qk_rmsnorm_cute</code> | <code>入口或内部要求 len(shape) == 3； 'QKRMSNorm expects 3D input &#91;batch, heads, head_dim&#93;' → shape=input.shape</code> |
| <a id="decision-d9a7f1cac526"></a><code>rms_final_reduce</code> | <code>入口或内部要求 x.ndim == 2</code> |
| <a id="decision-12daa113daac"></a><code>sum_swap_shuffle</code> | <code>入口或内部要求 numvec &lt;= 32 // subwarp_size → numvec=cute.size(X, mode=&#91;1&#93;)</code> <br> <code>入口或内部要求 subwarp_size &gt;= 1 and subwarp_size &lt;= 32 and (subwarp_size == 1 &lt;&lt; int(math.log2(subwarp_size)))</code> <br> <code>入口或内部要求 warp_size &lt;= 32 and warp_size % subwarp_size == 0 and (warp_size == 1 &lt;&lt; int(math.log2(warp_size)))</code> |
| <a id="decision-82a319e41f59"></a><code>test_qk_rmsnorm_contiguous_overflow</code> | <code>测试要求 B * N * head_dim &gt; 2 ** 31</code> |

固定源码示例。[reduce.py L303-L307](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/reduce.py#L303-L307) · [reduce.py L308-L312](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/reduce.py#L308-L312)

<a id="decide-tests"></a>

## 测试覆盖哪些输入和参考输出

以固定驱动实际消费的输入和比较器为准。生成测试或允许某项 dtype，只能确定测试的覆盖面。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-36db98b1815b"></a><code>test_compare_with_sglang_style_page_table</code> | <code>num_rows=&#91;8, 32&#93;；max_len=&#91;4096, 8192&#93;；k=&#91;256, 512, 1024, 2048&#93;；dtype=&#91;torch.float32, torch.float16&#93; → k &gt; max_len flashinfer.top_k_page_table_transform, sglang_style_topk_page_table_transform；原 assert 谓词；实际要求 accuracy &gt;= min_accuracy</code> |
| <a id="decision-fc5abd0de408"></a><code>test_compare_with_sglang_style_ragged</code> | <code>num_rows=&#91;8, 32&#93;；max_len=&#91;4096, 8192&#93;；k=&#91;256, 512, 1024, 2048&#93;；dtype=&#91;torch.float32, torch.float16&#93; → k &gt; max_len flashinfer.top_k_ragged_transform, sglang_style_topk_ragged_transform；原 assert 谓词；实际要求 accuracy &gt;= min_accuracy</code> |
| <a id="decision-6cbc94fd5610"></a><code>test_dropout_layer_norm_eval</code> | <code>weight_dtype=&#91;torch.float32, torch.float16&#93;；input_dtype,residual_dtype=&#91;(torch.float16, torch.float16), (torch.float16, torch.float32), (torch.float32, torch.float32)&#93; + (&#91;(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)&#93; if is_sm8x else &#91;&#93;)；hidden_size=&#91;768, 1024, 1280, 1536, 1600, 2048, 2560, 3072, 4096, 5120&#93; → weight_dtype == torch.float16 and input_dtype == torch.bfloat16 DropoutAddLayerNorm；原 assert 谓词；实际要求 (out - out_ref).abs().max() &lt;= 4 * (out_pt - out_ref).abs().max() + 0.0001</code> |
| <a id="decision-f78ac2a6cc44"></a><code>test_dropout_layer_norm_parallel_residual_prenorm_training</code> | <code>is_rms_norm=&#91;False, True&#93;；tied_norm=&#91;False, True&#93;；has_residual=&#91;True, False&#93;；has_x1=&#91;True, False&#93;；dropout_p=&#91;0.37, 0.0&#93;；weight_dtype=&#91;torch.float32, torch.float16&#93;；input_dtype,residual_dtype=&#91;(torch.float16, torch.float16), (torch.float16, torch.float32), (torch.float32, torch.float32)&#93; + (&#91;(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)&#93; if is_sm8x else &#91;&#93;)；hidden_size=&#91;192, 256, 384, 768, 1024, 1280, 1536, 1600, 2048, 2560, 3000, 3072, 4096, 5120, 6144&#93; → weight_dtype == torch.float16 and input_dtype == torch.bfloat16；is_rms_norm and fused_rms_norm_affine is None our_layer_norm_func, F.layer_norm(residual_pt.to(dtype=weight_dtype), (hidden_size,), weight0_pt, bias0_pt, eps=epsilon).to, F.layer_norm, fused_rms_norm_affine(residual_pt.to(dtype=weight_dtype), weight0_pt, (hidden_size,), eps=epsilon).to, fused_rms_norm_affine, F.layer_norm(residual_pt.to(dtype=weight_dtype), (hidden_size,), weight1_pt, bias1_pt, eps=epsilon).to；原 assert 谓词；实际要求 out0.dtype == input_dtype；(out0 - out0_ref).abs().max() &lt;= 4 * (out0_pt - out0_ref).abs().max() + 0.0001</code> |
| <a id="decision-82ff838fe2df"></a><code>test_dropout_layer_norm_parallel_residual_training</code> | <code>is_rms_norm=&#91;False, True&#93;；tied_norm=&#91;False, True&#93;；has_residual=&#91;True, False&#93;；has_x1=&#91;True, False&#93;；dropout_p=&#91;0.37, 0.0&#93;；weight_dtype=&#91;torch.float32, torch.float16&#93;；input_dtype,residual_dtype=&#91;(torch.float16, torch.float16), (torch.float16, torch.float32), (torch.float32, torch.float32)&#93; + (&#91;(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)&#93; if is_sm8x else &#91;&#93;)；hidden_size=&#91;192, 256, 384, 768, 1024, 1280, 1536, 1600, 2048, 2560, 3000, 3072, 4096, 5120, 6144&#93; → weight_dtype == torch.float16 and input_dtype == torch.bfloat16；is_rms_norm and fused_rms_norm_affine is None our_layer_norm_func, F.layer_norm(residual_pt.to(dtype=weight_dtype), (hidden_size,), weight0_pt, bias0_pt, eps=epsilon).to, F.layer_norm, fused_rms_norm_affine(residual_pt.to(dtype=weight_dtype), weight0_pt, (hidden_size,), eps=epsilon).to, fused_rms_norm_affine, F.layer_norm(residual_pt.to(dtype=weight_dtype), (hidden_size,), weight1_pt, bias1_pt, eps=epsilon).to；原 assert 谓词；实际要求 out0.dtype == input_dtype；(out0 - out0_ref).abs().max() &lt;= 4 * (out0_pt - out0_ref).abs().max() + 0.0001</code> |
| <a id="decision-425775a464e4"></a><code>test_dropout_layer_norm_prenorm_eval</code> | <code>weight_dtype=&#91;torch.float32, torch.float16&#93;；input_dtype,residual_dtype=&#91;(torch.float16, torch.float16), (torch.float16, torch.float32), (torch.float32, torch.float32)&#93; + (&#91;(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)&#93; if is_sm8x else &#91;&#93;)；hidden_size=&#91;768, 1024, 1280, 1536, 1600, 2048, 2560, 3072, 4096, 5120&#93; → weight_dtype == torch.float16 and input_dtype == torch.bfloat16 DropoutAddLayerNorm；原 assert 谓词；实际要求 (out - out_ref).abs().max() &lt;= 4 * (out_pt - out_ref).abs().max() + 0.0001；(residual - residual_ref).abs().max() &lt;= 4 * (residual_pt - residual_ref).abs().max() + 0.0001</code> |
| <a id="decision-57ff07842c0e"></a><code>test_dropout_layer_norm_prenorm_training</code> | <code>is_rms_norm=&#91;False, True&#93;；has_colscale=&#91;True, False&#93;；has_rowscale=&#91;True, False&#93;；has_residual=&#91;True, False&#93;；dropout_p=&#91;0.37, 0.0&#93;；weight_dtype=&#91;torch.float32, torch.float16&#93;；input_dtype,residual_dtype=&#91;(torch.float16, torch.float16), (torch.float16, torch.float32), (torch.float32, torch.float32)&#93; + (&#91;(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)&#93; if is_sm8x else &#91;&#93;)；hidden_size=&#91;192, 256, 384, 768, 1024, 1280, 1536, 1600, 2048, 2560, 3000, 3072, 4096, 5120, 6144&#93; → weight_dtype == torch.float16 and input_dtype == torch.bfloat16；is_rms_norm and FusedRMSNorm is None layer_norm_cls(hidden_size).to, our_layer_norm_cls, our_layer_norm_func, layer_norm_cls；原 assert 谓词；实际要求 out.dtype == input_dtype；residual.dtype == residual_dtype</code> |
| <a id="decision-5163fb648883"></a><code>test_dropout_layer_norm_subset_prenorm_training</code> | <code>has_colscale=&#91;True, False&#93;；has_residual=&#91;True, False&#93;；dropout_p=&#91;0.37, 0.0&#93;；weight_dtype=&#91;torch.float32, torch.float16&#93;；input_dtype,residual_dtype=&#91;(torch.float16, torch.float16), (torch.float16, torch.float32), (torch.float32, torch.float32)&#93; + (&#91;(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)&#93; if is_sm8x else &#91;&#93;)；hidden_size=&#91;192, 256, 384, 768, 1024, 1280, 1536, 1600, 2048, 2560, 3000, 3072, 4096, 5120, 6144&#93; → weight_dtype == torch.float16 and input_dtype == torch.bfloat16 DropoutAddLayerNorm, dropout_add_layer_norm_subset；原 assert 谓词；实际要求 out.dtype == input_dtype；residual.dtype == residual_dtype</code> |
| <a id="decision-4a51cb12c339"></a><code>test_dropout_layer_norm_subset_training</code> | <code>has_colscale=&#91;True, False&#93;；has_residual=&#91;True, False&#93;；dropout_p=&#91;0.37, 0.0&#93;；weight_dtype=&#91;torch.float32, torch.float16&#93;；input_dtype,residual_dtype=&#91;(torch.float16, torch.float16), (torch.float16, torch.float32), (torch.float32, torch.float32)&#93; + (&#91;(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)&#93; if is_sm8x else &#91;&#93;)；hidden_size=&#91;192, 256, 384, 768, 1024, 1280, 1536, 1600, 2048, 2560, 3000, 3072, 4096, 5120, 6144&#93; → weight_dtype == torch.float16 and input_dtype == torch.bfloat16 DropoutAddLayerNorm, dropout_add_layer_norm_subset；原 assert 谓词；实际要求 out.dtype == input_dtype；(out - out_ref).abs().max() &lt;= 4 * (out_pt - out_ref).abs().max() + 0.0001</code> |
| <a id="decision-e0d734bd8461"></a><code>test_dropout_layer_norm_training</code> | <code>is_rms_norm=&#91;False, True&#93;；has_colscale=&#91;True, False&#93;；has_rowscale=&#91;True, False&#93;；has_residual=&#91;True, False&#93;；dropout_p=&#91;0.37, 0.0&#93;；weight_dtype=&#91;torch.float32, torch.float16&#93;；input_dtype,residual_dtype=&#91;(torch.float16, torch.float16), (torch.float16, torch.float32), (torch.float32, torch.float32)&#93; + (&#91;(torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32)&#93; if is_sm8x else &#91;&#93;)；hidden_size=&#91;192, 256, 384, 768, 1024, 1280, 1536, 1600, 2048, 2560, 3000, 3072, 4096, 5120, 6144&#93; → weight_dtype == torch.float16 and input_dtype == torch.bfloat16；is_rms_norm and FusedRMSNorm is None layer_norm_cls(hidden_size).to, our_layer_norm_cls, our_layer_norm_func, layer_norm_cls；原 assert 谓词；实际要求 out.dtype == input_dtype；(out - out_ref).abs().max() &lt;= 4 * (out_pt - out_ref).abs().max() + 0.0001</code> |
| <a id="decision-ed8c2847452f"></a><code>test_fallback_knobs_nvfp4</code> | <code>num_tokens,hidden_size=&#91;(32, 256), (1024, 512), (2048, 1024), (4096, 128)&#93; → pytest.mark.skipif(not has_fp4_dtype, reason='torch.float4_e2m1fn_x2 not available') flashinfer.fused_rmsnorm_silu, rmsnorm_silu_reference, _quantize_to_fp4_reference；_quantize_to_fp4_reference / rmsnorm_silu_reference；实际要求 block_scale.shape == (num_tokens, C // 16)；block_scale.dtype == torch.float8_e4m3fn</code> |
| <a id="decision-0c501b1a278b"></a><code>test_fused_rmsnorm_with_scale</code> | <code>batch_size=&#91;1, 2, 4, 5, 8, 14, 16, 17, 32, 64&#93;；hidden_states=&#91;5120, 320, 4096&#93;；scale=&#91;2.5&#93;；is_moe=&#91;False, True&#93; → reference_torch_rmsnorm_with_scale, reference_torch_rmsnorm, hpc.normalization.fused_rmsnorm_with_scale, rmsnorm_weight.is_contiguous, rmsnorm_weight.contiguous；allclose / reference_torch_rmsnorm / reference_torch_rmsnorm_with_scale；实际要求 allclose(gt_fp32, y_fp32)；allclose(gt_2, y_fp8_2.to(torch.bfloat16), atol=0.15, rtol=0.0125)</code> |
| <a id="decision-edf6aa86e472"></a><code>test_layout_code_not_supported</code> | <code>layout_code=&#91;QuantizationSFLayout.LINEAR, QuantizationSFLayout.SWIZZLED_128x4, QuantizationSFLayout.SWIZZLED_8x4&#93; → 原测试函数；pytest.raises</code> |
| <a id="decision-4126884998fc"></a><code>test_lut_nvfp4</code> | <code>num_tokens,hidden_size=ALL_LUT_SHAPES → pytest.mark.skipif(not has_fp4_dtype, reason='torch.float4_e2m1fn_x2 not available') flashinfer.fused_rmsnorm_silu, rmsnorm_silu_reference, _quantize_to_fp4_reference；_quantize_to_fp4_reference / rmsnorm_silu_reference；实际要求 result.data_ptr() == out.data_ptr()；block_scale.shape == (num_tokens, C // 16)</code> |
| <a id="decision-9ab57952f343"></a><code>test_nvfp4_roundtrip_dequantize</code> | <code>num_tokens,hidden_size=&#91;(1560, 256), (6240, 512), (24960, 1024)&#93; → pytest.mark.skipif(not has_fp4_dtype, reason='torch.float4_e2m1fn_x2 not available') flashinfer.fused_rmsnorm_silu, dequantize_nvfp4, rmsnorm_silu_reference, (dequantized - ref_f32).abs；rmsnorm_silu_reference；实际要求 median_rel_err &lt; 0.5；max_rel_err &lt; 2.0</code> |
| <a id="decision-faad0d4aef6a"></a><code>test_page_table_transform_algorithms</code> | <code>algo=&#91;'auto', 'multi_cta', 'filtered'&#93;；num_rows=&#91;1, 8&#93;；max_len=&#91;4096, 8192&#93;；k=&#91;256, 512&#93;；dtype=&#91;torch.float32, torch.float16&#93; → k &gt; max_len；algo == 'filtered' and (not can_implement_filtered_topk()) set_topk_algo, flashinfer.top_k_page_table_transform, can_implement_filtered_topk；reference_page_table_transform；实际要求 output.shape == (num_rows, k)；output.dtype == torch.int32</code> |
| <a id="decision-a51875eb9a13"></a><code>test_page_table_transform_large_scale</code> | <code>num_rows=&#91;64, 128&#93;；max_len=&#91;8192, 16384&#93;；k=&#91;256, 512&#93; → flashinfer.top_k_page_table_transform；reference_page_table_transform；实际要求 output.shape == (num_rows, k)；accuracy &gt;= min_accuracy</code> |
| <a id="decision-58f02a0e7271"></a><code>test_ragged_transform_algorithms</code> | <code>algo=&#91;'auto', 'multi_cta', 'filtered'&#93;；num_rows=&#91;1, 8&#93;；max_len=&#91;4096, 8192&#93;；k=&#91;256, 512&#93;；dtype=&#91;torch.float32, torch.float16&#93; → k &gt; max_len；algo == 'filtered' and (not can_implement_filtered_topk()) set_topk_algo, flashinfer.top_k_ragged_transform, can_implement_filtered_topk；reference_ragged_transform；实际要求 output.shape == (num_rows, k)；output.dtype == torch.int32</code> |
| <a id="decision-6740c8e896de"></a><code>test_ragged_transform_large_scale</code> | <code>num_rows=&#91;64, 128&#93;；max_len=&#91;8192, 16384&#93;；k=&#91;256, 512&#93; → flashinfer.top_k_ragged_transform；reference_ragged_transform；实际要求 output.shape == (num_rows, k)；accuracy &gt;= min_accuracy</code> |
| <a id="decision-9fcf4f4681ac"></a><code>test_ragged_transform_multi_cta_short_rows</code> | <code>num_rows=&#91;4, 8&#93;；top_k=&#91;256, 2048&#93;；dtype=&#91;torch.float32, torch.float16&#93; → flashinfer.top_k_ragged_transform；reference_ragged_transform；实际要求 output.shape == (num_rows, top_k)；output.dtype == torch.int32</code> |
| <a id="decision-b5a9ddf14af1"></a><code>test_rmsnorm_large_tensor</code> | <code>eps=&#91;1e-05&#93;；input_dtype=&#91;torch.bfloat16&#93;；N=&#91;131072, 262144&#93;；M=&#91;32 * 1024&#93;；use_compile=&#91;False, True&#93; → peak_bytes &gt; vram_bytes * 0.85 rmsnorm_compiled；原 assert 谓词；实际要求 all(((out_c - out_ref_c).abs().max() &lt; atol for out_c, out_ref_c in zip(out.chunk(16), out_ref.chunk(16))))</code> |
| <a id="decision-816ce0858f2c"></a><code>test_rotary</code> | <code>seqlen_offset=&#91;0, 711&#93;；rotary_emb_fraction=&#91;0.5, 1.0&#93; → 原测试函数；torch.allclose / torch.equal；实际要求 torch.allclose(rotary._cos_cached, cos_neox&#91;..., :rotary_dim // 2&#93;.to(dtype=dtype), rtol=rtol, atol=atol)；torch.allclose(rotary._sin_cached, sin_neox&#91;..., :rotary_dim // 2&#93;.to(dtype=dtype), rtol=rtol, atol=atol)</code> |
| <a id="decision-26bdba7639da"></a><code>test_rotary_emb_dim_dtype_grid</code> | <code>x_dtype=&#91;torch.bfloat16, torch.float32&#93;；cossin_dtype=&#91;torch.bfloat16, torch.float32&#93;；interleaved=&#91;False, True&#93;；conjugate=&#91;False, True&#93; → 原测试函数；torch.testing.assert_close</code> |
| <a id="decision-ca5be4d151d1"></a><code>test_rotary_emb_func</code> | <code>dtype=&#91;torch.float16&#93; if not is_sm8x else &#91;torch.float16, torch.bfloat16&#93;；seqlen_offsets_type=&#91;0, int, torch.Tensor&#93;；rotary_fraction=&#91;1.0, 0.5&#93;；interleaved=&#91;False, True&#93;；inplace=&#91;False, True&#93; → 原测试函数；torch.allclose / torch.equal；实际要求 torch.allclose(out, out_pt, rtol=rtol, atol=2 * atol)；torch.allclose(x.grad, x_pt.grad, rtol=rtol, atol=2 * atol)</code> |
| <a id="decision-029b397c30ac"></a><code>test_rotary_emb_kv</code> | <code>dtype=&#91;torch.float16&#93; if not is_sm8x else &#91;torch.float16, torch.bfloat16&#93;；seqlen_offsets_type=&#91;0, int, torch.Tensor&#93;；rotary_fraction=&#91;1.0, 0.5&#93;；interleaved=&#91;False, True&#93; → 原测试函数；torch.allclose；实际要求 torch.allclose(out, out_pt, rtol=rtol, atol=2 * atol)；torch.allclose(kv.grad, kv_pt.grad, rtol=rtol, atol=2 * atol)</code> |
| <a id="decision-d20b2bc136ff"></a><code>test_rotary_emb_qkv</code> | <code>dtype=&#91;torch.float16&#93; if not is_sm8x else &#91;torch.float16, torch.bfloat16&#93;；compiled=&#91;False, True&#93;；gqa=&#91;False, True&#93;；seqlen_offsets_type=&#91;0, int, torch.Tensor&#93;；rotary_fraction=&#91;1.0, 0.5&#93;；interleaved=&#91;False, True&#93; → 原测试函数；torch.allclose；实际要求 torch.allclose(out, out_pt, rtol=rtol, atol=2 * atol)；torch.allclose(qkv.grad, qkv_pt.grad, rtol=rtol, atol=2 * atol)</code> |
| <a id="decision-0fb65ef8009d"></a><code>test_rotary_emb_varlen_func</code> | <code>dtype=&#91;torch.float16&#93; if not is_sm8x else &#91;torch.float16, torch.bfloat16&#93;；seqlen_offsets_type=&#91;0, int, torch.Tensor&#93;；rotary_fraction=&#91;1.0, 0.5&#93;；interleaved=&#91;False, True&#93;；inplace=&#91;False, True&#93; → 原测试函数；torch.allclose / torch.equal；实际要求 torch.allclose(out, out_pt, rtol=rtol, atol=2 * atol)；torch.allclose(x_grad, x_pt.grad, rtol=rtol, atol=2 * atol)</code> |
| <a id="decision-0a182e5f6b25"></a><code>test_softmax_extreme_values</code> | <code>input_dtype=&#91;torch.float16, torch.float32&#93;；use_compile=&#91;False, True&#93; → 原测试函数；torch.testing.assert_close；实际要求 (out_mixed&#91;:, 0&#93; &gt; 0.99).all()；(out_mixed&#91;:, 1:&#93; &lt; 0.01).all()</code> |
| <a id="decision-b8f1e8f624a8"></a><code>test_top_k</code> | <code>batch_size=&#91;1, 16, 64&#93;；vocab_size=&#91;32000, 65536, 128512&#93;；k=&#91;256, 512, 1024&#93;；dtype=&#91;torch.float32, torch.float16, torch.bfloat16&#93;；tie_break=&#91;flashinfer.TopKTieBreak.NONE, flashinfer.TopKTieBreak.SMALL, flashinfer.TopKTieBreak.LARGE&#93; → tie_break != flashinfer.TopKTieBreak.NONE and (not can_implement_filtered_topk())；k &gt; vocab_size flashinfer.top_k, compute_topk_accuracy, can_implement_filtered_topk；torch.testing.assert_close；实际要求 values.shape == (batch_size, k)；indices.shape == (batch_size, k)</code> |
| <a id="decision-3a4b6d954719"></a><code>test_top_k_deterministic_repeatability_tie_cases_by_algo</code> | <code>algo=&#91;'auto', 'filtered', 'multi_cta'&#93;；pattern=&#91;'tie_heavy', 'pivot_tie'&#93;；dtype=&#91;torch.float16, torch.bfloat16&#93; → algo == 'filtered' and (not can_implement_filtered_topk()) set_topk_algo, flashinfer.top_k, _assert_repeatable_valid_topk_selection, can_implement_filtered_topk；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-620cffde0c7d"></a><code>test_top_k_page_table_transform</code> | <code>num_rows=&#91;1, 8, 32&#93;；max_len=&#91;1024, 4096, 8192&#93;；k=&#91;64, 256, 512&#93;；dtype=&#91;torch.float32, torch.float16, torch.bfloat16&#93; → k &gt; max_len flashinfer.top_k_page_table_transform；reference_page_table_transform；实际要求 output.shape == (num_rows, k)；output.dtype == torch.int32</code> |
| <a id="decision-facb38ebaa0a"></a><code>test_top_k_ragged_transform</code> | <code>num_rows=&#91;1, 8, 32&#93;；max_len=&#91;1024, 4096, 8192&#93;；k=&#91;64, 256, 512&#93;；dtype=&#91;torch.float32, torch.float16, torch.bfloat16&#93; → k &gt; max_len flashinfer.top_k_ragged_transform；reference_ragged_transform；实际要求 output.shape == (num_rows, k)；output.dtype == torch.int32</code> |
| <a id="decision-a0d19f18879c"></a><code>test_top_k_ragged_transform_out_of_length</code> | <code>num_rows=&#91;1, 8, 32&#93;；max_len=&#91;1024, 4096, 8192&#93;；k=&#91;64, 256, 512&#93;；dtype=&#91;torch.float32, torch.float16, torch.bfloat16&#93; → k &gt; max_len flashinfer.top_k_ragged_transform；reference_ragged_transform；实际要求 output.shape == (num_rows, k)；output.dtype == torch.int32</code> |
| <a id="decision-c084b709ba25"></a><code>test_top_k_sorted</code> | <code>batch_size=&#91;1, 16&#93;；vocab_size=&#91;32000, 65536&#93;；k=&#91;256, 512&#93;；dtype=&#91;torch.float32, torch.float16&#93;；tie_break=&#91;flashinfer.TopKTieBreak.NONE, flashinfer.TopKTieBreak.SMALL, flashinfer.TopKTieBreak.LARGE&#93; → tie_break != flashinfer.TopKTieBreak.NONE and (not can_implement_filtered_topk())；k &gt; vocab_size flashinfer.top_k, compute_topk_accuracy, can_implement_filtered_topk；torch.testing.assert_close；实际要求 values.shape == (batch_size, k)；indices.shape == (batch_size, k)</code> |

固定源码示例。[test_rotary.py L19-L89](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/layers/test_rotary.py#L19-L89) · [test_dropout_layer_norm.py L170-L214](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/ops/test_dropout_layer_norm.py#L170-L214)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-ffb27e6ed38e"></a><code>test_algorithms_produce_same_topk_set</code> | <code>algo=&#91;'auto', 'multi_cta', 'filtered'&#93; → algo == 'filtered' and (not can_implement_filtered_topk()) set_topk_algo, flashinfer.top_k, can_implement_filtered_topk；原 assert 谓词；实际要求 values&#91;i&#93;.min().item() &gt;= kth_largest - 1e-06</code> |
| <a id="decision-da2b669383bf"></a><code>test_bf16_long_seq_transform_regression_filtered</code> | <code>transform_mode=&#91;'page_table', 'ragged'&#93; → not can_implement_filtered_topk() set_topk_algo, can_implement_filtered_topk, flashinfer.top_k_page_table_transform, flashinfer.top_k_ragged_transform；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-ca43888eddc5"></a><code>test_compare_with_sglang_style_prefill_mode</code> | <code>num_rows=&#91;8&#93;；max_len=&#91;4096&#93;；k=&#91;256, 512&#93; → flashinfer.top_k_page_table_transform, sglang_style_topk_page_table_transform；原 assert 谓词；实际要求 accuracy &gt;= min_accuracy</code> |
| <a id="decision-65396a384eb8"></a><code>test_fallback_knobs_bf16</code> | <code>num_tokens,hidden_size=&#91;(1, 64), (7, 128), (32, 256), (100, 512), (1024, 1024), (2048, 640), (4096, 320), (8192, 160), (16384, 128), (500, 64), (3000, 256), (50000, 512), (200000, 1024), (1, 48), (1560, 48), (24960, 48), (399360, 48), (901120, 48)&#93; → flashinfer.fused_rmsnorm_silu, rmsnorm_silu_reference；rmsnorm_silu_reference；实际要求 num_mismatches == 0</code> |
| <a id="decision-38669678a746"></a><code>test_fallback_knobs_fp8</code> | <code>num_tokens,hidden_size=&#91;(32, 256), (1024, 512), (2048, 1024), (4096, 128), (8192, 640), (1560, 48), (24960, 48)&#93; → flashinfer.fused_rmsnorm_silu, rmsnorm_silu_reference；rmsnorm_silu_reference；实际要求 num_mismatches == 0</code> |
| <a id="decision-ced58ac849cf"></a><code>test_fp32_long_seq_filtered_deterministic_regression_matrix</code> | <code>api_kind=&#91;'top_k', 'page_table', 'ragged'&#93; → not can_implement_filtered_topk() set_topk_algo, can_implement_filtered_topk, _assert_top_k_matches_torch；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-c2d4d160fbab"></a><code>test_fp32_long_seq_regression_matrix</code> | <code>api_kind=&#91;'top_k', 'page_table', 'ragged'&#93; → algo == 'filtered' and (not can_implement_filtered_topk()) set_topk_algo, _assert_top_k_matches_torch, can_implement_filtered_topk；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-c40ca90f2709"></a><code>test_fuse_allreduce_rmsnorm_high_throughput</code> | <code>world_size=&#91;4, 8&#93;；N=&#91;128, 77&#93;；H=&#91;5120, 7168&#93;；num_max_blocks=&#91;16, 78&#93; → 原测试函数；原 assert 谓词；实际要求 exitcode == 0</code> |
| <a id="decision-65e919a9b913"></a><code>test_fuse_allreduce_rmsnorm_low_latency</code> | <code>world_size=&#91;4, 8&#93;；N=&#91;128, 77&#93;；H=&#91;5120, 7168&#93;；num_max_blocks=&#91;16, 78&#93; → 原测试函数；原 assert 谓词；实际要求 exitcode == 0</code> |
| <a id="decision-3ce7d174d310"></a><code>test_mnnvl_nvfp4_rejects_fp32</code> | <code>strategy=&#91;trtllm_mnnvl_ar.MNNVLAllreduceFusionStrategy.ONESHOT, trtllm_mnnvl_ar.MNNVLAllreduceFusionStrategy.TWOSHOT&#93; → torch.cuda.device_count() == 0；world_size &lt; 2 原测试函数；pytest.raises</code> |
| <a id="decision-eb90bab90a38"></a><code>test_page_table_transform_trivial_case</code> | <code>num_rows=&#91;4, 16&#93;；max_len=&#91;2048&#93;；k=&#91;256, 512&#93; → flashinfer.top_k_page_table_transform；torch.equal；实际要求 torch.equal(expected, actual_valid)；torch.all(remaining == -1)</code> |
| <a id="decision-2c52df338d48"></a><code>test_page_table_transform_variable_lengths</code> | <code>num_rows=&#91;4, 16&#93;；max_len=&#91;4096, 131072&#93;；k=&#91;256&#93; → flashinfer.top_k_page_table_transform；reference_page_table_transform；实际要求 accuracy &gt;= min_accuracy</code> |
| <a id="decision-5b36e80bfc96"></a><code>test_ragged_transform_trivial_case</code> | <code>num_rows=&#91;4, 16&#93;；max_len=&#91;2048&#93;；k=&#91;256, 512&#93; → flashinfer.top_k_ragged_transform；torch.equal；实际要求 torch.equal(expected, actual_valid)；torch.all(remaining == -1)</code> |
| <a id="decision-adaee4a8c31a"></a><code>test_ragged_transform_variable_lengths</code> | <code>num_rows=&#91;4, 16&#93;；max_len=&#91;4096&#93;；k=&#91;256&#93; → flashinfer.top_k_ragged_transform；reference_ragged_transform；实际要求 accuracy &gt;= min_accuracy</code> |
| <a id="decision-84cd33074e4c"></a><code>test_softmax_numerical_stability</code> | <code>use_compile=&#91;False, True&#93; → 原测试函数；torch.testing.assert_close</code> |
| <a id="decision-3909e1086345"></a><code>test_top_k_transform_deterministic_k1_remap</code> | <code>transform_mode=&#91;'page_table', 'ragged'&#93; → 原测试函数；torch.equal；实际要求 torch.equal(out, ref)</code> |
| <a id="decision-f973b126d427"></a><code>test_top_k_transform_deterministic_repeatability_multi_cta_all_equal</code> | <code>transform_mode=&#91;'page_table', 'ragged'&#93; → set_topk_algo；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-59a3e1e706c5"></a><code>test_top_k_transform_deterministic_repeatability_tie_heavy_by_algo</code> | <code>algo=&#91;'filtered', 'multi_cta'&#93;；transform_mode=&#91;'page_table', 'ragged'&#93; → algo == 'filtered' and (not can_implement_filtered_topk()) set_topk_algo, can_implement_filtered_topk；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-e0d9beb39b92"></a><code>test_top_k_transform_filtered_deterministic_valid_selection_under_ties</code> | <code>transform_mode=&#91;'page_table', 'ragged'&#93; → not can_implement_filtered_topk() set_topk_algo, can_implement_filtered_topk；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-18ab0c6ede95"></a><code>test_top_k_transform_multi_cta_deterministic_trivial_lengths</code> | <code>transform_mode=&#91;'page_table', 'ragged'&#93; → set_topk_algo, flashinfer.top_k_page_table_transform, flashinfer.top_k_ragged_transform；torch.equal；实际要求 torch.equal(output, expected)</code> |
| <a id="decision-86f7f0a42881"></a><code>test_top_k_transform_with_row_starts</code> | <code>algo=&#91;'multi_cta', 'filtered'&#93;；dsa_graph_safe=&#91;False, True&#93;；num_rows,max_len,k=&#91;(2, 128 * 1024, 2048), (1, 256 * 1024, 1024), (74, 16 * 1024, 512)&#93; → (algo == 'filtered' or dsa_graph_safe) and (not can_implement_filtered_topk()) set_topk_algo, flashinfer.top_k_page_table_transform, flashinfer.top_k_ragged_transform, can_implement_filtered_topk；reference_page_table_transform / reference_ragged_transform / torch.equal；实际要求 torch.equal(output_page_sorted, ref_page_sorted)；torch.equal(output_ragged_sorted, ref_ragged_sorted)</code> |

固定源码示例。[test_softmax.py L104-L115](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_softmax.py#L104-L115) · [test_fuse_allreduce_rmsnorm_high_throughput.py L102-L126](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/tests/test_fuse_allreduce_rmsnorm_high_throughput.py#L102-L126)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-1ffe02d594c2"></a><code>test_topk_clusters_exact_variable_seq_lens</code> | <code>batch_size=&#91;1, 16&#93;；seq_len=&#91;4096, 16384&#93;；k=&#91;256, 2048&#93;；dtype=&#91;torch.float32, torch.float16, torch.bfloat16&#93; → k &gt; seq_len // 2 flashinfer.topk.topk_clusters_ragged_transform；原 assert 谓词；实际要求 indices.shape == (batch_size, k)；indices.dtype == torch.int32</code> |
| <a id="decision-19042ddc53f0"></a><code>test_topk_clusters_page_table_transform</code> | <code>num_rows=&#91;1, 16, 64&#93;；seq_len=&#91;4096, 16384&#93;；k=&#91;256, 1024&#93;；dtype=&#91;torch.float32, torch.float16, torch.bfloat16&#93; → k &gt; seq_len flashinfer.topk.topk_clusters_page_table_transform；reference_page_table_transform；实际要求 output.shape == (num_rows, k)；output.dtype == torch.int32</code> |
| <a id="decision-f4e5a3657fc4"></a><code>test_topk_clusters_ragged_transform</code> | <code>num_rows=&#91;1, 16, 64&#93;；seq_len=&#91;4096, 16384&#93;；k=&#91;256, 1024&#93;；dtype=&#91;torch.float32, torch.float16, torch.bfloat16&#93; → k &gt; seq_len flashinfer.topk.topk_clusters_ragged_transform；reference_ragged_transform；实际要求 output.shape == (num_rows, k)；output.dtype == torch.int32</code> |

固定源码示例。[test_topk.py L2586-L2627](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_topk.py#L2586-L2627) · [test_topk.py L2630-L2660](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_topk.py#L2630-L2660)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b97a897920e7"></a><code>test_rmsnorm_forward_backward</code> | <code>eps=&#91;1e-06&#93;；weight_dtype=&#91;torch.bfloat16, torch.float32, None&#93;；input_dtype=&#91;torch.bfloat16, torch.float16, torch.float32&#93;；N=&#91;192, 256, 760, 1024, 1128, 4096, 32768, 131072, 262144&#93;；M=&#91;1, 199, 8 * 1024&#93;；use_compile=&#91;False, True&#93; → N &gt;= 256 * 1024 and input_dtype == torch.float32 and (M &gt;= 8 * 1024)；major == 12 ∧ N &gt; smem_n_limit 原测试函数；torch.testing.assert_close；实际要求 out.shape == x.shape；out.dtype == input_dtype</code> |

固定源码示例。[test_rmsnorm.py L32-L96](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L32-L96)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-61097ce0d6b3"></a><code>test_algorithms_with_large_k</code> | <code>algo=&#91;'auto', 'multi_cta', 'filtered'&#93; → algo == 'filtered' and (not can_implement_filtered_topk()) set_topk_algo, flashinfer.top_k, compute_topk_accuracy, can_implement_filtered_topk；原 assert 谓词；实际要求 values.shape == (batch_size, k)；accuracy &gt;= 0.98</code> |
| <a id="decision-e114e711b3d1"></a><code>test_apply_rotary_empty</code> | <code>inplace=&#91;False, True&#93; → 原测试函数；原 assert 谓词；实际要求 out.shape == x.shape and out.numel() == 0</code> |
| <a id="decision-3ed3b04245e7"></a><code>test_fused_add_rmsnorm_reference_correctness</code> | <code>shape_kwargs=&#91;dict(batch_size=8, hidden_size=256), dict(batch_size=3, hidden_size=320)&#93; → fused_add_rmsnorm_trace.init, flashinfer.fused_add_rmsnorm, fused_add_rmsnorm_trace.reference；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-3a7980312423"></a><code>test_layernorm_reference_correctness</code> | <code>shape_kwargs=&#91;dict(batch_size=8, hidden_size=256), dict(batch_size=3, hidden_size=320)&#93; → layernorm_trace.init, flashinfer.layernorm, layernorm_trace.reference；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-71305221be98"></a><code>test_lut_bf16</code> | <code>num_tokens,hidden_size=ALL_LUT_SHAPES → flashinfer.fused_rmsnorm_silu, rmsnorm_silu_reference；rmsnorm_silu_reference；实际要求 num_mismatches == 0</code> |
| <a id="decision-9600f656568e"></a><code>test_lut_fp8</code> | <code>num_tokens,hidden_size=ALL_LUT_SHAPES → flashinfer.fused_rmsnorm_silu, rmsnorm_silu_reference；rmsnorm_silu_reference；实际要求 num_mismatches == 0</code> |
| <a id="decision-f518e00efc5e"></a><code>test_page_table_transform_with_row_to_batch</code> | <code>num_rows=&#91;8&#93;；max_len=&#91;4096&#93;；k=&#91;256&#93; → flashinfer.top_k_page_table_transform；reference_page_table_transform；实际要求 output.shape == (num_rows, k)；accuracy &gt;= min_accuracy</code> |
| <a id="decision-c2a03b4b5f3d"></a><code>test_rmsnorm_bwd_empty</code> | <code>has_bias=&#91;False, True&#93; → rmsnorm_bwd；原 assert 谓词；实际要求 dx.shape == x.shape and dx.numel() == 0；dw is not None and dw.shape == weight.shape</code> |
| <a id="decision-bef2da71adea"></a><code>test_rmsnorm_fwd_empty</code> | <code>store_rstd=&#91;False, True&#93; → rmsnorm_fwd；原 assert 谓词；实际要求 out.shape == x.shape and out.numel() == 0；residual_out.shape == x.shape and residual_out.numel() == 0</code> |
| <a id="decision-2d484fe452aa"></a><code>test_rmsnorm_reference_correctness</code> | <code>shape_kwargs=&#91;dict(batch_size=8, hidden_size=256), dict(batch_size=3, hidden_size=320)&#93; → rmsnorm_trace.init, flashinfer.rmsnorm, rmsnorm_trace.reference；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-9d687091ef59"></a><code>test_rotary_interleaved</code> | <code>seqlen_offset=&#91;0, 711&#93;；rotary_emb_fraction=&#91;0.5, 1.0&#93; → 原测试函数；torch.allclose / torch.equal；实际要求 torch.allclose(rotary._cos_cached, sincos_gptj&#91;1&#93;, rtol=rtol, atol=atol)；torch.allclose(rotary._sin_cached, sincos_gptj&#91;0&#93;, rtol=rtol, atol=atol)</code> |
| <a id="decision-0db8af2cd072"></a><code>test_softmax_reference_correctness</code> | <code>shape_kwargs=&#91;dict(batch_size=8, vocab_size=128), dict(batch_size=3, vocab_size=257)&#93; → softmax_trace.init, flashinfer.softmax, softmax_trace.reference；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-00e4bb3e660d"></a><code>test_top_k_large_batch</code> | <code>batch_size=&#91;64, 128&#93;；vocab_size=&#91;65536, 128512&#93;；k=&#91;256&#93;；det=&#91;True, False&#93;；tie_break=&#91;flashinfer.TopKTieBreak.NONE, flashinfer.TopKTieBreak.SMALL, flashinfer.TopKTieBreak.LARGE&#93; → tie_break != flashinfer.TopKTieBreak.NONE and (not can_implement_filtered_topk()) flashinfer.top_k, compute_topk_accuracy, can_implement_filtered_topk；原 assert 谓词；实际要求 values.shape == (batch_size, k)；indices.shape == (batch_size, k)</code> |
| <a id="decision-c815a3ba7563"></a><code>test_top_k_large_k</code> | <code>k=&#91;256, 1024, 2048&#93; → k &gt; vocab_size flashinfer.top_k, compute_topk_accuracy；原 assert 谓词；实际要求 values.shape == (batch_size, k)；indices.shape == (batch_size, k)</code> |
| <a id="decision-041ca9a6783c"></a><code>test_top_k_mask_logits_reference_correctness</code> | <code>shape_kwargs=&#91;dict(batch_size=4, vocab_size=128), dict(batch_size=3, vocab_size=96)&#93; → top_k_mask_logits_trace.init, flashinfer.top_k_mask_logits, top_k_mask_logits_trace.reference；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-57120034d6af"></a><code>test_top_k_renorm_probs_reference_correctness</code> | <code>shape_kwargs=&#91;dict(batch_size=4, vocab_size=128), dict(batch_size=3, vocab_size=96)&#93; → top_k_renorm_probs_trace.init, flashinfer.top_k_renorm_probs, top_k_renorm_probs_trace.reference；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-1f258b70ed82"></a><code>test_top_k_sampling_reference_correctness</code> | <code>shape_kwargs=&#91;dict(batch_size=4, vocab_size=128), dict(batch_size=4, vocab_size=96)&#93; → top_k_sampling_trace.init, top_k.fill_, flashinfer.top_k_sampling_from_probs, top_k_sampling_trace.reference；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-e851e34f87c8"></a><code>test_top_k_single_batch</code> | <code>vocab_size=&#91;32000, 65536&#93;；k=&#91;256&#93;；tie_break=&#91;flashinfer.TopKTieBreak.NONE, flashinfer.TopKTieBreak.SMALL, flashinfer.TopKTieBreak.LARGE&#93; → tie_break != flashinfer.TopKTieBreak.NONE and (not can_implement_filtered_topk()) flashinfer.top_k, compute_topk_accuracy, can_implement_filtered_topk；原 assert 谓词；实际要求 values.shape == (1, k)；indices.shape == (1, k)</code> |
| <a id="decision-940dc7fd27c2"></a><code>test_top_k_top_p_sampling_from_logits_reference_correctness</code> | <code>shape_kwargs=&#91;dict(batch_size=4, vocab_size=64), dict(batch_size=4, vocab_size=96)&#93; → top_k_top_p_sampling_from_logits_trace.init, flashinfer.top_k_top_p_sampling_from_logits, top_k_top_p_sampling_from_logits_trace.reference；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-95a0081907f4"></a><code>test_top_k_top_p_sampling_reference_correctness</code> | <code>shape_kwargs=&#91;dict(batch_size=4, vocab_size=128), dict(batch_size=4, vocab_size=96)&#93; → top_k_top_p_sampling_trace.init, top_k.fill_, flashinfer.top_k_top_p_sampling_from_probs, top_k_top_p_sampling_trace.reference；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-6aa8357df0ef"></a><code>test_top_p_renorm_probs_reference_correctness</code> | <code>shape_kwargs=&#91;dict(batch_size=4, vocab_size=128), dict(batch_size=3, vocab_size=96)&#93; → top_p_renorm_probs_trace.init, flashinfer.top_p_renorm_probs, top_p_renorm_probs_trace.reference；函数只列具名调用，未据此确认数值对照</code> |
| <a id="decision-0164c9c73dd6"></a><code>test_trtllm_allreduce_fusion_subgroup</code> | <code>tp_size=&#91;2&#93;；hidden_dim=&#91;1024, 7168&#93;；use_unified_api=&#91;False, True&#93; → available_gpus &lt; 4 _launch_subgroup_test；函数只列具名调用，未据此确认数值对照</code> |

固定源码示例。[test_rotary.py L93-L134](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/layers/test_rotary.py#L93-L134) · [test_rmsnorm.py L549-L564](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_rmsnorm.py#L549-L564)

<a id="decide-values"></a>

## 输入怎样改变输出、偏移或容量

先选生效的入口和分支，再用这一行的式子换算返回值、容量或索引。涉及元素、字节、tile 和线程的量各按所写操作数计算。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-0fc546c63e98"></a><code>&lt;module&gt; · DTYPE_MAP</code> | <code>{'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}</code> |
| <a id="decision-cda8a9d4cfc6"></a><code>&lt;module&gt; · ROUNDTRIP_SHAPES</code> | <code>&#91;(1560, 256), (6240, 512), (24960, 1024)&#93;</code> |
| <a id="decision-5f99a45e62b0"></a><code>&lt;module&gt; · _TORCH_TO_NVSHMEM_DTYPE</code> | <code>{torch.float16: 'half', torch.bfloat16: 'bfloat16', torch.float32: 'float'}</code> |
| <a id="decision-54185cb995c4"></a><code>&lt;module&gt; · torch._dynamo.config.accumulated_cache_size_limit</code> | <code>1024</code> |
| <a id="decision-b3e25c0b276a"></a><code>_assert_quant_close · out_dequant</code> | <code>¬(quant_type == trtllm_mnnvl_ar.MNNVLQuantType.FP8) → out_fp4.to(torch.float32) * scale_out.to(torch.float32).repeat_interleave(16, dim=-1) * global_scale.to(torch.float32) → diff = torch.abs(out_dequant - ref_dequant)</code> |
| <a id="decision-143acbc9d66d"></a><code>_assert_quant_close · ref_dequant</code> | <code>¬(quant_type == trtllm_mnnvl_ar.MNNVLQuantType.FP8) → ref_fp4.to(torch.float32) * ref_sf.repeat_interleave(16, dim=-1).to(torch.float32) * global_scale.to(torch.float32) → diff = torch.abs(out_dequant - ref_dequant)</code> |
| <a id="decision-aa045b81b2b2"></a><code>_compute_default_knobs · warps_m</code> | <code>32 if dtype == 'nvfp4' else 1 → dtype == 'nvfp4' / 32 / 1 / return (warps_m, 0, 0, 1, bpl)</code> |
| <a id="decision-ae8fa95eb2f0"></a><code>_dit_ln_prepare_outputs · expected_norm_shape</code> | <code>¬(output_format == _DIT_LN_OUTPUT_NVFP4) ∧ ¬(output_format == _DIT_LN_OUTPUT_MXFP8) → (batch_size, num_rows, hidden_size) → norm_out = torch.empty(*expected_norm_shape, dtype=expected_norm_dtype, device=device)</code> |
| <a id="decision-1fe20c40135b"></a><code>_fused_add_rmsnorm_quant_check · quant_atol</code> | <code>1.0 if quant_atol is None else quant_atol → quant_atol is None / 1.0 / quant_atol / return default_check(&#91;ref_quant&#93;, &#91;actual_quant&#93;, rtol=quant_rtol, atol=quant_atol, max_mismatch_pct=max_mismatch_pct, min_cos_sim</code> |
| <a id="decision-adaa370b6194"></a><code>_fused_add_rmsnorm_quant_check · quant_rtol</code> | <code>1.0 if quant_rtol is None else quant_rtol → quant_rtol is None / 1.0 / quant_rtol / return default_check(&#91;ref_quant&#93;, &#91;actual_quant&#93;, rtol=quant_rtol, atol=quant_atol, max_mismatch_pct=max_mismatch_pct, min_cos_sim</code> |
| <a id="decision-ef37e2e57c23"></a><code>_quantize_to_fp4_reference · BLOCK_SIZE</code> | <code>16 → num_blocks = C // BLOCK_SIZE</code> |
| <a id="decision-a920d962ae17"></a><code>_quantize_to_fp4_reference · block_nibbles</code> | <code>b ∈ range(num_blocks) → mag_nibbles + signs * 8 → nibbles&#91;:, col_start:col_end&#93; = block_nibbles.to(values_f32.device)</code> |
| <a id="decision-34ed9f1846ff"></a><code>_quantize_to_fp4_reference · num_blocks</code> | <code>C // BLOCK_SIZE → range(num_blocks)</code> |
| <a id="decision-6fce94cbd416"></a><code>_quantize_to_fp4_reference · scaled</code> | <code>b ∈ range(num_blocks) → block_vals / scale → magnitudes = scaled.abs()</code> |
| <a id="decision-ac9a33d37375"></a><code>_run_correctness_worker · dtypes</code> | <code>&#91;torch.float32, torch.float16, torch.bfloat16&#93; → dtypes</code> |
| <a id="decision-6d049d54a1aa"></a><code>_run_correctness_worker · scale_factor</code> | <code>token_num ∈ token_nums ∧ pattern_code ∈ pattern_codes ∧ swizzled_layout_code ∈ swizzled_layout_codes ∧ launch_with_pdl ∈ launch_with_pdls ∧ use_oneshot ∈ use_oneshots ∧ trigger_completion_at_end ∈ trigger_completion_at_ends ∧ fp32_acc ∈ fp32_accs → torch.rand(1, dtype=torch.float32, device=device) * (SCALE_FACTOR_RANGE&#91;1&#93; - SCALE_FACTOR_RANGE&#91;0&#93;) + SCALE_FACTOR_RANGE&#91;0&#93; → comm.trtllm_allreduce_fusion(allreduce_in=allreduce_in, world_size=world_size, world_rank=rank, token_num=token_num, hidden_dim=hi</code> |
| <a id="decision-4877e2002681"></a><code>_run_correctness_worker · swizzled_layout_codes</code> | <code>&#91;comm.QuantizationSFLayout.LINEAR, comm.QuantizationSFLayout.SWIZZLED_128x4, comm.QuantizationSFLayout.SWIZZLED_8x4&#93; → swizzled_layout_codes</code> |
| <a id="decision-8204f286bb73"></a><code>_run_correctness_worker · tensor_size</code> | <code>batch_size ∈ batch_sizes ∧ _ ∈ range(test_loop) → batch_size * hidden_dim → inp1 = torch.full(&#91;tensor_size&#93;, rank_id, dtype=tensor_dtype, device=device)</code> |
| <a id="decision-33f116219d1d"></a><code>_run_nvfp4_or_mxfp8_test · global_scale_factor</code> | <code>use_nvfp4 → 448.0 * 6.0 / norm_ref.abs().max().item() → global_sf = torch.tensor(&#91;global_scale_factor&#93;, dtype=torch.float32, device=device)</code> |
| <a id="decision-5ad17637ea12"></a><code>dequantize_nvfp4 · BLOCK_SIZE</code> | <code>16 → block = col // BLOCK_SIZE</code> |
| <a id="decision-601eb05136f7"></a><code>dequantize_nvfp4 · block</code> | <code>col ∈ range(C) → col // BLOCK_SIZE → output&#91;:, col&#93; = fp4_vals * scale_f32&#91;:, block&#93;</code> |
| <a id="decision-cb5f8377bc93"></a><code>empty_multimem · return</code> | <code>(hdl.get_buffer(hdl.rank, size, dtype=dtype), hdl)</code> |
| <a id="decision-51111ff76d9a"></a><code>fused_qk_rmsnorm_rope · out_dtype</code> | <code>torch.float8_e4m3fn if output_fp8 else torch.bfloat16 → output_fp8 / torch.float8_e4m3fn / torch.bfloat16 / q_out = torch.empty(*out_shape_q, dtype=out_dtype, device=qkv.device)</code> |
| <a id="decision-bfa9c7a07b4f"></a><code>fused_qk_rmsnorm_rope · out_shape_k</code> | <code>¬(qkv.ndim == 3) → (num_tokens, num_heads_k, head_dim) → k_out = torch.empty(*out_shape_k, dtype=out_dtype, device=qkv.device)</code> |
| <a id="decision-6421abe78142"></a><code>fused_qk_rmsnorm_rope · out_shape_q</code> | <code>¬(qkv.ndim == 3) → (num_tokens, num_heads_q, head_dim) → q_out = torch.empty(*out_shape_q, dtype=out_dtype, device=qkv.device)</code> |
| <a id="decision-763cdbc12589"></a><code>fused_qk_rmsnorm_rope · out_shape_v</code> | <code>¬(qkv.ndim == 3) → (num_tokens, num_heads_v, head_dim) → v_out = torch.empty(*out_shape_v, dtype=out_dtype, device=qkv.device)</code> |
| <a id="decision-bcf9554b362e"></a><code>fused_rmsnorm_silu · expected_shape</code> | <code>output_dtype_str == 'nvfp4' ∧ ¬(block_scale is None) → (num_tokens, num_blocks) → tuple(block_scale.shape) != expected_shape</code> <br> <code>¬(output_dtype_str in ('bf16', 'fp8')) ∧ output_dtype_str == 'nvfp4' → (num_tokens, C // 2) → tuple(out.shape) != expected_shape</code> |
| <a id="decision-1a0a865608b4"></a><code>fused_rmsnorm_silu · num_blocks</code> | <code>output_dtype_str == 'nvfp4' → C // 16 → block_scale = torch.empty(num_tokens, num_blocks, dtype=torch.float8_e4m3fn, device=input.device)</code> |
| <a id="decision-d3e2a77d7ede"></a><code>hadamard_runner · scale</code> | <code>1.0 / math.sqrt(1 &lt;&lt; (N - 1).bit_length()) → fn = lambda: hadamard_transform(x, scale=scale)</code> |
| <a id="decision-d4275e1e37f6"></a><code>parse_dtype · dtype_map</code> | <code>{'fp32': torch.float32, 'float32': torch.float32, 'fp16': torch.float16, 'float16': torch.float16, 'half': torch.float16, 'bf16': torch.bfloat16, 'bfloat16': torch.bfloat16} → return dtype_map&#91;dtype_str.lower()&#93;</code> |
| <a id="decision-cc54d7ac51d5"></a><code>reference_torch_rmsnorm_with_scale · inv_scale</code> | <code>1.0 / scale → return (x_normalized * inv_scale).to(torch.float8_e4m3fn).to(torch.bfloat16)</code> |
| <a id="decision-7f1fdbd51edb"></a><code>rmsnorm_bwd_runner · residual_dtype</code> | <code>DTYPE_MAP&#91;residual_dtype_name&#93; if residual_dtype_name else None → residual_dtype_name / DTYPE_MAP&#91;residual_dtype_name&#93; / None / residual_dtype is not None</code> |
| <a id="decision-9846a97c86ae"></a><code>rmsnorm_fwd_runner · residual_dtype</code> | <code>DTYPE_MAP&#91;residual_dtype_name&#93; if residual_dtype_name else None → residual_dtype_name / DTYPE_MAP&#91;residual_dtype_name&#93; / None / residual = torch.randn(M, N, device='cuda', dtype=residual_dtype) if residual_dtype is not None else None</code> |
| <a id="decision-71c2020c33a0"></a><code>testAddRmsnormFp4quant · block_size</code> | <code>¬(out_dtype == 'nvfp4') ∧ out_dtype == 'mxfp4' → 32 → hidden_size % block_size != 0</code> |
| <a id="decision-df2e7c59cae9"></a><code>testAddRmsnormFp4quant · input_shape</code> | <code>¬(num_heads is not None) → (batch_size, hidden_size) → input_tensor = torch.randn(input_shape, dtype=input_dtype, device=device)</code> |
| <a id="decision-a759a1fb6847"></a><code>testFusedAddRmsnorm · input_shape</code> | <code>(batch_size, hidden_size) → input_tensor = torch.randn(input_shape, dtype=input_dtype, device=device)</code> |
| <a id="decision-4ba5b454b3d8"></a><code>testFusedAddRmsnormQuant · input_shape</code> | <code>(batch_size, hidden_size) → input_tensor = torch.randn(input_shape, dtype=input_dtype, device=device)</code> |
| <a id="decision-51c6fc85b7be"></a><code>testFusedRmsnormSilu · input_shape</code> | <code>(batch_size, hidden_size) → input_tensor = torch.randn(input_shape, dtype=torch.bfloat16, device=device)</code> |
| <a id="decision-9e5db942edb8"></a><code>testGemmaFusedAddRmsnorm · input_shape</code> | <code>(batch_size, hidden_size) → input_tensor = torch.randn(input_shape, dtype=input_dtype, device=device)</code> |
| <a id="decision-f52dbd7fc483"></a><code>testGemmaRmsnorm · input_shape</code> | <code>¬(num_heads is not None) → (batch_size, hidden_size) → input_tensor = torch.randn(input_shape, dtype=input_dtype, device=device)</code> |
| <a id="decision-d3c1b0b36368"></a><code>testRmsnorm · input_shape</code> | <code>¬(num_heads is not None) → (batch_size, hidden_size) → input_tensor = torch.randn(input_shape, dtype=input_dtype, device=device)</code> |
| <a id="decision-7b3f0ea3874c"></a><code>testRmsnormFp4quant · block_size</code> | <code>¬(out_dtype == 'nvfp4') ∧ out_dtype == 'mxfp4' → 32 → hidden_size % block_size != 0</code> |
| <a id="decision-f07fc725a4ff"></a><code>testRmsnormFp4quant · input_shape</code> | <code>¬(num_heads is not None) → (batch_size, hidden_size) → input_tensor = torch.randn(input_shape, dtype=input_dtype, device=device)</code> |
| <a id="decision-3cf54910b242"></a><code>testRmsnormQuant · input_shape</code> | <code>(batch_size, hidden_size) → input_tensor = torch.randn(input_shape, dtype=input_dtype, device=device)</code> |
| <a id="decision-3398af414bb7"></a><code>test_dropout_layer_norm_prenorm_training · colscale</code> | <code>¬(has_colscale) → None → out, residual, dmask = our_layer_norm_func(x0, res, model.weight, model.bias, model.p, model.eps, rowscale=rowscale, layerscale=co</code> |
| <a id="decision-3dbea5013ad2"></a><code>test_dropout_layer_norm_prenorm_training · rowscale</code> | <code>has_rowscale → rowscale.bernoulli_(survival_rate) / survival_rate → x0_scaled_pt = x0_pt * rearrange(rowscale, '... -&gt; ... 1')</code> <br> <code>¬(has_rowscale) → None → out, residual, dmask = our_layer_norm_func(x0, res, model.weight, model.bias, model.p, model.eps, rowscale=rowscale, layerscale=co</code> |
| <a id="decision-7252cd821a5b"></a><code>test_dropout_layer_norm_prenorm_training · x0_scaled_pt</code> | <code>has_colscale → x0_scaled_pt * colscale_pt → residual_pt = (x0_scaled_pt.float() * dmask.float() / (1 - dropout_p) + res_pt.float()).to(dtype=residual_dtype)</code> |
| <a id="decision-251bc7eaa567"></a><code>test_dropout_layer_norm_prenorm_training · x0_scaled_ref</code> | <code>has_colscale → x0_scaled_ref * colscale_ref → residual_ref = x0_scaled_ref * dmask.float() / (1 - dropout_p) + res_ref</code> |
| <a id="decision-81438a69a8f4"></a><code>test_dropout_layer_norm_subset_prenorm_training · colscale</code> | <code>¬(has_colscale) → None → out, residual, dmask = dropout_add_layer_norm_subset(x0, res, model.weight, model.bias, model.p, model.eps, layerscale=colscale, x</code> |
| <a id="decision-8de0ee9acc9c"></a><code>test_dropout_layer_norm_subset_prenorm_training · drop_path_scale</code> | <code>1 / (1 - drop_path_rate) → out, residual, dmask = dropout_add_layer_norm_subset(x0, res, model.weight, model.bias, model.p, model.eps, layerscale=colscale, x</code> |
| <a id="decision-3d94ba214493"></a><code>test_dropout_layer_norm_subset_prenorm_training · x0_scaled_pt</code> | <code>x0_scaled_pt.masked_fill(repeat(~x0_mask_batch, 'b -&gt; b s d', s=seqlen, d=hidden_size), 0) * drop_path_scale → residual_pt = (x0_scaled_pt.float() * dmask_expanded.float() / (1 - dropout_p) + res_pt.float()).to(dtype=residual_dtype)</code> |
| <a id="decision-1ad25f51099a"></a><code>test_dropout_layer_norm_subset_prenorm_training · x0_scaled_ref</code> | <code>x0_scaled_ref.masked_fill(repeat(~x0_mask_batch, 'b -&gt; b s d', s=seqlen, d=hidden_size), 0) * drop_path_scale → residual_ref = x0_scaled_ref * dmask_expanded.float() / (1 - dropout_p) + res_ref</code> |
| <a id="decision-39df0461ad19"></a><code>test_dropout_layer_norm_subset_training · colscale</code> | <code>¬(has_colscale) → None → out, dmask = dropout_add_layer_norm_subset(x0, res, model.weight, model.bias, model.p, model.eps, layerscale=colscale, x0_subset=x</code> |
| <a id="decision-efeeda080edf"></a><code>test_dropout_layer_norm_subset_training · drop_path_scale</code> | <code>1 / (1 - drop_path_rate) → out, dmask = dropout_add_layer_norm_subset(x0, res, model.weight, model.bias, model.p, model.eps, layerscale=colscale, x0_subset=x</code> |
| <a id="decision-fa3b2c145fde"></a><code>test_dropout_layer_norm_subset_training · x0_scaled_pt</code> | <code>x0_scaled_pt.masked_fill(repeat(~x0_mask_batch, 'b -&gt; b s d', s=seqlen, d=hidden_size), 0) * drop_path_scale → residual_pt = (x0_scaled_pt.float() * dmask_expanded.float() / (1 - dropout_p) + res_pt.float()).to(dtype=residual_dtype)</code> |
| <a id="decision-b957004e6fba"></a><code>test_dropout_layer_norm_subset_training · x0_scaled_ref</code> | <code>x0_scaled_ref.masked_fill(repeat(~x0_mask_batch, 'b -&gt; b s d', s=seqlen, d=hidden_size), 0) * drop_path_scale → residual_ref = x0_scaled_ref * dmask_expanded.float() / (1 - dropout_p) + res_ref</code> |
| <a id="decision-e83b07750196"></a><code>test_dropout_layer_norm_training · colscale</code> | <code>¬(has_colscale) → None → out, dmask = our_layer_norm_func(x0, res, model.weight, model.bias, model.p, model.eps, rowscale=rowscale, layerscale=colscale, re</code> |
| <a id="decision-ceeac470d700"></a><code>test_dropout_layer_norm_training · rowscale</code> | <code>has_rowscale → rowscale.bernoulli_(survival_rate) / survival_rate → x0_scaled_pt = x0_pt * rearrange(rowscale, '... -&gt; ... 1')</code> <br> <code>¬(has_rowscale) → None → out, dmask = our_layer_norm_func(x0, res, model.weight, model.bias, model.p, model.eps, rowscale=rowscale, layerscale=colscale, re</code> |
| <a id="decision-b4282faf1f8c"></a><code>test_dropout_layer_norm_training · x0_scaled_pt</code> | <code>has_colscale → x0_scaled_pt * colscale_pt → residual_pt = (x0_scaled_pt.float() * dmask.float() / (1 - dropout_p) + res_pt.float()).to(dtype=residual_dtype)</code> |
| <a id="decision-1db9318fb023"></a><code>test_dropout_layer_norm_training · x0_scaled_ref</code> | <code>has_colscale → x0_scaled_ref * colscale_ref → residual_ref = x0_scaled_ref * dmask.float() / (1 - dropout_p) + res_ref</code> |
| <a id="decision-4a93310938af"></a><code>test_fused_add_rmsnorm_quant_contiguous_overflow · quant_scale</code> | <code>1.0 → flashinfer.norm.fused_add_rmsnorm_quant(y, x, r, w, torch.tensor(quant_scale, device='cuda'), eps)</code> |
| <a id="decision-154bdea619c5"></a><code>test_fused_add_rmsnorm_quant_int64_stride · quant_scale</code> | <code>1.0 → x_ref, r_ref = fused_add_rms_norm_quant(x.contiguous().clone(), r.clone(), w, quant_scale, eps)</code> |
| <a id="decision-1683f03f4e0d"></a><code>test_hadamard_transform_correctness · scale</code> | <code>1.0 / math.sqrt(N) → out = hadamard_transform(x, scale=scale)</code> |
| <a id="decision-086ab1a013a9"></a><code>test_hadamard_transform_non_power_of_two · scale</code> | <code>1.0 / math.sqrt(1 &lt;&lt; (N - 1).bit_length()) → out = hadamard_transform(x, scale=scale)</code> |
| <a id="decision-8235bb488624"></a><code>test_mnnvl_nvfp4_default_swizzled_scale_out_requires_padded_size · linear_scale_size</code> | <code>token_num * hidden_dim // 16 → assert linear_scale_size &lt; swizzled_scale_size</code> |
| <a id="decision-c9318dc6ed57"></a><code>test_rmsnorm_quant_contiguous_overflow · quant_scale</code> | <code>1.0 → flashinfer.norm.rmsnorm_quant(y, x, w, torch.tensor(quant_scale, device='cuda'))</code> |
| <a id="decision-68102fe23d71"></a><code>test_rmsnorm_quant_int64_stride · quant_scale</code> | <code>1.0 → flashinfer.norm.rmsnorm_quant(y, x, w, torch.tensor(quant_scale, device='cuda'))</code> |
| <a id="decision-b41e7e90703f"></a><code>test_rotary_emb_compile · dtype</code> | <code>torch.bfloat16 if torch.cuda.get_device_capability()&#91;0&#93; &gt;= 8 else torch.float16 → torch.cuda.get_device_capability()&#91;0&#93; &gt;= 8 / torch.bfloat16 / torch.float16 / x = torch.randn(batch_size, seqlen, nheads, headdim, dtype=dtype, device=device, requires_grad=True)</code> |
| <a id="decision-32c324eb46fe"></a><code>test_rotary_emb_dim_multiple_of_8_validation · dtype</code> | <code>torch.bfloat16 if torch.cuda.get_device_capability()&#91;0&#93; &gt;= 8 else torch.float16 → torch.cuda.get_device_capability()&#91;0&#93; &gt;= 8 / torch.bfloat16 / torch.float16 / cos, sin = generate_cos_sin(seqlen, 64, device, dtype)</code> |

固定源码示例。[__init__.py L1669](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/__init__.py#L1669) · [test_trtllm_mnnvl_allreduce.py L626](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/comm/test_trtllm_mnnvl_allreduce.py#L626)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-144cb673975b"></a><code>testAddRmsnormFp4quant · num_scale_elements</code> | <code>backend ∈ backends ∧ len(backend_times&#91;backend&#93;) &gt; 0 → num_elements // block_size → problem_bytes = num_elements * input_dtype.itemsize + num_elements * input_dtype.itemsize + hidden_size * input_dtype.itemsize + n</code> |
| <a id="decision-864f16f41ee0"></a><code>testRmsnormFp4quant · num_scale_elements</code> | <code>backend ∈ backends ∧ len(backend_times&#91;backend&#93;) &gt; 0 → num_elements // block_size → problem_bytes = num_elements * input_dtype.itemsize + hidden_size * input_dtype.itemsize + fp4_output_bytes + num_scale_elements</code> |

固定源码示例。[norm.py L1381](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/routines/norm.py#L1381) · [norm.py L1388](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/routines/norm.py#L1388)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-33b6564e61ef"></a><code>_for_blackwell_bwd · (num_threads, threads_per_row)</code> | <code>¬(row_bytes &gt;= 48 * 1024) ∧ ¬(row_bytes &gt; 16 * 1024) → (128, 128) → bytes_per_thread_frag = N // cluster_n // threads_per_row * max_bytes</code> |
| <a id="decision-c57873056bb2"></a><code>_for_hopper_bwd · num_threads</code> | <code>128 if N &lt;= 4096 else 256 → N &lt;= 4096 / 128 / 256 / return RmsNormBwdConfig(num_threads=num_threads, threads_per_row=threads_per_row, cluster_n=cluster_n, reload_wdy=None if N &lt;= 16</code> |
| <a id="decision-88979ef3b7fd"></a><code>_for_hopper_fwd · num_threads</code> | <code>128 if N &lt;= 16 * 1024 else 256 → N &lt;= 16 * 1024 / 128 / 256 / return RmsNormFwdConfig(num_threads=num_threads, threads_per_row=threads_per_row, cluster_n=cluster_n, reload_from=None if N &lt;= re</code> |
| <a id="decision-b3dea25d4144"></a><code>prune_invalid_rmsnorm_bwd_configs · tile_n</code> | <code>ac ∈ configs ∧ c.use_tma → N // max(1, c.cluster_n) → row_bytes_x = tile_n * x_bytes</code> |
| <a id="decision-165c6202616c"></a><code>topk_clusters_exact · num_clusters</code> | <code>max_model_len &lt; 8192 → 1 → topk_global_overflow = max_model_len // num_clusters</code> |
| <a id="decision-43aa274b5731"></a><code>topk_clusters_page_table_transform · num_clusters</code> | <code>max_model_len &lt; 8192 → 1 → topk_global_overflow = max_model_len // num_clusters</code> |
| <a id="decision-0ac9a13f6cfa"></a><code>topk_clusters_ragged_transform · num_clusters</code> | <code>max_model_len &lt; 8192 → 1 → topk_global_overflow = max_model_len // num_clusters</code> |

固定源码示例。[rmsnorm_config.py L133](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rmsnorm_config.py#L133) · [rmsnorm_config.py L156](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rmsnorm_config.py#L156)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-57bcaa7861ad"></a><code>empty_multimem.device_to_num · return</code> | <code>device.type == 'cuda' → device.index if device.index is not None else 0 → device.index is not None / device.index / 0</code> <br> <code>¬(device.type == 'cuda') → -1</code> |
| <a id="decision-1f129c7f82b9"></a><code>gen_act_and_mul_module · return</code> | <code>gen_jit_spec(f'{act_func_name}_and_mul', sources)</code> |
| <a id="decision-6e221b5659e1"></a><code>get_act_and_mul_cu_str · return</code> | <code>template.render(act_func_name=act_func_name, act_func_def=act_func_def)</code> |
| <a id="decision-6590c5eacfcc"></a><code>run_task · kernel_order</code> | <code>&#91;&#93; → kernel_order.append('flashinfer')</code> |

固定源码示例。[benchmark_fuse_allreduce_rmsnorm.py L588](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/benchmark/fuse_allreduce_rmsorm/benchmark_fuse_allreduce_rmsnorm.py#L588) · [benchmark_fuse_allreduce_rmsnorm.py L590](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/benchmark/fuse_allreduce_rmsorm/benchmark_fuse_allreduce_rmsnorm.py#L590)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-1d096b4e222c"></a><code>&lt;module&gt; · _AUTOTUNE_SMEM_STAGES</code> | <code>(2, 3)</code> |
| <a id="decision-1d69c17c9cba"></a><code>allreduce_fusion · expected_shape</code> | <code>isinstance(workspace, TRTLLMAllReduceFusionWorkspace) ∧ pattern in &#91;AllReduceFusionPattern.kARResidualRMSNormPerTokenGroupFP8PackedQuant, AllReduceFusionPattern.kARResidualRMSNormOutPerTokenGroupFP8PackedQuant&#93; → (token_num, k_num_packed) → scale_out.shape != expected_shape</code> |
| <a id="decision-26c7dadc74a7"></a><code>allreduce_fusion · expected_stride</code> | <code>isinstance(workspace, TRTLLMAllReduceFusionWorkspace) ∧ pattern in &#91;AllReduceFusionPattern.kARResidualRMSNormPerTokenGroupFP8PackedQuant, AllReduceFusionPattern.kARResidualRMSNormOutPerTokenGroupFP8PackedQuant&#93; → (1, tma_aligned_mn) → scale_out.stride() != expected_stride</code> |
| <a id="decision-0ba6972f7b99"></a><code>allreduce_fusion · mnnvl_layout_code</code> | <code>¬(isinstance(workspace, TRTLLMAllReduceFusionWorkspace)) ∧ isinstance(workspace, MNNVLAllReduceFusionWorkspace) → QuantizationSFLayout.SWIZZLED_128x4 if layout_code is None else layout_code → layout_code is None / QuantizationSFLayout.SWIZZLED_128x4 / layout_code / pattern in mnnvl_quant_patterns and mnnvl_layout_code == QuantizationSFLayout.SWIZZLED_8x4</code> |
| <a id="decision-f54a8234bb14"></a><code>allreduce_fusion · quant_out_flat</code> | <code>isinstance(workspace, TRTLLMAllReduceFusionWorkspace) → _flatten_checked(quant_out, 'quant_out') if quant_out is not None else None → quant_out is not None / _flatten_checked(quant_out, 'quant_out') / None / trtllm_allreduce_fusion(allreduce_in=input_flat, world_size=workspace.world_size, world_rank=workspace.rank, token_num=token_num,</code> |
| <a id="decision-dc3ae30efc32"></a><code>get_num_cached_for_topk · blocks_per_sm</code> | <code>65536 // (threads_per_block * regs_per_thread) → shared_per_block = get_shared_bytes_per_block_optin(device) // blocks_per_sm</code> |
| <a id="decision-72a873109930"></a><code>get_num_cached_for_topk · shared_per_block</code> | <code>get_shared_bytes_per_block_optin(device) // blocks_per_sm → return (shared_per_block - buffers_used - 1024) // 16</code> |
| <a id="decision-6187b7f044d6"></a><code>test_mnnvl_allreduce_quant_unified · scale_out</code> | <code>seq_len ∈ seq_lens ∧ layout_code ∈ layout_codes ∧ ¬(is_fp4) → None → result = comm.allreduce_fusion(input=x_local, workspace=workspace, pattern=pattern, residual_in=residual, residual_out=residual_ou</code> |

固定源码示例。[rmsnorm_config.py L296](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/rmsnorm_config.py#L296) · [allreduce.py L802](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/comm/allreduce.py#L802)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b64993934957"></a><code>&lt;module&gt; · BENCH_SHAPES</code> | <code>&#91;(1, 1920, 'bs=1 seq=1920 (production)'), (1, 768, 'bs=1 seq=768'), (2, 1920, 'bs=2 seq=1920'), (2, 768, 'bs=2 seq=768'), (4, 1920, 'bs=4 seq=1920')&#93;</code> |
| <a id="decision-e5e996c36eb7"></a><code>&lt;module&gt; · BF16_SHAPES</code> | <code>&#91;(1, 1920), (1, 768), (2, 1920), (2, 768), (4, 1920)&#93;</code> |
| <a id="decision-bfc3e370b04c"></a><code>&lt;module&gt; · RANDOM_SHAPES_FP8</code> | <code>&#91;(32, 256), (1024, 512), (2048, 1024), (4096, 128), (8192, 640), (1560, 48), (24960, 48)&#93;</code> |
| <a id="decision-d982f4f718d4"></a><code>&lt;module&gt; · RANDOM_SHAPES_NVFP4</code> | <code>&#91;(32, 256), (1024, 512), (2048, 1024), (4096, 128)&#93;</code> |
| <a id="decision-722a72ed4165"></a><code>&lt;module&gt; · shape</code> | <code>__name__ == '__main__' ∧ batch_size ∈ batch_sizes ∧ sequence_length ∈ sequence_lengths → (batch_size, sequence_length, hidden_features) → results = benchmark_rmsnorm_backward_cuda(input_shape=shape, normalized_dim=norm_dim, num_iterations=num_benchmark_iterations, war</code> |
| <a id="decision-936eb8584505"></a><code>&lt;module&gt; · shape</code> | <code>__name__ == '__main__' ∧ batch_size ∈ batch_sizes ∧ sequence_length ∈ sequence_lengths → (batch_size, sequence_length, hidden_features) → results = benchmark_rmsnorm_cuda(input_shape=shape, normalized_dim=norm_dim, num_iterations=num_benchmark_iterations, warmup_itera</code> |
| <a id="decision-bab5da81cca9"></a><code>_compute_default_knobs · warps_n</code> | <code>1 → vec_cols_per_ldg = cpr * warps_n * 32</code> |
| <a id="decision-e8a675bab088"></a><code>_dit_ln_check_strided_tensor · expected_row_stride</code> | <code>6 * hidden_dim → actual_row_stride != expected_row_stride</code> |
| <a id="decision-5a3c5ed7fb27"></a><code>_dit_ln_prepare_outputs · expected_sf_shape</code> | <code>¬(output_format == _DIT_LN_OUTPUT_NVFP4) ∧ ¬(output_format == _DIT_LN_OUTPUT_MXFP8) → None → expected_sf_shape is not None</code> |
| <a id="decision-6c97367875b9"></a><code>_dit_ln_prepare_outputs · numKTiles</code> | <code>output_format == _DIT_LN_OUTPUT_NVFP4 → (hidden_size + 63) // 64 → expected_sf_shape = (batch_size, numMTiles, numKTiles, 32, 4, 4)</code> <br> <code>¬(output_format == _DIT_LN_OUTPUT_NVFP4) ∧ output_format == _DIT_LN_OUTPUT_MXFP8 → (hidden_size + 127) // 128 → expected_sf_shape = (batch_size, numMTiles, numKTiles, 32, 4, 4)</code> |
| <a id="decision-0b03a3f3b955"></a><code>_dit_ln_prepare_outputs · numMTiles</code> | <code>output_format == _DIT_LN_OUTPUT_NVFP4 → (num_rows + 127) // 128 → expected_sf_shape = (batch_size, numMTiles, numKTiles, 32, 4, 4)</code> <br> <code>¬(output_format == _DIT_LN_OUTPUT_NVFP4) ∧ output_format == _DIT_LN_OUTPUT_MXFP8 → (num_rows + 127) // 128 → expected_sf_shape = (batch_size, numMTiles, numKTiles, 32, 4, 4)</code> |
| <a id="decision-3f98953b29d3"></a><code>get_num_cached_for_topk · threads_per_block</code> | <code>1024 → blocks_per_sm = 65536 // (threads_per_block * regs_per_thread)</code> |

固定源码示例。[__init__.py L1002](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/__init__.py#L1002) · [__init__.py L991](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/__init__.py#L991)
