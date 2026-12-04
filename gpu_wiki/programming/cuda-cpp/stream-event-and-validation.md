# CUDA C++ · 定清计时区间、资源可行性和输出参考

<a id="stream-order"></a>

### 哪一个等待能保护消费者

EventRecord 在给定 stream 建立完成点，StreamWaitEvent 为另一个 stream 添加依赖，EventSynchronize 或 StreamSynchronize 让 host 等待。EventElapsedTime 取已完成事件对的时间差，单位 ms。

A 在流 s0 写缓冲、record(e,s0)，B 在流 s1 wait(e) 后读。只让 host 调用 EventRecord 不会让 s1 等待。 [profile_driver.py L202](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/evaluation/drivers/profile_driver.py#L202) · [adapter.py L109](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/skills/autonomous-gpu-kernel-timeline/backends/cuda_backend/adapter.py#L109)

同一个 API 可以只是创建事件、插入依赖或取一项观测。只有当输入、实际发射、统计窗与单位都匹配时才把它记录为某个 kernel 的结果。

<a id="events"></a>

### 两个事件量的是一次 kernel 还是整个迭代区间

cudaEventRecord 将事件排在指定 stream 当前已有工作之后；单独创建事件不会开始计时。默认可计时事件从同一 stream 记录 start、发出 R 次工作、记录 stop。同步 stop 后，cudaEventElapsedTime 返回两时间戳间的毫秒，除以 R 才是这份配方的每次均值。例 09 的 Turing 卷积先选实现，再将两事件夹住迭代循环；作者计算 GFLOP/s 前又把毫秒除以 1,000。不同 stream 若没有显式依赖，另一流的独立工作不在这个起止关系中。

~~~cpp
cudaEventRecord(start, stream);
for (int i = 0; i < repetitions; ++i) run_conv(stream);
cudaEventRecord(stop, stream);
cudaEventSynchronize(stop);
float total_ms;
cudaEventElapsedTime(&total_ms, start, stop);
float microseconds_per_call = 1000.0f * total_ms / repetitions;
~~~

start/stop 要预先成功创建且允许计时，repetitions 要大于零。需要同时捕捉先前的异步失败时保留每个 API 的返回码。cudaStreamWaitEvent 是让消费流等待的顺序边，不使 CPU 等整台设备。cudaStreamSynchronize 等指定流，cudaDeviceSynchronize 的可观察范围更宽；混用会改变对主机或多流工作的归因。[真实循环、两事件和单位换算](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/09_turing_tensorop_conv2dfprop/turing_tensorop_conv2dfprop.cu#L613-L671)

<a id="rounding"></a>

### 寄存器乘积没超 65,536，为什么模型仍不给一个 CTA

SM103 的离线 occupancy 模型示例中，138 regs/thread×416 或 448 threads 分别只有 57,408 / 61,824 个寄存器。按实际分配粒度，每 warp 却要 4,608 个，warp 组向上取整到 16 warp，给 73,728，超过每 SM 65,536。这一版模型给两组 0 CTA/SM；降到 128 regs/thread 或把 138-reg 配置改为 384 threads 都能让模型给出 1 CTA。不要把“count × threads”当作充分条件。ATH 原失败格没有对应的 CUDA error code，不能据模型替当时的失败补写原因。实际排查先对上函数、目标、block、动态 shared 和 launch 返回状态。[设备上限与真实单位](../../hardware/nvidia/B300_hardware_datasheet.md#execution-limits) · [同一采集的理论资源限制](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#occupancy)

<a id="hash-oracle"></a>

### 找到已有 D 哈希，可以免验不同的卷积参数吗

这些 CUTLASS 缓存行把 operation、problem/layout、类型组和 A/B/C 三个输入摘要一起作为查找条件，另保存参考 D 摘要。固定 SIMT conv2d 的相邻两行形状和数据类型相同，均为 padding 1、stride 1、dilation 1、alpha=1、beta=0；一个关键字是 corr，另一个是 conv。卷积核是否翻转会改变实际运算，不能用其中一行给另一行做缓存命中。该文件记录的是参考工件，即使查到 D 也不能证明用户当前候选在该板卡已运行或通过。[相邻运算模式的真实缓存键](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/data/hashes/cached_results_cutlass_test_unit_conv_device_simt.txt#L1-L3)

<a id="zero-fill"></a>

### 怎样初始化零，怎样检验输出槽未被意外写入

cudaMemset[Async] 的 count 是字节，值按 byte 重复。清零四个 float 需要 16 B；用字节 1 填它们得到 0x01010101，不能据此构造四个 1.0f。测试原位输出时可以先按目的 dtype 写入能区分未写区域的哨兵；异步初始化和消费若分属不同流，先建立事件依赖。masked grouped GEMM 尤其需要检查每个 expert 的无效行仍保持哨兵。[用空 expert 与未满平面验证原位写回](grouped-and-quantized-gemm.md)

[返回CUDA C++ 专题](launch-and-data-movement.md#validation) · [GPU Wiki 目录](../../README.md)

<a id="launch-config"></a>

### 设置函数的动态 shared 上限，是否等于本次实际分配

cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, B) 以字节为指定函数设置动态 shared 的 opt-in 上限。真正请求的动态字节是本次 <<<grid,block,dynamic_bytes,stream>>> 的第三项；静态与 driver 预留另算。即使函数选择了足够大的上限，仍要受每 SM 总容量、每 CTA 线程/寄存器和分配粒度限制。PreferredSharedMemoryCarveout 是共享内存/L1 划分偏好，不能用来证明某次发射取得某个固定容量。cudaOccupancyMaxActiveBlocksPerMultiprocessor 的输入则是具体函数、线程数和动态 shared，返回理论可驻留块数而非实测 occupancy。[真实 B300 的动态、预留和分配字节](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-resource-and-rollup-checks.md#resources)

<a id="copy-direction"></a>

### 拷贝 API 的方向、字节数与流分别决定什么

CUDA runtime 的普通一维 memcpy 接口依序接收 dst、src、字节数与 copy kind，Async 还带 stream。H2D、D2H 和 D2D 给出传输端点；Default 依地址属性判定，不能仅从变量名猜方向。复制 N 个 BF16 元素的逻辑载荷是 2N B，但不同流/引擎是否重叠、主机内存是否可以异步传输及实际总线用时不是这条调用能保证的。使用 CPU 端内存时核其注册/页锁定属性，消费/复用前对同流或跨流建立适当依赖。P2P 另要写清发起端与源/目的设备。[按发起端、方向和不同范围读 P2P](../../microbench/nvidia/B300/memory.md#p2p)

<a id="warp-and-block"></a>

### warp 内交换索引能否替代整个 CTA 的同步

__syncthreads() 让参与此 CTA 的线程会合并建立相应块内可见性。分支若不是整个 block 一致到达，就不能直接把它移入该分支。__syncwarp(mask) 的对象是该 warp 的指定成员，不能让其他 warp 的 producer 完成。__shfl_up_sync、__shfl_down_sync、__shfl_xor_sync 依次由较低 lane、较高 lane或异或索引取寄存器；传递数据的目标 lane 还必须活跃并参与同一交换。对部分 warp，应从真实活跃执行路径得到相容的成员掩码，而不是把满掩码当作固定输入。warp shuffle 交换寄存器，跨 warp 的 shared 汇总仍要块范围交接。[标量/四路 dot 的 warp 再到 shared 的实际步骤](vector-copy-tail.md)

<a id="r16-conv-execution"></a>

### TestAllConv 返回 true，哪一段真的执行并核 D？

默认 alpha=1、beta=0、epsilon=0；SupportStrides 默认为 ConvOp != kDgrad。run 先比单块可选共享内存与 SharedStorageSize，不足时直接返回 true。can_implement 失败返回 false；initialize 失败会打印并返回 true；之后才发出 conv_op、设备同步并做 reference/cache 对比。使用 StreamKScheduler 时才把 DataParallel/SplitK/StreamK 加入默认 Heuristic，且只给 SplitK 加 splits=2,4。

初始有符号例把 opt-in 上限设想为比所需少 1 字节，控制流会在调用前返回 true。已真正比较 D 且 epsilon=0 时单个不同元素足以失败。

[共享内存门限](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device_3x/testbed_conv.hpp#L247-L260) · [waived 返回值](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device_3x/testbed_conv.hpp#L334-L350) · [can_implement、initialize、launch、synchronize](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device_3x/testbed_conv.hpp#L445-L478) · [比较和 GoogleTest](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device_3x/testbed_conv.hpp#L593-L608) · [默认参数及 scheduler × splits](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device_3x/testbed_conv.hpp#L702-L754) · [定版驱动对照](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/test/unit/conv/device_3x/testbed_conv.hpp#L702-L754)

<a id="r16-conv-fusion"></a>

### 哪些 SM100 int8 卷积融合测试允许数值误差？

3D fprop 的 scalar alpha/beta 例以 (2,1) 调用，默认 epsilon=0。GELU_taylor、GELU 和 SiLu 各自有 (2,1,0.005) 的实际调用。非零 epsilon 比较用 abs=|a-r|、rel=abs/(max(|a|,|r|)+1e-5)，NaN 拒绝，min(abs,rel)>epsilon 拒绝；数值判定发生在 testbed 的 compare_reference 路径。

若 reference=100、actual=100.4 且已转换为这两个可表示的比较值，abs=0.4、rel≈0.00398，epsilon=0.005 通过该数值谓词；reference=1、actual=1.01 则拒绝。此例刻意直接演示比较器，实际整数输出有自身量化刻度。

[SM100 构建卫语句、普通 alpha/beta](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device_3x/fprop/sm100_conv3d_fprop_implicit_gemm_s8_s8_s32_tensorop_s32_with_fusion.cu#L51-L93) · [GELU_taylor 和 epsilon](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device_3x/fprop/sm100_conv3d_fprop_implicit_gemm_s8_s8_s32_tensorop_s32_with_fusion.cu#L285-L328) · [GELU 与 epsilon](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device_3x/fprop/sm100_conv3d_fprop_implicit_gemm_s8_s8_s32_tensorop_s32_with_fusion.cu#L332-L375) · [SiLu 与 epsilon](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device_3x/fprop/sm100_conv3d_fprop_implicit_gemm_s8_s8_s32_tensorop_s32_with_fusion.cu#L379-L422) · [实际比较器](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device_3x/testbed_conv.hpp#L628-L657)

<a id="r16-vector-findif"></a>

### CUB FindIf 的 no_init 会不会让计时窗口读入未写好的数据？

此基准先建未初始化 device_vector，再用两次 fill 按 mismatch_point 覆盖输入左右半段，给结果分配一个输出位置。空临时指针第一次调用查询字节，随后分配所需空间；state.exec 只包住带 launch.get_stream() 的第二次 FindIf。

8 个元素、若 mismatch_point=6 且 val 非零，则前6个填0，后2个填val。源码向 nvbench 登记的读取量为 mismatch_point 个 T，输出量为一个 OffsetT；实际 DRAM 字节须由同次报告解释。

本版 host_vector<T> 默认 std::allocator<T>，device_vector<T> 默认 thrust::device_allocator<T>。只有给出一个模板实参、完整原句、同一锁版时能把该类型拼写作为上述两条规则的见证。

[初始化与登记的量](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/find_if/base.cu#L13-L30) · [存储查询/分配/计时窗](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/find_if/base.cu#L32-L53) · [no_init 契约](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/device_vector.h#L93-L105) · [host 默认与类型](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/host_vector.h#L34-L52) · [device 默认与类型](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/device_vector.h#L34-L53) · [no_init 约束与实现](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/device_vector.h#L93-L108)

<a id="frozen-reference-cases-runtime"></a>

## 在原实现中如何复查运行时验证的输入范围与输出误差？

从需要验证的算子名找测试。每项保留原修订中的有限参数、跳过条件、调用/参考和明确写出的期望比较。参数元组是联动输入，多个独立 parametrize 的积仍受跳过条件限制。assert_close 的容差要作用于同一组实际值和参考值，两个输出（例如 logits 和更新后的 state）分别比。这里给出的是源码验收条件，设备支持、测试通过和可达吞吐需要对应运行回执。

<details>
<summary>ffpa-attn 的运行时验证原用例（2 个）</summary>

<a id="test-contract-6b97ab240bf2"></a>

*test\_monkey\_patched\_sdpa\_small\_d\_fallback\_matches\_native*　dtype=[torch.float16, torch.bfloat16]。

这里执行的具名操作及参考包括 F.scaled_dot_product_attention。实际断言为 `torch.testing.assert_close(out, ref, **_tolerance(dtype))`。 [ffpa-attn 测试](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/tests/test_monkey_patch.py#L75-L89)

<a id="test-contract-6f91697eb851"></a>

*test\_monkey\_patched\_sdpa\_large\_d\_ffpa\_paths\_match\_native*　dtype=[torch.float16, torch.bfloat16]；case=['self', 'cross', 'causal', 'dropout', 'attn_mask']。

这里执行的具名操作及参考包括 F.scaled_dot_product_attention。实际断言为 `torch.testing.assert_close(out, ref, **tol)`。 [ffpa-attn 测试](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/tests/test_monkey_patch.py#L92-L131)

</details>

<details>
<summary>cuLA 的运行时验证原用例（3 个）</summary>

<a id="test-contract-b33ba7c2e7a1"></a>

*test\_h\_against\_fla*　B=[1, 2]；H=[1, 4]；T=[64, 128, 256]；K=[128]；V=[128]；use_gk=[False, True]；use_h0=[False, True]。 各比较位于如下分支中：ref_vnew is not None and our_vnew is not None；use_h0 and ref_ht is not None and (our_ht is not None)，具体配对见原函数。

这里执行的具名操作及参考包括 run_fla_ref、ref_h.float、ref_vnew.float、ref_ht.float。实际断言为 `torch.testing.assert_close(our_h.float(), ref_h.float(), atol=0.01, rtol=0.01, msg=f'h_out mismatch B={B} H={H} T={T} gk={use_gk} h0={use_h0}')`；`torch.testing.assert_close(our_vnew.float(), ref_vnew.float(), atol=0.01, rtol=0.01, msg=f'v_new mismatch B={B} H={H} T={T} gk={use_gk} h0={use_h0}')`；`torch.testing.assert_close(our_ht.float(), ref_ht.float(), atol=0.01, rtol=0.01, msg=f'ht mismatch B={B} H={H} T={T} gk={use_gk} h0={use_h0}')`。 [cuLA 测试](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/tests/test_chunk_delta_h.py#L71-L144)

<a id="test-contract-ae2a71db6787"></a>

*test\_vnew\_no\_gating*　B,T,H,K,V=[(1, 64, 1, 128, 128), (2, 128, 4, 128, 128), (4, 512, 4, 128, 128)]。

这里执行的具名操作及参考包括 run_fla_ref、ref_vnew.float。实际断言为 `torch.testing.assert_close(our_vnew.float(), ref_vnew.float(), atol=0.01, rtol=0.01, msg=f'v_new no-gating mismatch B={B} T={T} H={H}')`。 [cuLA 测试](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/tests/test_chunk_delta_h.py#L147-L171)

<a id="test-contract-34b493cf154d"></a>

*test\_varlen\_against\_fla*　seq_lens=[[128, 128], [50, 192, 100], [33, 128, 200, 95]]；H=[1, 4]；use_gk=[False, True]；use_h0=[False, True]。 各比较位于如下分支中：ref_vnew is not None and our_vnew is not None；use_h0 and ref_ht is not None and (our_ht is not None)，具体配对见原函数。

这里执行的具名操作及参考包括 run_fla_ref、ref_h.float、ref_vnew.float、ref_ht.float。实际断言为 `torch.testing.assert_close(our_h.float(), ref_h.float(), atol=0.01, rtol=0.01, msg=f'varlen h_out mismatch seqs={seq_lens} H={H} gk={use_gk} h0={use_h0}')`；`torch.testing.assert_close(our_vnew.float(), ref_vnew.float(), atol=0.01, rtol=0.01, msg=f'varlen v_new mismatch seqs={seq_lens} H={H} gk={use_gk} h0={use_h0}')`；`torch.testing.assert_close(our_ht.float(), ref_ht.float(), atol=0.01, rtol=0.01, msg=f'varlen ht mismatch seqs={seq_lens} H={H} gk={use_gk} h0={use_h0}')`。 [cuLA 测试](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/tests/test_chunk_delta_h.py#L207-L273)

</details>

<details>
<summary>flash-attention 的运行时验证原用例（1 个）</summary>

<a id="test-contract-e1bd28167a90"></a>

*test\_flash\_attn\_fwd\_mask\_mod\_aux\_scalars\_matches\_flex*　limit=[64, 96]。

这里执行的具名操作及参考包括 _flash_attn_fwd、compute_reference_flex_attn。实际断言为 `torch.testing.assert_close(out, expected, rtol=0.02, atol=0.02)`。 [flash-attention 测试](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/cute/test_mask_mod.py#L2623-L2637)

</details>

<details>
<summary>flashinfer 的运行时验证原用例（8 个）</summary>

<a id="test-contract-983df31c8387"></a>

*test\_moe\_alltoall\_single\_gpu*　input_entry_count,output_entry_count,vector_dim,send_recv_count,dtype=[(902, 701, 32768, 100, torch.float16), (101, 75, 288, 10, torch.float16), (10, 5, 8, 1, torch.float16), (902, 701, 7168, 100, torch.bfloat16), (101, 75, 288, 10, torch.bfloat16)]。

这里执行的具名操作及参考包括 tllm_alltoall.get_moe_commworkspace_size_per_rank、tllm_alltoall.moe_comm。实际断言为 `torch.testing.assert_close(output_tensor, ref_output_tensor, atol=1e-05, rtol=1e-05)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/comm/test_trtllm_alltoall.py#L105-L159)

<a id="test-contract-7a03e4d304c0"></a>

*test\_moe\_alltoall\_multi\_rank\_single\_gpu*　world_size,input_entry_per_rank,vector_dim,dtype=[(2, 5, 8, torch.float16), (4, 901, 32768, torch.bfloat16), (8, 16384, 128, torch.float16)]。

这里执行的具名操作及参考包括 tllm_alltoall.get_moe_commworkspace_size_per_rank、tllm_alltoall.moe_comm。实际断言为 `torch.testing.assert_close(output_tensor, ref_output_tensor, atol=1e-05, rtol=1e-05)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/comm/test_trtllm_alltoall.py#L162-L316)

<a id="test-contract-141950552563"></a>

*test\_uniform\_distribution*　num_experts=[1, 4, 8]；tokens_per_expert=[32, 128, 256]；k=[256, 512]；n=[256, 1024]。 原测试标记：requires_cudnn_moe。

这里执行的具名操作及参考包括 ref_grouped_mm。实际断言为 `torch.testing.assert_close(out, ref, atol=0.125, rtol=0.125)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/grouped_mm/test_grouped_mm_bf16.py#L17-L43)

<a id="test-contract-4be37ceb0489"></a>

*test\_batch\_decode\_flash\_sigmoid*　use_tensor_cores=[False, True]。

这里执行的具名操作及参考包括 flashinfer.BatchDecodeWithPagedKVCacheWrapper。实际断言为 `torch.testing.assert_close(o, o_ref, rtol=0.02, atol=0.02)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_jit_example.py#L231-L337)

<a id="test-contract-dd4b1f22eff7"></a>

*test\_pod\_with\_paged\_kv\_cache*　kv_len_p=[127, 12288]；qo_len_p=[127, 12288]；causal=[False, True]；batch_size_d=[1, 17, 127]；kv_len_d=[127, 12288]；page_size_d=[1, 16]；kv_layout_d=['NHD']；num_kv_heads=[8]；num_qo_heads=[8, 32]；head_dim=[128]；pos_encoding_mode=['NONE']；q_dtype=[torch.float16]；kv_dtype=[torch.float16]；contiguous_kv=[True]。 跳过/提前退出条件：causal and qo_len_p &gt; kv_len_p。

这里执行的具名操作及参考包括 flashinfer.prefill.single_prefill_with_kv_cache、flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper、decode_wrapper.plan、decode_wrapper.run、flashinfer.PODWithPagedKVCacheWrapper。实际断言为 `torch.testing.assert_close(o_p, o_ref_p, rtol=0.001, atol=0.001, msg='Prefill mismatch')`；`torch.testing.assert_close(o_d, o_ref_d, rtol=0.001, atol=0.001, msg='Decode mismatch')`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_pod_kernels.py#L75-L223)

<a id="test-contract-85c984f6fb7a"></a>

*test\_top\_p\_renorm\_probs*　batch_size=[1, 99, 989]；vocab_size=[111, 32000, 128256]；p=[0.1, 0.5, 0.9, 1.0]。

这里执行的具名操作及参考包括 normalized_prob.clone、flashinfer.sampling.top_p_renorm_probs、pre_norm_prob.sum、renorm_prob_ground_truth.sum。实际断言为 `torch.testing.assert_close(renorm_prob_ground_truth, renorm_prob, rtol=0.001, atol=0.001)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_sampling.py#L425-L448)

<a id="test-contract-b04d83730a00"></a>

*test\_top\_p\_renorm\_probs\_per\_request*　batch_size=[4, 99, 989]；vocab_size=[111, 32000, 128256]。

这里执行的具名操作及参考包括 normalized_prob.clone、flashinfer.sampling.top_p_renorm_probs、pre_norm_prob.sum、renorm_prob_ground_truth.sum。实际断言为 `torch.testing.assert_close(renorm_prob_ground_truth, renorm_prob, rtol=0.001, atol=0.001)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_sampling.py#L451-L478)

<a id="test-contract-2611a8932d28"></a>

*test\_top\_k\_renorm\_probs\_mixed\_k\_persistent\_loop*　dtype=[torch.float32, torch.float16, torch.bfloat16]。

这里执行的具名操作及参考包括 flashinfer.sampling.top_k_renorm_probs、renorm_probs.float().sum、(renorm_probs &gt; 0).sum、renorm_probs.float。实际断言为 `torch.testing.assert_close(sums, torch.ones_like(sums), rtol=0.01, atol=0.01)`。 [flashinfer 测试](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/utils/test_sampling.py#L546-L620)

</details>

<details>
<summary>quack 的运行时验证原用例（4 个）</summary>

<a id="test-contract-cf6d442cea2a"></a>

*test\_cross\_entropy*　input_dtype=[torch.bfloat16, torch.float16, torch.float32]；N=[192, 668, 1024, 1128, 4096, 32768, 128256, 262144]；M=[1, 289]；has_weight=[False, True]；use_compile=[False, True]。 跳过/提前退出条件：major == 12 and input_dtype == torch.float32 and (N &gt; 131072)。 各比较位于如下分支中：(~ignore_mask).any()，具体配对见原函数。

这里执行的具名操作及参考包括 dx_ref.to。实际断言为 `torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(dx, dx_ref.to(input_dtype), atol=atol, rtol=rtol)`；`torch.testing.assert_close(dx_ig, dx_ref_ig.to(input_dtype), atol=atol, rtol=rtol)`；`torch.testing.assert_close(loss_ig[~ignore_mask], loss_ref_ig[~ignore_mask], atol=atol, rtol=rtol)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_cross_entropy.py#L18-L90)

<a id="test-contract-59405406ea4c"></a>

*test\_cross\_entropy\_lse\_partial*　input_dtype=[torch.bfloat16]；N=[128256]；M=[4096]；use_compile=[False, True]。

这里执行的具名操作及参考包括 x_ref.float、dx_ref.to。实际断言为 `torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(dx, dx_ref.to(input_dtype), atol=atol, rtol=rtol)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_cross_entropy.py#L93-L127)

<a id="test-contract-c6295b38286e"></a>

*test\_cross\_entropy\_fwd\_with\_grad*　input_dtype=[torch.bfloat16, torch.float16, torch.float32]；N=[192, 1024, 32768, 128256]；M=[1, 77, 289]；has_weight=[False, True]；inplace_backward=[False, True]；use_compile=[False, True]。 各比较位于如下分支中：(~ignore_mask).any()，具体配对见原函数。

这里执行的具名操作及参考包括 dx_ref.to。实际断言为 `torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(lse, lse_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(dx, dx_ref.to(input_dtype), atol=atol, rtol=rtol)`；`torch.testing.assert_close(dx_ig, dx_ref_ig.to(input_dtype), atol=atol, rtol=rtol)`；`torch.testing.assert_close(loss_ig[~ignore_mask], loss_ref_ig[~ignore_mask], atol=atol, rtol=rtol)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_cross_entropy.py#L233-L317)

<a id="test-contract-d8e68623c245"></a>

*test\_cross\_entropy\_weight\_reduction*　input_dtype=[torch.bfloat16, torch.float32]；N=[1024, 32768, 128256]；M=[77, 289]；reduction=['none', 'mean', 'sum']；use_compile=[False, True]。 跳过/提前退出条件：major == 12 and input_dtype == torch.float32 and (N &gt; 131072)。 各比较位于如下分支中：reduction in ('mean', 'sum')，具体配对见原函数。

这里执行的具名操作及参考包括 loss.backward、loss_ref.backward、x_ref.grad.to。实际断言为 `torch.testing.assert_close(loss, loss_ref, atol=atol, rtol=rtol)`；`torch.testing.assert_close(x.grad, x_ref.grad.to(input_dtype), atol=atol, rtol=rtol)`。 [quack 测试](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_cross_entropy.py#L340-L371)

</details>

<a id="r16-thrust-vector-assign"></a>

### 由现有表达式初始化怎样影响向量来源

等号右端提供源对象或转换表达式。检查右端真实类型、值类别及被选转换；左端 device_vector<T> 不能独自给出元素个数、拷贝方向或时窗。

 在 <code>dot_products_with_zip.cu</code> 的原用例，<code>A0</code> 的源实参为 <code>random_vector(N)</code>。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/examples/dot_products_with_zip.cu#L58-L58) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/device_vector.h#L245-L314)

<a id="r16-thrust-vector-copy"></a>

### 向量复制或转换怎样影响向量来源

由另一向量拷贝给目标向量，长度和元素来自源；host/device 跨系统的构造与简单指针包装是不同的操作。

 在 <code>example_device_topk_keys.cu</code> 的原用例，<code>d_keys_in</code> 的源实参为 <code>h_keys_vector</code>。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/examples/device/example_device_topk_keys.cu#L105-L105) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/device_vector.h#L74-L160)

<a id="r16-thrust-vector-count"></a>

### 按个数构造怎样影响向量来源

已确定的整数 size_type n 选择计数重载。本版 Parent(n) 调用 value_init(n)，不能把只看起来像大小的泛型参数当作已确定计数。

 在 <code>subtract_left.cu</code> 的原用例，<code>temp_storage</code> 的源实参为 <code>temp_storage_bytes</code>。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/adjacent_difference/subtract_left.cu#L69-L69) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/detail/vector_base.inl#L60-L96)

<a id="r16-thrust-vector-dependent"></a>

### 一参或二参表达式还依赖实参类型怎样影响向量来源

只有证明单参可作 size_type、另一向量、allocator 或相应转换对象时才能选中相应构造；两个同型迭代器表示区间，size+value 表示填充，size+allocator 则只给容量来源。源上的具体实参与其定义决定选项。

 在 <code>subtract_left.cu</code> 的原用例，<code>out</code> 的源实参为 <code>elements</code>。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/adjacent_difference/subtract_left.cu#L57-L57) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/device_vector.h#L245-L314)

<a id="r16-thrust-vector-empty"></a>

### 空对象与默认 allocator怎样影响向量来源

默认构造一个大小为零的向量；显式 allocator 构造可能同样为空，但存储策略来自传入对象。

 在 <code>gen_uniform_distribution.cu</code> 的原用例中可核这种写法。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/nvbench_helper/test/gen_uniform_distribution.cu#L166-L166) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/host_vector.h#L74-L160)

<a id="r16-thrust-vector-fill"></a>

### 个数与填充值怎样影响向量来源

计数和值构成 n 个 T，其值由第二个实参初始化。例如 (3,7) 产生三个 7；同型元素的 {3,7} 则会优先匹配初始化列表。

 在 <code>example.cpp</code> 的原用例，<code>data</code> 的源实参为 <code>N, 1</code>。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/examples/thrust_flexible_device_system/example.cpp#L26-L26) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/detail/vector_base.inl#L60-L96)

<a id="r16-thrust-vector-generator"></a>

### 基准 generator 转设备向量怎样影响向量来源

nvbench_helper 用目标向量的 T 来选择实际 operator device_vector<T>()。大小、分布或 segment 参数来自生成器；对象构造本身不证明某个 kernel 或计时已发生。

 在 <code>subtract_left.cu</code> 的原用例，<code>in</code> 的源实参为 <code>generate(elements)</code>。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/adjacent_difference/subtract_left.cu#L56-L56) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/nvbench_helper/nvbench_helper/nvbench_helper.cuh#L266-L308)

<a id="r16-thrust-vector-list"></a>

### 花括号的静态重载怎样影响向量来源

当花括号各项能构成 initializer_list<T> 时，它们是实际元素；若是另一个向量对象且不能转为单个 T，需要按向量复制/转换重载判断。

 在 <code>catch2_test_device_find_if_api.cu</code> 的原用例，<code>d_in</code> 的源实参为 <code>{0, 1, 2, 3, 4, 5, 6, 7}</code>。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/test/catch2_test_device_find_if_api.cu#L27-L27) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/device_vector.h#L245-L314)

<a id="r16-thrust-vector-no_init"></a>

### no_init 与 default_init怎样影响向量来源

no_init 的底层 static_assert 要求 trivially constructible；分配后不写初值。default_init 对平凡类型可跳过初始化，非平凡类型仍走构造。基准若在读取前覆盖全域才可据此排除未初始化输入。

 在 <code>keys.cu</code> 的原用例，<code>temp</code> 的源实参为 <code>temp_size, thrust::no_init</code>。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/radix_sort/keys.cu#L70-L70) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/detail/vector_base.inl#L60-L96)

<a id="r16-thrust-vector-range"></a>

### 两个迭代器怎样影响向量来源

起点和终点给出半开区间 [first,last)；迭代器系统与输入相应，目标存储系统由 vector 类型和 allocator 决定。

 在 <code>fill_copy_sequence.cu</code> 的原用例，<code>H</code> 的源实参为 <code>D.begin(), D.begin() + 5</code>。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/examples/fill_copy_sequence.cu#L18-L18) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/host_vector.h#L297-L365)

<a id="r16-thrust-vector-ref"></a>

### 引用形参和返回类型怎样影响向量来源

参数为 vector 的引用只约束调用契约，并不在这处重新分配同样长度的 buffer。const 还限制通过该参数的写入。返回类型或模板实参只选择类型，创建/复制/计时在实现中另核。

 例如固定用例中的模板元素/allocator 为 <code>[&#x27;ValueT&#x27;]</code>；类型/引用的出现和一条真实的运行语句分别查看。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/scan/applications/P1/running-min-max.cu#L131-L131) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/device_vector.h#L245-L314)

<a id="r16-thrust-vector-typed"></a>

### 嵌套、显式 allocator 和类型列表怎样影响向量来源

一参 host_vector<T>/device_vector<T> 分别使用 std::allocator<T>/thrust::device_allocator<T>；显式给 Alloc 时必须沿该类型，不能从 vector 名推断全部存储性质。嵌套在 pair、type_list 或泛型形参中的向量类型本身不发生分配。

 例如固定用例中的模板元素/allocator 为 <code>[&#x27;KeyT&#x27;]</code>；类型/引用的出现和一条真实的运行语句分别查看。 [实际使用位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/benchmarks/bench/merge/merge_common.cuh#L81-L81) · [定版构造/转换定义](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/device_vector.h#L245-L314)

<a id="source-python-conditions-runtime"></a>

## 运行时验证的形状变化会触发哪些入口检查、测试条件或例外？

比较正常调用和失败分支时，首先区分算子运行路径上的 assert/raise 与测试框架的 skip/xfail。下面的条件来自各自固定版的原函数，预处理步骤、可选结果和调用环境决定是否会到达该行。查询一个维度时保留等号、顺序、dtype 与其他参与字段；一个通过该项的输入仍需满足同一路径的其余条件。

<a id="r16-native-oracles"></a>

### 如何区别单测究竟比较值、范围还是驱动返回

定位分配/初始化和真实操作，再核断言比较的两侧与容差。 [各类原检查和当时输入](validation-predicates-and-expected-results.md)

<a id="host-scalar-vs-shape"></a>

## 读取一个 GPU 标量和读取张量 shape 为何给出不同的 launch 间隔？

旧 sparse decode 作者的 12 µs 工作在 launch 前读取 num_valid.item() 增加约 60 µs 串行等待，挪到 launch 后仍见约 30 µs。作者另报约 9 倍的某整段变化；只用 12 和 60 相加除 12 得 6，无法由这两个值独立复算 9。block_table.shape[1] 是已有的宿主元数据，可据之选 max_num_pages==1 的分支；原文另报这种选择约 0.3 µs。按数据内容选路时可在设备端保留判断并让空 split 自行退出。

[sm100-sparse-decode-split-k-pitfalls.md L189](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/pitfalls/triton/sm100-sparse-decode-split-k-pitfalls.md?plain=1#L189-L211)

<a id="r16-result-forms"></a>

### 浮点相对比较和库状态返回如何解释

先读实际特化的相等、近零与一般分支；编译期常量的位型和传给上层的状态码各有不同含义。 [具体返回与误差控制](return-values-and-oracles.md)

<a id="flashinfer-operand-schemas"></a>

## 怎样从 FlashInfer 固定调用描述配准输入轴、类型和输出？

先找实际 routine、输入/输出，再区分固定轴和变长轴。比如当约束为 batch_size_plus_1=batch_size+1 时，batch_size=2 对应长度 3 的前缀索引；它不是 3 个 batch。输出 tensor、就地修改的输入、可选值和量化 scale 分别核。下面是固定工程保存的 trace-schema，不凭“verified”标签推断本次 GPU 已执行。

<details>
<summary>sampling · 17 个实际配置</summary>

<a id="fi-trace-chain-speculative-sampling-v32000"></a>

**chain_speculative_sampling_v32000**

该原件的轴为 batch_size=可变；num_speculative=可变 · Draft tokens per step.；num_speculative_plus_1=可变 · num_speculative + 1 (target/output axis).；vocab_size=固定 · 32000。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | draft_probs | [batch_size, num_speculative, vocab_size] · float32 |
| 输入 | draft_token_ids | [batch_size, num_speculative] · int32 |
| 输入 | target_probs | [batch_size, num_speculative_plus_1, vocab_size] · float32 |
| 输出 | accepted_token_ids | [batch_size, num_speculative_plus_1] · int32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/chain_speculative_sampling_v32000.json)

<a id="fi-trace-min-p-sampling-v32000"></a>

**min_p_sampling_v32000**

该原件的轴为 batch_size=可变；vocab_size=固定 · 32000；num_indices=可变 · Length of optional indices tensor.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 |
| 输入 | min_p | 原 shape=null · float32 · Min-p threshold (scalar or per-row tensor). |
| 输入 | indices | [num_indices] · unknown · 可省略 |
| 输出 | samples | [batch_size] · int32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/min_p_sampling_v32000.json)

<a id="fi-trace-sampling-from-logits-v32000"></a>

**sampling_from_logits_v32000**

该原件的轴为 batch_size=可变；vocab_size=固定 · 32000；num_indices=可变 · Length of optional indices tensor.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | logits | [batch_size, vocab_size] · float32 |
| 输入 | indices | [num_indices] · unknown · 可省略 |
| 输出 | samples | [batch_size] · int32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/sampling_from_logits_v32000.json)

<a id="fi-trace-sampling-from-probs-v32000"></a>

**sampling_from_probs_v32000**

该原件的轴为 batch_size=可变；vocab_size=固定 · 32000；num_indices=可变 · Length of optional indices tensor.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 |
| 输入 | indices | [num_indices] · unknown · 可省略 |
| 输出 | samples | [batch_size] · int32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/sampling_from_probs_v32000.json)

<a id="fi-trace-softmax-v32000"></a>

**softmax_v32000**

该原件的轴为 batch_size=可变；vocab_size=固定 · 32000。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | logits | [batch_size, vocab_size] · float32 |
| 输入 | temperature | 原 shape=null · float32 · 可省略 · Per-tensor or per-row temperature. |
| 输出 | output | [batch_size, vocab_size] · float32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/softmax_v32000.json)

<a id="fi-trace-top-k-mask-logits-v32000"></a>

**top_k_mask_logits_v32000**

该原件的轴为 batch_size=可变；vocab_size=固定 · 32000。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | logits | [batch_size, vocab_size] · float32 |
| 输入 | top_k | 原 shape=null · int32 |
| 输出 | masked_logits | [batch_size, vocab_size] · float32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_k_mask_logits_v32000.json)

<a id="fi-trace-top-k-renorm-probs-v128256"></a>

**top_k_renorm_probs_v128256**

该原件的轴为 batch_size=可变；vocab_size=固定 · 128256。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 |
| 输入 | top_k | 原 shape=null · int32 |
| 输出 | renormalized | [batch_size, vocab_size] · float32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_k_renorm_probs_v128256.json)

<a id="fi-trace-top-k-renorm-probs-v151936"></a>

**top_k_renorm_probs_v151936**

该原件的轴为 batch_size=可变；vocab_size=固定 · 151936。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 |
| 输入 | top_k | 原 shape=null · int32 |
| 输出 | renormalized | [batch_size, vocab_size] · float32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_k_renorm_probs_v151936.json)

<a id="fi-trace-top-k-renorm-probs-v32000"></a>

**top_k_renorm_probs_v32000**

该原件的轴为 batch_size=可变；vocab_size=固定 · 32000。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 |
| 输入 | top_k | 原 shape=null · int32 |
| 输出 | renormalized | [batch_size, vocab_size] · float32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_k_renorm_probs_v32000.json)

<a id="fi-trace-top-k-sampling-v128256"></a>

**top_k_sampling_v128256**

该原件的轴为 batch_size=可变 · Number of sequences to sample from；vocab_size=固定 · 128256 · Vocabulary size.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 · Probability distributions (after softmax) |
| 输入 | top_k | [batch_size] · int32 · Number of top tokens to consider for sampling per sequence |
| 输出 | samples | [batch_size] · int64 · Sampled token indices |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_k_sampling_v128256.json)

<a id="fi-trace-top-k-top-p-sampling-from-logits-v32000"></a>

**top_k_top_p_sampling_from_logits_v32000**

该原件的轴为 batch_size=可变；vocab_size=固定 · 32000；num_indices=可变 · Length of optional indices tensor.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | logits | [batch_size, vocab_size] · float32 |
| 输入 | top_k | 原 shape=null · int32 |
| 输入 | top_p | 原 shape=null · float32 |
| 输入 | indices | [num_indices] · unknown · 可省略 |
| 输出 | samples | [batch_size] · int32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_k_top_p_sampling_from_logits_v32000.json)

<a id="fi-trace-top-k-top-p-sampling-v128256"></a>

**top_k_top_p_sampling_v128256**

该原件的轴为 batch_size=可变 · Number of sequences to sample from；vocab_size=固定 · 128256 · Vocabulary size.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 · Probability distributions (after softmax) |
| 输入 | top_k | [batch_size] · int32 · Number of top tokens to consider for sampling per sequence |
| 输入 | top_p | [batch_size] · float32 · Cumulative probability threshold for nucleus sampling per sequence |
| 输出 | samples | [batch_size] · int64 · Sampled token indices |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_k_top_p_sampling_v128256.json)

<a id="fi-trace-top-k-top-p-sampling-v151936"></a>

**top_k_top_p_sampling_v151936**

该原件的轴为 batch_size=可变 · Number of sequences to sample from；vocab_size=固定 · 151936 · Vocabulary size.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 · Probability distributions (after softmax) |
| 输入 | top_k | [batch_size] · int32 · Number of top tokens to consider for sampling per sequence |
| 输入 | top_p | [batch_size] · float32 · Cumulative probability threshold for nucleus sampling per sequence |
| 输出 | samples | [batch_size] · int64 · Sampled token indices |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_k_top_p_sampling_v151936.json)

<a id="fi-trace-top-p-renorm-probs-v32000"></a>

**top_p_renorm_probs_v32000**

该原件的轴为 batch_size=可变；vocab_size=固定 · 32000。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 |
| 输入 | top_p | 原 shape=null · float32 |
| 输出 | renormalized | [batch_size, vocab_size] · float32 |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_p_renorm_probs_v32000.json)

<a id="fi-trace-top-p-sampling-v128256"></a>

**top_p_sampling_v128256**

该原件的轴为 batch_size=可变 · Number of sequences to sample from；vocab_size=固定 · 128256 · Vocabulary size.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 · Probability distributions (after softmax) |
| 输入 | top_p | [batch_size] · float32 · Cumulative probability threshold for nucleus sampling per sequence |
| 输出 | samples | [batch_size] · int64 · Sampled token indices |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_p_sampling_v128256.json)

<a id="fi-trace-top-p-sampling-v151936"></a>

**top_p_sampling_v151936**

该原件的轴为 batch_size=可变 · Number of sequences to sample from；vocab_size=固定 · 151936 · Vocabulary size.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 · Probability distributions (after softmax) |
| 输入 | top_p | [batch_size] · float32 · Cumulative probability threshold for nucleus sampling per sequence |
| 输出 | samples | [batch_size] · int64 · Sampled token indices |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_p_sampling_v151936.json)

<a id="fi-trace-top-p-sampling-v32000"></a>

**top_p_sampling_v32000**

该原件的轴为 batch_size=可变 · Number of sequences to sample from；vocab_size=固定 · 32000 · Vocabulary size.。

| 角色 | 实际字段 | dtype、形状及附带含义 |
|---|---|---|
| 输入 | probs | [batch_size, vocab_size] · float32 · Probability distributions (after softmax) |
| 输入 | top_p | [batch_size] · unknown · Cumulative probability threshold for nucleus sampling per sequence |
| 输出 | samples | [batch_size] · int64 · Sampled token indices |

含参考函数与初始化。 [定版 JSON](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/fi_trace_out/top_p_sampling_v32000.json)

</details>

<a id="r16-scope-primitives"></a>

### 指针已对齐、lane 在 mask 内和设备已经完成分别怎样判断

[原接口的参与边界与数值反例](memory-scope-and-native-primitives.md)

<a id="r16-graph-owner"></a>

### 谁释放 STF 的 graph executable，DOT 输出会不会启动它

STF 在缺少可复用的 executable 时为 cudaGraphExec_t 建 shared_ptr，并在相应 deleter 中用 cudaGraphExecDestroy(*p) 销毁实际 CUDA handle。另一处 cudaGraphDebugDotPrint 只把 graph 的结构写到构造的文件。静态输出计数器在原代码中明示线程安全限制。 同一 executable 的共享所有者与打印一次 DOT 是不同事件，均不能作为一次 kernel 时长。 [algorithm.cuh L277](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/algorithm.cuh#L274-L285)

<a id="r16-enable-peer"></a>

### 同一对 peer 重复 enable 时怎样解释返回状态

只有 can_access_peer 为真才从当前设备调用 cudaDeviceEnablePeerAccess(peer_d,0)，源码接受 cudaSuccess 和 cudaErrorPeerAccessAlreadyEnabled，后者走独立提示。 启用 d→peer_d 不能自动证明反向可访问，也不能给出链路带宽。 [machine.cuh L93](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/machine.cuh#L90-L99)

<a id="r16-host-registration"></a>

### STF 注册既有 host 缓冲区时长度和 ownership 怎样计算

原函数以 n*sizeof(T) 字节和 cudaHostRegisterPortable 注册 caller 的已有地址，去掉指针的 const 是为了匹配 API，不表示写入了缓冲内容。释放注册时先处理前序错误，再区分 cudaErrorHostMemoryNotRegistered。 n=3、sizeof(T)=4 时注册 12 字节；unregister 不是 cudaFreeHost，不应把 caller 原分配一并释放。 [memory.cuh L274](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/utility/memory.cuh#L271-L280)

<a id="r16-swizzle-log"></a>

### 当前 CTA 的 tile offset 是从哪里来的

固定 GemmPipelined 先令 swizzle_log_tile=ThreadblockSwizzle().get_log_tile(grid_tiled_shape)，再将它传给 threadblock_swizzle.get_tile_offset；核映射还要保留实际 swizzle 类型与 grid_tiled_shape。 改变 grid 的 tiled shape 后复用另一次的 log_tile，不能据旧 caller 证明当前 CTA 仍对应同一 M/N tile。 [gemm_pipelined.h L75](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/gemm_pipelined.h#L72-L81) · [gemm_pipelined.h L75](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/gemm/kernel/gemm_pipelined.h#L72-L81)

<a id="r16-waiting-streams"></a>

### stream.wait()/sync() 的测试用了什么完成标记

源测试用 host callback 延迟后设置 atomic_flag。wait()/sync() 前后的检查分开。另一份 smoke 用例用不同的 waiter、waitee 和 atomic_ref 控制推进：在释放阻塞前原子值仍不同于 42，waiter 也未完成，随后宿主 store(80) 使测试继续。 回调中的 1,000 ms 是人为延迟；不能把它直接解释为 GPU kernel 的耗时。 [stream_smoke.cu L57](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/ccclrt/stream/stream_smoke.cu#L54-L63) · [stream_ref.sync.pass.cpp L25](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/stream_ref/stream_ref.sync.pass.cpp#L22-L31) · [stream_ref.wait.pass.cpp L27](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/stream_ref/stream_ref.wait.pass.cpp#L24-L33)

<a id="r16-rt-driver-handle"></a>

### runtime 创建的 stream 怎么与 Driver 包装配对

固定用例以 cudaStreamCreate 得到 handle，再分别用 Runtime 销毁或通过 driver::__streamDestroyNoThrow 包装销毁；成功/失败以各自 API 状态核。ensure_current_context 用 Runtime 取得 ordinal，又以 Driver 检查活动 context 与栈，证明所测调用前后的上下文条件。 stream handle、device ordinal 与 CUcontext 并非同一个身份。两个不同 ordinal 或另一线程的 context stack 需各自检查。 [driver_api.c2h.cu L24](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/ccclrt/utility/driver_api.c2h.cu#L21-L30) · [ensure_current_context.c2h.cu L24](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/ccclrt/utility/ensure_current_context.c2h.cu#L21-L30)

<a id="r16-hierarchy-level"></a>

### 任意两个层级都能作为原生可达的上、下层吗

固定 trait 以 FromLevel、ToLevel 的有序对计算。该测试明示 thread→thread 与 thread→warp 为假，thread→block 与 thread→cluster 为真。对其他方向按各自原断言核。 反转一对层级会改变方向；不要由“同属某 CTA”推导该 trait 对所有层级均为真。 [is_natively_reachable_hierarchy_level_v.compile.pass.cpp L19](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/hierarchy/traits/is_natively_reachable_hierarchy_level_v.compile.pass.cpp#L16-L25)

<a id="r16-pipeline-cta"></a>

### producer/consumer 测试怎样确定 group 和共享状态

源测试用 PipelineScope/Stages 构造 shared pipeline state，然后取 cooperative_groups::this_thread_block()，由 thread_rank()==0 分配并初始化源，再按实际生产/消费角色同步。 this_thread_block() 标识当前 CTA，单个 lane 完成初始化不自动建立跨 CTA 的可见性。 [pipeline_memcpy_async_producer_consumer.pass.cpp L66](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/pipeline/pipeline_memcpy_async_producer_consumer.pass.cpp#L63-L72)

<a id="arch-case-8e4162e99126"></a>

### 归约的 roofline 如何选字节、FLOP 和峰值？

算术强度=有效 FLOP/实际或明确定义的模型字节。以 H100 3.35×10¹² B/s 为分母，989.4×10¹²/3.35×10¹²≈295.3，1978.9/3.35≈590.7 FLOP/B；只有峰值的 dtype、dense/sparse 与算子实际运算一致，这两个数才是合适交点。scalar FP32 与 Tensor Core 峰值不可仅因累加为 FP32 就混用。NCU 的 dram__bytes_read.sum、dram__bytes_write.sum 与相同 kernel 时长给 DRAM 测量，模型最少一读一写则给有效吞吐。 若把 16K 与 131K 取作 16,384、131,072，最低 16 GiB / (3.35×10¹² B/s)=5.128 ms；作者把“16 GB”按十进制代入才得 4.78 ms。这两个算法不能混写。

[旧章 hierarchical-reduction-memory-bound L3–71](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/hierarchical-reduction-memory-bound.md?plain=1#L3-L71)

<a id="arch-case-a3d472e8c52c"></a>

### QuACK 实测 3.01 TB/s 与 5.32 ms 的教学脚本能算出同一值吗？

固定 QuACK 原作者的 H100 HBM3、batch=16K、reduction=131K 的 FP32 softmax NCU 报告给实际 DRAM 3.01 TB/s。旧章另表给 torch.compile 约 1.89，原作者又以多一次 GMEM 读解释约 2.0 对 3.0 TB/s 的模型有效吞吐，不能视为同一条 DRAM counter。按 3.35 TB/s 分别约 89.9%、56.4%；N=65K Liger 的约 2.0 和 QuACK 约 3.0 是另一行。旧脚本实际写 16384×131072×4 B，输入和输出各 8 GiB，全 17,179,869,184 B / 5.32 ms≈3.229 TB/s（约 96.4%），不能把注释中 3.01 当这组输入的计算结果。多一遍等量输入读取使 1R+1W→2R+1W，理想有效吞吐是原来的 2/3；额外读写与 cache 命中须依各自路径。见同卡原件与两页表的具体比较。 QuACK 正文中的 N=131K softmax 指标仍按作者原窗口登记。[H100 原始观测和来源](../../microbench/nvidia/H100/memory.md#v-457e61d15d7e)

[旧章 hierarchical-reduction-memory-bound L86–564](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/hierarchical-reduction-memory-bound.md?plain=1#L86-L564) · [固定源码 2025-07-10-membound-sol.md L431](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L431-L439)

<a id="arch-case-90e2e2324910"></a>

### 线程私有、warp 与 CTA 归约各需要交接多少值？

先让每线程对自身的多个元素求局部结果；warp 用对有效 lane 的 shuffle 和 combine，可覆盖 32 lane 的五级树。最后按每个 warp 一项写 shared，CTA 同步后由一个 warp 汇总，非整 warp 或非 2 的幂时 mask 与越界中性值必须配对。128 bit 访问相当于 4 个 FP32 或 8 个 BF16，需要对齐和合法尾部；不满足时应分开处理。原例每 shuffle 步约 5 cycles、CTA barrier 约 20 cycles 是估计，缺该指令链计时。

[旧章 hierarchical-reduction-memory-bound L113–298](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/hierarchical-reduction-memory-bound.md?plain=1#L113-L298)

<a id="arch-case-75c90dad33d6"></a>

### 何时 cluster DSMEM 比再次读取 GMEM 更合算？

同 cluster 的 CTA 各做局部归约，先建立/同步远端 shared，再用映射地址读写局部统计，所有 peer 结束后方能退出或复用。每层传摘要而非搬运整行；softmax 摘要至少包括 max 和 sum。旧示例以 cluster_n=16、每分区 16K BF16 解释 256K 行，实际可用 cluster 上限、寄存器、shared 和 occupancy 都要查询。DSMEM 30–50 ns、GMEM 约 400 ns 和 N≥65K 的收益仅属作者模型/图表。LDL 显示 local load，确认 spill 还需编译器/局部数组与动态访存证据。

[旧章 hierarchical-reduction-memory-bound L302–585](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/hierarchical-reduction-memory-bound.md?plain=1#L302-L585)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 &#91;%0&#93;, %1, &#91;%2&#93;</code> | 向指定地址空间写所列标量或向量。 | [L310](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/hierarchical-reduction-memory-bound.md?plain=1#L310-L315) |

</details>

<a id="arch-case-5acd52f3c4a6"></a>

### online softmax 怎样合并两个局部极大值？

对 (m_a,s_a)、(m_b,s_b)，m=max(m_a,m_b)，s=s_a·exp(m_a−m)+s_b·exp(m_b−m)。全 masked 输入要防 −∞−(−∞)。可用两个 FP32 的 bit pattern 封装成 64-bit 传递，但打包不改变计算精度。RMSNorm 则累积 sum(x²) 与计数，归并后计算 rsqrt(mean+epsilon)；若数据未保留，最终逐元素输出仍需重读。训练要保存的中间量、行宽、数据能否驻留决定 online、两遍或 cluster 路径。

[旧章 hierarchical-reduction-memory-bound L425–477](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/hierarchical-reduction-memory-bound.md?plain=1#L425-L477)

<a id="pytorch-observation-levels"></a>

## NVTX、PyTorch Profiler、Nsight Systems 和 NCU 分别观察什么？

NVTX 标出 CPU 线程/训练阶段与范围；算子 profiler 记录 CPU 与 GPU 活动，可选 shapes、内存、堆栈。Nsight Systems 追 host、stream、复制与通信的时间线，NCU 针对一个 kernel action 的硬件计数。profiling 关闭时标记成本、打开时额外采样/回放开销依配置，不能由某个采样占比推出墙钟热点。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/pytorch-performance-profiling-tuning.md?plain=1#L1-L57)

<a id="pytorch-observation-torch-profiler"></a>

## 如何从 PyTorch 的 scheduled profile 找到实际 CUDA 热段？

安排 wait/warmup/active 及 repeat 窗，按 trainer.step 推进；对照 key_averages、时间线 trace、record_shapes、profile_memory 与 stack 选项。self CPU、总 CPU、设备活动和调用次数分开，异步 launch 的 CPU 耗时不是 kernel duration。联合 CPU 栈/系统 trace 可定位 DataLoader、Python、同步或不同 stream 间的 gap，单机 perf/PMU 的 fabric 计数不能取代 SM、Tensor 或 warp 计数。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/pytorch-performance-profiling-tuning.md?plain=1#L58-L174)

<a id="pytorch-observation-compile"></a>

## torch.compile 的提升取决于哪种工作与何种基线？

Dynamo 捕图、AOTAutograd 和 Inductor 编译/融合各有不同开销。固定 eager 与 compiled 的真实输入、模式、动态图形和 graph break；首次编译与稳态单独计量。旧 MoE 例 248→173 ms/iter 约少 30.2% 时延，不能把它当成 dense GEMM 的收益。存在动态形状、自定义 op 或重编译时应分开验证，精度和梯度合同留原。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/pytorch-performance-profiling-tuning.md?plain=1#L175-L233)

<a id="pytorch-observation-streams-graphs"></a>

## 跨流等待与 CUDA Graph 复用怎样保持原输出？

同 stream 内有序，跨流 producer/consumer 用 event 或显式等待；分配的有效期与 record_stream、引用存活或等价同步配对。图捕获需管理静态输入/输出地址、预热和 capture stream，重放时改变内容、保留地址。用不同输入或哨兵验证真实执行，避免陈旧输出使时间虚低。小 kernel 多次提交最可能受益，CPU 时间、GPU 活动及 graph wall 分开。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/pytorch-performance-profiling-tuning.md?plain=1#L234-L334)

<a id="pytorch-observation-memory-input"></a>

## 峰值显存、allocator 碎片、checkpoint 与输入加载如何定位？

区别 allocated/reserved、活张量及不可重用碎片，记录同形状分配/释放与快照；empty_cache 不会释放仍被引用的张量。activation checkpoint 用反向重算换较少保存值，offload 增 H2D/D2H；混合精度、FSDP shard 和预取改变活期。DataLoader worker/prefetch、pin_memory、持久 worker、存储格式/DALI 可影响饥饿，需与相同模型的 CPU→GPU 时间线对照。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/pytorch-performance-profiling-tuning.md?plain=1#L335-L422)

<a id="pytorch-observation-distributed"></a>

## 增大 DDP bucket 为什么可能同时改善和损伤性能？

把多梯度合并可降每消息启动成本，延后 bucket 准备又会减通信/计算重叠。旧例 25 MB→50 MB 是候选而非所有网卡、GPU 的默认最优。FSDP 按 block 包装、分片/下一块预取改变显存峰与重叠；TP/PP 的跨 rank 同步、NCCL collectives 与编译的局部算子分别计量，不把多个 rank 的重叠时长直接求和为 wall。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/pytorch-performance-profiling-tuning.md?plain=1#L423-L472)

<a id="pytorch-observation-regression"></a>

## 怎样报告训练迭代的回退与性能 CI？

保留同镜像/GPU/shape 的 A/A 噪声，再做 paired A/B，按 forward、backward、通信、优化器和输入分类。旧例“≥5% 连续三轮”和样例的前后向 81.3%、通信 16.7% 都属于其统计窗；互相重叠的事件不一定能组成互斥百分比。设回归门槛时还要保留编译热身、精度、内存和实际错误。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/pytorch-performance-profiling-tuning.md?plain=1#L473-L546)

<a id="project-reading-9e6fed87d7e8b"></a>

## 候选更快和当次正式验收分别看哪个记录？

原观测工具把已有 accepted commit、其完整 Evaluate、每个 shape 及 geomean 相连。coverage=0.9 表示十次调用九次有可用计时，不能作成功概率。例中 119.87 µs 的另一个通过 Evaluate 的候选虽小于已接受 123.45 µs，尚须其提交验收才能作为 winner。共享测量按原 record 去重，消费者没有本地 evaluate token 时记 null。捕获的 lineage liveness 以 captured_at 为准。README 的汇编加速声明另须形状、硬件、样本和基线。

[README.md L47](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/README.md?plain=1#L47) · [USAGE.en.md L180](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/observability/USAGE.en.md?plain=1#L180) · [light-latency-data-sources.md L145](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/observability/light-latency-data-sources.md?plain=1#L145) · [README.md L15](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/observability/README.md?plain=1#L15-L126) · [USAGE.md L25](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/observability/USAGE.md?plain=1#L25-L441)

<a id="project-reading-a7c4124d37fd8"></a>

## vector_add 样例的语义流量怎么从 dtype 和元素数复算？

公开输入为相同 dtype 的连续一维张量，逐元素一次加法。N 个宽 w 字节的元素需要逻辑读 2Nw，写 Nw，做 N 次加法。例如 N=1 的 FP32 是读 8 B、写 4 B，N=17 的 FP16 为读 68 B、写 34 B。metadata 的 shape 域与 roofline JSON 的语义值不是 NCU 的实测 DRAM traffic。

[agent_problem.json L1](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/skills/atrex-aka-light/examples/native-atrex-bench-vector-add/agent_problem.json#L1) · [metadata.json L1](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/skills/atrex-aka-light/examples/native-atrex-bench-vector-add/metadata.json#L1) · [roofline.json L1](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/skills/atrex-aka-light/examples/native-atrex-bench-vector-add/roofline.json#L1)

<a id="project-reading-a7f6e75da0bef"></a>

## Cutex 的 trace 时间是墙钟还是设备时钟？

事件以 64 位字记录，低 32 位为 clock 低位，高半字包 clock_hi 的 11 位、8 位 scope ID 和 1 位开始/结束标志。各 warp 的环形缓冲刷到 global，宿主解码 Chrome/Perfetto JSON。换算 tick 需要对应时钟，跨 SM 对时、回卷和环缓覆盖必须独立处理。

[README.md L100](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/cutez/trace/README.md?plain=1#L100-L101) · [README.md L37](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/README.md?plain=1#L37-L39)

<a id="project-reading-9671c9e85c8e9"></a>

## 哪些检查决定失败，哪些只约束调试输出？

FlashMLA/flash-attn/cuLA 分别核 CUTLASS 状态、CUDA 返回码或 FLASH_MLA_ASSERT；CHECK_CUDA_KERNEL_LAUNCH 用 cudaGetLastError 查询启动错误，不保证 kernel 已完成。ffpa 的张量检查比较实际 dtype 与四维尺寸，HALF2 是对原存储的重解释；_ffpa_attn_backward_cuda 保留旧签名，进入后无条件抛 RuntimeError，提示 triton/sdpa 后端。debug 宏可按 block、threadIdx.x==0、%32 或 %128 过滤打印；NamedBarrier 的编号须在所属 Fwd 枚举内解释，和打印选择无关。MaskMode 在 FlashMLA 源为 kNone=0、kCausal=1、kCustom=2。

[logging.cuh L20](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/csrc/cuffpa/logging.cuh#L20-L32) · [_ffpa_bwd.py L6](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cuda/_ffpa_bwd.py#L6) · [common.h L5](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/kerutils/include/kerutils/common/common.h#L5-L6) · [helper.h L39](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/sm100/prefill/dense/common/helper.h#L39-L71) · [mask.cuh L3](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/sm100/prefill/dense/common/mask.cuh#L3-L7) · [common.hpp L41](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/csrc/kda/sm90/utils/common.hpp#L41-L59) · [debug.hpp L36](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/csrc/kda/sm90/utils/debug.hpp#L36-L147) · [common.h L22](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/csrc/kerutils/include/kerutils/common/common.h#L22-L34) · [cuda_check.h L12](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/cuda_check.h#L12-L30) · [named_barrier.py L6](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/named_barrier.py#L6) · [named_barrier.py L7](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/utils/named_barrier.py#L7)

<a id="decide-operations"></a>

## 数据传给谁，何时发生可见的效果

先认出操作的真实接收者和作用域，再核对出现非缺省实参、地址空间或控制路径的调用。声明、提交和完成分别使用各自的返回值或事件。

### 通信端点、请求与连接

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-fd021a245ce9"></a><code>click.option</code> | <code>click.option('--format', default='text', type=str, help='Output of the nixl command &#91;text, json, csv&#93; (default: text)')(func) → func</code> |
| <a id="decision-c044a0a910df"></a><code>command.on_observation</code> | <code>command.on_observation(decorate(result)) → command.on_observation is not None → RemoteExecutor._run.observed</code> |
| <a id="decision-05afbbbe6292"></a><code>local_tensor_recv_count</code> | <code>None → local_tensor_recv_count</code> |

固定源码示例。[ep_test.py L384](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/ep_test.py#L384) · [args.py L61-L66](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/benchmark/kvbench/commands/args.py#L61-L66)

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d331cea2ff8e"></a><code>A_SCALE_VALUE</code> | <code>0.01 → A_SCALE_VALUE</code> |
| <a id="decision-d37b92087624"></a><code>TOKEN_SCALE_FACTOR</code> | <code>25 → TOKEN_SCALE_FACTOR</code> |
| <a id="decision-690689a43cc7"></a><code>Tensor</code> | <code>Tensor(&#91;'batch_dim', 'cp_size', 'head_dim'&#93;, dtype_from='partial_o') → decode_cp_a2a_alltoall_trace</code> <br> <code>Tensor(&#91;'batch_dim', 'cp_size', 'stats_dim'&#93;, dtype_from='softmax_stats') → decode_cp_a2a_alltoall_trace</code> <br> <code>Tensor(&#91;'batch_size', 'dim'&#93;, dtype_from='x') → selective_state_update_trace</code> <br> <code>Tensor(&#91;'batch_size', 'max_pages_per_seq'&#93;, dtype='int32') → top_k_page_table_transform_trace</code> |
| <a id="decision-dfb2c64dd586"></a><code>Tensor</code> | <code>Tensor(&#91;'batch_size', 'vocab_size'&#93;, dtype_from='logits') → 〈x〉；x 取 softmax_trace、top_k_mask_logits_trace</code> <br> <code>Tensor(&#91;'batch_size', 'vocab_size'&#93;, dtype_from='probs') → top_k_renorm_probs_trace</code> <br> <code>Tensor(&#91;'batch_size', 'vocab_size'&#93;, dtype_from='probs') → top_p_renorm_probs_trace</code> <br> <code>Tensor(&#91;'batch_size', '〈x〉'&#93;, dtype='int32') → chain_speculative_sampling_trace；x 取 num_speculative、num_speculative_plus_1</code> |
| <a id="decision-ab17294ddad4"></a><code>Tensor</code> | <code>Tensor(&#91;'batch_size'&#93;, dtype='int32') → 〈x〉；x 取 min_p_sampling_trace、sampling_from_logits_trace、sampling_from_probs_trace、top_k_top_p_sampling_from_logits_trace</code> <br> <code>Tensor(&#91;'batch_size'&#93;, dtype='int64', description='Sampled token indices') → 〈x〉；x 取 top_k_sampling_trace、top_k_top_p_sampling_trace、top_p_sampling_trace</code> <br> <code>Tensor(&#91;'cp_size', 'ws_elems_per_rank'&#93;, dtype='int64') → decode_cp_a2a_alltoall_trace</code> |
| <a id="decision-28b3d3460fe4"></a><code>Tensor</code> | <code>Tensor(&#91;'num_indices'&#93;, dtype='int32', optional=True) → 〈x〉；x 取 min_p_sampling_trace、sampling_from_logits_trace、sampling_from_probs_trace、top_k_top_p_sampling_from_logits_trace</code> <br> <code>Tensor(&#91;'num_rows', 'k'&#93;, dtype='int32') → top_k_page_table_transform_trace</code> <br> <code>Tensor(&#91;'num_rows', 'k'&#93;, dtype='int32') → top_k_ragged_transform_trace</code> <br> <code>Tensor(&#91;'num_rows'&#93;, dtype='int32') → top_k_page_table_transform_trace</code> <br> <code>Tensor(&#91;'num_rows'&#93;, dtype='int32') → top_k_ragged_transform_trace</code> |
| <a id="decision-5898257b7578"></a><code>Tensor</code> | <code>Tensor(&#91;'num_rows'&#93;, dtype='int32', optional=True) → top_k_page_table_transform_trace</code> <br> <code>Tensor(&#91;'num_tokens', 'hidden_dim'&#93;, dtype_from='input', description='Main output; semantics depend on pattern.') → allreduce_fusion_trace</code> <br> <code>Tensor(&#91;'num_tokens', 'topk'&#93;, dtype='int32') → fused_topk_deepseek_trace</code> <br> <code>Tensor(&#91;'num_tokens', 'topk'&#93;, dtype='int32', description='In-place output.') → fused_topk_deepseek_trace</code> |
| <a id="decision-093b1ddc72f1"></a><code>Tensor</code> | <code>Tensor(&#91;'num_tokens', 'topk'&#93;, dtype_from='scores') → fused_topk_deepseek_trace</code> <br> <code>Tensor(&#91;'seq_len', 'num_heads', 'head_dim'&#93;, dtype_from='v') → merge_states_trace</code> <br> <code>Tensor(&#91;'seq_len', 'num_heads', 'head_dim'&#93;, dtype_from='v', description='Updated v (in-place).') → merge_state_in_place_trace</code> <br> <code>Tensor(&#91;'seq_len', 'num_heads', 'head_dim'&#93;, dtype_from='v_a') → merge_state_trace</code> <br> <code>Tensor(&#91;'seq_len', 'num_heads'&#93;, dtype='float32') → merge_state_trace</code> |
| <a id="decision-c240dbe08dc2"></a><code>Tensor</code> | <code>Tensor(&#91;'seq_len', 'num_heads'&#93;, dtype='float32') → merge_states_trace</code> <br> <code>Tensor(&#91;'seq_len', 'num_heads'&#93;, dtype='float32', description='Logsumexp (base-2) (updated in-place).') → merge_state_in_place_trace</code> <br> <code>Tensor(&#91;'seq_len', 'num_heads'&#93;, dtype='float32', description='Logsumexp (base-2) from KV segment 〈x〉') → merge_state_trace；x 取 A.、B.</code> <br> <code>Tensor(&#91;'seq_len', 'num_heads'&#93;, dtype='float32', description='Other logsumexp (base-2) to merge in.') → merge_state_in_place_trace</code> |
| <a id="decision-dfdd935dc555"></a><code>Tensor</code> | <code>Tensor(&#91;'seq_len', 'num_heads'&#93;, dtype='float32', description='Updated s (in-place).') → merge_state_in_place_trace</code> <br> <code>Tensor(&#91;'seq_len', 'num_states', 'num_heads'&#93;, dtype='float32', description='Logsumexp (base-2) values from all KV segments.') → merge_states_trace</code> |
| <a id="decision-8e38e0a72e0d"></a><code>WEIGHT_SCALE_FACTOR</code> | <code>26 → WEIGHT_SCALE_FACTOR</code> |
| <a id="decision-cdf7805d39f0"></a><code>_np.ndarray</code> | <code>_np.ndarray((1,), dtype=_nccl_bindings.unique_id_dtype, buffer=self._internal).view(_np.recarray) → 返回调用者</code> |
| <a id="decision-833be9d59355"></a><code>_sglang_scaled_fp8_quant</code> | <code>None → 捕获 ImportError → _sglang_scaled_fp8_quant</code> |
| <a id="decision-ade0f5dae2d5"></a><code>args.scale</code> | <code>args.K ** (-0.5) → args.scale is None → args.scale</code> |
| <a id="decision-2833333cc2a2"></a><code>boxes.cuda</code> | <code>boxes.cuda().float() → nboxes ∈ Nboxes → boxes</code> <br> <code>boxes.cuda().float().contiguous() → nboxes ∈ Nboxes → boxes</code> |
| <a id="decision-9513441771ef"></a><code>bytes_per_element</code> | <code>bits_per_elements // 8 → bytes_per_element</code> |
| <a id="decision-ad9aa6330195"></a><code>copy_if</code> | <code>copy_if(scale_copy_a, thr_tile_pSFA, filter_zeros(tSFAgSFA(_,_,_,*k_tile_iter)), filter_zeros(tSFAsSFA(_,_,_,mainloop_sf_pipe_producer_state.index())))；copy_if(scale_copy_b, thr_tile_pSFB, filter_zeros(tSFBgSFB(_,_,_,*k_tile_iter)), filter_zeros(tSFBsSFB(_,_,_,mainloop_sf_pipe_producer_state.index()))) → cutlass::gemm::collective::load_sf</code> |
| <a id="decision-ff10e61c8afe"></a><code>copy_if</code> | <code>copy_if(scale_copy_a, thr_tile_pSFA, tSFAgSFA_k_compact(_,_,_,*k_tile_iter), tSFAsSFA_compact(_,_,_,mainloop_sf_pipe_producer_state.index()))；copy_if(scale_copy_b, thr_tile_pSFB, tSFBgSFB_k_compact(_,_,_,*k_tile_iter), tSFBsSFB_compact(_,_,_,mainloop_sf_pipe_producer_state.index())) → MmaParams::AccumTransformParams::load_sf</code> |
| <a id="decision-d4612d305861"></a><code>cuTensorMapEncodeTiled</code> | <code>cuTensorMapEncodeTiled(&amp;tensorMap, dataType, 2, const_cast&lt;void*&gt;(addr), globalDims, globalStrides, boxDims, elemStrides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) → makeTensorMapForQ</code> |
| <a id="decision-f3c0caef88d5"></a><code>cuTensorMapEncodeTiled</code> | <code>cuTensorMapEncodeTiled(&amp;tensorMap, dataType, 4, const_cast&lt;void*&gt;(addr), globalDims, globalStrides, boxDims, elemStrides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) → makeTensorMapForContiguousKVCache；makeTensorMapForPagedKVCache</code> |
| <a id="decision-833dd7a57ea2"></a><code>cute::copy_if</code> | <code>cute::copy_if(CopyAtomG2R{}, pred_fn, tGR_gD(_, _, _, red_m, red_n), tGR_rD)；cute::copy_if(CopyAtomR2G{}, pred_fn, tGR_rD, tRG_gD(_, _, _, red_m, red_n))；cute::copy_if(CopyAtomG2R{}, pred_fn, tGR_gD0(_, _, _, red_m, red_n), tGR_rD0_mn)；cute::copy_if(CopyAtomG2R{}, pred_fn, tGR_gD(_, _, _, red_m, red_n), tGR_rD1_mn)；cute::copy_if(CopyAtomG2R{}, pred_fn, tGR_rD0_mn, tRG_gD(_, _, _, red_m, red_n)) → cutlass::communication::collective::CollectiveAllReduceMulticastWarpSpecialized::allreduce_in_switch；cutlass::communication::collective::CollectiveAllReduceMulticastWarpSpecialized::allreduce_in_sm；step &lt; params_ptr-&gt;world_size → cutlass::communication::collective::CollectiveAllReduceMulticastWarpSpecialized::allreduce_in_sm</code> |
| <a id="decision-43b9931339b4"></a><code>cute::flat_divide</code> | <code>cute::flat_divide(gdQaccum_, Int&lt;kBlockM * kHeadDim / NumMmaWarpGroups&gt;{}) → gdQaccum</code> |
| <a id="decision-a063289365e9"></a><code>do_bench_cudagraph</code> | <code>do_bench_cudagraph(kernel_call, rep=rep if rep is not None else 100, quantiles=quantiles) → warmup is not None or rep is not None or use_cuda_graph ∧ use_cuda_graph → self._do_bench</code> |
| <a id="decision-3112cbdc4620"></a><code>dtype</code> | <code>_dtype_str(ref_t.dtype) if ref_t is not None else 'unknown' → (json_key, descriptor) ∈ template.outputs.items() ∧ ¬(isinstance(descriptor, Scalar)) ∧ descriptor.dtype_from is not None → dtype</code> |
| <a id="decision-d6300cc5310e"></a><code>elem_less</code> | <code>elem_less(tCcD(i), make_coord(get&lt;0&gt;(residue_mnk), get&lt;1&gt;(residue_mnk))) → (elem_less(tCcD(i), make_coord(get&lt;0&gt;(residue_mnk), get&lt;1&gt;(residue_mnk)))) → cutlass::epilogue::collective::EpilogueTensorBroadcast::operator</code> <br> <code>elem_less(tSFAIdentSFA_compact(i), shape(filter_zeros(layout_SFA)))；elem_less(tSFBIdentSFB_compact(i), shape(filter_zeros(layout_SFB))) → MmaParams::AccumTransformParams::load_sf</code> |
| <a id="decision-cf9116d76a70"></a><code>flag_input_dtype</code> | <code>&#91;'-DINPUT_FP16=1', '-DDTYPE=__half'&#93; → input_dtype == torch.float16 → flag_input_dtype</code> |
| <a id="decision-302741a55c40"></a><code>flashinfer.attention.gen_batch_attention_module</code> | <code>flashinfer.attention.gen_batch_attention_module(q_dtype, kv_dtype, q_dtype, torch.int32, head_dim, head_dim, 0, use_logits_soft_cap, False) → (q_dtype, kv_dtype, head_dim, use_logits_soft_cap) ∈ itertools.product(q_dtypes, kv_dtypes, head_dims, use_logits_soft_cap_options) → gen_persistent_batch_attention_modules</code> |
| <a id="decision-c550bab7caa6"></a><code>flashinfer.decode.gen_batch_decode_module</code> | <code>flashinfer.decode.gen_batch_decode_module(q_dtype, kv_dtype, q_dtype, torch.int32, head_dim, head_dim, pos_encoding_mode, use_sliding_window, use_logits_soft_cap) → (q_dtype, kv_dtype, head_dim, pos_encoding_mode, use_sliding_window, use_logits_soft_cap) ∈ itertools.product(q_dtypes, kv_dtypes, head_dims, pos_encoding_modes, use_sliding_window_options, use_logits_soft_cap_options) → gen_decode_attention_modules</code> |
| <a id="decision-ff54f092384b"></a><code>flashinfer.prefill.gen_batch_prefill_module</code> | <code>flashinfer.prefill.gen_batch_prefill_module('fa2', q_dtype, kv_dtype, q_dtype, torch.int32, head_dim, head_dim, pos_encoding_mode, use_sliding_window, use_logits_soft_cap, use_fp16_qk_reduction) → (q_dtype, kv_dtype, head_dim, pos_encoding_mode, use_sliding_window, use_logits_soft_cap, use_fp16_qk_reduction) ∈ itertools.product(q_dtypes, kv_dtypes, head_dims, pos_encoding_modes, use_sliding_window_options, use_logits_soft_cap_options, use_fp16_qk_reduction_options) → gen_prefill_attention_modules</code> |
| <a id="decision-613d46307af6"></a><code>flashinfer.prefill.gen_single_prefill_module</code> | <code>flashinfer.prefill.gen_single_prefill_module('fa2', q_dtype, kv_dtype, q_dtype, head_dim, head_dim, pos_encoding_mode, use_sliding_window, use_logits_soft_cap, use_fp16_qk_reduction) → (q_dtype, kv_dtype, head_dim, pos_encoding_mode, use_sliding_window, use_logits_soft_cap, use_fp16_qk_reduction) ∈ itertools.product(q_dtypes, kv_dtypes, head_dims, pos_encoding_modes, use_sliding_window_options, use_logits_soft_cap_options, use_fp16_qk_reduction_options) → gen_prefill_attention_modules</code> |
| <a id="decision-568688261a67"></a><code>flat_divide</code> | <code>flat_divide(tAcc, EpilogueTile{})；flat_divide(accumulators(make_coord(_,_),_0{},_0{}, _), EpilogueTile{}) → tAcc_epi；tBulkAcc_epi</code> <br> <code>flat_divide(tAcc, EpilogueTile{})；flat_divide(accumulators(make_coord(_,_),_0{},_0{},_), EpilogueTile{}) → tAcc_epi；tBulkAcc_epi</code> |
| <a id="decision-bb65ce1feb0b"></a><code>input_tensors</code> | <code>{'arg_0': torch.randn(32, 128, dtype=torch.float16), 'arg_1': torch.randn(128, 8, 128, dtype=torch.float16)} → input_tensors</code> |
| <a id="decision-6bdc53771d5a"></a><code>kARResidualRMSNormOutPerTokenGroupFP8PackedQuant</code> | <code>9 → kARResidualRMSNormOutPerTokenGroupFP8PackedQuant</code> |
| <a id="decision-437382cec49e"></a><code>kARResidualRMSNormPerTokenGroupFP8PackedQuant</code> | <code>8 → kARResidualRMSNormPerTokenGroupFP8PackedQuant</code> |
| <a id="decision-5a8110fd3f1d"></a><code>kernel&#91;'duration_us'&#93;</code> | <code>duration&#91;'value'&#93; * scale → kernel ∈ parsed.values() ∧ scale is not None and type(duration.get('value')) in (int, float) → kernel&#91;'duration_us'&#93;</code> |
| <a id="decision-a9950928a4db"></a><code>latency_values</code> | <code>&#91;float(value) for value in latencies.values() if type(value) in {int, float} and math.isfinite(float(value)) and (float(value) &gt; 0)&#93; if isinstance(latencies, dict) else &#91;&#93; → (created_at, record_id) ∈ sorted(candidates, reverse=True) → latency_values</code> |
| <a id="decision-7aae2a84ff9b"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(make_shape(size&lt;0&gt;(gO), size&lt;1&gt;(gO)))；make_identity_tensor(make_shape(size&lt;0&gt;(sQ), size&lt;1&gt;(sQ)))；make_identity_tensor(make_shape(size&lt;0&gt;(sK), size&lt;1&gt;(sK)))；make_identity_tensor(Shape&lt;Int&lt;kBlockM&gt;, Int&lt;kHeadDim&gt;&gt;{})；make_identity_tensor(make_shape(size&lt;0&gt;(sO), size&lt;1&gt;(sO)))；make_identity_tensor(make_shape(size&lt;0&gt;(gOaccum), size&lt;1&gt;(gOaccum)))；make_identity_tensor(make_shape(size&lt;0&gt;(sOaccum), size&lt;1&gt;(sOaccum))) → ((Is_causal &#124;&#124; Is_local &#124;&#124; !Is_even_MN) &amp;&amp; n_block_max &lt;= n_block_min) → cO；cQ；cKV；caccO；cO；(n_block_min &gt;= n_block_max) → cO；cOaccum</code> |
| <a id="decision-4e0ea41a3d39"></a><code>metadata&#91;'tensor_details'&#93;&#91;key&#93;</code> | <code>{'shape': list(tensor.shape), 'dtype': str(tensor.dtype), 'stride': list(tensor.stride()), 'device': str(tensor.device)} → (key, tensor) ∈ input_tensors.items() → metadata&#91;'tensor_details'&#93;&#91;key&#93;</code> <br> <code>{'shape': list(tensor.shape), 'dtype': str(tensor.dtype), 'stride': list(tensor.stride()), 'device': str(tensor.device)} → metadata is not None ∧ (key, tensor) ∈ output_tensors.items() → metadata&#91;'tensor_details'&#93;&#91;key&#93;</code> |
| <a id="decision-1116ebe8d0a9"></a><code>mismatch_pct</code> | <code>mismatch_pct &gt; max_mismatch_pct → (ref, actual) ∈ zip(refs, actuals, strict=True) ∧ ref_is_float or actual_is_float → 决定真/假分支</code> <br> <code>mismatch_pct &gt; max_mismatch_pct → (ref, actual) ∈ zip(refs, actuals, strict=True) ∧ ¬(ref_is_float or actual_is_float) → 决定真/假分支</code> |
| <a id="decision-61f296647f2a"></a><code>numerical_metrics&#91;metric&#93;</code> | <code>None → shape_id ∈ shape_ids ∧ case ∈ cases if isinstance(cases, list) else &#91;&#93; ∧ output ∈ outputs ∧ metric ∈ ('relative_l2', 'max_row_relative_l2', 'max_elementwise_abs_diff', 'max_elementwise_rel_diff') ∧ metric in output ∧ value is None → numerical_metrics&#91;metric&#93;</code> |
| <a id="decision-8da9a8125db3"></a><code>out_hdl.get_remote_tensor</code> | <code>out_hdl.get_remote_tensor(peer, out.shape, out.dtype) → shift ∈ range(1, world_size) ∧ Configs.TRANSFER == 'CE' → peer_out</code> |
| <a id="decision-5bcaef08c796"></a><code>output_tensor</code> | <code>output if output is not None else torch.empty_like(input, dtype=torch.float8_e4m3fn, device=input.device) → output_tensor</code> |
| <a id="decision-0fb2a4a639d7"></a><code>return</code> | <code>{'name': f'{name}_v0_pytorch', 'definition': defn&#91;'name'&#93;, 'author': 'atrex-aka', 'description': f'V0 baseline (DPS PyTorch wrapper around the reference); target framework: {framework}', 'spec': {'languages': &#91;'pytorch'&#93;, 'target_hardware': hw, 'entry_point': 'kernel.py::run', 'dependencies': &#91;'torch'&#93;, 'destination_passing_style': True}, 'sources': &#91;{'path': 'kernel.py'}&#93;} → 返回调用者</code> |
| <a id="decision-859352c29ecf"></a><code>rms_gamma.to</code> | <code>rms_gamma.to(torch.float32) → pattern == 1 → normed</code> |
| <a id="decision-814f87fa8c55"></a><code>scale</code> | <code>1 → ks ∈ cutlass.range_constexpr(K // 16) → scale</code> <br> <code>1 → scale</code> <br> <code>1024 ** 2 → ¬(s.endswith('kib')) ∧ ¬(s.endswith('kb') or s.endswith('k')) ∧ s.endswith('mib') → scale</code> <br> <code>1024 ** 2 → ¬(s.endswith('kib')) ∧ ¬(s.endswith('kb') or s.endswith('k')) ∧ ¬(s.endswith('mib')) ∧ s.endswith('mb') or s.endswith('m') → scale</code> <br> <code>1024 ** 3 → ¬(s.endswith('kib')) ∧ ¬(s.endswith('kb') or s.endswith('k')) ∧ ¬(s.endswith('mib')) ∧ ¬(s.endswith('mb') or s.endswith('m')) ∧ s.endswith('gib') → scale</code> |
| <a id="decision-cce3d26ee5d2"></a><code>scale</code> | <code>1024 → s.endswith('kib') → scale</code> <br> <code>1024 → ¬(s.endswith('kib')) ∧ s.endswith('kb') or s.endswith('k') → scale</code> |
| <a id="decision-5e1a3da653e4"></a><code>scale_val</code> | <code>1.0 / 448.0 / 6.0 → scale_val</code> |
| <a id="decision-b24377c3030d"></a><code>scores.cuda</code> | <code>scores.cuda().float() → nboxes ∈ Nboxes → scores</code> <br> <code>scores.cuda().float().contiguous() → nboxes ∈ Nboxes → scores</code> |
| <a id="decision-30cc7d847a9e"></a><code>self._tensors</code> | <code>(a_half, a1s, a2s, w1_fp8, w2_fp8, w1_scale, w2_scale, topk_ids, topk_w, score, sorted_token_ids, expert_ids, num_tokens_post_padded, inter1, inter2, inter3, out) → self._tensors</code> <br> <code>(a_half, a_scale, a2_scale, w1_fp8, w2_fp8, w1_scale, w2_scale, topk_ids, topk_w, score, qc) → self._tensors</code> <br> <code>(a_half, a_scale, a2_scale, w1_fp8, w2_fp8, w1_scale, w2_scale, topk_ids, topk_w, score, qc, ab_strides1, ab_strides2, c_strides1, c_strides2, extra_keepalive) → self._tensors</code> |
| <a id="decision-06be402b893d"></a><code>self._tensors</code> | <code>(a_half, a_scale, w1_fp8, w2_fp8, w1_scale, w2_scale, gate_up_scale, down_scale, act_and_mul_scale, topk_ids, topk_w) → self._tensors</code> |
| <a id="decision-c3ecb95aeb76"></a><code>sm_scale_d</code> | <code>1.0 / math.sqrt(head_dim) → sm_scale_d is None → sm_scale_d</code> |
| <a id="decision-66a309f05da9"></a><code>tensor.element_size</code> | <code>tensor.element_size() → __name__ == '__main__' ∧ args.mode == 'target' → tensor_size</code> |
| <a id="decision-d81100953ae7"></a><code>tensors_to_record</code> | <code>(x, topk_idx, packed_recv_x, packed_recv_x_scales, packed_recv_count, packed_recv_src_info, packed_recv_layout_range, cumulative_local_expert_recv_stats) → tensors_to_record</code> |
| <a id="decision-c220777c38ba"></a><code>torch.randn</code> | <code>torch.randn((K, N)).cuda().float().contiguous() → b</code> <br> <code>torch.randn((K, N)).cuda().half().contiguous() → b</code> <br> <code>torch.randn((M, K)).cuda().float().contiguous() → a</code> <br> <code>torch.randn((M, K)).cuda().half().contiguous() → a</code> <br> <code>torch.randn((M, K)).float().cuda().contiguous() → (M, N, K) ∈ MNKs → weight</code> <br> <code>torch.randn((M, K)).half().cuda() → (M, N, K) ∈ MNKs → weight_f16</code> <br> <code>torch.randn((M, K)).half().cuda().contiguous() → (M, N, K) ∈ MNKs → weight_f16</code> |
| <a id="decision-e2e82f04ddf3"></a><code>torch.randn</code> | <code>torch.randn((M, N)).cuda().float().contiguous() → c</code> <br> <code>torch.randn((M, N)).cuda().half().contiguous() → c</code> <br> <code>torch.randn((S, K)).cuda().float().contiguous() → (S, K) ∈ SKs → 〈x〉；x 取 a、b、x</code> |
| <a id="decision-732e2ff9f9c1"></a><code>torch.set_default_dtype</code> | <code>torch.set_default_dtype(torch.bfloat16) → worker</code> |
| <a id="decision-057a7857508f"></a><code>torch.softmax</code> | <code>torch.softmax(logits.float() / temperature, dim=-1) → run_refcheck and outputs → reference_output</code> <br> <code>torch.softmax(logits.to(torch.float32), dim=-1) → probs</code> <br> <code>torch.softmax(torch.randn(batch_size, num_speculative + 1, vocab_size, dtype=torch.float32, device=device), dim=-1) → target</code> <br> <code>torch.softmax(torch.randn(batch_size, num_speculative, vocab_size, dtype=torch.float32, device=device), dim=-1) → draft</code> <br> <code>torch.softmax(x, dim=-1).to(logits.dtype) → 返回调用者</code> |
| <a id="decision-fdb2bf731a78"></a><code>torch.tensor</code> | <code>torch.tensor(&#91;0, m1, total_m&#93;, device=device, dtype=torch.int32) → cu_seqlens_m</code> <br> <code>torch.tensor(&#91;float(100 + rank)&#93;, dtype=torch.float32, device=device) → send_data</code> <br> <code>torch.tensor(&#91;total_k&#93;, device='cpu', dtype=torch.int32) → seq_lens</code> <br> <code>torch.tensor(list(range(10)) * 1000, dtype=torch.int32) → a</code> <br> <code>torch.tensor(list(range(10)) * 1000, dtype=torch.int32).cuda() → a</code> <br> <code>torch.tensor(tuple(header), dtype=torch.uint8) → host&#91;:len(header)&#93;</code> |
| <a id="decision-99c80dc7f629"></a><code>torch.zeros</code> | <code>torch.zeros((N, K)).float().cuda().contiguous() → (M, N, K) ∈ MNKs → o</code> <br> <code>torch.zeros((N, K)).half().cuda() → (M, N, K) ∈ MNKs → o_f16</code> <br> <code>torch.zeros((N, K)).half().cuda().contiguous() → (M, N, K) ∈ MNKs → o_f16</code> |
| <a id="decision-d7faa94cc527"></a><code>torch.zeros_like</code> | <code>torch.zeros_like(a).cuda().float().contiguous() → (S, K) ∈ SKs → c</code> <br> <code>torch.zeros_like(x).cuda().float().contiguous() → (S, K) ∈ SKs → y</code> |
| <a id="decision-1e772987221d"></a><code>tuple</code> | <code>tuple(out.shape) != expected_shape → ¬(output_dtype_str in ('bf16', 'fp8')) ∧ output_dtype_str == 'nvfp4' → 决定真/假分支</code> <br> <code>tuple(out.shape) != tuple(input.shape) → output_dtype_str in ('bf16', 'fp8') → 决定真/假分支</code> |
| <a id="decision-d9e93b30ede7"></a><code>这里的实参/绑定只对其真实函数和分支负责。改变外部回调、上游输入或后端后需重走正常入口。</code> | <code>(128, 4096) → (quant_M, quant_K)</code> |

固定源码示例。[embedding.py L88](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/embedding/embedding.py#L88) · [embedding.py L89](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/embedding/embedding.py#L89)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-08639b342519"></a><code>AssertionError</code> | <code>AssertionError(f"sample reconcile failed: in_cubin {in_cubin} + out_of_cubin {agg&#91;'out_of_cubin'&#93;} != total {agg&#91;'samples'&#93;}") → in_cubin + agg&#91;'out_of_cubin'&#93; != agg&#91;'samples'&#93; → _assert_reconciles</code> <br> <code>AssertionError(f'attribution reconcile failed: attributed {attributed} + unattributed {unattributed} != in_cubin {in_cubin}') → attributed + unattributed != in_cubin → _assert_reconciles</code> |
| <a id="decision-a6e61195412e"></a><code>Tensor</code> | <code>Tensor(&#91;'num_experts'&#93;) → fused_topk_deepseek_trace</code> <br> <code>Tensor(&#91;'num_tokens', 'num_experts'&#93;) → fused_topk_deepseek_trace</code> <br> <code>Tensor(&#91;'num_tokens', 'topk'&#93;, description='In-place output.') → fused_topk_deepseek_trace</code> |
| <a id="decision-4d840ee0f9dd"></a><code>__ldg</code> | <code>__ldg((uintptr_t *)&amp;qps&#91;i&#93;-&gt;sq_db) → (!(code_opt &amp; DOCA_GPUNETIO_VERBS_GPU_CODE_OPT_SKIP_DB_RINGING)) ∧ i &lt; num_qps ∧ (old_prod_indices&#91;i&#93; &lt; prod_indices&#91;i&#93;) → doca_gpu_dev_verbs_submit_db_multi_qps_no_dbr</code> |
| <a id="decision-8bd5e82b2dd9"></a><code>_cudaGetErrorEnum</code> | <code>_cudaGetErrorEnum(result&#91;0&#93;) → result&#91;0&#93;.value → checkCudaErrors</code> |
| <a id="decision-68953f3c48aa"></a><code>attn_mask</code> | <code>attn_mask is not None and mask_grad_skip_reason is not None → 决定真/假分支</code> |
| <a id="decision-6020684e6801"></a><code>command</code> | <code>('python3', 'test_kernel.py') → not command and kind == 'run' and sol → command</code> <br> <code>('python3', 'test_kernel.py', '--version', args.version or 'v0', '--multi-seed', str(cases - 1), '--timed-runs', str(timed)) → ¬(not command and kind == 'run' and sol) ∧ not command and kind == 'run' → command</code> <br> <code>&#91;ncu, '--set', 'full', '--force-overwrite', '--launch-skip', str(args.launch_skip), '--launch-count', str(args.launch_count), '--kill', 'yes', '-o', str(report)&#93; → command</code> |
| <a id="decision-cb3211d759b2"></a><code>condition</code> | <code>torch.equal(src, dst) → __name__ == '__main__' → 断言检查</code> |
| <a id="decision-7d70f2a27d97"></a><code>cudart.cudaGetErrorName</code> | <code>cudart.cudaGetErrorName(error) → ¬(isinstance(error, driver.CUresult)) ∧ isinstance(error, runtime.cudaError_t) → 返回调用者</code> |
| <a id="decision-2ba5f1392eb0"></a><code>long_horizon_status</code> | <code>long_horizon_status is None and (not authoritative) and (not passed) and INFRA_RE.search(text_of(v)) → 决定真/假分支</code> |
| <a id="decision-d43b29fbdefb"></a><code>not</code> | <code>not self._live(capability) → result.transport_status == 'timed_out' → 决定真/假分支</code> |
| <a id="decision-a599183d98ee"></a><code>nvrtc.nvrtcGetErrorString</code> | <code>nvrtc.nvrtcGetErrorString(error) → ¬(isinstance(error, driver.CUresult)) ∧ ¬(isinstance(error, runtime.cudaError_t)) ∧ isinstance(error, nvrtc.nvrtcResult) → 返回调用者</code> |
| <a id="decision-ab9f369018bc"></a><code>pytest.mark.skip</code> | <code>pytest.mark.skip(reason='needs BUILD_NCCL_EP=1 / BUILD_NIXL_EP=1 install') → item ∈ items ∧ 'nvep' in item.keywords and (not nvep_built) → pytest_collection_modifyitems</code> |
| <a id="decision-4f602652abdf"></a><code>sampler</code> | <code>DistributedSampler(self.dataset_test, shuffle=False, drop_last=self.drop_last) if self.num_aug_repeats != 0 else None → sampler</code> |
| <a id="decision-edd78691d3c8"></a><code>snapshot_command_inputs</code> | <code>snapshot_command_inputs(runtime, tuple(selections), filesystem_access=None, max_file_bytes=None) → evaluator and evaluation_input.runtime_root is not None → (raw, skipped)</code> |
| <a id="decision-d328c40f7206"></a><code>summarize_episode</code> | <code>summarize_episode(episode=episode, version=int(active.get('memory_version', episode) or episode), status=status, accepted=False, control_tokens=max(0, int(tokens)), resume_count=max(0, int(resume_count)), invocations=invocations) → telemetry</code> |
| <a id="decision-5313b10ce969"></a><code>summary</code> | <code>{'status': status, 'reason': reason, 'expected_probes': count('expected_probes'), 'observed_probes': count('observed_probes'), 'failed_probes': count('failed_probes')} → summary</code> |
| <a id="decision-d55562403fb8"></a><code>summary.get</code> | <code>summary.get('reconciliation_status') → summary ∈ token_summaries → aggregate_attempt_tokens</code> |
| <a id="decision-5148db29af27"></a><code>testSoftmax</code> | <code>testSoftmax(args) → args.routine == 'softmax' → 返回调用者</code> |
| <a id="decision-3aa27a725cde"></a><code>tolerance_levels</code> | <code>&#91;0.001, 0.005, 0.01, 0.05, 0.1&#93; → tolerance_levels</code> |
| <a id="decision-ff5347da59eb"></a><code>torch.testing.assert_close</code> | <code>torch.testing.assert_close(out_captured, eager_out, rtol=0.001, atol=0.001) → main</code> <br> <code>torch.testing.assert_close(out_captured, eager_out, rtol=0.001, atol=0.001) → 函数入口</code> |
| <a id="decision-7d6110635d67"></a><code>这里的实参/绑定只对其真实函数和分支负责。改变外部回调、上游输入或后端后需重走正常入口。</code> | <code>(None, &#91;&#93;, &#91;&#93;) → (sample, errors, notes)</code> |

固定源码示例。[example_cuda_graph.py L134](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/example_cuda_graph.py#L134) · [racecheck_repro_1d_bulk.py L73](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/AI/racecheck_repro_1d_bulk.py#L73)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-40da338d1db4"></a><code>ARCH_TO_SM</code> | <code>{'ampere': 'sm_80', 'hopper': 'sm_90', 'blackwell': 'sm_100', 'blackwell-ultra': 'sm_103', 'blackwell-geforce': 'sm_120'} → ARCH_TO_SM</code> |
| <a id="decision-7fdeb4b392a7"></a><code>AssertionError</code> | <code>AssertionError(f'&#91;ERROR&#93; Backend {backend} mask mismatch') → run_refcheck and outputs ∧ (backend, output) ∈ outputs.items() ∧ not mask_match ∧ not args.allow_output_mismatch → testTopKMaskLogits</code> <br> <code>AssertionError(f'&#91;ERROR&#93; Backend {backend} output mismatch with {num_diff} elements') → run_refcheck and outputs ∧ (backend, output) ∈ outputs.items() ∧ not matches ∧ not args.allow_output_mismatch → testTopKPageTableTransform</code> |
| <a id="decision-f33b1664c453"></a><code>AssertionError</code> | <code>AssertionError(f'&#91;ERROR&#93; Backend {backend} output mismatch with {num_diff} elements') → run_refcheck and outputs ∧ (backend, output) ∈ outputs.items() ∧ num_diff &gt; 0 ∧ not args.allow_output_mismatch → testSoftmax</code> <br> <code>AssertionError(f'&#91;ERROR&#93; Backend {backend} output mismatch with {num_diff} elements') → run_refcheck and outputs ∧ (backend, output) ∈ outputs.items() ∧ pct_diff &gt; 0.01 ∧ not args.allow_output_mismatch → testTopKRenormProbs</code> |
| <a id="decision-5a1f54112512"></a><code>AssertionError</code> | <code>AssertionError(f'&#91;ERROR&#93; Backend {backend} output mismatch') → run_refcheck and outputs ∧ (backend, (out_values, out_indices)) ∈ outputs.items() ∧ num_diff_vals &gt; 0 or not idx_vals_match ∧ not args.allow_output_mismatch → testTopK</code> <br> <code>AssertionError(f'&#91;ERROR&#93; Backend {backend} value mismatch') → run_refcheck and outputs ∧ (backend, output) ∈ outputs.items() ∧ ¬(not mask_match) ∧ unmasked_positions.any() ∧ num_diff &gt; 0 ∧ not args.allow_output_mismatch → testTopKMaskLogits</code> |
| <a id="decision-5dba22a907c6"></a><code>AssertionError</code> | <code>AssertionError(f'&#91;ERROR&#93; Backend {tested_backends&#91;i&#93;} output mismatch with {num_different_elements} elements') → len(tested_backends) &gt; 0 ∧ run_refcheck and has_reference_output ∧ i ∈ range(len(tested_backends)) ∧ num_different_elements_percentage &gt; mismatch_threshold_pct ∧ not args.allow_output_mismatch → testSelectiveStateUpdate</code> |
| <a id="decision-fcf099a5962f"></a><code>SM100_ASYNC_INSTRUCTIONS</code> | <code>&#91;'UTMALDG', 'ULDGSTS', 'LDSM'&#93; → SM100_ASYNC_INSTRUCTIONS</code> |
| <a id="decision-9ece380d8a2c"></a><code>SM100_TENSOR_INSTRUCTIONS</code> | <code>&#91;'TCGEN05', 'GMMA'&#93; → SM100_TENSOR_INSTRUCTIONS</code> |
| <a id="decision-3675cd6a57bf"></a><code>SM90_ASYNC_INSTRUCTIONS</code> | <code>&#91;'LDGSTS', 'LDSM', 'CPASYNC'&#93; → SM90_ASYNC_INSTRUCTIONS</code> |
| <a id="decision-3e5c1a3367cb"></a><code>SM90_TENSOR_INSTRUCTIONS</code> | <code>&#91;'HMMA', 'WGMMA'&#93; → SM90_TENSOR_INSTRUCTIONS</code> |
| <a id="decision-d49c8bd1f559"></a><code>TiledMmaKQ::make_fragment_A</code> | <code>TiledMmaKQ::make_fragment_A(sK)；TiledMmaVDO::make_fragment_A(sV)；TiledMmaDSK::make_fragment_A(sDS)；TiledMmaDSQ::make_fragment_A(sDST)；TiledMmaPDO::make_fragment_A(sP) → tSTrK；tDPTrV；tDQrDS；tDKrDST；cutlass::fmha::kernel::Sm100FmhaBwdKernelTmaWarpSpecialized::mma；cutlass::fmha::kernel::Sm100FmhaBwdKernelTmaWarpSpecialized::compute</code> |
| <a id="decision-558dd2ba564d"></a><code>__ldg</code> | <code>__ldg(grouped_layout + curr_group_idx) → (true) → deep_gemm::GroupedMaskedScheduler::get_next_block</code> <br> <code>__ldg(grouped_layout + m_block_idx * BLOCK_M) → deep_gemm::GroupedContiguousScheduler::get_global_n_idx</code> |
| <a id="decision-782142505e51"></a><code>_load_cuda_backend</code> | <code>_load_cuda_backend() → _pkg</code> |
| <a id="decision-c9f98f817903"></a><code>atomicAdd</code> | <code>atomicAdd(&amp;tdQgdQaccum_atomic(i), tdQrdQ_atomic(i)) → (!Slice_dQKV_Mma) ∧ (dQacc_use_TMA) ∧ i &lt; size(tdQrdQ_atomic) → flash::CollectiveMainloopBwdSm90::mma；(!Slice_dQKV_Mma) ∧ i &lt; size(tdQrdQ_atomic) / 2 → flash::CollectiveMainloopBwdSm90::mma；(!Slice_dQKV_Mma) ∧ i &lt; size(tdQrdQ_atomic) → flash::CollectiveMainloopBwdSm90::mma</code> <br> <code>atomicAdd(&amp;tdQgdQaccum_atomic(i), tdQrdQ_atomic(i)) → i &lt; size(tdQrdQ_atomic) → flash::CollectiveMainloopBwdSm80::mma</code> |
| <a id="decision-15742bd0d131"></a><code>atomicAdd</code> | <code>atomicAdd(param.dispatch_grid_barrier_counter, 1)；atomicAdd(block_expert_token_counts + k, warp_expert_count)；atomicAdd(per_expert_token_counts + e, block_count) → (threadIdx.x == 0) → arrived；i &lt; num_of_tokens_per_thread ∧ (local_rank_seen) ∧ k &lt; experts_per_rank ∧ (ENABLE_PER_EXPERT_COUNTS) ∧ (lane_id == 0) ∧ (warp_expert_count &gt; 0) → hybrid_ep::__launch_bounds__；(ENABLE_PER_EXPERT_COUNTS) ∧ e &lt; experts_per_rank ∧ (block_count &gt; 0) → hybrid_ep::__launch_bounds__</code> |
| <a id="decision-95c62a3021b7"></a><code>atomicAdd</code> | <code>atomicAdd(params.tile_count_semaphore, 1) → (threadIdx.x % NumProducerThreads == 0) → SingleTileScheduler::prefetch_next_work；(threadIdx.x % NumProducerThreads == 0) → SingleTileBwdLPTScheduler::VarlenDynamicPersistentTileScheduler::prefetch_next_work</code> |
| <a id="decision-434211225f19"></a><code>atomicAdd</code> | <code>atomicAdd(reinterpret_cast&lt;float2*&gt;(d + (row + 0) * SHAPE_N + col + i * 8), make_float2(accum&#91;i * 4 + 0&#93;, accum&#91;i * 4 + 1&#93;))；atomicAdd(reinterpret_cast&lt;float2*&gt;(d + (row + 8) * SHAPE_N + col + i * 8), make_float2(accum&#91;i * 4 + 2&#93;, accum&#91;i * 4 + 3&#93;)) → (warp_idx &gt;= kNumMathThreads / 32) ∧ i &lt; WGMMA::kNumAccum / 4 ∧ (row &lt; SHAPE_M) → deep_gemm::sm90_bmn_bnk_mn_gemm_impl；(warp_idx &gt;= kNumMathThreads / 32) ∧ i &lt; WGMMA::kNumAccum / 4 ∧ (row + 8 &lt; SHAPE_M) → deep_gemm::sm90_bmn_bnk_mn_gemm_impl</code> |
| <a id="decision-5c602a82ed0d"></a><code>atomicExch</code> | <code>atomicExch(lock, 0)；atomicExch((unsigned int*)param.dispatch_grid_barrier_counter, 0u) → hybrid_ep::release_lock；(threadIdx.x == 0) ∧ (arrived == NUM_OF_BLOCKS - 1) → hybrid_ep::__launch_bounds__</code> |
| <a id="decision-247357dff83e"></a><code>atomicMax</code> | <code>atomicMax(reinterpret_cast&lt;int*&gt;(&amp;sm.w_head_sc()&#91;vc * HPB + gid&#93;), __float_as_int(fmaxf(fabsf(w_pre&#91;nt&#93;&#91;0&#93; * vsc0), fabsf(w_pre&#91;nt&#93;&#91;1&#93; * vsc1))))；atomicMax(reinterpret_cast&lt;int*&gt;(&amp;sm.w_head_sc()&#91;vc * HPB + gid + 8&#93;), __float_as_int(fmaxf(fabsf(w_pre&#91;nt&#93;&#91;2&#93; * vsc0), fabsf(w_pre&#91;nt&#93;&#91;3&#93; * vsc1)))) → chunk_idx &lt; chunk_hi ∧ nt &lt; DSV3_2_QK_N_TILES ∧ vc &lt; N_V_CHUNKS → flashinfer::sparse_mla_sm120::sparse_mla_decode_dsv3_2_kernel</code> |
| <a id="decision-a5e1fbc34885"></a><code>atomicMax</code> | <code>atomicMax(reinterpret_cast&lt;int*&gt;(&amp;sm.w_head_sc()&#91;vc * HPB + gid&#93;), __float_as_int(fmaxf(fabsf(w_pre&#91;nt&#93;&#91;0&#93; * vsc0), fabsf(w_pre&#91;nt&#93;&#91;1&#93; * vsc1))))；atomicMax(reinterpret_cast&lt;int*&gt;(&amp;sm.w_head_sc()&#91;vc * HPB + gid + 8&#93;), __float_as_int(fmaxf(fabsf(w_pre&#91;nt&#93;&#91;2&#93; * vsc0), fabsf(w_pre&#91;nt&#93;&#91;3&#93; * vsc1)))) → chunk_idx &lt; chunk_hi ∧ nt &lt; DSV4_QK_N_TILES ∧ vc &lt; N_V_CHUNKS → flashinfer::sparse_mla_sm120::sparse_mla_decode_dsv4_kernel</code> |
| <a id="decision-49f0718a273d"></a><code>attn_mask</code> | <code>attn_mask is not None and isinstance(self.forward_meta, CuTeDSLBackend) → 决定真/假分支</code> |
| <a id="decision-181a835c3cd2"></a><code>clocks</code> | <code>{'applied': False, 'backend': 'nvidia-smi', 'reason': str(error)} → 捕获 RuntimeError → clocks</code> |
| <a id="decision-35eb9514bac7"></a><code>coalesce</code> | <code>coalesce(tile_to_shape( GMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H&gt;, Int&lt;64*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( GMMA::Layout_SW128_Atom&lt;bf16, GMMA::Major::K&gt;{}, Shape&lt;Int&lt;B_TOPK&gt;, Int&lt;64*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( GMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H&gt;, Int&lt;B_TOPK&gt;&gt;{} ), Shape&lt;_1, _1&gt;{}) → sm90::fwd::KernelTemplate</code> |
| <a id="decision-4f9db878bb89"></a><code>coalesce</code> | <code>coalesce(tile_to_shape( UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H/2&gt;, Int&lt;64*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_TOPK/2&gt;, Int&lt;64*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_MN_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;256&gt;, Int&lt;B_TOPK&gt;&gt;{}, Step&lt;_2, _1&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_INTER_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H/2&gt;, Int&lt;64*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{}) → sm100::fwd::head128::KernelTemplate</code> |
| <a id="decision-b22e0f311466"></a><code>coalesce</code> | <code>coalesce(tile_to_shape( UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H&gt;, Int&lt;D_V&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW64_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H&gt;, Int&lt;D_Q-D_V&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H&gt;, Int&lt;64*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_TOPK&gt;, Int&lt;64*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce( composition( SmemLayoutKNoPE{}, Layout&lt;Shape&lt;Int&lt;D_V&gt;, Int&lt;B_TOPK&gt;&gt;, Stride&lt;Int&lt;B_TOPK&gt;, _1&gt;&gt;{} ) , Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW64_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_TOPK&gt;, Int&lt;64&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_TOPK*2&gt;, Int&lt;D_V/2&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW64_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_TOPK*2&gt;, Int&lt;64/2&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_INTER_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H&gt;, Int&lt;B_TOPK&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{}) → sm100::fwd::head64</code> |
| <a id="decision-3f2292f63883"></a><code>coalesce</code> | <code>coalesce(tile_to_shape( UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H&gt;, Int&lt;NUM_TILES*64&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H&gt;, Int&lt;64*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW128_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H*2&gt;, Int&lt;64*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW64_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H&gt;, Int&lt;32*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( UMMA::Layout_K_SW64_Atom&lt;bf16&gt;{}, Shape&lt;Int&lt;B_H*2&gt;, Int&lt;32*NUM_TILES&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{}) → sm100::decode::head64::KernelTemplate</code> |
| <a id="decision-3d450eb07220"></a><code>command</code> | <code>('python3', 'test_kernel.py', '--version', 'vlong', '--multi-seed', '1') → plan ∈ schedule ∧ shape_id ∈ plan&#91;'shape_ids'&#93; ∧ seed ∈ plan&#91;'seeds'&#93; → command</code> <br> <code>&#91;*evaluator, '--version', 'vlong', '--no-memory', '--correctness-only', '--correctness-max-rel-l2', str(request.get('max_rel_l2', MAX_REL_L2)), '--multi-seed', '0', '--seed', str(seed), '--shape-id', shape_id&#93; → plan ∈ schedule ∧ shape_id ∈ plan&#91;'shape_ids'&#93; ∧ seed ∈ plan&#91;'seeds'&#93; → command</code> |
| <a id="decision-39d4969f1636"></a><code>command</code> | <code>&#91;*evaluator, '--version', 'vlong', '--no-memory', '--correctness-only', '--multi-seed', '0', '--seed', str(seed), '--shape-id', shape_id&#93; → plan ∈ schedule ∧ shape_id ∈ plan&#91;'shape_ids'&#93; ∧ seed ∈ plan&#91;'seeds'&#93; → command</code> |
| <a id="decision-f054f20d275e"></a><code>composition</code> | <code>composition( SmemLayoutKNoPE{}, Layout&lt;Shape&lt;Int&lt;D_V&gt;, Int&lt;B_TOPK&gt;&gt;, Stride&lt;Int&lt;B_TOPK&gt;, _1&gt;&gt;{} ) → sm100::fwd::head64</code> <br> <code>composition( SmemLayoutKTiles&lt;NUM_TILES&gt;{}, Layout&lt;Shape&lt;Int&lt;64*NUM_TILES&gt;, Int&lt;B_TOPK&gt;&gt;, Stride&lt;Int&lt;B_TOPK&gt;, _1&gt;&gt;{} ) → sm90::fwd::KernelTemplate</code> <br> <code>composition( SmemLayoutKTiles&lt;NUM_TILES&gt;{}, Layout&lt;Shape&lt;Int&lt;64*NUM_TILES&gt;, Int&lt;TOPK_BLOCK_SIZE&gt;&gt;, Stride&lt;Int&lt;TOPK_BLOCK_SIZE&gt;, _1&gt;&gt;{} ) → sm90::decode::sparse_fp8::KernelTemplate</code> |
| <a id="decision-1be2e40fe8aa"></a><code>composition</code> | <code>composition( SmemLayoutKTiles_SW128&lt;NUM_TILES&gt;{}, Layout&lt; Shape&lt;Int&lt;64*NUM_TILES&gt;, Int&lt;B_TOPK&gt;&gt;, Stride&lt;Int&lt;B_TOPK&gt;, _1&gt; &gt;{} )；composition( SmemLayoutKTiles_SW64&lt;NUM_TILES&gt;{}, Layout&lt; Shape&lt;Int&lt;32*NUM_TILES&gt;, Int&lt;B_TOPK&gt;&gt;, Stride&lt;Int&lt;B_TOPK&gt;, _1&gt; &gt;{} ) → sm100::decode::head64::KernelTemplate</code> |
| <a id="decision-bea29ec378c6"></a><code>composition</code> | <code>composition( Swizzle&lt;3, 3, 3&gt;{}, Layout&lt;Shape&lt;_8, Shape&lt;_8, _8&gt;&gt;, Stride&lt;_8, Stride&lt;_1, _64&gt;&gt;&gt;{}) → flashinfer::gemm::mxfp8_cute_sm120::sm120_blockscaled::Sm120BlockScaledR2GStoreConfig</code> <br> <code>composition( Swizzle&lt;3, 3, 3&gt;{}, make_layout(make_shape(_8{}, _64{}), make_stride(_64{}, _1{})))；composition(smem_ckv_chunk.layout(), layout_ckv_trans) → flashinfer::LaunchSpecForDecodeKernelMlaCuteSM80；flashinfer::BatchDecodeWithPagedKVCacheKernelMlaCuteSM80；layout_ckv_trans_cps</code> |
| <a id="decision-39f70a90b4fb"></a><code>composition</code> | <code>composition(Swizzle&lt;kSwizzle, kSwizzleBase, kSwizzleBase&gt;{}, Layout&lt;Shape&lt;_8, Int&lt;kBlockKGmem&gt;&gt;, Stride&lt;Int&lt;kBlockKGmem&gt;, _1&gt;&gt;{})；composition(SmemLayoutV{}, make_ordered_layout(make_shape(shape&lt;2&gt;(TileShape_MNK{}), shape&lt;1&gt;(TileShape_MNK{}), Int&lt;kStages&gt;{}), Step&lt;_2, _1, _3&gt;{})) → flash::CollectiveMainloopFwdSm80</code> |
| <a id="decision-9f64f3c84584"></a><code>composition</code> | <code>composition(Swizzle&lt;kSwizzle, kSwizzleBase, kSwizzleBase&gt;{}, Layout&lt;Shape&lt;_8, Int&lt;kBlockKGmem&gt;&gt;, Stride&lt;Int&lt;kBlockKGmem&gt;, _1&gt;&gt;{})；composition(Swizzle&lt;kSwizzlePdS, kSwizzleBase, kSwizzleBase&gt;{}, Layout&lt;Shape&lt;Int&lt;kBlockM&gt;, Int&lt;kPBlockN&gt;&gt;, Stride&lt;Int&lt;kPBlockN&gt;, _1&gt;&gt;{})；cute::composition(SmemLayoutQ{}, make_layout(make_shape(get&lt;2&gt;(TileShape_MNK{}), get&lt;0&gt;(TileShape_MNK{}), Int&lt;kStages&gt;{}), make_stride(Int&lt;kBlockM&gt;{}, _1{}, Int&lt;kBlockM * kHeadDim&gt;{})))；cute::composition(SmemLayoutdO{}, make_layout(make_shape(get&lt;2&gt;(TileShape_MNK{}), get&lt;0&gt;(TileShape_MNK{}), Int&lt;kStages_dO&gt;{}), make_stride(Int&lt;kBlockM&gt;{}, _1{}, Int&lt;kBlockM * kHeadDim&gt;{})))；cute::composition(SmemLayoutK{}, make_layout(make_shape(get&lt;2&gt;(TileShape_MNK{}), get&lt;1&gt;(TileShape_MNK{})), make_stride(Int&lt;kBlockN&gt;{}, _1{})))；cute::composition(SmemLayoutPdS{}, make_layout(make_shape(Int&lt;kBlockN&gt;{}, Int&lt;kBlockM&gt;{}), make_stride(Int&lt;kBlockM&gt;{}, _1{}))) → flash::CollectiveMainloopBwdSm80</code> |
| <a id="decision-1efa6d977dfa"></a><code>consumer_wait</code> | <code>consumer_wait(pipeline_k, smem_pipe_read)；consumer_wait(pipeline_v, smem_pipe_read)；consumer_wait(pipeline_v, smem_pipe_read_v) → (IntraWGOverlap) → flash::CollectiveMainloopFwdSm90::mma；(IntraWGOverlap) ∧ (HasQv) → flash::CollectiveMainloopFwdSm90::mma；(IntraWGOverlap) ∧ (!UseSchedulerBarrier &#124;&#124; warp_group_idx == 0) → flash::CollectiveMainloopFwdSm90::mma；(IntraWGOverlap) ∧ (!HasQv) ∧ (!UseSchedulerBarrier &#124;&#124; warp_group_idx == 0) → flash::CollectiveMainloopFwdSm90::mma；(IntraWGOverlap) ∧ (!HasQv) → flash::CollectiveMainloopFwdSm90::mma</code> |
| <a id="decision-32e8a44cb8f7"></a><code>consumer_wait</code> | <code>consumer_wait(pipeline_q, smem_pipe_read)；consumer_wait(pipeline_do, smem_pipe_read_do_cur) → flash::CollectiveMainloopBwdSm90::mma</code> |
| <a id="decision-1a7eaddab530"></a><code>copy_if</code> | <code>copy_if(FunctionPredTensor(predicate_fn), tC_rAux_vec, tC_gAux_vec)；copy_if(FunctionPredTensor(predicate_fn), tC_rAux, tC_gAux) → (V &gt; 0 &amp;&amp; V % 8 == 0) → cutlass::epilogue::fusion::ReLUAuxStore&lt;StrideMNL&gt; &gt;, Sm90Compute&lt;Activation, ElementOutput, ElementCompute, RoundStyle&gt; &gt;::ConsumerStoreCallbacks::end；(V &gt; 0 &amp;&amp; V % 8 == 0) ∧ (lane_idx == i) → cutlass::epilogue::fusion::ReLUAuxStore&lt;StrideMNL&gt; &gt;, Sm90Compute&lt;Activation, ElementOutput, ElementCompute, RoundStyle&gt; &gt;::ConsumerStoreCallbacks::end</code> |
| <a id="decision-84346e6fcd39"></a><code>copy_if</code> | <code>copy_if(copy_op, tPc, tCr, tCg) → cutlass::fmha::kernel::Sm100FmhaBwdMlaKernelTmaWarpSpecialized::store</code> |
| <a id="decision-b2e8c142a4da"></a><code>copy_if</code> | <code>copy_if(gmem_tiled_copy_A, tApA(_,k), tAgAk(_,_,k), tAsA(_,_,k,k_pipe))；copy_if(gmem_tiled_copy_B, tBpB(_,k), tBgBk(_,_,k), tBsB(_,_,k,k_pipe))；copy_if(gmem_tiled_copy_A, tApA, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,k_pipe))；copy_if(gmem_tiled_copy_B, tBpB, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,k_pipe))；copy_if(gmem_tiled_copy_A, tApA, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,smem_pipe_write))；copy_if(gmem_tiled_copy_B, tBpB, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,smem_pipe_write)) → (get&lt;1&gt;(tAcA(0,0,k)) &gt;= -get&lt;2&gt;(residue_mnk)) → cutlass::gemm::collective::CollectiveMma&lt; MainloopSm80CpAsync&lt;Stages&gt;, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_ &gt;::operator；(get&lt;1&gt;(tBcB(0,0,k)) &gt;= -get&lt;2&gt;(residue_mnk)) → cutlass::gemm::collective::CollectiveMma&lt; MainloopSm80CpAsync&lt;Stages&gt;, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_ &gt;::operator；cutlass::gemm::collective::CollectiveMma&lt; MainloopSm80CpAsync&lt;Stages&gt;, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_ &gt;::operator；(k_block == 0) → cutlass::gemm::collective::CollectiveMma&lt; MainloopSm80CpAsync&lt;Stages&gt;, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_ &gt;::operator</code> |
| <a id="decision-ac6a18d29775"></a><code>copy_if</code> | <code>copy_if(gmem_tiled_copy_a, tApA(_,k), tAgAk(_,_,k), tArA(_,_,k))；copy_if(gmem_tiled_copy_b, tBpB(_,k), tBgBk(_,_,k), tBrB(_,_,k))；copy_if(gmem_tiled_copy_a, tApA, tAgA(_,_,_,*k_tile_iter), tArA)；copy_if(gmem_tiled_copy_b, tBpB, tBgB(_,_,_,*k_tile_iter), tBrB) → (get&lt;1&gt;(tAcA(0,0,k)) &gt;= -get&lt;2&gt;(residue_mnk)) → cutlass::gemm::collective::CollectiveMma&lt; MainloopSm70TwoStage, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_&gt;::operator；(get&lt;1&gt;(tBcB(0,0,k)) &gt;= -get&lt;2&gt;(residue_mnk)) → cutlass::gemm::collective::CollectiveMma&lt; MainloopSm70TwoStage, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_&gt;::operator；(k_block == 0) → cutlass::gemm::collective::CollectiveMma&lt; MainloopSm70TwoStage, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_&gt;::operator</code> |
| <a id="decision-a3e8c5af6b35"></a><code>copy_if</code> | <code>copy_if(gmem_tiled_copy_a, tApA(_,k), tAgAk(_,_,k), tAsA(_,_,k,write_stage))；copy_if(gmem_tiled_copy_b, tBpB(_,k), tBgBk(_,_,k), tBsB(_,_,k,write_stage))；copy_if(gmem_tiled_copy_a, tApA, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,write_stage))；copy_if(gmem_tiled_copy_b, tBpB, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,write_stage)) → (get&lt;1&gt;(tAcA(0,0,k)) &gt;= -get&lt;2&gt;(residue_mnk)) → cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90CpAsyncGmmaRmemAWarpSpecialized&lt;Stages,ClusterShape_,KernelSchedule&gt;, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_&gt;::load；(get&lt;1&gt;(tBcB(0,0,k)) &gt;= -get&lt;2&gt;(residue_mnk)) → cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90CpAsyncGmmaRmemAWarpSpecialized&lt;Stages,ClusterShape_,KernelSchedule&gt;, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_&gt;::load；cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90CpAsyncGmmaRmemAWarpSpecialized&lt;Stages,ClusterShape_,KernelSchedule&gt;, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_&gt;::load</code> |
| <a id="decision-06a6460ec7aa"></a><code>copy_if</code> | <code>copy_if(mask, src(_, _, src_iter), regs) → (!IsTail) → kda::sm90::collective::CollectiveLoadVector::step</code> |
| <a id="decision-9b3f5960a811"></a><code>copy_if</code> | <code>copy_if(scale_copy_a, tApA_SFA, tAgA_SFA(_,_,*k_tile_iter), tAsA_SFA(_,_,write_stage))；copy_if(scale_copy_b, tBpB_SFB, tBgB_SFB(_,_,*k_tile_iter), tBsB_SFB(_,_,write_stage)) → cutlass::gemm::collective::CollectiveMma&lt; MainloopSm120ArrayTmaWarpSpecializedBlockwiseScaling&lt;Stages, SchedulerPipelineStageCount, ClusterShape, KernelScheduleType&gt;, TileShape_, ElementA_, StridePairA_, ElementB_, StridePairB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_&gt;::load</code> |
| <a id="decision-f89ec9dd8787"></a><code>copy_if</code> | <code>copy_if(tC_pAux_vec, tC_gAux_vec, tC_rAux_vec)；copy_if(tCpCol_vec, tCgCol_vec, tCrCol_vec)；copy_if(tCpCol_flt, tCgCol_flt, tCrCol_flt) → cutlass::epilogue::fusion::Sm90AuxLoad&lt; 0, EpilogueTile, Element, LayoutOrStrideMNL, SmemLayoutAtom, CopyOpS2R, Alignment, EnableNullptr &gt;::ConsumerStoreCallbacks::begin_loop；(V &gt; 1) → cutlass::epilogue::fusion::Sm90ColBroadcast::ConsumerStoreCallbacks::begin</code> |
| <a id="decision-55ccc5762614"></a><code>copy_if</code> | <code>copy_if(tC_pAux_vec, tC_rAux_vec, tC_gAux_vec) → cutlass::epilogue::fusion::Sm90AuxStore&lt; 0, EpilogueTile, Element, RoundStyle, LayoutOrStrideMNL, SmemLayoutAtom, CopyOpR2S, Alignment, EnableNullptr &gt;::ConsumerStoreCallbacks::end_loop</code> |
| <a id="decision-093dad75c03e"></a><code>copy_if</code> | <code>copy_if(tCpC, tTR_rC_src, tTR_rC_dst)；copy_if(tDpD, tTR_rD_src, tR2G_rD_dst)；copy_if(tTR_pC_frg, tTR_gC_frg, tTR_rC_frg)；copy_if(tiled_g2r, c_prd, c_src, c_dst)；copy_if(tTR_pD_frg, tTR_rD_frg, tTR_gD_frg)；copy_if(tiled_r2g, prd, src, dst) → (epilogue_op.is_source_needed()) → cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm100NoSmem, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, ThreadEpilogueOp_, CopyOpT2R_, AlignmentC_, AlignmentD_, cute::enable_if_t&lt;IsDefaultFusionOp&lt;ThreadEpilogueOp_&gt;::value&gt; &gt;::operator；iter_n &lt; NumEpiSubtilesN ∧ iter_m &lt; NumEpiSubtilesM ∧ (not cute::is_void_v&lt;ElementC&gt;) ∧ (is_C_load_needed) ∧ (!is_same_v&lt;CVecType, uint256_t&gt;) → cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm100NoSmem, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, FusionCallbacks_, CopyOpT2R_, AlignmentC_, AlignmentD_, cute::enable_if_t&lt;not IsDefaultFusionOp&lt;FusionCallbacks_&gt;::value&gt; &gt;::operator；iter_n &lt; NumEpiSubtilesN ∧ iter_m &lt; NumEpiSubtilesM ∧ (!is_same_v&lt;VecType, uint256_t&gt;) → cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm100NoSmem, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, FusionCallbacks_, CopyOpT2R_, AlignmentC_, AlignmentD_, cute::enable_if_t&lt;not IsDefaultFusionOp&lt;FusionCallbacks_&gt;::value&gt; &gt;::operator</code> |
| <a id="decision-045f01fdc653"></a><code>copy_if</code> | <code>copy_if(tCpC, tTR_rC_src, tTR_rC_dst)；copy_if(tDpD, tTR_rD_src, tR2G_rD_dst)；copy_if(tTR_pC_frg, tTR_gC_frg, tTR_rC_frg)；copy_if(tiled_g2r, c_prd, c_src, c_dst)；copy_if(tTR_pD_frg, tTR_rD_frg, tTR_gD_frg)；copy_if(tiled_r2g, prd, src, dst) → (epilogue_op.is_source_needed()) → cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm100PtrArrayNoSmem, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, ThreadEpilogueOp_, CopyOpT2R_, AlignmentC_, AlignmentD_, cute::enable_if_t&lt;IsDefaultFusionOp&lt;ThreadEpilogueOp_&gt;::value&gt; &gt;::operator；(not cute::is_void_v&lt;ElementC&gt;) ∧ (is_C_load_needed) ∧ (!is_same_v&lt;CVecType, uint256_t&gt;) → cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm100PtrArrayNoSmem, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, FusionCallbacks_, CopyOpT2R_, AlignmentC_, AlignmentD_, cute::enable_if_t&lt;not IsDefaultFusionOp&lt;FusionCallbacks_&gt;::value&gt; &gt;::operator；(!is_same_v&lt;VecType, uint256_t&gt;) → cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm100PtrArrayNoSmem, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, FusionCallbacks_, CopyOpT2R_, AlignmentC_, AlignmentD_, cute::enable_if_t&lt;not IsDefaultFusionOp&lt;FusionCallbacks_&gt;::value&gt; &gt;::operator</code> |
| <a id="decision-0103f9ec140f"></a><code>copy_if</code> | <code>copy_if(tiled_r2g_red, pred, tRG_rOut_epi, tRG_gOut_epi)；copy_if(tiled_r2g_stg, pred, tRG_rOut_epi, tRG_gOut_epi) → (use_reduction) → cutlass::epilogue::fusion::Sm90ScatterPtrArray::ConsumerStoreCallbacks::reduce</code> |
| <a id="decision-9a1c37bbe4db"></a><code>cuda_compile_rule_sm100</code> | <code>&#91;'rule cuda_compile_sm100'&#93; + cuda_compile_rule&#91;1:&#93; + &#91;f' command = $nvcc_from_env {nvcc_gendeps} $cuda_cflags -c $in -o $out $cuda_post_cflags_sm100'&#93; → with_cuda → cuda_compile_rule_sm100</code> |
| <a id="decision-1b9dbff4eb6e"></a><code>cuda_compile_rule_sm80</code> | <code>&#91;'rule cuda_compile_sm80'&#93; + cuda_compile_rule&#91;1:&#93; + &#91;f' command = $nvcc_from_env {nvcc_gendeps} $cuda_cflags -c $in -o $out $cuda_post_cflags_sm80'&#93; → with_cuda → cuda_compile_rule_sm80</code> |
| <a id="decision-4f784300f750"></a><code>cuda_post_cflags_sm80_sm90</code> | <code>cuda_post_cflags + &#91;'-gencode', 'arch=compute_80,code=sm_80'&#93; → with_cuda → cuda_post_cflags_sm80_sm90</code> |
| <a id="decision-e73cabea1378"></a><code>cute::composition</code> | <code>cute::composition( SmemLayoutA{}.layout_a(), SmemLayoutA{}.offset(), get_smem_interleave_layout&lt;InternalElementA, InternalElementB, TileShape&gt;())；cute::composition( SmemLayoutA{}.layout_a(), SmemLayoutA{}.offset(), make_layout( make_shape(shape&lt;0&gt;(TileShape{}), shape&lt;2&gt;(TileShape{}), Int&lt;DispatchPolicy::Stages&gt;{}), make_stride(get&lt;2&gt;(TileShape{}), _1{}, get&lt;0&gt;(TileShape{}) * get&lt;2&gt;(TileShape{})))) → cutlass::gemm::collective::CollectiveMmaInterleaved&lt; MainloopSm90TmaGmmaRmemAWarpSpecializedMixedInput&lt;Stages, ClusterShape, KernelSchedule&gt;, TileShape_, ElementAOptionalTuple, StrideA_, ElementBOptionalTuple, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_&gt;</code> |
| <a id="decision-e5df23a966c9"></a><code>cute::composition</code> | <code>cute::composition(SmemLayoutQ{}, make_layout(make_shape(get&lt;2&gt;(TileShape_MNK{}), get&lt;0&gt;(TileShape_MNK{}), Int&lt;kStages&gt;{}), make_stride(Int&lt;kBlockM&gt;{}, _1{}, Int&lt;kBlockM * kHeadDim&gt;{})))；cute::composition(SmemLayoutdO{}, make_layout(make_shape(get&lt;2&gt;(TileShape_MNK{}), get&lt;0&gt;(TileShape_MNK{}), Int&lt;kStages_dO&gt;{}), make_stride(Int&lt;kBlockM&gt;{}, _1{}, Int&lt;kBlockM * kHeadDim&gt;{})))；cute::composition(SmemLayoutK{}, make_layout(make_shape(get&lt;2&gt;(TileShape_MNK{}), get&lt;1&gt;(TileShape_MNK{})), make_stride(Int&lt;kBlockN&gt;{}, _1{})))；cute::composition(SmemLayoutPdS{}, make_layout(make_shape(Int&lt;kBlockN&gt;{}, Int&lt;kBlockM&gt;{}, Int&lt;kStages_dS&gt;{}), make_stride(Int&lt;kBlockM&gt;{}, _1{}, Int&lt;kBlockM * kBlockN&gt;{}))) → flash::CollectiveMainloopBwdSm90</code> |
| <a id="decision-ae2b916e3930"></a><code>cute::make_identity_tensor</code> | <code>cute::make_identity_tensor(select&lt;0, 1&gt;(TileShape_MNK_PV{}))；cute::make_identity_tensor(select&lt;1, 2&gt;(TileShape_MNK{}))；cute::make_identity_tensor(select&lt;2, 1&gt;(TileShape_MNK_PV{})) → flash::CollectiveMainloopFwdSm90::mma；flash::CollectiveMainloopFwdSm90::mma_pv；cK；cV</code> |
| <a id="decision-5643af491d33"></a><code>diagnostic&#91;'stage'&#93;</code> | <code>'input_generation' if input_error.exists() else 'evaluator' if actual != required and process.returncode else 'receipt_validation' if actual != required else 'result_validation' → plan ∈ schedule ∧ shape_id ∈ plan&#91;'shape_ids'&#93; ∧ seed ∈ plan&#91;'seeds'&#93; ∧ diagnosis → diagnostic&#91;'stage'&#93;</code> |
| <a id="decision-c06f08081e5c"></a><code>dispatch_config.round_scales</code> | <code>0 → dispatch_config.round_scales</code> |
| <a id="decision-6982523c87e7"></a><code>elem_less</code> | <code>elem_less(c, problem_shape_mnl)；elem_less(tCcScalar_mn(epi_v * FragmentSize + i), residue_tCcScalar)；elem_less(tCcRow_mn(epi_v * FragmentSize + i), residue_tCcRow)；elem_less(cRow(_0{},_0{}), residue_cRow)；elem_less(tCcRow_flt(i), residue_tCcRow)；elem_less(cRow(_0{},n), residue_cRow)；elem_less(tCcCol_mn(epi_v * FragmentSize + i), residue_tCcCol)；elem_less(cCol(_0{},_0{}), residue_cCol)；elem_less(tCcCol_flt(i), residue_tCcCol)；elem_less(cCol(m,_0{}), residue_cCol) → 返回给调用者；(elem_less(tCcScalar_mn(epi_v * FragmentSize + i), residue_tCcScalar)) → cutlass::epilogue::fusion::Sm90ScalarReduction::ConsumerStoreCallbacks::visit；(VisitCheckOOB) ∧ (elem_less(tCcRow_mn(epi_v * FragmentSize + i), residue_tCcRow)) → cutlass::epilogue::fusion::Sm90RowReduction::ConsumerStoreCallbacks::visit；(not elem_less(cRow(_0{},_0{}), residue_cRow)) → cutlass::epilogue::fusion::Sm90RowReduction::ConsumerStoreCallbacks::reduce；(IsAtomic) ∧ (SwapShuffle) ∧ (is_reduced_lane) ∧ (elem_less(tCcRow_flt(i), residue_tCcRow)) → cutlass::epilogue::fusion::Sm90RowReduction::ConsumerStoreCallbacks::reduce；(not IsAtomic &amp;&amp; FinalReduction) ∧ (size&lt;2&gt;(stride(gRow_l)) == 0) ∧ (elem_less(cRow(_0{},n), residue_cRow)) → cutlass::epilogue::fusion::Sm90RowReduction::ConsumerStoreCallbacks::end；(not IsAtomic &amp;&amp; FinalReduction) ∧ (size&lt;2&gt;(stride(gRow_l)) == 0) → do_store；(!VisitCheckOOB &#124;&#124; elem_less(tCcCol_mn(epi_v * FragmentSize + i), residue_tCcCol)) → cutlass::epilogue::fusion::Sm90ColReduction::ConsumerStoreCallbacks::visit；(not elem_less(cCol(_0{},_0{}), residue_cCol)) → cutlass::epilogue::fusion::Sm90ColReduction::ConsumerStoreCallbacks::reduce；(IsAtomic) ∧ (is_reduced_lane) ∧ (elem_less(tCcCol_flt(i), residue_tCcCol)) → cutlass::epilogue::fusion::Sm90ColReduction::ConsumerStoreCallbacks::reduce；(not IsAtomic &amp;&amp; FinalReduction) ∧ (size&lt;2&gt;(stride(gCol_l)) == 0) ∧ (elem_less(cCol(m,_0{}), residue_cCol)) → cutlass::epilogue::fusion::Sm90ColReduction::ConsumerStoreCallbacks::end；(not IsAtomic &amp;&amp; FinalReduction) ∧ (size&lt;2&gt;(stride(gCol_l)) == 0) → do_store</code> |
| <a id="decision-3437ad392b95"></a><code>elem_less</code> | <code>elem_less(c, problem_shape_mnl)；elem_less(tGS_cRow_flt(i), residue_cRow)；elem_less(c, residue_tCcCol) → 返回给调用者；i &lt; size(tGS_gRow_flt) ∧ (not is_nullptr &amp;&amp; elem_less(tGS_cRow_flt(i), residue_cRow)) → cutlass::epilogue::fusion::Sm90RowBroadcast::ConsumerStoreCallbacks::begin；(V &gt; 1) → 返回给调用者</code> |
| <a id="decision-b9fd16bf6424"></a><code>elem_less</code> | <code>elem_less(c, tensor_shape)；elem_less(cDK(i), select&lt;1,2&gt;(problem_shape))；elem_less(cDV(i), select&lt;1,3&gt;(problem_shape)) → 返回给调用者；i &lt; size(gDK) ∧ (elem_less(cDK(i), select&lt;1,2&gt;(problem_shape))) → cutlass::fmha::kernel::Sm100FmhaBwdMlaKernelTmaWarpSpecialized::epilogue_clear；i &lt; size(gDV) ∧ (elem_less(cDV(i), select&lt;1,3&gt;(problem_shape))) → cutlass::fmha::kernel::Sm100FmhaBwdMlaKernelTmaWarpSpecialized::epilogue_clear</code> |
| <a id="decision-5373ade17932"></a><code>elem_less</code> | <code>elem_less(tC_cAux_vec(coords...), residue_mn)；elem_less(tC_cAux(coords...), residue_mn)；elem_less(repeat_like(residue_mn, _0{}), residue_mn) → (V &gt; 0 &amp;&amp; V % 8 == 0) → 返回给调用者；(decltype(cute::rank(tC_rAux))::value == 5) ∧ (elem_less(repeat_like(residue_mn, _0{}), residue_mn)) → cutlass::epilogue::fusion::Sm90AuxLoad&lt; Stages, EpilogueTile, cutlass::uint1b_t, StrideMNL, SmemLayoutAtom, CopyOpS2R, Alignment, EnableNullptr &gt;::ConsumerStoreCallbacks::begin；(decltype(cute::rank(tC_rAux))::value == 3) ∧ (elem_less(repeat_like(residue_mn, _0{}), residue_mn)) → cutlass::epilogue::fusion::Sm90AuxLoad&lt; Stages, EpilogueTile, cutlass::uint1b_t, StrideMNL, SmemLayoutAtom, CopyOpS2R, Alignment, EnableNullptr &gt;::ConsumerStoreCallbacks::previsit</code> |
| <a id="decision-ab1cd89231ac"></a><code>elem_less</code> | <code>elem_less(tCcScalar_mn(epi_v * FragmentSize + i), residue_mn)；elem_less(tCcRow_mn(epi_v * FragmentSize + i), residue_mn)；elem_less(tCcCol_mn(epi_v * FragmentSize + i), residue_mn)；elem_less(cCol(_0{},_0{}), residue_mn)；elem_less(tCcCol_flt(i), residue_mn)；elem_less(cCol(m,_0{}), residue_mn) → (elem_less(tCcScalar_mn(epi_v * FragmentSize + i), residue_mn)) → cutlass::epilogue::fusion::Sm90ScalarReduction::ConsumerStoreCallbacks::visit；(elem_less(tCcRow_mn(epi_v * FragmentSize + i), residue_mn)) → cutlass::epilogue::fusion::Sm90RowReduction::ConsumerStoreCallbacks::visit；(elem_less(tCcCol_mn(epi_v * FragmentSize + i), residue_mn)) → cutlass::epilogue::fusion::Sm90ColReduction::ConsumerStoreCallbacks::visit；(not elem_less(cCol(_0{},_0{}), residue_mn)) → cutlass::epilogue::fusion::Sm90ColReduction::ConsumerStoreCallbacks::reduce；(IsAtomic) ∧ (is_reduced_lane) ∧ (elem_less(tCcCol_flt(i), residue_mn)) → cutlass::epilogue::fusion::Sm90ColReduction::ConsumerStoreCallbacks::reduce；(not IsAtomic &amp;&amp; FinalReduction) ∧ (size&lt;2&gt;(stride(gCol_l)) == 0) ∧ (elem_less(cCol(m,_0{}), residue_mn)) → cutlass::epilogue::fusion::Sm90ColReduction::ConsumerStoreCallbacks::end；(not IsAtomic &amp;&amp; FinalReduction) ∧ (size&lt;2&gt;(stride(gCol_l)) == 0) → do_store</code> |
| <a id="decision-a96528009af9"></a><code>elem_less</code> | <code>elem_less(tTR_cD_mn_frg(t), problem_shape_mnl)；elem_less(tTR_cC_mn_frg(t), problem_shape_mnl)；elem_less(tTR_cCD(i), problem_shape_mnl)；elem_less(c, problem_shape_mnl) → tDpD(t)；tCpC(t)；(epilogue_op.is_source_needed()) ∧ (elem_less(tTR_cCD(i), problem_shape_mnl)) → cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm100NoSmem, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, ThreadEpilogueOp_, CopyOpT2R_, AlignmentC_, AlignmentD_, cute::enable_if_t&lt;IsDefaultFusionOp&lt;ThreadEpilogueOp_&gt;::value&gt; &gt;::operator；iter_n &lt; NumEpiSubtilesN ∧ iter_m &lt; NumEpiSubtilesM → 返回给调用者</code> |
| <a id="decision-be7470e39be2"></a><code>elem_less</code> | <code>elem_less(tTR_cD_mn_frg(t), problem_shape_mnl)；elem_less(tTR_cC_mn_frg(t), problem_shape_mnl)；elem_less(tTR_cD(i), problem_shape_mnl)；elem_less(c, problem_shape_mnl) → tDpD(t)；tCpC(t)；(epilogue_op.is_source_needed()) ∧ (elem_less(tTR_cD(i), problem_shape_mnl)) → cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm100PtrArrayNoSmem, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, ThreadEpilogueOp_, CopyOpT2R_, AlignmentC_, AlignmentD_, cute::enable_if_t&lt;IsDefaultFusionOp&lt;ThreadEpilogueOp_&gt;::value&gt; &gt;::operator；返回给调用者</code> |
| <a id="decision-8e9c8ba7552f"></a><code>flashinfer.prefill.gen_batch_prefill_module</code> | <code>flashinfer.prefill.gen_batch_prefill_module('fa3', q_dtype, kv_dtype, q_dtype, torch.int32, head_dim, head_dim, pos_encoding_mode, use_sliding_window, use_logits_soft_cap, use_fp16_qk_reduction) → (q_dtype, kv_dtype, head_dim, pos_encoding_mode, use_sliding_window, use_logits_soft_cap, use_fp16_qk_reduction) ∈ itertools.product(q_dtypes, kv_dtypes, head_dims, pos_encoding_modes, use_sliding_window_options, use_logits_soft_cap_options, use_fp16_qk_reduction_options) ∧ is_sm90a_supported(torch.device('cuda')) and is_fa3_backend_supported(pos_encoding_mode, use_fp16_qk_reduction, use_custom_mask=False, dtype_q=q_dtype, dtype_kv=kv_dtype) → gen_prefill_attention_modules</code> |
| <a id="decision-3ff5d4a94179"></a><code>flashinfer.prefill.gen_single_prefill_module</code> | <code>flashinfer.prefill.gen_single_prefill_module('fa3', q_dtype, kv_dtype, q_dtype, head_dim, head_dim, pos_encoding_mode, use_sliding_window, use_logits_soft_cap, use_fp16_qk_reduction) → (q_dtype, kv_dtype, head_dim, pos_encoding_mode, use_sliding_window, use_logits_soft_cap, use_fp16_qk_reduction) ∈ itertools.product(q_dtypes, kv_dtypes, head_dims, pos_encoding_modes, use_sliding_window_options, use_logits_soft_cap_options, use_fp16_qk_reduction_options) ∧ is_sm90a_supported(torch.device('cuda')) and is_fa3_backend_supported(pos_encoding_mode, use_fp16_qk_reduction, use_custom_mask=False, dtype_q=q_dtype, dtype_kv=kv_dtype) → gen_prefill_attention_modules</code> |
| <a id="decision-b83063f8453f"></a><code>flashinfer.sampling.chain_speculative_sampling</code> | <code>flashinfer.sampling.chain_speculative_sampling(draft_probs, draft_token_ids, target_probs, seed=seed, offset=offset) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-bf778d571d22"></a><code>flashinfer.sampling.min_p_sampling_from_probs</code> | <code>flashinfer.sampling.min_p_sampling_from_probs(probs, min_p, seed=seed, offset=offset) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-b696c8f68a42"></a><code>flashinfer.sampling.sampling_from_logits</code> | <code>flashinfer.sampling.sampling_from_logits(logits, seed=seed, offset=offset) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-5d144bb0a73c"></a><code>flashinfer.sampling.sampling_from_probs</code> | <code>flashinfer.sampling.sampling_from_probs(probs, seed=seed, offset=offset) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-bbe81189eebe"></a><code>flashinfer.sampling.softmax</code> | <code>flashinfer.sampling.softmax(logits, temperature=temperature, enable_pdl=args.enable_pdl) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-6c46c7b575ae"></a><code>flashinfer.sampling.top_k_mask_logits</code> | <code>flashinfer.sampling.top_k_mask_logits(logits, top_k) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-746e075b5947"></a><code>flashinfer.sampling.top_k_renorm_probs</code> | <code>flashinfer.sampling.top_k_renorm_probs(probs, top_k) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-05919793c654"></a><code>flashinfer.sampling.top_k_sampling_from_probs</code> | <code>flashinfer.sampling.top_k_sampling_from_probs(probs, top_k, seed=seed, offset=offset) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-9d968f6f4c8f"></a><code>flashinfer.sampling.top_k_top_p_sampling_from_logits</code> | <code>flashinfer.sampling.top_k_top_p_sampling_from_logits(logits, top_k, top_p, filter_apply_order=filter_apply_order, seed=seed, offset=offset) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-5412477fdaf2"></a><code>flashinfer.sampling.top_k_top_p_sampling_from_probs</code> | <code>flashinfer.sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p, filter_apply_order=filter_apply_order, seed=seed, offset=offset) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-e615baf993a0"></a><code>flashinfer.sampling.top_p_renorm_probs</code> | <code>flashinfer.sampling.top_p_renorm_probs(probs, top_p) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-21d70e8ea3ac"></a><code>flashinfer.sampling.top_p_sampling_from_probs</code> | <code>flashinfer.sampling.top_p_sampling_from_probs(probs, top_p, seed=seed, offset=offset) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-6b810dbd4e45"></a><code>flashinfer.top_k</code> | <code>flashinfer.top_k(input_tensor, top_k) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-72874320ddd8"></a><code>flashinfer.top_k_page_table_transform</code> | <code>flashinfer.top_k_page_table_transform(input_scores, src_page_table, lengths, top_k) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-19a33f1c6e40"></a><code>flashinfer.top_k_ragged_transform</code> | <code>flashinfer.top_k_ragged_transform(input_scores, offsets, lengths, top_k) → backend == 'cuda' → 返回调用者</code> |
| <a id="decision-d8336878c227"></a><code>flat_divide</code> | <code>flat_divide( tma_params.tma_O.get_tma_tensor(tma_params.shape_O)(_, _, s_q_idx), Shape&lt;Int&lt;B_H&gt;, Int&lt;B_EPI&gt;&gt;{} )；flat_divide( sO, Shape&lt;Int&lt;B_H&gt;, Int&lt;B_EPI&gt;&gt;{} )；flat_divide(sK_nope, Tile&lt;Int&lt;B_TOPK*2&gt;, Int&lt;D_V/4&gt;&gt;{}) → sm100::fwd::head64::sparse_attn_fwd_kernel；(warp_idx == 0) ∧ (warpgroup_idx == 1) ∧ (warp_idx == 8 &amp;&amp; elect_one_sync()) ∧ (k &lt; num_k_blocks) → sm100::fwd::head64::sparse_attn_fwd_kernel</code> |
| <a id="decision-8ee1bfc86033"></a><code>flat_divide</code> | <code>flat_divide( tma_params.tma_O.get_tma_tensor(tma_params.shape_O)(_, _, s_q_idx, args.batch_idx), Shape&lt;Int&lt;B_H&gt;, Int&lt;64&gt;&gt;{} )；flat_divide( sO, Shape&lt;Int&lt;B_H&gt;, Int&lt;64&gt;&gt;{} ) → (args.is_no_split) → sm100::decode::head64::KernelTemplate&lt;MODEL_TYPE&gt; ::flash_fwd_splitkv_mla_fp8_sparse_kernel_devfunc</code> |
| <a id="decision-afff3b5cb879"></a><code>flat_divide</code> | <code>flat_divide( tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _, s_q_idx), Tile&lt;Int&lt;B_H/2&gt;&gt;{} )；flat_divide( tma_params.tma_O.get_tma_tensor(tma_params.shape_O)(_, _, s_q_idx), Shape&lt;Int&lt;B_H/2&gt;, Int&lt;B_EPI&gt;&gt;{} )；flat_divide( sO, Shape&lt;Int&lt;B_H/2&gt;, Int&lt;B_EPI&gt;&gt;{} )；flat_divide(sS, Tile&lt;Int&lt;B_H/2&gt;, _64&gt;{})；flat_divide(sV, Tile&lt;Int&lt;D_V/2&gt;, _64&gt;{}) → (warp_idx == 0) ∧ (elect_one_sync()) → sm100::fwd::head128::KernelTemplate&lt;D_QK&gt;::sparse_attn_fwd_kernel_devfunc；(warpgroup_idx == 0) → sm100::fwd::head128::KernelTemplate&lt;D_QK&gt;::sparse_attn_fwd_kernel_devfunc；(warpgroup_idx == 0) ∧ (warpgroup_idx == 1) ∧ (warpgroup_idx == 2) ∧ (cta_idx == 0 &amp;&amp; warp_idx == 12 &amp;&amp; elect_one_sync()) ∧ (k &gt; 0) → sm100::fwd::head128::KernelTemplate&lt;D_QK&gt;::sparse_attn_fwd_kernel_devfunc</code> |
| <a id="decision-b0f31c3c28df"></a><code>flat_divide</code> | <code>flat_divide( tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _, s_q_idx), Tile&lt;Int&lt;B_H&gt;, Int&lt;D_Q&gt;&gt;{} )；flat_divide(sQ, Tile&lt;Int&lt;B_H&gt;, Int&lt;64&gt;&gt;{}) → (warpgroup_idx == 0 &#124;&#124; warpgroup_idx == 1) ∧ (warp_idx == 0 &amp;&amp; elect_one_sync()) → sm90::fwd::KernelTemplate&lt;D_QK, HAVE_TOPK_LENGTH&gt;::devfunc；(warpgroup_idx == 0 &#124;&#124; warpgroup_idx == 1) → sm90::fwd::KernelTemplate&lt;D_QK, HAVE_TOPK_LENGTH&gt;::devfunc</code> |
| <a id="decision-241941a76a83"></a><code>flat_divide</code> | <code>flat_divide(gC, EpilogueTile{})；flat_divide(gD, EpilogueTile{})；flat_divide(cD, EpilogueTile{}) → gC_epi；gD_epi；cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm90TmaWarpSpecialized&lt;StagesC_,StagesD_,FragmentSize_,ReuseSmemC_&gt;, CtaTileMNK_, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, FusionCallbacks_, CopyOpG2S_, SmemLayoutAtomC_, CopyOpS2R_, CopyOpS2G_, SmemLayoutAtomD_, CopyOpR2S_ &gt;::store</code> |
| <a id="decision-381905b57c5d"></a><code>flat_divide</code> | <code>flat_divide(gC, EpilogueTile{})；flat_divide(gD, EpilogueTile{})；flat_divide(cD_mn, EpilogueTile{}) → gC_epi；gD_epi；(IsUseR2R) → cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm90TmaWarpSpecialized&lt;StagesC_,StagesD_,FragmentSize_,ReuseSmemC_,DelayTmaStore_&gt;, CtaTileMNK_, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, FusionCallbacks_, CopyOpG2S_, SmemLayoutAtomC_, CopyOpS2R_, CopyOpS2G_, SmemLayoutAtomD_, CopyOpR2S_, CopyAtomC_, CopyOpR2R_ &gt;::store</code> |
| <a id="decision-ba678db3b889"></a><code>flat_divide</code> | <code>flat_divide(gC, EpilogueTile{})；flat_divide(gD, EpilogueTile{})；flat_divide(cD_mn, EpilogueTile{}) → gC_epi；gD_epi；cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm90PtrArrayTmaWarpSpecialized&lt;StagesC_, StagesD_, FragmentSize_, ReuseSmemC_, DelayTmaStore_, NumEpilogueWarpGroups_ &gt;, CtaTileMNK_, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, FusionCallbacks_, CopyOpG2S_, SmemLayoutAtomC_, CopyOpS2R_, CopyOpS2G_, SmemLayoutAtomD_, CopyOpR2S_, CopyAtomC_, CopyOpR2R_ &gt;::store</code> |
| <a id="decision-0b750678fce7"></a><code>flat_divide</code> | <code>flat_divide(gC, EpilogueTile{})；flat_divide(tAcc, EpilogueTile{})；flat_divide( gD, EpilogueTile{})；flat_divide(cD_mn, EpilogueTile{}) → gC_epi；tAcc_epi；gD_epi；cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm100PtrArrayTmaWarpSpecialized&lt;StagesC_, StagesD_, FragmentSize_, ReuseSmemC_, DelayTmaStore_&gt;, CtaTileShape_, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, FusionCallbacks_, CopyOpT2R_, CopyOpG2S_, SmemLayoutAtomC_, CopyOpS2R_, CopyOpS2G_, SmemLayoutAtomD_, CopyOpR2S_, CopyOpR2R_ &gt;::store</code> |
| <a id="decision-6afc42c1a5e5"></a><code>flat_divide</code> | <code>flat_divide(gC_real, EpilogueTile{})；flat_divide(gC_imag, EpilogueTile{})；flat_divide(tAcc_real, EpilogueTile{})；flat_divide(tAcc_imag, EpilogueTile{})；flat_divide(gD_real, EpilogueTile{})；flat_divide(gD_imag, EpilogueTile{})；flat_divide(cD, EpilogueTile{}) → gC_real_epi；gC_imag_epi；tAcc_real_epi；tAcc_imag_epi；gD_real_epi；gD_imag_epi；cutlass::epilogue::collective::CollectiveEpilogue&lt; Sm100PtrArrayPlanarComplexTmaWarpSpecialized&lt;StagesC_, StagesD_, FragmentSize_, ReuseSmemC_, DelayTmaStore_&gt;, CtaTileShape_, EpilogueTile_, ElementC_, StrideC_, ElementD_, StrideD_, ThreadEpilogueOp_, CopyOpT2R_, CopyOpG2S_, SmemLayoutAtomC_, CopyOpS2R_, CopyOpS2G_, SmemLayoutAtomD_, CopyOpR2S_, CopyOpR2R_ &gt;::store</code> |
| <a id="decision-49212aca8331"></a><code>flat_divide</code> | <code>flat_divide(sVt, LDSM_divide_shape{})；flat_divide(sV, STSM_divide_shape{}) → flash::CollectiveMainloopFwdSm90::load</code> |
| <a id="decision-af36de37256b"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(Shape&lt;Int&lt;BlkSeqQ&gt;, _1&gt;{}) → kda::sm90::collective::CollectiveLoadVector::partition_SD</code> |
| <a id="decision-a3085becd53d"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(take&lt;0,2&gt;(TileShapeDSQ{}))；make_identity_tensor(take&lt;0,2&gt;(TileShapePDO{}))；make_identity_tensor(take&lt;0,2&gt;(TileShapeKQ{}))；make_identity_tensor(take&lt;0,2&gt;(TileShapeVDO{}))；make_identity_tensor(take&lt;0,2&gt;(TileShapeDSK{})) → cutlass::fmha::kernel::Sm100FmhaBwdKernelTmaWarpSpecialized::epilogue_clear；cutlass::fmha::kernel::Sm100FmhaBwdKernelTmaWarpSpecialized::epilogue；cST；cDPT；cDQ</code> |
| <a id="decision-29d2f9b2f17e"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(take&lt;0,2&gt;(TileShapeDSQ{}))；make_identity_tensor(take&lt;0,2&gt;(TileShapePDO{}))；make_identity_tensor(take&lt;0,2&gt;(TileShapeQK{}))；make_identity_tensor(take&lt;0,2&gt;(TileShapeDOV{}))；make_identity_tensor(take&lt;0,2&gt;(TileShapeDSK{})) → cutlass::fmha::kernel::Sm100FmhaBwdMlaKernelTmaWarpSpecialized::epilogue_clear；cutlass::fmha::kernel::Sm100FmhaBwdMlaKernelTmaWarpSpecialized::epilogue；cST；cDPT；cPT；cDQ</code> |
| <a id="decision-c00a5cec8a8f"></a><code>not</code> | <code>not args.allow_output_mismatch → len(tested_backends) &gt; 0 ∧ run_refcheck and has_reference_output ∧ i ∈ range(len(tested_backends)) ∧ num_different_elements_percentage &gt; mismatch_threshold_pct → 决定真/假分支</code> <br> <code>not args.allow_output_mismatch → len(tested_backends) &gt; 1 ∧ run_refcheck and has_reference_output ∧ i ∈ range(len(tested_backends)) ∧ num_different_elements &gt; 0 → 决定真/假分支</code> |
| <a id="decision-9a7e9e01cecf"></a><code>not</code> | <code>not args.allow_output_mismatch → len(tested_backends) &gt; 1 ∧ run_refcheck and has_reference_output ∧ i ∈ range(len(tested_outputs)) ∧ num_different_elements &gt; 0 → 决定真/假分支</code> <br> <code>not args.allow_output_mismatch → run_refcheck and outputs ∧ (backend, (out_values, out_indices)) ∈ outputs.items() ∧ num_diff_vals &gt; 0 or not idx_vals_match → 决定真/假分支</code> |
| <a id="decision-eb6a2f79f363"></a><code>not</code> | <code>not args.allow_output_mismatch → run_refcheck and outputs ∧ (backend, output) ∈ outputs.items() ∧ not 〈x〉 → 决定真/假分支；x 取 mask_match、matches</code> <br> <code>not args.allow_output_mismatch → run_refcheck and outputs ∧ (backend, output) ∈ outputs.items() ∧ num_diff &gt; 0 → 决定真/假分支</code> <br> <code>not args.allow_output_mismatch → run_refcheck and outputs ∧ (backend, output) ∈ outputs.items() ∧ pct_diff &gt; 0.01 → 决定真/假分支</code> |
| <a id="decision-9cf6826efa86"></a><code>not</code> | <code>not args.allow_output_mismatch → run_refcheck and outputs ∧ (backend, output) ∈ outputs.items() ∧ ¬(not mask_match) ∧ unmasked_positions.any() ∧ num_diff &gt; 0 → 决定真/假分支</code> <br> <code>not has_sm90 and (not has_sm100) and (not has_sm120) and (not has_sm121) → 决定真/假分支</code> <br> <code>not is_compute_capability_supported(capability) → not skip_check ∧ ¬(has_backend_choices()) → 决定真/假分支</code> <br> <code>not isinstance(executor.capabilities, BackendCapabilities) → 决定真/假分支</code> |
| <a id="decision-852ef50c490f"></a><code>not</code> | <code>not suitable_auto_backends(capability, **kwargs_with_defaults) → not skip_check ∧ has_backend_choices() ∧ backend == 'auto' → 决定真/假分支</code> |
| <a id="decision-348a56cf382b"></a><code>op.arch</code> | <code>op.arch == 100 and op.epi_schedule == EpilogueScheduleType.PtrArrayNoSmemWarpSpecialized1Sm → op.act_type == e2m1 or op.weight_type == e2m1 → 决定真/假分支</code> <br> <code>op.arch == 100 and op.epi_schedule == EpilogueScheduleType.PtrArrayNoSmemWarpSpecialized1Sm → op.is_mx_fpx → 决定真/假分支</code> |
| <a id="decision-7f3b21f7bdd2"></a><code>op.epi_schedule</code> | <code>op.epi_schedule is not None and op.epi_schedule != EpilogueScheduleType.NoSmemWarpSpecialized → 决定真/假分支</code> |
| <a id="decision-eb0c8609c251"></a><code>pytest.mark.skip</code> | <code>pytest.mark.skip(reason='SM100-only test: skip on non-SM100 devices') → skip_non_sm100</code> <br> <code>pytest.mark.skip(reason='SM90-only test: skip on SM100') → skip_on_sm100</code> <br> <code>pytest.mark.skip(reason='needs sm_100+') → item ∈ items ∧ 'arch_blackwell' in item.keywords and cc &lt; (10, 0) → pytest_collection_modifyitems</code> |
| <a id="decision-db1ca173a9ec"></a><code>r2p_bitmask_above</code> | <code>r2p_bitmask_above(row_limit, s) → ¬(const_expr(not mask_causal and (not mask_local) and (mask_mod is not None))) ∧ ¬(const_expr(not mask_causal and (not mask_local))) ∧ const_expr(mask_causal) ∧ ¬(const_expr(not r2p)) → AttentionMask.apply_mask_sm100_transposed</code> |
| <a id="decision-7e7280af34ed"></a><code>r2p_bitmask_below</code> | <code>r2p_bitmask_below(col_limit_right, s) → ¬(const_expr(not mask_causal and (not mask_local) and (mask_mod is None))) ∧ ¬(const_expr(not mask_causal and (not mask_local) and (mask_mod is not None))) ∧ const_expr(mask_causal) ∧ ¬(const_expr(not r2p)) → AttentionMask.apply_mask_sm100</code> |
| <a id="decision-345fc9b79365"></a><code>r2p_bitmask_below</code> | <code>r2p_bitmask_below(col_limit_right, s) → ¬(const_expr(rBitmask is not None)) ∧ ¬(const_expr(not mask_causal and (not mask_local) and (mask_mod is None))) ∧ ¬(const_expr(not mask_causal and (not mask_local) and (mask_mod is not None))) ∧ const_expr(mask_causal) ∧ ¬(const_expr(not r2p)) → AttentionMask.apply_mask_sm100</code> |
| <a id="decision-0e02b4ea4cb8"></a><code>r2p_bitmask_below</code> | <code>r2p_bitmask_below(seqlenk_col_limit, s) → const_expr(not mask_causal and (not mask_local) and (mask_mod is None)) ∧ const_expr(mask_seqlen) ∧ ¬(const_expr(not r2p)) → AttentionMask.apply_mask_sm100</code> <br> <code>r2p_bitmask_below(seqlenk_col_limit, s) → ¬(const_expr(rBitmask is not None)) ∧ const_expr(not mask_causal and (not mask_local) and (mask_mod is None)) ∧ const_expr(mask_seqlen) ∧ ¬(const_expr(not r2p)) → AttentionMask.apply_mask_sm100</code> |
| <a id="decision-758fb22138a9"></a><code>right_inverse</code> | <code>right_inverse(args.tiled_copy.get_layoutS_TV())；right_inverse(args.tiled_copy.get_layoutD_TV())；right_inverse(lane_layout_MN)；right_inverse(warp_layout_MN) → (ReferenceSrc) → cutlass::epilogue::fusion::Sm90RowReduction::get_consumer_store_callbacks；inv_lane_layout_MN；inv_warp_layout_MN；(ReferenceSrc) → cutlass::epilogue::fusion::Sm90ColReduction::get_consumer_store_callbacks</code> |
| <a id="decision-c476aa494d9b"></a><code>right_inverse</code> | <code>right_inverse(make_layout(get&lt;0&gt;(epi_tile))) → cutlass::epilogue::collective::detail::sm100_get_epilogue_smem_swizzle_layout_atom</code> |
| <a id="decision-48b86dda12de"></a><code>self._dist.barrier</code> | <code>self._dist.barrier(group=self._group) → TorchDistBackend.barrier</code> |
| <a id="decision-889bdd89b4dc"></a><code>self.minimum_compute_capability</code> | <code>self.minimum_compute_capability &gt;= 90 → 决定真/假分支</code> |
| <a id="decision-45c0cbc0c133"></a><code>set</code> | <code>set(values).intersection(by_shape) → outer ∈ range(repetitions) ∧ (index, step) ∈ enumerate(schedule) ∧ batch ∈ batches → 决定真/假分支</code> |
| <a id="decision-83e01ad4e956"></a><code>sm100_arch_flags</code> | <code>&#91;&#93; → not DISABLE_SM100 or not DISABLE_SM103 → sm100_arch_flags</code> |
| <a id="decision-dd068489994b"></a><code>sm90_arch_flags</code> | <code>&#91;'-gencode', 'arch=compute_90a,code=sm_90a', '-DCULA_SM90A_ENABLED'&#93; → not DISABLE_SM90 → sm90_arch_flags</code> |

固定源码示例。[mask.py L412](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/mask.py#L412) · [mask.py L484](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/mask.py#L484)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-40f7b4839fd4"></a><code>BarrierFlagCount</code> | <code>256 → BarrierFlagCount</code> |
| <a id="decision-1ff5699d2caa"></a><code>__atomic_fetch_add</code> | <code>__atomic_fetch_add(&amp;ctx-&gt;collPoolBase, 1, __ATOMIC_RELAXED) → (!taskEventQueueEmpty(obj)) ∧ (base-&gt;type == ncclProfileColl) → resetTaskEvents</code> <br> <code>__atomic_fetch_add(&amp;ctx-&gt;p2pPoolBase, 1, __ATOMIC_RELAXED) → (!taskEventQueueEmpty(obj)) ∧ (base-&gt;type == ncclProfileColl) ∧ (base-&gt;type == ncclProfileP2p) → resetTaskEvents</code> |
| <a id="decision-fa484c42ec5c"></a><code>__atomic_load_n</code> | <code>__atomic_load_n(&amp;event-&gt;base.refCount, __ATOMIC_RELAXED) → (type == ncclProfileGroup) ∧ (type == ncclProfileColl) → debugEvent</code> <br> <code>__atomic_load_n(&amp;event-&gt;base.refCount, __ATOMIC_RELAXED) → (type == ncclProfileGroup) ∧ (type == ncclProfileColl) ∧ (type == ncclProfileP2p) → debugEvent</code> <br> <code>__atomic_load_n(&amp;event-&gt;refCount, __ATOMIC_RELAXED) → (type == ncclProfileGroup) → debugEvent</code> |
| <a id="decision-15f13a6dd04b"></a><code>__atomic_load_n</code> | <code>__atomic_load_n(&amp;ncclProfilerEventMask, __ATOMIC_RELAXED) → (COMPILER_EXPECT(ncclProfiler != NULL, 0)) ∧ (__atomic_load_n(&amp;ncclProfilerEventMask, __ATOMIC_RELAXED) &amp; ceCollMask) → ncclProfilerStartCeCollEvent</code> <br> <code>__atomic_load_n(&amp;ncclProfilerEventMask, __ATOMIC_RELAXED) → (COMPILER_EXPECT(ncclProfiler != NULL, 0)) ∧ (args &amp;&amp; args-&gt;ceCollProfHandle &amp;&amp; (__atomic_load_n(&amp;ncclProfilerEventMask, __ATOMIC_RELAXED) &amp; ncclProfileCeSync)) → ncclProfilerStartCeSyncEvent</code> |
| <a id="decision-bb79181817e2"></a><code>__atomic_load_n</code> | <code>__atomic_load_n(&amp;ncclProfilerEventMask, __ATOMIC_RELAXED) → (COMPILER_EXPECT(ncclProfiler != NULL, 0)) ∧ (args &amp;&amp; args-&gt;ceCollProfHandle) ∧ (__atomic_load_n(&amp;ncclProfilerEventMask, __ATOMIC_RELAXED) &amp; ncclProfileCeBatch) → ncclProfilerStartCeBatchEvent</code> |
| <a id="decision-52d338a96918"></a><code>_atomic_json</code> | <code>_atomic_json(result_path, payload) → run</code> |
| <a id="decision-f7758174f025"></a><code>_cuda_rt.cudaStreamCreate.argtypes</code> | <code>&#91;ctypes.POINTER(ctypes.c_void_p)&#93; → _cuda_rt.cudaStreamCreate.argtypes</code> |
| <a id="decision-2abfbf77db3f"></a><code>_cuda_rt.cudaStreamSynchronize.argtypes</code> | <code>&#91;ctypes.c_void_p&#93; → _cuda_rt.cudaStreamSynchronize.argtypes</code> |
| <a id="decision-f1768f92a041"></a><code>a_stage_idx</code> | <code>(a_stage_idx + 1) % self.a_stage → ¬(warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids) ∧ ¬(warp_idx == self.load_warp_id) ∧ warp_idx == self.mma_warp_id ∧ wu_iter ∈ cutlass.range(0, num_iters, unroll=0) → a_stage_idx</code> |
| <a id="decision-23ce5ffc3ac4"></a><code>archives</code> | <code>(*archives, baseline_archive) → kind == 'run' ∧ args.baseline_commit ∧ baseline_archive is not None → archives</code> |
| <a id="decision-5f59640595f8"></a><code>atomicAdd</code> | <code>atomicAdd(&amp;(y&#91;a&#91;idx&#93;&#93;), 1)；atomicAdd(&amp;(y&#91;reg_a.x&#93;), 1)；atomicAdd(&amp;(y&#91;reg_a.y&#93;), 1)；atomicAdd(&amp;(y&#91;reg_a.z&#93;), 1)；atomicAdd(&amp;(y&#91;reg_a.w&#93;), 1) → (idx &lt; N) → histogram_i32_kernel；(idx &lt; N) → histogram_i32x4_kernel</code> <br> <code>atomicAdd(&amp;buf&#91;0&#93;, n)；atomicAdd(&amp;buf&#91;0&#93;, -n) → last；(last &gt;= synclog_cap) → cutlass::arch::* synclog_alloc</code> <br> <code>atomicAdd(&amp;counter&#91;ibatch&#93;, 1) → (tid == 0) → s_prev</code> <br> <code>atomicAdd(&amp;dst, src) → cute::TypedAtomicAdd::copy</code> |
| <a id="decision-150040fc7e57"></a><code>atomicAdd</code> | <code>atomicAdd(&amp;num_tokens_per_group_ptr&#91;iexpert - start_expert&#93;, 1)；atomicAdd(&amp;s_num_tokens_per_group&#91;iexpert - start_expert&#93;, 1) → ((idx &lt; total_num_topk)) ∧ ((iexpert &gt;= start_expert) &amp;&amp; (iexpert &lt; end_expert)) → hpc::fuse_moe::kernels::blockwise_count_tokens_kernel；i &lt; total_num_topk ∧ ((iexpert &gt;= start_expert) &amp;&amp; (iexpert &lt; end_expert)) → hpc::fuse_moe::kernels::blockwise_count_kernel；(iblock &lt; num_block_for_copy) ∧ (itopk &lt; total_num_topk) ∧ ((iexpert &gt;= start_expert) &amp;&amp; (iexpert &lt; end_expert)) ∧ (ilane == 0) → pos_in_expert</code> |
| <a id="decision-6b4f8df04e74"></a><code>atomicAdd</code> | <code>atomicAdd(&amp;params.tile_counters&#91;m&#93;, 1) → (not IsAtomic &amp;&amp; FinalReduction) ∧ (thread_idx == 0) → *prev_tile_count</code> <br> <code>atomicAdd(&amp;params.tile_counters&#91;n&#93;, 1)；atomicAdd(&amp;params.tile_counters&#91;m&#93;, 1) → (not IsAtomic &amp;&amp; FinalReduction) ∧ (thread_idx == 0) → *prev_tile_count</code> |
| <a id="decision-e56183498f5b"></a><code>atomicAdd</code> | <code>atomicAdd(&amp;seqlens_ptr&#91;iexpert - start_expert&#93;, 1)；atomicAdd(&amp;seqlens_shm&#91;iexpert - start_expert&#93;, 1) → ((idx &lt; total_num_topk)) ∧ ((iexpert &gt;= start_expert) &amp;&amp; (iexpert &lt; end_expert)) → hpc::fuse_moe::kernels::count_seq_kernel；i &lt; total_num_topk ∧ ((iexpert &gt;= start_expert) &amp;&amp; (iexpert &lt; end_expert)) → hpc::fuse_moe::kernels::count_seq_and_cuseq_kernel；(iblock &lt; num_block_for_copy) ∧ (itopk &lt; total_num_topk) ∧ ((iexpert &gt;= start_expert) &amp;&amp; (iexpert &lt; end_expert)) ∧ (ilane == 0) → pos_in_expert</code> |
| <a id="decision-aea3479ebc14"></a><code>atomicAdd</code> | <code>atomicAdd(&amp;seqlens_shm&#91;iexpert - start_expert&#93;, 1)；atomicAdd(&amp;seqlens_ptr&#91;i&#93;, cnt)；atomicAdd(&amp;counter_shm&#91;my_local_expert&#93;, 1)；atomicAdd(&amp;seqlens_ptr&#91;e&#93;, cnt)；atomicAdd(&amp;seqlens_shm&#91;local_expert&#93;, 1) → (idx &lt; total_num_topk) ∧ ((iexpert &gt;= start_expert) &amp;&amp; (iexpert &lt; end_expert)) → hpc::fuse_moe_cp_async::kernels::count_seq_kernel；i &lt; num_expert ∧ (cnt &gt; 0) → hpc::fuse_moe_cp_async::kernels::count_seq_kernel；(blockIdx.x &lt; num_topk_blocks) ∧ (idx &lt; total_num_topk) ∧ ((iexpert &gt;= start_expert) &amp;&amp; (iexpert &lt; end_expert)) → my_local_pos；(blockIdx.x &lt; num_topk_blocks) ∧ e &lt; num_expert ∧ (cnt &gt; 0) → base；i &lt; total_num_topk ∧ ((iexpert &gt;= start_expert) &amp;&amp; (iexpert &lt; end_expert)) → hpc::fuse_moe_cp_async::kernels::count_and_build_kernel；i &lt; total_num_topk ∧ ((iexpert &gt;= start_expert) &amp;&amp; (iexpert &lt; end_expert)) → slot</code> |
| <a id="decision-c3194f865593"></a><code>atomicAdd</code> | <code>atomicAdd(&amp;sm_aware_sched&#91;linear_bid&#93;, 1)；atomicAdd(&amp;sm_aware_sched&#91;num_SMs + op&#93;, 1)；atomicAdd(&amp;sm_aware_sched&#91;num_SMs + 1&#93;, 1)；atomicAdd(&amp;sm_aware_sched&#91;num_SMs + 0&#93;, 1) → (threadIdx.x == 0) ∧ (prefill_slots &lt;= decode_slots) → flashinfer::BatchPODWithKVCacheTensorKernel；(threadIdx.x == 0) → linear_bid；(threadIdx.x == 0) ∧ (op == 0 &amp;&amp; linear_bid &gt;= prefill_slots) → linear_bid；(threadIdx.x == 0) ∧ (op == 0 &amp;&amp; linear_bid &gt;= prefill_slots) ∧ (op == 1 &amp;&amp; linear_bid &gt;= decode_slots) → linear_bid</code> |
| <a id="decision-93c185907df8"></a><code>atomicAdd</code> | <code>atomicAdd(&amp;tbAssign&#91;linear_bid&#93;, 1)；atomicAdd(&amp;tbAssign&#91;num_SMs + op&#93;, 1)；atomicAdd(&amp;tbAssign&#91;num_SMs + 1&#93;, 1)；atomicAdd(&amp;tbAssign&#91;num_SMs + 0&#93;, 1) → (threadIdx.x == 0) ∧ (prefill_slots &lt;= decode_slots) → flashinfer::PODWithKVCacheTensorKernel；(threadIdx.x == 0) → linear_bid；(threadIdx.x == 0) ∧ (op == 0 &amp;&amp; linear_bid &gt;= prefill_slots) → linear_bid；(threadIdx.x == 0) ∧ (op == 0 &amp;&amp; linear_bid &gt;= prefill_slots) ∧ (op == 1 &amp;&amp; linear_bid &gt;= decode_slots) → linear_bid</code> |
| <a id="decision-15bcbd1acd2d"></a><code>atomicAdd</code> | <code>atomicAdd(&amp;tdQgdQaccum(i), acc_dq(i)) → m_block &gt;= m_block_min ∧ (!Is_last) ∧ (!Seq_parallel) ∧ i &lt; size(acc_dq) → FLASH_NAMESPACE::compute_dq_dk_dv_1colblock</code> <br> <code>atomicAdd(&amp;tdVgdV_atomic(i), tdVrdV_atomic(i))；atomicAdd(&amp;tdKgdK_atomic(i), tdKrdK_atomic(i)) → (Use_TMA) ∧ i &lt; size(tdVrdV_atomic) → flash::CollectiveEpilogueBwdGQA::store；(Use_TMA) ∧ i &lt; size(tdKrdK_atomic) → flash::CollectiveEpilogueBwdGQA::store</code> |
| <a id="decision-93dd03162277"></a><code>atomicAdd</code> | <code>atomicAdd(counter_ptr, 1) → (threadIdx.x == 0) → flashinfer::trtllm_allreduce_fusion::SyncComm::SyncComm；(threadIdx.x == 0) → flashinfer::trtllm_allreduce_fusion::LamportComm::LamportComm</code> <br> <code>atomicAdd(mFlagAccessPtr, 1) → (tid == 0) → flashinfer::trtllm_mnnvl_allreduce::utils::LamportFlags::arriveCounter</code> <br> <code>atomicAdd(ptr, data) → cutlass::atomic_add::operator；cutlass::atomic_add&lt;double&gt;::operator</code> <br> <code>atomicAdd(ptr, val) → cutlass::GenericBarrier::red_release</code> |
| <a id="decision-abfcc43fccbe"></a><code>atomicAdd</code> | <code>atomicAdd(recvStats + localExpertIdx, numRecvTokens)；atomicAdd(reinterpret_cast&lt;unsigned long long*&gt;(waitStats + srcRank), waitRecvCost)；atomicAdd(expertCnt + dstExpertIdx, 1)；atomicAdd(outCnt + localExpertIdx, numRecvTokens) → (recvStats != nullptr) → nccl_ep::internode_ll::waitForRecvTokens；(waitStats != nullptr) → nccl_ep::internode_ll::waitForRecvTokens；(warpId &lt; numWarps - 1) ∧ tokenIdx &lt; numTokens ∧ (dstExpertIdx &gt;= 0) → nccl_ep::internode_ll::；(responsibleExpertIdx &lt; numExperts) ∧ (subWarpId == 1 and laneId == 0) → recvTokenBeginIdx；(waitStats != nullptr) → nccl_ep::internode_ll::waitForRecvFlag</code> |
| <a id="decision-29444095ac15"></a><code>atomicAdd</code> | <code>atomicAdd(split_flag, 1) → (idx &gt;= kMathThreads) ∧ (!is_split) ∧ (idx == 0) → hpc::attention::decode::kernels::smallm_attention_decode_bf16_static_splitk_kernel</code> <br> <code>atomicAdd(split_flag, 1) → (idx &gt;= kMathThreads) ∧ (idx_in_warpgroup == 0) → hpc::attention::decode::kernels::smallm_attention_decode_fp8_qkpertoken_perhead_vperhead_static_splitk_kernel</code> |
| <a id="decision-6bde354cfe46"></a><code>atomicAdd</code> | <code>atomicAdd(y, prod) → (tid == 0) → dot_prod_f32_f32_kernel；(tid == 0) → dot_prod_f32x4_f32_kernel；(tid == 0) → dot_prod_f16_f32_kernel；(tid == 0) → dot_prod_f16x2_f32_kernel；(tid == 0) → dot_prod_f16x8_pack_f32_kernel</code> |
| <a id="decision-da62f4718b5d"></a><code>atomicAdd</code> | <code>atomicAdd(y, sum)；atomicAdd(y, __bfloat162float(sum))；atomicAdd(y, __half2float(sum)) → (tid == 0) → block_all_reduce_sum_f32_f32_kernel；(tid == 0) → block_all_reduce_sum_f32x4_f32_kernel；(tid == 0) → block_all_reduce_sum_f16_f16_kernel；(tid == 0) → block_all_reduce_sum_f16_f32_kernel；(tid == 0) → block_all_reduce_sum_f16x2_f32_kernel；(tid == 0) → block_all_reduce_sum_f16x2_f16_kernel；(tid == 0) → block_all_reduce_sum_f16x8_pack_f16_kernel；(tid == 0) → block_all_reduce_sum_f16x8_pack_f32_kernel；(tid == 0) → block_all_reduce_sum_bf16_bf16_kernel；(tid == 0) → block_all_reduce_sum_bf16_f32_kernel；(tid == 0) → block_all_reduce_sum_bf16x2_bf16_kernel；(tid == 0) → block_all_reduce_sum_bf16x2_f32_kernel；(tid == 0) → block_all_reduce_sum_bf16x8_pack_bf16_kernel；(tid == 0) → block_all_reduce_sum_bf16x8_pack_f32_kernel；(tid == 0) → block_all_reduce_sum_fp8_e4m3_f16_kernel；(tid == 0) → block_all_reduce_sum_fp8_e5m2_f16_kernel；(tid == 0) → block_all_reduce_sum_fp8_e4m3x16_pack_f16_kernel；(tid == 0) → block_all_reduce_sum_fp8_e5m2x16_pack_f16_kernel；(tid == 0) → block_all_reduce_sum_i8_i32_kernel；(tid == 0) → block_all_reduce_sum_i8x16_pack_i32_kernel</code> |
| <a id="decision-c4d7272e600c"></a><code>atomicAdd</code> | <code>atomicAdd(y, sum)；atomicAdd(y, prod)；atomicAdd(&amp;(y&#91;a&#91;idx&#93;&#93;), 1)；atomicAdd(&amp;(y&#91;reg_a.x&#93;), 1)；atomicAdd(&amp;(y&#91;reg_a.y&#93;), 1)；atomicAdd(&amp;(y&#91;reg_a.z&#93;), 1)；atomicAdd(&amp;(y&#91;reg_a.w&#93;), 1)；atomicAdd(total, sum) → (tid == 0) → block_all_reduce_sum；(tid == 0) → block_all_reduce_sum_vec4；(tid == 0) → dot；(tid == 0) → dot_vec4；(idx &lt; N) → histogram；(idx &lt; N) → histogram_vec4；(tid == 0) → softmax；(tid == 0) → softmax_v2；(tid == 0) → softmax_v2_vec4</code> |
| <a id="decision-7e3bf686b19f"></a><code>atomicAdd</code> | <code>atomicAdd(y, val)；atomicAdd(y, prod)；atomicAdd(&amp;(y&#91;a&#91;idx&#93;&#93;), 1) → (tid == 0) → block_reduce_all；(tid == 0) → dot；(tid == 0) → dot_vec4；(idx &lt; N) → histogram</code> |
| <a id="decision-22d275e93658"></a><code>atomicCAS</code> | <code>atomicCAS((unsigned long long int *)&amp;ready_index, (unsigned long long int)from_wqe_idx, (unsigned long long int)(to_wqe_idx + 1)) → (resource_sharing_mode == DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE) ∧ (resource_sharing_mode == DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA) ∧ (resource_sharing_mode == DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU) ∧ (ready_mode == DOCA_GPUNETIO_VERBS_READY_MODE_DEFAULT &#124;&#124; ready_mode == DOCA_GPUNETIO_VERBS_READY_MODE_ATOMIC_CAS) ∧ (atomicCAS((unsigned long long int *)&amp;ready_index, (unsigned long long int)from_wqe_idx, (unsigned long long int)(to_wqe_idx + 1)) != (unsigned long long int)from_wqe_idx) → doca_gpu_dev_common_mark_wqes_ready</code> |
| <a id="decision-9139f5cb1b10"></a><code>atomicCAS</code> | <code>atomicCAS(flag_ptr, val, 0) → (thread_idx == 0) ∧ (atomicCAS(flag_ptr, val, 0) != val) → cutlass::GenericBarrier::wait_eq_reset</code> <br> <code>atomicCAS(lock, 0, 1) → (atomicCAS(lock, 0, 1) != 0) → hybrid_ep::acquire_lock</code> |
| <a id="decision-aa2c59412124"></a><code>atomicCAS</code> | <code>atomicCAS(lock, 0, 1) → (resource_sharing_mode == DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE) ∧ (resource_sharing_mode == DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA) ∧ (resource_sharing_mode == DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU) ∧ (atomicCAS(lock, 0, 1) != 0) → doca_gpu_dev_verbs_lock</code> |
| <a id="decision-d30c2a047e44"></a><code>atomicCAS</code> | <code>atomicCAS(ptr_, original, updated)；atomicCAS(&amp;((*ptr_)&#91;low_storage_unit_idx_&#93;), original_low_bits, update_low_bits)；atomicCAS(&amp;((*ptr_)&#91;high_storage_unit_idx_&#93;), original_high_bits, update_high_bits)；atomicCAS(&amp;((*ptr_)&#91;low_storage_unit_idx_&#93;), original, updated) → original；(high_storage_unit_idx_ != low_storage_unit_idx_) → original_low_bits；(high_storage_unit_idx_ != low_storage_unit_idx_) → original_high_bits；(high_storage_unit_idx_ != low_storage_unit_idx_) → original</code> |
| <a id="decision-2b0d5790c1c7"></a><code>atomicCAS</code> | <code>atomicCAS(ptr_int, assumed_int, __double_as_longlong(update)) → old_int</code> |
| <a id="decision-f2550ab4719c"></a><code>atomicExch</code> | <code>atomicExch(ptr, val) → flashinfer::sampling::st_release</code> <br> <code>atomicExch(rankMask + srcRank, 1) → (waitRecvCost &gt; NUM_TIMEOUT_CYCLES) → nccl_ep::internode_ll::waitForRecvTokens；(waitRecvCost &gt; NUM_TIMEOUT_CYCLES) → nccl_ep::internode_ll::waitForRecvFlag</code> |
| <a id="decision-d70aa441e550"></a><code>atomicInc</code> | <code>atomicInc(&amp;counter-&gt;finishedBlockCnt, gridDim.x - 1) → (threadIdx.x == 0) → finished</code> |
| <a id="decision-708a724a4bbe"></a><code>atomicMax</code> | <code>atomicMax(&amp;shmem-&gt;localAccSize, localAccSize)；atomicMax(&amp;peer-&gt;accSize, ps-&gt;sendOffset + nelem + (step+ps-&gt;stepOffset)*peer-&gt;connStepSize)；atomicMax(&amp;peer-&gt;accSize, ps-&gt;recvOffset + nelem + (step+ps-&gt;stepOffset)*peer-&gt;connStepSize) → (ps-&gt;sendDim &lt; 0 &amp;&amp; (flags &amp; RoleOutput)) → Primitives&lt; T, RedOp, Fan, Direct, ProtoSimple&lt;SlicePerChunk, StepPerSlice, Unroll, MultimemSrcs, MultimemDsts&gt;, P2p, isNetOffload &gt;::patReduce；(ps-&gt;sendDim &gt;= 0 &amp;&amp; (flags &amp; RoleWaitSend)) → Primitives&lt; T, RedOp, Fan, Direct, ProtoSimple&lt;SlicePerChunk, StepPerSlice, Unroll, MultimemSrcs, MultimemDsts&gt;, P2p, isNetOffload &gt;::patReduce；(ps-&gt;recvDim &lt; 0 &amp;&amp; (flags &amp; RoleInput)) → Primitives&lt; T, RedOp, Fan, Direct, ProtoSimple&lt;SlicePerChunk, StepPerSlice, Unroll, MultimemSrcs, MultimemDsts&gt;, P2p, isNetOffload &gt;::patCopy；(ps-&gt;recvDim &gt;= 0 &amp;&amp; (flags &amp; RoleWaitRecv)) → Primitives&lt; T, RedOp, Fan, Direct, ProtoSimple&lt;SlicePerChunk, StepPerSlice, Unroll, MultimemSrcs, MultimemDsts&gt;, P2p, isNetOffload &gt;::patCopy</code> |
| <a id="decision-e994f6b03da3"></a><code>atomicMax</code> | <code>atomicMax((int *)addr, __float_as_int(value)) → atomicMaxFloat</code> <br> <code>atomicMax(ptr, value)；atomicMax((int*)ptr, __float_as_int(value)) → 返回给调用者；cutlass::atomic_maximum&lt;float&gt;::operator</code> |
| <a id="decision-d4d42826e4cf"></a><code>atomicMax</code> | <code>atomicMax(reinterpret_cast&lt;int*&gt;(&amp;sm.w_head_sc_all&#91;vc * HPB + gid&#93;), __float_as_int(fmaxf(ws00, ws01)))；atomicMax(reinterpret_cast&lt;int*&gt;(&amp;sm.w_head_sc_all&#91;vc * HPB + gid + 8&#93;), __float_as_int(fmaxf(ws10, ws11)))；atomicMax( reinterpret_cast&lt;int*&gt;(&amp;sm.w_head_sc_all()&#91;g * SMG::WSC_GRP_STRIDE + vc * HPB + gid&#93;), __float_as_int(fmaxf(ws00, ws01)))；atomicMax(reinterpret_cast&lt;int*&gt;( &amp;sm.w_head_sc_all()&#91;g * SMG::WSC_GRP_STRIDE + vc * HPB + gid + 8&#93;), __float_as_int(fmaxf(ws10, ws11))) → (wy == 2) ∧ ti &lt; actual_ni ∧ vc &lt; CT::N_V_CHUNKS → sparse_mla_prefill_kernel；(wy == 2) ∧ ti &lt; loop_bound ∧ g &lt; MG_N_HG ∧ vc &lt; CT::N_V_CHUNKS → prefill_mg_impl</code> |
| <a id="decision-b14713df3250"></a><code>atomicMax</code> | <code>atomicMax(reinterpret_cast&lt;int*&gt;(addr), __float_as_int(value)) → atomicMaxFloat</code> |
| <a id="decision-7a227b53a5fa"></a><code>atomicMin</code> | <code>atomicMin(&amp;(temp_storage-&gt;sampled_id), (i * BLOCK_THREADS + tx) * VEC_SIZE + j) → (aggregate + aggregate_local &gt; u) ∧ j &lt; VEC_SIZE ∧ (greater_than_u_diff&#91;j&#93;) → flashinfer::sampling::DeviceSamplingFromProb</code> <br> <code>atomicMin((unsigned int *)addr, __float_as_uint(value)) → atomicMaxFloat</code> <br> <code>atomicMin((unsigned int*)ptr, __float_as_uint(value)) → cutlass::atomic_maximum&lt;float&gt;::operator</code> <br> <code>atomicMin(reinterpret_cast&lt;uint32_t*&gt;(addr), __float_as_uint(value)) → atomicMax</code> |
| <a id="decision-e840f9f020ba"></a><code>atomicOr</code> | <code>atomicOr(reinterpret_cast&lt;unsigned int*&gt;(word_addr), bit_mask) → (ilane == 0) ∧ (penalty_mask != nullptr &amp;&amp; slot_id != nullptr &amp;&amp; tok &gt;= 0) ∧ (rp &gt; 0.f) → hpc::sampler::fused_sampler_kernels::stage2_kernel</code> |
| <a id="decision-9846c82db7ef"></a><code>atomic_thread_fence</code> | <code>atomic_thread_fence(memory_order_release) → wc_store_fence</code> |
| <a id="decision-f554d2d429b6"></a><code>barrier</code> | <code>barrier() → sync_workers</code> |
| <a id="decision-8ceb1771318a"></a><code>barrier_fn</code> | <code>barrier_fn() → i ∈ range(2) ∧ barrier_comm_profiling ∧ barrier_fn is not None → bench_kineto</code> |
| <a id="decision-21821ff842f2"></a><code>bidx_in_cluster</code> | <code>(Int32(0), Int32(0)) → const_expr(block_zero_only or cute.size(self.params.cluster_shape_mnk, loc=loc, ip=ip) == 1) → bidx_in_cluster</code> |
| <a id="decision-da9a124582a5"></a><code>buffer.barrier</code> | <code>buffer.barrier() → return_recv_hook ∈ (False, True) → test_main</code> <br> <code>buffer.barrier() → test_main.test_barrier</code> |
| <a id="decision-426feb2ef61c"></a><code>click.option</code> | <code>click.option('--pp', type=int, help='Pipeline parallelism size')(func) → func</code> |
| <a id="decision-386ec8cf9278"></a><code>cluster_idx</code> | <code>(bidx // params.cluster_shape_mnk&#91;0&#93;, bidy // params.cluster_shape_mnk&#91;1&#93;, bidz // params.cluster_shape_mnk&#91;2&#93;) → ¬(const_expr(params.persistence_mode == PersistenceMode.STATIC)) ∧ ¬(const_expr(params.persistence_mode == PersistenceMode.DYNAMIC)) ∧ const_expr(params.persistence_mode == PersistenceMode.CLC) → cluster_idx</code> |
| <a id="decision-271e5cbbf178"></a><code>coalesce</code> | <code>coalesce(tC_rAux(_,_,_,iter_idx%Stages))；coalesce(tC_rRow) → cutlass::epilogue::threadblock::VisitorAuxLoad::Callbacks::visit；cutlass::epilogue::threadblock::VisitorRowBroadcast::Callbacks::visit</code> |
| <a id="decision-3f3f9cf5dcf1"></a><code>command.add_argument</code> | <code>command.add_argument('phase', choices=sorted(PHASES)) → name ∈ ('phase-start', 'phase-end') → main</code> |
| <a id="decision-1eb458a7f777"></a><code>composition</code> | <code>composition(layout, make_tuple(_, _, _, make_layout(stages))) → 返回给调用者</code> <br> <code>composition(layout, make_tuple(_, _, make_layout(stages))) → 返回给调用者</code> <br> <code>composition(layout, prepend&lt;decltype(rank(layout))::value&gt;(make_layout(stages), _)) → 返回给调用者</code> |
| <a id="decision-915a7b8ad135"></a><code>current_revision</code> | <code>current_revision(staged) != revision → 决定真/假分支</code> |
| <a id="decision-12a99520bf4e"></a><code>dist.barrier</code> | <code>dist.barrier() → dist_print</code> |
| <a id="decision-b430aae4c082"></a><code>dist_rt.barrier</code> | <code>dist_rt.barrier() → (tp_ix, handles) ∈ enumerate(tp_handles) → SequentialCTPerftest.run</code> <br> <code>dist_rt.barrier() → CTPerftest._share_md</code> <br> <code>dist_rt.barrier(timeout_sec=None) → iter_ix ∈ range(self.n_iters) → SequentialCTPerftest.run</code> <br> <code>dist_rt.barrier(tp.ranks()) → ¬(senders_only) → CTPerftest._barrier_tp</code> <br> <code>dist_rt.barrier(tp.senders_ranks()) → senders_only → CTPerftest._barrier_tp</code> |
| <a id="decision-154560e9ff7a"></a><code>epilogue_barrier.arrive_and_wait</code> | <code>epilogue_barrier.arrive_and_wait() → const_expr(has_async_data) → ComposableEpiMixin.epi_begin</code> |
| <a id="decision-ade762dbc3dd"></a><code>get_cuda_device</code> | <code>get_cuda_device(device) → stream is None → device</code> <br> <code>get_cuda_device(device) → ¬(stream is None) ∧ ¬(isinstance(stream, Stream)) ∧ ¬(isinstance(stream, int)) → device</code> |
| <a id="decision-aa051ae36a93"></a><code>kernel&#91;'metrics'&#93;&#91;counter&#93;</code> | <code>{'value': float(row&#91;'Counter_Value'&#93;), 'unit': ''} → path ∈ sorted(directory.rglob('*_counter_collection.csv')) ∧ row ∈ csv.DictReader(stream) ∧ kernel is not None and counter in counters → kernel&#91;'metrics'&#93;&#91;counter&#93;</code> |
| <a id="decision-01676554c08a"></a><code>left_inverse</code> | <code>left_inverse(layout_asC) → (idx &gt;= 256) → hpc::attention::kernels::attention_prefill_bf16_warp_specialization_kernel；(idx &gt;= 256) → hpc::attention::kernels::attention_with_kvcache_prefill_bf16_warp_specialization_kernel；hpc::attention::kernels::attention_prefill_bf16_multi_stage_kernel；hpc::attention::kernels::attention_with_kvcache_prefill_bf16_multi_stage_kernel</code> |
| <a id="decision-0dc9390a63a8"></a><code>num_clusters_in_group</code> | <code>None → num_clusters_in_group</code> |
| <a id="decision-f6e43312d55b"></a><code>nvshmem.core.barrier_all</code> | <code>nvshmem.core.barrier_all(stream=stream) → barrier_all</code> |
| <a id="decision-f86b2283b0f5"></a><code>pipeline.NamedBarrier</code> | <code>pipeline.NamedBarrier(barrier_id=self.epilogue_exchange_bar_id, num_threads=tpw * n_compute) → epilogue_exchange</code> <br> <code>pipeline.NamedBarrier(barrier_id=self.softmax_exchange_bar_id, num_threads=tpw * n_compute) → softmax_exchange</code> |
| <a id="decision-2eb00033b4db"></a><code>ptx::atomic_add_rel</code> | <code>ptx::atomic_add_rel( count_ptr, sm_idx == 0 ? (kFinishSumTag - (kNumSMs - 1)) : 1) → (thread_idx == 0) → old_value</code> |
| <a id="decision-a705c6ef1273"></a><code>self._barrier_tp</code> | <code>self._barrier_tp(tp) → (tp_ix, handles) ∈ enumerate(tp_handles) → SequentialCTPerftest.run</code> <br> <code>self._barrier_tp(tp) → (tp_ix, handles) ∈ enumerate(tp_handles) ∧ _ ∈ range(self.n_isolation_iters) → SequentialCTPerftest.run</code> <br> <code>self._barrier_tp(tp) → iter_ix ∈ range(self.n_iters) ∧ (tp_ix, handles) ∈ enumerate(tp_handles) → SequentialCTPerftest.run</code> |
| <a id="decision-5808e15fce8a"></a><code>self.group.barrier</code> | <code>self.group.barrier() → SymmBuffer.__init__</code> |
| <a id="decision-859baace1385"></a><code>self.runtime.barrier</code> | <code>self.runtime.barrier() → Buffer.barrier</code> |
| <a id="decision-04c371f6419b"></a><code>self.stream_ptr</code> | <code>-1 if stream is None else get_stream_ptr(stream) → self.stream_ptr</code> |
| <a id="decision-73cf5317bc38"></a><code>stage_shape</code> | <code>1 → rows == 64 ∧ interleaved ∧ stage == 1 → stage_shape</code> <br> <code>2 → rows == 64 ∧ interleaved ∧ ¬(stage == 1) ∧ stage == 2 → stage_shape</code> |
| <a id="decision-b490f15cad7b"></a><code>stage_stride</code> | <code>(cols + elems_per_col - 1) // elems_per_col * elems_per_col → stage_stride</code> <br> <code>0 → rows == 64 ∧ interleaved ∧ stage == 1 → stage_stride</code> |
| <a id="decision-70ed7a0ef7eb"></a><code>stages</code> | <code>0 → stages</code> |
| <a id="decision-7300f680316b"></a><code>std::atomic_load_explicit</code> | <code>std::atomic_load_explicit((std::atomic&lt;uint32_t&gt;*)sock-&gt;abortFlag, std::memory_order_acquire) → (sock-&gt;abortFlag &amp;&amp; std::atomic_load_explicit((std::atomic&lt;uint32_t&gt;*)sock-&gt;abortFlag, std::memory_order_acquire)) → ncclOsSocketProgressOpt</code> |
| <a id="decision-182d9e129ed6"></a><code>std::atomic_thread_fence</code> | <code>std::atomic_thread_fence(std::memory_order_acquire) → (utail == 0x1) → ncclIntruQueueMpscEnqueue</code> <br> <code>std::atomic_thread_fence(std::memory_order_seq_cst) → ncclIbIsend</code> |
| <a id="decision-f157907af501"></a><code>stream.__cuda_stream__</code> | <code>stream.__cuda_stream__() → ¬(stream is None) ∧ ¬(isinstance(stream, int)) ∧ ¬(isinstance(stream, Stream)) → 返回调用者</code> |
| <a id="decision-1609359522b4"></a><code>streams</code> | <code>&#91;&#93; → streams</code> |
| <a id="decision-dd6ed6ff6358"></a><code>summary.get</code> | <code>summary.get('phases') → phase ∈ PHASES ∧ summary ∈ token_summaries → phase_payload</code> <br> <code>summary.get('phases') → summary ∈ token_summaries → phase_payload</code> |
| <a id="decision-591e991e9eb4"></a><code>tile</code> | <code>(it.to(Int64) * num_blocks_i64 + bidx.to(Int64)) % tile_count → it ∈ cutlass.range(iterations, unroll=1) ∧ const_expr(self.cache_mode == 'streaming') → tile</code> |
| <a id="decision-6504251f7ef7"></a><code>torch.distributed.barrier</code> | <code>torch.distributed.barrier() → _run_worker</code> <br> <code>torch.distributed.barrier() → enable_timing ∧ tensor_parallel &gt; 1 → decode</code> <br> <code>torch.distributed.barrier() → torch.distributed.is_available() and torch.distributed.is_initialized() → barrier</code> <br> <code>torch.distributed.barrier() → torch.distributed.is_initialized() → capture_graph</code> <br> <code>torch.distributed.barrier(group=self.local_comm_group) → MixedCommHandler.init_virtual_memory</code> |
| <a id="decision-edf7103a9873"></a><code>torch.distributed.barrier</code> | <code>torch.distributed.barrier(group=self.local_comm_group) → rel_rank ∈ range(1, local_size) → MixedCommHandler.init_virtual_memory.create_and_allgather_uc_handle</code> <br> <code>torch.distributed.barrier(group=self.local_comm_group) → self.para_info.use_local_tp → MixedCommHandler.init_virtual_memory</code> <br> <code>torch.distributed.barrier(self.group) → NVSHMEMAllReduce.__init__</code> |
| <a id="decision-0007657828a3"></a><code>vloop_stage_idx</code> | <code>(vloop_stage_idx + 1) % self.vloop_stage → warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids ∧ wu_iter ∈ cutlass.range(0, num_iters, unroll=0) ∧ v_iter ∈ cutlass.range(self.num_v_tiles) → vloop_stage_idx</code> |
| <a id="decision-36f673885e10"></a><code>vloop_stage_idx</code> | <code>(vloop_stage_idx + 1) % self.vloop_stage → ¬(warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids) ∧ warp_idx == self.load_warp_id ∧ wu_iter ∈ cutlass.range(0, num_iters, unroll=0) ∧ v_iter ∈ cutlass.range(self.num_v_tiles) → vloop_stage_idx</code> |
| <a id="decision-4d6658efb230"></a><code>vloop_stage_idx</code> | <code>(vloop_stage_idx + 1) % self.vloop_stage → ¬(warp_idx in self.cuda_warp_ids or warp_idx in self.cuda2_warp_ids) ∧ ¬(warp_idx == self.load_warp_id) ∧ warp_idx == self.mma_warp_id ∧ wu_iter ∈ cutlass.range(0, num_iters, unroll=0) ∧ v_iter ∈ cutlass.range(self.num_v_tiles) → vloop_stage_idx</code> |
| <a id="decision-6b76d3c03ca1"></a><code>这里的实参/绑定只对其真实函数和分支负责。改变外部回调、上游输入或后端后需重走正常入口。</code> | <code>(Int32(0), Int32(0), Int32(0)) → (num_clusters_m, num_clusters_cumulative, clusters_in_problems)</code> <br> <code>(self.command_evaluator if isinstance(request, CommandSpec) else self.evaluator).prepare(request) → existing is not None ∧ existing.phase != 'complete' or existing.lifecycle != 'terminal' ∧ self.environment_identity → prepared</code> |

固定源码示例。[distributed.py L111](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/training/src/utils/distributed.py#L111) · [distributed.py L44](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/training/src/utils/distributed.py#L44)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-2d467555249a"></a><code>COMMAND</code> | <code>('python3', '__atrex_diagnostic.py', 'request.json') → COMMAND</code> |
| <a id="decision-17907dbc2f48"></a><code>CUDAExtension</code> | <code>CUDAExtension(name='ffpa_attn._C', sources=&#91;os.path.relpath(s, _ROOT) for s in ENV.get_build_sources(build_pkg=True)&#93;, extra_compile_args={'cxx': &#91;flag for flag in ENV.extra_gcc_flags() if flag.strip()&#93;, 'nvcc': &#91;flag for flag in ENV.get_build_cuda_cflags(build_pkg=True) + cc_flag if flag.strip()&#93;}, include_dirs=&#91;Path(ENV.project_dir()) / 'csrc' / 'cuffpa'&#93;) → BUILD_CUDA_EXT → &lt;module&gt;</code> |
| <a id="decision-b67e7f116101"></a><code>CompileOnlyFakeTensorMode</code> | <code>CompileOnlyFakeTensorMode() → while True → main</code> |
| <a id="decision-9e182f27c19c"></a><code>DLManagedTensor._fields_</code> | <code>&#91;('dl_tensor', DLTensor), ('manager_ctx', c_void_p), ('deleter', CFUNCTYPE(None, POINTER(DLManagedTensor)))&#93; → DLManagedTensor._fields_</code> |
| <a id="decision-95ee639b178e"></a><code>FACT_NON_MECHANISM_RE.search</code> | <code>FACT_NON_MECHANISM_RE.search(text) and (not FACT_MECHANISM_RE.search(text)) → 决定真/假分支</code> |
| <a id="decision-e9419bf32ecc"></a><code>FakeTensorMode</code> | <code>FakeTensorMode(**fake_kwargs) → self._fake_mode</code> |
| <a id="decision-c1cf8667d005"></a><code>INFRA_RE.search</code> | <code>INFRA_RE.search(text_of(v)) → 决定真/假分支</code> |
| <a id="decision-efab83e768c8"></a><code>KernelNoSF</code> | <code>2 → KernelNoSF</code> |
| <a id="decision-935e636e2275"></a><code>LocalCommandExecutor</code> | <code>LocalCommandExecutor(bwrap=config&#91;'bwrap'&#93;, proc_mode=config&#91;'proc_mode'&#93;) → apply</code> |
| <a id="decision-974e6c9a61c6"></a><code>NON_MECHANISM_RE.search</code> | <code>NON_MECHANISM_RE.search(text) and (not MECHANISM_RE.search(text)) → 决定真/假分支</code> |
| <a id="decision-009061884a00"></a><code>NUM_V_BLOCKS</code> | <code>NUM_V_BLOCKS * H * num_seqs &gt;= num_sms → 决定真/假分支</code> |
| <a id="decision-dee6a7cabf3e"></a><code>Nq</code> | <code>Nq &gt; MAX_MASK_GRAD_SEQLEN or Nkv &gt; MAX_MASK_GRAD_SEQLEN → 决定真/假分支</code> |
| <a id="decision-72bcfdd01bda"></a><code>SINGLE_KERNEL_TMP_SIZE</code> | <code>32 * 1024 * 1024 → SINGLE_KERNEL_TMP_SIZE</code> |
| <a id="decision-6ded5373fe8b"></a><code>SUPPORTED_GPUS</code> | <code>&#91;'B200', 'H100', 'A100', 'A10G', 'L4', 'T4'&#93; → SUPPORTED_GPUS</code> |
| <a id="decision-c6adb952dd2e"></a><code>SoftmaxOp</code> | <code>SoftmaxOp(**self.params) → 返回调用者</code> |
| <a id="decision-67da74abe0cc"></a><code>TaggedTensor.logits</code> | <code>TaggedTensor.logits(x) → ¬(isinstance(x, TaggedTensor)) ∧ ¬(self._initial_type == TensorType.PROBS) → tagged_tensor</code> |
| <a id="decision-97a41a8e06a4"></a><code>TaggedTensor.probs</code> | <code>TaggedTensor.probs(x) → ¬(isinstance(x, TaggedTensor)) ∧ self._initial_type == TensorType.PROBS → tagged_tensor</code> |
| <a id="decision-1381f548aa68"></a><code>Tensor</code> | <code>Tensor(&#91;'batch_size', 'dstate'&#93;) → selective_state_update_trace</code> <br> <code>Tensor(&#91;'batch_size', 'vocab_size'&#93;) → 〈x〉；x 取 min_p_sampling_trace、sampling_from_logits_trace、sampling_from_probs_trace、softmax_trace、top_k_mask_logits_trace、top_k_renorm_probs_trace、top_k_top_p_sampling_from_logits_trace、top_p_renorm_probs_trace</code> |
| <a id="decision-f18c2bf0da5d"></a><code>Tensor</code> | <code>Tensor(&#91;'batch_size', 'vocab_size'&#93;, description='Probability distributions (after softmax)') → 〈x〉；x 取 top_k_sampling_trace、top_k_top_p_sampling_trace、top_p_sampling_trace</code> <br> <code>Tensor(&#91;'batch_size', '〈x〉', 'vocab_size'&#93;) → chain_speculative_sampling_trace；x 取 num_speculative、num_speculative_plus_1</code> <br> <code>Tensor(&#91;'batch_size'&#93;, description='Cumulative probability threshold for nucleus sampling per sequence') → 〈x〉；x 取 top_k_top_p_sampling_trace、top_p_sampling_trace</code> |
| <a id="decision-c8eedc8d478a"></a><code>Tensor</code> | <code>Tensor(&#91;'batch_size'&#93;, description='Number of top tokens to consider for sampling per sequence') → 〈x〉；x 取 top_k_sampling_trace、top_k_top_p_sampling_trace</code> <br> <code>Tensor(&#91;'num_rows', 'max_len'&#93;) → top_k_page_table_transform_trace</code> <br> <code>Tensor(&#91;'num_rows', 'max_len'&#93;) → top_k_ragged_transform_trace</code> <br> <code>Tensor(&#91;'seq_len'&#93;, optional=True, description='Boolean mask; if set, only merge where mask is True.') → merge_state_in_place_trace</code> |
| <a id="decision-61cd8b355b87"></a><code>_ARCH_ALIASES</code> | <code>{'maxwell': '50', 'pascal': '60', 'volta': '70', 'turing': '75', 'ampere': '80', 'ada': '89', 'hopper': '90', 'blackwell': '100', 'blackwell_geforce': '120'} → _ARCH_ALIASES</code> |
| <a id="decision-a6fbc06ea4a3"></a><code>_CLOCK_MARKERS</code> | <code>('ATREX_BENCH_CLOCKS_LOCKED', 'SOL_EXECBENCH_CLOCKS_LOCKED') → _CLOCK_MARKERS</code> |
| <a id="decision-269ee8e20052"></a><code>__ldg</code> | <code>__ldg((int *)&amp;qps&#91;0&#93;-&gt;nic_handler) → (nic_handler == DOCA_GPUNETIO_VERBS_NIC_HANDLER_AUTO) → doca_gpu_dev_verbs_submit_multi_qps</code> |
| <a id="decision-663eb15fe1cf"></a><code>_cuda_rt.cudaFree.argtypes</code> | <code>&#91;ctypes.c_void_p&#93; → _cuda_rt.cudaFree.argtypes</code> |
| <a id="decision-d2ebc77d469c"></a><code>_cuda_rt.cudaFreeHost.argtypes</code> | <code>&#91;ctypes.c_void_p&#93; → _cuda_rt.cudaFreeHost.argtypes</code> |
| <a id="decision-958a7c2dfb2e"></a><code>_cuda_rt.cudaHostAlloc.argtypes</code> | <code>&#91;ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint&#93; → _cuda_rt.cudaHostAlloc.argtypes</code> |
| <a id="decision-d53c04737ddd"></a><code>_cuda_rt.cudaMalloc.argtypes</code> | <code>&#91;ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t&#93; → _cuda_rt.cudaMalloc.argtypes</code> |
| <a id="decision-79a2b6743796"></a><code>_cuda_rt.cudaMemcpy.argtypes</code> | <code>&#91;ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int&#93; → _cuda_rt.cudaMemcpy.argtypes</code> |
| <a id="decision-f9f52ca25073"></a><code>_cute_dsl_ptxas.patch</code> | <code>_cute_dsl_ptxas.patch() → os.environ.get('CUTE_DSL_PTXAS_PATH', None) is not None → &lt;module&gt;</code> |
| <a id="decision-da31631505cc"></a><code>_cute_nvgpu_ir.TmaDataFormat</code> | <code>_cute_nvgpu_ir.TmaDataFormat(_cute_nvgpu_ir.get_default_tma_format(internal_mlir_type, use_unpack)) → internal_type is not None → tma_format</code> |
| <a id="decision-8c73826a8a1b"></a><code>_format_summary</code> | <code>_format_summary(metrics, findings, localize_by_symptom=LOCALIZE_BY_SYMPTOM) → 返回调用者</code> |
| <a id="decision-f891d40eeadc"></a><code>_hw_descriptors&#91;device_capacity&#93;</code> | <code>None → 捕获 Exception → _hw_descriptors&#91;device_capacity&#93;</code> |
| <a id="decision-1f1840158517"></a><code>_l2_flush_device</code> | <code>l2_flush_device if l2_flush_device is not None else 'cuda' → any((p is not None for p in &#91;l2_flush, l2_flush_size_mb, l2_flush_device&#93;)) → _l2_flush_device</code> |
| <a id="decision-e62d32a7120a"></a><code>_logging.getLogger</code> | <code>_logging.getLogger('flashinfer.trace_apply').warning('FLASHINFER_TRACE_APPLY is set but enabling Trace Apply failed: %s (continuing without Trace Apply).', _trace_apply_err) → _os.environ.get('FLASHINFER_TRACE_APPLY', '0') not in ('0', '', 'false', 'False') ∧ 捕获 Exception → &lt;module&gt;</code> |
| <a id="decision-22cf15e289f7"></a><code>_mr_instances.memory_resources</code> | <code>{} → not hasattr(_mr_instances, 'memory_resources') → _mr_instances.memory_resources</code> |
| <a id="decision-ed0e35df89f3"></a><code>_run_csv_command</code> | <code>_run_csv_command(&#91;'ncu', '--import', report, '--page', 'raw', '--csv', '--metrics', metric_name, '--print-metric-instances', 'values'&#93;, timeout=60) → rows</code> |
| <a id="decision-e41cd4ffff92"></a><code>_torch_cuda_ver.split</code> | <code>_torch_cuda_ver.split('.') → 返回调用者</code> |
| <a id="decision-3ed5ca768f75"></a><code>all_compile_commands</code> | <code>&#91;&#93; → all_compile_commands</code> |
| <a id="decision-50827449af78"></a><code>any</code> | <code>any((not isinstance(item, PreparedSourceArchive) for item in archives)) → 决定真/假分支</code> |
| <a id="decision-6a626f76048a"></a><code>arch</code> | <code>major * 10 + minor → arch</code> |
| <a id="decision-f0118945af11"></a><code>arch&#91;0&#93;</code> | <code>arch&#91;0&#93; &lt; 10 → 决定真/假分支</code> |
| <a id="decision-c9e97280e2c3"></a><code>arch_cond</code> | <code>'__CUDA_ARCH__ &gt;= %d' % arch → not specific_sms → arch_cond</code> |
| <a id="decision-8f44c1cbcb23"></a><code>arch_major</code> | <code>arch_major &lt; 9 → 决定真/假分支</code> <br> <code>arch_major &gt;= 10 → 决定真/假分支</code> |
| <a id="decision-78263871af04"></a><code>arch_override</code> | <code>arch_override is not None → 决定真/假分支</code> |
| <a id="decision-4b3065ee12e4"></a><code>archive</code> | <code>archive is None or not archive_matches(value, archive) → (role, value) ∈ (('candidate', candidate), ('baseline', request.get('abba', {}).get('baseline'))) ∧ isinstance(value, dict) → 决定真/假分支</code> <br> <code>archive is not None → (role, value) ∈ (('candidate', candidate), ('baseline', request.get('abba', {}).get('baseline'))) ∧ ¬(isinstance(value, dict)) → 决定真/假分支</code> |
| <a id="decision-e5761e4246a9"></a><code>archive_references</code> | <code>archive_references is None → 'references' in value ∧ reference_paths → 决定真/假分支</code> |
| <a id="decision-19c86a99230e"></a><code>archives</code> | <code>(candidate_archive,) if candidate_archive is not None else () → archives</code> |
| <a id="decision-df26eb0fd892"></a><code>archs</code> | <code>&#91;&#93; → raw.strip() → archs</code> |
| <a id="decision-7c5d9ff21781"></a><code>args.nheads</code> | <code>args.nheads % args.ngroups != 0 → 决定真/假分支</code> |
| <a id="decision-44c5346506d8"></a><code>args.repro_command</code> | <code>'python3 flashinfer_benchmark.py ' + ' '.join(line) → args.generate_repro_command → args.repro_command</code> |
| <a id="decision-85cf82dc0523"></a><code>asynchronous</code> | <code>state.get('asynchronous') if isinstance(state.get('asynchronous'), dict) else {} → not jobs → asynchronous</code> |
| <a id="decision-e01b718dc778"></a><code>attn_mask</code> | <code>attn_mask is None or not attn_mask.requires_grad → 决定真/假分支</code> <br> <code>attn_mask is None → 决定真/假分支</code> <br> <code>attn_mask is not None and is_causal → 决定真/假分支</code> <br> <code>attn_mask is not None → 决定真/假分支</code> |
| <a id="decision-823a12d32586"></a><code>capabilities</code> | <code>capabilities is None or not capabilities.prepared_inputs → evaluator and evaluation_input.adapter == 'legacy-sol-v1' → 决定真/假分支</code> <br> <code>capabilities is None or not capabilities.prepared_inputs → 决定真/假分支</code> |
| <a id="decision-b02362a26ffa"></a><code>click.option</code> | <code>click.option('--device_list', type=str, help='Comma-separated device names (default: all)')(func) → func</code> <br> <code>click.option('--tp', type=int, help='Tensor parallelism size')(func) → func</code> |
| <a id="decision-2155ec51f249"></a><code>command</code> | <code>('python3', 'profile_driver.py') → ¬(not command and kind == 'run' and sol) ∧ ¬(not command and kind == 'run') ∧ not command and kind == 'profile' → command</code> <br> <code>&#91;'git', 'ls-tree', '-r', '-z', revision&#93; → command</code> <br> <code>&#91;'ninja', '-v', '-C', str(workdir.resolve()), '-f', str(ninja_file.resolve())&#93; → command</code> <br> <code>&#91;_tool('rocprofv3'), '--kernel-trace', '--marker-trace', '--output-format', 'csv', '--output-directory', str(directory)&#93; → command</code> <br> <code>&#91;sys.executable, str(script_path)&#93; → command</code> |
| <a id="decision-b0f88aa0c4b2"></a><code>command</code> | <code>parts&#91;1:&#93; if parts and parts&#91;0&#93; == '--' else list(parts) → command</code> |
| <a id="decision-47ce34161402"></a><code>command.environment.items</code> | <code>command.environment.items() → kind == 'profile' and private → controls</code> <br> <code>command.environment.items() → kind == 'profile' and private ∧ controls → command</code> |
| <a id="decision-3a2af1705e4f"></a><code>command_main</code> | <code>command_main(argv) → os.environ.get('AKA_EXPERIMENT_COMMAND_ENDPOINT') → 返回调用者</code> |
| <a id="decision-19953caf69ce"></a><code>command_parts</code> | <code>&#91;compiler, '-c', str(source.resolve())&#93; → source ∈ self.sources → command_parts</code> |
| <a id="decision-83a047465d2b"></a><code>commands</code> | <code>{'ncu': &#91;'ncu', '--query-metrics'&#93;, 'rocprofv3': &#91;'rocprofv3', '--list-avail'&#93;, 'acu': &#91;'/usr/local/PPU_SDK/asight/bin/acu', '--query-metrics'&#93;} → request.get('counters') → commands</code> |
| <a id="decision-9cf85c9a5cf8"></a><code>compare_mask_grad</code> | <code>compare_mask_grad → 决定真/假分支</code> |
| <a id="decision-a779e46249ee"></a><code>compile_commands</code> | <code>&#91;&#93; → compile_commands</code> |
| <a id="decision-731967ba7bd9"></a><code>corr_id_to_kernels&#91;corr_id&#93;</code> | <code>&#91;&#93; → k ∈ kernels ∧ corr_id not in corr_id_to_kernels → corr_id_to_kernels&#91;corr_id&#93;</code> |
| <a id="decision-9b501ce72bc1"></a><code>cuda_cflags</code> | <code>&#91;*get_nvcc_parallelism_flags(), '-use_fast_math', '-Xfatbin=-compress-all', '-DFLASHINFER_ENABLE_F16', '-DFLASHINFER_ENABLE_BF16', '-DFLASHINFER_ENABLE_FP8_E4M3', '-DFLASHINFER_ENABLE_FP8_E5M2'&#93; → cuda_cflags</code> |
| <a id="decision-f36349e880b0"></a><code>cudart_cond</code> | <code>'CUDART_VERSION &gt;= %d' % cudart → cudart_cond</code> |
| <a id="decision-36bebc86c62a"></a><code>cutlass.new_from_mlir_values</code> | <code>cutlass.new_from_mlir_values(self.divisor, values&#91;1:&#93;) → new_obj.divisor</code> |
| <a id="decision-a92ff9cf5e8f"></a><code>device_index</code> | <code>device.index if device.index is not None else torch.cuda.current_device() → isinstance(device, torch.device) → device_index</code> |
| <a id="decision-33f56207ca69"></a><code>dist.all_gather_into_tensor</code> | <code>dist.all_gather_into_tensor(output, tensor, group=group) → Model.forward</code> |
| <a id="decision-8ca4d7e8aec6"></a><code>dmask_ffpa</code> | <code>dmask_ffpa is not None and dmask_ref is not None → 决定真/假分支</code> |
| <a id="decision-89c819363444"></a><code>effective_sm</code> | <code>effective_sm &gt;= 90 → ¬(cross_mha) → 决定真/假分支</code> |
| <a id="decision-90155ef318da"></a><code>elem_less</code> | <code>elem_less(get&lt;0&gt;(tAcAk(0,m,0)), M)；elem_less(get&lt;0&gt;(tBcBk(0,n,0)), N) → tApA(m,0)；tBpB(n,0)</code> <br> <code>elem_less(tCcD(i), make_coord(get&lt;0&gt;(residue_mnk), get&lt;1&gt;(residue_mnk))) → (epilogue_op.is_source_needed()) ∧ (elem_less(tCcD(i), make_coord(get&lt;0&gt;(residue_mnk), get&lt;1&gt;(residue_mnk)))) → cutlass::epilogue::collective::DefaultEpilogue::operator</code> |
| <a id="decision-17797e71ea23"></a><code>evaluator_factory.create_command</code> | <code>evaluator_factory.create_command(configuration, evaluation_input=None) → 返回调用者</code> |
| <a id="decision-8d5312d6c0d1"></a><code>extra_cuda_cflags</code> | <code>&#91;&#93; → extra_cuda_cflags</code> |
| <a id="decision-00d865c87021"></a><code>f"Write</code> | <code>f"Write tensors {r0}({('first' if off0 == 0 else 'second')}),{r1}({('first' if off1 == 0 else 'second')})".encode() → __name__ == '__main__' ∧ ¬(args.mode == 'target') → write_notif0</code> <br> <code>f"Write tensors {r2}({('first' if off2 == 0 else 'second')}),{r3}({('first' if off3 == 0 else 'second')})".encode() → __name__ == '__main__' ∧ ¬(args.mode == 'target') → write_notif1</code> |
| <a id="decision-cbe7b53dbbc7"></a><code>factor</code> | <code>factor &lt; 1 or 128 % group_size != 0 → 决定真/假分支</code> |
| <a id="decision-11cfae6dc764"></a><code>flashinfer_api</code> | <code>flashinfer_api(trace=append_paged_kv_cache_trace) → append_paged_kv_cache</code> <br> <code>flashinfer_api(trace=append_paged_mla_kv_cache_trace) → append_paged_mla_kv_cache</code> <br> <code>flashinfer_api(trace=concat_mla_k_trace) → concat_mla_k</code> <br> <code>flashinfer_api(trace=decode_cp_a2a_alltoall_trace) → decode_cp_a2a_alltoall</code> <br> <code>flashinfer_api(trace=merge_state_in_place_trace) → merge_state_in_place</code> <br> <code>flashinfer_api(trace=merge_state_trace) → merge_state</code> <br> <code>flashinfer_api(trace=merge_states_trace) → merge_states</code> |
| <a id="decision-53d11186b500"></a><code>flashinfer_api</code> | <code>flashinfer_api(trace=xqa_mla_trace) → xqa_mla</code> <br> <code>flashinfer_api(trace=xqa_trace) → xqa</code> |
| <a id="decision-d94bdc0e8cdb"></a><code>get_arch_major</code> | <code>get_arch_major() == 9 → 决定真/假分支</code> |
| <a id="decision-d7e60a32df40"></a><code>gpu_map</code> | <code>{9: NvMatmulHeuristicsNvidiaGpu.H100_SXM, 10: NvMatmulHeuristicsNvidiaGpu.B200} → gpu_map</code> |
| <a id="decision-2cf66d24fec4"></a><code>gpu_tensors</code> | <code>_extract_gpu_tensors(input_args) + _extract_gpu_tensors(input_kwargs) → _do_rotate → gpu_tensors</code> <br> <code>_extract_gpu_tensors(input_args) + _extract_gpu_tensors(input_kwargs) → gpu_tensors</code> |
| <a id="decision-0a8068e54e08"></a><code>handle_local_tensors</code> | <code>&#91;&#93; → handle_local_tensors</code> |
| <a id="decision-d027a8ca6cf7"></a><code>head_group_ratio</code> | <code>head_group_ratio != 128 → 决定真/假分支</code> |
| <a id="decision-81db80b391f2"></a><code>inputs_safetensors</code> | <code>dump_subdir / 'inputs.safetensors' → inputs_safetensors</code> |
| <a id="decision-058db266d92f"></a><code>inputs_safetensors_path</code> | <code>dump_path / 'inputs.safetensors' → inputs_safetensors_path</code> |
| <a id="decision-421e0ba22d72"></a><code>kernel&#91;'metrics'&#93;&#91;metric&#93;</code> | <code>{'value': value, 'unit': row.get('Metric Unit', '')} → row ∈ metric_rows(text) → kernel&#91;'metrics'&#93;&#91;metric&#93;</code> |
| <a id="decision-976f5204057f"></a><code>kernel&#91;'metrics_omitted'&#93;</code> | <code>kernel&#91;'metric_count'&#93; - len(kernel&#91;'metrics'&#93;) → kernel ∈ value&#91;'kernels'&#93; → kernel&#91;'metrics_omitted'&#93;</code> |
| <a id="decision-097cd9474c43"></a><code>kernels_by_file&#91;fname,</code> | <code>&#91;&#93; → fbase ∈ set((kernel_fbase(k) for k in kernels_to_build)) ∧ (fname, fbase) not in kernels_by_file → kernels_by_file&#91;fname, fbase&#93;</code> |
| <a id="decision-9bcad8142185"></a><code>latency_arith_mean</code> | <code>sum(latencies) / len(latencies) if complete_performance and latencies else 0.0 → latency_arith_mean</code> |
| <a id="decision-a57b527aa530"></a><code>latency_geomean</code> | <code>math.exp(sum((math.log(value) for value in latencies)) / len(latencies)) if complete_performance and latencies else 0.0 → latency_geomean</code> |
| <a id="decision-3b935097dde3"></a><code>mask_block_cnt</code> | <code>mask_block_cnt is None or mask_block_idx is None → 决定真/假分支</code> |
| <a id="decision-7c87b31c0e2e"></a><code>mask_cnt</code> | <code>mask_cnt is None or mask_idx is None → 决定真/假分支</code> |
| <a id="decision-615a2d173c80"></a><code>matrix</code> | <code>&#91;&#93; → matrix</code> |
| <a id="decision-49239e4e0a3a"></a><code>matrix_path</code> | <code>results_dir / f'matrix_{idx}.txt' → (idx, matrix) ∈ enumerate(tqdm(matrices, desc='Saving matrices')) → matrix_path</code> |
| <a id="decision-239356d92fd0"></a><code>meta.fallback</code> | <code>meta.fallback(query, key, attn_mask, dropout_p) → 决定真/假分支</code> |
| <a id="decision-d15eeafee696"></a><code>metadata&#91;'tensor_details'&#93;</code> | <code>{} → metadata is not None ∧ 'tensor_details' not in metadata → metadata&#91;'tensor_details'&#93;</code> |
| <a id="decision-bc95a732c3f0"></a><code>metadata&#91;'tensor_info'&#93;&#91;'output_size_mb'&#93;</code> | <code>output_size / (1024 * 1024) → metadata is not None → metadata&#91;'tensor_info'&#93;&#91;'output_size_mb'&#93;</code> |
| <a id="decision-94634183360f"></a><code>metadata&#91;'tensor_info'&#93;&#91;'total_size_bytes'&#93;</code> | <code>metadata&#91;'tensor_info'&#93;&#91;'input_size_bytes'&#93; + output_size → metadata is not None → metadata&#91;'tensor_info'&#93;&#91;'total_size_bytes'&#93;</code> |
| <a id="decision-291a54a52f9a"></a><code>metadata&#91;'tensor_info'&#93;&#91;'total_size_mb'&#93;</code> | <code>metadata&#91;'tensor_info'&#93;&#91;'total_size_bytes'&#93; / (1024 * 1024) → metadata is not None → metadata&#91;'tensor_info'&#93;&#91;'total_size_mb'&#93;</code> |
| <a id="decision-07ad9ced39dc"></a><code>min_cuda</code> | <code>'12.9' if minor &gt;= 1 else '12.8' → min_cuda</code> |
| <a id="decision-473ab7428831"></a><code>min_latency_output</code> | <code>&#91;num_active_experts_per_node, experts_to_token_score, active_expert_global_ids&#93; if min_latency_mode else &#91;&#93; → min_latency_output</code> |
| <a id="decision-7902ec1b300a"></a><code>native_command</code> | <code>native_command(command.command, command.environment) → evaluator and evaluation_input.adapter == 'legacy-native-v1' ∧ evaluation_input.harness is None → command</code> |
| <a id="decision-a22881478684"></a><code>not</code> | <code>not CONDITION_RE.search(text) and (not MECHANISM_RE.search(text)) → 决定真/假分支</code> <br> <code>not FACT_CONDITION_RE.search(text) and (not FACT_MECHANISM_RE.search(text)) → 决定真/假分支</code> <br> <code>not archive_matches(descriptor, item) → item ∈ archives → 决定真/假分支</code> <br> <code>not archs → raw.strip() → 决定真/假分支</code> <br> <code>not capabilities.prepared_inputs → scope is not None and (not capabilities.filesystem_isolation) ∧ command.submission is None and command.prepared_inputs is None → 决定真/假分支</code> |
| <a id="decision-6f9aa74f209f"></a><code>not</code> | <code>not files or archive.entry_point not in files → 决定真/假分支</code> <br> <code>not grouped → 决定真/假分支</code> <br> <code>not is_arch_enabled → 决定真/假分支</code> <br> <code>not self._live(capability) → 决定真/假分支</code> <br> <code>not self.agent.capabilities.filesystem_isolation → 决定真/假分支</code> <br> <code>not self.execution_capabilities.prepared_inputs → matches(command) → 决定真/假分支</code> <br> <code>not should_use_intracard_cp(cu_seqlens_cpu, num_sms, H, chunk_size) → 决定真/假分支</code> |
| <a id="decision-72fbc0b2b182"></a><code>not</code> | <code>not torch.is_tensor(〈x〉) → self.is_cuda_graph_enabled ∧ packed_custom_mask is not None → 决定真/假分支；x 取 self._custom_mask_buf、self._mask_indptr_buf</code> |
| <a id="decision-f301aecfe370"></a><code>num_blocks</code> | <code>1 → args.low_occupancy → num_blocks</code> |
| <a id="decision-16bfe23ed3cd"></a><code>numerical_metrics</code> | <code>{} → numerical_metrics</code> |
| <a id="decision-df032d186bd3"></a><code>op.arch</code> | <code>op.arch == 103 → 决定真/假分支</code> <br> <code>op.arch &gt;= 100 → 决定真/假分支</code> |
| <a id="decision-922fe3a564a7"></a><code>operation.arch</code> | <code>operation.arch == 80 → 决定真/假分支</code> <br> <code>operation.arch &gt;= 90 → ¬(operation.arch == 80) → 决定真/假分支</code> |
| <a id="decision-36c31bcbda27"></a><code>os.fstat</code> | <code>os.fstat(archive.fileno()).st_size &gt; 2 * MAX_TOTAL → while process.poll() is None → 决定真/假分支</code> <br> <code>os.fstat(archive.fileno()).st_size &gt; 2 * MAX_TOTAL → 决定真/假分支</code> |
| <a id="decision-bb5f930a3d7c"></a><code>output_tensors</code> | <code>{} → output_tensors</code> |
| <a id="decision-ca21b43bdbbc"></a><code>outputs_safetensors</code> | <code>dump_subdir / 'outputs.safetensors' → outputs_safetensors</code> |
| <a id="decision-05885e877a19"></a><code>outputs_safetensors_path</code> | <code>dump_path / 'outputs.safetensors' → compare_outputs → outputs_safetensors_path</code> |
| <a id="decision-8f802a902370"></a><code>preview_command</code> | <code>preview_command(command, evaluator=command_evaluator(command, execution_capabilities)) → 返回调用者</code> |
| <a id="decision-a794aae3f2c6"></a><code>profile_csv</code> | <code>run_dir / 'profile.csv' → profile_csv</code> |
| <a id="decision-84dc0d8173ec"></a><code>profile_options</code> | <code>ProfileOptions(args.profile_level, args.profiler, tuple(args.profile_counter), args.kernel_regex, args.top_kernels) if private_profile else None → profile_options</code> |
| <a id="decision-9a9900dd28ad"></a><code>profile_path</code> | <code>profiles_dir / f'{profile}.json' → profile_path</code> |
| <a id="decision-d5af5c67e090"></a><code>r2p_bitmask_above</code> | <code>r2p_bitmask_above(col_limit_left, s) → 返回给调用方</code> <br> <code>r2p_bitmask_above(col_limit_left_r2p, s) → 返回给调用方</code> <br> <code>r2p_bitmask_above(row_limit, s) → mask</code> |
| <a id="decision-7d613bd9faf7"></a><code>r2p_bitmask_below</code> | <code>r2p_bitmask_below(col_limit_right, s) → 返回给调用方</code> <br> <code>r2p_bitmask_below(col_limit_right_r2p, s) → 返回给调用方</code> <br> <code>r2p_bitmask_below(row_limit_bottom, s) → const_expr(self.window_size_left is not None) → mask</code> <br> <code>r2p_bitmask_below(seqlen_thresh_call, c) → s ∈ cutlass.range_constexpr(n_calls) ∧ c ∈ cutlass.range_constexpr(mask_vals_per_apply) ∧ const_expr(mask_seqlen) → mask_val</code> |
| <a id="decision-514caca91fce"></a><code>r2p_bitmask_below</code> | <code>r2p_bitmask_below(seqlenk_col_limit_r2p, s) → const_expr(not mask_causal and (not mask_local) and (mask_mod is None)) ∧ const_expr(mask_seqlen) ∧ ¬(const_expr(not r2p)) → AttentionMask.apply_mask</code> |
| <a id="decision-9d7e2a249c2b"></a><code>re.search</code> | <code>re.search(pattern, low) → (field, pattern) ∈ table → 决定真/假分支</code> |
| <a id="decision-063f8b8679c4"></a><code>rec_arch</code> | <code>rec_arch == arch or arch in listed → 决定真/假分支</code> |
| <a id="decision-ba016977f024"></a><code>reductions</code> | <code>&#91;'AllReduce', 'ReduceScatter'&#93; → reductions</code> |
| <a id="decision-5f0eac92a054"></a><code>resolved_archive_file</code> | <code>resolved_archive_file is None → 决定真/假分支</code> |
| <a id="decision-baf23965e024"></a><code>result&#91;'frameworks'&#93;&#91;'cuda_cpp'&#93;</code> | <code>{'available': bool(nvcc) and vendor == 'nvidia', 'supported': bool(nvcc) and vendor == 'nvidia'} → result&#91;'frameworks'&#93;&#91;'cuda_cpp'&#93;</code> |
| <a id="decision-b5e91503a871"></a><code>return</code> | <code>resolve_reader(lambda name: inputs.get(prefix + name)) → 返回调用者</code> |
| <a id="decision-eb1893c31597"></a><code>return</code> | <code>{'lock_version': LOCK_VERSION, 'profile': composition.profile, 'variables_digest': _digest(composition.variables), 'core_version': version, 'core_digest': _digest(framework), 'tokens': &#91;{'name': token.name, 'module': token.module, 'definition': token.definition, 'cardinality': token.cardinality, 'protocol_version': token.protocol_version} for token in sorted(tokens, key=lambda item: item.name)&#93;, 'entries': entries} → 返回调用者</code> |
| <a id="decision-e8becac61b37"></a><code>runtime_health_command</code> | <code>runtime_health_command(sol=problem.initial_source.kind == 'sol', framework=launch.request.settings.framework) → selected_ssh() → prepare_runtime</code> |
| <a id="decision-79a6c8c58079"></a><code>sampler</code> | <code>DistributedSampler(self.dataset_val, shuffle=False, drop_last=self.drop_last) if self.num_aug_repeats != 0 else None → not self.cache_val_dataset → sampler</code> <br> <code>DistributedSampler(self.dataset_val, shuffle=False, drop_last=self.drop_last) if self.num_aug_repeats != 0 else None → ¬(not self.cache_val_dataset) → sampler</code> |
| <a id="decision-2bafa42e6a0e"></a><code>sampler</code> | <code>SequentialSampler(self.dataset_val) if self.trainer.world_size &lt;= 1 else DistributedSampler(self.dataset_val, shuffle=False, drop_last=self.drop_last) → ¬(not self.cache_val_dataset) → sampler</code> |
| <a id="decision-17914e9ae619"></a><code>sandbox_command</code> | <code>sandbox_command(Path(temp_dir), sandbox_hardware, sandbox_profile, sandbox_url, 120, &#91;'python', '-c', code&#93;, ssh=sandbox_ssh, ssh_init=sandbox_ssh_init, health_command=sandbox_health_command) → sandbox_hardware → result</code> |
| <a id="decision-c574b2b28474"></a><code>scalar_total</code> | <code>fmul + fadd → scalar_total</code> |
| <a id="decision-e232ef23a2f1"></a><code>search_paths</code> | <code>&#91;os.path.join(script_dir, 'ncu_helpers')&#93; → search_paths</code> |
| <a id="decision-ea1102857442"></a><code>self.TARGET_CUDA_ARCHS.add</code> | <code>self.TARGET_CUDA_ARCHS.add((major, minor)) → 'FLASHINFER_CUDA_ARCH_LIST' in os.environ ∧ arch ∈ os.environ&#91;'FLASHINFER_CUDA_ARCH_LIST'&#93;.split(' ') ∧ minor&#91;-1&#93;.isalpha() → CompilationContext.__init__</code> <br> <code>self.TARGET_CUDA_ARCHS.add(self._normalize_cuda_arch(major, int(minor))) → 'FLASHINFER_CUDA_ARCH_LIST' in os.environ ∧ arch ∈ os.environ&#91;'FLASHINFER_CUDA_ARCH_LIST'&#93;.split(' ') ∧ ¬(minor&#91;-1&#93;.isalpha()) → CompilationContext.__init__</code> |
| <a id="decision-89945a42a740"></a><code>self.TARGET_CUDA_ARCHS.add</code> | <code>self.TARGET_CUDA_ARCHS.add(self._normalize_cuda_arch(major, minor)) → ¬('FLASHINFER_CUDA_ARCH_LIST' in os.environ) ∧ device ∈ range(torch.cuda.device_count()) → CompilationContext.__init__</code> |
| <a id="decision-43b55154a130"></a><code>self._execute</code> | <code>self._execute(request, request_id=task.record_id, reuse_completed=deduplicate) → response</code> |
| <a id="decision-2a6e2883a8d6"></a><code>self._normalize_cuda_arch</code> | <code>self._normalize_cuda_arch(major, int(minor)) → 'FLASHINFER_CUDA_ARCH_LIST' in os.environ ∧ arch ∈ os.environ&#91;'FLASHINFER_CUDA_ARCH_LIST'&#93;.split(' ') ∧ ¬(minor&#91;-1&#93;.isalpha()) → CompilationContext.__init__</code> <br> <code>self._normalize_cuda_arch(major, minor) → ¬('FLASHINFER_CUDA_ARCH_LIST' in os.environ) ∧ device ∈ range(torch.cuda.device_count()) → CompilationContext.__init__</code> |
| <a id="decision-b8046fafcf3c"></a><code>self.arch</code> | <code>self.arch &gt; 100 → ¬(self.arch &gt;= 90) → 决定真/假分支</code> <br> <code>self.arch &gt;= 90 → 决定真/假分支</code> |
| <a id="decision-8d13e54c8794"></a><code>self.execution_capabilities</code> | <code>self.execution_capabilities is None → command.operation == 'preflight' or command.submission is not None ∧ command.submission is not None ∧ native → 决定真/假分支</code> <br> <code>self.execution_capabilities is None → matches(command) → 决定真/假分支</code> <br> <code>self.execution_capabilities is None → 决定真/假分支</code> |
| <a id="decision-061dfbb55bbb"></a><code>self.search</code> | <code>self.search is not None and (not isinstance(self.search, SearchOptions)) → 决定真/假分支</code> |
| <a id="decision-2129d5499bb9"></a><code>self.sm</code> | <code>self.sm == 90 → ¬(self.direction == 'fwd') ∧ self.direction == 'bwd' → 决定真/假分支</code> |
| <a id="decision-b7def730b91a"></a><code>session_archive</code> | <code>session_archive is None → 决定真/假分支</code> |
| <a id="decision-da3eae85dd70"></a><code>shuffle_block_size</code> | <code>16 → shuffle_block_size</code> |
| <a id="decision-f5047358bd80"></a><code>sm</code> | <code>sm &lt; 80 → 决定真/假分支</code> |
| <a id="decision-720330120dcc"></a><code>sm_count</code> | <code>sm_count &lt;= 0 → sm_count ∈ sm_counts → 决定真/假分支</code> |
| <a id="decision-8b0d4aeff709"></a><code>sm_version</code> | <code>sm_version &lt; 80 → 决定真/假分支</code> |
| <a id="decision-3787f7909385"></a><code>str</code> | <code>str(tensor.device).startswith('cuda') → __name__ == '__main__' ∧ args.mode == 'target' → mem_str</code> <br> <code>str(tensor.device).startswith('cuda') → __name__ == '__main__' ∧ ¬(args.mode == 'target') → local_mem</code> |
| <a id="decision-529c3cec8845"></a><code>summary.get</code> | <code>summary.get('orchestration') → summary ∈ token_summaries → attempt_orchestration</code> <br> <code>summary.get('reason_codes') → reasons</code> <br> <code>summary.get('terminal_usage') → summary ∈ token_summaries → attempt_terminal</code> <br> <code>summary.get('terminal_usage') → terminal_usages</code> <br> <code>summary.get('unattributed') → summary ∈ token_summaries → attempt_unattributed</code> |
| <a id="decision-f5ddfb6f435f"></a><code>summary_dir</code> | <code>output_root / 'summary' → summary_dir</code> |
| <a id="decision-abce6a9fc6ab"></a><code>tensor.data_ptr</code> | <code>tensor.data_ptr() → __name__ == '__main__' ∧ args.mode == 'target' → base_addr</code> |
| <a id="decision-20f055734632"></a><code>tensor.get_device</code> | <code>tensor.get_device() → __name__ == '__main__' ∧ args.mode == 'target' → dev_id</code> <br> <code>tensor.get_device() → __name__ == '__main__' ∧ ¬(args.mode == 'target') → local_dev</code> |
| <a id="decision-f17721e39cc1"></a><code>tensor&#91;r0,</code> | <code>tensor&#91;r0, :&#93;.data_ptr() → __name__ == '__main__' ∧ ¬(args.mode == 'target') → local_w0</code> |
| <a id="decision-fee49a60172a"></a><code>tensor&#91;r1,</code> | <code>tensor&#91;r1, :&#93;.data_ptr() → __name__ == '__main__' ∧ ¬(args.mode == 'target') → local_w0</code> |
| <a id="decision-7c6d19fc5b2f"></a><code>tensor&#91;r2,</code> | <code>tensor&#91;r2, :&#93;.data_ptr() → __name__ == '__main__' ∧ ¬(args.mode == 'target') → local_w1_np</code> |
| <a id="decision-911537022710"></a><code>tensor&#91;r3,</code> | <code>tensor&#91;r3, :&#93;.data_ptr() → __name__ == '__main__' ∧ ¬(args.mode == 'target') → local_w1_np</code> |
| <a id="decision-b7e576bca8cd"></a><code>tensor_factory</code> | <code>torch.empty if fake_tensor else torch.randn → tensor_factory</code> |
| <a id="decision-29437fac0f22"></a><code>tensor_total</code> | <code>hmma + wgmma + mma + tcgen → tensor_total</code> |
| <a id="decision-5fd4f3dc5c1f"></a><code>tensors</code> | <code>&#91;&#93; → tensors</code> |
| <a id="decision-41e337f55939"></a><code>tensors.mask_block_cnt</code> | <code>tensors.mask_block_cnt is None or tensors.mask_block_idx is None → 决定真/假分支</code> |
| <a id="decision-045062c74b52"></a><code>tensors.mask_block_idx</code> | <code>tensors.mask_block_idx is None → 决定真/假分支</code> |
| <a id="decision-b520658e3287"></a><code>topk_group</code> | <code>topk_group * n_group &lt; topk or topk_group &gt; n_group → 决定真/假分支</code> |
| <a id="decision-b4f896f4caf2"></a><code>torch.Generator</code> | <code>torch.Generator(device='cuda').manual_seed(seed) → g</code> <br> <code>torch.Generator(device='cuda').manual_seed(spec.seed + 2) → g</code> |
| <a id="decision-1b884c82e385"></a><code>torch.cuda.Event</code> | <code>torch.cuda.Event(enable_timing=True) → _ ∈ range(iters) → end</code> <br> <code>torch.cuda.Event(enable_timing=True) → _ ∈ range(iters) → start</code> |
| <a id="decision-bfd178a0b07a"></a><code>torch.randint</code> | <code>torch.randint(0, M, size=(N,)).cuda() → (M, N, K) ∈ MNKs → i</code> <br> <code>torch.randint(0, M, size=(N,)).cuda().int() → (M, N, K) ∈ MNKs → i</code> <br> <code>torch.randint(0, M, size=(N,)).cuda().int().contiguous() → (M, N, K) ∈ MNKs → i</code> |
| <a id="decision-b2683b8f72e0"></a><code>use_custom_mask</code> | <code>use_custom_mask → 决定真/假分支</code> |
| <a id="decision-fbced1434a2c"></a><code>value&#91;'kernels_omitted'&#93;</code> | <code>value.get('kernel_count', len(value&#91;'kernels'&#93;)) - len(value&#91;'kernels'&#93;) → value&#91;'kernels_omitted'&#93;</code> |
| <a id="decision-de948a9ed6b2"></a><code>value&#91;'latency_us_arith_mean'&#93;</code> | <code>arithmetic if arithmetic is not None and arithmetic &gt; 0 and (mode != 'correctness_only') else None → value&#91;'latency_us_arith_mean'&#93;</code> |
| <a id="decision-d98d6cb8c3e9"></a><code>value&#91;'latency_us_geomean'&#93;</code> | <code>latency if latency is not None and latency &gt; 0 and (mode != 'correctness_only') else None → value&#91;'latency_us_geomean'&#93;</code> |
| <a id="decision-a61bb70f2dda"></a><code>{'cutedsl':</code> | <code>{'cutedsl': 'cutedsl', 'cuda': 'cuda', 'flydsl': 'flydsl', 'gluon': 'gluon', 'triton': 'triton'}.get(framework, framework) → language</code> |
| <a id="decision-dc2cfca10ac2"></a><code>这里的实参/绑定只对其真实函数和分支负责。改变外部回调、上游输入或后端后需重走正常入口。</code> | <code>(0, 0) → (cudart, arch)</code> <br> <code>(0, 600, None) → (cudart, arch, specific_sms)</code> <br> <code>(&#91;&#93;, &#91;&#93;) → (samples, runs)</code> <br> <code>(directory, request, kernels, marker) → (self.directory, self.request, self.kernels, self.marker)</code> <br> <code>(self.command_evaluator if isinstance(request, CommandSpec) else self.evaluator).prepare(request) → reuse_completed and self.environment_identity → prepared</code> <br> <code>(stripped, '') → while addr - base &lt;= scan_limit ∧ text != SASS_MID_INSTR ∧ ¬(' ' in stripped) → (opcode, operands)</code> |
| <a id="decision-c222c96bf9fe"></a><code>这里的实参/绑定只对其真实函数和分支负责。改变外部回调、上游输入或后端后需重走正常入口。</code> | <code>(url, profile, ssh) → (self.url, self.profile, self.ssh)</code> |

固定源码示例。[embedding.py L78](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/embedding/embedding.py#L78) · [compilation_context.py L34-L59](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/compilation_context.py#L34-L59)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-eb938ee2474b"></a><code>CommandSpec</code> | <code>CommandSpec(Path(args.workspace).resolve(), command, args.timeout, environment, args.hardware, tuple(&#91;&#93; if args.no_sync else args.sync or transport.DEFAULT_SYNC_PATHS), 'preflight' if args.preflight or args.check_health else args.kind, num_gpus=args.num_gpus, input_files=inputs, output_options=output) → 返回调用者</code> |
| <a id="decision-d062e6af350a"></a><code>CommandSpec</code> | <code>CommandSpec(workspace, tuple(command), input_files=request.input_files, output_options=request.output_options, profile_options=request.profile_options, operation=gateway_kind) → public</code> |
| <a id="decision-2a3b468d52a4"></a><code>CommandSpec</code> | <code>CommandSpec(workspace=request.workspace, command=request.command, timeout=request.timeout, environment=request.environment, hardware=request.hardware, artifacts=request.sync, operation='preflight' if request.preflight else request.gateway_kind, cancel_event=request.cancel_event) → command</code> |
| <a id="decision-51f7f0e7d2d1"></a><code>Image.debian_slim</code> | <code>Image.debian_slim(python_version='3.12').apt_install('wget', 'curl', 'gnupg', 'git').run_commands('wget https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb', 'dpkg -i cuda-keyring_1.1-1_all.deb', 'apt-get update') → tmem_test_image</code> |
| <a id="decision-100f3d2b899d"></a><code>MnnvlMemory.address_refcnt&#91;MnnvlMemory.current_start_address&#93;</code> | <code>MnnvlMemory.address_refcnt.get(MnnvlMemory.current_start_address, 0) + 1 → MnnvlMemory.address_refcnt&#91;MnnvlMemory.current_start_address&#93;</code> |
| <a id="decision-44c3ee461421"></a><code>MnnvlMemory.allocated_map&#91;ptr&#93;</code> | <code>(mapping, aligned_size, mem_handles, MnnvlMemory.current_start_address, MnnvlMemory.current_rank_stride, MnnvlMemory.current_mem_offset) → MnnvlMemory.allocated_map&#91;ptr&#93;</code> |
| <a id="decision-3c0bb99c8771"></a><code>MnnvlMemory.current_rank_stride</code> | <code>0 → MnnvlMemory.address_refcnt&#91;start_address&#93; == 0 ∧ start_address == MnnvlMemory.current_start_address → MnnvlMemory.current_rank_stride</code> |
| <a id="decision-81b3ce356436"></a><code>TmaInfo</code> | <code>TmaInfo(cute_atom.CopyAtom(op, CopyBulkTensorTileG2SMulticastNonExecTrait(res&#91;0&#93;)), res&#91;1&#93;, stored_smem_layout) → isinstance(op, cpasync.CopyBulkTensorTileG2SMulticastOp) → 返回给调用方</code> <br> <code>TmaInfo(cute_atom.CopyAtom(op, CopyBulkTensorTileG2SNonExecTrait(res&#91;0&#93;)), res&#91;1&#93;, stored_smem_layout) → isinstance(op, cpasync.CopyBulkTensorTileG2SOp) → 返回给调用方</code> |
| <a id="decision-52ad56f3b609"></a><code>TmaInfo</code> | <code>TmaInfo(cute_atom.CopyAtom(op, CopyBulkTensorTileS2GNonExecTrait(res&#91;0&#93;)), res&#91;1&#93;, stored_smem_layout) → isinstance(op, cpasync.CopyBulkTensorTileS2GOp) → 返回给调用方</code> <br> <code>TmaInfo(cute_atom.CopyAtom(op, CopyReduceBulkTensorTileS2GNonExecTrait(res&#91;0&#93;)), res&#91;1&#93;, stored_smem_layout) → isinstance(op, cpasync.CopyReduceBulkTensorTileS2GOp) → 返回给调用方</code> |
| <a id="decision-01bdfca37258"></a><code>any</code> | <code>any((cap.workspace == workspace for cap in self.capabilities.values())) → 决定真/假分支</code> |
| <a id="decision-f0735d27aa81"></a><code>atomicAdd</code> | <code>atomicAdd(&amp;smem_total_tiles&#91;0&#93;, total_tiles_per_head) → hpc::attention::decode::kernels::assign_attention_decode_task_kernel</code> |
| <a id="decision-0b92e9a013aa"></a><code>atomicAdd</code> | <code>atomicAdd(ptr, val)；atomicAdd(&amp;local_histogram&#91;bucket&#93;, 1)；atomicAdd(&amp;current_hist&#91;i&#93;, local_histogram&#91;i&#93;)；atomicAdd(&amp;suffix_sum&#91;0&#93;, my_gt_count)；atomicAdd(&amp;suffix_sum&#91;1&#93;, my_eq_count)；atomicAdd(shared_output_counter, local_gt_count)；atomicAdd(&amp;state-&gt;output_counter, local_gt_count)；atomicAdd(&amp;local_offset_gt, 1)；atomicAdd(shared_output_counter, 1)；atomicAdd(&amp;state-&gt;output_counter, 1)；atomicAdd(&amp;state-&gt;sum_topk, block_sum)；atomicAdd(&amp;s_histogram&#91;bin&#93;, 1)；atomicAdd(&amp;s_counter, 1)；atomicAdd(&amp;s_last_remain, -1)；atomicAdd(&amp;s_num_input&#91;0&#93;, 1)；atomicAdd(&amp;s_histogram&#91;sub_bin&#93;, 1)；atomicAdd(&amp;s_num_input&#91;next_r_idx&#93;, 1) → flashinfer::sampling::red_release；old_val；i &lt; actual_chunk_size ∧ ((ordered &amp; mask) == static_cast&lt;OrderedType&gt;(prefix)) → flashinfer::sampling::RadixBuildLocalHistogram；(!SINGLE_CTA) ∧ i &lt; RADIX ∧ (local_histogram&#91;i&#93; &gt; 0) → flashinfer::sampling::RadixSelectOneRound；round &lt; NUM_ROUNDS ∧ i &lt; actual_chunk_size ∧ ((ordered &amp; mask) == static_cast&lt;OrderedType&gt;(prefix)) → flashinfer::sampling::RadixSelectFromSharedMemory；round &lt; NUM_ROUNDS ∧ (!SINGLE_CTA) ∧ i &lt; RADIX ∧ (local_histogram&#91;i&#93; &gt; 0) → flashinfer::sampling::RadixSelectFromSharedMemory；(lane == 0 &amp;&amp; my_gt_count &gt; 0) → flashinfer::sampling::RadixSelectFromSharedMemory；(TRACK_EQ_COUNT) ∧ (lane == 0 &amp;&amp; my_eq_count &gt; 0) → flashinfer::sampling::RadixSelectFromSharedMemory；(tx == 0) ∧ (local_gt_count &gt; 0) ∧ (SINGLE_CTA) → global_base_gt；i &lt; actual_chunk_size ∧ (ordered_val &gt; ordered_pivot) → local_pos；i &lt; actual_chunk_size ∧ (ordered_val == ordered_pivot) ∧ (SINGLE_CTA) → pos；iter &lt; total_iterations ∧ (k &gt;= vocab_size) ∧ (!SINGLE_CTA) ∧ (tx == 0 &amp;&amp; block_sum &gt; 0) → flashinfer::sampling::RadixTopKRenormProbKernel_MultiCTA；iter &lt; total_iterations ∧ (!SINGLE_CTA) ∧ (tx == 0 &amp;&amp; block_sum &gt; 0) → flashinfer::sampling::RadixTopKRenormProbKernel_MultiCTA；flashinfer::sampling::FilteredTopKUnifiedKernel；(topk == 0) ∧ (bin &gt; threshold_bin) → pos；(topk == 0) ∧ (value &gt; threshold) → pos；(topk == 0) ∧ (value &gt; threshold) ∧ (!DETERMINISTIC) ∧ (collect_eq &amp;&amp; value == threshold) → pos；(topk == 0) ∧ (bin &gt; threshold_bin) ∧ (bin == threshold_bin) → pos；(topk == 0) ∧ (bin &gt; threshold_bin) ∧ (bin == threshold_bin) ∧ (__builtin_expect(pos &lt; SMEM_INPUT_SIZE, 1)) → flashinfer::sampling::FilteredTopKUnifiedKernel；(topk == 0) ∧ i &lt; num_input ∧ (static_cast&lt;int&gt;(bin) &gt; threshold) → pos；(topk == 0) ∧ i &lt; num_input ∧ (static_cast&lt;int&gt;(bin) &gt; threshold) ∧ (static_cast&lt;int&gt;(bin) == threshold) → pos；(topk == 0) ∧ i &lt; num_input ∧ (static_cast&lt;int&gt;(bin) &gt; threshold) ∧ (static_cast&lt;int&gt;(bin) == threshold) ∧ (__builtin_expect(pos &lt; SMEM_INPUT_SIZE, 1)) → flashinfer::sampling::FilteredTopKUnifiedKernel；(topk == 0) ∧ (topk == 0) ∧ i &lt; num_input ∧ (static_cast&lt;int&gt;(bin) &gt; threshold) → pos；(topk == 0) ∧ (NUM_ROUNDS == 1) ∧ (s_refine_overflow) ∧ (coarse_bin == threshold_bin) → flashinfer::sampling::FilteredTopKUnifiedKernel；(topk == 0) ∧ (NUM_ROUNDS == 1) ∧ (s_refine_overflow) ∧ round &lt; NUM_ROUNDS ∧ (prefix_match) → flashinfer::sampling::FilteredTopKUnifiedKernel</code> |
| <a id="decision-6918e00588f5"></a><code>atomicAdd</code> | <code>atomicAdd(reinterpret_cast&lt;unsigned long long*&gt;(dst), static_cast&lt;uint64_t&gt;(m))；atomicAdd(dst, static_cast&lt;float&gt;(value))；atomicAdd(countHistogramSmem + bucket, static_cast&lt;IdxT&gt;(1))；atomicAdd(pFilterCnt, static_cast&lt;IdxT&gt;(1))；atomicAdd(reinterpret_cast&lt;unsigned long long*&gt;(histogram + i), static_cast&lt;unsigned long long&gt;(histogramSmem&#91;i&#93;))；atomicAdd(histogram + i, histogramSmem&#91;i&#93;)；atomicAdd(countHistogram + i, countHistogramSmem&#91;i&#93;) → (IsDeterministic) → flashinfer::sampling::air_top_p::histAtomicAdd；(pass == 0) → flashinfer::sampling::air_top_p::filterAndHistogram；(pass == 0) ∧ (previousBits == kthValueBits) ∧ (outBuf) → pos；(pass == 0) ∧ (previousBits == kthValueBits) → flashinfer::sampling::air_top_p::filterAndHistogram；i &lt; NUM_BUCKETS ∧ (histogramSmem&#91;i&#93; != 0) ∧ (IsDeterministic) → flashinfer::sampling::air_top_p::filterAndHistogram；i &lt; NUM_BUCKETS ∧ (countHistogramSmem&#91;i&#93; != 0) → flashinfer::sampling::air_top_p::filterAndHistogram</code> |
| <a id="decision-81e324098297"></a><code>atomicAdd</code> | <code>atomicAdd(shared_hist + bin, 1)；atomicAdd(shared_final_idx_count, 1)；atomicAdd(&amp;shared_num_cached_count&#91;0&#93;, 1)；atomicAdd(shared_hist + 256 + ((bits &gt;&gt; (LShiftStart - 8)) &amp; 0xff), 1)；atomicAdd(&amp;shared_num_cached_count&#91;phase&#93;, 1)；atomicAdd( shared_hist + (phase ^ 1) * 256 + (bits &gt;&gt; (LShiftStart - (t + 1) * 8) &amp; 0xff), 1)；atomicAdd(cluster.map_shared_rank(s_k_remaining_counter, 0), 1)；atomicAdd(cluster.map_shared_rank(shared_final_idx_count, 0), topk_num) → (pre_hist == nullptr) ∧ i &lt; seq_len → flashinfer::sampling::fast_topk_cuda_v4；(RUN_PHASE1) ∧ (bin &gt; threshold_bin) → topk_offset；(RUN_PHASE1) ∧ (bin == threshold_bin) → cached_offset；(RUN_PHASE1) ∧ (bin == threshold_bin) ∧ (cached_offset &lt; num_cached) → flashinfer::sampling::fast_topk_cuda_v4；(RUN_PHASE1) ∧ (bin == threshold_bin) ∧ (cached_offset &lt; num_cached) ∧ (g_off &lt; overflow_stride) → flashinfer::sampling::fast_topk_cuda_v4；t &lt;= NRemainingRounds ∧ i &lt; buf_len ∧ (bin &gt; threshold_bin) → topk_offset；t &lt;= NRemainingRounds ∧ i &lt; buf_len ∧ (bin == threshold_bin) ∧ (t &lt; NRemainingRounds) → cached_offset；t &lt;= NRemainingRounds ∧ i &lt; buf_len ∧ (bin == threshold_bin) ∧ (t &lt; NRemainingRounds) ∧ (cached_offset &lt; num_cached) → flashinfer::sampling::fast_topk_cuda_v4；t &lt;= NRemainingRounds ∧ i &lt; buf_len ∧ (bin == threshold_bin) ∧ (t &lt; NRemainingRounds) ∧ (cached_offset &lt; num_cached) ∧ (g_off &lt; overflow_stride) → flashinfer::sampling::fast_topk_cuda_v4；t &lt;= NRemainingRounds ∧ i &lt; buf_len ∧ (bin == threshold_bin) ∧ (t &lt; NRemainingRounds) ∧ (top_k_remaining &gt; 0 &amp;&amp; !exceeded_k_remaining_cnt) → k_remaining_cnt；t &lt;= NRemainingRounds ∧ i &lt; buf_len ∧ (bin == threshold_bin) ∧ (t &lt; NRemainingRounds) ∧ (top_k_remaining &gt; 0 &amp;&amp; !exceeded_k_remaining_cnt) ∧ (k_remaining_cnt &lt; top_k_remaining) → off；t &lt;= NRemainingRounds ∧ i &lt; g_buf_len ∧ (bin &gt; threshold_bin) → topk_offset；t &lt;= NRemainingRounds ∧ i &lt; g_buf_len ∧ (bin == threshold_bin) ∧ (t &lt; NRemainingRounds) → cached_offset；t &lt;= NRemainingRounds ∧ i &lt; g_buf_len ∧ (bin == threshold_bin) ∧ (t &lt; NRemainingRounds) ∧ (cached_offset &lt; num_cached) → flashinfer::sampling::fast_topk_cuda_v4；t &lt;= NRemainingRounds ∧ i &lt; g_buf_len ∧ (bin == threshold_bin) ∧ (t &lt; NRemainingRounds) ∧ (cached_offset &lt; num_cached) ∧ (g_off &lt; overflow_stride) → flashinfer::sampling::fast_topk_cuda_v4；t &lt;= NRemainingRounds ∧ i &lt; g_buf_len ∧ (bin == threshold_bin) ∧ (t &lt; NRemainingRounds) ∧ (top_k_remaining &gt; 0 &amp;&amp; !exceeded_k_remaining_cnt) → k_remaining_cnt；t &lt;= NRemainingRounds ∧ i &lt; g_buf_len ∧ (bin == threshold_bin) ∧ (t &lt; NRemainingRounds) ∧ (top_k_remaining &gt; 0 &amp;&amp; !exceeded_k_remaining_cnt) ∧ (k_remaining_cnt &lt; top_k_remaining) → off；(NClusters &gt; 1) ∧ (block_id &gt; 0) ∧ (threadIdx.x == 0) → topk_start</code> |
| <a id="decision-55964d3ebc65"></a><code>atomicAdd</code> | <code>atomicAdd(smemExpertCount + scoreIdx.idx, 1)；atomicAdd(&amp;smemExpertCount&#91;idx&#93;, 1)；atomicAdd(&amp;params.mPtrExpertCounts&#91;expert&#93;, localExpertCount)；atomicAdd(smemExpertCount + expertIndexes&#91;ii&#93;, 1)；atomicAdd(&amp;params.mPtrExpertCounts&#91;params.mNumExperts + expert&#93;, localExpertCount)；atomicAdd(smemExpertCount + expertIdx, 1)；atomicAdd(&amp;params.mPtrExpertCounts&#91;threadIdx.x&#93;, localExpertCount) → moe::dev::routing::routingPermutation；(isLocalExpert) → moe::dev::routing::routingIndicesHistogramKernel；e &lt; ExpertsPerThread ∧ (expert &lt; params.mNumExperts) → moe::dev::routing::routingIndicesHistogramKernel；tileIdx &lt; numTiles → moe::dev::routing::routingIndicesOffsetsKernel；tileIdx &lt; numTiles ∧ e &lt; ExpertsPerThread ∧ (expert &lt; params.mNumExperts) → tileExpertOffset；moe::dev::routing::routingIndicesCoopKernel；(threadIdx.x &lt; params.mNumExperts) → blockExpertOffset</code> |
| <a id="decision-2756a000d515"></a><code>atomicAdd</code> | <code>atomicAdd(total_blocks_smem, total_blocks) → (int(gridDim.x) &gt; 1 &#124;&#124; num_splits_static == 1) ∧ (lane == 0) → flash::prepare_varlen_num_blocks_kernel</code> |
| <a id="decision-ff1b27ebd468"></a><code>atomicCAS</code> | <code>atomicCAS(claims + owner_, 0ULL, token) → (header_-&gt;magic != kMagic &#124;&#124; header_-&gt;abi_major != kAbiMajor &#124;&#124; header_-&gt;header_bytes != sizeof(TraceBufferHeader) &#124;&#124; header_-&gt;record_bytes != sizeof(TraceRecord)) ∧ (owner_ &gt;= header_-&gt;owner_count) → previous</code> |
| <a id="decision-c9e6d85a44be"></a><code>atomicMax</code> | <code>atomicMax(&amp;dst, src) → i &lt; ThrdRegRowMax::size → SMemWarpRowMax::atomicMaxUpdate</code> <br> <code>atomicMax(&amp;smemColMax&#91;8 * n + 2 * lane + j&#93;, colMax&#91;n&#93;&#91;j&#93;) → (lane &lt; 4) ∧ n &lt; src.cols ∧ j &lt; 2 → computeWarpGrpColMax_sync</code> |
| <a id="decision-a63a96b12322"></a><code>atomicMax</code> | <code>atomicMax(&amp;smem_group_absmax&#91;local_group&#93;, __float_as_uint(absval)) → (GetQuantType&lt;Pattern&gt; == QuantType::kFP8) ∧ (GetQuantType&lt;Pattern&gt; == QuantType::kPerTokenGroupFP8Packed) ∧ (use_warp_shuffle) ∧ i &lt; VEC_SIZE → flashinfer::trtllm_allreduce_fusion::FusedOp::operator</code> <br> <code>atomicMax(reinterpret_cast&lt;int*&gt;(&amp;amax&#91;h * NUM_SCALES + blk&#93;), __float_as_int(fabsf(__bfloat162float(q_base&#91;h * DIM + idx % D_NOPE&#93;)))) → idx &lt; valid_hpb * D_NOPE → quantize_q_to_smem</code> |
| <a id="decision-0139204a6c7c"></a><code>atomicOr</code> | <code>atomicOr(&amp;header_-&gt;status, static_cast&lt;u32&gt;(bad_header))；atomicOr(&amp;header_-&gt;status, static_cast&lt;u32&gt;(bad_owner))；atomicOr(&amp;header_-&gt;status, static_cast&lt;u32&gt;(duplicate_owner))；atomicOr(&amp;header_-&gt;status, static_cast&lt;u32&gt;(overflow))；atomicOr(&amp;header_-&gt;status, static_cast&lt;u32&gt;(bad_sm)) → (header_-&gt;magic != kMagic &#124;&#124; header_-&gt;abi_major != kAbiMajor &#124;&#124; header_-&gt;header_bytes != sizeof(TraceBufferHeader) &#124;&#124; header_-&gt;record_bytes != sizeof(TraceRecord)) → atrex::timeline::Recorder::Recorder；(header_-&gt;magic != kMagic &#124;&#124; header_-&gt;abi_major != kAbiMajor &#124;&#124; header_-&gt;header_bytes != sizeof(TraceBufferHeader) &#124;&#124; header_-&gt;record_bytes != sizeof(TraceRecord)) ∧ (owner_ &gt;= header_-&gt;owner_count) → atrex::timeline::Recorder::Recorder；(header_-&gt;magic != kMagic &#124;&#124; header_-&gt;abi_major != kAbiMajor &#124;&#124; header_-&gt;header_bytes != sizeof(TraceBufferHeader) &#124;&#124; header_-&gt;record_bytes != sizeof(TraceRecord)) ∧ (owner_ &gt;= header_-&gt;owner_count) ∧ (cta &gt;= 0xffffffffULL) → atrex::timeline::Recorder::Recorder；(header_-&gt;magic != kMagic &#124;&#124; header_-&gt;abi_major != kAbiMajor &#124;&#124; header_-&gt;header_bytes != sizeof(TraceBufferHeader) &#124;&#124; header_-&gt;record_bytes != sizeof(TraceRecord)) ∧ (owner_ &gt;= header_-&gt;owner_count) ∧ (previous != 0ULL) → atrex::timeline::Recorder::Recorder；(sequence &gt;= header_-&gt;records_per_owner) → atrex::timeline::Recorder::emit；(slot &gt;= header_-&gt;capacity) → atrex::timeline::Recorder::emit；(sm &gt;= 1024U) → atrex::timeline::Recorder::emit</code> |
| <a id="decision-b17cdf6b2387"></a><code>atomicOr</code> | <code>atomicOr(&amp;s_refine_overflow, 1) → (topk == 0) ∧ (bin &gt; threshold_bin) ∧ (bin == threshold_bin) ∧ (__builtin_expect(pos &lt; SMEM_INPUT_SIZE, 1)) → flashinfer::sampling::FilteredTopKUnifiedKernel；(topk == 0) ∧ i &lt; num_input ∧ (static_cast&lt;int&gt;(bin) &gt; threshold) ∧ (static_cast&lt;int&gt;(bin) == threshold) ∧ (__builtin_expect(pos &lt; SMEM_INPUT_SIZE, 1)) → flashinfer::sampling::FilteredTopKUnifiedKernel</code> |
| <a id="decision-a8dd977124af"></a><code>coalesce</code> | <code>coalesce(composition(cta_v_map, inv_smem_layout))；coalesce(gtensor.compose(glayout_V), Shape&lt;Shape&lt;_1,_1&gt;&gt;{})；coalesce(stensor.compose(slayout_V), Shape&lt;Shape&lt;_1,_1&gt;&gt;{}) → sidx2gmode_full；gtensor_v；stensor_v</code> <br> <code>coalesce(composition(cta_v_map, inv_smem_layout))；coalesce(gtensor.compose(layout_V, _), Shape&lt;Shape&lt;_1,_1&gt;,_1&gt;{})；coalesce(stensor.compose(layout_V, _), Shape&lt;Shape&lt;_1,_1&gt;,_1&gt;{}) → sidx2gmode_full；gtensor_v；stensor_v</code> |
| <a id="decision-5d7b41f51f9b"></a><code>command.workspace.absolute</code> | <code>command.workspace.absolute() → item ∈ command.input_files ∧ path.as_posix() in _PROTECTED_FILES or path.parts&#91;0&#93; in {'atrex-bench', 'profiling'} → original</code> |
| <a id="decision-cbf2ef6caee3"></a><code>composition</code> | <code>composition( SmemLayoutV{}, make_ordered_layout(make_shape(get&lt;1&gt;(TileShape_PDV{}), get&lt;2&gt;(TileShape_PDV{}), Int&lt;NUM_STAGES&gt;{}), Step&lt;_2, _1, _3&gt;{})) → flashinfer::AttentionKernelTraits</code> <br> <code>composition(SmemLSESwizzle{}, Layout&lt;Shape&lt;Int&lt;8&gt;, Int&lt;kBlockMSmem&gt;&gt;, Stride&lt;Int&lt;kBlockMSmem&gt;, _1&gt;&gt;{}) → flash::FlashAttnFwdCombine</code> |
| <a id="decision-9f7894a3ae1f"></a><code>composition</code> | <code>composition(SmemLayoutDivideV{}, make_layout(FactoringShapeV{}))；composition( SmemLayoutVt{}, make_ordered_layout(product_each(shape(SmemLayoutV{})), Step&lt;_2, _1, _3&gt;{}))；composition(SmemLayoutDivideVt{}, make_layout(FactoringShapeVt{})) → flashinfer::TranposeTraits_64x64</code> |
| <a id="decision-952d0b659c77"></a><code>composition</code> | <code>composition(Swizzle&lt;kSwizzle, 3, 3&gt;{}, Layout&lt;Shape&lt;Int&lt;8&gt;, Int&lt;kBlockKSmem&gt;&gt;, Stride&lt;Int&lt;kBlockKSmem&gt;, _1&gt;&gt;{})；cute::composition(SmemLayoutdQ{}, make_layout(make_shape(get&lt;1&gt;(TileShape_MK{}), get&lt;0&gt;(TileShape_MK{})), make_stride(Int&lt;get&lt;0&gt;(TileShape_MK{})&gt;{}, _1{}))) → flash::FlashAttnBwdPostprocessConvertdQ</code> |
| <a id="decision-c1f46c6dea94"></a><code>composition</code> | <code>composition(Swizzle&lt;kSwizzle, 3, 3&gt;{}, Layout&lt;Shape&lt;_8, Int&lt;kBlockKSmem&gt;&gt;, Stride&lt;Int&lt;kBlockKSmem&gt;, _1&gt;&gt;{})；composition(SmemLayoutKV{}, make_layout(Shape&lt;Int&lt;kHeadDim&gt;, Int&lt;kBlockN&gt;&gt;{}, GenRowMajor{}))；composition(Swizzle&lt;kSwizzle, 3, 3&gt;{}, Layout&lt;Shape&lt;Int&lt;8&gt;, Int&lt;kBlockKSmem&gt;&gt;, Stride&lt;Int&lt;kBlockKSmem&gt;, _1&gt;&gt;{})；composition(Swizzle&lt;kSwizzle, 3, 3&gt;{}, Layout&lt;Shape&lt;Int&lt;kBlockM / kNWarps&gt;, Int&lt;kBlockKSmem&gt;&gt;, Stride&lt;Int&lt;kBlockKSmem&gt;, _1&gt;&gt;{})；composition(Swizzle&lt;kSwizzlePdS, 3, 3&gt;{}, Layout&lt;Shape&lt;Int&lt;kBlockM&gt;, Int&lt;kPBlockN&gt;&gt;, Stride&lt;Int&lt;kPBlockN&gt;, _1&gt;&gt;{})；composition(SmemLayoutPdS{}, make_layout(Shape&lt;Int&lt;kBlockN&gt;, Int&lt;kBlockM&gt;&gt;{}, GenRowMajor{}))；composition(SmemLayoutQdO{}, make_layout(Shape&lt;Int&lt;kHeadDim&gt;, Int&lt;kBlockM&gt;&gt;{}, GenRowMajor{})) → Flash_fwd_kernel_traits；Flash_bwd_kernel_traits</code> |
| <a id="decision-69b5bd989cff"></a><code>composition</code> | <code>composition(Swizzle&lt;kSwizzle, kSwizzleBase, kSwizzleBase&gt;{}, Layout&lt;Shape&lt;_8, Int&lt;kBlockKGmem&gt;&gt;, Stride&lt;Int&lt;kBlockKGmem&gt;, _1&gt;&gt;{}) → flash::CollectiveEpilogueFwd</code> |
| <a id="decision-f7329b5b196f"></a><code>composition</code> | <code>composition(cta_v_map, inv_smem_layout)；composition(inv_smem_layout, num_elems_per_tma)；composition(inv_smem_layout, composition(layout_t, cta_t_map))；composition(layout_t, cta_t_map)；composition(make_layout(Int&lt;1&gt;{}, shape_div(size(tma_layout_v), cosize(cta_layout))), cta_layout) → cute::detail::construct_tma_gbasis；layout_v；layout_T；cute::detail::make_tma_copy_tiled；tma_layout_t</code> |
| <a id="decision-ff6e0ce4ae7f"></a><code>composition</code> | <code>composition(inv_tmem_layout, atom_t_layout)；composition(make_layout(flat_tmem_shape, replace&lt;i&gt;(flat_tmem_zeros, Int&lt;1&gt;{})), layout_t_tmem)；composition(make_layout(flat_tmem_shape), tiler)；composition(left_inverse(tile2tmem), layout_t_tmem) → layout_t_tmem；cute::make_tmem_warp_partitioner；tile2tmem；layout_tv</code> |
| <a id="decision-2cba7fd4df22"></a><code>composition</code> | <code>composition(layout.layout_a(), smem_ptr_flag_bits&lt;B*N&gt;{}, upcast&lt;N&gt;(layout.layout_b()))；composition(layout.layout_a(), smem_ptr_flag_bits&lt;B/N&gt;{}, downcast&lt;N&gt;(layout.layout_b()))；composition(recast_layout&lt;uint8_t,uint_bit_t&lt;B&gt;&gt;(layout.layout_a()), Int&lt;0&gt;{}, layout.layout_b())；composition(new_swizzle, Int&lt;0&gt;{}, tensor.layout()) → 返回给调用者；(SwizzleFn::num_bits == 0) → cute::as_position_independent_swizzle_tensor</code> |
| <a id="decision-34d9406669bb"></a><code>consumer_wait</code> | <code>consumer_wait(pipeline_k, smem_pipe_read_k)；consumer_wait(pipeline_v, smem_pipe_read_v) → flashinfer::mma_f16；masking_step &lt; n_masking_steps &amp;&amp; kv_tile_idx &gt; swa_begin_kv_tile_idx → flashinfer::mma_f16；kv_tile_idx &gt; swa_end_kv_tile_idx + 1 → flashinfer::mma_f16；(LEFT_SLIDING_WINDOW) ∧ kv_tile_idx &gt; swa_begin_kv_tile_idx → flashinfer::mma_f16</code> |
| <a id="decision-acf5c1528f53"></a><code>consumer_wait</code> | <code>consumer_wait(pipeline_k, smem_pipe_read_k)；consumer_wait(pipeline_vt, smem_pipe_read_v) → flashinfer::mma_fp8；masking_step &lt; n_masking_steps &amp;&amp; kv_tile_idx &gt; swa_begin_kv_tile_idx → flashinfer::mma_fp8；kv_tile_idx &gt; swa_end_kv_tile_idx + 1 → flashinfer::mma_fp8</code> |
| <a id="decision-3fac5cbee68e"></a><code>consumer_wait</code> | <code>consumer_wait(pipeline_kv, smem_pipe_read_kv)；consumer_wait(pipeline_q, smem_pipe_read_q) → (warp_group_idx == 0) ∧ work_idx &lt; work_indptr&#91;blockIdx.y + 1&#93; ∧ kv_tile_idx &gt;= 0 → flashinfer::mla::hopper::BatchMLAPageAttentionHopperKernel；(warp_group_idx == 0) ∧ work_idx &lt; work_indptr&#91;blockIdx.y + 1&#93; ∧ (has_kv) → flashinfer::mla::hopper::BatchMLAPageAttentionHopperKernel；(warp_group_idx == 0) ∧ work_idx &lt; work_indptr&#91;blockIdx.y + 1&#93; → flashinfer::mla::hopper::BatchMLAPageAttentionHopperKernel；(warp_group_idx == 0) ∧ work_idx &lt; work_indptr&#91;blockIdx.y + 1&#93; ∧ kv_tile_idx &gt;= mask_tile_idx &amp;&amp; kv_tile_idx &gt; 0 → flashinfer::mla::hopper::BatchMLAPageAttentionHopperKernel；(warp_group_idx == 0) ∧ work_idx &lt; work_indptr&#91;blockIdx.y + 1&#93; ∧ kv_tile_idx + 1 &gt; NUM_STAGES → flashinfer::mla::hopper::BatchMLAPageAttentionHopperKernel</code> |
| <a id="decision-ac3e903b4acd"></a><code>consumer_wait</code> | <code>consumer_wait(pipeline_q, smem_pipe_read_q)；consumer_wait(pipeline_k, smem_pipe_read_k)；consumer_wait(pipeline_v, smem_pipe_read_v) → nvfp4_attention::CollectiveMainloopFwd::mma；tile_idx &lt; n_block_count → nvfp4_attention::CollectiveMainloopFwd::mma</code> |
| <a id="decision-e2be5bda557f"></a><code>context.workspace</code> | <code>context.workspace != capability.workspace → 决定真/假分支</code> |
| <a id="decision-e84f1af6f2e8"></a><code>copy_if</code> | <code>copy_if(gmem_to_smem_a_tiled_copy, tApA(_,k), tAgAk(_,_,k), tAsA(_,_,k,write_stage))；copy_if(gmem_to_smem_b_tiled_copy, tBpB(_,k), tBgBk(_,_,k), tBsB(_,_,k,write_stage))；copy_if(gmem_to_smem_a_tiled_copy, tApA, tAgA(_,_,_,*k_tile_iter), tAsA(_,_,_,write_stage))；copy_if(gmem_to_smem_b_tiled_copy, tBpB, tBgB(_,_,_,*k_tile_iter), tBsB(_,_,_,write_stage)) → (k_residue != 0 &amp;&amp; k_tile_count &gt; 0) ∧ ( int(get&lt;1&gt;(tAcAk(0,0,k))) &gt;= 0) → cutlass::gemm::collective::load；(k_residue != 0 &amp;&amp; k_tile_count &gt; 0) ∧ (int(get&lt;1&gt;(tBcBk(0,0,k))) &gt;= 0) → cutlass::gemm::collective::load；cutlass::gemm::collective::load</code> |
| <a id="decision-6e21b5bf4c02"></a><code>copy_if</code> | <code>copy_if(tApA, tAgA, tBgB)；copy_if(tApA, tAgA, tAsA)；copy_if(tBpB, tBsB, tBgB) → mat_transpose_cute_reg_kernel；mat_transpose_cute_smem_kernel</code> |
| <a id="decision-922e04f64b59"></a><code>cuTensorMapEncodeTiled</code> | <code>cuTensorMapEncodeTiled( &amp;tma_desc, tma_format, tma_dim, gmem_address, gmem_prob_shape.data(), gmem_prob_stride.data() + 1, smem_box_shape.data(), smem_box_stride.data(), tma_interleave, smem_swizzle, tma_l2Promotion, tma_oobFill) → result</code> <br> <code>cuTensorMapEncodeTiled(&amp;desc, tmaDataFormat, dim, gmemAddr, shapes.data(), stridesInBytes.data(), boxDim.data(), tileStrides.data(), CU_TENSOR_MAP_INTERLEAVE_NONE, swizzleType, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, oobFill) → result</code> |
| <a id="decision-eaefa1fd4358"></a><code>cute::tiled_divide</code> | <code>cute::tiled_divide(mLSEpartial, Shape&lt;_1, Int&lt;kGmemElemsPerLoadLSE&gt;&gt;{})；cute::tiled_divide(mOpartial_cur, Shape&lt;Int&lt;kGmemElemsPerLoad&gt;&gt;{})；cute::tiled_divide(mO, Shape&lt;_1, Int&lt;kGmemElemsPerLoad&gt;&gt;{}) → mLSEpartial_copy；m &lt; size&lt;1&gt;(tOcO) ∧ (tObidh(m) &gt;= 0) → mOpartial_cur_copy；mO_copy</code> |
| <a id="decision-1b2da0054b8c"></a><code>cute::tiled_divide</code> | <code>cute::tiled_divide(mQ_cur, Shape&lt;Int&lt;kGmemElemsPerLoad&gt;&gt;{})；cute::tiled_divide(mO_cur, Shape&lt;Int&lt;kGmemElemsPerStore&gt;&gt;{})；cute::tiled_divide(tOrO_rowcol, Shape&lt;_1, Int&lt;kGmemElemsPerStoreDirect&gt;&gt;{})；cute::tiled_divide(mO_cur, Shape&lt;Int&lt;kGmemElemsPerStoreDirect&gt;&gt;{}) → m &lt; size&lt;1&gt;(tQsQ) ∧ (idx &lt; seqlen_q * qhead_per_khead) → mQ_cur_copy；m &lt; size&lt;1&gt;(tOrO) ∧ (idx &lt; seqlen_o * qhead_per_khead) → mO_cur_copy；tOrO_copy；m &lt; size&lt;1&gt;(tOrO_copy) ∧ (row &lt; seqlen_o * qhead_per_khead) → mO_cur_copy</code> |
| <a id="decision-e4657a2cf2fb"></a><code>cute::tiled_divide</code> | <code>cute::tiled_divide(make_tensor(make_gmem_ptr(cos_ptr), Shape&lt;Int&lt;kHeadDim / 2&gt;&gt;{}), Shape&lt;Int&lt;kGmemElemsPerLoadCur&gt;&gt;{})；cute::tiled_divide(make_tensor(make_gmem_ptr(sin_ptr), Shape&lt;Int&lt;kHeadDim / 2&gt;&gt;{}), Shape&lt;Int&lt;kGmemElemsPerLoadCur&gt;&gt;{})；cute::tiled_divide(sQ, Shape&lt;_1, Int&lt;kGmemElemsPerLoad&gt;&gt;{})；cute::tiled_divide(mK_cur, Shape&lt;Int&lt;kGmemElemsPerLoad&gt;&gt;{})；cute::tiled_divide(sK, Shape&lt;_1, Int&lt;kGmemElemsPerLoad&gt;&gt;{})；cute::tiled_divide(gK, Shape&lt;_1, Int&lt;kGmemElemsPerLoad&gt;&gt;{}) → m &lt; (!FixedPosition ? size&lt;1&gt;(tRgCos) : 1) ∧ (idx &lt; max_seqlen * qhead_per_khead) → mCos_copy；m &lt; (!FixedPosition ? size&lt;1&gt;(tRgCos) : 1) ∧ (idx &lt; max_seqlen * qhead_per_khead) → mSin_copy；sQ_copy；m &lt; size&lt;1&gt;(tKsK) ∧ (PagedKVNonTMA) → 返回给调用者；sK_copy；gK_copy；m &lt; size&lt;1&gt;(tKcK) ∧ (PagedKVNonTMA) → 返回给调用者</code> |
| <a id="decision-974133cef186"></a><code>cute::tiled_divide</code> | <code>cute::tiled_divide(tOrO_rowcol, Shape&lt;_1, Int&lt;kGmemElemsPerStoreDirect&gt;&gt;{})；cute::tiled_divide(tOgO_rowcol, Shape&lt;_1, Int&lt;kGmemElemsPerStoreDirect&gt;&gt;{}) → (Use_TMA_O) ∧ (!is_split) ∧ (!PackGQA) → tOrO_copy；(Use_TMA_O) ∧ (!is_split) ∧ (!PackGQA) → tOgO_copy</code> |
| <a id="decision-06e9a1501d95"></a><code>dist.barrier</code> | <code>dist.barrier(group=group) → create_shared_buffer</code> <br> <code>dist.barrier(group=group) → ¬(use_symm_dev_mem) → trtllm_create_ipc_workspace_for_all_reduce_fusion</code> |
| <a id="decision-945da751751f"></a><code>experiment.command_result</code> | <code>experiment.command_result(record.ref) → record.kind == 'command' and record.phase == 'complete' and (operation != 'same_allocation_abba') → receipt</code> |
| <a id="decision-610156832741"></a><code>k_alignment_options</code> | <code>&#91;(128, 128)&#93; if get_arch_major() == 9 else &#91;(32, 32), (128, 128), (192, 192)&#93; → dtype == torch.bfloat16 → k_alignment_options</code> |
| <a id="decision-a32f4c774bbe"></a><code>left_inverse</code> | <code>left_inverse(tmem_layout)；left_inverse(tile2tmem) → cute::make_tmem_warp_partitioner</code> |
| <a id="decision-4a1276f32cab"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(mA.shape())；make_identity_tensor(mB.shape()) → mat_transpose_cute_reg_kernel；mat_transpose_cute_smem_kernel</code> <br> <code>make_identity_tensor(make_shape(Int&lt;D_PER_CTA&gt;{}, Int&lt;NPREDICTED_PAD_MMA_M&gt;{}))；make_identity_tensor(make_shape(Int&lt;NPREDICTED_PAD_MMA_M&gt;{}, Int&lt;N_TILE&gt;{}))；make_identity_tensor(make_shape(Int&lt;D_PER_CTA&gt;{}, Int&lt;SmemT::NPREDICTED_PAD_MMA_M&gt;{})) → id_tile；id_DxT</code> |
| <a id="decision-10d36dbda87f"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(make_shape(Int&lt;ROWS_PAD&gt;{}, Int&lt;SMEM_COLS&gt;{}))；make_identity_tensor(make_shape(Int&lt;NPREDICTED_PAD_MMA_M&gt;{}, Int&lt;N_HALF&gt;{}))；make_identity_tensor(make_shape(Int&lt;NPREDICTED_PAD_MMA_M&gt;{}, Int&lt;D_SMEM_COLS&gt;{}))；make_identity_tensor(make_shape(Int&lt;NPREDICTED_PAD_MMA_N&gt;{}, Int&lt;DSTATE&gt;{})) → id；id_half；cX；cB</code> |
| <a id="decision-e224f293ccae"></a><code>not</code> | <code>not uses_shared_paged_kv_idx and block_tables.shape&#91;1&#93; != 2 → 决定真/假分支</code> |
| <a id="decision-b8ace388bcc3"></a><code>pipeline.NamedBarrier</code> | <code>pipeline.NamedBarrier(barrier_id=self.tmem_ptr_sync_bar_id, num_threads=tpw + tpw * n_compute * 2) → tmem_ptr_sync</code> |
| <a id="decision-adffa99b76c4"></a><code>right_inverse</code> | <code>right_inverse(get_nonswizzle_portion(slayout))；right_inverse(get_nonswizzle_portion(layout&lt;0&gt;(stensor))) → inv_smem_layout</code> |
| <a id="decision-9b662ebc0fba"></a><code>role</code> | <code>role not in WORKSPACE_LAYOUTS → role != 'optimizer' → 决定真/假分支</code> |
| <a id="decision-504e739d0187"></a><code>sandbox_command</code> | <code>sandbox_command(workspace, hardware, '', '', 60, &#91;&#93;, ssh=ssh, ssh_init=ssh_init, health_command=health_command, preflight=True) → result</code> |
| <a id="decision-c75c1bae8a24"></a><code>smem</code> | <code>smem &gt; SMEM_LIMIT → 决定真/假分支</code> |
| <a id="decision-137c10f06bb7"></a><code>smem_max</code> | <code>smem_max &lt;= 0 → 决定真/假分支</code> |
| <a id="decision-6e1fc6c31c70"></a><code>smem_usage</code> | <code>smem_usage &gt; smem_capacity → 决定真/假分支</code> |
| <a id="decision-4b7d1c2b8b34"></a><code>snapshot_command_inputs</code> | <code>snapshot_command_inputs(Path(args.workspace).resolve(), tuple(args.input), filesystem_access=None, max_file_bytes=args.max_input_file_mb * 1024 * 1024) → args.input → (inputs, skipped)</code> <br> <code>snapshot_command_inputs(workspace, existing, filesystem_access=command.filesystem_access, max_file_bytes=None) → (files, skipped)</code> |
| <a id="decision-902aa13f6c58"></a><code>tiled_divide</code> | <code>tiled_divide(SmemLayoutV{}, TransposeShapeAtom_{})；tiled_divide(SmemLayoutVtTrans{}, TransposeShapeAtom_{}) → flashinfer::TranposeTraits_64x64</code> |
| <a id="decision-d48c17487f63"></a><code>torch.cuda.current_stream</code> | <code>torch.cuda.current_stream() → decode_cp_a2a_init_workspace</code> <br> <code>torch.cuda.current_stream().synchronize() → decode_cp_a2a_init_workspace</code> |
| <a id="decision-5f338897a90c"></a><code>workspace</code> | <code>workspace is None or capabilities is None → 决定真/假分支</code> |

固定源码示例。[dcp_alltoall.py L223](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/comm/dcp_alltoall.py#L223) · [kernel_traits.h L80-L271](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/kernel_traits.h#L80-L271)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-f1b6c50b1f40"></a><code>CUDAExtension</code> | <code>CUDAExtension(name='fused_dense_lib', sources=&#91;'fused_dense.cpp', 'fused_dense_cuda.cu'&#93;, extra_compile_args={'cxx': &#91;'-O3'&#93;, 'nvcc': append_nvcc_threads(&#91;'-O3'&#93;)}) → &lt;module&gt;</code> |
| <a id="decision-ccc5f68dc0e4"></a><code>INSTRUCTION_STRIDE</code> | <code>16 → INSTRUCTION_STRIDE</code> |
| <a id="decision-09df5ece2e19"></a><code>M</code> | <code>M % (atom_layout_m * 64) != 0 or N % (atom_layout_n * 8) != 0 → 决定真/假分支</code> |
| <a id="decision-5b5f9df34f67"></a><code>Tensor</code> | <code>Tensor(&#91;'batch_dim', 'cp_size', 'head_dim'&#93;, description='Per-rank partial attention outputs &#91;..., cp_size, D&#93;.') → decode_cp_a2a_alltoall_trace</code> <br> <code>Tensor(&#91;'batch_dim', 'cp_size', 'stats_dim'&#93;, description='Per-rank softmax stats &#91;..., cp_size, S&#93;.') → decode_cp_a2a_alltoall_trace</code> <br> <code>Tensor(&#91;'batch_size', 'dim', 'dstate'&#93;, description='Recurrent SSM state (mutated in-place).') → selective_state_update_trace</code> <br> <code>Tensor(&#91;'batch_size', 'dim'&#93;) → selective_state_update_trace</code> |
| <a id="decision-97789afda3b8"></a><code>Tensor</code> | <code>Tensor(&#91;'batch_size', 'dim'&#93;, optional=True) → selective_state_update_trace</code> <br> <code>Tensor(&#91;'dim', 'dstate'&#93;) → selective_state_update_trace</code> <br> <code>Tensor(&#91;'dim'&#93;) → selective_state_update_trace</code> <br> <code>Tensor(&#91;'dim'&#93;, optional=True) → selective_state_update_trace</code> <br> <code>Tensor(&#91;'hidden_dim'&#93;, optional=True, description='RMSNorm weight (patterns 1..5).') → allreduce_fusion_trace</code> |
| <a id="decision-40c46658808b"></a><code>Tensor</code> | <code>Tensor(&#91;'num_tokens', 'hidden_dim'&#93;, description="Pre-reduction token activations (this rank's shard).") → allreduce_fusion_trace</code> <br> <code>Tensor(&#91;'num_tokens', 'hidden_dim'&#93;, optional=True, description='Residual to add (patterns 1..5).') → allreduce_fusion_trace</code> <br> <code>Tensor(&#91;'seq_len', 'num_heads', 'head_dim'&#93;, description='Attention output (updated in-place with merged result).') → merge_state_in_place_trace</code> |
| <a id="decision-08372896adb5"></a><code>Tensor</code> | <code>Tensor(&#91;'seq_len', 'num_heads', 'head_dim'&#93;, description='Attention output from KV segment 〈x〉') → merge_state_trace；x 取 A.、B.</code> <br> <code>Tensor(&#91;'seq_len', 'num_heads', 'head_dim'&#93;, description='Other attention output to merge in.') → merge_state_in_place_trace</code> <br> <code>Tensor(&#91;'seq_len', 'num_states', 'num_heads', 'head_dim'&#93;, description='Attention outputs from all KV segments.') → merge_states_trace</code> |
| <a id="decision-8e8b26394827"></a><code>TiledMma::make_fragment_A</code> | <code>TiledMma::make_fragment_A(arg)；TiledMma::make_fragment_A(sS) → 返回给调用者；fragment_compute</code> <br> <code>TiledMma::make_fragment_A(sA_real)；TiledMma::make_fragment_A(sA_imag) → tCrA_real；tCrA_imag</code> |
| <a id="decision-0a7219f6eaca"></a><code>TiledMma::make_fragment_B</code> | <code>TiledMma::make_fragment_B(sB_real)；TiledMma::make_fragment_B(sB_imag) → tCrB_real；tCrB_imag</code> |
| <a id="decision-028fcb7daf81"></a><code>TiledMmaKQ::make_fragment_B</code> | <code>TiledMmaKQ::make_fragment_B(sQ)；TiledMmaVDO::make_fragment_B(sDO)；TiledMmaDSK::make_fragment_B(sKT)；TiledMmaDSQ::make_fragment_B(sQT)；TiledMmaPDO::make_fragment_B(sDOT) → tSTrQ；tDPTrDO；tDQrKT；tDKrQT；tDVrDOT</code> |
| <a id="decision-97b23ae6cd5f"></a><code>TiledMmaPV::make_fragment_C</code> | <code>TiledMmaPV::make_fragment_C(partition_shape_C(TiledMmaPV{}, take&lt;0, 2&gt;(TileShapePV{}))) → tOtO</code> |
| <a id="decision-d1ff86a3c8a1"></a><code>TiledMmaQK::make_fragment_A</code> | <code>TiledMmaQK::make_fragment_A(sQ)；TiledMmaDOV::make_fragment_A(sDO)；TiledMmaDSK::make_fragment_A(sDS)；TiledMmaDSQ::make_fragment_A(sDST)；TiledMmaPDO::make_fragment_A(sP) → tSTrQ；tDPTrDO；tDQrDS；tDKrDST；tDVrP</code> <br> <code>TiledMmaQK::make_fragment_A(sQ)；TiledMmaPV::make_fragment_A(sP) → tSrQ；tOrP</code> |
| <a id="decision-49bc88544196"></a><code>TiledMmaQK::make_fragment_B</code> | <code>TiledMmaQK::make_fragment_B(sK)；TiledMmaDOV::make_fragment_B(sV)；TiledMmaDSK::make_fragment_B(sKT)；TiledMmaDSQ::make_fragment_B(sQT)；TiledMmaPDO::make_fragment_B(sDOT) → tSTrK；tDPTrV；tDQrKT；tDKrQT；tDVrDOT</code> <br> <code>TiledMmaQK::make_fragment_B(sKC)；TiledMmaPV::make_fragment_B(sVC) → tSrKC；tOrVC</code> |
| <a id="decision-25481a6cb427"></a><code>__NV_STD_MAX</code> | <code>__NV_STD_MAX(__NV_STD_MIN(idx&#91;i&#93;, max.idx&#91;i&#93;), min.idx&#91;i&#93;) → i &lt; kRank → idx&#91;i&#93;</code> |
| <a id="decision-114b2f86b01f"></a><code>__NV_STD_MIN</code> | <code>__NV_STD_MIN(idx&#91;i&#93;, max.idx&#91;i&#93;) → i &lt; kRank → cutlass::Coord::&amp; clamp</code> |
| <a id="decision-6057b4349698"></a><code>__ldg</code> | <code>__ldg(problem_m_offsets + curr_group_idx + 1) → (true) → m_boundary</code> <br> <code>__ldg(problem_m_offsets + curr_group_idx) → (true) → m_offset</code> <br> <code>__ldg(problem_n_offsets + curr_group_idx + 1) → (true) → n_boundary</code> <br> <code>__ldg(problem_n_offsets + curr_group_idx) → (true) → n_offset</code> |
| <a id="decision-bdc9680c6da1"></a><code>_make_fake_tensor</code> | <code>_make_fake_tensor(meta) → while True ∧ meta ∈ tensor_meta ∧ isinstance(meta, dict) and 'shape' in meta → main</code> |
| <a id="decision-57de7b78d8bf"></a><code>a.ndim</code> | <code>a.ndim != 2 → 决定真/假分支</code> |
| <a id="decision-6886b4cc5c8e"></a><code>a.shape&#91;1&#93;</code> | <code>a.shape&#91;1&#93; != b.shape&#91;2&#93; → 决定真/假分支</code> |
| <a id="decision-b0a8fb20d108"></a><code>actual_row_stride</code> | <code>actual_row_stride != expected_row_stride → 决定真/假分支</code> |
| <a id="decision-211d19ff1127"></a><code>alpha.shape</code> | <code>alpha.shape != (1,) → alpha is not None → 决定真/假分支</code> |
| <a id="decision-72058d40cf92"></a><code>any</code> | <code>any((isinstance(s, torch.SymInt) for s in value.shape)) → isinstance(value, torch.Tensor) → 决定真/假分支</code> |
| <a id="decision-65eb84f8c051"></a><code>append_nvcc_threads</code> | <code>append_nvcc_threads(&#91;'-O3'&#93;) → &lt;module&gt;</code> |
| <a id="decision-927eb6ca8a53"></a><code>args.shape_batch_size</code> | <code>args.shape_batch_size is not None and args.shape_batch_size &lt;= 0 → 决定真/假分支</code> |
| <a id="decision-63583a33a0c4"></a><code>attn_mask.dim</code> | <code>attn_mask.dim() == 3 and attn_mask.size(0) not in (1, batch) → 决定真/假分支</code> <br> <code>attn_mask.dim() not in (2, 3, 4) → 决定真/假分支</code> |
| <a id="decision-8f0a7cece712"></a><code>attn_mask.size</code> | <code>attn_mask.size(-1) not in (1, seqlen_k) → 决定真/假分支</code> <br> <code>attn_mask.size(-2) not in (1, seqlen_q) → 决定真/假分支</code> <br> <code>attn_mask.size(0) not in (1, batch) → attn_mask.dim() == 4 → 决定真/假分支</code> <br> <code>attn_mask.size(1) not in (1, nheads_q) → attn_mask.dim() == 4 → 决定真/假分支</code> |
| <a id="decision-4c8a56d7d1ec"></a><code>b.ndim</code> | <code>b.ndim != 3 → 决定真/假分支</code> |
| <a id="decision-bc6df729ea12"></a><code>beta.shape</code> | <code>beta.shape != gamma.shape → 决定真/假分支</code> |
| <a id="decision-ba4afa95a319"></a><code>cga_m</code> | <code>cga_m % 2 == 0 and tile_n % 64 != 0 → 决定真/假分支</code> <br> <code>cga_m == 1 and cga_n == 2 and (tile_n &gt;= 128) → 决定真/假分支</code> <br> <code>cga_m == 2 and cga_n == 1 and (tile_m &gt;= 128) → 决定真/假分支</code> <br> <code>cga_m == 2 and cga_n == 2 and (tile_m &gt;= 128) and (tile_n &gt;= 128) → 决定真/假分支</code> |
| <a id="decision-eca7ec477488"></a><code>click.option</code> | <code>click.option('--enable_pt', is_flag=True, help='Enable progress thread')(func) → func</code> <br> <code>click.option('--gds_mt_num_threads', type=int, help='Number of threads used by GDS MT plugin (default: 1)')(func) → func</code> <br> <code>click.option('--num_threads', type=int, help='Number of threads used by benchmark (default: 1)')(func) → func</code> <br> <code>click.option('--progress_threads', type=int, help='Number of progress threads (default: 0)')(func) → func</code> |
| <a id="decision-336f1a7ce3e5"></a><code>coalesce</code> | <code>coalesce(tC_rAux)；coalesce(tRS_rSrc)；coalesce(group_modes&lt;1,5&gt;(group_modes&lt;0,3&gt;(sRows)), Shape&lt;_1,_1&gt;{}) → cutlass::epilogue::threadblock::VisitorAuxStore::Callbacks::visit；VisitorRowReduction::Callbacks::visit；sRows_nm</code> <br> <code>coalesce(tile_to_shape( base_atom_type{}, Shape&lt;Int&lt;MN&gt;, Int&lt;K&gt;&gt;{}, Step&lt;_1, _2&gt;{} ), Shape&lt;_1, _1&gt;{})；coalesce(tile_to_shape( base_atom_type{}, Shape&lt;Int&lt;MN&gt;, Int&lt;K&gt;&gt;{}, Step&lt;_2, _1&gt;{} ), Shape&lt;_1, _1&gt;{}) → 返回给调用者</code> |
| <a id="decision-83b39631bfd5"></a><code>coalesce</code> | <code>coalesce(zip(trg_layout_TV), Shape&lt;_1,Shape&lt;_1,_1&gt;&gt;{})；coalesce(composition(data_layout, layout&lt;1&gt;(layout_tv_data)))；coalesce(layout&lt;1&gt;(atom_tv_layout)) → thrval2mn；make_cotiled_copy</code> |
| <a id="decision-528d4e054ba0"></a><code>command.environment.get</code> | <code>command.environment.get('PROFILE_SHAPE_ID') → kind == 'profile' and private → shape_id</code> |
| <a id="decision-307d7f0109ab"></a><code>composition</code> | <code>composition(Swizzle&lt;3, 4, 3&gt;{}, Layout&lt;Shape&lt;_16, _128&gt;, Stride&lt;_128, _1&gt;&gt;{})；composition( Swizzle&lt;3, 3, 3&gt;{}, Layout&lt;Shape&lt;_8, Shape&lt;_8, _8&gt;&gt;, Stride&lt;_8, Stride&lt;_1, _64&gt;&gt;&gt;{}) → ada_blockwise_gemm::AdaBlockwiseGemmTraits</code> |
| <a id="decision-1849001c57b9"></a><code>composition</code> | <code>composition(layoutC_TV, make_layout(make_shape(size&lt;0&gt;(layoutC_TV), copy_V)))；composition(make_layout(mma_tiler, replace&lt;i&gt;(mma_zeros, Int&lt;1&gt;{})), layout_TV)；composition(make_layout(mma_tiler), tiler)；composition(left_inverse(tile2mma), layout_TV)；composition(inv_data_layout, atom_tv_layout)；composition(data_layout, layout&lt;1&gt;(layout_tv_data))；composition(make_layout(flat_data_shape, replace&lt;i&gt;(flat_data_zeros, Int&lt;1&gt;{})), layout_tv_data)；composition(make_layout(flat_data_shape), tiler)；composition(left_inverse(tile2data), layout_tv_data) → layout_TV；make_tiled_copy_C_atom；tile2mma；layout_tv；layout_tv_data；make_cotiled_copy；tile2data</code> |
| <a id="decision-5bc2236d67c0"></a><code>copy_if</code> | <code>copy_if(g2s, pred, thr.partition_S(g_full), thr.partition_D(s_full))；copy_if(s2g, pred, tSsX, tSgX)；copy_if(s2g, pred, tSsB, tSgB) → flashinfer::mamba::checkpointing::load_tile_async；flashinfer::mamba::checkpointing::store_old_x；flashinfer::mamba::checkpointing::store_old_B</code> |
| <a id="decision-29eb46008756"></a><code>copy_if</code> | <code>copy_if(tiled_copy, pred, tAgA(_, _, _, num_iter_k), tArA)；copy_if(tiled_copy, pred, tBgB(_, _, _, num_iter_k), tBrB)；copy_if(stord_pred, sum, gC(warpid, _))；copy_if(tiled_copy, pred, tAgA(_, _, _, iter_k), tArA)；copy_if(tiled_copy, pred, tBgB(_, _, _, iter_k), tBrB)；copy_if(pred_A, tAgA(_, _, _, itile), tArA)；copy_if(pred_B, tBgB(_, _, _, itile), tBrB)；copy_if(elem_pred1, sum, gC(elem_index1, _))；copy_if(elem_pred2, sum, gC(elem_index2, _)) → num_iter_k &lt; num_tile_k → hgemv_f16_cute_kernel；hgemv_f16_cute_kernel；iter_k &lt; num_tile_k → hgemv_f16x8_cute_kernel；hgemv_f16x8_cute_kernel；itile &lt; num_tile_k → hgemv_tensor_core_cute_kernel；hgemv_tensor_core_cute_kernel</code> |
| <a id="decision-a3680380fa57"></a><code>copy_if</code> | <code>copy_if(tiled_copy_O, predicate_fn, tOrOGroup, tOgOGroup) → (valid_qo_tile_size == qo_tile_size) → flashinfer::FP8CollectiveEpilogue::store_zero</code> <br> <code>copy_if(tiled_copy_O, predicate_fn, tOsOGroup, tOgOGroup)；copy_if(tiled_copy_O, predicate_fn, tOrOGroup, tOgOGroup) → (valid_qo_tile_size == qo_tile_size) → flashinfer::write_tiled；(valid_qo_tile_size == qo_tile_size) → flashinfer::CollectiveEpilogue::store_zero</code> |
| <a id="decision-31d19c771ffb"></a><code>copy_utils.create_ragged_tensor_for_tma</code> | <code>copy_utils.create_ragged_tensor_for_tma(tensor, ragged_dim=0, ptr_shift=True) → tma_input</code> |
| <a id="decision-bac660cd53c1"></a><code>cum_seq_lens_q.ndim</code> | <code>cum_seq_lens_q.ndim != 1 → has_var_q → 决定真/假分支</code> <br> <code>cum_seq_lens_q.ndim != 1 → is_varlen_q → 决定真/假分支</code> |
| <a id="decision-5b4afd29f367"></a><code>cute::composition</code> | <code>cute::composition(Swizzle&lt;2,0,-2&gt;{}, Layout&lt;Shape&lt;_4,_4&gt;,Stride&lt;_4,_1&gt;&gt;{}) → layout</code> |
| <a id="decision-679ba17cee8e"></a><code>cute::elem_less</code> | <code>cute::elem_less(pre_(0), shape(A))；cute::elem_less(gCPre(warpid), shape(C))；cute::elem_less(pre_(NumElemPerThread - 1), shape(A))；cute::elem_less(pre_A(coords...), shape(A))；cute::elem_less(pre_B(coords...), shape(A))；cute::elem_less(gCPre(elem_index1), shape(C))；cute::elem_less(gCPre(elem_index2), shape(C)) → num_iter_k &lt; num_tile_k → 返回给调用者；hgemv_f16_cute_kernel；iter_k &lt; num_tile_k → 返回给调用者；hgemv_f16x8_cute_kernel；itile &lt; num_tile_k → 返回给调用者；hgemv_tensor_core_cute_kernel</code> |
| <a id="decision-97688a39d6f9"></a><code>cute::make_identity_tensor</code> | <code>cute::make_identity_tensor( cute::make_shape(cute::Int&lt;KT::kTileM&gt;{}, cute::Int&lt;KT::kTileN&gt;{})) → cD</code> <br> <code>cute::make_identity_tensor(Shape&lt;Int&lt;!SwapAB ? kBlockM : kBlockN&gt;, Int&lt;!SwapAB ? kBlockN : kBlockM&gt;&gt;{}) → cS</code> <br> <code>cute::make_identity_tensor(Shape&lt;Int&lt;kBlockMN&gt;, Int&lt;kHeadDim / 2&gt;&gt;{})；cute::make_identity_tensor(Shape&lt;Int&lt;kBlockMN&gt;, Int&lt;kHeadDim&gt;&gt;{}) → flash::Rotary；cR；apply_Q_interleaved；apply_Q_contiguous；apply_K_interleaved；apply_K_contiguous</code> |
| <a id="decision-a51353eccb9e"></a><code>cute::make_identity_tensor</code> | <code>cute::make_identity_tensor(TileShape_MK{}) → cO</code> <br> <code>cute::make_identity_tensor(TileShape_MK{}) → flash::FlashAttnBwdPostprocessConvertdQ::operator</code> <br> <code>cute::make_identity_tensor(gK_tiled.shape())；cute::make_identity_tensor(gV_tiled.shape()) → cK；cV</code> <br> <code>cute::make_identity_tensor(gO.shape())；cute::make_identity_tensor(select&lt;0, 1&gt;(TileShape_PDV{})) → cO</code> <br> <code>cute::make_identity_tensor(make_shape(CTA_KV, HEAD_DIM)) → cKV</code> |
| <a id="decision-0f385cd5b32a"></a><code>cute::make_identity_tensor</code> | <code>cute::make_identity_tensor(make_shape(Int&lt;kBlockMPerWG&gt;{}, Int&lt;kBlockN&gt;{})) → cS</code> <br> <code>cute::make_identity_tensor(select&lt;0, 1&gt;(TileShape_MNK_PV{})) → flash::CollectiveEpilogueFwd::store；(Use_TMA_O) ∧ (!is_split) ∧ (!PackGQA) → flash::CollectiveEpilogueFwd::store；(!is_split) → flash::CollectiveEpilogueFwd::store_zero</code> |
| <a id="decision-dcb40f05023d"></a><code>cute::make_identity_tensor</code> | <code>cute::make_identity_tensor(select&lt;0, 1&gt;(TileShape_QKD{})) → cS；masking_step &lt; n_masking_steps &amp;&amp; kv_tile_idx &gt; swa_begin_kv_tile_idx → cS；kv_tile_idx &gt; swa_end_kv_tile_idx + 1 → cS</code> <br> <code>cute::make_identity_tensor(select&lt;0, 1&gt;(TileShape_QKD{})) → cS；masking_step &lt; n_masking_steps &amp;&amp; kv_tile_idx &gt; swa_begin_kv_tile_idx → cS；kv_tile_idx &gt; swa_end_kv_tile_idx + 1 → cS；(LEFT_SLIDING_WINDOW) ∧ kv_tile_idx &gt; swa_begin_kv_tile_idx → cS</code> |
| <a id="decision-befe3a60b74a"></a><code>cute::make_identity_tensor</code> | <code>cute::make_identity_tensor(select&lt;0, 2&gt;(TileShape_MNK{})) → 〈x〉；x 取 cO、caccO</code> <br> <code>cute::make_identity_tensor(select&lt;0, 2&gt;(TileShape_MNK{}))；cute::make_identity_tensor(select&lt;0&gt;(TileShape_MNK{}))；cute::make_identity_tensor(select&lt;1, 2&gt;(TileShape_MNK{})) → cQ；cLSE；cKV</code> <br> <code>cute::make_identity_tensor(select&lt;0, 2&gt;(TileShape_QKD{}))；cute::make_identity_tensor(gO.shape()) → caccO；cO</code> <br> <code>cute::make_identity_tensor(select&lt;1, 2&gt;(TileShape_MNK{})) → (Use_TMA) → cdKV；cdKV</code> |
| <a id="decision-0f71e58ca1e1"></a><code>cute::make_identity_tensor</code> | <code>cute::make_identity_tensor(select&lt;1, 2&gt;(TileShape_MNK{}))；cute::make_identity_tensor(select&lt;0, 2&gt;(TileShape_MNK{})) → cKV；(!PackGQA) → cQ；cK</code> |
| <a id="decision-a7bad60faea1"></a><code>data.shape&#91;-1&#93;</code> | <code>data.shape&#91;-1&#93; != expected_data_dim → original_shape is not None → 决定真/假分支</code> |
| <a id="decision-87687365253a"></a><code>data.shape&#91;:-1&#93;</code> | <code>data.shape&#91;:-1&#93; != original_shape&#91;:-1&#93; → original_shape is not None → 决定真/假分支</code> |
| <a id="decision-0028c0dd8169"></a><code>dimensions&#91;'num_gpus'&#93;</code> | <code>'unsupported' if type(max_gpus) is int and query.num_gpus &gt; max_gpus else 'supported' if type(max_gpus) is int or query.num_gpus == 1 else 'unknown' → dimensions&#91;'num_gpus'&#93;</code> |
| <a id="decision-525f64b2cc2c"></a><code>elem_less</code> | <code>elem_less(coord_v(i), problem_shape) → guard</code> <br> <code>elem_less(coord_v(i), problem_shape)；elem_less(coord, problem_shape) → guard；(elem_less(coord, problem_shape)) → VisitorScalarReduction::visit</code> <br> <code>elem_less(get&lt;0&gt;(s_coords), valid_qo_tile_size) → (valid_qo_tile_size == qo_tile_size) → 返回给调用者</code> |
| <a id="decision-617c348beaae"></a><code>elem_less</code> | <code>elem_less(pos, select&lt;0,1&gt;(problem_size))；elem_less(pos, problem_size) → (! elem_less(pos, select&lt;0,1&gt;(problem_size))) → cutlass::fmha::collective::ResidualMaskForBackward::apply_mask；cutlass::fmha::collective::CausalForBackwardMask::apply_mask</code> <br> <code>elem_less(tGR_pD(coords...), problem_shape) → 返回给调用者</code> <br> <code>elem_less(thr_tile_SFA(i), shape(filter_zeros(layout_SFA)))；elem_less(thr_tile_SFB(i), shape(filter_zeros(layout_SFB))) → cutlass::gemm::collective::load_sf</code> |
| <a id="decision-7b844c0c0184"></a><code>expected_shape</code> | <code>expected_shape and x.shape != torch.Size(expected_shape) → 决定真/假分支</code> |
| <a id="decision-aa6a05a85b16"></a><code>flashinfer_api</code> | <code>flashinfer_api(trace=multi_level_cascade_run_trace) → MultiLevelCascadeAttentionWrapper.run</code> |
| <a id="decision-27db7c27b660"></a><code>flat_divide</code> | <code>flat_divide(gC, tile)；flat_divide(gD, tile)；flat_divide(cD, tile) → gCt；gDt；cDt</code> <br> <code>flat_divide(gD_mc, ReduceTile{})；flat_divide(pD, ReduceTile{})；flat_divide(gD0, ReduceTile{}) → gD_mc_red；pD_red；gD0_red</code> <br> <code>flat_divide(gOut, args.epi_tile)；flat_divide(gIdx, args.epi_tile)；flat_divide(args.cD, args.epi_tile) → gOut_epi；gIdx_epi；cD_epi</code> |
| <a id="decision-e26af495ae2c"></a><code>flat_divide</code> | <code>flat_divide(sT_view, Shape&lt;_16, _16&gt;{})；flat_divide(sT_view, Shape&lt;_32, _32&gt;{})；flat_divide(std::forward&lt;TensorT&gt;(mat), Shape&lt;_8, _8&gt;{})；flat_divide(std::forward&lt;TensorT&gt;(mat), select&lt;0,1&gt;(TileShape{}))；flat_divide(std::forward&lt;TensorT&gt;(mat), select&lt;0,1&gt;(Shape&lt;_32, _32&gt;{}))；flat_divide(sT, Shape&lt;_8, _8&gt;{})；flat_divide(sT, Shape&lt;_16, _16&gt;{})；flat_divide(sT, Shape&lt;_32, _32&gt;{})；flat_divide(std::forward&lt;TensorT&gt;(mat), Shape&lt;_4, _4&gt;{}) → t16X16sT；t32X32sT；mat_8x8_2x2；mat_16x16_2x2；mat_32x32_2x2；t8X8sT；mat_NxN_2x2</code> |
| <a id="decision-84b76f99a06a"></a><code>flat_divide</code> | <code>flat_divide(sV, tile)；flat_divide(sVt, vtile) → sV_tile；sVt_tile</code> <br> <code>flat_divide(tAcc, EpilogueTile{})；flat_divide(cD, EpilogueTile{}) → tAcc_epi；cD_epi</code> <br> <code>flat_divide(tCrA_, mma_tile_shape_A)；flat_divide(tCrB_, mma_tile_shape_B)；flat_divide(tAcc, EpilogueTile{})；flat_divide(sSFA, EpilogueTile{})；flat_divide(sSFB, EpilogueTile{}) → cutlass::gemm::collective::mma_init；tAcc_epi；sSFA_epi；sSFB_epi</code> |
| <a id="decision-e57c7dd1cc0f"></a><code>gamma.ndim</code> | <code>gamma.ndim != 1 or gamma.shape&#91;0&#93; != input.shape&#91;2&#93; → 决定真/假分支</code> |
| <a id="decision-cd62a294d93b"></a><code>gamma.numel</code> | <code>gamma.numel() != input.shape&#91;1&#93; → 决定真/假分支</code> <br> <code>gamma.numel() != shard_input.shape&#91;1&#93; → 决定真/假分支</code> |
| <a id="decision-598bcd26ee16"></a><code>global_scaling_factor.shape</code> | <code>global_scaling_factor.shape != (1,) → global_scaling_factor is not None → 决定真/假分支</code> |
| <a id="decision-2300fd5f53e2"></a><code>initial_state</code> | <code>initial_state is not None and initial_state.shape&#91;0&#93; != len(cu_seqlens) - 1 → cu_seqlens is not None → 决定真/假分支</code> |
| <a id="decision-b5544a90f1c6"></a><code>inp.shape&#91;0&#93;</code> | <code>inp.shape&#91;0&#93; &gt; buffer_M → 决定真/假分支</code> |
| <a id="decision-ac99edf2ba2a"></a><code>input.ndim</code> | <code>input.ndim != 2 → 决定真/假分支</code> <br> <code>input.ndim != 3 → 决定真/假分支</code> |
| <a id="decision-fc933991e9b8"></a><code>input.shape&#91;0&#93;</code> | <code>input.shape&#91;0&#93; &gt; 2 ** 31 - 1 → 决定真/假分支</code> |
| <a id="decision-5ab6772478ac"></a><code>input.shape&#91;1&#93;</code> | <code>input.shape&#91;1&#93; &gt; 2 ** 31 - 1 → 决定真/假分支</code> |
| <a id="decision-8abf8b286c9c"></a><code>is_sm8x</code> | <code>is_sm8x → ¬(head_dim &lt;= 64) ∧ ¬(head_dim &lt;= 96) ∧ head_dim &lt;= 128 → 决定真/假分支</code> |
| <a id="decision-a2b3abab644c"></a><code>k.shape</code> | <code>k.shape != v.shape → 决定真/假分支</code> |
| <a id="decision-317c993c92dd"></a><code>latency_by_shape&#91;shape_id&#93;</code> | <code>statistics.median(sample_ms) * 1000.0 → require_performance ∧ shape_id ∈ shape_ids → latency_by_shape&#91;shape_id&#93;</code> <br> <code>statistics.median(values) * 1000.0 → shape_id ∈ shape_ids → latency_by_shape&#91;shape_id&#93;</code> |
| <a id="decision-ddb58cf68bc3"></a><code>layout_type</code> | <code>layout_type == LayoutType.SWIZZLE_128B_BASE32B → ¬(major is Major.MN) → 决定真/假分支</code> <br> <code>layout_type is not LayoutType.SWIZZLE_NONE and stride_00 != 1 → major is Major.MN → 决定真/假分支</code> <br> <code>layout_type is not LayoutType.SWIZZLE_NONE and stride_10 != 1 → ¬(major is Major.MN) → 决定真/假分支</code> |
| <a id="decision-4b9f908a835c"></a><code>left_inverse</code> | <code>left_inverse(tVr.layout()) → (idx &gt;= kMathThreads) → hpc::attention::decode::kernels::smallm_attention_decode_fp8_qkpertoken_perhead_vperhead_dynamic_splitk_kernel</code> <br> <code>left_inverse(tile2mma)；left_inverse(data_layout)；left_inverse(tile2data) → make_tiled_copy_C_atom；make_cotiled_copy</code> |
| <a id="decision-d6b093300318"></a><code>len</code> | <code>len(inp.shape) != 2 → 决定真/假分支</code> <br> <code>len(input.shape) != 2 → 决定真/假分支</code> <br> <code>len(normed_output.shape) != 2 → 决定真/假分支</code> <br> <code>len(output.shape) != 2 → ¬(output is None) → 决定真/假分支</code> <br> <code>len(prenorm_output.shape) != 2 → 决定真/假分支</code> <br> <code>len(residual.shape) != 2 → 决定真/假分支</code> <br> <code>len(residual_in.shape) != 2 → 决定真/假分支</code> |
| <a id="decision-a53b9fec2ca4"></a><code>len</code> | <code>len(residual_out.shape) != 2 → ¬(residual_out is None) → 决定真/假分支</code> <br> <code>len(shard_input.shape) != 2 → 决定真/假分支</code> |
| <a id="decision-d99e31b9eaba"></a><code>local_partition</code> | <code>local_partition(gA, tA, tx)；local_partition(gB, tB, tx)；local_partition(cA, tA, tx)；local_partition(sA, tA, tx)；local_partition(sB, tB, tx)；local_partition(cB, tB, tx) → tAgA；tBgB；tAcA；tAsA；tBsB；tBcB</code> |
| <a id="decision-b460262a3baf"></a><code>lse</code> | <code>lse is not None and lse.shape != (num_sequences, max_token_per_sequence, h_qo) → 决定真/假分支</code> |
| <a id="decision-22a24d09e292"></a><code>mOut&#91;bidx</code> | <code>acc0 + acc1 + acc2 + acc3 → mOut&#91;bidx * BLOCK_PERM_THREADS + tidx&#93;</code> <br> <code>acc0 + acc1 + acc2 + acc3 → mOut&#91;bidx * self.threads + tidx&#93;</code> |
| <a id="decision-11b425d5a79b"></a><code>m_indptr.shape&#91;0&#93;</code> | <code>m_indptr.shape&#91;0&#93; != num_experts + 1 → 决定真/假分支</code> |
| <a id="decision-080a7f0ded81"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(Shape&lt;Int&lt;kBlockM&gt;, Int&lt;kHeadDim&gt;&gt;{})；make_identity_tensor(Shape&lt;Int&lt;kBlockN&gt;, Int&lt;kHeadDim&gt;&gt;{}) → cdO；cdQ；cdKV</code> <br> <code>make_identity_tensor(gAtt.shape()) → (idx &gt;= 256) → gI；gI</code> <br> <code>make_identity_tensor(gAtt.shape()) → (idx &gt;= kMathThreads) → gI</code> <br> <code>make_identity_tensor(gC.shape()) → (idx &gt;= 256) → gI</code> <br> <code>make_identity_tensor(gC.shape()) → (idx &gt;= kNumThreads) → gI</code> |
| <a id="decision-f1403bb41f65"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(mAux.shape())；make_identity_tensor(mCol.shape())；make_identity_tensor(mRow.shape())；make_identity_tensor(sRows_nm.shape())；make_identity_tensor(problem_shape) → cAux；cCol；cSrc；cRows_nm；cRow</code> <br> <code>make_identity_tensor(mAux.shape())；make_identity_tensor(mRow.shape())；make_identity_tensor(mCol.shape()) → cAux；cRow；cCol</code> <br> <code>make_identity_tensor(mSFA_mkl.shape())；make_identity_tensor(mSFB_nkl.shape()) → cSFA_mkl；cSFB_nkl</code> |
| <a id="decision-cd25eabcf39b"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(make_shape(Int&lt;D_PER_CTA&gt;{}, Int&lt;N_PER_PASS&gt;{}))；make_identity_tensor(make_shape(Int&lt;NPREDICTED_PAD_MMA_M&gt;{}, Int&lt;N_TILE&gt;{})) → id_tile</code> <br> <code>make_identity_tensor(make_shape(M,K))；make_identity_tensor(make_shape(N,K)) → cA_mk；cB_nk</code> <br> <code>make_identity_tensor(make_shape(M,N)) → mD_crd</code> <br> <code>make_identity_tensor(make_shape(size&lt;0&gt;(gD),size&lt;1&gt;(gD))) → cD</code> |
| <a id="decision-ed336de866e3"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(make_shape(size&lt;0&gt;(sA), size&lt;1&gt;(sA)))；make_identity_tensor(make_shape(size&lt;0&gt;(sB), size&lt;1&gt;(sB))) → cA；cB</code> <br> <code>make_identity_tensor(make_shape(size&lt;0&gt;(sLSE), size&lt;1&gt;(sLSE)))；cute::make_identity_tensor(TileShape_MK{}) → cLSE；cO</code> <br> <code>make_identity_tensor(make_shape(size&lt;0&gt;(sQ), size&lt;1&gt;(sQ)))；cute::make_identity_tensor(Shape&lt;Int&lt;kBlockM&gt;, Int&lt;kHeadDim&gt;&gt;{})；make_identity_tensor(Shape&lt;Int&lt;kBlockM&gt;, Int&lt;kHeadDim&gt;&gt;{}) → cQ；caccO；cO</code> |
| <a id="decision-2ca452c5c0e8"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(make_shape(size&lt;0&gt;(sQ), size&lt;1&gt;(sQ)))；make_identity_tensor(make_shape(size&lt;0&gt;(sK), size&lt;1&gt;(sK)))；make_identity_tensor(make_shape(size&lt;0&gt;(gdK), size&lt;1&gt;(gdK)))；make_identity_tensor(Shape&lt;Int&lt;kBlockM&gt;, Int&lt;kBlockN&gt;&gt;{})；make_identity_tensor(Shape&lt;Int&lt;kBlockM&gt;, Int&lt;kHeadDim&gt;&gt;{})；make_identity_tensor(make_shape(size&lt;0&gt;(sdK), size&lt;1&gt;(sdK))) → cQ；cKV；((Is_local &#124;&#124; !Is_even_MN) &amp;&amp; m_block &lt; m_block_min) → cdKV；caccS；m_block &gt;= m_block_min ∧ (Is_last) → cdQ；cdKV</code> |
| <a id="decision-a0a21feb8d33"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(make_shape(unwrap(shape&lt;0&gt;(gD)), unwrap(shape&lt;1&gt;(gD)))) → cD</code> <br> <code>make_identity_tensor(select&lt;0, 1&gt;(TileShapeQK{}))；make_identity_tensor(select&lt;0, 1&gt;(TileShapePV{})) → cS_base；cO；cS</code> <br> <code>make_identity_tensor(select&lt;0,1&gt;(TileShapeQK{}))；make_identity_tensor(select&lt;0,1&gt;(TileShapePV{})) → cS_base；cO；cS</code> <br> <code>make_identity_tensor(shape(A))；make_identity_tensor(shape(C)) → ABPre；CPre</code> |
| <a id="decision-a7125b2a0d0c"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(shape(layout_SFA))；make_identity_tensor(shape(layout_SFB))；make_identity_tensor(shape(tAcc_epi)) → SFA_mkl_ident；SFB_nkl_ident；acc_ident_epi</code> <br> <code>make_identity_tensor(shape(mAux)) → coordAux</code> <br> <code>make_identity_tensor(shape(mD_mc))；make_identity_tensor(shape(mD0)) → coordD</code> |
| <a id="decision-826ba12252bc"></a><code>make_identity_tensor</code> | <code>make_identity_tensor(shape(mainloop_params.layout_SFA))；make_identity_tensor(shape(mainloop_params.layout_SFB))；make_identity_tensor(shape(tAcc_epi)) → SFA_mkl_ident；SFB_nkl_ident；acc_ident_epi</code> <br> <code>make_identity_tensor(take&lt;0, 2&gt;(CtaShapeQK{})) → cS</code> <br> <code>make_identity_tensor(take&lt;0,2&gt;(CtaTileMNK{})) → cD</code> <br> <code>make_identity_tensor(take&lt;0,2&gt;(cta_tile_mnk)) → cD</code> |
| <a id="decision-de9c7f75c43a"></a><code>mask_block_cnt.ndim</code> | <code>mask_block_cnt.ndim != 3 or mask_block_idx.ndim != 4 → 决定真/假分支</code> |
| <a id="decision-1a8d6323a504"></a><code>mask_block_cnt.shape&#91;2&#93;</code> | <code>mask_block_cnt.shape&#91;2&#93; != mask_block_idx.shape&#91;2&#93; → 决定真/假分支</code> |
| <a id="decision-ba712ca07de1"></a><code>mask_block_idx.shape&#91;3&#93;</code> | <code>mask_block_idx.shape&#91;3&#93; != expected_n_blocks → 决定真/假分支</code> <br> <code>mask_block_idx.shape&#91;3&#93; &gt; expected_n_blocks → 决定真/假分支</code> |
| <a id="decision-84ca615cf1c8"></a><code>maybe_offset_arr.ndim</code> | <code>maybe_offset_arr.ndim != 1 → maybe_offset_arr is not None → 决定真/假分支</code> |
| <a id="decision-f24838e4f155"></a><code>maybe_seed_arr.ndim</code> | <code>maybe_seed_arr.ndim != 1 → maybe_seed_arr is not None → 决定真/假分支</code> |
| <a id="decision-981348c00c99"></a><code>mma_mn</code> | <code>mma_mn != self.SUPPORTED_MMA_TILE_MN → 决定真/假分支</code> |
| <a id="decision-e6313c79d41a"></a><code>mma_qk_tiler_mn&#91;0&#93;</code> | <code>mma_qk_tiler_mn&#91;0&#93; != mma_pv_tiler_mn&#91;0&#93; or mma_qk_tiler_mn&#91;0&#93; != 128 → 决定真/假分支</code> |
| <a id="decision-0d7f270368f2"></a><code>mma_qk_tiler_mn&#91;1&#93;</code> | <code>mma_qk_tiler_mn&#91;1&#93; % page_size != 0 or page_size == 1 → 决定真/假分支</code> |
| <a id="decision-b4540a600207"></a><code>not</code> | <code>not (is_deepseek_dimensions or is_smaller_mla_dimensions) → 决定真/假分支</code> <br> <code>not complete_evaluation(raw, shapes) → 决定真/假分支</code> <br> <code>not hasattr(TensorLayout, kv_layout) → 决定真/假分支</code> <br> <code>not isinstance(shape, dict) → 决定真/假分支</code> <br> <code>not isinstance(shape_id, str) or not shape_id → 决定真/假分支</code> <br> <code>not isinstance(shapes, dict) or not shapes → kind == 'profile' and private → 决定真/假分支</code> <br> <code>not isinstance(shapes, dict) or not shapes → 决定真/假分支</code> |
| <a id="decision-3b964db6bad6"></a><code>not</code> | <code>not measurement.shape_ids → command.operation == 'preflight' or command.submission is not None ∧ command.submission is not None ∧ kind == 'profile' → 决定真/假分支</code> <br> <code>not permits_hidden_shapes(self.optimization_mode, specify_dsl=self.specify_dsl) → 决定真/假分支</code> |
| <a id="decision-eb12009522b0"></a><code>op.act_type</code> | <code>op.act_type == DataType.e4m3 and (tile_n == 16 or tile_n == 8) and (cga_m == 1 and cga_n == 1) → 决定真/假分支</code> |
| <a id="decision-ef30533433ad"></a><code>out.shape</code> | <code>out.shape != expected_shape → out is not None → 决定真/假分支</code> |
| <a id="decision-89f6c26b6944"></a><code>out_lse.ndim</code> | <code>out_lse.ndim != 2 or any((out_lse.size(d) &lt; need&#91;d&#93; for d in range(2))) → out_lse is not None → 决定真/假分支</code> |
| <a id="decision-b9ff1e4c6aa8"></a><code>output</code> | <code>output is not None and output.shape != input.shape → 决定真/假分支</code> |
| <a id="decision-80e6f507c9d4"></a><code>page_table.ndim</code> | <code>page_table.ndim != 2 → 决定真/假分支</code> |
| <a id="decision-a8ea6510a256"></a><code>page_table_shape</code> | <code>page_table_shape != expected_page_table_shape → sparse_mla_top_k &gt; 0 → 决定真/假分支</code> |
| <a id="decision-11fd381c58b6"></a><code>prepare_command</code> | <code>prepare_command(command, environment_items=tuple(args.env), shape_batch_size=args.shape_batch_size, profile_level=args.profile_level, profiler=args.profiler, profile_counter=tuple(args.profile_counter), kernel_regex=args.kernel_regex, top_kernels=args.top_kernels) → not health → command</code> |
| <a id="decision-e158d217863b"></a><code>q.ndim</code> | <code>q.ndim &lt; 3 or k.ndim &lt; 3 → pack_gqa is None → 决定真/假分支</code> |
| <a id="decision-6c7c650b50d1"></a><code>q.shape</code> | <code>q.shape != k.shape or q.shape != v.shape → 决定真/假分支</code> |
| <a id="decision-2e1b2669c067"></a><code>q.shape&#91;0&#93;</code> | <code>q.shape&#91;0&#93; != 1 → cu_seqlens is not None → 决定真/假分支</code> |
| <a id="decision-c10402824506"></a><code>q_nope_pe.ndim</code> | <code>q_nope_pe.ndim != 3 → 决定真/假分支</code> |
| <a id="decision-5e514260a0b7"></a><code>qk_correction.ndim</code> | <code>qk_correction.ndim != 4 or qk_correction.shape&#91;0&#93; != batch or qk_correction.shape&#91;1&#93; != num_heads → 决定真/假分支</code> |
| <a id="decision-33964f90d1dc"></a><code>qk_correction.shape&#91;-1&#93;</code> | <code>qk_correction.shape&#91;-1&#93; != seq_len → 决定真/假分支</code> |
| <a id="decision-3bf1a1589285"></a><code>qk_correction.shape&#91;2&#93;</code> | <code>qk_correction.shape&#91;2&#93; != expected_delta_groups → 决定真/假分支</code> |
| <a id="decision-c0c5d8197d00"></a><code>query.ndim</code> | <code>query.ndim != 3 → has_var_q → 决定真/假分支</code> <br> <code>query.ndim != 3 → is_varlen_q → 决定真/假分支</code> <br> <code>query.ndim != 4 → ¬(is_varlen_q) → 决定真/假分支</code> <br> <code>query.ndim != 4 → 决定真/假分支</code> <br> <code>query.ndim == 3 → 决定真/假分支</code> |
| <a id="decision-8fe139fb9fec"></a><code>r2p_bitmask_below</code> | <code>r2p_bitmask_below(col_limit_r2p, s) → ¬(const_expr(not mask_causal and (not mask_local) and (mask_mod is None))) ∧ ¬(const_expr(not mask_causal and (not mask_local) and (mask_mod is not None))) ∧ const_expr(not self.swap_AB) ∧ const_expr(mask_causal) ∧ r ∈ cutlass.range(cute.size(tScS_mn.shape&#91;0&#93;), unroll_full=True) ∧ ¬(const_expr(not r2p)) → AttentionMask.apply_mask</code> |
| <a id="decision-24cdd49a1cf1"></a><code>reduction_rows</code> | <code>reduction_rows // 2 → const_expr(epi_coord&#91;0&#93; == epi_tile_shape&#91;0&#93; - 1) ∧ const_expr(lanes_in_M &gt; 1) ∧ n ∈ cutlass.range(cute.size(tDrReduce_n), unroll_full=True) ∧ while reduction_rows &gt; 0 → reduction_rows</code> |
| <a id="decision-d9ad06c08124"></a><code>ref.shape</code> | <code>ref.shape != actual.shape → (ref, actual) ∈ zip(refs, actuals, strict=True) → 决定真/假分支</code> |
| <a id="decision-196ff3403477"></a><code>request.expected_shape_ids</code> | <code>request.expected_shape_ids is not None and set(shapes) != set(request.expected_shape_ids) → 决定真/假分支</code> |
| <a id="decision-fa7f2df7a982"></a><code>request&#91;'reference'&#93;&#91;'shapes'&#93;</code> | <code>{args.profile_shape_id: request&#91;'reference'&#93;&#91;'shapes'&#93;&#91;args.profile_shape_id&#93;} → ¬(kind == 'run') ∧ args.profile_shape_id → request&#91;'reference'&#93;&#91;'shapes'&#93;</code> |
| <a id="decision-0adc6043a128"></a><code>residual.ndim</code> | <code>residual.ndim &lt; 3 → 决定真/假分支</code> |
| <a id="decision-0f00d7769d46"></a><code>residual.shape</code> | <code>residual.shape != input.shape → residual is not None → 决定真/假分支</code> |
| <a id="decision-f12bd3929dd2"></a><code>residual_in.shape</code> | <code>residual_in.shape != input.shape → 决定真/假分支</code> |
| <a id="decision-07170a9ccdd4"></a><code>residual_out.shape</code> | <code>residual_out.shape != input.shape → ¬(residual_out is None) → 决定真/假分支</code> |
| <a id="decision-6be9f97fafe9"></a><code>right_inverse</code> | <code>right_inverse(AtomLayoutRef{})；right_inverse(TiledLayout_TV{})；right_inverse(frg_layout_mn)；right_inverse(layoutS_TV)；right_inverse(layoutD_TV)；right_inverse(layout_mn) → tidfrg_S；tidfrg_D；retile；get_layoutS_TV；get_layoutS_MN；get_layoutD_TV；get_layoutD_MN；make_tiled_copy</code> <br> <code>right_inverse(lane_layout_MN)；right_inverse(warp_layout_MN) → inv_lane_layout_MN；inv_warp_layout_MN</code> |
| <a id="decision-3c9f3840db95"></a><code>right_inverse</code> | <code>right_inverse(layoutC_TV)；right_inverse(thr_layout_vmnk_)；right_inverse(layoutA_TV)；right_inverse(layoutB_TV) → cute::TiledMMA::get_layoutC_MN；thridx_2_thrid；cute::TiledMMA::get_layoutA_MK；cute::TiledMMA::get_layoutB_NK</code> <br> <code>right_inverse(thr_layout_vmnk) → thridx_2_thrid</code> |
| <a id="decision-4d9b5f0f3989"></a><code>routing_replay_out.ndim</code> | <code>routing_replay_out.ndim != 2 → 决定真/假分支</code> |
| <a id="decision-9c113e09268b"></a><code>routing_replay_out.shape&#91;0&#93;</code> | <code>routing_replay_out.shape&#91;0&#93; &lt; num_tokens or routing_replay_out.shape&#91;1&#93; != topk → routing_replay_out is not None → 决定真/假分支</code> |
| <a id="decision-c038c0333951"></a><code>routing_replay_out.shape&#91;1&#93;</code> | <code>routing_replay_out.shape&#91;1&#93; != top_k → 决定真/假分支</code> |
| <a id="decision-d78c280c2e8a"></a><code>self.expose_evaluator_shapes</code> | <code>self.expose_evaluator_shapes → 决定真/假分支</code> |
| <a id="decision-2a34ed0adb19"></a><code>self.fc1.weight._muon_reshape_functions</code> | <code>(lambda w: rearrange(w, '(d two) e -&gt; two d e', two=2), lambda w: rearrange(w, 'two d e -&gt; (d two) e')) → self.gated ∧ ¬(concat_layout) → self.fc1.weight._muon_reshape_functions</code> <br> <code>(lambda w: rearrange(w, '(two d) e -&gt; two d e', two=2), lambda w: rearrange(w, 'two d e -&gt; (two d) e')) → self.gated ∧ concat_layout → self.fc1.weight._muon_reshape_functions</code> |
| <a id="decision-d6f9aedeb88d"></a><code>seq_lens.ndim</code> | <code>seq_lens.ndim == 1 and seq_lens.numel() == batch_size → 决定真/假分支</code> <br> <code>seq_lens.ndim == 1 and seq_lens.numel() == flat_tokens → 决定真/假分支</code> <br> <code>seq_lens.ndim == 2 and tuple(seq_lens.shape) == (batch_size, q_len_per_request) → 决定真/假分支</code> |
| <a id="decision-4a74a2e12885"></a><code>shard_input.shape&#91;0&#93;</code> | <code>shard_input.shape&#91;0&#93; &gt; buffer_M → 决定真/假分支</code> |
| <a id="decision-f7d59765e3f0"></a><code>sparse_block_size_q</code> | <code>sparse_block_size_q != q_subtile_factor * m_block_size → 决定真/假分支</code> <br> <code>sparse_block_size_q != subtile_factor * m_block_size → 决定真/假分支</code> |
| <a id="decision-d0e5559e8299"></a><code>sparse_indices.ndim</code> | <code>sparse_indices.ndim != 2 → 决定真/假分支</code> |
| <a id="decision-4ba84ec6b81f"></a><code>sparse_indices.shape&#91;:-1&#93;</code> | <code>sparse_indices.shape&#91;:-1&#93; != sparse_indices_prefix_shape → 决定真/假分支</code> |
| <a id="decision-d178d13bbb1f"></a><code>stride_00</code> | <code>stride_00 != swizzle_atom_mn_size → ¬(major is Major.MN) → 决定真/假分支</code> |
| <a id="decision-62494a826581"></a><code>stride_10</code> | <code>stride_10 != swizzle_atom_mn_size → major is Major.MN → 决定真/假分支</code> |
| <a id="decision-1a86ac125753"></a><code>t</code> | <code>t is None or di &gt;= t.ndim → 决定真/假分支</code> |
| <a id="decision-406732e022fd"></a><code>t_shape&#91;scatter_idx&#93;</code> | <code>t_shape&#91;scatter_idx&#93; % world_size != 0 → 决定真/假分支</code> |
| <a id="decision-e1b5cae76729"></a><code>tensor.ndim</code> | <code>tensor.ndim != 4 → (name, tensor) ∈ (('q', q), ('k', k), ('v', v)) → 决定真/假分支</code> <br> <code>tensor.ndim not in (1, 2) → 决定真/假分支</code> <br> <code>tensor.ndim not in (2, 3) → 决定真/假分支</code> |
| <a id="decision-26c25648e0ab"></a><code>tensor.shape</code> | <code>tensor.shape != (1,) → 决定真/假分支</code> |
| <a id="decision-dbb10d26b734"></a><code>tensor.shape&#91;-1&#93;</code> | <code>tensor.shape&#91;-1&#93; != _D_V → 决定真/假分支</code> <br> <code>tensor.shape&#91;-1&#93; != hidden_dim → 决定真/假分支</code> <br> <code>tensor.shape&#91;-1&#93; != input.shape&#91;2&#93; → 决定真/假分支</code> |
| <a id="decision-6c98f79b0a7c"></a><code>tensor.stride</code> | <code>tensor.stride(-1) != 1 → 决定真/假分支</code> |
| <a id="decision-57240e292241"></a><code>tensors_to_record</code> | <code>(x, topk_idx, topk_weights, src_info, layout_range, combined_x) → tensors_to_record</code> |
| <a id="decision-7a6938fd23b7"></a><code>threading.Thread</code> | <code>threading.Thread(target=_poll, name='quack-compile-worker-watchdog', daemon=True) → t</code> <br> <code>threading.Thread(target=self._read, daemon=True) → self.thread</code> |
| <a id="decision-c8936068423a"></a><code>tile_K</code> | <code>cute.size(sA&#91;None, None, 0&#93;) // tile_M → tile_K</code> |
| <a id="decision-a540820bafc9"></a><code>tile_m</code> | <code>tile_m * 2 % num_threads != 0 → 决定真/假分支</code> <br> <code>tile_m not in &#91;64, 128&#93; → 决定真/假分支</code> |
| <a id="decision-f572f707c6b2"></a><code>tile_n</code> | <code>tile_n % 16 != 0 → 决定真/假分支</code> <br> <code>tile_n % 32 != 0 or tile_n &lt; 32 or tile_n &gt; 256 → 决定真/假分支</code> <br> <code>tile_n % 8 != 0 → 决定真/假分支</code> <br> <code>tile_n not in &#91;64, 128, 256&#93; or tile_m != 128 → op.act_type == e2m1 or op.weight_type == e2m1 → 决定真/假分支</code> <br> <code>tile_n not in &#91;64, 128, 256&#93; or tile_m != 128 → op.is_mx_fpx → 决定真/假分支</code> |
| <a id="decision-9fb07dac202a"></a><code>tile_time_min_s</code> | <code>tile_flops / (peak_tflops * 1000000000000.0) → arithmetic_intensity &gt;= ridge_point → tile_time_min_s</code> |
| <a id="decision-92481deb17f6"></a><code>tiled_divide</code> | <code>tiled_divide(mn_tiled, product_each(shape&lt;0&gt;(mma_tile_shape))) → 返回给调用者</code> |
| <a id="decision-465da15ad245"></a><code>topk_lens.ndim</code> | <code>topk_lens.ndim != 1 → 决定真/假分支</code> |
| <a id="decision-09e8121f2aaf"></a><code>torch.cuda.manual_seed</code> | <code>torch.cuda.manual_seed(seed + r + 1000) → r ∈ range(num_ranks) → test_main</code> <br> <code>torch.cuda.manual_seed(seed + rank + 1000) → test_main</code> <br> <code>torch.cuda.manual_seed(seed + rank) → test_main</code> |
| <a id="decision-8e3f641857fa"></a><code>torch.softmax</code> | <code>torch.softmax(x, dim=-1) → filter_apply_order == 'top_k_first' → probs</code> <br> <code>torch.softmax(x, dim=-1) → ¬(filter_apply_order == 'top_k_first') → probs</code> <br> <code>torch.softmax(x, dim=-1) → 返回调用者</code> |
| <a id="decision-b6ea883dd5f9"></a><code>tuple</code> | <code>tuple(dot_mix.shape) != expected_dot_shape → num_splits == 1 → 决定真/假分支</code> <br> <code>tuple(dot_mix.shape) != expected_dot_shape → ¬(num_splits == 1) → 决定真/假分支</code> <br> <code>tuple(indices.shape) != expected_shape → indices.ndim == 3 → 决定真/假分支</code> <br> <code>tuple(indices.shape) != expected_shape → ¬(indices.ndim == 3) ∧ indices.ndim == 2 → 决定真/假分支</code> <br> <code>tuple(lens.shape) != expected_lens_shape → lens.ndim == 2 → 决定真/假分支</code> <br> <code>tuple(lens.shape) != expected_lens_shape → ¬(lens.ndim == 2) ∧ lens.ndim == 1 → 决定真/假分支</code> |
| <a id="decision-e700b3c52416"></a><code>tuple</code> | <code>tuple(post_layer_mix.shape) not in (outer_shape + (hc,), outer_shape + (hc, 1)) → 决定真/假分支</code> <br> <code>tuple(sqrsum.shape) != expected_sq_shape → num_splits == 1 → 决定真/假分支</code> <br> <code>tuple(sqrsum.shape) != expected_sq_shape → ¬(num_splits == 1) → 决定真/假分支</code> |
| <a id="decision-0c36ddfa36f4"></a><code>type</code> | <code>type(self.expose_evaluator_shapes) is not bool → 决定真/假分支</code> <br> <code>type(self.shape_batch_size) is not int or self.shape_batch_size &lt;= 0 → 决定真/假分支</code> <br> <code>type(shape_batch_size) is not int or shape_batch_size &lt; 1 → shape_batch_size is not None → 决定真/假分支</code> <br> <code>type(shape_batch_size) is not int or shape_batch_size &lt; 1 → 决定真/假分支</code> |
| <a id="decision-974fa3a26c53"></a><code>unknown_shape_ids</code> | <code>unknown_shape_ids → requested_shape_ids → 决定真/假分支</code> |
| <a id="decision-55168f502363"></a><code>warps_per_block</code> | <code>1 → args.low_occupancy → warps_per_block</code> |
| <a id="decision-6bf3368c5701"></a><code>x.ndim</code> | <code>x.ndim != 2 → 决定真/假分支</code> <br> <code>x.ndim not in &#91;3, 4&#93; → 决定真/假分支</code> <br> <code>x.ndim not in &#91;4, 5&#93; → 决定真/假分支</code> |
| <a id="decision-c5bf664aa126"></a><code>x_in.ndim</code> | <code>x_in.ndim &lt; 2 → 决定真/假分支</code> |
| <a id="decision-da74b2eb3979"></a><code>x_in.shape&#91;0&#93;</code> | <code>x_in.shape&#91;0&#93; % handler.para_info.dp_size != 0 → op in &#91;MixedCommOp.REDUCESCATTER, MixedCommOp.REDUCESCATTER_ALLREDUCE&#93; → 决定真/假分支</code> |
| <a id="decision-f556c773833d"></a><code>x_out.ndim</code> | <code>x_out.ndim != x_in.ndim → x_out is not None → 决定真/假分支</code> |
| <a id="decision-53abe7a46469"></a><code>x_out.shape&#91;0&#93;</code> | <code>x_out.shape&#91;0&#93; != x_in.shape&#91;0&#93; * handler.para_info.dp_size → x_out is not None ∧ ¬(op in &#91;MixedCommOp.REDUCESCATTER, MixedCommOp.REDUCESCATTER_ALLREDUCE&#93;) → 决定真/假分支</code> <br> <code>x_out.shape&#91;0&#93; * handler.para_info.dp_size != x_in.shape&#91;0&#93; → x_out is not None ∧ op in &#91;MixedCommOp.REDUCESCATTER, MixedCommOp.REDUCESCATTER_ALLREDUCE&#93; → 决定真/假分支</code> |
| <a id="decision-dab03796d42f"></a><code>x_out.shape&#91;1:&#93;</code> | <code>x_out.shape&#91;1:&#93; != x_in.shape&#91;1:&#93; → x_out is not None → 决定真/假分支</code> |

固定源码示例。[coord.h L314](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cutlass/coord.h#L314) · [block_sparsity.py L171](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/block_sparsity.py#L171)

<a id="decide-predicates"></a>

## 哪些输入会触发编译或运行门禁

先把输入代入右列的布尔式。编译期约束要求表达式为真；条件中出现的 mode 序号依照这个特化的张量布局。

### 参考值与误差

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-a87db042beae"></a><code>ignored, 1</code> | <code>metadata_exchange.cpp，gtest::metadata_exchange::TEST_F</code> |

固定源码示例。[metadata_exchange.cpp L414](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/test/gtest/metadata_exchange.cpp#L414)

### 调度、目标与后端

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-fa6d276577ef"></a><code>(IsAtomic) ∧ (args.ptr_scalar != nullptr) → cutlass::epilogue::fusion::Sm90ScalarReduction::initialize_workspace；(IsAtomic) ∧ (args.ptr_row != nullptr) → cutlass::epilogue::fusion::Sm90RowReduction::initialize_workspace；(IsAtomic) ∧ (args.ptr_col != nullptr) → cutlass::epilogue::fusion::Sm90ColReduction::initialize_workspace；(IsAtomic) ∧ (decltype(size&lt;1&gt;(warp_layout_MN))::value &lt;= 1) → cutlass::epilogue::fusion::Sm90ColReduction::ConsumerStoreCallbacks::reduce</code> | <code>sm90_visitor_store_tma_warpspecialized.hpp</code> |
| <a id="decision-b7397960874a"></a><code>(IsAtomic) ∧ (args.ptr_scalar != nullptr) → cutlass::epilogue::fusion::Sm90ScalarReduction::initialize_workspace；(IsAtomic) ∧ (args.ptr_row != nullptr) → cutlass::epilogue::fusion::Sm90RowReduction::initialize_workspace；(IsAtomic) ∧ (decltype(size&lt;0&gt;(warp_layout_MN))::value &lt;= 1) → cutlass::epilogue::fusion::Sm90RowReduction::ConsumerStoreCallbacks::reduce；(IsAtomic) ∧ (args.ptr_col != nullptr) → cutlass::epilogue::fusion::Sm90ColReduction::initialize_workspace；(IsAtomic) ∧ (decltype(size&lt;1&gt;(warp_layout_MN))::value &lt;= 1) → cutlass::epilogue::fusion::Sm90ColReduction::ConsumerStoreCallbacks::reduce</code> | <code>sm90_visitor_store_tma_warpspecialized.hpp</code> |
| <a id="decision-f23a63f39688"></a><code>(driver_version &lt;= 13010) ∧ (cute::bits_to_bytes( cute::cosize(gtensor.layout()) * cute::sizeof_bits&lt;typename GEngine::value_type&gt;::value) &lt; 131072) → cute::detail::make_tma_copy_desc；cute::detail::make_tma_copy_tiled；cute::tma_partition</code> | <code>copy_traits_sm90_tma.hpp</code> |
| <a id="decision-b79d079ee19d"></a><code>0 &lt; K_PIPE_TMAS &amp;&amp; K_PIPE_TMAS &lt;= K_PIPE_MAX</code> | <code>sm90_mma_tma_gmma_ss.hpp，cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmma&lt;Stages, ClusterShape, PipelineAsyncMmaStages&gt;, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_&gt;::operator</code> |
| <a id="decision-6750d08fd255"></a><code>0 &lt;= K_PIPE_MMAS &amp;&amp; K_PIPE_MMAS &lt; K_PIPE_MAX</code> | <code>sm90_mma_tma_gmma_ss.hpp，cutlass::gemm::collective::CollectiveMma&lt; MainloopSm90TmaGmma&lt;Stages, ClusterShape, PipelineAsyncMmaStages&gt;, TileShape_, ElementA_, StrideA_, ElementB_, StrideB_, TiledMma_, GmemTiledCopyA_, SmemLayoutAtomA_, SmemCopyAtomA_, TransformA_, GmemTiledCopyB_, SmemLayoutAtomB_, SmemCopyAtomB_, TransformB_&gt;::operator</code> |
| <a id="decision-8dac5e9a6d08"></a><code>BLOCK_DIM_X * ITEMS_PER_THREAD == NumWarps * 32</code> | <code>flash_prepare_scheduler.cu，flash::prepare_varlen_num_blocks_kernel</code> |
| <a id="decision-4f7ed643f4e3"></a><code>MultiBlockSMem::nbIOWarps &lt;= MultiBlockSMem::nbBuf</code> | <code>mha_sm90.cu，(wid &lt; nbMathWarps) ∧ (wid &lt; nbMathWarps + MultiBlockSMem::nbIOWarps) → kernel_mha</code> |
| <a id="decision-19bc40defd02"></a><code>SPEC_DEC == 0</code> | <code>mha_sm90.cu，(warpIdx.z == 0) ∧ (warpIdx.z == 1) ∧ (warpIdx.x &lt; nbQLdWarps) ∧ (warpIdx.x == nbQLdWarps) ∧ (warpIdx.x == nbQLdWarps + 1) ∧ idxIter &lt; nbIters ∧ (anyNewTokens) → kernel_mha</code> |
| <a id="decision-06005c89c448"></a><code>SharedMem::KBuffer::rows % 8 == 0</code> | <code>mha_sm90.cu，(warpIdx.z == 0) ∧ idxIter &lt; nbIters ∧ idxPart &lt; cacheHeadNbParts → kernel_mha</code> |
| <a id="decision-365c4c995b23"></a><code>backend_handle, nullptr</code> | <code>single_write_test.cu，i &lt; 2 → gtest::nixl::gpu::single_write::SingleWriteTest::SetUp</code> |
| <a id="decision-bf7006994688"></a><code>beamWidth == 1</code> | <code>mha_sm90.cu，F16QToF8Converter；(warpIdx.z == 0) ∧ (warpIdx.z == 1) → kernel_mha；(warpIdx.z == 0) ∧ (warpIdx.z == 1) ∧ (warpIdx.x &lt; nbQLdWarps) → kernel_mha；(warpIdx.z == 0) ∧ (warpIdx.z == 1) ∧ (warpIdx.x &lt; nbQLdWarps) ∧ (warpIdx.x == nbQLdWarps) ∧ idxIter &lt; nbIters ∧ (anyNewTokens) → kernel_mha；(warpIdx.z == 0) ∧ (warpIdx.z == 1) ∧ (warpIdx.x &lt; nbQLdWarps) ∧ (warpIdx.x == nbQLdWarps) ∧ (warpIdx.x == nbQLdWarps + 1) ∧ idxIter &lt; nbIters ∧ (anyNewTokens) → kernel_mha；iter &lt; nbIters → F16QToF8Converter&lt;nbThrds, beamWidth&gt;::load；m &lt; Gemm1Acc::rows ∧ iter &lt; nbIters ∧ (wholeHeads &#124;&#124; cGrain &lt; grainsPerDstHead) → finalizeAndWriteOut_sync</code> |
| <a id="decision-f1fadedbbd10"></a><code>ctaNbValidQHeads &lt;= gmmaWarpsPerGrp * warp_size</code> | <code>mha_sm90.cu，(warpIdx.z == 0) ∧ (warpIdx.z == 1) ∧ idxIter &lt; nbIters ∧ (idxIter == nbIters - 1) ∧ (isMultiBlockMode) → kernel_mha</code> |
| <a id="decision-89b5c6488be8"></a><code>grainsPerPaddedInputHead &lt;= warp_size</code> | <code>mha_sm90.cu，(wid &lt; nbMathWarps) ∧ (wid &lt; nbMathWarps + MultiBlockSMem::nbIOWarps) ∧ idxBlock &lt; nbSubSeq ∧ (isHeadPadded) → kernel_mha</code> |
| <a id="decision-779dd35f6b72"></a><code>inputSeqLen == 1</code> | <code>mha_sm90.cu，(warpIdx.z == 0) ∧ (warpIdx.z == 1) ∧ (warpIdx.x &lt; nbQLdWarps) ∧ (warpIdx.x == nbQLdWarps) ∧ idxIter &lt; nbIters ∧ (anyNewTokens) → kernel_mha</code> |
| <a id="decision-e6d5c692fd39"></a><code>is_static&lt;ClusterShape_MNK&gt;::value</code> | <code>sm90_gmma_builder_gated.inl，cutlass::gemm::collective::CollectiveBuilderGated&lt; arch::Sm90, arch::OpClassTensorOp, ElementA, GmemLayoutA, AlignmentA, ElementB, GmemLayoutB, AlignmentB, ElementAccumulator, TileShape_MNK, ClusterShape_MNK, StageCountType, KernelScheduleType, Activation, SwapAB, cute::enable_if_t&lt; (cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecialized&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedPingpong&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedCooperative&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelPtrArrayTmaWarpSpecializedCooperative&gt;) &amp;&amp; not detail::is_use_rmem_A&lt;ElementA, GmemLayoutA, ElementB, GmemLayoutB&gt;()&gt;&gt;；cutlass::gemm::collective::CollectiveBuilderGated&lt; arch::Sm90, arch::OpClassTensorOp, ElementA, GmemLayoutA, AlignmentA, ElementB, GmemLayoutB, AlignmentB, ElementAccumulator, TileShape_MNK, ClusterShape_MNK, StageCountType, KernelScheduleType, Activation, SwapAB, cute::enable_if_t&lt; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedFP8FastAccum&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedPingpongFP8FastAccum&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedCooperativeFP8FastAccum&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelPtrArrayTmaWarpSpecializedCooperativeFP8FastAccum&gt;&gt;&gt;</code> |
| <a id="decision-b58385248e7d"></a><code>is_static&lt;ClusterShape_MNK&gt;::value</code> | <code>sm90_gmma_builder_interleaved.inl，cutlass::gemm::collective::CollectiveBuilderInterleaved&lt; arch::Sm90, arch::OpClassTensorOp, ElementPairA_, GmemLayoutATag_, AlignmentA, ElementPairB_, GmemLayoutBTag_, AlignmentB, ElementAccumulator, TileShape_MNK, ClusterShape_MNK, StageCountType, KernelScheduleType, cute::enable_if_t&lt;(cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecialized&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedPingpong&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedCooperative&gt;)&gt;&gt;</code> |
| <a id="decision-851f26bef9cb"></a><code>is_static&lt;TileShape_MNK&gt;::value</code> | <code>sm90_gmma_builder_gated.inl，cutlass::gemm::collective::CollectiveBuilderGated&lt; arch::Sm90, arch::OpClassTensorOp, ElementA, GmemLayoutA, AlignmentA, ElementB, GmemLayoutB, AlignmentB, ElementAccumulator, TileShape_MNK, ClusterShape_MNK, StageCountType, KernelScheduleType, Activation, SwapAB, cute::enable_if_t&lt; (cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecialized&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedPingpong&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedCooperative&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelPtrArrayTmaWarpSpecializedCooperative&gt;) &amp;&amp; not detail::is_use_rmem_A&lt;ElementA, GmemLayoutA, ElementB, GmemLayoutB&gt;()&gt;&gt;；cutlass::gemm::collective::CollectiveBuilderGated&lt; arch::Sm90, arch::OpClassTensorOp, ElementA, GmemLayoutA, AlignmentA, ElementB, GmemLayoutB, AlignmentB, ElementAccumulator, TileShape_MNK, ClusterShape_MNK, StageCountType, KernelScheduleType, Activation, SwapAB, cute::enable_if_t&lt; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedFP8FastAccum&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedPingpongFP8FastAccum&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedCooperativeFP8FastAccum&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelPtrArrayTmaWarpSpecializedCooperativeFP8FastAccum&gt;&gt;&gt;</code> |
| <a id="decision-287b57838a88"></a><code>is_static&lt;TileShape_MNK&gt;::value</code> | <code>sm90_gmma_builder_interleaved.inl，cutlass::gemm::collective::CollectiveBuilderInterleaved&lt; arch::Sm90, arch::OpClassTensorOp, ElementPairA_, GmemLayoutATag_, AlignmentA, ElementPairB_, GmemLayoutBTag_, AlignmentB, ElementAccumulator, TileShape_MNK, ClusterShape_MNK, StageCountType, KernelScheduleType, cute::enable_if_t&lt;(cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecialized&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedPingpong&gt; &#124;&#124; cute::is_same_v&lt;KernelScheduleType, KernelTmaWarpSpecializedCooperative&gt;)&gt;&gt;</code> |
| <a id="decision-ac73336c67d6"></a><code>multiBlockMinNbTiles &gt;= multiBlockMinNbTilesPerCta * 2</code> | <code>mha_sm90.cu，kernel_mha</code> |
| <a id="decision-2d512458c946"></a><code>nbWarps &gt;= MultiBlockSMem::nbBuf</code> | <code>mha_sm90.cu，kernel_mha</code> |
| <a id="decision-2ca9405ce89a"></a><code>swizzleBytes == 128 &#124;&#124; swizzleBytes == 64 &#124;&#124; swizzleBytes == 32</code> | <code>mha_sm90.cu，&lt;file&gt;</code> |

固定源码示例。[flash_prepare_scheduler.cu L64](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/flash_prepare_scheduler.cu#L64) · [copy_traits_sm90_tma.hpp L1065-L1427](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cute/atom/copy_traits_sm90_tma.hpp#L1065-L1427)

### 生产者、消费者与完成

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-c9e3b93401ea"></a><code>hpc::attention::kernels::attention_prefill_bf16_warp_specialization_kernel；(idx &gt;= 256) ∧ (is_leader_in_load) ∧ (true) → hpc::attention::kernels::attention_prefill_bf16_warp_specialization_kernel；hpc::attention::kernels::attention_with_kvcache_prefill_bf16_warp_specialization_kernel；(idx &gt;= 256) ∧ (is_leader_in_load) ∧ (true) → hpc::attention::kernels::attention_with_kvcache_prefill_bf16_warp_specialization_kernel；hpc::attention::kernels::attention_with_kvcache_qpertoken_perhead_kvpertensor_prefill_fp8_warp_specialization_kernel；(idx &gt;= 256) ∧ (is_leader_in_load) ∧ (true) → hpc::attention::kernels::attention_with_kvcache_qpertoken_perhead_kvpertensor_prefill_fp8_warp_specialization_kernel；hpc::attention::kernels::attention_with_kvcache_qkpertoken_perhead_vperhead_prefill_fp8_warp_specialization_kernel；(idx &gt;= 256) ∧ (is_leader_in_load) ∧ (true) → hpc::attention::kernels::attention_with_kvcache_qkpertoken_perhead_vperhead_prefill_fp8_warp_specialization_kernel；hpc::attention::kernels::n_with_kvcache_blocksparse_qpertoken_perhead_kvpertensor_prefill_fp8_warp_specialization_kernel；(idx &gt;= 256) ∧ (iwarp == 0) ∧ (true) ∧ (elected) → hpc::attention::kernels::n_with_kvcache_blocksparse_qpertoken_perhead_kvpertensor_prefill_fp8_warp_specialization_kernel；hpc::attention::kernels::ion_with_kvcache_blocksparse_qkpertoken_perhead_vperhead_prefill_fp8_warp_specialization_kernel；(idx &gt;= 256) ∧ (iwarp == 0) ∧ (true) ∧ (elected) → hpc::attention::kernels::ion_with_kvcache_blocksparse_qkpertoken_perhead_vperhead_prefill_fp8_warp_specialization_kernel；hpc::attention::kernels::attention_prefill_bf16_multi_stage_kernel；(is_leader_in_block) → hpc::attention::kernels::attention_prefill_bf16_multi_stage_kernel；hpc::attention::kernels::attention_with_kvcache_prefill_bf16_multi_stage_kernel；(is_leader_in_block) → hpc::attention::kernels::attention_with_kvcache_prefill_bf16_multi_stage_kernel</code> | <code>kernels.cuh</code> |
| <a id="decision-b09ef03a3e14"></a><code>kStage % kWarpGroupN == 0</code> | <code>smallm_fp8_qkpertoken_perhead_vperhead_dim128_static.cu，hpc::attention::decode::launch_smallm_fp8_qkpertoken_perhead_vperhead_dim128_static_splitk_kernel</code> |
| <a id="decision-e058f1165bc6"></a><code>kStageQK == 1 &amp;&amp; kStagePV == 1</code> | <code>ffpa_attn_fwd.cuh，ffpa_attn_persistent_d_fwd_template</code> |

固定源码示例。[smallm_fp8_qkpertoken_perhead_vperhead_dim128_static.cu L60](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/attention/decode/sm90/static/smallm_fp8_qkpertoken_perhead_vperhead_dim128_static.cu#L60) · [kernels.cuh L257-L3551](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/attention/prefill/kernels.cuh#L257-L3551)

### 返回值、状态与作用域

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-fe8a4fd0b92d"></a><code>LDGS * VEC_COLS_PER_LDG == VEC_COLS</code> | <code>ln_kernel_traits.h，layer_norm::Kernel_traits</code> |
| <a id="decision-697224115041"></a><code>hpc::stem::kernels::stem_oam_gemm_kernel；(idx &gt;= 256) → hpc::stem::kernels::stem_oam_gemm_kernel</code> | <code>stem_kernels.cuh</code> |
| <a id="decision-4b11da82b005"></a><code>lowPrecOutput == false</code> | <code>mha.h，&lt;file&gt;</code> |
| <a id="decision-120c11c8ad46"></a><code>nbMat == 1 &#124;&#124; nbMat == 2</code> | <code>utils.cuh，(nbMat == 1) ∧ (nbMat == 2) → &lt;file&gt;</code> |
| <a id="decision-50e209ac02e2"></a><code>nbMat == 1 &#124;&#124; nbMat == 2 &#124;&#124; nbMat == 4</code> | <code>utils.cuh，(nbMat == 4) ∧ (nbMat == 2) ∧ (nbMat == 1) → &lt;file&gt;</code> |
| <a id="decision-7601dd687d73"></a><code>nbValidRows &lt;= 32u</code> | <code>mha.cu，&lt;file&gt;</code> |

固定源码示例。[ln_kernel_traits.h L162](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/ln_kernel_traits.h#L162) · [stem_kernels.cuh L728-L766](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/stem/stem_kernels.cuh#L728-L766)

### 存储空间、地址与对齐

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-f16e20037656"></a><code>COLS * BYTES_PER_LDG == HIDDEN_SIZE_ * sizeof(compute_t_</code> | <code>ln_kernel_traits.h，layer_norm::Kernel_traits_finalize</code> |
| <a id="decision-70fd85ead4bd"></a><code>ctaSize &gt;= sizeof(smem.ctaRowMaxBwdBarriers) / sizeof(SharedMem::Barrier</code> | <code>mha.cu，&lt;file&gt;</code> |
| <a id="decision-e973c2126099"></a><code>ctaSize &gt;= uint32_t(sizeof(smem.xBarriers) / sizeof(CtaBarrierPair</code> | <code>mha.cu，&lt;file&gt;</code> |
| <a id="decision-5ccd8ba5f142"></a><code>nbValidRows &lt;= SharedMem::XSmemBuffer::rows</code> | <code>mha.cu，&lt;file&gt;</code> |
| <a id="decision-0f950d8ba378"></a><code>sizeof(MatDesc) == 8</code> | <code>gmma.cuh，gmma::MatDesc::&amp; raw；gmma</code> |
| <a id="decision-67dd33a68504"></a><code>sizeof(MultiBlockSMem) &lt;= smemSize</code> | <code>mha.cu，(warpIdx.z == 0) ∧ (isMultiBlock) → &lt;file&gt;</code> |
| <a id="decision-aa719e365129"></a><code>sizeof(PermuteOrder) == 2</code> | <code>utils.cuh，&lt;file&gt;</code> |
| <a id="decision-fb1eff186cf0"></a><code>sizeof(PostProcSMem) &lt;= smemSize</code> | <code>mha.cu，(warpIdx.z == 0) ∧ (gemm1NbWarpGrps == 1) → &lt;file&gt;</code> |
| <a id="decision-7346580a76bb"></a><code>sizeof(input_t) &lt;= sizeof(residual_t</code> | <code>ln_kernel_traits.h，layer_norm::Kernel_traits</code> |
| <a id="decision-9990b354aa8e"></a><code>sizeof(input_t) == sizeof(output_t</code> | <code>ln_kernel_traits.h，layer_norm::Kernel_traits</code> |
| <a id="decision-f968179a6e3b"></a><code>sizeof(int32_t) == 4</code> | <code>mha_stdheaders.cuh，mha</code> |
| <a id="decision-c8f3fdf658ed"></a><code>sizeof(typename Fragment::value_type) == 1</code> | <code>utils.h，flash</code> |
| <a id="decision-caec27632f90"></a><code>sizeof(uint16_t) == 2</code> | <code>mha_stdheaders.cuh，mha</code> |
| <a id="decision-4787f2a59405"></a><code>sizeof(uint32_t) == 4</code> | <code>mha_stdheaders.cuh，mha</code> |
| <a id="decision-eca3f3aacfc1"></a><code>sizeof(uint64_t) == 8</code> | <code>mha_stdheaders.cuh，mha</code> |
| <a id="decision-dbca3e2a701d"></a><code>sizeof(void*) == sizeof(fptr_t</code> | <code>vllm_custom_all_reduce.cu，&lt;file&gt;</code> |
| <a id="decision-4e80ff60ff4e"></a><code>warpTile.y &lt;= SharedMem::XSmemBuffer::rows</code> | <code>mha.cu，&lt;file&gt;</code> |

固定源码示例。[ln_kernel_traits.h L154](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/ln_kernel_traits.h#L154) · [ln_kernel_traits.h L155](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/ln_kernel_traits.h#L155)

### 坐标、布局与分块

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-ebe74ba27d66"></a><code>(int) ROWS_PER_CTA &lt;= (int) Base::THREADS_PER_WARP</code> | <code>ln_kernel_traits.h，layer_norm::Kernel_traits_finalize</code> |
| <a id="decision-1a78fd0d0e2b"></a><code>(kRegPipeKV &amp; kPersistVs2r) == 0</code> | <code>ffpa_attn_fwd.cuh，tile_K_seqlen &lt; Tc_eff ∧ j &lt; kValTileHeadDimV → ffpa_attn_persistent_d_fwd_template</code> |
| <a id="decision-d641823f8619"></a><code>COLS % Base::THREADS_PER_WARP == 0</code> | <code>ln_kernel_traits.h，layer_norm::Kernel_traits_finalize</code> |
| <a id="decision-80ad855a02d6"></a><code>WARPS_M == 1 &#124;&#124; CTAS_PER_ROW == 1</code> | <code>ln_kernel_traits.h，layer_norm::Kernel_traits</code> |
| <a id="decision-cb812be7b5bc"></a><code>ctaShapeInWarps.z == 2</code> | <code>mha.cu，&lt;file&gt;</code> |
| <a id="decision-b766d6225ff2"></a><code>decltype(size&lt;0, 0&gt;(frag))::value == 4</code> | <code>utils.h，flash</code> |
| <a id="decision-c75a247daa74"></a><code>decltype(size&lt;0, 1&gt;(frag))::value == 2</code> | <code>utils.h，flash；flash::permute_Cregs_fp8；flash::permute_output_fp8_Vcolmajor</code> |
| <a id="decision-8815247add9d"></a><code>decltype(stride&lt;0, 0&gt;(frag))::value == 1</code> | <code>utils.h，flash；flash::permute_Cregs_fp8；flash::permute_output_fp8_Vcolmajor</code> |
| <a id="decision-78ead00263ce"></a><code>decltype(stride&lt;0, 1&gt;(frag))::value == 4</code> | <code>utils.h，flash</code> |
| <a id="decision-93f10068ce46"></a><code>hpc::attention::decode::kernels::smallm_attention_decode_bf16_static_splitk_kernel；(idx &gt;= kMathThreads) ∧ (is_leader_in_load) → hpc::attention::decode::kernels::smallm_attention_decode_bf16_static_splitk_kernel</code> | <code>smallm_bf16_dim128_static_splitk_kernels.cuh</code> |
| <a id="decision-94b2dfd01356"></a><code>hpc::attention::decode::kernels::smallm_attention_decode_fp8_qkpertoken_perhead_vperhead_dynamic_splitk_kernel；(idx &gt;= kMathThreads) ∧ (true) ∧ (is_leader_in_load) → hpc::attention::decode::kernels::smallm_attention_decode_fp8_qkpertoken_perhead_vperhead_dynamic_splitk_kernel</code> | <code>smallm_fp8_qkpertoken_perhead_vperhead_dim128_dynamic_splitk_kernels.cuh</code> |
| <a id="decision-377c25ef4446"></a><code>hpc::attention::decode::kernels::smallm_attention_decode_fp8_qkpertoken_perhead_vperhead_static_splitk_kernel；(idx &gt;= kMathThreads) ∧ (is_leader_in_load) → hpc::attention::decode::kernels::smallm_attention_decode_fp8_qkpertoken_perhead_vperhead_static_splitk_kernel</code> | <code>smallm_fp8_qkpertoken_perhead_vperhead_dim128_static_splitk_kernels.cuh</code> |
| <a id="decision-08c65724766c"></a><code>kHeadDim &lt;= 256</code> | <code>ffpa_attn_fwd.cuh，ffpa_attn_persistent_d_fwd_template</code> |
| <a id="decision-afc48b983bb4"></a><code>kValTileSeqLenP == 1</code> | <code>ffpa_attn_fwd.cuh，tile_K_seqlen &lt; Tc_eff → ffpa_attn_split_d_fwd_template；ffpa_attn_split_d_fwd_template；tile_K_seqlen &lt; Tc_eff → ffpa_attn_persistent_d_fwd_template；ffpa_attn_persistent_d_fwd_template</code> |
| <a id="decision-315607e19507"></a><code>kValTileSeqLenQ == 1</code> | <code>ffpa_attn_fwd.cuh，tile_K_seqlen &lt; Tc_eff ∧ tile_K_d &lt; (kHeadDim / kMmaAtomK) → ffpa_attn_split_d_fwd_template；tile_K_seqlen &lt; Tc_eff → ffpa_attn_split_d_fwd_template；tile_K_seqlen &lt; Tc_eff ∧ tile_K_d &lt; (kHeadDim / kMmaAtomK) → ffpa_attn_persistent_d_fwd_template；tile_K_seqlen &lt; Tc_eff → ffpa_attn_persistent_d_fwd_template</code> |
| <a id="decision-5e9eb6e989bc"></a><code>nbQBuffers == 1</code> | <code>mha.cu，(warpIdx.z == 0) → &lt;file&gt;</code> |
| <a id="decision-3eb530c1eb6b"></a><code>nbValidRows &lt;= warpTile.y</code> | <code>mha.cu，&lt;file&gt;；(warpIdx.z == 0) → &lt;file&gt;</code> |
| <a id="decision-c6491721ff3f"></a><code>persistentQ &amp;&amp; ctaShapeInWarps.y == 1</code> | <code>mha.cu，&lt;file&gt;</code> |

固定源码示例。[ln_kernel_traits.h L137](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/ln_kernel_traits.h#L137) · [ln_kernel_traits.h L55](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/ln_kernel_traits.h#L55)

<a id="decide-reject"></a>

## 怎样从拒绝条件找出需要修改的输入

Python 入口在相应分支检查 shape、dtype、参数组合或可用后端。表中写“触发”时，表达式为真即执行所列异常。

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d12a7ab10c90"></a><code>TestAPILogging.test_cuda_graph_compatibility</code> | <code>条件满足时跳过测试 not torch.cuda.is_available()； 'CUDA not available'</code> |
| <a id="decision-9d38077124a8"></a><code>TestAPILogging.test_cuda_graph_compatibility；在 hasattr(torch.cuda, 'CUDAGraph')</code> | <code>测试要求 '&#91;statistics skipped: CUDA graph capture in progress&#93;' not in log_capture → log_capture=f.read()</code> <br> <code>测试要求 'min=〈x〉' in replay_stdout → replay_stdout=capfd.readouterr().out；x 取 3.000000、4.000000</code> <br> <code>测试要求 log_capture.count('&#91;stats deferred to GPU kernel: id=') &gt;= 2 → log_capture=f.read()</code> <br> <code>测试要求 replay_stdout.count('&#91;flashinfer stats&#93; id=') &gt;= 4 → replay_stdout=capfd.readouterr().out</code> |
| <a id="decision-ad21115ca210"></a><code>TestAPILogging.test_level_10_cuda_graph_captures_without_eager_warmup</code> | <code>条件满足时跳过测试 not torch.cuda.is_available()； 'CUDA not available'</code> |
| <a id="decision-4ccbfae5c52c"></a><code>TestAPILogging.test_level_10_cuda_graph_dumps</code> | <code>条件满足时跳过测试 not torch.cuda.is_available()； 'CUDA not available'</code> |
| <a id="decision-ccd10af408da"></a><code>TestAPILogging.test_level_10_cuda_graph_flushes_on_replay</code> | <code>条件满足时跳过测试 not torch.cuda.is_available()； 'CUDA not available'</code> |
| <a id="decision-7eded3a9de58"></a><code>TestAPILogging.test_level_10_cuda_graph_replay_flushes_only_matching_graph</code> | <code>条件满足时跳过测试 not torch.cuda.is_available()； 'CUDA not available'</code> |
| <a id="decision-c4a44ed4bfbb"></a><code>main</code> | <code>测试要求 expected.exists()； f'Expected trace JSON at {expected} to be written on the first call.' → expected=SAVE_DIR / 'gqa_paged_decode_h32_kv8_d128_ps16.json'</code> <br> <code>测试要求 expected.stat().st_mtime_ns == mtime_after_warmup → expected=SAVE_DIR / 'gqa_paged_decode_h32_kv8_d128_ps16.json'；mtime_after_warmup=expected.stat().st_mtime_ns</code> |
| <a id="decision-adf745ad085f"></a><code>test_pair_complete_events_builds_positive_duration_chrome_events</code> | <code>测试要求 len(paired) == 1 → paired=pair_complete_events(decoded, region_names={7: 'mma'})</code> <br> <code>测试要求 paired&#91;0&#93;.block == 2 → paired=pair_complete_events(decoded, region_names={7: 'mma'})</code> <br> <code>测试要求 paired&#91;0&#93;.dur &gt; 0 → paired=pair_complete_events(decoded, region_names={7: 'mma'})</code> <br> <code>测试要求 paired&#91;0&#93;.name == 'mma' → paired=pair_complete_events(decoded, region_names={7: 'mma'})</code> |
| <a id="decision-c0f929506d6f"></a><code>test_pair_complete_events_preserves_zero_duration_chrome_events</code> | <code>测试要求 len(paired) == 1 → paired=pair_complete_events(decoded, region_names={8: 'sync'})</code> <br> <code>测试要求 paired&#91;0&#93;.dur == 0 → paired=pair_complete_events(decoded, region_names={8: 'sync'})</code> <br> <code>测试要求 paired&#91;0&#93;.name == 'sync' → paired=pair_complete_events(decoded, region_names={8: 'sync'})</code> |

固定源码示例。[test_cutez_trace.py L100](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/cutez/trace/tests/test_cutez_trace.py#L100) · [test_cutez_trace.py L101](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/cutez/trace/tests/test_cutez_trace.py#L101)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-85ed56a6691b"></a><code>check_output；在 assert_clc and _captured_schedulers ∧ causal or is_local</code> | <code>测试要求 sched_cls is SingleTileLPTScheduler</code> <br> <code>测试要求 sched_mode == SchedulingMode.CLC</code> |
| <a id="decision-5ea8cb9a08fb"></a><code>check_output；在 assert_clc and _captured_schedulers ∧ causal or is_local ∧ assert_2cta</code> | <code>测试要求 use_2cta； 'Expected use_2cta_instrs=True but got False'</code> |
| <a id="decision-766b023ca507"></a><code>check_output；在 assert_clc and _captured_schedulers ∧ ¬(causal or is_local)</code> | <code>测试要求 sched_cls is StaticPersistentTileScheduler</code> <br> <code>测试要求 sched_mode == SchedulingMode.STATIC</code> |
| <a id="decision-c0f6aad291ae"></a><code>check_varlen_output_seqused；在 _captured_schedulers</code> | <code>测试要求 sched_cls is SingleTileVarlenScheduler</code> <br> <code>测试要求 sched_mode == expected_sched_mode → expected_sched_mode=SchedulingMode.CLC if heads != kv_heads else SchedulingMode.STATIC</code> |
| <a id="decision-686549af5c7c"></a><code>check_varlen_output；在 _captured_schedulers</code> | <code>测试要求 sched_cls is SingleTileVarlenScheduler</code> <br> <code>测试要求 sched_mode == expected_sched_mode → expected_sched_mode=SchedulingMode.CLC if heads != kv_heads else SchedulingMode.STATIC</code> |

固定源码示例。[test_clc_fuzz.py L327](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/cute/test_clc_fuzz.py#L327) · [test_clc_fuzz.py L329-L331](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tests/cute/test_clc_fuzz.py#L329-L331)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d7b1e1bc4496"></a><code>TestAPILogging.test_cuda_graph_compatibility；在 hasattr(torch.cuda, 'is_current_stream_capturing')</code> | <code>测试要求 has_stats； 'Expected statistics or error in normal execution' → has_stats='min=' in log_normal or 'statistics error' in log_normal</code> |
| <a id="decision-7da399e5eeff"></a><code>compute_stream_layout</code> | <code>触发 ValueError pattern_id in {PAT_B, PAT_C, PAT_D} and stream_span_bytes &lt; far_stride_bytes → stream_span_bytes=round_down(usable_bytes // num_streams, LINE_BYTES)</code> <br> <code>触发 ValueError pattern_id in {PAT_E, PAT_F} and stream_span_bytes &lt; region_stride_bytes → stream_span_bytes=round_down(usable_bytes // num_streams, LINE_BYTES)</code> |
| <a id="decision-b0acf8b286ab"></a><code>compute_stream_layout</code> | <code>触发 ValueError stream_span_bytes &lt;= 0 or slot_count &lt;= 0 → num_streams=pattern_num_streams(pattern_id)；slot_stride_bytes=pattern_slot_stride_bytes(pattern_id, span_bytes, page_stride_bytes)</code> |
| <a id="decision-133357e3fe99"></a><code>compute_stream_layout；在 cache_mode == 'streaming'</code> | <code>触发 ValueError slot_count &lt; min_slots； f'streaming mode has only {slot_count} slots but needs at least {min_slots} for two non-overlapping grid waves; increase --data-bytes to &gt;= {needed}' → min_slots=2 * total_warps；needed=num_streams * slot_stride_bytes * min_slots</code> |

固定源码示例。[global_memory_coalescing.py L1472-L1475](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/global_memory_coalescing.py#L1472-L1475) · [global_memory_coalescing.py L1477-L1480](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/global_memory_coalescing.py#L1477-L1480)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-58736bf69d2e"></a><code>test_decode_packed_event_extracts_clock_scope_and_direction</code> | <code>测试要求 event.clock_hi_low11 == 9 → event=decode_packed_event(word, block=0, warp=1, logical_index=0)</code> <br> <code>测试要求 event.clock_lo == 17 → event=decode_packed_event(word, block=0, warp=1, logical_index=0)</code> <br> <code>测试要求 event.is_start is True → event=decode_packed_event(word, block=0, warp=1, logical_index=0)</code> <br> <code>测试要求 event.scope_id == 5 → event=decode_packed_event(word, block=0, warp=1, logical_index=0)</code> |
| <a id="decision-029cdb5b16aa"></a><code>test_decode_ring_events_reconstructs_latest_entries_after_wrap</code> | <code>测试要求 &#91;event.clock_lo for event in events&#93; == &#91;12, 13, 102, 103&#93; → events=decode_ring_events(wrapped_words, block=0, warp=0, total_event_count=6)</code> <br> <code>测试要求 &#91;event.logical_index for event in events&#93; == &#91;2, 3, 4, 5&#93; → events=decode_ring_events(wrapped_words, block=0, warp=0, total_event_count=6)</code> |
| <a id="decision-f16e801e75f7"></a><code>test_decode_ring_events_reconstructs_latest_entries_for_non_power_of_two_capacity</code> | <code>测试要求 &#91;event.clock_lo for event in events&#93; == &#91;102, 202, 203&#93; → events=decode_ring_events(wrapped_words, block=1, warp=0, total_event_count=5)</code> <br> <code>测试要求 &#91;event.logical_index for event in events&#93; == &#91;2, 3, 4&#93; → events=decode_ring_events(wrapped_words, block=1, warp=0, total_event_count=5)</code> |
| <a id="decision-d9735681a66e"></a><code>test_pair_complete_events_builds_positive_duration_chrome_events</code> | <code>测试要求 paired&#91;0&#93;.warp == 1 → paired=pair_complete_events(decoded, region_names={7: 'mma'})</code> |
| <a id="decision-a9467abcabf7"></a><code>test_precompile_handle_reader_thread_signals_events_in_order</code> | <code>测试要求 handle.events&#91;〈x〉&#93;.is_set() → handle=at._PrecompileHandle()；x 取 0、1</code> <br> <code>测试要求 not handle.is_failed(0) → handle=at._PrecompileHandle()</code> <br> <code>测试要求 not handle.is_failed(1) → handle=at._PrecompileHandle()</code> <br> <code>测试要求 not t.is_alive()； 'reader thread did not terminate after replies exhausted' → t=threading.Thread(target=at._reader_thread_main, args=(handle, worker, &#91;0, 1&#93;), daemon=True)</code> |

固定源码示例。[test_autotuner.py L88](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_autotuner.py#L88) · [test_autotuner.py L90](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/tests/test_autotuner.py#L90)

<a id="decide-values"></a>

## 输入怎样改变输出、偏移或容量

先选生效的入口和分支，再用这一行的式子换算返回值、容量或索引。涉及元素、字节、tile 和线程的量各按所写操作数计算。

### 通信端点、请求与连接

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-59b993f7a19f"></a><code>_submit_task(worker,task,args)</code> | <code>_submit_task(worker: Any, task: Any, args: Any) → worker.run_task.remote(task, args.B, args.mode, enable_fwd_tma=args.enable_fwd_tma, enable_fwd_ws=args.enable_fwd_ws, enable_bwd_tma=args.enable_bwd_tma, enable_bwd_ws=args.enable_bwd_ws, enable_bwd_split_launch=args.enable_bwd_split_launch)</code> |

固定源码示例。[_autotune_engine.py L34-L51](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/ray/_autotune_engine.py#L34-L51)

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4a9f8202853d"></a><code>CuTe make_ordered_layout</code> | <code>make_ordered_layout(select&lt;0, 2&gt;(ScaleTileShape{}), Step&lt;_1, _2&gt;{})；make_ordered_layout(select&lt;1, 2&gt;(ScaleTileShape{}), Step&lt;_1, _2&gt;{}) → builder.cuh</code> |
| <a id="decision-9a1221771d8f"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (COND) {；using elem_type = cutlass::half_t;（FP16_SWITCH） → 宏 FP16_SWITCH 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → if (COND) {；using elem_type = cutlass::half_t;；} else {；using elem_type = cutlass::bfloat16_t;（FP16_SWITCH） → 宏 FP16_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-f5ea05f37109"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (PRECTYPE == 1) {；using kPrecType = cutlass::half_t;；constexpr static bool kSoftFp16 = false;；constexpr static bool kHybrid = false;（PREC_SWITCH） → 宏 PREC_SWITCH 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → } else if (PRECTYPE == 2) {；using kPrecType = cutlass::float_e4m3_t;；constexpr static bool kSoftFp16 = false;；constexpr static bool kHybrid = false;（PREC_SWITCH） → 宏 PREC_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-9aa3c0a028a5"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → } else if (PRECTYPE == 3) {；using kPrecType = cutlass::float_e4m3_t;；constexpr static bool kSoftFp16 = false;；constexpr static bool kHybrid = true;（PREC_SWITCH） → 宏 PREC_SWITCH 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → } else if (PRECTYPE == 4) {；using kPrecType = cutlass::float_e4m3_t;；constexpr static bool kSoftFp16 = true;；constexpr static bool kHybrid = false;（PREC_SWITCH） → 宏 PREC_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-d4bc2c051a39"></a><code>from_pretrained(cls,model_name,config)</code> | <code>from_pretrained(cls, model_name, config, *args, strict=True, device=None, dtype=None, world_size=1, rank=0, **kwargs) → model</code> |
| <a id="decision-b8d05aa0e7bd"></a><code>test_mm_fp4_replay · a_sf_layout</code> | <code>SfLayout.layout_128x4 if use_128x4_sf_layout else SfLayout.layout_8x4 → use_128x4_sf_layout / SfLayout.layout_128x4 / SfLayout.layout_8x4 / input_fp4, input_inv_s = nvfp4_quantize(input, global_sf_input, sfLayout=a_sf_layout, do_shuffle=False)</code> |
| <a id="decision-70c4853d525b"></a><code>test_mm_fp4_replay · block_size</code> | <code>16 → original_output = mm_fp4(input_fp4, mat2_fp4.T, input_inv_s, mat2_inv_s.T, alpha, res_dtype, block_size=block_size, use_8x4_sf_lay</code> |
| <a id="decision-9eb67669049f"></a><code>test_mm_fp8_replay · global_scale</code> | <code>input_inv_s * mat2_inv_s → original_output = mm_fp8(input_fp8, prepared_weights, global_scale)</code> |

固定源码示例。[static_switch.h L30-L55](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/sm120/nvfp4_attention_sm120/common/static_switch.h#L30-L55) · [static_switch.h L79-L88](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/static_switch.h#L79-L88)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-800ec616703d"></a><code>--M &#124; --N &#124; --K &#124; --i &#124; --mma</code> | <code>python3 hgemm.py --M 16384 --N 16384 --K 8192 --i 10 --mma # test default mma kernels for specific MNK → 作者调用/选项范例</code> |
| <a id="decision-787a09f21242"></a><code>--M &#124; --N &#124; --K &#124; --i &#124; --wmma</code> | <code>python3 hgemm.py --M 16384 --N 16384 --K 8192 --i 10 --wmma # test default wmma kernels for specific MNK → 作者调用/选项范例</code> |
| <a id="decision-9fd08850c94b"></a><code>-skip</code> | <code>- &lt;span style="color:#c77dff;"&gt;FFPA_SKIP_CUDA_EXT&lt;/span&gt;, default `False (0)`, Force-skip the CUDA extension build even if `ENABLE_FFPA_CUDA_IMPL=1` is set. Used by ReadTheDocs and the `check-mkdocs` GitHub workflow where no nvcc is available; mkdocstrings can still import `ffpa_attn` to extract docstrings. → 作者调用/选项范例</code> |
| <a id="decision-8a556aec3ea8"></a><code>&lt;literal&gt; not in os.environ</code> | <code>'FLASHINFER_CUDA_ARCH_LIST' not in os.environ → raise RuntimeError('Please explicitly set env var FLASHINFER_CUDA_ARCH_LIST.')</code> |
| <a id="decision-788a4aa9727e"></a><code>args.routine == &lt;literal&gt;</code> | <code>args.routine == 'top_k_mask_logits' → ¬(args.routine == 'softmax') ∧ ¬(args.routine == 'sampling_from_probs') ∧ ¬(args.routine == 'sampling_from_logits') ∧ ¬(args.routine == 'top_k_sampling_from_probs') ∧ ¬(args.routine == 'top_p_sampling_from_probs') ∧ ¬(args.routine == 'top_k_top_p_sampling_from_probs') ∧ ¬(args.routine == 'top_k_top_p_sampling_from_logits') ∧ ¬(args.routine == 'min_p_sampling_from_probs') ∧ ¬(args.routine == 'top_k_renorm_probs') ∧ ¬(args.routine == 'top_p_renorm_probs')；return testTopKMaskLogits(args)</code> |
| <a id="decision-d99620115f69"></a><code>case.mask_name in {&lt;literal&gt;, &lt;literal&gt;}</code> | <code>case.mask_name in {'document', 'ima'} → raise ValueError(f'Aux-backed block-sparse masks are not supported by clc_bench.py: {case.mask_name}')</code> |
| <a id="decision-b76ef85339d4"></a><code>manifest&#91;&lt;literal&gt;&#93; != expected_archived and manifest&#91;&lt;literal&gt;&#93; != legacy_archived</code> | <code>manifest&#91;'archived_references'&#93; != expected_archived and manifest&#91;'archived_references'&#93; != legacy_archived → raise RuntimeStateError(f'Experiment {experiment_id} reference archive paths are inconsistent.')</code> |
| <a id="decision-5c61c0663b6b"></a><code>not assignment&#91;&lt;literal&gt;&#93; or not assignment&#91;&lt;literal&gt;&#93;</code> | <code>not assignment&#91;'devices'&#93; or not assignment&#91;'environment'&#93; → raise ValueError('empty GPU assignment')</code> |

固定源码示例。[clc_bench.py L443](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/benchmarks/clc_bench.py#L443) · [sandbox.py L1167](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/gateway/sandbox.py#L1167)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-2d918b356006"></a><code>-arch</code> | <code>Generic B300 `-arch=native` targets `sm_103`, and ptxas rejects f32 CREDUX: → 作者调用/选项范例</code> |
| <a id="decision-26f48b893385"></a><code>CuTe make_ordered_layout</code> | <code>make_ordered_layout( make_shape(_128{}, _128{}), make_stride(_1{}, _0{}) ) → sm100_fmha_bwd_kernel_tma_warpspecialized.hpp</code> <br> <code>make_ordered_layout( make_shape(_64{}, _32{}, _2{}, _2{}), make_stride(_3{}, _0{}, _1{}, _2{}) ) → sm100_fmha_bwd_mla_kernel_tma_warpspecialized.hpp</code> <br> <code>make_ordered_layout(make_shape(_128{}, Int&lt;sizeof(uint32_t) / sizeof(ElementOut)&gt;{}), Step&lt;_1, _0&gt;{}) → sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp</code> |
| <a id="decision-6547ec7efbc9"></a><code>CuTe make_ordered_layout</code> | <code>make_ordered_layout(make_shape(shape&lt;2&gt;(TileShape_MNK{}), shape&lt;1&gt;(TileShape_MNK{}), Int&lt;kStages&gt;{}), Step&lt;_2, _1, _3&gt;{}) → mainloop_fwd_sm80.hpp</code> <br> <code>make_ordered_layout(shape(rT_a), stride(rT_a))；make_ordered_layout(make_shape(threads, values), make_stride(_1{}, _0{}))；make_ordered_layout( make_shape(make_shape(_64{}, _2{}), make_shape(_16{}, TileShapeS{} / _32{})), make_stride(make_stride(_0{}, _3{}), make_stride(_1{}, _2{}))) → sm100_fmha_mla_tma_warpspecialized.hpp</code> |
| <a id="decision-907901195ba2"></a><code>__VA_ARGS__</code> | <code>__VA_ARGS__(); → case at::ScalarType::〈x〉: {；using scalar_t = at::〈x〉;（DISPATCH_HALF_AND_BF16） → 宏 DISPATCH_HALF_AND_BF16 在此分支调用传入 callable 并返回其结果。；x 取 BFloat16、Half</code> <br> <code>return __VA_ARGS__(); → case bfloat16_code: {；using c_type = nv_bfloat16;（_DISPATCH_CASE_BF16） → 宏 _DISPATCH_CASE_BF16 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → case float16_code: {；using c_type = nv_half;（_DISPATCH_CASE_F16） → 宏 _DISPATCH_CASE_F16 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-1ef875c8bccc"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → case float32_code: {；using c_type = float;（〈x〉） → 宏 〈x〉 在此分支调用传入 callable 并返回其结果。；x 取 DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16、_DISPATCH_CASE_F32</code> <br> <code>return __VA_ARGS__(); → case float8_e4m3fn_code: {；using c_type = __nv_fp8_e4m3;（_DISPATCH_CASE_FP8_E4M3） → 宏 _DISPATCH_CASE_FP8_E4M3 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-b7c180d8726d"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → case float8_e5m2_code: {；using c_type = __nv_fp8_e5m2;（_DISPATCH_CASE_FP8_E5M2） → 宏 _DISPATCH_CASE_FP8_E5M2 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → case int32_code: {；using c_type = int32_t;（_DISPATCH_CASE_I32） → 宏 _DISPATCH_CASE_I32 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → case int64_code: {；using c_type = int64_t;（_DISPATCH_CASE_I64） → 宏 _DISPATCH_CASE_I64 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-2449dfd665b2"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → case uint8_code: {；using c_type = __nv_fp4_e2m1;（_DISPATCH_CASE_FP4_E2M1） → 宏 _DISPATCH_CASE_FP4_E2M1 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → case uint8_code: {；using c_type = __nv_fp8_e4m3;（_DISPATCH_SF_CASE_FP8_UE4M3） → 宏 _DISPATCH_SF_CASE_FP8_UE4M3 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → case uint8_code: {；using c_type = __nv_fp8_e8m0;（_DISPATCH_SF_CASE_FP8_E8M0） → 宏 _DISPATCH_SF_CASE_FP8_E8M0 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-b9e47de1d60a"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (FLAG) {；static constexpr bool CONSTEXPR_NAME = true;（DISPATCH_BOOLEAN_FLAG） → 宏 DISPATCH_BOOLEAN_FLAG 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → if (FLAG) {；static constexpr bool CONSTEXPR_NAME = true;；} else {；static constexpr bool CONSTEXPR_NAME = false;（DISPATCH_BOOLEAN_FLAG） → 宏 DISPATCH_BOOLEAN_FLAG 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-28b7aa7d15de"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (HEAD_DIM == 576) {；static constexpr int CONSTEXPR_NAME = 576;（DISPATCH_HEAD_DIM） → 宏 DISPATCH_HEAD_DIM 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → if (HEAD_DIM == 576) {；static constexpr int CONSTEXPR_NAME = 576;；} else if (HEAD_DIM == 512) {；static constexpr int CONSTEXPR_NAME = 512;（DISPATCH_HEAD_DIM） → 宏 DISPATCH_HEAD_DIM 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-6a87ecefb83c"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (MODEL_TYPE == ModelType::V32) {；static constexpr ModelType CONSTEXPR_NAME = ModelType::V32;（DISPATCH_MODEL_TYPE） → 宏 DISPATCH_MODEL_TYPE 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-48730b231b43"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (MODEL_TYPE == ModelType::V32) {；static constexpr ModelType CONSTEXPR_NAME = ModelType::V32;；} else if (MODEL_TYPE == ModelType::MODEL1) {；static constexpr ModelType CONSTEXPR_NAME = ModelType::MODEL1;（DISPATCH_MODEL_TYPE） → 宏 DISPATCH_MODEL_TYPE 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → if (NUM_HEADS == 128) {；static constexpr int CONSTEXPR_NAME = 128;（DISPATCH_NUM_HEADS） → 宏 DISPATCH_NUM_HEADS 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-e7d873e12bb1"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (NUM_HEADS == 128) {；static constexpr int CONSTEXPR_NAME = 128;；} else if (NUM_HEADS == 64) {；static constexpr int CONSTEXPR_NAME = 64;（DISPATCH_NUM_HEADS） → 宏 DISPATCH_NUM_HEADS 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → if (expr) {；constexpr bool const_expr = true;（DISPATCH_BOOL） → 宏 DISPATCH_BOOL 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-1088b7844d9d"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (expr) {；constexpr bool const_expr = true;；} else {；constexpr bool const_expr = false;（DISPATCH_BOOL） → 宏 DISPATCH_BOOL 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-22dfc4b7069a"></a><code>available_backends()</code> | <code>available_backends() → out</code> |
| <a id="decision-ca14c8d2e8dc"></a><code>hasattr(req_checker, &lt;literal&gt;)</code> | <code>hasattr(req_checker, 'is_compute_capability_supported') → ¬(not has_backend_choices()) ∧ ¬(cc is None)；return req_checker.is_compute_capability_supported(cc)</code> |
| <a id="decision-47d70c282a77"></a><code>nvcc</code> | <code>nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -DGPU_PIPE_ENABLE_REDUX_F32=1 microbenchmarks/gpu_pipe_microbench.cu -o 〈临时目录〉/gpu_pipe_microbench_f32 → 作者调用/选项范例</code> <br> <code>nvcc -arch=sm_89 -o relu.bin --generate-line-info -g relu.cu → 作者调用/选项范例</code> <br> <code>nvcc -std=c++20 -O2 -arch=sm_89 -lcublas -lcuda notes-v2.cu -o notes_v2_sm89.bin # Ada → 作者调用/选项范例</code> <br> <code>nvcc -std=c++20 -O2 -arch=sm_89 -lcublas -lcuda notes-v2.cu -o notes_v2_sm89.bin → 作者调用/选项范例</code> |
| <a id="decision-46fba160a333"></a><code>nvcc</code> | <code>nvcc -std=c++20 -O2 -gencode arch=compute_90a,code=sm_90a -DNOTES_V2_HAS_WGMMA -lcublas -lcuda notes-v2.cu -o notes_v2_sm90.bin # Hopper (H100, H200, etc) → 作者调用/选项范例</code> |
| <a id="decision-7dc772114659"></a><code>nvdisasm</code> | <code>nvdisasm kernel.sm_90a.cubin &#124; grep "HGMMA\." → 作者调用/选项范例</code> |

固定源码示例。[fused_dense.cpp L15-L29](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/fused_dense_lib/fused_dense.cpp#L15-L29) · [common.h L51-L62](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/api/common.h#L51-L62)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-77a7b63872a4"></a><code>--gpu &#124; --no-wait</code> | <code>agate check my_kernel.py --gpu '&lt;gpu_arch&gt;' -r requirements.txt --no-wait → 作者调用/选项范例</code> |
| <a id="decision-552b99e4772c"></a><code>--wait</code> | <code>`eval` submits and waits for a terminal state by default. `--no-wait` returns only `job_id`; later run `agate get JOB_ID --wait`. → 作者调用/选项范例</code> |
| <a id="decision-40f0c84fa8ff"></a><code>CuTe make_ordered_layout</code> | <code>make_ordered_layout(make_shape(get&lt;1&gt;(TileShape_PDV{}), get&lt;2&gt;(TileShape_PDV{}), Int&lt;NUM_STAGES&gt;{}), Step&lt;_2, _1, _3&gt;{}) → kernel_traits.cuh</code> |
| <a id="decision-5d979231b408"></a><code>atomicMax</code> | <code>atomicMax(float* addr, float value) / atomicMax(reinterpret_cast&lt;int32_t*&gt;(addr), __float_as_int(value)) → return old; / 传入 __int_as_float</code> |
| <a id="decision-ed59ab36c522"></a><code>barrier_stage_counts(self)</code> | <code>barrier_stage_counts(self) → result</code> |
| <a id="decision-7bfd92fd42d5"></a><code>is_valid_mode(mode,use_local_tp,use_inter_tp)</code> | <code>is_valid_mode(mode: str, use_local_tp: bool, use_inter_tp: bool) → False；若 mode.startswith('OPT_WAITS_') 则 True；若 mode.startswith('OPT_BYTES1_') 则 use_local_tp；若 mode.startswith('OPT_BYTES2_') 则 use_inter_tp</code> |
| <a id="decision-6a3dec4c40b0"></a><code>kind in AGATE_KINDS or re.search(&lt;literal&gt;, text)</code> | <code>kind in AGATE_KINDS or re.search('(?:^&#124;&#91; /&#93;)agate(?: &#124;$).*(?:eval&#124;profile&#124;check&#124;disassemble&#124;dev&#124;get)', text) → return ('waiting_agate', kind or name)</code> |
| <a id="decision-6ac0aebd0dc0"></a><code>normalize_stream · return</code> | <code>(tuple(normalized), terminal)</code> |
| <a id="decision-3dd7beea0e9e"></a><code>session_id_from_stream · return</code> | <code>''</code> |
| <a id="decision-63f84988d567"></a><code>upstream_error · return</code> | <code>cause ∈ reversed(causes) ∧ cause.raw_error is not None → {'error': _json_value(cause.raw_error), **({'http_status': cause.http_status} if cause.http_status is not None else {})}</code> <br> <code>raw is not None ∧ error is not None → {'error': _json_value(error), **({'http_status': raw&#91;'http_status'&#93;} if 'http_status' in raw else {})}</code> |
| <a id="decision-e63f1511dcde"></a><code>upstream_error · return</code> | <code>result.output_scope == 'transport' ∧ isinstance(raw, dict) and raw.get('error') is not None and ('http_status' in raw or 'job_id' in raw) → {'error': raw&#91;'error'&#93;, **({'http_status': raw&#91;'http_status'&#93;} if 'http_status' in raw else {})}</code> |
| <a id="decision-27adb645e3d1"></a><code>warpgroup_wait</code> | <code>warpgroup_wait() → 调用 DG_STATIC_ASSERT</code> |

固定源码示例。[runtime_state.py L256](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/observability/_internal/runtime_state.py#L256) · [dsh.py L231](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/agent/dsh.py#L231)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-218d86c3d196"></a><code>-lineinfo</code> | <code>&#124; `FLASHINFER_JIT_LINEINFO` &#124; `0` &#124; `flashinfer/jit/core.py` &#124; `1` adds `-lineinfo` to nvcc so profiler / `cuda-gdb` can map PTX back to CUDA source. &#124; → 作者调用/选项范例</code> |
| <a id="decision-915d8619474b"></a><code>-wrapped</code> | <code># 1. ccache-wrapped nvcc shim (caches .cu TUs across clean rebuilds). → 作者调用/选项范例</code> |
| <a id="decision-5e90121ef2d6"></a><code>AgentGit.capture · return</code> | <code>{'head': head, 'clean': clean, 'tree': tree}</code> |
| <a id="decision-569610cd4291"></a><code>RERUN_RE.search(v&#91;&lt;literal&gt;&#93;)</code> | <code>RERUN_RE.search(v&#91;'version'&#93;) → return 'remeasurement'</code> |
| <a id="decision-2c8807806f88"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → constexpr static bool CONST_NAME = false;（〈x〉） → 宏 〈x〉 在此分支调用传入 callable 并返回其结果。；x 取 ALIBI_SWITCH、DROPOUT_SWITCH、LOCAL_SWITCH、SOFTCAP_SWITCH</code> <br> <code>return __VA_ARGS__(); → constexpr static bool CONST_NAME = true;（EVENK_SWITCH） → 宏 EVENK_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-1c205609005e"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (!USE_VAR_SEQ_LEN) {；if (SEQ_LEN_OUT_OF_BOUND_CHECK) {；using kSeqLenTraitsType = FixedSeqLenTraits&lt;true&gt;;（SEQLEN_SWITCH） → 宏 SEQLEN_SWITCH 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → if (COND) {；constexpr static bool CONST_NAME = true;（BOOL_SWITCH） → 宏 BOOL_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-d16529188c4a"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (COND) {；constexpr static bool CONST_NAME = true;；} else {；constexpr static bool CONST_NAME = false;（BOOL_SWITCH） → 宏 BOOL_SWITCH 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → if (SEQ_LEN_OUT_OF_BOUND_CHECK) {；using kSeqLenTraitsType = FixedSeqLenTraits&lt;true&gt;;；} else {；using kSeqLenTraitsType = FixedSeqLenTraits&lt;false&gt;;（SEQLEN_SWITCH） → 宏 SEQLEN_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-697e3eca73e6"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → using kSeqLenTraitsType = FixedSeqLenTraits&lt;false&gt;;；} else {；using kSeqLenTraitsType = VarSeqLenTraits;（SEQLEN_SWITCH） → 宏 SEQLEN_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-bd771483353c"></a><code>__enter__(self)</code> | <code>__enter__(self) → self</code> |
| <a id="decision-0ef9eabeb371"></a><code>__eq__(self,other)</code> | <code>__eq__(self, other: object) → self._hash_cache == other._hash_cache；若 not isinstance(other, Solution) 则 NotImplemented</code> |
| <a id="decision-797ba953c8dc"></a><code>__getattr__(name)</code> | <code>__getattr__(name: str) → value</code> <br> <code>__getattr__(name: str) → 若 name == 'COMPILE_ONLY' 则 _COMPILE_ONLY_DEPTH.get() &gt; 0</code> <br> <code>__getattr__(name: str) → 若 name == 'all_gather_matmul' 则 all_gather_matmul</code> <br> <code>__getattr__(name: str) → 若 name == 'cute_op' 则 cute_op</code> |
| <a id="decision-bcc44b8ee24d"></a><code>__init__(self,processors,compile,input_type,custom_fusion_rules,custom_validity_checks)</code> | <code>__init__(self, processors: List&#91;LogitsProcessor&#93;, compile: bool=True, input_type: Optional&#91;TensorType&#93;=None, custom_fusion_rules: Optional&#91;List&#91;FusionRule&#93;&#93;=None, custom_validity_checks: Optional&#91;List&#91;ValidityCheck&#93;&#93;=None) → 正常落尾返回 None</code> |
| <a id="decision-d2d97415702f"></a><code>_capture · return</code> | <code>(replace(selection, composition=effective), encode(value))</code> |
| <a id="decision-2c1a0de47462"></a><code>_compile_ptx(ptx_path,ptx_content)</code> | <code>_compile_ptx(ptx_path: Path, ptx_content: str) → cubin_data</code> |
| <a id="decision-04fb6a299160"></a><code>_fake_merge_state(v_a,s_a,v_b,s_b)</code> | <code>_fake_merge_state(v_a: torch.Tensor, s_a: torch.Tensor, v_b: torch.Tensor, s_b: torch.Tensor) → (v, s)</code> |
| <a id="decision-2325b42400d3"></a><code>_fake_merge_states(v,s)</code> | <code>_fake_merge_states(v: torch.Tensor, s: torch.Tensor) → (v_merged, s_merged)</code> |
| <a id="decision-756ea80ea548"></a><code>_get_glibcxx_abi_build_flags()</code> | <code>_get_glibcxx_abi_build_flags() → glibcxx_abi_cflags</code> |
| <a id="decision-2c15e64cbdef"></a><code>_get_ptx(compiled_func)</code> | <code>_get_ptx(compiled_func) → None；若 not func_name 则 None；若 filename_matches ∧ ptx_path ∈ filename_matches 则 (content, ptx_path)；若 ptx_path ∈ ptx_paths ∧ entry_pattern.search(content) 则 (content, ptx_path)；若 len(ptx_paths) == 1 ∧ content is not None 则 (content, ptx_paths&#91;0&#93;)</code> <br> <code>_get_ptx(compiled_func) → None；若 not func_name 则 None；若 ptx_path ∈ Path(dump_dir).glob(f'*{func_name}*.ptx') ∧ '.entry ' in content and content.rstrip().endswith('}') 则 (content, ptx_path)</code> |
| <a id="decision-f63a1eb9e392"></a><code>_has_modular_only_feature(kwargs)</code> | <code>_has_modular_only_feature(kwargs: dict) → None；若 name ∈ MODULAR_ONLY_KWARGS ∧ kwargs.get(name) is not None 则 name</code> |
| <a id="decision-0c3d399c00f7"></a><code>_index_knobs(knobs)</code> | <code>_index_knobs(knobs: Sequence&#91;AlgoKnob&#93;) → out</code> |
| <a id="decision-4f870b4260a8"></a><code>_patched_create_tvm_ffi_function(self)</code> | <code>_patched_create_tvm_ffi_function(self) → _original_create_tvm_ffi_function(self)</code> |
| <a id="decision-ca0c0452701e"></a><code>_read_complete_ptx(ptx_path)</code> | <code>_read_complete_ptx(ptx_path: Path) → content；若 content is None or not content.rstrip().endswith('}') 则 None</code> |
| <a id="decision-829ab15c6392"></a><code>_resolve_impl()</code> | <code>_resolve_impl(*, requested: str, kwargs: dict) → requested；若 requested == 'auto' 则 'modular' if needs_modular is not None else _DEFAULT_IMPL</code> |
| <a id="decision-3902c1523abd"></a><code>_resolve_input(desc,namespace)</code> | <code>_resolve_input(desc: Any, namespace: dict&#91;str, Any&#93;) → val</code> |
| <a id="decision-652bff8b48e9"></a><code>_safe_relpath(out,rel)</code> | <code>_safe_relpath(out: Path, rel: str) → target</code> |
| <a id="decision-1785053ac826"></a><code>backward(ctx,dloss)</code> | <code>backward(ctx, dloss) → (dx, dw, None, None, None, None, None)</code> |
| <a id="decision-266c9c0bdc45"></a><code>backward(ctx,do,dlse)</code> | <code>backward(ctx, do: torch.Tensor, dlse: torch.Tensor) → (dq, dk, dv, None, None, None, None, None, None, None)</code> |
| <a id="decision-b0dd7b6818ef"></a><code>backward(ctx,grad_output)</code> | <code>backward(ctx, grad_output) → (tmp, tmp)</code> <br> <code>backward(ctx, grad_output) → tmp</code> |
| <a id="decision-bc3f13df8b29"></a><code>bench_by_cuda_events · kernels</code> | <code>is_kernel_single_callable → &#91;kernels&#93; → kernels</code> |
| <a id="decision-c1a91f120b7a"></a><code>build_candidate_kwargs(template,namespace)</code> | <code>build_candidate_kwargs(template: Any, namespace: dict&#91;str, Any&#93;) → out</code> |
| <a id="decision-31db01551f62"></a><code>build_fi_trace_fn(spec)</code> | <code>build_fi_trace_fn(spec: Any) → fi_trace</code> |
| <a id="decision-5a985cf4548e"></a><code>calculate_network_stats(layers)</code> | <code>calculate_network_stats(layers: List&#91;List&#91;Tuple&#91;int, int&#93;&#93;&#93;) → (depth, total_comparisons, network_size)</code> |
| <a id="decision-4c966362400d"></a><code>capture · return</code> | <code>_capture(selection)</code> |
| <a id="decision-aec9d3a7c21c"></a><code>combine_state_dicts_tp(state_dicts,config)</code> | <code>combine_state_dicts_tp(state_dicts: List&#91;Dict&#91;str, torch.Tensor&#93;&#93;, config: GPT2Config) → state_dict</code> |
| <a id="decision-3d54ec5f0c8a"></a><code>compile(self,custom_fusion_rules,custom_validity_checks)</code> | <code>compile(self, custom_fusion_rules: Optional&#91;List&#91;FusionRule&#93;&#93;=None, custom_validity_checks: Optional&#91;List&#91;ValidityCheck&#93;&#93;=None) → 正常落尾返回 None</code> |
| <a id="decision-11df185d1c72"></a><code>compile_only_mode()</code> | <code>compile_only_mode() → 正常落尾返回 None</code> |
| <a id="decision-eb13a8f55885"></a><code>cuLaunchKernelEx</code> | <code>cuLaunchKernelEx(CUlaunchConfig const* config, CUfunction f, void** kernelParams, void** extra) const → 本地声明或调用</code> |
| <a id="decision-2a8139f5921b"></a><code>cuobjdump</code> | <code>cuobjdump --dump-sass 〈临时目录〉/cute_cred_dump/*.cubin &#124; rg -c 'CREDUX\.MAX\.F32' → 作者调用/选项范例</code> |
| <a id="decision-08e3f47cea1c"></a><code>entry_source(self)</code> | <code>entry_source(self) → None；若 src ∈ self.sources ∧ src.path == entry 则 src</code> |
| <a id="decision-3b386e75a70c"></a><code>enumerate_kernels(src_target,gen_dir)</code> | <code>enumerate_kernels(src_target: Path, gen_dir: Path) → 正常落尾返回 None</code> |
| <a id="decision-a5be546730e7"></a><code>extract_nvtx · return</code> | <code>stats&#91;2:&#93;</code> <br> <code>捕获 Exception → &#91;&#93;</code> |
| <a id="decision-e402e58408e0"></a><code>fi_trace(save_dir)</code> | <code>fi_trace(save_dir=None, **kwargs) → result</code> |
| <a id="decision-4959f4c650b8"></a><code>fold_events · return</code> | <code>dict(folded)</code> <br> <code>not os.path.exists(EVENTS) → {}</code> |
| <a id="decision-485ed151d948"></a><code>forward(self,input,target,precomputed_lse)</code> | <code>forward(self, input, target, precomputed_lse=None) → (loss, z_loss)；若 not self.return_z_loss 则 loss</code> |
| <a id="decision-141f9ac92a69"></a><code>forward(self,input_ids,position_ids,inference_params)</code> | <code>forward(self, input_ids, position_ids=None, inference_params=None) → hidden_states</code> |
| <a id="decision-2bbf61efbe67"></a><code>forward(self,inputs,tactic,do_preparation)</code> | <code>forward(self, inputs: List&#91;torch.Tensor&#93;, tactic: Any=-1, do_preparation: bool=False, **kwargs: Any) → inputs&#91;0&#93;</code> <br> <code>forward(self, inputs: List&#91;torch.Tensor&#93;, tactic: Any=-1, do_preparation: bool=False, **kwargs: Any) → self._inner.forward(inputs, tactic=tactic, do_preparation=do_preparation, **kwargs)</code> |
| <a id="decision-e0d04d4be15e"></a><code>generate_sorting_networks_file(max_size)</code> | <code>generate_sorting_networks_file(max_size: int=64) → sizes</code> |
| <a id="decision-bb050a482698"></a><code>get_all_kernels()</code> | <code>get_all_kernels() → 正常落尾返回 None</code> |
| <a id="decision-3b07b8738131"></a><code>get_batch_indices_positions(append_indptr,seq_lens,nnz,batch_indices,positions)</code> | <code>get_batch_indices_positions(append_indptr: torch.Tensor, seq_lens: torch.Tensor, nnz: int, batch_indices: Optional&#91;torch.Tensor&#93;=None, positions: Optional&#91;torch.Tensor&#93;=None) → (batch_indices, positions)</code> |
| <a id="decision-653200efc278"></a><code>get_graph_buffer_ipc_meta · return</code> | <code>get_vllm_comm_module().get_graph_buffer_ipc_meta(fa)</code> |
| <a id="decision-f622ebddfb85"></a><code>is_compile_only()</code> | <code>is_compile_only() → _state._COMPILE_ONLY_DEPTH.get() &gt; 0</code> |
| <a id="decision-89d8b7763fcb"></a><code>key_mapping_attn(key)</code> | <code>key_mapping_attn(key) → key</code> |
| <a id="decision-0a85a2074ab8"></a><code>key_mapping_ln(key)</code> | <code>key_mapping_ln(key) → key</code> |
| <a id="decision-1eedeed45825"></a><code>key_mapping_mlp(key)</code> | <code>key_mapping_mlp(key) → key</code> |
| <a id="decision-b50ea2e6926f"></a><code>key_mapping_transformer(key)</code> | <code>key_mapping_transformer(key) → key</code> |
| <a id="decision-5ddc1f96c1ec"></a><code>linear_fwd_convert_type()</code> | <code>linear_fwd_convert_type(*tensors) → tensors</code> |
| <a id="decision-11d2583f938d"></a><code>load(solution)</code> | <code>load(solution: Solution) → fn</code> |
| <a id="decision-c40a636f569c"></a><code>machine in (&lt;literal&gt;, &lt;literal&gt;)</code> | <code>machine in ('aarch64', 'arm64') → return 'aarch64'</code> |
| <a id="decision-66e78e7d9769"></a><code>main()</code> | <code>main() → 正常落尾返回 None</code> |
| <a id="decision-cbc96f0bd103"></a><code>main(output_dir)</code> | <code>main(output_dir: Optional&#91;str&#93;) → 正常落尾返回 None</code> |
| <a id="decision-402355137987"></a><code>materialize(solution)</code> | <code>materialize(solution: Solution) → out</code> |
| <a id="decision-84802f387b80"></a><code>merge_state(v_a,s_a,v_b,s_b)</code> | <code>merge_state(v_a: torch.Tensor, s_a: torch.Tensor, v_b: torch.Tensor, s_b: torch.Tensor) → (v_merged, s_merged)</code> |
| <a id="decision-c38f7352db34"></a><code>merge_states(v,s)</code> | <code>merge_states(v: torch.Tensor, s: torch.Tensor) → (v_merged, s_merged)</code> |
| <a id="decision-7ce803b74fdb"></a><code>nvcc</code> | <code># - torch's CUDAExtension resolves nvcc as `$CUDA_HOME/bin/nvcc` (not via → 作者调用/选项范例</code> <br> <code># torch.utils.cpp_extension resolves nvcc as ``$CUDA_HOME/bin/nvcc`` directly → 作者调用/选项范例</code> <br> <code>- &lt;span style="color:#c77dff;"&gt;NVCC_REAL&lt;/span&gt;, default `$CUDA_HOME/bin/nvcc`, Override the path to the real nvcc (advanced; rarely needed). → 作者调用/选项范例</code> <br> <code>The generated `build.ninja` file uses nvcc to compile .cu → .cuda.o → .so, then loads via TVM-FFI. → 作者调用/选项范例</code> |
| <a id="decision-bc5c8a3e0cee"></a><code>nvcc</code> | <code>echo "&#91;build_fast&#93; nvcc ccache shim active: CUDA_HOME=$CUDA_HOME (real nvcc=$NVCC_REAL)" → 作者调用/选项范例</code> <br> <code>echo "&#91;build_fast&#93; real nvcc not found under $REAL_CUDA_HOME/bin; disabling ccache for nvcc." &gt;&amp;2 → 作者调用/选项范例</code> <br> <code>nvcc -O3 -std=c++17 -arch=native microbenchmarks/gpu_pipe_microbench.cu -o 〈临时目录〉/gpu_pipe_microbench → 作者调用/选项范例</code> |
| <a id="decision-339f36904677"></a><code>nvcc</code> | <code>&#124; `FLASHINFER_NVCC` &#124; `$cuda_home/bin/nvcc` &#124; `flashinfer/jit/cpp_ext.py` &#124; Override the nvcc binary used by the JIT (useful for sccache wrappers or non-default CUDA installs). &#124; → 作者调用/选项范例</code> |
| <a id="decision-128fcf5f99ba"></a><code>nvdisasm</code> | <code>nvdisasm -gi kernel.cubin &#124; grep -cE '\bSTL\b&#124;\bLDL\b' → 作者调用/选项范例</code> |
| <a id="decision-2ec1e13628c3"></a><code>ordered_input_values(template,namespace)</code> | <code>ordered_input_values(template: Any, namespace: dict&#91;str, Any&#93;) → out</code> |
| <a id="decision-115f6c4a98cd"></a><code>output_dests(template)</code> | <code>output_dests(template: Any) → out</code> |
| <a id="decision-395f2712154d"></a><code>parse_network_string(network_str)</code> | <code>parse_network_string(network_str: str) → layers；若 not network_str 则 &#91;&#93;</code> |
| <a id="decision-aa7b5a2f5db3"></a><code>protected_state in code and re.search(&lt;literal&gt;, code)</code> | <code>protected_state in code and re.search('(?:rmtree&#124;unlink&#124;remove&#124;rename&#124;replace&#124;sqlite3)', code) → re.fullmatch('python&#91;0-9.&#93;*', executable) ∧ mode == 'code'；return True</code> |
| <a id="decision-1e202437a5a5"></a><code>re.fullmatch(&lt;literal&gt;, runtime_arch)</code> | <code>re.fullmatch('gfx&#91;0-9a-f&#93;+', runtime_arch) → return 'amd'</code> <br> <code>re.fullmatch('sm_?\\d+', runtime_arch) → return 'nvidia'</code> |
| <a id="decision-ce3215dc6b85"></a><code>re.search(&lt;literal&gt;, stripped)</code> | <code>re.search('@triton\\.jit&#124;\\btl\\.\\w+&#124;from\\s+triton\\s+import&#124;triton\\.language&#124;\\btriton\\.\\w+', stripped) → return 'triton'</code> |
| <a id="decision-4aa29e49c2b8"></a><code>re.search(&lt;literal&gt;, text)</code> | <code>re.search('\\bgluon\\b&#124;triton\\.experimental\\.gluon', text) → return 'gluon'</code> <br> <code>re.search('load_inline&#124;__global__&#124;cpp_extension&#124;\\.cu\\b', text) → return 'cuda'</code> <br> <code>re.search('load_inline&#124;__global__&#124;cpp_extension&#124;hipcc', text) → return 'cuda'</code> |
| <a id="decision-7da737028393"></a><code>re.search(&lt;literal&gt;, text, re.I)</code> | <code>re.search('\\bcutlass\\b&#124;\\bcute\\b&#124;cutlass\\.cute&#124;CuTeDSL&#124;cute_dsl', text, re.I) → return 'cutedsl'</code> <br> <code>re.search('\\bflydsl\\b&#124;@flyc\\.kernel&#124;from\\s+flydsl', text, re.I) → return 'flydsl'</code> <br> <code>re.search('cutlass\\.cute&#124;import cutlass&#124;cute\\.jit&#124;cutedsl', text, re.I) → return 'cutedsl'</code> |
| <a id="decision-fcae70edf878"></a><code>re.search(instruction + b&lt;literal&gt;, raw)</code> | <code>re.search(instruction + b'&#91;^;\\r\\n&#93;*;', raw) → return True</code> |
| <a id="decision-eed92fa31a89"></a><code>remap_state_dict_hf_gpt2(state_dict,config)</code> | <code>remap_state_dict_hf_gpt2(state_dict, config) → state_dict</code> |
| <a id="decision-1d453cbea1b9"></a><code>remap_state_dict_megatron(state_dict,config)</code> | <code>remap_state_dict_megatron(state_dict, config) → state_dict</code> |
| <a id="decision-40d641828df2"></a><code>remove_prefix(text,prefix)</code> | <code>remove_prefix(text: str, prefix: str) → text；若 text.startswith(prefix) 则 text&#91;len(prefix):&#93;</code> |
| <a id="decision-cfcb27e9c3e7"></a><code>run_lightning_attn_benchmarks()</code> | <code>run_lightning_attn_benchmarks() → (standard, varlen)</code> |
| <a id="decision-5186698b18d8"></a><code>run_ray_autotune(tasks,args)</code> | <code>run_ray_autotune(tasks: list&#91;Any&#93;, args: Any) → 若 not tasks 则 &#91;&#93;；all_entries</code> |
| <a id="decision-de80a066e355"></a><code>sanitize(results)</code> | <code>sanitize(results) → out</code> |
| <a id="decision-424d2819e8f6"></a><code>to_dict(self)</code> | <code>to_dict(self) → out</code> |
| <a id="decision-5f57231c0203"></a><code>train_transform(self)</code> | <code>train_transform(self) → preprocessing</code> |
| <a id="decision-98e418a6b2ec"></a><code>val_transform(self)</code> | <code>val_transform(self) → preprocessing</code> |
| <a id="decision-d96386b44d17"></a><code>value == {&lt;literal&gt;: archive.path, &lt;literal&gt;: archive.entry_point}</code> | <code>value == {'archive': archive.path, 'entry_point': archive.entry_point} → return True</code> |

固定源码示例。[static_switch.h L73-L87](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/sm120/nvfp4_attention_sm120/common/static_switch.h#L73-L87) · [static_switch.h L18-L27](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/static_switch.h#L18-L27)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-56b68f68c982"></a><code>--enable-shared &#124; --disable-static</code> | <code>--enable-shared --disable-static --disable-doxygen-doc &amp;&amp; make -j"$(nproc)" install) → 作者调用/选项范例</code> |
| <a id="decision-b505557db9ca"></a><code>-1</code> | <code>Total: 4×7 = 28 elements via R2P + 4 elements via LOP3/ISETP = 32. Each R2P replaces 7 ISETP with 1 instruction, so net savings is `(7-1) × 4 = 24` predicate-generation instructions per mask application. Additionally, ptxas can overlap R2P with FSEL since they write to separate predicate registers. → 作者调用/选项范例</code> |
| <a id="decision-9bbeaf6374aa"></a><code>&lt;literal&gt; not in (reference_content or {}) and (not ((reference_dir or workspace) / &lt;literal&gt;).is_file())</code> | <code>'shapes.json' not in (reference_content or {}) and (not ((reference_dir or workspace) / 'shapes.json').is_file()) → raise ValueError('missing shapes.json')</code> |
| <a id="decision-c983e1dc6183"></a><code>CuTe make_ordered_layout</code> | <code>make_ordered_layout(product_each(shape(SmemLayoutV{})), Step&lt;_2, _1, _3&gt;{}) → kernel_traits.cuh</code> |
| <a id="decision-0fd657325153"></a><code>cuTensorMapEncodeTiled</code> | <code>cuTensorMapEncodeTiled(CUtensorMap* tensorMap, CUtensorMapDataType tensorDataType, cuuint32_t tensorRank, void* globalAddress, cuuint64_t const* globalDim, cuuint64_t const* globalStrides, cuuint32_t const* boxDim, cuuint32_t const* elementStrides, CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) const → 本地声明或调用</code> |
| <a id="decision-1ae5f914d0b4"></a><code>warpgroup_wait</code> | <code>warpgroup_wait&lt;K_BLOCK_MAX - kNumKIterationsPerWarpBLoad&gt;() / warpgroup_wait&lt;K_BLOCK_MAX - kNumKIterationsPerWarpBLoad&gt;() / warpgroup_wait&lt;0&gt;() → mma(MainloopPipeline pipeline, PipelineState smem_pipe_read, FrgTensorC&amp; accum, int k_tile_count, int thread_idx, TensorStorage&amp; shared_tensors, Params const&amp; mainloop_params) / mma(MainloopPipeline pipeline, PipelineState smem_pipe_read, FrgTensorC&amp; accum, int k_tile_count, int thread_idx, TensorStorage&amp; shared_tensors, Params const&amp; mainloop_params) / mma_tail(MainloopPipeline pipeline, PipelineState smem_pipe_release, int k_tile_count)</code> |

固定源码示例。[SM90_R2P_MASKING_SASS.md L89](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_R2P_MASKING_SASS.md?plain=1#L89) · [gateway_policy.py L16](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/evaluation/gateway_policy.py#L16)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-f0e715efa8f0"></a><code>&lt;literal&gt; not in content or &lt;literal&gt; not in content</code> | <code>'shapes.json' not in content or 'metadata.json' not in content → private；raise ValueError('private Task evaluation requires frozen shapes.json and metadata.json')</code> |
| <a id="decision-dd1ca511c74b"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (HEADDIM &lt;= 32) {；constexpr static int kHeadDim = 32;（HEADDIM_SWITCH） → 宏 HEADDIM_SWITCH 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → if (HEADDIM &lt;= 32) {；constexpr static int kHeadDim = 32;；} else if (HEADDIM &lt;= 64) {；constexpr static int kHeadDim = 64;（HEADDIM_SWITCH） → 宏 HEADDIM_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-9a3ae558d283"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → if (HEADDIM == 64) {；constexpr static int kHeadSize = 64;（HEADDIM_SWITCH） → 宏 HEADDIM_SWITCH 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → if (HEADDIM == 64) {；constexpr static int kHeadSize = 64;；} else if (HEADDIM == 128) {；constexpr static int kHeadSize = 128;（HEADDIM_SWITCH） → 宏 HEADDIM_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-a1d1fd32bbcd"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → } else if (HEADDIM &lt;= 128) {；constexpr static int kHeadDim = 128;；} else if (HEADDIM &lt;= 192) {；constexpr static int kHeadDim = 192;（HEADDIM_SWITCH） → 宏 HEADDIM_SWITCH 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → } else if (HEADDIM &lt;= 192) {；constexpr static int kHeadDim = 192;；} else if (HEADDIM &lt;= 256) {；constexpr static int kHeadDim = 256;（HEADDIM_SWITCH） → 宏 HEADDIM_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-1095b40d7aa4"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → } else if (HEADDIM &lt;= 64) {；constexpr static int kHeadDim = 64;；} else if (HEADDIM &lt;= 96) {；constexpr static int kHeadDim = 96;（HEADDIM_SWITCH） → 宏 HEADDIM_SWITCH 在此分支调用传入 callable 并返回其结果。</code> <br> <code>return __VA_ARGS__(); → } else if (HEADDIM &lt;= 96) {；constexpr static int kHeadDim = 96;；} else if (HEADDIM &lt;= 128) {；constexpr static int kHeadDim = 128;（HEADDIM_SWITCH） → 宏 HEADDIM_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-e0064e925994"></a><code>__VA_ARGS__</code> | <code>return __VA_ARGS__(); → } else if (HEADDIM == 128) {；constexpr static int kHeadSize = 128;；} else if (HEADDIM == 256) {；constexpr static int kHeadSize = 256;（HEADDIM_SWITCH） → 宏 HEADDIM_SWITCH 在此分支调用传入 callable 并返回其结果。</code> |
| <a id="decision-64c00437d16c"></a><code>_ensure_contiguous(t)</code> | <code>_ensure_contiguous(t) → t if t.stride(-1) == 1 else t.contiguous()；若 torch.compiler.is_compiling() 则 t.contiguous()</code> |
| <a id="decision-5a9328995af1"></a><code>args.profile_shape_id not in request&#91;&lt;literal&gt;&#93;&#91;&lt;literal&gt;&#93;</code> | <code>args.profile_shape_id not in request&#91;'reference'&#93;&#91;'shapes'&#93; → portable_profile ∧ args.profile_shape_id；raise ValueError('Profile Shape is outside the selected Task input')</code> |
| <a id="decision-8cf988c2e71f"></a><code>get_vllm_comm_module.get_graph_buffer_ipc_meta · return</code> | <code>(list(output_bytes), list(output_offsets))</code> |
| <a id="decision-17ac3f424694"></a><code>hasattr(layout, &lt;literal&gt;)</code> | <code>hasattr(layout, 'outer') → return storage_field.get_tensor(layout.outer, swizzle=layout.inner)</code> |
| <a id="decision-e74835596224"></a><code>item is None and name in {&lt;literal&gt;, &lt;literal&gt;}</code> | <code>item is None and name in {'shapes.json', 'metadata.json'} → evaluator and private and inject_private ∧ name ∈ _PRIVATE_FILES；raise ValueError('required private evaluator input is missing: ' + name)</code> |
| <a id="decision-524969eb383d"></a><code>not shapes or len(shapes) != len(set(shapes)) or job.get(&lt;literal&gt;) != &lt;literal&gt; or job.get(&lt;literal&gt;)</code> | <code>not shapes or len(shapes) != len(set(shapes)) or job.get('status') != 'succeeded' or job.get('error') → raise ValueError('Native ABBA job did not complete')</code> |
| <a id="decision-0913183a1f85"></a><code>not shapes or not isinstance(passed, dict) or result.get(&lt;literal&gt;)</code> | <code>not shapes or not isinstance(passed, dict) or result.get('error') → return False</code> |
| <a id="decision-62750e834bf0"></a><code>nvcc</code> | <code># 4. nvcc intra-TU threads (respect existing env, otherwise keep env.py default). → 作者调用/选项范例</code> <br> <code># FFPA_NVCC_THREADS : nvcc intra-TU threads (default 4; was hard-coded 8) → 作者调用/选项范例</code> |
| <a id="decision-18fca0a36476"></a><code>nvcc</code> | <code>- &lt;span style="color:#c77dff;"&gt;FFPA_NVCC_THREADS&lt;/span&gt;, default `4`, nvcc intra-TU parallelism (`--threads N`). With the per-headdim TU split, the outer `MAX_JOBS` already drives many nvcc processes in parallel, so keeping `--threads` small avoids oversubscription. Set to `1` to disable intra-TU threading entirely; larger values only help when `MAX_JOBS` is small. → 作者调用/选项范例</code> <br> <code>export FLASHINFER_NVCC_THREADS=4 # Threads per nvcc process (--threads=N) → 作者调用/选项范例</code> |
| <a id="decision-74abd735bd71"></a><code>tensor_layout not in &#91;&lt;literal&gt;, &lt;literal&gt;&#93;</code> | <code>tensor_layout not in &#91;'HND', 'NHD'&#93; → raise NotImplementedError('Tensor layout not supported for 〈x〉')；x 取 CutlassFmha、FlashAttn3</code> |
| <a id="decision-18b65a30a3ed"></a><code>test_mm_fp4_replay · use_128x4_sf_layout</code> | <code>True → a_sf_layout = SfLayout.layout_128x4 if use_128x4_sf_layout else SfLayout.layout_8x4</code> |
| <a id="decision-58547acb1f9c"></a><code>warpgroup_arrive</code> | <code>warpgroup_arrive() → 调用</code> |

固定源码示例。[static_switch.h L90-L111](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/static_switch.h#L90-L111) · [static_switch.h L57-L71](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/sm120/nvfp4_attention_sm120/common/static_switch.h#L57-L71)
