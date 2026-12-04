# CuTe DSL copy · 先选分片，再选完成协议

cute.copy 的调用拼写相同。要决定下一条读能否开始，先写下 atom、源与目的空间、谁发起、由哪个事件证明完成。V/Rest 形状不合法时在生成阶段就应处理，绕过等待则是另一类错误。

<a id="partition"></a>

### 两边的元素总数一样，可以直接 copy 吗

先按同一个 CopyAtom 的线程/值布局分区。固定版的接口对主 tensor 核元素位宽、rank 和相应 mode 的大小；分片的通常形状是 (V, Rest...)，mode 1 的 size 必须相同。若一侧逻辑 shape 为 (4,8)，另一侧为 (8,4)，两边都是 32 个元素，但 Rest 分别为 8 与 4，不能因此匹配。使用 pred 时，其 profile 要与 atom 消费 V 后余下的 mode 相容；该实现把 V 的嵌套 rank 限为至多 2。

快速检查可对已经分区的对象运行下列两项，然后按 atom 验证方向、地址空间和位宽。

~~~python
assert cute.rank(src_part) == cute.rank(dst_part)
assert cute.size(src_part, mode=[1]) == cute.size(dst_part, mode=[1])
~~~

[CopyAtom 接口与限制](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/CuTeDSL/cutlass/cute/algorithm.py#L486-L561)

<a id="tma"></a>

### TMA 的多播参数和普通 pred 有什么区别

TMA 从 global 将 tile 写到 shared 时，producer 要有该组 tensor map、目标 stage 和跟踪完成字节的 mbarrier；向多个 CTA 广播时还需指定目的 rank 的 mask。pred 决定哪些逻辑位置参与，mcast_mask 决定哪些 CTA 收到 tile，二者作用不同。在此版 CuTe 的 TMA 调用面，atom 可接收 tma_bar_ptr、mcast_mask、cache_policy。由原 atom 管单线程发起的情形不要另在外部任意缩窄选举范围。反向 TMA store 的完成用其 bulk group 协议。[TMA 变体与谓词](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/CuTeDSL/cutlass/cute/algorithm.py#L529-L560) · [按搬运方向核完成机制](../ptx/operand-and-synchronization-contracts.md#memory)

<a id="tmem-read"></a>

### 为什么从 TMEM 读回后要区分 producer 与 consumer 的到达

FlashInfer 固定 GQA decode 中，colsum_load 先等待本 phase 的 producer 屏障，从该 phase 的 TMEM 分片读到新建的 Float32 寄存器 tensor，再执行 fence_view_async_tmem_load，通知 consumer 后才返回寄存器值。初始化 O/colsum 用相反方向的 TMEM store atom，最后执行 store 侧 fence。把另一段局部变量硬套进来会混淆源、目的、屏障和 phase；真正决定选择的是这四项。[读回和初始化的两个方向](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1390-L1414)

<a id="peer"></a>

### 同一个 peer store 能给 max 和 sum 共用一把屏障吗

在同一 decoder 的 cluster 蝶形归约中，第 i 步取 peer rank = 当前 split id XOR (1 << i)，仅处理该掩码小于 kv_splits 的步。目的 shared 指针和到达用的 mbarrier 都映射到这个 peer。发送后先作 CTA acquire-release fence，再在本 CTA 等配对的本地 barrier，读取收到的值。前一轮对 score 取 max，后一轮对 colsum 做加法；它们使用不同缓冲片及屏障段，后一段的索引在 max_reduction_iters 后开始。把这两处合成“copy 到 shared”会丢失屏障身份和归约操作。[max 的 peer 地址与本地等待](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1739-L1758) · [colsum 的第二段屏障](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1774-L1792)

[返回CuTe DSL copy 专题](layout-and-pipelines.md#stages) · [GPU Wiki 目录](../../README.md)

<a id="ordinary-async"></a>

### 普通 cp.async 与 TMA 可以共用一个完成信号吗

在 paged GQA 中，长度、页表下标这类 Int32 标量用 32-bit CopyG2SOp，从 global 送到 shared；越界页不去读，而是写 −1。此处 warp 同步并提交普通 cp.async 的组。紧接着 Q 的 tile 由 TMA 读取，显式把 q_load_mbar 交给 TMA atom；K/V 则使用本次 kv_handle.index 和 kv_handle.barrier，不能把 Q 或上一阶段的 barrier 代入。另一份非分页 reduction 中，32-bit Float32 的普通 cp.async 搬运各 split 的 max/sum，等待组完成后才用这些量按 exp2(max_partial−max_final) 校准并相加。两者都曾拼为 cute.copy，却不能用同一个 wait 完成消费者交接。[32-bit 元数据加载](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode_paged.py#L630-L658) · [页表提交、Q barrier 与 K stage](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode_paged.py#L1027-L1083) · [split 统计量的提交、等待与归并](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1910-L1957)

<a id="store-output"></a>

### Q/K/V 都是 TMA 时，写 O 为什么仍是另一类调用

paged GQA 的 O 使用从 shared 写到 global 的 TMA atom。先等负责产出最终 sO 的参与者进入 sO_final_nbar，再发起输出搬运。它与反向的 Q/K/V 载入方向、tensor map 以及完成/重用协议不同；以 full barrier 等到生产者写完，不能代替异步 store 完成后对源缓冲复用的判断。[V 阶段与 O 输出](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode_paged.py#L1164-L1206)

<a id="kda-retiling"></a>

### 局部名称 A_tiled_copy 能证明它按 MMA 的 A 坐标排列吗

不能从变量名判断。cuLA 此版 SM100 的 KDA WIP 源在相同局部实现中让 A_tiled_copy、C_tiled_copy 通过 make_tiled_copy_B 对齐 B 的分片，D_tiled_copy 则取 make_tiled_copy_A；输出按 make_tiled_copy_C。要检查读到哪块数据，应从定义追到所选 tiled MMA、转置 atom、thread slice 和 partition_S/D。半尺寸路径把逻辑 K 从 128 分成 64 一半，寄存器分片由 16×8×16 的 warp MMA 组织。原位显示三组不同命名的 copy 也不能据此多算三次独立访存限制。这里是源码中的分工，不把 WIP 变体说成已验证的产线速度。[半尺寸分片与 warp MMA](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/cula/ops/kda_fully_fused_sm100_wip.py#L2258-L2278) · [局部命名与实际 A/B/C 分片](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/cula/ops/kda_fully_fused_sm100_wip.py#L5024-L5097)

<a id="kda-stages"></a>

### KDA 中从 Tensor Memory 读部分积后，何时能写下一个 stage

在这个 chunkwise 例里，G/Q/K/V 的 TMA 各取对应 producer handle 的共享 stage，MMA 产生的中间值再沿 TMEM→寄存器的分片读回。向 shared 写入 pseudo-V 后要按该生产者的 handle 提交；消费 gate 或 K/Q 时使用其自己的 wait_and_advance 取得的 index。比如把 K 的 stage index 替给刚就绪的 G，即使两个 shared view 一样大，数据仍不是同一轮。后段读取已求出的 KK 逆矩阵与 QK 时，分别采用 inverse_dtype、io_dtype 的 atom。[四个输入的独立 TMA stage](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/cula/ops/kda_fully_fused_sm100_wip.py#L1568-L1633) · [部分积和 pseudo-V 的交接](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/cula/ops/kda_fully_fused_sm100_wip.py#L2634-L2690) · [G/K 的消费阶段](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/cula/ops/kda_fully_fused_sm100_wip.py#L2848-L2890) · [KK 与 QK 的实际元素类型](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/cula/ops/kda_fully_fused_sm100_wip.py#L3408-L3416)

<a id="predicated-tail"></a>

### 向量化写回在尾块上要屏蔽哪一项

QuACK Hadamard 的 direct tail-store 先把每线程的寄存器值重排，并乘 scale 后转输出元素类型。CopyUniversalOp 的宽度是 copy_vecsize × dtype.width；将线程/值布局与真正的 global 目的分区配对。row_is_valid 先排除无效行：整 N 可直接写，非整 N 则从 identity tensor 取出每个目的坐标，再由有效 N 的谓词屏蔽末向量。只屏蔽行而遗漏列仍可能越界。[如何建立向量宽度和 TV 布局](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/transform/hadamard.py#L642-L666) · [两步边界检查及写回](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/transform/hadamard.py#L773-L800)

<a id="r16-dsl-norm"></a>

### FlashInfer LayerNorm 的 PDL 开关实际控制哪三个点？

layernorm_cute 默认 enable_pdl=False，把布尔进编译缓存和 kernel 参数；JIT launch 以 use_pdl=enable_pdl。启用时本 CTA 在依赖数据操作前 wait，写回输出后 launch_dependents；关闭时两个条件都跳过。FlashInfer 的 device_support_pdl 只对 CUDA 且 cc.major≥9 返回真。

同一 LayerNorm 输入比较 enable_pdl=False/True，只有为真才通过源条件到达两指令。SM90、SM100 都可能满足支持函数的返回条件，真实 launch 仍看实际入口配置。

旧程序笔记给出的 cute.cluster_launch(..., dependency=current_kernel) 是历史示意，原项目的设备能力检查与实际 use_pdl 形参见下列固定实现。Hopper 主版本 9 已在此软件门限之内。

[launch 同变量与 wait](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/layernorm.py#L101-L137) · [先写回后触发](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/layernorm.py#L245-L256) · [公开入口默认与编译键](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/layernorm.py#L315-L336) · [cc.major 门限](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/utils.py#L694-L700) · [源仓内公开头区分 trigger 和 wait](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/arch/grid_dependency_control.h#L54-L75)

<a id="r16-dsl-attention"></a>

### 相同两条 DSL 调用，是否每个源都先写最终输出再触发？

GQA 的 reduction_kernel 在作好视图后先做 CTA fence、griddepcontrol_wait，再发起输入的 cp.async；在最终输出 store 之前就发出 launch_dependents。launch_reduction 把 enable_pdl 传给用来提交 kernel 的 use_pdl 属性，此 reduction_kernel 中两个设备调用本身没有 LayerNorm 式的布尔 if。

查同一函数中的 1927–1934 与 1961–1964 行。触发下游已具备发射资格与消费者可安全使用完整的数据，是两个有先后的问题。把 layernorm 的“先 store 后 trigger”套到此函数会给出反向顺序。

[launch_reduction 的属性与 reduction_kernel](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1819-L1876) · [视图、wait 和 cp.async](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1916-L1948) · [最终 signal 在 guarded store 前](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1950-L1964)

<a id="client-pdl-window-details"></a>

### PDL 设备动作前后访问哪些缓冲区

设备端 wait 保护真正依赖上游的读取；launch_dependents 表示允许下游 grid 提前开始，并不等于当前函数后续的每次写都已经完成。下表以同一函数的源码次序列前后访问，遇到 producer/consumer 或 elect-one 分支，它们不等于跨 warp 的实际执行先后。另核宿主 use_pdl、设备/目标与两次 launch 的流。

<details>
<summary>flash_attn/cute/flash_bwd_preprocess.py</summary>

**FlashAttentionBackwardPreprocess.kernel**　原函数 221–350 行。同类可定位的宿主 launch 参数为 use_pdl=self.use_pdl。 [宿主调用](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/flash_bwd_preprocess.py#L199-L218)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-cd669e9bdd54"></a>允许后续 grid 提前发起 | work_tile.is_valid_tile ∧ const_expr(self.use_pdl) | 该函数此侧未另见显式 copy/store 等访问 | tOrO.load()（L302） | [L300](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/flash_bwd_preprocess.py#L300) |

**FlashAttentionBackwardPreprocess.kernel**　原函数 289–465 行。同类可定位的宿主 launch 参数为 use_pdl=self.use_pdl。 [宿主调用](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_bwd_preprocess.py#L264-L286)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-403c68cbb4cb"></a>等待上游 | const_expr(self.use_pdl) | 该函数此侧未另见显式 copy/store 等访问 | tOrO.load()（L388） | [L321](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_bwd_preprocess.py#L321) |
| <a id="pdl-window-aa15fa781a63"></a>允许后续 grid 提前发起 | work_tile.is_valid_tile ∧ const_expr(self.use_pdl) | 该函数此侧未另见显式 copy/store 等访问 | tOrO.load()（L388） | [L386](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_bwd_preprocess.py#L386) |

</details>

<details>
<summary>flash_attn/cute/flash_bwd_sm90.py</summary>

**FlashAttentionBackwardSm90.load**　原函数 833–998 行。同类可定位的宿主 launch 参数为 use_pdl=True。 [宿主调用](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/flash_bwd_sm90.py#L561-L610)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-e0adefd0bb5f"></a>等待上游 | warp_idx_in_wg == 0 ∧ while work_tile.is_valid_tile ∧ process_tile ∧ const_expr(not self.use_block_sparsity) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L943](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/flash_bwd_sm90.py#L943) |

**FlashAttentionBackwardSm90.load**　原函数 848–1013 行。同类可定位的宿主 launch 参数为 use_pdl=True。 [宿主调用](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_bwd_sm90.py#L570-L621)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-e90ce2ef3b0e"></a>等待上游 | warp_idx_in_wg == 0 ∧ while work_tile.is_valid_tile ∧ process_tile ∧ const_expr(not self.use_block_sparsity) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L958](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_bwd_sm90.py#L958) |

</details>

<details>
<summary>flash_attn/cute/flash_fwd_combine.py</summary>

**FlashAttentionForwardCombine.kernel**　原函数 324–665 行。

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-d01390fb4f12"></a>等待上游 | const_expr(semaphore_to_reset is not None) ∧ tidx == 0 and m_block == cute.arch.grid_dim()[0] - 1 and (k_block == cute.arch.grid_dim()[1] - 1) and (maybe_virtual_batch == cute.arch.grid_dim()[2] - 1) | 该函数此侧未另见显式 copy/store 等访问 | semaphore_to_reset[0] = 0（L375） | [L374](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/flash_fwd_combine.py#L374) |
| <a id="pdl-window-19ab0e20b611"></a>等待上游 | (const_expr(num_splits_dynamic_ptr is None) or num_splits &gt; 1) and (const_expr(not varlen) or m_block * self.tile_m &lt; max_idx) | semaphore_to_reset[0] = 0（L375） | cute.copy(gmem_thr_copy_LSE, mLSE_partial_cur_copy[None, si], tLSEsLSE[None, s, m])（L431） | [L402](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/flash_fwd_combine.py#L402) |

**FlashAttentionForwardCombine.kernel**　原函数 324–665 行。

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-62690b9ad7f6"></a>等待上游 | const_expr(semaphore_to_reset is not None) ∧ tidx == 0 and m_block == cute.arch.grid_dim()[0] - 1 and (k_block == cute.arch.grid_dim()[1] - 1) and (maybe_virtual_batch == cute.arch.grid_dim()[2] - 1) | 该函数此侧未另见显式 copy/store 等访问 | semaphore_to_reset[0] = 0（L375） | [L374](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_fwd_combine.py#L374) |
| <a id="pdl-window-c71feede0517"></a>等待上游 | (const_expr(num_splits_dynamic_ptr is None) or num_splits &gt; 1) and (const_expr(not varlen) or m_block * self.tile_m &lt; max_idx) | semaphore_to_reset[0] = 0（L375） | cute.copy(gmem_thr_copy_LSE, mLSE_partial_cur_copy[None, si], tLSEsLSE[None, s, m])（L431） | [L402](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_fwd_combine.py#L402) |

</details>

<details>
<summary>flashinfer/cute_dsl/add_rmsnorm_fp4quant.py</summary>

**AddRMSNormFP4QuantKernel.kernel**　原函数 340–904 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/add_rmsnorm_fp4quant.py#L315-L337)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-30f68e5d0cc0"></a>等待上游 | enable_pdl | 该函数此侧未另见显式 copy/store 等访问 | cute.arch.mbarrier_init(mbar_ptr, 1)（L437） | [L369](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/add_rmsnorm_fp4quant.py#L369) |
| <a id="pdl-window-f57b2928ce82"></a>允许后续 grid 提前发起 | enable_pdl | mS[actual_row_idx, sf_idx] = scale_u8（L889） | 该函数此侧未另见显式 copy/store 等访问 | [L904](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/add_rmsnorm_fp4quant.py#L904) |

</details>

<details>
<summary>flashinfer/cute_dsl/attention/gqa_decode.py</summary>

**GroupedQueryAttentionDecode.decode**　原函数 499–1606 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L444-L482)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-0458deb43113"></a>等待上游 | ¬(exit_early) ∧ warp_idx == tma_kv_warp_id | sL[i + lane_idx] = Float32(0)（L822） | cute.copy(tma_atom_k, tGSgK_s[None, sm, dk], tGSsK[None, kv_handle.index], tma_bar_ptr=kv_handle.barrier)（L951） | [L938](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L938) |
| <a id="pdl-window-1ee45cdd673d"></a>等待上游 | ¬(exit_early) ∧ ¬(warp_idx == tma_kv_warp_id) ∧ warp_idx == tma_qo_warp_id | cute.copy(tma_atom_v, tGSgV_s[None, dm, sk], tGSsV[None, kv_handle.index], tma_bar_ptr=kv_handle.barrier)（L965） | cute.copy(tma_atom_q, tBgQ_tma, tBsQ_tma, tma_bar_ptr=q_load_mbar)（L1005） | [L1002](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1002) |
| <a id="pdl-window-8a755464ffb5"></a>允许后续 grid 提前发起 | warp_idx == reduction_warp_id | tOsO.store(output_final.to(o_dtype).reshape(tOsO.shape))（L1549） | 该函数此侧未另见显式 copy/store 等访问 | [L1604](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1604) |

**GroupedQueryAttentionDecode.reduction_kernel**　原函数 1872–1970 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L444-L482)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-70fe7e82aef9"></a>等待上游 | 无局部 enable if | 该函数此侧未另见显式 copy/store 等访问 | cute.copy(cpasync_atom, gM, sM)（L1931） | [L1928](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1928) |
| <a id="pdl-window-f7325b1b3548"></a>允许后续 grid 提前发起 | 无局部 enable if | tCgO_partial[None, split_idx].load()（L1958） | tCgO.store(tCrO_final.to(o_dhsb.dtype))（L1964） | [L1961](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L1961) |

</details>

<details>
<summary>flashinfer/cute_dsl/attention/gqa_decode_paged.py</summary>

**GroupedQueryAttentionDecodePaged.decode**　原函数 496–1859 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode_paged.py#L434-L479)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-a35d35bf1449"></a>等待上游 | cutlass.const_expr(is_varlen) ∧ warp_idx == init_warp | 该函数此侧未另见显式 copy/store 等访问 | cute.copy(cpasync_atom, seqlen_gmem, seqlen_smem)（L654） | [L652](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode_paged.py#L652) |
| <a id="pdl-window-fd39591b3813"></a>等待上游 | ¬(exit_early) ∧ warp_idx == tma_qk_warp_id | sL[i + lane_idx] = Float32(0)（L887） | cute.copy(cpasync_atom, tPTgPT[None, kv_split_idx], tPTsPT[None, 0, 0])（L1031） | [L1025](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode_paged.py#L1025) |
| <a id="pdl-window-e88ca23b7889"></a>允许后续 grid 提前发起 | warp_idx == reduction_warp_id | tOsO.store(output_final.to(o_dtype).reshape(tOsO.shape))（L1792） | 该函数此侧未另见显式 copy/store 等访问 | [L1857](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode_paged.py#L1857) |

</details>

<details>
<summary>flashinfer/cute_dsl/attention/mla_decode.py</summary>

**BlackwellMultiLatentAttentionForward.split_kv_kernel**　原函数 319–612 行。同类可定位的宿主 launch 参数为 use_pdl=self.config.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode.py#L234-L276)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-474a43636d65"></a>等待上游 | cutlass.const_expr(self.config.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L436](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode.py#L436) |
| <a id="pdl-window-26d69323be56"></a>允许后续 grid 提前发起 | warp_idx == self.schedule.mma_warp_id ∧ cutlass.const_expr(self.config.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L540](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode.py#L540) |

**BlackwellMultiLatentAttentionForward.reduction_kernel**　原函数 615–710 行。同类可定位的宿主 launch 参数为 use_pdl=self.config.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode.py#L234-L276)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-4000e0346d56"></a>等待上游 | cutlass.const_expr(self.config.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | local_lse[i] = gLSE[split_kv_idx] if cute.elem_less(split_kv_idx, local_split_kv) else -self.config.lse_dtype.inf（L656） | [L644](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode.py#L644) |
| <a id="pdl-window-f7ac0205b3cc"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.config.enable_pdl) | mO[blk_coord[0], element_idx, blk_coord[1], blk_coord[2]] = rO[j]（L707） | 该函数此侧未另见显式 copy/store 等访问 | [L709](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode.py#L709) |

</details>

<details>
<summary>flashinfer/cute_dsl/attention/mla_decode_fp8.py</summary>

**BlackwellMultiLatentAttentionForwardFP8.split_kv_kernel**　原函数 321–631 行。同类可定位的宿主 launch 参数为 use_pdl=self.config.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode_fp8.py#L235-L279)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-3748ed159190"></a>等待上游 | cutlass.const_expr(self.config.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L448](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode_fp8.py#L448) |
| <a id="pdl-window-b7af16d08dde"></a>允许后续 grid 提前发起 | warp_idx == self.schedule.mma_warp_id ∧ cutlass.const_expr(self.config.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L549](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode_fp8.py#L549) |

**BlackwellMultiLatentAttentionForwardFP8.reduction_kernel**　原函数 634–728 行。同类可定位的宿主 launch 参数为 use_pdl=self.config.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode_fp8.py#L235-L279)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-227c2ba58701"></a>等待上游 | cutlass.const_expr(self.config.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | local_lse[i] = gLSE[split_kv_idx] if cute.elem_less(split_kv_idx, local_split_kv) else -self.config.lse_dtype.inf（L674） | [L663](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode_fp8.py#L663) |
| <a id="pdl-window-841cdb2a4aa0"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.config.enable_pdl) | mO[blk_coord[0], element_idx, blk_coord[1], blk_coord[2]] = rO[j]（L725） | 该函数此侧未另见显式 copy/store 等访问 | [L727](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/mla_decode_fp8.py#L727) |

</details>

<details>
<summary>flashinfer/cute_dsl/attention/monolithic/mla_decode_fp16.py</summary>

**BlackwellMultiHeadLatentAttentionForwardFP16.split_kv_kernel**　原函数 814–1372 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp16.py#L715-L756)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-1be1db120e59"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L1028](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp16.py#L1028) |
| <a id="pdl-window-3abe7430ae73"></a>允许后续 grid 提前发起 | warp_idx == self.mma_warp_id ∧ cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L1239](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp16.py#L1239) |

**BlackwellMultiHeadLatentAttentionForwardFP16.reduction_kernel**　原函数 1375–1490 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp16.py#L715-L756)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-890bbd97083d"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | local_lse[i] = gLSE[split_kv_idx] if cute.elem_less(split_kv_idx, local_split_kv) else -self.lse_dtype.inf（L1434） | [L1420](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp16.py#L1420) |
| <a id="pdl-window-ad61192a3025"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.enable_pdl) | mO[blk_coord[0], element_idx, blk_coord[1], blk_coord[2]] = rO[j]（L1487） | 该函数此侧未另见显式 copy/store 等访问 | [L1489](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp16.py#L1489) |

</details>

<details>
<summary>flashinfer/cute_dsl/attention/monolithic/mla_decode_fp8.py</summary>

**BlackwellMultiHeadLatentAttentionForwardFP8.split_kv_kernel**　原函数 925–1602 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp8.py#L824-L867)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-ae33bce5686e"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L1153](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp8.py#L1153) |
| <a id="pdl-window-030c2d12d3aa"></a>允许后续 grid 提前发起 | warp_idx == self.mma_pv_warp_id ∧ cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L1393](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp8.py#L1393) |

**BlackwellMultiHeadLatentAttentionForwardFP8.reduction_kernel**　原函数 1605–1720 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp8.py#L824-L867)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-ae880d4e7cbd"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | local_lse[i] = gLSE[split_kv_idx] if cute.elem_less(split_kv_idx, local_split_kv) else -self.lse_dtype.inf（L1664） | [L1650](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp8.py#L1650) |
| <a id="pdl-window-ce903747b129"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.enable_pdl) | mO[blk_coord[0], element_idx, blk_coord[1], blk_coord[2]] = rO[j]（L1717） | 该函数此侧未另见显式 copy/store 等访问 | [L1719](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/monolithic/mla_decode_fp8.py#L1719) |

</details>

<details>
<summary>flashinfer/cute_dsl/rmsnorm_fp4quant.py</summary>

**RMSNormFP4QuantKernel.kernel**　原函数 308–655 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/rmsnorm_fp4quant.py#L294-L305)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-aa818674d7f8"></a>等待上游 | enable_pdl | 该函数此侧未另见显式 copy/store 等访问 | cute.arch.mbarrier_init(mbar_ptr, 1)（L389） | [L331](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/rmsnorm_fp4quant.py#L331) |
| <a id="pdl-window-9366af6bab32"></a>允许后续 grid 提前发起 | enable_pdl | mS[actual_row_idx, sf_idx] = scale_u8（L636） | 该函数此侧未另见显式 copy/store 等访问 | [L655](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/rmsnorm_fp4quant.py#L655) |

</details>

<details>
<summary>flashinfer/gemm/kernels/cute_dsl/dense_gemm_bf16_fp4_blackwell.py</summary>

**BlackwellDenseGemmBf16Fp4Kernel.kernel**　原函数 466–1087 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/kernels/cute_dsl/dense_gemm_bf16_fp4_blackwell.py#L438-L462)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-4e7af7b18b19"></a>等待上游 | 无局部 enable if | 该函数此侧未另见显式 copy/store 等访问 | mainloop_pipeline.consumer_wait(mainloop_consumer_state, peek_ab_full_status)（L705） | [L645](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/kernels/cute_dsl/dense_gemm_bf16_fp4_blackwell.py#L645) |
| <a id="pdl-window-92c58190b380"></a>允许后续 grid 提前发起 | 无局部 enable if | mainloop_pipeline.producer_commit(mainloop_producer_state)（L1081） | 该函数此侧未另见显式 copy/store 等访问 | [L1086](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/kernels/cute_dsl/dense_gemm_bf16_fp4_blackwell.py#L1086) |

</details>

<details>
<summary>flashinfer/norm/kernels/fused_add_rmsnorm.py</summary>

**FusedAddRMSNormKernel.kernel**　原函数 219–415 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/fused_add_rmsnorm.py#L209-L216)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-83cdbaf1fbf5"></a>等待上游 | enable_pdl | 该函数此侧未另见显式 copy/store 等访问 | cute.arch.mbarrier_init(mbar_ptr, 1)（L283） | [L235](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/fused_add_rmsnorm.py#L235) |
| <a id="pdl-window-f53c8e5aace2"></a>允许后续 grid 提前发起 | enable_pdl | cute.copy(copy_atom_store, tXrO, tXgO, pred=tXpX)（L411） | 该函数此侧未另见显式 copy/store 等访问 | [L415](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/fused_add_rmsnorm.py#L415) |

**FusedAddRMSNormQuantKernel.kernel**　原函数 534–870 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/fused_add_rmsnorm.py#L524-L531)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-ae8d83de78a8"></a>等待上游 | enable_pdl | 该函数此侧未另见显式 copy/store 等访问 | cute.arch.mbarrier_init(mbar_ptr, 1)（L605） | [L552](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/fused_add_rmsnorm.py#L552) |
| <a id="pdl-window-99cb97be0763"></a>允许后续 grid 提前发起 | enable_pdl | tYrY_f32.store(y)（L731） | 该函数此侧未另见显式 copy/store 等访问 | [L870](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/fused_add_rmsnorm.py#L870) |

</details>

<details>
<summary>flashinfer/norm/kernels/layernorm.py</summary>

**LayerNormKernel.kernel**　原函数 120–256 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/layernorm.py#L101-L117)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-4fb6f98e12ea"></a>等待上游 | enable_pdl | 该函数此侧未另见显式 copy/store 等访问 | tXrX.store(cute.zeros_like(tXrX, dtype=mX.element_type))（L185） | [L137](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/layernorm.py#L137) |
| <a id="pdl-window-c1f753964d76"></a>允许后续 grid 提前发起 | enable_pdl | cute.copy(copy_atom_load, tXrY, tXgY, pred=tXpX)（L252） | 该函数此侧未另见显式 copy/store 等访问 | [L256](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/layernorm.py#L256) |

</details>

<details>
<summary>flashinfer/norm/kernels/rmsnorm.py</summary>

**RMSNormKernel.kernel**　原函数 235–414 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/rmsnorm.py#L225-L232)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-03ac31d08958"></a>等待上游 | enable_pdl | 该函数此侧未另见显式 copy/store 等访问 | cute.arch.mbarrier_init(mbar_ptr, 1)（L294） | [L251](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/rmsnorm.py#L251) |
| <a id="pdl-window-f474a549f978"></a>允许后续 grid 提前发起 | enable_pdl | cute.copy(copy_atom_store, tXrO, tXgO, pred=tXpX)（L411） | 该函数此侧未另见显式 copy/store 等访问 | [L414](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/rmsnorm.py#L414) |

**QKRMSNormKernel.kernel**　原函数 510–676 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/rmsnorm.py#L501-L507)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-51ae362a1473"></a>等待上游 | enable_pdl | 该函数此侧未另见显式 copy/store 等访问 | cute.copy(copy_atom_async, tXgX, tXsX, pred=tXpX)（L632） | [L527](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/rmsnorm.py#L527) |
| <a id="pdl-window-fd1e2dfd27a0"></a>允许后续 grid 提前发起 | enable_pdl | cute.copy(copy_atom_store, tXrO, tXgO, pred=tXpX)（L672） | 该函数此侧未另见显式 copy/store 等访问 | [L676](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/rmsnorm.py#L676) |

**RMSNormQuantKernel.kernel**　原函数 788–1095 行。同类可定位的宿主 launch 参数为 use_pdl=enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/rmsnorm.py#L778-L785)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-e6cb96ba1533"></a>等待上游 | enable_pdl | 该函数此侧未另见显式 copy/store 等访问 | cute.arch.mbarrier_init(mbar_ptr, 1)（L853） | [L805](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/rmsnorm.py#L805) |
| <a id="pdl-window-44d5ffe661ad"></a>允许后续 grid 提前发起 | enable_pdl | tYrY_f32.store(y)（L956） | 该函数此侧未另见显式 copy/store 等访问 | [L1095](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/norm/kernels/rmsnorm.py#L1095) |

</details>

<details>
<summary>flashinfer/quantization/kernels/mxfp4_quantize.py</summary>

**MXFP4QuantizeLinearKernel.kernel**　原函数 215–363 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp4_quantize.py#L205-L212)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-52e7360e1db2"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | mScales[sf_offset] = ue.to(Uint8)（L309） | [L237](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp4_quantize.py#L237) |
| <a id="pdl-window-bcec6abb5899"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.enable_pdl) | mScales[sf_offset] = scale_ue8m0（L349） | 该函数此侧未另见显式 copy/store 等访问 | [L363](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp4_quantize.py#L363) |

**MXFP4QuantizeSwizzledKernel.kernel**　原函数 461–782 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp4_quantize.py#L451-L458)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-01128f785eac"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | mScales[sf_offset] = Uint8(0)（L516） | [L480](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp4_quantize.py#L480) |
| <a id="pdl-window-55109815e570"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.enable_pdl) | mScales[sf_offset] = Uint8(0)（L774） | 该函数此侧未另见显式 copy/store 等访问 | [L782](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp4_quantize.py#L782) |

</details>

<details>
<summary>flashinfer/quantization/kernels/mxfp8_quantize.py</summary>

**MXFP8QuantizeLinearKernel.kernel**　原函数 221–330 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp8_quantize.py#L211-L218)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-9fc9f40576b2"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | mScales[sf_idx] = scale_ue8m0（L324） | [L233](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp8_quantize.py#L233) |
| <a id="pdl-window-31a85489232b"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.enable_pdl) | mScales[sf_idx] = scale_ue8m0（L324） | 该函数此侧未另见显式 copy/store 等访问 | [L330](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp8_quantize.py#L330) |

**MXFP8QuantizeSwizzledKernel.kernel**　原函数 439–731 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp8_quantize.py#L429-L436)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-eccba1bb7ae1"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | mScales[sf_offset] = Uint8(0)（L488） | [L458](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp8_quantize.py#L458) |
| <a id="pdl-window-b66e31f7393f"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.enable_pdl) | mScales[sf_offset] = Uint8(0)（L722） | 该函数此侧未另见显式 copy/store 等访问 | [L731](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/mxfp8_quantize.py#L731) |

</details>

<details>
<summary>flashinfer/quantization/kernels/nvfp4_quantize.py</summary>

**NVFP4QuantizeLinearKernel.kernel**　原函数 208–288 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L198-L205)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-d613fd6c8ce9"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | mScales[sf_offset] = scale_fp8（L276） | [L228](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L228) |
| <a id="pdl-window-c502b2285dde"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.enable_pdl) | mScales[sf_offset] = scale_fp8（L276） | 该函数此侧未另见显式 copy/store 等访问 | [L288](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L288) |

**NVFP4QuantizeSwizzledKernel.kernel**　原函数 385–584 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L375-L382)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-4e659ca008c7"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | mScales[sf_offset] = Uint8(0)（L433） | [L405](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L405) |
| <a id="pdl-window-f02a5d747a64"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.enable_pdl) | mScales[sf_offset] = Uint8(0)（L575） | 该函数此侧未另见显式 copy/store 等访问 | [L584](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L584) |

**NVFP4QuantizePerTokenKernel.kernel**　原函数 702–796 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L690-L699)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-b1096836e951"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | mPerTokenScale[row_idx] = per_token_scale（L753） | [L715](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L715) |
| <a id="pdl-window-d98070a2947c"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.enable_pdl) | mScales[sf_offset] = Uint8(0)（L792） | 该函数此侧未另见显式 copy/store 等访问 | [L796](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L796) |

**NVFP4QuantizeTMAKernel.kernel**　原函数 1064–1322 行。同类可定位的宿主 launch 参数为 use_pdl=self.enable_pdl。 [宿主调用](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L1038-L1061)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-f76b13bf7f3a"></a>等待上游 | cutlass.const_expr(self.enable_pdl) | 该函数此侧未另见显式 copy/store 等访问 | cute.copy（完整操作数见 L1162）（L1162） | [L1087](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L1087) |
| <a id="pdl-window-ea448617b659"></a>允许后续 grid 提前发起 | cutlass.const_expr(self.enable_pdl) | mScales[sf_offset] = Uint8(0)（L1316） | 该函数此侧未另见显式 copy/store 等访问 | [L1322](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/kernels/nvfp4_quantize.py#L1322) |

</details>

<details>
<summary>quack/gemm_sm100.py</summary>

**GemmSm100.kernel**　原函数 852–1690 行。同类可定位的宿主 launch 参数为 use_pdl=self.use_pdl。 [宿主调用](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/gemm_sm100.py#L811-L847)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-60f8c3ea59d3"></a>等待上游 | warp_idx &gt;= self.ab_load_warp_id and warp_idx &lt; self.ab_load_warp_id + self.num_ab_load_warps ∧ const_expr(self.use_pdl) | 该函数此侧未另见显式 copy/store 等访问 | a_prefetch_pipeline.consumer_wait(a_prefetch_consumer_state)（L1156） | [L1046](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/gemm_sm100.py#L1046) |
| <a id="pdl-window-731c24c3be4d"></a>等待上游 | const_expr(self.is_persistent or self.gather_A) ∧ warp_idx == self.scheduler_warp_id ∧ const_expr(self.use_pdl) | a_prefetch_pipeline.consumer_release(a_prefetch_consumer_state)（L1171） | tApAIdx_m[0, m] = tAcAIdx[0, m] &lt; m_limit（L1314） | [L1267](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/gemm_sm100.py#L1267) |
| <a id="pdl-window-0b606d16792a"></a>等待上游 | warp_idx == self.epi_load_warp_id ∧ const_expr(self.use_pdl and has_epi_load) | a_prefetch_pipeline.producer_commit(a_prefetch_producer_state)（L1352） | epi_pipeline.producer_commit(epi_producer_state)（L1413） | [L1364](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/gemm_sm100.py#L1364) |
| <a id="pdl-window-bcb6d0a0634e"></a>允许后续 grid 提前发起 | warp_idx == self.mma_warp_id ∧ const_expr(self.use_pdl) | epi_pipeline.producer_commit(epi_producer_state)（L1413） | acc_pipeline.consumer_wait(acc_consumer_state)（L1614） | [L1551](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/gemm_sm100.py#L1551) |

</details>

<details>
<summary>quack/gemm_sm90.py</summary>

**GemmSm90.kernel**　原函数 527–954 行。同类可定位的宿主 launch 参数为 use_pdl=self.use_pdl。 [宿主调用](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/gemm_sm90.py#L496-L522)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-317aac90e92e"></a>等待上游 | warp_idx &gt;= self.ab_load_warp_id ∧ warp_idx &gt;= self.ab_load_warp_id and warp_idx &lt; self.ab_load_warp_id + self.num_ab_load_warps ∧ const_expr(self.use_pdl) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L659](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/gemm_sm90.py#L659) |
| <a id="pdl-window-d3b59ef9b66c"></a>允许后续 grid 提前发起 | warp_idx &lt; self.ab_load_warp_id ∧ const_expr(self.use_pdl) | 该函数此侧未另见显式 copy/store 等访问 | 该函数此侧未另见显式 copy/store 等访问 | [L949](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/gemm_sm90.py#L949) |

</details>

<details>
<summary>src/ffpa_attn/cute/_bwd_preprocess.py</summary>

**FFPAAttnBwdPreprocess.kernel**　原函数 228–364 行。同类可定位的宿主 launch 参数为 use_pdl=self.use_pdl。 [宿主调用](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_bwd_preprocess.py#L206-L225)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-9ba83862720e"></a>允许后续 grid 提前发起 | work_tile.is_valid_tile ∧ const_expr(self.use_pdl) | 该函数此侧未另见显式 copy/store 等访问 | tOrO.load()（L310） | [L308](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_bwd_preprocess.py#L308) |

</details>

<details>
<summary>src/ffpa_attn/cute/_dkdv_d384_sm90.py</summary>

**FFPAAttnBwdDKDVSm90SplitDD384.load**　原函数 952–1348 行。同类可定位的宿主 launch 参数为 use_pdl=self.use_pdl。 [宿主调用](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_dkdv_d384_sm90.py#L607-L662)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-3ac75441bc03"></a>等待上游 | while work_tile.is_valid_tile ∧ process_tile ∧ d_pass ∈ cutlass.range_constexpr(self.num_d_passes) ∧ q_head_offset ∈ cutlass.range(self.qhead_per_kvhead, unroll=1) ∧ const_expr(self.use_pdl) | pipeline_V.producer_commit(producer_state_V)（L1109） | pipeline_A.producer_commit(producer_state_A)（L1163） | [L1138](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_dkdv_d384_sm90.py#L1138) |

</details>

<details>
<summary>src/ffpa_attn/cute/_dkdv_d512_sm90.py</summary>

**FFPAAttnBwdDKDVSm90SplitD.load**　原函数 724–980 行。同类可定位的宿主 launch 参数为 use_pdl=self.use_pdl。 [宿主调用](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_dkdv_d512_sm90.py#L451-L488)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-9d1a5ffad9df"></a>等待上游 | while work_tile.is_valid_tile ∧ process_tile ∧ d_pass ∈ cutlass.range_constexpr(self.num_d_passes) ∧ q_head_offset ∈ cutlass.range(self.qhead_per_kvhead, unroll=1) ∧ const_expr(self.use_pdl) | pipeline_V.producer_commit(producer_state_V)（L822） | pipeline_A.producer_commit(producer_state_A)（L883） | [L847](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_dkdv_d512_sm90.py#L847) |

</details>

<details>
<summary>src/ffpa_attn/cute/_dq_d384_sm90.py</summary>

**FFPAAttnBwdDQSm90SplitDD384.load**　原函数 856–1172 行。同类可定位的宿主 launch 参数为 use_pdl=self.use_pdl。 [宿主调用](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_dq_d384_sm90.py#L538-L585)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-ddfab34f0246"></a>等待上游 | while work_tile.is_valid_tile ∧ const_expr(self.use_pdl) | 该函数此侧未另见显式 copy/store 等访问 | pipeline_QdO.producer_commit(producer_state_QdO)（L973） | [L944](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_dq_d384_sm90.py#L944) |

</details>

<details>
<summary>src/ffpa_attn/cute/_dq_d512_sm90.py</summary>

**FFPAAttnBwdDQSm90SplitD.load**　原函数 740–998 行。同类可定位的宿主 launch 参数为 use_pdl=self.use_pdl。 [宿主调用](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_dq_d512_sm90.py#L463-L500)

| 设备动作 | 生效条件 | 文本位置之前最近的访问 | 文本位置之后最近的访问 | 该调用 |
|---|---|---|---|---|
| <a id="pdl-window-1590c5c0d938"></a>等待上游 | while work_tile.is_valid_tile ∧ const_expr(self.use_pdl) | 该函数此侧未另见显式 copy/store 等访问 | pipeline_QdO.producer_commit(producer_state_QdO)（L855） | [L810](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_dq_d512_sm90.py#L810) |

</details>

<a id="old-condition-a3f52cb2e922"></a>

### producer 与 consumer 各自何时推进 index 和 phase？

producer acquire 等旧槽空，写数据或登记异步传输，再 commit。consumer wait 等这一轮数据可用，读取后 release。PipelineState 的 index 绕环时 phase 翻转，以区别同槽新旧数据；try_acquire/try_wait 返回的 token 只对应被查询的状态。mbarrier 数组按 stage 分开，transaction bytes 与线程到达数分开核。 示意 MbarrierArray 设四级、每 stage 期望 1024 B。把该值当 arrive 的线程数会导致等待条件错误。

[教程原段 5–98](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-pipeline-patterns.md?plain=1#L5-L98) · [固定实现中的 def advance](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/CuTeDSL/cutlass/pipeline/helpers.py#L824-L831)

<a id="old-condition-3f57637437db"></a>

### NamedBarrier、CooperativeGroup 与 PipelineOrder 怎样配对？

NamedBarrier 按 ID 和参与线程数等待具名组。CooperativeGroup 的 Agent 和 size 对应线程/CTA/cluster 的参与单位；PipelineOp 区分普通异步线程、TMA、UMMA 等生产/消费协议。PipelineOrder 让 ping-pong 两个消费组依次 wait/arrive。初始化共享 barrier 后，对 CTA 或 cluster 使用相应范围的同步，再交给其他参与者。 原例取 named barrier ID 1、num_threads=128，旧接口中的 ID 0–15 还要避开被库占用的 ID。

[教程原段 103–280](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-pipeline-patterns.md?plain=1#L103-L280) · [固定实现中的 class NamedBarrier](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/CuTeDSL/cutlass/pipeline/helpers.py#L542-L549)

<a id="old-condition-28753e942e40"></a>

### 不同 Pipeline 类如何决定谁发出完成信号？

SM90 PipelineTmaAsync 由 TMA 的 transaction 完成更新 full barrier，producer_commit 可为空，消费者 release 归还空槽。Blackwell TmaUmma 是 TMA→UMMA，AsyncUmma 是异步线程→UMMA，UmmaAsync 是 UMMA→异步线程；2CTA 还要检查 leader/multicast。CpAsync 另核其拷贝组，ClcFetchAsync 等调度响应，TmaMultiConsumersAsync 的 release 要区分 op_type。S2G 的 TmaStore 以 bulk store 组跟踪，不能用 load barrier 替代。

[教程原段 158–227](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-pipeline-patterns.md?plain=1#L158-L227) · [固定实现中的 PipelineTmaMultiConsumersAsync](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/CuTeDSL/cutlass/pipeline/sm100.py#L1002-L1009)

<a id="old-condition-8658097ce6b8"></a>

### prefetch_stages=3 的短循环如何理解？

按允许的迭代先填充、稳态一进一出、最后排空。若总迭代少于预取深度，只能对有效迭代预取；缓冲区容量和 consumer 归还仍需代码保证。SM90+ 与实验性限制属于该旧版循环变换的声明，需核当前前端版本。

[教程原段 236–246](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-pipeline-patterns.md?plain=1#L236-L246) · [固定实现中的 prefetch_stages](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/pythonDSL/cute_dsl_general/dsl_control_flow.rst#L87-L94)

<a id="old-condition-2469fd96675c"></a>

### 何时需要参与 mask，何时需要整个 CTA 或 cluster？

thread/block/grid 索引给本层坐标。sync_warp、ballot/redux 对参与的同 warp lane 生效，ballot 返回各 predicate 的位图；make_warp_uniform 向编译器传达一致性，不把不同值做归约。elect_one 只选发起者。sync_threads 的范围为 CTA，cluster barrier 有 arrive/wait 或 relaxed 变体；参与者和内存可见性依具体形式。redux 的整型 add 等与浮点 fmax/fmin 要分别核目标支持。 三维索引按 (x,y,z) 读取，lane_idx 位于 0…31；block_idx、warp_idx 与 lane_idx 属不同层次。

[教程原段 14–153](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/nvidia-cutedsl-arch-primitives.md?plain=1#L14-L153) · [固定实现中的 vote_ballot_sync](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/CuTeDSL/cutlass/cute/arch/nvvm_wrappers.py#L1000-L1007)

<a id="old-condition-fc4fa39dc29a"></a>

### 原子、缓存策略与拷贝完成各说明什么？

静态示例取 1024 个 float，动态共享大小由 launch 给定并按地址对齐分片。atomic_add/cas 返回更新前的值；sem 与 scope 决定序和参与范围，ld 的 cache qualifier 不建立跨线程依赖。cp.async commit_group 只成组，wait_group(0) 等本发起者先前的组。warpgroup reg alloc/dealloc 是角色的寄存器配额，cvt_i8_bf16 等转换与 rcp_approx 的精度各有自己的合同。 旧片段写出 alloc(128)、dealloc(64) 与 increase(255)/decrease(32)；PTX setmaxnreg 的立即数要求在 24…256 且为 8 的倍数，255 不能作为合法指令立即数，不能把此行当成已通过汇编。

[教程原段 163–301](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/nvidia-cutedsl-arch-primitives.md?plain=1#L163-L301) · [固定实现中的 warpgroup_reg_alloc](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/python/CuTeDSL/cutlass/cute/arch/nvvm_wrappers.py#L1209-L1216)

<a id="old-condition-e16a474f3b8d"></a>

### 旧索引的 CLC 能否用在 SM90？

固定的 Blackwell CLC 允许取消尚未启动的 CTA/cluster，把响应写到 shared 后按 barrier 完成再检查状态；这项能力不能从已有 SM90 cluster/DSMEM 推出。SM100 还提供 TMEM、tcgen05 与 2CTA，MN_SW128_32B 表示 128 B swizzle 和 32 B 基础单位。应按具体目标选择，不同 Blackwell 架构不共用全部指令。

[教程原段 308–357](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/nvidia-cutedsl-arch-primitives.md?plain=1#L308-L357) · [固定实现中的 clusterlaunchcontrol](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/sm100_tile_scheduler.hpp#L398-L405)

<a id="arch-case-e8a6ad07dbdd"></a>

### PDL 中前驱会不会在设备上替宿主启动 softmax？

宿主预先按同一 stream 的 PDL 配置提交两 kernel，主 grid 发 launch-completion 信号，后继在读取受依赖数据前等待。原伪码 cute.cluster_launch(softmax, …) 不能证明 device child launch；“Blackwell only”也与可用的 Hopper 程序依赖启动不符。是否省时需要两次实际 launch 和关键路径测量。

[旧章 programmatic-dependent-launch L11–27](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/programmatic-dependent-launch.md?plain=1#L11-L27) · [固定源码 programmatic_dependent_launch.py L190](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/dsl_tutorials/programmatic_dependent_launch.py#L190-L198)

<a id="arch-case-26bf0174726c"></a>

### 分成 load、MMA、epilogue 三类 warp 是否一定完全重叠？

独立角色用 full/empty phase 交换输入及 accumulator；leader 未提交或读方未释放就不能前推。旧例有 16 warp、512 线程及 TMA=32、MMA=256、epilogue=128 的配额说法；寄存器重新分配是特定架构指令及 warpgroup 协议，256 不能当逐线程可独占的通用上限。Hopper 也可有多角色；Mamba2 SSD 的多条流增加 barrier、寄存器与驻留成本。

[旧章 three-role-warp-specialization L8–38](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/three-role-warp-specialization.md?plain=1#L8-L38) · [旧章 warp-specialization L5–225](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/warp-specialization.md?plain=1#L5-L225) · [旧章 mamba2-ssd-warp-specialization L19–30](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/hands-on/mamba2-ssd-warp-specialization.md?plain=1#L19-L30) · [固定源码 sm100_gemm_tma_warpspecialized.hpp L232](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp#L232-L240)

<a id="sm120-source-fa-vendor"></a>

## 移植旧 flash_attn.cute 时哪些导入阻断了编译？

在该 4.4.2 集群，依次缺 ampere_helpers、get_smem_capacity_in_bytes、PipelineUserType 的 utils 导出，再遇私有 _PipelineOp，而该版本在原位置用 PipelineOp。项目在三个 shim 后停止；后续需多少改动并未测出。旧 checkout 有 15 个 Python 文件，后来的示例还引入 quack/helpers 等依赖；两处行数 3186 与 2908 的计数范围不明。先核确切修订和 wheel 的 Python/Torch/CUDA 组合，或共同固定 CUTLASS 与 FA 并试导入及编译；单一 pip 镜像当时无匹配包只说明该环境。

[cute-442-vendor-flash-attn-pitfalls](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/cute-442-vendor-flash-attn-pitfalls.md?plain=1#L5-L81) · [sm120-fused-fa-epilogue-nvfp4-bf16-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L90-L140)

<a id="sm120-source-dsl-annotations"></a>

## 4.4.2 的 SharedStorage 如何进入 kernel 作用域？

该例的 @cute.struct 依赖真实 MemRange 类型注解，延迟字符串注解导致类定义时拒绝。使用在函数执行时建立的 struct 工厂，保留 MemRange 的长度和 Align，随后经词法作用域/实例字段供设备 kernel 引用；直接把 struct 类作为 Constexpr 实参仍在动态 SSA 转换处失败。此观察限定原 4.4.2、driver 580.105.08、SM120 路径。

[sm120-tma-warp-spec-pitfalls](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-tma-warp-spec-pitfalls.md?plain=1#L3-L192) · [sm120-fused-fa-epilogue-nvfp4-bf16-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L76-L82)

<a id="sm120-source-dsl-staticargs"></a>

## 4.4.2 的 tile 除数和编译后实参怎样区分？

原 cute.ceil_div(padded_M, Int32(N)) 在 derefine 合法化失败；静态 tile 大小给 Python 整数，动态 M 继续传动态值。另一个错误是把 11 个编译输入全带入只收 8 个动态输入的 warm callable。原 launcher 中三项 Constexpr 已固化；调用编译产物时传 tensor/动态 Int32，并在新库版本重验。

[sm120-tma-warp-spec-pitfalls](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-tma-warp-spec-pitfalls.md?plain=1#L112-L192) · [sm120-fused-fa-epilogue-nvfp4-bf16-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L76-L82)

<a id="sm120-source-fa-plan"></a>

## 将量化移进 attention epilogue 还需要验证哪些条件？

原方案保留主循环，从 FP32 acc_O 得到 BF16，再加载 gate、逐组取 amax、打包 e2m1 并写 scale。计划在 sV 死亡后复用空间放 32 KB sGate；宣称活跃峰值 64 KB 须用真实生命周期、对齐及 per-block 限额验证。约 130/200 µs、9–14× 都是估算。独立 non-warp-spec 方案假定 16 warp 共享一个 pipeline，或各用自己的 barrier storage。group 大小按线程解释；是否能到齐须用实际 producer、consumer、phase 与 expect_tx 字节核对。另一 GDN 实验中的单 pipeline 全员方案发生挂起，不能作为本算子的运行结果。

[sm120-fused-fa-epilogue-nvfp4-bf16-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L127-L213)

<a id="project-reading-8d8c47cd53de0"></a>

## 2CTA epilogue 什么时候把 warp 分组从 4×1 改为 2×2？

这个推导同时检查 cta_m==64 与 use_2cta_instrs 为真；该分支选 warp_m=2、warp_n=2，tile_m=min(cta_m,64)。其余分支默认 4×1。只知道启用了 2CTA 不能省掉 cta_m 条件。

[compute_epilogue_tile_shape_analysis.md L103](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/docs/compute_epilogue_tile_shape_analysis.md?plain=1#L103-L317)

<a id="project-reading-16d4a26bce20e"></a>

## cutez.compile 怎样生成候选、辨别缓存并决定返回值？

普通 __call__ 对象按原构造参数与 config 重建候选；decorated host function 将 tile/cluster 等编译参数放进实际 kwargs，按签名解析 key。缓存命中选中既有配置，未命中才编译候选，在适配后的真实 runtime args 上比较。磁盘持久化另查 cache_path 以及所有候选的 pre_hook 均为空；不能把旧计划中的预期 pytest 失败、FakeCute 或 True 返回当 GPU 成功。以同修订 cutez/compiler.py 的 _compile_target_and_kwargs、_persistent_cache_enabled 与 compile 实际控制为准。

[2026-05-06-cutez-autotune.md L5](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/docs/superpowers/plans/2026-05-06-cutez-autotune.md?plain=1#L5-L900) · [2026-05-06-cutez-persistent-best-config-cache.md L17](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/docs/superpowers/plans/2026-05-06-cutez-persistent-best-config-cache.md?plain=1#L17-L396) · [2026-05-06-dense-gemm-7min-host-function-autotune.md L7](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/docs/superpowers/plans/2026-05-06-dense-gemm-7min-host-function-autotune.md?plain=1#L7-L168) · [2026-05-06-cutez-autotune-design.md L5](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/docs/superpowers/specs/2026-05-06-cutez-autotune-design.md?plain=1#L5-L337) · [2026-05-06-dense-gemm-7min-host-function-autotune-design.md L85](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/docs/superpowers/specs/2026-05-06-dense-gemm-7min-host-function-autotune-design.md?plain=1#L85-L240) · [固定实现](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/cutez/compiler.py#L155-L160)

<a id="decide-operations"></a>

## 数据传给谁，何时发生可见的效果

先认出操作的真实接收者和作用域，再核对出现非缺省实参、地址空间或控制路径的调用。声明、提交和完成分别使用各自的返回值或事件。

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-2d1f4769b6d8"></a><code>NamedBarrierBwd.PEmpty</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-8c7cb59d3eee"></a><code>NamedBarrierBwd.dSLocal</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-3764d6b672f5"></a><code>NamedBarrierFwd.Epilogue</code> | <code>原函数入口 → 原函数入口</code> |

固定源码示例。[named_barrier.py L38-L39](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/utils/named_barrier.py#L38-L39) · [named_barrier.py L40-L41](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/utils/named_barrier.py#L40-L41)
