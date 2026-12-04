# E50002　BF16/FP16 与逐 token/head FP8 FMHA 的可见输出

BF16/FP16 的 paged FMHA 由页表、实际 KV 长度和 cu_seqlens_q 取有效位置；按 Q/KV 头映射、causal 与窗口计算 logits。用自然指数做稳定归一。若给逐头 sink，把它的 exp 加到分母，sink 没有相应 V。用自然 logsumexp 除以 ln2 得 log2 LSE，给了 LSE 缓冲即写入；return_lse=True 返回 (out,lse)，False 只返回 out。若 lse=None，True 返回 (out,None)，False 仍返回 out。这个参考入口要求传入可写 out。

适用条件为 CUDA C++，历史 SM103 合同与 CPU 人工参考；分页、causal、KV scale，逐项区别。

[检验 sink、缓冲区与返回](../../examples/operators/fmha_contract.py)

<a id="contract"></a>

## 输入和验证

一条 query、一个 head、两个可见零分数 key、V=(2,6)、scale=1，无 sink 时两种输出均为 4，FP32 LSE=1。加入一个零分数 sink 后分母为 3，BF16 out=2.671875、FP16 out=2.666015625，FP32 LSE=1.5849624872207642。这两条入口各自的默认容差为 atol=0.01、rtol=0.05，允许不匹配比例 0。

逐 token/head 的 FP8 KV 在输入归一化时固定 causal=True、window_left=−1、sinks=None、lse=None。公开签名虽有 causal、window_size 和 sinks 参数，这条参考路径忽略传入的这三项；公共 helper 的 LSE 换底分支在这个调用中不可达。Q/out 是 BF16，K/V payload 是 E4M3，K/V 各按 token 与 KV head 取 scale，Q 的尺度为 1。按至多 32 把 key 一组，FP32 QK 乘 softmax scale 和 K scale。在各组的稳定最大值下，用未舍入的 exp 权重累加分母，将「未归一权重 × V scale」先舍到 BF16，再与 V payload 做 PV。最大值更新时同时修正已累加的分子分母。只原位写 out，返回 None，对外无 LSE。以上两个零分数、单位 scale 得 out=4。此入口对 out 允许不匹配比例 0.001 且相对 L2≤0.01，逐点 atol=0.01、rtol=0.05。

<a id="fp8-visible-output"></a>

## 区别三条调用的观察对象

BF16/FP16 可用调用前填 NaN 的 out、LSE 接收缓冲。分别切 return_lse，再检查缓冲被改写和 Python 返回对象。可观察的四种组合取决于两件事：是否提供缓冲决定能否写出 LSE，return_lse 决定返回单个对象或二元组。逐 token/head FP8 只提供 out，修改第二个 token 的 V scale 只应改变相应 PV 贡献，归一化分母保持原值。人工例只将第二个 V scale 从 1 改为 2，BF16 out 从 4 变为 7。另将两把 key 的分数改为 (0,−0.5)，两侧单位 scale，正确 out 为 3.5。第二权重 0.60653067 进入分母，0.60546875 进入 PV。若提前舍入分母或延迟 PV 舍入，都得到 3.515625。对每个 head 分别改变尺度还能检出错误广播。[在主机复算](../../examples/operators/README.md)

## 相关条目

[paged KV、latent cache 和有效 token](E50003-paged-kv-and-latent-cache.md) · [attention 后端选择和 split-KV 合并](E50008-attention-backends-and-split-kv.md) · [L20D 多 launch 的五窗中位](../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/E40002-l20d-capture-medians.md)
