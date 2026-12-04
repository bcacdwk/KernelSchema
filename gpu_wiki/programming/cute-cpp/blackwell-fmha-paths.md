# Blackwell FMHA · 选 context、生成或反向路径

先决定本次 query 的角色、KV 页大小与 head dimension，再决定搬运方式。以下是 CUTLASS 的例 77；历史 L20D 的 task 名与这一独立示例的 ABI 和输入不能互相代替。

<a id="forward"></a>

## Context 与 generation 的 tile

Context 把 M 当作 query 序列维，取 M=256、N=128，靠 TMA 载入。generation 将 M 改作 query 分组维，tile M=128，实际组数最多 32，N（KV 长度块）可取 64/128/256，改用 cp.async 以适配不规则读取。总体前向介绍列 head_dim 32、64、128 及 FP8/FP16/BF16；4.1.0 勘误单独限定 fmha_gen 的 head_dim=128。给 head_dim=64 的 context 与同宽 generation 应先查不同入口。每 CTA 分得两个 tile，在矩阵乘与 softmax 阶段交替工作。 [定版文档第 3–18 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/README.md?plain=1#L3-L18) [定版文档第 64–72 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/README.md?plain=1#L64-L72)

<a id="varlen"></a>

## 可变长度与融合时验哪一块内存

这版要求首个输出 batch 前留一块有效但未消费的 padding；输入 tensor 不需同样 padding，但须排除 NaN/Inf，并按 problem_shape 设置 total_length。只测试全满序列会错过这个输出边界。若分数变换只依赖逻辑坐标和第一次 GEMM 的 accumulator，可从 apply_mask 进入。变换若需要额外读取 global 数据，则要修改 mainloop collective 并安排加载与完成。 [定版文档第 9–23 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/README.md?plain=1#L9-L23) [定版文档第 66–72 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/README.md?plain=1#L66-L72)

<a id="backward"></a>

## 反向为什么不能只计一个 kernel

常规反向列 head_dim 64/128、FP8/FP16/BF16，query/KV 序列分块皆为 128，以 TMA 读入并支持 causal mask。分开辨认预先从 O/dO 得到行归约的 FmhaKernelBwdSumOdO、主 Sm100FmhaBwdKernelTmaWarpSpecialized、最后将 FP32 dQ 转成目标精度的 FmhaKernelBwdConvert。要计完整反向，对同一请求求三段相应时间。MLA 反向的例子另外显式给 d=192、d_vo=128。 [定版文档第 25–44 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/README.md?plain=1#L25-L44)

<a id="mla"></a>

## 64-token 页和 128-token 页可用同一 MLA 数据路径吗

权重吸收的推理例使用 latent 维 512、RoPE 维 64 和双 SM 矩阵运算。无分页或页大小 128 时可考虑 TMA；cp.async 路径允许不超过 128 的 2 的幂页大小。因此 64 可走后一条，96 不满足该页大小合同。支持 FP16/BF16/FP8 输入输出，分页时可变长度。旧描述同时提到免 softmax 的 B2B 基准，4.1.0 变更说明已关闭该模式；4.4.0 的变更列 SM103 支持。这些是例程的版本说明，当前请求仍须实际验输出。 [定版文档第 46–72 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/README.md?plain=1#L46-L72)

[返回Blackwell FMHA 专题](layout-and-pipelines.md#atom) · [GPU Wiki 目录](../../README.md)

<a id="old-condition-5896fead3559"></a>

### QK 和 PV 的 K 维及 P 的地址空间各是什么？

QK 的 (M,N,K)=(SeqQ,SeqK,HeadDim)，PV 改为 (SeqQ,HeadDimV,SeqK)。示例按 select<0,2,1> 改 tile 视图。所述 shared union 让 K/V 在不重叠的存活区间复用，而 Q 单独分配。Hopper RS 的 P 在寄存器、V 在 SMEM；SM100 TS 从 TMEM 读 P、从 SMEM 读 V。旧图的 S0/S1/O0/O1 各 128 列属于一个布局，S 与降精度 P 只有在完成 softmax 后才可复用。

[教程原段 3–321](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-fmha-mla.md?plain=1#L3-L321) · [固定实现中的 TileShapePV](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp#L86-L93)

<a id="old-condition-d9b0e64a55a4"></a>

### SM100 ping-pong 中是谁生产下一片 S？

MMA warp 交替生产 S0/S1，两组 softmax 并行，correction、load、epilogue 各自等待相应 pipeline。该旧实现按 Q/KV、S0/S1、correction 与 epilogue 分六条依赖，FP8 的 KV 用 4 级，FP16/BF16 用 3 级。Hopper 示例以 Q 两级/KV 五级 TMA 和 consumer 的 warpgroup fence/commit/wait 协调。角色寄存器预算、级数均随实例。

[教程原段 94–326](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-fmha-mla.md?plain=1#L94-L326) · [固定实现中的 Softmax0](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/kernel/sm100_fmha_fwd_kernel_tma_warpspecialized.hpp#L52-L59)

<a id="old-condition-35c45cac1ff0"></a>

### 分块 online softmax 更新新最大值后为何还要修正 O？

取 m′=max(m,max(S))，把先前的分母和未归一化输出均乘 exp(m−m′)，再加入新分块的 exp(S−m′) 与 V 贡献；末尾 O/row_sum。在使用未缩放分数时，指数要包括 softmax scale，exp2 参数再乘 log2(e)，LSE=log(row_sum)+scale·row_max。源码对 −∞ 的最大值作保护以免相减成 NaN；对全屏蔽行仍须按具体输出约定处理。SM100 correction warp 可从 TMEM 中的旧/新 max 接手 O 的缩放。

[教程原段 138–186](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-fmha-mla.md?plain=1#L138-L186) · [固定实现中的 row_max_safe](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp#L604-L611)

<a id="old-condition-d2293675098f"></a>

### causal mask 与 GQA 的零 stride 分别作用在哪个轴？

对只含合法 K 的完整 tile 可跳过逐元素 mask，边缘 tile 仍应屏蔽。Q 位于开头时常以 0 为相对起点，位于缓存末端须加 seqK−seqQ 偏移；不能混用。MHA 的 KV 每头独立，MQA 的 KV 头 stride=0，GQA 在同组内 stride=0 而组间的 KV stride 非零，顺序必须和 head mapping 一致。

[教程原段 192–232](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-fmha-mla.md?plain=1#L192-L232) · [固定实现中的 kIsQBegin](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/collective/fmha_fusion.hpp#L188-L195)

<a id="old-condition-a12c8ee695d6"></a>

### Example 77 的 MLA 页面与变长序列如何寻址？

旧例 latent=512、RoPE=64、H tile=128，用 CTA pair。其分页 TMA 例 page=128，另有 cp.async 的 2 的幂且≤128 路径；反向 d=192、d_vo=128 来自另一实现。VariableLength 的 max_length 用于调度上界，样本 i 的真实长度是 cu[i+1]−cu[i]，写出起点加 cu[i]。当批内长度不同时，以 max_length 替代该差值会读/写到别的样本。

[教程原段 236–268](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-fmha-mla.md?plain=1#L236-L268) · [固定实现中的 Allocator2Sm](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/kernel/sm100_fmha_mla_tma_warpspecialized.hpp#L92-L99)

<a id="old-condition-3f41fc18f20d"></a>

### FP8 的 Q/K/V 缩放应加在哪一步？

所选实例可取 FP32 或 FP16 QK accumulator。以 scale_q·scale_k/√D 乘 logits，scale_v 在 V 路径，inv_scale_o 用于目标输出量化。SM100 有 F8F6F4 的 SS/TS 形式，混合输入 decode 必须按其 Q/K/V 的实际类型和 scale 解码；仅指定输出 dtype 不能确定这些槽。

[教程原段 276–283](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-fmha-mla.md?plain=1#L276-L283) · [固定实现中的 scale_q](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/collective/sm100_fmha_fwd_mainloop_tma_warpspecialized.hpp#L192-L199)

<a id="old-condition-1dfa021debd0"></a>

### 分片 KV 的 GQA 如何跨 CTA 归并数值？

Example 93 按同一 KV head 的多个 split 分给 cluster 的 CTA，旧例七个 warp 分 DMA_Q、DMA_KV、MMA 和四个 epilogue。各 CTA 计算局部最大值、指数和、加权 V。跨 CTA 先取全局最大值，再重标各局部和与分子并归并，最后才除。sink、sliding window 和精度各自决定有效 token 与输入。

[教程原段 339–358](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-fmha-mla.md?plain=1#L339-L358) · [固定实现中的 fmax](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/93_blackwell_low_latency_gqa/tgv_gqa.cuh#L195-L202)

<a id="old-condition-95a7675f4f7a"></a>

### 反向五个 GEMM 和独立的前后处理各求什么？

预处理求 D_i=Σ_j O_ij·dO_ij。主核重算 QK 分数，计算由 dO、V 得到的 dP，以 dS=P·(dP−D) 再求 dQ、dK、dV，共五个矩阵乘；源码可按转置存储各中间结果。收尾将部分 dQ 的 FP32 表示转换为目标输出。TMEM 的 dK/dV 等区间需按存活期和 warp role 看；77 的 forward/MLA/backward 与 88 的 Hopper WGMMA 文件清单只作各自版本索引。 旧图中 warp 0–3 负责 reduce、4–11 compute、12 MMA、13 load、14–15 空闲以供寄存器分配。具体模板变化后不可照抄。

[教程原段 367–432](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-fmha-mla.md?plain=1#L367-L432) · [固定实现中的 TmemAllocation](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/77_blackwell_fmha/kernel/sm100_fmha_bwd_kernel_tma_warpspecialized.hpp#L69-L76)

<a id="arch-case-d5e8c59a20a0"></a>

### MLA 缓存的“每 token 大小”和单层向量长度怎样换算？

缓存 latent KV 与 RoPE 分量，按模型权重投影或吸收权重后做 QK、online softmax、PV。按每层的维数、dtype、scale 和层数算全模型字节，不能直接比较全模型 70 KB/token 与某层 512 个元素。旧文给全模型 327–516→70 KB（按所给有效数字约 4.67–7.37 倍）、页 64；H800 dense decode 的约 3000 GB/s 与 660 TFLOP/s 属不同瓶颈窗口。量化对元数据和精度也有影响。 另一独立 sparse token 格式为 512 B FP8 latent、16 B（四个 FP32 scales）、128 B BF16 RoPE，共 656 B；64 token 为 41,984 B。这是该模型/实现的一页，不是前述全模型每 token 的 70 KB。

[旧章 mla-decode L22–34](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/mla-decode.md?plain=1#L22-L34) · [旧章 flashmla L5–168](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/flashmla.md?plain=1#L5-L168) · [固定源码 splitkv_mla.cuh L13](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/sm90/decode/dense/splitkv_mla.cuh#L13-L21)

<a id="arch-case-dbc17f226880"></a>

### 稀疏 MLA 的 gather4 可以把任意不连续字节拼成一个 tile 吗？

索引器先按 query 与候选 KV 生成分值并选 token/page，输出索引与无效位置要处理。SM100 gather4 形式一次取四个受 tensor-map/坐标约束的位置，SMEM 连续放置，Q 可经 UTCCP 到 TMEM，再用对应 QK 与 PV 运算。E8M0 是仅指数的 scale，转成目标表示后再还原数据。两个独立 GEMM 不会因“dual”字样自动合成一条任意矩阵乘。旧章对 B200 未充分优化的说明不提供计时。 旧 Lightning Indexer 图给 64 个 head、d=128、top-k=2048、page=64；656 B=512+16+128。入选单位是 token 还是 block 要以表索引和实际 gather 坐标解释。

[旧章 tma-gather-sparse-decode L3–106](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/tma-gather-sparse-decode.md?plain=1#L3-L106) · [旧章 flashmla L91–117](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/flashmla.md?plain=1#L91-L117) · [旧章 sparse-mla L5–95](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/sparse-mla.md?plain=1#L5-L95) · [固定源码 kernel.cuh L599](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/sm100/decode/head64/kernel.cuh#L599-L607)

<a id="arch-case-b39873d407bd"></a>

### 两个 128-token Q tile 的 ping-pong 怎样保护 softmax 的状态？

一组 tile 执行 QK/PV 时另一组更新 m、l、O，workspace/TMEM 分片和 phase 必须分别属于相应 query。只有按同一尺度保持数学等价时才可跳过 rescale。2CTA backward 的梯度归并和 forward 为不同路径。旧 FA4 的 B200 记录 1605 TFLOP/s、约 71% MMA 利用率，另有编译 20–30× 的说法；FlashMLA prefill 则给 forward 1460 / backward 1000 TFLOP/s。三种测量窗口不能互代，未随段提供原报告。 旧伪码 abs(lse_new−lse_old)>2 才 rescale；若略去一个非零的尺度修正，该式不是无条件恒等。2CTA 反向图分别示意 dK 与 dV，dV 要用 softmax 概率 P 而非未经 softmax 的 score；另核 dQ 汇总与数值误差。

[旧章 flash-attention-4 L5–146](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/flash-attention-4.md?plain=1#L5-L146) · [旧章 flashmla L122–133](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/flashmla.md?plain=1#L122-L133) · [旧章 ping-pong-scheduling L5–48](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/ping-pong-scheduling.md?plain=1#L5-L48) · [固定源码 flash_fwd_sm100.py L40](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_fwd_sm100.py#L40-L48)

<a id="arch-case-8e5b01d000b0"></a>

### 软件 exp2 如何将负载移出 SFU，又怎样检查误差？

取近整数 n，把 x 拆成 n+r，在受限 r 区间用 FMA 多项式近似 2^r，再用指数位/ldexp 还原 2^n；自然指数先换成 log2(e) 尺度。验证输入范围、负数舍入、subnormal、溢出、NaN 和 softmax 输出容差。FMA 单元、SFU 与 MMA 可用吞吐及依赖延迟不同，B200 的选择不能直接套 B300。旧文“约 4×”指指数路径及所选配置；另一处给 FA4 相对 cuDNN 1.1–1.3×，分母不同。4 个依赖 FMA 的约 16 cycles 与 EX2 约 20 cycles 是旧估计。

[旧章 flash-attention-4 L48–73](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/flash-attention-4.md?plain=1#L48-L73) · [旧章 software-exp L5–213](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/software-exp.md?plain=1#L5-L213) · [固定源码 flash_fwd_sm100.py L73](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_fwd_sm100.py#L73-L81)

<a id="arch-case-9497056a5177"></a>

### NSA 三条注意力路径为什么不能与任意 top-k MLA 互换？

压缩 token 提供全局粗粒度上下文和选择信号，选块路径访问少数原 KV block，滑动窗保留局部邻域，再按配置融合。GQA 可让共享 KV 的 Q 头用同一批块，减少重复加载。索引粒度、块边缘和训练反向决定能否省实际访存。旧章对 64K 的 FA2 对照给 forward 9×、backward 6×、decode 11.6×，原文没有给本段的原模型测量包。 作者明确将这组 64K 数写作 H100、BF16 与 FlashAttention-2 对照；训练前后向与自回归解码需分别报告。其部署到其他模型的说法在该段无独立一手凭据。

[旧章 nsa L5–169](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/nsa.md?plain=1#L5-L169)

<a id="arch-case-5f2b337fc488"></a>

### Hopper DSM crossover 何时能遮住反量化？

旧例 cluster=2，CTA 各做半份 FP8→BF16，再用映射后的 peer shared 地址和异步写把另一半交给对端。两边须在 mbarrier 完成后才用完整 tile 做 WGMMA。作者给 50 cycles/token 转换对 34 cycles/token MMA；理想两路将 50 分为约 25，实际还有 DSM、同步与尾部。这个模型不证明吞吐实增两倍。

[旧章 dsm-crossover-fp8-dequant L3–84](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/hands-on/dsm-crossover-fp8-dequant.md?plain=1#L3-L84) · [固定源码 splitkv_mla.cuh L13](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/sm90/decode/sparse_fp8/splitkv_mla.cuh#L13-L21)

<a id="arch-case-eaf7c1467f80"></a>

### Hopper seesaw 如何让两组输出用同一个 softmax 分母？

两组交替 QK、softmax 与 PV，各自维护 O 的左右分块，共用同一行最大值和归一化统计。SS 的 P 得先转入 shared，RS 可直接从寄存器读 P。K/V 双缓冲的两个 stage 是该例，MMA 与 softmax 阶段时长接近才可能遮住彼此。原文称利用率约 50→80%，H800 660 TFLOP/s 与 3000 GB/s 仍属不同形状/窗口。

[旧章 flash-attention-hopper L16–45](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/hands-on/flash-attention-hopper.md?plain=1#L16-L45) · [旧章 seesaw-warpgroup-scheduling L3–67](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/hands-on/seesaw-warpgroup-scheduling.md?plain=1#L3-L67) · [固定源码 splitkv_mla.cuh L13](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/sm90/decode/dense/splitkv_mla.cuh#L13-L21)

<a id="arch-case-e09fe20642ce"></a>

### 拆 KV 后为什么不能平均各个 partial_O？

先按请求实际长度为 split 生成元数据，短请求可只用一片，长请求可与其他请求交错。若局部 O 已归一化，以 exp(lse_i−lse_global) 加权合并；若存未归一化分子，须同时合并对应分母。原示意 chunk=256–1024 token，粒度影响并行度、元数据和 combine。PDL 让后继提前开始，combine 依赖 partial_O/LSE 的读必须在等待后。

[旧章 split-kv-tile-scheduler L3–83](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/hands-on/split-kv-tile-scheduler.md?plain=1#L3-L83) · [固定源码 README.md L88](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/README.md?plain=1#L88-L96)

<a id="arch-case-27f4f58c6f7a"></a>

### FA4 中 Tensor Core 算力增幅为何没有等比例降低 softmax 时间？

QK/PV 使用 Tensor Core，指数、行归约及 rescale 经过其他流水。B200 旧例以 BF16 1613 TFLOP/s、约 71% 峰值，与 cuDNN 约 1.3×、Triton 约 2.7× 的转述限该基准；另有原文写 1605，不能将不同来源取平均。TMEM 是显式管理的存储，可减少 shared 往返；它不自动替代寄存器 load/store。交替 tile、降低跨 SMEM 运输、在误差允许时分配部分 exp 给 FMA，需要分别测 MMA、SFU、带宽与误差。 采用多项式近似时需同时核每元素误差、softmax 后的输出，以及 forward 与 backward 不同的瓶颈。原文对 B200/Rubin/消费卡的推论不作为 forward-compatibility 证明。

[旧章 flash-attention-4-blackwell-hardware-imbalance L3–51](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/flash-attention-4-blackwell-hardware-imbalance.md?plain=1#L3-L51) · [旧章 flash-attention-4-release-pipeline-redesign L3–39](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-release-pipeline-redesign.md?plain=1#L3-L39) · [固定源码 flash_fwd_sm100.py L40](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_fwd_sm100.py#L40-L48)

<a id="arch-case-d42892912b8d"></a>

### CuTe DSL 编译快能否取代 target 与运行正确性检查？

20–30× 是旧资料的 C++ 编译对照。宿主 Python 接口建立 shape/dtype/layout、causal 和其他参数，选择对应的 forward/backward kernel，再 JIT 和 launch。应分别记录冷编译、cache hit、暖调用、数值及 GPU 时间。SM100 的 TMEM/2CTA 实现与 SM90/SM120 支持表须按实际入口检查；CC 大小、CuTe DSL 与 cuTile 的产品名都不能给出设备支持结论。文中对可移植性和未来硬件的判断只保留为作者意见。

[旧章 flash-attention-4-blackwell-hardware-imbalance L55–86](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/flash-attention-4-blackwell-hardware-imbalance.md?plain=1#L55-L86) · [旧章 flash-attention-4-release-pipeline-redesign L43–54](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-release-pipeline-redesign.md?plain=1#L43-L54) · [旧章 flash-attention-4-source-code-analysis-part1 L3–147](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-source-code-analysis-part1.md?plain=1#L3-L147) · [固定源码 flash_fwd_sm100.py L40](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_fwd_sm100.py#L40-L48)
