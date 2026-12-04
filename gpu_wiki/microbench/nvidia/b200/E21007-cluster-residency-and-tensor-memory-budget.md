# E21007 B200 双 CTA 的驻留与 TMEM 预算

B200 双 CTA 的 tile、寄存器、SMEM 与 TMEM 必须同时允许目标驻留数。按每个 SM 的工作而非 pair 的总工作核算 MAC，末尾不完整波次再按实际常驻 CTA 数和 CLC 工作分派解释。

**tile、寄存器、stage 与 CLC 尾波何时改变实际驻留或时长？**

<a id="hadamard-ceiling"></a>

## Hadamard 屋顶随最后一次 shared 交换怎样变化？

作者对 N=2ᴸ 的每行计 N×L 个加减，BF16 输入输出共搬 4N B。 假定 SM-local 屋顶 128 B/clk/SM。 每个 staged shared 交换要 8N B，8K/16K 的尾部直接写回使 S=2，32K 下 S=3。 旧 shuffle-heavy 路径需 48N B，每个点的预测取 GMEM、SM-local 等上界的最小值。 该模型对 B200 取 148 SM、1.85 GHz、GMEM 8.0 TB/s，即 29.22 B/clk/SM，全设备 SMEM 估计 35.05 TB/s，SMEM/GMEM=4.38x。 staged-SMEM 在 N=8K、16K、32K 的预测依次为 95.0 GMEM / 102.3 GMEM / 80.0 SM-local op/clk/SM，标签指出限制该点的资源。 旧 shuffle-heavy 在 N=8K、16K、32K 的预测依次为 34.7 SM-local / 37.3 SM-local / 40.0 SM-local op/clk/SM，标签指出限制该点的资源。 同顺序预测速度比为 2.74x / 2.74x / 2.00x。 这些是模型结果，真实时间还受驻留、依赖和末段可行性影响。

<a id="cross-generation-ports"></a>

## 为什么跨代 MMA 不能只替换助记符？

m16n8k16 若按满 tile 计每条 2×16×8×16=4096 FLOP。 技术说明用 A100 的 warp 协作、Hopper 的四 warp WGMMA、Blackwell 的 tcgen05/TMEM 解释布局与同步变更。 Blackwell 的 tcgen05 需要区分单线程发射、CTA group、A/B 的实际来源与 D 放在 TMEM，不能把“4 个 warp 协作”当所有 SM100 单条指令的 issuer。 示意中 256 KB TMEM、寄存器、32/128 线程或约 30 cycles 要分别核对应规格/实测。 FP64 GEMM 的 80.7% 与 H200 的 55.6% 来自另一报告的 workload，约 25.1 个百分点，与 attention 的速度不同。 章内所列 100%、约 63%、约 25% 是未给同源码/同窗的历史概括。

<a id="two-cta-shared"></a>

## 双 CTA 的 shared 预算错误怎样同时影响 wall 与 NCU？

旧 Verda B200 的 LoRA shared 被多计约 16 KB，挤压主路 stage，按 CTA group 再分摊一次，作者报生产 shape 566→1685 TFLOP/s、MFU 4.2%→16.9%。 相同 launch 的 NCU Duration −31.2%、SM 吞吐 +11.99 个百分点、SM Active Cycles −36.3%。 UTCQMMA 的精度 ops-path 与 HMMA subpipe active cycles 是两类量，sm__pipe_tensor_subpipe_hmma_cycles_active.avg.pct_of_peak_sustained_active 并不等于某种精度的指令条数。

<a id="registers-and-stages"></a>

## 降低寄存器或多加一级 stage 何时真的改变驻留？

按 CTA 的 threads/warps、寄存器和动态 shared 计算各自限制，再核实际 waves、eligible warps 与端到端时间。 资源上限、MMA 型号及向其发指令的高级 API 是不同问题。

<a id="tile-and-synchronization"></a>

## 双 CTA 怎样在更大 tile 与同步代价间取舍？

cta_group::2 按指定 cluster 和配对约束协作，示例把 M=256 分成各 128 行，决定因素还包括 A/B 布局、两侧 TMEM 资源与生命周期、leader/peer 的完成握手。 单 CTA 也可完成满足条件的工作。 技术说明“单 SM 只达约 50%”无通用同窗实证。

<a id="mbarrier-completion"></a>

## 怎样确认 mbarrier 已满足本阶段的两个完成条件？

在目标 shared 地址用匹配的 expected arrivals 初始化，在发布点保证初始化可见性，每阶段分别满足到达数与异步事务的预期字节。 try_wait 的 phase/parity 与当前 slot 相配后再消费，跨 CTA 还要核 cluster 可见性。

<a id="memory-traffic"></a>

## 定位访存瓶颈时应先查哪种流量？

global request 的 sector 合并、L2 命中、DRAM 字节与 shared-bank wavefront 属不同层。 对齐同一次运行、相同请求分母和读/写方向，再选择重排、tiling、向量化或 shared swizzle。 旧博客索引仅为实例来源。

<a id="tensor-memory-columns"></a>

## TMEM 数据列、可分配列和旧延迟读数怎样区分？

128 行×512 列×4 B=256 KiB，每列有 512 B，128×192 的 FP32 数据占 192 列，申请须按所选指令合法 nCols 取整。 两份 128×256 FP32 刚好 512 列。 申请/释放按集体参与与对应 CTA group，分配句柄、列偏移与真正的 ld/st 完成分开。 参考表约 420/30/4 cycles 未给出同卡原件、依赖链或时钟，不能当成 TMEM/shared/register 的固定访问延迟。

<a id="tensor-map"></a>

## TMA 描述符、目标地址和完成量怎样相互约束？

host tensor map 的 rank、元素类型、全局 byte stride、box 与 swizzle 共同控制寻址。 32/64/128 B swizzle 选择与 MMA 的 SMEM descriptor 相符，技术说明“每个元素 256 B”“所有 tcgen05 必须 128 B”不能作通则。 G2S load 靠正确 barrier/phase 和期望事务字节，S2G store 按 bulk group 完成。 multicast 须收件 CTA 在同 cluster、mask 和 barrier 相符。 两个 CTA 共用 B tile 不保证实报 DRAM 恰好减半。

<a id="assembly-targets"></a>

## 怎样将 SM100 示例拼法接到可靠的汇编形式？

示例中的 tcgen05 分配、MMA、取回与释放围绕同一 TMEM 生命周期。 完整 form 要核数据类型、CTA group、地址和 predicate，FP4 打包转换另有 rounding/satfinite。 缓存 hint 只表达操作请求，耗时与命中率需原报告。

<a id="whole-kernel-denominator"></a>

## 255 至 1,476 TFLOP/s 的各阶段与分母

同一作者序列给 255、695、940、1476 TFLOP/s，参考 cuBLAS 1507，末项约 97.94%。 最后一步同时改变 persistent 与 CLC，不能把全部增益单归取消调度。 1/2 CTA、A 来源、block scale、指令 kind 及 TMEM 结果与目标版本分开，elected thread 发出 MMA，commit/mbarrier 完成与可见性 fence 分开，alloc/dealloc 另有集体参与合同。 示例位域与“128 B swizzle 必需”不向全部合法描述符推广。

<a id="launch-configuration"></a>

## 技术笔记的“默认开启”怎样落到一次实际 launch？

对每个版本、kernel 与 stream 查 launch attribute、producer 是否调用触发、consumer 是否在第一处依赖读前等待。 单条注释或架构名字不能证明这次 launch 已启用 PDL，也不能给出实际重叠时长。

<a id="clc-tail"></a>

## CLC 的利用率、尾波和 GFLOP 分母来自哪种试验？

旧示例假设 132 个 SM、每 SM 一 CTA、256 个 tile，第二波 124 个，8/132≈6.06% 的空位只属第二波。 CLC 接管尚未启动的工作需 try_cancel、等异步响应、检成功谓词再取 CTA 坐标，只发每 SM 一个常驻块的普通任务队列需有独立工作来源。 示意的 16×16 网格不含 (0,131)。 作者给 2048²/4096²/8192² 的利用率 86→98、92→98、97→99%，分别是 +12/+6/+2 个百分点，相对变化约 14.0%/6.5%/2.1%。 M=32,N=K=8192 是独立 decode 例子。 缺配套设备/计数窗时只作历史示例。

<a id="historical-comparisons"></a>

## 同次基线、版本和计时分母

下列历史标题包含独立数字、分母或容易误读的结论。 保留作者的版本标签和单位，回同节的测试输入、正确性与对照方法解释。

85% 以该教程的 cuBLAS SOTA 对照为分母，路径组合 multicast、2-SM、warp-specialization 与输出双缓冲，各项无独立归因。

| 实现与限制 |
| --- |
| Blackwell Matrix Multiplication Part 3: Achieving 85% SOTA |

讲义同时写目标/参考 1640 TFLOP/s 与 1.35 GHz，各阶段结合 tile/输入、GPU 及实际表行，不能把转述的参考值当这次 GPU 采样。

| 实现与限制 |
| --- |
| 5.1 Compute-Bound Optimization Summary (Baseline: 1640 TFLOPS @ 1.35 GHz) |

原 B200 教程的 1476/1507 TFLOP/s≈97.94%，基线 cuBLAS 与最终 kernel 的 tile/调度组合限定该比值。

| 实现与限制 |
| --- |
| Building a tcgen05 GEMM from Scratch: Reaching 98% of cuBLAS on Blackwell |

## 相关实验与规格

[B200 的硬件规格与适用条件](../../../hardware/nvidia/E10002-b200-hardware-specifications.md)
