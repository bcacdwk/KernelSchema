# E40007　NCU 的相关 ID、绝对 PC 和源码

先看这项 metric 自己的实例数和 correlation ID 类型。一个 launch ID 恰好是能反汇编的整数，不会产生逐 PC 样本。B300 LDGSTS 的整核 DRAM 读、写、耗时没有 IDs，`launch__registers_per_thread` 的 (0,32) 描述 launch 0 使用的 32 regs/thread。

适用条件为 Nsight Compute，B300 SM103，NCU 2025.4.0.0，自己的 range/action 与 metric 实例。

B300 采集使用 Nsight Compute 2025.4.0.0。具名报告来自 Antonio Moral 的 GB300 microbench 研究。

[Nsight Compute Report Interface](https://docs.nvidia.com/nsight-compute/PythonReportInterface/index.html)

[复算时窗或读取自己的报告](../../../../examples/profiling/ncu_action.py)

<a id="measurement"></a>

## 连接 metric 实例与 PC

在同一个 range/action 里，绝对 PC 0x100055df970 的 SASS 为 LDGSTS.E.BYPASS.128，对应 cp.async.cg.shared.global 的 16 B 复制和 ldgsts.cu 第 20 行。该报告缺 long-scoreboard PC 采样。若自己的采样 metric 有逐 PC IDs，按它的 (id,value) 对连接，重复 PC 的独立计数求和；采样率或已经归一的指标需按其分母合并。例如 2025.4.1 SDK 随附的 Sobel 报告有 372 个 long-scoreboard 命中，最常见 PC 的 274 次占该 reason 的 73.7%。这个分母只含该 reason 的原始 warp 采样，不代表 kernel 的总周期。[本地人工输入与 SDK 命令](../../../../examples/profiling/README.md)

<a id="hotspots"></a>

## IAction 能解出一条指令就有动态样本吗

34 个 action 共 9209 个 metric/report 项，2324 个带实例关联 ID，按报告与各自反汇编绝对地址求交均为空。以 launch__block_size 的 ID=0 请求 sass_by_pc 能解码函数入口，但这个 ID 来自 launch 实例；没有把 block_size、时间或 DRAM 字节分给该指令的依据。本组没有 pcsamp 命名指标。

<a id="detail-3"></a>

九份 BF16 报告共见五种符号文本。各自的 action 能列 SASS，但选出的 161 个地址都没有对应 PTX 或可恢复的源行，逐报告保留空值。

<a id="detail-4"></a>

九份 BF16 报告各有一个 action，但其中没有可将运行时字节或 stall 归到某个静态 PC 的计数。同一库在不同形状会选到不同 nvJet 符号。

<a id="sampling-subject"></a>

## PM 采样与 warp 采样能分别回答什么

PM Sampling 在 kernel 内按时间观测性能计数变化；warp sampling 周期性抽取 warp 状态，可按 PC 和 stall reason 做分布。单个静态地址的反汇编不能证明在该次报告中被采到。要报告 PC 的停顿比例，需要同一 action、采样命中次数及其分母。调节 warp sampling 参数时，固定该版采用的周期编码；分析报告时记录实际采样间隔。

<a id="pc-counters-or-timed-samples"></a>

## 为什么同一报告的源码行停顿数与 timed-warp 样本表会不同

从每种 stall 指标的实例读热点时，固定 helper 只接收有 correlation ID 的计数，把 ID 当 PC 并累加非零值；找不到 source_info 的 PC 放到 `("?", 0)`。另一条 timed-warp 路径逐条按实际 PC 与 stall reason 计数，并把 out-of-cubin 样本分开。其完整性检查要求 in-cubin + out-of-cubin = 总样本数，且有源码行的 in-cubin + 无行归属的 in-cubin = in-cubin 数。例如 100 个样本中 4 个在模块外，另 7 个模块内无源行，则行表只应解释 89 个。两个 helper 处理的源字段及筛选条件不同，比较前核对报告、action、采样集合及丢失归属。

## 相关条目

[同一 cubin 的函数和相对 PC](../../../../programming/sass/E90001-cubin-function-offsets.md) · [从同一 action 的绝对 PC 找源行](../../../../programming/sass/E90002-absolute-pcs-and-line-information.md)

[Sobel 示教 action 的生产者及输入](../../nvidia-sm86/2023.3.0.0/E40018-rtx-a4500-sobel-transpose-and-double3-actions.md#samples) · [同一 PC 重复实例在 SASS 与行视图的计法](E40006-occupancy-and-counter-rollups.md#native-method-source-metrics)
