# B300 SXM6 AC · Nsight Compute 2025.4.0.0

[该平台的采集版本](../README.md) › [2025.4.0.0](README.md)

先确定一次 range/action。DRAM 读写、耗时、寄存器和 PC 样本各取该 action 中对应的 metric。

<a id="actions"></a>

## 字节、重放与计数

| 条目或本地表 | 可用输入与查询条件 |
| --- | --- |
| [E40001 4096³ BF16 GEMM 的热启动用了多少 DRAM 带宽？](E40001-gemm-action-bandwidth.md) | persistent-2CTA，读写字节除同一 action 的 84,864 ns，得 1,307.584 GB/s。 |
| [E40003 怎样选 kernel、NVTX range 和 replay？](E40003-range-replay-and-kernel-filters.md) | 按 stream、context、launch 序号核过滤结果，再选 kernel、application 或 range replay。 |
| [E40004 store 是 15 或 16 B/sector，诊断标签怎样变？](E40004-metric-thresholds-and-missing-values.md) | 同一 action 取 SM 20%、memory 40%，核 D、_mem 与缺失 metric。34 份 B300 报告可查实际输入覆盖。 |
| [E40005 如何从 LDGSTS 的一次启动得到 3,113.710 GB/s？](E40005-async-copy-traffic-by-launch.md) | 两级流水、16 KiB 在途，合计 DRAM 读写字节除 5,534,048 ns。TMA 与 event 有自己的流量口径。 |
| [E40006 理论驻留的 CTA 数和实得活跃 warp 分别怎样查？](E40006-occupancy-and-counter-rollups.md) | FlashKDA 两个函数均为 256 线程、8,192 B shared。128/40 regs/thread 对应 2/6 个理论 CTA/SM。 [eligible warps 很低、issue 发射空泡：两个 SMSP metric 与本版查询/采集命令](E40006-occupancy-and-counter-rollups.md#scheduler) · [同一 campaign 两份 00/01 怎样按完整 stem 区分 copy 与 UMMA，核本 action 的 B/ns/Hz？](E40006-occupancy-and-counter-rollups.md#identities) |
| [E40006 表 · 24 次 campaign 启动](E40006-campaign-actions.tsv) | 按完整 report 文件名、campaign、核名或请求/分配寄存器查原 action，NA 表示未采。 |
| [E40007 metric 的 correlation ID 对应 launch 还是 PC？](E40007-pc-correlation-and-source-lines.md) | 同一 action 查绝对 PC 0x100055df970、SASS、PTX 与源行，再查该 metric 自己的样本。 |

[同一 PC、重复 CSV 列与 green context 分母](E40006-occupancy-and-counter-rollups.md#native-method-source-metrics) · [green context 的 NCU 与 driver 门槛](E40006-occupancy-and-counter-rollups.md#green-context-normalization) · [多 rank shmem 的采样主体](E40003-range-replay-and-kernel-filters.md#cross-rank)

[RTX PRO 5000 的 V113 nsys 与 V122 NCU](E40003-range-replay-and-kernel-filters.md#gdn-tool-windows) · [三个规则估算与实测 Graph 时间](E40004-metric-thresholds-and-missing-values.md#sm120-rule-speedup)

[cuLA 摘要参数和实际 1/1 计时分支](E40003-range-replay-and-kernel-filters.md#cula-profile-repeats)
