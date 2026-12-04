# E20015 调度器放置与混合负载

固定被测 warp 的操作、累加器与掩码，按另一组 warp 是否落在同一 SMSP 比较。solo 和共跑各记每条 victim 指令的周期，再按重叠区间和中性负载校正退化倍率。

**同一 SMSP 与分离 SMSP 的施压者如何改变 victim 的发射？**

<a id="predication-and-divergence"></a>

## predication_divergence：按下标读曲线

单位、来源与测量轴：未注明单位，下标为返回顺序，物理轴未列 · 未确定。

| 曲线 | 返回下标 → 原值 |
| --- | --- |
| `predication_divergence.FFMA` | 0→11.129，1→3.413，2→2.586，3→1.008，10→1.803，11→0.387 |
| `predication_divergence.HFMA2` | 0→7.757，1→3.012，2→2.188，3→0.886，10→1.644，11→0.361 |
| `predication_divergence.IMAD` | 0→9.845，1→3.16，2→2.306，3→0.908，10→1.662，11→0.366 |
| `predication_divergence.MUFU_RCP` | 0→3.764，1→3.764，2→1.414，3→0.602，10→1.129，11→0.27 |

| 操作或负载 | 可用条件或失败原因 |
| --- | --- |
| 探针覆盖边界 | U 族主测在 GPU1，作者报告 985 格，其中 69 个因指令折叠或资源门禁受阻。 |
| 探针覆盖边界 | 单 CTA 单 SM 的 clock64，使用链长 4–32 的斜率避免算入循环开销，FFMA 依赖斜率 4.161 cyc。 |
| 探针覆盖边界 | 观察到 fp32 可走双 FMA 管线，IMAD 约 63–64、两源 ALU 126.5 op/cyc/SM，管线归属有单独 NCU 证据。 |
| 探针覆盖边界 | FP64 的 4 warp 叠同一或分四个 scheduler 都是 1.684 op/cyc/SM，EX2 和其它 MUFU 需区别。 |
| 探针覆盖边界 | 22 对在不同 scheduler 的样本均 1.000 倍。 同 scheduler 时 FFMA+FFMA 1.65 倍、MUFU+MUFU 1.98 倍。 |
| 探针覆盖边界 | 四 warp 从全 lane 到 32 路发散，FFMA 的单位代价 114.89 倍，MUFU.RCP 为 55.86 倍。 |
| 探针覆盖边界 | 旧 INT-ALU 79.5 被此处 IMAD 上限 63.25 及管线归属否定，旧 FP32 118 与自计时 113.8 需区分时钟。 |
| 探针覆盖边界 | 69 项包括 RCP 链代数消除、高 ILP 负载 CSE 和寄存器超额，不能把空循环的时间当延迟。 |
| 探针覆盖边界 | U 的设备占用记录仅作为测量环境。 |
| 探针覆盖边界 | 第三阶段提出异步资源占用等问题，这部分处于测量前的设计状态。 |

<a id="collector-working-set"></a>

## collector_ws 的参数与测量口径

| 物理量或条件 | 值、单位与证据等级 | 条件与时间窗 |
| --- | --- | --- |
| collector ws / throughput benefit | "none" 实测 | — |

<a id="scheduler-sharing"></a>

## 执行资源与启动上限

| 模型内标识 | 组件的技术作用与取证边界 |
| --- | --- |
| `gpu.gpc.tpc.sm.subpartition.warp_scheduler` | ready warp 能否 issue 还取决于依赖、执行管线和 barrier 等。 stall/yield、读写 barrier index、wait mask、reuse 是来源的编码分类，具体位域和代际须另核。 |

| 具名元件 | 原说明的技术结论与限制 |
| --- | --- |
| warp scheduler | ready warp 能否 issue 还取决于依赖、执行管线和 barrier 等。 stall/yield、读写 barrier index、wait mask、reuse 是来源的编码分类，具体位域和代际须另核。 |

| 曲线 | 返回下标 → 原值 | 单位、来源与测量轴 |
| --- | --- | --- |
| `scheduler_sharing.dose_curve.curve` | 0→1.0，1→6.79，2→11.36，3→124.29 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 |

条件与窗口：[nrep=64000, GPU2]

| 物理量或条件 | 值、单位与证据等级 |
| --- | --- |
| scheduler sharing / dose curve | ×(mma 退化倍数) 无单标量，实测 |
| scheduler sharing / free pileup on other schedulers | true 实测 |
| scheduler sharing / issue rate threshold | 无单标量，实测 |
| scheduler sharing / mechanism | "only_warps_on_issuer_own_scheduler_matter" 实测 |
| scheduler sharing / penalty per colocated warp x | 6.79 ×(cyc/mma 相对 64.21 的倍数) 实测 |

| 物理量或条件 | 值、单位与证据等级 | 条件与时间窗 |
| --- | --- | --- |
| SM / subpartition / warp scheduler / dual issue | false 实测 | — |
| SM / subpartition / warp scheduler / elect sync cost | "≈free" 实测 | — |
| SM / subpartition / warp scheduler / encoding / read / write barrier index | "记分牌屏障号" 据规格推导 | — |
| SM / subpartition / warp scheduler / encoding / reuse | "操作数复用缓存标志（配合 rf_cache）" 据规格推导 | — |
| SM / subpartition / warp scheduler / encoding / stall count | "固定停顿周期数" 据规格推导 | — |
| SM / subpartition / warp scheduler / encoding / wait barrier mask | "等待哪些屏障" 据规格推导 | — |
| SM / subpartition / warp scheduler / encoding / yield | "让出发射槽标志" 据规格推导 | — |
| SM / subpartition / warp scheduler / issue width per cycle | 1 实测 | — |
| SM / subpartition / warp scheduler / max warps per scheduler | 16 据规格推导 | — |
| SM / subpartition / warp scheduler / predicate extra latency cycles | 2 实测 | — |
| SM / subpartition / warp scheduler / schedulers per sm | 4 据规格推导 | — |
| SM / subpartition / warp scheduler / scheduling control / default dependency mechanism | "scoreboard" 实测 | — |
| SM / subpartition / warp scheduler / scheduling control / depbar only for async | true 实测 | — |
| SM / subpartition / warp scheduler / scheduling control / stall count yield exact bits | 无单标量，缺实测 | [CUDA 13.2] |

<a id="coexistence-sweep"></a>

## coexistence：按下标读曲线

| 曲线 | 返回下标 → 原值 | 单位、来源与测量轴 |
| --- | --- | --- |
| `coexistence.victim_slows_mma.root_cause_is_scheduler_sharing.curve` | 0→1.02，1→1.02，2→1.02，3→6.06，4→1.81 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 |

<a id="coexistence-rates"></a>

## coexistence rates

| 物理量或条件 | 值、单位与证据等级 | 条件与时间窗 |
| --- | --- | --- |
| coexistence / smem read ceiling Bpcyc per sm | 126.5 B/cyc/SM 实测 | — |
| coexistence / victim slows mma / root cause is scheduler sharing | true 实测 | — |

<a id="issue-cost-sweep"></a>

## issue_cost：按下标读曲线

| 曲线 | 返回下标 → 原值 | 单位、来源与测量轴 |
| --- | --- | --- |
| `issue_cost.mbar_arrive.default.issue_occupancy_cyc.scaling.curve` | 0→16，1→73 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| `issue_cost.mma.default.back_to_back_cyc.curve` | 0→45.8，1→45.5，2→100.3，3→62.9，4→64.0，5→64.2，6→130.5 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · M128N128K32、f8f6f4，fresh-write，计时区不含 commit/wait。 该探针把发起速率与执行/完成分开。 实验机标签 L20D/CC10.3，未锁频，NREP500/1500。 |
| `issue_cost.mma.default.issue_occupancy_cyc.curve` | 0→59.0，1→49.25 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| `issue_cost.mma.default.issuer_split_speedup.curve` | 0→1.0，1→1.47，2→1.6 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · M128N128K32、f8f6f4，fresh-write，计时区不含 commit/wait。 该探针把发起速率与执行/完成分开。 实验机标签 L20D/CC10.3，未锁频，NREP500/1500。 |
| `issue_cost.mma.default.resource_occupancy_smem_rd_cyc.curve` | 0→85.0，1→72.5 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| `issue_cost.mma.issue_occupancy_by_n.curve` | 0→44.0，1→44.0，2→43.63，3→119.0 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 按形状重复观察发射/管线占用，曲线的轴值应取真实参数字段，仅有数组位置时不推断实际尺寸。 |
| `issue_cost.mma.pipe_occupancy_by_n.curve` | 0→44.17，1→51.52，2→64.17，3→128.16 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 按形状重复观察发射/管线占用，曲线的轴值应取真实参数字段，仅有数组位置时不推断实际尺寸。 |
| `issue_cost.mma.tensor_efficiency_by_shape.curve` | 0→36.2，1→62.2，2→99.9，3→100.0 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 按形状重复观察发射/管线占用，曲线的轴值应取真实参数字段，仅有数组位置时不推断实际尺寸。 |
| `issue_cost.smem_cp.default.resource_occupancy_cyc.curve` | 0→85.0，1→73.0，2→77.31 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| `issue_cost.smem_ld.default.issuer_scope.curve.items` | 0→1.0，1→1.88，2→2.78 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| `issue_cost.smem_st.default.issuer_scope.curve.items` | 0→1.0，1→1.95，2→2.4 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| `issue_cost.tma_load.default.issue_occupancy_cyc.curve` | 1→71.25，2→52.0 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| `issue_cost.tma_load.default.issuer_scope.curve.items` | 0→1.0，1→1.97，2→2.29 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 2D TMA 搬运 64×32 BF16（4096B），burst 各次目标槽不重叠，发射与完成分窗计量。 |
| `issue_cost.tmem_ld.default.issue_occupancy_cyc.curve` | 0→8.0，1→11.0，2→23.0，3→71.0 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| `issue_cost.tmem_st.default.issuer_scope.curve.items` | 0→1.0，1→2.0，2→4.47 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| `issue_cost.tmem_st.default.write_to_read_turnaround_cyc.curve` | 0→60.0，1→60.0 | 未注明单位，下标为返回顺序，物理轴未列 · 未确定 / 仅给返回顺序，物理轴按下列条件解释 · 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |

<a id="issue-cost-rates"></a>

## issue cost rates

| 物理量或条件 | 值、单位与证据等级 | 条件与时间窗 |
| --- | --- | --- |
| 发起开销 / bulk load / 默认条件 / 完成时延（cyc） | 此字段的目标量未测得，原记录另给 3966 GB/s 占位，据规格推导 / 占位，原数的计量维度不支持字段所指物理量 | 线性 bulk 的 burst 斜率/截距与冷完成区分，各字段按单项 provenance 解释。 3966 的原量是 GB/s，该数不能作冷完成周期。 |
| 发起开销 / bulk load / 默认条件 / fixed overhead cyc | 319.8 cyc 实测 / fixed_overhead_cyc | 线性 bulk 的 burst 斜率/截距与冷完成区分，各字段按单项 provenance 解释。 |
| 发起开销 / bulk load / 默认条件 / 发起占用（cyc） | 65.5 cyc 实测 / 发起者占用周期 | 线性 bulk 的 burst 斜率/截距与冷完成区分，各字段按单项 provenance 解释。 |
| 发起开销 / bulk load / issuer scope | "per_warp" 实测 / 发起线程/warp 的语义范围 | 线性 bulk 的 burst 斜率/截距与冷完成区分，各字段按单项 provenance 解释。 |
| 发起开销 / commit / 默认条件 / 完成时延（cyc） | 160 cyc 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / commit / 默认条件 / 发起占用（cyc） | 44 cyc 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / commit / issuer scope | "elected_lane" 实测 / 发起线程/warp 的语义范围 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / cp async / 默认条件 / completion vs occupancy | 46.6 ×(完成延迟 ÷ 资源占用时长) 实测 / 异步完成或其比值/代理，须看字段与单位 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / cp async / 默认条件 / 发起占用（cyc） | 7.75 cyc/instr 实测 / 发起者占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / cp async / 默认条件 / resource occupancy cyc | 10.94 cyc/instr 实测 / 所列资源占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / cp async / 默认条件 / resource occupancy cyc / curve[0] | 10.94 未确定 / 来源数组中的投影 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / cp async / issuer scope | "per_thread" 实测 / 发起线程/warp 的语义范围 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / elect / 默认条件 / 完成时延（cyc） | 9 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / elect / 默认条件 / 发起占用（cyc） | 1.0 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar arrive / 默认条件 / 发起占用（cyc） | 24 cyc 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar arrive / issuer scope | "per_thread" 实测 / 发起线程/warp 的语义范围 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar arrive count / 默认条件 / 发起占用（cyc） | 24 cyc 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar arrive count / 默认条件 / sass | "SYNCS.ARRIVE.TRANS64.ART0" 实测 / sass | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar arrive drop / 默认条件 / 发起占用（cyc） | 24 cyc 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar arrive drop / 默认条件 / sass | "SYNCS.ARRIVE.TRANS64.OPTOUT.A1T0" 实测 / sass | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar arrive expect tx / 默认条件 / 发起占用（cyc） | 24 cyc 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar arrive expect tx / 默认条件 / sass | "SYNCS.ARRIVE.TRANS64" 实测 / sass | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar complete tx / 默认条件 / 发起占用（cyc） | 24 cyc 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar complete tx / 默认条件 / sass | "SYNCS.ARRIVE.TRANS64.RED.A0TX" 实测 / sass | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar init / 默认条件 / 发起占用（cyc） | 46 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar inval / 默认条件 / 发起占用（cyc） | null cyc 无单标量，未确定 / 源投影没有单一数值 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar inval / 默认条件 / sass | "SYNCS.CCTL.IV" 实测 / sass | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar pending count / 默认条件 / cluster scope legal | true 实测 / cluster_scope_legal | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar pending count / 默认条件 / 发起占用（cyc） | null cyc 无单标量，未确定 / 源投影没有单一数值 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar test wait / 默认条件 / 发起占用（cyc） | 50 cyc 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar test wait / 默认条件 / not ready cyc | 26 cyc 实测 / not_ready_cyc | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar test wait / 默认条件 / sass | "SYNCS.PHASECHK.TRANS64" 实测 / sass | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar wait / 默认条件 / 完成时延（cyc） | 487 cyc 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar wait / 默认条件 / 发起占用（cyc） | 50 cyc 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mbar wait / 默认条件 / suspend penalty cyc | 7772 cyc 实测 / suspend_penalty_cyc | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mma / 默认条件 / accumulator target serializes | false 实测 / accumulator_target_serializes | M128N128K32、f8f6f4，fresh-write，计时区不含 commit/wait。 该探针把发起速率与执行/完成分开。 实验机标签 L20D/CC10.3，未锁频，NREP500/1500。 |
| 发起开销 / mma / 默认条件 / 完成时延（cyc） | 334.6 cyc 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mma / 默认条件 / fixed overhead cyc | 229.1 cyc 实测 / fixed_overhead_cyc | M128N128K32、f8f6f4，fresh-write，计时区不含 commit/wait。 该探针把发起速率与执行/完成分开。 实验机标签 L20D/CC10.3，未锁频，NREP500/1500。 |
| 发起开销 / mma / 默认条件 / 发起占用（cyc） | 45.8 cyc 实测 / 发起者占用周期 | M128N128K32、f8f6f4，fresh-write，计时区不含 commit/wait。 该探针把发起速率与执行/完成分开。 实验机标签 L20D/CC10.3，未锁频，NREP500/1500。 |
| 发起开销 / mma / 默认条件 / issuer scope | "elected_lane" 实测 / 发起线程/warp 的语义范围 | M128N128K32、f8f6f4，fresh-write，计时区不含 commit/wait。 该探针把发起速率与执行/完成分开。 实验机标签 L20D/CC10.3，未锁频，NREP500/1500。 |
| 发起开销 / mma / 默认条件 / pipe occupancy cyc | 64.4 cyc/tile-mma 实测 / 执行管线占用或带宽折算 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mma / 默认条件 / queue credit depth | 5 mma-in-flight 实测 / queue_credit_depth | M128N128K32、f8f6f4，fresh-write，计时区不含 commit/wait。 该探针把发起速率与执行/完成分开。 实验机标签 L20D/CC10.3，未锁频，NREP500/1500。 |
| 发起开销 / mma / 默认条件 / resource occupancy smem rd cyc | 68.33 cyc/tile-mma 实测 / 所列资源占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / mma / 默认条件 / resource occupancy tmem wr cyc | 0.0 cyc/tile-mma 实测 / 所列资源占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / mma / issuer scope | "elected_lane" 实测 / 发起线程/warp 的语义范围 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mma / k segments independent | true 实测 / k_segments_independent | 按形状重复观察发射/管线占用，曲线的轴值应取真实参数字段，仅有数组位置时不推断实际尺寸。 |
| 发起开销 / mma / m64 wastes half | true 实测 / m64_wastes_half | 按形状重复观察发射/管线占用，曲线的轴值应取真实参数字段，仅有数组位置时不推断实际尺寸。 |
| 发起开销 / mma / m independent issue | true 实测 / m_independent_issue | 按形状重复观察发射/管线占用，曲线的轴值应取真实参数字段，仅有数组位置时不推断实际尺寸。 |
| 发起开销 / mma / serialize ratio | 1.0 实测 / serialize_ratio | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mma / variants[0] / 完成时延（cyc） | 129.5 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mma / variants[0] / pipe occupancy cyc | 64.1 实测 / 执行管线占用或带宽折算 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mma / variants[1] / pipe occupancy cyc | 64.4 实测 / 执行管线占用或带宽折算 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / mma / variants[2] / pipe occupancy cyc | 110.1 实测 / 执行管线占用或带宽折算 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / setmaxnreg / 默认条件 / 发起占用（cyc） | 78 实测 / 发起者占用周期 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / sfu / 默认条件 / 完成时延（cyc） | 14.0 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / sfu / issuer scope | "per_thread" 实测 / 发起线程/warp 的语义范围 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / smem cp / 默认条件 / 完成时延（cyc） | 144 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / smem cp / 默认条件 / completion vs occupancy | 4.01 ×(完成延迟 ÷ 资源占用时长) 实测 / 异步完成或其比值/代理，须看字段与单位 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / smem cp / 默认条件 / 发起占用（cyc） | 59.83 cyc/instr 实测 / 发起者占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / smem cp / 默认条件 / resource occupancy cyc | 78.75 cyc/instr 实测 / 所列资源占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / smem cp / 默认条件 / resource occupancy tmem wr cyc | 0.0 cyc/instr 实测 / 所列资源占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / smem ld / 默认条件 / fixed overhead cyc | 53.0 cyc 实测 / fixed_overhead_cyc | 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| 发起开销 / smem ld / 默认条件 / 发起占用（cyc） | 8.44 cyc 实测 / 发起者占用周期 | 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| 发起开销 / smem ld / 默认条件 / issuer scope | "per_warp" 实测 / 发起线程/warp 的语义范围 | 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| 发起开销 / smem ld / 默认条件 / pipe occupancy cyc | 0.5 cyc 实测 / 执行管线占用或带宽折算 | 按每指令字节数与每周期带宽折算管线占用，检查单项证据等级与是否另有直接观测。 |
| 发起开销 / smem ld / issuer scope | "per_warp" 实测 / 发起线程/warp 的语义范围 | 按每指令字节数与每周期带宽折算管线占用，检查单项证据等级与是否另有直接观测。 |
| 发起开销 / smem ld / variants[0] / pipe occupancy cyc | 2.0 实测 / 执行管线占用或带宽折算 | 按每指令字节数与每周期带宽折算管线占用，检查单项证据等级与是否另有直接观测。 |
| 发起开销 / smem ld / variants[1] / pipe occupancy cyc | 2.95 实测 / 执行管线占用或带宽折算 | 按每指令字节数与每周期带宽折算管线占用，检查单项证据等级与是否另有直接观测。 |
| 发起开销 / smem ld / variants[2] / pipe occupancy cyc | 8.18 实测 / 执行管线占用或带宽折算 | 按每指令字节数与每周期带宽折算管线占用，检查单项证据等级与是否另有直接观测。 |
| 发起开销 / smem st / 默认条件 / fixed overhead cyc | 8.0 cyc 实测 / fixed_overhead_cyc | 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| 发起开销 / smem st / 默认条件 / 发起占用（cyc） | 10.56 cyc 实测 / 发起者占用周期 | 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| 发起开销 / smem st / 默认条件 / issuer scope | "per_warp" 实测 / 发起线程/warp 的语义范围 | 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| 发起开销 / smem st / 默认条件 / pipe occupancy cyc | 4.71 cyc 实测 / 执行管线占用或带宽折算 | 按每指令字节数与每周期带宽折算管线占用，检查单项证据等级与是否另有直接观测。 |
| 发起开销 / smem st / read write asymmetry | 1.09 实测 / read_write_asymmetry | 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| 发起开销 / tma load / 默认条件 / bandwidth GB s | 6350 实测 / bandwidth_GB_s | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / tma load / 默认条件 / completion cost per instr cyc | 54.5 cyc 实测 / 异步完成或其比值/代理，须看字段与单位 | 2D TMA 搬运 64×32 BF16（4096B），burst 各次目标槽不重叠，发射与完成分窗计量。 |
| 发起开销 / tma load / 默认条件 / 完成时延（cyc） | 1550 cyc 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / tma load / 默认条件 / fixed overhead cyc | 325 cyc 实测 / fixed_overhead_cyc | 2D TMA 搬运 64×32 BF16（4096B），burst 各次目标槽不重叠，发射与完成分窗计量。 |
| 发起开销 / tma load / 默认条件 / 发起占用（cyc） | 44.8 cyc 实测 / 发起者占用周期 | 2D TMA 搬运 64×32 BF16（4096B），burst 各次目标槽不重叠，发射与完成分窗计量。 |
| 发起开销 / tma load / 默认条件 / 发起占用（cyc） / curve[0] | 126.0 未确定 / 来源数组中的投影 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / tma load / 默认条件 / issuer scope | "per_warp" 实测 / 发起线程/warp 的语义范围 | 2D TMA 搬运 64×32 BF16（4096B），burst 各次目标槽不重叠，发射与完成分窗计量。 |
| 发起开销 / tma load / 默认条件 / resource occupancy cyc | 0.0 cyc/instr 实测 / 所列资源占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / tma load / 默认条件 / resource occupancy mbarrier cyc | null cyc/instr 无单标量，未确定 / 源投影没有单一数值 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / tma load / 默认条件 / resource occupancy tma engine cyc | 0.0 cyc/instr 实测 / 所列资源占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / tma load / issuer scope | "elected_lane" proxy / 发起线程/warp 的语义范围 | 线性 bulk 的 burst 斜率/截距与冷完成区分，各字段按单项 provenance 解释。 |
| 发起开销 / tma load / variants[0] / bandwidth GB s | 1967 实测 / bandwidth_GB_s | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / tma load / variants[0] / 完成时延（cyc） | 2375 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / tma load / variants[1] / 完成时延（cyc） | 795 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / tmem ld / 默认条件 / 完成时延（cyc） | 2 cyc 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / tmem ld / 默认条件 / 发起占用（cyc） | 1.0 cyc 实测 / 发起者占用周期 | 32x32b.xW，计时不含 wait::ld，按斜率收敛段取发射率，NREP2000/3000 对照。 |
| 发起开销 / tmem ld / 默认条件 / measures issue only | true 实测 / measures_issue_only | 32x32b.xW，计时不含 wait::ld，按斜率收敛段取发射率，NREP2000/3000 对照。 |
| 发起开销 / tmem ld / 默认条件 / pipe occupancy cyc | 5.77 cyc 未确定 / 执行管线占用或带宽折算 | 按每指令字节数与每周期带宽折算管线占用，检查单项证据等级与是否另有直接观测。 |
| 发起开销 / tmem ld / 默认条件 / resource occupancy cyc | 0.0 cyc/instr 实测 / 所列资源占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / tmem ld / 默认条件 / width independent | true 实测 / width_independent | 32x32b.xW，计时不含 wait::ld，按斜率收敛段取发射率，NREP2000/3000 对照。 |
| 发起开销 / tmem ld / issuer scope | "per_warp" 实测 / 发起线程/warp 的语义范围 | 32x32b.xW，计时不含 wait::ld，按斜率收敛段取发射率，NREP2000/3000 对照。 |
| 发起开销 / tmem ld / variants[0] / pipe occupancy cyc | 1.44 实测 / 执行管线占用或带宽折算 | 按每指令字节数与每周期带宽折算管线占用，检查单项证据等级与是否另有直接观测。 |
| 发起开销 / tmem ld / variants[1] / pipe occupancy cyc | 23.1 实测 / 执行管线占用或带宽折算 | 按每指令字节数与每周期带宽折算管线占用，检查单项证据等级与是否另有直接观测。 |
| 发起开销 / tmem st / 默认条件 / 完成时延（cyc） | 14 实测 / 异步完成或其比值/代理，须看字段与单位 | 从已命名的操作/探针表汇总。 完成、发射、启动者范围与占用各按字段解释。 |
| 发起开销 / tmem st / 默认条件 / fixed overhead cyc | 29.0 cyc 实测 / fixed_overhead_cyc | 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| 发起开销 / tmem st / 默认条件 / 发起占用（cyc） | 4.12 cyc 实测 / 发起者占用周期 | 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 R 末等待写完成，4.12 是发起槽纯占用的上界。 |
| 发起开销 / tmem st / 默认条件 / issuer scope | "per_warp" 实测 / 发起线程/warp 的语义范围 | 同类 burst 扫 R1–32 与 warp1/2/4，TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| 发起开销 / tmem st / 默认条件 / pipe occupancy cyc | 2.17 cyc 实测 / 执行管线占用或带宽折算 | 按每指令字节数与每周期带宽折算管线占用，检查单项证据等级与是否另有直接观测。 |
| 发起开销 / tmem st / 默认条件 / resource occupancy cyc | 0.0 cyc/instr 实测 / 所列资源占用周期 | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |
| 发起开销 / tmem st / 默认条件 / write to read turnaround cyc | 60.0 cyc (固定, 非 per-instr) 实测 / write_to_read_turnaround_cyc | 两 warp 错开发起，取转折点对指令数的边际斜率，GPU2 独占，4000 次重复并有中性对照与 SASS 审核。 |

<a id="per-scheduler-placement-sweep"></a>

## per_scheduler_placement：按下标读曲线

单位、来源与测量轴：未注明单位，下标为返回顺序，物理轴未列 · 未确定。

| 曲线 | 返回下标 → 原值 |
| --- | --- |
| `per_scheduler_placement.DFMA.ilp1` | 0→0.667，1→1.333，2→1.333，3→1.684，10→1.684，11→1.684 |
| `per_scheduler_placement.DFMA.ilp64` | 0→0.501，1→1.002，2→1.002，3→1.503，4→1.503，5→1.684 |
| `per_scheduler_placement.DFMA.ilp8` | 0→0.542，1→1.085，2→1.085，3→1.623，10→1.684，11→1.684 |
| `per_scheduler_placement.FFMA.ilp1` | 0→1.391，1→2.783，2→2.783，3→3.918，10→11.13，11→19.692 |
| `per_scheduler_placement.HFMA2.ilp1` | 0→1.391，1→2.783，2→2.783，3→3.877，10→11.13，11→18.285 |
| `per_scheduler_placement.HFMA2.ilp64` | 0→13.926，1→14.836，2→27.852，3→14.835，4→41.778，10→59.421 |
| `per_scheduler_placement.HFMA2.ilp8` | 0→7.757，1→11.129，2→15.514，3→11.13，10→44.518，11→44.52 |
| `per_scheduler_placement.IMAD.ilp1` | 0→1.391，1→2.783，2→2.783，3→3.877，10→11.13，11→18.285 |
| `per_scheduler_placement.IMAD.ilp64` | 0→14.315，1→15.749，2→28.631，3→15.747，4→42.946，10→62.98 |
| `per_scheduler_placement.IMAD.ilp8` | 0→9.845，1→13.472，2→19.69，3→15.058，10→53.89，11→62.057 |
| `per_scheduler_placement.LOP3.ilp1` | 0→1.391，1→2.783，2→2.783，3→3.877，10→11.13，11→18.285 |
| `per_scheduler_placement.LOP3.ilp64` | 0→14.315，1→15.991，2→28.631，3→15.909，4→42.946，10→63.669 |
| `per_scheduler_placement.LOP3.ilp8` | 0→9.845，1→13.472，2→19.69，3→15.058，10→53.889，11→62.057 |
| `per_scheduler_placement.MUFU_RCP.ilp1` | 0→1.391，1→2.783，2→2.783，3→3.886，10→11.13，11→16.0 |
| `per_scheduler_placement.MUFU_RCP.ilp64` | 0→3.968，1→3.998，2→7.937，3→4.0，4→11.905，10→15.999 |
| `per_scheduler_placement.MUFU_RCP.ilp8` | 0→3.764，1→3.989，2→7.529，3→4.0，10→15.958，11→15.997 |

<a id="per-scheduler-placement-rates"></a>

## per scheduler placement rates

| 物理量或条件 | 值、单位与证据等级 | 条件与时间窗 |
| --- | --- | --- |
| per scheduler placement / FFMA / ilp64[0] | 25.262 未确定 | — |
| per scheduler placement / FFMA / ilp8[0] | 11.129 未确定 | — |

<a id="sched-remaining-rates"></a>

## sched_remaining 的参数与测量口径

| 物理量或条件 | 值、单位与证据等级 | 条件与时间窗 |
| --- | --- | --- |
| sched remaining / S1 issuer split speedup | x 无单标量，实测 | [b300] |
| sched remaining / S2 3warp degradation x | 无单标量，实测 | [nrep=64000, b300] |
| sched remaining / S3 mma queue credit depth | 5 条 in-flight 实测 | [b300] |
| sched remaining / S4 flow control penalty cyc | cyc 无单标量，实测 | [b300] |
| sched remaining / S4 flow control penalty cyc / by mechanism / ld volatile shared poll high freq | 143.0 未确定 | — |
| sched remaining / S4 flow control penalty cyc / by mechanism / ld volatile shared poll low freq | 120.0 未确定 | — |
| sched remaining / S4 flow control penalty cyc / by mechanism / mbar ping pong round trip | 487.0 未确定 | — |
| sched remaining / S4 flow control penalty cyc / by mechanism / mbar test wait hit | 50.0 未确定 | — |
| sched remaining / S4 flow control penalty cyc / by mechanism / mbar try wait hit | 31.7 未确定 | — |
| sched remaining / S4 flow control penalty cyc / by mechanism / mbar try wait hw suspend miss | 7772.0 未确定 | — |
| sched remaining / S4 flow control penalty cyc / by mechanism / named bar arrive | 29.0 未确定 | — |
| sched remaining / S4 flow control penalty cyc / by mechanism / named bar round trip | 38.0 未确定 | — |
| sched remaining / S4 flow control penalty cyc / by mechanism / pure for | 0.0 未确定 | — |
| sched remaining / S6 rotation depth helps | false 实测 | [b300] |
| sched remaining / S7 cyc per mma vs n | cyc_per_mma 无单标量，实测 | [b300] |

<a id="sched-issue-conditions"></a>

## sched issue · 测量与输入条件

先匹配激活的 warp、scheduler 及依赖链，再读每周期发射率，总活跃线程相同并不保证布局相同。

固定条件：未给定计时起止。

**历史微测，执行状态、拟合量与计数随各工况列示**

| 操作、路径与输入条件 | 实测、拟合或缺项（随量标单位） | 执行资源、计数及静态 SASS |
| --- | --- | --- |
| FFMA_ILP32 · 实测 · S1_issuer_warp=1，S2_victim_warps=[2]，n_on_issuer_sched=0，S2_victim_scheds=[2]，S2_hits_issuer_sched=False，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 64.23；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 1.13；window_containment (ratio) = 0.02 | — |
| MUFU_chain(极低发射率对照P4) · 实测 · S1_issuer_warp=0，S2_victim_warps=[1, 2, 3, 4]，n_on_issuer_sched=1，S2_victim_scheds=[1, 2, 3, 0]，S2_hits_issuer_sched=True，victim_kind=MUFU_chain(极低发射率对照P4)，contained=True | cyc_per_mma (cyc/mma) = 64.18；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 42.15；window_containment (ratio) = 0.0 | — |
| none(baseline) · 实测 · S1_issuer_warp=0，n_on_issuer_sched=0，S2_hits_issuer_sched=False，victim_kind=none(baseline)，contained=True | cyc_per_mma (cyc/mma) = 64.21；degradation_x (ratio) = 1.0 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[4, 8]，n_on_issuer_sched=2，S2_victim_scheds=[0, 0]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 729.25；degradation_x (ratio) = 11.36；victim_cyc_per_instr (cyc/instr) = 2.11；window_containment (ratio) = 0.13 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=1，S2_victim_warps=[0, 2, 3, 4, 8, 12]，n_on_issuer_sched=0，S2_victim_scheds=[0, 2, 3, 0, 0, 0]，S2_hits_issuer_sched=False，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 64.23；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 2.63；window_containment (ratio) = 0.01 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[8]，n_on_issuer_sched=1，S2_victim_scheds=[0]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 435.92；degradation_x (ratio) = 6.79；victim_cyc_per_instr (cyc/instr) = 1.13；window_containment (ratio) = 0.15 | — |
| FFMA_ILP32 · 窗口未包住被测工作，只支持下界 · S1_issuer_warp=0，S2_victim_warps=[4, 8, 12]，n_on_issuer_sched=3，S2_victim_scheds=[0, 0, 0]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP32，contained=False | cyc_per_mma (cyc/mma) = 7980.22；degradation_x (ratio) = 124.29；victim_cyc_per_instr (cyc/instr) = 3.09；window_containment (ratio) = 1.01 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=1，S2_victim_warps=[0, 2, 3, 4]，n_on_issuer_sched=0，S2_victim_scheds=[0, 2, 3, 0]，S2_hits_issuer_sched=False，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 64.23；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 1.62；window_containment (ratio) = 0.01 | — |
| FFMA_ILP32 · 窗口未包住被测工作，只支持下界 · S1_issuer_warp=0，S2_victim_warps=[4, 8, 12]，n_on_issuer_sched=3，S2_victim_scheds=[0, 0, 0]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP32，contained=False，nrep=256000 | cyc_per_mma (cyc/mma) = 31728.01；degradation_x (ratio) = 494.2；victim_cyc_per_instr (cyc/instr) = 3.09；window_containment (ratio) = 1.0 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[1, 2, 3, 5, 6, 7, 9, 10, 11]，n_on_issuer_sched=0，S2_victim_scheds=[1, 2, 3, 1, 2, 3, 1, 2, 3]，S2_hits_issuer_sched=False，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 64.23；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 3.09；window_containment (ratio) = 0.01 | — |
| FFMA_ILP1(低发射率对照P4) · 实测 · S1_issuer_warp=0，S2_victim_warps=[1, 2, 3, 4]，n_on_issuer_sched=1，S2_victim_scheds=[1, 2, 3, 0]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP1(低发射率对照P4)，contained=True | cyc_per_mma (cyc/mma) = 64.15；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 4.09；window_containment (ratio) = 0.01 | — |
| MUFU_chain(极低发射率对照P4) · 实测 · S1_issuer_warp=0，S2_victim_warps=[4]，n_on_issuer_sched=1，S2_victim_scheds=[0]，S2_hits_issuer_sched=True，victim_kind=MUFU_chain(极低发射率对照P4)，contained=True | cyc_per_mma (cyc/mma) = 64.17；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 42.15；window_containment (ratio) = 0.0 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[5, 9, 13]，n_on_issuer_sched=0，S2_victim_scheds=[1, 1, 1]，S2_hits_issuer_sched=False，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 64.23；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 3.09；window_containment (ratio) = 0.01 | — |
| IMAD_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[4]，n_on_issuer_sched=1，S2_victim_scheds=[0]，S2_hits_issuer_sched=True，victim_kind=IMAD_ILP32，contained=True | cyc_per_mma (cyc/mma) = 65.08；degradation_x (ratio) = 1.01；victim_cyc_per_instr (cyc/instr) = 2.1；window_containment (ratio) = 0.01 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[1, 2, 3, 5, 6, 7]，n_on_issuer_sched=0，S2_victim_scheds=[1, 2, 3, 1, 2, 3]，S2_hits_issuer_sched=False，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 64.23；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 2.11；window_containment (ratio) = 0.01 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[1…15]，n_on_issuer_sched=3，S2_victim_scheds=[1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 7980.23；degradation_x (ratio) = 124.29；victim_cyc_per_instr (cyc/instr) = 3.33；window_containment (ratio) = 0.74 | — |
| ld.shared.v4 · 实测 · S1_issuer_warp=0，S2_victim_warps=[1, 2, 3, 4]，n_on_issuer_sched=1，S2_victim_scheds=[1, 2, 3, 0]，S2_hits_issuer_sched=True，victim_kind=ld.shared.v4，contained=True | cyc_per_mma (cyc/mma) = 67.1；degradation_x (ratio) = 1.04；victim_cyc_per_instr (cyc/instr) = 2.62；window_containment (ratio) = 0.01 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[1, 2, 3]，n_on_issuer_sched=0，S2_victim_scheds=[1, 2, 3]，S2_hits_issuer_sched=False，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 64.23；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 1.13；window_containment (ratio) = 0.02 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[1, 2, 3, 5]，n_on_issuer_sched=0，S2_victim_scheds=[1, 2, 3, 1]，S2_hits_issuer_sched=False，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 64.24；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 1.62；window_containment (ratio) = 0.01 | — |
| ld.shared.v4 · 实测 · S1_issuer_warp=0，S2_victim_warps=[1, 2, 3, 5]，n_on_issuer_sched=0，S2_victim_scheds=[1, 2, 3, 1]，S2_hits_issuer_sched=False，victim_kind=ld.shared.v4，contained=True | cyc_per_mma (cyc/mma) = 67.27；degradation_x (ratio) = 1.05；victim_cyc_per_instr (cyc/instr) = 2.72；window_containment (ratio) = 0.01 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[1…5]，n_on_issuer_sched=1，S2_victim_scheds=[1, 2, 3, 0, 1]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 435.71；degradation_x (ratio) = 6.79；victim_cyc_per_instr (cyc/instr) = 1.52；window_containment (ratio) = 0.08 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[4]，n_on_issuer_sched=1，S2_victim_scheds=[0]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 435.92；degradation_x (ratio) = 6.79；victim_cyc_per_instr (cyc/instr) = 1.13；window_containment (ratio) = 0.15 | — |
| IMAD_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[1, 2, 3, 4]，n_on_issuer_sched=1，S2_victim_scheds=[1, 2, 3, 0]，S2_hits_issuer_sched=True，victim_kind=IMAD_ILP32，contained=True | cyc_per_mma (cyc/mma) = 65.08；degradation_x (ratio) = 1.01；victim_cyc_per_instr (cyc/instr) = 2.1；window_containment (ratio) = 0.01 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=0，S2_victim_warps=[4, 5, 6, 7]，n_on_issuer_sched=1，S2_victim_scheds=[0, 1, 2, 3]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 435.88；degradation_x (ratio) = 6.79；victim_cyc_per_instr (cyc/instr) = 1.13；window_containment (ratio) = 0.15 | — |
| FFMA_ILP1(低发射率对照P4) · 实测 · S1_issuer_warp=0，S2_victim_warps=[4]，n_on_issuer_sched=1，S2_victim_scheds=[0]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP1(低发射率对照P4)，contained=True | cyc_per_mma (cyc/mma) = 64.16；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 4.09；window_containment (ratio) = 0.01 | — |
| ld.shared.v4 · 实测 · S1_issuer_warp=0，S2_victim_warps=[4]，n_on_issuer_sched=1，S2_victim_scheds=[0]，S2_hits_issuer_sched=True，victim_kind=ld.shared.v4，contained=True | cyc_per_mma (cyc/mma) = 65.94；degradation_x (ratio) = 1.03；victim_cyc_per_instr (cyc/instr) = 1.99；window_containment (ratio) = 0.01 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=1，S2_victim_warps=[5]，n_on_issuer_sched=1，S2_victim_scheds=[1]，S2_hits_issuer_sched=True，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 435.71；degradation_x (ratio) = 6.78；victim_cyc_per_instr (cyc/instr) = 1.13；window_containment (ratio) = 0.15 | — |
| FFMA_ILP32 · 实测 · S1_issuer_warp=1，S2_victim_warps=[0]，n_on_issuer_sched=0，S2_victim_scheds=[0]，S2_hits_issuer_sched=False，victim_kind=FFMA_ILP32，contained=True | cyc_per_mma (cyc/mma) = 64.22；degradation_x (ratio) = 1.0；victim_cyc_per_instr (cyc/instr) = 1.13；window_containment (ratio) = 0.02 | — |

<a id="sched-issue-missing-fields"></a>

## sched issue · 缺测字段及工况数

| 操作 | 未单列的物理量 | 对应工况数 |
| --- | --- | --- |
| none(baseline) | victim_cyc_per_instr、window_containment 为 null | 1 |

## 相关实验与规格

[B300 的硬件规格与适用条件](../../../../hardware/nvidia/E10001-b300-hardware-specifications.md) · [TMA bulk 发起、预取与完成](../memory/E20021-tensor-memory-accelerator-bulk-and-prefetch.md#issue-and-completion) · [具名 barrier 和 warp/CTA 参与者](E20034-named-barriers-warp-and-cta-participants.md#participants)
