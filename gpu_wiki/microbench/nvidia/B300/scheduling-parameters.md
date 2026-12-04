# 同步与调度参数

[返回主题](instructions.md#quantity-sync-cost) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## mma_sync_path：按原下标读曲线

| 确切原字段 | 返回下标 → 原值 | 单位、来源与测量轴 | 回查一个实见点 |
| --- | --- | --- | --- |
| <a id="v-ada21d588416"></a>`mma_sync_path.aggregate_throughput.curve` | 0→249.7，1→499.0，2→996.8，3→1013.7，4→1015.3 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/mma_sync_path.aggregate_throughput.curve[0]` · `q:arch/mma_sync_path.aggregate_throughput.curve` + 表内方括号下标 |

## scheduler_sharing：按原下标读曲线

| 确切原字段 | 返回下标 → 原值 | 单位、来源与测量轴 | 回查一个实见点 |
| --- | --- | --- | --- |
| <a id="v-75658ebe5de5"></a>`scheduler_sharing.dose_curve.curve` | 0→1.0，1→6.79，2→11.36，3→124.29 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/scheduler_sharing.dose_curve.curve[0]` · `q:arch/scheduler_sharing.dose_curve.curve` + 表内方括号下标 |

## sync_cost：按原下标读曲线

| 确切原字段 | 返回下标 → 原值 | 单位、来源与测量轴 | 回查一个实见点 |
| --- | --- | --- | --- |
| <a id="v-9eb99b2d8b6b"></a>`sync_cost.grid_barrier.handwritten_vs_cooperative_x.curve.items` | 0→0.371，1→0.372，2→0.574，3→0.575，4→0.62，5→0.643，6→0.655，7→0.687，8→0.657，9→0.863，10→1.237，11→1.538，12→1.401 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown &#124; 源表数组中的一个投影；须按相应轴和量名解释 · 设备 globaltimer 记录 CTA 时段；该组还用 host event 对照端到端时间。不同字段可能是测得、两点模型或不可直接归因的代理。 | `get q:arch/sync_cost.grid_barrier.handwritten_vs_cooperative_x.curve.items[0]` · `q:arch/sync_cost.grid_barrier.handwritten_vs_cooperative_x.curve.items` + 表内方括号下标 |
| <a id="v-66e3c59a1f34"></a>`sync_cost.grid_barrier.round_trip_cyc.curve.items` | 0→2495.0，1→2490.6，2→2431.6，3→2378.5，4→2336.1，5→2379.6，6→2392.2，7→2288.0，8→2392.4，9→2428.9，10→3237.5，11→4975.9，12→11803.6 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown &#124; 源表数组中的一个投影；须按相应轴和量名解释 · 设备 globaltimer 记录 CTA 时段；该组还用 host event 对照端到端时间。不同字段可能是测得、两点模型或不可直接归因的代理。 | `get q:arch/sync_cost.grid_barrier.round_trip_cyc.curve.items[0]` · `q:arch/sync_cost.grid_barrier.round_trip_cyc.curve.items` + 表内方括号下标 |
| <a id="v-095077bb582f"></a>`sync_cost.grid_barrier.round_trip_cyc_handwritten.curve.items` | 0→926.7，1→926.6，2→1396.2，3→1367.6，4→1447.6，5→1529.4，6→1566.4，7→1571.2，8→1573.0，9→2096.3，10→4003.9，11→7653.2，12→16542.3 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown &#124; 源表数组中的一个投影；须按相应轴和量名解释 · 设备 globaltimer 记录 CTA 时段；该组还用 host event 对照端到端时间。不同字段可能是测得、两点模型或不可直接归因的代理。 | `get q:arch/sync_cost.grid_barrier.round_trip_cyc_handwritten.curve.items[0]` · `q:arch/sync_cost.grid_barrier.round_trip_cyc_handwritten.curve.items` + 表内方括号下标 |
| <a id="v-76981b58107a"></a>`sync_cost.named_barrier.round_trip_cyc.scaling.curve` | 0→36，1→38，2→98 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown &#124; 源表数组中的一个投影；须按相应轴和量名解释 · 按同步原语及线程/CTA 范围回到原行；含发射、完成和 ID 容量等不同量。 | `get q:arch/sync_cost.named_barrier.round_trip_cyc.scaling.curve[0]` · `q:arch/sync_cost.named_barrier.round_trip_cyc.scaling.curve` + 表内方括号下标 |

## fence_cost 的参数与测量口径

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-7d902f4f590e"></a>`get q:arch/fence_cost.fence_acq_rel_gpu` | 265 measured | — |
| <a id="v-41bba85a9825"></a>`get q:arch/fence_cost.fence_proxy_async` | 145 clk measured | [gpu 265] |
| <a id="v-5ecea0db1ba4"></a>`get q:arch/fence_cost.fence_proxy_async_global` | 4.0 clk measured | — |
| <a id="v-c82aea4b0394"></a>`get q:arch/fence_cost.fence_sc_cta` | 8.0 measured | — |
| <a id="v-caf13b0e5c9b"></a>`get q:arch/fence_cost.fence_sc_sys` | 15835 measured | — |
| <a id="v-81b46afd6346"></a>`get q:arch/fence_cost.proxy_fence_necessity` | "redundant" measured | — |
| <a id="v-f36779ea7202"></a>`get q:arch/fence_cost.tcgen05_fence_necessity` | "not-required" measured | [B300] |

## mma_sync_path 的参数与测量口径

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-b0d82ebdf99c"></a>`get q:arch/mma_sync_path.tcgen05_launch_overhead_cyc` | 579 measured | [m16n8k16, SASS] |

## scheduler_sharing 的参数与测量口径

原条件与窗口：[nrep=64000, GPU2]

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-a6079f05603d"></a>`get q:arch/scheduler_sharing.dose_curve` | ×(mma 退化倍数) 无单标量；measured |
| <a id="v-7acdc294ba58"></a>`get q:arch/scheduler_sharing.free_pileup_on_other_schedulers` | true measured |
| <a id="v-eea548577e5e"></a>`get q:arch/scheduler_sharing.issue_rate_threshold` | 无单标量；measured |
| <a id="v-ac91d3d4a167"></a>`get q:arch/scheduler_sharing.mechanism` | "only_warps_on_issuer_own_scheduler_matter" measured |
| <a id="v-106d8deb2ea8"></a>`get q:arch/scheduler_sharing.penalty_per_colocated_warp_x` | 6.79 ×(cyc/mma 相对 64.21 的倍数) measured |

## sync_cost 的参数与测量口径

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-54b3ed463f5f"></a>`get q:arch/sync_cost.cluster_barrier.round_trip_cyc` | 356.46 cyc/barrier measured &#124; round_trip_cyc | 按同步原语及线程/CTA 范围回到原行；含发射、完成和 ID 容量等不同量。 |
| <a id="v-9223f619672a"></a>`get q:arch/sync_cost.cluster_barrier.semantics_acquire_only` | true measured &#124; semantics_acquire_only | 按同步原语及线程/CTA 范围回到原行；含发射、完成和 ID 容量等不同量。 |
| <a id="v-aac43de35c52"></a>`get q:arch/sync_cost.cross_kernel.dispatch_rate_cta_per_us` | 1956 CTA/us proxy &#124; dispatch_rate_cta_per_us | 设备 globaltimer 记录 CTA 时段；该组还用 host event 对照端到端时间。不同字段可能是测得、两点模型或不可直接归因的代理。 |
| <a id="v-9d6d09e94470"></a>`get q:arch/sync_cost.cross_kernel.round_trip_cyc` | 4562 cyc measured &#124; round_trip_cyc | 设备 globaltimer 记录 CTA 时段；该组还用 host event 对照端到端时间。不同字段可能是测得、两点模型或不可直接归因的代理。 |
| <a id="v-aae602d54681"></a>`get q:arch/sync_cost.cross_kernel.round_trip_with_host_sync_cyc` | 19845 cyc measured &#124; round_trip_with_host_sync_cyc | 设备 globaltimer 记录 CTA 时段；该组还用 host event 对照端到端时间。不同字段可能是测得、两点模型或不可直接归因的代理。 |
| <a id="v-d9f84b5124fb"></a>`get q:arch/sync_cost.cta_barrier.round_trip_cyc` | 38 measured &#124; round_trip_cyc | 按同步原语及线程/CTA 范围回到原行；含发射、完成和 ID 容量等不同量。 |
| <a id="v-a68a59a7caea"></a>`get q:arch/sync_cost.grid_barrier.floor_round_trip_cyc` | 3309 cyc measured &#124; floor_round_trip_cyc | 同类 burst 扫 R1–32 与 warp1/2/4；TMEM store 在末尾 wait::st，共享读不需异步完成通知。 |
| <a id="v-adad4f725ba1"></a>`get q:arch/sync_cost.grid_barrier.handwritten_vs_cooperative_x` | null 无单标量；unknown &#124; 源投影没有单一数值 | 设备 globaltimer 记录 CTA 时段；该组还用 host event 对照端到端时间。不同字段可能是测得、两点模型或不可直接归因的代理。 |
| <a id="v-4ad5d4792205"></a>`get q:arch/sync_cost.grid_barrier.round_trip_cyc` | null cyc 无单标量；unknown &#124; 源投影没有单一数值 | 设备 globaltimer 记录 CTA 时段；该组还用 host event 对照端到端时间。不同字段可能是测得、两点模型或不可直接归因的代理。 |
| <a id="v-9e1ac0de0835"></a>`get q:arch/sync_cost.grid_barrier.round_trip_cyc_handwritten` | null cyc 无单标量；unknown &#124; 源投影没有单一数值 | 设备 globaltimer 记录 CTA 时段；该组还用 host event 对照端到端时间。不同字段可能是测得、两点模型或不可直接归因的代理。 |
| <a id="v-b617426a5b4f"></a>`get q:arch/sync_cost.mapa.issue_occupancy_cyc` | 13.0 cyc/op measured &#124; 发起者占用周期 | 按同步原语及线程/CTA 范围回到原行；含发射、完成和 ID 容量等不同量。 |
| <a id="v-a85ecdd4cd52"></a>`get q:arch/sync_cost.named_barrier.arrive_only_cyc` | 29 measured &#124; arrive_only_cyc | 按同步原语及线程/CTA 范围回到原行；含发射、完成和 ID 容量等不同量。 |
| <a id="v-17815d693906"></a>`get q:arch/sync_cost.named_barrier.id_space` | 16 measured &#124; id_space | 按同步原语及线程/CTA 范围回到原行；含发射、完成和 ID 容量等不同量。 |
| <a id="v-f361d0a1da74"></a>`get q:arch/sync_cost.named_barrier.round_trip_cyc` | 38 cyc measured &#124; round_trip_cyc | 按同步原语及线程/CTA 范围回到原行；含发射、完成和 ID 容量等不同量。 |
| <a id="v-6618333a1f00"></a>`get q:arch/sync_cost.named_barrier.subset_speedup_x` | 58.9 measured &#124; subset_speedup_x | 按同步原语及线程/CTA 范围回到原行；含发射、完成和 ID 容量等不同量。 |
