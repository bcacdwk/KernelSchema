# 各发射条件下的 PRMT

选择指令和活动 warp 后，先核独立累加器、掩码和共存负载。op/cyc/SM、elem/cyc/SM 与每 warp 的 cyc/unit 分母各自独立。循环回边中的代价包括控制指令。 [返回主题](instructions.md#units-prmt) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：执行单元=INT-ALU；被测指令=PRMT；格式=int32；共跑=exclusive；谓词=all-32-lane；探针=compute_units_ext.cu；驱动脚本=drive_compute_units_ext.py；GPU=1；阶段=table。

固定条件：未列计时窗；measured。

| 原操作、窗口与状态 | 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | 该工况的其他量 | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-a6b8080361ed"></a>PRMT<br>依赖链 · 斜率估计 | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=single-chain (slope-fit) | 7.211 | 7.211 | 4.4378 | 3.7371 | latency_cyc=4.074 cyc；fit/slope_cyc_per_op=4.0739 cyc/op；fit/intercept_loop_overhead_cyc=11.402 cyc；fit/r2=0.99994 R²；fit/points_chain_vs_cyc_per_iter/0/0=4 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/0/1=28.01 cyc/iteration；fit/points_chain_vs_cyc_per_iter/1/0=8 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/1/1=44.0104 cyc/iteration；fit/points_chain_vs_cyc_per_iter/2/0=16 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/2/1=76.0096 cyc/iteration；fit/points_chain_vs_cyc_per_iter/3/0=32 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/3/1=142.0096 cyc/iteration | `get c:compute_units_ext/3d9fd649` · [未报告字段](#missing-55b01143a8b3) |
| <a id="v-8b38ecfb0cd0"></a>PRMT | 线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=64；依赖=all-independent | 55.704 | 55.704 | 2.2979 | 1.9874 | — | `get c:compute_units_ext/5462ac0a` · [未报告字段](#missing-1b699c56154e) |
| <a id="v-dd9e71ee654c"></a>PRMT<br>接近平稳吞吐 | 线程=1024；掩码=0xffffffff；活动 warp=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]；调度器=[0, 1, 2, 3]；独立累加器=8；依赖=all-independent | 52.506 | 52.506 | 19.5024 | 10.4013 | — | `get c:compute_units_ext/a9a614ae` · [未报告字段](#missing-1b699c56154e) |
| <a id="v-bb81ad672448"></a>PRMT<br>斜率估计 | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=64；依赖=all-independent | 13.926 | 13.926 | 2.049 | 1.9874 | fit/r2=0.99899 R²；fit/slope_cyc_per_warp_instr=2.049 cyc/warp-instr；fit/intercept_cyc=16.557 cyc；fit/points_nacc_vs_cyc_per_iter/0/0=8 independent accumulators；fit/points_nacc_vs_cyc_per_iter/0/1=31.0032 cyc/iteration；fit/points_nacc_vs_cyc_per_iter/1/0=16 independent accumulators；fit/points_nacc_vs_cyc_per_iter/1/1=51.0064 cyc/iteration；fit/points_nacc_vs_cyc_per_iter/2/0=32 independent accumulators；fit/points_nacc_vs_cyc_per_iter/2/1=83.0304 cyc/iteration；fit/points_nacc_vs_cyc_per_iter/3/0=64 independent accumulators；fit/points_nacc_vs_cyc_per_iter/3/1=147.0656 cyc/iteration；fit/physical_floor=1.0 cyc/warp-instr | `get c:compute_units_ext/c9cbb1b9` · [未报告字段](#missing-1b699c56154e) |

## 执行旁证与缺项

共同值：启动资源/spill_bytes = 0 B。

| 对应工况 | 状态 | 启动资源/regs_per_thread (reg32/thread) | 启动资源/threads (count) | 启动资源/regs_used_of_65536 (reg32) | sass/loop_instr_total (code instruction count) | sass/target_opcode_in_backedge (code instruction count) | sass/expected (code instruction count) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-9b42fa6c1d51"></a>`get c:compute_units_ext/3d9fd649` · [未报告字段](#missing-55b01143a8b3) | 核验 | 20 | 32 | 640 | 38 | 32 | 32 |
| <a id="v-0696e1624db4"></a>`get c:compute_units_ext/5462ac0a` · [未报告字段](#missing-1b699c56154e) | 核验 | 77 | 128 | 9856 | 74 | 64 | 64 |
| <a id="v-38037474c2d3"></a>`get c:compute_units_ext/a9a614ae` · [未报告字段](#missing-1b699c56154e) | 核验 | 22 | 1024 | 22528 | 15 | 8 | 8 |
| <a id="v-3c3562403828"></a>`get c:compute_units_ext/c9cbb1b9` · [未报告字段](#missing-1b699c56154e) | 核验 | 77 | 32 | 2464 | 74 | 64 | 64 |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-55b01143a8b3"></a>PRMT | coexist_degradation、pct_of_structural_limit 为 null | 1 |
| <a id="missing-1b699c56154e"></a>PRMT | coexist_degradation、latency_cyc、pct_of_structural_limit 为 null | 3 |
