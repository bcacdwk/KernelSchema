# 各发射条件下的 FADD

选择指令和活动 warp 后，先核独立累加器、掩码和共存负载。op/cyc/SM、elem/cyc/SM 与每 warp 的 cyc/unit 分母各自独立。循环回边中的代价包括控制指令。 [返回主题](instructions.md#units-fadd) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：执行单元=FP32-ALU；被测指令=FADD；格式=fp32；共跑=exclusive；谓词=all-32-lane；探针=compute_units_ext.cu；驱动脚本=drive_compute_units_ext.py；GPU=1；阶段=table。

固定条件：未列计时窗；measured。

| 原操作、窗口与状态 | 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | pct_of_structural_limit (%) | 该工况的其他量 | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-3976f868822c"></a>FADD<br>依赖链 · 斜率估计 | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=single-chain (slope-fit) | 7.585 | 7.585 | 4.2191 | 3.8575 | 5.9 | latency_cyc=3.976 cyc；fit/slope_cyc_per_op=3.9761 cyc/op；fit/intercept_loop_overhead_cyc=7.621 cyc；fit/r2=0.99993 R²；fit/points_chain_vs_cyc_per_iter/0/0=4 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/0/1=24.0116 cyc/iteration；fit/points_chain_vs_cyc_per_iter/1/0=8 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/1/1=39.012 cyc/iteration；fit/points_chain_vs_cyc_per_iter/2/0=16 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/2/1=71.0112 cyc/iteration；fit/points_chain_vs_cyc_per_iter/3/0=32 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/3/1=135.0112 cyc/iteration | `get c:compute_units_ext/bddefaf5` · [未报告字段](#missing-7681f0166fff) |
| <a id="v-da79dcd9bea5"></a>FADD | 线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=64；依赖=all-independent | 107.69 | 107.69 | 1.1886 | 1.1354 | 84.1 | — | `get c:compute_units_ext/c528f061` · [未报告字段](#missing-cffd1a92f4ff) |
| <a id="v-7bbaa4580ef9"></a>FADD | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=64；依赖=all-independent | 26.922 | 26.922 | 0.9654 | 1.1354 | 21.0 | fit/r2=0.99744 R²；fit/slope_cyc_per_warp_instr=0.9654 cyc/warp-instr；fit/intercept_cyc=13.818 cyc；fit/points_nacc_vs_cyc_per_iter/0/0=8 independent accumulators；fit/points_nacc_vs_cyc_per_iter/0/1=23.004 cyc/iteration；fit/points_nacc_vs_cyc_per_iter/1/0=16 independent accumulators；fit/points_nacc_vs_cyc_per_iter/1/1=28.008 cyc/iteration；fit/points_nacc_vs_cyc_per_iter/2/0=32 independent accumulators；fit/points_nacc_vs_cyc_per_iter/2/1=44.032 cyc/iteration；fit/points_nacc_vs_cyc_per_iter/3/0=64 independent accumulators；fit/points_nacc_vs_cyc_per_iter/3/1=76.0704 cyc/iteration；fit/physical_floor=1.0 cyc/warp-instr | `get c:compute_units_ext/3e90c76f` · [未报告字段](#missing-cffd1a92f4ff) |

## 执行旁证与缺项

共同值：启动资源/spill_bytes = 0 B。

| 对应工况 | 状态 | 启动资源/regs_per_thread (reg32/thread) | 启动资源/threads (count) | 启动资源/regs_used_of_65536 (reg32) | sass/loop_instr_total (code instruction count) | sass/target_opcode_in_backedge (code instruction count) | sass/expected (code instruction count) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-beef4c6f3c2e"></a>`get c:compute_units_ext/bddefaf5` · [未报告字段](#missing-7681f0166fff) | 核验 | 20 | 32 | 640 | 35 | 32 | 32 |
| <a id="v-f6fea757f744"></a>`get c:compute_units_ext/c528f061` · [未报告字段](#missing-cffd1a92f4ff) | 核验 | 81 | 128 | 10368 | 67 | 64 | 64 |
| <a id="v-9a7aba4c1b87"></a>`get c:compute_units_ext/3e90c76f` · [未报告字段](#missing-cffd1a92f4ff) | 核验 | 81 | 32 | 2592 | — | — | — |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-7681f0166fff"></a>FADD | coexist_degradation 为 null | 1 |
| <a id="missing-cffd1a92f4ff"></a>FADD | coexist_degradation、latency_cyc 为 null | 2 |
