# 各发射条件下的 MUFU.TANH

选择指令和活动 warp 后，先核独立累加器、掩码和共存负载。op/cyc/SM、elem/cyc/SM 与每 warp 的 cyc/unit 分母各自独立。循环回边中的代价包括控制指令。 [返回主题](instructions.md#units-mufu-tanh) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：执行单元=SFU(MUFU)；被测指令=MUFU.TANH；格式=fp32；共跑=exclusive；谓词=all-32-lane；探针=compute_units_ext.cu；驱动脚本=drive_compute_units_ext.py；GPU=1；阶段=table。

固定条件：未列计时窗；measured。

| 原操作、窗口与状态 | 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | 该工况的其他量 | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-8a055f208e52"></a>MUFU.TANH | 线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=64；依赖=all-independent | 15.874 | 15.874 | 8.0636 | 7.7025 | — | `get c:compute_units_ext/29854a51` · [未报告字段](#missing-1b6d320aba77) |
| <a id="v-e8021f1ee543"></a>MUFU.TANH<br>接近平稳吞吐 | 线程=1024；掩码=0xffffffff；活动 warp=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]；调度器=[0, 1, 2, 3]；独立累加器=8；依赖=all-independent | 16.0 | 16.0 | 64.0008 | 46.546 | — | `get c:compute_units_ext/2c74cf46` · [未报告字段](#missing-1b6d320aba77) |
| <a id="v-1c15c50791e0"></a>MUFU.TANH<br>斜率估计 | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=64；依赖=all-independent | 3.968 | 3.968 | 8.0012 | 7.7025 | fit/slope_cyc_per_warp_instr=8.0012 cyc/warp-instr；fit/intercept_cyc=3.992 cyc；fit/r2=1.0 R²；fit/points_nacc_vs_cyc_per_iter/0/0=8 independent accumulators；fit/points_nacc_vs_cyc_per_iter/0/1=68.004 cyc/iteration；fit/points_nacc_vs_cyc_per_iter/1/0=16 independent accumulators；fit/points_nacc_vs_cyc_per_iter/1/1=132.008 cyc/iteration；fit/points_nacc_vs_cyc_per_iter/2/0=32 independent accumulators；fit/points_nacc_vs_cyc_per_iter/2/1=260.0352 cyc/iteration；fit/points_nacc_vs_cyc_per_iter/3/0=64 independent accumulators；fit/points_nacc_vs_cyc_per_iter/3/1=516.0704 cyc/iteration；fit/physical_floor=1.0 cyc/warp-instr | `get c:compute_units_ext/7a39b292` · [未报告字段](#missing-1b6d320aba77) |
| <a id="v-6aceb717ca81"></a>MUFU.TANH<br>依赖链 · 斜率估计 | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=single-chain (slope-fit) | 1.778 | 1.778 | 18.0004 | 16.4575 | fit/r2=1.0 R²；latency_cyc=18.0 cyc；fit/slope_cyc_per_op=18.0 cyc/op；fit/intercept_loop_overhead_cyc=0.013 cyc；fit/points_chain_vs_cyc_per_iter/0/0=4 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/0/1=72.0128 cyc/iteration；fit/points_chain_vs_cyc_per_iter/1/0=8 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/1/1=144.0128 cyc/iteration；fit/points_chain_vs_cyc_per_iter/2/0=16 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/2/1=288.0128 cyc/iteration；fit/points_chain_vs_cyc_per_iter/3/0=32 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/3/1=576.0128 cyc/iteration | `get c:compute_units_ext/8cf187c9` · [未报告字段](#missing-5c86d41ae6f5) |

## 执行旁证与缺项

共同值：启动资源/spill_bytes = 0 B。

| 对应工况 | 状态 | 启动资源/regs_per_thread (reg32/thread) | 启动资源/threads (count) | 启动资源/regs_used_of_65536 (reg32) | sass/loop_instr_total (code instruction count) | sass/target_opcode_in_backedge (code instruction count) | sass/expected (code instruction count) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-18a27dc28d23"></a>`get c:compute_units_ext/29854a51` · [未报告字段](#missing-1b6d320aba77) | 核验 | 81 | 128 | 10368 | 67 | 64 | 64 |
| <a id="v-f0692147da97"></a>`get c:compute_units_ext/2c74cf46` · [未报告字段](#missing-1b6d320aba77) | 核验 | 22 | 1024 | 22528 | 11 | 8 | 8 |
| <a id="v-f15990bb24a8"></a>`get c:compute_units_ext/7a39b292` · [未报告字段](#missing-1b6d320aba77) | 核验 | 81 | 32 | 2592 | 67 | 64 | 64 |
| <a id="v-f73a5d257142"></a>`get c:compute_units_ext/8cf187c9` · [未报告字段](#missing-5c86d41ae6f5) | 核验 | 20 | 32 | 640 | 35 | 32 | 32 |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-1b6d320aba77"></a>MUFU.TANH | coexist_degradation、latency_cyc、pct_of_structural_limit 为 null | 3 |
| <a id="missing-5c86d41ae6f5"></a>MUFU.TANH | coexist_degradation、pct_of_structural_limit 为 null | 1 |
