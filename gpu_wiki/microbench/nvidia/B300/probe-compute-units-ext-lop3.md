# 各发射条件下的 LOP3

选择指令和活动 warp 后，先核独立累加器、掩码和共存负载。op/cyc/SM、elem/cyc/SM 与每 warp 的 cyc/unit 分母各自独立。循环回边中的代价包括控制指令。 [返回主题](instructions.md#units-lop3) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：执行单元=INT-ALU；被测指令=LOP3；格式=int32；谓词=all-32-lane；探针=compute_units_ext.cu；驱动脚本=drive_compute_units_ext.py；GPU=1。

**sched**

固定条件：未列计时窗；共跑=exclusive；阶段=sched。

| 原操作、窗口与状态 | 操作数、并发及工作集 | 所测量与读数 | 授权查询 |
| --- | --- | --- | --- |
| <a id="v-6b104530ef77"></a>LOP3<br>measured | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=all-independent | throughput_op_per_cyc_sm=9.845 op/cyc/SM；elem_per_cyc_sm=9.845 elem/cyc/SM；issue_occupancy_cyc_per_unit_per_warp=3.2504 cyc/unit/warp；cyc_per_loop_instr=2.3639 cyc/loop-instr | `get c:compute_units_ext/05954693` · [未报告字段](#missing-083b6925365e) |
| <a id="v-93eba281e688"></a>LOP3<br>measured | 线程=288；掩码=0x111；活动 warp=[0, 4, 8]；调度器=[0]；独立累加器=1；依赖=single-chain | throughput_op_per_cyc_sm=3.877 op/cyc/SM；elem_per_cyc_sm=3.877 elem/cyc/SM；issue_occupancy_cyc_per_unit_per_warp=24.7605 cyc/unit/warp；cyc_per_loop_instr=6.1901 cyc/loop-instr | `get c:compute_units_ext/40b0d29c` · [未报告字段](#missing-083b6925365e) |
| <a id="v-1aaedded89d3"></a>LOP3<br>measured | 线程=160；掩码=0x11；活动 warp=[0, 4]；调度器=[0]；独立累加器=1；依赖=single-chain | throughput_op_per_cyc_sm=2.783 op/cyc/SM；elem_per_cyc_sm=2.783 elem/cyc/SM；issue_occupancy_cyc_per_unit_per_warp=23.0005 cyc/unit/warp；cyc_per_loop_instr=5.7501 cyc/loop-instr | `get c:compute_units_ext/61110397` · [未报告字段](#missing-083b6925365e) |
| <a id="v-e4f0daac142f"></a>LOP3<br>measured | 线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=1；依赖=single-chain | throughput_op_per_cyc_sm=2.783 op/cyc/SM；elem_per_cyc_sm=2.783 elem/cyc/SM；issue_occupancy_cyc_per_unit_per_warp=23.0004 cyc/unit/warp；cyc_per_loop_instr=5.7501 cyc/loop-instr | `get c:compute_units_ext/c74fd1c3` · [未报告字段](#missing-083b6925365e) |
| <a id="v-1f4cb0feccaf"></a>LOP3<br>阻塞或无有效目标数 | 线程=928；掩码=0x11111111；活动 warp=[0, 4, 8, 12, 16, 20, 24, 28]；调度器=[0]；独立累加器=64；依赖=all-independent | 源格只有状态、执行旁证或探针返回量 | `get c:compute_units_ext/52d9afd5` · [未报告字段](#missing-4d6e2a12619c) |
| <a id="v-f335c78086f1"></a>LOP3<br>measured | 线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=64；依赖=all-independent | throughput_op_per_cyc_sm=28.631 op/cyc/SM；elem_per_cyc_sm=28.631 elem/cyc/SM；issue_occupancy_cyc_per_unit_per_warp=2.2354 cyc/unit/warp；cyc_per_loop_instr=2.1039 cyc/loop-instr | `get c:compute_units_ext/68edc543` · [未报告字段](#missing-083b6925365e) |
| <a id="v-901594c90cc0"></a>LOP3<br>measured | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=64；依赖=all-independent | throughput_op_per_cyc_sm=14.315 op/cyc/SM；elem_per_cyc_sm=14.315 elem/cyc/SM；issue_occupancy_cyc_per_unit_per_warp=2.2354 cyc/unit/warp；cyc_per_loop_instr=2.1039 cyc/loop-instr | `get c:compute_units_ext/f02fde33` · [未报告字段](#missing-083b6925365e) |
| <a id="v-4e667074dc6e"></a>LOP3<br>measured | 线程=160；掩码=0x11；活动 warp=[0, 4]；调度器=[0]；独立累加器=64；依赖=all-independent | throughput_op_per_cyc_sm=15.991 op/cyc/SM；elem_per_cyc_sm=15.991 elem/cyc/SM；issue_occupancy_cyc_per_unit_per_warp=4.0022 cyc/unit/warp；cyc_per_loop_instr=3.7668 cyc/loop-instr | `get c:compute_units_ext/f361bff5` · [未报告字段](#missing-083b6925365e) |

**独立累加器**

固定条件：未列计时窗；measured；LOP3；共跑=exclusive；阶段=ilp。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | 授权查询 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-c6b8c796f863"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=32；依赖=all-independent | 12.957 | 12.957 | 2.4697 | 2.1953 | `get c:compute_units_ext/0a39a97c` · [未报告字段](#missing-083b6925365e) |
| <a id="v-6a604f47f0be"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=1；依赖=single-chain | 2.783 | 2.783 | 23.0004 | 5.7501 | `get c:compute_units_ext/24094a73` · [未报告字段](#missing-083b6925365e) |
| <a id="v-6863a209e221"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=4；依赖=all-independent | 10.239 | 10.239 | 6.2504 | 3.5717 | `get c:compute_units_ext/261af984` · [未报告字段](#missing-083b6925365e) |
| <a id="v-ba2e443f1061"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=all-independent | 5.12 | 5.12 | 6.2504 | 3.5717 | `get c:compute_units_ext/289886ed` · [未报告字段](#missing-083b6925365e) |
| <a id="v-8226059c6b51"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=8；依赖=all-independent | 19.69 | 19.69 | 3.2504 | 2.3639 | `get c:compute_units_ext/734f2665` · [未报告字段](#missing-083b6925365e) |
| <a id="v-dc962b104f13"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=2；依赖=all-independent | 2.783 | 2.783 | 11.5004 | 4.6002 | `get c:compute_units_ext/88bc8a74` · [未报告字段](#missing-083b6925365e) |
| <a id="v-d9110bf985dd"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=2；依赖=all-independent | 5.565 | 5.565 | 11.5004 | 4.6002 | `get c:compute_units_ext/9b6f5a7a` · [未报告字段](#missing-083b6925365e) |
| <a id="v-3516a2e09f8b"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=all-independent | 9.845 | 9.845 | 3.2504 | 2.3639 | `get c:compute_units_ext/c6e42293` · [未报告字段](#missing-083b6925365e) |
| <a id="v-1b48867059b1"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=16；依赖=all-independent | 10.892 | 10.892 | 2.9379 | 2.3503 | `get c:compute_units_ext/eb8c18a0` · [未报告字段](#missing-083b6925365e) |
| <a id="v-943c636c6700"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=16；依赖=all-independent | 21.784 | 21.784 | 2.9379 | 2.3503 | `get c:compute_units_ext/2aa71385` · [未报告字段](#missing-083b6925365e) |
| <a id="v-1444652aaf69"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=64；依赖=all-independent | 28.631 | 28.631 | 2.2354 | 2.1039 | `get c:compute_units_ext/7dd2f6b2` · [未报告字段](#missing-083b6925365e) |
| <a id="v-c17e3d977465"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=32；依赖=all-independent | 25.914 | 25.914 | 2.4697 | 2.1953 | `get c:compute_units_ext/c8f8c276` · [未报告字段](#missing-083b6925365e) |
| <a id="v-74c2a65ebf45"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=64；依赖=all-independent | 14.315 | 14.315 | 2.2354 | 2.1039 | `get c:compute_units_ext/fb783495` · [未报告字段](#missing-083b6925365e) |

**共存负载**

固定条件：未列计时窗；measured；LOP3；独立累加器=8；依赖=all-independent；阶段=coex。

共同值：共存/over_control_x = 1.0 ratio。

同一格的值依表头顺序排列。— 表示该工况未给此项。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) / issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) / 共存/solo_cyc_per_unit (cyc/unit) | 共存/coex_cyc_per_unit (cyc/unit) / 共存/degradation_x (ratio) / 共存/neutral_control_x (ratio) | 共存/solo_op_per_cyc_sm (op/cyc/SM) / 共存/coex_op_per_cyc_sm (op/cyc/SM) / 共存/window_overlap (ratio) | 共存/summed_vs_best_solo (ratio) | 授权查询 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-5e1e34cb3efc"></a>线程=512；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with DADD-depchain(neutral) (A1s0_B3s0) | 9.051 / 3.5356 / 3.2511 | 3.5356 / 1.0875088431607765 / 1.0875088431607765 | 9.843 / 9.051 / 0.918 | 1.0905211825662908 | `get c:compute_units_ext/1bbaeeeb` · [未报告字段](#missing-19b83f48b8f7) |
| <a id="v-163f1d440fd7"></a>线程=128；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with DADD-depchain(neutral) (A1s0_B3s123) | 9.845 / 3.2504 / 3.2504 | 3.2504 / 1.0 / 1.0 | 9.845 / 9.845 / 1.0 | 1.1710512950736414 | `get c:compute_units_ext/cc899006` · [未报告字段](#missing-19b83f48b8f7) |
| <a id="v-c2f4b68a521c"></a>线程=128；掩码=0xe；活动 warp=[1, 2, 3]；调度器=[1, 2, 3]；共跑=with FFMA (A1s0_B3s123) | 29.534 / 3.2505 / 3.2505 | 3.2505 / 1.0 / 1.0 | 29.534 / 29.534 / 1.0 | 1.376819936344552 | `get c:compute_units_ext/33e0f31e` · [未报告字段](#missing-19b83f48b8f7) |

**table**

| 原操作、窗口与状态 | 操作数、并发及工作集 | 所测量与读数 | 授权查询 |
| --- | --- | --- | --- |
| <a id="v-2677d8c536bc"></a>LOP3<br>未列计时窗；measured；依赖链 · 斜率估计 | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=single-chain (slope-fit)；共跑=exclusive；阶段=table | throughput_op_per_cyc_sm=7.314 op/cyc/SM；elem_per_cyc_sm=7.314 elem/cyc/SM；latency_cyc=4.161 cyc；issue_occupancy_cyc_per_unit_per_warp=4.3753 cyc/unit/warp；cyc_per_loop_instr=3.8892 cyc/loop-instr；fit/slope_cyc_per_op=4.1608 cyc/op；fit/intercept_loop_overhead_cyc=6.097 cyc；fit/r2=0.99936 R²；fit/points_chain_vs_cyc_per_iter/0/0=4 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/0/1=24.0104 cyc/iteration；fit/points_chain_vs_cyc_per_iter/1/0=8 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/1/1=39.0104 cyc/iteration；fit/points_chain_vs_cyc_per_iter/2/0=16 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/2/1=71.0096 cyc/iteration；fit/points_chain_vs_cyc_per_iter/3/0=32 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/3/1=140.0096 cyc/iteration | `get c:compute_units_ext/8996d9b3` · [未报告字段](#missing-9743b687ccda) |

## 执行旁证与缺项

共同值：启动资源/spill_bytes = 0 B。

| 对应工况 | 状态 | 启动资源/regs_per_thread (reg32/thread) | 启动资源/threads (count) | 启动资源/regs_used_of_65536 (reg32) | 该工况的其他量 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-87ee7272437f"></a>`get c:compute_units_ext/05954693` · [未报告字段](#missing-083b6925365e) | 核验 | 22 | 32 | 704 | sass/loop_instr_total=11 code instruction count；sass/target_opcode_in_backedge=8 code instruction count；sass/expected=8 code instruction count |
| <a id="v-de90aa960105"></a>`get c:compute_units_ext/0a39a97c` · [未报告字段](#missing-083b6925365e) | 核验 | 41 | 32 | 1312 | sass/loop_instr_total=36 code instruction count；sass/target_opcode_in_backedge=32 code instruction count；sass/expected=32 code instruction count |
| <a id="v-ec8407d6b0a5"></a>`get c:compute_units_ext/1bbaeeeb` · [未报告字段](#missing-19b83f48b8f7) | 核验 | 23 | 512 | 11776 | — |
| <a id="v-659b9f418cfa"></a>`get c:compute_units_ext/24094a73` · [未报告字段](#missing-083b6925365e) | 核验 | 20 | 64 | 1280 | sass/loop_instr_total=4 code instruction count；sass/target_opcode_in_backedge=1 code instruction count；sass/expected=1 code instruction count |
| <a id="v-e07fe23c7627"></a>`get c:compute_units_ext/261af984` · [未报告字段](#missing-083b6925365e) | 核验 | 20 | 64 | 1280 | sass/loop_instr_total=7 code instruction count；sass/target_opcode_in_backedge=4 code instruction count；sass/expected=4 code instruction count |
| <a id="v-e6cb940cd2a5"></a>`get c:compute_units_ext/289886ed` · [未报告字段](#missing-083b6925365e) | 核验 | 20 | 32 | 640 | sass/loop_instr_total=7 code instruction count；sass/target_opcode_in_backedge=4 code instruction count；sass/expected=4 code instruction count |
| <a id="v-9d2a3b2b8644"></a>`get c:compute_units_ext/40b0d29c` · [未报告字段](#missing-083b6925365e) | 核验 | 20 | 288 | 5760 | sass/loop_instr_total=4 code instruction count；sass/target_opcode_in_backedge=1 code instruction count；sass/expected=1 code instruction count |
| <a id="v-402b591f87bc"></a>`get c:compute_units_ext/61110397` · [未报告字段](#missing-083b6925365e) | 核验 | 20 | 160 | 3200 | sass/loop_instr_total=4 code instruction count；sass/target_opcode_in_backedge=1 code instruction count；sass/expected=1 code instruction count |
| <a id="v-fa421e5135fd"></a>`get c:compute_units_ext/734f2665` · [未报告字段](#missing-083b6925365e) | 核验 | 22 | 64 | 1408 | sass/loop_instr_total=11 code instruction count；sass/target_opcode_in_backedge=8 code instruction count；sass/expected=8 code instruction count |
| <a id="v-10cea2a8d2be"></a>`get c:compute_units_ext/88bc8a74` · [未报告字段](#missing-083b6925365e) | 核验 | 20 | 32 | 640 | sass/loop_instr_total=5 code instruction count；sass/target_opcode_in_backedge=2 code instruction count；sass/expected=2 code instruction count |
| <a id="v-a27088507b2d"></a>`get c:compute_units_ext/8996d9b3` · [未报告字段](#missing-9743b687ccda) | 核验 | 20 | 32 | 640 | sass/loop_instr_total=36 code instruction count；sass/target_opcode_in_backedge=32 code instruction count；sass/expected=32 code instruction count |
| <a id="v-b7ecb4d0b003"></a>`get c:compute_units_ext/9b6f5a7a` · [未报告字段](#missing-083b6925365e) | 核验 | 20 | 64 | 1280 | sass/loop_instr_total=5 code instruction count；sass/target_opcode_in_backedge=2 code instruction count；sass/expected=2 code instruction count |
| <a id="v-373b2cec2a2f"></a>`get c:compute_units_ext/c6e42293` · [未报告字段](#missing-083b6925365e) | 核验 | 22 | 32 | 704 | sass/loop_instr_total=11 code instruction count；sass/target_opcode_in_backedge=8 code instruction count；sass/expected=8 code instruction count |
| <a id="v-e2a891e859d8"></a>`get c:compute_units_ext/c74fd1c3` · [未报告字段](#missing-083b6925365e) | 核验 | 20 | 64 | 1280 | sass/loop_instr_total=4 code instruction count；sass/target_opcode_in_backedge=1 code instruction count；sass/expected=1 code instruction count |
| <a id="v-439ecb97d608"></a>`get c:compute_units_ext/cc899006` · [未报告字段](#missing-19b83f48b8f7) | 核验 | 23 | 128 | 2944 | — |
| <a id="v-181c6125f4da"></a>`get c:compute_units_ext/eb8c18a0` · [未报告字段](#missing-083b6925365e) | 核验 | 29 | 32 | 928 | sass/loop_instr_total=20 code instruction count；sass/target_opcode_in_backedge=16 code instruction count；sass/expected=16 code instruction count |
| <a id="v-5b0d601d8721"></a>`get c:compute_units_ext/33e0f31e` · [未报告字段](#missing-19b83f48b8f7) | 核验 | 28 | 128 | 3584 | — |
| <a id="v-7f5a175fb370"></a>`get c:compute_units_ext/2aa71385` · [未报告字段](#missing-083b6925365e) | 核验 | 29 | 64 | 1856 | — |
| <a id="v-54c5e41cc885"></a>`get c:compute_units_ext/52d9afd5` · [未报告字段](#missing-4d6e2a12619c) | 核验 | 74 | 928 | — | 启动资源/regs_needed=68672 见原字段，未标独立单位；启动资源/regs_avail_per_sm=65536 见原字段，未标独立单位 |
| <a id="v-1830fab5e5e0"></a>`get c:compute_units_ext/68edc543` · [未报告字段](#missing-083b6925365e) | 核验 | 74 | 64 | 4736 | — |
| <a id="v-62c40892f7e6"></a>`get c:compute_units_ext/7dd2f6b2` · [未报告字段](#missing-083b6925365e) | 核验 | 74 | 64 | 4736 | — |
| <a id="v-3f2a3af57c1b"></a>`get c:compute_units_ext/c8f8c276` · [未报告字段](#missing-083b6925365e) | 核验 | 41 | 64 | 2624 | — |
| <a id="v-fea63324e34f"></a>`get c:compute_units_ext/f02fde33` · [未报告字段](#missing-083b6925365e) | 核验 | 74 | 32 | 2368 | — |
| <a id="v-8bb7a6f22ab9"></a>`get c:compute_units_ext/f361bff5` · [未报告字段](#missing-083b6925365e) | 核验 | 74 | 160 | 11840 | — |
| <a id="v-cc5fbccd0dcd"></a>`get c:compute_units_ext/fb783495` · [未报告字段](#missing-083b6925365e) | 核验 | 74 | 32 | 2368 | — |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-083b6925365e"></a>LOP3 | coexist_degradation、latency_cyc、pct_of_structural_limit 为 null | 20 |
| <a id="missing-19b83f48b8f7"></a>LOP3 | cyc_per_loop_instr、elem_per_cyc_sm、latency_cyc、pct_of_structural_limit、sass/confirmed 为 null | 3 |
| <a id="missing-9743b687ccda"></a>LOP3 | coexist_degradation、pct_of_structural_limit 为 null | 1 |
| <a id="missing-4d6e2a12619c"></a>LOP3 | U5_conc/warps_total、coexist_degradation、cyc_per_loop_instr、elem_per_cyc_sm、issue_occupancy_cyc_per_unit_per_warp、latency_cyc、pct_of_structural_limit、sass、throughput_op_per_cyc_sm 为 null | 1 |
