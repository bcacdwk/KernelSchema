# 各发射条件下的 HFMA2

选择指令和活动 warp 后，先核独立累加器、掩码和共存负载。op/cyc/SM、elem/cyc/SM 与每 warp 的 cyc/unit 分母各自独立。循环回边中的代价包括控制指令。 [返回主题](instructions.md#units-hfma2) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：执行单元=FP16x2-ALU(packed)；被测指令=HFMA2；格式=fp16x2(packed)；探针=compute_units_ext.cu；驱动脚本=drive_compute_units_ext.py；GPU=1。

**依赖链**

固定条件：未列计时窗；measured；HFMA2；共跑=exclusive；谓词=all-32-lane；阶段=chain。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | pct_of_structural_limit (%) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-055726075d7c"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=mixed(chain_len=4) | 12.486 | 24.972 | 2.5629 | 1.7829 | 9.8 | `get c:compute_units_ext/0204bbfc` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-06bf9b205391"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=mixed(chain_len=8) | 14.025 | 28.05 | 2.2817 | 1.7594 | 11.0 | `get c:compute_units_ext/19c997bc` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-eedf84cea26a"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=mixed(chain_len=8) | 13.126 | 26.252 | 2.4379 | 1.9028 | 10.3 | `get c:compute_units_ext/3620d05d` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-6b62a6f801ae"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=mixed(chain_len=8) | 6.563 | 13.127 | 4.8755 | 3.5458 | 5.1 | `get c:compute_units_ext/65fe3ce8` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-c91e14fffaa3"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=mixed(chain_len=2) | 2.783 | 5.565 | 11.5004 | 4.6002 | 2.2 | `get c:compute_units_ext/75d88875` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-2319a75b50b4"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=mixed(chain_len=4) | 4.923 | 9.846 | 6.5004 | 3.7145 | 3.8 | `get c:compute_units_ext/c9fdd55b` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-27ac6271b8cf"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=all-independent | 5.12 | 10.239 | 6.2504 | 3.5717 | 4.0 | `get c:compute_units_ext/db22da4e` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-4628eefda71a"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=4；依赖=all-independent | 20.479 | 40.957 | 6.2505 | 3.5717 | 16.0 | `get c:compute_units_ext/cb09c218` · [未报告字段](#missing-6a8e0e30d37e) |

**谓词与分歧**

| 原操作、窗口与状态 | 操作数、并发及工作集 | 所测量与读数 | 授权查询 |
| --- | --- | --- | --- |
| <a id="v-8b566aa8926a"></a>HFMA2<br>未列计时窗；measured | 线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=8；依赖=all-independent；共跑=exclusive；谓词=branch-divergent 4-way；阶段=div | throughput_op_per_cyc_sm=3.543 op/cyc/SM；elem_per_cyc_sm=7.086 elem/cyc/SM；issue_occupancy_cyc_per_unit_per_warp=36.1255 cyc/unit/warp；cyc_per_loop_instr=4.3788 cyc/loop-instr；pct_of_structural_limit=2.8 %；useful_lane_op_per_cyc_sm=3.543 useful lane-op/cyc/SM | `get c:compute_units_ext/0392596d` · [未报告字段](#missing-d6bd0ed062af) |

**独立累加器**

固定条件：未列计时窗；measured；HFMA2；共跑=exclusive；谓词=all-32-lane；阶段=ilp。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | pct_of_structural_limit (%) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-9f24dbd80b36"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=1；依赖=single-chain | 2.783 | 5.565 | 23.0004 | 5.7501 | 2.2 | `get c:compute_units_ext/16499f19` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-d91ea90b0f4f"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=all-independent | 5.12 | 10.239 | 6.2504 | 3.5717 | 4.0 | `get c:compute_units_ext/1e36cc3c` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-f505d9c4aad0"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=2；依赖=all-independent | 2.783 | 5.565 | 11.5004 | 4.6002 | 2.2 | `get c:compute_units_ext/726a5759` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-dc624daab208"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=2；依赖=all-independent | 5.565 | 11.13 | 11.5004 | 4.6002 | 4.3 | `get c:compute_units_ext/76e1e254` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-e3887d32f55b"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=all-independent | 7.757 | 15.514 | 4.1254 | 2.2002 | 6.1 | `get c:compute_units_ext/d631536a` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-b3089ab513c8"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=4；依赖=all-independent | 10.239 | 20.479 | 6.2504 | 3.5717 | 8.0 | `get c:compute_units_ext/ef7f6e91` · [未报告字段](#missing-6a8e0e30d37e) |

**sched**

固定条件：未列计时窗；measured；HFMA2；独立累加器=1；依赖=single-chain；共跑=exclusive；谓词=all-32-lane；阶段=sched。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | pct_of_structural_limit (%) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-b915096874ba"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1] | 2.783 | 5.565 | 23.0004 | 5.7501 | 2.2 | `get c:compute_units_ext/2cfaf9ef` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-2a35fc9f765b"></a>线程=160；掩码=0x11；活动 warp=[0, 4]；调度器=[0] | 2.783 | 5.565 | 23.0005 | 5.7501 | 2.2 | `get c:compute_units_ext/af472508` · [未报告字段](#missing-6a8e0e30d37e) |
| <a id="v-12e59f3216c6"></a>线程=288；掩码=0x111；活动 warp=[0, 4, 8]；调度器=[0] | 3.877 | 7.754 | 24.7605 | 6.1901 | 3.0 | `get c:compute_units_ext/b392ec6f` · [未报告字段](#missing-6a8e0e30d37e) |

**共存负载**

| 原操作、窗口与状态 | 操作数、并发及工作集 | 所测量与读数 | 授权查询 |
| --- | --- | --- | --- |
| <a id="v-baa09e0ad88b"></a>HFMA2<br>未列计时窗；measured | 线程=128；掩码=0xe；活动 warp=[1, 2, 3]；调度器=[1, 2, 3]；独立累加器=8；依赖=all-independent；共跑=with FFMA (A1s0_B3s123)；谓词=all-32-lane；阶段=coex | throughput_op_per_cyc_sm=23.269 op/cyc/SM；issue_occupancy_cyc_per_unit_per_warp=4.1256 cyc/unit/warp；pct_of_structural_limit=18.2 %；共存/solo_cyc_per_unit=4.1256 cyc/unit；共存/coex_cyc_per_unit=4.1256 cyc/unit；共存/degradation_x=1.0 ratio；共存/solo_op_per_cyc_sm=23.269 op/cyc/SM；共存/coex_op_per_cyc_sm=23.269 op/cyc/SM；共存/window_overlap=1.0 ratio；共存/summed_vs_best_solo=1.4782758176114144 ratio | `get c:compute_units_ext/c54e437d` · [未报告字段](#missing-49232f891048) |

## 执行旁证与缺项

共同值：启动资源/spill_bytes = 0 B。

| 对应工况 | 状态 | 启动资源/regs_per_thread (reg32/thread) | 启动资源/threads (count) | 启动资源/regs_used_of_65536 (reg32) | sass/loop_instr_total (code instruction count) | sass/target_opcode_in_backedge (code instruction count) | sass/expected (code instruction count) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-3682c63521ac"></a>`get c:compute_units_ext/0204bbfc` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 24 | 32 | 768 | 46 | 32 | 32 |
| <a id="v-585c6d359bc4"></a>`get c:compute_units_ext/0392596d` · [未报告字段](#missing-d6bd0ed062af) | 核验 | 24 | 128 | 3072 | 66 | 32 | 32 |
| <a id="v-62f2c35fb4c5"></a>`get c:compute_units_ext/16499f19` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 64 | 1280 | 4 | 1 | 1 |
| <a id="v-679fe2817d0b"></a>`get c:compute_units_ext/19c997bc` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 24 | 32 | 768 | 83 | 64 | 64 |
| <a id="v-087573c40252"></a>`get c:compute_units_ext/1e36cc3c` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 32 | 640 | 7 | 4 | 4 |
| <a id="v-78f5adfa0f8c"></a>`get c:compute_units_ext/2cfaf9ef` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 64 | 1280 | 4 | 1 | 1 |
| <a id="v-9861d08c9c8d"></a>`get c:compute_units_ext/3620d05d` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 32 | 640 | 41 | 32 | 32 |
| <a id="v-3dde1a0949a3"></a>`get c:compute_units_ext/65fe3ce8` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 23 | 32 | 736 | 11 | 8 | 8 |
| <a id="v-ae1d9312fe53"></a>`get c:compute_units_ext/726a5759` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 32 | 640 | 5 | 2 | 2 |
| <a id="v-539a4d73ca0d"></a>`get c:compute_units_ext/75d88875` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 32 | 640 | 5 | 2 | 2 |
| <a id="v-968f19fd25ed"></a>`get c:compute_units_ext/76e1e254` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 64 | 1280 | 5 | 2 | 2 |
| <a id="v-60b817a0ab17"></a>`get c:compute_units_ext/af472508` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 160 | 3200 | 4 | 1 | 1 |
| <a id="v-244fbf7f40b5"></a>`get c:compute_units_ext/b392ec6f` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 288 | 5760 | 4 | 1 | 1 |
| <a id="v-1a4cc3dad081"></a>`get c:compute_units_ext/c9fdd55b` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 32 | 640 | 7 | 4 | 4 |
| <a id="v-52cbf1eb267d"></a>`get c:compute_units_ext/d631536a` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 22 | 32 | 704 | 15 | 8 | 8 |
| <a id="v-238e9723ed3e"></a>`get c:compute_units_ext/db22da4e` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 32 | 640 | 7 | 4 | 4 |
| <a id="v-5428840d45c3"></a>`get c:compute_units_ext/ef7f6e91` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 64 | 1280 | 7 | 4 | 4 |
| <a id="v-2db1d6e24cd5"></a>`get c:compute_units_ext/c54e437d` · [未报告字段](#missing-49232f891048) | 核验 | 28 | 128 | 3584 | — | — | — |
| <a id="v-58c9c8ccec4a"></a>`get c:compute_units_ext/cb09c218` · [未报告字段](#missing-6a8e0e30d37e) | 核验 | 20 | 128 | 2560 | — | — | — |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-6a8e0e30d37e"></a>HFMA2 | coexist_degradation、latency_cyc 为 null | 17 |
| <a id="missing-d6bd0ed062af"></a>HFMA2 | coexist_degradation、latency_cyc、serialization_factor_vs_div1 为 null | 1 |
| <a id="missing-49232f891048"></a>HFMA2 | cyc_per_loop_instr、elem_per_cyc_sm、latency_cyc、sass/confirmed、共存/neutral_control_x、共存/over_control_x 为 null | 1 |
