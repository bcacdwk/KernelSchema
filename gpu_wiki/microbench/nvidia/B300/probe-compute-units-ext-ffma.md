# 各发射条件下的 FFMA

选择指令和活动 warp 后，先核独立累加器、掩码和共存负载。op/cyc/SM、elem/cyc/SM 与每 warp 的 cyc/unit 分母各自独立。循环回边中的代价包括控制指令。 [返回主题](instructions.md#instruction-catalog) · [Wiki 入口](../../../README.md)

64 线程、两个活动 warp、每 warp 64 个独立累加器时，FFMA 得 50.524 op/cyc/SM；回边的 68 条静态指令中有 64 条目标指令。单 warp、8 个累加器、四路分歧只得 1.008 useful lane-op/cyc/SM。比较谓词策略时需同时核活跃 lane 和工作量。[独立累加器](#v-cdf789ae8df5) · [回边](#v-59d5c8fd1adb) · [分歧](#v-349d54d886e4)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：执行单元=FP32-ALU；被测指令=FFMA；格式=fp32；探针=compute_units_ext.cu；驱动脚本=drive_compute_units_ext.py；GPU=1。

**独立累加器**

固定条件：未列计时窗；measured；FFMA；共跑=exclusive；谓词=all-32-lane；阶段=ilp。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | pct_of_structural_limit (%) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-cdf789ae8df5"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=64；依赖=all-independent | 50.524 | 50.524 | 1.2667 | 1.1922 | 39.5 | `get c:compute_units_ext/013be9c2` · [未报告字段](#missing-2e1150770695) |
| <a id="v-eb6ed87a6f96"></a>线程=256；掩码=0xff；活动 warp=[0, 1, 2, 3, 4, 5, 6, 7]；调度器=[0, 1, 2, 3]；独立累加器=16；依赖=all-independent | 89.026 | 89.026 | 2.8756 | 2.3005 | 69.6 | `get c:compute_units_ext/03da203b` · [未报告字段](#missing-2e1150770695) |
| <a id="v-fef61e9407e2"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=64；依赖=all-independent | 101.048 | 101.048 | 1.2667 | 1.1922 | 78.9 | `get c:compute_units_ext/04cd13f6` · [未报告字段](#missing-2e1150770695) |
| <a id="v-c2220b623c03"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=all-independent | 5.565 | 5.565 | 5.7505 | 3.286 | 4.3 | `get c:compute_units_ext/099d6653` · [未报告字段](#missing-2e1150770695) |
| <a id="v-210cd44ae44a"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=2；依赖=all-independent | 5.12 | 5.12 | 12.5005 | 5.0002 | 4.0 | `get c:compute_units_ext/1a270750` · [未报告字段](#missing-2e1150770695) |
| <a id="v-29c278b92db5"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=1；依赖=single-chain | 2.783 | 2.783 | 23.0005 | 5.7501 | 2.2 | `get c:compute_units_ext/1a497e64` · [未报告字段](#missing-2e1150770695) |
| <a id="v-376e28f2356a"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=all-independent | 11.129 | 11.129 | 2.8755 | 2.0913 | 8.7 | `get c:compute_units_ext/1e8ca92e` · [未报告字段](#missing-2e1150770695) |
| <a id="v-f85a34f0149b"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=4；依赖=all-independent | 11.129 | 11.129 | 5.7505 | 3.286 | 8.7 | `get c:compute_units_ext/26eab0f0` · [未报告字段](#missing-2e1150770695) |
| <a id="v-7620329ecb1c"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=2；依赖=all-independent | 2.56 | 2.56 | 12.5005 | 5.0002 | 2.0 | `get c:compute_units_ext/3c211493` · [未报告字段](#missing-2e1150770695) |
| <a id="v-e2ca8a7cb8e9"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=8；依赖=all-independent | 22.257 | 22.257 | 2.8755 | 2.0913 | 17.4 | `get c:compute_units_ext/41532191` · [未报告字段](#missing-2e1150770695) |
| <a id="v-d123347110af"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=32；依赖=all-independent | 41.767 | 41.767 | 1.5323 | 1.362 | 32.6 | `get c:compute_units_ext/91797fe7` · [未报告字段](#missing-2e1150770695) |
| <a id="v-078fc61339a3"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=64；依赖=all-independent | 25.262 | 25.262 | 1.2667 | 1.1922 | 19.7 | `get c:compute_units_ext/aa15f1dd` · [未报告字段](#missing-2e1150770695) |
| <a id="v-18205ebf00b3"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=32；依赖=all-independent | 20.884 | 20.884 | 1.5323 | 1.362 | 16.3 | `get c:compute_units_ext/e80b5d45` · [未报告字段](#missing-2e1150770695) |

**sched**

固定条件：未列计时窗；measured；FFMA；共跑=exclusive；谓词=all-32-lane；阶段=sched。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | pct_of_structural_limit (%) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-72f8247ff725"></a>线程=448；掩码=0x3333；活动 warp=[0, 1, 4, 5, 8, 9, 12, 13]；调度器=[0, 1]；独立累加器=8；依赖=all-independent | 40.956 | 40.956 | 6.2505 | 4.5458 | 32.0 | `get c:compute_units_ext/0471d68d` · [未报告字段](#missing-2e1150770695) |
| <a id="v-769996d8b527"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=all-independent | 11.129 | 11.129 | 2.8755 | 2.0913 | 8.7 | `get c:compute_units_ext/73914882` · [未报告字段](#missing-2e1150770695) |
| <a id="v-d7eae122fa24"></a>线程=160；掩码=0x11；活动 warp=[0, 4]；调度器=[0]；独立累加器=1；依赖=single-chain | 2.783 | 2.783 | 23.0005 | 5.7501 | 2.2 | `get c:compute_units_ext/820fe573` · [未报告字段](#missing-2e1150770695) |
| <a id="v-fbb0b8401431"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=64；依赖=all-independent | 25.262 | 25.262 | 1.2667 | 1.1922 | 19.7 | `get c:compute_units_ext/bdba64b8` · [未报告字段](#missing-2e1150770695) |
| <a id="v-c2622018250d"></a>线程=288；掩码=0x111；活动 warp=[0, 4, 8]；调度器=[0]；独立累加器=1；依赖=single-chain | 3.918 | 3.918 | 24.5006 | 6.1251 | 3.1 | `get c:compute_units_ext/be6bfd8b` · [未报告字段](#missing-2e1150770695) |
| <a id="v-6e6c23a105bf"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=1；依赖=single-chain | 2.783 | 2.783 | 23.0005 | 5.7501 | 2.2 | `get c:compute_units_ext/dc8615a4` · [未报告字段](#missing-2e1150770695) |

**依赖链**

固定条件：未列计时窗；measured；FFMA；共跑=exclusive；谓词=all-32-lane；阶段=chain。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | pct_of_structural_limit (%) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-b763e1969bb6"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=all-independent | 5.565 | 5.565 | 5.7505 | 3.286 | 4.3 | `get c:compute_units_ext/12444031` · [未报告字段](#missing-2e1150770695) |
| <a id="v-c09c5b3d1f94"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=mixed(chain_len=8) | 6.563 | 6.563 | 4.8755 | 3.5458 | 5.1 | `get c:compute_units_ext/47eb0888` · [未报告字段](#missing-2e1150770695) |
| <a id="v-de762aa0d480"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=mixed(chain_len=4) | 5.333 | 5.333 | 6.0005 | 3.4289 | 4.2 | `get c:compute_units_ext/6b1eb773` · [未报告字段](#missing-2e1150770695) |
| <a id="v-63097ea4b1f3"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=mixed(chain_len=4) | 18.281 | 18.281 | 1.7505 | 1.4741 | 14.3 | `get c:compute_units_ext/6eb97211` · [未报告字段](#missing-2e1150770695) |
| <a id="v-062c761c020e"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=mixed(chain_len=2) | 11.129 | 11.129 | 2.8755 | 2.0913 | 8.7 | `get c:compute_units_ext/9785216e` · [未报告字段](#missing-2e1150770695) |
| <a id="v-84cbed55e42b"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=all-independent | 11.129 | 11.129 | 2.8755 | 2.0913 | 8.7 | `get c:compute_units_ext/9f1b3d85` · [未报告字段](#missing-2e1150770695) |
| <a id="v-4cdbe10f035b"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=mixed(chain_len=2) | 2.782 | 2.782 | 11.5005 | 4.6002 | 2.2 | `get c:compute_units_ext/e01bc2fc` · [未报告字段](#missing-2e1150770695) |
| <a id="v-a5555ce4c0c3"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=mixed(chain_len=8) | 25.59 | 25.59 | 1.2505 | 1.1769 | 20.0 | `get c:compute_units_ext/fbcbb5ed` · [未报告字段](#missing-2e1150770695) |
| <a id="v-f396c6ea3848"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=8；依赖=all-independent | 44.514 | 44.514 | 2.8755 | 2.0913 | 34.8 | `get c:compute_units_ext/1bb77551` · [未报告字段](#missing-2e1150770695) |
| <a id="v-11b733facd17"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=4；依赖=all-independent | 22.259 | 22.259 | 5.7505 | 3.286 | 17.4 | `get c:compute_units_ext/6136b07e` · [未报告字段](#missing-2e1150770695) |

**谓词与分歧**

固定条件：未列计时窗；measured；FFMA；独立累加器=8；依赖=all-independent；共跑=exclusive；阶段=div。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | pct_of_structural_limit (%) | useful_lane_op_per_cyc_sm (useful lane-op/cyc/SM) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-349d54d886e4"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；谓词=branch-divergent 4-way | 1.008 | 1.008 | 31.7505 | 5.0801 | 0.8 | 1.008 | `get c:compute_units_ext/1920e6bc` · [未报告字段](#missing-9ec79a6809e5) |
| <a id="v-94238adaeae9"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；谓词=branch-divergent 8-way | 0.451 | 0.451 | 71.0007 | 5.796 | 0.4 | 0.451 | `get c:compute_units_ext/406d6065` · [未报告字段](#missing-9ec79a6809e5) |
| <a id="v-bce8d9a51359"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；谓词=branch-divergent 32-way | 0.097 | 0.097 | 329.6253 | 6.8316 | 0.1 | 0.097 | `get c:compute_units_ext/be4d95ba` · [未报告字段](#missing-9ec79a6809e5) |
| <a id="v-5ad7d5372c85"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；谓词=branch-divergent 2-way | 2.586 | 2.586 | 12.3755 | 3.9602 | 2.0 | 2.586 | `get c:compute_units_ext/d51e58ed` · [未报告字段](#missing-9ec79a6809e5) |
| <a id="v-401f0bd96330"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；谓词=branch-divergent 8-way | 1.803 | 1.803 | 71.0006 | 5.796 | 1.4 | 1.803 | `get c:compute_units_ext/a420f435` · [未报告字段](#missing-9ec79a6809e5) |
| <a id="v-f223a8b88107"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；谓词=branch-divergent 4-way | 4.031 | 4.031 | 31.7506 | 5.0801 | 3.1 | 4.031 | `get c:compute_units_ext/b8fd2008` · [未报告字段](#missing-9ec79a6809e5) |
| <a id="v-9c9d0e30e1fb"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；谓词=branch-divergent 32-way | 0.387 | 0.387 | 330.3752 | 6.8472 | 0.3 | 0.387 | `get c:compute_units_ext/e83bd240` · [未报告字段](#missing-9ec79a6809e5) |

**共存负载**

固定条件：未列计时窗；measured；FFMA；独立累加器=8；依赖=all-independent；谓词=all-32-lane；阶段=coex。

同一格的值依表头顺序排列。— 表示该工况未给此项。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) / issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) / pct_of_structural_limit (%) | 共存/solo_cyc_per_unit (cyc/unit) / 共存/coex_cyc_per_unit (cyc/unit) / 共存/degradation_x (ratio) | 共存/neutral_control_x (ratio) / 共存/over_control_x (ratio) / 共存/solo_op_per_cyc_sm (op/cyc/SM) | 共存/coex_op_per_cyc_sm (op/cyc/SM) / 共存/window_overlap (ratio) / 共存/summed_vs_best_solo (ratio) | 授权查询 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-c7c96881d748"></a>线程=128；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with DADD-depchain(neutral) (A1s0_B3s123) | 11.129 / 2.8755 / 8.7 | 2.8755 / 2.8755 / 1.0 | 1.0 / 1.0 / 11.129 | 11.129 / 1.0 / 1.1513163806271902 | `get c:compute_units_ext/5740d681` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-382908ad205f"></a>线程=512；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with LD_GLOBAL_V4 (A1s0_B3s0) | 7.627 / 4.1958 / 6.0 | 2.8765 / 4.1958 / 1.4586476620893447 | 1.1349443671766342 / 1.2852151209120295 / 11.125 | 7.627 / 0.849 / 0.9200898876404495 | `get c:compute_units_ext/5c7d7e9a` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-5809057b4c76"></a>线程=512；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with DADD-depchain(neutral) (A1s0_B3s0) | 9.803 / 3.2642 / 7.7 | 2.876 / 3.2642 / 1.134979137691238 | 1.1349443671766342 / 1.0000306363162894 / 11.127 | 9.803 / 0.88 / 1.0322638626763727 | `get c:compute_units_ext/79b61a03` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-6008408766a7"></a>线程=128；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with LD_GLOBAL_V4 (A1s0_B3s123) | 11.129 / 2.8755 / 8.7 | 2.8755 / 2.8755 / 1.0 | 1.0 / 1.0 / 11.129 | 11.129 / 0.976 / 1.329679216461497 | `get c:compute_units_ext/9d75f601` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-234deac977ca"></a>线程=256；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；共跑=with LD_GLOBAL_V4 (A4s0123_B4s0123) | 40.293 / 3.1767 / 31.5 | 2.8757 / 3.1767 / 1.1046701672636228 | 1.0488593684796217 / 1.053210945586444 / 44.511 | 40.293 / 0.959 / 1.0029880254319157 | `get c:compute_units_ext/f66894d0` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-606f79dfabb2"></a>线程=128；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with FFMA (A1s0_B3s123) | 11.128 / 2.8756 / 8.7 | 2.8756 / 2.8756 / 1.0 | 1.0 / 1.0 / 11.128 | 11.128 / 1.0 / 1.347804344428817 | `get c:compute_units_ext/1e3c4fa8` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-b16c38be596a"></a>线程=128；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with LD_SHARED_V4 (A1s0_B3s123) | 11.129 / 2.8755 / 8.7 | 2.8755 / 2.8755 / 1.0 | 1.0 / 1.0 / 11.129 | 11.129 / 0.999 / 1.4257345673465722 | `get c:compute_units_ext/adb6b9ef` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-f9a17ffe413a"></a>线程=512；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with LD_SHARED_V4 (A1s0_B3s0) | 7.143 / 4.4802 / 5.6 | 2.8763 / 4.4802 / 1.5576261168862775 | 1.1349443671766342 / 1.3724250826154023 / 11.125 | 7.143 / 0.818 / 0.8912359550561797 | `get c:compute_units_ext/c9887068` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-0d29c7f3f5e6"></a>线程=512；掩码=0x1110；活动 warp=[4, 8, 12]；调度器=[0]；共跑=with LD_SHARED_V4 (A1s0_B3s0) | 15.889 / 6.0419 / 12.4 | 5.0003 / 6.0419 / 1.208307501549907 | 1.1349443671766342 / 1.0646402911851758 / 19.199 | 15.889 / 0.786 / 0.8814521589666127 | `get c:compute_units_ext/e5b9a9f0` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-5aef64eab012"></a>线程=128；掩码=0xe；活动 warp=[1, 2, 3]；调度器=[1, 2, 3]；共跑=with LD_SHARED_V4 (A1s0_B3s123) | 33.39 / 2.8751 / 26.1 | 2.8751 / 2.8751 / 1.0 | 1.0 / 1.0 / 33.39 | 33.39 / 1.0 / 1.0476190476190477 | `get c:compute_units_ext/5125c4e2` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-32b5d97b46e6"></a>线程=256；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；共跑=with LD_SHARED_V4 (A4s0123_B4s0123) | 39.882 / 3.2095 / 31.2 | 2.8757 / 3.2095 / 1.1160760858225822 | 1.0488593684796217 / 1.0640855384076846 / 44.511 | 39.882 / 0.954 / 1.0116825054480914 | `get c:compute_units_ext/a6a84203` · [未报告字段](#missing-ca6e5b04fe27) |
| <a id="v-16d34b54eb08"></a>线程=256；掩码=0xf0；活动 warp=[4, 5, 6, 7]；调度器=[0, 1, 2, 3]；共跑=with LD_SHARED_V4 (A4s0123_B4s0123) | 37.013 / 3.4583 / 28.9 | 2.8751 / 3.4583 / 1.2028451184306632 | 1.0488593684796217 / 1.146812580007034 / 44.52 | 37.013 / 0.944 / 0.9499326145552559 | `get c:compute_units_ext/fc999066` · [未报告字段](#missing-ca6e5b04fe27) |

**table**

| 原操作、窗口与状态 | 操作数、并发及工作集 | 所测量与读数 | 授权查询 |
| --- | --- | --- | --- |
| <a id="v-8358fdda3bdd"></a>FFMA<br>未列计时窗；measured；依赖链 · 斜率估计 | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=single-chain (slope-fit)；共跑=exclusive；谓词=all-32-lane；阶段=table | throughput_op_per_cyc_sm=7.314 op/cyc/SM；elem_per_cyc_sm=7.314 elem/cyc/SM；latency_cyc=4.161 cyc；issue_occupancy_cyc_per_unit_per_warp=4.3754 cyc/unit/warp；cyc_per_loop_instr=3.8892 cyc/loop-instr；pct_of_structural_limit=5.7 %；fit/slope_cyc_per_op=4.1609 cyc/op；fit/intercept_loop_overhead_cyc=6.099 cyc；fit/r2=0.99936 R²；fit/points_chain_vs_cyc_per_iter/0/0=4 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/0/1=24.012 cyc/iteration；fit/points_chain_vs_cyc_per_iter/1/0=8 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/1/1=39.012 cyc/iteration；fit/points_chain_vs_cyc_per_iter/2/0=16 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/2/1=71.0112 cyc/iteration；fit/points_chain_vs_cyc_per_iter/3/0=32 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/3/1=140.0128 cyc/iteration | `get c:compute_units_ext/ab35c206` · [未报告字段](#missing-2c40393dc6db) |
| <a id="v-9e30582e41c3"></a>FFMA<br>未列计时窗；measured | 线程=1024；掩码=0xffffffff；活动 warp=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]；调度器=[0, 1, 2, 3]；独立累加器=8；依赖=all-independent；共跑=exclusive；谓词=all-32-lane；阶段=table | throughput_op_per_cyc_sm=89.873 op/cyc/SM；elem_per_cyc_sm=89.873 elem/cyc/SM；issue_occupancy_cyc_per_unit_per_warp=11.3939 cyc/unit/warp；cyc_per_loop_instr=8.2865 cyc/loop-instr；pct_of_structural_limit=70.2 % | `get c:compute_units_ext/4f4690e1` · [未报告字段](#missing-2e1150770695) |

## 执行旁证与缺项

共同值：启动资源/spill_bytes = 0 B。

| 对应工况 | 状态 | 启动资源/regs_per_thread (reg32/thread) | 启动资源/threads (count) | 启动资源/regs_used_of_65536 (reg32) | sass/loop_instr_total (code instruction count) | sass/target_opcode_in_backedge (code instruction count) | sass/expected (code instruction count) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-59d5c8fd1adb"></a>`get c:compute_units_ext/013be9c2` · [未报告字段](#missing-2e1150770695) | 核验 | 81 | 64 | 5184 | 68 | 64 | 64 |
| <a id="v-dc1908caf258"></a>`get c:compute_units_ext/03da203b` · [未报告字段](#missing-2e1150770695) | 核验 | 27 | 256 | 6912 | 20 | 16 | 16 |
| <a id="v-55ba20635494"></a>`get c:compute_units_ext/0471d68d` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 448 | 9856 | 11 | 8 | 8 |
| <a id="v-25f01a37ec3a"></a>`get c:compute_units_ext/04cd13f6` · [未报告字段](#missing-2e1150770695) | 核验 | 81 | 128 | 10368 | 68 | 64 | 64 |
| <a id="v-d5a976269db3"></a>`get c:compute_units_ext/099d6653` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 32 | 704 | 7 | 4 | 4 |
| <a id="v-f870778e9b28"></a>`get c:compute_units_ext/12444031` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 32 | 704 | 7 | 4 | 4 |
| <a id="v-145c80e863a5"></a>`get c:compute_units_ext/1920e6bc` · [未报告字段](#missing-9ec79a6809e5) | 核验 | 22 | 32 | 704 | 50 | 32 | 32 |
| <a id="v-b1020970bb3b"></a>`get c:compute_units_ext/1a270750` · [未报告字段](#missing-2e1150770695) | 核验 | 20 | 64 | 1280 | 5 | 2 | 2 |
| <a id="v-e0aa2fce3ea2"></a>`get c:compute_units_ext/1a497e64` · [未报告字段](#missing-2e1150770695) | 核验 | 20 | 64 | 1280 | 4 | 1 | 1 |
| <a id="v-f6e198368e39"></a>`get c:compute_units_ext/1e8ca92e` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 32 | 704 | 11 | 8 | 8 |
| <a id="v-cd7a130b4771"></a>`get c:compute_units_ext/26eab0f0` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 64 | 1408 | 7 | 4 | 4 |
| <a id="v-7e7042e87bf9"></a>`get c:compute_units_ext/3c211493` · [未报告字段](#missing-2e1150770695) | 核验 | 20 | 32 | 640 | 5 | 2 | 2 |
| <a id="v-3990fe7ee727"></a>`get c:compute_units_ext/406d6065` · [未报告字段](#missing-9ec79a6809e5) | 核验 | 22 | 32 | 704 | 98 | 64 | 64 |
| <a id="v-99f865991da8"></a>`get c:compute_units_ext/41532191` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 64 | 1408 | 11 | 8 | 8 |
| <a id="v-72a0d4636d6c"></a>`get c:compute_units_ext/47eb0888` · [未报告字段](#missing-2e1150770695) | 核验 | 20 | 32 | 640 | 11 | 8 | 8 |
| <a id="v-bd8261dc56c6"></a>`get c:compute_units_ext/5740d681` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 22 | 128 | 2816 | — | — | — |
| <a id="v-01631a27888f"></a>`get c:compute_units_ext/5c7d7e9a` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 42 | 512 | 21504 | — | — | — |
| <a id="v-46df43a31cb0"></a>`get c:compute_units_ext/6b1eb773` · [未报告字段](#missing-2e1150770695) | 核验 | 20 | 32 | 640 | 7 | 4 | 4 |
| <a id="v-e267ab1b119e"></a>`get c:compute_units_ext/6eb97211` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 32 | 704 | 19 | 16 | 16 |
| <a id="v-1153210d5d21"></a>`get c:compute_units_ext/73914882` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 32 | 704 | 11 | 8 | 8 |
| <a id="v-caa7571bfdde"></a>`get c:compute_units_ext/79b61a03` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 22 | 512 | 11264 | — | — | — |
| <a id="v-53e1015667a5"></a>`get c:compute_units_ext/820fe573` · [未报告字段](#missing-2e1150770695) | 核验 | 20 | 160 | 3200 | 4 | 1 | 1 |
| <a id="v-63ddaf521859"></a>`get c:compute_units_ext/91797fe7` · [未报告字段](#missing-2e1150770695) | 核验 | 41 | 64 | 2624 | 36 | 32 | 32 |
| <a id="v-dfda4bb082ac"></a>`get c:compute_units_ext/9785216e` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 32 | 704 | 11 | 8 | 8 |
| <a id="v-2910cb6cccd7"></a>`get c:compute_units_ext/9d75f601` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 42 | 128 | 5376 | — | — | — |
| <a id="v-ffc006d1e365"></a>`get c:compute_units_ext/9f1b3d85` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 32 | 704 | 11 | 8 | 8 |
| <a id="v-6499b6749ae4"></a>`get c:compute_units_ext/aa15f1dd` · [未报告字段](#missing-2e1150770695) | 核验 | 81 | 32 | 2592 | 68 | 64 | 64 |
| <a id="v-082cdfe1c644"></a>`get c:compute_units_ext/ab35c206` · [未报告字段](#missing-2c40393dc6db) | 核验 | 20 | 32 | 640 | 36 | 32 | 32 |
| <a id="v-3f4283d751c4"></a>`get c:compute_units_ext/bdba64b8` · [未报告字段](#missing-2e1150770695) | 核验 | 81 | 32 | 2592 | 68 | 64 | 64 |
| <a id="v-4d5c7a1dc505"></a>`get c:compute_units_ext/be4d95ba` · [未报告字段](#missing-9ec79a6809e5) | 核验 | 22 | 32 | 704 | 386 | 256 | 256 |
| <a id="v-9abab1ef03f2"></a>`get c:compute_units_ext/be6bfd8b` · [未报告字段](#missing-2e1150770695) | 核验 | 20 | 288 | 5760 | 4 | 1 | 1 |
| <a id="v-02cbe5d1ad29"></a>`get c:compute_units_ext/d51e58ed` · [未报告字段](#missing-9ec79a6809e5) | 核验 | 22 | 32 | 704 | 25 | 16 | 16 |
| <a id="v-4e838dd26056"></a>`get c:compute_units_ext/dc8615a4` · [未报告字段](#missing-2e1150770695) | 核验 | 20 | 64 | 1280 | 4 | 1 | 1 |
| <a id="v-bd5b1eca8cab"></a>`get c:compute_units_ext/e01bc2fc` · [未报告字段](#missing-2e1150770695) | 核验 | 20 | 32 | 640 | 5 | 2 | 2 |
| <a id="v-34a12a40c764"></a>`get c:compute_units_ext/e80b5d45` · [未报告字段](#missing-2e1150770695) | 核验 | 41 | 32 | 1312 | 36 | 32 | 32 |
| <a id="v-c44db77e190b"></a>`get c:compute_units_ext/f66894d0` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 42 | 256 | 10752 | — | — | — |
| <a id="v-6f79689e0d37"></a>`get c:compute_units_ext/fbcbb5ed` · [未报告字段](#missing-2e1150770695) | 核验 | 24 | 32 | 768 | 68 | 64 | 64 |
| <a id="v-7279933e1f60"></a>`get c:compute_units_ext/1e3c4fa8` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 34 | 128 | 4352 | — | — | — |
| <a id="v-43b43f1598ef"></a>`get c:compute_units_ext/adb6b9ef` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 40 | 128 | 5120 | — | — | — |
| <a id="v-61ef1e6c3be3"></a>`get c:compute_units_ext/c9887068` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 40 | 512 | 20480 | — | — | — |
| <a id="v-2b4f88245c57"></a>`get c:compute_units_ext/e5b9a9f0` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 40 | 512 | 20480 | — | — | — |
| <a id="v-2a2a0bc58c9a"></a>`get c:compute_units_ext/5125c4e2` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 40 | 128 | 5120 | — | — | — |
| <a id="v-f5c370201863"></a>`get c:compute_units_ext/a6a84203` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 40 | 256 | 10240 | — | — | — |
| <a id="v-3fdbc02af3fd"></a>`get c:compute_units_ext/fc999066` · [未报告字段](#missing-ca6e5b04fe27) | 核验 | 40 | 256 | 10240 | — | — | — |
| <a id="v-caef707d5b5d"></a>`get c:compute_units_ext/1bb77551` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 128 | 2816 | — | — | — |
| <a id="v-cd323b20f3c6"></a>`get c:compute_units_ext/4f4690e1` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 1024 | 22528 | — | — | — |
| <a id="v-004642d49710"></a>`get c:compute_units_ext/6136b07e` · [未报告字段](#missing-2e1150770695) | 核验 | 22 | 128 | 2816 | — | — | — |
| <a id="v-30a5be98df78"></a>`get c:compute_units_ext/a420f435` · [未报告字段](#missing-9ec79a6809e5) | 核验 | 22 | 128 | 2816 | — | — | — |
| <a id="v-c38e89e3b90b"></a>`get c:compute_units_ext/b8fd2008` · [未报告字段](#missing-9ec79a6809e5) | 核验 | 22 | 128 | 2816 | — | — | — |
| <a id="v-aa420bfe2879"></a>`get c:compute_units_ext/e83bd240` · [未报告字段](#missing-9ec79a6809e5) | 核验 | 22 | 128 | 2816 | — | — | — |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-2e1150770695"></a>FFMA | coexist_degradation、latency_cyc 为 null | 30 |
| <a id="missing-9ec79a6809e5"></a>FFMA | coexist_degradation、latency_cyc、serialization_factor_vs_div1 为 null | 7 |
| <a id="missing-ca6e5b04fe27"></a>FFMA | cyc_per_loop_instr、elem_per_cyc_sm、latency_cyc、sass/confirmed 为 null | 12 |
| <a id="missing-2c40393dc6db"></a>FFMA | coexist_degradation 为 null | 1 |

## 独立链、布局与共存

| 指令与窗口 | 调度器与独立链 | 选定读数 | 正式查询 |
| --- | --- | --- | --- |
| <a id="ffma-cfc69539"></a>FFMA / fp32，GPU1 coex | warps_total=1，nthreads=128，mask=0x1，warps=[0]，schedulers=[0]，warps_per_scheduler=0=1 · 8 accumulators · all-independent · with MUFU.RCP (A1s0_B3s123) · all-32-lane | 11.128 op/cyc/SM；2.8756 cyc/unit/warp；34 regs/thread，spill 0 B；共存 solo_cyc_per_unit=2.8756，coex_cyc_per_unit=2.8756，degradation_x=1.0，neutral_control_x=1.0，over_control_x=1.0，solo_op_per_cyc_sm=11.128，coex_op_per_cyc_sm=11.128，window_overlap=1.0，summed_vs_best_solo=1.985476443499823 | `get c:compute_units_ext/cfc69539` |
| <a id="ffma-3d394609"></a>FFMA / fp32，GPU1 coex | warps_total=1，nthreads=512，mask=0x1，warps=[0]，schedulers=[0]，warps_per_scheduler=0=1 · 8 accumulators · all-independent · with MUFU.RCP (A1s0_B3s0) · all-32-lane | 10.478 op/cyc/SM；3.0541 cyc/unit/warp；34 regs/thread，spill 0 B；共存 solo_cyc_per_unit=2.8763，coex_cyc_per_unit=3.0541，degradation_x=1.0618155268921878，neutral_control_x=1.1349443671766342，over_control_x=0.93556614544344，solo_op_per_cyc_sm=11.126，coex_op_per_cyc_sm=10.478，window_overlap=0.97，summed_vs_best_solo=1.2908502606507282 | `get c:compute_units_ext/3d394609` |
| <a id="ffma-410b8e39"></a>FFMA / fp32，GPU1 coex | warps_total=3，nthreads=512，mask=0x1110，warps=[4, 8, 12]，schedulers=[0]，warps_per_scheduler=0=3 · 8 accumulators · all-independent · with MUFU.RCP (A1s0_B3s0) · all-32-lane | 16.167 op/cyc/SM；5.9379 cyc/unit/warp；34 regs/thread，spill 0 B；共存 solo_cyc_per_unit=5.5561，coex_cyc_per_unit=5.9379，degradation_x=1.0687172657079607，neutral_control_x=1.1349443671766342，over_control_x=0.9416472706645308，solo_op_per_cyc_sm=17.278，coex_op_per_cyc_sm=16.167，window_overlap=0.82，summed_vs_best_solo=1.1027896747308719 | `get c:compute_units_ext/410b8e39` |
| <a id="ffma-c3d9371c"></a>FFMA / fp32，GPU1 coex | warps_total=3，nthreads=128，mask=0xe，warps=[1, 2, 3]，schedulers=[1, 2, 3]，warps_per_scheduler=1=1，2=1，3=1 · 8 accumulators · all-independent · with MUFU.RCP (A1s0_B3s123) · all-32-lane | 33.389 op/cyc/SM；2.8752 cyc/unit/warp；34 regs/thread，spill 0 B；共存 solo_cyc_per_unit=2.8752，coex_cyc_per_unit=2.8752，degradation_x=1.0，neutral_control_x=1.0，over_control_x=1.0，solo_op_per_cyc_sm=33.389，coex_op_per_cyc_sm=33.389，window_overlap=1.0，summed_vs_best_solo=1.112731737997544 | `get c:compute_units_ext/c3d9371c` |
| <a id="ffma-35c8d36e"></a>FFMA / fp32，GPU1 coex | warps_total=4，nthreads=256，mask=0xf，warps=[0, 1, 2, 3]，schedulers=[0, 1, 2, 3]，warps_per_scheduler=0=1，1=1，2=1，3=1 · 8 accumulators · all-independent · with MUFU.RCP (A4s0123_B4s0123) · all-32-lane | 44.033 op/cyc/SM；2.9069 cyc/unit/warp；34 regs/thread，spill 0 B；共存 solo_cyc_per_unit=2.8757，coex_cyc_per_unit=2.9069，degradation_x=1.0108495322877906，neutral_control_x=1.0488593684796217，over_control_x=0.9637607887824576，solo_op_per_cyc_sm=44.51，coex_op_per_cyc_sm=44.033，window_overlap=0.795，summed_vs_best_solo=1.2552909458548642 | `get c:compute_units_ext/35c8d36e` |
| <a id="ffma-372e2e2d"></a>FFMA / fp32，GPU1 coex | warps_total=4，nthreads=256，mask=0xf0，warps=[4, 5, 6, 7]，schedulers=[0, 1, 2, 3]，warps_per_scheduler=0=1，1=1，2=1，3=1 · 8 accumulators · all-independent · with MUFU.RCP (A4s0123_B4s0123) · all-32-lane | 42.664 op/cyc/SM；3.0002 cyc/unit/warp；34 regs/thread，spill 0 B；共存 solo_cyc_per_unit=2.8752，coex_cyc_per_unit=3.0002，degradation_x=1.0434752365052866，neutral_control_x=1.0488593684796217，over_control_x=0.9948666788550121，solo_op_per_cyc_sm=44.518，coex_op_per_cyc_sm=42.664，window_overlap=0.8，summed_vs_best_solo=1.2176647648142325 | `get c:compute_units_ext/372e2e2d` |
| <a id="ffma-2baa934e"></a>FFMA / fp32，GPU1 ilp | warps_total=1，nthreads=32，mask=0x1，warps=[0]，schedulers=[0]，warps_per_scheduler=0=1 · 1 accumulators · single-chain · exclusive · all-32-lane | 1.391 op/cyc/SM；1.391 elem/cyc/SM；23.0005 cyc/unit/warp；5.7501 cyc/循环指令；单链读数含回边控制，纯依赖延迟另用拟合斜率；20 regs/thread，spill 0 B；回边目标 1 / 4 条指令 | `get c:compute_units_ext/2baa934e` |
| <a id="ffma-9e1d1cff"></a>FFMA / fp32，GPU1 sched | warps_total=4，nthreads=416，mask=0x1111，warps=[0, 4, 8, 12]，schedulers=[0]，warps_per_scheduler=0=4 · 1 accumulators · single-chain · exclusive · all-32-lane | 4.923 op/cyc/SM；4.923 elem/cyc/SM；26.0005 cyc/unit/warp；6.5001 cyc/循环指令；20 regs/thread，spill 0 B；回边目标 1 / 4 条指令 | `get c:compute_units_ext/9e1d1cff` |
| <a id="ffma-9d08dede"></a>FFMA / fp32，GPU1 chain | warps_total=1，nthreads=32，mask=0x1，warps=[0]，schedulers=[0]，warps_per_scheduler=0=1 · 1 accumulators · single-chain · exclusive · all-32-lane | 1.391 op/cyc/SM；1.391 elem/cyc/SM；23.0005 cyc/unit/warp；5.7501 cyc/循环指令；单链读数含回边控制，纯依赖延迟另用拟合斜率；20 regs/thread，spill 0 B；回边目标 1 / 4 条指令 | `get c:compute_units_ext/9d08dede` |
| <a id="ffma-7fde350b"></a>FFMA / fp32，GPU1 sched | warps_total=1，nthreads=32，mask=0x1，warps=[0]，schedulers=[0]，warps_per_scheduler=0=1 · 1 accumulators · single-chain · exclusive · all-32-lane | 1.391 op/cyc/SM；1.391 elem/cyc/SM；23.0005 cyc/unit/warp；5.7501 cyc/循环指令；单链读数含回边控制，纯依赖延迟另用拟合斜率；20 regs/thread，spill 0 B；回边目标 1 / 4 条指令 | `get c:compute_units_ext/7fde350b` |
| <a id="ffma-983feea1"></a>FFMA / fp32，GPU1 sched | warps_total=4，nthreads=192，mask=0x33，warps=[0, 1, 4, 5]，schedulers=[0, 1]，warps_per_scheduler=0=2，1=2 · 1 accumulators · single-chain · exclusive · all-32-lane | 5.565 op/cyc/SM；5.565 elem/cyc/SM；23.0005 cyc/unit/warp；5.7501 cyc/循环指令；20 regs/thread，spill 0 B；回边目标 1 / 4 条指令 | `get c:compute_units_ext/983feea1` |
| <a id="ffma-59b209b8"></a>FFMA / fp32，GPU1 sched | warps_total=3，nthreads=96，mask=0x7，warps=[0, 1, 2]，schedulers=[0, 1, 2]，warps_per_scheduler=0=1，1=1，2=1 · 1 accumulators · single-chain · exclusive · all-32-lane | 4.174 op/cyc/SM；4.174 elem/cyc/SM；23.0005 cyc/unit/warp；5.7501 cyc/循环指令；20 regs/thread，spill 0 B；回边目标 1 / 4 条指令 | `get c:compute_units_ext/59b209b8` |
| <a id="ffma-06923450"></a>FFMA / fp32，GPU1 ilp | warps_total=4，nthreads=128，mask=0xf，warps=[0, 1, 2, 3]，schedulers=[0, 1, 2, 3]，warps_per_scheduler=0=1，1=1，2=1，3=1 · 1 accumulators · single-chain · exclusive · all-32-lane | 5.565 op/cyc/SM；5.565 elem/cyc/SM；23.0005 cyc/unit/warp；5.7501 cyc/循环指令；20 regs/thread，spill 0 B；回边目标 1 / 4 条指令 | `get c:compute_units_ext/06923450` |
| <a id="ffma-2145860e"></a>FFMA / fp32，GPU1 sched | warps_total=8，nthreads=448，mask=0x3333，warps=[0, 1, 4, 5, 8, 9, 12, 13]，schedulers=[0, 1]，warps_per_scheduler=0=4，1=4 · 1 accumulators · single-chain · exclusive · all-32-lane | 9.846 op/cyc/SM；9.846 elem/cyc/SM；26.0005 cyc/unit/warp；6.5001 cyc/循环指令；20 regs/thread，spill 0 B；回边目标 1 / 4 条指令 | `get c:compute_units_ext/2145860e` |
| <a id="ffma-abf8ecd3"></a>FFMA / fp32，GPU1 coex | warps_total=1，nthreads=128，mask=0x1，warps=[0]，schedulers=[0]，warps_per_scheduler=0=1 · 8 accumulators · all-independent · with HFMA2 (A1s0_B3s123) · all-32-lane | 11.129 op/cyc/SM；2.8755 cyc/unit/warp；28 regs/thread，spill 0 B；共存 solo_cyc_per_unit=2.8755，coex_cyc_per_unit=2.8755，degradation_x=1.0，neutral_control_x=1.0，over_control_x=1.0，solo_op_per_cyc_sm=11.129，coex_op_per_cyc_sm=11.129，window_overlap=1.0，summed_vs_best_solo=1.4782758176114144 | `get c:compute_units_ext/abf8ecd3` |
| <a id="ffma-ba4da1d3"></a>FFMA / fp32，GPU1 coex | warps_total=1，nthreads=512，mask=0x1，warps=[0]，schedulers=[0]，warps_per_scheduler=0=1 · 8 accumulators · all-independent · with HFMA2 (A1s0_B3s0) · all-32-lane | 10.103 op/cyc/SM；3.1674 cyc/unit/warp；28 regs/thread，spill 0 B；共存 solo_cyc_per_unit=2.8762，coex_cyc_per_unit=3.1674，degradation_x=1.101244697865239，neutral_control_x=1.1349443671766342，over_control_x=0.9703072059864672，solo_op_per_cyc_sm=11.126，coex_op_per_cyc_sm=10.103，window_overlap=0.768，summed_vs_best_solo=1.6051047002786014 | `get c:compute_units_ext/ba4da1d3` |
