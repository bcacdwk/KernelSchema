# 各发射条件下的 IMAD

选择指令和活动 warp 后，先核独立累加器、掩码和共存负载。op/cyc/SM、elem/cyc/SM 与每 warp 的 cyc/unit 分母各自独立。循环回边中的代价包括控制指令。 [返回主题](instructions.md#instruction-catalog) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：执行单元=INT-ALU；被测指令=IMAD；格式=int32；探针=compute_units_ext.cu；驱动脚本=drive_compute_units_ext.py；GPU=1。

**共存负载**

固定条件：未列计时窗；measured；IMAD；独立累加器=8；依赖=all-independent；谓词=all-32-lane；阶段=coex。

同一格的值依表头顺序排列。— 表示该工况未给此项。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) / issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) / 共存/solo_cyc_per_unit (cyc/unit) | 共存/coex_cyc_per_unit (cyc/unit) / 共存/degradation_x (ratio) / 共存/neutral_control_x (ratio) | 共存/over_control_x (ratio) / 共存/solo_op_per_cyc_sm (op/cyc/SM) / 共存/coex_op_per_cyc_sm (op/cyc/SM) | 共存/window_overlap (ratio) / 共存/summed_vs_best_solo (ratio) | 授权查询 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-dc381477f199"></a>线程=256；掩码=0xf0；活动 warp=[4, 5, 6, 7]；调度器=[0, 1, 2, 3]；共跑=with IMAD (A4s0123_B4s0123) | 26.945 / 4.7504 / 3.2507 | 4.7504 / 1.46134678684591 / 1.006213663908456 | 1.4523225426790283 / 39.376 / 26.945 | 1.0 / 1.3686001625355548 | `get c:compute_units_ext/00b4c0e3` · [未报告字段](#missing-9672edff6f52) |
| <a id="v-4fb6ec4056e2"></a>线程=256；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；共跑=with DADD-depchain(neutral) (A4s0123_B4s0123) | 39.13 / 3.2711 / 3.2509 | 3.2711 / 1.006213663908456 / 1.006213663908456 | 1.0 / 39.374 / 39.13 | 0.993 / 1.0365723573932035 | `get c:compute_units_ext/7e01cbbe` · [未报告字段](#missing-9672edff6f52) |
| <a id="v-a5fb6e71e8b7"></a>线程=128；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with DADD-depchain(neutral) (A1s0_B3s123) | 9.845 / 3.2504 / 3.2504 | 3.2504 / 1.0 / 1.0 | 1.0 / 9.845 / 9.845 | 1.0 / 1.1710512950736414 | `get c:compute_units_ext/9cf84f93` · [未报告字段](#missing-9672edff6f52) |
| <a id="v-bafb147a33ec"></a>线程=512；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with DADD-depchain(neutral) (A1s0_B3s0) | 9.051 / 3.5355 / 3.2511 | 3.5355 / 1.0874780843406846 / 1.0874780843406846 | 1.0 / 9.843 / 9.051 | 0.918 / 1.090419587524129 | `get c:compute_units_ext/da4d1bdd` · [未报告字段](#missing-9672edff6f52) |
| <a id="v-5364a163ee31"></a>线程=128；掩码=0xe；活动 warp=[1, 2, 3]；调度器=[1, 2, 3]；共跑=with FFMA (A1s0_B3s123) | 29.534 / 3.2505 / 3.2505 | 3.2505 / 1.0 / 1.0 | 1.0 / 29.534 / 29.534 | 1.0 / 1.376819936344552 | `get c:compute_units_ext/1fba1742` · [未报告字段](#missing-9672edff6f52) |
| <a id="v-2056cd6ae384"></a>线程=128；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with LD_SHARED_V4 (A1s0_B3s123) | 9.845 / 3.2504 / 3.2504 | 3.2504 / 1.0 / 1.0 | 1.0 / 9.845 / 9.845 | 1.0 / 1.481361097003555 | `get c:compute_units_ext/20397590` · [未报告字段](#missing-9672edff6f52) |
| <a id="v-ed830d64fb6c"></a>线程=128；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with LOP3 (A1s0_B3s123) | 9.845 / 3.2505 / 3.2505 | 3.2505 / 1.0 / 1.0 | 1.0 / 9.845 / 9.845 | 1.0 / 1.3333446197602763 | `get c:compute_units_ext/d4ea9b41` · [未报告字段](#missing-9672edff6f52) |
| <a id="v-7f9a6c85f2ce"></a>线程=512；掩码=0x1；活动 warp=[0]；调度器=[0]；共跑=with LOP3 (A1s0_B3s0) | 7.89 / 4.056 / 3.2515 | 4.056 / 1.2474242657235122 / 1.0874780843406846 | 1.147079912400993 / 9.842 / 7.89 | 0.934 / 1.3829645870706266 | `get c:compute_units_ext/e9135615` · [未报告字段](#missing-9672edff6f52) |

**独立累加器**

固定条件：未列计时窗；measured；IMAD；共跑=exclusive；谓词=all-32-lane；阶段=ilp。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | 授权查询 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-fe3f220404a3"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=64；依赖=all-independent | 57.262 | 57.262 | 2.2354 | 2.1039 | `get c:compute_units_ext/029a829f` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-37ed22a99a5b"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=all-independent | 5.12 | 5.12 | 6.2504 | 3.5717 | `get c:compute_units_ext/2ea29240` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-734406472959"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=8；依赖=all-independent | 19.69 | 19.69 | 3.2504 | 2.3639 | `get c:compute_units_ext/5bd0731d` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-015838d83737"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=32；依赖=all-independent | 12.957 | 12.957 | 2.4697 | 2.1953 | `get c:compute_units_ext/752af787` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-d6ff2c1261d7"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=2；依赖=all-independent | 5.565 | 5.565 | 11.5004 | 4.6002 | `get c:compute_units_ext/923dc885` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-d7be29331fd1"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=2；依赖=all-independent | 2.783 | 2.783 | 11.5004 | 4.6002 | `get c:compute_units_ext/a22af4eb` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-671ba94813f4"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=64；依赖=all-independent | 28.631 | 28.631 | 2.2354 | 2.1039 | `get c:compute_units_ext/a5e2602c` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-0f98b86783a9"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=32；依赖=all-independent | 25.914 | 25.914 | 2.4697 | 2.1953 | `get c:compute_units_ext/a87a2fde` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-cab9c203c430"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=all-independent | 9.845 | 9.845 | 3.2504 | 2.3639 | `get c:compute_units_ext/b5a17abb` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-206a7213825e"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=64；依赖=all-independent | 14.315 | 14.315 | 2.2354 | 2.1039 | `get c:compute_units_ext/efd836d9` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-6ec025f4ebcb"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=1；依赖=single-chain | 2.783 | 2.783 | 23.0004 | 5.7501 | `get c:compute_units_ext/fde1f3fc` · [未报告字段](#missing-84727f9488b5) |

**依赖链**

固定条件：未列计时窗；measured；IMAD；共跑=exclusive；谓词=all-32-lane；阶段=chain。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | 授权查询 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-06d00856fd84"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=mixed(chain_len=4) | 13.126 | 13.126 | 2.4379 | 2.167 | `get c:compute_units_ext/03a4e7f4` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-fe2c8823215f"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=4；依赖=all-independent | 20.479 | 20.479 | 6.2504 | 3.5717 | `get c:compute_units_ext/048eebaa` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-baf072b451a5"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=mixed(chain_len=2) | 9.142 | 9.142 | 3.5004 | 2.5457 | `get c:compute_units_ext/17e91083` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-9ae55289f443"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=mixed(chain_len=4) | 5.333 | 5.333 | 6.0004 | 3.4288 | `get c:compute_units_ext/54cbf20e` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-8b799f3252c6"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=all-independent | 9.845 | 9.845 | 3.2504 | 2.3639 | `get c:compute_units_ext/7caa855c` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-21ba72cd83db"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=mixed(chain_len=8) | 13.126 | 13.126 | 2.4379 | 2.167 | `get c:compute_units_ext/9ccc38d1` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-f1993377f034"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=mixed(chain_len=4) | 11.635 | 11.635 | 2.7504 | 2.3161 | `get c:compute_units_ext/a3caa9a7` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-1270b08ef063"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=4；依赖=all-independent | 5.12 | 5.12 | 6.2504 | 3.5717 | `get c:compute_units_ext/c43da249` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-9f22aa51a080"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=mixed(chain_len=2) | 2.783 | 2.783 | 11.5004 | 4.6002 | `get c:compute_units_ext/cf8215e4` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-125683f74ea3"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=mixed(chain_len=8) | 6.564 | 6.564 | 4.8754 | 3.5457 | `get c:compute_units_ext/f589d3fb` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-61425129b37b"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=mixed(chain_len=8) | 14.42 | 14.42 | 2.2192 | 2.0887 | `get c:compute_units_ext/fa1217a7` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-d3fba96bc90e"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；独立累加器=8；依赖=all-independent | 39.379 | 39.379 | 3.2504 | 2.3639 | `get c:compute_units_ext/68842c32` · [未报告字段](#missing-84727f9488b5) |

**sched**

固定条件：未列计时窗；measured；IMAD；共跑=exclusive；谓词=all-32-lane；阶段=sched。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | 授权查询 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-2b52247e6ca7"></a>线程=288；掩码=0x111；活动 warp=[0, 4, 8]；调度器=[0]；独立累加器=1；依赖=single-chain | 3.877 | 3.877 | 24.7605 | 6.1901 | `get c:compute_units_ext/1aad734a` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-031eec2ac50e"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=64；依赖=all-independent | 14.315 | 14.315 | 2.2354 | 2.1039 | `get c:compute_units_ext/7ae7cbf1` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-fc6a77d185a4"></a>线程=160；掩码=0x11；活动 warp=[0, 4]；调度器=[0]；独立累加器=1；依赖=single-chain | 2.783 | 2.783 | 23.0005 | 5.7501 | `get c:compute_units_ext/801e61a0` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-4f3aa3917892"></a>线程=64；掩码=0x3；活动 warp=[0, 1]；调度器=[0, 1]；独立累加器=1；依赖=single-chain | 2.783 | 2.783 | 23.0004 | 5.7501 | `get c:compute_units_ext/d966de55` · [未报告字段](#missing-84727f9488b5) |
| <a id="v-3ca8405677a9"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=8；依赖=all-independent | 9.845 | 9.845 | 3.2504 | 2.3639 | `get c:compute_units_ext/f1fac444` · [未报告字段](#missing-84727f9488b5) |

**谓词与分歧**

固定条件：未列计时窗；measured；IMAD；独立累加器=8；依赖=all-independent；共跑=exclusive；阶段=div。

| 操作数、并发及工作集 | throughput_op_per_cyc_sm (op/cyc/SM) | elem_per_cyc_sm (elem/cyc/SM) | issue_occupancy_cyc_per_unit_per_warp (cyc/unit/warp) | cyc_per_loop_instr (cyc/loop-instr) | useful_lane_op_per_cyc_sm (useful lane-op/cyc/SM) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-766a1204687f"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；谓词=branch-divergent 32-way | 0.091 | 0.091 | 349.7502 | 7.2487 | 0.091 | `get c:compute_units_ext/1d5fdcdb` · [未报告字段](#missing-2f32e3cafd04) |
| <a id="v-0fcccc58d33c"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；谓词=branch-divergent 4-way | 0.908 | 0.908 | 35.2504 | 5.6401 | 0.908 | `get c:compute_units_ext/a0c74038` · [未报告字段](#missing-2f32e3cafd04) |
| <a id="v-7fb5c465bf94"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；谓词=branch-divergent 2-way | 2.306 | 2.306 | 13.8754 | 4.4401 | 2.306 | `get c:compute_units_ext/d60658c7` · [未报告字段](#missing-2f32e3cafd04) |
| <a id="v-0c9a78f47152"></a>线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；谓词=branch-divergent 8-way | 0.416 | 0.416 | 77.0005 | 6.2858 | 0.416 | `get c:compute_units_ext/f4e9d17e` · [未报告字段](#missing-2f32e3cafd04) |
| <a id="v-5f9da9309c9f"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；谓词=branch-divergent 32-way | 0.366 | 0.366 | 349.7505 | 7.2487 | 0.366 | `get c:compute_units_ext/214888fc` · [未报告字段](#missing-2f32e3cafd04) |
| <a id="v-8b4eb4ea9d9a"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；谓词=branch-divergent 4-way | 3.631 | 3.631 | 35.2505 | 5.6401 | 3.631 | `get c:compute_units_ext/4988b432` · [未报告字段](#missing-2f32e3cafd04) |
| <a id="v-c96696cea736"></a>线程=128；掩码=0xf；活动 warp=[0, 1, 2, 3]；调度器=[0, 1, 2, 3]；谓词=branch-divergent 8-way | 1.662 | 1.662 | 77.0005 | 6.2858 | 1.662 | `get c:compute_units_ext/eebae774` · [未报告字段](#missing-2f32e3cafd04) |

**table**

| 原操作、窗口与状态 | 操作数、并发及工作集 | 所测量与读数 | 授权查询 |
| --- | --- | --- | --- |
| <a id="v-d200a0ebc882"></a>IMAD<br>未列计时窗；measured；依赖链 · 斜率估计 | 线程=32；掩码=0x1；活动 warp=[0]；调度器=[0]；独立累加器=1；依赖=single-chain (slope-fit)；共跑=exclusive；谓词=all-32-lane；阶段=table | throughput_op_per_cyc_sm=7.314 op/cyc/SM；elem_per_cyc_sm=7.314 elem/cyc/SM；latency_cyc=4.161 cyc；issue_occupancy_cyc_per_unit_per_warp=4.3753 cyc/unit/warp；cyc_per_loop_instr=3.8892 cyc/loop-instr；fit/slope_cyc_per_op=4.1608 cyc/op；fit/intercept_loop_overhead_cyc=6.097 cyc；fit/r2=0.99936 R²；fit/points_chain_vs_cyc_per_iter/0/0=4 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/0/1=24.0104 cyc/iteration；fit/points_chain_vs_cyc_per_iter/1/0=8 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/1/1=39.0104 cyc/iteration；fit/points_chain_vs_cyc_per_iter/2/0=16 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/2/1=71.0096 cyc/iteration；fit/points_chain_vs_cyc_per_iter/3/0=32 dependent-chain instructions；fit/points_chain_vs_cyc_per_iter/3/1=140.0096 cyc/iteration | `get c:compute_units_ext/9d63e361` · [未报告字段](#missing-6144f013b6af) |

## 执行旁证与缺项

共同值：启动资源/spill_bytes = 0 B。

| 对应工况 | 状态 | 启动资源/regs_per_thread (reg32/thread) | 启动资源/threads (count) | 启动资源/regs_used_of_65536 (reg32) | sass/loop_instr_total (code instruction count) | sass/target_opcode_in_backedge (code instruction count) | sass/expected (code instruction count) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-3822c4ee6a7e"></a>`get c:compute_units_ext/00b4c0e3` · [未报告字段](#missing-9672edff6f52) | 核验 | 34 | 256 | 8704 | — | — | — |
| <a id="v-f1256d2a69d0"></a>`get c:compute_units_ext/029a829f` · [未报告字段](#missing-84727f9488b5) | 核验 | 74 | 128 | 9472 | 68 | 64 | 64 |
| <a id="v-81ea7148eb78"></a>`get c:compute_units_ext/03a4e7f4` · [未报告字段](#missing-84727f9488b5) | 核验 | 26 | 32 | 832 | 36 | 32 | 32 |
| <a id="v-1f7c4d50b58e"></a>`get c:compute_units_ext/048eebaa` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 128 | 2560 | 7 | 4 | 4 |
| <a id="v-46446ea4b554"></a>`get c:compute_units_ext/17e91083` · [未报告字段](#missing-84727f9488b5) | 核验 | 22 | 32 | 704 | 11 | 8 | 8 |
| <a id="v-b67c59da25aa"></a>`get c:compute_units_ext/1aad734a` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 288 | 5760 | 4 | 1 | 1 |
| <a id="v-6a3739295cb7"></a>`get c:compute_units_ext/1d5fdcdb` · [未报告字段](#missing-2f32e3cafd04) | 核验 | 22 | 32 | 704 | 386 | 256 | 256 |
| <a id="v-89c75cda62bf"></a>`get c:compute_units_ext/2ea29240` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 32 | 640 | 7 | 4 | 4 |
| <a id="v-e62442d49759"></a>`get c:compute_units_ext/54cbf20e` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 32 | 640 | 7 | 4 | 4 |
| <a id="v-71fcbd274fc3"></a>`get c:compute_units_ext/5bd0731d` · [未报告字段](#missing-84727f9488b5) | 核验 | 22 | 64 | 1408 | 11 | 8 | 8 |
| <a id="v-911c09daec8c"></a>`get c:compute_units_ext/752af787` · [未报告字段](#missing-84727f9488b5) | 核验 | 41 | 32 | 1312 | 36 | 32 | 32 |
| <a id="v-e32166e580f4"></a>`get c:compute_units_ext/7ae7cbf1` · [未报告字段](#missing-84727f9488b5) | 核验 | 74 | 32 | 2368 | 68 | 64 | 64 |
| <a id="v-a15efb171994"></a>`get c:compute_units_ext/7caa855c` · [未报告字段](#missing-84727f9488b5) | 核验 | 22 | 32 | 704 | 11 | 8 | 8 |
| <a id="v-1dffad6e5dba"></a>`get c:compute_units_ext/7e01cbbe` · [未报告字段](#missing-9672edff6f52) | 核验 | 23 | 256 | 5888 | — | — | — |
| <a id="v-de273aa72ec6"></a>`get c:compute_units_ext/801e61a0` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 160 | 3200 | 4 | 1 | 1 |
| <a id="v-1793e0c63b75"></a>`get c:compute_units_ext/923dc885` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 64 | 1280 | 5 | 2 | 2 |
| <a id="v-688ec7e004b7"></a>`get c:compute_units_ext/9ccc38d1` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 32 | 640 | 36 | 32 | 32 |
| <a id="v-ee0aa33f1345"></a>`get c:compute_units_ext/9cf84f93` · [未报告字段](#missing-9672edff6f52) | 核验 | 23 | 128 | 2944 | — | — | — |
| <a id="v-57e91875b401"></a>`get c:compute_units_ext/9d63e361` · [未报告字段](#missing-6144f013b6af) | 核验 | 20 | 32 | 640 | 36 | 32 | 32 |
| <a id="v-27812be13aac"></a>`get c:compute_units_ext/a0c74038` · [未报告字段](#missing-2f32e3cafd04) | 核验 | 22 | 32 | 704 | 50 | 32 | 32 |
| <a id="v-6cc49ebd63c9"></a>`get c:compute_units_ext/a22af4eb` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 32 | 640 | 5 | 2 | 2 |
| <a id="v-bd307e6670e7"></a>`get c:compute_units_ext/a3caa9a7` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 32 | 640 | 19 | 16 | 16 |
| <a id="v-2287b9cc6271"></a>`get c:compute_units_ext/a5e2602c` · [未报告字段](#missing-84727f9488b5) | 核验 | 74 | 64 | 4736 | 68 | 64 | 64 |
| <a id="v-0441cd5f510b"></a>`get c:compute_units_ext/a87a2fde` · [未报告字段](#missing-84727f9488b5) | 核验 | 41 | 64 | 2624 | 36 | 32 | 32 |
| <a id="v-e6168a95ce56"></a>`get c:compute_units_ext/b5a17abb` · [未报告字段](#missing-84727f9488b5) | 核验 | 22 | 32 | 704 | 11 | 8 | 8 |
| <a id="v-e7db1b22576a"></a>`get c:compute_units_ext/c43da249` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 32 | 640 | 7 | 4 | 4 |
| <a id="v-f609c913fe44"></a>`get c:compute_units_ext/cf8215e4` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 32 | 640 | 5 | 2 | 2 |
| <a id="v-364f01c06cc9"></a>`get c:compute_units_ext/d60658c7` · [未报告字段](#missing-2f32e3cafd04) | 核验 | 22 | 32 | 704 | 25 | 16 | 16 |
| <a id="v-3438f2ca59ac"></a>`get c:compute_units_ext/d966de55` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 64 | 1280 | 4 | 1 | 1 |
| <a id="v-24f59ba1a6f4"></a>`get c:compute_units_ext/da4d1bdd` · [未报告字段](#missing-9672edff6f52) | 核验 | 23 | 512 | 11776 | — | — | — |
| <a id="v-8c30e4e55818"></a>`get c:compute_units_ext/efd836d9` · [未报告字段](#missing-84727f9488b5) | 核验 | 74 | 32 | 2368 | 68 | 64 | 64 |
| <a id="v-9519ddb13ec3"></a>`get c:compute_units_ext/f1fac444` · [未报告字段](#missing-84727f9488b5) | 核验 | 22 | 32 | 704 | 11 | 8 | 8 |
| <a id="v-dbb38ac96d02"></a>`get c:compute_units_ext/f4e9d17e` · [未报告字段](#missing-2f32e3cafd04) | 核验 | 22 | 32 | 704 | 98 | 64 | 64 |
| <a id="v-7e10df95c1d3"></a>`get c:compute_units_ext/f589d3fb` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 32 | 640 | 11 | 8 | 8 |
| <a id="v-a3e5fe08249a"></a>`get c:compute_units_ext/fa1217a7` · [未报告字段](#missing-84727f9488b5) | 核验 | 26 | 32 | 832 | 68 | 64 | 64 |
| <a id="v-7a3630019fe6"></a>`get c:compute_units_ext/fde1f3fc` · [未报告字段](#missing-84727f9488b5) | 核验 | 20 | 64 | 1280 | 4 | 1 | 1 |
| <a id="v-246f6267a079"></a>`get c:compute_units_ext/1fba1742` · [未报告字段](#missing-9672edff6f52) | 核验 | 28 | 128 | 3584 | — | — | — |
| <a id="v-a8c7b87ce940"></a>`get c:compute_units_ext/20397590` · [未报告字段](#missing-9672edff6f52) | 核验 | 40 | 128 | 5120 | — | — | — |
| <a id="v-f9cd11ef0a9d"></a>`get c:compute_units_ext/214888fc` · [未报告字段](#missing-2f32e3cafd04) | 核验 | 22 | 128 | 2816 | — | — | — |
| <a id="v-fb26d3c476ca"></a>`get c:compute_units_ext/4988b432` · [未报告字段](#missing-2f32e3cafd04) | 核验 | 22 | 128 | 2816 | — | — | — |
| <a id="v-94363cb0b9c8"></a>`get c:compute_units_ext/68842c32` · [未报告字段](#missing-84727f9488b5) | 核验 | 22 | 128 | 2816 | — | — | — |
| <a id="v-88f7daf5b8c8"></a>`get c:compute_units_ext/d4ea9b41` · [未报告字段](#missing-9672edff6f52) | 核验 | 34 | 128 | 4352 | — | — | — |
| <a id="v-8f5552a9030f"></a>`get c:compute_units_ext/e9135615` · [未报告字段](#missing-9672edff6f52) | 核验 | 34 | 512 | 17408 | — | — | — |
| <a id="v-cafd3da5cd3b"></a>`get c:compute_units_ext/eebae774` · [未报告字段](#missing-2f32e3cafd04) | 核验 | 22 | 128 | 2816 | — | — | — |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-9672edff6f52"></a>IMAD | cyc_per_loop_instr、elem_per_cyc_sm、latency_cyc、pct_of_structural_limit、sass/confirmed 为 null | 8 |
| <a id="missing-84727f9488b5"></a>IMAD | coexist_degradation、latency_cyc、pct_of_structural_limit 为 null | 28 |
| <a id="missing-2f32e3cafd04"></a>IMAD | coexist_degradation、latency_cyc、pct_of_structural_limit、serialization_factor_vs_div1 为 null | 7 |
| <a id="missing-6144f013b6af"></a>IMAD | coexist_degradation、pct_of_structural_limit 为 null | 1 |

## 独立链、布局与共存

| 指令与窗口 | 调度器与独立链 | 选定读数 | 正式查询 |
| --- | --- | --- | --- |
| <a id="imad-4d6bdbee"></a>IMAD / int32，GPU1 chain | warps_total=1，nthreads=32，mask=0x1，warps=[0]，schedulers=[0]，warps_per_scheduler=0=1 · 8 accumulators · mixed(chain_len=2) · exclusive · all-32-lane | 10.892 op/cyc/SM；10.892 elem/cyc/SM；2.9379 cyc/unit/warp；2.3503 cyc/循环指令；22 regs/thread，spill 0 B；回边目标 16 / 20 条指令 | `get c:compute_units_ext/4d6bdbee` |
| <a id="imad-1c4aef3c"></a>IMAD / int32，GPU1 chain | warps_total=4，nthreads=128，mask=0xf，warps=[0, 1, 2, 3]，schedulers=[0, 1, 2, 3]，warps_per_scheduler=0=1，1=1，2=1，3=1 · 1 accumulators · mixed(chain_len=4) · exclusive · all-32-lane | 21.332 op/cyc/SM；21.332 elem/cyc/SM；6.0004 cyc/unit/warp；3.4288 cyc/循环指令；20 regs/thread，spill 0 B；回边目标 4 / 7 条指令 | `get c:compute_units_ext/1c4aef3c` |
| <a id="imad-0c659a01"></a>IMAD / int32，GPU1 chain | warps_total=4，nthreads=128，mask=0xf，warps=[0, 1, 2, 3]，schedulers=[0, 1, 2, 3]，warps_per_scheduler=0=1，1=1，2=1，3=1 · 4 accumulators · mixed(chain_len=2) · exclusive · all-32-lane | 36.567 op/cyc/SM；36.567 elem/cyc/SM；3.5004 cyc/unit/warp；2.5457 cyc/循环指令；22 regs/thread，spill 0 B；回边目标 8 / 11 条指令 | `get c:compute_units_ext/0c659a01` |
| <a id="imad-c3295375"></a>IMAD / int32，GPU1 chain | warps_total=4，nthreads=128，mask=0xf，warps=[0, 1, 2, 3]，schedulers=[0, 1, 2, 3]，warps_per_scheduler=0=1，1=1，2=1，3=1 · 1 accumulators · mixed(chain_len=8) · exclusive · all-32-lane | 26.254 op/cyc/SM；26.254 elem/cyc/SM；4.8754 cyc/unit/warp；3.5457 cyc/循环指令；20 regs/thread，spill 0 B；回边目标 8 / 11 条指令 | `get c:compute_units_ext/c3295375` |
| <a id="imad-e84007a0"></a>IMAD / int32，GPU1 chain | warps_total=4，nthreads=128，mask=0xf，warps=[0, 1, 2, 3]，schedulers=[0, 1, 2, 3]，warps_per_scheduler=0=1，1=1，2=1，3=1 · 1 accumulators · mixed(chain_len=2) · exclusive · all-32-lane | 11.13 op/cyc/SM；11.13 elem/cyc/SM；11.5004 cyc/unit/warp；4.6002 cyc/循环指令；20 regs/thread，spill 0 B；回边目标 2 / 5 条指令 | `get c:compute_units_ext/e84007a0` |
| <a id="imad-1b64dee2"></a>IMAD / int32，GPU1 coex | warps_total=1，nthreads=128，mask=0x1，warps=[0]，schedulers=[0]，warps_per_scheduler=0=1 · 8 accumulators · all-independent · with MUFU.RCP (A1s0_B3s123) · all-32-lane | 9.845 op/cyc/SM；3.2504 cyc/unit/warp；28 regs/thread，spill 0 B；共存 solo_cyc_per_unit=3.2504，coex_cyc_per_unit=3.2504，degradation_x=1.0，neutral_control_x=1.0，over_control_x=1.0，solo_op_per_cyc_sm=9.845，coex_op_per_cyc_sm=9.845，window_overlap=1.0，summed_vs_best_solo=1.8717789781280438 | `get c:compute_units_ext/1b64dee2` |
| <a id="imad-2230b778"></a>IMAD / int32，GPU1 coex | warps_total=3，nthreads=128，mask=0xe，warps=[1, 2, 3]，schedulers=[1, 2, 3]，warps_per_scheduler=1=1，2=1，3=1 · 8 accumulators · all-independent · with MUFU.RCP (A1s0_B3s123) · all-32-lane | 29.537 op/cyc/SM；3.2502 cyc/unit/warp；28 regs/thread，spill 0 B；共存 solo_cyc_per_unit=3.2502，coex_cyc_per_unit=3.2502，degradation_x=1.0，neutral_control_x=1.0，over_control_x=1.0，solo_op_per_cyc_sm=29.537，coex_op_per_cyc_sm=29.537，window_overlap=1.0，summed_vs_best_solo=1.1274333886312085 | `get c:compute_units_ext/2230b778` |
| <a id="imad-bda3aa7d"></a>IMAD / int32，GPU1 coex | warps_total=1，nthreads=512，mask=0x1，warps=[0]，schedulers=[0]，warps_per_scheduler=0=1 · 8 accumulators · all-independent · with MUFU.RCP (A1s0_B3s0) · all-32-lane | 9.574 op/cyc/SM；3.3425 cyc/unit/warp；28 regs/thread，spill 0 B；共存 solo_cyc_per_unit=3.2511，coex_cyc_per_unit=3.3425，degradation_x=1.0281135615637784，neutral_control_x=1.0874780843406846，over_control_x=0.9454108329797767，solo_op_per_cyc_sm=9.843，coex_op_per_cyc_sm=9.574，window_overlap=0.988，summed_vs_best_solo=1.3725490196078431 | `get c:compute_units_ext/bda3aa7d` |
| <a id="imad-2a35971a"></a>IMAD / int32，GPU1 coex | warps_total=3，nthreads=512，mask=0x1110，warps=[4, 8, 12]，schedulers=[0]，warps_per_scheduler=0=3 · 8 accumulators · all-independent · with MUFU.RCP (A1s0_B3s0) · all-32-lane | 14.536 op/cyc/SM；6.6045 cyc/unit/warp；28 regs/thread，spill 0 B；共存 solo_cyc_per_unit=6.3755，coex_cyc_per_unit=6.6045，degradation_x=1.0359187514704729，neutral_control_x=1.0874780843406846，over_control_x=0.9525881637408159，solo_op_per_cyc_sm=15.058，coex_op_per_cyc_sm=14.536，window_overlap=0.903，summed_vs_best_solo=1.1832912737415326 | `get c:compute_units_ext/2a35971a` |
