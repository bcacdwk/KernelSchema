# sched_remaining 的参数与测量口径

[返回主题](warp-collectives.md#synchronization) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 参数选择

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-e039c65ce5ab"></a>`get q:arch/sched_remaining.S1_issuer_split_speedup` | x 无单标量；measured | [b300] |
| <a id="v-3dc4c4e18d20"></a>`get q:arch/sched_remaining.S2_3warp_degradation_x` | 无单标量；measured | [nrep=64000, b300] |
| <a id="v-bb242f6c93bc"></a>`get q:arch/sched_remaining.S3_mma_queue_credit_depth` | 5 条 in-flight measured | [b300] |
| <a id="v-8cc7338cbc53"></a>`get q:arch/sched_remaining.S4_flow_control_penalty_cyc` | cyc 无单标量；measured | [b300] |
| <a id="v-a32b0123fb89"></a>`get q:arch/sched_remaining.S4_flow_control_penalty_cyc.by_mechanism.ld_volatile_shared_poll_high_freq` | 143.0 unknown | — |
| <a id="v-65fd179b3b2e"></a>`get q:arch/sched_remaining.S4_flow_control_penalty_cyc.by_mechanism.ld_volatile_shared_poll_low_freq` | 120.0 unknown | — |
| <a id="v-46f27dc99600"></a>`get q:arch/sched_remaining.S4_flow_control_penalty_cyc.by_mechanism.mbar_ping_pong_round_trip` | 487.0 unknown | — |
| <a id="v-9160c11dda5c"></a>`get q:arch/sched_remaining.S4_flow_control_penalty_cyc.by_mechanism.mbar_test_wait_hit` | 50.0 unknown | — |
| <a id="v-71fa652cf6fc"></a>`get q:arch/sched_remaining.S4_flow_control_penalty_cyc.by_mechanism.mbar_try_wait_hit` | 31.7 unknown | — |
| <a id="v-96df03027f5f"></a>`get q:arch/sched_remaining.S4_flow_control_penalty_cyc.by_mechanism.mbar_try_wait_hw_suspend_miss` | 7772.0 unknown | — |
| <a id="v-1a3d1c24e0f0"></a>`get q:arch/sched_remaining.S4_flow_control_penalty_cyc.by_mechanism.named_bar_arrive` | 29.0 unknown | — |
| <a id="v-f4305ae4b985"></a>`get q:arch/sched_remaining.S4_flow_control_penalty_cyc.by_mechanism.named_bar_round_trip` | 38.0 unknown | — |
| <a id="v-6ac045d9b1ba"></a>`get q:arch/sched_remaining.S4_flow_control_penalty_cyc.by_mechanism.pure_for` | 0.0 unknown | — |
| <a id="v-6893f0e2dda7"></a>`get q:arch/sched_remaining.S6_rotation_depth_helps` | false measured | [b300] |
| <a id="v-6175c46b7e56"></a>`get q:arch/sched_remaining.S7_cyc_per_mma_vs_n` | cyc_per_mma 无单标量；measured | [b300] |
