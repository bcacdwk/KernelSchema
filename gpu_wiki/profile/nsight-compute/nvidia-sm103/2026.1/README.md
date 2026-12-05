# B300 sm_103a · Nsight Compute 2026.1 的校准与自测

[SM103 的采集版本](../README.md) › 2026.1

| 条目或数据表 | 能回答的问题 |
| --- | --- |
| [E40017 如何判断 bank、发射、Tensor 和 FP32 的分母？](E40017-calibration-denominators-and-metric-scope.md) | matmul 的冲突占 0.07610%，GELU 的 issue-active 为 66.9%，纯 FFMA 与混合指令的峰值参照各有工作量。 |
| [E40017 GB110 的 23 条校准用字段](E40017-gb110-metrics.tsv) | [两个 collector 共 11 个基名 × 44 个派生名](E40017-calibration-denominators-and-metric-scope.md#gb110-collector-dictionary)，[CC 103 的 TC 图与规则](E40017-calibration-denominators-and-metric-scope.md#gb110-tensor-chart-and-rule)。 |
| [E40017 校准量和原 metric](E40017-metric-calibrations.tsv) | 按 case 和 quantity 查完整名字、已知分子/分母、单位与原值；NA 表示缺数或无此项。 |
| [E40019 为什么有 19 PASS、1 INVALID？](E40019-workload-preconditions-and-profiler-windows.md) | GPU1 的设备识别和参考窗、GPU2 的两个最终窗、经典 MMA 的 active 与应用 TFLOP/s。 [Tensor 活跃近零时的 BF16 warp MMA 合成正控](E40019-workload-preconditions-and-profiler-windows.md#synthetic-mma) · [before/after 判胜却无正确性样本](E40019-workload-preconditions-and-profiler-windows.md#comparison-basis) |
| [E40019 stride 1/32 的 29.49× 耗时比](E40019-workload-preconditions-and-profiler-windows.md#shared-stride-reference) | 同核 148×1024 下区分 MIO throttle、short scoreboard 与 shared 冲突计数。 |
| [E40019 三个阶段的输入与结果](E40019-selftest-cases.tsv) | 按快照、GPU ordinal、case 查询 NCU duration、原 L2 hit、硬件峰值百分比和独立应用吞吐。 |

[20 个公开 B300 launch 的同口径对照](E40019-b300-reference-launches.tsv)中的采集器 build 未记录。参考数据按原表选择列、转换单位标签后编排。[ChewingOn 的 Apache-2.0 许可](ChewingOn-LICENSE.txt)

历史校准只知 2026.1，词表核过 2026.1.0.0 和 2026.1.1.0；两个实际 collector 的 build 见[GB110 字典](E40017-calibration-denominators-and-metric-scope.md#gb110-collector-dictionary)。需要真实 GEMM 的输入、PASS 和同 action 字节及时长可查[2025.4.0.0 的 4096³ BF16 Session](../2025.4.0.0/E40001-gemm-action-bandwidth.md#gemm-hot)。要 2026.1.1.0 的 CUTLASS 启动和 active cycles，查[精确版本的周期参考](../2026.1.1.0/E40011-cutlass-active-cycles.md#cuf-dsl-bs-sm103-c04)。
