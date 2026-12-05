# Nsight Compute 报告按哪台设备采集

[性能工具](../README.md) › [nsight-compute](README.md)

| 目录 | 适用的问题与条件 |
| --- | --- |
| [NVIDIA SM103 · B300 / L20D](nvidia-sm103/README.md) | B300 的 2025.4.0.0 单 action、2026.1 两版 GB110 词典、历史校准与同核 stride 对照、2026.1.1.0 周期参考。L20D 的 2025.4.1.0 五窗聚合。 |
| [NVIDIA SM90 · H100 PCIe](nvidia-sm90/README.md) | 2025.1.1.0 的一次 attention 采集，可复算同窗理论驻留与 waves，保留 duration 与实得占用的缺项。 |
| [NVIDIA SM86 · RTX A4500](nvidia-sm86/README.md) | 2023.3.0.0 的三对单 action，按请求和 wavefront 复算真实示例。 |

报告首页的设备名、CC 和采集版决定入口。读取本地样例中的 CSV、JSON 或自己的 .ncu-rep，可查[性能报告样例](../../examples/profiling/README.md)。
