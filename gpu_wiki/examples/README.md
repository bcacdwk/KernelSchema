# 本地样例与输入

[GPU Wiki](../README.md) › [examples](README.md)

| 目录 | 适用的问题与条件 |
| --- | --- |
| [访存 · E20002 / E21101 / E21103](memory/README.md) | Python 枚举 H100 的 sector、half-line 与 bank。CUDA C++ 的 4 B 索引链可在 CPU 自检，设备计时需 GPU。 |
| [发射与依赖 · E20001 / E20050](instructions/README.md) | CUDA C++ 的 SHFL 依赖链与 B300 CREDUX/SMEM 五个配对工况。可离线核 SASS，实测周期需对应 GPU。 |
| [算子输出 · E50001 / E50002 / E50004 / E70001](operators/README.md) | Python 标准库，给定人工 A/B、sink、旧 C 或路由，检查 GEMM、FMHA 与 MoE 的输出。 |
| [CuTe 布局 · E60001](layout/README.md) | Python 标准库，给 SM103 例 89 的 M/N/K、VS16，枚举全部 scale 地址。 [Python 切片坐标和 setter 正反例](layout/README.md#slice) · [TMEM 普通与 pack 的列步长](layout/README.md#tmem-x8)。 |
| [性能报告 · E40001 / E40002 / E40004 / E40005 / E40007 / E40017–E40019 / E90002](profiling/README.md) | Python 标准库可用本地 CSV/JSON 核五窗、带宽、阈值，或直接复算校准与 SDK 示例的附表。读取自己的 .ncu-rep 需要 NCU Report Interface。 |
| [PTX 与 SASS · E80001 / E80002 / E90001](disassembly/README.md) | Python 标准库可读随附 PTX/SASS。重建 cubin 另需支持 sm_103a 的 ptxas 和 cuobjdump。 [multimem 正反目标](disassembly/README.md#multimem) 与 [FP4 操作数](disassembly/README.md#fp4) · [TMEM x8 的两个目标和七字反例](disassembly/README.md#tmem-x8-build)。 |

进入相应目录后按命令运行。Python 例使用 3.9 或更新版本，CUDA 编译目标按设备选择。
