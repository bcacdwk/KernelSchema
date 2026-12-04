# 按编程问题选五种栈

[GPU Wiki](../README.md) › [programming](README.md)

| 目录 | 适用的问题与条件 |
| --- | --- |
| [CUDA C++ · E50001–E50032](cuda-cpp/README.md) | 先确认张量 ABI、数值舍入、stream 或库入口。[E50002 FMHA 的 out 与 LSE](cuda-cpp/E50002-fmha-normalization-and-outputs.md#contract)。 |
| [CuTe C++ · E60001–E60021](cute-cpp/README.md) | 从 shape/stride、copy atom、架构或 collective 查布局与分派。[E60001 VS16 的 SFA/SFB 坐标](cute-cpp/E60001-blockscaled-scale-layout.md#scale-layout)。 |
| [CuTe DSL · E70001–E70013](cute-dsl/README.md) | 从 Python/JIT 的输入、目标和流水查到输出。[E70001 独立的 blockscaled 参考](cute-dsl/E70001-blockscaled-gemm-reference.md)。 |
| [PTX · E80001–E80008](ptx/README.md) | 按 ISA、完整指令和目标选操作数与准入。[E80001 K96 的 block16/block32](ptx/E80001-blockscaled-mma-operands.md)。 |
| [SASS · E90001–E90004](sass/README.md) | 按 cubin 函数、相对 PC 或报告绝对 PC 定位。[E90001 例 89 的两个首偏移](sass/E90001-cubin-function-offsets.md#same-cubin)。 |

同一项工作可以跨栈追踪。要验 BF16 写回，先选 CUDA C++ 或 CuTe DSL 的数值入口。要问哪些字节或指令进了实际测窗，再选[Nsight Compute 的平台与采集版本](../profile/nsight-compute/README.md)。[可在本地运行的样例](../examples/README.md)。
