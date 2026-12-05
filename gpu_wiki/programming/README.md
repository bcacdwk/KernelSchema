# 按编程问题选五种栈

[GPU Wiki](../README.md) › [programming](README.md)

| 目录 | 适用的问题与条件 |
| --- | --- |
| [CUDA C++ · E50001–E50032](cuda-cpp/README.md) | 先确认张量 ABI、数值舍入、stream 或库入口。[H20-3e 的 KDA 布局与 FLA 基线](cuda-cpp/E50010-attention-timing-windows.md#kda-decode-fla-layouts) · [NMS 返回的索引空间](cuda-cpp/E50028-matrix-and-index-timings.md#nms-output-indices)。[E50002 FMHA 的 out 与 LSE](cuda-cpp/E50002-fmha-normalization-and-outputs.md#contract)。 [green context 的 SM 和 cluster](cuda-cpp/E50012-occupancy-and-launch-geometry.md#green-partition)。 |
| [CuTe C++ · E60001–E60021](cute-cpp/README.md) | 从 shape/stride、copy atom、架构或 collective 查布局与分派。[E60001 VS16 的 SFA/SFB 坐标](cute-cpp/E60001-blockscaled-scale-layout.md#scale-layout)。 [SM103 例 89 的 AB / SF 流水](cute-cpp/E60008-pipeline-storage-and-wait.md#stages)。 |
| [CuTe DSL · E70001–E70013](cute-dsl/README.md) | 从 Python/JIT 的输入、目标和流水查到输出。[E70001 独立的 blockscaled 参考](cute-dsl/E70001-blockscaled-gemm-reference.md)。 [完整 slice 和带步长的反例](cute-dsl/E70007-jit-targets-and-ffi-inputs.md#slice-canonicalization)。 [双分母 RMSNorm 计时](cute-dsl/E70010-normalization-and-reduction-operators.md#rmsnorm-timing-windows)。 |
| [PTX · E80001–E80008](ptx/README.md) | 按 ISA、完整指令和目标选操作数与准入。[E80001 K96 的 block16/block32](ptx/E80001-blockscaled-mma-operands.md)。 [FP4x2 的两个源](ptx/E80003-async-bulk-copy-and-address-spaces.md#conversion)。[四版 PTX 的 TMEM x8 与 pack](ptx/E80007-tensor-memory-allocation-and-completion.md#x8-fragment) · [M64 行标记读回与 lane 对齐](ptx/E80007-tensor-memory-allocation-and-completion.md#layout-f)。 |
| [SASS · E90001–E90004](sass/README.md) | 按 cubin 函数、相对 PC 或报告绝对 PC 定位。[E90001 例 89 的两个首偏移](sass/E90001-cubin-function-offsets.md#same-cubin)。 [同函数的 LDGMC / STG](sass/E90001-cubin-function-offsets.md#multimem-functions)。 |

同一项工作可以跨栈追踪。要验 BF16 写回，先选 CUDA C++ 或 CuTe DSL 的数值入口。要问哪些字节或指令进了实际测窗，再选[Nsight Compute 的平台与采集版本](../profile/nsight-compute/README.md)。[可在本地运行的样例](../examples/README.md)。
