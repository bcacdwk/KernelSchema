# E90001　同一 cubin 的函数和相对 PC

同一个输入、工具链和目标生成的 PTX .entry 与 cuobjdump 的 Function 用完整 mangled symbol 配对。例 89 的 CUDA 13.1.115、sm_103a cubin 中，单 CTA 符号摘要 d8ee41e53128 有 8 处 UTCOMMA.BLOCK16，首个函数相对 PC 0xc080；双 CTA bbdc42f373f6 有 8 处 UTCOMMA.2CTA.BLOCK16，首个 0xf380。

适用条件为 SASS，例 89 静态对象，CUDA 13.1.115；按输入/cubin SHA 和完整符号。

[可离线组装的完整模块](../../examples/disassembly/blockscaled.ptx) · [按同一函数核偏移](../../examples/disassembly/sass_offsets.py)

<a id="contract"></a>

## 输入和验证

独立教学模块 probe_block16 只有一处，首相对 PC **0xb0**。在 `examples/disassembly` 运行 `python3 sass_offsets.py blockscaled.ptx probe_excerpt.sass` 可复读自带摘录。装有 CUDA Toolkit 时，在同一目录将该 PTX 组装为单目标 cubin，再以 cuobjdump 反汇编并与输入配对。[三个完整命令](../../examples/disassembly/README.md)。该模块仅用于静态组装，不能用于假定已建立 TMEM/初始状态的执行测试。静态位置数与动态执行次数分开。

<a id="same-cubin"></a>

## 从例 89 的 PTX 找同一函数的相对偏移

例 89 此次 sm_103a 静态观测绑定到同一对 PTX/cubin。该构建的 PTX 摘要为 `23f58b9dddfd83f2f3e847489bfa9eadb4cc73a0efa6524911f3ca59a33c6808`，cubin 为 `013a901c9d00e8717112707155e0b1ede2b3a9788f71b4d16c1c64e5ce71f9f9`。PTX 里的 `.entry` 与 cuobjdump 里的 `Function :` 是完整的 mangled symbol。同名配对后，单 CTA 函数中能找到八个 `UTCOMMA.BLOCK16`，首处相对函数入口 `0xc080`。双 CTA 函数中能找到八个 `UTCOMMA.2CTA.BLOCK16`，首处 `0xf380`。

<a id="detail-3"></a>

按 PTX .entry 与 cuobjdump Function 的完整符号分组，各自统计指令和函数内的位置。符号太长时取 SHA-256 前 12 位作显示标签，匹配仍使用完整符号。

<a id="detail-4"></a>

## 怎样把一条 CUDA 源语句、PTX 和实际模块中的 SASS 对齐

nvcc 可输出虚拟 PTX，ptxas 针对具体 SM 生成 cubin；cuobjdump --dump-sass 或 nvdisasm 只反汇编指定模块。JIT 或 fatbin 中不同目标可能有不同实现。编译带 -lineinfo 后，按模块、kernel 符号、地址/PC offset 到 NCU Source 页查，stall sampling、dynamic instruction count、内存事务须有对应 section。缺单次报告时只可证明静态指令和源映射。PTX 的 %r/.reg、.pred、.param 与 SASS 的 R/UR/P 命名和分配分别解释。

<a id="detail-5"></a>

## 只改 PTX 的入口名，选中函数的 SASS 是否真的会变

对一个每线程计算一个 FP32 输出、K 上用 __fmaf_rn 的小 GEMM，用 CUDA 13.1 的 nvcc 固定生成一份 PTX。只替换 .entry 之后的名字，参数槽和指令逐字相同，再以 ptxas -O3 汇编。sm_100 与 sm_103a 的结果均为 gemm 9056 B、control_gemm 9184 B、cutlass_gemm 11960 B。前两者选中函数的 224 条反汇编记录逐条相同；cutlass_gemm 为 240 条，序列不同。同长度 control_gemm 把纯符号表长度与实际指令变化分开。这只建立这两个目标和编译器版本的静态差异；缺 GPU 计时，也没有证据确定内部优化策略名称。

<a id="multimem-functions"></a>

## 从两个 .entry 将 LDGMC 和 STG 配回同一函数


教学 PTX 的 `multicast_half8` 与 `multicast_bfloat8` 各有一次 reduce load 和一次 multicast store。CUDA 13.1.115 将各自入口的 PTX 对到同一个 cubin 的同名 Function：sm_90 / sm_103 均在相对 0x20 载入、0x50 存储。区分两函数的是 LDGMC 的 F16x8 / BF16x8，下一条目标存储在两函数内都为 STG.E.128。若直接对整个模块数 STG 会得两处，无法判定哪处与哪条 load 配对。可离线读逐入口对照表，也可重建对象后用 `cuobjdump --dump-sass` 复读这两个函数。[按函数与目标列出的指令及合法地址](../ptx/E80004-barriers-fences-and-memory-orders.md#multimem-code-and-address) · [完整 PTX 与命令](../../examples/disassembly/README.md#multimem)

## 相关条目

[从同一 action 的绝对 PC 找源行](E90002-absolute-pcs-and-line-information.md) · [tcgen05 block-scaled MMA 的操作数和尺度](../ptx/E80001-blockscaled-mma-operands.md) · [TCGEN05 MMA 的发射、完成和供数 · mma-issue](../../microbench/nvidia/b300/tensor/E20003-tcgen05-mma-issue-and-completion.md#mma-issue)
