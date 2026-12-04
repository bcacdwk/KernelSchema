# E80001　tcgen05 block-scaled MMA 的操作数和尺度

tcgen05 block-scaled MMA 分开传 D 的 TMEM 地址、A/B 描述符、指令描述字、两侧 scale 的 TMEM 地址和是否累加等操作数。K96 时 block16 每行/列消耗 6 个逻辑 scale，block32 消耗 3 个；实际物理布置另由 scale layout 指定。

适用条件为 PTX，PTX ISA 9.1/9.2，SM103a K96 规范和 13.1.115 实际对象分列。

[可离线组装的完整模块](../../examples/disassembly/blockscaled.ptx) · [按同一函数核偏移](../../examples/disassembly/sass_offsets.py)

<a id="contract"></a>

## 输入和验证

在 ptxas 13.1.115、sm_103a 上，单 CTA 教学探针的 block16 汇编为一处 UTCOMMA.BLOCK16。例 89 的静态 cubin 分别有单/双 CTA 实例；二者的偏移和参与者协议不可混用。该教学 PTX 只用于汇编/反汇编，未初始化可运行的 TMEM 和数据。

<a id="build-target"></a>

## 让 PTX 和 cubin 来自同一个输入

问题是“这版编译器到底为这份 CUDA 输入生成了什么”。例 89 的两个配置调用 CuTe 的 SM103 Ultra atom。VS16 单 CTA 分支在该版本头文件第 1937 行使用 `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16`，双 CTA 分支在第 2006 行使用 `cta_group::2`。形状、分组大小、源操作数与累加类型应先从调用方的实际实例恢复。

<a id="detail-3"></a>

对仓内人工模块，在 `examples/disassembly` 用 `ptxas -arch=sm_103a blockscaled.ptx -o probe.cubin`，再用 `cuobjdump --dump-sass probe.cubin > probe.sass`。本机 13.1.115 对应组 1、一处 block16、首相对 PC 0xb0。例 89 的另一次构建从 CUTLASS e8ecfad7、nvcc / ptxas 13.1.115 得到 PTX，并把生成的该 PTX 作为 ptxas 的唯一输入。[完整教学输入与命令](../../examples/disassembly/README.md)

<a id="detail-4"></a>

例 89 的对照另以 103f、103 分别生成各自的输入和输出。13.1.115 的 `compute_103f → sm_103f` 同样生成完整例 89 的两个 block16 函数，cubin SHA-256 为 `5bedcfb5dc16cec5e69afd4851d79d8f08eb56a44bcfdd9c4fa889091c9f783c`。通用 `compute_103` 在 nvcc 的 PTX 验证阶段报告 16 处 MMA 不受支持，没有成功的 cubin。要确认目标卡正确性还需实际运行例 89 的 host-reference 比较。Python 4.4.0 另有自己的架构门禁。

<a id="operands"></a>

## 怎样读确切操作数和同步约束

SS 取 SMEM A/B 描述符，TS 的 A 改为 TMEM 地址。warp mma.sync 的 s8 或整数变体和 tcgen05 的 kind 需查各自表行。旧示意的裸 .multicast 被拒；.multicast::cluster 配相符 16-bit mask 可汇编。旧 cvt.rn.f16x2.e2m1x2 给 8-bit 源可编、16-bit 源被拒。程序中出现拼写仅支持定位。

<a id="scale-vector"></a>

## 单次 K96 消耗多少个 scale

按同条矩阵形状与 block size 计算。K96 的 block32 取 M×3 与 3×N 的两侧 scale；block16 改为 M×6 与 6×N。mainloop tile K768 与 problem K 分别记在实现和输入行。

<a id="ashift"></a>

## 融合 .ashift 与独立 shift 怎样区分

先写清 TS 或 SS、A 空间、B collector、kind、.ws 与 discard/lastuse，再跑对应 assembler。把 use/fill、SS 或 .ws 拼到同一形式有实际拒绝。独立 tcgen05.shift...down 另有形参。

<a id="detail-8"></a>

## B300 的单指令 K96 是否等于 kernel 接受 K=96 就更快 1.5×

PTX 8.8 里的 K=96 变体要同时核具体 FP4 block-scaled kind、2CTA group、输入表示与支持这个变体的目标；sm_103、sm_103f、sm_103a 对具体指令不同。K96 对 block32 是每侧每个相应外轴 3 个 scale；block16 为 6 个。4×与再 1.5×相乘为 6×，但 H100 FP8/B200 FP4/B300 FP4 是跨精度、跨卡的厂商峰值口径。它不是测量相同内核的加速，K tile=768 也不是单指令的 K。已有编译矩阵对 generic、family、specific 的差异逐实际输入列出。[基于完整模块的 ptxas 目标对照](E80002-target-and-assembler-matrix.md#contract)

<a id="enum-operands"></a>

## 包装器接受的操作数枚举

按 [具名 wrapper、参数与允许值](E80001-wrapper-enums.tsv) 同时匹配函数名和 argument。只有该特化接受的值才可代入；例如目的空间、CTA group、kind 或 scope 是各自独立的约束。这里的 C++ 枚举集合不代替对应目标 ptxas 对整条指令的检查。

## 相关条目

[SM103 指令形式与汇编目标](E80002-target-and-assembler-matrix.md) · [同一 cubin 的函数和相对 PC](../sass/E90001-cubin-function-offsets.md) · [例 89 的 SFA、SFB 地址与容量](../cute-cpp/E60001-blockscaled-scale-layout.md)
