# PTX · 从完整变体读参与者、载荷、数值和完成

先将指令的形状、操作数、状态空间、同步和类型分开。完整 PTX 输入、发行版本、实际性能是不同证据；这些解码规则只在相应族及其已声明形式中使用。

<a id="mma"></a>

### 同为 m16n8k16，哪一段表示精度，哪个参与者必须一致

warp 的 mma.sync.aligned 先在 mMnNkK 中给出一条指令的逻辑 M/N/K；接下来的 row/col 是 A 和 B 的解释。常见四个类型字段依次是 D、A、B、C。以 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 为例，一个 warp 协作按 16×8×16 用 FP16 A/B、FP32 累加和输出；不能把整 CTA 与单条 K 混算。对 .sp 形式还要匹配稀疏元数据及该指令的支持类型。实际 CuTe SM80 例的 C、D 各四个 float 可从 lane 数独立算出。[同源码接口的 SM80 反例](../cute-cpp/hopper-mma-operands.md#warp-control) · [PTX warp MMA](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

<a id="wgmma"></a>

### 看到 wgmma.mma_async 后怎样选累加分片和等待

Hopper 的这组形状写为 m64nNkK，由四 warp 共同发射。常见 `wgmma.mma_async[.sp].sync.aligned.<shape>.<D>.<A>.<B>[.satfinite]` 中，.sp 需要稀疏元数据；.satfinite 是有相应支持的整数变体的饱和选项。N 决定每 lane 的累加器容量，K 与 A/B 表示及稠密性有关。从 PTX 名字看不出 A 是否来自 shared descriptor 或寄存器，要读实际操作数；修改后必须满足同 warpgroup 的提交/等待，再消费结果。静态出现并不说明在目标 B300 运行。[按 N/精度计算 C 寄存器](../cute-cpp/hopper-mma-operands.md#accumulator) · [PTX warpgroup MMA](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma)

<a id="memory"></a>

### 缓存提示 128B 是否表示每个 lane 读了 128 个字节

读写首先看状态空间：global、shared 或其 cluster/CTA 子空间、local、const、param 均有不同的地址来源。末尾 b/s/u/f 加位宽给数据表示；v2/v4 等向量修饰表示每个操作数包含多个元素。例如 ld.global.v4.u32 的每条活动 lane 读取 4×4=16 B，一个满 warp 的逻辑载荷是 512 B。实际经过的 sectors 和 DRAM 字节还取决于地址、掩码、对齐和 cache。L2::128B/64B/256B 是缓存预取提示，不是向量宽度；.ca/.cg 等缓存操作、L1 eviction 选项也不产生线程同步。volatile、relaxed/acquire 或 release 的可见性与 .cta/.cluster/.gpu/.sys 范围须各自满足。[以 float4 尾块说明载荷和合法地址](../cuda-cpp/vector-copy-tail.md) · [PTX load](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-ld) · [PTX store](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-st)

<a id="matrix-copy"></a>

### ldmatrix 的 x 数与每个 lane 的普通 vector load 有何不同

ldmatrix 是 warp 对 shared 矩阵片段的集体装载。m8n8 等字段是矩阵形状，x1/x2/x4 是一条指令处理的矩阵数，.trans 改变分片排布。不能把 x4 直接解释成每个 lane 的四个相邻标量。反向的 stmatrix 也要与实际 warp 参与、shared 地址、元素位宽及其 .trans 映射匹配。用目标 MMA 前先让 thread/value 分区与所选加载 atom 保持一致。 [PTX ldmatrix](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix) · [PTX stmatrix](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-stmatrix)

<a id="async"></a>

### 同样从 global 读，谁的完成可以解锁消费者

普通 cp.async 的传输字节是实际指令操作数。发起线程通过 commit_group/wait_group 管理已发出的组；mbarrier-arrive 变体把已预留的到达或普通到达与此前工作关联。cp.async.bulk 或其 tensor 形式由地址方向选择完成：global→shared 的 complete_tx::bytes 用指定 mbarrier 完成字节记账，shared→global 的 bulk_group 由发起方提交/等组。tensorMap 负责多维布局，multicast 的掩码选择目的 CTA，gather4/scatter4 则改变被访问的逻辑行。不要用普通 cp.async 的 wait_group 等某个 TMA 的 mbarrier；也不要从 .L2::128B 推出实际 cp-size。[同一 paged decode 中并存的两种完成协议](../cute-dsl/copy-and-completion.md#ordinary-async) · [PTX bulk tensor](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor)

<a id="mbarrier"></a>

### 同一个 barrier 对象为什么下一轮仍可能没准备好

mbarrier.init 给期望 arrival 数；arrive 与 expect_tx 分别改变线程到达与待完成事务的记账，arrive.expect_tx 可在一次操作中同时登记。消费者要等本 phase 的条件，test_wait/try_wait 返回的谓词或 token/parity 属于该轮，phase 轮转后必须更新。cluster-shared 与 CTA-shared 指向的 barrier 所有者可能不同。fence 建立选中 scope/proxy 的内存次序，不会自动替一个缺席的线程 arrive。[proxy 与线程会合各自的责任](operand-and-synchronization-contracts.md#synchronization) · [PTX mbarrier](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier)

<a id="tmem"></a>

### tcgen05.ld/st/cp 的方向怎样从操作数辨认

ld 把 TMEM 数据送入 warp 寄存器，st 反向写 TMEM，cp 按共享描述符向 TMEM 搬运。访问形状与 .xR 给出参与 datapath、模式宽度和重复数，pack::16b/unpack::16b 改变 16 位元素装字。独立 wait::ld、wait::st 管各自的读写，MMA 的完成可通过 commit 关联到 mbarrier；group::1/2 的发起、分配与释放参与者有自己的要求。MMA 的 kind、idesc 和 A 来自 shared 或 TMEM 会改变合法变体，不能从同样的助记符补造实际精度。[五组访问形状的实际字数，包括 16x32bx2](../cute-cpp/tmem-transfer-width.md#register-count) · [分配、完成和回收的实际顺序](b300-blockscaled-mma.md#two-cta-lifecycle)

<a id="atomics"></a>

### 只有目标值需要原子更新时，是否要把旧值送回寄存器

atom 读改写并返回原值，可用于后续分配/决策。red 执行相应归约而无相同的旧值返回。操作（add/min/max/and/or/xor 等）还需与元素类型、状态空间和作用域相容；相同数值操作在 CTA 内共享位置和多个 CTA 共用的 global 地址上有不同的争用者。不要用静态 opcode 数量替动态冲突率。 [PTX atom](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom) · [PTX red](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-red)

<a id="conversion"></a>

### 怎样从 cvt 辨认是数值转换还是搬运原比特

对普通 cvt，类型顺序是目的、源。rn/rz/rp/rm 分别指最近、向零、向正无穷、向负无穷的相应舍入；.satfinite、packed x2/x4 和随机舍入形式各有额外的类型或操作数限制。位型重解释不会执行这些数值运算。例如软件把两个 FP4 按 nibble 包入一个 byte，不能用“目标寄存器也是 32 位”跳过解码。实际修饰是否支持，先用本目标上的版本化控制查看。[实际半精度舍入的两个中点](../cuda-cpp/half-conversion.md#ties) · [按输入和架构核离线汇编](sm103-assembler-compatibility.md)。

[返回PTX 专题](operand-and-synchronization-contracts.md#operands) · [GPU Wiki 目录](../../README.md)

<a id="r16-inline-variants"></a>

### 从原内联字符串区分同名前缀的操作

同为 load，TMEM→寄存器、共享矩阵 fragment 和 multimem 多端点规约所需操作数与完成事件各异。将实际 spelling 和 wrapper 调用位置配对。[查编译源中的确切形式](representation-and-memory-operands.md)

<a id="client-instruction-spellings"></a>

## 算子内联 PTX 的指针、类型和完成协议如何从原指令判读？

先看操作类，再读形状、元素类型、地址空间、内存序和 CTA group。只登记真实内联汇编中的形式；每条原实现有自己的编译 guard。本表回答写明形式的接口语义。要证明目标卡发射，还要取同一函数的实际 cubin 和同次采集。

[GPU Wiki](../../README.md#by-problem)

<a id="arch-case-0e85b8496263"></a>

### WMMA 与显式 mma.sync 的 fragment 能直接互传吗？

WMMA 通过 load/mma/store 的协同接口处理 fragment，lane 内布局不宜作跨架构 ABI。显式 mma.sync 要按其精确 shape、layout、类型给 D/A/B/C 寄存器组。旧标题“m16n8k8”还收了 m8n8k16 INT8；二者不是一个形状。4-bit 与 1-bit 需核对应 WMMA/MMA 变体的允许架构及 A/B 布局。

[旧章 nvidia-ptx-mma-instructions L6–76](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L6-L76)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>wmma.load.a.sync.aligned.row.m16n16k16.f16 {%r0,...,%r7}, &#91;%sptr&#93;, %ldm</code> | 按 warp 协作的 WMMA 形状与寄存器组加载、MMA 或写回。 | [L20](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L20-L23) |
| <code>wmma.load.b.sync.aligned.col.m16n16k16.f16 {%r0,...,%r7}, &#91;%sptr&#93;, %ldm</code> | 按 warp 协作的 WMMA 形状与寄存器组加载、MMA 或写回。 | [L20](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L20-L23) |
| <code>wmma.load.c.sync.aligned.row.m16n16k16.f32 {%r0,...,%r7}, &#91;%sptr&#93;, %ldm</code> | 按 warp 协作的 WMMA 形状与寄存器组加载、MMA 或写回。 | [L20](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L20-L23) |
| <code>wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%d0,...,%d7}, {%a0,...,%a7}, {%b0,...,%b7}, {%c0,...,%c7}</code> | 按 warp 协作的 WMMA 形状与寄存器组加载、MMA 或写回。 | [L25](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L25-L27) |
| <code>wmma.store.d.sync.aligned.row.m16n16k16.f32 &#91;%ptr&#93;, {%d0,...,%d7}, %ldm</code> | 按 warp 协作的 WMMA 形状与寄存器组加载、MMA 或写回。 | [L29](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L29-L30) |
| <code>wmma.load.a.sync.aligned.row.m8n8k32.s4 {%r0}, &#91;%ptr&#93;, %ldm</code> | 按 warp 协作的 WMMA 形状与寄存器组加载、MMA 或写回。 | [L51](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L51-L54) |
| <code>wmma.mma.sync.aligned.row.col.m8n8k32.s32.s4 {%d0, %d1}, {%a0}, {%b0}, {%c0, %c1}</code> | 按 warp 协作的 WMMA 形状与寄存器组加载、MMA 或写回。 | [L51](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L51-L54) |
| <code>wmma.mma.xor.popc.sync.aligned.row.col.m8n8k128.s32.b1 {%d0, %d1}, {%a0}, {%b0}, {%c0, %c1}</code> | 按 warp 协作的 WMMA 形状与寄存器组加载、MMA 或写回。 | [L56](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L56-L58) |
| <code>mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%d0, %d1}, {%a0}, {%b0}, {%c0, %c1}</code> | warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/s8/s32。 | [L70](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L70-L72) |
| <code>mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%d0,%d1,%d2,%d3}, {%a0,%a1}, {%b0}, {%c0,%c1,%c2,%c3}</code> | warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×8，A/B 布局 row/col，依源形式列出的类型序列 f32/f16/f16/f32。 | [L74](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L74-L76) |

</details>

<a id="arch-case-b46e89ef7dc3"></a>

### m16n8k16 的 FP32 累加器每个 32 位寄存器含几个值？

32 个 lane 共有 16×8=128 个 FP32，故每 lane 4 个 FP32 寄存器，每个放 1 个 FP32。A 的 4 个 b32 可各装两个 f16，B 有 2 个 b32。FP16/BF16 的 k16、TF32 的 k8、FP64 的 m8n8k4 与 INT8/FP8 k32 要分别读；FP8 的 e4m3/e5m2 可以按已支持混合组合。不能把 FP16 的 lane 图直接套到 FP8 或声称单寄存器装两个 f32。

[旧章 nvidia-ptx-mma-instructions L81–128](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L81-L128) · [固定源码 mma_sm80.hpp L105](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm80.hpp#L105-L113)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%d0,%d1,%d2,%d3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3}</code> | warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×16，A/B 布局 row/col，依源形式列出的类型序列 f32/f16/f16/f32。 | [L84](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L84-L86) |
| <code>mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%d0,%d1,%d2,%d3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3}</code> | warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×16，A/B 布局 row/col，依源形式列出的类型序列 f32/bf16/bf16/f32。 | [L88](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L88-L90) |
| <code>mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%d0,%d1,%d2,%d3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3}</code> | warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×8，A/B 布局 row/col，依源形式列出的类型序列 f32/tf32/tf32/f32。 | [L92](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L92-L94) |
| <code>mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%d0,%d1}, {%a0}, {%b0}, {%c0,%c1}</code> | warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×4，A/B 布局 row/col，依源形式列出的类型序列 f64/f64/f64/f64。 | [L96](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L96-L98) |
| <code>mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%d0,%d1,%d2,%d3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3}</code> | warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/s8/s32。 | [L100](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L100-L102) |
| <code>mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%d0,%d1,%d2,%d3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3}</code> | warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e4m3/f32。 | [L108](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L108-L110) |
| <code>mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e4m3.f32 {%d0,%d1,%d2,%d3}, {%a0,%a1,%a2,%a3}, {%b0,%b1}, {%c0,%c1,%c2,%c3}</code> | warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e4m3/f32。 | [L112](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L112-L114) |

</details>

<a id="arch-case-17b91f317b1d"></a>

### WGMMA 的返回寄存器和 group wait 怎样配对？

四个 warp 统一参与同一异步指令，SS A/B 是 SMEM 描述，RS 的 A 来自寄存器。64×128 的 FP32 输出为 8192 个数，128 个线程平均各 64 个寄存器。适用的 m64nNk16 形状按 N 的步进和 dtype 核；warpgroup fence 处理累加器访问序，commit_group 建组，wait_group N 留不超过 N 个较新未完成组。TMA 输入要在 MMA 前达到自己的完成条件。

[旧章 nvidia-ptx-mma-instructions L135–210](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L135-L210) · [旧章 ptx-sass-programming L289–306](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L289-L306) · [固定源码 wgmma_sm90.cu L271](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/hopper/wgmma_sm90.cu#L271-L279)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>wgmma.wait_group.sync.aligned 0</code> | warpgroup 异步 MMA。。 | [L156](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L156-L157) |
| <code>wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%d0,...}, %desc_a, %desc_b, ...</code> | warpgroup 异步 MMA。指令逻辑 M×N×K 为 64×128×16，依源形式列出的类型序列 f32/f16/f16。 | [L176](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L176-L178) |
| <code>wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%d0,...}, {%a0,...,%a7}, %desc_b, ...</code> | warpgroup 异步 MMA。指令逻辑 M×N×K 为 64×128×16，依源形式列出的类型序列 f32/f16/f16。 | [L180](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L180-L182) |
| <code>wgmma.wait_group.sync.aligned N</code> | warpgroup 异步 MMA。。 | [L208](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L208-L210) |

</details>

<a id="arch-case-56d71201c5a7"></a>

### tcgen05.commit 是否可以仿照 WGMMA 只写 CTA group？

SM100 的 tcgen05.mma 由一个 elected thread 为 1CTA 或已配对的 2CTA 发起，accumulator 位于 TMEM。对应 commit 需采用实际 mbarrier 完成形式及地址；旧伪码单写 tcgen05.commit.cta_group::1 在本次汇编对照被拒。tcgen05.wait::ld.sync.aligned 是线程自己的 TMEM load 等待，不能当作 MMA 完成通知。分配列数和共享返回槽、ld/st 的数据组织、释放顺序均须完整。

[旧章 nvidia-ptx-mma-instructions L217–284](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L217-L284) · [固定源码 tmem_allocator_sm100.hpp L78](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/tmem_allocator_sm100.hpp#L78-L86)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>tcgen05.alloc %tmem_addr, %num_columns</code> | TMEM 分配、释放或交还分配权中的 alloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L222](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L222-L223) |
| <code>bar.sync 0</code> | sync/arrive/red 分别控制等待、到达及谓词归约。 | [L225](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L225-L227) |
| <code>tcgen05.mma.cta_group::1.kind::f16 &#91;%tmem_addr&#93;, %desc_a, %desc_b, %idesc, %enable, %scale_d</code> | 第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=f16。 | [L229](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L229-L231) |
| <code>tcgen05.wait.cta_group::1 0</code> | 在第五代 tensor-memory/MMA 协议中处理 wait；按完整后缀选择正确方向和作用域。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L233](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L233-L235) |
| <code>tcgen05.ld &#91;%tmem_addr&#93;, {%r0,...}</code> | TMEM → 寄存器。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L237](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L237-L238) |
| <code>tcgen05.dealloc %tmem_addr, %num_columns</code> | TMEM 分配、释放或交还分配权中的 dealloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L240](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L240-L241) |
| <code>tcgen05.mma.cta_group::1.kind::f16 &#91;%tmem&#93;, %desc_a, %desc_b, ...</code> | 第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=f16。 | [L259](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L259-L260) |
| <code>tcgen05.mma.cta_group::2.kind::f16 &#91;%tmem&#93;, %desc_a, %desc_b, ...</code> | 第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=f16。 | [L262](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L262-L263) |
| <code>tcgen05.alloc %addr, %num_cols</code> | TMEM 分配、释放或交还分配权中的 alloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L269](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L269-L270) |
| <code>tcgen05.dealloc %addr, %num_cols</code> | TMEM 分配、释放或交还分配权中的 dealloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L272](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L272-L273) |
| <code>tcgen05.ld &#91;%tmem_addr+offset&#93;, {%r0,...}</code> | TMEM → 寄存器。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L275](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L275-L277) |
| <code>tcgen05.ld.16x256b &#91;%tmem_addr+offset&#93;, {%r0,...}</code> | TMEM → 寄存器。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L275](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L275-L277) |
| <code>tcgen05.st &#91;%tmem_addr+offset&#93;, {%r0,...}</code> | 寄存器 → TMEM。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L279](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L279-L281) |
| <code>tcgen05.st.16x32b &#91;%tmem_addr+offset&#93;, {%r0,...}</code> | 寄存器 → TMEM。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L279](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L279-L281) |
| <code>tcgen05.st.shared::cluster &#91;%smem_ptr&#93;, &#91;%tmem_addr&#93;, %num_cols</code> | 寄存器 → TMEM。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L283](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L283-L284) |

</details>

<a id="arch-case-3ce6116bec30"></a>

### 结构化稀疏与 ldmatrix 提供的分别是什么？

2:4 的 sparse MMA 由压缩的非零值加 metadata 恢复位置，运行前需按 dtype/metadata 布局预处理；NVFP4 的成对稀疏形式须核对应明确指令。稀疏理论峰值按稠密等价工作量表述，不能保证实机两倍。ldmatrix 把 shared 矩阵片送往 warp 的目标寄存器，x1/x2/x4、trans 和元素打包改变每 lane 的解释；它不完成数值矩阵乘。

[旧章 nvidia-ptx-mma-instructions L293–349](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L293-L349) · [旧章 nvidia-tensor-core-evolution-history L147–151](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-tensor-core-evolution-history.md?plain=1#L147-L151)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>mma.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32 {%d0,...,%d3}, {%a0,...,%a3}, {%b0,...,%b3}, {%c0,...,%c3}</code> | warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 f32/f16/f16/f32。 | [L296](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L296-L299) |
| <code>wgmma.mma_async.sp.sync.aligned.m64n128k32.f32.f16.f16 {%d0,...}, %desc_a, %desc_b, %meta, %selector, ...</code> | warpgroup 异步 MMA。指令逻辑 M×N×K 为 64×128×32，依源形式列出的类型序列 f32/f16/f16，稀疏形式另需对应 metadata。 | [L301](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L301-L305) |
| <code>ldmatrix.sync.aligned.m16n8.x1.shared.b8 {%r0}, &#91;%sptr&#93;</code> | warp 协作从shared读入矩阵寄存器片段。类型 b8。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。 | [L339](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L339-L342) |
| <code>ldmatrix.sync.aligned.m16n8.x2.shared.b8 {%r0,%r1}, &#91;%sptr&#93;</code> | warp 协作从shared读入矩阵寄存器片段。类型 b8。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。 | [L339](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L339-L342) |
| <code>ldmatrix.sync.aligned.m16n8.x4.shared.b8 {%r0,...,%r3}, &#91;%sptr&#93;</code> | warp 协作从shared读入矩阵寄存器片段。类型 b8。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。 | [L339](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-mma-instructions.md?plain=1#L339-L342) |

</details>

<a id="sm120-ptx-fp4-lanes"></a>

## SM120 上这个 FP4 warp atom 如何打包 A/B？

最小例使用 32 线程的 m16n8k64，A/B/SF 与 accumulator 都由普通寄存器承载。这不同于 SM100 的 tcgen05/TMEM。每 lane 的 A 为 32 个 FP4 按 nibble 顺序放进 4 个 uint32，B 为 16 个放进 2 个；每个 uint32 的八个 4-bit 值依序左移 4k，不是把各位拆成八个 bitplane。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-nvfp4-inline-ptx-gemm.md?plain=1#L1-L85)

<a id="sm120-ptx-fp4-scale-c"></a>

## 怎样分辨 scale 行选错与 C fragment 槽写错？

作者以 FlashInfer layout_128x4 的实际返回检查，而非假设普通 row-major。每逻辑 scale row r 的有效物理位置在 4r。单 lane 的四个累加槽依次对 (m0,n0)、(m0,n1)、(m8,n0)、(m8,n1)；奇偶列错误先核 C 的 store 映射。小矩阵参考可由同一量化 payload/scale 反量化再乘 Bᵀ，并逐元素比较，不能只依赖另一后端的 tiny shape。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-nvfp4-inline-ptx-gemm.md?plain=1#L86-L152)

<a id="sm120-ptx-fp4-layout"></a>

## 给 lane t 怎样手算 A、B、SF 的坐标？

取 g=t%4、r=t//4。A 的 row=r+8v1，k=8g+v0+32v2，v0=0…7、v1/v2=0 或1；B 的 row=r、k=8g+v0+32v1，v0=0…7、v1=0或1。SFA 行取 r+(t%2)×8，SFB 行取 r，layout_128x4 再映到各逻辑行的 4 倍物理行，并将四个 uint8 打进一个 uint32。t=5 时 g=1、r=1，初始 A/B 都取 k=8，SFA 的物理 row=36、SFB 为4。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-nvfp4-inline-ptx-gemm.md?plain=1#L153-L210)

<a id="sm120-ptx-fp4-accept"></a>

## 怎样证明 inline atom 与完整 kernel 各自正确？

先在真实目标验证 atom 的编译与访问，再隔离 A/B nibble、scale 的物理坐标、四个 C store 位置。将结果与显式反量化参考及相同输入的库实现比较。单 atom 通过不证明 persistent 多 stage 的吞吐；另一次 4096³ 的 71% CUTLASS 结果属于后续完整 v43，不归给基本 atom。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-nvfp4-inline-ptx-gemm.md?plain=1#L211-L262)

<a id="decide-isa"></a>

## 指令的操作数、地址空间与完成条件

先按完整助记符辨认方向、操作数类型和作用域。一个 load、store 或 fence 只承诺对应指令的效果；另查依赖操作的完成点。

### 元素类型、数值与转换

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-cbe618041a1b"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=mxf4nvf4，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16</code> <br> <code>tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block32</code> <br> <code>tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::〈x〉X；x 取 2、4</code> |
| <a id="decision-84c80f68b326"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=mxf4nvf4，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.sp.cta_group::1.kind::mxf4nvf4.block_scale.block16</code> <br> <code>tcgen05.mma.sp.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X</code> |
| <a id="decision-9dc6d9b575fe"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=mxf4，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.cta_group::1.kind::mxf4.block_scale.block32</code> <br> <code>tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X</code> |
| <a id="decision-377a4e70855c"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=mxf4，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.sp.cta_group::1.kind::mxf4.block_scale.block32</code> <br> <code>tcgen05.mma.sp.cta_group::1.kind::mxf4.block_scale.scale_vec::2X</code> |
| <a id="decision-c7316a7a8cb0"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=mxf8f6f4，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale</code> |
| <a id="decision-1e718239308a"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=mxf8f6f4，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.sp.cta_group::1.kind::mxf8f6f4.block_scale</code> |
| <a id="decision-edf602456d38"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=mxf4nvf4，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16</code> <br> <code>tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block32</code> <br> <code>tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::2X</code> <br> <code>tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X</code> |
| <a id="decision-a65bcb9b4701"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=mxf4nvf4，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.sp.cta_group::2.kind::mxf4nvf4.block_scale.block16</code> <br> <code>tcgen05.mma.sp.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X</code> |
| <a id="decision-48b35d8ddce7"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=mxf4，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.cta_group::2.kind::mxf4.block_scale.block32</code> <br> <code>tcgen05.mma.cta_group::2.kind::mxf4.block_scale.scale_vec::2X</code> |
| <a id="decision-5caec92d371e"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=mxf4，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.sp.cta_group::2.kind::mxf4.block_scale.block32</code> <br> <code>tcgen05.mma.sp.cta_group::2.kind::mxf4.block_scale.scale_vec::2X</code> |
| <a id="decision-7a70a8ed66f2"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=mxf8f6f4，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale</code> |
| <a id="decision-bb3c7c966310"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=mxf8f6f4，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>tcgen05.mma.sp.cta_group::2.kind::mxf8f6f4.block_scale</code> |

固定源码示例。[mma_sm100_umma.hpp L1639-L1651](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cute/arch/mma_sm100_umma.hpp#L1639-L1651) · [mma_sm100_umma.hpp L1710-L1722](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cute/arch/mma_sm100_umma.hpp#L1710-L1722)

### 参考值与误差

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-a4717a961a5a"></a><code>按列出的源与目的格式转换，保留舍入、饱和或打包修饰。目的类型在源类型之前。</code> | <code>cvt.rs.satfinite.e4m3x4.f32</code> |

固定源码示例。[conversion.cuh L386-L389](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/mamba/conversion.cuh#L386-L389)

### 生产者、消费者与完成

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-64820d16d917"></a><code>从 multimem 地址对应的多个位置读取，并按指定算子规约为结果。内存序、scope、标量或向量类型保留在完整拼写。</code> | <code>multimem.ld_reduce.acquire.sys.global.min.u64</code> |
| <a id="decision-178cae828bc4"></a><code>从按接口给定的地址空间读入结果。向量 v4，类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.acquire.sys.v4.u32</code> |
| <a id="decision-46cca62f1fda"></a><code>从按接口给定的地址空间读入结果。类型 b32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.acquire.cta.b32</code> <br> <code>ld.acquire.gpu.b32</code> <br> <code>ld.acquire.sys.b32</code> |
| <a id="decision-6bc1137fd793"></a><code>从按接口给定的地址空间读入结果。类型 s32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.acquire.cta.s32</code> |
| <a id="decision-84bab2e5d8ab"></a><code>从按接口给定的地址空间读入结果。类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.acquire.sys.u32</code> |
| <a id="decision-c2b8616d28f4"></a><code>写入global存储。类型 b32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.async.release.sys.global.b32</code> |
| <a id="decision-accc8170688b"></a><code>写入global存储。类型 b64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.async.mmio.release.sys.global.b64</code> |
| <a id="decision-f7f856266e78"></a><code>写入按接口给定的地址空间存储。类型 s32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.release.cta.s32</code> |
| <a id="decision-7567e95d07c5"></a><code>写入按接口给定的地址空间存储。类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.release.cta.u32</code> <br> <code>st.release.gpu.u32</code> <br> <code>st.release.sys.u32</code> |
| <a id="decision-d25fa0aea53d"></a><code>对 multimem 地址对应的位置执行指定规约写入。内存序、scope、标量或向量类型保留在完整拼写。</code> | <code>multimem.red.release.sys.add.u32</code> <br> <code>multimem.red.release.sys.global.add.u32</code> |
| <a id="decision-69cfad6f2ced"></a><code>将共享地址映射到 cluster 中指定 CTA；仍需由实际 load/store 和完成协议移送或消费数据。</code> | <code>mapa.u64</code> |
| <a id="decision-cd36eaabdd08"></a><code>按完整 sync/arrive/red 模式操作指定 barrier；单次 arrive 不能替代参与者等待。</code> | <code>bar.arrive</code> <br> <code>bar.sync</code> |
| <a id="decision-00c6baaa1847"></a><code>按实际源和目的空间；cp.async 的组提交或等待。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>cp.async.bulk.wait_all</code> <br> <code>cp.async.commit_group</code> <br> <code>cp.async.wait_all</code> <br> <code>cp.async.wait_group</code> |
| <a id="decision-e1ff0b0cbc8a"></a><code>按所列代理/作用域建立顺序。fence 不提供某次异步复制已经写完的独立证明。</code> | <code>fence.acq_rel.cta</code> <br> <code>fence.acq_rel.gpu</code> <br> <code>fence.acq_rel.sys</code> <br> <code>fence.acquire.cta</code> <br> <code>fence.acquire.gpu</code> <br> <code>fence.acquire.sys</code> <br> <code>fence.mbarrier_init.release.cluster</code> |
| <a id="decision-b81ae0680f38"></a><code>按所列代理/作用域建立顺序。fence 不提供某次异步复制已经写完的独立证明。</code> | <code>fence.proxy.alias</code> <br> <code>fence.proxy.async.global</code> <br> <code>fence.proxy.tensormap::generic.acquire.gpu</code> <br> <code>fence.proxy.tensormap::generic.release.gpu</code> <br> <code>fence.release.cluster</code> <br> <code>fence.release.cta</code> <br> <code>fence.release.gpu</code> |
| <a id="decision-daca90e519be"></a><code>按所列代理/作用域建立顺序。fence 不提供某次异步复制已经写完的独立证明。</code> | <code>fence.release.sys</code> |
| <a id="decision-7ec3c2d7634f"></a><code>操作 cluster launch control 的取消请求或已取得的结果；发起请求与从结果提取 CTA 标识是不同步骤。</code> | <code>clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128</code> <br> <code>clusterlaunchcontrol.query_cancel.get_first_ctaid::〈x〉；x 取 x.b32.b128、y.b32.b128、z.b32.b128</code> <br> <code>clusterlaunchcontrol.query_cancel.is_canceled.pred.b128</code> |
| <a id="decision-60f0d45cad60"></a><code>第五代 tensor-memory/MMA 的 fence::after_thread_sync 操作。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。</code> | <code>tcgen05.fence::after_thread_sync</code> |
| <a id="decision-42fd8fa80cdb"></a><code>第五代 tensor-memory/MMA 的 fence::before_thread_sync 操作。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。</code> | <code>tcgen05.fence::before_thread_sync</code> |
| <a id="decision-33410964db59"></a><code>针对 mbarrier 的 arrive.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.b64</code> |
| <a id="decision-8b3337f21209"></a><code>针对 mbarrier 的 arrive.expect_tx.relaxed.cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.expect_tx.relaxed.cluster.b64</code> |
| <a id="decision-9eefc71fc468"></a><code>针对 mbarrier 的 arrive.expect_tx.relaxed.cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.expect_tx.relaxed.cta.b64</code> |
| <a id="decision-4e6f379ebc80"></a><code>针对 mbarrier 的 arrive.expect_tx.release.cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.expect_tx.release.cluster.b64</code> |
| <a id="decision-cb64a5422c60"></a><code>针对 mbarrier 的 arrive.expect_tx.release.cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.expect_tx.release.cta.b64</code> |
| <a id="decision-8b83b1f4124e"></a><code>针对 mbarrier 的 arrive.noComplete.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.noComplete.b64</code> |
| <a id="decision-f8fe8efd3b7f"></a><code>针对 mbarrier 的 arrive.relaxed.cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.relaxed.cluster.b64</code> |
| <a id="decision-9165a0231db2"></a><code>针对 mbarrier 的 arrive.relaxed.cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.relaxed.cta.b64</code> |
| <a id="decision-9ad53fa037db"></a><code>针对 mbarrier 的 arrive.release.cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.release.cluster.b64</code> |
| <a id="decision-23e06274b5c7"></a><code>针对 mbarrier 的 arrive.release.cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.release.cta.b64</code> |
| <a id="decision-4e758804423b"></a><code>针对 mbarrier 的 expect_tx.relaxed.cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.expect_tx.relaxed.cluster.b64</code> |
| <a id="decision-f3767715a219"></a><code>针对 mbarrier 的 expect_tx.relaxed.cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.expect_tx.relaxed.cta.b64</code> |
| <a id="decision-c45c63ac2e0a"></a><code>针对 mbarrier 的 init.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.init.b64</code> |
| <a id="decision-67989edd5aa3"></a><code>针对 mbarrier 的 inval.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.inval.b64</code> |
| <a id="decision-e245b7c628e7"></a><code>针对 mbarrier 的 test_wait.acquire.cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.test_wait.acquire.cluster.b64</code> |
| <a id="decision-f7722ee99afe"></a><code>针对 mbarrier 的 test_wait.parity.acquire.cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.test_wait.parity.acquire.cluster.b64</code> |
| <a id="decision-eb747f111488"></a><code>针对 mbarrier 的 test_wait.parity。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.test_wait.parity</code> |
| <a id="decision-d22425532e9d"></a><code>针对 mbarrier 的 test_wait。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.test_wait</code> |
| <a id="decision-7c60c5c7c229"></a><code>针对 mbarrier 的 try_wait.acquire.cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.try_wait.acquire.cluster.b64</code> |
| <a id="decision-22d16481e814"></a><code>针对 mbarrier 的 try_wait.acquire.cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.try_wait.acquire.cta.b64</code> |
| <a id="decision-765d287b525d"></a><code>针对 mbarrier 的 try_wait.parity.acquire.cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.try_wait.parity.acquire.cluster.b64</code> |
| <a id="decision-d23b4bdee535"></a><code>针对 mbarrier 的 try_wait.parity.acquire.cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.try_wait.parity.acquire.cta.b64</code> |

固定源码示例。[intrinsics.cuh L154-L168](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/kerutils/include/kerutils/device/sm100/intrinsics.cuh#L154-L168) · [sm100_tile_scheduler.hpp L415-L427](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/gemm/kernel/sm100_tile_scheduler.hpp#L415-L427)

### 返回值、状态与作用域

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-6fab1e56f92c"></a><code>从 multimem 地址对应的多个位置读取，并按指定算子规约为结果。内存序、scope、标量或向量类型保留在完整拼写。</code> | <code>multimem.ld_reduce.global.add.acc::〈x〉；x 取 f16.e4m3x4、f16.e5m2x4、f16.v4.e4m3x4、f16.v4.e5m2x4、f32.bf16x2、f32.f16x2、f32.v4.bf16x2、f32.v4.f16x2</code> <br> <code>multimem.ld_reduce.global.add.f32</code> <br> <code>multimem.ld_reduce.global.add.f64</code> <br> <code>multimem.ld_reduce.global.add.s32</code> <br> <code>multimem.ld_reduce.global.add.u32</code> <br> <code>multimem.ld_reduce.global.add.u64</code> <br> <code>multimem.ld_reduce.global.add.v2.f32</code> |
| <a id="decision-61dbc0729041"></a><code>从 multimem 地址对应的多个位置读取，并按指定算子规约为结果。内存序、scope、标量或向量类型保留在完整拼写。</code> | <code>multimem.ld_reduce.global.add.v4.bf16x2</code> <br> <code>multimem.ld_reduce.global.add.v4.f16x2</code> <br> <code>multimem.ld_reduce.global.add.v4.f32</code> <br> <code>multimem.ld_reduce.relaxed.sys.global.add.</code> <br> <code>multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2</code> <br> <code>multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.f16x2</code> <br> <code>multimem.ld_reduce.relaxed.sys.global.add.v4.</code> |
| <a id="decision-fcd0be69d405"></a><code>从 multimem 地址对应的多个位置读取，并按指定算子规约为结果。内存序、scope、标量或向量类型保留在完整拼写。</code> | <code>multimem.ld_reduce.relaxed.sys.global.max.</code> <br> <code>multimem.ld_reduce.relaxed.sys.global.max.v4.</code> <br> <code>multimem.ld_reduce.relaxed.sys.global.min.</code> <br> <code>multimem.ld_reduce.relaxed.sys.global.min.v4.</code> |
| <a id="decision-5cca31422900"></a><code>从global读入结果。向量 v2，类型 s32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.global.nc.L1::.L2::.v2.s32</code> |
| <a id="decision-e22c31d71b41"></a><code>从global读入结果。向量 v2，类型 u64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.global.L1::.L2::.v2.u64</code> |
| <a id="decision-0dca83c4e3ac"></a><code>从global读入结果。向量 v4，类型 s32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.global.nc.L1::.L2::.v4.s32</code> |
| <a id="decision-c32a724689b7"></a><code>从global读入结果。向量 v4，类型 u64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.global.L1::.L2::.L2::.v4.u64</code> |
| <a id="decision-9b2dd5312cd2"></a><code>从global读入结果。向量 v8，类型 s32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.global.nc.L1::evict_normal.L2::evict_normal.L2::256B.v8.s32</code> |
| <a id="decision-6e0176c78d43"></a><code>从global读入结果。类型 b32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.global.nc.L1::evict_last.L2::cache_hint.L2::256B.b32</code> |
| <a id="decision-d524b865787d"></a><code>从按接口给定的地址空间读入结果。向量 v2，类型 u64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.v2.u64</code> |
| <a id="decision-4c38438eb141"></a><code>从按接口给定的地址空间读入结果。向量 v4，类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.relaxed.sys.v4.u32</code> |
| <a id="decision-a35b7cb489b7"></a><code>从按接口给定的地址空间读入结果。类型 b64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.relaxed.cta.b64</code> <br> <code>ld.relaxed.gpu.b64</code> |
| <a id="decision-0b5710bf8b8b"></a><code>从按接口给定的地址空间读入结果。类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.relaxed.sys.u32</code> |
| <a id="decision-57c68edb3ad9"></a><code>从按接口给定的地址空间读入结果。类型 u64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.relaxed.gpu.u64</code> |
| <a id="decision-7a695174c71c"></a><code>写入global存储。向量 v4，类型 f32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.weak.global.cs.v4.f32</code> |
| <a id="decision-9be6acc5054a"></a><code>写入global存储。向量 v4，类型 u64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.global.L1::.L2::.v4.u64</code> |
| <a id="decision-a6053868bcef"></a><code>写入global存储。向量 v8，类型 b32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.global.L2::evict_last.v8.b32</code> |
| <a id="decision-4a4d37c18a48"></a><code>写入global存储。类型 b64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.mmio.relaxed.sys.global.b64</code> |
| <a id="decision-7580f843545e"></a><code>写入按接口给定的地址空间存储。保留该形式的打包类型。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.bulk.weak</code> |
| <a id="decision-bbe71d7a5803"></a><code>写入按接口给定的地址空间存储。向量 v2，类型 b64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.weak.cs.v2.b64</code> |
| <a id="decision-9617357ae439"></a><code>写入按接口给定的地址空间存储。向量 v4，类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.relaxed.sys.v4.u32</code> |
| <a id="decision-a40c26771b0c"></a><code>写入按接口给定的地址空间存储。类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.relaxed.sys.u32</code> |
| <a id="decision-c1c0d2e1d619"></a><code>向 multimem 地址对应的位置写入。内存序、scope、标量或向量类型保留在完整拼写。</code> | <code>multimem.st.global.b32</code> <br> <code>multimem.st.global.b64</code> <br> <code>multimem.st.global.v4.bf16x2</code> <br> <code>multimem.st.global.v4.f16x2</code> <br> <code>multimem.st.global.v4.f32</code> <br> <code>multimem.st.relaxed.sys.global.v2.f32</code> <br> <code>multimem.st.relaxed.sys.global.v4.f32</code> |
| <a id="decision-7828818b3a71"></a><code>向global执行归约写入。向量 v4，类型 f32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>red.relaxed.gpu.global.add.L2::cache_hint.v4.f32</code> |
| <a id="decision-7f7bb199cf30"></a><code>向global执行归约写入。类型 f32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>red.relaxed.gpu.global.add.L2::cache_hint.f32</code> |
| <a id="decision-11be17df016e"></a><code>在参与集合中选出一名 lane；只有对应谓词为真者执行其后的单发起者操作。</code> | <code>elect.sync</code> |
| <a id="decision-505bc9805cda"></a><code>在显式参与掩码内按指定 up/down/bfly/idx 方式取另一 lane 的值；参与者与可取的源 lane 要另核。</code> | <code>shfl.sync.bfly.b32</code> |
| <a id="decision-dd81e3e76e70"></a><code>对 multimem 地址对应的位置执行指定规约写入。内存序、scope、标量或向量类型保留在完整拼写。</code> | <code>multimem.red.relaxed.sys.add.u32</code> |
| <a id="decision-2994f1b42338"></a><code>对三个 32-bit 源的对应位查 8-bit 布尔真值表；同样的三源操作数可因 LUT 不同而得到相反结果。</code> | <code>lop3.b32</code> |
| <a id="decision-fcf141a1a882"></a><code>按 selector 取/重排两个 32-bit 源中的字节；无专用模式时每个目的字节取一个 4-bit 选择字段。</code> | <code>prmt.b32</code> |
| <a id="decision-8d3c5008b857"></a><code>按 selector 取/重排两个 32-bit 源中的字节；无专用模式时每个目的字节取一个 4-bit 选择字段。 本模板的 selector=0x5140。</code> | <code>prmt.b32</code> |
| <a id="decision-1f34db4ff25c"></a><code>按 selector 取/重排两个 32-bit 源中的字节；无专用模式时每个目的字节取一个 4-bit 选择字段。 本模板的 selector=0x5410。</code> | <code>prmt.b32</code> |
| <a id="decision-06314e013e3a"></a><code>按 selector 取/重排两个 32-bit 源中的字节；无专用模式时每个目的字节取一个 4-bit 选择字段。 本模板的 selector=0xba98。</code> | <code>prmt.b32</code> |
| <a id="decision-eb4a8db860cc"></a><code>按列出的源与目的格式转换，保留舍入、饱和或打包修饰。目的类型在源类型之前。</code> | <code>cvt.pack.sat.s4.s32.b32</code> <br> <code>cvt.pack.sat.s8.s32.b32</code> <br> <code>cvt.pack.sat.u4.s32.b32</code> <br> <code>cvt.pack.sat.u8.s32.b32</code> <br> <code>cvt.rn.relu.bf16x2.f32</code> <br> <code>cvt.rn.relu.f16x2.f32</code> <br> <code>cvt.rn.tf32.f32</code> |
| <a id="decision-83b675b94bde"></a><code>按列出的源与目的格式转换，保留舍入、饱和或打包修饰。目的类型在源类型之前。</code> | <code>cvt.rs.f16x2.f32</code> |
| <a id="decision-03ec1c5775f8"></a><code>按实际源和目的空间；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>cp.async.bulk.prefetch.L2.global</code> <br> <code>cp.async.bulk.prefetch.tensor.1d.L2.global</code> <br> <code>cp.async.bulk.prefetch.tensor.2d.L2.global</code> <br> <code>cp.async.bulk.prefetch.tensor.3d.L2.global</code> <br> <code>cp.async.bulk.prefetch.tensor.3d.L2.global.im2col</code> <br> <code>cp.async.bulk.prefetch.tensor.4d.L2.global</code> <br> <code>cp.async.bulk.prefetch.tensor.4d.L2.global.im2col</code> |
| <a id="decision-f80cb6206ccc"></a><code>按实际源和目的空间；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>cp.async.bulk.prefetch.tensor.5d.L2.global</code> <br> <code>cp.async.bulk.prefetch.tensor.5d.L2.global.im2col</code> |
| <a id="decision-ff751b0f6519"></a><code>提示相应地址和缓存层级；指令本身不向调用者返回被读数据。</code> | <code>prefetch.const.tensormap</code> <br> <code>prefetch.global.L1</code> <br> <code>prefetch.global.L2</code> <br> <code>prefetch.param.tensormap</code> <br> <code>prefetch.tensormap</code> |
| <a id="decision-f18d6edfc9d9"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=f16。</code> | <code>tcgen05.mma.cta_group::1.kind::f16</code> <br> <code>tcgen05.mma.ws.cta_group::1.kind::f16</code> |
| <a id="decision-7714e5493c22"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=f16，稀疏形式另需对应 metadata。</code> | <code>tcgen05.mma.sp.cta_group::1.kind::f16</code> |
| <a id="decision-dd5436ff402c"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=f8f6f4。</code> | <code>tcgen05.mma.cta_group::1.kind::f8f6f4</code> |
| <a id="decision-281f8d9aeacc"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=f8f6f4，稀疏形式另需对应 metadata。</code> | <code>tcgen05.mma.sp.cta_group::1.kind::f8f6f4</code> |
| <a id="decision-4033828338cd"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=i8。</code> | <code>tcgen05.mma.cta_group::1.kind::i8</code> |
| <a id="decision-cafe515573c7"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=i8，稀疏形式另需对应 metadata。</code> | <code>tcgen05.mma.sp.cta_group::1.kind::i8</code> |
| <a id="decision-f5f3400ec307"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=tf32。</code> | <code>tcgen05.mma.cta_group::1.kind::tf32</code> |
| <a id="decision-1bdcb4be446f"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=1，MMA kind=tf32，稀疏形式另需对应 metadata。</code> | <code>tcgen05.mma.sp.cta_group::1.kind::tf32</code> |
| <a id="decision-657b441e585d"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=f16。</code> | <code>tcgen05.mma.cta_group::2.kind::f16</code> |
| <a id="decision-c74860327dd2"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=f16，稀疏形式另需对应 metadata。</code> | <code>tcgen05.mma.sp.cta_group::2.kind::f16</code> |
| <a id="decision-7fe91fe08dc6"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=f8f6f4。</code> | <code>tcgen05.mma.cta_group::2.kind::f8f6f4</code> |
| <a id="decision-a8b2902d9e58"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=f8f6f4，稀疏形式另需对应 metadata。</code> | <code>tcgen05.mma.sp.cta_group::2.kind::f8f6f4</code> |
| <a id="decision-f87fba9dd5dd"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=i8。</code> | <code>tcgen05.mma.cta_group::2.kind::i8</code> |
| <a id="decision-07f4278e0704"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=i8，稀疏形式另需对应 metadata。</code> | <code>tcgen05.mma.sp.cta_group::2.kind::i8</code> |
| <a id="decision-45801f925bcf"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=tf32。</code> | <code>tcgen05.mma.cta_group::2.kind::tf32</code> |
| <a id="decision-dddffd80ec9e"></a><code>第五代 tensor-core 异步矩阵操作。CTA group=2，MMA kind=tf32，稀疏形式另需对应 metadata。</code> | <code>tcgen05.mma.sp.cta_group::2.kind::tf32</code> |

固定源码示例。[utils.h L74-L74](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/utils.h#L74-L74) · [utils.h L83-L83](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/utils.h#L83-L83)

### 存储空间、地址与对齐

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-6292faa8131c"></a><code>global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes</code> <br> <code>cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::〈x〉.L2::cache_hint；x 取 1、2</code> |
| <a id="decision-5e736d8c1cad"></a><code>global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>〈x〉::2.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint；x 取 cp.async.bulk.tensor.1d.cta_group、cp.async.bulk.tensor.2d.cta_group、cp.async.bulk.tensor.3d.cta_group、cp.async.bulk.tensor.3d.im2col.cta_group、cp.async.bulk.tensor.4d.cta_group、cp.async.bulk.tensor.4d.im2col.cta_group、cp.async.bulk.tensor.5d.cta_group、cp.async.bulk.tensor.5d.im2col.cta_group</code> |
| <a id="decision-4d9fc3ba35cd"></a><code>global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>〈x〉::2.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint；x 取 cp.async.bulk.tensor.1d.cta_group、cp.async.bulk.tensor.2d.cta_group、cp.async.bulk.tensor.3d.cta_group、cp.async.bulk.tensor.3d.im2col.cta_group、cp.async.bulk.tensor.4d.cta_group、cp.async.bulk.tensor.4d.im2col.cta_group、cp.async.bulk.tensor.5d.cta_group、cp.async.bulk.tensor.5d.im2col.cta_group</code> |
| <a id="decision-2eef76a43e76"></a><code>global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>〈x〉::cluster.global.im2col.mbarrier::complete_tx::bytes.multicast::cluster；x 取 cp.async.bulk.tensor.3d.shared、cp.async.bulk.tensor.4d.shared、cp.async.bulk.tensor.5d.shared</code> <br> <code>〈x〉::cluster.global.im2col.mbarrier::complete_tx::bytes；x 取 cp.async.bulk.tensor.3d.shared、cp.async.bulk.tensor.4d.shared、cp.async.bulk.tensor.5d.shared</code> |
| <a id="decision-6e375f843104"></a><code>global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>〈x〉::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint；x 取 cp.async.bulk.shared、cp.async.bulk.tensor.1d.shared、cp.async.bulk.tensor.2d.shared、cp.async.bulk.tensor.3d.shared、cp.async.bulk.tensor.4d.shared、cp.async.bulk.tensor.5d.shared</code> |
| <a id="decision-d82bf1aba792"></a><code>global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>〈x〉::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint；x 取 cp.async.bulk.tensor.1d.shared、cp.async.bulk.tensor.2d.shared、cp.async.bulk.tensor.3d.shared、cp.async.bulk.tensor.4d.shared、cp.async.bulk.tensor.5d.shared</code> <br> <code>〈x〉::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster；x 取 cp.async.bulk.tensor.1d.shared、cp.async.bulk.tensor.2d.shared、cp.async.bulk.tensor.3d.shared、cp.async.bulk.tensor.4d.shared、cp.async.bulk.tensor.5d.shared</code> |
| <a id="decision-c2572c862ea4"></a><code>global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>〈x〉::cluster.global.mbarrier::complete_tx::bytes；x 取 cp.async.bulk.tensor.1d.shared、cp.async.bulk.tensor.2d.shared、cp.async.bulk.tensor.3d.shared、cp.async.bulk.tensor.4d.shared、cp.async.bulk.tensor.5d.shared</code> <br> <code>〈x〉::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint；x 取 cp.async.bulk.shared、cp.async.bulk.tensor.1d.shared、cp.async.bulk.tensor.2d.shared、cp.async.bulk.tensor.3d.shared、cp.async.bulk.tensor.4d.shared、cp.async.bulk.tensor.5d.shared</code> |
| <a id="decision-152c808cc192"></a><code>global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>〈x〉::cta.global.mbarrier::complete_tx::bytes.tile.L2::cache_hint；x 取 cp.async.bulk.tensor.1d.shared、cp.async.bulk.tensor.2d.shared、cp.async.bulk.tensor.3d.shared、cp.async.bulk.tensor.4d.shared、cp.async.bulk.tensor.5d.shared</code> <br> <code>〈x〉::cta.global.mbarrier::complete_tx::bytes.tile；x 取 cp.async.bulk.tensor.1d.shared、cp.async.bulk.tensor.2d.shared、cp.async.bulk.tensor.3d.shared、cp.async.bulk.tensor.4d.shared、cp.async.bulk.tensor.5d.shared</code> |
| <a id="decision-7ba617ea9436"></a><code>global → shared；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>cp.async.cg.shared.global.L2::cache_hint.L2::256B</code> |
| <a id="decision-2ce31f9ce2a4"></a><code>shared → global；bulk group。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>cp.async.bulk.global.shared::cta.bulk_group.L2::128B</code> <br> <code>cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint</code> <br> <code>cp.async.bulk.tensor.1d.global.shared::cta.bulk_group</code> <br> <code>cp.async.bulk.tensor.1d.global.shared::cta.bulk_group.tile</code> <br> <code>cp.async.bulk.tensor.2d.global.shared::cta.bulk_group</code> <br> <code>cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.tile</code> <br> <code>cp.async.bulk.tensor.3d.global.shared::cta.bulk_group</code> |
| <a id="decision-77242a0d9972"></a><code>shared → global；bulk group。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>cp.async.bulk.tensor.4d.global.shared::cta.bulk_group</code> <br> <code>cp.async.bulk.tensor.5d.global.shared::cta.bulk_group</code> <br> <code>cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32</code> <br> <code>〈x〉::cta.add.bulk_group；x 取 cp.reduce.async.bulk.tensor.1d.global.shared、cp.reduce.async.bulk.tensor.2d.global.shared、cp.reduce.async.bulk.tensor.3d.global.shared、cp.reduce.async.bulk.tensor.4d.global.shared、cp.reduce.async.bulk.tensor.5d.global.shared</code> |
| <a id="decision-f1ac0e3c6e70"></a><code>shared → global；bulk group。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>〈x〉::cta.im2col_no_offs.bulk_group；x 取 cp.async.bulk.tensor.3d.global.shared、cp.async.bulk.tensor.4d.global.shared、cp.async.bulk.tensor.5d.global.shared</code> |
| <a id="decision-a8675f73d3fe"></a><code>warp 协作从shared::cta读入矩阵寄存器片段。保留该形式的打包类型。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ldmatrix.sync.aligned.m16n16.x1.trans.shared::cta.b8x16.b4x16_p64</code> <br> <code>ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8x16.b4x16_p64</code> |
| <a id="decision-8834a7f149ba"></a><code>warp 协作从shared读入矩阵寄存器片段。保留该形式的打包类型。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64</code> <br> <code>ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b6x16_p32</code> <br> <code>ldmatrix.sync.aligned.m8n16.x2.shared.b8x16.b4x16_p64</code> <br> <code>ldmatrix.sync.aligned.m8n16.x2.shared.b8x16.b6x16_p32</code> <br> <code>ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b4x16_p64</code> <br> <code>ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b6x16_p32</code> |
| <a id="decision-442577fd854d"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×128，A/B 布局 row/col，依源形式列出的类型序列 s32/b1/b1/s32。</code> | <code>mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.and.popc</code> <br> <code>mma.sync.aligned.m16n8k128.row.col.s32.b1.b1.s32.xor.popc</code> |
| <a id="decision-debe03d0adfd"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×128，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/s4/s32，稀疏形式另需对应 metadata，含 satfinite 模式。</code> | <code>mma.sp.sync.aligned.m16n8k128.row.col.s32.s4.s4.s32.satfinite</code> <br> <code>mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.s32.s4.s4.s32.satfinite</code> |
| <a id="decision-82766ac60f9e"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×128，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/u4/s32，稀疏形式另需对应 metadata，含 satfinite 模式。</code> | <code>mma.sp.sync.aligned.m16n8k128.row.col.s32.s4.u4.s32.satfinite</code> <br> <code>mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.s32.s4.u4.s32.satfinite</code> |
| <a id="decision-3728233b127e"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×128，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/s4/s32，稀疏形式另需对应 metadata，含 satfinite 模式。</code> | <code>mma.sp.sync.aligned.m16n8k128.row.col.s32.u4.s4.s32.satfinite</code> <br> <code>mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.s32.u4.s4.s32.satfinite</code> |
| <a id="decision-b6335acaebb9"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×128，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/u4/s32，稀疏形式另需对应 metadata，含 satfinite 模式。</code> | <code>mma.sp.sync.aligned.m16n8k128.row.col.s32.u4.u4.s32.satfinite</code> <br> <code>mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.s32.u4.u4.s32.satfinite</code> |
| <a id="decision-7a90c8d01dad"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×128，MMA kind=mxf4nvf4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e2m1/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue8m0</code> <br> <code>mma.sync.aligned.kind::mxf4nvf4.sp::ordered_metadata.block_scale.scale_vec::2X.m16n8k128.row.col.f32.e2m1.e2m1.f32.ue8m0</code> |
| <a id="decision-d282f3ed0ca5"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×128，MMA kind=mxf4nvf4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e2m1/f32，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf4nvf4.sp::ordered_metadata.block_scale.scale_vec::4X.m16n8k128.row.col.f32.e2m1.e2m1.f32.ue4m3</code> |
| <a id="decision-3cab2ca9942c"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/s8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32.satfinite</code> |
| <a id="decision-4b5a4ae84143"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/u8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32.satfinite</code> |
| <a id="decision-65e1b099c7c2"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/s8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k16.row.col.s32.u8.s8.s32.satfinite</code> |
| <a id="decision-06ef8a1d1311"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/u8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k16.row.col.s32.u8.u8.s32.satfinite</code> |
| <a id="decision-15111ef6ce7c"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×256，A/B 布局 row/col，依源形式列出的类型序列 s32/b1/b1/s32。</code> | <code>mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc</code> <br> <code>mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc</code> |
| <a id="decision-36b256a96954"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/s4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32.satfinite</code> |
| <a id="decision-aef9450523c4"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/u4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k32.row.col.s32.s4.u4.s32.satfinite</code> |
| <a id="decision-e0ee2772ea6f"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/s8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite</code> |
| <a id="decision-c3c440b2899f"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/u8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32.satfinite</code> |
| <a id="decision-3021d87cabd5"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/s4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k32.row.col.s32.u4.s4.s32.satfinite</code> |
| <a id="decision-5c11346e35fc"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/u4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k32.row.col.s32.u4.u4.s32.satfinite</code> |
| <a id="decision-cfc4a7a08271"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/s8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32.satfinite</code> |
| <a id="decision-68c21d645879"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/u8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32.satfinite</code> |
| <a id="decision-4d0f0b1a9d4f"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e2m1/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e2m1.f32.ue8m0</code> |
| <a id="decision-ff4ecc52bb9d"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e2m3/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e2m3.f32.ue8m0</code> |
| <a id="decision-cfec23cf55e0"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e3m2/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e3m2.f32.ue8m0</code> |
| <a id="decision-15b0e9e5e55c"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e4m3/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0</code> |
| <a id="decision-983b62b919ae"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e5m2/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e5m2.f32.ue8m0</code> |
| <a id="decision-bffb6deccff7"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m3/e2m1/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m3.e2m1.f32.ue8m0</code> |
| <a id="decision-31f336f7f938"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m3/e2m3/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m3.e2m3.f32.ue8m0</code> |
| <a id="decision-dea4cf2a7c39"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m3/e3m2/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m3.e3m2.f32.ue8m0</code> |
| <a id="decision-503be9445027"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m3/e4m3/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m3.e4m3.f32.ue8m0</code> |
| <a id="decision-e7cb6539577b"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m3/e5m2/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m3.e5m2.f32.ue8m0</code> |
| <a id="decision-a160ccbac410"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e3m2/e2m1/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e3m2.e2m1.f32.ue8m0</code> |
| <a id="decision-d981757ac6b7"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e3m2/e2m3/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e3m2.e2m3.f32.ue8m0</code> |
| <a id="decision-31e4bbab3143"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e3m2/e3m2/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e3m2.e3m2.f32.ue8m0</code> |
| <a id="decision-70b367ec4816"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e3m2/e4m3/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e3m2.e4m3.f32.ue8m0</code> |
| <a id="decision-9b6b6e2b3d84"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e3m2/e5m2/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e3m2.e5m2.f32.ue8m0</code> |
| <a id="decision-7357028fb7f3"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e2m1/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0</code> |
| <a id="decision-4cf4d44b0e06"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e2m3/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0</code> |
| <a id="decision-dcbbcb4c5646"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e3m2/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e3m2.f32.ue8m0</code> |
| <a id="decision-d6dc3a73c75b"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e4m3/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0</code> |
| <a id="decision-bd83c2d95b22"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e5m2/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e5m2.f32.ue8m0</code> |
| <a id="decision-c4e7952cd5b5"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e2m1/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e5m2.e2m1.f32.ue8m0</code> |
| <a id="decision-fa066f4084b1"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e2m3/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e5m2.e2m3.f32.ue8m0</code> |
| <a id="decision-e4780bbedd1a"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e3m2/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e5m2.e3m2.f32.ue8m0</code> |
| <a id="decision-7a305d1dd5f0"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e4m3/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e5m2.e4m3.f32.ue8m0</code> |
| <a id="decision-272187133f0e"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×32，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e5m2/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e5m2.e5m2.f32.ue8m0</code> |
| <a id="decision-ca2665f92b53"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×4，A/B 布局 row/col，依源形式列出的类型序列 f64/f64/f64/f64。</code> | <code>mma.sync.aligned.m16n8k4.row.col.f64.f64.f64.f64.rn</code> |
| <a id="decision-846e130e5734"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/s4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32.satfinite</code> |
| <a id="decision-0d2ebdaaef5b"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/u4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32.satfinite</code> |
| <a id="decision-db0eb6b0103c"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/s8/s32，稀疏形式另需对应 metadata，含 satfinite 模式。</code> | <code>mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32.satfinite</code> <br> <code>mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32.satfinite</code> |
| <a id="decision-64df39276793"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/u8/s32，稀疏形式另需对应 metadata，含 satfinite 模式。</code> | <code>mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.u8.s32.satfinite</code> <br> <code>mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.u8.s32.satfinite</code> |
| <a id="decision-fe68e1686a17"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/s4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32.satfinite</code> |
| <a id="decision-ddd316667472"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/u4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32.satfinite</code> |
| <a id="decision-74fae78945f4"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/s8/s32，稀疏形式另需对应 metadata，含 satfinite 模式。</code> | <code>mma.sp.sync.aligned.m16n8k64.row.col.s32.u8.s8.s32.satfinite</code> <br> <code>mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.u8.s8.s32.satfinite</code> |
| <a id="decision-3187fa276ba1"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/u8/s32，稀疏形式另需对应 metadata，含 satfinite 模式。</code> | <code>mma.sp.sync.aligned.m16n8k64.row.col.s32.u8.u8.s32.satfinite</code> <br> <code>mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.u8.u8.s32.satfinite</code> |
| <a id="decision-cdaf6e387d04"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf4nvf4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e2m1/f32/ue8m0，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0</code> <br> <code>mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue8m0</code> |
| <a id="decision-88a88f604cdb"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf4nvf4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e2m1/f32，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3</code> |
| <a id="decision-18b548797905"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e2m1/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0</code> |
| <a id="decision-77467c09015b"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e2m3/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e2m1.e2m3.f32.ue8m0</code> |
| <a id="decision-0cb6972a2d6f"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e3m2/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e2m1.e3m2.f32.ue8m0</code> |
| <a id="decision-974664e70e92"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e4m3/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e2m1.e4m3.f32.ue8m0</code> |
| <a id="decision-cd6ab67a645c"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m1/e5m2/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e2m1.e5m2.f32.ue8m0</code> |
| <a id="decision-ff25cc5f9398"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m3/e2m1/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e2m3.e2m1.f32.ue8m0</code> |
| <a id="decision-275a7a1de1dc"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m3/e2m3/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e2m3.e2m3.f32.ue8m0</code> |
| <a id="decision-15807b9156af"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m3/e3m2/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e2m3.e3m2.f32.ue8m0</code> |
| <a id="decision-acea436ff0ae"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m3/e4m3/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e2m3.e4m3.f32.ue8m0</code> |
| <a id="decision-9433f49a3e8d"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e2m3/e5m2/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e2m3.e5m2.f32.ue8m0</code> |
| <a id="decision-0375e0c595a7"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e3m2/e2m1/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e3m2.e2m1.f32.ue8m0</code> |
| <a id="decision-976fafd9bfad"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e3m2/e2m3/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e3m2.e2m3.f32.ue8m0</code> |
| <a id="decision-0018c910ed86"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e3m2/e3m2/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e3m2.e3m2.f32.ue8m0</code> |
| <a id="decision-7b5a247f5674"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e3m2/e4m3/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e3m2.e4m3.f32.ue8m0</code> |
| <a id="decision-159e95435925"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e3m2/e5m2/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e3m2.e5m2.f32.ue8m0</code> |
| <a id="decision-8431183915ca"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e2m1/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e4m3.e2m1.f32.ue8m0</code> |
| <a id="decision-8cfc8fe315aa"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e2m3/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e4m3.e2m3.f32.ue8m0</code> |
| <a id="decision-cdbbbafc1775"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e3m2/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e4m3.e3m2.f32.ue8m0</code> |
| <a id="decision-d730813dcf96"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e4m3/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e4m3.e4m3.f32.ue8m0</code> |
| <a id="decision-ca959ee63f4c"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e4m3/e5m2/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e4m3.e5m2.f32.ue8m0</code> |
| <a id="decision-c3b8f0ff26a4"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e2m1/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e5m2.e2m1.f32.ue8m0</code> |
| <a id="decision-cc0c3d1581c5"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e2m3/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e5m2.e2m3.f32.ue8m0</code> |
| <a id="decision-55537b763ae6"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e3m2/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e5m2.e3m2.f32.ue8m0</code> |
| <a id="decision-ab375ebf2075"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e4m3/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e5m2.e4m3.f32.ue8m0</code> |
| <a id="decision-efa2e3f15e8a"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×64，MMA kind=mxf8f6f4，A/B 布局 row/col，依源形式列出的类型序列 f32/e5m2/e5m2/f32/ue8m0，稀疏形式另需对应 metadata，block scale 是额外的操作数协议。</code> | <code>mma.sync.aligned.kind::mxf8f6f4.sp::ordered_metadata.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e5m2.e5m2.f32.ue8m0</code> |
| <a id="decision-6739f3b46dce"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×128，A/B 布局 row/col，依源形式列出的类型序列 s32/b1/b1/s32。</code> | <code>mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.and.popc</code> <br> <code>mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc</code> |
| <a id="decision-8e6968404cde"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/s8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32.satfinite</code> |
| <a id="decision-4058cee62606"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/u8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k16.row.col.s32.s8.u8.s32.satfinite</code> |
| <a id="decision-658ac292445c"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/s8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32.satfinite</code> |
| <a id="decision-7e7f9910ac25"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/u8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k16.row.col.s32.u8.u8.s32.satfinite</code> |
| <a id="decision-b8da60c3b69a"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s8/u8。</code> | <code>mma.sync.aligned.m8n8k16.row.col.s8.u8</code> |
| <a id="decision-058fb7c4c778"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/s4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32.satfinite</code> |
| <a id="decision-031b05434d86"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/u4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k32.row.col.s32.s4.u4.s32.satfinite</code> |
| <a id="decision-82f00b660b4a"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/s4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32.satfinite</code> |
| <a id="decision-30ecd9978114"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/u4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k32.row.col.s32.u4.u4.s32.satfinite</code> |
| <a id="decision-bd2bf61654dc"></a><code>warpgroup 异步 MMA。。</code> | <code>wgmma.commit_group.sync.aligned</code> <br> <code>wgmma.fence.sync.aligned</code> <br> <code>wgmma.wait_group.sync.aligned</code> |
| <a id="decision-09dc4aad8045"></a><code>写入shared::cluster存储。向量 v2，类型 b32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32</code> |
| <a id="decision-13ad44258f79"></a><code>写入shared::cluster存储。向量 v2，类型 s64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.s64</code> |
| <a id="decision-c7153ec12db4"></a><code>写入shared::cluster存储。向量 v2，类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.u32</code> |
| <a id="decision-9f3a34bc6f7c"></a><code>写入shared::cluster存储。向量 v4，类型 b32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32</code> |
| <a id="decision-c673d28efd0c"></a><code>写入shared::cluster存储。向量 v4，类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.u32</code> |
| <a id="decision-1eacd6ebee37"></a><code>写入shared::cluster存储。类型 b32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32</code> |
| <a id="decision-76056a01e5b3"></a><code>写入shared::cluster存储。类型 b64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b64</code> |
| <a id="decision-bc8394929e33"></a><code>写入shared::cluster存储。类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.async.shared::cluster.mbarrier::complete_tx::bytes.u32</code> <br> <code>st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.u32</code> |
| <a id="decision-abeda6393ceb"></a><code>写入shared::cta存储。保留该形式的打包类型。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.bulk.weak.shared::cta</code> |
| <a id="decision-dfb11c089d42"></a><code>写入shared::cta存储。类型 b128。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.weak.shared::cta.b128</code> |
| <a id="decision-c08dac8b543d"></a><code>在 warp 的寄存器分片间按指定矩阵操作重排；输入输出布局取此完整变体。</code> | <code>movmatrix.sync.aligned.m8n8.trans.b16</code> |
| <a id="decision-ed4bed3b076f"></a><code>将共享地址映射到 cluster 中指定 CTA；仍需由实际 load/store 和完成协议移送或消费数据。</code> | <code>mapa.shared::cluster.u32</code> |
| <a id="decision-5a888511daec"></a><code>按 inc 或 dec 调整协作参与者的寄存器预算；升额可能等待其他组释放资源。</code> | <code>setmaxnreg.dec.sync.aligned.u32</code> <br> <code>setmaxnreg.inc.sync.aligned.u32</code> |
| <a id="decision-bc748c7dd2ab"></a><code>按实际源和目的空间；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>cp.async.mbarrier.arrive.noinc.shared.b64</code> <br> <code>cp.async.mbarrier.arrive.noinc.shared::cta.b64</code> <br> <code>cp.async.mbarrier.arrive.shared.b64</code> <br> <code>cp.async.mbarrier.arrive.shared::cta.b64</code> |
| <a id="decision-b7a6d9e2b08e"></a><code>按所列代理/作用域建立顺序。fence 不提供某次异步复制已经写完的独立证明。</code> | <code>fence.proxy.async.shared::cta</code> <br> <code>fence.release.sync_restrict::shared::cta.cluster</code> |
| <a id="decision-8dec6148b5e2"></a><code>操作 cluster launch control 的取消请求或已取得的结果；发起请求与从结果提取 CTA 标识是不同步骤。</code> | <code>clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128</code> <br> <code>clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128</code> |
| <a id="decision-b84f0f42c905"></a><code>更新或访问 tensor-map 的指定字段/代理。更换维度、stride、元素步长或地址后，独立核调用中的 descriptor 发布与可见性。</code> | <code>tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned</code> <br> <code>tensormap.replace.tile.global_address.global.b1024.b64</code> <br> <code>tensormap.replace.tile.global_address.shared::cta.b1024.b64</code> <br> <code>tensormap.replace.tile.global_dim.shared::cta.b1024.b32</code> <br> <code>tensormap.replace.tile.global_stride.shared::cta.b1024.b64</code> |
| <a id="decision-84a84e3eb512"></a><code>核多端点操作 cp 的源目的和作用域。内存序、scope、标量或向量类型保留在完整拼写。</code> | <code>multimem.cp.async.bulk.global.shared::cta.bulk_group</code> |
| <a id="decision-f2bfcc250894"></a><code>第五代 tensor-memory/MMA 的 wait::ld 操作。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。</code> | <code>tcgen05.wait::ld.sync.aligned</code> |
| <a id="decision-6892daf9c749"></a><code>第五代 tensor-memory/MMA 的 wait::st 操作。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。</code> | <code>tcgen05.wait::st.sync.aligned</code> |
| <a id="decision-7dbec95505c6"></a><code>针对 mbarrier 的 arrive.expect_tx.shared.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.expect_tx.shared.b64</code> |
| <a id="decision-276a7387d009"></a><code>针对 mbarrier 的 arrive.expect_tx.shared::cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.expect_tx.shared::cluster.b64</code> |
| <a id="decision-8980a644ce47"></a><code>针对 mbarrier 的 arrive.expect_tx.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.expect_tx.shared::cta.b64</code> |
| <a id="decision-9f9369a29229"></a><code>针对 mbarrier 的 arrive.shared::cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.arrive.shared::cluster.b64</code> |
| <a id="decision-c69d04aa3592"></a><code>针对 mbarrier 的 complete_tx.shared::cluster.relaxed.cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.complete_tx.shared::cluster.relaxed.cluster.b64</code> |
| <a id="decision-a12c1d89e6db"></a><code>针对 mbarrier 的 expect_tx.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.expect_tx.shared::cta.b64</code> |
| <a id="decision-a370991dc6d8"></a><code>针对 mbarrier 的 init.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.init.shared::cta.b64</code> |
| <a id="decision-cacf87499b60"></a><code>针对 mbarrier 的 inval.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.inval.shared::cta.b64</code> |
| <a id="decision-a3d31661a1c9"></a><code>针对 mbarrier 的 ival.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.ival.shared::cta.b64</code> |
| <a id="decision-349426b19d4c"></a><code>针对 mbarrier 的 test_wait.parity.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.test_wait.parity.shared::cta.b64</code> |
| <a id="decision-80352495b80e"></a><code>针对 mbarrier 的 try_wait.parity.shared.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。</code> | <code>mbarrier.try_wait.parity.shared.b64</code> |

固定源码示例。[barrier.h L490-L498](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/arch/barrier.h#L490-L498) · [tma_ptx.cuh L55-L65](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/device/symmetric/tma_ptx.cuh#L55-L65)

### 坐标、布局与分块

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-784ade105757"></a><code>从按接口给定的地址空间读入结果。保留该形式的打包类型。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.volatile..</code> |
| <a id="decision-7d5cd2ef48a5"></a><code>从按接口给定的地址空间读入结果。向量 v2，类型 b64。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.volatile..v2.b64</code> |
| <a id="decision-54ef3521d41e"></a><code>从按接口给定的地址空间读入结果。向量 v4，类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.volatile.v4.u32</code> |
| <a id="decision-5210d721d724"></a><code>写入按接口给定的地址空间存储。向量 v4，类型 u32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.volatile.v4.u32</code> |
| <a id="decision-ab5f8b72ec58"></a><code>在参与的 warp lanes 上执行指定 min/max/add 等规约，按完整数据类型与 NaN 修饰解释。</code> | <code>redux.sync.add.s32</code> <br> <code>redux.sync.max.abs.NaN.f32</code> <br> <code>redux.sync.max.abs.f32</code> <br> <code>redux.sync.max.f32</code> <br> <code>redux.sync.max.s32</code> <br> <code>redux.sync.max.u32</code> <br> <code>redux.sync.min.abs.f32</code> |
| <a id="decision-e96651ed296c"></a><code>在参与的 warp lanes 上执行指定 min/max/add 等规约，按完整数据类型与 NaN 修饰解释。</code> | <code>redux.sync.min.f32</code> <br> <code>redux.sync.min.s32</code> <br> <code>redux.sync.min.u32</code> |
| <a id="decision-f5336057fd14"></a><code>按实际源和目的空间；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。</code> | <code>cp.async.bulk.prefetch.tensor.2d.L2.global.tile::gather4.L2::cache_hint</code> |

固定源码示例。[gpu_pipe_microbench.cu L201-L201](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/gpu_pipe_microbench.cu#L201-L201) · [gpu_pipe_microbench.cu L206-L206](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/gpu_pipe_microbench.cu#L206-L206)
