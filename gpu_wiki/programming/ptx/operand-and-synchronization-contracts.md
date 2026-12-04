# 从 PTX 的操作数和作用域查一次调用

<a id="operands"></a>

## 怎样核一条完整的拼写

先分 mnemonic、操作数类型、宽度、修饰符和地址空间。warp redux 的 f32 列 min/max；整数 add 是另一种形式。add.rn.f32x2 对两个 lane 分别加法。把可用的单精度变体改写成 max.f32x2，在四版测试的精确输入上均因类型被拒。

[同变体语义与不同测窗](../../microbench/nvidia/B300/warp-collectives.md#credux-max-f32)。31 cyc 依赖链、1.70–1.71 warp-inst/clk/SM 独立链；离线 CREDUX 不提供历史二进制的地址。

| 版本化原条目 | 操作、适用条件和证明范围 |
|---|---|
| <a id="manual-data-movement-and-conversion-instructions-cp-async-bulk"></a> [cp-async-bulk](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk) | 线性 global→shared 用 complete_tx::bytes，shared→global 的 bulk group 由发起线程提交、等待。 |
| <a id="manual-data-movement-and-conversion-instructions-cp-async-bulk-tensor"></a> [cp-async-bulk-tensor](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor) | tensor map 的坐标、方向与 completion 配对；multicast mask 指各目的 CTA rank，目的 shared 偏移相同。 |
| <a id="manual-data-movement-and-conversion-instructions-cp-reduce-async-bulk"></a> [cp-reduce-async-bulk](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-reduce-async-bulk) | bulk copy 的变体会按 dtype 与 op 归约到目的区域；方向和适用类型查该语法行。 |
| <a id="manual-data-movement-and-conversion-instructions-cvt"></a> [cvt](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt) | 转换以 rounding、饱和和 pack 说明操作；区分 RN、RP 与 stochastic 及各自目标。 |
| <a id="manual-data-movement-and-conversion-instructions-discard"></a> [discard](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-discard) | discard.global.L2 指定地址范围与尺寸；无对应写回或 fence 保证可据此推断。 |
| <a id="manual-data-movement-and-conversion-instructions-st-async"></a> [st-async](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-st-async) | st.async 的 cluster shared 写向指定 mbarrier 完成记账，检查源目 CTA 及 phase。 |
| <a id="manual-floating-point-instructions-add"></a> [floating-point-instructions-add](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#floating-point-instructions-add) | add.f32x2 对两个 FP32 lane 各自相加。 |
| <a id="manual-floating-point-instructions-fma"></a> [floating-point-instructions-fma](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#floating-point-instructions-fma) | fma.rn.f32x2 对两个 lane 分别融合乘加，显式 rounding。 |
| <a id="manual-floating-point-instructions-max"></a> [floating-point-instructions-max](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#floating-point-instructions-max) | max 支持所列 scalar/变体；实测 max.f32x2 四版 ptxas 均报类型错误。 |
| <a id="manual-floating-point-instructions-mul"></a> [floating-point-instructions-mul](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#floating-point-instructions-mul) | mul.f32x2 两个 FP32 lane 各自相乘。 |
| <a id="manual-floating-point-instructions-sub"></a> [floating-point-instructions-sub](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#floating-point-instructions-sub) | sub.f32x2 在本工具链可映射为输入取负的 FADD2。 |
| <a id="manual-parallel-synchronization-and-communication-instructions-atom"></a> [atom](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom) | atom 返回旧值再作指定的原子读改写；空间/类型与 scope 匹配，red 没有相同返回合同。 |
| <a id="manual-parallel-synchronization-and-communication-instructions-bar"></a> [bar](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar) | barrier.red 的 popc 对参与 CTA 线程的谓词计数；barrier 的编号、线程数和一致参与由语法限定。 |
| <a id="manual-parallel-synchronization-and-communication-instructions-barrier-cluster"></a> [barrier-cluster](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-barrier-cluster) | cluster arrive 和 wait 在多个 CTA 间建立同步；单次 wait 不能替代匹配到达。 |
| <a id="manual-parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-query-cancel"></a> [clusterlaunchcontrol-query-cancel](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-query-cancel) | 从 try_cancel 响应读取取消是否成功，根据该结果取被取消的 CTA id。 |
| <a id="manual-parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-try-cancel"></a> [clusterlaunchcontrol-try-cancel](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-clusterlaunchcontrol-try-cancel) | try_cancel 尝试领取还未开始的 cluster 工作；写回响应并据 mbarrier 完成，不能预设每次成功。 |
| <a id="manual-parallel-synchronization-and-communication-instructions-mbarrier-arrive"></a> [mbarrier-arrive](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-arrive) | arrive 作用在指定 barrier 的当前 phase，期望到达数与 transaction completion 独立记账。 |
| <a id="manual-parallel-synchronization-and-communication-instructions-mbarrier-phase-completion"></a> [mbarrier-phase-completion](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion) | phase 完成取决于 pending arrivals 与待完成 transaction；parity 随 phase 翻转。 |
| <a id="manual-parallel-synchronization-and-communication-instructions-membar"></a> [membar](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-membar) | 对内存序和 scope 区分 CTA、cluster、GPU 或 system；fence 不能替代线程会合。 |
| <a id="manual-parallel-synchronization-and-communication-instructions-redux-sync"></a> [redux-sync](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-redux-sync) | warp 参与 mask 相同；f32 类型列 min/max，整数 add 是另一变体。 |
| <a id="manual-tcgen-async-sync-operations-commit"></a> [tcgen-async-sync-operations-commit](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen-async-sync-operations-commit) | commit 让 mbarrier 跟踪该 issuing thread 同组的先前异步 tcgen 操作。 |
| <a id="manual-tcgen05-data-path-layout-d"></a> [tcgen05-data-path-layout-d](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-data-path-layout-d) | M128、group1 时 D 的逻辑坐标由 TMEM 的 lane/列映射；不能把地址直接解释成普通二维 global buffer。 |
| <a id="manual-tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit"></a> [tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit) | TMEM 分配列数是 [32,512] 的 2 的幂，释放之前完成 D 的使用。group2 两侧按规范参与。 |
| <a id="manual-tcgen05-instructions-tcgen05-cp"></a> [tcgen05-instructions-tcgen05-cp](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-cp) | tcgen05.cp 使用 shared descriptor 与 TMEM 地址；按 shape 指定跨 datapath 的复制。 |
| <a id="manual-tcgen05-instructions-tcgen05-ld"></a> [tcgen05-instructions-tcgen05-ld](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-ld) | tcgen05.ld 将 TMEM 数据拉到 warp 寄存器；访问形状、repeat 和 pack 决定返回量。 |
| <a id="manual-tcgen05-instructions-tcgen05-shift"></a> [tcgen05-instructions-tcgen05-shift](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-shift) | 独立 shift 按 32-byte 单元下移 TMEM；与 MMA 融合 .ashift 有不同形参和发出指令。 |
| <a id="manual-tcgen05-instructions-tcgen05-wait"></a> [tcgen05-instructions-tcgen05-wait](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-wait) | 区分 wait::ld 与 wait::st；对空队列的独立探针不能替代真实有依赖 load/store。 |
| <a id="manual-tcgen05-instuction-desc-kind-tf32-f16-f8f6f4"></a> [tcgen05-instuction-desc-kind-tf32-f16-f8f6f4](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-instuction-desc-kind-tf32-f16-f8f6f4) | descriptor 表 42 中 D dtype 使用 bits 4–5；同 mnemonic 下两个 D 表示须从位和读回一起判断。 |
| <a id="manual-tcgen05-issue-granularity"></a> [tcgen05-issue-granularity](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-issue-granularity) | MMA、资源申请/释放与 TMEM load/store 的发起主体不同；表 46 及安全/非安全双 CTA 释放顺序表 47–48。 |
| <a id="manual-tcgen05-kind-shapes"></a> [tcgen05-kind-shapes](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-kind-shapes) | kind、CTA group、MNK 与 scale size 要取同一形状表行；某一 tile K 不能当单条指令 K。 |
| <a id="manual-tcgen05-mma-instructions-mma"></a> [tcgen05-mma-instructions-mma](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma) | base MMA 要分 SS/TS、blockscaled/non-blockscaled；.ashift 的 A 是 TMEM。 |
| <a id="manual-tcgen05-mma-instructions-mma-ws"></a> [tcgen05-mma-instructions-mma-ws](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma-ws) | warp-specialized 语法按 group::1、B collector 与 kind 选择；.ws.ashift 负控未通过。 |
| <a id="manual-tcgen05-mma-scale-valid-comb-detail"></a> [tcgen05-mma-scale-valid-comb-detail](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-mma-scale-valid-comb-detail) | K96、block32 分别需 M×3 和 3×N 的 SFA/SFB；block16 分别是 M×6 和 6×N。 |
| <a id="manual-tcgen05-packing-formats-mat-d"></a> [tcgen05-packing-formats-mat-d](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-packing-formats-mat-d) | 16-bit D 元素可位于 32-bit TMEM word 的低半，内存中的 D packing 与 ALU 精度分开。 |
| <a id="manual-tcgen05-special-sync-operations-fence"></a> [tcgen05-special-sync-operations-fence](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-special-sync-operations-fence) | before_thread_sync/after_thread_sync 对应不同侧的排序，不能彼此替换或充当完整 barrier。 |
| <a id="manual-tcgen05-tensor-memory-ld-st-access-restrictions"></a> [tcgen05-tensor-memory-ld-st-access-restrictions](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-tensor-memory-ld-st-access-restrictions) | 同 warpgroup 内四个 warp 的可读 TMEM lanes 分别对应连续的 32 行范围。 |
| <a id="manual-tcgen05-tensor-memory-ld-st-packing-unpacking"></a> [tcgen05-tensor-memory-ld-st-packing-unpacking](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#tcgen05-tensor-memory-ld-st-packing-unpacking) | pack::16b 将两个 16-bit chunk 组合到返回的 32-bit 寄存器；查看 emitted LDTM 的修饰。 |
| <a id="manual-warp-level-matrix-instructions-ldmatrix"></a> [warp-level-matrix-instructions-ldmatrix](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-ldmatrix) | ldmatrix 以 warp 协作从 shared 装载寄存器片段，形状、x 数与 trans 决定映射。 |
| <a id="manual-warp-level-matrix-instructions-mma"></a> [warp-level-matrix-instructions-mma](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma) | mma.sync 的 shape、布局、dtype 和各 lane fragment 共同选变体。INT8/二值 warp MMA 不等于 tcgen05.kind::i8。 |
| <a id="manual-warp-level-matrix-instructions-movmatrix"></a> [warp-level-matrix-instructions-movmatrix](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-movmatrix) | movmatrix 在 warp 提供的寄存器片段之间作选定的矩阵变换。 |
| <a id="manual-warp-level-matrix-instructions-stmatrix"></a> [warp-level-matrix-instructions-stmatrix](https://docs.nvidia.com/cuda/archive/13.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-stmatrix) | stmatrix 令 warp 按所选 shape/x 数将寄存器 tile 写入 shared。 |

[从 MMA 形状、类型和参与者选变体](decoding-memory-and-matrix-forms.md#mma) · [普通访存的向量宽与 cache hint](decoding-memory-and-matrix-forms.md#memory)。

<a id="memory"></a>

## 搬运完成后谁可以读取

线性 cp.async.bulk 从 global 到 shared 以 mbarrier complete_tx::bytes 跟踪完成。反向 shared 到 global 的 bulk group 用发起线程的 commit/wait。tensor 形式还要核 tensorMap、坐标、方向、目的 CTA rank 及 mask。

[PTX 合同](../../microbench/nvidia/B300/memory.md#multicast)。按 mask、CTA rank、目的 shared 偏移与完成机制核；原实测热循环另有其窗口。

[不同原工况](../../microbench/nvidia/B300/memory.md#local-peer-tma)。区分本地/peer、方向及单次/持续传输；具体速度在 A 原行。

<a id="synchronization"></a>

## 为什么 proxy fence 与 barrier 需要分别核

fence.proxy.tensormap::generic.release.gpu 处理 tensor-map 与 generic proxy 的排序，.gpu 给作用域。mbarrier phase 还要核 pending arrivals 与 transaction bytes 都满足，parity 属当前 phase；CTA/cluster 的线程会合需自己的参与约束。

[发起与完成](../../microbench/nvidia/B300/memory.md#tma-issue)。issue、commit、mbarrier 完成与可见性分层。

<a id="target"></a>

## API、PTX 规范和汇编器提供哪些保证

先核固定版 wrapper 的 ISA/arch guard，回同版规范看 target note，再核原 PTX 输入在特定 ptxas 目标上的成功或拒绝。目标字样、声明或离线对象单独出现时，记录其实际证据层级。

[返回 GPU Wiki 目录](../../README.md#by-problem)

<a id="old-condition-b8d53cd4f313"></a>

### Python inline asm 在哪一步得到 MLIR operand？

示例在 DSL user op 中传入 loc/ip，将 DSL 标量取成 ir_value，给 llvm.inline_asm 指定返回 IR 类型、参数、模板、constraints 与 effects，再包回 DSL 数字类型。编译生成 PTX 的结果要核目标；正确构造 IR 尚未执行 kernel。

[教程原段 3–39](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-inline-ptx-patterns.md?plain=1#L3-L39) · [固定实现中的 llvm.inline_asm](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/dsl_tutorials/inline_ptx.py#L74-L81)

<a id="old-condition-128f78d45d87"></a>

### 为何 =f、h 和多个输出必须与 IR 类型逐项配对？

模板按输出在前、输入在后编号。r 通常承接 32 位整数，l 为 64 位，h 为 16 位，f/d 分别为 FP32/FP64；= 表示输出，相同操作数用相应匹配约束。以 i16 bitcast 保留 BF16/FP16 位型；两个及以上返回用对应的 LLVM literal struct 并逐项 extract，再转回 DSL 类型。地址宽度按地址空间/转换后的实际表示选择，不能给所有 shared 地址指定同一约束。 例如 MMA 的四个输出为 $0…$3，A 的 $4…$7、B 的 $8/$9、C 的 $10…$13 随后。位型虽相同，输入/输出数仍需和 IR struct 匹配。

[教程原段 45–127](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-inline-ptx-patterns.md?plain=1#L45-L127) · [固定实现中的 "=r](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/dsl_tutorials/inline_ptx.py#L87-L94)

<a id="old-condition-913b8cae6861"></a>

### 多指令块、Tensor 项和生成模板怎样避免寄存器串用？

tensor 中取元素或显式 load 得到标量 SSA，再把 IR 值交给 asm。多指令模板用局部花括号包住 .reg 临时名，编号指向真实输入与输出。以工厂捕获 dtype、布局等常量生成模板；Python format/f-string 中保留 PTX 花括号需双写。一个新模板应重新核输出数与 D/A/B/C 寄存器顺序。

[教程原段 90–197](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-inline-ptx-patterns.md?plain=1#L90-L197) · [固定实现中的 inline_asm](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/dsl_tutorials/inline_ptx.py#L39-L46)

<a id="old-condition-0fc7851f34f6"></a>

### 什么情况下 inline asm 必须标记 side effects？

已有精确 NVVM op 时可让后端保留其语义。自定义原子、屏障、写内存、读取随时间变化的状态，即使返回值未用也须留下操作。纯寄存器计算按真实读取和返回建模；错误标成无副作用可能使优化器删除、合并或移动操作。has_side_effects 本身不能代替内存序、scope 或同步。

[教程原段 203–230](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-inline-ptx-patterns.md?plain=1#L203-L230) · [固定实现中的 has_side_effects](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/dsl_tutorials/inline_ptx.py#L88-L95)

<a id="old-condition-08a7dab2ba38"></a>

### CAS、mbarrier 和向量原子的三个反例怎样识别？

比较 CAS 返回值与预期值是否位相同，要按整数位型处理 NaN；浮点不等式可能让成功更新后继续自旋。try_wait 返回假应重试或走安全分支，不能直接读取结果。v4.f32 按目标和 global 地址条件验证，向量 add 的原子性按元素。f16 的 .noftz、状态空间与实际 PTX 版/目标分别核；使用具体指令不能仅由源码注释推断最终 SASS。

[教程原段 236–246](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-inline-ptx-patterns.md?plain=1#L236-L246)

<a id="old-condition-ec3ae6189de3"></a>

### 如何从旧 inline-PTX 文件索引区分手写和后端生成？

旧例按 bitcast/half2、带 rn/rz/rm/rp 的数学、CAS、mbarrier、MMA、量化解码分类。ldmatrix/stmatrix 有 NVVM 封装，来源表的文件名不能证明用了 asm。SM120 的 NVFP4 序列还需核载入 packing、scale operand、具体 MMA 形式与 SM120 的正式汇编支持；只保留作者索引的行归为来源。 旧 SM120 示例将 A/B 的 4-bit 元素打包进 u32，用 u32 承载 scale operand，调用 mma.sync.aligned.kind::mxf4nvf4 的具体形式。相邻 SM100 用 tcgen05；NVVM 是否已有封装须按发行版核。

[教程原段 254–274](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutedsl-inline-ptx-patterns.md?plain=1#L254-L274)

<a id="arch-case-f13396b5f792"></a>

### bar.sync 与 mbarrier 初始化使用同一种计数吗？

bar.sync/bar.arrive/bar.red 使用 CTA 内具名 barrier ID（0…15），count 指同一阶段的预期参与线程数。bar.red 可对谓词作 AND/OR 或计数。用同一 ID 的 arrive 和 sync 时要约定相同的参与总数；旧例一个写 64、另一个写 128 不能作为正确生产消费协议。mbarrier.init 另在共享的 64-bit 对象中设到达数，phase 还可追踪异步 transaction 字节。

[旧章 nvidia-ptx-sync-and-async L6–72](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L6-L72)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>bar.sync 0</code> | sync/arrive/red 分别控制等待、到达及谓词归约。 | [L6](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L6-L8) |
| <code>bar.sync 0, 128</code> | sync/arrive/red 分别控制等待、到达及谓词归约。 | [L6](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L6-L8) |
| <code>bar.arrive 1, 256</code> | sync/arrive/red 分别控制等待、到达及谓词归约。 | [L10](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L10-L11) |
| <code>bar.red.and.pred %p, 2, %q</code> | sync/arrive/red 分别控制等待、到达及谓词归约。 | [L13](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L13-L16) |
| <code>bar.red.or.pred %p, 3, %q</code> | sync/arrive/red 分别控制等待、到达及谓词归约。 | [L13](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L13-L16) |
| <code>bar.red.popc.u32 %r, 4, %q</code> | sync/arrive/red 分别控制等待、到达及谓词归约。 | [L13](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L13-L16) |
| <code>barrier.sync 0</code> | 按 ID、参与数和同步/到达形式处理 CTA barrier。 | [L24](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L24-L26) |
| <code>barrier.sync 0, 128</code> | 按 ID、参与数和同步/到达形式处理 CTA barrier。 | [L24](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L24-L26) |
| <code>barrier.sync.aligned 0</code> | 按 ID、参与数和同步/到达形式处理 CTA barrier。 | [L24](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L24-L26) |
| <code>barrier.arrive 1, 64</code> | 按 ID、参与数和同步/到达形式处理 CTA barrier。 | [L28](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L28-L29) |
| <code>barrier.arrive.aligned 1, 64</code> | 按 ID、参与数和同步/到达形式处理 CTA barrier。 | [L28](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L28-L29) |
| <code>barrier.arrive 5, 64</code> | 按 ID、参与数和同步/到达形式处理 CTA barrier。 | [L31](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L31-L35) |
| <code>barrier.sync 5, 128</code> | 按 ID、参与数和同步/到达形式处理 CTA barrier。 | [L31](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L31-L35) |
| <code>mbarrier.init.shared::cta.b64 &#91;%mbar_ptr&#93;, %count</code> | 针对 mbarrier 的 init.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L70](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L70-L72) |

</details>

<a id="arch-case-b33981726b91"></a>

### expect_tx(4096) 后还需要显式 arrive 吗？

expect_tx 只增加本 phase 待完成字节；arrive.expect_tx 同时完成本参与者的一次到达。TMA complete_tx::bytes 抵消实际已传字节。所有期望到达和字节两项都完成，旧 phase 才结束。用返回 token 的 try_wait/test_wait 或 parity 形式时要传匹配的 token/奇偶，失败需重试才可读 shared。cp.async.wait_group 1 针对已提交 copy group，不是等任意 mbarrier 的手段。

[旧章 nvidia-ptx-sync-and-async L82–128](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L82-L128) · [旧章 ptx-sass-programming L241–261](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L241-L261)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>mbarrier.arrive.shared::cta.b64 %state, &#91;%mbar_ptr&#93;</code> | 针对 mbarrier 的 arrive.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L82](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L82-L83) |
| <code>mbarrier.arrive.expect_tx.shared::cta.b64 %state, &#91;%mbar_ptr&#93;, %tx_count</code> | 针对 mbarrier 的 arrive.expect_tx.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L85](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L85-L87) |
| <code>mbarrier.expect_tx.shared::cta.b64 &#91;%mbar_ptr&#93;, %tx_count</code> | 针对 mbarrier 的 expect_tx.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L89](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L89-L90) |
| <code>mbarrier.arrive.shared::cluster.b64 %state, &#91;%mbar_ptr&#93;</code> | 针对 mbarrier 的 arrive.shared::cluster.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L92](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L92-L94) |
| <code>mbarrier.try_wait.shared::cta.b64 %pred, &#91;%mbar_ptr&#93;, %phase</code> | 针对 mbarrier 的 try_wait.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L100](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L100-L102) |
| <code>mbarrier.try_wait.parity.shared::cta.b64 %pred, &#91;%mbar_ptr&#93;, %phaseParity, %timeout</code> | 针对 mbarrier 的 try_wait.parity.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L104](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L104-L105) |
| <code>mbarrier.test_wait.shared::cta.b64 %pred, &#91;%mbar_ptr&#93;, %phase</code> | 针对 mbarrier 的 test_wait.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L107](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L107-L108) |
| <code>mbarrier.expect_tx.shared::cta.b64 &#91;%mbar_ptr&#93;, 4096</code> | 针对 mbarrier 的 expect_tx.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L114](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L114-L116) |
| <code>cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes &#91;%smem_ptr&#93;, &#91;%desc_ptr, {%x, %y}&#93;, &#91;%mbar_ptr&#93;</code> | global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L118](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L118-L120) |
| <code>ld.shared.f32 %f, &#91;%smem_ptr&#93;</code> | 从指定地址空间读取，返回类型及向量长度由后缀决定。 | [L127](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L127-L128) |
| <code>cp.async.wait_group 1</code> | 按实际源和目的空间；cp.async 的组提交或等待。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L252](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L252-L253) |

</details>

<a id="arch-case-162b4ddef98e"></a>

### CTA 栅栏、proxy fence 与异步 copy group 如何区分？

membar.cta/gl/sys 或相应 scope 的 fence 建立内存次序，不能独自等待另一个 warp 的计算结束。通用代理在 shared 的写交给异步代理时用匹配的 fence.proxy.async；tensormap 更新要按其 release/acquire 形式。普通 cp.async.ca 可复制 4/8/16 B，.cg 仅 16 B；commit_group 后 wait_group N。bulk G2S 可用 mbarrier transaction，bulk S2G 用 bulk group，方向改变完成协议。

[旧章 nvidia-ptx-sync-and-async L149–212](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L149-L212) · [旧章 ptx-programming-model L263–265](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-programming-model.md?plain=1#L263-L265)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>fence.proxy.tensormap::generic.acquire.cta &#91;%desc_ptr&#93;, 128</code> | 按指定次序、scope 或 proxy 建立可见性。 | [L161](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L161-L163) |
| <code>fence.proxy.tensormap::generic.release.cta &#91;%desc_ptr&#93;, 128</code> | 按指定次序、scope 或 proxy 建立可见性。 | [L161](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L161-L163) |
| <code>cp.async.ca.shared.global &#91;%smem_ptr&#93;, &#91;%gmem_ptr&#93;, 16</code> | global → shared；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L181](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L181-L184) |
| <code>cp.async.cg.shared.global &#91;%smem_ptr&#93;, &#91;%gmem_ptr&#93;, 16</code> | global → shared；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L181](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L181-L184) |
| <code>cp.async.ca.shared.global &#91;%smem_ptr&#93;, &#91;%gmem_ptr&#93;, 16, %src_size</code> | global → shared；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L186](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L186-L188) |
| <code>cp.async.wait_group 0</code> | 按实际源和目的空间；cp.async 的组提交或等待。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L190](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L190-L194) |
| <code>cp.async.wait_group 1</code> | 按实际源和目的空间；cp.async 的组提交或等待。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L190](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L190-L194) |
| <code>cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes &#91;%smem_dst&#93;, &#91;%gmem_src&#93;, %size, &#91;%mbar_ptr&#93;</code> | global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L200](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L200-L203) |
| <code>cp.async.bulk.global.shared::cta &#91;%gmem_dst&#93;, &#91;%smem_src&#93;, %size</code> | shared → global；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L205](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L205-L207) |
| <code>cp.async.bulk.wait_group 0</code> | 按实际源和目的空间；cp.async 的组提交或等待。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L209](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L209-L212) |
| <code>cp.async.bulk.wait_group.read 1</code> | 按实际源和目的空间；cp.async 的组提交或等待。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L209](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L209-L212) |

</details>

<a id="arch-case-88c84872ffb8"></a>

### TMA 的维数、描述符和 stmatrix 的最低目标怎么判断？

按 tensor map 的 rank 提供坐标，编码全局地址、维度/stride、box、swizzle、interleave、越界模式等，带 multicast 时还需 cluster 及 mask。旧文把 stmatrix 的标题标 SM75；对同一 x1.m8n8.shared.b16，固定 ptxas 13.1 在 sm_75、sm_80 拒绝，sm_90/90a、100a、103a、120a 接受，生成 STSM.16.M88。相邻 ldmatrix 的 x1 形式从本次 sm_75 样本即能汇编。此处证实可汇编，未采设备运行时间。

[旧章 nvidia-ptx-sync-and-async L217–336](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L217-L336) · [固定源码 copy_sm90.hpp L49](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/copy_sm90.hpp#L49-L57)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes &#91;%smem_dst&#93;, &#91;%tensor_desc, {%coord_x, %coord_y}&#93;, &#91;%mbar_ptr&#93;</code> | global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L220](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L220-L222) |
| <code>cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes &#91;%smem_dst&#93;, &#91;%tensor_desc, {%x, %y, %z}&#93;, &#91;%mbar_ptr&#93;</code> | global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L224](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L224-L226) |
| <code>cp.async.bulk.tensor.2d.global.shared::cta &#91;%tensor_desc, {%x, %y}&#93;, &#91;%smem_src&#93;</code> | shared → global；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L228](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L228-L230) |
| <code>cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster &#91;%smem_dst&#93;, &#91;%tensor_desc, {%x, %y}&#93;, &#91;%mbar_ptr&#93;, %ctamask</code> | global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L232](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L232-L234) |
| <code>cp.async.bulk.tensor.2d.global.shared::cta.add &#91;%tensor_desc, {%x, %y}&#93;, &#91;%smem_src&#93;</code> | shared → global；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L236](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L236-L239) |
| <code>prefetch.tensormap &#91;%desc_ptr&#93;</code> | 提示相应地址和缓存层级；指令本身不向调用者返回被读数据。 | [L268](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L268-L269) |
| <code>st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 &#91;%remote_smem_ptr&#93;, %val, &#91;%mbar_ptr&#93;</code> | 向指定地址空间写所列标量或向量。 | [L275](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L275-L277) |
| <code>cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes &#91;%dst_remote_smem&#93;, &#91;%src_local_smem&#93;, %size, &#91;%mbar_ptr&#93;</code> | 按实际源和目的空间；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L279](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L279-L281) |
| <code>mapa.shared::cluster.u32 %remote_ptr, %local_ptr, %target_cta_rank</code> | 将共享地址映射到 cluster 中指定 CTA；仍需由实际 load/store 和完成协议移送或消费数据。 | [L283](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L283-L284) |
| <code>ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r0}, &#91;%sptr&#93;</code> | warp 协作从shared读入矩阵寄存器片段。类型 b16。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。 | [L294](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L294-L297) |
| <code>ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%r0, %r1}, &#91;%sptr&#93;</code> | warp 协作从shared读入矩阵寄存器片段。类型 b16。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。 | [L294](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L294-L297) |
| <code>ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r0,%r1,%r2,%r3}, &#91;%sptr&#93;</code> | warp 协作从shared读入矩阵寄存器片段。类型 b16。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。 | [L294](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L294-L297) |
| <code>ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%r0,%r1,%r2,%r3}, &#91;%sptr&#93;</code> | warp 协作从shared读入矩阵寄存器片段。类型 b16。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。 | [L299](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nvidia-ptx-sync-and-async.md?plain=1#L299-L300) |

</details>

<a id="project-reading-44caf8edb7ec8"></a>

## CUDA/PTX 中如何核 CTA/warp 参与者和 barrier phase？

CTA __syncthreads 的参与线程要达成一致，warpgroup 专用分支不能独占一个全 CTA barrier。named barrier 的 ID 与预计人数均须一致；16 个 ID 的范围 0–15。elect.sync 在给定 warp 的活动 lane 中选一，不保证 lane 0，一个 CTA 只想要一名 issuer 时还须限制到一 warp。复用 mbarrier 跟踪 phase/parity 并核 try_wait 结果；单次 try_wait 可返回未完成。mapa 得到同 cluster 远端 shared 地址后依 PTX 空间/范围使用。CUDA C 的 half、nv_bfloat16、int、uchar 与 shared alignas 各描述表示或对象对齐，单看 dtype 不产生 barrier 或地址映射。

[control_flow.rst L63](https://github.com/mlc-ai/modern-gpu-programming-for-mlsys/blob/1949bde833c8e0f9081f751d99787a63a6526bf1/tirx_guide/language_reference/cuda/control_flow.rst#L63-L68) · [data_types.rst L54](https://github.com/mlc-ai/modern-gpu-programming-for-mlsys/blob/1949bde833c8e0f9081f751d99787a63a6526bf1/tirx_guide/language_reference/cuda/data_types.rst#L54-L108) · [threads_sync.rst L77](https://github.com/mlc-ai/modern-gpu-programming-for-mlsys/blob/1949bde833c8e0f9081f751d99787a63a6526bf1/tirx_guide/language_reference/cuda/threads_sync.rst#L77-L141)

<a id="decide-operations"></a>

## 数据传给谁，何时发生可见的效果

先认出操作的真实接收者和作用域，再核对出现非缺省实参、地址空间或控制路径的调用。声明、提交和完成分别使用各自的返回值或事件。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-81519b7b2144"></a><code>cp.reduce.async.bulk</code> | <code>cp.reduce.async.bulk assert dtype is not None, "dtype is required for cp.reduce.async.bulk"</code> <br> <code>cp.reduce.async.bulk raise TypeError(f"Unsupported cp.reduce.async.bulk dtype: {dtype}")</code> |
| <a id="decision-07988a730fd2"></a><code>cvt.rn</code> | <code>cvt.rn f"cvt.rn.{'bf16x2' if to_dtype is cutlass.BFloat16 else 'f16x2'}.f32 $0, $2, $1;",</code> |
| <a id="decision-018356a3ed5d"></a><code>cvt.rs</code> | <code>cvt.rs f"{state_dtype} stochastic rounding requires cvt.rs PTX "</code> |

固定源码示例。[utils.py L630-L630](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/utils.py#L630-L630) · [copy_utils.py L723-L723](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/copy_utils.py#L723-L723)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-66b9d074f309"></a><code>cp.async</code> | <code>cp.async CUTE_RUNTIME_ASSERT("Support for cp.async instructions has not been enabled")</code> |
| <a id="decision-cac4c6abc5e4"></a><code>cvt.rn.satfinite.bf16.f32</code> | <code>cvt.rn.satfinite.bf16.f32 "{ .reg .b16 packed; cvt.rn.satfinite.bf16.f32 packed, $1; red.relaxed.gpu.global.add.noftz.bf16 &#91;$0&#93;, packed; }",</code> |
| <a id="decision-cc0b4cd678bd"></a><code>cvt.rn.satfinite.bf16x2.f32</code> | <code>cvt.rn.satfinite.bf16x2.f32 " cvt.rn.satfinite.bf16x2.f32 p1, $4, $3;"</code> <br> <code>cvt.rn.satfinite.bf16x2.f32 " cvt.rn.satfinite.bf16x2.f32 p2, $6, $5;"</code> <br> <code>cvt.rn.satfinite.bf16x2.f32 " cvt.rn.satfinite.bf16x2.f32 p3, $8, $7;"</code> <br> <code>cvt.rn.satfinite.bf16x2.f32 " cvt.rn.satfinite.bf16x2.f32 〈x〉, $2, $1;"；x 取 p0、packed</code> <br> <code>cvt.rn.satfinite.bf16x2.f32 "cvt.rn.satfinite.bf16x2.f32 $0, $1, $1;",</code> <br> <code>cvt.rn.satfinite.bf16x2.f32 "cvt.rn.satfinite.bf16x2.f32 $0, $2, $1;",</code> |
| <a id="decision-9f901e1a40b1"></a><code>cvt.rn.satfinite.bf16x2.f32</code> | <code>cvt.rn.satfinite.bf16x2.f32 "{ .reg .b32 packed; cvt.rn.satfinite.bf16x2.f32 packed, $2, $1; red.relaxed.gpu.global.add.noftz.bf16x2 &#91;$0&#93;, packed; }",</code> |
| <a id="decision-43d16ffcfdf0"></a><code>cvt.rn.satfinite.e2m1x2.f32</code> | <code>cvt.rn.satfinite.e2m1x2.f32 "cvt.rn.satfinite.e2m1x2.f32 PTX instruction."</code> |
| <a id="decision-ae73c5777970"></a><code>cvt.rs.satfinite.bf16x2.f32</code> | <code>cvt.rs.satfinite.bf16x2.f32 "cvt.rs.satfinite.bf16x2.f32 $0, $2, $1, $3;",</code> |
| <a id="decision-5a9227ff50a8"></a><code>red.relaxed.gpu.global.add.noftz.bf16</code> | <code>red.relaxed.gpu.global.add.noftz.bf16 "{ .reg .b16 packed; cvt.rn.satfinite.bf16.f32 packed, $1; red.relaxed.gpu.global.add.noftz.bf16 &#91;$0&#93;, packed; }",</code> |
| <a id="decision-2ac9e35d199b"></a><code>red.relaxed.gpu.global.add.noftz.bf16x2</code> | <code>red.relaxed.gpu.global.add.noftz.bf16x2 "{ .reg .b32 packed; cvt.rn.satfinite.bf16x2.f32 packed, $2, $1; red.relaxed.gpu.global.add.noftz.bf16x2 &#91;$0&#93;, packed; }",</code> |
| <a id="decision-75ecde6cf075"></a><code>st.get</code> | <code>st.get assert st.get("hit", 0) &gt;= 1 and st.get("fallback_no_candidate", 0) &gt;= 1</code> |
| <a id="decision-4bda7e812f36"></a><code>tcgen05.ld</code> | <code>tcgen05.ld self.assertTrue(any(s.startswith("tcgen05.ld")</code> |

固定源码示例。[moe_w4a16_fp4_helpers.py L1399-L1399](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_w4a16_fp4_helpers.py#L1399-L1399) · [dense_blockscaled_gemm_sm120_b12x.py L76-L76](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gemm/kernels/dense_blockscaled_gemm_sm120_b12x.py#L76-L76)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-fab7324a55bb"></a><code>atom.acq_rel.gpu.global.inc.u32；asm</code> | <code>!(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；(threadIdx.x == gemm1NbThrds - 1U &amp;&amp; threadIdx.z == 0) → !(IS_MLA) &amp;&amp; defined(__CUDA_ARCH__) &amp;&amp; __CUDA_ARCH__ == 900 &amp;&amp; defined(__CUDA_ARCH_FEAT_SM90_ALL) &amp;&amp; (IS_SUPPORTED_F16_CASE &#124;&#124; CACHE_ELEM_ENUM == 2) &amp;&amp; BEAM_WIDTH == 1；(threadIdx.x == gemm1NbThrds - 1U &amp;&amp; threadIdx.z == 0)</code> |
| <a id="decision-9059cb85a3c5"></a><code>cvt.rs</code> | <code>cvt.rs "Philox stochastic rounding requires cvt.rs PTX (SM100a/SM110a only — "</code> <br> <code>cvt.rs reason="Philox stochastic rounding requires cvt.rs PTX (SM100a/SM110a only — "</code> <br> <code>cvt.rs reason="fp8 + Philox SR requires HW cvt.rs (sm_100a+)",</code> |
| <a id="decision-7fb183c09b09"></a><code>cvt.rs.f16x2.f32</code> | <code>cvt.rs.f16x2.f32 pytest.skip("cvt.rs.f16x2.f32 requires sm_100a; not supported on this GPU")</code> |
| <a id="decision-c45f678fd4e8"></a><code>cvt.rs.satfinite.e4m3x4.f32</code> | <code>cvt.rs.satfinite.e4m3x4.f32 "cvt.rs.satfinite.e4m3x4.f32 requires sm_100a; not supported on this GPU"</code> |
| <a id="decision-25c79c58b8f2"></a><code>wgmma.commit_group</code> | <code>wgmma.commit_group CUTE_RUNTIME_ASSERT("Attempting to use wgmma.commit_group without CUTE_ARCH_MMA_SM90A_ENABLED")</code> |
| <a id="decision-25878293a82e"></a><code>wgmma.fence</code> | <code>wgmma.fence CUTE_RUNTIME_ASSERT("Attempting to use wgmma.fence without CUTE_ARCH_MMA_SM90A_ENABLED")</code> |
| <a id="decision-64483a5e3f5e"></a><code>wgmma.wait_group</code> | <code>wgmma.wait_group CUTE_RUNTIME_ASSERT("Attempting to use wgmma.wait_group&lt;N&gt; without CUTE_ARCH_MMA_SM90A_ENABLED")</code> |

固定源码示例。[mha_sm90.cu L1432-L1434](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/xqa/mha_sm90.cu#L1432-L1434) · [test_checkpointing_ssu.py L1707-L1707](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/mamba/test_checkpointing_ssu.py#L1707-L1707)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-ebcc4e99e719"></a><code>atom.acquire.sys.global.cas.b32</code> | <code>atom.acquire.sys.global.cas.b32 atom.acquire.sys.global.cas.b32 %0, &#91;%1&#93;, %2, %3 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-5bc64e417fba"></a><code>atom.acquire.sys.global.cas.b32；asm</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-f6f02488811b"></a><code>atom.add.release.gpu.global.s32</code> | <code>atom.add.release.gpu.global.s32 "atom.add.release.gpu.global.s32 $0, &#91;$1&#93;, $2;",</code> |
| <a id="decision-892ff5195f6d"></a><code>atom.add.release.sys.u32</code> | <code>atom.add.release.sys.u32 atom.add.release.sys.u32 %0,&#91;%1&#93;,%2 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-a009822a8bef"></a><code>atom.add.release.sys.u32；asm</code> | <code>原函数入口 → 原函数入口</code> |
| <a id="decision-8973931bac86"></a><code>atom.global.acquire.sys.cas.b32</code> | <code>atom.global.acquire.sys.cas.b32 atom.global.acquire.sys.cas.b32 %0, &#91;%1&#93;, %2, %3 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-f710a236d49b"></a><code>atom.global.release.sys.cas.b32</code> | <code>atom.global.release.sys.cas.b32 atom.global.release.sys.cas.b32 %0, &#91;%1&#93;, %2, %3 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-1937fb38ae9c"></a><code>barrier.arrive</code> | <code>barrier.arrive barrier.arrive %0, %1 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-76821de32527"></a><code>barrier.cluster.arrive.relaxed</code> | <code>barrier.cluster.arrive.relaxed barrier.cluster.arrive.relaxed → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-9ec5248559cf"></a><code>barrier.cluster.arrive.release</code> | <code>barrier.cluster.arrive.release barrier.cluster.arrive.release;memory → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-86d3ad8fcdd0"></a><code>barrier.cluster.sync</code> | <code>barrier.cluster.sync barrier.cluster.sync;\n → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-d431e896d4a9"></a><code>barrier.cluster.wait.acquire</code> | <code>barrier.cluster.wait.acquire barrier.cluster.wait.acquire;memory → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-c4fdc28e233d"></a><code>barrier.cta.arrive</code> | <code>barrier.cta.arrive barrier.cta.arrive %0, %1 → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>barrier.cta.arrive barrier.cta.arrive 1, %0 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-4f5ce64c0788"></a><code>barrier.cta.sync</code> | <code>barrier.cta.sync barrier.cta.sync %0, %1 → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>barrier.cta.sync barrier.cta.sync %0, 128 → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>barrier.cta.sync barrier.cta.sync 1, %0 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-ceb736c87321"></a><code>barrier.cuh</code> | <code>barrier.cuh #include "../arch/barrier.cuh"</code> <br> <code>barrier.cuh #include "../primitives/barrier.cuh"</code> <br> <code>barrier.cuh #include "arch/barrier.cuh"</code> |
| <a id="decision-5022c55002cf"></a><code>barrier.red.or.pred</code> | <code>barrier.red.or.pred barrier.red.or.pred p, %2, %3, p → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>barrier.red.or.pred barrier.red.or.pred p, %2, p → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-526a5e919122"></a><code>barrier.sync</code> | <code>barrier.sync barrier.sync %0 → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>barrier.sync barrier.sync %0, %1 → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>barrier.sync barrier.sync %0, 128 → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>barrier.sync barrier.sync 0, %0 → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>barrier.sync barrier.sync 1, %0 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-fd580faf9e32"></a><code>fence.acq_rel.gpu</code> | <code>fence.acq_rel.gpu "fence.acq_rel.gpu;\nred.relaxed.gpu.global.add.s32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-ab8f2e4fcbdc"></a><code>ld.global.acquire.gpu.b32</code> | <code>ld.global.acquire.gpu.b32 "ld.global.acquire.gpu.b32 $0, &#91;$1&#93;;",</code> |
| <a id="decision-7e4514786e90"></a><code>ld.global.acquire.gpu.s32</code> | <code>ld.global.acquire.gpu.s32 " ld.global.acquire.gpu.s32 %val, &#91;$0&#93;;\n"</code> <br> <code>ld.global.acquire.gpu.s32 "ld.global.acquire.gpu.s32 $0, &#91;$1&#93;;",</code> |
| <a id="decision-a1bedb6e8c6f"></a><code>mbarrier.arrive.b64</code> | <code>mbarrier.arrive.b64 mbarrier.arrive.b64 _, &#91;%0&#93; → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>mbarrier.arrive.b64 mbarrier.arrive.b64 _, &#91;addr&#93; → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-71f7193b36d2"></a><code>mbarrier.arrive.expect_tx.b64</code> | <code>mbarrier.arrive.expect_tx.b64 mbarrier.arrive.expect_tx.b64 _, &#91;%0&#93;, %1 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-b10b622fad95"></a><code>red.release.gpu.global.add.s32</code> | <code>red.release.gpu.global.add.s32 "red.release.gpu.global.add.s32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-0a012c45fd9d"></a><code>st.global.release.gpu.s32</code> | <code>st.global.release.gpu.s32 "st.global.release.gpu.s32 &#91;$0&#93;, $1;",</code> |

固定源码示例。[system_barrier.h L205-L208](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/system_barrier.h#L205-L208) · [system_barrier.h L37-L39](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include/cutlass_extensions/system_barrier.h#L37-L39)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-fec78d3da7c8"></a><code>atom.acq_rel.gpu.global.inc.u32</code> | <code>atom.acq_rel.gpu.global.inc.u32 atom.acq_rel.gpu.global.inc.u32 %0, &#91;%1&#93;, %2 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-c57236fdae3b"></a><code>atom.global.add.s32</code> | <code>atom.global.add.s32 "atom.global.add.s32 $0, &#91;$1&#93;, $2;",</code> |
| <a id="decision-c8aa0b5a6b57"></a><code>atom.global.cas.b32</code> | <code>atom.global.cas.b32 "atom.global.cas.b32 $0, &#91;$1&#93;, $2, $3;",</code> |
| <a id="decision-f5bc527e8631"></a><code>atom.global.relaxed.sys.cas.b32</code> | <code>atom.global.relaxed.sys.cas.b32 atom.global.relaxed.sys.cas.b32 %0, &#91;%1&#93;, %2, %3 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-7bc372957310"></a><code>atom.relaxed.gpu.global.inc.u32</code> | <code>atom.relaxed.gpu.global.inc.u32 atom.relaxed.gpu.global.inc.u32 %0, &#91;%1&#93;, %2 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-dcce9a202fc3"></a><code>cp.async</code> | <code>cp.async path = "TMA" if page_size == 128 else "cp.async"</code> |
| <a id="decision-406a206296e1"></a><code>cp.reduce.async.bulk</code> | <code>cp.reduce.async.bulk f"Unsupported cp.reduce.async.bulk reduction kind: {reduction_kind}"</code> |
| <a id="decision-553c5ddf08ca"></a><code>cvt.rn.f16x2.f32</code> | <code>cvt.rn.f16x2.f32 "cvt.rn.f16x2.f32 $0, $1, $1;",</code> |
| <a id="decision-47879c8c2013"></a><code>cvt.rna.tf32.f32</code> | <code>cvt.rna.tf32.f32 "cvt.rna.tf32.f32 $0, $1;",</code> |
| <a id="decision-a7f20afbae74"></a><code>cvt.rz.tf32.f32</code> | <code>cvt.rz.tf32.f32 "cvt.rz.tf32.f32 $0, $1;",</code> |
| <a id="decision-a11a7d1e6710"></a><code>ld.global.nc.L1::.L2::.v2.s32</code> | <code>ld.global.nc.L1::.L2::.v2.s32 ld.global.nc.L1::.L2::.v2.s32 {%0, %1}, &#91;%2&#93; → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-eac7f5de0120"></a><code>ld.global.nc.L1::.L2::.v4.s32</code> | <code>ld.global.nc.L1::.L2::.v4.s32 ld.global.nc.L1::.L2::.v4.s32 {%0, %1, %2, %3}, &#91;%4&#93; → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-123b74933da0"></a><code>ld.global.nc.u32</code> | <code>ld.global.nc.u32 "ld.global.nc.u32 $0, &#91;$1&#93;;",</code> |
| <a id="decision-f2e25315da9d"></a><code>ld.global.nc.v2.u32</code> | <code>ld.global.nc.v2.u32 "ld.global.nc.v2.u32 {$0, $1}, &#91;$2&#93;;",</code> |
| <a id="decision-b1ed6337fc65"></a><code>ld.global.nc.v4.u32</code> | <code>ld.global.nc.v4.u32 "ld.global.nc.v4.u32 {$0, $1, $2, $3}, &#91;$4&#93;;",</code> |
| <a id="decision-223ff6337b6d"></a><code>ld.global.u64</code> | <code>ld.global.u64 "ld.global.u64 $0, &#91;$1&#93;;",</code> |
| <a id="decision-beb14fbbd071"></a><code>ld.global.v4.f32</code> | <code>ld.global.v4.f32 "ld.global.v4.f32 {$0, $1, $2, $3}, &#91;$4&#93;;",</code> |
| <a id="decision-debc150bfbba"></a><code>ld.global.v4.u32</code> | <code>ld.global.v4.u32 "ld.global.v4.u32 {$0, $1, $2, $3}, &#91;$4&#93;;",</code> |
| <a id="decision-0f536b5e83c2"></a><code>ld.v4.u32</code> | <code>ld.v4.u32 "ld.v4.u32 {$0, $1, $2, $3}, &#91;$4&#93;;",</code> |
| <a id="decision-b2d7e922e70f"></a><code>mma.cuh</code> | <code>mma.cuh #include "../mma.cuh"</code> <br> <code>mma.cuh #include "mma.cuh"</code> <br> <code>mma.cuh #include "mma.cuh" // ffpa::mma</code> |
| <a id="decision-2c476d6d74f3"></a><code>mma.hpp</code> | <code>mma.hpp #include "cutlass/detail/mma.hpp"</code> |
| <a id="decision-ea3bf833f314"></a><code>multimem.mcBasePtr</code> | <code>multimem.mcBasePtr WARN("MCBasePtr %p needs to be valid.", multimem.mcBasePtr)</code> |
| <a id="decision-399d6e1df34e"></a><code>prmt.b32</code> | <code>prmt.b32 "prmt.b32 $0, $1, $2, $3;",</code> |
| <a id="decision-0e92cf417025"></a><code>red.add.noftz.bf16</code> | <code>red.add.noftz.bf16 "red.add.noftz.bf16 &#91;$0&#93;, $1;",</code> |
| <a id="decision-166b08d890db"></a><code>red.global.add.f32</code> | <code>red.global.add.f32 "red.global.add.f32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-355532b71ae9"></a><code>red.global.add.noftz.v4.bf16x2</code> | <code>red.global.add.noftz.v4.bf16x2 " red.global.add.noftz.v4.bf16x2 &#91;$0&#93;, {p0, p1, p2, p3}; }",</code> |
| <a id="decision-436b283d17d7"></a><code>red.global.add.v4.f32</code> | <code>red.global.add.v4.f32 "red.global.add.v4.f32 &#91;$0&#93;, abcd;\n\t"</code> |
| <a id="decision-38949866d3b2"></a><code>red.global.v2.f32.add</code> | <code>red.global.v2.f32.add "red.global.v2.f32.add &#91;$0&#93;, {$1, $2};",</code> |
| <a id="decision-8031a5a34d97"></a><code>red.global.v4.bf16x2.add.noftz</code> | <code>red.global.v4.bf16x2.add.noftz "red.global.v4.bf16x2.add.noftz &#91;$0&#93;, {$1, $2, $3, $4};",</code> |
| <a id="decision-8b47e274807e"></a><code>red.relaxed.cta.add.u64</code> | <code>red.relaxed.cta.add.u64 red.relaxed.cta.add.u64 &#91;%0&#93;,%1 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-9ba7a0665672"></a><code>red.relaxed.gpu.global.add.noftz.bf16x2</code> | <code>red.relaxed.gpu.global.add.noftz.bf16x2 " red.relaxed.gpu.global.add.noftz.bf16x2 &#91;$0&#93;, packed; }",</code> |
| <a id="decision-ad91b643cd96"></a><code>red.relaxed.gpu.global.add.s32</code> | <code>red.relaxed.gpu.global.add.s32 "red.relaxed.gpu.global.add.s32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-377d89a3d6d7"></a><code>redux.sync.add.s32</code> | <code>redux.sync.add.s32 "sum_s32": "redux.sync.add.s32 $0, $1, 0xffffffff;",</code> |
| <a id="decision-bf0f2e198abe"></a><code>redux.sync.max.abs.f32</code> | <code>redux.sync.max.abs.f32 "maxabs_f32": "redux.sync.max.abs.f32 $0, $1, 0xffffffff;",</code> |
| <a id="decision-161da903a83d"></a><code>redux.sync.max.f32</code> | <code>redux.sync.max.f32 "max_f32": "redux.sync.max.f32 $0, $1, 0xffffffff;",</code> |
| <a id="decision-623a0d4447f6"></a><code>redux.sync.max.s32</code> | <code>redux.sync.max.s32 "max_s32": "redux.sync.max.s32 $0, $1, 0xffffffff;",</code> |
| <a id="decision-b403a524521d"></a><code>redux.sync.max.u32</code> | <code>redux.sync.max.u32 "max_u32": "redux.sync.max.u32 $0, $1, 0xffffffff;",</code> |
| <a id="decision-168797f97a9a"></a><code>redux.sync.min.abs.f32</code> | <code>redux.sync.min.abs.f32 "minabs_f32": "redux.sync.min.abs.f32 $0, $1, 0xffffffff;",</code> |
| <a id="decision-c9d58f55f195"></a><code>redux.sync.min.f32</code> | <code>redux.sync.min.f32 "min_f32": "redux.sync.min.f32 $0, $1, 0xffffffff;",</code> |
| <a id="decision-f635f02a6ad3"></a><code>redux.sync.min.s32</code> | <code>redux.sync.min.s32 "min_s32": "redux.sync.min.s32 $0, $1, 0xffffffff;",</code> |
| <a id="decision-79a95c203314"></a><code>redux.sync.min.u32</code> | <code>redux.sync.min.u32 "min_u32": "redux.sync.min.u32 $0, $1, 0xffffffff;",</code> |
| <a id="decision-ee46e2e41401"></a><code>shfl.sync.bfly.b32</code> | <code>shfl.sync.bfly.b32 f"shfl.sync.bfly.b32 $0, $1, {mask}, 0x1f, 0xffffffff;",</code> |
| <a id="decision-a31fd2643694"></a><code>st.global</code> | <code>st.global #define ST_NA_FUNC "st.global"</code> |
| <a id="decision-f5b4ab4db03e"></a><code>st.global.L1::.L2::.v4.u64</code> | <code>st.global.L1::.L2::.v4.u64 st.global.L1::.L2::.v4.u64 &#91;%0&#93;, {%1, %2, %3, %4} → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-2edf27a7e982"></a><code>st.global.b32</code> | <code>st.global.b32 asm_string="@$2 st.global.b32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-722893fd596a"></a><code>st.global.f32</code> | <code>st.global.f32 "st.global.f32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-acb60371e36c"></a><code>st.global.s32</code> | <code>st.global.s32 "st.global.s32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-55e944aed6eb"></a><code>st.global.u32</code> | <code>st.global.u32 "st.global.u32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-f8ab8d943c15"></a><code>st.global.u64</code> | <code>st.global.u64 "st.global.u64 &#91;$0&#93;, $1;",</code> |
| <a id="decision-487c7e5dfff7"></a><code>st.global.u8</code> | <code>st.global.u8 "st.global.u8 &#91;$0&#93;, $1;",</code> |
| <a id="decision-7ed50895e479"></a><code>st.global.v2.b32</code> | <code>st.global.v2.b32 asm_string="@$3 st.global.v2.b32 &#91;$0&#93;, {$1, $2};",</code> |
| <a id="decision-c8de20f3d946"></a><code>st.global.v2.f32</code> | <code>st.global.v2.f32 "st.global.v2.f32 &#91;$0&#93;, {$1, $2};",</code> |
| <a id="decision-f1cfafcb1df2"></a><code>st.global.v4.f32</code> | <code>st.global.v4.f32 "st.global.v4.f32 &#91;$0&#93;, {$1, $2, $3, $4};",</code> |
| <a id="decision-0be8a4ad0475"></a><code>st.global.v4.u32</code> | <code>st.global.v4.u32 "st.global.v4.u32 &#91;$0&#93;, {$1, $2, $3, $4};",</code> |
| <a id="decision-3603a31125b4"></a><code>st.st_size</code> | <code>st.st_size std::cout &lt;&lt; "File " &lt;&lt; file_name &lt;&lt; " exists, size: " &lt;&lt; st.st_size &lt;&lt; std::endl</code> |
| <a id="decision-a6bab2ab9d71"></a><code>tcgen05.Pack.PACK_16b_IN_32b</code> | <code>tcgen05.Pack.PACK_16b_IN_32b if const_expr(getattr(load_op, "pack", None) == tcgen05.Pack.PACK_16b_IN_32b):</code> |
| <a id="decision-2d776a7e19d6"></a><code>tcgen05.ld</code> | <code>tcgen05.ld "NOTE: to directly use stmatrix, tcgen05.ld must have 16 lanes and 128/256b instruction"</code> <br> <code>tcgen05.ld _code, out, _err = run("--instruction", "tcgen05.ld")</code> |

固定源码示例。[benchmark_mla_paged_kv.py L95-L95](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/benchmarks/benchmark_mla_paged_kv.py#L95-L95) · [barrier.py L31-L31](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/barrier.py#L31-L31)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-48083ecc0f6e"></a><code>atom.acquire.cta.shared::cta.cas.b32</code> | <code>atom.acquire.cta.shared::cta.cas.b32 atom.acquire.cta.shared::cta.cas.b32 %0, &#91;%1&#93;, %2, %3 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-e27a745be832"></a><code>atom.release.cta.shared::cta.exch.b32</code> | <code>atom.release.cta.shared::cta.exch.b32 atom.release.cta.shared::cta.exch.b32 %0, &#91;%1&#93;, %2 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-35f01df97f78"></a><code>atom.shared.add.s32</code> | <code>atom.shared.add.s32 "atom.shared.add.s32 $0, &#91;$1&#93;, $2;",</code> |
| <a id="decision-c19259babf7f"></a><code>barrier.cluster.arrive.aligned</code> | <code>barrier.cluster.arrive.aligned barrier.cluster.arrive.aligned;\n → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-9ce8c274d4f5"></a><code>barrier.cluster.arrive.relaxed.aligned</code> | <code>barrier.cluster.arrive.relaxed.aligned barrier.cluster.arrive.relaxed.aligned;\n → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-972a498bf152"></a><code>barrier.cluster.arrive.release.aligned</code> | <code>barrier.cluster.arrive.release.aligned barrier.cluster.arrive.release.aligned;\n → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-73a253b4d8c0"></a><code>barrier.cluster.wait.acquire.aligned</code> | <code>barrier.cluster.wait.acquire.aligned barrier.cluster.wait.acquire.aligned;\n → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-918ebbc08d05"></a><code>barrier.cluster.wait.aligned</code> | <code>barrier.cluster.wait.aligned barrier.cluster.wait.aligned;\n → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-f1a11c8715bf"></a><code>barrier.sync.aligned</code> | <code>barrier.sync.aligned barrier.sync.aligned %0 → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>barrier.sync.aligned barrier.sync.aligned %0, %1 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-684984c38fa6"></a><code>cp.async</code> | <code>cp.async static_assert(sizeof(TS) == 4 &#124;&#124; sizeof(TS) == 8 &#124;&#124; sizeof(TS) == 16, "cp.async sizeof(TS) is not supported")</code> <br> <code>cp.async static_assert(sizeof(TS) == sizeof(TD), "cp.async requires sizeof(src_value_type) == sizeof(dst_value_type)")</code> |
| <a id="decision-0c8e04c3b9bc"></a><code>cp.async.bulk</code> | <code>cp.async.bulk assert dst_is_smem and not src_is_smem, "cp.async.bulk G2S expects GMEM -&gt; SMEM"</code> |
| <a id="decision-37954a27c59a"></a><code>cp.async.bulk.global.shared::cta.bulk_group</code> | <code>cp.async.bulk.global.shared::cta.bulk_group ptx = "cp.async.bulk.global.shared::cta.bulk_group &#91;{$r0}&#93;, &#91;{$r1}&#93;, {$r2};"</code> |
| <a id="decision-54340895e72d"></a><code>cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes</code> | <code>cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes &#91;$0&#93;, &#91;$1&#93;, $3, &#91;$2&#93;;",</code> |
| <a id="decision-b0a2b22cc45c"></a><code>cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes</code> | <code>cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes &#91;$1&#93;, &#91;$0&#93;, $3, &#91;$2&#93;;",</code> |
| <a id="decision-3d723c683f62"></a><code>cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint</code> | <code>cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint &#91;%0&#93;, &#91;%1, {%3, %4}&#93;, &#91;%2&#93;, %5 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-53edb4fd8932"></a><code>cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint</code> | <code>cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint &#91;%0&#93;, &#91;%1, {%4, %5}&#93;, &#91;%2&#93;, %3, %6 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-954510dcf8fd"></a><code>cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes</code> | <code>cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes."</code> |
| <a id="decision-71803cab119a"></a><code>cp.async.bulk.tensor.3d.global.shared::cta.bulk_group</code> | <code>cp.async.bulk.tensor.3d.global.shared::cta.bulk_group _TMA_CTA_STORE = "cp.async.bulk.tensor.3d.global.shared::cta.bulk_group"</code> |
| <a id="decision-fec8d1344e90"></a><code>cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint</code> | <code>cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint "cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint"</code> |
| <a id="decision-66236c29c67e"></a><code>cp.async.bulk.tensor.3d.shared::cluster.global.tile</code> | <code>cp.async.bulk.tensor.3d.shared::cluster.global.tile "cp.async.bulk.tensor.3d.shared::cluster.global.tile."</code> |
| <a id="decision-fcfd6dd7af5e"></a><code>cp.async.bulk.tensor.3d.shared::cta.global.tile</code> | <code>cp.async.bulk.tensor.3d.shared::cta.global.tile "cp.async.bulk.tensor.3d.shared::cta.global.tile."</code> |
| <a id="decision-0978a2af6108"></a><code>cp.async.ca.shared.global</code> | <code>cp.async.ca.shared.global "{ .reg .pred p; setp.ne.b32 p, $0, 0; @p cp.async.ca.shared.global &#91;$1&#93;, &#91;$2&#93;, 16; }",</code> |
| <a id="decision-ebe9fac6936a"></a><code>cp.async.cg.shared.global</code> | <code>cp.async.cg.shared.global "cp.async.cg.shared.global &#91;$0&#93;, &#91;$1&#93;, 16;",</code> <br> <code>cp.async.cg.shared.global "{ .reg .pred p; setp.ne.b32 p, $0, 0; @p cp.async.cg.shared.global &#91;$1&#93;, &#91;$2&#93;, 16; }",</code> |
| <a id="decision-3560be9e3347"></a><code>cp.reduce.async.bulk</code> | <code>cp.reduce.async.bulk assert src_is_smem and not dst_is_smem, "cp.reduce.async.bulk only supports SMEM -&gt; GMEM"</code> |
| <a id="decision-53097c1d0176"></a><code>cp.reduce.async.bulk.global.shared::cta.bulk_group</code> | <code>cp.reduce.async.bulk.global.shared::cta.bulk_group "cp.reduce.async.bulk.global.shared::cta.bulk_group."</code> |
| <a id="decision-cbf7293dfeae"></a><code>cp.reduce.async.bulk.global.shared::cta.bulk_group.L2::cache_hint.add.f32</code> | <code>cp.reduce.async.bulk.global.shared::cta.bulk_group.L2::cache_hint.add.f32 cp.reduce.async.bulk.global.shared::cta.bulk_group.L2::cache_hint.add.f32 &#91;%0&#93;, &#91;%1&#93;, %2, %3 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-ee4dc785688f"></a><code>cp.reduce.async.bulk.global.shared::cta.bulk_group.add.bf16.noftz</code> | <code>cp.reduce.async.bulk.global.shared::cta.bulk_group.add.bf16.noftz "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.bf16.noftz &#91;$0&#93;, &#91;$1&#93;, $2;",</code> |
| <a id="decision-aa08f646743e"></a><code>cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32</code> | <code>cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 &#91;$0&#93;, &#91;$1&#93;, $2;",</code> <br> <code>cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 &#91;%0&#93;, &#91;%1&#93;, %2 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-d431ef93416d"></a><code>cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16</code> | <code>cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 &#91;$0&#93;, &#91;$1&#93;, $2;",</code> |
| <a id="decision-ab0edfb705be"></a><code>cp.reduce.async.bulk.global.shared::cta.bulk_group.noftz.f16</code> | <code>cp.reduce.async.bulk.global.shared::cta.bulk_group.noftz.f16 "cp.reduce.async.bulk.global.shared::cta.bulk_group.noftz.f16 &#91;$0&#93;, &#91;$1&#93;, $2;",</code> |
| <a id="decision-6336937cef14"></a><code>cvt.f32.bf16</code> | <code>cvt.f32.bf16 "{.reg .b16 tmp; ld.shared.b16 tmp, &#91;$1&#93;; cvt.f32.bf16 $0, tmp;}",</code> |
| <a id="decision-fc9de69d6332"></a><code>cvt.rn.bf16.f32</code> | <code>cvt.rn.bf16.f32 "{ .reg .b16 tmp; cvt.rn.bf16.f32 tmp, $1; st.shared.b16 &#91;$0&#93;, tmp; }",</code> |
| <a id="decision-c07fefb6f8b1"></a><code>cvt.rn.f16.f32</code> | <code>cvt.rn.f16.f32 "{ .reg .b16 tmp; cvt.rn.f16.f32 tmp, $1; st.shared.b16 &#91;$0&#93;, tmp; }",</code> |
| <a id="decision-726cd89813a5"></a><code>cvt.u32.u64</code> | <code>cvt.u32.u64 cvt.u32.u64 %0, smem_ptr → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-4108ebf47f99"></a><code>cvt.u64.u32</code> | <code>cvt.u64.u32 "cvt.u64.u32 smem_ptr_i64, {$r0};\n\t"</code> |
| <a id="decision-d5e2b9c66536"></a><code>ld.global.nc.L1::no_allocate.L2::256B</code> | <code>ld.global.nc.L1::no_allocate.L2::256B #define LD_NC_FUNC "ld.global.nc.L1::no_allocate.L2::256B"</code> |
| <a id="decision-c113761af84e"></a><code>ld.shared.b16</code> | <code>ld.shared.b16 "{.reg .b16 tmp; ld.shared.b16 tmp, &#91;$1&#93;; cvt.f32.bf16 $0, tmp;}",</code> |
| <a id="decision-a9adc94b5dd4"></a><code>ld.shared.b32</code> | <code>ld.shared.b32 asm_string="@$2 ld.shared.b32 $0, &#91;$1&#93;;",</code> |
| <a id="decision-74cd87691461"></a><code>ld.shared.f32</code> | <code>ld.shared.f32 "ld.shared.f32 $0, &#91;$1&#93;;",</code> |
| <a id="decision-8ab4c9323b67"></a><code>ld.shared.s32</code> | <code>ld.shared.s32 "ld.shared.s32 $0, &#91;$1&#93;;",</code> |
| <a id="decision-ec9e81ed17be"></a><code>ld.shared.u32</code> | <code>ld.shared.u32 "ld.shared.u32 $0, &#91;$1&#93;;",</code> |
| <a id="decision-95f27402c760"></a><code>ld.shared.v2.u32</code> | <code>ld.shared.v2.u32 "ld.shared.v2.u32 {$0, $1}, &#91;$2&#93;;",</code> |
| <a id="decision-a6ed0bd906d6"></a><code>ld.shared.v4.f32</code> | <code>ld.shared.v4.f32 "ld.shared.v4.f32 {$0, $1, $2, $3}, &#91;$4&#93;;",</code> |
| <a id="decision-f1f20df62b7e"></a><code>ld.shared.v4.u32</code> | <code>ld.shared.v4.u32 "ld.shared.v4.u32 {$0, $1, $2, $3}, &#91;$4&#93;;",</code> |
| <a id="decision-9d9c537915af"></a><code>ldmatrix.sync.aligned.m8n8.x2.shared.b16</code> | <code>ldmatrix.sync.aligned.m8n8.x2.shared.b16 "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, &#91;$2&#93;;",</code> |
| <a id="decision-27da21046ef9"></a><code>ldmatrix.sync.aligned.m8n8.x4.shared.b16</code> | <code>ldmatrix.sync.aligned.m8n8.x4.shared.b16 "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, &#91;$4&#93;;",</code> <br> <code>ldmatrix.sync.aligned.m8n8.x4.shared.b16 "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, _, $1, _}, &#91;$2&#93;;",</code> <br> <code>ldmatrix.sync.aligned.m8n8.x4.shared.b16 "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {_, $0, _, $1}, &#91;$2&#93;;",</code> |
| <a id="decision-2c18c8761a95"></a><code>ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16</code> | <code>ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 "ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 {$0, $1, $2, $3}, &#91;$4&#93;;",</code> <br> <code>ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 "ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 {$0, $1, _, _}, &#91;$2&#93;;",</code> <br> <code>ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 "ldmatrix.sync.aligned.trans.m8n8.x4.shared.b16 {_, _, $0, $1}, &#91;$2&#93;;",</code> |
| <a id="decision-64eebf813b0d"></a><code>mapa.shared::cluster.u32</code> | <code>mapa.shared::cluster.u32 "mapa.shared::cluster.u32 $0, $1, $2;",</code> |
| <a id="decision-6b45c97d6f40"></a><code>mbarrier.arrive.shared.b64</code> | <code>mbarrier.arrive.shared.b64 mbarrier.arrive.shared.b64 _, &#91;%0&#93;,%1 → C++ asm 的操作数约束与目的由原调用绑定。</code> <br> <code>mbarrier.arrive.shared.b64 mbarrier.arrive.shared.b64 state, &#91;%0&#93; → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-452cc7844d14"></a><code>mbarrier.try_wait.parity.shared::cta.b64</code> | <code>mbarrier.try_wait.parity.shared::cta.b64 "mbarrier.try_wait.parity.shared::cta.b64 P1, &#91;$4&#93;, $5, 10000000; \n\t"</code> |
| <a id="decision-d3b1fe55bc74"></a><code>mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32</code> | <code>mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "</code> |
| <a id="decision-93b80971b0ab"></a><code>red.shared.add.u32</code> | <code>red.shared.add.u32 "red.shared.add.u32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-741d2bbaa64d"></a><code>setmaxnreg.dec.sync.aligned.u32</code> | <code>setmaxnreg.dec.sync.aligned.u32 asm volatile("{{setmaxnreg.dec.sync.aligned.u32 %0; \n\t}}" ::"n"(DMA_REG_COUNT));""".format(</code> |
| <a id="decision-c9cfb9fb397d"></a><code>setmaxnreg.inc.sync.aligned.u32</code> | <code>setmaxnreg.inc.sync.aligned.u32 asm volatile("{{setmaxnreg.inc.sync.aligned.u32 %0; \n\t}}" ::"n"(COMPUTE_REG_COUNT));""".format(</code> |
| <a id="decision-944ee36a27b3"></a><code>st.async.shared::cluster.mbarrier::complete_tx::bytes</code> | <code>st.async.shared::cluster.mbarrier::complete_tx::bytes f"st.async.shared::cluster.mbarrier::complete_tx::bytes.{suffix} "</code> |
| <a id="decision-09cde95014b3"></a><code>st.async.shared::cluster.mbarrier::complete_tx::bytes.f32</code> | <code>st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 &#91;$0&#93;, $1, &#91;$2&#93;;",</code> |
| <a id="decision-0969ecc5b742"></a><code>st.async.shared::cluster.mbarrier::complete_tx::bytes.v4</code> | <code>st.async.shared::cluster.mbarrier::complete_tx::bytes.v4 f"st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.{suffix} "</code> |
| <a id="decision-967f1c04a860"></a><code>st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32</code> | <code>st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 &#91;$0&#93;, abcd, &#91;$1&#93;;\n\t"</code> |
| <a id="decision-9d2d9d3f88a1"></a><code>st.global.L1::no_allocate</code> | <code>st.global.L1::no_allocate #define ST_NA_FUNC "st.global.L1::no_allocate"</code> |
| <a id="decision-c5c33a2b8f7b"></a><code>st.global.L1::no_allocate.v8.f32</code> | <code>st.global.L1::no_allocate.v8.f32 _STORE_256B_ASM = "st.global.L1::no_allocate.v8.f32 &#91;$0&#93;, {$1, $2, $3, $4, $5, $6, $7, $8};"</code> |
| <a id="decision-d0f305f31c8a"></a><code>st.shared.b16</code> | <code>st.shared.b16 "{ .reg .b16 tmp; 〈x〉 tmp, $1; st.shared.b16 &#91;$0&#93;, tmp; }",；x 取 cvt.rn.bf16.f32、cvt.rn.f16.f32</code> |
| <a id="decision-45d253a51a92"></a><code>st.shared.f32</code> | <code>st.shared.f32 "st.shared.f32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-02c5a52dbcb0"></a><code>st.shared.s32</code> | <code>st.shared.s32 "st.shared.s32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-6f11e18f47f7"></a><code>st.shared.u32</code> | <code>st.shared.u32 "st.shared.u32 &#91;$0&#93;, $1;",</code> |
| <a id="decision-7c0646af6b37"></a><code>st.shared.u64</code> | <code>st.shared.u64 "st.shared.u64 &#91;$0&#93;, $1;",</code> |
| <a id="decision-0c6de782d879"></a><code>st.shared.u8</code> | <code>st.shared.u8 "st.shared.u8 &#91;$0&#93;, $1;",</code> |
| <a id="decision-82528021a0aa"></a><code>st.shared.v2.b32</code> | <code>st.shared.v2.b32 asm_string="@$3 st.shared.v2.b32 &#91;$0&#93;, {$1, $2};",</code> |
| <a id="decision-8401495a5eaf"></a><code>st.shared.v2.u32</code> | <code>st.shared.v2.u32 st.shared.v2.u32 &#91;smem_ptr&#93;, {%2, %3} → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-578d89dbfda5"></a><code>st.shared.v4.f32</code> | <code>st.shared.v4.f32 "st.shared.v4.f32 &#91;$0&#93;, {$1, $2, $3, $4};",</code> |
| <a id="decision-6e0dbd052456"></a><code>st.shared.v4.u32</code> | <code>st.shared.v4.u32 "st.shared.v4.u32 &#91;$0&#93;, {$1, $2, $3, $4};",</code> |
| <a id="decision-5ed9df83b019"></a><code>tcgen05.OperandSource.SMEM</code> | <code>tcgen05.OperandSource.SMEM a_source = tcgen05.OperandSource.TMEM if source == "TS" else tcgen05.OperandSource.SMEM</code> |
| <a id="decision-8f041dd869a6"></a><code>tcgen05.OperandSource.TMEM</code> | <code>tcgen05.OperandSource.TMEM a_source = tcgen05.OperandSource.TMEM if source == "TS" else tcgen05.OperandSource.SMEM</code> |
| <a id="decision-5679cb5dcca7"></a><code>tcgen05.mma.cta_group</code> | <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::f16 &#91;tmem_acc&#93;, &#91;tmem_a + {hex(offset_a&#91;k&#93;)}&#93;, smem_desc_b, idesc, 1;\n\t"</code> <br> <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::f16 &#91;tmem_acc&#93;, &#91;tmem_a&#93;, smem_desc_b, idesc, {pred_str};\n\t"</code> <br> <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::f16 &#91;tmem_acc&#93;, smem_desc_a, smem_desc_b, idesc, 1;\n\t"</code> |
| <a id="decision-fbe8fd92dac0"></a><code>tcgen05.mma.cta_group</code> | <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::f16 &#91;tmem_acc&#93;, smem_desc_a, smem_desc_b, idesc, {pred_str};\n\t"</code> <br> <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::f16 &#91;tmem_acc&#93;, {smem_var_name_prefix}_0, smem_desc_b_0, {idesc_var_name}, {pred_str};\n\t"</code> |
| <a id="decision-0cfcfddfb345"></a><code>tcgen05.mma.cta_group</code> | <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::f16 &#91;tmem_acc&#93;, {smem_var_name_prefix}_{k}, smem_desc_b_{k}, {idesc_var_name}, 1;\n\t"</code> <br> <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::{kind} &#91;tmem_acc&#93;, &#91;tmem_a + {hex(offset_a&#91;k&#93;)}&#93;, smem_desc_b, idesc, 1;\n\t"</code> <br> <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::{kind} &#91;tmem_acc&#93;, &#91;tmem_a&#93;, smem_desc_b, idesc, {pred_str};\n\t"</code> |
| <a id="decision-1850a3aa1d70"></a><code>tcgen05.mma.cta_group</code> | <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::{kind} &#91;tmem_acc&#93;, smem_desc_a, smem_desc_b, idesc, 1;\n\t"</code> <br> <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::{kind} &#91;tmem_acc&#93;, smem_desc_a, smem_desc_b, idesc, {pred_str};\n\t"</code> <br> <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::{kind} &#91;tmem_acc&#93;, {smem_var_name_prefix}_0, smem_desc_b_0, {idesc_var_name}, {pred_str};\n\t"</code> |
| <a id="decision-3b0c1608750c"></a><code>tcgen05.mma.cta_group</code> | <code>tcgen05.mma.cta_group f"@leader_thread tcgen05.mma.cta_group::{cta_group}.kind::{kind} &#91;tmem_acc&#93;, {smem_var_name_prefix}_{k}, smem_desc_b_{k}, {idesc_var_name}, 1;\n\t"</code> |
| <a id="decision-b29268104454"></a><code>tcgen05.mma.cta_group::1.kind</code> | <code>tcgen05.mma.cta_group::1.kind f"@leader_thread tcgen05.mma.cta_group::1.kind::{kind} &#91;$0&#93;, &#91;tmem_a + {hex(offset_a&#91;k&#93;)}&#93;, smem_desc_b, idesc, 1;\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind f"@leader_thread tcgen05.mma.cta_group::1.kind::{kind} &#91;$0&#93;, &#91;tmem_a&#93;, smem_desc_b, idesc, {pred_str};\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind f"@leader_thread tcgen05.mma.cta_group::1.kind::{kind} &#91;$0&#93;, &#91;tmem_a&#93;, smem_desc_b, idesc, {{$4, $5, $6, $7}}, 1;\n\t"</code> |
| <a id="decision-f143c4b14b5b"></a><code>tcgen05.mma.cta_group::1.kind</code> | <code>tcgen05.mma.cta_group::1.kind f"@leader_thread tcgen05.mma.cta_group::1.kind::{kind} &#91;$0&#93;, &#91;tmem_a&#93;, smem_desc_b, idesc, {{$4, $5, $6, $7}}, {pred_str};\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind f"@leader_thread tcgen05.mma.cta_group::1.kind::{kind} &#91;$0&#93;, smem_desc_a, smem_desc_b, idesc, 1;\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind f"@leader_thread tcgen05.mma.cta_group::1.kind::{kind} &#91;$0&#93;, smem_desc_a, smem_desc_b, idesc, {pred_str};\n\t"</code> |
| <a id="decision-fa97337c7b11"></a><code>tcgen05.mma.cta_group::1.kind</code> | <code>tcgen05.mma.cta_group::1.kind f"@leader_thread tcgen05.mma.cta_group::1.kind::{kind} &#91;tmem_acc&#93;, smem_desc_a, smem_desc_b, idesc, {{$5, $6, $7, $8}}, 1;\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind f"@leader_thread tcgen05.mma.cta_group::1.kind::{kind} &#91;tmem_acc&#93;, smem_desc_a, smem_desc_b, idesc, {{$5, $6, $7, $8}}, {pred_str};\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind f"tcgen05.mma.cta_group::1.kind::{kind} &#91;$0&#93;, &#91;$1&#93;, smem_desc_b, {hex(idesc)}, p;\n\t"</code> |
| <a id="decision-2b80fa03d0cd"></a><code>tcgen05.mma.cta_group::1.kind</code> | <code>tcgen05.mma.cta_group::1.kind f"tcgen05.mma.cta_group::1.kind::{kind} &#91;$0&#93;, smem_desc_a, smem_desc_b, idesc, p;\n\t"</code> |
| <a id="decision-c50fd6a31054"></a><code>tcgen05.mma.cta_group::1.kind::f16</code> | <code>tcgen05.mma.cta_group::1.kind::f16 f"@leader_thread tcgen05.mma.cta_group::1.kind::f16 &#91;$0&#93;, &#91;tmem_a + {hex(offset_a&#91;k&#93;)}&#93;, smem_desc_b, idesc, 1;\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind::f16 f"@leader_thread tcgen05.mma.cta_group::1.kind::f16 &#91;$0&#93;, &#91;tmem_a&#93;, smem_desc_b, idesc, {pred_str};\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind::f16 f"@leader_thread tcgen05.mma.cta_group::1.kind::f16 &#91;$0&#93;, &#91;tmem_a&#93;, smem_desc_b, idesc, {{$4, $5, $6, $7}}, 1;\n\t"</code> |
| <a id="decision-92d670fa23ed"></a><code>tcgen05.mma.cta_group::1.kind::f16</code> | <code>tcgen05.mma.cta_group::1.kind::f16 f"@leader_thread tcgen05.mma.cta_group::1.kind::f16 &#91;$0&#93;, &#91;tmem_a&#93;, smem_desc_b, idesc, {{$4, $5, $6, $7}}, {pred_str};\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind::f16 f"@leader_thread tcgen05.mma.cta_group::1.kind::f16 &#91;$0&#93;, smem_desc_a, smem_desc_b, idesc, 1;\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind::f16 f"@leader_thread tcgen05.mma.cta_group::1.kind::f16 &#91;$0&#93;, smem_desc_a, smem_desc_b, idesc, {pred_str};\n\t"</code> |
| <a id="decision-9df8748c4a71"></a><code>tcgen05.mma.cta_group::1.kind::f16</code> | <code>tcgen05.mma.cta_group::1.kind::f16 f"@leader_thread tcgen05.mma.cta_group::1.kind::f16 &#91;tmem_acc&#93;, smem_desc_a, smem_desc_b, idesc, {{$5, $6, $7, $8}}, 1;\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind::f16 f"@leader_thread tcgen05.mma.cta_group::1.kind::f16 &#91;tmem_acc&#93;, smem_desc_a, smem_desc_b, idesc, {{$5, $6, $7, $8}}, {pred_str};\n\t"</code> <br> <code>tcgen05.mma.cta_group::1.kind::f16 f"tcgen05.mma.cta_group::1.kind::f16 &#91;$0&#93;, &#91;$1&#93;, smem_desc_b, {hex(idesc)}, p;\n\t"</code> |
| <a id="decision-028458baad8d"></a><code>tcgen05.mma.cta_group::1.kind::f16</code> | <code>tcgen05.mma.cta_group::1.kind::f16 f"tcgen05.mma.cta_group::1.kind::f16 &#91;$0&#93;, smem_desc_a, smem_desc_b, idesc, p;\n\t"</code> |
| <a id="decision-1572607c8f16"></a><code>tensormap.replace.tile.global_dim.shared::cta.b1024.b32</code> | <code>tensormap.replace.tile.global_dim.shared::cta.b1024.b32 f"tensormap.replace.tile.global_dim.shared::cta.b1024.b32 "</code> |
| <a id="decision-7d81e6e93e87"></a><code>wgmma.mma_async.sync.aligned.m64n；asm</code> | <code>原函数入口 → 原函数入口</code> |

固定源码示例。[mma.py L154-L154](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/spec/mma.py#L154-L154) · [moe_w4a16_fp4_helpers.py L1153-L1153](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_w4a16_fp4_helpers.py#L1153-L1153)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-4eb8019239a2"></a><code>atom.acq_rel.gpu.global.inc.u32；asm</code> | <code>!(IS_MLA)；(warpIdx.z == 0) / (isMultiBlock) / (warpIdx.y == 0 &amp;&amp; warpGrpIdx == 0 &amp;&amp; warpIdxInGrp == 0 &amp;&amp; laneId() == 0) → !(IS_MLA)；(warpIdx.z == 0) / (isMultiBlock) / (warpIdx.y == 0 &amp;&amp; warpGrpIdx == 0 &amp;&amp; warpIdxInGrp == 0 &amp;&amp; laneId() == 0)</code> |
| <a id="decision-844f9e9ddead"></a><code>atom.relaxed.gpu.global.inc.u32；asm</code> | <code>IS_MLA；(ctaRank == 3 &amp;&amp; threadIdx.x == 0) → IS_MLA；(ctaRank == 3 &amp;&amp; threadIdx.x == 0)</code> |
| <a id="decision-3179a0106ea1"></a><code>cp.async</code> | <code>cp.async "This Split-D path emits Ampere-class warp-level MMA and cp.async code. "</code> |
| <a id="decision-6fd716e29f39"></a><code>elect.sync</code> | <code>elect.sync "elect.sync _&#124;leader_thread, -1;\n\t"</code> |
| <a id="decision-e6a48d6bcdb2"></a><code>ld.volatile.global</code> | <code>ld.volatile.global #define LD_NC_FUNC "ld.volatile.global"</code> |
| <a id="decision-00c0c0e08a22"></a><code>mma.get_thr_layout_vmnk</code> | <code>mma.get_thr_layout_vmnk print(" ThrLayoutVMNK: "); print(mma.get_thr_layout_vmnk()); print("\n")</code> |
| <a id="decision-e1ea59a58b3d"></a><code>st.volatile.global.u32</code> | <code>st.volatile.global.u32 st.volatile.global.u32 &#91;%1&#93;, %0 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-d00bc1598ae5"></a><code>st.volatile.global.u64</code> | <code>st.volatile.global.u64 st.volatile.global.u64 &#91;%0&#93;, %1 → C++ asm 的操作数约束与目的由原调用绑定。</code> |
| <a id="decision-18b47f759fae"></a><code>tensormap.replace.tile.global_dim.global.b1024.b32</code> | <code>tensormap.replace.tile.global_dim.global.b1024.b32 "tensormap.replace.tile.global_dim.global.b1024.b32 &#91;$0&#93;, 1, $1;",</code> <br> <code>tensormap.replace.tile.global_dim.global.b1024.b32 f"tensormap.replace.tile.global_dim.global.b1024.b32 "</code> |

固定源码示例。[blackwell_helpers.py L326-L326](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/blackwell_helpers.py#L326-L326) · [tensormap_manager.py L101-L101](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/tensormap_manager.py#L101-L101)
