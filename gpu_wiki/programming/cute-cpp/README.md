# CuTe C++

[编程目录](../README.md) › [cute-cpp](README.md)

从具体 operand、shape/stride、目标架构或编译诊断选题。条件表按判断式找所选类型，字段表按名字和值找实现。

[地址、scale 与操作数布局](#layout) · [MMA、GMMA、TMEM 与稀疏元数据](#atoms) · [流水、collective 与 epilogue](#collectives) · [卷积、GEMM 测试与 FMHA](#kernels)

<a id="layout"></a>

## 地址、scale 与操作数布局

| 条目或本地表 | 可用输入与查询条件 |
| --- | --- |
| [E60001 例 89 的 SFA/SFB 需要多少字节，哪些 K 共用一个地址？](E60001-blockscaled-scale-layout.md) | CUTLASS e8ecfad7，SM103 K-major，VS16、M128/N256/K64/L1。UE4M3 容量 512/1,024 B。 [K=80 的 scale padding、跨 K 原子与 batch stride](E60001-blockscaled-scale-layout.md#scale-padding) |
| [E60002 shape=(2,3)、stride=(1,4) 的 view 要留多大空间？](E60002-tensor-layout-span-and-stride.md) | 六个坐标访问偏移 0、1、4、5、8、9，按元素查 size=6、cosize=10、广播和空洞。 [legacy RowMajor 的容量与 fragment 打印](E60002-tensor-layout-span-and-stride.md#legacy-capacity-and-print)。 |
| [E60002 表 · 布局条件分支](E60002-predicates.tsv) | 12 行。查 GatedOutputStride 或 ValLayoutMNK 的条件、两种返回类型及实现。 |
| [E60002 表 · 矩阵主序与 GMMA 描述符如何解释坐标](E60002-type-selections.tsv) | 3 行。按二维主序的元素地址、GMMA 的线程共享映射检索。 |
| [E60003 从 CTA 切到 thread slice 后，哪一步才触发 load/store？](E60003-thread-partition-and-copy-atoms.md) | 给定 CTA/lane 映射，依次核 local_tile、partition_S/D、copy atom、对齐和 predicate。 |
| [E60003 表 · copy 分区条件](E60003-predicates.tsv) | 12 行。按 GmemTiledCopyA 的 ClusterShape 条件查普通 TMA load 或 multicast。 |
| [E60003 表 · Stripmined copy 的每线程迭代数](E60003-type-selections.tsv) | 3 行。给定连续/跨距维、线程数和每次访问元素数，计算每线程要访问几个向量。 |
| [E60007 blockwise GEMM 的 scale 粒度、主序和转置怎样配合？](E60007-blockwise-scale-granularity.md) | Gm/Gn/Gk=(64,1,128)，按 floor(m/Gm)、floor(n/Gn)、floor(k/Gk) 比 A/B 两侧下标。 |
| [E60007 表 · scale 粒度条件](E60007-predicates.tsv) | 8 行。以 SwapAB 或 ScaleMsPerTile 查 InternalStrideA、NumSplitsM_Scale 的两个分支。 |
| [E60010 同一 TensorOp tile 如何排列 A、B 的 shared 地址？](E60010-shared-memory-tensor-swizzles.md) | 按 GMEM major、operand、元素宽度和目标，核 Congruous、Crosswise、Swizzle 及 producer 映射。 |
| [E60010 表 · shared layout 分支](E60010-predicates.tsv) | 49 行。以 GmemLayoutAtomOaccum、SmemLayoutB 查 tile 宽度与 major 改变的布局。 |
| [E60010 表 · SM80 的 double A/B 主序怎样决定 shared layout](E60010-type-selections.tsv) | 8 行。对同为 TensorOp 的 FP64 kernel，用 A 与 B 两个输入主序匹配完整 DefaultMmaCore 特化，再读两个 shared 布局。 |
| [E60019 组合或逻辑除法后，一个坐标仍指向哪个地址？](E60019-layout-composition-and-logical-division.md) | 用 O(I(x))、logical_divide、tile_to_shape 比带洞、广播与不同 stride 的静态 layout。 |
| [E60020 同一 M/K/L 在 A 或 B 上是哪个 stride、每线程几项？](E60020-mma-operand-layout-and-access-width.md) | M=3、K=5、L=2，以 (5,1,15) 和 (1,3,15) 对照连续轴，再查 SrcLayout/DstLayout。 |
| [E60020 表 · 操作数与 stride 分支](E60020-predicates.tsv) | 8 行。按卷积维数或 GmemLayoutA 的指针类型查 LayoutA、StrideA。 |
| [E60020 表 · 怎样从具名 atom 或 builder 读出 A/B 的布局](E60020-type-selections.tsv) | 166 行。按完整 SM80 atom 查 Shape_MNK、ThrID 与 A/B/C 布局。SM100 的 1/2 CTA、SM103 ULTRA 与 Hopper 例 67/68 的 mainloop 模板位置另列。 |

<a id="atoms"></a>

## MMA、GMMA、TMEM 与稀疏元数据

| 条目或本地表 | 可用输入与查询条件 |
| --- | --- |
| [E60004 一个 warp MMA 的每个 lane 各持有几个 A/B/C/D 寄存器？](E60004-warp-mma-register-fragments.md) | SM70/75/80 等 atom 按实际 shape、dtype 和主序查 ARegisters 等数组的 extent。 |
| [E60004 表 · 具名 MMA 的操作数槽位](E60004-type-selections.tsv) | 36 行。每一行对应一个 atom 的 A、B、C 或 D 寄存器声明。uint64_t 是一个操作数槽；换算到 32 位寄存器字时计两个。 |
| [E60005 SM90a 的 SS、RS 怎样选源、major 和累加片段？](E60005-hopper-gmma-operands.md) | M64 的 128 个线程，SS 读两个 shared descriptor，RS 的 A 用每 lane 4 个 uint32_t。查有序 selector。 |
| [E60005 表 · GMMA 分支](E60005-predicates.tsv) | 76 行。从 AtomLayoutMNK 的 schedule 或 Layout_SW32_Atom 的 major 定位候选类型及实现。 |
| [E60005 表 · SM90 GMMA 的两类 A 操作数映射](E60005-type-selections.tsv) | 5 行。SS 共享描述符在 128 个线程上广播，RS 的 A 分片在寄存器中按 lane 与每线程元素索引展开。 |
| [E60006 Blackwell MMA 改用 TS、SS 或双 CTA 后接受哪些 M/N/K？](E60006-blackwell-mma-shapes-and-source.md) | SM100 单 CTA F16/BF16 的 M128/N24 可用 SS，TS 的 N 要能被 16 整除。核 atom 与 collective。 |
| [E60006 表 · Blackwell MMA 分支](E60006-predicates.tsv) | 26 行。按 ArrayElementA、TmaInternalElementB 查 runtime dtype 或 TF32 转换条件。 |
| [E60006 表 · Blackwell 的 scale atom 取哪个 M、N 和 VS](E60006-type-selections.tsv) | 50 行。根据完整 MMA_Traits 名区分 SM100 和 SM103、1/2 CTA；MMA_ScaleFactor 是 scale 的内部 MMA 类型，SM103 的外层仍是 ULTRA。 |
| [E60009 一次 TMEM load/store 的每 lane 数据要几个寄存器？](E60009-tmem-transfer-register-width.md) | SM100/103 固定 shape 与 repeat R。16dp×256b 占 4R 个 32 位字。[32dp×32b x8 普通与 pack 各跨多少列](E60009-tmem-transfer-register-width.md#x8-plain-packed)。 |
| [E60009 表 · TMEM 的 STORE 从哪个 LOAD 取得参考布局](E60009-type-selections.tsv) | 74 行。用 STORE 或 LOAD 的全名检索。表中两个展开式分别是寄存器侧与 TMEM 侧的 (thread,bit) 布局，按位计；_16b 变体还需用各自的 ValID 解释打包。 |
| [E60014 稀疏 MMA 的 packed metadata 如何还原 TMEM 地址与 id2？](E60014-sparse-mma-metadata-and-stride.md) | SM100 sparse_args 的 uint32_t 最低位编码 id2。SM120 的 tA/tE 另按寄存器数组核。 |
| [E60014 表 · 稀疏 MMA 分支](E60014-predicates.tsv) | 32 行。以 TensorAAlignmentM 的 major 与窄类型条件查对齐表达式。 |
| [E60014 表 · 稀疏 MMA 如何解释元数据和 scale](E60014-type-selections.tsv) | 64 行。同名 A 与 E 分属稀疏值和索引元数据。按完整 sparse atom 查 ValTypeA、ValTypeE、FrgTypeE 与 scale 类型，1/2 CTA 的操作数分片各有自己的定义。 |

<a id="collectives"></a>

## 流水、collective 与 epilogue

| 条目或本地表 | 可用输入与查询条件 |
| --- | --- |
| [E60008 TMA、cp.async 或 warpgroup 何时可复用 shared stage？](E60008-pipeline-storage-and-wait.md) | SM80/90/100 按 producer/consumer、stage、phase 与完成协议分别查。 [SM103 例 89 的 4/7、6/7 级与手工指定的编译反例](E60008-pipeline-storage-and-wait.md#stages)。 |
| [E60008 表 · 流水完成方式](E60008-predicates.tsv) | 7 行。以 USE_TMA_LOAD_KV 或 kStages 查 MainloopPipeline 与 MMA pipeline 类型。 |
| [E60008 表 · 例 77 的 Q/K/V 各占多少流水级](E60008-type-selections.tsv) | 8 行。普通前向、MLA 与生成 kernel 的 K/V 级数依赖不同输入。先按 mainloop 类匹配，再把元素字节数或 tile 的 N 代入。 |
| [E60008 表 · SM103 的 AB、SF 级数和期望事务字节](E60008-sm103-stage-budgets.tsv) | 两种例 89 tile，按每 CTA 字节、两次余数、barrier 事务和最终 stage 分列。 |
| [E60011 epilogue 如何由累加类型、旧 C 和输出 D 决定存储宽度？](E60011-epilogue-vector-width-and-types.md) | LinearCombination 的 α·acc+β·C 在 compute 类型中求值。对照 ElementOutput 与 kElementsPerAccess。 |
| [E60011 表 · epilogue 类型分支](E60011-predicates.tsv) | 27 行。按 LayoutSFD 或 Element 的条件找 scale factor 布局和输出类型。 |
| [E60011 表 · OutputTileOptimalThreadMap 的 shape、count 与访问参数](E60011-type-selections.tsv) | 9 行。Shape_ 与 Count_ 分别描述 tile 形状和重复次数。随后三个模板位置为线程数、每线程一次访问的元素数、元素位数。 |
| [E60012 给定 tile 和对齐，CollectiveBuilder 会选哪个 mainloop？](E60012-collective-mainloop-selection.md) | 按 ArchTag、OperatorClass、M/N/K tile、cluster、stage 预算与 epilogue schedule 定位。 |
| [E60012 表 · mainloop 与 schedule 分支](E60012-predicates.tsv) | 31 行。查 Use_TMA_Q 改用的 barrier，或输入 FP8 如何选择 ping-pong schedule。 |
| [E60012 表 · DefaultGemmConfiguration 的三级 tile](E60012-type-selections.tsv) | 29 行。按算子类、架构和 A/B/C/累加元素的完整参数匹配特化。相同 Sm80 和 int32 累加对应多个指令形状，需要继续区分有符号、无符号和输入位宽。 |
| [E60013 布局无法整除或 PIPE 数不同时，哪层 static_assert 先失败？](E60013-compile-time-layout-predicates.md) | 用 A/B PIPE=3/2、policy=2 的具体实例核 layout、shape 和输入类型。 |
| [E60017 Kernel::Arguments 或 DispatchPolicy 最终关联哪个特化？](E60017-cutlass-traits-and-specializations.md) | 从已选 target、kernel、operand traits 向下展开 UnderlyingProblemShape 与实际关联类型。 |
| [E60017 表 · 如何按记录头解码 CUTLASS 同步日志](E60017-type-selections.tsv) | 6 行。启用 CUTLASS_ENABLE_SYNCLOG 后，header 选择事件类型，length 按 uint32_t 字而非字节计。warpgroup_wait 比 arrive 多一个记录字。 |
| [E60021 epilogue builder 哪一分支写 Aux，哪一分支写激活后的 D？](E60021-epilogue-builder-and-fusion.md) | 从 aux/bias 广播与回调顺序查输出。[SM90：EpilogueScheduleAuto、row-major 与报错 C/D Should meet TMA alignment requirement](E60021-epilogue-builder-and-fusion.md#sm90-epilogue-schedule)。 |
| [E60021 表 · epilogue 融合分支](E60021-predicates.tsv) | 11 行。按 FuseQuantization 或 1SM/2SM 的 schedule 条件查 CollectiveEpilogue。 |

<a id="kernels"></a>

## 卷积、GEMM 测试与 FMHA

| 条目或本地表 | 可用输入与查询条件 |
| --- | --- |
| [E60015 隐式 GEMM 卷积的 fprop、dgrad、wgrad 如何还原输入坐标？](E60015-convolution-iterator-contracts.md) | 给 N/P/Q/K、padding、stride、dilation 与 layout，按卷积方向处理边界和归约。 |
| [E60016 GEMM 的 warp、threadblock、device testbed 各校验哪些输出？](E60016-gemm-test-shapes-and-fixtures.md) | 从测试实例的 tile、初值、split-K、epilogue 和 reference，定位实际检查的范围。 [SM103 grouped 的三组 M/N/K 及 host 形状](E60016-gemm-test-shapes-and-fixtures.md#grouped-inputs)。 [2SM 每 CTA tile、void-C 的三类 beta 负例](E60016-gemm-test-shapes-and-fixtures.md#grouped-void-c)。 |
| [E60018 Blackwell FMHA 的 context、generation 与 backward 接受什么头维？](E60018-blackwell-fmha-forward-and-backward.md) | CUTLASS 例 77，4.1.0 的 fmha_gen 单列 head_dim=128，context M256/N128 与 generation M128 分查。 [Hopper dense 两个 warpgroup 的 TMA 发起者](E60018-blackwell-fmha-forward-and-backward.md#flashmla-dense-consumers)。 |
| [E60018 表 · FMHA scheduler 与变长形状](E60018-predicates.tsv) | 9 行。按 kKernelType 或 kIsMla 查 Kernel、ProblemShapeVarlen 的条件类型。 |
| [E60018 表 · 例 77 的 warp 分工如何计数](E60018-type-selections.tsv) | 8 行。按 forward generation schedule 或 backward kernel 查各角色的 warp 数与总数。等待方的到达计数须按该 pipeline 的生产/消费角色换算成线程数。 |
