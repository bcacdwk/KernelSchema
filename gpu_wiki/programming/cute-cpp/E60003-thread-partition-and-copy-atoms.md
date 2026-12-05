# E60003　tile、thread 切片与 copy atom

local_tile 用 CTA 坐标切子张量；TiledCopy 再把 tile 的源/目的按 thread 与 value 的映射分区。partition_S 与 partition_D 只是选择当前参与者看见的视图。只有实际 copy 的 atom 才产生 load/store，还必须满足地址空间、自然对齐、每条指令要求的线程集合及尾块谓词。

适用条件为 CuTe C++，固定 CTA/lane 布局，合法地址、对齐、predicate、copy atom 参与集合。

<a id="contract"></a>

## 输入和验证

把每个源元素填成其逻辑坐标，沿一个 warp 的 thread_id 列出源与目的的全部物理偏移。两个分片即使 size 相等也可能错置行列；以独一无二的坐标值检查经过 copy 后的目的，能比全常数更早发现问题。

查看打印时可从线性 tid、片内元素数和显示行宽还原采样点。[片内索引 0、8 与 128 B 显示行](E60002-tensor-layout-span-and-stride.md#legacy-capacity-and-print)

<a id="cpp-mma-fragment"></a>

## 创建 fragment 和建立现有数据的视图有何区别

按线程的 MMA 分区选 A、B、C 的片段或建立匹配的存储。构造 fragment 后，操作数仍要由实际 load/copy 填入；累加器的初值也要单独建立。

<a id="detail-3"></a>

需要 FP32 累加时先取 C 分区及其累加类型，再置零并逐 K tile 累加；重建未初始化的 fragment 会破坏已得结果。

<a id="detail-4"></a>

从实际 producer/consumer 的两个视图读 mode 的角色。相同的 C++ 表达式在不同算法里可能指不同语义，因此这里以限定的 SM90 collective、warp iterator 或 cooperative_copy 为单位。

<a id="matching-mnk"></a>

## 在 Hopper 的分区断言中，哪两轴必须等长

SS 的主循环在 warpgroup 的 MMA 分区中把 A 写成 (MMA, MMA_M, MMA_K, PIPE)，B 对应 (MMA, MMA_N, MMA_K, PIPE)。accumulator 的 M 对 A 的第 1 轴，N 对 B 的第 1 轴；两边的第 2 轴都是本次规约的 K。保持 A/B 的总元素数相同并不保证这些逐轴条件成立。例如把 A 的 M 分片从 2 个子块减到 1 个，同时加倍 K，逻辑总数可不变，accumulator 的 M 和 B 的 K 两项检查都会暴露问题。RS 还需把 A 从 shared 重切为寄存器输入，检查 source/destination 对应的 CPY_M 与 CPY_K。

<a id="pipe"></a>

## 两个张量的 PIPE 一样大就能安全重用 stage 吗

A/B 分片的第 3 轴是 PIPE，这里的大小必须相同，因为 consumer 用同一 read_stage 为这次 GMMA 选两侧数据。政策指定的 stage 数还要与各自未分区的 shared view 一致。形状相符后，再检查 producer 复用 buffer 前是否等到了空槽；consumer 必须等当前 phase 的满屏障，使用完成后再 release。改变流水深度除了改变索引模数，也会改变共享存储与潜在驻留。[SM90 array SS 特化的 stage 检查](../cuda-cpp/E50017-cutlass-kernel-registration-and-targets.md#sm90-ss-pipe)

<a id="iterator"></a>

## 为什么把 C 当作 multiplicand 或把 OpDelta 改成 2 会失败

在本头的 warp 级 MmaTensorOpMultiplicandTileIterator 中，kOperand 是 A/B 的选择器。该 iterator 专为乘数访问设计，C 的累加布局应用相应的 accumulator 访问器。以 32-lane、64 位 congruous 特化为例，K 分区和 LDSM 的基本 tile 决定连续/跨步维须整分；它还明确要求 kOpDelta==1，后者的单位是 MMA operation 间隔。仅想选择另一个输入 tile 时不能把 OpDelta 改为 2 应付坐标误差，应该从原 iterator 支持的 tile offset 进入。

<a id="cooperative-copy"></a>

## 合作搬运能顺便做类型转换吗

在该版本 cooperative_copy 的通路，源和目的 value_type 必须相同，两个引擎各自要位于 global 或 shared。就算两个元素都是 16 位，half 与 BF16 也不是相同类型；cast 指针并不能替数据做数值转换。函数随后依据两端布局与线程数选共同可向量化宽度。若目标是改变元素表示，显式选数值转换步骤后再安排分片，不能只改一个 D tensor 的别名。

<a id="rank-and-space"></a>

## 对二维/三维 GEMM，可以只比较 tensor 的逻辑总大小吗

CuTe 的二维寄存器 GEMM 将 A 解释为 (M,K)，B 为 (N,K)，C/D 为 (M,N)。例如 A=(2,3)、B=(4,3)、C/D=(2,4) 满足几何；把同样 12 个 B 元素标为 (3,4) 同时破坏 N、K 对应。单个 MMA value mode 放在最前面时，同样的逻辑量改由 A=(V,M,K)、B=(V,N,K)、C/D=(V,M,N) 表示；这时 K 是 mode 2，不能机械沿用二维的 mode 1。该版本的头文件有分别要求 rmem 的重载，另有不同存储组合的专用路径；逻辑形状正确不能替代源/目的存储类型核对。实参是一个 rank-2 的嵌套 shape 时，外部 mode 数也不同于全部元素数。

<a id="in-flight"></a>

## 异步 MMA 可以积压到所有缓冲都未释放吗

固定 Hopper TMA/GMMA 的有些主循环会在若干 MMA 尚在飞时归还已经安全的 stage。源码明确要求 0 ≤ K_PIPE_MMAS < K_PIPE_MAX，即允许零个尚在飞的组，但不能让计数等于 ring 的总容量。设 K_PIPE_MAX=3，这项检查接受 0、1、2，拒绝 3。究竟何时可以把对应 buffer 交回 producer，要按 release 对应的 MMA group 与阶段顺序核，不能把该上限误作 kernel 总迭代次数。

<a id="operator-tags"></a>

## SM89 FP8 的操作标签在何处被拒绝

该版 SM89 FP8 MMA 头的具名特化要求 Operator_ 恰为 OpMultiplyAdd 或 OpMultiplyAddFastAccum。两个都是允许的编译选项；表明有 fast-accum 特化并不承诺相同数值误差或在当前设备更快。给自定义标签、数量与数据类型均未变，仍会因不满足这个类型谓词而失败。要评估累加质量，固定输入对照 reference；要判断提速再记录实际 kernel。

<a id="fallback"></a>

## 为什么错误信息落在一个看似永远为假的模板中

当 generic CollectiveBuilder 没有匹配到专用构造分支时，依赖模板参数的 false 会在实例化所选 primary 时触发。它用于暴露不支持的组合；不能把该不成立的布尔字面转写成任何具体卡型的硬件数值。先核 ArchTag、opcode class、元素/scale、布局/对齐、MMA tile 和 schedule，按最先不匹配的一项缩小问题。conv builder 另在 A 类型前携带 conv::Operator，不能按 GEMM 参数序号解卷积。

<a id="detail-13"></a>

## A、B、C 做 local_tile 时如何保留归约 mode

例中 A(M,K)、B(N,K)、C(M,N)，在 CTA 的 (M,N,K) tile 中以 Step 投影各自轴，令 _ 保留 K 的 tile 序号；local_tile 组合分块和切片。静态 shared 缓冲按 cosize_v<Layout> 个元素申请，带 padding 时要比逻辑 size 多。K 的一次迭代与物理 stage 缓冲不是同一计数。

<a id="detail-14"></a>

## 复制的线程布局为什么可以和计算不同

用 tA 对 GMEM A 和 SMEM A 作一致拷贝分片；用 tC 按 M 及 N 分别对 sA、sB 投影，C 用两轴，寄存器 accumulator 按其输出视图建。TiledMMA 的 get_slice(threadIdx.x) 改由 atom 的 A/B/C 布局支配。主循环按 k_tile 取对应输入；跨线程 shared 交接需匹配同步。

<a id="detail-15"></a>

## Split-K 与 sliced-K 哪个需要跨 CTA 合并

Split-K 将同一输出的 K 域交给不同 CTA，结果需 workspace/reduction 或实际采取的串行规约；sliced-K 在同一 CTA 用多个 warp，再块内归并。rasterization 改输出 tile 的遍历以影响 L2 复用。epilogue 把 accumulator 的布局变成合并写回，可能经 shared 交换并执行 scale、ReLU 等，不能对尚未归并的 split 重复做非线性激活。例 M=N=128、K=4096，16 份各归约 K=256，需要合并 16 个 128×128 的部分和。

<a id="detail-16"></a>

## Hopper cooperative、ping-pong 与 multimodal GEMM 如何区分

producer 等空槽后提交 TMA，consumer 等满槽、执行 MMA，在安全点归还。cooperative 的消费者可沿 M 分同一输出，ping-pong 让两组交替处理不同输出，把一组 epilogue 与另一组计算重叠。GETT 把 M 或 N 等映为嵌套 shape/stride 与 multimodal tiler，只有原算法按 mode 泛化且访问对齐满足时才可沿用 kernel。

<a id="cpp-partition-view"></a>

## 对同一个 CTA 怎样得到 A/B/C 各自的工作视图

tile_to_shape 将 atom 布局铺到目标 shape；local_tile 再以 tiler 与 tile 坐标选子域。MMA 或 copy 的线程分片沿各自的 TV layout 组织，边界坐标要在原问题域内检查。

<a id="detail-18"></a>

按 128 个元素一块处理长度 129：tile 1 的线程分片仍是整块，只有逻辑位置 128 有效。

<a id="detail-19"></a>

按布局、tile 坐标、线程/值映射和具体执行操作四步检查。改变一个局部 view 名字不会改变这些合同。

<a id="divide"></a>

## local_tile 与按线程 partition 的输入坐标有何区别

把 M×N 的 tensor 分成 TM×TN 的 tile，tile 坐标 (bm,bn) 和 tile 内坐标 (u,v) 合成原逻辑坐标 (bm·TM+u,bn·TN+v)。logical_divide 对各 mode 形成 tile 内/外分解；zipped_divide 将这些内、外 mode 分别打包，便于分开传给 thread mapping 和 CTA scheduler。flat_divide / tiled_divide 的区别在 mode 如何展开和分组，不能只比较元素总数。local_tile 按 tile 坐标及投影取当前 tile，可保留通配维以遍历 K。不满的末块仍可能占同一 tile 形状，使用源/目的前要按原逻辑边界做谓词。

<a id="detail-21"></a>

例如 M=5、TM=4，第二个 M tile 的 u=0 对原第 4 行，u=1 对第 5 行、已越界。把 tile 数上取整只解决调度覆盖，不能让该地址合法。[7 个 FP32 的对齐向量与 3 个尾项](../cuda-cpp/E50013-aligned-vector-io-and-tails.md#contract)

<a id="roles"></a>

## 同一个 tensor 怎样按 copy 或 MMA 分给各 lane

TiledCopy 的线程切片对 src 用 partition_S、对 dst 用 partition_D，两侧应有与同一 atom 相容的 value mode。TiledMMA 则用 partition_A/B/C 匹配该矩阵操作的乘数和累加器；A 通常组织为 M×K，B 为 N×K，C 为 M×N。local_partition 依据 tile 的线程映射和当前线程坐标选 view。它们只建立分工，不实际执行算术或搬运。叫 A 的局部变量也可能采用 B 的 TV 排列，必须以被调用的 partition 为准。[KDA 中名为 A_tiled_copy 的 B 分片](../cute-dsl/E70002-layout-transforms-and-storage.md#kda-retiling)

<a id="predicate"></a>

## 边缘谓词应该比较线性线程号还是逻辑坐标

make_identity_tensor 让每个元素携带本来的逻辑坐标，partition_D 后的坐标应与实际输出使用同一线程/值布局。用这些坐标和原问题界限比较，再交给 copy_if/相应 pred；当数据 view 带 padding、swizzle 或重新排列时，单用 lane id 或最后一个 thread 的线性位置不足以证明地址有效。具体 atom 的谓词 profile 还须去掉它一次消费的 V 分量。[Hadamard 目的分区中屏蔽末列](../cute-dsl/E70003-async-copy-and-pipeline-completion.md#predicated-tail)

<a id="detail-24"></a>

## local_tile

以 tiler、coordinate 及可选 Step 选子 tile，参与者及完成协议另由实际消费路径决定。

<a id="detail-25"></a>

## make_layout

shape+显式 stride 直接确定映射；只给 shape 时采用该重载的紧致步序。多个 Layout 实参还可形成层级 layout，应先按实参类型选重载。

<a id="predicates"></a>

## 具名实现的准入与分支

在 [按操作名查准入与选择条件](E60003-predicates.tsv) 中先匹配 operation，再在该实现分支代入 condition。“满足时拒绝”列出触发异常的表达式；“入口要求”需为真；“真 / 假的类型”的 outcome 依次给两种选择。implementation 有值时给出声明该选择的实现。空单元格表示此表只给出了接口或字段和局部条件。同名函数的外层分支条件仍需同时满足，这些记录描述静态接口。

<a id="type-selections"></a>

## Stripmined copy 的每线程迭代数

给定连续/跨距维、线程数和每次访问元素数，计算每线程要访问几个向量。 [查看完整定义与用例（CUTLASS e8ecfad7）](E60003-type-selections.tsv)

## 相关条目

[CuTe 逻辑坐标与地址跨度](E60002-tensor-layout-span-and-stride.md) · [CuTe 流水资源的生产、提交与等待](E60008-pipeline-storage-and-wait.md)
