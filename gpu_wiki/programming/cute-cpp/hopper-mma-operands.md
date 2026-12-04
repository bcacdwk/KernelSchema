# SM90 GMMA · 由输入来源、N 和累加类型算每 lane 的寄存器

改 GMMA 模板时，先确认 SS/RS、稠密/稀疏与累加精度，再计算每 lane 的接口大小。下列规则从 e8ecfad7 的完整 atom 族交叉核出，旧修订只在源签名和数量同样成立时并入。

<a id="ss-rs"></a>

### A 的 shared descriptor 可以直接替换成寄存器指针吗

不能把相同元素的不同来源当成同一 ABI。对固定 CUTLASS 的四份 SM90 GMMA 头（常规/扩展、稠密/稀疏），逐条核对到 2,112 个 M=64 atom。SS 的 A 和 B 各传一个 uint64_t shared descriptor。RS 的 B 仍用一个 descriptor，A 改为每个参与 lane 的四个 uint32_t 寄存器。需把 A 按该 atom 的线程/值映射分片；指针的低 32 位不是四项数据。部分 RS 模板还显式要求 A 为 K-major。[RS 的 A、B 与 major 断言](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90_gmma_ext.hpp#L95-L111)

<a id="accumulator"></a>

### N 由 16 改成 24 后，每 lane 要增加几个累加器

一个 warpgroup 有 128 个 lane。M=64 时，每个 lane 覆盖 64N/128 = N/2 个逻辑输出元素。F32 累加器需要 N/2 个 float，S32 使用 N/2 个 uint32_t 接口字，F16 把两个半精度结果打包，一个 lane 只需 N/4 个 uint32_t。N=16→24 分别从 8→12 或 4→6。上述固定 atom 的 DRegisters 为 void，fma 直接读写 C 的累加参数。这是 atom 调用的 ABI，不是 kernel 的 registers/thread；后者还包含地址、指令临时量和分配粒度。[N=24 的半精度累加分片](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90_gmma_ext.hpp#L100-L112) · [N=24 的整数累加](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90_gmma_sparse_ext.hpp#L20059-L20076)

<a id="sparsity"></a>

### 既有稠密调用改成稀疏时还缺哪项输入

稀疏 atom 增加一个 uint32_t 的 E metadata 寄存器；SS/RS 与累加器的数量关系仍按上两段。下表 K 是这批实际指令的逻辑 K，稀疏路径在此列出的对应值为稠密的两倍。切换不只是把 K 改大，还要准备符合该变体要求的压缩数据和元数据。

| 乘数格式 | 本批累加类型 | 稠密 K | 稀疏 K |
|---|---|---|---|
| TF32 × TF32 | F32 | 8 | 16 |
| FP16 × FP16 | F16 或 F32 | 16 | 32 |
| BF16 × BF16 | F32 | 16 | 32 |
| E4M3/E5M2 的四种有序组合 | F16 或 F32 | 32 | 64 |
| 有符号/无符号八位整数的四种有序组合 | S32 | 32 | 64 |

实际 N 和排列组合依该 atom。给一个实测得到的 kernel 名时，先核真正实例的输入、主序和稀疏元数据，再用 N 推寄存器数。[S8×U8 稀疏实例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90_gmma_sparse_ext.hpp#L20059-L20096)

<a id="warp-control"></a>

### 同一套公式能拿来算 SM80 warp MMA 吗

SM80 的 SM80_16x8x16_F32F16F16F32_TN 是另一个作用域。其每个 lane 的 A/B 分别是 4/2 个 uint32_t，C 和 D 分别是 4 个 float；D 是独立目的寄存器。32 个 lane 合计 128 个输出，正好是 16×8。把 SM90 的 128-lane 和 D=void 套到这里，两处都会算错。[SM80 的明确 C 与 D 参数](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm80.hpp#L158-L185)

<a id="host-check"></a>

### 在编译前检验一项源码 ABI

以下断言只解析固定公开头，不执行设备指令。N=24 的 SM90 稀疏 S8×U8 SS 有 12 个累加器字，A/B 各一个 64 位 descriptor，E 是一个 32 位字。

~~~cpp
#include <type_traits>
#include <cute/arch/mma_sm90_gmma_sparse.hpp>
#include <cute/arch/mma_sm90_gmma_sparse_ext.hpp>
#include <cute/arch/mma_sm80.hpp>
using Hopper = cute::SM90::GMMA::SPARSE::GMMA_64x24x64_S32S8U8_SS_TN<>;
using Ampere = cute::SM80_16x8x16_F32F16F16F32_TN;
static_assert(std::extent_v<Hopper::ARegisters> == 1);
static_assert(std::extent_v<Hopper::ERegisters> == 1);
static_assert(std::extent_v<Hopper::CRegisters> == 12);
static_assert(std::is_void_v<Hopper::DRegisters>);
static_assert(std::extent_v<Ampere::DRegisters> == 4);
~~~

[返回SM90 GMMA 专题](layout-and-pipelines.md#atom) · [GPU Wiki 目录](../../README.md)

<a id="trait-layout"></a>

### 如何从 atom 的值布局得到 A/B/C 的不同分区

这组 2,112 个 SM90 traits 对同一个 M=64 warpgroup 采用 Shape_MNK=(64,N,K)、ThrID=128。B 在其共享描述符下使用 ABLayout<N,K>，累加器使用 CLayout_64xN。SS 的 A 使用 ABLayout<64,K>；RS 的 A 改为对应的 ALayout_64xK 去布置寄存器 fragment。稀疏形式还以 ELayout_64xK 给 E metadata 做独立映射。比如 N=24、K=64 的稀疏 S8×U8：B 布局的形状参数是 (24,64)，C 取 64×24，E 随 K=64。三者不能用同一个布局代替。先按此 traits 分片，再用上一段的每 lane 寄存器数核调用接口。[稀疏扩展 atom 的定义](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_traits_sm90_gmma_sparse_ext.hpp#L5503-L5516)

<a id="visitor-static-edges"></a>

### SM90 epilogue 能否在运行时决定节点依赖

从节点到其子节点编号的边表由类型 `EdgeTuple` 编码。将两个节点按拓扑顺序记作 0、1，0 读取片段，1 消费 0 并给出返回值，可以用 `cute::tuple<cute::seq<>, cute::seq<0>>` 表示两个子表。第一个为空是因为节点 0 没有子节点。把静态索引换成可写的 `int` 会触发 `is_static_v<EdgeTuple>`。这是模板实例化条件，无法只靠运行时检查修复。[定版类型与断言](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp#L814-L823)

<a id="visitor-node-rank"></a>

### 三个依赖索引、两个节点，顶层 rank 如何计数

顶层每个子表描述一个节点的输入，`cute::rank(EdgeTuple{}) == sizeof...(Ops)`。对两个节点仅给一个子表，即使其中有两个索引，也会拒绝。顶层给两个子表才通过这道门。执行访问时按当前节点的子表取先前片段，所以排好拓扑序后另核各索引指向已产生的结果。最后一项作为主输出返回。[边表的定义](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp#L814-L824) · [中间节点缓存和输出](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp#L835-L868)

<a id="visitor-min-nodes"></a>

### 只有一个叶节点时怎么选 visitor

即使给单节点配好一个静态空子表，`sizeof...(Ops) > 1` 仍会拒绝这个 `Sm90TopologicalVisitor`。两个节点与静态的两个子表满足这里的三道基础门禁。纯叶操作可直接用相应操作的回调。选择融合的写回路径还应核每个操作的输入、输出类型和资源。本版用 nvcc 13.1.115、目标 sm_90a 仅编译最小宿主可见模板：双节点静态边表成功，动态 int、单子表配双节点、单节点分别命中上述三个断言。[节点数限制](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp#L819-L825)

<a id="split-tree-aux"></a>

### 一个公共输入怎样同时写激活前 Aux 和激活后 D

在 `Sm90SplitTreeVisitor<InputTree, OutputTree, AuxOutTrees...>` 中，回调先用 accumulator 与当前 epilogue 坐标算出一份 `frg_input`，再把同一片段分别传给各个辅助树和主输出树。辅助树的访问依靠副作用输出，返回给上层的是主树的结果。令共享树给出的 Z 为 [−2, 3]，辅助树写 Z，主树取 ReLU，则 Aux=[−2, 3]、D=[0, 3]。若两者都是 [0, 3]，检查辅助存储是否接到了激活之后。固定头的辅助回调次序和返回下标可以独立复核。[SM90 回调](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp#L770-L796) · [历史原章中的双输出用例](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-epilogue-visitor-tree.md?plain=1#L365-L389)

<a id="register-a-major"></a>

### 四个 32 位源寄存器能否沿 MN-major 供给 A

在这些可设 tnspA 的 SM90 RS atom 中，A 来自每 lane 的四个 32 位字，源码要求 tnspA 为 GMMA::Major::K。切换到 MN-major 即使元素总数和寄存器个数不变也会拒绝。SS 路径从共享内存描述符获得 A，应查它自己的元素类型和 selector。例：64×8×16 F16 的 RS 与 SS 可以从同一头对照。[RS 参数与断言](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90_gmma.hpp#L177-L194) · [warp MMA 的每 lane 参数](warp-mma-registers.md)

<a id="selector-shape"></a>

### SM90 selector 的输入 tile 可否动态决定 M

固定 SS/RS 与稀疏 selector 均使用静态 rank-3 的 TileShape_MNK，M 须为 64 的倍数，RS 还要求寄存器 A 的 major 为 K。M=96 无法进入这些 selector 的合法实例；M=128 通过这道门后，还要核 N、K 与对应的数据类型。K 的步长取决于乘数和稀疏性。[SS 入口](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L355-L381) · [RS 入口](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L4845-L4874)

<a id="selector-dtype"></a>

### 更换精度或稀疏性时怎样重算 K 粒度与 major

选择器先按累加类型及 A、B 的有序类型对选分支，再据 N 的可整除宽度挑 atom；这里最小 N 步长均为 8，扩展形状宏会改变可选的较宽 atom。以普通 SS 为例，FP16×FP16→FP16 的 K=16 可通过 K 门，而 FP8×FP8→FP16 需 K 为 32 的倍数并要求 A/B K-major。下表列出入口、累加类型父分支与实际 A/B 叶分支合计要求的 K-major 操作数。RS 的寄存器 A 始终取 K-major，SS 的适用范围随类型变化。

以静态 (M,N,K)=(128,64,32) 选普通 INT8→INT32：A、B 的有符号/无符号四种有序组合在两版 SS 和 RS 都要求 **A、B 同为 K-major**。37f3a01e 在 INT32 父分支检查 A、B 和 K%32；e8ecfad7 在相应类型叶分支检查。A=K、B=MN 会拒绝，即使叶中没有第二条 MajorB 断言。把 A 改为 MN 也会拒绝。稀疏 selector 另按表中 K%64 的行核算。 [旧 SS 父分支](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/arch/mma_sm90.hpp#L657-L664) · [旧 RS 父分支](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/arch/mma_sm90.hpp#L1110-L1118) · [新版 RS 的 S8×U8 叶](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L6819-L6827)

| 固定 selector | 累加 | A × B | K tile 整除量 | 实际必须 K-major 的操作数 | 原分派 |
|---|---|---|---|---|---|
| <a id="select-cf17a8d712e1"></a>rs_op_selector | float | bfloat16_t × bfloat16_t | 16 | A | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L5798-L5946) |
| <a id="select-340846f31e55"></a>rs_op_selector | float | float_e4m3_t × float_e4m3_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L6106-L6256) |
| <a id="select-ff44236dd7f7"></a>rs_op_selector | float | float_e4m3_t × float_e5m2_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L6261-L6411) |
| <a id="select-13bddf7407b2"></a>rs_op_selector | float | float_e5m2_t × float_e4m3_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L6416-L6566) |
| <a id="select-7c0ebe4c620c"></a>rs_op_selector | float | float_e5m2_t × float_e5m2_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L6571-L6721) |
| <a id="select-fd7451daac10"></a>rs_op_selector | float | half_t × half_t | 16 | A | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L5645-L5793) |
| <a id="select-7b4fa89176e6"></a>rs_op_selector | float | tfloat32_t × tfloat32_t | 8 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L5951-L6101) |
| <a id="select-c0608df8a5db"></a>rs_op_selector | half_t | float_e4m3_t × float_e4m3_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L5017-L5167) |
| <a id="select-f57a4f0f1ee4"></a>rs_op_selector | half_t | float_e4m3_t × float_e5m2_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L5172-L5322) |
| <a id="select-dc72586c03ce"></a>rs_op_selector | half_t | float_e5m2_t × float_e4m3_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L5327-L5477) |
| <a id="select-4d801bf09df5"></a>rs_op_selector | half_t | float_e5m2_t × float_e5m2_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L5482-L5632) |
| <a id="select-ea5cc9c462d2"></a>rs_op_selector | half_t | half_t × half_t | 16 | A | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L4864-L5012) |
| <a id="select-8b4312eb3c96"></a>rs_op_selector | int32_t | int8_t × int8_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L6734-L6814) |
| <a id="select-35756e71b2aa"></a>rs_op_selector | int32_t | int8_t × uint8_t | 32 | A、B | [37f3a01e · 类型与 N 选择](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/arch/mma_sm90.hpp#L1147-L1175) |
| <a id="select-c431719c86b6"></a>rs_op_selector | int32_t | int8_t × uint8_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L6819-L6899) |
| <a id="select-6b221315259b"></a>rs_op_selector | int32_t | uint8_t × int8_t | 32 | A、B | [37f3a01e · 类型与 N 选择](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/arch/mma_sm90.hpp#L1180-L1208) |
| <a id="select-fb131f9cfcd2"></a>rs_op_selector | int32_t | uint8_t × int8_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L6904-L6984) |
| <a id="select-e8eae3362d38"></a>rs_op_selector | int32_t | uint8_t × uint8_t | 32 | A、B | [37f3a01e · 类型与 N 选择](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/arch/mma_sm90.hpp#L1213-L1241) |
| <a id="select-7bd7b729a7bc"></a>rs_op_selector | int32_t | uint8_t × uint8_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L6989-L7069) |
| <a id="select-94b8e8c4a814"></a>rs_op_selector_sparse | float | bfloat16_t × bfloat16_t | 32 | A | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L8042-L8190) |
| <a id="select-15b44c4b9a54"></a>rs_op_selector_sparse | float | float_e4m3_t × float_e4m3_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L8350-L8500) |
| <a id="select-8566c0972879"></a>rs_op_selector_sparse | float | float_e4m3_t × float_e5m2_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L8505-L8655) |
| <a id="select-32c0e96b1eab"></a>rs_op_selector_sparse | float | float_e5m2_t × float_e4m3_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L8660-L8810) |
| <a id="select-471ada738ea0"></a>rs_op_selector_sparse | float | float_e5m2_t × float_e5m2_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L8815-L8965) |
| <a id="select-04064fe03757"></a>rs_op_selector_sparse | float | half_t × half_t | 32 | A | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L7889-L8037) |
| <a id="select-aa05ff596eea"></a>rs_op_selector_sparse | float | tfloat32_t × tfloat32_t | 16 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L8195-L8345) |
| <a id="select-45e7d4c00eb8"></a>rs_op_selector_sparse | half_t | float_e4m3_t × float_e4m3_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L7261-L7411) |
| <a id="select-a6ebd941fc83"></a>rs_op_selector_sparse | half_t | float_e4m3_t × float_e5m2_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L7416-L7566) |
| <a id="select-7282a2f75f06"></a>rs_op_selector_sparse | half_t | float_e5m2_t × float_e4m3_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L7571-L7721) |
| <a id="select-cde6b40b022b"></a>rs_op_selector_sparse | half_t | float_e5m2_t × float_e5m2_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L7726-L7876) |
| <a id="select-e4e2fe485361"></a>rs_op_selector_sparse | half_t | half_t × half_t | 32 | A | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L7108-L7256) |
| <a id="select-33574aa68d6f"></a>rs_op_selector_sparse | int32_t | int8_t × int8_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L8978-L9058) |
| <a id="select-bdfd058ed959"></a>rs_op_selector_sparse | int32_t | int8_t × uint8_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L9063-L9143) |
| <a id="select-241f015bba72"></a>rs_op_selector_sparse | int32_t | uint8_t × int8_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L9148-L9228) |
| <a id="select-93d227d30076"></a>rs_op_selector_sparse | int32_t | uint8_t × uint8_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L9233-L9313) |
| <a id="select-26ed80936e04"></a>ss_op_selector | float | bfloat16_t × bfloat16_t | 16 | A/B 均不受此 K-major 限制 | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L1311-L1459) |
| <a id="select-35a680d6b899"></a>ss_op_selector | float | float_e4m3_t × float_e4m3_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L1619-L1769) |
| <a id="select-b50a5bb466c2"></a>ss_op_selector | float | float_e4m3_t × float_e5m2_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L1774-L1924) |
| <a id="select-4a278c9ec8ad"></a>ss_op_selector | float | float_e5m2_t × float_e4m3_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L1929-L2079) |
| <a id="select-9f12d364ada8"></a>ss_op_selector | float | float_e5m2_t × float_e5m2_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L2084-L2234) |
| <a id="select-c0c436134045"></a>ss_op_selector | float | half_t × half_t | 16 | A/B 均不受此 K-major 限制 | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L1158-L1306) |
| <a id="select-5b7bbc38d50d"></a>ss_op_selector | float | tfloat32_t × tfloat32_t | 8 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L1464-L1614) |
| <a id="select-101cd2a414ff"></a>ss_op_selector | half_t | float_e4m3_t × float_e4m3_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L530-L680) |
| <a id="select-ed76c8a9a237"></a>ss_op_selector | half_t | float_e4m3_t × float_e5m2_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L685-L835) |
| <a id="select-f20fd1e5e70f"></a>ss_op_selector | half_t | float_e5m2_t × float_e4m3_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L840-L990) |
| <a id="select-f01dbe4e5a62"></a>ss_op_selector | half_t | float_e5m2_t × float_e5m2_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L995-L1145) |
| <a id="select-172fbd390dd8"></a>ss_op_selector | half_t | half_t × half_t | 16 | A/B 均不受此 K-major 限制 | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L377-L525) |
| <a id="select-09b9af4efa27"></a>ss_op_selector | int32_t | int8_t × int8_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L2247-L2327) |
| <a id="select-73def7bf3ea1"></a>ss_op_selector | int32_t | int8_t × uint8_t | 32 | A、B | [37f3a01e · 类型与 N 选择](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/arch/mma_sm90.hpp#L694-L722) |
| <a id="select-8dbeced673e5"></a>ss_op_selector | int32_t | int8_t × uint8_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L2332-L2412) |
| <a id="select-15034a077ffa"></a>ss_op_selector | int32_t | uint8_t × int8_t | 32 | A、B | [37f3a01e · 类型与 N 选择](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/arch/mma_sm90.hpp#L727-L755) |
| <a id="select-1bb33f3f5e4f"></a>ss_op_selector | int32_t | uint8_t × int8_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L2417-L2497) |
| <a id="select-51eeb1cb39fe"></a>ss_op_selector | int32_t | uint8_t × uint8_t | 32 | A、B | [37f3a01e · 类型与 N 选择](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cute/arch/mma_sm90.hpp#L760-L788) |
| <a id="select-b4f05c8a7d49"></a>ss_op_selector | int32_t | uint8_t × uint8_t | 32 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L2502-L2582) |
| <a id="select-7bdd9e0265a6"></a>ss_op_selector_sparse | float | bfloat16_t × bfloat16_t | 32 | A/B 均不受此 K-major 限制 | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L3554-L3702) |
| <a id="select-39097860a799"></a>ss_op_selector_sparse | float | float_e4m3_t × float_e4m3_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L3862-L4012) |
| <a id="select-b6c0fdd6de9c"></a>ss_op_selector_sparse | float | float_e4m3_t × float_e5m2_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L4017-L4167) |
| <a id="select-4bb4a1ce927d"></a>ss_op_selector_sparse | float | float_e5m2_t × float_e4m3_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L4172-L4322) |
| <a id="select-7305d8339dc6"></a>ss_op_selector_sparse | float | float_e5m2_t × float_e5m2_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L4327-L4477) |
| <a id="select-154033f4bdee"></a>ss_op_selector_sparse | float | half_t × half_t | 32 | A/B 均不受此 K-major 限制 | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L3401-L3549) |
| <a id="select-57da8edded91"></a>ss_op_selector_sparse | float | tfloat32_t × tfloat32_t | 16 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L3707-L3857) |
| <a id="select-4944042bbbf6"></a>ss_op_selector_sparse | half_t | float_e4m3_t × float_e4m3_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L2773-L2923) |
| <a id="select-fa1a1ee4d6f1"></a>ss_op_selector_sparse | half_t | float_e4m3_t × float_e5m2_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L2928-L3078) |
| <a id="select-c5034549c761"></a>ss_op_selector_sparse | half_t | float_e5m2_t × float_e4m3_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L3083-L3233) |
| <a id="select-2312654946fd"></a>ss_op_selector_sparse | half_t | float_e5m2_t × float_e5m2_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L3238-L3388) |
| <a id="select-4c30a8fef79f"></a>ss_op_selector_sparse | half_t | half_t × half_t | 32 | A/B 均不受此 K-major 限制 | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L2620-L2768) |
| <a id="select-27d7e41da498"></a>ss_op_selector_sparse | int32_t | int8_t × int8_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L4490-L4570) |
| <a id="select-905eab9b26a4"></a>ss_op_selector_sparse | int32_t | int8_t × uint8_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L4575-L4655) |
| <a id="select-0160f369a04d"></a>ss_op_selector_sparse | int32_t | uint8_t × int8_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L4660-L4740) |
| <a id="select-e4bc5d01b1c4"></a>ss_op_selector_sparse | int32_t | uint8_t × uint8_t | 64 | A、B | [e8ecfad7 · 类型与 N 选择](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm90.hpp#L4745-L4825) |
