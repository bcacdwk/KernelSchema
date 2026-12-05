# E70002　CuTe DSL 的 view、形状和存储空间

CuTe DSL 的 tensor view 是数据引擎与 layout 的配对。make_layout、domain_offset、slice、group_modes 重排逻辑坐标或改变起点，不会自动在 GMEM/SMEM/RMEM 之间搬运。保留底层存储直到 consumer 完成，recast 另检起点对齐、位宽与跨度。

适用条件为 CuTe DSL，CuTe DSL 固定调用；区分编译期逻辑形状和真实数据搬运。若问题是运行时 M/N 尾块会读写哪些元素，从分区坐标继续查[实际 copy 的边界谓词、填零与输出](E70003-async-copy-and-pipeline-completion.md#predicated-tail)。

<a id="contract"></a>

## 输入和验证

例如 shape=(2,3)、stride=(1,4)，取列 2 时起点增 8、两个元素连续。整块视图有六个逻辑元素，占到元素偏移 9。以 size 分配或用紧密拷贝替代实际索引会读错。

在 QuACK 的索引补丁下，`A[:]` 保留整模，`A[0:2]` 与 `A[::1]` 都触发 ValueError。嵌套 shape 须逐层展开省略号。[坐标表与可运行反例](E70007-jit-targets-and-ffi-inputs.md#slice-canonicalization)

<a id="shape-stride"></a>

## 同一组逻辑坐标怎样得到不同地址

make_layout 指定 shape 和 stride；make_ordered_layout 以 mode 的 major 顺序构造紧凑 stride。分别检查逻辑元素数与最大地址跨度。

<a id="detail-3"></a>

shape=(2,3)，stride=(1,2) 或 (1,4)，坐标 (1,2) 的偏移分别是 5 或 9；两者均有 6 个逻辑元素。

<a id="view"></a>

## 构造视图会不会复制数据

指针或 iterator 提供存储，layout 负责地址变换。切换 view 时仍引用同一底层存储；改变元素类型须同时核位宽和单位。

<a id="detail-5"></a>

用两种 stride 的视图写同一底层 buffer，对照 (1,2) 的偏移和实际改动的地址。

<a id="tile-view"></a>

## 如何把工作 tile 映到原张量

先将源 layout 与 tiler 分解为 tile 内坐标和外部 tile 坐标，local_tile 再选中工作 tile。不同 divide 变体给出的 mode 分组不同，后续 selector 必须与对应 rank 配套。

<a id="detail-7"></a>

一维长度 130 按 64 分块，最后一块只含两个有效坐标；thread 分区和视图构造都不会替最终 load/store 屏蔽另外 62 项。

<a id="size-span"></a>

## 分配按元素数、地址跨度还是字节

size 取逻辑 mode 的元素数，cosize 取 layout 像空间所需跨度。计算存储字节时还要带入元素位宽和格式的打包单位。

<a id="detail-9"></a>

shape=(2,3)、stride=(1,4) 时 size=6、cosize=10；按 BF16 裸元素覆盖完整跨度需 20 B。

<a id="tensor-rmem"></a>

## 什么时候创建线程私有的 fragment

按线程分区后的 shape、dtype 和访问布局建立 register fragment。它有自己的值，需显式 load/copy 才获得源张量数据。

<a id="detail-11"></a>

用 half 输入生成 FP32 累加 fragment 时保持每线程坐标对应关系，初始化再做 MMA。

<a id="layout-modes"></a>

## 如何区分变换后的 mode 与坐标

选择或切片保留指定 mode，group_modes 合并其嵌套结构；coalesce 仅按可合并 stride 压缩，composition 把前一映射的结果交给后一映射。用同一组坐标核变换前后 offset 与 rank。

<a id="detail-13"></a>

(2,3):(1,2) 可以合并成长度 6 的连续 mode；把第二个 stride 改为 4 后，同样的逻辑大小存在空洞。

<a id="kda-retiling"></a>

## 局部名称 A_tiled_copy 能证明它按 MMA 的 A 坐标排列吗

不能从变量名判断。cuLA 此版 SM100 的 KDA WIP 源在相同局部实现中让 A_tiled_copy、C_tiled_copy 通过 make_tiled_copy_B 对齐 B 的分片，D_tiled_copy 则取 make_tiled_copy_A；输出按 make_tiled_copy_C。要检查读到哪块数据，应从定义追到所选 tiled MMA、转置 atom、thread slice 和 partition_S/D。半尺寸路径把逻辑 K 从 128 分成 64 一半，寄存器分片由 16×8×16 的 warp MMA 组织。原位显示三组不同命名的 copy 也不能据此多算三次独立访存限制。这里是源码中的分工，不把 WIP 变体说成已验证的产线速度。

<a id="layout"></a>

## Python view 如何约束底层数据

按 Python 函数的实际 Tensor/layout、dtype、stride 和 A/B/C 角色核物理偏移。SM120 的多 tile 该示例中，recast 视图必须跟随动态循环当前 buffer。首 tile 成功仍要测后续 tile 和输出 state。

<a id="detail-16"></a>

## 形状和 stride 怎样匹配

CuTe 的布局由坐标域和该坐标的位移组成。shape=(2,3)、stride=(1,4) 时，坐标 (1,2) 对应偏移 9；六个逻辑元素之间有空洞。显式 stride 的嵌套结构必须与 shape 一致。把形状 ((2,2),3) 与 stride=(1,4) 直接配对会在构建前被拒。未传 stride 的路径由 shape 构建标准紧凑布局。

<a id="detail-17"></a>

| 调用函数 | 局部表达式 | 随后的用途 |
| --- | --- | --- |
| GemmGatedMixin.epi_visit_subtile | `cute.make_layout(2)` | `cute.flat_divide(tRS_rD, cute.make_layout(2))` |
| Sm103BlockScaledPersistentDenseGemmKernel.make_desc_and_call_mma | `cute.make_layout(1, stride=0)` | `a_tensor = cute.make_tensor(a_desc, view_layout)` |
| MatrixInverse64x64.load_row_mat8x8 | `cute.make_layout(8)` | `cute.make_rmem_tensor(cute.make_layout(8), mat.element_type)` |

<a id="detail-18"></a>

## 寄存器片段继承了什么，又需要单独初始化什么

调用以 Numeric dtype 和已有 layout/shape 创建当前线程的 rmem tensor；给 shape 时先构建布局，不会从同形状源拷贝数据。例如 make_rmem_tensor((4,),Float32) 提供 4 个 FP32 位置，规约前仍需显式写初值。布尔 dtype 的底层分配为 i8。编译后每线程占用量仍须看实际资源报告。

<a id="detail-19"></a>

| 调用函数 | 局部表达式 | 随后的用途 |
| --- | --- | --- |
| scalar_to_ssa | `cute.make_rmem_tensor(1, dtype)` | `vec[0] = a` |
| relu2_16 | `cute.make_rmem_tensor((16,), Float32)` | `out[i] = v * v` |

<a id="detail-20"></a>

## 如何保留轴并交换其顺序

对三元组 (M,N,K)，select(..., mode=[2,0]) 得 (K,M)；[3] 超过 rank=3 的末轴而被拒。tuple 分支直接按给定下标取元素；Layout/ComposedLayout 分支交给对应 IR 操作。后续 tile 和坐标也应按新顺序配对。

<a id="detail-21"></a>

| 调用函数 | 局部表达式 | 随后的用途 |
| --- | --- | --- |
| GatedDeltaNetChunkedKernel.tma_qkv_warp | `cute.select(self.mma_tiler_qk, mode=[0, 2])` | `gK = cute.flat_divide(mK, qk_tile)` |
| dKGemmKernel.__call__ | `cute.select(dS.layout, [2, 1, 0])` | `cute.make_tensor(dS.iterator, cute.select(dS.layout, [2, 1, 0]))` |
| bmm | `cute.select(a.layout, mode=[1, 2, 0])` | `cute.make_tensor(a.iterator, cute.select(a.layout, mode=[1, 2, 0]))` |

<a id="quack-epilogue-compose"></a>

## 怎样把 bias、行/列向量与统计量组合进同一次 epilogue

各 epi op 描述实际输入/输出、广播维度、所需 shared/寄存器、是否需要额外 store 或 reduction。组合器按确定顺序构造 Params 和上下文，资源费用在同一 tile 汇总。向量广播的方向不能由相同长度猜测；选择实际元素类型、最终写回及是否发生激活/量化。

<a id="predicates"></a>

## 具名实现的准入与分支

在 [按操作名查准入与选择条件](E70002-predicates.tsv) 中先匹配 operation，再在该实现分支代入 condition。“满足时拒绝”列出触发异常的表达式；“入口要求”需为真；“真 / 假的类型”的 outcome 依次给两种选择。谓词中的变量沿用所列接口或特化的参数名。同名函数的外层分支条件仍需同时满足，这些记录描述静态接口。

## 相关条目

[CuTe 逻辑坐标与地址跨度](../cute-cpp/E60002-tensor-layout-span-and-stride.md) · [布局组合、乘积与逻辑除法](../cute-cpp/E60019-layout-composition-and-logical-division.md)
