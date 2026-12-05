# E60001　例 89 的 SFA、SFB 地址与容量

CUTLASS 例 89 的 SM103 K-major、VS16、M128/N256/K64/L1 实例中，SFA 跨 512 个 UE4M3 元素，SFB 跨 1,024 个。第 r 行、第 k 项的物理偏移为 512*(r//128)+16*(r%8)+128*((r//8)%4)+4*((r%128)//32)+k//16。K64 只有四个逻辑 scale 组，每组 16 个 k 对同一物理值广播。行、k、batch 或 atom shape 变更后须重算整个布局。

适用条件为 CuTe C++，SM103，CUTLASS e8ecfad7；VS16，M128 N256 K64 L1，主机布局结果。

[枚举两侧物理偏移](../../examples/layout/scale_layout.py)

<a id="contract"></a>

## 输入和验证

A(0,0)=A(0,15)=0，A(0,16)=1，A(1,0)=16。scale 用 cosize 分配，直接按稠密 (r,k) 写会多分配且读错。把 K32 的浮点尺度改为两个相邻 K16 分组时，两个新位置须编码成该格式能表示的实际值；在例 89 所用 CUTLASS 的饱和转换中，2⁻⁹ 往返仍为 2⁻⁹，2⁻¹² 下溢到 0，2⁹ 饱和到 448。即使 offset 正确，未按实际 scale 编码重算仍会给错点积。

<a id="example-89"></a>

## 选定实现与输入类型

NVIDIA CUTLASS 例89（`e8ecfad7`）用 E2M1 输入。A 在矩阵合同中为 row-major，B 为 column-major；在 kernel 的坐标中依次写成 `(M,K,L)`、`(N,K,L)`，两者沿 K 连续。对齐各 32 个 FP4 元素，即 16 B。这个配置用 UE4M3 scale，每 16 个 K 元素共用一个值，FP32 累加，C、D 为 BF16。这一修订的 1SM/2SM 主循环 tile 分别为 `(128,256,768)`、`(256,256,768)`。cluster 类型为 `Shape<int,int,_1>`，前两轴在运行时给定，Z 固定为 1；preferred 与 fallback 默认均为 (2,1,1)，各自可从命令行覆盖并传给 hw_info。单次 Ultra MMA 的 K 是 96，问题的 K 由调用者提供。

CUTLASS 59b61c60 的同名例使用 128×128×768 的 tile 和编译期固定的 2×4×1 cluster。其默认值同为 E2M1、UE4M3/VS16、FP32 累加和 BF16 写回。若要比较两个版本的 CTA 数与 scale，须把旧版的固定几何与 e8ecfad7 的 1SM/2SM 以及运行时 preferred/fallback 分开。

两种 tile 的 AB / SF 环为 4 / 7 与 6 / 7，事务字节按 atom 涵盖的 CTA 数计算。[两次整除与 barrier 计数](E60008-pipeline-storage-and-wait.md#stages)

<a id="detail-3"></a>

模板的层级会改变哪些 tile 可用。例如 `N=64` 符合底层 Ultra atom 的 N 粒度，例 89 使用的 collective 只收 CTA N 为 128、192、256。实际运行例 89 还要通过工具链和设备检查，程序会核 CC 是否恰为 10.3，随后核 `can_implement`、执行并与 host GEMM 的输出比较。启用引用实现后还需看到原程序的验证结果，单看退出码可能只经过设备门禁。此页的实证范围是主机布局与离线构建。

<a id="scale-layout"></a>

## 用三个坐标验 scale 的地址

给一个人工问题 `M=128,N=256,K=64,L=1`。SFA 有 128 行，SFB 有 256 行，每行只有 4 个 scale。每个 scale 在 16 个逻辑 K 坐标上广播；行之间还有交错。例 89 分别用 `tile_atom_to_shape_SFA` 与 `tile_atom_to_shape_SFB` 把相同的问题形状映到各自布局。

<a id="detail-5"></a>

在 `examples/layout` 运行 `python3 scale_layout.py`。程序按行分解和 k//16 枚举所有偏移，得到 SFA 0–511、SFB 0–1023。这是本例的物理元素数，每个 UE4M3 元素占 1 B。第一行的下一个分组偏移为 1，相邻一行第一个分组的偏移为 16。程序只执行主机代码。

<a id="scale-padding"></a>

## K=80 只有五组 scale，为什么和 K=128 占同样空间？

固定例 89 的 `Sm103BlockScaledConfig<16>`，M=128、N=256、L=2。每个 UE4M3 scale 占 1 B，沿 K 广播 16 个位置。一个 128 行 × 64 K 的原子占 512 B，K 跨入第二个原子时分配整块。下表的物理容量是例 89 实际采用的 `size(filter_zeros(layout))` 按每 batch 折算，在这些形状下也等于每 batch 的 cosize。

| 逻辑 K | 每行有效组 | 每 batch 有效 SFA / SFB 个数 | 每 batch 物理 SFA / SFB，亦即下批首字节 |
| ---: | ---: | ---: | ---: |
| 64 | 4 | 512 / 1,024 | 512 / 1,024 B |
| 80 | 5 | 640 / 1,280 | 1,024 / 2,048 B |
| 128 | 8 | 1,024 / 2,048 | 1,024 / 2,048 B |

K=80 时两批合计分配 2,048 / 4,096 B。以各侧首字节为 0，A(行0,k64,批0)=512，B(行128,k0,批0)=1,024、B(行128,k64,批0)=1,536。换 K 时可令 G=ceil(K/64)，把第 `row//128` 个行块、第 `k//64` 个 K 块的基址写作 `512*(G*(row//128)+k//64)`，块内仍用上面的 128 行交错和 `(k%64)//16`。按各侧 batch stride 再移到相应批。原生 CuTe 头在 host 上可以算出这些地址，完整 GEMM 的 K 对齐、设备门槛与 can_implement 另行检查。[可改 K、批次的主机小例](../../examples/layout/README.md#run) · [SM103 scale layout](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/detail/sm103_blockscaled_layout.hpp#L48-L111)

<a id="epilogue"></a>

## 接历史接口时，C 的系数设多少

例 89 的 epilogue 在输出转换前计算 `alpha × dot + beta × C`，命令行默认 `--alpha=1 --beta=0`。历史 CUDA 在有 C 时使用系数 1。用相同、可精确表示的人工输入，若 dot=28，默认例 89 得 28；`--alpha=0.5 --beta=0` 得 14；C 每项为 1 时，`--alpha=0.5 --beta=1` 才得到 15。传入 C 时应保留原输入的值；若历史调用将 C/D 别名，做对照时先保存旧 D 供计算参考，例 89 自带的测试使用独立 C 和 D。默认 host reference 只核本次选择的 alpha/beta 和输入。该例的 CLI 自行生成矩阵，复现人工三值要传入对应的矩阵和 scale。两份输出均在最终 BF16 回写后核全矩阵。
<a id="atom-selection"></a>

## atom 通过后哪一层仍可拒绝

1CTA Ultra atom M=128，双 CTA 可取 128/256。atom 的 N=16..256 且为 16 的倍数，builder 的 N 必须为 64 的倍数，collective 具体只接受 128/192/256。N=64 因而可过前两层而进不了该 collective。39 个固定 TEST 的真实参数、schedule 和 runner 可逐个核对，测试名称与实际模板值冲突时读后者。

<a id="layout-and-partition"></a>

## 分配用了多少存储，哪些 lane 实际拷贝

shape 给逻辑坐标域，stride 将坐标映入存储。给 (3,4) 视图加行 padding，size 与 cosize 会分离。取 TiledCopy 的 thread/value 分区后，同时检查源、目的空间与对齐，最后一 tile 用逻辑坐标作谓词；破坏地址对齐时需要改 atom 或存储排布。

<a id="pipeline"></a>

## 一个 stage 何时才可以复用

在实际 collective 核 producer acquire、TMA 的 barrier 到达、consumer wait/release 与 phase 递进。送出异步操作后，先按其 completion 等待，再重用原 stage。grouped 例 90 在每组传入 A/B/C/D/SFA/SFB 和 stride；host 不可见各组 shape 时，调用方仍须逐组核对。

<a id="host-shape-and-vector"></a>

## 普通矩阵能检查形状时，分组矩阵为什么仍可能漏掉坏的 K

普通 SM103 mainloop 把 A 的 (M,K,L) 与 B 的 (N,K,L) 分别按元素对齐检查。指针数组路径只有取得 host_problem_shapes 才逐组检查几何。我们用固定 CUTLASS 头与 nvcc 13.1.115 编译并在宿主调用实际谓词。保持 M=N=128，固定 E2M1/UE8M0、VS32，普通路径对 K=768、769 分别返回 true、false；两个形状同组且主机数组可见时返回 false；移除主机数组后该 mainloop 返回 true。上线前把逐组形状、真实基址与 stride 带回完整 adapter 和数值测试。

<a id="detail-11"></a>

VS32 在底层 Ultra atom 的 static_assert 就被拒绝。上层 can_implement 虽写着运行时 VS32 要求两侧 E2M1、scale 为 UE8M0，这个构建到不了该分支。32 是 scale vector 的长度；实验显式选 1SM。

<a id="detail-12"></a>

## SM90 的 FP8 临时累加怎样按 interval 合入输出

GmmaFP8Accumulation 保存临时累加器以及 mma_count 等状态。达到 promotion interval 后等相应 warpgroup MMA 完成，将 temp 加入较宽的长期累加器，或作 temp×scale、temp×scale(i)、temp×scaleA(i)×scaleB(i) 后累加并开始下一段。__shfl_sync 是单 warp 操作，多个 warp 需各自满足相同参与条件。原文“约 16 位内部精度”“误差线性增长”未由该包装保证，具体误差依输入和累加顺序。

<a id="detail-13"></a>

## SM100 硬件 block scale 怎样并入同一个 transaction

ElementPairA/B 分别承载数据与 scale 类型，分别准备 A/B/SFA/SFB 的 TMA 描述。SFVecSize 是一份 scale 覆盖的数据元素数，该示例 MXFP8 取 32。scale 从 shared 经相应 UTCCP 进入 TMEM，由 block-scaled MMA 消费。mainloop 例中 transaction bytes=AB 字节+SF 字节，数据与 scale 均须完成。IsOverlappingAccum 启用重叠时仍需等到相应列可复用。

<a id="detail-14"></a>

## 软件 blockwise 的 SFA、SFB 是否一定选择相同载入办法

SM90 的 ScaleGranularityK 与 MMA K 之比决定 promotion interval。以 M/N 上每 tile scale 数、阈值和各自布局/对齐条件分别选择 TMA 或 cp.async；存在一方可 TMA、另一方走普通异步 copy 的情况。每 M/N 块只有一个 scale 时可用标量积；单轴多值时按该轴取向量，两轴均多值时用相应 A/B 向量。按所选重载核是否已把对侧标量乘入。

<a id="detail-15"></a>

## SM90 mixed-input 有一侧需要 scale 或 zero 时如何进寄存器

该 RmemA GMMA 特化要求 A/B 中恰有一侧为包含可选 scale/zero 的 tuple。窄输入要进入寄存器做转换，另一操作数留 SMEM。需转换的是原 B 时，SwapAB 相应交换 dtype、stride 等，使寄存器输入落入内部 A 槽；不能只交换用户的两根数据指针。

<a id="detail-16"></a>

## SM120 的 unpacksmem 类型改变数值范围吗

float_e2m1_unpacksmem_t 等标记与相应窄数值格式配对，影响的是共享中承载/展开和 TMA internal element 的选择。动态 6-bit 联合可覆盖 e2m3/e3m2，4-bit 例为 e2m1；共享容量要用真实分配类型算。块缩放输出另属 epilogue，不可从输入类型推断输出 scale。

<a id="detail-17"></a>

## 数据块里的 scale 跟随哪一轴，MX 与 NVFP4 如何区分

MX 例 32 个元素共享一个 E8M0 指数 scale，NVFP4 每 16 个 E2M1 值配一个 E4M3 局部 scale，还可能有张量级 scale。DeepGEMM 的软件细粒度例是激活每行沿 K 的 1×128、权重每 128×128，不能直接换成向量长度 16/32 的硬件布局。先核 A/B 的 scale 地址、分组、dtype，再核所选 atom。新增 scale 流有字节和同步成本。H800 1,550 TFLOP/s 是旧来源的特定 FP8 峰值，原位没有输入和计时包。

<a id="detail-18"></a>

## K=128 的软件 promotion 会自动保证 0.1% 误差吗

Hopper FP8 例取 WGMMA K=32，每 4 次做一次较宽的局部合入，先等 MMA 组完成，再乘尺度并加入长期 FP32 累加器。压制小量损失的程度随输入分布和消去误差而变，Nc=128 无法单独证明最大相对误差 0.1%。Blackwell 原生 block scale 可把四个 UE8M0 字节打包为 u32，走 TMEM 与相应 MMA，不能因此省略对数据/scale 的布局核验。旧 DeepGEMM 给 H800 约 90%、约 300 行内核、SM90 NT 和按形状 JIT；比例分母、首次编译和暖执行分别保留。

<a id="detail-19"></a>

## NVFP4 的 128 B 对齐说明 tile 的哪项条件

E2M1 的每个值占 4 bit，一个字节装两值；原例各 16 个元素共用局部 scale。TMA 描述、基址及外维 stride、swizzle atom 和子缓冲起点都是不同对齐条件。旧实现的 128 B 布局不等同于所有 TMA 的地址下限。两个权重/激活 scale 的编码和量化舍入要按源格式核验，未绑定 scale 不能用普通 FP4 代替。B200 竞赛例所称距 cuBLAS 1% 内仅是作者排名描述。

<a id="detail-20"></a>

## 动态 F8/F6/F4 的 descriptor 字段是否改变预分配的元素宽度

E4M3/E5M2、E2M3/E3M2、E2M1 的编码范围与 NaN/Inf 特性各异。动态选择只在所选 atom 支持的载体和组合内生效，预分配 TMA/shared/TMEM 的表示仍须兼容。dense 非块缩放 .kind::f8f6f4 示例 K=32，并按 byte-sized 槽消费；专用块缩放 FP4 可用另一 packing。CUTLASS 将数值类型、copy/TMA 载体和指令 descriptor 分开，编译期代理类型不自行选择运行时格式。

<a id="detail-21"></a>

## FP8 输入与 FP16 accumulator 各自在哪里损失精度

输入 quantization 的 clip/rounding 无法靠扩大累加器追回。低精度长期求和还会舍弃小增量或溢出。周期 promotion 将局部 K 段的 temp 提到宽 accumulator，再清空或令下一 MMA 覆盖；末段不足间隔时也要合入。若正负抵消或 dynamic range 大，单凭 K 小不能证明安全。FP8 E4M3/E5M2 的范围、局部 scale 和 reference 的累加精度需一起注明。

<a id="detail-22"></a>

## 把 FP16 累加每四项提升一次，能保证 K=4096 时误差 0.4% 吗

逐次 round-to-nearest 的 CPU 对照给两组 4096 个可精确表示的输入。全 1 时真实和 4096，逐加 FP16 得 2048，分 4/128 段后用 FP32 合并均得 4096。重复 (2048,1,−2048) 共 1365 组后补 1，真实和 1366，逐加 FP16 得 1，分 4 得 1024，分 128 得 893，FP32 得 1366。误差取决于舍入、顺序与抵消。标准向前误差界涉及 Σ|x_i| 与 γ_n=n·u/(1−n·u) 的适用域，不能用 |Σx_i| 在所有情况下代替。旧 FP32 的算例 4096×2^-23×4096=2 而非 0.002。Kahan 的补偿需要额外算术与状态，不能在一条 MMA 的内部插入。例如 4096 个 1 的 FP32 串行和可精确为 4096，宽泛上界不是实测误差。这里的实验没有把 CPU 单次舍入模拟为 Hopper WGMMA 内部实现。

<a id="detail-23"></a>

## 只看 dtype_bits 和 K 的 promotion 伪码漏了哪些条件

WGMMA 的 ScaleOut::Zero 跳过旧 D，ScaleOut::One 才累加；重置不等同单独验证数值。SM100 的 block-scale 要再核该 opcode、scale 布局与向量形式。以 (2^dtype_bits)^2 当最大浮点乘积或以 30000 一刀切，会忽略实际指数域、反量化比例、抵消、乘积精度和输出容差。选择时应保留实际数据/极值、转换点、接受阈值与对照输出。

<a id="type-selections"></a>

## SM103 scale 布局由哪个配置生成

CUTLASS e8ecfad7 的 SM103 block-scaled mainloop builder 用 `detail::Sm103BlockScaledConfig<SFVectorSize>` 确定 scale 分组。例 89 在为 SFA/SFB 分配空间前，分别调用 `tile_atom_to_shape_SFA(problem_shape)` 与 `tile_atom_to_shape_SFB(problem_shape)`，把同一问题的 M/K/L 与 N/K/L 映到各自的物理布局。

## 相关条目

[MXFP4 GEMM 的解包、缩放与写回](../cuda-cpp/E50001-mxfp4-gemm-writeback.md) · [CuTe DSL blockscaled GEMM 的独立参考](../cute-dsl/E70001-blockscaled-gemm-reference.md) · [tcgen05 block-scaled MMA 的操作数和尺度](../ptx/E80001-blockscaled-mma-operands.md) · [B300 的硬件规格与适用条件 · tensor-core](../../hardware/nvidia/E10001-b300-hardware-specifications.md#tensor-core)
