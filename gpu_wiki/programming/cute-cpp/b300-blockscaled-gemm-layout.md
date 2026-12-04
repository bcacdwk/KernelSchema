# CuTe C++ · 为例 89 的两个操作数生成 scale 布局

<a id="example-89"></a>

## 选定实现与输入类型

NVIDIA CUTLASS 例 89（`e8ecfad75b44d1ad56264f5001d877e9e47fe080`）用 E2M1 输入。A 在矩阵合同中为 row-major，B 为 column-major；在 kernel 的坐标中依次写成 `(M,K,L)`、`(N,K,L)`，两者沿 K 连续。对齐各 32 个 FP4 元素，即 16 B。这个配置用 UE4M3 scale，每 16 个 K 元素共用一个值，FP32 累加，C、D 为 BF16。这一修订的 1SM/2SM 主循环 tile 分别为 `(128,256,768)`、`(256,256,768)`。cluster 类型为 `Shape<int,int,_1>`，前两轴在运行时给定，Z 固定为 1；preferred 与 fallback 默认均为 (2,1,1)，各自可从命令行覆盖并传给 hw_info。[tile 和动态 cluster](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L109-L112) · [两套默认值](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L224-L230) · [命令行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L255-L262) · [传入 launch 参数](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L426-L432) 。单次 Ultra MMA 的 K 是 96；问题的 K 由调用者提供。[例 89 的类型、对齐与 tile](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L84-L111) · [MMA traits 的 K 与 major](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_traits_sm100.hpp#L4658-L4665)

模板的层级会改变哪些 tile 可用。例如 `N=64` 符合底层 Ultra atom 的 N 粒度，例 89 使用的 collective 只收 CTA N 为 128、192、256。实际运行例 89 还要通过工具链和设备检查，程序会核 CC 是否恰为 10.3，随后核 `can_implement`、执行并与 host GEMM 的输出比较。启用引用实现后还需看到原程序的验证结果，单看退出码可能只经过设备门禁。此页的实证范围是主机布局与离线构建。[atom 门禁](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm100_umma.hpp#L1901-L1926) · [collective 门禁](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm103_blockscaled_mma_warpspecialized.hpp#L135-L146) · [host 校验](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L437-L468) · [设备检查](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L552-L571)

[规格与精度选型](../../hardware/nvidia/B300_hardware_datasheet.md#tensor-core)。原卡的精度/峰值列限定稀疏性及层级；例89只证该静态配置和构建。

| 原文、实作或模型怎样限定这个判断 | 回源 |
|---|---|
| <a id="source-nv-cpp-p23"></a>**旧修订 `59b61c60` 的固定配置。** 默认 A/B E2M1 配 UE4M3 scale、VS16，A row-major/B column-major 且连续 32 元素，C/D BF16，累加 float；tile 128×128×768、编译期固定 cluster 2×4×1。以旧版参数重建时用这个类型；前文新修订的两种 tile 和运行时 cluster 属于另一套实现。向 mainloop 分别给 A/B stride 和 SFA/SFB layout；can_implement、run、host blockscaled ref 是独立步骤。 默认配置是 NVF4 型 scale，不能把 example 89 名称直接当 MXFP4 VS32。VS32 测试依自身版本另验。 | [旧版类型、tile 和 cluster L84–111](https://github.com/NVIDIA/cutlass/blob/59b61c606fe7aa4d33e60d3e6352cbfde98361c3/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L84-L111) |
| <a id="source-cut-e8-p8-03"></a>VS16→block16→UTCOMMA.BLOCK16；VS32→block32→UTCOMMA；VS32 在双 CTA 得 UTCOMMA.2CTA。 nvcc/ptxas/nvdisasm 13.1.115，静态三个入口、sm_103f 与 103a 各自 0xa0。；显式形参传入 A/B descriptor、D、SFA/B 地址；没有设备初始化或执行 | [固定原来源](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm100_umma.hpp#L1921) |

<a id="scale-layout"></a>

## 用三个坐标验 scale 的地址

给一个人工问题 `M=128,N=256,K=64,L=1`。SFA 有 128 行，SFB 有 256 行，每行只有 4 个 scale。每个 scale 在 16 个逻辑 K 坐标上广播；行之间还有交错。例 89 分别用 `tile_atom_to_shape_SFA` 与 `tile_atom_to_shape_SFB` 把相同的问题形状映到各自布局。下面用同一 SM103 配置查询元素偏移，足以在分配缓冲区前发现把 B 当作 A、把 scale 当作普通行主序的两类错误。[例 89 构造两侧 layout](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L374-L391) · [SM103 的 shape 与 stride](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/detail/sm103_blockscaled_layout.hpp#L48-L112)

```cpp
#include <cute/tensor.hpp>
#include <cutlass/detail/sm103_blockscaled_layout.hpp>
#include <cassert>
#include <cstdio>

int main() {
  using Config = cutlass::detail::Sm103BlockScaledConfig<16>;
  auto problem = cute::make_shape(128, 256, 64, 1);
  auto a = Config::tile_atom_to_shape_SFA(problem);
  auto b = Config::tile_atom_to_shape_SFB(problem);
  assert(a(0, 0, 0) == a(0, 15, 0));
  assert(a(0, 16, 0) == 1 && a(1, 0, 0) == 16);
  std::printf("SFA %d, SFB %d\n", int(cute::cosize(a)), int(cute::cosize(b)));
}
```

把上例存为 `scale.cu`，令 `CUTLASS46` 指向上述提交的源码目录。用 `nvcc -std=c++17 -I"$CUTLASS46/include" scale.cu -o scale` 编译并运行 `./scale`，输出 `SFA 512, SFB 1024`。这是本例的物理元素数，每个 UE4M3 元素占 1 B。第一行的下一个分组偏移为 1，相邻一行第一个分组的偏移为 16。程序只执行主机代码。

接原 L20D 算子时，要把每个 FP32 的 K32 scale 拆成两份 K16 scale，按例 89 布局放在两个逻辑组的对应地址，还要检查转换后的数值。用此版 `cutlass::float_ue4m3_t` 在主机将合成的二次幂往返转换，2⁻⁹ 可精确回读，2⁻¹² 回读 0，2⁹ 回读 448。后一种值即使排对位置，也会改变乘积。比较两种实现时，从各自实际编码的输入重算参考，并单独报告转换误差。[L20D 参考算式](../cuda-cpp/b300-mxfp4-gemm.md#reference-check) · [例 89 生成 PTX](../ptx/b300-blockscaled-mma.md#build-target) · [CUTLASS 文件许可](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/LICENSE.txt)

[Blockwise GEMM · scale 的 M/N/K 粒度与转置](blockwise-scale-granularity.md)。

<a id="historical-nvfp4-correction"></a> **旧 NVFP4 页的两条通用说法不能直接照用。** “所有 TMA 输入必须 128 B 对齐”和“NVFP4 scale 全部先转 UE8M0”均不能由 NVFP4 名称推出。固定例 89 的输入可使用 UE4M3/16，要求的 16 B 对齐要从实际参数确认；另一条历史路径的输入是按 K32 分组的 FP32 scale。要迁移，先看实际消费者的 scale dtype/vector、layout、字节对齐与最终 epilogue。[原 CUDA 数据合同](../cuda-cpp/b300-mxfp4-gemm.md#input-contract) · [例 89 的数值与对齐](b300-blockscaled-gemm-layout.md#example-89)。

<a id="epilogue"></a>

## 接旧接口时，C 的系数设多少

例 89 的 epilogue 在输出转换前计算 `alpha × dot + beta × C`，命令行默认 `--alpha=1 --beta=0`。历史 CUDA 在有 C 时使用系数 1。用相同、可精确表示的人工输入，若 dot=28，默认例 89 得 28；`--alpha=0.5 --beta=0` 得 14；C 每项为 1 时，`--alpha=0.5 --beta=1` 才得到 15。传入 C 时应保留原输入的值；若历史调用将 C/D 别名，做对照时先保存旧 D 供计算参考，例 89 自带的测试使用独立 C 和 D。默认 host reference 只核本次选择的 alpha/beta 和输入。该例的 CLI 自行生成矩阵，复现人工三值要传入对应的矩阵和 scale。两份输出均在最终 BF16 回写后核全矩阵。[三次整 D 参考](../cuda-cpp/b300-mxfp4-gemm.md#epilogue-oracle) · [例 89 的 CLI 默认值](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L229-L255) · [传给 kernel 的参数](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L411-L428) · [host reference](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L449-L466)

[按编程问题回目录](../../README.md#by-problem)

<a id="atom-selection"></a>

## atom 通过后哪一层仍可拒绝

1CTA Ultra atom M=128，双 CTA 可取 128/256。atom 的 N=16..256 且为 16 的倍数，builder 的 N 必须为 64 的倍数，collective 具体只接受 128/192/256。N=64 因而可过前两层而进不了该 collective。39 个固定 TEST 的真实参数、schedule 和 runner 可逐个核对，测试名称与实际模板值冲突时读后者。

| 原文、实作或模型怎样限定这个判断 | 回源 |
|---|---|
| <a id="source-cut-e8-p8-01"></a>Ultra 1CTA 的底层 atom 仅 M=128；N 在 16..256 且为 16 的倍数。VS32 的该 static_assert 只检查 a_type 与 sf_type。 具体实例 E2M1,E2M1,F32,UE8M0；B 与 descriptor 仍由调用约束。；静态模板与本轮 cubin | [固定原来源](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm100_umma.hpp#L1906) |
| <a id="source-cut-e8-p8-02"></a>2CTA Ultra atom 可取 M128 或 M256，N 同一范围；traits 将单次 MMA 的 K 固定 96。 本轮 group2 M256N128，VS32，SS；group1 M128N128。；K96 特征与 H1 kind::mxf4 区分 | [固定原来源](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm100_umma.hpp#L1975) |

[从 39 个测试区分实际 tile、VS16/32 与执行状态](selecting-a-collective.md#test-name)。

[TMEM 地址、16b 打包与数据寄存器数量](tmem-transfer-width.md#register-count)。

[从 39 个测试区分实际 tile、VS16/32 与执行状态](selecting-a-collective.md#test-name)。

<a id="layout-and-partition"></a>

## 分配用了多少存储，哪些 lane 实际拷贝

shape 给逻辑坐标域，stride 将坐标映入存储。给 (3,4) 视图加行 padding，size 与 cosize 会分离。取 TiledCopy 的 thread/value 分区后，同时检查源、目的空间与对齐，最后一 tile 用逻辑坐标作谓词；破坏地址对齐时需要改 atom 或存储排布。

<a id="pipeline"></a>

## 一个 stage 何时才可以复用

在实际 collective 核 producer acquire、TMA 的 barrier 到达、consumer wait/release 与 phase 递进。送出异步操作后，先按其 completion 等待，再重用原 stage。grouped 例 90 在每组传入 A/B/C/D/SFA/SFB 和 stride；host 不可见各组 shape 时，调用方仍须逐组核对。

<a id="versioned-sources"></a>

## 如何选定手册、生成头和实际实例

同一 CUTLASS 手册内容在多处父锁出现时，按原 blob、表头和实例行选取一次。历史 Doxygen 头若与本版源码 token 不同，保留旧版自己的行锚；同名文件只能用来搜索。源内 static_assert 是约束，TEST 是定义，成功 cubin 与真机输出另列。

[例 89，定版源行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L84)

[返回 GPU Wiki 目录](../../README.md#by-problem)

[以数据表示选对齐和布局](blackwell-gemm-layout-support.md) · [按相同表示与 1SM/2SM 选择已配对的 tile](blackwell-mainloop-tiles.md)。

[旧 RowMajor/ColumnMajor 到 CuTe 的主轴转换](layout-and-architecture-compatibility.md#major) · [按 TensorOp 选取 shared 布局](shared-layout-for-tensor-operands.md)。

<a id="host-shape-and-vector"></a>

### 普通矩阵能检查形状时，分组矩阵为什么仍可能漏掉坏的 K？

普通 SM103 mainloop 把 A 的 (M,K,L) 与 B 的 (N,K,L) 分别按元素对齐检查。指针数组路径只有取得 host_problem_shapes 才逐组检查几何。我们用固定 CUTLASS 头与 nvcc 13.1.115 编译并在宿主调用实际谓词。保持 M=N=128，固定 E2M1/UE8M0、VS32，普通路径对 K=768、769 分别返回 true、false；两个形状同组且主机数组可见时返回 false；移除主机数组后该 mainloop 返回 true。上线前把逐组形状、真实基址与 stride 带回完整 adapter 和数值测试。[普通矩阵的谓词](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm103_blockscaled_mma_warpspecialized.hpp#L512-L542) · [指针数组的逐组条件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm103_blockscaled_mma_array_warpspecialized.hpp#L624-L659)。

同一工具链下，把两侧 A/B 改成 type_erased_dynamic_float4_t，VS16 可实例化并重现上述四个结果。VS32 在底层 Ultra atom 的 static_assert 就被拒绝。上层 can_implement 虽写着运行时 VS32 要求两侧 E2M1、scale 为 UE8M0，这个构建到不了该分支。32 是 scale vector 的长度；实验显式选 1SM。[实例化时先执行的 atom 断言](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/mma_sm100_umma.hpp#L1901-L1916)。

<a id="old-condition-07186ebc510e"></a>

### SM90 的 FP8 临时累加怎样按 interval 合入输出？

GmmaFP8Accumulation 保存临时累加器以及 mma_count 等状态。达到 promotion interval 后等相应 warpgroup MMA 完成，将 temp 加入较宽的长期累加器，或作 temp×scale、temp×scale(i)、temp×scaleA(i)×scaleB(i) 后累加并开始下一段。__shfl_sync 是单 warp 操作，多个 warp 需各自满足相同参与条件。原文“约 16 位内部精度”“误差线性增长”未由该包装保证，具体误差依输入和累加顺序。

[教程原段 3–78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-quantization-block-scaled.md?plain=1#L3-L78) · [固定实现中的 promote_if_needed](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp#L507-L514)

<a id="old-condition-933f7ec4250b"></a>

### SM100 硬件 block scale 怎样并入同一个 transaction？

ElementPairA/B 分别承载数据与 scale 类型，分别准备 A/B/SFA/SFB 的 TMA 描述。SFVecSize 是一份 scale 覆盖的数据元素数，旧例 MXFP8 取 32。scale 从 shared 经相应 UTCCP 进入 TMEM，由 block-scaled MMA 消费。mainloop 例中 transaction bytes=AB 字节+SF 字节，数据与 scale 均须完成。IsOverlappingAccum 启用重叠时仍需等到相应列可复用。

[教程原段 86–172](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-quantization-block-scaled.md?plain=1#L86-L172) · [固定实现中的 SFTransactionBytes](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm100_blockscaled_mma_warpspecialized.hpp#L289-L296)

<a id="old-condition-5999e21cdd0d"></a>

### 软件 blockwise 的 SFA、SFB 是否一定选择相同载入办法？

SM90 的 ScaleGranularityK 与 MMA K 之比决定 promotion interval。以 M/N 上每 tile scale 数、阈值和各自布局/对齐条件分别选择 TMA 或 cp.async；存在一方可 TMA、另一方走普通异步 copy 的情况。每 M/N 块只有一个 scale 时可用标量积；单轴多值时按该轴取向量，两轴均多值时用相应 A/B 向量。按所选重载核是否已把对侧标量乘入。

[教程原段 181–224](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-quantization-block-scaled.md?plain=1#L181-L224) · [固定实现中的 IsTmaLoadSFA](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized_fp8_blockwise_scaling.hpp#L141-L148)

<a id="old-condition-037c477b5dd6"></a>

### SM90 mixed-input 有一侧需要 scale 或 zero 时如何进寄存器？

该 RmemA GMMA 特化要求 A/B 中恰有一侧为包含可选 scale/zero 的 tuple。窄输入要进入寄存器做转换，另一操作数留 SMEM。需转换的是原 B 时，SwapAB 相应交换 dtype、stride 等，使寄存器输入落入内部 A 槽；不能只交换用户的两根数据指针。

[教程原段 233–265](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-quantization-block-scaled.md?plain=1#L233-L265) · [固定实现中的 SwapAB](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp#L176-L183)

<a id="old-condition-90edf26dcb1c"></a>

### SM120 的 unpacksmem 类型改变数值范围吗？

float_e2m1_unpacksmem_t 等标记与相应窄数值格式配对，影响的是共享中承载/展开和 TMA internal element 的选择。动态 6-bit 联合可覆盖 e2m3/e3m2，4-bit 例为 e2m1；共享容量要用真实分配类型算。块缩放输出另属 epilogue，不可从输入类型推断输出 scale。

[教程原段 322–385](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-quantization-block-scaled.md?plain=1#L322-L385) · [固定实现中的 TmaInternalElementA](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm120_blockscaled_mma_tma.hpp#L228-L235)

<a id="arch-case-b7345832ad7a"></a>

### 数据块里的 scale 跟随哪一轴，MX 与 NVFP4 如何区分？

MX 例 32 个元素共享一个 E8M0 指数 scale，NVFP4 每 16 个 E2M1 值配一个 E4M3 局部 scale，还可能有张量级 scale。DeepGEMM 的软件细粒度例是激活每行沿 K 的 1×128、权重每 128×128，不能直接换成向量长度 16/32 的硬件布局。先核 A/B 的 scale 地址、分组、dtype，再核所选 atom。新增 scale 流有字节和同步成本。H800 1,550 TFLOP/s 是旧来源的特定 FP8 峰值，原位没有输入和计时包。

[旧章 block-scaled-mma L11–41](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/block-scaled-mma.md?plain=1#L11-L41) · [旧章 fp8-block-scale-gemm L5–94](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/fp8-block-scale-gemm.md?plain=1#L5-L94) · [旧章 fine-grained-quantization L5–207](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/fine-grained-quantization.md?plain=1#L5-L207) · [固定源码 sm100_blockscaled_mma_warpspecialized.hpp L119](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm100_blockscaled_mma_warpspecialized.hpp#L119-L127)

<a id="arch-case-8454d5d561fc"></a>

### K=128 的软件 promotion 会自动保证 0.1% 误差吗？

Hopper FP8 例取 WGMMA K=32，每 4 次做一次较宽的局部合入，先等 MMA 组完成，再乘尺度并加入长期 FP32 累加器。压制小量损失的程度随输入分布和消去误差而变，Nc=128 无法单独证明最大相对误差 0.1%。Blackwell 原生 block scale 可把四个 UE8M0 字节打包为 u32，走 TMEM 与相应 MMA，不能因此省略对数据/scale 的布局核验。旧 DeepGEMM 给 H800 约 90%、约 300 行内核、SM90 NT 和按形状 JIT；比例分母、首次编译和暖执行分别保留。

[旧章 deepgemm L5–157](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/deepgemm.md?plain=1#L5-L157) · [旧章 fine-grained-quantization L82–226](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/fine-grained-quantization.md?plain=1#L82-L226) · [固定源码 sm90_fp8_gemm_1d2d.cuh L59](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh#L59-L67)

<a id="arch-case-9b091873df78"></a>

### NVFP4 的 128 B 对齐说明 tile 的哪项条件？

E2M1 的每个值占 4 bit，一个字节装两值；原例各 16 个元素共用局部 scale。TMA 描述、基址及外维 stride、swizzle atom 和子缓冲起点都是不同对齐条件。旧实现的 128 B 布局不等同于所有 TMA 的地址下限。两个权重/激活 scale 的编码和量化舍入要按源格式核验，未绑定 scale 不能用普通 FP4 代替。B200 竞赛例所称距 cuBLAS 1% 内仅是旧作者排名描述。

[旧章 nvfp4-gemm L5–191](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/nvfp4-gemm.md?plain=1#L5-L191)

<a id="arch-case-722b07a23ae5"></a>

### 动态 F8/F6/F4 的 descriptor 字段是否改变预分配的元素宽度？

E4M3/E5M2、E2M3/E3M2、E2M1 的编码范围与 NaN/Inf 特性各异。动态选择只在所选 atom 支持的载体和组合内生效，预分配 TMA/shared/TMEM 的表示仍须兼容。dense 非块缩放 .kind::f8f6f4 示例 K=32，并按 byte-sized 槽消费；专用块缩放 FP4 可用另一 packing。CUTLASS 将数值类型、copy/TMA 载体和指令 descriptor 分开，编译期代理类型不自行选择运行时格式。

[旧章 blackwell-gemm-low-precision L3–126](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-gemm-low-precision.md?plain=1#L3-L126) · [固定源码 sm100_mma_warpspecialized.hpp L133](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp#L133-L141)

<a id="arch-case-f94bee12f4e9"></a>

### FP8 输入与 FP16 accumulator 各自在哪里损失精度？

输入 quantization 的 clip/rounding 无法靠扩大累加器追回。低精度长期求和还会舍弃小增量或溢出。周期 promotion 将局部 K 段的 temp 提到宽 accumulator，再清空或令下一 MMA 覆盖；末段不足间隔时也要合入。若正负抵消或 dynamic range 大，单凭 K 小不能证明安全。FP8 E4M3/E5M2 的范围、局部 scale 和 reference 的累加精度需一起注明。

[旧章 low-precision-accumulation-strategies L3–173](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/low-precision-accumulation-strategies.md?plain=1#L3-L173) · [固定源码 sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp L507](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp#L507-L515)

<a id="arch-case-f64083f12259"></a>

### scale-promotion 的 scale 应在何处进入？

普通 promote 只将 temp 合入长期和，scale-promote 则在合入时乘属于该 K 段和 M/N 块的 A、B 比例。per-tensor、per-channel、1×128 tile、128×128 block 与标准 microscale 的索引不同。硬件 block-scale MMA 消费分块数据及 scale；不能根据有这些输入就断定所有软件数值误差消失。原表 FP8×FP8→FP16 interval 4、INT4 2–4、FP4 4–8 是示意候选；未给幅值时无法保证其中任一组一定不溢出。

[旧章 low-precision-accumulation-strategies L92–276](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/low-precision-accumulation-strategies.md?plain=1#L92-L276) · [固定源码 sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp L507](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp#L507-L515)

<a id="arch-case-156b6e0e9341"></a>

### 把 FP16 累加每四项提升一次，能保证 K=4096 时误差 0.4% 吗？

逐次 round-to-nearest 的 CPU 对照给两组 4096 个可精确表示的输入。全 1 时真实和 4096，逐加 FP16 得 2048，分 4/128 段后用 FP32 合并均得 4096。重复 (2048,1,−2048) 共 1365 组后补 1，真实和 1366，逐加 FP16 得 1，分 4 得 1024，分 128 得 893，FP32 得 1366。误差取决于舍入、顺序与抵消。标准向前误差界涉及 Σ|x_i| 与 γ_n=n·u/(1−n·u) 的适用域，不能用 |Σx_i| 在所有情况下代替。旧 FP32 的算例 4096×2^-23×4096=2 而非 0.002。Kahan 的补偿需要额外算术与状态，不能在一条 MMA 的内部插入。 例如 4096 个 1 的 FP32 串行和可精确为 4096，宽泛上界不是实测误差。这里的实验没有把 CPU 单次舍入模拟为 Hopper WGMMA 内部实现。

[旧章 low-precision-accumulation-strategies L284–354](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/low-precision-accumulation-strategies.md?plain=1#L284-L354)

<a id="arch-case-e874365a6d8a"></a>

### 只看 dtype_bits 和 K 的 promotion 伪码漏了哪些条件？

WGMMA 的 ScaleOut::Zero 跳过旧 D，ScaleOut::One 才累加；重置不等同单独验证数值。SM100 的 block-scale 要再核该 opcode、scale 布局与向量形式。以 (2^dtype_bits)^2 当最大浮点乘积或以 30000 一刀切，会忽略实际指数域、反量化比例、抵消、乘积精度和输出容差。选择时应保留实际数据/极值、转换点、接受阈值与对照输出。

[旧章 low-precision-accumulation-strategies L363–448](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/low-precision-accumulation-strategies.md?plain=1#L363-L448) · [固定源码 sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp L507](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm90_mma_tma_gmma_ss_warpspecialized_fp8.hpp#L507-L515)
