# CuTe DSL · SM103 block-scaled GEMM 先检查哪些参数

<a id="input-contract"></a>

## 运行示例自带的参数检查

本页使用 CUTLASS v4.4.0 的独立 Python 示例（`c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb`）和 CuTe DSL 4.4.0 cu13 包。对 K-major 的 FP4 A/B，连续维需要凑齐 16 B，即 K 为 32 的倍数。示例支持 E8M0 搭配 32 个值一个 scale；其 E4M3 选项要求分组长 16。MMA tile 的 M 取 256 时需 cluster M 为偶数。BF16 且输出取 N-major 时，示例还会检查 N 方向 32 B 的对齐。门禁只检查传入的类型、布局和几何参数。[v4.4.0 源码第 2281–2399 行](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2281-L2399) · [连续维与 can_implement](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2445-L2542)

在 Python 3.12 环境安装 `python -m pip install 'nvidia-cutlass-dsl[cu13]==4.4.0'`，将工作目录切到上述定版仓的 `examples/python/CuTeDSL/blackwell`。下面只导入原示例并调用主机端谓词，输入均为人工选择。其四个结果应为 `True False False False`。[发行包](https://pypi.org/project/nvidia-cutlass-dsl/4.4.0/) · [公开示例的 BSD 文件头](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L1-L28)

```python
import cutlass
from sm103_dense_blockscaled_gemm_persistent import Sm103BlockScaledPersistentDenseGemmKernel as Gemm

def accepts(k=768, sf=cutlass.Float8E8M0FNU, tile_m=128):
    return Gemm.can_implement(cutlass.Float4E2M1FN, sf, 32, cutlass.BFloat16,
                              (tile_m, 128), (1, 1), 128, 128, k, 1,
                              "k", "k", "n", False)

print(accepts(), accepts(k=767), accepts(sf=cutlass.Float8E4M3FN), accepts(tile_m=256))
```

| 原文、实作或模型怎样限定这个判断 | 回源 |
|---|---|
| <a id="source-nv-dsl-p25"></a>MXF4 使用 E2M1、E8M0、scale vector 32；A[M,K,L] 与 B[N,K,L] 的 K 连续。tile M/N 各 128 或 256；M=256 的 cluster M 为偶数，M/N 为 2 的幂且各≤4、乘积≤16。实装 A/B 连续维 16 B、C 32 B。可执行参考以每侧数据乘 scale 后 einsum；有 --skip_ref_check 跳过开关。 本轮未构建或运行，公开源不证明任意尾 tile 或所有输入。在所用修订逐个核 can_implement、控制台参数、reference 及 scale layout。 | `#L48、#L136、#L2364、#L2405、#L2472、#L2848，tag v4.4.0` |
| <a id="source-run-build-p8-09"></a>CPU 实调同版 can_implement：禁止 E4M3/VS32，不对齐 K、M256 配奇数 cluster M、FP4 A 取 M-major 均返回 false。 五组编译均调用相同四个负控；正常 VS16/32 对应正控通过。只执行参数门禁；没有输入数据 | [固定原来源](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2472) |
| <a id="source-h1-case-p8-13"></a>scale 的逻辑参考 shape 为 (L,M或N,ceil(K/VS))；示例将物理 scale 转为 32×4 行、4 组 K 的块，并按 (3,4,1,5,2,0) 置换，参考结果独立 expand 后截到 K。 4.4.0 create_scale_factor_tensor；高层 API 在 __call__ 中按实际 A/B shape 给 scale pointer 重建 layout。测试用足量虚拟指针仅供编译；H1 scale 布局与该物理布局不可直接互换 | [固定原来源](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2734) |
| <a id="source-e01-nvf4-cutedsl"></a>mean_kernel_time_us 33.770667 us cutedsl NVFP4 4096³×1; scale Float8E4M3FN 16 elements; packed E2M1; FP32 output; same operands; alpha=1 beta=0; CUDA graph 5 warmups/20 samples, 3 repetitions; PASS &#124; 独立 NVFP4 测量；H1 case 0 MXFP4/UE8M0 树和性能另列 | [作者固定研究包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) 中 `runs/study-20261021T202311Z/analysis/precision_cutedsl_vs_cublaslt.csv` 第 6 行的 `mean_kernel_time_us` |

<a id="reference-inputs"></a>

## Python 参考读的是什么，c_tensor 写的是什么

示例先生成另存的 FP32 逻辑 `a_ref`、`b_ref`，再为 kernel 构建 A/B 类型的设备张量。逻辑 scale 的参考形状是 `(L,M或N,ceil(K/VS))`；`sfa_ref`、`sfb_ref` 沿 K 展开并裁去尾部。另一路按 128 行和四个 K 分组构成物理块，转换为给 MMA 的 scale 编码。默认参考独立计算 `sum_k((a_ref × sfa_ref) × (b_ref × sfb_ref))`；它从逻辑参考张量取值。kernel 的 `c_tensor` 是结果缓冲区，比较时将其回读为 FP32，BF16 的检查为 `atol=tolerance, rtol=1e-2`。改用有舍入或饱和的新编码时，应另从实际 payload 和 scale 解码重算一次，才可区分量化误差与 kernel 计算误差。[A/B 的参考与设备表示](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2702-L2715) · [scale 的双路径](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2735-L2815) · [实际调用和参考式](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2847-L2869)

这个接口计算缩放后的纯 A×Bᵀ。用人工点积 28，这个例子的算式给 28；历史接口还要求在 alpha=0.5 时输出 14，加上与旧 D 共用存储、初值为 1 的 C 后输出 15。移植后二者要保持同一数学合同，需在最终转 BF16 **之前**应用 alpha 和可选的旧 C。直接对已经转成 BF16 的中间结果再做 epilogue 可能引入额外舍入。CPU 人工题的三个精确整数检查选对了分支；一般输入还须在原容差下独立验证。[L20D 三次完整写回](../cuda-cpp/b300-mxfp4-gemm.md#epilogue-oracle) · [C++ 例 89 的 epilogue](../cute-cpp/b300-blockscaled-gemm-layout.md#epilogue)

<a id="compile-target"></a>

## 参数通过后，能生成哪个目标的指令

同一组人工描述符（M=N=128、K=768、L=1、VS32、cluster 1×1），在 4.4.0 cu13 以前端 `sm_103a` 编译，得到的 PTX ISA 9.1 有 `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::2X`，同一模块的首个 `UTCOMMA` 位于函数相对偏移 `0x2370`。本次保存的 PTX 第 779 行是组 1 的首个 `scale_vec::2X`，cubin SHA-256 为 `92620c7cb14259330327fe69289f4c53c8995cb3bebf2d12f9aa94627c423218`。改用 `sm_103` 或 `sm_103f` 仍可通过上述几何检查，但实例化 `SM103MmaMXF4Op` 会在发行包 `cutlass/cute/nvgpu/tcgen05/mma.py:321` 触发目标白名单检查，两个请求均在 cubin 生成前被拒。该检查属于这版 Python 前端。此处的成功止于虚拟描述符离线编译，尚缺该示例在目标设备的实际输出。示例源码文件头采用 BSD-3-Clause，4.4.0 wheel 的条款可在安装包的 `nvidia_cutlass_dsl-4.4.0.dist-info/licenses/LICENSE` 查看。[示例选择 VS32/VS16 atom](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L1829-L1846) · [同问题的 C++ 工具链结果](../ptx/b300-blockscaled-mma.md#build-target) · [4.4.0 发行元数据](https://pypi.org/pypi/nvidia-cutlass-dsl/4.4.0/json) · [4.4.0 包的许可条款](https://docs.nvidia.com/cutlass/4.4.0/media/docs/pythonDSL/license.html)

[按编程问题回目录](../../README.md#by-problem)

| 原文、实作或模型怎样限定这个判断 | 回源 |
|---|---|
| <a id="source-nv-cut440-p24"></a>2026-02-26 的公告称 CuTe DSL 以 CTK 13.1 支持 GB300；同节链接 SM103 batched 3xFP4 blockscaled GEMM。源码自身写 Blackwell SM103 并有 MXF4 格式/参考路径。 保留发布项原产品名；B300 与 GB300 共享 CC 10.3，不能把发布说明当 B300 case 0 原机结果。 | [固定原来源](https://github.com/NVIDIA/cutlass/releases/tag/v4.4.0) |
| <a id="source-run-build-p8-08"></a>同一 M128 VS32 输入在三个请求目标均先通过 can_implement；随后 4.4.0 的 SM103MmaMXF4Op 对 103f 与 generic 103 抛 OpError。 当前发行包给出的 arch 白名单包含 sm_100a 与 sm_103a，已在 103a 得到同一次编译的 PTX 与 cubin。该包的前端门禁；PTX 本身及 C++ 的 family 证据独立 | `原例的 can_implement 和编译路径；wheel nvidia-cutlass-dsl-libs-cu13==4.4.0 cutlass/cute/nvgpu/tcgen05/mma.py:321` |

<a id="compiled-modules"></a>

## 三个成功模块各自发出什么

在 103a 上，M128 的 VS32 用 scale_vec::2X，VS16 用 ::4X；后者的首个 UTCOMMA.BLOCK16 在自己的 0x2670。M256、cluster(2,1) 的 VS32 发 group::2，首个 UTCOMMA.2CTA 在自己的 0x28d0。对照时分别携带 PTX SHA、cubin SHA 及函数；全部属于离线编译。

DSL 自己的三组 PTX/cubin 对；与例 89 分别取各自对象。[按完整函数和 cubin 核相对偏移](../sass/b300-blockscaled-mma.md#same-cubin)

| 原文、实作或模型怎样限定这个判断 | 回源 |
|---|---|
| <a id="source-run-build-p8-05"></a>sm103 helper 固定 K96，VS32 选 SM103MmaMXF4Op；实际 PTX 是 kind::mxf4nvf4 的 scale_vec::2X，SASS 为 UTCOMMA。 4.4.0+cu13 编译；合成描述符 M128N128K768、L1，A/B K-major，BF16 输出，max_active_clusters=1 作为编译参数。函数内首个静态 PC 0x2370；没有 runtime 校验 | [固定原来源](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L1835) |
| <a id="source-run-build-p8-06"></a>VS16 选择 SM103MmaMXF4NVF4Op，发出 scale_vec::4X，首个 UTCOMMA.BLOCK16 在 0x2670。 同 M/N/K，UE4M3 scale；group1。机器码名称与编译体绑定 | [固定原来源](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L1841) |
| <a id="source-run-build-p8-07"></a>M256、cluster (2,1)、UE8M0/32 选 group::2，首个 UTCOMMA.2CTA 在 0x28d0。 同版发行包，N128 K768 L1；max_active_clusters=1。无 launch | [固定原来源](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L715) |

<a id="pipeline"></a>

## Python 编排怎样落到实际操作

从构造实际 MMA/copy atom 的 helper 下钻，核 CTA group、scale layout 和 shared 描述符。生产者的 barrier、消费者读取与后续 TMEM drain 共享 stage 的生命周期。运行时是否走到这个 kernel，需 wrapper 的有效分发和对应 launch。

[厂商 4.4.0 发行元数据](https://pypi.org/pypi/nvidia-cutlass-dsl/4.4.0/json) · [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/cute/blackwell/kernel/blockscaled_gemm/sm103_dense_blockscaled_gemm_persistent.py)

[返回 GPU Wiki 目录](../../README.md#by-problem)

<a id="arch-case-3c8865b7a4eb"></a>

### nvfp4_gemm_0.py 的四条 TMA 流如何对应数据和比例？

A、B 是 nibble 数据，SFA、SFB 是独立 scale 布局。每个 make_tiled_tma_atom 取自己的 GMEM tensor、shared layout 与 CTA tile。确保各流的预期字节加总到对应 pipeline stage，等待后把 scales 搬入 MMA 的 TMEM scale 槽。单 warp 发起者仍须履行所有参与方的完成/归还约定。WGMMA 的手动/有 TMA 两版只能作前代参照，不能照搬 accum 位置。另一份 “UMMA Pipeline Analysis” 若只有题名，不从其简介补造实现。 原章“UMMA Pipeline Analysis”明确记原文章没有正文，所以该两行只作来源。技术依据来自完整 nvfp4_gemm_0.py 的四条数据路径。

[旧章 cutedsl-blackwell-umma-pipeline-analysis L3–7](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cutedsl-blackwell-umma-pipeline-analysis.md?plain=1#L3-L7) · [旧章 cutedsl-nvfp4-gemm-tutorial L3–211](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cutedsl-nvfp4-gemm-tutorial.md?plain=1#L3-L211) · [固定源码 nvfp4_gemm_0.py L81](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/nvfp4_gemm_0.py#L81-L89)

<a id="arch-case-165839985f61"></a>

### SM100 helper 中 CTA group、TMEM allocator、TMA mask 是怎样串起来的？

先按 dtype、scale vector、tile 和 1CTA/2CTA 选 blockscaled tiled MMA，再按同一 atom 和 cluster 得到 A/B/SFB 的 TMA atom 与 multicast mask。TmemAllocator.allocate/retrieve_ptr/free 要匹配列数和读者生命周期；get_tmem_load_op 与 make_tmem_copy 建 TMEM→register 读出，get_smem_store_op 选最终 staging。PipelineTmaUmma、PipelineUmmaAsync、PipelineAsyncUmma 的生产者/消费者顺序不同。错误定位从 allocator、barrier 的 phase/bytes、地址对齐与实际目标逐项核。

[旧章 cutedsl-sm100-helper-api L3–136](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cutedsl-sm100-helper-api.md?plain=1#L3-L136) · [固定源码 nvfp4_gemm_0.py L81](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/nvfp4_gemm_0.py#L81-L89)

<a id="arch-case-50e16c72d04a"></a>

### 2CTA、cluster 与 epilogue tile 如何作为调优变量？

取实际设备 max_active_clusters，选合法 cluster/tile/数据精度，用相同输入和数值容差比较；改变 2CTA 或启用 TMA store 会同时改变 SMEM、TMEM 和线程分工。编译时或 tracer 的调试输出仅提供选型及布局，吞吐要另取稳态 kernel 时间。

[旧章 cutedsl-sm100-helper-api L98–105](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cutedsl-sm100-helper-api.md?plain=1#L98-L105)

<a id="arch-case-c216192938ef"></a>

### W4A4+LoRA 的“FA4 骨架”到底借了哪些部分？

这是 NVFP4 GEMM 加低秩残差和逐列 affine，借的是显式 warp 状态、持久 tile 循环、2CTA 交接，算术没有 attention 的在线 softmax。v1 以 1CTA 和按 M 选 128×128/较大 tile 为起点，只把 CTA group 改为 TWO 尚未同步改变 5 条依赖：AB stage、pair barrier、跨 tile 状态、LoRA 的独立预取、epilogue 数据。旧表述的 v1 约 27→28% MFU 与 pure CUTLASS 的 10–18 个百分点增益属不同实现。B200、RTX PRO 6000 的 dense NVFP4 峰值和 binary 准入分开。 原报告的 566→1685 是 +197.7%；若按作者旧表用 10 PFLOP/s 作相同 dense 峰值，分别是 5.66% 与 16.85%，不能同时以这个分母把 566 写作 4.2%。需回查 MFU 实际 FLOP 计数，不能把两列强行对上。

[旧章 flash-attention-4-warp-specialization-2cta L3–183](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-warp-specialization-2cta.md?plain=1#L3-L183)

<a id="arch-case-a5b332dae6d5"></a>

### 把 LoRA 与主 MMA 写到相同 TMEM 后，wcscale 会乘到谁？

两份 tiled MMA 必须将同一输出坐标映到同一个 TMEM 单元。首次覆盖，后续启用累加；按 stride=K_atoms/R_atoms 插入一次 LoRA atom，需要余数与 rank 条件可实现。SFA/SFB 和 ACCUMULATE 的 setter 在 Python tracing 时绑定到具体发射点。若主积为 2、LoRA 为 3、wcscale 为 4、bias 为 1，则先合入再做 affine 得 21，只缩放主积再加 LoRA 得 12。旧文两处公式的进一步等价需要预缩放或相应训练约定。2CTA 的 leader、extra_tx_count、SMEM scale 阶段和持久坐标均不能简化为单一 warp 索引。

[旧章 flash-attention-4-warp-specialization-2cta L51–256](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-warp-specialization-2cta.md?plain=1#L51-L256) · [固定源码 sm100_blockscaled_mma_warpspecialized.hpp L119](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm100_blockscaled_mma_warpspecialized.hpp#L119-L127)

<a id="arch-case-9541b4bebcc7"></a>

### 为何没有输出、GPU busy 并不足以定位九分钟的挂起？

该旧案例有更具体的证据：单 stage 的 pipeline_acc 在初始化时预先 arrive，empty mbarrier 初始可用 parity 为 1，生产者却以 0 取得槽，消费者又在等生产者。示例把 acc_producer_phase 初值改成 1，打破这次的相互等待。该值只有在相同 init/phase 约定成立时可复用；忙碌状态与超时本身不能诊断其他 kernel。

[旧章 flash-attention-4-warp-specialization-2cta L187–205](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-warp-specialization-2cta.md?plain=1#L187-L205)

<a id="arch-case-4a435453a6d9"></a>

### LA 与 LU 应该都除以 2CTA 组大小吗？

作者在同一 R=128、FP16、2CTA 布局逐个取 stage=0 的 cosize。LA=16384 个元素=32768 B 与手算相同，LU=8192 个元素=16384 B，只是手算 32768 B 的一半。因此只修 LU 的每 CTA 字节口径；多预留 16 KiB 令 AB stages 从 4 降到 2，数值可正常通过但 pipeline 偏浅。C1 的两级 LoRA 和 LU 修法要分轮比较。旧 B200 形状 M=4352,K=3840,N=3072：566→1685 TFLOP/s 约 +197.7%；同形状 profiler 窗约 duration −31.2%、SM throughput +11.99 个百分点、SM active cycles −36.3%。这几项不共享分子/分母。 相邻的两级 LoRA prologue 改的是 LA/LU stage 数；LU 除以 pair 大小改的是每个 stage 每 CTA 的字节。即使两项都让主循环可选更多级，也不是同一个实验。

[旧章 flash-attention-4-warp-specialization-2cta L225–344](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-warp-specialization-2cta.md?plain=1#L225-L344)

<a id="arch-case-5e150f3aff76"></a>

### 同一 B200 的参考峰值、HMMA 子流水与跨卡 MFU 如何分开？

风险窗口来自作者记录：Modal 未开放性能计数器，CUPTI 活动时间不补出该计数；Verda 另取有权限的 NCU 采样。hmma subpipe active 是覆盖多种矩阵 op 的活跃比例，不能单独归功于 NVFP4；结合 UTCQMMA 的 dtype 专项与指令 PC。long_scoreboard 常与 L1TEX 数据依赖有关，不能据此判定是 shared load。B200 K-heavy 4352×15360×3840 的 pure CUTLASS 1CTA 128×256、2CTA 256×128/256 给 41.0%、59.0%、63.4%，含 LoRA/affine 的实现给 27.3%。同卡差为 36.1 个百分点。RTX PRO 6000 对照须用其自身峰值/模块，旧作者的 FP16 4/4、BF16 某工况 −3.2 pp 不能代 B200 工作量或时间。后续 overlapping accumulation 与更大 tile 竞争同一有限 TMEM。 按两卡各自的 10 与 4 PFLOP/s 正规化，峰值比 2.5，不是 kernel 时长比。含 LoRA 的 fp16/bf16 路径、pure CUTLASS 和 nunchaku 三套算术/代码另记。

[旧章 flash-attention-4-warp-specialization-2cta L350–442](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-warp-specialization-2cta.md?plain=1#L350-L442)
