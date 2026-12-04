# E70001　CuTe DSL blockscaled GEMM 的独立参考

CUTLASS DSL 4.4.0 的这个 blockscaled 例默认计算纯 A×Bᵀ，c_tensor 是写目的。建立与被测端分离的 A、B 两侧 payload 和 scale 副本，各自真实解码，按实际分组扩到 K，在 FP32 中沿 K 累加后转 BF16。直接把 kernel 产出的 D 当作输入会得到循环验证。在 `examples/operators` 运行 `python3 mxfp4_writeback.py`，可用独立生成的两侧 payload 和 scale，逐项算出 129×128 个结果。

适用条件为 CuTe DSL，CUTLASS DSL 4.4.0，以人工输入验证；编译目标另核。

[复算 16512 个写回位置](../../examples/operators/mxfp4_writeback.py)

<a id="contract"></a>

## 输入和验证

移植要求 α、旧 C 与 D 别名的 ABI，要在写之前保存 C。M129/N128/K256 的人工点积全为 28，α=.5 得 14，另加原 C=1 得 15，16512 个输出含尾行都要核。若把 K32 改写为两个 K16 的 UE4M3 尺度，引入的量化误差按转换后的实际 payload/scale 重算。SM103 例 89 的 M128/N256/K64/L1 两侧 scale 物理容量是 512/1024 个元素。

<a id="input-contract"></a>

## 运行示例自带的参数检查

对 K-major 的 FP4 A/B，连续维需要凑齐 16 B，即 K 为 32 的倍数。示例支持 E8M0 搭配 32 个值一个 scale；其 E4M3 选项要求分组长 16。MMA tile 的 M 取 256 时需 cluster M 为偶数。BF16 且输出取 N-major 时，示例还会检查 N 方向 32 B 的对齐。门禁只检查传入的类型、布局和几何参数。

<a id="reference-inputs"></a>

## Python 参考读的是什么，c_tensor 写的是什么

示例先生成另存的 FP32 逻辑 `a_ref`、`b_ref`，再为 kernel 构建 A/B 类型的设备张量。逻辑 scale 的参考形状是 `(L,M或N,ceil(K/VS))`；`sfa_ref`、`sfb_ref` 沿 K 展开并裁去尾部。另一路按 128 行和四个 K 分组构成物理块，转换为给 MMA 的 scale 编码。默认参考独立计算 `sum_k((a_ref × sfa_ref) × (b_ref × sfb_ref))`；默认比较将 c_tensor 回读为 FP32，BF16 检查取 atol=tolerance、rtol=0.01。改用有舍入或饱和的新编码时，应另从实际 payload 和 scale 解码重算一次，才可区分量化误差与 kernel 计算误差。

<a id="detail-4"></a>

这个接口计算缩放后的纯 A×Bᵀ。用人工点积 28，这个例子的算式给 28；历史接口还要求在 alpha=0.5 时输出 14，加上与旧 D 共用存储、初值为 1 的 C 后输出 15。移植后二者要保持同一数学合同，需在最终转 BF16 **之前**应用 alpha 和可选的旧 C。直接对已经转成 BF16 的中间结果再做 epilogue 可能引入额外舍入。CPU 人工题的三个精确整数检查选对了分支；一般输入还须在原容差下独立验证。[CUDA 接口的 alpha、C 与 D 写回](../cuda-cpp/E50001-mxfp4-gemm-writeback.md)

<a id="compile-target"></a>

## 参数通过后，能生成哪个目标的指令

同一组人工描述符（M=N=128、K=768、L=1、VS32、cluster 1×1），在 4.4.0 cu13 以前端 `sm_103a` 编译，得到的 PTX ISA 9.1 有 `tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::2X`，同一模块的首个 `UTCOMMA` 位于函数相对偏移 `0x2370`。cubin SHA-256 为 `92620c7cb14259330327fe69289f4c53c8995cb3bebf2d12f9aa94627c423218`。同样的描述符在请求 sm_103 和 sm_103f 时也通过 can_implement，但 DSL 4.4.0 的 SM103MmaMXF4Op 白名单只收 sm_100a、sm_103a；两个请求均在生成 cubin 前抛 OpError。此处的成功止于虚拟描述符离线编译，尚缺该示例在目标设备的实际输出。NVIDIA 的示例源码采用 BSD-3-Clause，DSL 4.4.0 二进制发行包另有其发行许可。

<a id="compiled-modules"></a>

## 三个成功模块各自发出什么

在 103a 上，M128 的 VS32 用 scale_vec::2X，VS16 用 ::4X；后者的首个 UTCOMMA.BLOCK16 在自己的 0x2670。M256、cluster(2,1) 的 VS32 发 group::2，首个 UTCOMMA.2CTA 在自己的 0x28d0。对照时分别携带 PTX SHA、cubin SHA 及函数；全部属于离线编译。

<a id="detail-7"></a>

DSL 自己的三组 PTX/cubin 对；与例 89 分别取各自对象。[同一 cubin 的完整函数与相对偏移](../sass/E90001-cubin-function-offsets.md#same-cubin)

<a id="pipeline"></a>

## Python 编排怎样落到实际操作

从构造实际 MMA/copy atom 的 helper 下钻，核 CTA group、scale layout 和 shared 描述符。生产者的 barrier、消费者读取与后续 TMEM drain 共享 stage 的生命周期。运行时是否走到这个 kernel，需 wrapper 的有效分发和对应 launch。

<a id="detail-9"></a>

## NVFP4 GEMM 的四条 TMA 流如何对应数据和比例

A、B 是 nibble 数据，SFA、SFB 是独立 scale 布局。每个 make_tiled_tma_atom 取自己的 GMEM tensor、shared layout 与 CTA tile。确保各流的预期字节加总到对应 pipeline stage，等待后把 scales 搬入 MMA 的 TMEM scale 槽。单 warp 发起者仍须履行所有参与方的完成/归还约定。WGMMA 的手动/有 TMA 两版只能作前代参照，不能照搬 accum 位置。当 SFA 或 SFB 的比例向量与 A/B 数据采用不同分组时，分别按各自布局核对该 stage 的字节数和消费位置。

<a id="detail-10"></a>

## SM100 helper 中 CTA group、TMEM allocator、TMA mask 是怎样串起来的

先按 dtype、scale vector、tile 和 1CTA/2CTA 选 blockscaled tiled MMA，再按同一 atom 和 cluster 得到 A/B/SFB 的 TMA atom 与 multicast mask。TmemAllocator.allocate/retrieve_ptr/free 要匹配列数和读者生命周期；get_tmem_load_op 与 make_tmem_copy 建 TMEM→register 读出，get_smem_store_op 选最终 staging。PipelineTmaUmma、PipelineUmmaAsync、PipelineAsyncUmma 的生产者/消费者顺序不同。错误定位从 allocator、barrier 的 phase/bytes、地址对齐与实际目标逐项核。

<a id="detail-11"></a>

## 2CTA、cluster 与 epilogue tile 如何作为调优变量

取实际设备 max_active_clusters，选合法 cluster/tile/数据精度，用相同输入和数值容差比较；改变 2CTA 或启用 TMA store 会同时改变 SMEM、TMEM 和线程分工。编译时或 tracer 的调试输出仅提供选型及布局，吞吐要另取稳态 kernel 时间。

<a id="detail-12"></a>

## W4A4+LoRA 的“FA4 骨架”到底借了哪些部分

这是 NVFP4 GEMM 加低秩残差和逐列 affine，借的是显式 warp 状态、持久 tile 循环、2CTA 交接，算术没有 attention 的在线 softmax。v1 以 1CTA 和按 M 选 128×128/较大 tile 为起点，只把 CTA group 改为 TWO 尚未同步改变 5 条依赖：AB stage、pair barrier、跨 tile 状态、LoRA 的独立预取、epilogue 数据。旧表述的 v1 约 27→28% MFU 与 pure CUTLASS 的 10–18 个百分点增益属不同实现。B200、RTX PRO 6000 的 dense NVFP4 峰值和 binary 准入分开。报告的 566→1685 是 +197.7%；若按作者旧表用 10 PFLOP/s 作相同 dense 峰值，分别是 5.66% 与 16.85%，不能同时以这个分母把 566 写作 4.2%。

<a id="detail-13"></a>

## 把 LoRA 与主 MMA 写到相同 TMEM 后，wcscale 会乘到谁

两份 tiled MMA 必须将同一输出坐标映到同一个 TMEM 单元。首次覆盖，后续启用累加；按 stride=K_atoms/R_atoms 插入一次 LoRA atom，需要余数与 rank 条件可实现。SFA/SFB 和 ACCUMULATE 的 setter 在 Python tracing 时绑定到具体发射点。若主积为 2、LoRA 为 3、wcscale 为 4、bias 为 1，则先合入再做 affine 得 21，只缩放主积再加 LoRA 得 12。2CTA 的 leader、extra_tx_count、SMEM scale 阶段和持久坐标均不能简化为单一 warp 索引。

<a id="detail-14"></a>

## 为何没有输出、GPU busy 并不足以定位九分钟的挂起

该旧案例有更具体的证据：单 stage 的 pipeline_acc 在初始化时预先 arrive，empty mbarrier 初始可用 parity 为 1，生产者却以 0 取得槽，消费者又在等生产者。示例把 acc_producer_phase 初值改成 1，打破这次的相互等待。该值只有在相同 init/phase 约定成立时可复用；忙碌状态与超时本身不能诊断其他 kernel。

<a id="detail-15"></a>

## LA 与 LU 应该都除以 2CTA 组大小吗

作者在同一 R=128、FP16、2CTA 布局逐个取 stage=0 的 cosize。LA=16384 个元素=32768 B 与手算相同，LU=8192 个元素=16384 B，只是手算 32768 B 的一半。因此只修 LU 的每 CTA 字节口径；多预留 16 KiB 令 AB stages 从 4 降到 2，数值可正常通过但 pipeline 偏浅。C1 的两级 LoRA 和 LU 修法要分轮比较。旧 B200 形状 M=4352,K=3840,N=3072：566→1685 TFLOP/s 约 +197.7%；同形状 profiler 窗约 duration −31.2%、SM throughput +11.99 个百分点、SM active cycles −36.3%。这几项不共享分子/分母。相邻的两级 LoRA prologue 改的是 LA/LU stage 数；LU 除以 pair 大小改的是每个 stage 每 CTA 的字节。即使两项都让主循环可选更多级，也不是同一个实验。

<a id="detail-16"></a>

## 同一 B200 的参考峰值、HMMA 子流水与跨卡 MFU 如何分开

hmma subpipe active 是覆盖多种矩阵 op 的活跃比例，不能单独归功于 NVFP4；结合 UTCQMMA 的 dtype 专项与指令 PC。long_scoreboard 常与 L1TEX 数据依赖有关，不能据此判定是 shared load。B200 K-heavy 4352×15360×3840 的 pure CUTLASS 1CTA 128×256、2CTA 256×128/256 给 41.0%、59.0%、63.4%，含 LoRA/affine 的实现给 27.3%。同卡差为 36.1 个百分点。RTX PRO 6000 对照须用其自身峰值/模块，作者的 FP16 4/4、BF16 某工况 −3.2 pp 不能代 B200 工作量或时间。后续 overlapping accumulation 与更大 tile 竞争同一有限 TMEM。按两卡各自的 10 与 4 PFLOP/s 正规化，峰值比 2.5，不是 kernel 时长比。含 LoRA 的 fp16/bf16 路径、pure CUTLASS 和 nunchaku 三套算术/代码另记。

## 相关条目

[MXFP4 GEMM 的解包、缩放与写回](../cuda-cpp/E50001-mxfp4-gemm-writeback.md) · [例 89 的 SFA、SFB 地址与容量](../cute-cpp/E60001-blockscaled-scale-layout.md) · [SM103 指令形式与汇编目标](../ptx/E80002-target-and-assembler-matrix.md)
