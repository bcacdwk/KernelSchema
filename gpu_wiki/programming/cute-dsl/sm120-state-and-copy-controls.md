# SM120 · CuTe DSL 状态、访存与编译的反例

以下为固定旧树 ebce3d754c46287d8008352c0a012b12f4f0651c 的内部作者观察。每题按原实现、卡和版本解释，不把量化指标或故障归为 B300 的通用保证。

<a id="version-abi"></a>

### JIT 编译时的签名和 warm executor 为什么不同

旧 cutlass-dsl 4.4.2 与 vendored flash-attn.cute 的内部 API 可不兼容，先按 vendor revision 的实际依赖重现。cute.compile 的冷调用需要编译期参数；返回 executor 中已固化的 Constexpr 不在 warm 运行时 ABI 中，只传声明所需的动态 tensors/Int32，并保留顺序。不要拿一次成功导入替代这一检查。 原权限位置 `cute-442-vendor-flash-attn-pitfalls.md 1-2`；`gdn-chunk-fwd-pitfalls.md 91-113`；`sm120-tma-warp-spec-pitfalls.md 137-170`。

<a id="copy-align"></a>

### BF16 的 128-bit cp.async 如何同时满足线程载荷和每行对齐

每线程 16 B 对应连续 8 个 BF16，旧例的 (1,4) val_layout 只有 8 B。shared 下一行也要保持 16 B：K=128 时 row stride 改为 136 可保持 8 元素对齐，改为 130 不行。K/Q 归一化张量若按 (B,H,T,K) 存储，固定 B/H 后的 (T,K) 更容易给出连续内轴；DLpack 标记的对齐仍必须真实成立。原 .cg 普通 cp.async 只允许 16 B 的形式，直接把该 atom 改成 8 B 并不能作为合法回退。 原权限位置 `gdn-chunk-fwd-pitfalls.md 15-51, 52-69, 70-90`；`gdn-decode-pitfalls.md 31-51, 52-64`。

<a id="tma-participation"></a>

### TMA 的 full barrier 少了哪一次到达会挂起

在所记版本中，PipelineTmaAsync 的 producer_acquire 已按参与者设置预期事务，TMA 自身完成相应字节，producer_commit 可为空操作。只让 tidx==0 进入另有 warp 级选举的 producer 通路、或向同一 barrier 任意再加到达，都会改变本 phase 的记账。该 SM120/4.4.2 SF 实验选择独立普通 cp.async 的 commit/wait，让 SF 与原 TMA 的固定 tx_count 各自完成。迁到别版应重新读实际 pipeline 类。 原权限位置 `gdn-chunk-fwd-pitfalls.md 248-287, 288-319, 208-247`；`gdn-decode-pitfalls.md 141-171`；`nvfp4-gemm-pitfalls.md 62-99`。

<a id="tma-small"></a>

### 用一个小 tile 证明输出正确后还缺什么

串行 state 依赖、额外同步与低驻留可能使 TMA+warp-specialization 在小 tile 比旧 cp.async 更慢，即便输出相同。4096 个值由 96 个 consumer 整除切分会留 64 个余项；应明确分配尾部并检查每个位置只写一次。GDN 的最终验收还含 final_state，并要求指定的预处理每次重算，只有输出的 harness 不足。 原权限位置 `gdn-chunk-fwd-pitfalls.md 320-359, 360-384, 620-639`。

<a id="state-dataflow"></a>

### 怎样决定 GDN 的 K、V 与 FP32 state 应放在哪里

V 只用一次不自动适合逐元素 global 读，先核它是否真走 vector load。消掉 STS.U16 后还要看 LDS、pack 和 barrier。Kᵀ·diag(decay)·V 的衰减沿 token 维可交换到 V 上，能去掉一块 K scratch；若坚持转置 K，则 LDSM 的 atom 取向和指针对齐均要随新布局改变。旧实验以寄存器保持 FP32 state，只将 BF16 MMA 的桥接值走 shared。融合后短寿命 acc_qS 若能跨两个阶段保留可省一次 global 往返；更宽输出仍要核 register fragment 与 GMEM 两侧都连续。 原权限位置 `gdn-chunk-fwd-pitfalls.md 385-404, 405-422, 423-446, 447-473, 474-490, 508-525, 189-207`。

<a id="register-cliff"></a>

### 为什么减了 shared 或多加一个 iterator 反而变慢

CuTe DSL 的 helper 被内联时，拆函数不会自动缩短值的实际活跃区间。原 GDN 试验中，v-outer/t-inner 会使多组 state 同时活跃；交换循环后再添加 iterator，而不是在已接近寄存器极限的版本中叠加。原形状 BV=16 是可用控制；更大 BV 可能使驻留下降，或让 L1 hit 上升而 wall 不变。拆 K 到多个 warp 后还需 shared 跨 warp 归约，省掉的局部等待须与这份开销同窗对比。 原权限位置 `gdn-chunk-fwd-pitfalls.md 491-507, 114-131, 132-164, 165-188`；`gdn-decode-pitfalls.md 217-232, 102-119`。

<a id="validate-loop"></a>

### 为什么只跑一个 tile、只看 NCU 或只开缓存会误判

多 tile 会暴露静态视图在动态 K 循环里被错误复用、五维 shared 切片与 LDSM 物理地址不符等问题。用两个不同的 K tile 和各自 scale，核完整输出/状态；若复算是 ABI 要求，不能缓存 K0/K_inv 代替本次计算。Copy atom 的 Bx2/Bx4 改变静态布局时应分别编译 launcher。缓存提示、寄存器双缓冲或 K 手动展开既要过同输入数值，也要过原基线：NCU 的 bytes/duration 可解释其本次采集，生产时延另在同进程配对或时间线取得。 原权限位置 `gdn-chunk-fwd-pitfalls.md 526-539, 540-560, 561-580, 581-601, 602-619`；`nvfp4-gemm-pitfalls.md 14-40, 100-121, 122-145`。

<a id="frontend-details"></a>

### 哪些是 SM120/旧 DSL 使用边界，哪些是硬件能力

SM120 与 SM100 数据路径不能按 Blackwell 名称互换。旧版示例中的 get_value 需要坐标/分量并消费底层 raw_value，不能把 Numeric proxy 当作原始 MLIR value；recast_tensor 改元素 Numeric 表示，不是任意修改为 vector 类型。cpasync.CopyOp 是抽象基类，需选具体方向。cache operator 与显式 L1 eviction hint 的组合受语法限制。4.4.2 的 cute.struct/MemRange 有标注求值、构造位置和 kernel 形参适用边界；字符串化注解或不合法动态 Int32 ceil_div 会在前端/MLIR 被拒。应先用最小原调用验证，再把失败归因于某条设备指令。 原权限位置 `gdn-decode-pitfalls.md 12-30, 193-216, 233-252, 65-81, 82-101, 172-192`；`sm120-tma-warp-spec-pitfalls.md 9-33, 34-60, 61-106, 107-136`。

<a id="cache-shared"></a>

### L1/TEX 的综合命中率能否证明 global load 命中

旧 SM120 工作负载包含 shared 操作和极少的控制性 global load。综合 sector hit rate 可非零，即使目标 global 路径是流式。要解释 global 读取，仅用对应 global LSU 的 lookup_hit 与 lookup_miss 形成 hit/(hit+miss)，分母为零时留缺项；再比较 DRAM/L2 的所采字节和同一时间窗。不能用提高/降低某个百分比代替 wall time。 原权限位置 `gdn-decode-pitfalls.md 120-140`；`sm120-ncu-l1-hit-rate-shared-pollution.md 1-2`。

<a id="scale-storage"></a>

### scale buffer 的分配字节都是逻辑 scale 吗

旧 SM120 某个布局的 SF 每个 atom/stage 占 512 B，真正携带值的是其中 64 B；其余由索引和广播布局形成。若改成较紧凑表示，要连同 MMA 的 lane→scale 映射验证，不能只减小分配大小。这个 8 倍差只属于文中那一布局。 原权限位置 `nvfp4-gemm-pitfalls.md 41-61`。

<a id="attention-route"></a>

### 客户端架构可否继承服务端的注意力快路径

在旧 SM120 案例，已安装的上层 varlen API 未选择期待的优化内核。固定 batch、GQA 头数、head_dim、causal 条件，核真正的函数和 device target，再比较单个路径与混合方案。函数名与支持列表本身不证明该输入得到快路径。 原权限位置 `sm120-flash-attn-vllm-no-fast-path.md 1-2`。

[返回SM120 专题](historical-techniques.md#correctness) · [GPU Wiki 目录](../../README.md)

<a id="streaming-state"></a>

### SM120 的 GDN decode 怎样查“L2 忙，DRAM 尚有余量”？

旧作者在 RTX PRO 5000、B=64、FP32 recurrent state 下用一次性读取的 state 作对照。先证明起址及每线程切片连续且满足 16 B，再将保证传给 DLPack；每线程连续搬 4 个 FP32，换 BF16 时同宽要 8 个。用 .cg 型 128-bit 普通 cp.async 将 state 送入 shared，提交后先算无依赖的 q/k 归一化等工作，wait_group(0) 并与同 CTA 消费者汇合后才读 state。作者同时修改了多处，B=64 工况整组 wall 比约 0.632；单步贡献需另作对照。换成带偏移的切片须重新核首址与行步幅。内部授权旧树 `ebce3d75`，原文件 `sm120-gdn-decode-cpasync-cache-mode.md`，第 11–75 行。

<a id="source-h-pipeline"></a>

## 同页哪些 SM120 TMA 方案真正运行、哪些仅设计？

RTX PRO 5000、旧文自称 CuTe DSL 4.4.2 的 D-1 记录三次测试挂起；正文后来说明单线程 guard 与多 warp 记账是作者诊断。D-2 每 warp 独有缓冲/管线仍标 untested。该章 L139–141 又称二者都可行，与前文及追加修正冲突。不要把方案编号、能构造 Python 对象或题头视为性能或正确性证书。

[sm120-pipeline-tma-async-api-notes.md L51–62](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-pipeline-tma-async-api-notes.md?plain=1#L51-L62)

<a id="source-gdn-chunk-fwd-pitfalls"></a>

## SM120 chunk GDN：拷贝、状态与版本窗

原项目是 SM120 的 GDN 或 MoE 算子。数据按旧作者所列卡、编译分支和输入保留。局部源码、静态资源、正确性和实机墙钟是不同证据。

<a id="old-gdn-chunk-fwd-pitfalls-1"></a>

**BF16 的 128-bit 拷贝应给每个值多少元素？**  此旧例使用 16 位 BF16、128 位 cp.async，每组要 8 个元素；val_layout=(1,4) 描述 64 bit，实际会被 128 bit atom 的指针对齐检查拒绝。用 (1,8) 同时核源地址、目的地址及沿 K 的连续性。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L15-L51)

<a id="old-gdn-chunk-fwd-pitfalls-2"></a>

**多行 shared 的首地址何时仍有 16 字节对齐？**  以 K=128 BF16 为例，row stride=130 时一行 260 B，第二行首地址模 16 为 4。原路径改为 KQ_STRIDE=136，即 272 B、8 个元素的整数倍。padding 解决 bank 映射时还要维持每行 cp.async 的位宽。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L52-L69)

<a id="old-gdn-chunk-fwd-pitfalls-3"></a>

**Q/K 归一化后哪个 rank-2 slice 才是连续的？**  在 (B,H,T,K) 上固定 B/H，可留下沿 K 连续的 (T,K) 子矩阵；若原物理顺序 (B,T,H,K)，H 位于 T/K 中间，跨 T 的步长会变。选择 K0 的写出布局要对齐 K1 的实际 slice，不能只看逻辑 shape。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L70-L90)

<a id="old-gdn-chunk-fwd-pitfalls-4"></a>

**编译后的 warm call 还应再次传 Constexpr 吗？**  旧 CuTe DSL 将 Constexpr 绑定于 cute.compile 时，warm callable 的运行参数只保留动态张量及 Int32。仍按原未编译签名传静态实参会造成错位、异常或错误输出；先用完整参考逐元素核第一次重放。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L91-L113)

<a id="old-gdn-chunk-fwd-pitfalls-5"></a>

**拆成 @cute.jit helper 能减少寄存器活期吗？**  作者在 V5a、V9、V12a 三次只重排 helper 作用域，寄存器和 spill 均未改善。关键是变量最后一次使用与跨循环存活的实际 IR，而不是 Python 函数的文本边界；以同 shape 的 ptxas/NCU 或实际 ISA 核资源。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L114-L131)

<a id="old-gdn-chunk-fwd-pitfalls-6"></a>

**为什么 v 外层会令 64 个值长时间留在寄存器？**  v 外、t 内时 sK[t,tidx] 的 32 项和 sExpDecay[t] 的 32 项与 v 无关，旧编译器可将它们提到 v 循环外。把 t 放外层、v 放内层让本次 k/decay 只需少量临时寄存器，同时保持递归更新次序。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L132-L164)

<a id="old-gdn-chunk-fwd-pitfalls-7"></a>

**高寄存器压力下增加 iterator 有什么代价？**  原例已贴近 255 regs/thread，再增加长寿命 swizzle 或首版 cp.async iterator 时 spill 约增六倍。V1 将循环改为 t 外并处理 K2 融合后约 198 regs，V3 才能容纳 TiledCopy。单纯将 shared stride 从 +2 调成 +8 未必需要新的 iterator；不要把两种改动合并归因。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L165-L188)

<a id="old-gdn-chunk-fwd-pitfalls-8"></a>

**合并 K1/K2 时，哪个量必须穿过 Neumann 求解？**  若 acc_qS 不能保留到 Neumann solve 后，溢出走一次 global 往返，作者估约 0.23 ms，可能耗掉少一次 kernel launch 的收益。比较常驻片段所需寄存器及实际 end-to-end 时长，再决定是否融合。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L189-L207)

<a id="old-gdn-chunk-fwd-pitfalls-9"></a>

**为什么只让 tidx==0 进入 TMA producer 会挂起？**  在旧 CuTe 4.4.2 路径里，producer 的 elect_one 和 barrier 协议假定整 warp 走到同一点。单线程进入 acquire/copy 并不保证 warp 内选举或 expect_tx 完成。以 warp_id==0 让整个指定 warp 参与，并核 producer/consumer 的具体 group 计数。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L208-L247)

<a id="old-gdn-chunk-fwd-pitfalls-10"></a>

**D-1 与 D-2 可否同时算作经过验证？**  D-1 将所有 warp 都当作 producer/consumer、共用同一组 pipeline 时，旧作者实测三个测试挂住。每个 warp 的 elected lane 会改变 barrier 记账。D-2 的隔离 pipeline/buffer 仍是未测试设计；原笔记相互矛盾的“都可用”结尾不构成 GPU 验证。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L248-L287)

<a id="old-gdn-chunk-fwd-pitfalls-11"></a>

**TMA 的 producer_commit 为空时由谁标记完成？**  该版 PipelineTmaAsync 的真正完整通知依靠 TMA 写入 transaction barrier，并由 expect_tx 的字节数匹配；producer_commit 的空操作不会为错误的目标 barrier 补一次到达。检查相同槽、phase、字节数以及 consumer wait/release。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L288-L319)

<a id="old-gdn-chunk-fwd-pitfalls-12"></a>

**工作负载短时，TMA+warp specialization 为何更慢？**  小 tile 且有串行依赖时，独立 producer warp、barrier 和较少的有效 consumer 可能大于拷贝收益。作者同 shape 的 V1 cp.async P50 1.1047 ms，V4 TMA 1.7119 ms，约慢 55%，数值正确。8/16 KB 等小传输不能按大 tile 的吞吐估计。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L320-L359)

<a id="old-gdn-chunk-fwd-pitfalls-13"></a>

**copy-out 的线程数若不能整除元素数会怎样？**  旧 kernel 用固定迭代数将 shared 数据拷出；非整除会遗漏余数，作者报 max_err=3.234375。若所有线程在 wait 与 CTA barrier 后参与拷出，须用完整 CTA 线程数和一致的步长；否则用有界的末轮谓词。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L360-L384)

<a id="old-gdn-chunk-fwd-pitfalls-14"></a>

**只用一次的 V 一定适合绕过 shared staging 吗？**  V30 将 RHS 直接从 global 读，正确但 repeat-100 从 V29 的 0.6861 退为 0.7200 ms；NCU K1 从 706.40 到 743.58 µs。cp.async staging 在此可隐藏延迟并为消费布局供数。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L385-L404)

<a id="old-gdn-chunk-fwd-pitfalls-15"></a>

**消掉 STS.U16 还剩哪些 shared/转换代价？**  V29 repeat-100 P50 为 0.6859 ms，距作者约 0.675 ms 的 1.3×目标仍有差距；原采集另列 LDS.U16=6,291,456、LDS.64=1,572,864。后续应连同 F2FP、SHF 及共享读/打包路径一起看，不能把单类 store 为零当作终点。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L405-L422)

<a id="old-gdn-chunk-fwd-pitfalls-16"></a>

**K-decay 的临时矩阵能否按代数消掉？**  先确认比例因子对该轴是否能分配到小向量并在原先的精度阶段合并。作者以 V31 去掉 K-decay scratch 的 materialize/重读，K1 从 V29 的 706.40 降至 607.33 µs。真正收益来自少一次铺开/转换路径，必须检查输出与递归 state。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L423-L446)

<a id="old-gdn-chunk-fwd-pitfalls-17"></a>

**为什么把 sK 改个转置视图仍喂不进正确的 fragment？**  转置视图的物理装载需配套 transpose=True、num_matrices=4 的 LdMatrix8x8x16bOp，并按 A 角色 make_tiled_copy_A。仅别名重排不改变硬件读法；核原 BF16 16-bit 元素与 128-bit 传输的行地址。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L447-L473)

<a id="old-gdn-chunk-fwd-pitfalls-18"></a>

**去掉状态更新里的 FFMA 就会更快吗？**  把 FP32 递归状态转存 shared 再以 MMA 重写虽可少一类 FFMA，旧窗约 1.26 ms，额外桥接/转换和同步会占时间。原例保留 register-resident FP32 state，仅在 BF16 MMA 操作数桥接处用有利于 R2S/LDSM 的 shared。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L474-L490)

<a id="old-gdn-chunk-fwd-pitfalls-19"></a>

**为什么选择 BV=16 而不继续扩大 V tile？**  V32/pair-V 可增加复用却扩大活跃 accumulators，越过寄存器分配台阶后出现 spill。对该 shape 原作者保留 BV=16，优先移除重复 scratch，而不是把单个 CTA 的 V 列数当普适最优。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L491-L507)

<a id="old-gdn-chunk-fwd-pitfalls-20"></a>

**为什么 global 连续仍可能不能用更宽的 CopyUniversalOp？**  宽 store 同时要求 global 目的和源 accumulator fragment 的连续/对齐分量足够；其一不足便不能用更宽 atom。作者在当前布局保留合法 32-bit copy。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L508-L525)

<a id="old-gdn-chunk-fwd-pitfalls-21"></a>

**相对快路径、相对 FLA 和 1.3×目标的分母是什么？**  V29 为 0.6859 ms，作者给目标约 0.6753 ms；V31 0.6142 ms 对 FLA 0.8768 ms 的比约 1.43。先固定实际 workload、同一步数与计时边界，再区分相对初版和相对外部基线。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L526-L539)

<a id="old-gdn-chunk-fwd-pitfalls-22"></a>

**为何只缓存 preprocess 会造成虚假的吞吐提升？**  原合同要求每次重算 K0/K_inv/K1，另应输出并更新 final_state。V113 的约 0.531–0.533 ms 是这套合同中的计时。跳过预处理的 cache-hit 或只算输出的路径要单列，不能偿付同一道目标。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L540-L560)

<a id="old-gdn-chunk-fwd-pitfalls-23"></a>

**Bx2/Bx4 仅改运行时分支能保证尾块正确吗？**  原 CuTe 编译布局随 copy atom 形状而变，T=50000 的尾部路径出现 rel_err 约 1.5021e−2 起的错误。作者将 Bx2 改为专门的 launcher，只用于 T=6144 无尾；tail 或 STATE_SPLIT=True 保持已有 final_state 路径。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L561-L580)

<a id="old-gdn-chunk-fwd-pitfalls-24"></a>

**cache policy 和 L2 窗口的 probe 都是正确的吗？**  V121 将 K1 GLOBAL 改 STREAMING 的候选未通过最终输出；另一些窗口提示通过正确性却更慢，m/gqk/mgqk 分别 0.5737/0.5805/0.5759 ms，V113 同口径约 0.531–0.533 ms。正确性与实际收益分别判。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L581-L601)

<a id="old-gdn-chunk-fwd-pitfalls-25"></a>

**计数 pass 中 K1 的 Duration 应如何换算？**  V122 NCU 的 K1 565.09 µs，另一份 V113 单次 nsys 为 383.456 µs，版本与采集窗有别。152.45 MB / 565.09 µs≈269.78 GB/s；2.87 TB/s 的内层吞吐和 91.32% L2 命中率不能当作该 DRAM 分母。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L602-L619)

<a id="old-gdn-chunk-fwd-pitfalls-26"></a>

**output-only TMA demo 能否替代带最终状态的 GDN 验收？**  须输出完整 output 与 final_state，且同一次执行重算 K0/K_inv/K1。原 V113 对照的资源和真实条件应保留；只验证一部分输出的 TMA 试验即使编译或局部比对通过，也不满足这一合同。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L620-L639)

<a id="source-gdn-decode-pitfalls"></a>

## SM120 decode GDN：类型、归约与缓存

原项目是 SM120 的 GDN 或 MoE 算子。数据按旧作者所列卡、编译分支和输入保留。局部源码、静态资源、正确性和实机墙钟是不同证据。

<a id="old-gdn-decode-pitfalls-1"></a>

**SM120 能照搬 SM100 的哪一部分？**  用实际 SM120 warp 级 MMA/寄存器路径检查，不能因同属 Blackwell 便假设有 SM100 的 tcgen05/TMEM 或相同 Tensor Core 调度。比较需要保留原 GPU、工具链与 dtype。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L12-L30)

<a id="old-gdn-decode-pitfalls-2"></a>

**128-bit cp.async 的对齐如何表达？**  源指针必须让编译器看到 16 B 对齐，旧 MLIR 将仅 32-bit 对齐的源拒绝。先检查真实地址、stride 和分片对齐，再声明正确的 assumed_align，不用声明掩盖实际错位。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L31-L51)

<a id="old-gdn-decode-pitfalls-3"></a>

**传 64-bit 宽能绕过 GLOBAL 路径的限制吗？**  该原子/缓存模式的 verifier 对 cp_size 只接收 128 bit，改成 64 仍会被拒。更换 cache/op 路径或合法包装，须独立核其支持宽度。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L52-L64)

<a id="old-gdn-decode-pitfalls-4"></a>

**cache modifier 与 L1 eviction priority 可以随意叠加吗？**  该版 nvvm.load.ext 禁止同时给 load_cache_modifier 与 eviction priority。对独立的 cache 试验每次只改一个可接受选项，并保持输入与时钟。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L65-L81)

<a id="old-gdn-decode-pitfalls-5"></a>

**为什么直接实例化 CopyOp 会失败？**  cpasync.CopyOp 是抽象类，_make_trait 未实现；应该选择描述实际方向和传输语义的具体 op。构造 trait、生成 PTX 与 GPU 执行是不同证据。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L82-L101)

<a id="old-gdn-decode-pitfalls-6"></a>

**把 K 维拆给多个 warp 为什么没有缩短时间？**  原跨 warp shared 归约要写中间量、同步再读。旧窗多 warp 409 µs，比单 warp 395 µs 略慢；更多 warp/CTA 也会消耗驻留预算。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L102-L119)

<a id="old-gdn-decode-pitfalls-7"></a>

**流式状态更新的 L1 命中越高越好吗？**  原 T=1 窗见 L1 hit 81%、memory throughput 411 GB/s、L2 接近 96% 而 DRAM 约 34%。复用的 scale/状态与流式大数组应拆开看；单个总命中率不保证访存接近 HBM 上限。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L120-L140)

<a id="old-gdn-decode-pitfalls-8"></a>

**手工设置 mbarrier 后 kernel 不返回，能否据此否定 TMA？**  旧作者的手工 TMA gate 超过 30 分钟被终止。逐槽核 init/expect_tx/phase、实际活动 warp 与发出 TMA 的线程，再用可复验的小输入验证；原挂起说明该配置未完成，不能推广成设备不支持 TMA。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L141-L171)

<a id="old-gdn-decode-pitfalls-9"></a>

**如何从 DSL 值拿到 MLIR 层对象？**  旧版 extract/get_value 路径要求 raw_value 的底层 ir.Value；把高层 value 直接送入引发 isinstance 断言。先检查用的是 DSL 数值还是底层 SSA。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L172-L192)

<a id="old-gdn-decode-pitfalls-10"></a>

**vector extract 缺哪个位置参数？**  该版 get_value/extract 还要分别传 coord 与 component，对应动态位置从调用接口单列；少传会给 missing dynamic_position 的 TypeError。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L193-L216)

<a id="old-gdn-decode-pitfalls-11"></a>

**把每 CTA 的 BV 加倍，哪些计数反向变化？**  作者在 V13 的约 87.7% Max BW 后将 BV 从 8 改 16，Max BW 约 87.24%、wall 相近，L1 hit 33%→53%。同卡峰值百分比、缓存复用和 wall 需要逐项核。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L217-L232)

<a id="old-gdn-decode-pitfalls-12"></a>

**recast_tensor 接收的是哪类 dtype？**  该原入口接 Numeric 元素类型；传 MLIR vector<4xf32> 触发 TypeError。要以合适的标量 dtype 与布局表达向量访问，并验证实际编译的访存形态。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L233-L265)

<a id="source-sm120-moe-data-prep-pitfalls"></a>

## SM120 MoE 准备：原子、排序与同步的代价

原项目是 SM120 的 GDN 或 MoE 算子。数据按旧作者所列卡、编译分支和输入保留。局部源码、静态资源、正确性和实机墙钟是不同证据。

<a id="old-sm120-moe-data-prep-pitfalls-1"></a>

**warp 内合并 atomicAdd 为何没改善 histogram？**  原 256 项 shared counter 的热点冲突可能跨 warp，__match_any_sync 只聚合同一 warp 内等键。V7→V8 的冲突 wavefront 比 68.52%→68.57%，MIO/ShortScoreboard 约 51%，wall 反慢 24.5%。区分每 warp 重复值与跨 warp bank 竞争。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-moe-data-prep-pitfalls.md?plain=1#L17-L55)

<a id="old-sm120-moe-data-prep-pitfalls-2"></a>

**排序 6144 个以上键为什么会慢于未完全合并的 scatter？**  原 V10 使 a_map 不合并比例 68%→61%，但绝对 sector 反升且排序指令数约 5.8 倍，端到端慢 41.5%。报告正确性/排序工作量与原 scatter 约 11.4 µs，不能只以百分比下降判断收益。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-moe-data-prep-pitfalls.md?plain=1#L56-L110)

<a id="old-sm120-moe-data-prep-pitfalls-3"></a>

**消掉 histogram 的 barrier 为何还能让整体退化？**  旧 V11-A 中 Warp Cyc/Issued Inst 44.11→25.12（约 −43%），但 occupancy 64%→21%，隐藏 long scoreboard 的能力下降，wall 慢 25.1%。V9 四路复制仅约 5 KB shared，在 T=6144 的 graph 窗约 24.61 µs，V7 约 24.62 µs。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-moe-data-prep-pitfalls.md?plain=1#L111-L176)

<a id="old-sm120-moe-data-prep-pitfalls-4"></a>

**哪些规则是架构上限，哪些是实际收益？**  每条 NCU Est. Speedup 假设其他代价不变；多种 stall 各达约 30% 时需联合看绝对 workload、寄存器、shared、原/候选 CTA 和独立 wall。V8/V10/V11-A 的三项失败与 V9 的资源受控试验保留各自输入、计数和版本，不能把建议的局部上限相加。 [该试验及原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-moe-data-prep-pitfalls.md?plain=1#L177-L247)

<a id="gdn-streaming-counters"></a>

## GDN decode 的高 L1/L2 命中能证明 DRAM 已饱和吗？

作者在 SM120 的 T=1 状态窗观察原路径 L1 hit 约 81%，约 411 GB/s、L2 throughput 约 96%、DRAM 仅约 34%。流式大数据和可复用的小 scale 应拆开；提高 L1 hit 不一定增加 HBM 带宽。明确 128-bit 对齐后使用合适的 cp.async GLOBAL 路径。V13 的 Max BW 约 87.7%，将 BV=8 改 16 后约 87.24%，L1 hit 33%→53%、wall 近似。旧项目的 L2 >95%、DRAM <50%、L1 >50% 属该 case 的排查条件。进一步调内联向量读取预计可多 1–3 个百分点，是待验估计。

[sm120-gdn-decode-cpasync-cache-mode.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/kernel-opt/cutedsl/sm120-gdn-decode-cpasync-cache-mode.md?plain=1#L7-L84) · [gdn-decode-pitfalls.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L122-L265) · [sm120-gdn-chunk-fwd-bf16-neumann-optimization.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-chunk-fwd-bf16-neumann-optimization.md?plain=1#L298-L350) · [sm120-gdn-decode-fp32state-bf16qkv-optimization.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-decode-fp32state-bf16qkv-optimization.md?plain=1#L17-L223)

<a id="sm120-nvfp4-persistent-contract"></a>

## 这一 persistent 实例实际使用多少 warp 和 shared？

旧 RTX PRO 5000 的 SM120 v43 persistent 用 110 CTA、每 CTA 288 threads（1 producer warp 加 8 consumer warp）、tile 128×128×128、4 stages、168 regs/thread，shared 约 74 KB。每 warp 每 k_block 用 2×8 个 m16n8k64 压缩算子。这个 SM120 路径采用 warp MMA 与显式 shared→register，不能套 SM100 的 TMEM 读写。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-nvfp4-persistent-gemm-pro5000-optimization.md?plain=1#L1-L30)

<a id="sm120-nvfp4-persistent-changes"></a>

## 从早期逐字节 scale 到后期四 stage，哪个改变了可用容量？

作者称原 scale tile 按分散布局存放时约有 8 倍占位；按实际 CTA 消费需要打包、以 Uint32 而非逐字节 LDS 读取，可释放每 stage 约 21 KB，才容得下 BLOCK_K=128 与4 stages。recast_tensor 视图必须放在会改变当前 stage 指针的动态迭代内，否则 alias 会指回旧槽；生产和消费的逻辑索引必须一致。 在该版，TMA 管 payload 并用 transaction barrier，scale 的 cp.async 属另一完成协议；单靠 PipelineTmaAsync 的 producer_commit 或随意把 cp.async.bulk/cp.async 的完成等同 TMA 会挂起或给约 1 的 rel_err。每轮 drain/交棒核相同 barrier、memory scope 与实际字节数。v40 尝试合作装 SF 加每 K 轮跨 warp 同步反慢约 4%。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-nvfp4-persistent-gemm-pro5000-optimization.md?plain=1#L31-L70)

<a id="sm120-nvfp4-persistent-performance"></a>

## 同一 4096³ 中 v43 与 CUTLASS 用什么分子比较？

4096³ 的作者表 v15/v32/v38/v43/CUTLASS 为 66/338/426/581/808 TFLOP/s，v43/V15≈8.80，v43/CUTLASS≈71.9%；文中“约 8.7×、71%”保原近似。v43 rel_err 6.2e−7。该窗 L2 throughput 约94%，Tensor pipe util 由29%升到56%，issue active 从一种中间方案的27%到21%。这些不是独立证明瓶颈唯一原因的计数。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-nvfp4-persistent-gemm-pro5000-optimization.md?plain=1#L71-L95)

<a id="sm120-nvfp4-persistent-future"></a>

## 尚未实施的 pingpong 或预取可算作多大收益？

原五维 layout 把 k_block 插成内部维，切出表面同为 16×32 的视图不保证 ldmatrix 的实际 stride/lane 映射兼容，作者报约 5e−3 rel_err。手工将 K tile 再做寄存器预取会改变活区与数据顺序，4096³ 的特定试验 rel_err 约 3.8e−4；应先比完整结果再谈流水。 原作者把 pingpong、进一步细分数据角色等列为后续方案；未提供同一完整构建/数值与计时的，不能计入 v43 的成绩。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-nvfp4-persistent-gemm-pro5000-optimization.md?plain=1#L96-L151)

<a id="sm120-nvfp4-errors-sf"></a>

## 为什么将 recast 移出循环可能取错 stage？

作者称原 scale tile 按分散布局存放时约有 8 倍占位；按实际 CTA 消费需要打包、以 Uint32 而非逐字节 LDS 读取，可释放每 stage 约 21 KB，才容得下 BLOCK_K=128 与4 stages。recast_tensor 视图必须放在会改变当前 stage 指针的动态迭代内，否则 alias 会指回旧槽；生产和消费的逻辑索引必须一致。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/nvfp4-gemm-pitfalls.md?plain=1#L1-L61)

<a id="sm120-nvfp4-errors-protocol"></a>

## TMA 与 cp.async 的完成可以用同一 commit 修复吗？

在该版，TMA 管 payload 并用 transaction barrier，scale 的 cp.async 属另一完成协议；单靠 PipelineTmaAsync 的 producer_commit 或随意把 cp.async.bulk/cp.async 的完成等同 TMA 会挂起或给约 1 的 rel_err。每轮 drain/交棒核相同 barrier、memory scope 与实际字节数。v40 尝试合作装 SF 加每 K 轮跨 warp 同步反慢约 4%。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/nvfp4-gemm-pitfalls.md?plain=1#L62-L99)

<a id="sm120-nvfp4-errors-fragment"></a>

## 哪一种看似相同的 tile 仍会给出错误结果？

原五维 layout 把 k_block 插成内部维，切出表面同为 16×32 的视图不保证 ldmatrix 的实际 stride/lane 映射兼容，作者报约 5e−3 rel_err。手工将 K tile 再做寄存器预取会改变活区与数据顺序，4096³ 的特定试验 rel_err 约 3.8e−4；应先比完整结果再谈流水。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/nvfp4-gemm-pitfalls.md?plain=1#L100-L145)

<a id="sm120-nvfp4-errors-check"></a>

## 复测的资源、同步与结果怎样一起保存？

旧 RTX PRO 5000 的 SM120 v43 persistent 用 110 CTA、每 CTA 288 threads（1 producer warp 加 8 consumer warp）、tile 128×128×128、4 stages、168 regs/thread，shared 约 74 KB。每 warp 每 k_block 用 2×8 个 m16n8k64 压缩算子。这个 SM120 路径采用 warp MMA 与显式 shared→register，不能套 SM100 的 TMEM 读写。 4096³ 的作者表 v15/v32/v38/v43/CUTLASS 为 66/338/426/581/808 TFLOP/s，v43/V15≈8.80，v43/CUTLASS≈71.9%；文中“约 8.7×、71%”保原近似。v43 rel_err 6.2e−7。该窗 L2 throughput 约94%，Tensor pipe util 由29%升到56%，issue active 从一种中间方案的27%到21%。这些不是独立证明瓶颈唯一原因的计数。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/nvfp4-gemm-pitfalls.md?plain=1#L146-L158)

<a id="sm120-pipeline-history-groups"></a>

## CooperativeGroup 的人数和 mbarrier 的数量分别怎样算？

旧 4.4.2 说明中 Agent.Thread 的 size 是实际参与人数。每 stage 的 full/empty 各占一个 8 B mbarrier，两 stage 合计 32 B；16 套不重叠实例需 512 B，不等于 16 个实例共享同一槽。单 CTA 条件下 signaling thread 的 lane 选择用 lane-in-warp 与 cluster shape 比较，不能把全 CTA 只有 tidx=0 当作 API 的通用条件。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-pipeline-tma-async-api-notes.md?plain=1#L1-L50)

<a id="sm120-pipeline-history-three"></a>

## 三个放弃 warp specialization 的方案哪些实际可用？

D-1 中所有 16 个 warp 同产同消，共享同一 PipelineTmaAsync；旧作者实际挂起，与后面一度写“可行”的说法冲突。D-2 每 warp 各用独立 pipe/storage 是未验证设计；D-3 在原报告中已排除。不同 warp 的 elect_one、byte count/phase、consumer group、empty/full 计数都必须与各次 TMA 配对。不要以能构造对象替代完整设备运行。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-pipeline-tma-async-api-notes.md?plain=1#L51-L142)

<a id="sm120-pipeline-history-tested"></a>

## 验证过的 warp-specialized TMA 是否对短工作都更快？

原可运行方案分生产 warp 做 acquire/发起对应 TMA、消费者等 barrier 后处理并 release。旧 GDN 的 8 KB tile、192 串行 chunk 例虽数值通过，1.1047→1.7119 ms、约慢55%；同步和分工开销可能盖过传输收益。相同形状的 cp.async 仍是有效对照。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-pipeline-tma-async-api-notes.md?plain=1#L143-L213)

<a id="sm120-pipeline-history-limits"></a>

## 独立融合量化接近 memcpy 上界时，下一试验应先回答什么？

该窗旧 V0/V1/V2 被判在同规模 memcpy 实测上界附近（约91.9%）。若把量化真正融入 attention，可能直接消掉中间写回，与继续调整单独 kernel 的方案分界不同。可先固定新 shape、基线与实际编译/正确性，未实施方案继续标为计划。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-pipeline-tma-async-api-notes.md?plain=1#L214-L253)

<a id="sm120-source-gdn-cache"></a>

## T=1 时何种地址与等待顺序满足 V13 的 128 位 cp.async？

V7 连续 2 个 FP32 只有 8 B，V8 的 4 个有 16 B。先核真实指针与行步长的 16 字节对齐，再对 from_dlpack 声明 assumed_align=16；切片偏移仍要单验。CopyG2SOp 的 GLOBAL 模式用 128 位 cp.async，commit 后做独立 Q/K/V 加载与 L2 norm，再 wait_group(0)、CTA barrier、shared→register。V9 的 64 位形式被该版本拒绝，V10 的手动 mbarrier 挂起，V11 标量 cg 却耗 637 µs，V12 遇 IR 索引约束。L1 旁路仍允许 L2 服务，不保证流量全来自 DRAM。

[sm120-gdn-decode-cpasync-cache-mode](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/kernel-opt/cutedsl/sm120-gdn-decode-cpasync-cache-mode.md?plain=1#L3-L74) · [sm120-gdn-decode-fp32state-bf16qkv-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-decode-fp32state-bf16qkv-optimization.md?plain=1#L91-L241)

<a id="sm120-source-gdn-window"></a>

## GDN decode 在哪些 batch 与 FLA 相当？

V13 在 B=32/64/128 报 122/246/491 µs，对照 FLA 为 120/247/494 µs；在 B=1/8 则为 55/54 对 29/30 µs。约 1040 GB/s 除以独立拷贝 1032 GB/s 可略超 100%，NCU 的 Speed-of-Light memory throughput 百分数用另一个分母，也不能代替具名 DRAM 指标。V14 抽象 CopyOp 未完成，V15 改 ht store 仍为 246 µs，V16 加倍 BV 为245 µs，V17 改归约为246 µs，V18 在向量提取后遇非法指令。改宿主启动或全量 TMA 是后续设想；该表只验收作者所列工况。

[sm120-gdn-decode-cpasync-cache-mode](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/kernel-opt/cutedsl/sm120-gdn-decode-cpasync-cache-mode.md?plain=1#L74) · [gdn-decode-pitfalls](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L3-L8) · [sm120-gdn-decode-fp32state-bf16qkv-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-decode-fp32state-bf16qkv-optimization.md?plain=1#L3-L257)

<a id="sm120-source-chunk-input"></a>

## chunk GDN 的三段工作和状态比较如何定义？

B=1,T=6144,H=16,HV=32,K=V=128，BF16 输入与输出、FP32 累加与状态。基线每次执行 K0 的 Q/K 归一化与 KK、K_inv 的 Neumann inverse 与 gated QK、K1 的顺序 chunk 扫描并融合输出。directional 输入、output_final_state=True、同进程 FLA、无预处理缓存；输出和 final_state 分别核。V113 P50 0.5316 ms 对 FLA 约 0.804 ms，rel_err 0.009174309，state_rel_err 0.00399448。旧 V31 或无 final_state 的读数不能代替这个窗口。

[gdn-chunk-fwd-pitfalls](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L3-L11) · [sm120-gdn-chunk-fwd-bf16-neumann-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-chunk-fwd-bf16-neumann-optimization.md?plain=1#L3-L361)

<a id="sm120-source-chunk-feeders"></a>

## K1 的访存、活期与 Neumann 运算怎样配合？

先将 t 外置减少跨 v 的 K/decay 活区，chunk-O 融入 K1 保留 acc_qS；BF16 的 128 位 cp.async 每组 8 元素，K=128 加 8 的 stride 保持行首对齐，使用 (B,H,T,K) 子视图。小 tile 的 TMA/warp-specialization 增加协议成本。M 与 GQK 成对 staging，V 也继续 staging。V19 用 LDSM 喂 MMA，随后四个 state fragment 驻寄存器，R2S/STSM 逐步替代标量 store，直接输出 32-bit 通过，原布局的 64/128-bit 未通过。V29 0.6859 ms，V30 改直接全局 V 虽正确却为 0.7200 ms。

[gdn-chunk-fwd-pitfalls](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L644-L663) · [sm120-gdn-chunk-fwd-bf16-neumann-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-chunk-fwd-bf16-neumann-optimization.md?plain=1#L133-L350)

<a id="sm120-source-chunk-reuse"></a>

## 何时可改乘法结合顺序、复用 B 并使用 Bx2？

V31 将 Σ(K·decay)·v_new 改写为 ΣK·(decay·v_new)，保留状态累加与 FP32 参考检查，省掉 K-decay scratch；转置 sK 须匹配 transpose=True LDSM atom。V113 对同一 kk 的 K*S/Q*S 复用 sS 的 B，对四个 state 片段复用 sNK_A 的 B。T=6144 非尾用 Bx2，尾部/STATE_SPLIT 用独立 B4 launcher；把两种 atom 放入同一条件选择时 T=50000 出错。GLOBAL→STREAMING 的 rel_err=0.01662843 超过 0.01。

[gdn-chunk-fwd-pitfalls](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L644-L663) · [sm120-gdn-chunk-fwd-bf16-neumann-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-chunk-fwd-bf16-neumann-optimization.md?plain=1#L3-L350)

<a id="sm120-source-chunk-time"></a>

## 剩余延迟能从 NCU 和 nsys 分别读出什么？

K1 的 256-block 网格、128 threads、72 regs/thread、30.46 KiB 动态 shared、0.78 waves/SM 配合串行 chunk 扫描。V122 计数窗 K0 的 DRAM 带宽约 908.50 GB/s，K1 的 L2 流量 1.62 GB、命中 91.32%、约 2.87 TB/s。NCU 重放时长不能代替严格 P50 或 nsys 的同次调用时长。TMA 后续 harness 在计时前因 misaligned address 失败且缺 final_state；为 M/GQK 改 L2 access window 的三个正确试验为 0.5737/0.5805/0.5759 ms，均慢于接受版本。更宽写回和跨 chunk 的前缀算法尚需另验。

[gdn-chunk-fwd-pitfalls](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-chunk-fwd-pitfalls.md?plain=1#L644-L663) · [sm120-gdn-chunk-fwd-bf16-neumann-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-chunk-fwd-bf16-neumann-optimization.md?plain=1#L59-L331)

<a id="sm120-source-gdn-decode"></a>

## T=1 的 GDN 为什么按 V 分给 warp？

每 CTA 取 n、hv 和 V chunk，归一化 Q/K，状态乘 exp(g)，算 hk=stateᵀk 及 v_new=β(v−hk)，以 k⊗v_new 更新状态后输出 stateᵀq 和 ht。FP32 状态每次均读写。V3→V5 分 K 后寄存器降到 40、占用从 38% 升到 96%，但三次跨 warp shared 归约使时间达 409 µs。V6 按 V 分离使归约留在 warp 内，约 389 µs；V1/V2/V3 为 396/395/395 µs。

[gdn-decode-pitfalls](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/gdn-decode-pitfalls.md?plain=1#L3-L8) · [sm120-gdn-decode-fp32state-bf16qkv-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-decode-fp32state-bf16qkv-optimization.md?plain=1#L3-L88)

<a id="historic-quantitative-headings"></a>

## 旧标题里的速度、百分比和资源如何回到同一次比较？

下列历史标题包含独立数字、分母或容易误读的结论。保留原作者的版本标签和单位，回同节的测试输入、正确性与对照方法解释。

<details>
<summary>sm120-moe-data-prep</summary>

原卡/版本限定。MoE 是 CUDA Graph 时长或 NCU 子窗；独立量化以 1099 GB/s D2D 为参考，读写比改变时可超过同一 memcpy 分母。D=256 的融合仍是计划，99 KB 是原例资源上限。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-e6a962ccb0ef20"></a>3. V7 contention-free scatter (the V6→V7 jump, -14.2%) | [L45](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/kernel-opt/cutedsl/sm120-moe-data-prep.md?plain=1#L45-L50) |

</details>

<details>
<summary>sm120-moe-data-prep-pitfalls</summary>

原卡/版本限定。MoE 是 CUDA Graph 时长或 NCU 子窗；独立量化以 1099 GB/s D2D 为参考，读写比改变时可超过同一 memcpy 分母。D=256 的融合仍是计划，99 KB 是原例资源上限。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-8c9a678db1afa3"></a>1. `__match_any_sync` warp-aggregated smem atomicAdd regressed at low duplicate rates (V8, +24.5%) | [L17](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-moe-data-prep-pitfalls.md?plain=1#L17-L22) |
| <a id="old-heading-34c5c1b7594c4e"></a>2. Sorting over 6144+ keys — 5.8× instruction inflation dominates the coalescing win (V10, +41.5%) | [L56](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-moe-data-prep-pitfalls.md?plain=1#L56-L61) |
| <a id="old-heading-97a178e61f55d8"></a>3. Warp-specialization in barrier-bound histogram → occupancy collapse (V11-A, +25.1%) | [L111](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-moe-data-prep-pitfalls.md?plain=1#L111-L116) |

</details>

<details>
<summary>sm120-fused-rmsnorm-gated-pitfalls</summary>

原卡/版本限定。MoE 是 CUDA Graph 时长或 NCU 子窗；独立量化以 1099 GB/s D2D 为参考，读写比改变时可超过同一 memcpy 分母。D=256 的融合仍是计划，99 KB 是原例资源上限。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-17754cd8a83719"></a>4. &quot;% of memcpy ceiling &gt; 100 %&quot; is **real**, not a measurement artifact, when R:W ≠ 1:1 | [L98](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/triton/sm120-fused-rmsnorm-gated-pitfalls.md?plain=1#L98-L103) |

</details>

<details>
<summary>sm120-fused-fa-epilogue-nvfp4-bf16-optimization</summary>

原卡/版本限定。MoE 是 CUDA Graph 时长或 NCU 子窗；独立量化以 1099 GB/s D2D 为参考，读写比改变时可超过同一 memcpy 分母。D=256 的融合仍是计划，99 KB 是原例资源上限。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-f902da1b4d55b9"></a>DRAM utilization vs memcpy ceiling (1099 GB/s @ ≥115 MB) | [L269](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L269-L274) |

</details>

<details>
<summary>sm120-moe-data-prep-optimization</summary>

原卡/版本限定。MoE 是 CUDA Graph 时长或 NCU 子窗；独立量化以 1099 GB/s D2D 为参考，读写比改变时可超过同一 memcpy 分母。D=256 的融合仍是计划，99 KB 是原例资源上限。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-1600b8f5b86e95"></a>Performance baseline (CUDA event timing, T=6144, µs) | [L63](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-moe-data-prep-optimization.md?plain=1#L63-L68) |

</details>

<details>
<summary>v3-fa-fusion-deferred-plan</summary>

原卡/版本限定。MoE 是 CUDA Graph 时长或 NCU 子窗；独立量化以 1099 GB/s D2D 为参考，读写比改变时可超过同一 memcpy 分母。D=256 的融合仍是计划，99 KB 是原例资源上限。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-1cd039e1437736"></a>§3 SMEM budget (D=256, sm_120 99 KB) | [L37](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/v3-fa-fusion-deferred-plan.md?plain=1#L37-L42) |

</details>

<details>
<summary>sm120-fused-rmsnorm-gated-bf16-optimization</summary>

原卡/版本限定。MoE 是 CUDA Graph 时长或 NCU 子窗；独立量化以 1099 GB/s D2D 为参考，读写比改变时可超过同一 memcpy 分母。D=256 的融合仍是计划，99 KB 是原例资源上限。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-a7e2ac432384de"></a>§6 Why V1 / V2 were 4× slower — the actual bottleneck | [L145](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/triton/sm120-fused-rmsnorm-gated-bf16-optimization.md?plain=1#L145-L150) |

</details>
