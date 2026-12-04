# TMEM load/store · 由访问形状和重复数确定寄存器字数

先区分地址寄存器和数据寄存器。把实际 atom 的重复数加倍时，地址仍然只有一个接口字；数据分片的长度会变，16b 打包方式也不能靠源变量名判断。

<a id="register-count"></a>

### 每个参与 lane 需要几个 32 位数据字

在固定 SM100 CuTe 头中，src/dst 的寄存器别名是 32 位接口字。对 LOAD，S 是一个 32 位 TMEM 地址，D 是读出的字；对 STORE，D 是地址，S 是写入的字。下表是该版 148 个 LOAD/STORE 模板中实际验证的组合，R 为重复数。

| datapath 数 | 每模式位宽 | 此头里的 R | 每 lane 的数据寄存器字数 |
|---|---|---|---|
| 16 | 32 | 1, 2, 4, 8, 16, 32, 64, 128 | 1 × R |
| 16 | 64 | 1, 2, 4, 8, 16, 32, 64, 128 | 1 × R |
| 16 | 128 | 1, 2, 4, 8, 16, 32, 64 | 2 × R |
| 16 | 256 | 1, 2, 4, 8, 16, 32 | 4 × R |
| 32 | 32 | 1, 2, 4, 8, 16, 32, 64, 128 | 1 × R |

16dp×32b 是要注意的反例：实际 PTX 为 16x32bx2，小半片有两份，R=1 仍是一个数据字而不是半个字。16dp×256b 的 R=1 则给四个字。同规格名尾带 _16b 的 pack/unpack 会改变 16 位分量如何装进字，不能仅凭字数判断元素解释。完整图块的逻辑 dtype、lane 参与、TMEM 地址与 wait::ld/wait::st 各自核验。[16x32bx2 的真实 PTX 和立即数](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/copy_sm100.hpp#L2652-L2670) · [16dp×256b 的 store](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/copy_sm100.hpp#L4124-L4150) · [反向 store 的地址与数据](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/copy_sm100.hpp#L6158-L6175)

[返回TMEM load/store 专题](b300-blockscaled-gemm-layout.md#atom-selection) · [GPU Wiki 目录](../../README.md)

<a id="old-condition-0574542fd1a5"></a>

### Hopper 的寄存器 fragment 迁到 SM100 时要改哪一个槽？

WGMMA 的寄存器累加器迁到 SM100 时，使用 tcgen05.mma 和 TMEM 累加器；SS 的 A、B 均来自 SMEM descriptor iterator，不需要给这两个槽增加显式 SMEM→寄存器 copy atom。TS 的 A 来自 TMEM。支持窄格式、块缩放、CTA pair 的能力要依具体 atom；桌面 SM120 另选实现。单一 elected thread 可以发出该 MMA。系列目录与迁移目标只提供出处。

[教程原段 3–35](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-cutedsl-sm100.md?plain=1#L3-L35) · [教程原段 3–31](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-gemm-tensor-memory.md?plain=1#L3-L31) · [固定实现中的 DescriptorIterator](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_traits_sm100.hpp#L312-L319)

<a id="old-condition-a250480e754c"></a>

### 如何识别 1SM、2SM 的分片、多播与分配器？

ThrLayoutVMNK 的 atom 参与者数为 1 或 2；两 CTA 沿 M 配对时 cluster M 必须可成对。教材的范围 M=64–128 / 128–256 依所选变体。1Sm/2Sm schedule 配相应 TMEM 分配器，SM90_TMA_LOAD 或 SM100_TMA_2SM_LOAD 分别有 multicast 版本。先将 cluster layout 按 AtomThrID 做 tiled_divide，再由 CTA 坐标计算 peer/multicast mask；mask 需与实际接收 CTA 和传输字节一致。

[教程原段 45–240](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-cutedsl-sm100.md?plain=1#L45-L240) · [固定实现中的 Allocator2Sm](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/tmem_allocator_sm100.hpp#L115-L122)

<a id="old-condition-7d6c3254e08f"></a>

### 可否只让 A 在运行时选 F4/F6/F8？

该 SM100 collective 要求 A、B 同时静态或同时是运行时类型；一动一静触发 static_assert。动态时采用 type-erased 4/6/8-bit 载体，运行时把 format 的低 3 位写入 idesc 的 a_format、b_format 字段。原枚举中的 E4M3=0、E5M2=1、E2M3=3、E3M2=4 等编码要按同版枚举；运行时选择的只是已支持的格式。 同版枚举还有 E2M1=5、INVALID=7；a_format 在位 [7,10)，b_format 在 [10,13)。

[教程原段 75–89](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-cutedsl-sm100.md?plain=1#L75-L89) · [教程原段 274–314](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-quantization-block-scaled.md?plain=1#L274-L314) · [固定实现中的 IsRuntimeDataTypeA](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp#L133-L140)

<a id="old-condition-779bc687f946"></a>

### TMEM 资源的分配、基址和释放要怎样配对？

128 行×512 列×32 bit=256 KiB。按指令允许的列数分配，最小 32 列；分配 warp 令硬件把 32 位 TMEM 地址写入共享返回槽。将此基址写入 accumulators.data()，经同步再由 MMA/读出者使用。按 1Sm/2Sm 选择匹配的 allocator；relinquish_alloc_permit 是归还分配许可，实际 free 还需等待所有读者。原教程另列编译器的 tensor-memory-access-check 调试开关。 旧例编码高 16 位为 lane/数据路径域、低 16 位为 column 域；不是普通字节指针。列数取 32–512 的 2 的幂，配对执行与释放按 allocator 的参与 warp 协议。同一 warpgroup 中各 warp 的显式读写有各自的 32 条数据路径。

[教程原段 98–141](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-cutedsl-sm100.md?plain=1#L98-L141) · [教程原段 35–142](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-gemm-tensor-memory.md?plain=1#L35-L142) · [固定实现中的 relinquish_alloc_permit](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/tmem_allocator_sm100.hpp#L104-L111)

<a id="old-condition-49e82547ed1a"></a>

### 哪一个阶段通知 epilogue 可以读累加器？

AccumulatorPipelineStageCount 形成 accumulator 的 stage 维；MMA 可在另一 stage 计算的前提是前一使用者已归还相应列。PipelineUmmaAsync 的 producer_commit 在 1SM 发出 umma_arrive，在 2SM 对 tmem_sync_mask 发 multicast arrive，再推进 producer state。epilogue 读完前不能重新占用同一 stage。

[教程原段 146–183](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-cutedsl-sm100.md?plain=1#L146-L183) · [固定实现中的 umma_arrive_multicast_2x1SM](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/pipeline/sm100_pipeline.hpp#L262-L269)

<a id="old-condition-6db689e7ae76"></a>

### CLC fetch 的第一次和后续 tile 分别来自哪？

第一次由 blockIdx 提供；后续调度 warp 先等 load 方让出 throttle，再取空 response slot 并发 query。该响应 16 B，pipeline 深度来自 SchedulerPipelineStageCount，旧例选 3。参与方等对应 full phase、读成功标志和坐标，最后 release。取消失败时不得把响应当有效新 tile。

[教程原段 263–311](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-cutedsl-sm100.md?plain=1#L263-L311) · [固定实现中的 PipelineCLCFetchAsync](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/pipeline/sm100_pipeline.hpp#L919-L926)

<a id="old-condition-42356e09857f"></a>

### 同一 CTA 的五种 warp 角色如何判断参与？

例将 MMA、调度、A/B load、epilogue load 与 epilogue 分开。各角色按原 warp 序号分流，CTA 总线程数由各角色的线程预算求和。2SM 发起还要满足 leader 条件；线程属于 MMA warp 本身不足以发第二次指令。 该 kernel 枚举按 0 MMA、1 Sched、2 MainloopLoad、3 EpilogueLoad、4 起 Epilogue；前四项各 32 个线程，最后一组来自 CollectiveEpilogue::ThreadCount。

[教程原段 319–359](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-cutedsl-sm100.md?plain=1#L319-L359) · [固定实现中的 WarpCategory](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp#L232-L239)

<a id="old-condition-e5e07ac13e24"></a>

### 非静态 cluster 的 fallback 要替换什么？

IsDynamicCluster 由 ClusterShape 是否静态决定，宿主为主/备 cluster 构造各自 A/B TMA descriptor。device 依据实际 cluster shape 选择成套布局和描述，不能仅改变 launch 数。尾波和并发可改变可调度资源；块缩放例对各维≤4 的限制来自该多播配置，需在相应 builder 再核。

[教程原段 377–418](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-cutedsl-sm100.md?plain=1#L377-L418) · [固定实现中的 is_fallback_cluster](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp#L340-L347)

<a id="old-condition-124278edc2e2"></a>

### 为什么不能把 SM100 的 K 形状直接给 SM120？

旧文所述 SM100 legacy 例以 4×MMA_K 填 K，非块缩放窄格式示例 K=128，其合法 layout 取决于 atom。SM120 例以寄存器 MMA 消费，需显式 shared→register copy；F8/F6/F4 的 unpacksmem 载体影响 TMA internal element、共享占用与 copy atom。合作与 ping-pong 路径不同，旧例给的 load/math 寄存器预算属于其 kernel；形状应以对应 SM120 builder 的约束检查。 旧源码示例 LoadRegisterRequirement=40、MmaRegisterRequirement=232，两项作用于不同参与者。SM100 与 GeForce SM120 的编译目标和指令支持须分别检查。

[教程原段 431–508](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-cutedsl-sm100.md?plain=1#L431-L508) · [固定实现中的 TmaInternalElementA](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm120_mma_tma.hpp#L163-L170)

<a id="old-condition-d333a4d92ce4"></a>

### SM100_MMA_F16BF16_SS 的 M/N/K 和数据源怎样读？

以该单 CTA dense 形式为例，M=64 可取 N 的 8 倍数，M=128 取 16 的倍数，N≤256，K=16。分别核指令描述和 A/B 的 shared descriptor。F16BF16 标记输入类别，SS 表示 A/B 均为 SMEM，TS 改变 A。ThrID 表示 atom 的 CTA 参与者，其含义不同于每 lane 的内存读出分布。

[教程原段 55–90](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-gemm-tensor-memory.md?plain=1#L55-L90) · [固定实现中的 SM100_MMA_F16BF16_SS](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_traits_sm100.hpp#L1092-L1099)

<a id="old-condition-6f01a2118315"></a>

### 何时从 CTA 级 MMA 切回 warp 级 tcgen05.ld？

取得 MMA 完成通知后，按 tcgen05.ld 的 lane/值分布从 TMEM 到寄存器。一个 warp 必须一致执行；操作形状中的行数与位宽决定一次取的数据，随后按所在 warp 可达的数据路径及 tile 划分输出。ld、st 和 cp 的方向不同；读回后还需遵守 ld 完成协议。 tcgen05.cp 将相应 SMEM 表示送至 TMEM，st 从寄存器写入，ld 才向寄存器读出；一个 warp 的 32 条数据路径不等于一次指令都读取 32 个完整行。

[教程原段 70–132](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-gemm-tensor-memory.md?plain=1#L70-L132) · [固定实现中的 make_tmem_copy](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L301-L308)

<a id="old-condition-d8ad466b4b15"></a>

### 简单 UMMA GEMM 第一个 K-block 为什么用 ScaleOut::Zero？

示例先取 CTA 对应局部 tile 和 MMA 分片，以相容 swizzle 放入 SMEM，make_fragment 从布局产生描述，TMEM 指针 stride 中的 65536 表示地址行域。首 K-block 令输出覆盖旧内容，后续用累加模式。发起后以 mbarrier 完成协议交给读方。单 SM、1×1×1 cluster 的例子不能推出双 CTA 或低精度支持。

[教程原段 94–151](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-gemm-tensor-memory.md?plain=1#L94-L151) · [固定实现中的 ScaleOut::Zero](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L261-L268)

<a id="arch-case-062574274d93"></a>

### 同一 TMEM 能存几个 128×256 的 FP32 accumulator？

单片 128×256×4=128 KiB，SM100 TMEM 128×512×4=256 KiB，以该形状紧凑放置时两片恰占满；再放 scales 或另一 accumulator 要重算列。tcgen05.ld/st/cp 支持不同方向，TMEM 不是只能被 MMA 接触。发布 accumulator 前要等完成，读完再归还；free 与 release allocation permit 分开。不能由迁到 TMEM 推出一律少 50% 寄存器，寄存器仍承载转换、地址和读出片段。 旧例 H100 按每线程 174 个寄存器×128=22,272，仅寄存器的 floor(65536/22272)=2。另一 SM100 例 29×256=7424 允许最多 8 CTA，但每个 CTA 的累加器需 256 列，512 列仅容 2 份；实际还受 shared、cluster 和分配粒度限制。4/30/200 cycles 是旧估计，未给访存采样。

[旧章 tcgen05-mma-tmem L11–52](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/tcgen05-mma-tmem.md?plain=1#L11-L52) · [旧章 register-to-tmem L5–426](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/migration/register-to-tmem.md?plain=1#L5-L426) · [旧章 double-buffering L5–139](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/double-buffering.md?plain=1#L5-L139) · [固定源码 tmem_allocator_sm100.hpp L58](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/tmem_allocator_sm100.hpp#L58-L66)

<a id="arch-case-10e2e3d7f21e"></a>

### AB 的 shared 环与 D 的 TMEM 双缓冲为何要分配不同 state？

A/B 充填与 MMA 的消费保护 shared 库存；MMA 与 epilogue 保护 TMEM 的结果列。两条环可能级数不同，必须各自推进 index/phase，并等本缓冲最后的 reader。旧例让输出从 TMEM 经寄存器做转换、按需要经 shared TMA 写出，不能把跨阶段 overlap 理解成同时覆盖同一 tile。Hopper 累加器多占寄存器，SM100 epilogue 的显式 load 也会形成带宽/寄存器压力。

[旧章 register-to-tmem L228–361](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/migration/register-to-tmem.md?plain=1#L228-L361) · [旧章 double-buffering L144–234](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/double-buffering.md?plain=1#L144-L234) · [旧章 epilogue-fusion L53–108](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/epilogue-fusion.md?plain=1#L53-L108) · [固定源码 sm100_mma_warpspecialized.hpp L62](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp#L62-L70)

<a id="arch-case-d4f8c4c0975e"></a>

### WGMMA 到 tcgen05 的迁移需要重做哪四种映射？

核该 MMA 变体是 SS、RS 还是 TS；只有描述符输入才可省掉相应寄存器 load。再核 cluster 1CTA/2CTA、shared major 与 swizzle、TMEM 的 accumulator 地址和读出线程到输出的映射；最后把 WGMMA commit/wait 更换为所选 UMMA 的完成通知。2CTA 协作需要匹配的 cluster/peer mask；每 SM 的 TMA 并行不保证用户带宽翻倍。64 B→128 B swizzle 是旧例的布局选择，不能作为所有 Blackwell 操作数的迁移规则。

[旧章 two-cta-cooperation L15–31](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/two-cta-cooperation.md?plain=1#L15-L31) · [旧章 wgmma-to-tcgen05 L5–367](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/migration/wgmma-to-tcgen05.md?plain=1#L5-L367) · [固定源码 04_mma_tma_2sm_sm100.cu L153](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L153-L161)

<a id="arch-case-69a032087d2b"></a>

### 手写 PTX 与 CuTeDSL 伪码怎样落到同一可核验实现？

示例从 MMA atom/SMEM descriptor、A/B copy atom 到 SMEM transaction barrier，取合适发起者提交 tcgen05 并在读出前等完成。DSL wrapper 名或字符串可生成 IR；要核最终目标靠编译命令、PTX/cubin 及 disassembly。旧教程“98% cuBLAS”是对某形状的记载，未随这段提供原设备结果。

[旧章 cuda-cpp L5–97](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/languages/cuda-cpp.md?plain=1#L5-L97) · [旧章 cute-dsl L3–96](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/languages/cute-dsl.md?plain=1#L3-L96) · [固定源码 01_mma_sm100.cu L261](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L261-L269)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>tcgen05.alloc.cta_group::1.sync.aligned %0, %1</code> | TMEM 分配、释放或交还分配权中的 alloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L10](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/languages/cuda-cpp.md?plain=1#L10-L16) |

</details>

<a id="arch-case-502052fb16b3"></a>

### GB202、GB100、B200 和 B300 分别能从哪种证据判断兼容性？

GB202 的图形 SM 整数/浮点通道描述不能推出数据中心 SM100 的 TC/TMEM；B200 的双 die、NV-HBI 与 L2 亦不能替代设备报告或具体 SKU 的规格。旧综述写互连 10 TB/s、L2 126 MB，其他旧文有不同容量口径，须按实际卡及厂商资料核。普通目标、family f 和 specific a 的 PTX/cubin 兼容条件不同，带架构专属 MMA 不能用“下一代一定可运行”概括。区分 GB100 架构、产品名和 CTA pair 的协作范围。

[旧章 blackwell-architecture-instruction-analysis L3–22](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L3-L22) · [旧章 blackwell-gpgpu-new-features-overview L3–36](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-gpgpu-new-features-overview.md?plain=1#L3-L36) · [旧章 blackwell-tensor-core-analysis-part1 L3–43](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-tensor-core-analysis-part1.md?plain=1#L3-L43)

<a id="arch-case-0bc650e281c5"></a>

### preferred cluster 与 CLC 在何时决定工作归属？

preferred/fallback 给运行时两套合法 cluster 形状，按资源和实际 launch 选用，大小必须符合该设备、函数、非便携 opt-in 与 fallback 的约束；“SM90A 一律 16”不是可移植规则。CLC 取消尚未开始的工作并返回坐标，不能把正在其他 SM 执行的 tile 搬走。有效回复后再迭代，静态 Hopper 持久方案则预先确定步长。 cluster size 4 与 18 个可用 SM 的旧图每 GPC 只能先排 16 个，剩 2 个；这是资源量化示例，不是每个设备必然出现的尾波。

[旧章 blackwell-architecture-instruction-analysis L47–78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L47-L78) · [旧章 blackwell-gpgpu-new-features-overview L43–66](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-gpgpu-new-features-overview.md?plain=1#L43-L66) · [旧章 cute-cutlass-blackwell-tensor-core-programming L47–49](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cute-cutlass-blackwell-tensor-core-programming.md?plain=1#L47-L49) · [固定源码 sm100_tile_scheduler.hpp L72](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/sm100_tile_scheduler.hpp#L72-L80)

<a id="arch-case-82d7bfbef090"></a>

### 哪些 TMEM 操作须整个 warp，哪些只需 elected 发起者？

实际 SM100 的 TMEM 总量为 128 数据路径×512 列×4 B=256 KiB，与 shared/RF 分开。tcgen05.mma 可单线程发起，ld/st 是 warp 对齐操作，alloc/dealloc 由所需参与 warp 执行，2CTA 时两 CTA 要按同一 group 协作。alloc 写回共享的 32 位基址，列数为允许的 2 的幂（32…512），使用结束后显式释放，relinquish 只归还分配许可。

[旧章 blackwell-architecture-instruction-analysis L84–141](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L84-L141) · [旧章 blackwell-tensor-core-analysis-part1 L47–65](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-tensor-core-analysis-part1.md?plain=1#L47-L65) · [旧章 cute-cutlass-blackwell-tensor-core-programming L3–43](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cute-cutlass-blackwell-tensor-core-programming.md?plain=1#L3-L43) · [固定源码 tmem_allocator_sm100.hpp L58](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/tmem_allocator_sm100.hpp#L58-L66)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 &#91;sMemAddr1&#93;, 32</code> | TMEM 分配、释放或交还分配权中的 alloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L129](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L129-L134) |
| <code>ld.shared.b32 taddr, &#91;sMemAddr1&#93;</code> | 从指定地址空间读取，返回类型及向量长度由后缀决定。 | [L129](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L129-L134) |
| <code>tcgen05.dealloc.cta_group::1.sync.aligned.b32 taddr, 32</code> | TMEM 分配、释放或交还分配权中的 dealloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L129](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L129-L134) |
| <code>tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 &#91;sMemAddr2&#93;, 32</code> | TMEM 分配、释放或交还分配权中的 alloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L136](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L136-L141) |
| <code>ld.shared.b32 taddr, &#91;sMemAddr2&#93;</code> | 从指定地址空间读取，返回类型及向量长度由后缀决定。 | [L136](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L136-L141) |
| <code>tcgen05.dealloc.cta_group::2.sync.aligned.b32 taddr, 32</code> | TMEM 分配、释放或交还分配权中的 dealloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L136](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L136-L141) |
| <code>tcgen05.dealloc.cta_group.sync.aligned.b32 taddr, nCols</code> | TMEM 分配、释放或交还分配权中的 dealloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L56](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-tensor-core-analysis-part1.md?plain=1#L56-L59) |

</details>

<a id="arch-case-a80f76442e0e"></a>

### 怎样从 tcgen05.ld/st/cp 的形状还原线程数据和复制方向？

例 .16x32bx2/.16x64b/.32x32b 的 repetition 可至 x128，.16x128b 至 x64，.16x256b 至 x32，具体以所选指令为准。warp 编号 mod 4 对应一组 32 条 TMEM 数据路径；.pack load 把两 16b 部分合到一个 32b 寄存器，.unpack store 作逆转换。tcgen05.cp 的方向是共享→TMEM，支持所列 warp 分布和窄格式展开；.32x128b、.64x128b、.128x128b 的形状/多播掩码不能互换。ld、st 各有自己的 wait。

[旧章 blackwell-architecture-instruction-analysis L146–180](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L146-L180) · [旧章 blackwell-tensor-core-analysis-part1 L69–96](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-tensor-core-analysis-part1.md?plain=1#L69-L96) · [固定源码 copy_sm100.hpp L375](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/arch/copy_sm100.hpp#L375-L383)

<a id="arch-case-2b136a9d05e8"></a>

### 同一组 A/B/C 指针能调用所有 tcgen05.mma kind 吗？

.kind::f16、tf32、i8、f8f6f4 与 block-scaled mxf8f6f4/mxf4/mxf4nvf4 各有独立 dtype、K、形状、scale 与对齐条件。普通 FP16 单 CTA 的 M=64 时 N 按 8 增长，M=128 按 16，N≤256；2CTA 与权重驻留变体另核。非块缩放 f8f6f4 的 dense K=32 与专用 mxf4 K=64/96 不能混认。SS/TS 的 A 来源及 D 输入使能也会改变指令。共享 stride/major/swizzle 必须能编码为描述符。

[旧章 blackwell-architecture-instruction-analysis L188–206](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L188-L206) · [旧章 blackwell-tensor-core-analysis-part1 L103–127](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-tensor-core-analysis-part1.md?plain=1#L103-L127) · [固定源码 mma_traits_sm100.hpp L1092](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_traits_sm100.hpp#L1092-L1100)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>tcgen05.mma.cta_group.kind &#91;d-tmem&#93;, a-desc, b-desc, idesc, { disable-output-lane }, enable-input-d {, scale-input-d}</code> | 第五代 tensor-core 异步矩阵操作。。 | [L103](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-tensor-core-analysis-part1.md?plain=1#L103-L107) |
| <code>tcgen05.mma.cta_group.kind &#91;d-tmem&#93;, &#91;a-tmem&#93;, b-desc, idesc, { disable-output-lane }, enable-input-d {, scale-input-d}</code> | 第五代 tensor-core 异步矩阵操作。。 | [L103](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-tensor-core-analysis-part1.md?plain=1#L103-L107) |

</details>

<a id="arch-case-1518ff2215df"></a>

### collector 的 fill/use/lastuse 与 block scale 是否共用同一份状态？

collector buffer 复用一种操作数，fill 载入、use 继续复用、lastuse 最后使用、discard 丢弃；这些修饰依对应 ws/collector 指令合法形式。block scale 另由 A/B 的 scale 地址提供分组比例，正确等式是 D←(scaled A)·(scaled B)+旧 D（若启用），不能把 D 再加两次。稀疏还需独立 metadata。跨线程时按数据流使用 mbarrier/同步前后 fence，TMEM ld/st 的本线程等待不能代 MMA 完成。

[旧章 blackwell-architecture-instruction-analysis L210–227](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L210-L227) · [旧章 blackwell-tensor-core-analysis-part1 L160–197](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-tensor-core-analysis-part1.md?plain=1#L160-L197) · [固定源码 mma_traits_sm100.hpp L1092](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/atom/mma_traits_sm100.hpp#L1092-L1100)

<a id="arch-case-823a4eb9adb2"></a>

### 多播 A、B 的线程块与发起 pair-MMA 的 CTA 是同一集合吗？

2D 输出 cluster 中沿 N 的 CTA 可复用 A，沿 M 的 CTA 可复用 B。按 cluster layout 和实际 rank 生成相应 multicast mask，期望字节需与每个 barrier 真实收到的事务对应。若为 2CTA，区分 pair 的两个 CTA、行/列多播接收者和 MMA leader；一组 CTA 可能参与拷贝而不独自发 MMA。例的数据流是 GMEM→SMEM→MMA/TMEM→寄存器→epilogue/GMEM。

[旧章 blackwell-architecture-instruction-analysis L235–352](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-architecture-instruction-analysis.md?plain=1#L235-L352) · [旧章 blackwell-gemm-thread-block-cluster L3–57](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-gemm-thread-block-cluster.md?plain=1#L3-L57) · [旧章 cute-cutlass-blackwell-tensor-core-programming L76–91](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cute-cutlass-blackwell-tensor-core-programming.md?plain=1#L76-L91) · [固定源码 03_mma_tma_multicast_sm100.cu L39](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu#L39-L47)

<a id="arch-case-d841c840cf08"></a>

### 2CTA 的 bit 0、leader 与完成通知怎样核对？

在该 CUTLASS cluster layout 中 rank^1 是 peer，偶数 rank 为 leader，前提是实际 cluster 按要求沿 M 成对。AtomThrID 的 size 2 用 tiled_divide 产生 (v,m,n,k)，256×256 例沿 M 平分输出。leader 对 pair 提交 cta_group::2，完成需使两个 CTA 对应的 barrier 都获得正确通知；A/B 的多播和 peer mask 是三个不同用途。相同 FLOP 下只对能共享的输入减少流量，不能把总算术强度无条件翻倍。

[旧章 blackwell-gemm-thread-block-cluster L61–111](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-gemm-thread-block-cluster.md?plain=1#L61-L111) · [旧章 blackwell-tcgen05-gemm-from-scratch L285–308](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L285-L308) · [固定源码 04_mma_tma_2sm_sm100.cu L39](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L39-L47)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>mov.b32 %0, %%cluster_ctarank</code> | 移动位表示；不做数值转换。 | [L292](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L292-L297) |

</details>

<a id="arch-case-af9606858766"></a>

### 16 个 FP4 或 FP6 进入 SMEM 后占什么空间？

GMEM 中 16×4 bit=8 B，16×6 bit=12 B。16U4_ALIGN16B / 16U6_ALIGN16B 的 shared 目标段为 16 B，分别填 8 B/4 B；随后 UTCCP 可按目标宽度展开进 TMEM。packed、padded 和 unpacked 是不同表示。受这些特殊 tensor-map 形式约束时，以固定 driver 文档、基址/外维 stride 和连续维长度的 builder 实检为准，不能以 16 B 对齐泛化所有格式。旧例列基址 32 B、连续维为 128 的倍数、interleave 与 swizzle，两个修饰字段不能混用。

[旧章 blackwell-tensor-core-analysis-part1 L133–154](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/blackwell-tensor-core-analysis-part1.md?plain=1#L133-L154) · [旧章 blackwell-gemm-low-precision L61–90](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-gemm-low-precision.md?plain=1#L61-L90) · [固定源码 sm100_mma_warpspecialized.hpp L133](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/sm100_mma_warpspecialized.hpp#L133-L141)
