# 分组 GEMM · 将全局 tile 还原到 expert 和局部坐标

持久化 grouped kernel 用少于总 tile 数的 CTA 在一个 launch 中处理多个问题。工作量取决于各问题的 tile 数及每 tile 的 K 规约长度；只看有几组不足以估尾波。

<a id="round-robin"></a>

## 用前缀和查某个 block 取哪个 tile

将各组的 tile 平铺到一个全局一维区间，CTA 使用自己的 block id 起步，每处理一次加 gridDim.x。例：三组各有 2、0、3 个 tile，前缀为 0、2、2、5。gridDim.x=2 时，CTA 0 取全局 0、2、4，即第一组局部 0、第三组局部 0、2；第二组没有有效工作。局部坐标再按该组 M/N 排布解码，不能拿总网格 M 代入。 [定版文档第 26–91 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/grouped_scheduler.md?plain=1#L26-L91)

<a id="triangle"></a>

## 对称 rank-2k 如何避免无效三角区

普通矩形 round-robin 会让部分 CTA 反复取到不用计算的上/下半区。下三角的方块可为第 i 行累计 i+1 个活动 tile；先由三角数确定工作编号 t 落入哪一行，再用 t 减去该行起点求列。3×3 的活动项顺序为 (0,0)、(1,0)、(1,1)、(2,0)、(2,1)、(2,2)。上三角交换宏观 i、j。非方形及不能整分的网格要核超出实际问题或三角区的 tile，不能把方阵简单推广。 [定版文档第 92–248 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/grouped_scheduler.md?plain=1#L92-L248)

<a id="visitor"></a>

## 哪些输入值得让 host 预先计算调度

默认 kDeviceOnly 由 warp 内每 lane 取一个问题，算它包含的 tile 数，再以 warp 前缀和建立各问题覆盖区间；命中当前全局 tile 的 lane 广播 problem_idx 和起始 tile。kHostPrecompute 预先为每个 block 保存一串 (problem_idx, problem_starting_tile)。当形状当前只在设备上可见，回传和预计算可能抵消收益；当 host 已有问题列表且可与其他 kernel 重叠，则可单独测这笔成本。各组 K 长度差异很大时，即使 tile 个数均分，CTA 的实际计算时间也会不同。按 K 排序后应核整批时长，短组与长组的新分配、调度开销和输出的组次序分别验。 [定版文档第 249–387 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/grouped_scheduler.md?plain=1#L249-L387)

[返回分组 GEMM 专题](launch-and-data-movement.md#geometry) · [GPU Wiki 目录](../../README.md)

<a id="problem-visitor-boundary"></a>

### 跨 GEMM 边界时哪个 tile 属于本 CTA

在旧 grouped `ProblemVisitor` 的轮转循环中，CTA 的工作序号从 `blockIdx.x` 开始，`advance(gridDim.x)` 跳至下一轮。三个 GEMM 若各有 2、5、1 个 tile，前缀为 [0,2,7,8]。gridDim.x=3 时，CTA 1 取全局编号 1、4、7，依次是问题 0 的局部 1、问题 1 的局部 2、问题 2 的局部 0。判断采用左闭右开区间，因此全局编号 7 已转到最后一组，8 结束。随后按该 GEMM 的排布拆局部 M/N 坐标。[调度逻辑与查找](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-tile-scheduling.md?plain=1#L227-L250) · [CUTLASS 轮转算法](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/grouped_scheduler.md?plain=1#L37-L91)

<a id="stream-k-reduction-unit"></a>

### Stream-K 调度遇到没有 K 乘加的工作，应该结束还是继续

SM90 的 WorkTileInfo 用 k_tile_count 表示当前计算量，k_tile_remaining 跟踪整个工作单元剩余的 K tile。is_valid 在 count>0 或 is_separate_reduction 为真时成立。普通工作若 K_idx=4、count=2、每输出 tile 的 K tile 数为 6，则 is_final_split 为真；改为 count=1 就为假。独立规约单元 count=0 仍有效，此时 K_idx 被重用为 epilogue subtile 编号。主循环若只以 count==0 为结束条件，会跳过应进行的规约和写回。[SM90 真实结构与判断](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp#L91-L154) · [历史调度原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-tile-scheduling.md?plain=1#L173-L194)

<a id="source-c-tile-waves"></a>

## 九个 tile 的 75% 是矩阵几何浪费还是最后一波空闲？

假定 4 个等价槽、每槽一次处理一个等时 CTA，9 个完整 tile 需 3 波，槽利用率 9/12=75%。另设一槽，M=65、N=64，tile=64×64，单槽始终忙；若按整 tile 支出，输出几何覆盖率为 65/128。提高驻留 CTA、多阶段长短不一、尾部掩码均需更换模型。

[gemm-optimization-guide.md L379–385](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L379-L385)

<a id="old-condition-1358875f0a59"></a>

### 怎样识别静态持久 tile 与该 CTA 的下一块？

scheduler tag、架构与 kernel 实例一起选择实现，并非所有 3.x 实例都持久。静态 SM90 例的 WorkTileInfo 有 M/N/L 与 valid；该类 is_final_split 返回真。由 blockIdx 取起点，按 grid 大小推进，按 max_swizzle_size 和 AlongM/AlongN/Heuristic 将线性 cluster 序号映回二维。此路径无需跨 CTA 部分和 workspace，grid 取值仍要结合可驻留的 cluster。

[教程原段 3–367](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-tile-scheduling.md?plain=1#L3-L367) · [固定实现中的 IsDynamicPersistent](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp#L49-L56)

<a id="old-condition-1d12defd0cb9"></a>

### SM100 的四个 uint32_t 响应字能作 tile 坐标直接用吗？

CLCResponse 的 4×uint32_t 共 16 B；调度有独立 pipeline、throttle 与多个 stage 的共享槽。发 query 后要等该槽完成并读成功标志，才可使用返回坐标。首 tile 可直接取 launch 坐标；后续领取与当前 MMA 的重叠取决于 stage 数和依赖。

[教程原段 103–139](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-tile-scheduling.md?plain=1#L103-L139) · [固定实现中的 CLCResponse](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/sm100_tile_scheduler.hpp#L72-L79)

<a id="old-condition-e4b5d6985e4d"></a>

### Stream-K 的尾块如何得到完整输出？

DataParallel 让 CTA 拥有整个输出 tile，SplitK 固定分割 K，StreamK 按 K tile 工作量划分，可跨输出 tile 边界。WorkTileInfo 的范围与所选模式决定是否最后一个 split。deterministic 可按 turnstile 顺序归并，nondeterministic 使用允许的原子路径。先按 splits、tile 数、累加类型求并初始化 workspace；最终负责者仅在部分和完整后执行 epilogue。

[教程原段 143–385](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-tile-scheduling.md?plain=1#L143-L385) · [固定实现中的 DecompositionMode](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp#L87-L94)

<a id="old-condition-db2dc1b7eb36"></a>

### Grouped GEMM 适合宿主预排还是设备查找？

device-only 可在 warp 内对题目求前缀起始 tile 并查归属，能用上一 kernel 产生的问题。host-precompute 先在宿主生成 (problem_idx,starting_tile) 并传设备，可在小题组摊销查找；复制/构建成本另计。K 差异大时按 K 降序重排能改变 round-robin 负载；旧文约 30% 仅为无原计时包的特定说法。SM120 的 group selector 要查固定版本是否回落到 SM90Group。

[教程原段 224–289](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-tile-scheduling.md?plain=1#L224-L289) · [固定实现中的 kHostPrecompute](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/grouped_scheduler.md?plain=1#L265-L272)

<a id="old-condition-9e74502647e6"></a>

### PDL 权重预取为何只能提前读某些输入？

两个 kernel 在同一 stream 按程序依赖配置启动。前驱显式触发，后继可对独立权重预取，读由前驱生产的 activation 前必须等待；源中的 SM90/SM100 GDC 构建开关与实际 launch 配置缺一均需重核。Example 63 的权重和激活依赖不同，是否有加速依形状和带宽测量。

[教程原段 293–320](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-tile-scheduling.md?plain=1#L293-L320) · [固定实现中的 griddepcontrol_wait](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/dsl_tutorials/programmatic_dependent_launch.py#L190-L197)

<a id="old-condition-7b53d5cbc645"></a>

### heuristics 的 testlist 是否包含实测结果？

旧流程为 JSON 提供 M/N/K、dtype、layout，CMake 指定目标如 90a、输入文件及每题配置数（例 5），工具输出候选配置的 testlist CSV。它覆盖的 dense dtype 与 SM9x/SM10x 取决于该版本，testlist 要送 profiler 在相同环境计时才得到排序结果。

[教程原段 324–341](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-tile-scheduling.md?plain=1#L324-L341) · [固定实现中的 CUTLASS_LIBRARY_HEURISTICS_PROBLEMS_FILE](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/heuristics.md?plain=1#L72-L79)

<a id="arch-case-095cabb259e3"></a>

### CLC 领取失败和静态 persistent 的尾波分别怎样处理？

静态调度按 gridStride 分配预定 tile。Blackwell CLC 向尚未启动的 CTA/cluster 提交取消请求，wait 后仅在成功时读回复的 CTA ID 并开始新 tile，失败时退出。H100 的静态例用 132 个 SM 作 grid 计算的输入，实际要查 SM 数、驻留和 cluster 约束。swizzle 可以独立于 persistent 选择；均匀矩阵与偏斜/并发负载的收益需分别计时，不能保证硬件领取一定快过原子队列。

[旧章 cluster-launch-control L30–45](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/cluster-launch-control.md?plain=1#L30-L45) · [旧章 persistent-kernels L5–169](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/persistent-kernels.md?plain=1#L5-L169) · [旧章 persistent-kernel-tile-scheduler L3–20](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/hands-on/persistent-kernel-tile-scheduler.md?plain=1#L3-L20) · [固定源码 sm100_tile_scheduler.hpp L72](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/sm100_tile_scheduler.hpp#L72-L80)

<a id="arch-case-1f464c2cfd14"></a>

### MoE 的 contiguous、masked 和 K-grouped 是同一批次布局吗？

contiguous 沿 M 拼有效 token，并用专家索引/offset 取该专家的 B；masked 为每专家分配 capacity、显式给真实 token 数，适于固定地址的 CUDA graph；K-grouped 把归约域按专家分组，多见于权重梯度。静态预排给每 CTA 归属，persistent 再动态领下一 tile。旧竞赛第四题权重 40% 是题目元数据，吞吐还需 token 直方图、padding 和真实 group shape。

[旧章 deepgemm L81–119](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/deepgemm.md?plain=1#L81-L119) · [旧章 grouped-gemm L5–178](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/grouped-gemm.md?plain=1#L5-L178) · [固定源码 README.md L72](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/README.md?plain=1#L72-L80)

<a id="arch-case-54af916eeab3"></a>

### 怎样区分专家负载失衡与只适配榜单输入？

分别记录路由后的每专家有效 token 数、padding、CTA 工时与尾波。80% token 落到 20% 专家只是旧章的偏斜示意。均分、随机种子、极端单专家和真实请求需独立验证；固定竞赛分布的排名只陈述该窗口。不能把未执行的专家输出、硬编码形状或省略有效计算当通用加速。小批解码时通信/launch 可能先成为瓶颈。

[旧章 grouped-gemm L155–164](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/grouped-gemm.md?plain=1#L155-L164) · [旧章 moe-load-imbalance L5–44](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/patterns/moe-load-imbalance.md?plain=1#L5-L44) · [固定源码 grouped_scheduler.md L8](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/grouped_scheduler.md?plain=1#L8-L16)

<a id="arch-case-c0c94cbedec1"></a>

### tile 栅格沿 M 与沿 N 哪个输入复用？

固定 m、相邻 n 对 A[m,:] 有重用，固定 n、相邻 m 对 B[:,n] 有重用。线性 tile 编号经主序、组大小、cluster 形状映为 (m,n)，只改变遍历与复用距离；实际硬件 CTA 发块顺序及 L2 驻留无法由索引保证。尾组不足 swizzle_size 时要处理余数。例 156 tile、148 同时驻留槽，第二波 8/148≈5.41%，整体两等时波平均 156/296≈52.7%。CLC 不能凭空创造更多独立 tile，Stream-K 可分归约但需要合并。

[旧章 tile-scheduling L3–196](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/tile-scheduling.md?plain=1#L3-L196) · [旧章 tile-rasterization-l2-locality L3–172](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/tile-rasterization-l2-locality.md?plain=1#L3-L172) · [固定源码 tile_scheduler_params.h L140](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/tile_scheduler_params.h#L140-L148)

<a id="arch-case-43537da967d6"></a>

### 原子取 tile、静态栅格与 Stream-K 的归约工作怎样区分？

按 A/B 工作集、有效 L2、cluster 粒度选遍历组，M/N 比例和 batch 影响获益。静态持久用 blockIdx+q·gridDim，示例软件队列用 atomicAdd 取唯一索引并检查总 tile 数；Blackwell CLC 的成功响应是另一种取得工作的办法。Stream-K 还改变 K 的归属，跨 CTA 部分和需在最终 epilogue 前归并。只改 tile 坐标没有这些部分和。

[旧章 tile-rasterization-l2-locality L177–305](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/tile-rasterization-l2-locality.md?plain=1#L177-L305) · [固定源码 tile_scheduler_params.h L140](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/tile_scheduler_params.h#L140-L148)

<a id="arch-case-9d5e491026f9"></a>

### 8192²×4096 的 4 GiB→576 MiB 为什么不是 4.5×？

FP16、128×128 输出 tile，64×64=4096 块，一条 A/B 带分别为 1 MiB。无复用上界 8 GiB；A/B 各读一次的理想下界 128 MiB。按旧算法只复用 A 的估计为 64+4096=4160 MiB；与 576 MiB 比约 7.22，若把前者近似为 4 GiB 约 7.11。形状 2048³、4096³、8192³ 及 16384×1024 的旧表给两列相对值 5/5、15/18、22/28、8/8%；缺原报告，不能从模型直接换算时间。

[旧章 tile-rasterization-l2-locality L322–359](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/tile-rasterization-l2-locality.md?plain=1#L322-L359)

<a id="arch-case-6eaff703f0cc"></a>

### batch 与 Tensor Parallel 切分为何改变 swizzle 选择？

不同 batch 若 A/B 独立，穿插 batch 会拉长复用距离；共享权重时可另行比较。TP 若切 N，每卡只读取本地 B 列，可能使工作集已能放入 L2。implicit convolution 的输出 tile 相邻性还要经 stride/dilation 映到真实输入地址。旧建议 L2 命中<60%、max_swizzle_size=8 只作调参起点；对同一形状保留计时和 DRAM/L2 counter 才能验效。

[旧章 tile-rasterization-l2-locality L367–433](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/tile-rasterization-l2-locality.md?plain=1#L367-L433) · [固定源码 tile_scheduler_params.h L140](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/tile_scheduler_params.h#L140-L148)
