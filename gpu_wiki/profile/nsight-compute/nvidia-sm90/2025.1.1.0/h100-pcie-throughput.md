# 既有 H100 PCIe 报告与其他工具的读法

<a id="same-launch"></a>

## 一份 roofline set 是否保证有读写总字节

CuTeX 原件 txl_fa_profile.ncu-rep 的设备为 H100 PCIe / CC9.0，采集 2025.1.1.0，本机导入 2025.4.1.0。raw 逻辑第 1、2、3 行对应表头、单位和唯一 launch。其 SM、DRAM、memory composite 是三个具有各自 sustained 分母的指标。精确 DRAM 总/读/写 byte 和 achieved active warp 四个键在该表缺失。原件含主机信息，按原受众回源。

<a id="other-cards"></a>

## 已有旧卡的观察怎样复用

原 SM120 GDN 笔记用 global LSU load lookup_hit 与 lookup_miss 重算子集比率，分母有别于综合 L1 sector 命中率。现存 Jetson Orin / SM8.7 的 decode 文字即使在 B200 目录也归原板型；单 kernel 与框架累计开销分别读。保留真实原卡、版次和作者方法；只给方法的资料只作旁注。

**H100 SXM 上的独立 Hadamard 实验。** 对 M=16,384、N=32,768、BF16，作者的 EPT=32 与 64 分别对应 1,024 与 512 线程/CTA，均为 1 CTA/SM。有效带宽为 2,512 和 2,102 GB/s。更大的每线程工作量并未加速这一题；同时观察到活跃 warp 更少且 long scoreboard 更高。要区分较少 shared 指令与较弱延迟隐藏，应对同输入分别核每 SM 可发射 warp 和有效字节。这里的作者工况与该页开头的 H100 PCIe 单 launch 来自不同设备。[作者比较的原窗口](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/hadamard_roofline_analysis.md?plain=1#L1-L60)。

<a id="other-tools"></a>

## 时间线和 dispatch counter 各能回答什么

Nsight Systems 的 GPU projected duration 可按 NVTX 步骤量 graph 重放的时间线；eager event 的起止位置另查。已有 ROCprofiler 原章只能在原 AMD dispatch、counter、单位与采集范围内解释。未取得独立原报告与采集版的旧方法不另建目录。

[返回 GPU Wiki 目录](../../../../README.md#by-tool)

## 其他采样器如何命名端点和缓存事件

| 条件和事实 | 证据类型或适用范围 | 固定修订的出处或编译结果 |
|---|---|---|
| <a id="impl-cee269484e5b"></a>AMD 计数 TCP_TOTAL_READ 是所引资料的 L1 cache read 计数，用来调查缓存访问。 | 作者对该实现的说明 | [profile_guide.md L196](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/profile_guide.md?plain=1#L196) · [profile_guide.md L196](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/reference/profile_guide.md?plain=1#L196) |
| <a id="impl-fc24a09a7749"></a>AMD 计数 TCP_TCC_MISS 用于观察通往 L2 的 miss；解释前核具体 GPU 与计数范围。 | 作者对该实现的说明 | [profile_guide.md L197](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/reference/profile_guide.md?plain=1#L197) · [profile_guide.md L197](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/profile_guide.md?plain=1#L197) |
| <a id="impl-5ae65b53d009"></a>NCCL Inspector 的 P2P Recv 图按接收方向展示 bus 带宽和执行时间，区分 NVLink-only 和多节点。 | 作者对该实现的说明 | [README.md L17](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/plugins/profiler/inspector/grafana/README.md?plain=1#L17) |
| <a id="impl-0ab7440a82d4"></a>NCCL Inspector 的 P2P Send 图按发送方向展示 bus 带宽和执行时间，区分 NVLink-only 和多节点。 | 作者对该实现的说明 | [README.md L18](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/plugins/profiler/inspector/grafana/README.md?plain=1#L18) |

<a id="history-8bda376decb0d8"></a> **generic / ncu-profiling-guide**。该工况应核 NCU 原采集版本、报告、launch 与分母。复放窗口与端到端时间分开。 原位置 `ebce3d75:gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md@1-2`。

<a id="source-p-inspector"></a>

## 同一个 Grafana 面板名写 NVLink Only，实际选择哪类 NCCL 数据？

固定 dashboard 的 panel 244 名为 Exec Time (us) NVLink Only，实际查询 nccl_p2p_exec_time_microseconds：Send、n_nodes 不等于字符串 1，按 message_size/nranks/n_nodes 分组求均值；标题与分组不符。相邻 Send 的单节点时间 panel 242 取 n_nodes 等于 1。单节点条件本身没有核对 NVLink 链路。它们是作业导出器规则，Grafana schemaVersion=42 并非 NCU 或报告的生产版。 两个 panel 都按 cluster 与 slurm_job_id 过滤。

[nccl-inspector-job-performance-template.json L630–655](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/plugins/profiler/inspector/grafana/nccl-inspector-job-performance-template.json#L630-L655) · [nccl-inspector-job-performance-template.json L834–875](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/plugins/profiler/inspector/grafana/nccl-inspector-job-performance-template.json#L834-L875)

<a id="nccl-inspector-source-panels"></a>

## NCCL Inspector 的通信时间按哪个通信对象和节点条件求均值？

这些是 NCCL 工作导出器定义的 PromQL，作用域还包含 cluster 和 slurm_job_id。时间量单位 µs，bus bandwidth 沿导出器原名 gbs；同一 operation 应核节点过滤和聚合标签。schemaVersion=42 表示 Grafana schema。节点数=1 只选择单节点作业；跨节点限制也不能证明某条消息实际使用哪种链路。

| Panel | 消息/collective | n_nodes | 实际指标 | 取 avg 的分组 |
|---|---|---|---|---|
| 246 | Recv | =1 | nccl_p2p_bus_bandwidth_gbs | message_size, nranks |
| 247 | Recv | =1 | nccl_p2p_exec_time_microseconds | message_size, nranks |
| 243 | Recv | !=1 | nccl_p2p_bus_bandwidth_gbs | message_size, nranks, n_nodes |
| 249 | Recv | !=1 | nccl_p2p_exec_time_microseconds | message_size, nranks, n_nodes |
| 241 | Send | =1 | nccl_p2p_bus_bandwidth_gbs | message_size, nranks |
| 242 | Send | =1 | nccl_p2p_exec_time_microseconds | message_size, nranks |
| 248 | Send | !=1 | nccl_p2p_bus_bandwidth_gbs | message_size, nranks, n_nodes |
| 244 | Send | !=1 | nccl_p2p_exec_time_microseconds | message_size, nranks, n_nodes |
| 236 | ReduceScatter | =1 | nccl_bus_bandwidth_gbs | message_size, nranks |
| 237 | ReduceScatter | =1 | nccl_collective_exec_time_microseconds | message_size, nranks |
| 238 | ReduceScatter | !=1 | nccl_bus_bandwidth_gbs | message_size, nranks, n_nodes |
| 239 | ReduceScatter | !=1 | nccl_collective_exec_time_microseconds | message_size, nranks, n_nodes |
| 231 | AllReduce | =1 | nccl_bus_bandwidth_gbs | message_size, nranks |
| 232 | AllReduce | =1 | nccl_collective_exec_time_microseconds | message_size, nranks |
| 233 | AllReduce | !=1 | nccl_bus_bandwidth_gbs | message_size, nranks, n_nodes |
| 234 | AllReduce | !=1 | nccl_collective_exec_time_microseconds | message_size, nranks, n_nodes |
| 216 | AllGather | =1 | nccl_bus_bandwidth_gbs | message_size, nranks |
| 227 | AllGather | =1 | nccl_collective_exec_time_microseconds | message_size, nranks |
| 228 | AllGather | !=1 | nccl_bus_bandwidth_gbs | message_size, nranks, n_nodes |
| 229 | AllGather | !=1 | nccl_collective_exec_time_microseconds | message_size, nranks, n_nodes |

[nccl-inspector-job-performance-template.json L1](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/plugins/profiler/inspector/grafana/nccl-inspector-job-performance-template.json#L1-L2329)

<a id="archived-method-836"></a>

## Core Optimization Workflow 的原测法适用于什么范围？

旧指南按总工作量/最小读写字节先做 roofline，再从原 trace 的单个 kernel 或 ISA 段检查地址、等待和占用，最后在固定 shape/精度下做参考数值与计时回归。compute_utilization 的模型只给上界，表内的 profiling 脚本/CLI 是步骤，不能替代运行产物。 固定原节为 Core Optimization Workflow。 其具名工具、选项或计数包括 ncu。

[optimization-guide.md L32](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/gluon/optimization-guide.md?plain=1#L32-L72)

<a id="archived-method-845"></a>

## Validation And Inspection Guidance 的原测法适用于什么范围？

旧指南按总工作量/最小读写字节先做 roofline，再从原 trace 的单个 kernel 或 ISA 段检查地址、等待和占用，最后在固定 shape/精度下做参考数值与计时回归。compute_utilization 的模型只给上界，表内的 profiling 脚本/CLI 是步骤，不能替代运行产物。 固定原节为 Validation And Inspection Guidance。 其具名工具、选项或计数包括 ------, ---------, ----------------, ncu, ---。

[optimization-guide.md L312](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/gluon/optimization-guide.md?plain=1#L312-L323)

<a id="archived-method-840"></a>

## Step 1: Bottleneck Analysis and Utilization Assessment (Roofline Model) 的原测法适用于什么范围？

先固定输入规模与原精度，以算法有效 FLOP/字节计算算术强度，与同卡峰值算力/带宽之比比较；再看并行工作块相对实际 CU/SM 数、每组共享/LDS 与寄存器、是否只剩下填不满一波的工作量。上下界是推导，不能用单个指令计数断定整卡饱和。重复实验应对齐同一计时边界。 固定原节为 Step 1: Bottleneck Analysis and Utilization Assessment (Roofline Model)。 其具名工具、选项或计数包括 ------, ---------, -----, -------------------, -----------------, --------------------------, --wrapper-name, --setup-name, ----------, ---------------, ---, --------, ------------, --gpu, --dtype, --flops-expr, --bytes-expr, --time-ms, --grid-blocks。

[optimization-guide.md L109](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/gluon/optimization-guide.md?plain=1#L109-L245)

<a id="archived-method-841"></a>

## Step 2: Instruction-Level Profile Analysis 的原测法适用于什么范围？

先从 trace 中按设备与 dispatch/launch 确定单一 kernel，取该范围的指令位置、stall 分类及对应资源。原指南的命令是采集方法；相同源码行可映到多条 ISA，HIT、LATENCY、STALL 和 stall 原因必须保留各自分母。没有报告或指令序列时只能按操作类型提出下一次采集。 固定原节为 Step 2: Instruction-Level Profile Analysis。 其具名工具、选项或计数包括 ncu, --print-summary, --set, --launch-skip, --launch-count, sm__throughput, dram__throughput, smsp__warp_issue_stalled_, -------------, ---------, ---。

[optimization-guide.md L246](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/gluon/optimization-guide.md?plain=1#L246-L276)

<a id="tool-layer-and-lineinfo"></a>

## 由 NVTX 的命名范围如何追到实际生成的 SASS？

Kineto 用算子、shape、分配与 activity 确定热段，NVTX 提供范围。Nsight Systems 对齐 CPU、GPU 流及传输，再用 NCU 看一个 action 的 occ/roofline/stall。CC7.0+、CC9.0/TMA 等旧表标签仍需目标版本实际查询。以 nvcc -O3 -lineinfo -arch=sm_90 为例，行号需与同一 cubin 和报告配对；Linux perf 的 fabric 事件不能取代 kernel 级 PM 字段。

[profiling-tools-by-arch.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/kernel-opt/profiling-tools-by-arch.md?plain=1#L5-L7) · [ptx-sass-programming.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L443-L447) · [pytorch-performance-profiling-tuning.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/pytorch-performance-profiling-tuning.md?plain=1#L27-L171)

<a id="logical-and-physical-memory"></a>

## LDL、L2 sector、DRAM 字节与模型带宽各能证明什么？

同一 launch 的物理 DRAM 读写总字节除以秒得到 B/s，再除 10⁹ 得十进制 GB/s。逻辑字节率、L2 sector 数和 dram__throughput.avg.pct_of_peak_sustained_elapsed 不能共用分母。LDL 表示线程 local 空间访问，局部数组、栈与 spilling 均可能产生，需 ptxas 和同窗流量对照。作者在 Liger N=65K 见约 3→2 TB/s，结合 SASS 提出 spill 解释。另一个 persistent case 的 L2 hit 从 61.11% 变为 52.93%，绝对差 8.18 个百分点；需同时核访问顺序和工作集。

[quack-reduction-kernels.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/quack-reduction-kernels.md?plain=1#L357-L369) · [gluon-07-persistent-kernel-pipeline.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/gluon/gluon-07-persistent-kernel-pipeline.md?plain=1#L176) · [hierarchical-reduction-memory-bound.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/hierarchical-reduction-memory-bound.md?plain=1#L77-L574) · [register-pressure-warp-occupancy.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/register-pressure-warp-occupancy.md?plain=1#L200-L202)

<a id="verified-hopper-stall-terms"></a>

## Hopper 的 launch 模型、wavefront 和 warp stall 有哪些常见误读？

-o 指定 .ncu-rep，未指定 -o 的 CLI 仍可显示结果。固定 skip=10 也可能采到 aten/cat；先核实际 kernel/action。launch__registers_per_thread、静态/动态 shared 属 launch 资源，实测 occupancy 查 active warp 的原时间分母。shared load/store wavefront 是处理批次，一次请求可能产生多个。sum 指令数另除同窗时间/周期才能得率。

Long Scoreboard 不唯一指向 DRAM miss，Short Scoreboard 不唯一指向 shared 冲突；Wait 是固定延迟执行依赖，Barrier 是另一类；Not Selected 是已 eligible 却没被选中，不能单凭此项推断 occupancy 不足。Math Pipe Throttle 与 MIO Throttle 是相应发射/队列背压。tile swizzle 应对齐实际 L2 sector、其 hit 子分母和 DRAM 实际读字节。 [NCU 原版 stall 定义](https://docs.nvidia.com/nsight-compute/2025.4/ProfilingGuide/index.html#warp-stall-reasons)

[smem-swizzling-bank-conflicts.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/smem-swizzling-bank-conflicts.md?plain=1#L295-L299) · [software-pipeline-depth-optimization.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/software-pipeline-depth-optimization.md?plain=1#L326-L331) · [tile-rasterization-l2-locality.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/tile-rasterization-l2-locality.md?plain=1#L315-L417) · [matmul.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/ref-docs/gluon/matmul.md?plain=1#L57-L59) · [pitfalls.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/ref-docs/gluon/pitfalls.md?plain=1#L244) · [profiling_guide.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/ref-docs/gluon/profiling_guide.md?plain=1#L64-L217)
