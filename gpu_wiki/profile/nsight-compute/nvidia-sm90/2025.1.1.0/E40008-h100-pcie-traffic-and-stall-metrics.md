# E40008　H100 PCIe 的流量和停顿计数

<a id="same-launch"></a>

H100 PCIe / CC 9.0 的一次 attention 采集使用 NCU 2025.1.1.0，导入工具为 2025.4.1.0。raw 中缺 `dram__bytes.sum`、`dram__bytes_read.sum`、`dram__bytes_write.sum` 与 achieved active warp 的计数，无法用这个窗算 DRAM 字节率或实得占用。已有 duration 仍可作单次 launch 的时长。

适用条件为 Nsight Compute，H100 PCIe，采集 NCU 2025.1.1.0，报告未随包发布。

<a id="h100-launch-residency"></a>

## 同一 H100 PCIe action 的理论驻留为什么只有 18.75%？

NCU 2025.1.1.0 build 35528883，range 0/action 0 的 `_attn_fwd_ws_tma_txl3`。原报告给 **114 SM**，grid=(8,512,1)，block=(384,1,1)，每线程 168 个寄存器；一个 CTA 有 384/32=12 个 warp。SDK 的 `launch__occupancy_limit_*` 给每 SM 在各项资源下能常驻的 CTA 上限：

| registers | shared_mem | barriers | warps | blocks |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 6 | 5 | 32 |

每块 shared 分别为 dynamic **196,728 B**、static **0 B**、driver 预留 **1,024 B**。报告的 `launch__shared_mem_per_block` 是 **197,752 B/block**，`launch__shared_mem_per_block_allocated` 则是 **197,760 B/block**，后者含分配粒度取整。寄存器和 shared 两项都把每 SM 上限压到 1 CTA。只解除其中一项，另一项仍然限制驻留。

报告的 `device__attribute_max_warps_per_multiprocessor`=64，`sm__maximum_warps_avg_per_active_cycle`=12，`sm__maximum_warps_per_active_cycle_pct`=18.75%。理论占用率可直接复算为 1×12/64。每个满波最多容 114 个 CTA，4096/(114×1)=**35.9298 waves**，与 `launch__waves_per_multiprocessor` 一致。它表示该 grid 按理论同时容量折算的波数；算式本身没有观测调度的实际时间线。同一份报告没有 achieved active warps 的字段，单个 launch 的实际占用与 DRAM 字节率仍缺各自的分子。

<a id="export-versus-sdk"></a>

## 同一 H100 报告为何 SDK 有 1,303 项，raw 只有 1,295 项？

Nsight Compute Target **2025.1.1.0 build 35528883**，导入器 2025.4.1.0；range 0/action 0，函数 `_attn_fwd_ws_tma_txl3`。SDK 的 `metric_names()` 有 1,303 个不重复名字。raw CSV 有 1,306 列，去掉 ID、Process ID、Process Name、Host Name、Kernel Name、Context、Stream、Block Size、Grid Size、Device、CC 这 11 个身份列，剩 1,295 个不同 metric 名。raw 独有项为 0。SDK 独有八项如下，每行把前缀、给出的 rollup、后缀用点相连，即得准确名字。

| SDK 独有前缀 | rollup（各 4 项） | 共同后缀 |
| --- | --- | --- |
| `breakdown:gpu__compute_memory_throughput` | `avg`、`max`、`min`、`sum` | `pct_of_peak_sustained_elapsed` |
| `breakdown:sm__throughput` | `avg`、`max`、`min`、`sum` | `pct_of_peak_sustained_elapsed` |

同一 action 的 `gpu__time_duration.sum`=999,552 ns、`sm__cycles_active.max`=1,005,970 cycles、`launch__registers_per_thread`=168。`sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`=57.9798617%；同族 active、achieved active warp 和 long-scoreboard 原始 PC 采样均缺。导出计数差可用名字的集合差复核，不能解释为八次 launch 或丢失八个 PC。本真实 raw 无重复列。

读取 SDK 的 scalar dump 也要核格式。一个固定导出器按 `metric_names()` 依次写 `name`，尝试取 scalar `value` 与 `unit`，失败的名字可带 `error`；写出的条目数仍含失败项，也不保存 correlation IDs 与 per-PC 实例数组。即使 dump 了 1,303 个名字，要做 PC 份额仍须打开相应 metric 的实例和 IDs。

<a id="measurement"></a>

## 测量与判读

H100 SXM 的独立 Hadamard 对照用 BF16、M=16,384、N=32,768、1 CTA/SM。EPT=32/64 配 1,024/512 线程，作者测得有效 2,512/2,102 GB/s；两组使用相同逻辑字节计算，无法补出 PCIe 记录缺失的四项。

<a id="other-cards"></a>

## 已有历史卡的观察怎样复用

SM120 GDN 的 global LSU load lookup_hit 与 lookup_miss 可计算该类请求的命中率，分母小于综合 L1 sector 的统计范围。Jetson Orin 的 SM8.7 decode 另用单 kernel 与框架累计时间；这两类观测不能填入 H100 报告的缺失字段。

<a id="sm120-tma-sectors"></a>

## SM120 的 TMA 核为何同时显示 49.93% 和 88.89%？

一份 SM120、CuTe 4.4.2、NCU 2025.2.1 的 V2-TMA 记录测试 M=6144、K=4096。384 个 CTA，各有 8 个列块和 2 个缓冲，预期 384×8×2=6144，TMA 管线的实际指令数也为 6144。另有 990 条 global load、196608 条 shared load；对应 LSU global-load 的 990 sectors 中，880 个 lookup hit、110 个 miss，窄口径命中率为 880/(880+110)=88.89%。local-load sectors 和 LDSM 指令计数分别为 0。

L1/TEX 总体命中率在专门列计数的表中印为 **49.93%**，同一案例的优化记录印为 **49.92%**。这两份文字没有报告该综合指标的原始命中与总 sector 数，也没有提供可相互匹配的 Session。196608 的单位是 shared **指令**，不能直接与 880 个命中 **sector** 合算。这组观测支持把总体指标与 LSU global-load 指标拆开报告；从这些数无法单独推导所有 shared 指令的命中贡献或 Hopper 的计数规则。

<a id="sm120-gdn-memory-peak"></a>

## GDN decode 的 Max BW、DRAM 和拷贝带宽各用什么分母？

另一台报告为 RTX PRO 5000 Blackwell 的 SM120 机器，110 SM、48 GB GDDR7、driver 580.105、CUDA 13.0。FP32 状态、BF16 Q/K/V 的 decode 在 B=64 时，V6 记录 389 µs、Max BW 96%，而 DRAM throughput 只有约 34%，L1 hit 约 81%。V13 的同形状时间为 246 µs，FLA 为 247 µs。

V13 的 NCU 摘要把 SOL Memory Throughput 列为 87.68%，L1/TEX hit 为 33.6%，L2 hit 为 59.8%，MIO stall 为 36%，compute SM throughput 为 27.6%，achieved occupancy 为 79.23%。作者另外按应用字节算出 1040 GB/s，同机较大的 D2D 拷贝实测 1032 GB/s，1040/1032≈100.8%。这组字节率可略超所选拷贝基准。要把 87.68% 单独归到 DRAM，还需要该 action 的具名 DRAM metric 或完整的 SOL 分项；百分比的算术差不能直接换成可省时间。

<a id="detail-3"></a>

## 同一个 Grafana 面板名写 NVLink Only，实际选择哪类 NCCL 数据

固定 dashboard 的 panel 244 名为 Exec Time (us) NVLink Only，实际查询 nccl_p2p_exec_time_microseconds：Send、n_nodes 不等于字符串 1，按 message_size/nranks/n_nodes 分组求均值；标题与分组不符。相邻 Send 的单节点时间 panel 242 取 n_nodes 等于 1。单节点条件本身没有核对 NVLink 链路。它们是作业导出器规则，Grafana schemaVersion=42 并非 NCU 或报告的生产版。两个 panel 都按 cluster 与 slurm_job_id 过滤。

<a id="nccl-inspector-source-panels"></a>

## NCCL Inspector 的通信时间按哪个通信对象和节点条件求均值

这些是 NCCL 工作导出器定义的 PromQL，作用域还包含 cluster 和 slurm_job_id。时间量单位 µs，bus bandwidth 沿导出器原名 gbs；同一 operation 应核节点过滤和聚合标签。schemaVersion=42 表示 Grafana schema。节点数=1 只选择单节点作业；跨节点限制也不能证明某条消息实际使用哪种链路。

<a id="detail-5"></a>

| Panel | 消息/collective | n_nodes | 实际指标 | 取 avg 的分组 |
| --- | --- | --- | --- | --- |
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

<a id="archived-method-840"></a>

## 如何选 roofline 的分母

固定输入、精度与计时范围，给出有效工作 F（FLOP）和按算法估算的最少搬运量 B（byte）。F/B 可与 H100 PCIe 同精度的峰值算力/峰值带宽比较。若要计算实测 DRAM 流量，另需同一 action 的原始读、写字节与时长。该 PCIe 记录留空的 DRAM 字段不能以算法字节补齐。[单 action 的字节与 ns 算例](../../nvidia-sm103/2025.4.0.0/E40001-gemm-action-bandwidth.md#gemm-hot)

<a id="archived-method-841"></a>

## 怎样追到一次 launch 的指令采样

按设备、range 和 action 选定一次 kernel，核函数名与 grid。检查实际采集到的 stall 指标是否带逐 PC 的原始计数与关联 ID；将绝对 PC 映射回同一报告的 SASS。一行源码可以对应多条指令。给定五个 PC 的 long-scoreboard 计数时，各地址份额的分母是这一个 reason 的全部命中。[可离线读取的 NCU SDK 样例与命令](../../../../examples/profiling/README.md#run)

<a id="tool-layer-and-lineinfo"></a>

## 由 NVTX 的命名范围如何追到实际生成的 SASS

Kineto 用算子、shape、分配与 activity 确定热段，NVTX 提供范围。Nsight Systems 对齐 CPU、GPU 流及传输，再用 NCU 看一个 action 的 occ/roofline/stall。CC7.0+、CC9.0/TMA 等旧表标签仍需目标版本实际查询。以 nvcc -O3 -lineinfo -arch=sm_90 为例，行号需与同一 cubin 和报告配对；Linux perf 的 fabric 事件不能取代 kernel 级 PM 字段。

<a id="logical-and-physical-memory"></a>

## LDL、L2 sector、DRAM 字节与模型带宽各能证明什么

同一 launch 的物理 DRAM 读写总字节除以秒得到 B/s，再除 10⁹ 得十进制 GB/s。逻辑字节率、L2 sector 数和 dram__throughput.avg.pct_of_peak_sustained_elapsed 不能共用分母。LDL 表示线程 local 空间访问，局部数组、栈与 spilling 均可能产生，需 ptxas 和同窗流量对照。作者在 Liger N=65K 见约 3→2 TB/s，结合 SASS 提出 spill 解释。另一个 persistent case 的 L2 hit 从 61.11% 变为 52.93%，绝对差 8.18 个百分点；需同时核访问顺序和工作集。

<a id="verified-hopper-stall-terms"></a>

## Hopper 的 launch 模型、wavefront 和 warp stall 有哪些常见误读

-o 指定 .ncu-rep，未指定 -o 的 CLI 仍可显示结果。固定 skip=10 也可能采到 aten/cat；先核实际 kernel/action。launch__registers_per_thread、静态/动态 shared 属 launch 资源，实测 occupancy 查 active warp 的原时间分母。shared load/store wavefront 是处理批次，一次请求可能产生多个。sum 指令数另除同窗时间/周期才能得率。

在 2025.4.1 的 WarpStateStatistics 中，`smsp__average_warps_issue_stalled_wait_per_issue_active.ratio` 和同后缀的 `barrier` 分列。该版规则把 wait 定义为等待固定延迟的执行依赖，把 barrier 定义为等待同一 CTA 的其他 warp 到达屏障；另设 warpgroup_arrive 解释 WARPGROUP 等待。H100 本页的固定 action 列出的 1303 个指标名中没有带 `stall` 的项。因此这里能区分 2025.4.1 的诊断定义，不能用它替原 action 填入任何一个 stall 数值。

<a id="detail-11"></a>

Long Scoreboard 不唯一指向 DRAM miss，Short Scoreboard 不唯一指向 shared 冲突；Wait 是固定延迟执行依赖，Barrier 是另一类；Not Selected 是已 eligible 却没被选中，不能单凭此项推断 occupancy 不足。Math Pipe Throttle 与 MIO Throttle 是相应发射/队列背压。tile swizzle 应对齐实际 L2 sector、其 hit 子分母和 DRAM 实际读字节。

<a id="missing-counters"></a>

## 四个关键指标未采到

该报告 raw 未给 dram__bytes.sum、dram__bytes_read.sum、dram__bytes_write.sum 和 sm__warps_active.avg.pct_of_peak_sustained_active。给自己的 .ncu-rep 可用 ncu --import my.ncu-rep --page raw --csv --print-units base 导出，按实际表头找键。缺键不能填 0；SM/DRAM/memory 三个 sustained 峰值百分比都不能恢复缺失的总量。

## 相关条目

[选择 kernel、范围与重放方式](../../nvidia-sm103/2025.4.0.0/E40003-range-replay-and-kernel-filters.md) · [占用预算、周期和计数归一化](../../nvidia-sm103/2025.4.0.0/E40006-occupancy-and-counter-rollups.md)
