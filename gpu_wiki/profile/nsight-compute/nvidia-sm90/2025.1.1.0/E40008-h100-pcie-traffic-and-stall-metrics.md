# E40008　H100 PCIe 的流量和停顿计数

<a id="same-launch"></a>

H100 PCIe / CC 9.0 的一次 attention 采集使用 NCU 2025.1.1.0，导入工具为 2025.4.1.0。raw 中缺 `dram__bytes.sum`、`dram__bytes_read.sum`、`dram__bytes_write.sum` 与 achieved active warp 的计数，无法用这个窗算 DRAM 字节率或实得占用。已有 duration 仍可作单次 launch 的时长。

适用条件为 Nsight Compute，H100 PCIe，采集 NCU 2025.1.1.0，报告未随包发布。

<a id="measurement"></a>

## 测量与判读

H100 SXM 的独立 Hadamard 对照用 BF16、M=16,384、N=32,768、1 CTA/SM。EPT=32/64 配 1,024/512 线程，作者测得有效 2,512/2,102 GB/s；两组使用相同逻辑字节计算，无法补出 PCIe 记录缺失的四项。

<a id="other-cards"></a>

## 已有历史卡的观察怎样复用

SM120 GDN 的 global LSU load lookup_hit 与 lookup_miss 可计算该类请求的命中率，分母小于综合 L1 sector 的统计范围。Jetson Orin 的 SM8.7 decode 另用单 kernel 与框架累计时间；这两类观测不能填入 H100 报告的缺失字段。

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

<a id="detail-11"></a>

Long Scoreboard 不唯一指向 DRAM miss，Short Scoreboard 不唯一指向 shared 冲突；Wait 是固定延迟执行依赖，Barrier 是另一类；Not Selected 是已 eligible 却没被选中，不能单凭此项推断 occupancy 不足。Math Pipe Throttle 与 MIO Throttle 是相应发射/队列背压。tile swizzle 应对齐实际 L2 sector、其 hit 子分母和 DRAM 实际读字节。

<a id="missing-counters"></a>

## 四个关键指标未采到

该报告 raw 未给 dram__bytes.sum、dram__bytes_read.sum、dram__bytes_write.sum 和 sm__warps_active.avg.pct_of_peak_sustained_active。给自己的 .ncu-rep 可用 ncu --import my.ncu-rep --page raw --csv --print-units base 导出，按实际表头找键。缺键不能填 0；SM/DRAM/memory 三个 sustained 峰值百分比都不能恢复缺失的总量。

## 相关条目

[选择 kernel、范围与重放方式](../../nvidia-sm103/2025.4.0.0/E40003-range-replay-and-kernel-filters.md) · [占用预算、周期和计数归一化](../../nvidia-sm103/2025.4.0.0/E40006-occupancy-and-counter-rollups.md)
