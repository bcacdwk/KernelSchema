# E40003　选择 kernel、范围与重放方式

收集前决定能否将一次 kernel 独立重放。kernel replay 由工具保存和按需恢复相关内存，多轮 collection 对同一启动取计数；application replay 重新运行程序，匹配各轮同一确定性工作；range replay 捕获后重放选中的一段 CUDA 调用，内部多次依赖启动共同构成范围。需要通信对端或跨 kernel 交换状态的负载要保留这些依赖。

适用条件为 Nsight Compute，SM103 采集实例，NCU 2025.4.0.0；区分历史 report 与本机工具。

<a id="gdn-tool-windows"></a>

## 同一 GDN 阶段的 Nsight Systems 时间和 NCU 流量怎样按版本配对？

RTX PRO 5000 Blackwell、SM120a，CuTe DSL 的 chunk-forward 记录使用 B=1、T=6144、H=16、HV=32、K=V=128，输入输出 BF16、累加与输出状态 FP32。V113 对一次调用用 Nsight Systems 取三个 kernel 的持续时间；V122 另用 NCU 取流量。两个版本的窗口分别列出，原记录没有逐 action 的 profiler build。

| 阶段 | V113 单次 nsys（µs） | V122 NCU（µs） | V122 DRAM 流量 / 带宽 | V122 L2 流量 / 带宽 / hit |
| --- | --- | --- | --- | --- |
| Q/K 预处理 K0 | 78.080 | 81.09 | 73.67 MB / 908.50 GB/s | 126.80 MB / 1.56 TB/s / 29.50% |
| inverse K_inv | 42.720 | 68.19 | 12.52 MB / 183.60 GB/s | 64.02 MB / 0.94 TB/s / 56.08% |
| 顺序 chunk 扫描 K1 | 383.456 | 565.09 | 152.45 MB / 269.78 GB/s | 1.62 GB / 2.87 TB/s / 91.32% |

V113 三项时长和为 504.256 µs，K1 占 76.04%。V122 单独用其 K1 的 152.45 MB / 565.09 µs 得约 269.78 GB/s。跨列相除同时改变实现版本和采集工具，无法隔离重放开销。[该实现的输入与正确性条件](../../../../programming/cute-dsl/E70012-sm120-state-layout-and-copy-limits.md)

<a id="measurement"></a>

## 测量与判读

先用单一输入和 stream 固定工作，再记录 NVTX 名、上下文、stream、kernel 全名与该输入的 ordinal。用 `ncu --import my.ncu-rep --page raw --csv --print-units base` 导出自己的报告；首行定字段，单位行定 ns/µs/B，区分 range 与 launch。收集时记下 cache-control 与 clock-control，相同二进制亦可测出不同冷热窗口。

<a id="range"></a>

## 同名 kernel 有多次调用，怎样只取得目标那一遍

先从指定输入的一次普通运行确认 kernel 名、发生顺序、grid/block 和校验状态。限定 NVTX 范围与 kernel 过滤后，launch-skip 只对匹配项计数，launch-skip-before-match 则对全部 launch 计数。Moral 原 BF16 在预热后仅取范围内一次普通 launch；与另窗的 graph 多次计时要分开。若范围里出现两次同名函数，不能把第一次性能计数与第二次 duration 相除。[B300 普通 launch 的实际采集边界](E40001-gemm-action-bandwidth.md#one-launch)

<a id="single"></a>

## benchmark 的 --ncu-single 与 graph 均值是同一结果吗

FlashInfer 的 RoPE/FP8 cache 示例表明两者走不同控制流。single-run 仅执行一次 execute()，在 NVTX range 弹出前同步 GPU，随后直接返回五个空的计时结果；普通路径才进入 CUDA graph 计时。该选项使外部采集器容易选择一次调用，并不自行产生 graph 均值。其他脚本若只有命令示例，先核实际执行的入口与开关，不给示例命令补填 collector 或计数值。

<a id="checks"></a>

## 开 source counters 或省掉参考后，怎样仍然验证结果

清除旧同名文件后须确认新 rep 已生成，导入后逐个核 action。默认 full、以及可能传入的 --kill yes，会影响目标进程能否运行结尾的验证；应先用相同输入单独取得正确性结果。CuTe 示例中的 --skip_ref_check（或项目自己的同义选项）只改变验证动作。--iterations、--warmup_iterations 是应用调用次数，不等于 NCU 为同一 action 重放了多少 pass。

<a id="cross-rank"></a>

## 多 rank 配方在别的 GPU 上能复用哪些部分

DeepGEMM 的原脚本先暖 JIT 缓存，随后用 application replay、PmSampling 和 SourceCounters，按实际多 rank 参与者设置通信器与锁步，并筛一个具名 SM100 kernel。profile-only 分支和正确性运行分别存在。迁到其他卡先重新解析实际函数、参与 rank 数、可用 section 与是否需要 lineinfo，再确认每一遍重放稳定命中同一调用。不要把原脚本的 SM100 过滤名倒推成 B300 的实测。

单节点网关的 NCU shmem 路径另有条件。需 NCU ≥2026.1、实际可用的 `--communicator shmem` 与 `--communicator-shmem-num-peers`、共享内存对所有 rank 可见并有相应 driver/计数权限。选择一个 kernel 全名或正则，所有 rank 以相同顺序和次数执行匹配 kernel。只在 candidate 采样；baseline、正确性、输入生成、warmup 与跨 rank barrier 在窗外。另一次无 profiler 计时用于比较性能。

例如四个 rank 各执行两次 candidate，每次又发射两个匹配 kernel，`--launch-count 1` 指筛选后的一个 launch，并不保证每卡一行或每次 candidate 一行。shmem 默认采每组首个 CUDA context，其他 rank 配合；首个 context 不保证是 rank 0。核实报告中的 process_id、device、context、stream、launch_id；为空的身份记缺。匹配为零时检查过滤式、skip/count 与真实 launch 序列。旧 DeepGEMM 例用 TCP peers/lockstep；NCU 2025.4.1.0 有 TCP 选项不能证明支持这条 shmem 网关路径。默认 nsys 汇总还包括预热、baseline 和其他 rank 的 kernel，不能以总数替候选性能窗。

<a id="raw"></a>

## 为什么 helper 的 0 与字段缺失不是一回事

在宽 CSV 先读字段行、单位行和属于同一 launch 的值。若 L2 已给 byte，不应再把另一列 sector 乘 32 后叠加。原 helper 的回退可选 range 0/action 0，因此请求的 kernel 未命中时须再比 action.name()。对可加计数检查总量，比例或均值不在来源不同的样本间直接相加。[报告原始字段与分母](E40006-occupancy-and-counter-rollups.md#structure)

还要区分对外摘要和完整导出。固定网关先取最多 32 个 kernel、每个最多 64 个 metric，再为 64 KiB 回包预算进一步缩减，保留 `metric_count`、`metrics_omitted`、`kernels_omitted`。例如单 kernel 含 70 个短名字段，包未触及字节预算时展示 64、标 omitted=6。文本附件最多保存前 512 KiB，`size_bytes` 与 SHA256 对应完整原导出；`truncated` 为真时，不能用附件前缀证明字段未采。

<a id="select-action"></a>

## 我需要第二次 foo，还是进程的第二次 launch

假设实际序列为 warmup、foo、bar、foo。匹配 foo 后再用 `-s 1 -c 1` 会选末尾的 foo；`--launch-skip-before-match 1 -k foo -c 1` 会先跳过 warmup，再选第一个 foo。还可用 `--kernel-id "::foo:2"`；名字和调用次数在相应上下文、stream 作用域内解释。对多个 GPU 分别计跳过/采集数可以选 per-gpu；要分别考察每种 grid、block 和 shared-memory 配置则选 per-launch-config。global 对所有符合条件的 launch 共用计数。指定设备可用 `--devices 0,2`。同次 NVTX push/pop 范围写成 `--nvtx --nvtx-include "A_range/"`，有 domain 时加 `Domain-A@`。kernel 名可用 `-k regex:"foo|bar"`。需要提前结束的用户可另指定 `--kill yes`。

<a id="filter-section"></a>

## 应该先采哪些 section 才能区分内存、发射与占用

先用 SpeedOfLight 看 compute / memory 两个容量比例。MemoryWorkloadAnalysis 可区分带宽、存储单元忙与发射通路繁忙，ComputeWorkloadAnalysis 用于定位 SM 管线和指令率。LaunchStats 给 grid/block；Occupancy 给驻留 warp 与上限；SchedulerStats 分开 active、eligible、issued。WarpStateStats 解释等待，InstructionStats 给 SASS 分布，SourceCounters 给有采样依据的源码分支与停顿；PM Sampling 按时间看计数变化。先列当前安装的 `ncu --list-sets`、`--list-sections`，再按芯片 `--query-metrics --chips gh100 --query-metrics-mode all`。basic 默认以高层吞吐和启动/占用为主，full 收集所有可用 section。

<a id="replay-which-state"></a>

## kernel 依赖 CPU，或者两个 kernel 必须并发，该如何重放

单核 kernel replay 在多个 pass 之间恢复该 kernel 写过的内存；单 pass 可省去保存与恢复。kernel 需要主机介入时，可用 application replay 多次执行程序，保证输入、kernel 匹配与执行次序可重现。range replay 捕获限定范围内受支持的 CUDA API 和 kernel，可保留范围内必要的并发。app-range 重跑程序中的范围，依赖可重复的应用行为。用 NVTX 或 profiler start/stop 标定同一个范围。若 CUDA Graph 含必须并发的节点，按 graph 采集可保留整个工作负载和跨节点缓存效应；若需单一 kernel 节点，则按 node 采。[九个 B300 BF16 action 的读写字节和时长](E40001-gemm-action-bandwidth.md#gemm-hot)

<a id="window-drift"></a>

## 命中率超过正常范围，怎样复查跨 pass 偏差

若命中数与请求数需多个 pass 采集，短 kernel 的工作分配变化就可能影响比值。并发显示、copy 或其他引擎也会使用共享 L2/DRAM/PCIe。保留原分子与分母，尽量减少同时采的指标、控制旁路工作，再用足够长的稳定输入重复；旧指南建议以超过 20 µs 的工作负载试验。这是降低方差的经验值。

<a id="timeline-to-kernel"></a>

## 一轮训练时间长，先排 CPU 提交、拷贝还是 kernel 内停顿

从时间线把 NVTX 标记的阶段和底层 CUDA 事件对应。两次 kernel 之间的空隙先看 CPU 提交、Python/GIL 与 launch 时延，连续小提交可试 graph；HtoD/DtoH 与计算完全串行则检查 stream、pinned buffer 和依赖事件。宿主在 cudaDeviceSynchronize 或 cudaStreamSynchronize 长时间阻塞时，确认实际需要等待的 producer，用事件限定依赖。随后只对时间占比高的实际 launch 做 NCU 采集。

<a id="tagged-reports"></a>

## 批量比较两个 NCU 报告时为什么要给每份文件独立 tag

固定批处理工具接收重复的 --report 和 --tag，从每份报告选择 action，为 tag 单独保存完整指标归档及筛选后的量。比较输出根据 tag 取对应的指标集合，比对之前仍应复核具体 action、kernel、单位与工作量。两个路径只给一个 tag 会被命令行数量检查挡住。两个指向同一文件的 tag 也不形成两次独立运行。

<a id="rtx5060-rms-pingpong"></a>

## RTX 5060 的 RMS epilogue 计时支持改 pingpong 默认值吗

QuACK 用 RTX 5060 8 GB、BF16、4096³、cluster=(1,1)、dynamic persistence。预热 500 ms，每次调用再 warmup 2，七次 CUDA event 取第二小；独立做三次调用，再从三个代表值取最好和次好，单位 ms。

<a id="detail-14"></a>

| MMA tile | pingpong 关：最好 / 次好 | pingpong 开：最好 / 次好 |
| --- | --- | --- |
| 128×64 | 3.441 / 3.444 | 3.338 / 3.339 |
| 64×128 | 3.461 / 3.469 | 3.348 / 3.348 |

<a id="detail-15"></a>

要归因，保持同一输入、tile、swap_ab、预热与 persistence，用 ncu --profile-from-start off 配合原脚本 --profile 分开捕获配置。先比每线程寄存器、每 CTA shared 与实占用、活跃 warp/CTA，再核 tensor/memory pipe 与 barrier stall，区分资源压力与 epilogue 串行。作者把 pingpong=False 更快列作待调查问题，以上四个计时行在该方阵上实际为 True 更快。原记录未给这四行的生产 NCU 版本与可复导报告。

<a id="detail-16"></a>

## 一个 warp 的 request、sector、wavefront 能否相互替代

NCU 2025.4 术语里 request 是一次对硬件单元的访问请求，可含多个 sector；32 B 对齐的 sector 是较小的数据单位。一次请求至少形成一个 wavefront；同一 wavefront 的工作并行，通过多个 wavefront 的工作分多个周期处理。每个 warp 连续读 32 个相邻 FP32 可推算 4 个对齐 sector，从此几何数本身无法得出 wavefront 数或 DRAM 字节。[按 lane 地址计算 32 B sector](../../../../programming/cuda-cpp/E50013-aligned-vector-io-and-tails.md#cuda-access-lane-address)

<a id="detail-17"></a>

## 两个 SSU sweep 在 --ncu 下返回 0.0 是零耗时吗

FlashInfer 的 MTP 和 SOL sweep 在 NCU 分支各调用一次 kernel、同步，并返回 0.0 作为控制值；最后的计时汇总在 --ncu 下跳过。另一 checkpointing_ssu 的 --profile 在进入参数遍历前调用 cudaProfilerStart，结束后 Stop，一个包围范围内可含多组配置。使用者仍需在报告中定位 action 和所需输入；将占位值送进回归表会误判。

<a id="historical-metric-import"></a>

## 历史计时的 ns、µs 与时钟控制应怎样配对

NCU 的 gpu__time_duration.sum 读本行单位，decode 表另用 ms，行首单位声明的 digest 可沿用到同一块。shape、mode、统计窗和 kernel 名都需保留。该网关的 NCU 固定传 --clock-control none，运行时锁频由 Agate 的 --lock-clocks 负责。非必需指标无权限时保留已有 kernel；整次空采集应保留工具退出状态与诊断。网关对 NCU 2026.1+ 的 rank 排序或 context 约束不能移给旧采集器。

<a id="nvbench-stf-profiles"></a>

## 怎样保留 NVBench 的 source 和 STF 的 NVTX kernel 名

CCCL 示例用 NVBench 的 --profile 与 -d 0 选择单设备工作，再让 ncu 使用 --set full --import-source yes -o base.ncu-rep。-f 会覆盖同名输出，宜用唯一报告名。固定文档要求打开报告的 ncu-ui 至少能读取生产端版本。STF 示例用 --section=ComputeWorkloadAnalysis --nvtx --print-nvtx-rename=kernel 以任务名定位 launch。两者是可复现采集方法，原命令没有提供某次 B300 实跑结果。

<a id="profile-only-mode"></a>

## 启动器切到 profiling 模式后，正确性和进程范围如何核对

DeepGEMM 的 mega-MoE --ncu-profile-only 跳过 correctness test；--local-rank-idx 让单进程对应指定本地 rank。另两套工具脚本按 dev==gpu 选 ncu，其余设备选 acu，并分别传 kernel 名/筛选条件、metric 和输出路径。kernelkit 从 profiler 或 sanitizer 环境判断当前运行模式。环境检测和输出文件名均不能证明采集对象存在，正确性应使用相同输入在正常分支另核。

DeepGEMM-for-sail 的跨工具 CSV 有一处容易忽略。GPU 端在架构 major=8 请求 tensor `pct_of_peak_sustained_active`，major=9 或其他分支请求 `pct_of_peak_sustained_elapsed`；ACU 端请求 `cu__we_pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`。同名 hbm efficiency 列在 NCU 用 `dram__throughput.avg.pct_of_peak_sustained_elapsed`，ACU 则用 `dram__bytes_read.sum.pct_of_peak_sustained_elapsed`，读流量与整条 DRAM 吞吐的对象不同。此脚本计周期时对名称含 gemm 或 attention 且不含 metadata 的 launch 求和，但 time、tc 和 hbm 只保留最后一个匹配项。例如两行 100 / 200 cycles、2 / 3 µs，输出 cycle=300 而 time=3 µs；以 300/3 推时钟会混用分母。指标行数不配套或未匹配可落全零的失败行。perf-only 的 Pass 只要求取到非零 cycle；核数值正确性另跑。这是固定工具的解析行为。这里没有对应原表的 producer、设备序号或已测效率，不能给 PPU 或另一卡补数。

FlashMLA-for-sail 的批量路径还有另一种归并规则。从 metadata 或 sparse prefill 标志开始一个 case，带 fwd 的 kernel 累加 cycles 和 duration，metadata 单独记时；触及 sparse 或 splitkv_mla 的选中行更新 tensor/L2/HBM 百分数，到 combine 或 sparse prefill 结束。NCU 的 L2 字段用 sector hit rate，ACU 选择 `l2__requests_hit_rate.pct`，分母名为 requests。要回答某次 dispatch 的命中率，须返回各自原计数和 launch 身份。

<a id="flashinfer-profile-range"></a>

## SSU 和 Mamba 的单次计量怎样从 profile 标志中定位

MTP/SOL 的 NCU 单次调用分支同步后返回 0.0 控制值，跳过常规汇总。Mamba SSD combined 的 NCU 模式要求给 --batch 和 --nchunks，针对这对配置发起一次 kernel。checkpointing_ssu 的 --profile 则在外层参数遍历前后调用 cudaProfilerStart/Stop，可覆盖多项配置。一次 profiler 区间、一次 GPU action 和返回占位值是三种不同对象。

<a id="cula-profile-repeats"></a>

## cuLA 的 KDA 摘要列出 30/200，采集分支究竟跑几遍？

KDA decode 的默认参数是 30 次 warmup、200 次重复，K=V=128。Markdown 摘要打印用户进入程序时的参数以及 ncu_mode；启动时加 `--ncu`，实际调用计时函数时会将 warmup、rep 局部覆盖为 **1、1**。同一组形状要分别运行 cuLA 的 v-last、k-last 和 FLA 的 v-last，开始前还会对输出和状态作正确性对照，并为各自的基准重置状态。因而 1/1 只描述单个实现的一次计时构造，不能从摘要认定整个进程只有一次 GPU launch。

同一工具库的 intracard CP 计时器在 NCU 模式也默认 1 次预热、1 次计时；先运行预热并同步，再用一对 CUDA event 包住计时循环。输出的 CP 开/关两列分别计时，而 FlashInfer 的 SSU 单调用模式在同步后直接返回占位值。[SSU 的控制流](#flashinfer-profile-range)

<a id="coalescing-requested-vs-actual"></a>

## QuACK 的 1 CTA×1 warp 对照改变了什么

--blocks 1 --warps-per-block 1 是便于逐 warp 分析的低占用设置。脚本以 requested useful bytes 除以时间报告带宽；要追到真实 cache/DRAM 事务，另外选择 SpeedOfLight、MemoryWorkloadAnalysis 及本机可采指标，保留具体 pattern、向量宽度和命中条件。这个小 launch 不能代替满设备峰值。

<a id="pm-sampling-axis"></a>

## PM 采样曲线与某个 kernel 的整段平均怎样区分

DeepGEMM quick_plot_pm 先按 chip 查询可用指标（脚本默认 gb100），再从所选 .ncu-rep 提取采样序列。按实际测量单位和时间戳比较同一窗口，绘图 PNG 是派生物。--chip、默认报告文件名及脚本中的候选指标本身不能确定报告由哪张卡或哪版 NCU 产生。

DeepGEMM 的 quick plot 从 raw 导出的表头、单位、**第一条数据行**取第 12 列，依指定顺序尝试后缀，只把含多个实例值的候选作为序列。一个标量 7 会跳过，聚合/实例字符串 `7 (2;12)` 会取 (2,12)。横轴由 0 到实例数−1，没附时间戳或采样间隔时，不能把第 12 点命名为 12 µs。多 action 报告要先确认第一条究竟属谁。

<a id="sm120-profiling-range"></a>

## 已有 RTX 5060 指导为什么从 --profile-from-start off 开始

QuACK 的原说明让宿主先做准备，将 ncu --profile-from-start off 与程序的采集范围配对。比较不同 tile 或 persistent/非 persistent 时固定输入、排除预热，按单 action 查看资源、每线程寄存器和时间。该固定源码的 SM120 操作说明和 RTX 5060 窗口保持原卡身份。

<a id="host-waits-vs-stall"></a>

## 什么时候应从 Nsight Systems 时间线转向 kernel 内部的 stall

若 cudaDeviceSynchronize 在宿主线程视图占很大比例（该示例以 50% 为排查线），它可能只在等待此前提交的 GPU 工作。先查调用前的 GPU 活动、隐式读回、训练迭代与 NVTX 界线，再判断是否能移除同步。Megatron 的 --profile 是应用开关，需从实际采集按 rank/iteration 定位。smsp__average_warp_latency_issue_stalled_dispatch_stall.pct 属 warp 调度层；这个百分比不是宿主线程的等待占比。

<a id="detail-26"></a>

## 一个有效 GB/s 与工具的 throughput 百分比能否互相替代

固定旧 cookbook 将某个 shared/float4/XOR 转置版本记为 323.6 GB/s、相对起点 2.73 倍；作者另给“理论带宽的 84.2%”和 NCU compute memory throughput 92%。不同列不共用分母。RTX 5060 的另一 RoPE 记录给有效 325 GB/s、所列物理参照 337 GB/s，原文印为 96.4%，另报 NCU 的 97%；先逐字段对齐有效读写字节与时间，不能把两个百分比当实际 DRAM 字节。

<a id="baseline-evidence"></a>

## 开始优化前要保存哪一个可比较的基线

Nsight Compute 2025.4.1.0 支持 `--list-sections`。

<a id="capture-baseline-candidate"></a>

## 怎样避免将预热、另一个进程或另一个 shape 当作候选

Nsight Compute 2025.4.1.0 支持 `--csv`, `--import`, `--import-source`, `--kernel-name`, `--launch-count`, `--launch-skip`, `--metrics`, `--page`, `--query-metrics`, `--section`, `--set`, `--target-processes`。

<a id="detail-29"></a>

该节明确写出的 metric 名包括 `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`, `lts__t_bytes.avg.pct_of_peak_sustained_elapsed`, `sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_elapsed`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__warps_active.avg.pct_of_peak_sustained_active`, `smsp__warp_issue_stalled_barrier.sum`, `smsp__warp_issue_stalled_long_scoreboard.sum`, `smsp__warp_issue_stalled_membar.sum`, `smsp__warp_issue_stalled_mio_throttle.sum`, `smsp__warp_issue_stalled_no_instruction.sum`, `smsp__warp_issue_stalled_short_scoreboard.sum`, `smsp__warps_eligible.avg.per_cycle_active`；可采性另取目标 chip 的 query。

<a id="sample-map-source"></a>

## PM/SourceCounters 指到一条热点语句时怎么复核实际指令

记录实际采样配置和时间/PC 轴，选择同 action 的源码与 SASS 映射，查 inline PTX 或生成物的完整指令，不按函数名或代码行猜 PC。no_instruction/imc_miss 只提示前端/取指压力；对照实际代码大小、spill、标量化、barrier、TMA 或 MMA 指令与另一构建的同一热点。若缺 --page source 或关联信息，保留能证的聚合层。

<a id="detail-31"></a>

Nsight Compute 2025.4.1.0 支持 `--csv`, `--import`, `--list-sections`, `--page`, `--section`。

<a id="counter-diagnosis-map"></a>

## 先看哪几级计数，才能把低吞吐归到一个可检验假设

先核 grid/block/cluster、寄存器和动态 shared，再读各自 sustained-peak 分母下的 SM、Tensor、L1/L2、DRAM；occupancy、active/eligible/issued warp 与 stall 比例各有不同分母。long scoreboard 提示未满足的依赖，不能直接证明 HBM miss；short scoreboard、MIO/pipe throttle、barrier、not_selected 等与 SASS、global/shared 的拆分计数对齐。Hopper/Blackwell 的 TMA、mbarrier 和消费 MMA 分属不同阶段；先判断哪个真实生产者/消费者被挡。

<a id="detail-33"></a>

Nsight Compute 2025.4.1.0 支持 `--query-metrics`。

<a id="detail-34"></a>

该节明确写出的 metric 名包括 `dram__bytes_read.sum`, `dram__bytes_write.sum`, `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`, `gpu__time_duration.sum`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`, `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`, `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`, `launch__block_size`, `launch__grid_size`, `launch__occupancy_limit_registers`, `launch__registers_per_thread`, `launch__shared_mem_per_block_static`, `lts__t_bytes.avg.pct_of_peak_sustained_elapsed`, `lts__t_bytes.sum`, `sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_elapsed`, `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__warps_active.avg.pct_of_peak_sustained_active`, `smsp__inst_executed.avg.per_cycle_active`, `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct`, `smsp__warp_issue_stalled_`, `smsp__warp_issue_stalled_barrier.sum`, `smsp__warp_issue_stalled_imc_miss.sum`, `smsp__warp_issue_stalled_long_scoreboard.sum`, `smsp__warp_issue_stalled_membar.sum`, `smsp__warp_issue_stalled_mio_throttle.sum`, `smsp__warp_issue_stalled_no_instruction.sum`, `smsp__warp_issue_stalled_not_selected.sum`, `smsp__warp_issue_stalled_short_scoreboard.sum`, `smsp__warps_eligible.avg.per_cycle_active`；可采性另取目标 chip 的 query。

<a id="cli-pages"></a>

## session、details、raw 和 source 各能确认什么

Nsight Compute 2025.4.1.0 支持 `--csv`, `--page`, `--print-source`, `--set`。

<a id="exact-launch-filter"></a>

## 该如何同时锁定进程、GPU、kernel 与第几次调用

Nsight Compute 2025.4.1.0 支持 `--call-stack-type`, `--devices`, `--kernel-id`, `--kill`, `--launch-skip-before-match`, `--nvtx`, `--nvtx-include`, `--python-include`。

<a id="metric-suffix"></a>

## 选 section 时怎样区分原始量、派生后缀和峰值口径

--list-sets、--list-sections、--query-metrics 和可用 chip 查询先确认本版能力。raw、ratio、throughput 各有单位与分母；sum/avg/min/max 是不同 rollup，per_cycle_active 与 per_cycle_elapsed 不能替换。pct_of_peak_sustained_elapsed 等百分数应标明哪一个单元/时间窗，sustained 与 burst 峰值分别参考工具定义。多个指标相加前检查是否可加，短窗口超过某个 sustained 参照不等于实际速度超过物理极限。

<a id="detail-38"></a>

Nsight Compute 2025.4.1.0 支持 `--chips`, `--list-sections`, `--list-sets`, `--metrics`, `--query-metrics`, `--query-metrics-mode`, `--section`。

<a id="detail-39"></a>

该节明确写出的 metric 名包括 `l1tex__data_bank_conflicts_pipe_lsu.sum.pct_of_peak_sustained_active`, `sm__`, `sm__throughput.avg`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`；可采性另取目标 chip 的 query。

<a id="replay-reproducibility"></a>

## 选择 kernel、application、range replay 时要保持哪些输入

kernel replay 在动作间保存/恢复可见设备内存，可能增加时间和存储；application replay 重新启动应用，需要可再现的 kernel 序列、上下文和输入。range replay 捕获一组相关 API/launch，application-range 重跑整应用再配对范围。

<a id="detail-41"></a>

Nsight Compute 2025.4.1.0 支持 `--app-replay-match`, `--app-replay-mode`, `--nvtx`, `--nvtx-include`, `--replay-mode`。

<a id="sol-resources"></a>

## 从 Roofline 与 occupancy 到 stall，应怎样辨别分母

Roofline 的上界是 min(峰值 FLOP/s, 带宽×FLOP/byte)，带宽需注明 HBM、L2 或别的层。请求、32 B sector 和 wavefront 是不同层；命中率是特定流量的 比例。理论 occupancy 取 warp/CTA、寄存器、SMEM 等上限的最小值，实测 active warp 又受 grid 均衡与尾波影响。先看有无可发射 warp，再解释 selected/not_selected、scoreboard、barrier、math 或 memory throttling。单指标无法证明专用 Tensor/LDST/SFU 的实际饱和。

<a id="whole-session-clock-cache"></a>

## 缓存和时钟控制要随哪些实验材料保存

Nsight Compute 2025.4.1.0 支持 `--cache-control`, `--clock-control`。

<a id="mpi-worker-replay"></a>

## 多进程或 graph 捕获时为何要逐 rank 查报告

独立 kernel 与需要跨进程/设备并发才能前进的 NCCL/NVSHMEM kernel 的 replay 条件不同。记录目标进程、rank、设备、匹配次序和每个唯一报告名；成组的 lockstep launch 还需要匹配的 communicator。2025.4.1.0 接收 --communicator tcp --communicator-tcp-num-peers 4，此处的旧 --communicator-num-peers 和 shmem 形式不能当本版可用。图模式另查图节点/整图的计量边界；参数解析验证不等于完成 MPI 或 Slurm 实跑。

<a id="detail-45"></a>

Nsight Compute 2025.4.1.0 支持 `--communicator`, `--communicator-tcp-hostname`, `--communicator-tcp-num-peers`, `--graph-profiling`, `--lockstep-kernel-launch`, `--target-processes`, `--target-processes-filter`。

<a id="pm-warp-samples"></a>

## PM 采样和 PC 级 warp 采样应怎样比较

PM sampled metric 是随采样时间的值；warp/PC 抽样给归属地址及 stall 原因的样本数。固定采样间隔、作用域和报告，核对是否支持目标 chip。文件名宏只控制名称，不能替代 rank/进程与 action 身份；导出显示、环境控制和采集开关各有独立作用。

<a id="detail-47"></a>

Nsight Compute 2025.4.1.0 支持 `--cache-control`, `--clock-control`, `--csv`, `--devices`, `--export`, `--force-overwrite`, `--import`, `--kernel-name`, `--kill`, `--launch-count`, `--launch-skip`, `--metrics`, `--nvtx`, `--open-in-ui`, `--page`, `--pm-sampling-interval`, `--print-source`, `--print-summary`, `--profile-from-start`, `--replay-mode`, `--section`, `--set`, `--target-processes`, `--warp-sampling-interval`。

<a id="cli-import-repro"></a>

## 远程采集、导入与配置文件是同一个步骤吗

Nsight Compute 2025.4.1.0 支持 `--chips`, `--clock-control`, `--csv`, `--hostname`, `--metrics`, `--mode`, `--nvtx`, `--nvtx-include`, `--open-in-ui`, `--page`, `--print-source`, `--print-summary`, `--query-metrics`, `--query-metrics-mode`, `--replay-mode`, `--section`, `--set`。

<a id="roofline-and-occupancy"></a>

## 高算术强度但 FLOP/s 低时怎样进一步分辨

先确认算术强度的工作和字节，检查 SM 与 DRAM 各自的峰值分母。该示例 kernel_B 的 2 个活跃 warp/最大 32 个算成 6.25%，并给每 block 48 KB shared 的限制；它不是所有 GPU 的最大驻留 warp 数。看读写方向、L1/L2/DRAM 事务、合并粒度和带宽，再区分 register 与 shared 的资源上限。

<a id="detail-50"></a>

Nsight Compute 2025.4.1.0 支持 `--kernel-name`, `--set`。

<a id="warp-stall-classification"></a>

## 如何区分 long/short scoreboard、barrier、throttle 与 not selected

先看 scheduler 的 active、eligible 和 issued，每种 stall 是对特定采样/周期的分类。long scoreboard 要结合访存来源；short scoreboard、barrier、math/memory throttle 要核对应依赖和资源。已 eligible 但未 selected 表示本次选择了别的 warp。只在参与线程和依赖全部限制为一个 warp 时才能用 warp 级同步替代更广的 barrier。

<a id="profile-build-evidence"></a>

## 调试构建、GPU 活动百分比和有效吞吐如何区分

用同编译目标核 ptxas 资源与行号，保留原 cubin；-G 等 debug 优化差异会改变性能。nvidia-smi 的 GPU 利用率近 100% 只说明时间窗内有工作，不等价于每周期有用吞吐饱和。采集前先通过数值验证，再按同形状、相同进程/rank、相同 cache/clock 选择基线；确认收益大小超过当前基线噪声。

<a id="profile-versus-harness"></a>

## NCU duration 和独立 harness 各量谁？

一组 B200 / CUDA 13.2、cutlass-dsl 4.3.4、Triton 3.6 的历史观察有两个不同 workload。CuTe reduce 的 NCU 单核为 13.15 µs，独立 harness 约 0.9 µs（约 14.6×）；同章另一个 forward 为 11.58 µs 对约 1.5 µs（约 7.7×）。未保存这两窗的 NCU Session、pass 数、完整 shape 与波动分布。把测得的两列分开报告，固定同一输入和计时边界，用独立、无 profiler 的 A/B 重复量性能。这两个商不能当作通用修正系数。

[B300 GPU1 背景竞争与独立程序吞吐](../2026.1/E40019-workload-preconditions-and-profiler-windows.md#workload-preconditions)

同一历史章还记过未改代码跨两台云 VM 的 0.33 ms 和 4.0 ms（约 12.1×）。原记录未给这两次 VM 的同版生产报告与负载对齐证据；测优化收益时，可在同一进程交错运行 baseline/candidate，另对未改代码的多次独立计时求波动。不可将两台 VM 的差直接归给 kernel 改动。

<a id="external-instrumentation-bound"></a>

## 第三方动态观测框架的开销能作当前 NCU 报告的数值吗

一份历史工具综述并列 CUPTI/NVBit 的 5.2% 与 eGPU 的 1.8% instrumentation overhead，另列 PTX injection <20 µs、MemTrace overhead <3%。表未交代卡、producer build、原运行、未插桩时长或各工具插桩时长，因而无法复算额外时长/基线时长，也不能将百分数移作 NCU 测值。若要在自己的任务测 overhead，应保存同输入无插桩与有插桩两窗，算 100×(T有−T无)/T无；注入延迟是单独的时间量。

固定版本 FlashInfer MLA 的 Perfetto 例以 batch 64、序列 1,024、128 heads 配 1,048,576 个 uint64 槽（8 MiB），预热后清空 buffer 再保留一次 instrumented run。首槽含 blocks/groups，其余槽按 tag 和 timestamp 两个 uint32 解释，按 block/group 和 begin/end 归属区间。插桩包含 block fence，异步 WGMMA 区间可重叠，多个区间之和不能当无插桩 wall time。另一个 fi_trace 的 definition JSON 只描述 API、shape、输入输出与检查；自动 dump 按名称去重，文件数也不能代 launch 数。两种文件都没有 NCU 的逐 launch PM 分母。

<a id="detail-54"></a>

## compute 和 DRAM 都低时是否应该继续增加 stage

另一个 B200 笔记在 128×256×64 tile 下 AB stages 上限 4，以供数窗 512 cycles 估 (4−1)×512=1536 cycles。该模型与实测 stall、TMA/barrier 和常驻 CTA 各有分母，新增 stage 还受每 CTA 动态 shared 限制。

<a id="counter-permissions-and-activity"></a>

## 时间线可用时，PM 计数为什么仍可能空缺

作者在 Modal 环境可用活动/墙钟追踪，但内核驱动限制非管理员的硬件计数；Verda 的对应 B200 作业可读计数。保留真实错误与采集环境，不能从活动时间推出缺失的 PM 字段，也不可把一台机器的权限限制推成产品永久缺少该能力。

<a id="latency-timeline-hints"></a>

## 怎样区分无工作提交、短 launch 间隙和 kernel 内吞吐不足

在 system timeline 查 kernel 间距、CPU 与复制活动，再看同一实际 action 的 SM/DRAM 数据。旧服务用间隙 >15%、Memory >80% 或 5–10 µs 的短 kernel 间隔作线索；阈值与 Prometheus/py-spy/PyTorch 等开销都依采集配置。nvidia-smi GPU busy 与设备内 occupancy/Tensor active 的分母不同。合并 KV store 或用 gputrc2graph 聚合时间线，仍要保留 rank、流和原始工作负载。

<a id="detail-57"></a>

## 怎样用 SASS 宽度和 stall 判断下一次对照

LDG.E.32/128、STS.32/128 与 LDS.128 描述本条指令的位宽。放宽到 128 位要有对齐、连续性和有效尾部，且应比较动态指令/sector 与时间；单看宽度不能说 128 总最优。LDSM.16.M88.4 是矩阵 shared load，HGMMA 是 Hopper 的 tensor 指令，静态存在不能定动态占比。示例 long_scoreboard 45% 只说明 L1TEX 等路径的依赖，要与同窗访问、eligible warp 和独立对照联合解释。

<a id="detail-58"></a>

## 怎样读取历史 AMD 采集脚本中的 dispatch 和 ATT 文件

脚本把最大的 stats_*.csv 作为候选，该示例约 115 KB、其他小于 35 KB；文件大小本身不能识别真正的 GPU kernel，须核 dispatch_id、kernel、设备和时间。原 ATT 参数指定 CU 1、SE/SIMD mask 0xf、buffer 0x6000000=96 MiB；CSV 排序代码按列名取 latency/stall/hit，不产生新采样。解码器许可及实际采集器依各自来源。

AMD Composable Kernel 的普通 GEMM profiler 则直接从问题尺寸算速率。通过实例的 `IsSupportedArgument` 后，以 invoker 的平均 ms 为分母，工作量为 2MNK FLOP、逻辑字节为 sizeof(A)MK+sizeof(B)KN+sizeof(C)MN。举一个算术输入，M=N=K=1024，A/B/C 都是 2 B，若均时 1 ms，则为 2.147483648 TFLOP/s 和 6.291456 GB/s。两数可由式子复算，均非特定 AMD 卡的实测，不能据逻辑 GB/s 还原某个 NCU action 的 DRAM traffic。ATH 的同版 rocprof 后端可由名字选到，但 collect_metrics 等四个方法均报未实现；已有 NVIDIA 阈值没有因此获得 AMD 校准。

这两个第三方实现随内部固定源码树可核。A4500 的六个二进制示教 action 以及 RTX 2080 Ti 的手册图另属 NVIDIA SDK 的外部旁证，不能把各自的报告或原机身份合并。

[RTX A4500 的六个带生产版 action](../../nvidia-sm86/2023.3.0.0/E40018-rtx-a4500-sobel-transpose-and-double3-actions.md#samples) · [RTX 2080 Ti 手册图的四类分母](../../../../hardware/nvidia/E10027-geforce-rtx-2080-ti-device-and-measurements.md#profiler-memory-tables)

<a id="detail-59"></a>

## 区分 bank-conflict 目录、指标查询与原二进制采集

nvcc -arch=sm_89 是编译目标，--generate-line-info 支持按行关联。nsys 跟踪 CUDA/OSRT/NVTX，ncu --query-metrics 枚举目录，真正的 --metrics 后面才是要测的程序。load、store 与 LDSM 的 l1tex/sm/smsp 名称和 rollup 不通用；1024³ 样例须核同一 binary、命令中的变体位及实际 action。grep 只过滤目录文本，没有采集 bank 冲突。

## 相关条目

[NCU 指标阈值、缺值与标签](E40004-metric-thresholds-and-missing-values.md) · [NCU 的相关 ID、绝对 PC 和源码](E40007-pc-correlation-and-source-lines.md)
