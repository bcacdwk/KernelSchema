# NCU · 将外部 benchmark 限定为可比的采集窗口

这里以 2025.4.0.0 的公开 B300 捕获为目标条件，再看不同项目的 harness 改了哪些输入。项目代码说明采集方法，不能替代这台卡的报告。

<a id="range"></a>

### 同名 kernel 有多次调用，怎样只取得目标那一遍

先从指定输入的一次普通运行确认 kernel 名、发生顺序、grid/block 和校验状态。限定 NVTX 范围与 kernel 过滤后，launch-skip 只对匹配项计数，launch-skip-before-match 则对全部 launch 计数。Moral 原 BF16 在预热后仅取范围内一次普通 launch；与另窗的 graph 多次计时要分开。若范围里出现两次同名函数，不能把第一次性能计数与第二次 duration 相除。[公开 B300 的一次普通 launch](b300-bf16-gemm.md#one-launch) · [2025.4 过滤语义](https://archive.docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html#profile)

<a id="single"></a>

### benchmark 的 --ncu-single 与 graph 均值是同一结果吗

FlashInfer 的 RoPE/FP8 cache 示例表明两者走不同控制流。single-run 仅执行一次 execute()，在 NVTX range 弹出前同步 GPU，随后直接返回五个空的计时结果；普通路径才进入 CUDA graph 计时。该选项使外部采集器容易选择一次调用，并不自行产生 graph 均值。其他脚本若只有命令示例，先核实际执行的入口与开关，不给示例命令补填 collector 或计数值。[单次与 graph 分支](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_rope_quantize_fp8_append_cache.py#L200-L214) · [实际入口选项](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_rope_quantize_fp8_append_cache.py#L276-L298)

<a id="checks"></a>

### 开 source counters 或省掉参考后，怎样仍然验证结果

固定 AKA launcher 需要 launch-skip≥0、launch-count≥1，使用匹配名、跳过数和计数选择采集。清除旧同名文件后须确认新 rep 已生成，导入后逐个核 action。默认 full、以及可能传入的 --kill yes，会影响目标进程能否运行结尾的验证；应先用相同输入单独取得正确性结果。CuTe 示例中的 --skip_ref_check（或项目自己的同义选项）只改变验证动作。--iterations、--warmup_iterations 是应用调用次数，不等于 NCU 为同一 action 重放了多少 pass。[AKA 参数检查、输出与采集](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/evaluation/ncu_profile.py#L223-L281)

<a id="cross-rank"></a>

### 多 rank 配方在别的 GPU 上能复用哪些部分

DeepGEMM 的原脚本先暖 JIT 缓存，随后用 application replay、PmSampling 和 SourceCounters，按实际多 rank 参与者设置通信器与锁步，并筛一个具名 SM100 kernel。profile-only 分支和正确性运行分别存在。迁到其他卡先重新解析实际函数、参与 rank 数、可用 section 与是否需要 lineinfo，再确认每一遍重放稳定命中同一调用。不要把原脚本的 SM100 过滤名倒推成 B300 的实测。[多进程过滤和采集集合](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/scripts/run_ncu_mega_moe.sh#L48-L86)

<a id="raw"></a>

### 为什么 helper 的 0 与原字段缺失不是一回事

在宽 CSV 先读字段行、单位行和属于同一 launch 的值。AKA 解析器在能读取明确的 DRAM 总字节时优先使用；若拆成读写，必须两侧同时有值才能相加。若 L2 已给 byte，不应再把另一列 sector 乘 32 后叠加。原 helper 的回退可选 range 0/action 0，因此请求的 kernel 未命中时须再比 action.name()。对可加计数检查总量，比例或均值不在来源不同的样本间直接相加。[读表及数据归并](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/evaluation/ncu_profile.py#L32-L158) · [真实报告的字段结构与可用分母](b300-resource-and-rollup-checks.md#structure)

[返回NCU 专题](b300-bf16-gemm.md#replay-controls) · [GPU Wiki 目录](../../../../README.md)

<a id="select-action"></a>

### 我需要第二次 foo，还是进程的第二次 launch

假设实际序列为 warmup、foo、bar、foo。匹配 foo 后再用 `-s 1 -c 1` 会选末尾的 foo；`--launch-skip-before-match 1 -k foo -c 1` 会先跳过 warmup，再选第一个 foo。还可用 `--kernel-id "::foo:2"`；名字和调用次数在相应上下文、stream 作用域内解释。对多个 GPU 分别计跳过/采集数可以选 per-gpu；要分别考察每种 grid、block 和 shared-memory 配置则选 per-launch-config。global 对所有符合条件的 launch 共用计数。指定设备可用 `--devices 0,2`。同次 NVTX push/pop 范围写成 `--nvtx --nvtx-include "A_range/"`，有 domain 时加 `Domain-A@`。kernel 名可用 `-k regex:"foo|bar"`。需要提前结束的用户可另指定 `--kill yes`。 [ncu-profiling-guide 43–90 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L43-L90) · [Nsight Compute 2025.4 CLI](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html#command-line-options)

<a id="report-pages"></a>

### 要核 06 号 BF16 的 DRAM 字节、采集过程和 PC，选哪一页

`ncu -i report.ncu-rep --page raw --csv` 导出原计数、设备属性和 launch 配置；details 面向 section 的量、单位与规则分析，session 面向本次采集设置和进程/设备，source 提供可用的 SASS、PTX、CUDA 关联。遇 source 页缺 CUDA 行表时，仍可从 raw 核同一 action 的字节数，另查生产 cubin 的 line info。采集时 `ncu ./app` 将基本报告写到终端，`-o report` 保存可离线导入的原件；`--set full` 会请求更多 section，也可能增加重放。 [ncu-profiling-guide 7–41 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L7-L41) · [Nsight Compute 2025.4 CLI](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html#command-line-options)

<a id="filter-section"></a>

### 应该先采哪些 section 才能区分内存、发射与占用

先用 SpeedOfLight 看 compute / memory 两个容量比例。MemoryWorkloadAnalysis 可区分带宽、存储单元忙与发射通路繁忙，ComputeWorkloadAnalysis 用于定位 SM 管线和指令率。LaunchStats 给 grid/block；Occupancy 给驻留 warp 与上限；SchedulerStats 分开 active、eligible、issued。WarpStateStats 解释等待，InstructionStats 给 SASS 分布，SourceCounters 给有采样依据的源码分支与停顿；PM Sampling 按时间看计数变化。先列当前安装的 `ncu --list-sets`、`--list-sections`，再按芯片 `--query-metrics --chips gh100 --query-metrics-mode all`。basic 默认以高层吞吐和启动/占用为主，full 收集所有可用 section。 [ncu-profiling-guide 100–128 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L100-L128) · [Nsight Compute 2025.4 CLI](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html#command-line-options)

<a id="replay-which-state"></a>

### kernel 依赖 CPU，或者两个 kernel 必须并发，该如何重放

单核 kernel replay 在多个 pass 之间恢复该 kernel 写过的内存；单 pass 可省去保存与恢复。kernel 需要主机介入时，可用 application replay 多次执行程序，保证输入、kernel 匹配与执行次序可重现。range replay 捕获限定范围内受支持的 CUDA API 和 kernel，可保留范围内必要的并发。app-range 重跑程序中的范围，依赖可重复的应用行为。用 NVTX 或 profiler start/stop 标定同一个范围。若 CUDA Graph 含必须并发的节点，按 graph 采集可保留整个工作负载和跨节点缓存效应；若需单一 kernel 节点，则按 node 采。[九个 B300 BF16 单独 action](b300-bf16-gemm.md#gemm-hot) [ncu-profiling-guide 161–180 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L161-L180) · [ncu-profiling-guide 183–197 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L183-L197) · [ncu-profiling-guide 357–364 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L357-L364) · [Nsight Compute 2025.4 CLI](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html#command-line-options)

<a id="sampling-subject"></a>

### PM 采样与 warp 采样能分别回答什么

PM Sampling 在 kernel 内按时间观测性能计数变化；warp sampling 周期性抽取 warp 状态，可按 PC 和 stall reason 做分布。单个静态地址的反汇编不能证明在该次报告中被采到。要报告 PC 的停顿比例，需要同一 action、采样命中次数及其分母。调节 warp sampling 参数时，固定该版采用的周期编码；分析报告时记录实际采样间隔。 [ncu-profiling-guide 366–370 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L366-L370) · [ncu-profiling-guide 377–379 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L377-L379) · [Nsight Compute 2025.4 CLI](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html#command-line-options)

<a id="window-drift"></a>

### 命中率超过正常范围，怎样复查跨 pass 偏差

若命中数与请求数需多个 pass 采集，短 kernel 的工作分配变化就可能影响比值。并发显示、copy 或其他引擎也会使用共享 L2/DRAM/PCIe。保留原分子与分母，尽量减少同时采的指标、控制旁路工作，再用足够长的稳定输入重复；旧指南建议以超过 20 µs 的工作负载试验。这是降低方差的经验值。 [ncu-profiling-guide 470–476 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L470-L476) · [Nsight Compute 2025.4 CLI](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html#command-line-options)

<a id="timeline-to-kernel"></a>

### 一轮训练时间长，先排 CPU 提交、拷贝还是 kernel 内停顿

从时间线把 NVTX 标记的阶段和底层 CUDA 事件对应。两次 kernel 之间的空隙先看 CPU 提交、Python/GIL 与 launch 时延，连续小提交可试 graph；HtoD/DtoH 与计算完全串行则检查 stream、pinned buffer 和依赖事件。宿主在 cudaDeviceSynchronize 或 cudaStreamSynchronize 长时间阻塞时，确认实际需要等待的 producer，用事件限定依赖。随后只对时间占比高的实际 launch 做 NCU 采集。 [nsight-profiling-practice 91–108 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nsight-profiling-practice.md?plain=1#L91-L108)

<a id="pc-counters-or-timed-samples"></a>

### 为什么同一报告的源码行停顿数与 timed-warp 样本表会不同

从每种 stall 指标的实例读热点时，固定 helper 只接收有 correlation ID 的计数，把 ID 当 PC 并累加非零值；找不到 source_info 的 PC 放到 `("?", 0)`。另一条 timed-warp 路径逐条按实际 PC 与 stall reason 计数，并把 out-of-cubin 样本分开。其完整性检查要求 in-cubin + out-of-cubin = 总样本数，且有源码行的 in-cubin + 无行归属的 in-cubin = in-cubin 数。例如 100 个样本中 4 个在模块外，另 7 个模块内无源行，则行表只应解释 89 个。两个 helper 处理的源字段及筛选条件不同，比较前核对报告、action、采样集合及丢失归属。[逐 PC stall counters 与未知行](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/extract_stall_hotspots.py#L64-L106) · [逐 timed sample 与模块边界](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/warp_stalls.py#L54-L91) · [两条守恒式](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/warp_stalls.py#L203-L216)

<a id="tagged-reports"></a>

### 批量比较两个 NCU 报告时为什么要给每份文件独立 tag

固定批处理工具接收重复的 --report 和 --tag，从每份报告选择 action，为 tag 单独保存完整指标归档及筛选后的量。比较输出根据 tag 取对应的指标集合，比对之前仍应复核具体 action、kernel、单位与工作量。两个路径只给一个 tag 会被命令行数量检查挡住。两个指向同一文件的 tag 也不形成两次独立运行。[实际取值与输出文件](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/analyze_reports.py#L48-L94) · [输入数目检查](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/analyze_reports.py#L95-L120)

<a id="repo-cli"></a>

### 重跑作者 CuTeDSL 示例时应保留哪些形状与迭代参数

原件给出 ncu 命令、被调用的脚本和示例参数。移植命令时保留 dtype、tile/cluster、实际 M/N/K 与 --iterations，另记自己运行的 NCU 版本和 GPU；--skip_ref_check 的采集需要另窗做数值校验。

| 工程中的 NCU 示例 | 原位置 |
|---|---|
| <a id="sample-272bc95186f"></a>`ncu python examples/ampere/tensorop_gemm.py --mnkl 8192,8192,8192,1 --atom_layout_mnk 2,2,1 --ab_dtype Float16 --c_dtype Float16 --acc_dtype Float32 --a_major m --b_major n --c_major n --skip_ref_check --iterations 2` | [tensorop_gemm.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/ampere/tensorop_gemm.py#L85-L90) |
| <a id="sample-351704833b7"></a>`ncu python examples/blackwell/dense_gemm_persistent.py --ab_dtype Float16 --c_dtype Float16 --acc_dtype Float32 --mma_tiler_mn 256,128 --cluster_shape_mn 2,1 --mnkl 8192,8192,8192,1 --use_tma_store --use_2cta_instrs --warmup_iterations 1 --iterations 10 --skip_ref_check` | [dense_gemm_persistent.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py#L91-L96) |
| <a id="sample-39d10b18515"></a>`ncu python examples/blackwell/dense_gemm_software_pipeline.py --ab_dtype Float16 --c_dtype Float16 --acc_dtype Float32 --mma_tiler_mn 256,128 --cluster_shape_mn 2,1 --mnkl 8192,8192,8192,1 --use_tma_store --use_2cta_instrs` | [dense_gemm_software_pipeline.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/blackwell/dense_gemm_software_pipeline.py#L92-L96) |
| <a id="sample-548c576abe1"></a>`ncu python examples/blackwell/fmha.py --qk_acc_dtype Float32 --pv_acc_dtype Float32 --mma_tiler_mn 128,128 --q_shape 4,1024,8,64 --k_shape 4,1024,8,64 --is_persistent --warmup_iterations 10 --iterations 10 --skip_ref_check` | [fmha.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/blackwell/fmha.py#L82-L87) |
| <a id="sample-75e2b2059b7"></a>`ncu python examples/ampere/sgemm.py --mnk 8192,8192,8192 --a_major m --b_major n --c_major n --skip_ref_check --iterations 2` | [sgemm.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/ampere/sgemm.py#L77-L80) |
| <a id="sample-75eb19a9110"></a>`ncu python examples/ampere/elementwise_add.py --M 2048 --N 2048 --benchmark --iterations 10 --skip_ref_check` | [elementwise_add.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/ampere/elementwise_add.py#L131-L131) |
| <a id="sample-9e3482ff4ce"></a>`ncu python examples/blackwell/grouped_gemm.py --ab_dtype Float16 --c_dtype Float16 --acc_dtype Float32 --mma_tiler_mn 128,64 --cluster_shape_mn 1,1 --problem_sizes_mnkl "(8192,1280,32,1),(16,384,1536,1),(640,1280,16,1),(640,160,16,1)" --num_groups 4  --tensormap_update_mode SMEM --warmup_iterations 1 --iterations 10 --skip_ref_check` | [grouped_gemm.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/blackwell/grouped_gemm.py#L74-L79) |
| <a id="sample-a10a7791d3c"></a>`ncu python examples/blackwell/dense_blockscaled_gemm_persistent.py --ab_dtype Float4E2M1FN --sf_dtype Float8E8M0FNU --sf_vec_size 16 --c_dtype Float16 --mma_tiler_mn 256,128 --cluster_shape_mn 2,1 --mnkl 8192,8192,1024,1 --warmup_iterations 1 --iterations 10 --skip_ref_check` | [dense_blockscaled_gemm_persistent.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/blackwell/dense_blockscaled_gemm_persistent.py#L98-L103) |
| <a id="sample-b58ba915578"></a>`ncu python examples/hopper/dense_gemm.py --mnkl 8192,8192,8192,1 --tile_shape_mnk 128,256,64 --cluster_shape_mn 1,1 --a_dtype Float16 --b_dtype Float16 --c_dtype Float16 --acc_dtype Float32 --a_major k --b_major k --c_major n` | [dense_gemm.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/hopper/dense_gemm.py#L87-L91) |
| <a id="sample-cbea16fbcf5"></a>`ncu python examples/blackwell/dense_gemm.py --ab_dtype Float16 --c_dtype Float16 --acc_dtype Float32 --mma_tiler_mn 256,128 --cluster_shape_mn 2,1 --mnkl 8192,8192,8192,1 --use_tma_store --use_2cta_instrs` | [dense_gemm.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/blackwell/dense_gemm.py#L92-L96) |
| <a id="sample-d394d3a2c8c"></a>`ncu python examples/ampere/flash_attention_v2.py --dtype Float16 --head_dim 128 --m_block_size 128 --n_block_size 128 --num_threads 128 --batch_size 1 --seqlen_q 1280 --seqlen_k 1536 --num_head 16 --softmax_scale 1.0 --is_causal --skip_ref_check` | [flash_attention_v2.py](https://github.com/NVIDIA/cutlass/blob/b2dd65dc864e09688245b316ac46c4a6cd07e15c/examples/python/CuTeDSL/ampere/flash_attention_v2.py#L83-L86) |

<a id="rtx5060-rms-pingpong"></a>

### RTX 5060 的 RMS epilogue 计时支持改 pingpong 默认值吗

QuACK 用 RTX 5060 8 GB、BF16、4096³、cluster=(1,1)、dynamic persistence。预热 500 ms，每次调用再 warmup 2，七次 CUDA event 取第二小；独立做三次调用，再从三个代表值取最好和次好，单位 ms。

| MMA tile | pingpong 关：最好 / 次好 | pingpong 开：最好 / 次好 |
|---|---|---|
| 128×64 | 3.441 / 3.444 | 3.338 / 3.339 |
| 64×128 | 3.461 / 3.469 | 3.348 / 3.348 |

要归因，保持同一输入、tile、swap_ab、预热与 persistence，用 ncu --profile-from-start off 配合原脚本 --profile 分开捕获配置。先比每线程寄存器、每 CTA shared 与实占用、活跃 warp/CTA，再核 tensor/memory pipe 与 barrier stall，区分资源压力与 epilogue 串行。原作者把 pingpong=False 更快列作待调查问题，以上四个计时行在该方阵上实际为 True 更快。原记录未给这四行的生产 NCU 版本与可复导报告。[该次测法和四个原行](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/sm120_ncu_profiling.md?plain=1#L88-L113) · [采集命令与诊断](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/sm120_ncu_profiling.md?plain=1#L143-L216)

<a id="source-p-sectors"></a>

## 一个 warp 的 request、sector、wavefront 能否相互替代？

NCU 2025.4 术语里 request 是一次对硬件单元的访问请求，可含多个 sector；32 B 对齐的 sector 是较小的数据单位。一次请求至少形成一个 wavefront；同一 wavefront 的工作并行，通过多个 wavefront 的工作分多个周期处理。每个 warp 连续读 32 个相邻 FP32 可推算 4 个对齐 sector，从此几何数本身无法得出 wavefront 数或 DRAM 字节。 [按 lane 计 sector](../../../../programming/cuda-cpp/vector-copy-tail.md#source-c-sector)

[ncu-profiling-guide.md L223–229](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L223-L229) · [cuda-performance-fundamentals.md L14–30](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L14-L30) · [ProfilingGuide 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/ProfilingGuide/index.html#quantities)

<a id="source-p-ssu"></a>

## 两个 SSU sweep 在 --ncu 下返回 0.0 是零耗时吗？

FlashInfer 的 MTP 和 SOL sweep 在 NCU 分支各调用一次 kernel、同步，并返回 0.0 作为控制值；最后的计时汇总在 --ncu 下跳过。另一 checkpointing_ssu 的 --profile 在进入参数遍历前调用 cudaProfilerStart，结束后 Stop，一个包围范围内可含多组配置。使用者仍需在报告中定位 action 和所需输入；将占位值送进回归表会误判。

[bench_ssu_sweep_mtp.py L92–112](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_mtp.py#L92-L112) · [bench_ssu_sweep_sol.py L244–258](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L244-L258) · [bench_checkpointing_ssu.py L1262–1273](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1262-L1273)

<a id="historical-metric-import"></a>

## 旧运行日志的 ns、µs 与时钟控制应怎样配对？

AKA 固定版的 trace-mining 解析器只在原行或独立单位栏已标明单位时转换。NCU 的 gpu__time_duration.sum 读本行单位，decode 表另用 ms，行首单位声明的 digest 可沿用到同一块。shape、mode、统计窗和 kernel 名都需保留。该网关的 NCU 固定传 --clock-control none，运行时锁频由 Agate 的 --lock-clocks 负责。非必需指标无权限时保留已有 kernel；整次空采集应保留工具退出状态与诊断。网关对 NCU 2026.1+ 的 rank 排序或 context 约束不能移给旧采集器。

[metrics.py L6](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/skills/session-trace-mining/scripts/metrics.py#L6-L138) · [evaluation.md L112](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/skills/atrex-gpu-gateway/reference/evaluation.md?plain=1#L112-L123)

<a id="nvbench-stf-profiles"></a>

## 怎样保留 NVBench 的 source 和 STF 的 NVTX kernel 名？

CCCL 示例用 NVBench 的 --profile 与 -d 0 选择单设备工作，再让 ncu 使用 --set full --import-source yes -o base.ncu-rep。-f 会覆盖同名输出，宜用唯一报告名。固定文档要求打开报告的 ncu-ui 至少能读取生产端版本。STF 示例用 --section=ComputeWorkloadAnalysis --nvtx --print-nvtx-rename=kernel 以任务名定位 launch。两者是可复现采集方法，原命令没有提供某次 B300 实跑结果。

[benchmarking.rst L301](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cub/benchmarking.rst#L301-L336) · [stf.rst L2504](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/docs/cudax/stf.rst#L2504-L2570)

<a id="profile-only-mode"></a>

## 启动器切到 profiling 模式后，正确性和进程范围如何核对？

DeepGEMM 的 mega-MoE --ncu-profile-only 跳过 correctness test；--local-rank-idx 让单进程对应指定本地 rank。另两套工具脚本按 dev==gpu 选 ncu，其余设备选 acu，并分别传 kernel 名/筛选条件、metric 和输出路径。kernelkit 从 profiler 或 sanitizer 环境判断当前运行模式。环境检测和输出文件名均不能证明采集对象存在，正确性应使用相同输入在正常分支另核。

[test_mega_moe.py L132](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/tests/test_mega_moe.py#L132-L299) · [utils.py L842](https://github.com/t-head/DeepGEMM-for-sail/blob/f89eae10c0e90c20630b50e4314448f01321bfba/tests/utils.py#L842-L866) · [utils.py L253](https://github.com/t-head/FlashMLA-for-sail/blob/8290ad99c77ebe884a68a2582d6e4f34820d3742/benchmark/utils.py#L253-L292) · [utils.py L24](https://github.com/t-head/FlashMLA-for-sail/blob/8290ad99c77ebe884a68a2582d6e4f34820d3742/tests/kernelkit/utils.py#L24)

<a id="flashinfer-profile-range"></a>

## SSU 和 Mamba 的单次计量怎样从 profile 标志中定位？

MTP/SOL 的 NCU 单次调用分支同步后返回 0.0 控制值，跳过常规汇总。Mamba SSD combined 的 NCU 模式要求给 --batch 和 --nchunks，针对这对配置发起一次 kernel。checkpointing_ssu 的 --profile 则在外层参数遍历前后调用 cudaProfilerStart/Stop，可覆盖多项配置。一次 profiler 区间、一次 GPU action 和返回占位值是三种不同对象。

[bench_checkpointing_ssu.py L19](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L19-L1398) · [bench_mamba_ssd_combined.py L14](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_mamba_ssd_combined.py#L14-L655) · [bench_ssu_sweep_mtp.py L103](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_mtp.py#L103-L419) · [bench_ssu_sweep_sol.py L253](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L253-L568)

<a id="coalescing-requested-vs-actual"></a>

## QuACK 的 1 CTA×1 warp 对照改变了什么？

--blocks 1 --warps-per-block 1 是便于逐 warp 分析的低占用设置。脚本以 requested useful bytes 除以时间报告带宽；要追到真实 cache/DRAM 事务，另外选择 SpeedOfLight、MemoryWorkloadAnalysis 及本机可采指标，保留具体 pattern、向量宽度和命中条件。这个小 launch 不能代替满设备峰值。

[global_memory_coalescing.py L157](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/global_memory_coalescing.py#L157-L1855)

<a id="pm-sampling-axis"></a>

## PM 采样曲线与某个 kernel 的整段平均怎样区分？

DeepGEMM quick_plot_pm 先按 chip 查询可用指标（脚本默认 gb100），再从所选 .ncu-rep 提取采样序列。按实际测量单位和时间戳比较同一窗口，绘图 PNG 是派生物。--chip、默认报告文件名及脚本中的候选指标本身不能确定报告由哪张卡或哪版 NCU 产生。

[quick_plot_pm.py L2](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/scripts/quick_plot_pm.py#L2-L423)

<a id="sm120-profiling-range"></a>

## 已有 RTX 5060 指导为什么从 --profile-from-start off 开始？

QuACK 的原说明让宿主先做准备，将 ncu --profile-from-start off 与程序的采集范围配对。比较不同 tile 或 persistent/非 persistent 时固定输入、排除预热，按单 action 查看资源、每线程寄存器和时间。该固定源码的 SM120 操作说明和 RTX 5060 窗口保持原卡身份。

[sm120_ncu_profiling.md L1](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/sm120_ncu_profiling.md?plain=1#L1-L181)

<a id="b200-ncu-vs-wall"></a>

## NCU 的单 launch 时长怎样与独立计时配对？

旧案例为 B200、CUDA 13.2、Triton 3.6、cutlass-dsl 4.3.4。作者观察某 Triton 前向在 NCU 为 11.58 µs、独立 harness 约 1.5 µs，CuTe reduce 为 13.15 对约 0.9 µs。二者的比值不同，不能按旧文概述的约 5–20 倍作通用校正。原报告的 Duration 仍是该采集条件下该 action 的指标；记录 replay、cache、时钟和调用边界，用同输入的独立事件/graph 测实际优化效应。staging 可能增加 shared 往返和 barrier，即使 occupancy 上升也未必缩短时间。多个逻辑任务合成一个 CTA 可摊销搬运，但总 CTA 不足一波时又会暴露尾部。 [旧章原例](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-measurement-discipline.md?plain=1#L1-L76)

<a id="b200-timing-repeat"></a>

## 比较小于噪声的改动时怎样报告方差？

固定 GPU、时钟、shape、batch 及后台负载，同进程交错跑 A/B，再用未经修改的 A/A 重复测噪声基线；按受改动和未改动的 workload 分层报告，单次有标签运行的 shape 不能与来自另一组方差测量的 shape 直接拼接。旧作者在共享 VM 对同一代码见 0.33 与 4.0 ms，并把约 15%、三种以内 shape、2–3 倍方差等作为本项目的经验。把样本数、统计量和量纲写明，低于实测噪声且缺少与机制一致的计数时保持未决。 [旧章原例](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-measurement-discipline.md?plain=1#L77-L130)

<a id="b200-graph-missing-action"></a>

## graph replay 没有匹配 action 时，怎样区分过滤与漏捕获？

先在相同输入取消 kernel/NVTX 过滤并限制少量 launch，判断是正则/范围不匹配还是根本没有目标 action。原工件若捕获 CUDA graph，可在只采集路径关闭 graph，独立计时仍使用生产路径。怀疑陈旧输出导致假通过时，在固定地址改输入、重放后核完整数值；另用已知应更新的位置设置 sentinel 或用预期非零的输出作对照。清零不适用于正确答案本来就是零的 case，且错误的当前 stream、FFI 绑定和未参与 replay 的副作用要分别核查。 [旧章原例](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-measurement-discipline.md?plain=1#L131-L211)

<a id="b200-host-overhead"></a>

## 很短的算子应如何区分宿主提交和设备工作？

旧 harness 对某路径曾见约 80 µs 的调用下限。动态尺寸、读回设备标量、to host 或同步会影响宿主 wall；先固定地址和 shape，分别核事件 GPU 窗与含分配/调度/同步的 API 窗。图回放适合固定 work，只能在 sentinel 与完整输出通过后用于对比。PDL 是否有用应比较同实际流、相同依赖的 enable/disable，不能由工具是否附着决定。 [旧章原例](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-measurement-discipline.md?plain=1#L212-L264)

<a id="ncu-rule-multiple-stalls"></a>

## 怎样把某条规则的 Est. Speedup 变成可证伪的实验？

NCU 规则值是该局部问题的估算。记录它假设移去的工作与保持不变的其他瓶颈，再分别核前后绝对 sector、指令数、活跃 warp 和 wall。旧笔记以一个主 stall 超过约 60% CPI、其他低于约 15% 为较单一的情形；多种 stall 各约 30% 时可能相互替代。50–80% 的“实现估计比例”等经验属于旧作者样本而非 NCU 合同。对齐、padding、少量 histogram 复制，与增加排序、同步、大量寄存器和 shared 的改造应分别测。不要把三条规则的百分比相加。 [旧章原例](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-rule-est-speedup-meta-rules.md?plain=1#L1-L91)

<a id="ncu-rule-moe-counterexample"></a>

## 为什么 bank、sector 或 barrier 指标改善，MoE 的 wall 反而可以变差？

在作者的原迭代中，V8 规则称 bank conflicts 27.52%，实际冲突未变，wall +24.5%；V10 规则称 uncoalesced stores 48.85%，a_map 比例从 68% 到 61%，但绝对 sector 上升，排序指令量约 5.8 倍，wall +41.5%。V11-A 的 barrier 规则 45.27%，Warp Cyc/Inst 下降 43%，occupancy 却从 64% 到 21%，wall +25.1%。V9 四路 bank 复制约用 5 KB shared，Eligible Warps/Sched +52%、Warp Cyc/Inst −10.6%，该轮 wall 大致不变。用同一 shape 检验是否新增同步、shared 和分支；“三次相似回退后先停”的说法只是本作者的预算选择。 [旧章原例](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-rule-est-speedup-meta-rules.md?plain=1#L92-L156)

<a id="sm120-global-only-l1"></a>

## 怎样在 SM120 的 TMA 路径区分全 L1/TEX 命中率与 global LSU 子集？

旧作者在 SM120、CuTe 4.4.2、ncu 2025.2.1 的 V2 TMA 窗，M=6144、K=4096。sm__inst_executed_pipe_tma.sum=6144，smsp__inst_executed_op_global_ld.sum=990、shared_ld.sum=196608。LSU global-load sector 总 990，其中 hit 880、miss 110，故该 traffic 的命中率 88.9%；local load sector=0，ldsm.sum=0。总 l1tex__t_sector_hit_rate.pct=49.93%，分母涵盖其他流量。不能将 196608 个 shared 指令和 880 个 sector 直接相加还原 49.93%。作者把少量 LSU 读解释为 110 SM 的 scale 广播，把大量 tile 数据归 TMA；核实际 grid、预期的 row_tiles×col_chunks×buffers 与该类指令计数。要把这一经验推广到 Hopper/Ada，需同采集器的指标定义和独立分解窗。原章仅给原日志相对路径。 [旧章原例](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-ncu-l1-hit-rate-shared-pollution.md?plain=1#L1-L75)

<a id="legacy-tool-option-semantics"></a>

## 如何辨别旧命令选择了哪次采集、哪些指标，还是只导出或查询？

从要获取的 evidence 选择命令。下面保留旧例中实际出现的参数以及缺件：占位的应用、过滤正则和输出文件必须在真实环境填写。查询/导出、请求采集和已有某次报告是三个不同状态；仅接受参数不会验证设备或应用已执行。

<a id="host-waits-vs-stall"></a>

## 什么时候应从 Nsight Systems 时间线转向 kernel 内部的 stall？

若 cudaDeviceSynchronize 在宿主线程视图占很大比例（旧例以 50% 为排查线），它可能只在等待此前提交的 GPU 工作。先查调用前的 GPU 活动、隐式读回、训练迭代与 NVTX 界线，再判断是否能移除同步。Megatron 的 --profile 是应用开关，需从实际采集按 rank/iteration 定位。smsp__average_warp_latency_issue_stalled_dispatch_stall.pct 属 warp 调度层；这个百分比不是宿主线程的等待占比。

[cuda-performance-fundamentals.md L296](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L296) · [operator-optimization-cookbook.md L109](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L109) · [training-optimization-practice.md L146](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/training-optimization-practice.md?plain=1#L146)

<a id="old-rope-bw-counter"></a>

## 一个有效 GB/s 与工具的 throughput 百分比能否互相替代？

固定旧 cookbook 将某个 shared/float4/XOR 转置版本记为 323.6 GB/s、相对起点 2.73 倍；作者另给“理论带宽的 84.2%”和 NCU compute memory throughput 92%。不同列不共用分母。RTX 5060 的另一 RoPE 记录给有效 325 GB/s、所列物理参照 337 GB/s，原文印为 96.4%，另报 NCU 的 97%；先逐字段对齐有效读写字节与时间，不能把两个百分比当实际 DRAM 字节。

[operator-optimization-cookbook.md L234](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L234-L298)

<a id="baseline-evidence"></a>

## 开始优化前要保存哪一个可比较的基线？

先确定输出/容差与 shape，用同一输入、同一 harness、一次具名 kernel launch 对齐正确基线和候选。把报告、raw、details、可用的 source/PM 导出、PTX/SASS、构建命令与独立计时分别关联到同一次实验；只在正确性本身依赖采集失败时，单开故障调查。改进或回退应由同口径 A/B 和独立性能窗支持。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--list-sections`。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L1-L56) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="capture-baseline-candidate"></a>

## 怎样避免将预热、另一个进程或另一个 shape 当作候选？

固定 kernel 正则、launch skip/count、device/rank 与驱动参数，基线/候选仅替换目标实现。先小范围采集必要 sections，完整指标可能触发多轮 replay；保存本版报告和原单位 CSV。若导出命令允许失败，空 source 或 sampling 输出应记为不可用，不能填零。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--csv`, `--import`, `--import-source`, `--kernel-name`, `--launch-count`, `--launch-skip`, `--metrics`, `--page`, `--query-metrics`, `--section`, `--set`, `--target-processes`。 其余原拼法（可属于 nsys、应用参数、后续版本或旧写法）为 `--dtype`, `--impl`, `--shape`，未据此核准本版 NCU。

该节明确写出的 metric 名包括 `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`, `lts__t_bytes.avg.pct_of_peak_sustained_elapsed`, `sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_elapsed`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__warps_active.avg.pct_of_peak_sustained_active`, `smsp__warp_issue_stalled_barrier.sum`, `smsp__warp_issue_stalled_long_scoreboard.sum`, `smsp__warp_issue_stalled_membar.sum`, `smsp__warp_issue_stalled_mio_throttle.sum`, `smsp__warp_issue_stalled_no_instruction.sum`, `smsp__warp_issue_stalled_short_scoreboard.sum`, `smsp__warps_eligible.avg.per_cycle_active`；可采性另取目标 chip 的 query。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L57-L148) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="sample-map-source"></a>

## PM/SourceCounters 指到一条热点语句时怎么复核实际指令？

记录实际采样配置和时间/PC 轴，选择同 action 的源码与 SASS 映射，查 inline PTX 或生成物的完整指令，不按函数名或代码行猜 PC。no_instruction/imc_miss 只提示前端/取指压力；对照实际代码大小、spill、标量化、barrier、TMA 或 MMA 指令与另一构建的同一热点。若缺 --page source 或关联信息，保留能证的聚合层。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--csv`, `--import`, `--list-sections`, `--page`, `--section`。 其余原拼法（可属于 nsys、应用参数、后续版本或旧写法）为 `--dump-ptx`, `--dump-sass`, `--inplace`，未据此核准本版 NCU。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L149-L209) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="counter-diagnosis-map"></a>

## 先看哪几级计数，才能把低吞吐归到一个可检验假设？

先核 grid/block/cluster、寄存器和动态 shared，再读各自 sustained-peak 分母下的 SM、Tensor、L1/L2、DRAM；occupancy、active/eligible/issued warp 与 stall 比例各有不同分母。long scoreboard 提示未满足的依赖，不能直接证明 HBM miss；short scoreboard、MIO/pipe throttle、barrier、not_selected 等与 SASS、global/shared 的拆分计数对齐。Hopper/Blackwell 的 TMA、mbarrier 和消费 MMA 分属不同阶段；先判断哪个真实生产者/消费者被挡。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--query-metrics`。

该节明确写出的 metric 名包括 `dram__bytes_read.sum`, `dram__bytes_write.sum`, `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`, `gpu__time_duration.sum`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`, `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`, `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`, `launch__block_size`, `launch__grid_size`, `launch__occupancy_limit_registers`, `launch__registers_per_thread`, `launch__shared_mem_per_block_static`, `lts__t_bytes.avg.pct_of_peak_sustained_elapsed`, `lts__t_bytes.sum`, `sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_elapsed`, `sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__warps_active.avg.pct_of_peak_sustained_active`, `smsp__inst_executed.avg.per_cycle_active`, `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct`, `smsp__warp_issue_stalled_`, `smsp__warp_issue_stalled_barrier.sum`, `smsp__warp_issue_stalled_imc_miss.sum`, `smsp__warp_issue_stalled_long_scoreboard.sum`, `smsp__warp_issue_stalled_membar.sum`, `smsp__warp_issue_stalled_mio_throttle.sum`, `smsp__warp_issue_stalled_no_instruction.sum`, `smsp__warp_issue_stalled_not_selected.sum`, `smsp__warp_issue_stalled_short_scoreboard.sum`, `smsp__warps_eligible.avg.per_cycle_active`；可采性另取目标 chip 的 query。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L210-L281) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="test-one-mechanism"></a>

## 怎样把一个 profile 结论变成下一项最小 A/B？

记录“观察→假设→唯一改变量→预期受影响的计数→同输入 wall/正确性”。例如 global 访问合并先核每请求的 sector 和真实字节；barrier 等待要核参与者、stage 与资源。原稿约 85% 相关峰值为其经验性暂停线，不能宣布普适上限。链接、目录结构与输出格式只服务这条证据链。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L282-L310) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="cli-pages"></a>

## session、details、raw 和 source 各能确认什么？

session 用于核生产/运行会话；details 给 section 解读，raw 给原 metric 的值、单位和聚合，source/SASS 还要有行号或 PC 关系。--import 读取既有报告，--csv/--print-units/--page 决定展示，-o/-f 决定输出与覆盖；打印出 CLI 结果不等于另一次硬件运行。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--csv`, `--page`, `--print-source`, `--set`。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L1-L42) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="exact-launch-filter"></a>

## 该如何同时锁定进程、GPU、kernel 与第几次调用？

原例涉及名称及名称表示、正则 kernel-id、NVTX include/exclude、设备选择与数量限制。每进程/上下文/设备的过滤作用域要单列；--launch-skip、--launch-skip-before-match 与 --launch-count 对已匹配或未匹配 launch 的顺序不可互换。Python 调用栈过滤只对具备相应栈信息的记录有效，先对一次已知 launch 校验实际 action。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--call-stack-type`, `--devices`, `--kernel-id`, `--kill`, `--launch-skip-before-match`, `--nvtx`, `--nvtx-include`, `--python-include`。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L43-L97) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="metric-suffix"></a>

## 选 section 时怎样区分原始量、派生后缀和峰值口径？

--list-sets、--list-sections、--query-metrics 和可用 chip 查询先确认本版能力。raw、ratio、throughput 各有单位与分母；sum/avg/min/max 是不同 rollup，per_cycle_active 与 per_cycle_elapsed 不能替换。pct_of_peak_sustained_elapsed 等百分数应标明哪一个单元/时间窗，sustained 与 burst 峰值分别参考工具定义。多个指标相加前检查是否可加，短窗口超过某个 sustained 参照不等于实际速度超过物理极限。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--chips`, `--list-sections`, `--list-sets`, `--metrics`, `--query-metrics`, `--query-metrics-mode`, `--section`。

该节明确写出的 metric 名包括 `l1tex__data_bank_conflicts_pipe_lsu.sum.pct_of_peak_sustained_active`, `sm__`, `sm__throughput.avg`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`；可采性另取目标 chip 的 query。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L98-L160) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="replay-reproducibility"></a>

## 选择 kernel、application、range replay 时要保持哪些输入？

kernel replay 在动作间保存/恢复可见设备内存，可能增加时间和存储；application replay 重新启动应用，需要可再现的 kernel 序列、上下文和输入。range replay 捕获一组相关 API/launch，application-range 重跑整应用再配对范围。匹配可按 name/grid/all、strict/balanced/relaxed；旧例具体条件以版本化帮助和本页 communicator/匹配实测为准。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--app-replay-match`, `--app-replay-mode`, `--nvtx`, `--nvtx-include`, `--replay-mode`。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L161-L198) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="sol-resources"></a>

## 从 Roofline 与 occupancy 到 stall，应怎样辨别分母？

Roofline 的上界是 min(峰值 FLOP/s, 带宽×FLOP/byte)，带宽需注明 HBM、L2 或别的层。请求、32 B sector 和 wavefront 是不同层；命中率是特定流量的 比例。理论 occupancy 取 warp/CTA、寄存器、SMEM 等上限的最小值，实测 active warp 又受 grid 均衡与尾波影响。先看有无可发射 warp，再解释 selected/not_selected、scoreboard、barrier、math 或 memory throttling。单指标无法证明专用 Tensor/LDST/SFU 的实际饱和。

该节明确写出的 metric 名包括 `launch__occupancy_limit_`；可采性另取目标 chip 的 query。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L199-L272) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="whole-session-clock-cache"></a>

## 缓存和时钟控制要随哪些实验材料保存？

记录实际 clock-control、cache-control、采集权限、温度/功率/频率、replay 与预热。清缓存得到冷窗，保持 cache 可能让前次工作影响后次。单独核报告生产端的选项是否生效，尤其外部锁频与 NCU 内部时钟控制不能混算。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--cache-control`, `--clock-control`。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L273-L294) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="mpi-worker-replay"></a>

## 多进程或 graph 捕获时为何要逐 rank 查报告？

独立 kernel 与需要跨进程/设备并发才能前进的 NCCL/NVSHMEM kernel 的 replay 条件不同。记录目标进程、rank、设备、匹配次序和每个唯一报告名；成组的 lockstep launch 还需要匹配的 communicator。2025.4.1.0 接收 --communicator tcp --communicator-tcp-num-peers 4，此处的旧 --communicator-num-peers 和 shmem 形式不能当本版可用。图模式另查图节点/整图的计量边界；参数解析验证不等于完成 MPI 或 Slurm 实跑。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--communicator`, `--communicator-tcp-hostname`, `--communicator-tcp-num-peers`, `--graph-profiling`, `--lockstep-kernel-launch`, `--target-processes`, `--target-processes-filter`。 其余原拼法（可属于 nsys、应用参数、后续版本或旧写法）为 `--communicator-num-peers`, `--communicator-shmem-num-peers`, `--nodes`, `--nproc_per_node`, `--ntasks`，未据此核准本版 NCU。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L295-L365) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="pm-warp-samples"></a>

## PM 采样和 PC 级 warp 采样应怎样比较？

PM sampled metric 是随采样时间的值；warp/PC 抽样给归属地址及 stall 原因的样本数。固定采样间隔、作用域和原报告，核对是否支持目标 chip。文件名宏只控制名称，不能替代 rank/进程与 action 身份；导出显示、环境控制和采集开关各有独立作用。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--cache-control`, `--clock-control`, `--csv`, `--devices`, `--export`, `--force-overwrite`, `--import`, `--kernel-name`, `--kill`, `--launch-count`, `--launch-skip`, `--metrics`, `--nvtx`, `--open-in-ui`, `--page`, `--pm-sampling-interval`, `--print-source`, `--print-summary`, `--profile-from-start`, `--replay-mode`, `--section`, `--set`, `--target-processes`, `--warp-sampling-interval`。

该节明确写出的 metric 名包括 `sm__throughput`；可采性另取目标 chip 的 query。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L366-L432) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="cli-import-repro"></a>

## 远程采集、导入与配置文件是同一个步骤吗？

区分采集机 ncu 的设备权限/版本、远程应用和本地 ncu-ui/ncu_report 的读取能力。配置文件改变默认设置，应保存其版本和最终 argv。短 kernel 多次 replay 可能扩大统计误差，应按同输入独立计时复核。counter 接口只接受本版及本机可用的指标；说明中的一次查询、帮助例子、远程连接或文件名都不证明已经产生某张卡的报告。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--chips`, `--clock-control`, `--csv`, `--hostname`, `--metrics`, `--mode`, `--nvtx`, `--nvtx-include`, `--open-in-ui`, `--page`, `--print-source`, `--print-summary`, `--query-metrics`, `--query-metrics-mode`, `--replay-mode`, `--section`, `--set`。

该节明确写出的 metric 名包括 `sm__throughput.avg.pct_of_peak_sustained_elapsed`；可采性另取目标 chip 的 query。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L433-L510) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="nsys-vs-ncu"></a>

## 时间线上的空隙应由哪个工具回答？

Nsight Systems 以系统时间线对齐 CPU、CUDA、NVTX 与多流通信；NCU 深挖单 launch 的计量。nsys 的启动/延迟/时长和 NVTX range 选择会改变被观察区间，命令中的训练脚本和终端路径仅是示例。区分一次性采集和后来打开/统计 .nsys-rep，比较 memcpy、launch、同步和 CPU 断续是否在同一时间范围。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--set`。 其余原拼法（可属于 nsys、应用参数、后续版本或旧写法）为 `--cudabacktrace`, `--delay`, `--duration`, `--output`, `--trace`，未据此核准本版 NCU。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nsight-profiling-practice.md?plain=1#L1-L116) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="roofline-and-occupancy"></a>

## 高算术强度但 FLOP/s 低时怎样进一步分辨？

先确认算术强度的工作和字节，检查 SM 与 DRAM 各自的峰值分母。旧例 kernel_B 的 2 个活跃 warp/最大 32 个算成 6.25%，并给每 block 48 KB shared 的限制；它不是所有 GPU 的最大驻留 warp 数。看读写方向、L1/L2/DRAM 事务、合并粒度和带宽，再区分 register 与 shared 的资源上限。

原节中与本机 NCU 2025.4.1.0 帮助相符的长选项为 `--kernel-name`, `--set`。 其余原拼法（可属于 nsys、应用参数、后续版本或旧写法）为 `--maxrregcount`，未据此核准本版 NCU。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nsight-profiling-practice.md?plain=1#L117-L205) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="warp-stall-classification"></a>

## 如何区分 long/short scoreboard、barrier、throttle 与 not selected？

先看 scheduler 的 active、eligible 和 issued，每种 stall 是对特定采样/周期的分类。long scoreboard 要结合访存来源；short scoreboard、barrier、math/memory throttle 要核对应依赖和资源。已 eligible 但未 selected 表示本次选择了别的 warp。只在参与线程和依赖全部限制为一个 warp 时才能用 warp 级同步替代更广的 barrier。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nsight-profiling-practice.md?plain=1#L206-L269) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="profile-build-evidence"></a>

## 调试构建、GPU 活动百分比和有效吞吐如何区分？

用同编译目标核 ptxas 资源与行号，保留原 cubin；-G 等 debug 优化差异会改变性能。nvidia-smi 的 GPU 利用率近 100% 只说明时间窗内有工作，不等价于每周期有用吞吐饱和。采集前先通过数值验证，再按同形状、相同进程/rank、相同 cache/clock 选择基线；确认收益大小超过当前基线噪声。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nsight-profiling-practice.md?plain=1#L270-L317) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="external-instrumentation-bound"></a>

## 第三方动态观测框架的开销能作当前 NCU 报告的数值吗？

旧文汇编的另一观测框架与 CUPTI/NVBit 比较缺同卡可复查的生产报告和独立权源。其表中的框架开销和功能描述不能换成 B300 或 NCU 的测量；仅保留该出处与工具类别。

[固定原章](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/nsight-profiling-practice.md?plain=1#L318-L348) · [Nsight Compute CLI 2025.4](https://docs.nvidia.com/nsight-compute/2025.4/NsightComputeCli/index.html)

<a id="old-overlap-interpretation"></a>

## compute 和 DRAM 都低时是否应该继续增加 stage？

旧文的两版 GEMM 两项吞吐同时低，需分别检查尾波、issue 和数据准备。另一个 B200 笔记在 128×256×64 tile 下 AB stages 上限 4，以供数窗 512 cycles 估 (4−1)×512=1536 cycles。该模型与实测 stall、TMA/barrier 和常驻 CTA 各有分母，新增 stage 还受每 CTA 动态 shared 限制。

[colfax-blackwell-gemm-part2-hardware-optimization.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/cutedsl/colfax-blackwell-gemm-part2-hardware-optimization.md?plain=1#L119) · [cutlass-python-blackwell-gemm-peak-performance.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/cutlass-python-blackwell-gemm-peak-performance.md?plain=1#L140)

<a id="counter-permissions-and-activity"></a>

## 时间线可用时，PM 计数为什么仍可能空缺？

原作者在 Modal 环境可用活动/墙钟追踪，但内核驱动限制非管理员的硬件计数；Verda 的对应 B200 作业可读计数。保留真实错误与采集环境，不能从活动时间推出缺失的 PM 字段，也不可把一台机器的权限限制推成产品永久缺少该能力。

[flash-attention-4-hands-on-without-b200.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/flash-attention-4-hands-on-without-b200.md?plain=1#L36) · [flash-attention-4-warp-specialization-2cta.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-warp-specialization-2cta.md?plain=1#L350-L352)

<a id="latency-timeline-hints"></a>

## 怎样区分无工作提交、短 launch 间隙和 kernel 内吞吐不足？

在 system timeline 查 kernel 间距、CPU 与复制活动，再看同一实际 action 的 SM/DRAM 数据。旧服务用间隙 >15%、Memory >80% 或 5–10 µs 的短 kernel 间隔作线索；阈值与 Prometheus/py-spy/PyTorch 等开销都依采集配置。nvidia-smi GPU busy 与设备内 occupancy/Tensor active 的分母不同。合并 KV store 或用 gputrc2graph 聚合时间线，仍要保留 rank、流和原始工作负载。

[sglang-hopper-blackwell-backend-selection.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/sglang-hopper-blackwell-backend-selection.md?plain=1#L33-L127) · [sglang-performance-optimization-august-2025.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/sglang-performance-optimization-august-2025.md?plain=1#L140) · [sglang-performance-optimization-september-2025.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/sglang-performance-optimization-september-2025.md?plain=1#L39-L50) · [system-level-optimization.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/system-level-optimization.md?plain=1#L89-L650)

<a id="arch-case-bee797af48bd"></a>

### 2025.1 工具功能与 B300 当前报告的指标是否可互认？

旧发布说明列 TMEM memory chart、Tensor Core 指标、range 的 source metrics/规则、kernel stack 和工具提示；Compute Sanitizer 的 Python 调用栈与 ptxas 的 TMEM guardrails 属于不同工具。具体采样需在实际版本查询 section/metric，并保存权限、目标、模块、launch 与报告。表上多了图表不表示旧报告已采到相应 counter。

[旧章 nvidia-cuda-toolkit-blackwell-support L50–57](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/nvidia-cuda-toolkit-blackwell-support.md?plain=1#L50-L57)

<a id="project-reading-d8ea0fa6f3bd0"></a>

## 怎样用 SASS 宽度和 stall 判断下一次对照？

LDG.E.32/128、STS.32/128 与 LDS.128 描述本条指令的位宽。放宽到 128 位要有对齐、连续性和有效尾部，且应比较动态指令/sector 与时间；单看宽度不能说 128 总最优。LDSM.16.M88.4 是矩阵 shared load，HGMMA 是 Hopper 的 tensor 指令，静态存在不能定动态占比。示例 long_scoreboard 45% 只说明 L1TEX 等路径的依赖，要与同窗访问、eligible warp 和独立对照联合解释。

[profile_guide.md L464](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/profile_guide.md?plain=1#L464-L564) · [profile_guide.md L455](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/reference/profile_guide.md?plain=1#L455-L555)

<a id="project-reading-dcfed5e98dcf5"></a>

## 怎样读取历史 AMD 采集脚本中的 dispatch 和 ATT 文件？

脚本把最大的 stats_*.csv 作为候选，旧例约 115 KB、其他小于 35 KB；文件大小本身不能识别真正的 GPU kernel，须核 dispatch_id、kernel、设备和时间。原 ATT 参数指定 CU 1、SE/SIMD mask 0xf、buffer 0x6000000=96 MiB；CSV 排序代码按列名取 latency/stall/hit，不产生新采样。解码器许可及实际采集器依各自来源。

[profile_guide.md L116](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/profile_guide.md?plain=1#L116) · [profile_guide.md L116](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/reference/profile_guide.md?plain=1#L116) · [profile_kernel.sh L235](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/tools/profile_kernel.sh#L235-L273)

<a id="project-reading-a5dd08a87d64a"></a>

## profile_nvidia.sh 在哪些步骤只找到工具或消费现有报告？

command -v 和 whereis -b 用于定位 ncu，不把这些 shell 参数传给采集器。full 和 source 是两次不同 set，只有相应 .ncu-rep 和 helper 存在时才解析。echo 出来的 --import/--page raw 是复查建议，未执行一次新 capture。NCU_HELPERS/--ncu-helpers 选择解析工具；resources/tools 下的 extract_nvidia_asm 转发到同名实现。

[profile_nvidia.sh L182](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/profile_nvidia.sh#L182-L434) · [README.md L9](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/README.md?plain=1#L9-L10) · [extract_nvidia_asm.py L3](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/tools/extract_nvidia_asm.py#L3)

<a id="project-reading-efd8206e22e1c"></a>

## 区分 bank-conflict 目录、指标查询与原二进制采集

nvcc -arch=sm_89 是编译目标，--generate-line-info 支持按行关联。nsys 跟踪 CUDA/OSRT/NVTX，ncu --query-metrics 枚举目录，真正的 --metrics 后面才是要测的程序。load、store 与 LDSM 的 l1tex/sm/smsp 名称和 rollup 不通用；1024³ 样例须核同一 binary、命令中的变体位及实际 action。grep 只过滤目录文本，没有采集 bank 冲突。

[README.md L9](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/README.md?plain=1#L9) · [README.md L12](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/nvidia-nsight/README.md?plain=1#L12-L26) · [bank_conflicts.md L7](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/nvidia-nsight/bank_conflicts.md?plain=1#L7-L70) · [README.md L14](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/swizzle/README.md?plain=1#L14-L26) · [README.md L11](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/others/tensorrt/fmha/README.md?plain=1#L11)

<a id="project-reading-88fb7fa19c4ac"></a>

## Mega-MoE 计数、sanitizer 与常规计时如何分开？

--ncu-profile-only 传给 tests/test_mega_moe.py，而 ncu 的采集选项、-o 路径和每个 rank 的报告另走工具参数。先保存原 rank/action/metric 单位再比较。另一个测试调用 compute-sanitizer，主要发现设备错误，不产生与常规时窗同意义的吞吐。

[run_ncu_mega_moe.sh L51](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/scripts/run_ncu_mega_moe.sh#L51-L80) · [test_sanitizer.py L64](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/tests/test_sanitizer.py#L64)

<a id="decide-capture"></a>

## 哪些采集设置影响实际选中的 launch

先固定 GPU、进程、NVTX 范围、kernel 名和匹配顺序，再用 skip/count 选中目标 action。每次采集保留自己的输入、时钟与 replay 方式。

### 通信端点、请求与连接

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-bb5bbfffd3cb"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；本机 2025.4.1.0 帮助未列 --communicator-shmem-num-peers, --nproc_per_node → --communicator shmem --communicator-shmem-num-peers 2 -f -o report -k regex:nccl.* torchrun --nproc_per_node=2 app.py；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；选择报告路径；-f 时会覆盖同名输出；多进程参数按 2025.4.1.0 的实际帮助验证；旧 tcp peer/共享内存拼法可能被拒</code> |

固定源码示例。[ncu-profiling-guide.md L329-L330](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L329-L330)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d1c2a0f23426"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed, dram__throughput.avg.pct_of_peak_sustained_elapsed, l1tex__throughput.avg.pct_of_peak_sustained_elapsed, launch__occupancy --launch-skip 10 --launch-count 1 python &lt;kernel.py&gt;；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> |
| <a id="decision-036ec9247f74"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --section 〈x〉 --launch-skip &lt;N&gt; --launch-count 1 python kernel.py；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；x 取 Occupancy、SpeedOfLight</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set basic --launch-skip &lt;N&gt; --launch-count 1 python kernel.py；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> |
| <a id="decision-83e4d5e9c887"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full --launch-skip 23 --launch-count 1 -o profile python &lt;kernel.py&gt;；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full --launch-skip 23 --launch-count 1 -o profile python kernel.py；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出</code> |
| <a id="decision-cc1d057a05a8"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full --launch-skip &lt;N&gt; --launch-count 1 -o ./profile_output python &lt;kernel.py&gt;；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full --launch-skip &lt;N&gt; --launch-count 1 -o out python kernel.py；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出</code> |
| <a id="decision-d6c87f5699f3"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full --launch-skip &lt;N&gt; --launch-count 1 -o profile_output python &lt;kernel.py&gt;；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出</code> |

固定源码示例。[optimization-guide.md L259](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/gluon/optimization-guide.md?plain=1#L259) · [pitfalls.md L255-L256](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/ref-docs/gluon/pitfalls.md?plain=1#L255-L256)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-5394695da991"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；本机 2025.4.1.0 帮助未列 --impl, --shape, --dtype → --target-processes all --kernel-name regex:$kernel_name_regex --launch-skip 5 --launch-count 1 --set full --import-source on --section SpeedOfLight --section SchedulerStats --section WarpStateStats --section Occupancy --section LaunchStats --section MemoryWorkloadAnalysis --section SourceCounters -o $out/report python benchmarks/bench.py --impl 〈x〉 --shape $profile_shape --dtype $profile_dtype；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出；关联 source/SASS，要求匹配同一次构建的行号或 cubin；x 取 baseline、candidate</code> |

固定源码示例。[ncu-profile-driven-optimization-workflow.md L69-L81](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L69-L81) · [ncu-profile-driven-optimization-workflow.md L97-L109](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L97-L109)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-1feec1b55ae9"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --kernel-id 1&#124;5:2::7 ./app # ctx 1 or 5, stream 2, 7th call；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action</code> |

固定源码示例。[ncu-profiling-guide.md L66-L67](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L66-L67)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-2f7d2c3f5085"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --clock-control base --cache-control all ./app；控制 replay、缓存/时钟或采集范围，独立时间窗应相应注明</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --clock-control reset；控制 replay、缓存/时钟或采集范围，独立时间窗应相应注明</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --csv --page raw --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed ./app；选择报告页/导出格式，保留原 metric 单位和聚合范围；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> |
| <a id="decision-3ad57c34e73b"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import $out/report.ncu-rep --page details &gt; $out/details.txt；读取已有报告，读取器版本与报告生产端分开；选择报告页/导出格式，保留原 metric 单位和聚合范围</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import $out/report.ncu-rep --page raw --csv &gt; $out/raw.csv；读取已有报告，读取器版本与报告生产端分开；选择报告页/导出格式，保留原 metric 单位和聚合范围</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import out.ncu-rep --page details；读取已有报告，读取器版本与报告生产端分开；选择报告页/导出格式，保留原 metric 单位和聚合范围</code> |
| <a id="decision-6946a0ddb3b8"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile-artifacts/v001_candidate/report.ncu-rep --page raw --csv &#124; grep -Ei sampling&#124;sample&#124;stall&#124;source &gt; profile-artifacts/v001_candidate/sampling.csv &#124;&#124; true；读取已有报告，读取器版本与报告生产端分开；选择报告页/导出格式，保留原 metric 单位和聚合范围</code> |
| <a id="decision-94f60bad96a6"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile-artifacts/v001_candidate/report.ncu-rep --page source --csv &gt; profile-artifacts/v001_candidate/source.csv &#124;&#124; true；读取已有报告，读取器版本与报告生产端分开；选择报告页/导出格式，保留原 metric 单位和聚合范围</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile.ncu-rep --metrics lts__t_sectors_op_read_lookup_hit.sum, lts__t_sectors_op_write.sum；读取已有报告，读取器版本与报告生产端分开；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> |
| <a id="decision-4fc294046b49"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile.ncu-rep --page source --print-source sass &#124; grep -c 〈x〉；读取已有报告，读取器版本与报告生产端分开；选择报告页/导出格式，保留原 metric 单位和聚合范围；关联 source/SASS，要求匹配同一次构建的行号或 cubin；x 取 LDG.E.128、LDG.E.32</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile.ncu-rep --page source --print-source sass &#124; grep -〈x〉 STL&#124;LDL；读取已有报告，读取器版本与报告生产端分开；选择报告页/导出格式，保留原 metric 单位和聚合范围；关联 source/SASS，要求匹配同一次构建的行号或 cubin；x 取 E、cE</code> |
| <a id="decision-6ede0ced11ae"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile_output.ncu-rep --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed, dram__throughput.avg.pct_of_peak_sustained_elapsed；读取已有报告，读取器版本与报告生产端分开；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile_output.ncu-rep --page raw；读取已有报告，读取器版本与报告生产端分开；选择报告页/导出格式，保留原 metric 单位和聚合范围</code> |
| <a id="decision-f612f4039313"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile_output.ncu-rep --page source --print-source sass &#124; grep -c LDGSTS；读取已有报告，读取器版本与报告生产端分开；选择报告页/导出格式，保留原 metric 单位和聚合范围；关联 source/SASS，要求匹配同一次构建的行号或 cubin</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import 〈x〉-rep --page source --print-source sass；读取已有报告，读取器版本与报告生产端分开；选择报告页/导出格式，保留原 metric 单位和聚合范围；关联 source/SASS，要求匹配同一次构建的行号或 cubin；x 取 out.ncu、profile_output.ncu</code> |
| <a id="decision-326b12393c03"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --kernel-id ::foo:2 ./app # 2nd call of foo；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --list-sections &#124; grep -E ^PmSampling；查询候选名字或采集能力，不产生 kernel 运行值</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --metrics breakdown:sm__throughput.avg ./app；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> |
| <a id="decision-de3063a7fe00"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --metrics dram__bytes_read.sum, dram__bytes_write.sum, dram__throughput.avg.pct_of_peak_sustained_elapsed, lts__t_sectors_srcunit_tex_op_read.sum, smsp__sass_inst_executed_op_ldl_pred_on.sum ./program；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --metrics pmsampling:sm__throughput ./app；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> |
| <a id="decision-939823c2b442"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --metrics regex:sm__.* ./app；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed ./app；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --nvtx --nvtx-include A_range/ ./app # push/pop range；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action</code> |
| <a id="decision-c03871b62f82"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --nvtx --nvtx-include A_range/*/B_range ./app # Nested range；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --nvtx --nvtx-include Domain-A@A_range/ ./app # Specify domain；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action</code> |
| <a id="decision-fd5267f4fbd7"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --page source --print-source cuda,sass --section SpeedOfLight ./app；选择报告页/导出格式，保留原 metric 单位和聚合范围；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；关联 source/SASS，要求匹配同一次构建的行号或 cubin</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --print-summary per-kernel ./app；选择报告页/导出格式，保留原 metric 单位和聚合范围</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --print-summary per-kernel python &lt;kernel.py&gt;；选择报告页/导出格式，保留原 metric 单位和聚合范围</code> |
| <a id="decision-01471877eb54"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --query-metrics --chips gh100 --query-metrics-mode all；查询候选名字或采集能力，不产生 kernel 运行值</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --query-metrics &#124; grep -E long_scoreboard&#124;bank_conflict&#124;pipe_tensor&#124;throughput；查询候选名字或采集能力，不产生 kernel 运行值</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --replay-mode application -c 1 ./app；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；控制 replay、缓存/时钟或采集范围，独立时间窗应相应注明</code> |
| <a id="decision-97b7162d33e0"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --replay-mode range --nvtx --nvtx-include training_step/ ./app；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；控制 replay、缓存/时钟或采集范围，独立时间窗应相应注明</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --section LaunchStats --section Occupancy ./app；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --section regex:.*Stats ./app；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> |
| <a id="decision-02f0877457c2"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --section 〈x〉 ./my_app；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；x 取 MemoryWorkloadAnalysis、SpeedOfLight_RooflineChart</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set detailed --kernel-name regex:gemm -o report ./my_app；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出</code> |
| <a id="decision-2b7aa85bb760"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full --kernel-name chunk_gated_delta_rule --launch-count 1 -o profile python &lt;kernel.py&gt;；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full --kernel-name chunk_gated_delta_rule_fwd --launch-count 1 -o profile_output python &lt;kernel.py&gt;；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出</code> |
| <a id="decision-5852cc14856e"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full --kernel-name softmax --launch-count 1 ./program；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full -k kernel_name ./your_program；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full -o full_profile ./app；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出</code> |
| <a id="decision-72f907540c4b"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set full ...；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --set 〈x〉 -o report ./my_app；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出；x 取 detailed、full</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --target-processes all -o report mpirun &#91;args&#93; ./app；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；选择报告路径；-f 时会覆盖同名输出</code> |
| <a id="decision-d5727ae73167"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → -i old.ncu-rep -o filtered.ncu-rep -k regex:conv -c 5；读取已有报告，读取器版本与报告生产端分开；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；选择报告路径；-f 时会覆盖同名输出</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → -k regex:matmul -c 3 -s 2 -o report ./app；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；选择报告路径；-f 时会覆盖同名输出</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → -o profile ./app；选择报告路径；-f 时会覆盖同名输出</code> |
| <a id="decision-cf3f5d56e21e"></a><code>nsys 旧命令的选择条件</code> | <code>nsys；固定旧章示例 → profile --output=profile --stats=true -t cuda,nvtx python train.py；采集时间线，按被捕获的进程、CUDA/NVTX 与时间范围判断主机/设备是否重叠</code> <br> <code>nsys；固定旧章示例 → profile --trace cuda,osrt,nvtx,cudnn,cublas --gpu-metrics-device=all --duration=60 --delay=120 --cuda-memory-usage true --output profile_log torchrun train.py；采集时间线，按被捕获的进程、CUDA/NVTX 与时间范围判断主机/设备是否重叠</code> <br> <code>nsys；固定旧章示例 → profile --trace=cuda,nvtx,cudnn,cublas -o training_report python train.py；采集时间线，按被捕获的进程、CUDA/NVTX 与时间范围判断主机/设备是否重叠</code> |
| <a id="decision-fc517327d41c"></a><code>nsys 旧命令的选择条件</code> | <code>nsys；固定旧章示例 → profile -o output_report ./my_app；采集时间线，按被捕获的进程、CUDA/NVTX 与时间范围判断主机/设备是否重叠</code> <br> <code>nsys；固定旧章示例 → profile -t cuda,nvtx,osrt -o report python train.py；采集时间线，按被捕获的进程、CUDA/NVTX 与时间范围判断主机/设备是否重叠</code> <br> <code>nsys；固定旧章示例 → stats --report=nvtx_gpu_proj_sum profile.nsys-rep；读取时间线统计或导出；API wall、kernel duration 和 gap 的分母不同</code> |

固定源码示例。[ncu-profiling-guide.md L134-L137](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L134-L137) · [ncu-profiling-guide.md L73-L75](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profiling-guide.md?plain=1#L73-L75)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-b175e8e2b8db"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile.ncu-rep --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum, l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum；读取已有报告，读取器版本与报告生产端分开；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile.ncu-rep --metrics launch__registers_per_thread；读取已有报告，读取器版本与报告生产端分开；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> |
| <a id="decision-4d5943be568d"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld, l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st ./my_kernel；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> <br> <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --query-metrics &#124; grep -E wgmma&#124;tcgen05&#124;tensor&#124;tma&#124;mbarrier&#124;tmem&#124;cluster；查询候选名字或采集能力，不产生 kernel 运行值</code> |
| <a id="decision-564cb469e177"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；本机 2025.4.1.0 帮助未列 --impl, --shape, --dtype → --target-processes all --kernel-name regex:$kernel_name_regex --launch-skip 10 --launch-count 1 --import-source on --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed, sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_elapsed, dram__throughput.avg.pct_of_peak_sustained_elapsed, lts__t_bytes.avg.pct_of_peak_sustained_elapsed, sm__warps_active.avg.pct_of_peak_sustained_active, smsp__warps_eligible.avg.per_cycle_active, smsp__warp_issue_stalled_long_scoreboard.sum, smsp__warp_issue_stalled_short_scoreboard.sum, smsp__warp_issue_stalled_barrier.sum, smsp__warp_issue_stalled_membar.sum, smsp__warp_issue_stalled_mio_throttle.sum, smsp__warp_issue_stalled_no_instruction.sum, l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum -o profile-artifacts/v002_fast/report python benchmarks/bench.py --impl candidate --shape $profile_shape --dtype $profile_dtype；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出；关联 source/SASS，要求匹配同一次构建的行号或 cubin</code> |

固定源码示例。[ncu-profile-driven-optimization-workflow.md L122-L140](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L122-L140) · [ncu-profile-driven-optimization-workflow.md L272](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L272)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-d72a231fb35d"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --import profile.ncu-rep --metrics sm__sass_thread_inst_executed_op_fadd_pred_on.sum, sm__sass_thread_inst_executed_op_fmul_pred_on.sum, sm__sass_thread_inst_executed_op_ffma_pred_on.sum, dram__bytes.sum, gpu__time_duration.sum；读取已有报告，读取器版本与报告生产端分开；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> |
| <a id="decision-ff9ad81b90cf"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；具名长选项已与本机 2025.4.1.0 帮助对照，未运行目标 → --section WarpStateStatistics --launch-skip &lt;N&gt; --launch-count 1 python kernel.py；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记</code> |
| <a id="decision-85953497a3bd"></a><code>ncu 旧命令的选择条件</code> | <code>ncu；本机 2025.4.1.0 帮助未列 --kernel-name-regex → --target-processes all --kernel-name-regex matmul --metrics gpu__time_duration.avg, gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed, lts__throughput.avg.pct_of_peak_sustained_elapsed, sm__sass_thread_inst_executed_op_fp32_pred_on.sum, sm__warps_active.avg.pct_of_peak_sustained_active --csv full -o matmul_roofline_report python train.py；选择报告页/导出格式，保留原 metric 单位和聚合范围；过滤 kernel、NVTX 或进程/launch，须确认最终实际命中的 action；按列举的计数器、section 或采样配置收集；缺值和权限失败另记；选择报告路径；-f 时会覆盖同名输出</code> |

固定源码示例。[pytorch-performance-profiling-tuning.md L117-L128](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/pytorch-performance-profiling-tuning.md?plain=1#L117-L128) · [profiling_guide.md L260-L265](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/ref-docs/gluon/profiling_guide.md?plain=1#L260-L265)

<a id="decide-history"></a>

## 原工况的假设与结果

原作者表行按同一输入、单位和时间窗取数。采用前先检查设备、版本、操作数及所用分母。

### 通信端点、请求与连接

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-9d396f41217b"></a><code>Blackwell Matrix Multiplication Part 1: Fundamentals · 1 张有独立条件的表</code> | <code>NVLink bandwidth → A100=1.0×；H100=1.5×；H200=1.5×；B100=3.0×；B200=3.0×</code> |
| <a id="decision-8cb79c531fb8"></a><code>PTX Instruction Evolution: A100, H100, B200 · 1 张有独立条件的表</code> | <code>NVLink → A100 SXM4 80GB=3rd, 600 GB/s；H100 SXM5 80GB=4th, 900 GB/s；B200 (HGX)=5th, 1,800 GB/s</code> |

固定源码示例。[colfax-blackwell-gemm-part1-basics.md L55](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/cutedsl/colfax-blackwell-gemm-part1-basics.md?plain=1#L55) · [ptx-instruction-evolution-a100-h100-b200.md L37](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-instruction-evolution-a100-h100-b200.md?plain=1#L37)

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-52b824b147b3"></a><code>B200 GDN Kernel Optimization: Why Decode Cannot Use Tensor Core · 1 张有独立条件的表</code> | <code>v7 → Stack=Raw CUDA；Key Optimization=float4 vectorize；Lines=~650；Bandwidth Utilization=95%</code> |
| <a id="decision-4cfa09e8e399"></a><code>PTX Instruction Evolution: A100, H100, B200 · 1 张有独立条件的表</code> | <code>INT8 TC → A100 SXM4 80GB=624/1,248 TOPS；H100 SXM5 80GB=1,979/3,958；B200 (HGX)=4,500/9,000</code> |

固定源码示例。[gdn-decode-kernel-no-tensor-core.md L75](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/gdn-decode-kernel-no-tensor-core.md?plain=1#L75) · [ptx-instruction-evolution-a100-h100-b200.md L45](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-instruction-evolution-a100-h100-b200.md?plain=1#L45)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-6266d79e026f"></a><code>CuTeDSL Gated DeltaNet Chunk Forward (bf16, Precomputed Neumann) on SM120 · 2 张有独立条件的表</code> | <code>Achieved occupancy → V29=19.02%；V31=19.39%</code> <br> <code>BAR.SYNC → V29=1,376,256；V31=1,179,648</code> <br> <code>Dynamic smem → V29=32.64 KiB；V31=32.64 KiB</code> <br> <code>F2FP.BF16.F32.PACK_AB → V29=5,898,240；V31=3,145,728</code> <br> <code>Issued instructions → V29=74,653,696；V31=48,299,008</code> <br> <code>K0 preprocess_kk → NCU duration=81.09 us；DRAM total=73.67 MB；DRAM BW=908.50 GB/s；L2 bytes=126.80 MB；L2 BW=1.56 TB/s；L2 hit=29.50%</code> <br> <code>K1 duration → V29=706.40 us；V31=607.33 us</code> |
| <a id="decision-33888544644d"></a><code>CuTeDSL Gated DeltaNet Chunk Forward (bf16, Precomputed Neumann) on SM120 · 2 张有独立条件的表</code> | <code>K1 fused_chunk_h_v31_final_state → NCU duration=565.09 us；DRAM total=152.45 MB；DRAM BW=269.78 GB/s；L2 bytes=1.62 GB；L2 BW=2.87 TB/s；L2 hit=91.32%</code> <br> <code>K_inv precompute_inv → NCU duration=68.19 us；DRAM total=12.52 MB；DRAM BW=183.60 GB/s；L2 bytes=64.02 MB；L2 BW=0.94 TB/s；L2 hit=56.08%</code> <br> <code>LDGSTS.E.BYPASS.LTC128B.128 → V29=2,162,688；V31=2,162,688</code> <br> <code>LDS.64 → V29=1,572,864；V31=0</code> <br> <code>LDS.U16 → V29=6,291,456；V31=0</code> <br> <code>LDSM.16.M88.4 → V29=8,650,752；V31=6,684,672</code> <br> <code>Registers/thread → V29=128；V31=110</code> |
| <a id="decision-c7ae7c95afe7"></a><code>CuTeDSL Gated DeltaNet Chunk Forward (bf16, Precomputed Neumann) on SM120 · 2 张有独立条件的表</code> | <code>SHF → V29=3,154,944；V31=403,456</code> <br> <code>STS.U16 → V29=0；V31=0</code> <br> <code>STSM → V29=2,752,512；V31=1,376,256</code> |
| <a id="decision-b5bab11e2ed8"></a><code>CuteDSL GDN Decode (fp32 state, bf16 q/k/v) on sm_120 — Optimization Journey · 1 张有独立条件的表</code> | <code>Achieved Occupancy → Value=79.23%；Interpretation=4 blocks/SM × 64 thr × 2 warps</code> <br> <code>Compute SM Throughput → Value=27.6%；Interpretation=confirms memory-bound</code> <br> <code>Memory Workload: L1/TEX Hit Rate → Value=33.6%；Interpretation=residual q/k/v + ht via L1</code> <br> <code>Memory Workload: L2 Hit Rate → Value=59.8%；Interpretation=(down from V6's 87% — cache pollution gone)</code> |
| <a id="decision-3a242b0bcf5b"></a><code>CuteDSL GDN Decode (fp32 state, bf16 q/k/v) on sm_120 — Optimization Journey · 1 张有独立条件的表</code> | <code>Speed-of-Light: Memory Throughput → 原表记载：Value=87.68%；Interpretation=DRAM near saturation。复核原义：Speed-of-Light 汇总有自己的峰值分母。独立 memcpy 比值和具名 DRAM 指标需分别读取。</code> <br> <code>Warp State: Long Scoreboard Stall → Value=low；Interpretation=TMA/cp.async hides DRAM latency well</code> <br> <code>Warp State: MIO Stall % → Value=36%；Interpretation=bound by SMEM ops + special math</code> |
| <a id="decision-c73169c69cfb"></a><code>NCU Profile-Driven Optimization Workflow · 4 张有独立条件的表</code> | <code>smsp__warps_eligible.avg.per_cycle_active → Explanation=low values indicate the scheduler frequently has no ready warp</code> |
| <a id="decision-c7cb81ab1910"></a><code>Nsight Profiling in Practice · 3 张有独立条件的表</code> | <code>stalled_not_selected → Cause=Ready but not selected by the scheduler；Solution=Lower active warp count to improve cache locality</code> |
| <a id="decision-095610cd26f3"></a><code>PTX Instruction Evolution: A100, H100, B200 · 1 张有独立条件的表</code> | <code>Architecture → A100 SXM4 80GB=Ampere (GA100)；H100 SXM5 80GB=Hopper (GH100)；B200 (HGX)=Blackwell (GB100, dual-die)</code> |
| <a id="decision-7f1e15c290e2"></a><code>Profiling Tools for Different Architectures · 1 张有独立条件的表</code> | <code>All NVIDIA → Tool=Nsight Systems (nsys)；Key Metrics=Timeline, kernel proportion, transfer overlap</code> <br> <code>CC 7.0+ → Tool=Nsight Compute (ncu)；Key Metrics=SOL%, roofline, warp stall causes</code> <br> <code>CC 9.0 → Tool=ncu + TMA metrics；Key Metrics=TMA utilization, cluster efficiency</code> |
| <a id="decision-77793b0dd38a"></a><code>SM120 NVFP4 Persistent GEMM (NVFP4×NVFP4, fp32 accum) on RTX PRO 5000 · 1 张有独立条件的表</code> | <code>Issue active → v32=18%；v38=27%；v43=21%</code> <br> <code>L2 throughput → v32=66%；v38=87%；v43=94% (saturated)</code> <br> <code>Long-scoreboard stall → v32=4.90；v38=1.28；v43=0.89</code> <br> <code>Tensor pipe util → v32=29%；v38=39%；v43=56%</code> <br> <code>Wait stall → v32=—；v38=2.17；v43=3.03</code> <br> <code>Warps eligible / cycle → v32=0.40；v38=0.39；v43=0.31</code> |
| <a id="decision-77377fbabb33"></a><code>Warp Specialization Design Principles · 1 张有独立条件的表</code> | <code>Scheduler → Threads=32；Active Threads=1；Utilization=3.1%</code> |

固定源码示例。[sm120-gdn-chunk-fwd-bf16-neumann-optimization.md L101](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-chunk-fwd-bf16-neumann-optimization.md?plain=1#L101) · [sm120-gdn-chunk-fwd-bf16-neumann-optimization.md L102](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-gdn-chunk-fwd-bf16-neumann-optimization.md?plain=1#L102)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e20ed3d5a417"></a><code>NCU Profile-Driven Optimization Workflow · 4 张有独立条件的表</code> | <code>smsp__warp_issue_stalled_barrier.sum → Explanation=CTA barrier / named barrier pressure</code> <br> <code>smsp__warp_issue_stalled_long_scoreboard.sum → 原表记载：Explanation=waiting on global / L2 / texture memory dependency。复核原义：长 scoreboard 是对 L1TEX 等操作的依赖，原列不能区分 DRAM miss、L2 命中和其他路径。</code> <br> <code>smsp__warp_issue_stalled_membar.sum → Explanation=memory barrier / ordering pressure</code> |
| <a id="decision-54b67360d71c"></a><code>Nsight Profiling in Practice · 3 张有独立条件的表</code> | <code>Primary Use Case → Nsight Systems (nsys)=CPU-GPU interaction, kernel launch overhead, stream parallelism；Nsight Compute (ncu)=Kernel internal bottlenecks (occupancy/memory/compute)</code> <br> <code>stalled_barrier → Cause=Synchronization waits caused by __syncthreads()；Solution=Reduce unnecessary synchronization, use __syncwarp() instead</code> |
| <a id="decision-d47f43bbdfa6"></a><code>Nsight Profiling in Practice · 3 张有独立条件的表</code> | <code>stalled_math_pipe_throttle → Cause=All warps simultaneously contending for the same math pipeline；Solution=Increase active warp count to hide latency, mix different instruction types</code> <br> <code>stalled_membar → Cause=Memory barrier waiting；Solution=Reduce unnecessary synchronization</code> <br> <code>stalled_wait → Cause=Fixed execution dependency latency；Solution=Loop unrolling, use fast math options</code> |
| <a id="decision-b5fd7a4ce400"></a><code>tile-scheduling · 1 张有独立条件的表</code> | <code>Stream-K → Tail Handling=K-splitting；SM Utilization (Last Wave)=Near 100% (splits partial tiles across SMs)</code> |

固定源码示例。[tile-scheduling.md L178](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/tile-scheduling.md?plain=1#L178) · [ncu-profile-driven-optimization-workflow.md L244](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ncu-profile-driven-optimization-workflow.md?plain=1#L244)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-c6686e49e65e"></a><code>B200 GDN Kernel Optimization: Why Decode Cannot Use Tensor Core · 1 张有独立条件的表</code> | <code>v5 → Stack=Triton；Key Optimization=auto-tune；Lines=~200；Bandwidth Utilization=35%</code> |
| <a id="decision-3eca1e3b6875"></a><code>Blackwell Matrix Multiplication Part 1: Fundamentals · 1 张有独立条件的表</code> | <code>Peak BF16 TFLOPS → A100=1.0×；H100=3.2×；H200=3.2×；B100=5.6×；B200=7.2×</code> <br> <code>Peak FP8 TFLOPS → A100=—；H100=1.0×；H200=1.0×；B100=1.8×；B200=2.3×</code> <br> <code>Peak memory bandwidth → A100=1.0×；H100=1.6×；H200=2.4×；B100=3.9×；B200=3.9×</code> |
| <a id="decision-96a8ab7edf89"></a><code>FlashAttention 1–4: GPU Generational Evolution · 1 张有独立条件的表</code> | <code>Peak throughput → Value=1,605 TFLOPS (B200 utilization 71%)</code> <br> <code>vs Triton (forward) → Value=2.1-2.7× faster</code> <br> <code>vs cuDNN 9.13 (forward) → Value=1.1-1.3× faster</code> |
| <a id="decision-17f76f216426"></a><code>GPU Instruction-Level Optimization · 1 张有独立条件的表</code> | <code>Compute Utilization → Meaning=Actual FLOPS / Peak FLOPS；Target=Should be close to peak when compute-bound</code> <br> <code>Effective Bandwidth → Meaning=Actual data transferred / time；Target=Close to theoretical peak</code> |
| <a id="decision-acbe9f7b681d"></a><code>Memory-Bound Kernel Optimization: Hierarchical Reduction · 1 张有独立条件的表</code> | <code>dram__bytes_read.sum → Meaning=Actual number of bytes read from HBM</code> <br> <code>dram__bytes_write.sum → Meaning=Actual number of bytes written to HBM</code> <br> <code>dram__throughput.avg.pct_of_peak_sustained_elapsed → Meaning=Percentage of peak bandwidth achieved</code> <br> <code>lts__t_sectors_*.sum → Meaning=Number of L2 cache sector accesses</code> |
| <a id="decision-46868e308acc"></a><code>NCU Profile-Driven Optimization Workflow · 4 张有独立条件的表</code> | <code>Kernel name / demangled name → Purpose=Verify that the captured target is the intended kernel</code> <br> <code>dram__bytes_read.sum / dram__bytes_write.sum → Explanation=actual HBM bytes</code> <br> <code>dram__throughput.avg.pct_of_peak_sustained_elapsed → Explanation=HBM 〈x〉；x 取 pressure、utilization</code> <br> <code>gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed → Explanation=coarse-grained compute / memory roofline hints</code> |
| <a id="decision-107174e8e366"></a><code>NCU Profile-Driven Optimization Workflow · 4 张有独立条件的表</code> | <code>l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum → Explanation=global-load request count</code> <br> <code>l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum → Explanation=L1/TEX global-load sectors</code> <br> <code>launch__grid_size → Purpose=Determine whether the grid is too small or underfilled</code> <br> <code>lts__t_bytes.avg.pct_of_peak_sustained_elapsed → Explanation=L2 traffic pressure</code> <br> <code>lts__t_bytes.sum → Explanation=L2 bytes, can be compared against DRAM bytes to infer L2 reuse</code> |
| <a id="decision-f81f6a0c9e2d"></a><code>NCU Profile-Driven Optimization Workflow · 4 张有独立条件的表</code> | <code>sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_elapsed → Explanation=tensor pipe utilization</code> <br> <code>sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_elapsed → Explanation=ALU / SFU / epilogue pressure</code> <br> <code>sm__throughput.avg.pct_of_peak_sustained_elapsed → Explanation=overall SM pressure</code> <br> <code>smsp__inst_executed.avg.per_cycle_active → Explanation=issue rate</code> <br> <code>smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct → Explanation=global load sector utilization</code> |
| <a id="decision-95264c31fcc5"></a><code>NVIDIA Nsight Compute (NCU) Profiling Guide · 1 张有独立条件的表</code> | <code>Max Bandwidth → Meaning=Whether inter-unit communication bandwidth is exhausted</code> <br> <code>Mem Busy → Meaning=Whether hardware units are fully utilized</code> <br> <code>Mem Pipes Busy → Meaning=Whether memory instruction issue has reached maximum throughput</code> |
| <a id="decision-33f95d926782"></a><code>Nsight Profiling in Practice · 3 张有独立条件的表</code> | <code>Analysis Granularity → Nsight Systems (nsys)=System-level timeline；Nsight Compute (ncu)=Single kernel-level</code> <br> <code>Command Line → Nsight Systems (nsys)=nsys profile；Nsight Compute (ncu)=ncu --set detailed</code> <br> <code>Global Load Efficiency → Meaning=Global load efficiency；Healthy Range=Close to 100%</code> <br> <code>L1 Sectors/Req → Meaning=Number of sectors actually utilized per request；Healthy Range=Ideally 32 (128B / 4B)</code> <br> <code>L2 Hit Rate → Meaning=L2 cache hit rate；Healthy Range=Higher is better</code> |
| <a id="decision-667fdaa4d1f6"></a><code>Nsight Profiling in Practice · 3 张有独立条件的表</code> | <code>Overhead → Nsight Systems (nsys)=Low (~2%)；Nsight Compute (ncu)=High (replay mode, kernel replayed multiple times)</code> <br> <code>Workflow → Nsight Systems (nsys)=Use nsys first to identify hotspot kernels；Nsight Compute (ncu)=Then use ncu-Type for in-depth analysis of hotspot kernels</code> <br> <code>stalled_branch_resolving → Cause=Excessive conditional branches；Solution=Reduce branch divergence</code> |
| <a id="decision-ab5d054fcacf"></a><code>Nsight Profiling in Practice · 3 张有独立条件的表</code> | <code>stalled_drain → Cause=Large amount of data written back at kernel completion；Solution=Coalesce store operations</code> <br> <code>stalled_no_instructions → Cause=Instruction cache miss or kernel too small；Solution=Increase workload, reduce branches</code> <br> <code>stalled_tex_throttle → Cause=Excessive texture/surface L1 accesses；Solution=Switch to global memory</code> |
| <a id="decision-d1c16bb0bda6"></a><code>PTX Instruction Evolution: A100, H100, B200 · 1 张有独立条件的表</code> | <code>BF16/FP16 TC → A100 SXM4 80GB=312/624；H100 SXM5 80GB=990/1,979；B200 (HGX)=2,250/4,500</code> <br> <code>Die Area → A100 SXM4 80GB=826 mm²；H100 SXM5 80GB=814 mm²；B200 (HGX)=~750 mm² × 2</code> <br> <code>FP32 CUDA Cores/SM → A100 SXM4 80GB=64；H100 SXM5 80GB=128；B200 (HGX)=128</code> <br> <code>FP4 TC → A100 SXM4 80GB=—；H100 SXM5 80GB=—；B200 (HGX)=9,000/18,000</code> <br> <code>FP64 TC → A100 SXM4 80GB=19.5；H100 SXM5 80GB=67；B200 (HGX)=37</code> <br> <code>FP64 → A100 SXM4 80GB=9.7 TFLOPS；H100 SXM5 80GB=34；B200 (HGX)=37</code> |
| <a id="decision-0231055d3057"></a><code>PTX Instruction Evolution: A100, H100, B200 · 1 张有独立条件的表</code> | <code>FP8 TC → A100 SXM4 80GB=—；H100 SXM5 80GB=1,979/3,958；B200 (HGX)=4,500/9,000</code> <br> <code>GPC Count → A100 SXM4 80GB=7；H100 SXM5 80GB=8；B200 (HGX)=8</code> <br> <code>L2 Cache → A100 SXM4 80GB=40 MB；H100 SXM5 80GB=50 MB；B200 (HGX)=~192 MB</code> <br> <code>Memory BW → A100 SXM4 80GB=2,039 GB/s；H100 SXM5 80GB=3,350 GB/s；B200 (HGX)=8,000 GB/s</code> <br> <code>Memory → A100 SXM4 80GB=80 GB HBM2e；H100 SXM5 80GB=80 GB HBM3；B200 (HGX)=180 GB HBM3e</code> <br> <code>Process → A100 SXM4 80GB=TSMC 7nm；H100 SXM5 80GB=TSMC 4nm；B200 (HGX)=TSMC 4NP</code> |
| <a id="decision-c6630fbd4ca9"></a><code>PTX Instruction Evolution: A100, H100, B200 · 1 张有独立条件的表</code> | <code>SM Count → A100 SXM4 80GB=108；H100 SXM5 80GB=132；B200 (HGX)=148</code> <br> <code>TDP → A100 SXM4 80GB=400W；H100 SXM5 80GB=700W；B200 (HGX)=1,000W</code> <br> <code>TF32 TC (dense/sparse) → A100 SXM4 80GB=156/312；H100 SXM5 80GB=495/990；B200 (HGX)=1,100/2,200</code> <br> <code>Tensor Cores (Gen) → A100 SXM4 80GB=432 (3rd)；H100 SXM5 80GB=528 (4th)；B200 (HGX)=576 (5th)</code> <br> <code>Transistors → A100 SXM4 80GB=54.2B；H100 SXM5 80GB=80B；B200 (HGX)=208B</code> |
| <a id="decision-42990e809d0b"></a><code>PyTorch Performance Profiling, Tuning, and Scaling · 1 张有独立条件的表</code> | <code>Baseline → Peak FLOPS %=50%；Peak Memory BW %=70%；SM Occupancy=60%；Characteristic=Memory-bound</code> <br> <code>Optimized → Peak FLOPS %=85%；Peak Memory BW %=40%；SM Occupancy=80%；Characteristic=Compute-bound (near roofline)</code> |

固定源码示例。[gpu-instruction-optimization.md L123](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-instruction-optimization.md?plain=1#L123) · [gpu-instruction-optimization.md L124](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-instruction-optimization.md?plain=1#L124)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-73d6c7b34f5c"></a><code>B200 GDN Kernel Optimization: Why Decode Cannot Use Tensor Core · 1 张有独立条件的表</code> | <code>v9 → Stack=CuTe C++；Key Optimization=SMEM Swizzle；Lines=~400；Bandwidth Utilization=95%</code> |
| <a id="decision-c2c9c5828b16"></a><code>CUTLASS GEMM Optimization Strategy · 1 张有独立条件的表</code> | <code>Instruction → Concurrency Unit=Instruction-level parallelism；Data Storage=Register；Tile Shape=InstructionShape::{kM, kN, kK}</code> <br> <code>Threadblock → Concurrency Unit=CTA-level parallelism；Data Storage=Global → Shared Memory；Tile Shape=ThreadblockShape::{kM, kN, kK}</code> <br> <code>Warp → Concurrency Unit=Warp-level parallelism；Data Storage=Shared → Register；Tile Shape=WarpShape::{kM, kN, kK}</code> |
| <a id="decision-3bf9011b5381"></a><code>Memory-Bound Kernel Optimization: Hierarchical Reduction · 1 张有独立条件的表</code> | <code>smsp__sass_inst_executed_op_ldl_pred_on.sum → 原表记载：Meaning=Number of LDL (local load) instructions; non-zero indicates register spilling。复核原义：LDL 访问线程 local 空间，局部数组或显式栈存储也会产生 LDL。寄存器溢出须以编译资源、SASS 与同窗流量交叉证明。</code> |
| <a id="decision-a066db2b5473"></a><code>NCU Profile-Driven Optimization Workflow · 4 张有独立条件的表</code> | <code>gpu__time_duration.sum → Purpose=kernel duration, should align with benchmark timing</code> <br> <code>l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum / st.sum → Explanation=shared-memory bank conflict</code> <br> <code>launch__occupancy_limit_registers / shared_mem / blocks → 原表记载：Purpose=reasons for occupancy limitations。复核原义：launch__ 系列资源/占用模型是理论 launch 量；实测 occupancy 使用相应 active warps 指标及时间分母。</code> <br> <code>launch__registers_per_thread → Purpose=register pressure and occupancy limiter</code> |
| <a id="decision-a14503cd6ad0"></a><code>NCU Profile-Driven Optimization Workflow · 4 张有独立条件的表</code> | <code>launch__shared_mem_per_block_static / dynamic → Purpose=shared memory budget</code> <br> <code>smsp__warp_issue_stalled_mio_throttle.sum → Explanation=MIO pipe saturated, often adjacent to shared / TMA / ldmatrix</code> <br> <code>smsp__warp_issue_stalled_short_scoreboard.sum → 原表记载：Explanation=waiting on shared-memory or MIO dependency。复核原义：短 scoreboard 涉及 MIO 路径依赖，单独这一项不能定位到 shared bank 冲突。</code> |
| <a id="decision-faa15f658951"></a><code>Nsight Profiling in Practice · 3 张有独立条件的表</code> | <code>Shared Memory Bank Conflict → Meaning=Shared memory bank conflicts；Healthy Range=0 is ideal</code> <br> <code>stalled_lg_throttle → Cause=Excessive local/global memory operations queued；Solution=Coalesce memory accesses, reduce register spilling</code> <br> <code>stalled_long_scoreboard → Cause=Long-latency waits related to L1TEX (global memory loads not yet completed)；Solution=Reduce global memory accesses, improve cache hit rate, use shared memory</code> |
| <a id="decision-d93779954fb0"></a><code>Nsight Profiling in Practice · 3 张有独立条件的表</code> | <code>stalled_mio_throttle → Cause=MIO pipeline (special functions/shared memory/branches) congested；Solution=Balance instruction-to-data ratio</code> <br> <code>stalled_short_scoreboard → Cause=Waits related to MIO (shared memory, special function units, etc.)；Solution=Reduce shared memory accesses, use registers instead</code> |
| <a id="decision-373fa557f40f"></a><code>PTX Instruction Evolution: A100, H100, B200 · 1 张有独立条件的表</code> | <code>SMEM/SM → A100 SXM4 80GB=192 KB (max 164 shared)；H100 SXM5 80GB=256 KB (max 228)；B200 (HGX)=256 KB (max 228)</code> |
| <a id="decision-aec2c36ba9fd"></a><code>Register Pressure and Warp Occupancy · 2 张有独立条件的表</code> | <code>128 → Registers per Warp=4096；Max Warps=16；Occupancy=25%</code> <br> <code>192 → Registers per Warp=6144；Max Warps=10；Occupancy=~16%</code> <br> <code>232 → Registers per Warp=7424；Max Warps=8；Occupancy=12.5%</code> <br> <code>256 → Registers per Warp=8192；Max Warps=8；Occupancy=12.5%</code> <br> <code>32 → Registers per Warp=1024；Max Warps=64 (hardware limit)；Occupancy=100%</code> <br> <code>64 → Registers per Warp=2048；Max Warps=32；Occupancy=50%</code> <br> <code>Source Panel "Stack frame" → Meaning=Per-thread stack frame size</code> |
| <a id="decision-8e6ff9e37593"></a><code>Register Pressure and Warp Occupancy · 2 张有独立条件的表</code> | <code>l1tex__data_pipe_lsu_wavefronts_mem_lg_op_ld.sum → Meaning=Contains local memory loads</code> <br> <code>l1tex__data_pipe_lsu_wavefronts_mem_lg_op_st.sum → Meaning=Contains local memory stores</code> <br> <code>smsp__inst_executed_pipe_lsu.sum → Meaning=LSU pipeline execution count (high = potentially more spills)</code> |
| <a id="decision-6a29cde09a45"></a><code>SVDQuant W4A4 on Blackwell: Warp Specialization, TMEM, and 2-CTA Persistent Kernel Using the FA4 Skeleton · 2 张有独立条件的表</code> | <code>Compute (SM) % → Pre-LU-fix=41.63；Post-LU-fix=53.62；Δ=+11.99 pp</code> <br> <code>Duration → Pre-LU-fix=46.69 µs；Post-LU-fix=32.13 µs；Δ=−31.2%</code> <br> <code>MFU (B200 10 PFLOPS NVFP4) → Pre-fix=4.2%；Post-fix=16.9%；Δ=+12.7 pp</code> <br> <code>Memory % → Pre-LU-fix=25.58；Post-LU-fix=38.91；Δ=+13.33 pp</code> <br> <code>Memory Throughput → Pre-LU-fix=386 GB/s；Post-LU-fix=561 GB/s；Δ=+45%</code> <br> <code>SM Active Cycles → Pre-LU-fix=72,433；Post-LU-fix=46,126；Δ=−36.3%</code> <br> <code>TFLOPS → Pre-fix=566；Post-fix=1685；Δ=+198%；后/前按原二列算为 2.977（无量纲）</code> |

固定源码示例。[gdn-decode-kernel-no-tensor-core.md L77](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/gdn-decode-kernel-no-tensor-core.md?plain=1#L77) · [flash-attention-4-warp-specialization-2cta.md L323](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/flash-attention-4-warp-specialization-2cta.md?plain=1#L323)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-194d0e1831c2"></a><code>B200 GDN Kernel Optimization: Why Decode Cannot Use Tensor Core · 1 张有独立条件的表</code> | <code>v10 → Stack=CuTe (advanced)；Key Optimization=TiledMMA abstraction；Lines=~350；Bandwidth Utilization=95%</code> <br> <code>v11 → Stack=cuTile (planned)；Key Optimization=Python Tile API；Lines=~100；Bandwidth Utilization=TBD</code> <br> <code>v8 → Stack=Raw CUDA；Key Optimization=Warp specialization；Lines=~650；Bandwidth Utilization=95%</code> |
| <a id="decision-cbf616f61a8f"></a><code>GPU Instruction-Level Optimization · 1 张有独立条件的表</code> | <code>Occupancy → Meaning=Active warps / Max warps；Target=Typically &gt; 50%, but not absolute</code> <br> <code>SM Utilization → Meaning=Percentage of SMs with active warps；Target=Close to 100%</code> |
| <a id="decision-d85c76c8c3c6"></a><code>NCU Profile-Driven Optimization Workflow · 4 张有独立条件的表</code> | <code>launch__block_size → Purpose=Confirm the CTA shape</code> <br> <code>sm__warps_active.avg.pct_of_peak_sustained_active → Explanation=achieved active warp occupancy</code> <br> <code>smsp__warp_issue_stalled_imc_miss.sum → Explanation=instruction-cache miss</code> <br> <code>smsp__warp_issue_stalled_no_instruction.sum → Explanation=front-end starvation, divergence, code size, or I-cache</code> |
| <a id="decision-6d7753f8feb2"></a><code>NCU Profile-Driven Optimization Workflow · 4 张有独立条件的表</code> | <code>smsp__warp_issue_stalled_not_selected.sum → 原表记载：Explanation=warp ready but not selected; may be a healthy signal if many warps are ready。复核原义：not_selected 表示 warp 已具备发射资格但未被选中，不能据此独判 occupancy 不足。</code> |
| <a id="decision-71223ebaf4cb"></a><code>Nsight Profiling in Practice · 3 张有独立条件的表</code> | <code>stalled_imc_miss → Cause=Constant cache miss；Solution=Access as few constant locations as possible within the same warp</code> <br> <code>stalled_sleeping → Cause=Thread actively sleeping/yielding；Solution=Reduce unnecessary sleep calls</code> |
| <a id="decision-6b371f906f79"></a><code>Tile Rasterization and L2 Cache Locality · 1 张有独立条件的表</code> | <code>dram__bytes_read → Meaning=HBM read bytes；Expected Value=Should approach theoretical minimum after swizzling</code> <br> <code>lts__t_sector_hit_rate → Meaning=L2 hit rate；Expected Value=Should increase after swizzling (&gt; 80%)</code> <br> <code>lts__t_sectors_srcunit_tex_op_read → Meaning=Number of sectors read from L2；Expected Value=Should decrease after swizzling</code> |
| <a id="decision-4c3deba3477c"></a><code>Tile Rasterization and L2 Cache Locality · 1 张有独立条件的表</code> | <code>smsp__inst_executed_pipe_lsu → Meaning=Number of load/store instructions；Expected Value=Should not change (swizzling does not change instruction count)</code> |
| <a id="decision-f441e58945cb"></a><code>Warp Specialization Design Principles · 1 张有独立条件的表</code> | <code>Aux Load → Threads=32；Active Threads=0-1；Utilization=0-3.1%</code> <br> <code>Consumer0 (MMA) → Threads=128；Active Threads=128；Utilization=100%</code> <br> <code>Consumer1 (MMA) → Threads=128；Active Threads=128；Utilization=100%</code> <br> <code>Epilogue Load → Threads=32；Active Threads=1；Utilization=3.1%</code> <br> <code>Mainloop Load → Threads=32；Active Threads=1；Utilization=3.1%</code> <br> <code>Total → Threads=384；Active Threads=~259；Utilization=67.4%</code> |
| <a id="decision-1e91c70c07d3"></a><code>tile-scheduling · 1 张有独立条件的表</code> | <code>CLC dynamic → Tail Handling=Automatic；SM Utilization (Last Wave)=Fast CTAs steal from slow ones</code> <br> <code>Linear raster → Tail Handling=None；SM Utilization (Last Wave)=(total_tiles % num_SMs) / num_SMs</code> <br> <code>Static stride → Tail Handling=None；SM Utilization (Last Wave)=Same as linear</code> |

固定源码示例。[gpu-instruction-optimization.md L125](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-instruction-optimization.md?plain=1#L125) · [gpu-instruction-optimization.md L126](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-instruction-optimization.md?plain=1#L126)

<a id="decide-values"></a>

## 输入怎样改变输出、偏移或容量

先选生效的入口和分支，再用这一行的式子换算返回值、容量或索引。涉及元素、字节、tile 和线程的量各按所写操作数计算。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-75dbf8aac9c5"></a><code>ncu</code> | <code>ncu --profile-from-start off python benchmarks/benchmark_gemm_epilogues.py --profile --kernel act --dtype bfloat16 --activation gelu_tanh_approx --m 4096 --n 14336 --k 4096 --preheat-ms 500 --tile-m 64 --tile-n 128 --pingpong → 作者调用/选项范例</code> <br> <code>ncu --profile-from-start off python benchmarks/benchmark_gemm_epilogues.py --profile --kernel norm_act --dtype bfloat16 --activation gelu_tanh_approx --m 4096 --n 4096 --k 4096 --preheat-ms 500 --tile-m 128 --tile-n 64 → 作者调用/选项范例</code> |
| <a id="decision-3a0eb8400f67"></a><code>ncu</code> | <code>ncu --profile-from-start off python benchmarks/benchmark_gemm_epilogues.py --profile --kernel rms --dtype bfloat16 --m 4096 --n 2048 --k 2048 --preheat-ms 500 --tile-m 128 --tile-n 64 → 作者调用/选项范例</code> <br> <code>ncu --profile-from-start off python benchmarks/benchmark_gemm_epilogues.py --profile --kernel rms --dtype bfloat16 --m 4096 --n 4096 --k 4096 --preheat-ms 500 --tile-m 128 --tile-n 64 → 作者调用/选项范例</code> |

固定源码示例。[sm120_ncu_profiling.md L150-L154](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/sm120_ncu_profiling.md?plain=1#L150-L154) · [sm120_ncu_profiling.md L160-L164](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/sm120_ncu_profiling.md?plain=1#L160-L164)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-02d16b96f380"></a><code>ncu</code> | <code>└─ ncu --set full --launch-skip &lt;N&gt; --launch-count 1 -o profiles/v&lt;N&gt;/ncu python kernel.py → 作者调用/选项范例</code> |

固定源码示例。[profile_guide.md L535](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/profile_guide.md?plain=1#L535)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-fe0511f8e240"></a><code>--launch-count</code> | <code>--launch-count N number of dispatches to capture (default: 1) → 作者调用/选项范例</code> |
| <a id="decision-5dcf302873c8"></a><code>--launch-skip</code> | <code>--launch-skip N skip warmup dispatches (default: 0) → 作者调用/选项范例</code> |

固定源码示例。[profile_nvidia.sh L87](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/profile_nvidia.sh#L87) · [profile_nvidia.sh L88](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/profile_nvidia.sh#L88)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-e3d5941ba223"></a><code>ncu</code> | <code>ncu --print-summary per-kernel python profile_driver.py → 作者调用/选项范例</code> <br> <code>ncu --query-metrics &#124; grep data &#124; grep bank &#124; grep l1tex → 作者调用/选项范例</code> <br> <code>ncu -o hgemm.prof -f python3 bench/prof.py → 作者调用/选项范例</code> <br> <code>ncu -o relu.prof -f relu.bin → 作者调用/选项范例</code> <br> <code>└─ ncu --print-summary per-kernel python kernel.py → 作者调用/选项范例</code> |
| <a id="decision-bc77d1fec95d"></a><code>nsys</code> | <code>nsys profile --stats=true -t cuda,osrt,nvtx -o fmha.onnx --force-overwrite true trtexec --loadEngine=fmha.fp16.engine → 作者调用/选项范例</code> <br> <code>nsys profile --stats=true -t cuda,osrt,nvtx -o hgemm.prof --force-overwrite true python3 prof.py → 作者调用/选项范例</code> <br> <code>nsys profile --stats=true -t cuda,osrt,nvtx -o relu.prof -f true relu.bin → 作者调用/选项范例</code> |

固定源码示例。[profile_guide.md L330](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/profile_guide.md?plain=1#L330) · [profile_guide.md L524](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/profile_guide.md?plain=1#L524)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-ebfc1fe68c3e"></a><code>ncu</code> | <code>ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld ./mat_trans_swizzle.bin → 作者调用/选项范例</code> <br> <code>ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum 〈x〉 → 作者调用/选项范例；x 取 hgemm_cute.89.debug.bin、hgemm_mma_stage.89.bin</code> <br> <code>ncu --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st ./mat_trans_swizzle.bin → 作者调用/选项范例</code> |
| <a id="decision-55de3fc956c5"></a><code>ncu</code> | <code>ncu --metrics 〈x〉 ./hgemm_mma_swizzle.bin 1024 1024 1024 0 1 → 作者调用/选项范例；x 取 l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld、sm__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ldsm</code> |
| <a id="decision-8c5489e6026c"></a><code>ncu</code> | <code>ncu --metrics 〈x〉 python3 flash_attn_mma.py --B 1 --H 1 --D 64 --N 4096 --w 0 --i 1 → 作者调用/选项范例；x 取 l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld、sm__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ldsm、smsp__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ldsm</code> |

固定源码示例。[bank_conflicts.md L45](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/nvidia-nsight/bank_conflicts.md?plain=1#L45) · [bank_conflicts.md L46](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/nvidia-nsight/bank_conflicts.md?plain=1#L46)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-29cb8a20cc12"></a><code>--disable-pm-warp-sampling</code> | <code>--disable-pm-warp-sampling → 作者调用/选项范例</code> |
| <a id="decision-99cc5ab82764"></a><code>ncu</code> | <code>ncu ${ncu_args&#91;@&#93;} -o "${output_dir%/}/mega-moe.$i" python tests/test_mega_moe.py --local-rank-idx=$i --ncu-profile-only "${python_args&#91;@&#93;}" &amp; → 作者调用/选项范例</code> <br> <code>ncu --metrics l1tex__data_bank_reads ./mat_trans_swizzle.bin → 作者调用/选项范例</code> <br> <code>ncu --metrics l1tex__data_bank_writes ./mat_trans_swizzle.bin → 作者调用/选项范例</code> |

固定源码示例。[run_ncu_mega_moe.sh L71](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/scripts/run_ncu_mega_moe.sh#L71) · [run_ncu_mega_moe.sh L80-L84](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/scripts/run_ncu_mega_moe.sh#L80-L84)
