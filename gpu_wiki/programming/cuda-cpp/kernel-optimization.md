# 按待解释的现象选择一个改动

<a id="reuse"></a>

## 复用与算术强度由哪些字节决定

先算该 tile 的有效输入/输出和中间量，再和同工况 DRAM 字节对照。fusion 或 recompute 可能省掉写回、增加算术或寄存器压力。原窗口缺流量时只列可检验的假设。

## 固定实现如何使用 reuse

| 条件和事实 | 证据类型或适用范围 | 固定修订的出处或编译结果 |
|---|---|---|
| <a id="impl-2b7707353a6b"></a>H100 的层级归约示例把 peak_bandwidth_TBps=3.35 传给带宽上界估算，分母为该工作负载的模型输入。 | 固定源中的构建或调用条件 | [nvidia.generic.any.ref-docs.hierarchical-reduction-memory-bound.json L97](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/kernel_wiki/records/doc/nvidia/generic/any/any/nvidia.generic.any.ref-docs.hierarchical-reduction-memory-bound.json#L97) |

<a id="ath-a9b2ce40e02267"></a> **tiling。** 按复用轴选 tile，同时检查片上容量与尾 tile 代价。  [原键](#keys-a3c2f78c640f)

<a id="ath-b762e1d8999b87"></a> **reg blocking。** 以每线程输出小块增加寄存器复用，对照 spill 和 occupancy。  [原键](#keys-adb142fe2fc0)

<a id="ath-014e544312c8f7"></a> **recompute。** 以空余计算重算廉价中间量，比较节省的访存和新增加的管线压力。  [原键](#keys-b777441ef207)

<a id="ath-e8ab24bcec5851"></a> **fusion。** 在中间结果可留片上时合并生产和消费，按减少的往返字节计收益。  [原键](#keys-f2c07e8bbcce)

<a id="ath-a7f14a727aa548"></a> **arithmetic intensity。** 提高每次 HBM 搬运承载的有效计算，用 ridge 与实际字节核对收益。  [原键](#keys-0107c6cbfa64)

<a id="precision"></a>

## 改变指令精度后怎样验算

分别固定 A/B/scale 编码、累加和输出转换。packed SIMD 须对每个 lane 的值与 NaN/舍入条件校验；把普通或整数 MMA 的支持搬到另一矩阵形状前先查实参。

SFU 项的原 unit 为空；来源描述中原测接近饱和的 15.84/cycle/SM 取整为 16。字段路径含 subpartition，并没有改变实验的每 SM 分母。[原机单位与来源](../../microbench/nvidia/B300/tensor-and-sm-models.md#sfu-throughput-per-sm)。

<a id="software-exp-conditions"></a> **B300 上是否值得把 exp2 换成 FMA 多项式？** 旧作者针对 B200 的 SM/SFU 与矩阵吞吐失衡设计软件近似。把指数写成 2ⁿ·P(r)，选整 n、r∈[−0.5,0.5]；算 eˣ 时先令 y=x·log₂e 后再降阶。稳定 softmax 中先减行最大值，非 NaN 输入的 y≤0，仍要检查极大负数的下溢、精度及最后归一。旧记录的“四条依赖 FMA”是在原模型下的一条成本估算；B300 的 attention 应用加速倍率不能单独证明 SFU 吞吐也按同倍变化。分别测 SFU、FMA 与全层时延再选路径。[B300 原机每 SM 的 SFU 计量](../../microbench/nvidia/B300/tensor-and-sm-models.md#sfu-throughput-per-sm)。

<a id="ath-f5bbbe1f0c701d"></a> **specialized units。** 把适配的矩阵/超越运算映射到 TC/SFU，确认数据准备和专用管线利用。  [原键](#keys-ce949ef61201)

<a id="ath-a1d6349adb950f"></a> **packed math。** 打包算术可省寄存器或指令；元素吞吐增益须按具体指令、管线、精度实测。  [原键](#keys-0f01a467a473)

<a id="ath-d95ce14605205f"></a> **mixed precision。** 按误差合同选窄输入或存储并单算 scale 成本，累加精度独立选择。  [原键](#keys-31351483800b)

<a id="memory"></a>

## 为什么向量宽度和命中率都不足以定结论

核每 lane 地址、跨行对齐、有效掩码、cache selector 与工作集。shared bank conflict 要在实际访存宽度和 bank 映射上解释；缓存比率使用同一请求子集的分母。

<a id="ath-f75f0eac55cf1d"></a> **vectorize。** 连续且自然对齐的数据用宽加载降低指令压力，按有效字节比较。  [原键](#keys-d68c931c7ddd)

<a id="ath-91015f32b88fb8"></a> **coalescing。** 检查同 warp 的地址连续性、sector 使用率及有效流量。  [原键](#keys-6a3349a7b2fd)

<a id="ath-e739ae0bb61eea"></a> **cache residency。** 确认跨 CTA 的复用工作集及有效 L2 容量后评估驻留策略。  [原键](#keys-6a5066f841e1)

<a id="ath-0f2076dca4642f"></a> **bank conflict。** 在共享内存转置或归约中验证 bank 重放，再比较 padding 或 swizzle 的容量代价。  [原键](#keys-43527e2ca405)

<a id="pipeline"></a>

## 增加 stage 或并发度该检查哪项

明确生产者提交、消费者等待与每 stage 在途数据。MLP、软件 pipeline 和 warp specialization 采用不同并行度；比较前固定问题规模、可占用 CTA、同步频率及计时窗。

<a id="ath-9e6e6dda25596c"></a> **warp specialization。** 拆分生产 warp 与计算 warp，核对队列空间、驻留和握手代价。  [原键](#keys-ceec37b3698b)

<a id="ath-059648a105556a"></a> **software pipeline。** 令不同 tile 的载入与计算重叠，缓冲深度不能超过片上容量。  [原键](#keys-4ab152aa9157)

<a id="ath-0fd145bb75eb90"></a> **reduce sync。** 缩小参与同步的线程范围或使用 warp 集合操作，维护相同可见性。  [原键](#keys-24670dff8f85)

<a id="ath-d7f9f9b9b9d717"></a> **prefetch。** 在可重叠的时间窗口内提前发访问，检查缓存污染和距离。  [原键](#keys-191559015260)

<a id="ath-b022c5ec516873"></a> **mlp。** 带宽未满且访问可并行时增加独立在途请求。  [原键](#keys-6579d3627802)

<a id="ath-2c51425c181dfc"></a> **async exec。** 分开搬运与独立计算并验证完成顺序和实际重叠。  [原键](#keys-be33b0a06754)

<a id="parallelism"></a>

## 怎么区分尾波、负载不均和指令依赖

把 tile 数、grid、实际驻留与每组有效任务配起来。小网格可能设计来测部分 SM。分支发散、ILP、持久队列和波次量化需分别用相应实测验证。

<a id="ath-33565ab218ad53"></a> **wave quantization。** 按 SM 波宽协调 tile 和 grid，稀疏尾波可通过切分或累计工作缩短。  [原键](#keys-9bade0a24a89)

<a id="ath-8a2ca2fd9bdb08"></a> **persistent。** 轻量多 tile 的启动与尾部负载可用常驻 CTA 摊销。  [原键](#keys-0d9bd108e5ad)

<a id="ath-438523c915d944"></a> **occupancy。** 找出限制驻留的具体寄存器、SMEM 或线程槽，核对更高并行度是否遮住延迟。  [原键](#keys-375147ee6f8a)

<a id="ath-c519cb0629a09c"></a> **load balance。** 动态分配、split-K 或 stream-K 可降低尾波，额外归约须计入。  [原键](#keys-e4446675dbe4)

<a id="ath-3913adf4284257"></a> **ilp。** 延迟受限可尝试更多独立累加器，检查寄存器增长与驻留损失。  [原键](#keys-b305348f943b)

<a id="ath-ca2eedfd814595"></a> **avoid divergence。** 整理数据相关分支或用谓词避免同一 warp 重复执行两条长路径。  [原键](#keys-5a65e48c25b1)

<a id="diagnostic-selection"></a>

## 原子库的映射能回答哪个问题

方法映射将症状连到候选技术、探针和待验证的量。例如研究 L1 carveout 时要显式设档并扫工作集，按每档实际有效容量解释。映射、代码中的回退周期和真实运行返回各自注明。

[返回 GPU Wiki 目录](../../README.md#by-problem)

### 改动会影响哪个测量轴

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-370b6aeac3833f"></a>`arithmetic_intensity`、`avoid_divergence`、`fusion`、`load_balance`、`mixed_precision`、`packed_math`、`recompute`、`specialized_units`、`tiling` |     [原键](#keys-e58c5c198f17) |
| <a id="ath-4ee5a821fbf888"></a>`async_exec`、`prefetch` | 改变的实验轴 `pipeline_depth`    [原键](#keys-40f689764f7f) |
| <a id="ath-0371300b1f68a0"></a>`occupancy`、`reg_blocking` | 改变的实验轴 `register_budget`    [原键](#keys-9b6c1efae256) |
| <a id="ath-863a8d3373bade"></a>`bank_conflict` | 改变的实验轴 `access_pattern`；作者交叉来源 `q:arch/smem_bandwidth.swizzle_recovery、q:arch/smem_layout.xor_swizzle.perf_consequence`    [原键](#keys-ef5c50d2a628) |
| <a id="ath-56a65b741733bb"></a>`cache_residency` | 作者交叉来源 `q:arch/rates.bandwidth.l2.peak_at_16mb、q:arch/global_layout.l2_working_set_cliff.curve[4]`    [原键](#keys-38062cdf68ef) |
| <a id="ath-36eb83a44e4dd5"></a>`coalescing` | 改变的实验轴 `access_pattern`；作者交叉来源 `q:arch/rates.load_patterns.items.ld_global_v4_128b、q:arch/rates.load_patterns.items.ld_global_gather_random`    [原键](#keys-4480b2914573) |
| <a id="ath-3c7907f17f79c3"></a>`ilp` | 改变的实验轴 `register_budget`；作者交叉来源 `c:compute_units_ext/6136b07e、c:compute_units_ext/04cd13f6`    [原键](#keys-79572f545e9c) |
| <a id="ath-a4888be3e6afc3"></a>`issue_parallelism` | 改变的实验轴 `issuer_count`；作者交叉来源 `q:arch/issue_cost.mma.default.issuer_split_speedup.curve[0]、q:arch/issue_cost.mma.default.issuer_split_speedup.curve[1]、q:arch/issue_cost.mma.default.issuer_split_speedup.curve[2]、q:arch/coexistence.victim_slows_mma.root_cause_is_scheduler_sharing.curve[3]`    [原键](#keys-a14362be8c37) |
| <a id="ath-38d239bf8c6710"></a>`mlp` | 改变的实验轴 `register_budget`；作者交叉来源 `q:arch/issue_cost.mma.default.back_to_back_cyc.curve[0]、q:arch/issue_cost.mma.default.queue_credit_depth`    [原键](#keys-cd4d4d490f2b) |
| <a id="ath-b9faa9d3b804e3"></a>`persistent` | 改变的实验轴 `grid_mode`；作者交叉来源 `q:arch/clock_model.prologue.kernel_launch_us.variants[0]、q:arch/clock_model.prologue.kernel_launch_us.variants[1]、q:arch/sync_cost.grid_barrier.floor_round_trip_cyc、q:arch/clocks.cudacore_ghz`    [原键](#keys-5bb5156b8f0f) |
| <a id="ath-2f25ed38e048c1"></a>`reduce_sync` | 改变的实验轴 `work_item_count`；作者交叉来源 `q:arch/mma_handshake.cyc_per_mma_wait_each_group.curve.items[0]、q:arch/mma_handshake.cyc_per_mma_wait_each_group.curve.items[5]、q:arch/issue_cost.mma.default.queue_credit_depth`    [原键](#keys-c31b7727b423) |
| <a id="ath-589913e8eee58f"></a>`software_pipeline` | 改变的实验轴 `pipeline_depth`；作者交叉来源 `q:arch/capacity.tmem.total、q:arch/capacity.tmem.legal_sizes、q:arch/capacity.tmem.budget_scope`    [原键](#keys-7d0d9212589c) |
| <a id="ath-fa76340bdfcd4a"></a>`vectorize` | 改变的实验轴 `work_item_key、work_item_count`；作者交叉来源 `q:arch/rates.load_patterns.items.ld_global_v4_128b`    [原键](#keys-e96537ea938a) |
| <a id="ath-5f2b833753b184"></a>`warp_specialization` | 改变的实验轴 `pipeline_depth、agent_placement`；作者交叉来源 `q:arch/coexistence.victim_slows_mma.root_cause_is_scheduler_sharing.curve[3]`    [原键](#keys-6f95f66e6a0b) |
| <a id="ath-a5aa089eb9de45"></a>`wave_quantization` | 改变的实验轴 `grid_mode`；作者交叉来源 `q:code/facts._build_b300.sm_per_gpc、q:l2/gpu.gpc.sm_per_gpc_distribution`    [原键](#keys-df8f2531abeb) |

### 哪些源标记可帮助找到内联实现

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-aa234f233f043c"></a>`__global__` | 识别信号 `__global__`    [原键](#keys-2a6bae7e5cfa) |
| <a id="ath-2d6f92590d4252"></a>`__shared__` | 识别信号 `__shared__`    [原键](#keys-846aa56aaf80) |
| <a id="ath-f3207c40627fa9"></a>`syncs` | 识别信号 `__syncthreads、mbarrier、bar.sync、cluster.sync`    [原键](#keys-5bd576faefe4) |
| <a id="ath-f12cbd3b45ab2b"></a>`tmem` | 识别信号 `tcgen05.alloc、tcgen05.ld、tcgen05.st、tcgen05.cp、tmem`    [原键](#keys-da514f404c63) |

### 怎样为一次改动选对照探针

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-0d0a99a5df506e"></a>`async_exec`、`prefetch`、`software_pipeline`、`warp_specialization` | `pipeline_depth`    [原键](#keys-9ad8165846ff) |
| <a id="ath-ba9b70fba88390"></a>`coalescing`、`mlp`、`vectorize` | `mem_pattern`    [原键](#keys-40a7a760f9d2) |
| <a id="ath-a5222523930cdc"></a>`ilp`、`occupancy` | `latency_hiding`    [原键](#keys-410e12d8214c) |

### 有对照值时如何检查分子与分母

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-99a794eab36f2f"></a>`bank_conflicts` | 对照 `作者已列工况`。`atom_requests`=`0`, `branch_uniform_pct`=`100`, `kernels`=`['matmul_kernel4', 'layernorm_kernel3']`, `layernorm`=`{'conflict_pct': 7.2}`, `matmul`=`{'bank_conflicts': 489064, 'conflict_pct': 0.076, 'shared_wavefronts': 642651442, 'verdict': '不是瓶颈'}`, `red_requests`=`0`, `threads_per_inst`=`32`。{'source_pointer_needed': True, 'numeric_terms': ['0', '32', '100'], 'identifiers': ['threads_per_inst', 'branch_uniform']}    [原键](#keys-bbdcb550968e) |
| <a id="ath-fc867b4b36947d"></a>`dram_read_bytes` | 对照 `vecadd`。`dram_read_write_ratio`=`2.23`。条件：2 load + 1 store。读-bound 与写-bound 修法不同(读: 预取/减读入/复用; 写: 融合/减输出/降精度)    [原键](#keys-228272098f2a) |
| <a id="ath-627a66dc7b5d3a"></a>`dyn_smem_bytes` | 对照 `作者已列工况`。`returns_unit`=`byte/block`, `split`=`['dynamic', 'static']`, `why_split`=`worker 常问「是不是动态 smem 撑爆了占用」, 两者必须分开读`    [原键](#keys-53dfa9fb5149) |
| <a id="ath-e20f56c720026a"></a>`gld_efficiency_pct` | 对照 `作者已列工况`。`calibrated_on`=`B300 sm_103a + ncu 2026.1`, `discovered_by`=`matmul agent`, `enabled`=`True`, `observed_by`=`ncu 估算`, `observed_pct`=`32`。每 sector 实际用了多少字节(%); 低 = 非合并(scatter/strided)    [原键](#keys-4fbc76158448) |
| <a id="ath-5b0490fe5d8cd9"></a>`issue_active_pct` | 对照 `gelu`。`issue_active_pct`=`66.9`, `stalled_pct_approx`=`33`。活跃周期里真正发射了指令的比例; 补数 = 因停顿而空发的周期占比    [原键](#keys-b0db0b8ad724) |
| <a id="ath-7cbfc339dd4c27"></a>`local_ld_bytes` | 对照 `matmul_kernel4`。`local_ld_bytes`=`0`, `regs_per_thread`=`128`, `spill`=`False`, `supersedes_proxy`=`lg_op_ld`。GPU 的 local memory 就是每线程寄存器溢出空间, local ld/st 字节>0 即 spill    [原键](#keys-2c549859b510) |
| <a id="ath-17c2473cd5ee2a"></a>`sm_103a` | 对照 `作者已列工况`。`every_metric_verified_on_real_kernel`=`True`, `gpu`=`B300 sm_103a`, `ncu`=`2026.1`, `uncalibrated_metrics_admitted`=`False`    [原键](#keys-774ac219b97d) |
| <a id="ath-42ad609acbaa37"></a>`smem_bytes_block` | 对照 `作者已列工况`。`discovered_by`=`layernorm agent`, `metric_key`=`OCCUPANCY.smem_bytes_block`, `ncu_name_stays_in_client`=`True`, `not_unit`=`KB`, `returns_unit`=`byte`, `surface`=`--csv`    [原键](#keys-6cbea814e989) |
| <a id="ath-b9a63bf901fe01"></a>`st_ffma` | 对照 `作者已列工况`。`bug_fixed`=`实测 72.75 > 旧峰值 69.3 ⇒ 一个完全正常的 FMA 核会触发「超过物理峰值」的反作弊门`, `measured_pct_of_new_peak`=`94.5`, `measured_tf`=`72.75`, `new_fma_per_cyc_sm`=`128`, `new_peak_tf`=`77.0`, `old_fma_per_cyc_sm`=`115.4`, `old_formula_tf`=`69.3`, `probe`=`st_ffma`    [原键](#keys-a0cb052c3559) |
| <a id="ath-8873933aeecdf0"></a>`tensor_pct` | 对照 `作者已列工况`。`arch`=`Blackwell`, `broken_returns`=`n/a`, `broken_variant`=`hmma`, `metric_key`=`SOL.tensor_pct`, `required_variant`=`tcgen05`    [原键](#keys-5f42f15df67e) |
| <a id="ath-23f990ecdfa16f"></a>`tensor_pct_elapsed` | 对照 `作者已列工况`。`active_denominator_excludes`=`没有常驻 warp 的周期`, `consequence`=`对 SM 驻留差的核系统性虚高; 与 elapsed 分母的 sm_pct 混进同一个 max() 会把喂数饿死的核误判成算力饱和`, `fix`=`补一个同分母(elapsed)的张量利用率口径再比`, `trap`=`_active vs _elapsed 分母不同`    [原键](#keys-7a20989f1440) |
| <a id="ath-24511551c87e56"></a>`warps_act_pct` | 对照 `作者已列工况`。`achieved_occupancy_metric`=`SOL.warps_act_pct`, `calibrated`=`True`, `tmem_metric`=`COMPUTE.tmem_bytes`, `tmem_nonzero_on`=`GEMM`    [原键](#keys-ad2c153cae77) |

### 有哪些源内信号可以找实际下沉

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-d7abe96a9cd478"></a>`gather`、`mma_fp4`、`quant` |     [原键](#keys-99bdf0022c7b) |
| <a id="ath-2390d109e80587"></a>`act` | 识别信号 `silu、sigmoid、__expf、gelu、tanhf`    [原键](#keys-2d82e6e6b9a7) |
| <a id="ath-9d6968673eae13"></a>`async_copy` | 识别信号 `cp.async.bulk、cp.async、tma、cuTensorMap、__pipeline`    [原键](#keys-2e635e6dfdac) |
| <a id="ath-710023c8d87b4e"></a>`atomic` | 识别信号 `atomicAdd、red.global、atom.global`    [原键](#keys-b92e65f8f819) |
| <a id="ath-cee6ddcf61f0fc"></a>`cp_decomp` | 识别信号 `tcgen05.cp`    [原键](#keys-628c7fa380bd) |
| <a id="ath-b5510d777a9956"></a>`dequant` | 识别信号 `__nv_fp4、prmt、lop3`    [原键](#keys-445bddb1adef) |
| <a id="ath-7d658481d5cbb6"></a>`ld_global` | 识别信号 `ld.global、ldg、__ldg、ld.e.`    [原键](#keys-fb04e29ab145) |
| <a id="ath-1eef0dfa363d72"></a>`mbarrier` | 识别信号 `mbarrier、barrier.cluster、cp.async.bulk.commit`    [原键](#keys-c73f5fb9ebb1) |
| <a id="ath-75a5f9de274aa1"></a>`mma` | 识别信号 `tcgen05.mma、mma.sync、wgmma、hmma、umma`    [原键](#keys-2719adf0e7a3) |
| <a id="ath-236643dbb89747"></a>`reduce` | 识别信号 `__shfl、redux.sync、__reduce`    [原键](#keys-d598fe58b31a) |
| <a id="ath-d13e93292ac0b9"></a>`setmaxnreg` | 识别信号 `setmaxnreg`    [原键](#keys-17cdea14b36b) |
| <a id="ath-9dfbd765c6bf1c"></a>`st_global` | 识别信号 `st.global、stg、st.e.`    [原键](#keys-6adc65c2a1ee) |
| <a id="ath-a136d0264eb06d"></a>`vectorized` | 识别信号 `float4、int4、.v4、.v8、128b`    [原键](#keys-e4b5d97e877c) |
| <a id="ath-94cb2e53599ec6"></a>`warpgroup` | 识别信号 `warpgroup`    [原键](#keys-53e5a0046566) |

### 探针实际验证什么

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-eebd51e0530902"></a>`capacity_depth` | 受测轴 `carveout_pct`；证据形式 `sweep_ratio`；可核的量 `carveout_step、l1_capacity、depth_tradeoff`；实验读法 `显式设 carveout 档 × 扫工作集 → 每档有效 L1 容量(**不要**用声明的动态 SMEM 反推, 那个映射非单调)`    [原键](#keys-e63676bf5c04) |
| <a id="ath-d391c77c7f2121"></a>`clock_droop` | 受测轴 `duty_pct`；证据形式 `sweep_ratio`；可核的量 `clock_domain、dvfs、droop_model`；实验读法 `扫占空比测有效时钟; 判 droop 是线性还是阈值型(本平台已实测为阈值型)`    [原键](#keys-081f7f515efc) |
| <a id="ath-a3e01d0ef9e2ff"></a>`issue_slot` | 受测轴 `burst`；证据形式 `sweep_slope`；可核的量 `issue_slots、issuer_scope、queue_depth`；实验读法 `burst 斜率法测发射槽占用; 扫 warps 定 issuer_scope(线性=per_warp)`    [原键](#keys-6a56d5800f0e) |
| <a id="ath-6b65968b9ac6ac"></a>`lane_rate` | 受测轴 `warps`；证据形式 `sweep_ratio`；可核的量 `lane_rate、sfu_per_opcode、fp32_peak`；实验读法 `source_pointer_needed=启用，identifiers=ex2.approx、mad.s32、per_opcode`    [原键](#keys-a0d52155ed1f) |
| <a id="ath-7d179f3635ea4e"></a>`latency_hiding` | 受测轴 `warps_per_block`；证据形式 `bound_class`；候选技术 `occupancy、ilp、software_pipeline`；实验读法 `依赖链×occupancy: 验藏延迟(Little's Law)——低occ暴露latency-bound(wait), 高occ被藏(throughput)`    [原键](#keys-d39c7e0f7e5e) |
| <a id="ath-c843e1e9c3eb20"></a>`mem_pattern` | 受测轴 `mode`；证据形式 `sweep_ratio`；候选技术 `coalescing、vectorize、mlp`；实验读法 `连续v4 vs 随机gather: 验有效带宽(对照 LOAD_PATTERNS 6154 vs 1070 GB/s)`    [原键](#keys-38057eef0a23) |
| <a id="ath-c17a97c7692c1f"></a>`pipeline_depth` | 受测轴 `stages`；证据形式 `sweep_ratio`；候选技术 `software_pipeline、prefetch、async_exec`；实验读法 `单缓冲 vs 双缓冲cp.async: 验软件流水把load藏进compute(稳态 sum→max)`    [原键](#keys-333fd9a2f22b) |
| <a id="ath-30ad691384bd0e"></a>`sync_handshake` | 受测轴 `scope`；证据形式 `sweep_ratio`；可核的量 `sync_cost、handshake`；候选技术 `warp_specialization`；实验读法 `bar.sync vs mbarrier arrive+try_wait 的往返 cyc; 定 handshake 代价量级`    [原键](#keys-f70caa1d2cd0) |

### 从症状挑第一项可证伪的改动

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-073fac333f2017"></a>`bank_conflict` | `bank_conflict`    [原键](#keys-2822d1b7cfc2) |
| <a id="ath-94a8577f268041"></a>`compute_bound` | `mixed_precision`、`specialized_units`、`packed_math`、`reg_blocking`    [原键](#keys-a4f7d18c68f2) |
| <a id="ath-49a7e2d9904fd7"></a>`divergence` | `avoid_divergence`    [原键](#keys-2df1792f4334) |
| <a id="ath-dafa8b153571d4"></a>`latency` | `occupancy`、`ilp`、`software_pipeline`、`prefetch`、`mlp`    [原键](#keys-1664cc012b53) |
| <a id="ath-6a2d2b5a71c3bf"></a>`low_coalesce` | `coalescing`、`vectorize`    [原键](#keys-924d58db2513) |
| <a id="ath-a76bac495a9ff7"></a>`low_occupancy` | `occupancy`、`ilp`    [原键](#keys-da0bf38e08dd) |
| <a id="ath-332c9078d7207d"></a>`memory_bound` | `arithmetic_intensity`、`fusion`、`tiling`、`mixed_precision`、`coalescing`、`vectorize`    [原键](#keys-338e0264a9d9) |
| <a id="ath-f766e479e4242b"></a>`reg_limited` | `occupancy`、`ilp`、`reg_blocking`    [原键](#keys-ba14a80e6f76) |
| <a id="ath-27768ad7ec6a81"></a>`smem_limited` | `occupancy`、`bank_conflict`    [原键](#keys-e9711aa27000) |

### 怎样区分计算、内存与容量限制

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-dd11610cbc129b"></a>`DRAM`、`L2`、`SMEM`、`SMEM2TMEM`、`TMEM_rd`、`TMEM_wr` | `memory`    [原键](#keys-51ece079c9ad) |
| <a id="ath-98293647f56c0f"></a>`FP32`、`INT`、`LSU`、`SFU`、`TENSOR` | `compute`    [原键](#keys-2fa8de1c5eb0) |
| <a id="ath-fda591cd2870aa"></a>`REG_32b`、`SMEM_bytes`、`TMEM_cols` | `capacity`    [原键](#keys-7eeb4d40ed21) |

### 改变某一资源瓶颈用哪些控制

原授权软件模型按下列关系组织问题；分类或候选并不自动构成某次运行使用它的证据。

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-f027785c525273"></a>`DRAM` | `fusion`、`mixed_precision`、`cache_residency`    [原键](#keys-4e5f150629c4) |
| <a id="ath-e5d19942eb25dc"></a>`FP32` | `packed_math`、`fusion`    [原键](#keys-782c5ed3135e) |
| <a id="ath-b738317840a6a5"></a>`INT` | `specialized_units`    [原键](#keys-93617f0524c0) |
| <a id="ath-2a0c33f374829f"></a>`L2` | `tiling`、`cache_residency`    [原键](#keys-9bf4a5cc7d23) |
| <a id="ath-f5dbf508839260"></a>`LSU` | `vectorize`、`coalescing`    [原键](#keys-a49589b1fbfc) |
| <a id="ath-9f595011056371"></a>`SFU` | `mixed_precision`、`recompute`    [原键](#keys-b0c2cfad0d91) |
| <a id="ath-959d93895c4ce9"></a>`SMEM` | `async_exec`、`bank_conflict`    [原键](#keys-6640c6d4f3d2) |
| <a id="ath-dc3e8d5ec7f831"></a>`SMEM2TMEM` | `mixed_precision`、`tiling`    [原键](#keys-2f7aa170d2e5) |
| <a id="ath-248c2e868b6cea"></a>`TENSOR` | `mixed_precision`    [原键](#keys-d4622f3ae246) |
| <a id="ath-648bbd3f8e9393"></a>`TMEM_rd` | `fusion`    [原键](#keys-621c9c1531c1) |
| <a id="ath-ad190def96f1b2"></a>`TMEM_wr` | `reg_blocking`    [原键](#keys-3f4b8af344fb) |

<a id="ath-2fddd60b2e2af2"></a> 建模输入把一个 workload 分成操作种类，例如原子、cluster barrier 或 commit。这些是工作分类，手上只有标签时不能推出动态指令数。可用的具名操作为 `atomic`, `cluster_bar`, `commit`, `elect`, `fence`, `grid_bar`, `mbar_arrive`, `mbar_init`, `mbar_wait`, `mma`, `named_bar`, `reduce`, `setmaxnreg`, `sfu`, `smem_cp`, `smem_ld`, `smem_st`, `tma_load`, `tmem_ld`, `tmem_st`, `vec_math`。  [原键](#keys-ed421e1092eb)

<a id="fixed-work-speedup"></a>

### 只加速 kernel 时，端到端时延最多能降低多少

先在同一个固定工作量、同一端到端窗量出可加速部分占基线时间 P。设这部分局部加速 N 倍，其余时间不变，新的归一化时长为 (1−P)+P/N，总加速为其倒数。P=0.9 时，局部 2 倍给全程约 1.82 倍，局部 8 倍给约 4.71 倍，即使该段耗时趋零，全程也最多 10 倍。copy、排队或通信留在未加速的 10% 时，应在原端到端窗重新测它们随改动的变化。若随处理器数增加输入规模，分母已改变。弱扩展的并行部分占比取自扩容后的运行，按该模型算 S=N−(1−P)(N−1)，不可直接套用固定工作量的 P。[旧章的两个模型](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L5-L21)

<a id="author-kernel-timers"></a>

### 改动访存向量宽度会不会改变同一个算子的结果

先按相同归约类型、输出 dtype 和形状选同一窗口，再用参考值核保真。原脚本的同步方式和计时迭代决定可以比较的部分。[点积、归约、转置等的作者对照](operator-timing-comparisons.md)

<a id="transfer-or-reuse"></a>

### 搬运和重新分配占主导时，先改数据流的哪一段

让连续 kernel 共享留在 GPU 上的中间张量，避免来回经过主机。小传输可按同一依赖批量提交；用 pinned host buffer 和独立 stream 时，确认 copy 与计算确有重叠，再以 pipeline 完成时间比较。反复分配与释放可先改复用缓冲、内存池或按 stream 排序的分配。多路 CPU 主机上，固定 CPU/内存 NUMA 节点并核对 GPU 所在 PCIe 根，再复测传输吞吐。 [gpu-application-optimization 35–41 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L35-L41) · [gpu-application-optimization 48–61 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L48-L61)

<a id="reduction-fusion-hierarchy"></a>

### 归约和融合各能省去哪些访问

分块计算时，每 CTA 负责输出 tile，协作将输入搬到 shared 并重复消费，最后写回输出；选 tile 时同时核可合并访存和片上空间。归约先在单线程局部累加，再以 warp shuffle 合并 lane，跨 warp 走 shared 暂存及对应同步，跨 CTA 可另发规约 kernel 或用该算法允许的 atomic。融合可把中间结果留在寄存器或 shared，从而减少 launch 和临时全局读写；应同时核资源及真实整段时长。 [gpu-application-optimization 75–109 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L75-L109)

<a id="output-and-async-errors"></a>

### 数值偏差与启动失败如何区分

记录实际计算、累加、写回 dtype，用独立参考与相应容差检查。FMA 与归约重排会改变浮点舍入，FP16/BF16 的量化会引入另一个误差源。为每个运行时 API 核返回状态；launch 后核即时配置错误，再在刻意选择的同步点检查延迟报告的异步执行错误。 [gpu-application-optimization 111–121 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L111-L121)

<a id="portable-image"></a>

### 现有原生目标和未来 CUDA 设备如何定位编译产物

为当前支持的目标保留相应原生 cubin，需要前向兼容时另保留符合驱动支持的 PTX，实际加载的目标镜像和 JIT 路径要在目标设备上核实。多架构 fatbinary 可以同时携带多套镜像。 [gpu-application-optimization 123–129 行](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L123-L129)

<a id="ath-source-keys"></a>

<details>
<summary>ATH 原授权读者的逐项回查键</summary>

在 athanor 提交 `4b36474c3b9525e96d13427d5a241792c306bb60` 下运行 `bash b300kb/tools/query.sh get <UID>`，逐个传入下列键，按原回执确认状态、条件与许可。

| 正文 | UID | 证据类型 |
|---|---|---|
| <a id="keys-e58c5c198f17"></a>[返回条件行](#ath-370b6aeac3833f) | `m:technique_lever/arithmetic_intensity`、`m:technique_lever/avoid_divergence`、`m:technique_lever/fusion`、`m:technique_lever/load_balance`、`m:technique_lever/mixed_precision`、`m:technique_lever/packed_math`、`m:technique_lever/recompute`、`m:technique_lever/specialized_units`、`m:technique_lever/tiling` | unknown |
| <a id="keys-40f689764f7f"></a>[返回条件行](#ath-4ee5a821fbf888) | `m:technique_lever/async_exec`、`m:technique_lever/prefetch` | unknown |
| <a id="keys-9b6c1efae256"></a>[返回条件行](#ath-0371300b1f68a0) | `m:technique_lever/occupancy`、`m:technique_lever/reg_blocking` | unknown |
| <a id="keys-ef5c50d2a628"></a>[返回条件行](#ath-863a8d3373bade) | `m:technique_lever/bank_conflict` | derived |
| <a id="keys-38062cdf68ef"></a>[返回条件行](#ath-56a65b741733bb) | `m:technique_lever/cache_residency` | derived |
| <a id="keys-4480b2914573"></a>[返回条件行](#ath-36eb83a44e4dd5) | `m:technique_lever/coalescing` | derived |
| <a id="keys-79572f545e9c"></a>[返回条件行](#ath-3c7907f17f79c3) | `m:technique_lever/ilp` | derived |
| <a id="keys-a14362be8c37"></a>[返回条件行](#ath-a4888be3e6afc3) | `m:technique_lever/issue_parallelism` | derived |
| <a id="keys-cd4d4d490f2b"></a>[返回条件行](#ath-38d239bf8c6710) | `m:technique_lever/mlp` | derived |
| <a id="keys-5bb5156b8f0f"></a>[返回条件行](#ath-b9faa9d3b804e3) | `m:technique_lever/persistent` | derived |
| <a id="keys-c31b7727b423"></a>[返回条件行](#ath-2f25ed38e048c1) | `m:technique_lever/reduce_sync` | derived |
| <a id="keys-7d0d9212589c"></a>[返回条件行](#ath-589913e8eee58f) | `m:technique_lever/software_pipeline` | derived |
| <a id="keys-e96537ea938a"></a>[返回条件行](#ath-fa76340bdfcd4a) | `m:technique_lever/vectorize` | unknown |
| <a id="keys-6f95f66e6a0b"></a>[返回条件行](#ath-5f2b833753b184) | `m:technique_lever/warp_specialization` | derived |
| <a id="keys-df8f2531abeb"></a>[返回条件行](#ath-a5aa089eb9de45) | `m:technique_lever/wave_quantization` | derived |
| <a id="keys-2a6bae7e5cfa"></a>[返回条件行](#ath-aa234f233f043c) | `m:wf_inline_signal/__global__` | reference-derived |
| <a id="keys-846aa56aaf80"></a>[返回条件行](#ath-2d6f92590d4252) | `m:wf_inline_signal/__shared__` | reference-derived |
| <a id="keys-5bd576faefe4"></a>[返回条件行](#ath-f3207c40627fa9) | `m:wf_inline_signal/syncs` | reference-derived |
| <a id="keys-da514f404c63"></a>[返回条件行](#ath-f12cbd3b45ab2b) | `m:wf_inline_signal/tmem` | reference-derived |
| <a id="keys-9ad8165846ff"></a>[返回条件行](#ath-0d0a99a5df506e) | `m:wf_lever_probe/async_exec`、`m:wf_lever_probe/prefetch`、`m:wf_lever_probe/software_pipeline`、`m:wf_lever_probe/warp_specialization` | reference-derived |
| <a id="keys-40a7a760f9d2"></a>[返回条件行](#ath-ba9b70fba88390) | `m:wf_lever_probe/coalescing`、`m:wf_lever_probe/mlp`、`m:wf_lever_probe/vectorize` | reference-derived |
| <a id="keys-410e12d8214c"></a>[返回条件行](#ath-a5222523930cdc) | `m:wf_lever_probe/ilp`、`m:wf_lever_probe/occupancy` | reference-derived |
| <a id="keys-bbdcb550968e"></a>[返回条件行](#ath-99a794eab36f2f) | `m:wf_metric_calibration/bank_conflicts` | measured |
| <a id="keys-228272098f2a"></a>[返回条件行](#ath-fc867b4b36947d) | `m:wf_metric_calibration/dram_read_bytes` | measured |
| <a id="keys-53dfa9fb5149"></a>[返回条件行](#ath-627a66dc7b5d3a) | `m:wf_metric_calibration/dyn_smem_bytes` | derived |
| <a id="keys-4fbc76158448"></a>[返回条件行](#ath-e20f56c720026a) | `m:wf_metric_calibration/gld_efficiency_pct` | measured |
| <a id="keys-b0db0b8ad724"></a>[返回条件行](#ath-5b0490fe5d8cd9) | `m:wf_metric_calibration/issue_active_pct` | measured |
| <a id="keys-2c549859b510"></a>[返回条件行](#ath-7cbfc339dd4c27) | `m:wf_metric_calibration/local_ld_bytes` | measured |
| <a id="keys-774ac219b97d"></a>[返回条件行](#ath-17c2473cd5ee2a) | `m:wf_metric_calibration/sm_103a` | derived |
| <a id="keys-6cbea814e989"></a>[返回条件行](#ath-42ad609acbaa37) | `m:wf_metric_calibration/smem_bytes_block` | derived |
| <a id="keys-a0cb052c3559"></a>[返回条件行](#ath-b9a63bf901fe01) | `m:wf_metric_calibration/st_ffma` | measured |
| <a id="keys-5f42f15df67e"></a>[返回条件行](#ath-8873933aeecdf0) | `m:wf_metric_calibration/tensor_pct` | derived |
| <a id="keys-7a20989f1440"></a>[返回条件行](#ath-23f990ecdfa16f) | `m:wf_metric_calibration/tensor_pct_elapsed` | derived |
| <a id="keys-ad2c153cae77"></a>[返回条件行](#ath-24511551c87e56) | `m:wf_metric_calibration/warps_act_pct` | derived |
| <a id="keys-99bdf0022c7b"></a>[返回条件行](#ath-d7abe96a9cd478) | `m:wf_op_source_token/gather`、`m:wf_op_source_token/mma_fp4`、`m:wf_op_source_token/quant` | reference-derived |
| <a id="keys-2d82e6e6b9a7"></a>[返回条件行](#ath-2390d109e80587) | `m:wf_op_source_token/act` | reference-derived |
| <a id="keys-2e635e6dfdac"></a>[返回条件行](#ath-9d6968673eae13) | `m:wf_op_source_token/async_copy` | reference-derived |
| <a id="keys-b92e65f8f819"></a>[返回条件行](#ath-710023c8d87b4e) | `m:wf_op_source_token/atomic` | reference-derived |
| <a id="keys-628c7fa380bd"></a>[返回条件行](#ath-cee6ddcf61f0fc) | `m:wf_op_source_token/cp_decomp` | reference-derived |
| <a id="keys-445bddb1adef"></a>[返回条件行](#ath-b5510d777a9956) | `m:wf_op_source_token/dequant` | reference-derived |
| <a id="keys-fb04e29ab145"></a>[返回条件行](#ath-7d658481d5cbb6) | `m:wf_op_source_token/ld_global` | reference-derived |
| <a id="keys-c73f5fb9ebb1"></a>[返回条件行](#ath-1eef0dfa363d72) | `m:wf_op_source_token/mbarrier` | reference-derived |
| <a id="keys-2719adf0e7a3"></a>[返回条件行](#ath-75a5f9de274aa1) | `m:wf_op_source_token/mma` | reference-derived |
| <a id="keys-d598fe58b31a"></a>[返回条件行](#ath-236643dbb89747) | `m:wf_op_source_token/reduce` | reference-derived |
| <a id="keys-17cdea14b36b"></a>[返回条件行](#ath-d13e93292ac0b9) | `m:wf_op_source_token/setmaxnreg` | reference-derived |
| <a id="keys-6adc65c2a1ee"></a>[返回条件行](#ath-9dfbd765c6bf1c) | `m:wf_op_source_token/st_global` | reference-derived |
| <a id="keys-e4b5d97e877c"></a>[返回条件行](#ath-a136d0264eb06d) | `m:wf_op_source_token/vectorized` | reference-derived |
| <a id="keys-53e5a0046566"></a>[返回条件行](#ath-94cb2e53599ec6) | `m:wf_op_source_token/warpgroup` | reference-derived |
| <a id="keys-e63676bf5c04"></a>[返回条件行](#ath-eebd51e0530902) | `m:wf_probe_contract/capacity_depth` | reference-derived |
| <a id="keys-081f7f515efc"></a>[返回条件行](#ath-d391c77c7f2121) | `m:wf_probe_contract/clock_droop` | reference-derived |
| <a id="keys-6a56d5800f0e"></a>[返回条件行](#ath-a3e01d0ef9e2ff) | `m:wf_probe_contract/issue_slot` | reference-derived |
| <a id="keys-a0d52155ed1f"></a>[返回条件行](#ath-6b65968b9ac6ac) | `m:wf_probe_contract/lane_rate` | reference-derived |
| <a id="keys-d39c7e0f7e5e"></a>[返回条件行](#ath-7d179f3635ea4e) | `m:wf_probe_contract/latency_hiding` | reference-derived |
| <a id="keys-38057eef0a23"></a>[返回条件行](#ath-c843e1e9c3eb20) | `m:wf_probe_contract/mem_pattern` | reference-derived |
| <a id="keys-333fd9a2f22b"></a>[返回条件行](#ath-c17a97c7692c1f) | `m:wf_probe_contract/pipeline_depth` | reference-derived |
| <a id="keys-f70caa1d2cd0"></a>[返回条件行](#ath-30ad691384bd0e) | `m:wf_probe_contract/sync_handshake` | reference-derived |
| <a id="keys-2822d1b7cfc2"></a>[返回条件行](#ath-073fac333f2017) | `m:wf_symptom_technique/bank_conflict` | reference-derived |
| <a id="keys-a4f7d18c68f2"></a>[返回条件行](#ath-94a8577f268041) | `m:wf_symptom_technique/compute_bound` | reference-derived |
| <a id="keys-2df1792f4334"></a>[返回条件行](#ath-49a7e2d9904fd7) | `m:wf_symptom_technique/divergence` | reference-derived |
| <a id="keys-1664cc012b53"></a>[返回条件行](#ath-dafa8b153571d4) | `m:wf_symptom_technique/latency` | reference-derived |
| <a id="keys-924d58db2513"></a>[返回条件行](#ath-6a2d2b5a71c3bf) | `m:wf_symptom_technique/low_coalesce` | reference-derived |
| <a id="keys-da0bf38e08dd"></a>[返回条件行](#ath-a76bac495a9ff7) | `m:wf_symptom_technique/low_occupancy` | reference-derived |
| <a id="keys-338e0264a9d9"></a>[返回条件行](#ath-332c9078d7207d) | `m:wf_symptom_technique/memory_bound` | reference-derived |
| <a id="keys-ba14a80e6f76"></a>[返回条件行](#ath-f766e479e4242b) | `m:wf_symptom_technique/reg_limited` | reference-derived |
| <a id="keys-e9711aa27000"></a>[返回条件行](#ath-27768ad7ec6a81) | `m:wf_symptom_technique/smem_limited` | reference-derived |
| <a id="keys-51ece079c9ad"></a>[返回条件行](#ath-dd11610cbc129b) | `m:wf_track_group/DRAM`、`m:wf_track_group/L2`、`m:wf_track_group/SMEM`、`m:wf_track_group/SMEM2TMEM`、`m:wf_track_group/TMEM_rd`、`m:wf_track_group/TMEM_wr` | reference-derived |
| <a id="keys-2fa8de1c5eb0"></a>[返回条件行](#ath-98293647f56c0f) | `m:wf_track_group/FP32`、`m:wf_track_group/INT`、`m:wf_track_group/LSU`、`m:wf_track_group/SFU`、`m:wf_track_group/TENSOR` | reference-derived |
| <a id="keys-7eeb4d40ed21"></a>[返回条件行](#ath-fda591cd2870aa) | `m:wf_track_group/REG_32b`、`m:wf_track_group/SMEM_bytes`、`m:wf_track_group/TMEM_cols` | reference-derived |
| <a id="keys-4e5f150629c4"></a>[返回条件行](#ath-f027785c525273) | `m:wf_track_technique/DRAM` | reference-derived |
| <a id="keys-782c5ed3135e"></a>[返回条件行](#ath-e5d19942eb25dc) | `m:wf_track_technique/FP32` | reference-derived |
| <a id="keys-93617f0524c0"></a>[返回条件行](#ath-b738317840a6a5) | `m:wf_track_technique/INT` | reference-derived |
| <a id="keys-9bf4a5cc7d23"></a>[返回条件行](#ath-2a0c33f374829f) | `m:wf_track_technique/L2` | reference-derived |
| <a id="keys-a49589b1fbfc"></a>[返回条件行](#ath-f5dbf508839260) | `m:wf_track_technique/LSU` | reference-derived |
| <a id="keys-b0c2cfad0d91"></a>[返回条件行](#ath-9f595011056371) | `m:wf_track_technique/SFU` | reference-derived |
| <a id="keys-6640c6d4f3d2"></a>[返回条件行](#ath-959d93895c4ce9) | `m:wf_track_technique/SMEM` | reference-derived |
| <a id="keys-2f7aa170d2e5"></a>[返回条件行](#ath-dc3e8d5ec7f831) | `m:wf_track_technique/SMEM2TMEM` | reference-derived |
| <a id="keys-d4622f3ae246"></a>[返回条件行](#ath-248c2e868b6cea) | `m:wf_track_technique/TENSOR` | reference-derived |
| <a id="keys-621c9c1531c1"></a>[返回条件行](#ath-648bbd3f8e9393) | `m:wf_track_technique/TMEM_rd` | reference-derived |
| <a id="keys-3f4b8af344fb"></a>[返回条件行](#ath-ad190def96f1b2) | `m:wf_track_technique/TMEM_wr` | reference-derived |
| <a id="keys-ed421e1092eb"></a>[返回条件行](#ath-2fddd60b2e2af2) | `m:wf_work_op/atomic`、`m:wf_work_op/cluster_bar`、`m:wf_work_op/commit`、`m:wf_work_op/elect`、`m:wf_work_op/fence`、`m:wf_work_op/grid_bar`、`m:wf_work_op/mbar_arrive`、`m:wf_work_op/mbar_init`、`m:wf_work_op/mbar_wait`、`m:wf_work_op/mma`、`m:wf_work_op/named_bar`、`m:wf_work_op/reduce`、`m:wf_work_op/setmaxnreg`、`m:wf_work_op/sfu`、`m:wf_work_op/smem_cp`、`m:wf_work_op/smem_ld`、`m:wf_work_op/smem_st`、`m:wf_work_op/tma_load`、`m:wf_work_op/tmem_ld`、`m:wf_work_op/tmem_st`、`m:wf_work_op/vec_math` | reference-derived |
| <a id="keys-0107c6cbfa64"></a>[返回条件行](#ath-a7f14a727aa548) | `t:arithmetic_intensity` | reference-derived |
| <a id="keys-be33b0a06754"></a>[返回条件行](#ath-2c51425c181dfc) | `t:async_exec` | reference-derived |
| <a id="keys-5a65e48c25b1"></a>[返回条件行](#ath-ca2eedfd814595) | `t:avoid_divergence` | reference-derived |
| <a id="keys-43527e2ca405"></a>[返回条件行](#ath-0f2076dca4642f) | `t:bank_conflict` | reference-derived |
| <a id="keys-6a5066f841e1"></a>[返回条件行](#ath-e739ae0bb61eea) | `t:cache_residency` | reference-derived |
| <a id="keys-6a3349a7b2fd"></a>[返回条件行](#ath-91015f32b88fb8) | `t:coalescing` | reference-derived |
| <a id="keys-f2c07e8bbcce"></a>[返回条件行](#ath-e8ab24bcec5851) | `t:fusion` | reference-derived |
| <a id="keys-b305348f943b"></a>[返回条件行](#ath-3913adf4284257) | `t:ilp` | reference-derived |
| <a id="keys-e4446675dbe4"></a>[返回条件行](#ath-c519cb0629a09c) | `t:load_balance` | reference-derived |
| <a id="keys-31351483800b"></a>[返回条件行](#ath-d95ce14605205f) | `t:mixed_precision` | reference-derived |
| <a id="keys-6579d3627802"></a>[返回条件行](#ath-b022c5ec516873) | `t:mlp` | reference-derived |
| <a id="keys-375147ee6f8a"></a>[返回条件行](#ath-438523c915d944) | `t:occupancy` | reference-derived |
| <a id="keys-0f01a467a473"></a>[返回条件行](#ath-a1d6349adb950f) | `t:packed_math` | reference-derived |
| <a id="keys-0d9bd108e5ad"></a>[返回条件行](#ath-8a2ca2fd9bdb08) | `t:persistent` | reference-derived |
| <a id="keys-191559015260"></a>[返回条件行](#ath-d7f9f9b9b9d717) | `t:prefetch` | reference-derived |
| <a id="keys-b777441ef207"></a>[返回条件行](#ath-014e544312c8f7) | `t:recompute` | reference-derived |
| <a id="keys-24670dff8f85"></a>[返回条件行](#ath-0fd145bb75eb90) | `t:reduce_sync` | reference-derived |
| <a id="keys-adb142fe2fc0"></a>[返回条件行](#ath-b762e1d8999b87) | `t:reg_blocking` | reference-derived |
| <a id="keys-4ab152aa9157"></a>[返回条件行](#ath-059648a105556a) | `t:software_pipeline` | reference-derived |
| <a id="keys-ce949ef61201"></a>[返回条件行](#ath-f5bbbe1f0c701d) | `t:specialized_units` | reference-derived |
| <a id="keys-a3c2f78c640f"></a>[返回条件行](#ath-a9b2ce40e02267) | `t:tiling` | reference-derived |
| <a id="keys-d68c931c7ddd"></a>[返回条件行](#ath-f75f0eac55cf1d) | `t:vectorize` | reference-derived |
| <a id="keys-ceec37b3698b"></a>[返回条件行](#ath-9e6e6dda25596c) | `t:warp_specialization` | reference-derived |
| <a id="keys-9bade0a24a89"></a>[返回条件行](#ath-33565ab218ad53) | `t:wave_quantization` | reference-derived |

</details>

<a id="source-c-tiling"></a>

## 两次 __syncthreads 与 T 倍减少读量各依赖什么？

H=W=K=64、CTA 方形输出 tile=16，朴素每输出逐 K 从全局读 A 和 B，一共 524288 个元素；每 CTA 每 K tile 各读一个 16×16 的 A、B，共 32768 个，另有 4096 个输出写。两个同步分别防止消费未装齐的数据、下一块覆盖仍在消费的数据。此处算源码显式读取；缓存、边界及双缓冲会影响实际 DRAM 和同步协议。

[cuda-performance-fundamentals.md L103–119](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/cuda-performance-fundamentals.md?plain=1#L103-L119)

<a id="source-h-merged-fence-measure"></a>

## 初学 CUDA 示例的 15→110 GB/s 是否能作为 B300 上 coalescing 的预期收益？

这行藏在 GEMM 旧章 L96 关闭围栏的尾部，前面 1D block 的代码表明线程如何铺到列。旧章自述综合约 70 篇社区文章，给 15→110 GB/s 和 300→约 2000 GFLOP/s，却没有本行对应卡、独立原报告、测量窗口或来源授权。两个比值约 7.33 和 6.67，止于旧二手线索；确定的 lane 地址计算见同页的按 lane 计数或向量拷贝页。 [按 lane 与 block 重新算地址](vector-copy-tail.md#source-c-sector)

[gemm-optimization-guide.md L1–5](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L1-L5) · [gemm-optimization-guide.md L85–96](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L85-L96)

<a id="warp-role-reg-budget"></a>

## 每线程平均寄存器预算能否直接给每个 warpgroup？

旧 384 threads/CTA、1 CTA/SM、65,536 个 32-bit 寄存器的纸面例子，平均预算是 65,536/384≈170.67 个/线程。按 producer 与 consumer 的真实线程数分别乘其寄存器数并求和，再核分配粒度、动态增减许可和实际占用；平均数不能直接指定所有角色。 [旧章原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/register-pressure-warp-occupancy.md?plain=1#L288-L303)

<a id="application-scale"></a>

## 并行比例相同时，为什么两种加速上界不同？

固定工作量下 Amdahl 加速为 1/[(1−P)+P/N]；P=0.9、N=10 得约 5.26，N 趋于无穷也只到 10。若同一比例是扩规模作业中的并行份额，Gustafson 的 N−(1−P)(N−1) 给 9.1。必须先说清固定工作量还是固定运行时间。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L1-L21)

<a id="application-copy-and-allocation"></a>

## 传输、分配与 NUMA 怎样进入端到端模型？

多次往返时保留中间数据在 GPU，比较原 CPU 执行节省与跨总线复制加同步代价。旧表对 PCIe Gen3/4/5 x16 给约 16/32/64 GB/s，GPU 互联给 50–900 GB/s 的跨度：使用时需设备、代际、方向及单向/双向口径，并用本部署链路验证。批量传输可摊销固定费用，pinned host memory 能配合异步 DMA；原泛化的 2–3× 没有同窗不能移植。预分配/内存池、stream-ordered 生命周期与多 socket 的 NUMA/PCIe 亲和同时影响 wall。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L22-L61)

<a id="application-library"></a>

## 选择已有库时先比哪一种输出合同？

BLAS 处理矩阵代数，DNN 处理卷积/归一化，FFT、Sparse 和 scan/reduce/sort 各有自身形状和读写语义。GEMM 可定制 epilogue 时要核 alpha/beta、输出类型和已有输入 C，不能仅看矩阵大小。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L62-L74)

<a id="application-operator-patterns"></a>

## 怎样区分 tiling、分级归约和融合的收益？

一个 CTA 对一个输出 tile，先合并装入 shared，再复用数据后写输出；原操作不需要的 global 往返才是理论节省。归约依次在每线程、warp shuffle、shared 跨 warp、全 grid 原子或多 pass 合并。融合省 launch 或中间写回，却可能增加寄存器、shared 与依赖；以相同最终输出、精度和时间窗复核。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L75-L110)

<a id="application-deploy"></a>

## 上线时哪些验证依赖实际目标与异步错误？

用数值参考核完整输出及容差，FP16/BF16、FMA、归约次序会影响舍入。launch 后的提交错误和之后才暴露的设备错误应分别读取。发布原目标的 cubin 并保留合适虚拟架构 PTX，可为后续 JIT 留路径；并非任意跨架构 PTX/驱动组合都能工作。计算模式决定进程共享/独占能力，需部署侧真实配置信息。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-application-optimization.md?plain=1#L111-L142)

<a id="simt-coordinates"></a>

## 线程、warp、CTA 与 grid 的索引能否直接当作性能？

CUDA 线性线程可取 blockIdx.x×blockDim.x+threadIdx.x；二维 row/col 分别用 y/x 维。CUDA warp 为 32 lanes，多个 warp 组成 CTA，多个 CTA 组成 launch grid。多维形状本身只是坐标组织，但 x 最快变化，所以改变 blockDim 会改变每 warp 实际地址。AMD wave 宽度要查具体架构/模式，不能把 64 推给所有 AMD。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-execution-model.md?plain=1#L1-L26)

<a id="simt-branches"></a>

## 怎样区分 warp 内分歧、整 warp 选路与 predication？

threadIdx.x%2 将相邻 lane 分到不同路径；(threadIdx.x/32)%2 按整个典型 CUDA warp 选路，仍需核实际 block 与活跃 mask。短分支可被 predication 降低控制开销，但被谓词屏蔽的结果与可合法访问的地址不同，不能声称所有 lane 安全执行两次访存。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-execution-model.md?plain=1#L27-L55)

<a id="simt-occupancy"></a>

## 128、256 个线程是必须的 block 大小吗？

理论 occupancy 是可驻留 warp 数/SM 上限，受寄存器、动态/静态 shared、线程、CTA 限额及分配粒度共同约束。128/256 只是候选；非 32 的整数倍可合法 launch，但末 warp 有空 lane。特定 WGMMA 的 128 线程参与条件属于该指令，不是 Hopper 的通用 block 约束。ILP 与 TLP 可能互换，应核实际 occupancy API、grid 与相同输出的时间。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-execution-model.md?plain=1#L56-L84)

<a id="simt-latency"></a>

## “800 cycles 除以 32 等于 25 个 warp”是否成立？

按 Little 定律，所需在途工作=延迟×目标发射率，但单位必须相同。若 800 cycles × 1 条 warp 指令/cycle，则需 800 条在途 warp 指令；只有发射率按 lane 操作计量且每条都覆盖 32 个有效 lane 时，才能用 32 做相应的单位变换。每 warp 能维持几条独立指令、scoreboard 及有效 warp 数均需另证。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-execution-model.md?plain=1#L85-L97)

<a id="simt-concurrency"></a>

## 不同 stream 的 kernel 何时能重叠？

同一 stream 内有顺序，不同 stream 在无依赖且资源允许时可重叠。legacy 默认 stream 与 per-thread 默认 stream 的隐式同步规则不同，不能一概判断。上下文、硬件资源与调度也会限制并发。多个 context 可能有切换/时间片代价；用同一上下文的独立 streams 时仍应从时间线核实。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-execution-model.md?plain=1#L98-L118)

<a id="instruction-arithmetic"></a>

## 更换数学函数、FMA 或整数除法时，怎样保住数值合同？

float x×3.14 和 x×3.14f 的字面量精度不同；先核生成代码。fast sin/cos/exp/log/pow/rsqrt 可能交换精度、特殊值或舍入；某些消费卡 FP64 峰值仅约 FP32 的 1/32 或 1/64，不能推广到其他卡。FMA 单次舍入、计 2 FLOP，不表示所有代码自动快两倍。无符号除以 2^k 可右移、取模可掩码，带符号负数需比较截断/算术右移规则。常数除法可能由编译器展开，动态除数需在同目标 SASS 核是否真的昂贵。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-instruction-optimization.md?plain=1#L1-L47)

<a id="instruction-control"></a>

## 何时不能用乘零去掉分支？

把分支改为 flag×expensive_compute(x)，未选路径仍会算；其副作用、非法地址、NaN×0 都可能破坏结果。仅在成本、异常值与写回合同允许时才适合，按 warp 排输入也能减少分歧。对 4 次 dot 循环可展开减少回边和提供 ILP；过度展开会加长活区、增寄存器和指令缓存压力。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-instruction-optimization.md?plain=1#L48-L86)

<a id="instruction-dtype"></a>

## float4、FP16/BF16 和 FP32 累加分别改变什么？

4 个 FP32 连续值可用对齐到 16 B 的向量访问；有尾部时需掩码或标量余项，两端的 layout 和长度都要匹配。输入压为 FP16/BF16 可减小流量并改变可用算术路径，仍可保留 FP32 累加，最后输出转换和溢出/舍入条件单列。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-instruction-optimization.md?plain=1#L87-L109)

<a id="instruction-attribution"></a>

## 算术强度怎样同单卡带宽和峰值比较？

AI=有效 FLOP/实际约定的字节，转折点=同卡同精度峰值 FLOP/s ÷ 带宽 B/s。AI 低于该值只说明理想模型是带宽受限；需同窗采集 DRAM/L2/warp 活动和实际执行指令才能归因。旧表的 occupancy >50% 或 SM 活动接近 100% 是调研经验，不是可以跳过正确性与独立 wall 的门禁。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-instruction-optimization.md?plain=1#L110-L145)

<a id="legacy-gemm-scope"></a>

## 如何阅读社区 GEMM 的优化阶梯？

旧文把不同实现相对 cuBLAS 的结果串作技术路线，含 A6000 FP32、其他卡 Tensor Core 等不同对象。缺每次具体库算法、时钟、布局、warmup/计时与允许再发布的原报告，不能用这些数补某张卡的测量表。可独立复算的工作与流量以及各项改动见后续条件。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L1-L29)

<a id="legacy-gemm-flops"></a>

## 朴素 NN GEMM 的工作和 warp 地址怎样核？

C=A×B 对 M×N×K 约计 2MNK FLOP；计时秒和同精度基线决定 TFLOP/s 及百分比。逐输出元素的点积重复读 A/B，固定 k 时让相邻 lane 沿 B 的连续列读取，C 输出也沿连续列写。原教材用 4092² 形状、若干卡的理论峰值和社区跑分作为线索；同一代码在改变布局/对齐、转置或库默认 TF32 后数值和分母都会变，缺原报告不引用旧倍数。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L30-L99)

<a id="legacy-gemm-shared"></a>

## tile 能使显式的 A/B 读多少次？

对输出 tile BM×BN 和一段 BK，A/B 有 BM×BK、BK×BN 个元素，乘加 2×BM×BN×BK 次，故暂忽略 C/scale 时 AI≈2BM BN/[b(BM+BN)]（b 为每元素字节）。64³、16×16 目标示例的朴素全局元素读 524,288，按 CTA 复用为 32,768，另写 4,096 个 C。边缘 tile、缓存和实际 DRAM 要另测。两道屏障分别保护装入后消费与下一轮复用。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L100-L137)

<a id="legacy-gemm-register"></a>

## 每线程生成 TM×TN 个输出时资源怎样增长？

线程将一段 A 的 TM 项与 B 的 TN 项作外积，可积累 TM×TN 个输出。增 TM/TN 提高每次加载的再用次数，也线性/乘积增加操作数和 accumulator 活区。warp tile 决定 lane 间分工，CTA tile 决定数据共享；分开计算每 warp 寄存器、shared 双缓冲、block 中线程和尾波，核 ptxas 资源与真实吞吐。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L138-L198)

<a id="legacy-gemm-vector-pipeline"></a>

## float4、shared padding 与双缓冲的收益会互相抵消吗？

对齐两端的 16 B 地址与长度可用 float4 合并读写，余数仍需处理；列向 shared 的 bank 映射可能由 padding 或 swizzle 改善，但 padding 行距又会破坏下一行的 16 B 对齐。双缓冲把下一块装入与本轮 MMA 重叠，必须在覆盖同一 stage 前等 consumer 完成；prefetch、异步指令、增加 stage 都以寄存器/SMEM 和 prologue/drain 成本为代价。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L199-L309)

<a id="legacy-gemm-matrix-core"></a>

## WMMA/MMA 的 tile、类型和写回合同怎样对齐？

先选目标支持的输入、累加器和 M/N/K atom，再确定 lane fragment 的实际布局。WMMA 接口使用 warp 参与，内联 mma.sync 需精确寄存器组和类型，不能把任意矩阵指针当作合法 fragment。以 FP16 输入/FP32 累加时，基线 cuBLAS 必须选择同样数学模式，尾部不足 tile 的元素须安全 predication/padding；原文的多个版本排行不是共同工况。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L310-L376)

<a id="legacy-gemm-split"></a>

## 何时用 split-K 或 Stream-K？

9 个等时 CTA 在四个可用槽需要 3 波，槽利用率 9/12；它与矩阵边缘填满几何 tile 的有效输出比例是两件事。当 M/N 网格不足时 split-K 将 K 段并行，增加 partial 工作区、原子或第二次归约；Stream-K 则按累积 K 工作量分配和协调边缘 tile。GEMV 的 M=1 常受权重流量限制，向量访问、多独立装载或双流水需等同精度/边界输入复测。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L377-L441)

<a id="legacy-gemm-choice"></a>

## 怎样选 BM/BN/BK 和比较库实现？

算法用途先定精度、布局、常规/skinny shape 和 epilogue。较大的 BM/BN 提高复用，过大的 tile 可能让网格、寄存器或 shared 限制主导；BK 增加一轮 stage 内 K 工作与容量，不应凭 tile 总元素判并行度。不同 cuBLAS autotune、GPU/时钟功率、边界与精度可能改变赢家；社区跨平台对照只保留有限来源与原比较口径，代码或单个峰值不构成固定保证。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L442-L527)

<a id="legacy-gemm-refs"></a>

## 哪些原资料只作检索定位？

第三方链接和基准名作为回查线索，具体结果要回实际原卡/运行。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L528-L537)

<a id="operator-cases-index"></a>

## 这个算子清单怎样使用？

旧汇编按 reduce、softmax、归一化、转置、elementwise 和其他算子分类；它的目录及文章来源不是独立运行。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L1-L21)

<a id="operator-cases-reduce"></a>

## reduce 的同形状比较需对齐哪些阶段？

先每线程顺序累加，再用有效 mask 做 warp shuffle/规约；跨 warp 用少量 shared、barrier 后合并，跨 CTA 用多 pass 或定义明确的原子。交错取数、非合并访存、bank 冲突、循环展开和 thread coarsening 各是一种改动。尾部 N 不是 2 的幂时以恒等元或谓词处理。V100 等社区表的各次 GB/s/累计加速缺原报告，不作当前卡保证。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L22-L113)

<a id="operator-cases-softmax"></a>

## safe softmax 的必要数据和 tile 边界是什么？

逐行先求 m=max(x)，再求 l=sum(exp(x−m))，归一结果为 exp(x−m)/l。大 N 分块时移动到同一最大值后合并局部分母；小 N 可由一 warp 处理一行，别的行宽需多 warp/CTA 或分段。float4 读写依赖真实地址与尾长，不能只由 N 的数值推 16 B 对齐。旧 A100 阶段时长属于社区对照，不能视作更改某条指令的独立增益。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L114-L169)

<a id="operator-cases-normalization"></a>

## Welford、LayerNorm 和 RMSNorm 的状态可以互换吗？

两个 Welford 样本组计数 n_a,n_b、均值 m_a,m_b，合并 m=m_a+(m_b−m_a)n_b/(n_a+n_b)，平方差和再加 (m_b−m_a)² n_a n_b/(n_a+n_b)。LayerNorm 需要均值和方差，RMSNorm 用二阶矩、eps 和可选 weight，无均值相减。小行可在 warp 内完成，较大行用 block 共享或多阶段；输入精度和 FP32 中间量分别验证。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L170-L216)

<a id="operator-cases-transpose"></a>

## 转置以每线程、shared 中转还是地址 swizzle 实现？

把行连续读入 tile，在 shared 中转后尽量连续写目标。若按列访问 float[32][32]，32-bank 模型会冲突；padding 为 33 或可逆的 XOR 置换改变 bank 映射，读取方必须用同一布局。线程内 4×4 重排可用寄存器完成局部转置，但跨线程和最终写回仍要核地址。社区转置的有效带宽、硬件参数与 NCU 百分比分母不同。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L217-L266)

<a id="operator-cases-elementwise"></a>

## 怎样判断省一次读写是否值得增加计算？

float4 做 16 B 向量访问需要对齐并处理尾部。融合 elementwise/RoPE 可省中间张量；将查表 sin/cos 改为即时计算，会改变指令量和误差。半精度、近似指数/激活应与相同参考及容差比较，并覆盖溢出、下溢和特殊值；选 GPU event 窗与实际物理流量区分有效 GB/s。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L267-L316)

<a id="operator-cases-others"></a>

## 哪些算子适用不同的计量分子？

Embedding/EmbeddingBag 是按索引 gather 后可能做 bag 规约，读量受重复 ID 与 cache 影响；radix sort 的位数、pass 数和额外工作区改变流量；GEMV 读权重并做行点积；卷积隐式 GEMM 需区别 fprop/dgrad/wgrad；scan 需给 inclusive/exclusive 和块间前缀。整数缩窄、除法和取余要保留溢出与符号规则。用相同输出、有效输入/输出字节及同窗耗时比较，不能跨算子照搬速度倍数。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L317-L404)

<a id="operator-cases-refs"></a>

## 手册后的外部链接是否提供独立运行？

旧资料列相关章节与原社区文章。访问与复用按其独立来源和许可。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L405-L423)

<a id="arch-case-27404708eeef"></a>

### Tensor Core、SM 或 HBM 百分比低时应补哪项测量？

用相同 kernel 的耗时、指令数与字节数计算 FLOP/s、GB/s、算术强度，对照该卡该精度峰值和有效带宽。旧章以 Tensor Core<70%、SM<60% 与 B200 约 8 TB/s 作为排查起点；低百分比也可能是小 grid、依赖、重放或低频。先从实际 warp 地址核合并访问，保留有效线程、对齐和尾部，再决定换 tile、流水或缓存策略。只以占用率不能下结论。 若 TC 活跃率和 DRAM 吞吐都低，需要查 eligible/issued warps、grid 与总周期；“compute-bound”只有模型/计数器能证，不由两个低百分比推出。

[旧章 compute-bound L5–38](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/patterns/compute-bound.md?plain=1#L5-L38) · [旧章 low-sm-utilization L5–33](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/patterns/low-sm-utilization.md?plain=1#L5-L33) · [旧章 memory-bound L5–41](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/patterns/memory-bound.md?plain=1#L5-L41) · [旧章 cuda-gemm-optimization-ladder L3–37](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/cuda-gemm-optimization-ladder.md?plain=1#L3-L37)

<a id="arch-case-2d160ba34b6e"></a>

### 940→1476 TFLOP/s 能把全部收益归给 CLC 吗？

旧例的绝对比为 1476/940≈1.57；“62% of peak”“98% of cuBLAS”分母不同。另一阶梯给 62%、70%、80%、86%、98%，同时改变 stages、warp 分工、2SM 与 persistent。单独归因要固定其余开关。128×256×64 BF16 的 A、B 每级 16+32=48 KiB；3 级需 144 KiB，5 级需 240 KiB，后者超过旧例 228 KiB，在加入 epilogue、barrier 前已不合。695→940 的绝对比为 1.35，不等于每种内核的流水收益。

[旧章 pipeline-stalls L5–47](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/patterns/pipeline-stalls.md?plain=1#L5-L47) · [旧章 persistent-kernels L174–196](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/persistent-kernels.md?plain=1#L174-L196) · [旧章 pipeline-stages L5–130](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/pipeline-stages.md?plain=1#L5-L130) · [固定源码 fp16_gemm_0.py L67](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_0.py#L67-L75)

<a id="arch-case-70ee2873b514"></a>

### 寄存器压力、spill 与不足一波怎样区分？

查 ptxas -v 的 registers、spill store/load 字节，结合实际运行 local memory traffic 与 eligible warps。-maxrregcount 降低上限可改善驻留，也会溢出、增加重算或减少 ILP；应同时扫描吞吐和正确性。尾波看输出 tile 数、可同时驻留 CTA 数和每 tile 的 K 工作。小 grid 即使每线程寄存器少也可能有空闲 SM。 旧 NVFP4 GEMV 举 32 对 45 registers/thread，是否同时改变 spill、指令数与驻留需逐模块比较。

[旧章 register-pressure L5–38](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/patterns/register-pressure.md?plain=1#L5-L38) · [旧章 tail-effect L5–35](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/patterns/tail-effect.md?plain=1#L5-L35) · [旧章 register-budgeting L5–47](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/register-budgeting.md?plain=1#L5-L47) · [旧章 vectorized-loads L145–181](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/vectorized-loads.md?plain=1#L145-L181)

<a id="arch-case-25219dc572bb"></a>

### 向量宽度和 .ca/.cg 如何分别影响 NVFP4 GEMV？

每个 u32 承载 8 个 nibble，一次 128-bit 连续访问覆盖 32 个 4-bit 值，需地址/尾部满足宽读。把重复向量或 scale 留在合适 cache 层，让一次性权重避免挤占复用数据；.ca/.cg 是缓存提示而不是内存序。换加载宽度、解包和寄存器上限可能一起改变指令数。旧例 443→27 μs 约 16.4×，缺逐项消融不能把全部收益归给缓存策略。

[旧章 cache-policy L5–37](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/cache-policy.md?plain=1#L5-L37) · [旧章 vectorized-loads L3–288](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/vectorized-loads.md?plain=1#L3-L288)

<a id="arch-case-3ac3fabcb853"></a>

### 增加 pipeline stage 前，先量哪个延迟？

producer 取得空槽并预期正确字节，consumer 等当前 full phase；用对的空/满 barrier 保护环绕重用。等 steady state 时可用 (S−1)·T_compute 粗估可遮蔽延迟，若每轮所需字节长期超过可供带宽，增加 stage 无法提高稳态带宽。填充、排空、并发 CTA 与 cache hit 改变模型。旧示例有 3–4 级 Hopper 和 5 级 Modular，是相应布局/工作集的选择。 旧 Modular 五级环约 85% 的分母是该作者的 cuBLAS 对照；它没有给出任意 B200 上五级总能容纳的结论。

[旧章 pipeline-stages L134–196](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/pipeline-stages.md?plain=1#L134-L196) · [旧章 software-pipeline-depth-optimization L5–102](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/software-pipeline-depth-optimization.md?plain=1#L5-L102) · [旧章 mbarrier-software-pipeline L10–33](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/hands-on/mbarrier-software-pipeline.md?plain=1#L10-L33) · [固定源码 fp16_gemm_0.py L67](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_0.py#L67-L75)

<a id="arch-case-931ec08e7fe6"></a>

### H100 模型算出 25 级，为何不能作为实际配置？

给定 FP16 128×256×64，A/B 共 49152 B；按 3.35×10¹² B/s 均分 132 个 SM 得约 25.38 GB/s，49152 B≈1.94 μs，在 1.6 GHz 约 3099 cycles。每块 8 条 64×256×16 WGMMA；采用作者假设 16 cycles/条则工作 128 cycles。用原 2960 算 ceil(2960/128)+1=25，改用前述单位为 26。25×48 KiB=1200 KiB 已超一块可用共享内存，且带宽时间不是一次 miss 的独立响应延迟。4–7 级属作者经验，须按真实每 CTA 容量和 carveout 剔除非法项。

[旧章 software-pipeline-depth-optimization L114–174](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/software-pipeline-depth-optimization.md?plain=1#L114-L174) · [固定源码 fp16_gemm_0.py L67](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_0.py#L67-L75)

<a id="arch-case-9eb9be69ef08"></a>

### 4、5、7 级的实测拐点怎样选？

令每 CTA shared=S×(A+B+其他每级数据)+固定区，按 shared、寄存器、线程、barrier、cluster 上限取可驻留块数的最紧约束。先用 can_implement/launch 属性过滤，再测相同输入的 stage 数，记录停顿、实际带宽、吞吐、电钟。原例列大 tile FP16 4–5、小 tile 6–7、FP8 5–8、attention KV 3–5/Q 1–2、norm 2–3；只说明应测的候选，深一级不能抵偿不可实现的容量。

[旧章 software-pipeline-depth-optimization L186–412](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/software-pipeline-depth-optimization.md?plain=1#L186-L412)

<a id="arch-case-f2564fc2ace4"></a>

### H100 的 19.5 TB/s 与 3.35 TB/s 能相除推 kernel 速度吗？

旧表把寄存器约 19.5 TB/s 标为每 SM，shared/L1 约 33 TB/s、L2 约 12 TB/s、HBM 3.35 TB/s 则用了其他层次的口径；路径、并发数、读写与单位先统一。旧 H100 配置写 132 SM、每 SM 256 KiB RF、50 MB L2、80 GB HBM3；A100 例按拓扑画出的 128 个可能 SM 与实际启用的 108 个区分。图中寄存器 1 cycle、shared 5、L2 数十、HBM 数百是旧描述，不能作为本机实测。

[旧章 gpu-architecture-deep-dive L3–79](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/gpu-architecture-deep-dive.md?plain=1#L3-L79)

<a id="arch-case-d750250ad528"></a>

### 要填满某层带宽至少需要多少在途字节？

Little 定律给 bytes_in_flight≈带宽(B/s)×该路径平均延迟(s)，芯片值换算每 SM 需说明并行分配。旧文给 H100 约 32 KiB/SM、H200/B200 约 64 KiB；其向量例 2×4 B×256×8=16 KiB。增加每线程独立请求或向量宽度可提高并行，但受队列、寄存器、对齐和 warp 合并限制。旧文对 V100/A100/H100/H200/B200 列向量化 1–2%、5–6%、12–13%、21–25%、18–23%，缺同一次可比 workload。constant 空间的总容量与每 SM 的 constant cache 大小要分别看；同一 warp 读同地址才可广播。

[旧章 gpu-architecture-deep-dive L83–144](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/gpu-architecture-deep-dive.md?plain=1#L83-L144)

<a id="arch-case-ce6c7c3868dd"></a>

### warp 活着、eligible 与 issue 三种状态怎样区别？

以 32 lane 的 warp 为单位，只有等待数据和依赖已解除的 warp 才有资格发射，局部调度器再按该周期资源选 warp。分支使不同 mask 的路径先后执行或被 predication，代价按实际路径长度；“最坏慢 50%”不是通用上界。SASS 中 R/W 依赖槽及 wait mask 用于长延迟，固定 stall 限短依赖；不能从编码的延迟直接推出执行报告中的 stall 周期。

[旧章 gpu-architecture-deep-dive L152–257](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/gpu-architecture-deep-dive.md?plain=1#L152-L257)

<a id="arch-case-bd6d8d20638e"></a>

### 两个 stream 的 kernel 会不会并行驻留？

需要无依赖且有可用 threads、寄存器、shared、barrier 及匹配的 cluster 空间，发起并不保证并行。调度策略的“largest space”是原作者条件性描述；并发 kernel 的尾部、资源碎片与任务大小都影响实际重叠。缩短启动开销可选 batching、CUDA graph 或融合；各自要复核正确性与独立调度边界。用同一时间轴核主机 API、GPU 开始/结束和独占/并发的设备时长。

[旧章 gpu-architecture-deep-dive L265–359](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/gpu-architecture-deep-dive.md?plain=1#L265-L359)

<a id="decide-historic"></a>

## 更换输入会怎样改变旧例的计算

按原例的操作数重算结果或更新顺序。源片段没有计时器时，只能验证计算关系。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-3de6275cd65a"></a><code>llm-inference-kernel-optimization · FP8 Quantization Strategy</code> | <code>赋型/赋值 scale ← absmax(X) / 448；赋型/赋值 X_quantized ← clamp(round(X / scale), -448, 448)</code> |
| <a id="decision-49b2aef25ae5"></a><code>low-precision-accumulation-strategies · 4.1 Scale Factor Granularity</code> | <code>赋型/赋值 quantization ← round(x / scale)；赋型/赋值 quantization ← q * scale</code> |
| <a id="decision-1fda3e3ca3f3"></a><code>nvfp4-gemv · Per-K Specialization</code> | <code>调用或更新 acc += (float)a_vals.x * (float)b_vals.x * sa * sb;；调用或更新 acc += (float)a_vals.y * (float)b_vals.y * sa * sb;</code> <br> <code>调用或更新 c&#91;row&#93; = __float2half(acc * sf_a_global * sf_b_global);</code> |
| <a id="decision-e3a12f648abe"></a><code>tma-gather-sparse-decode · E8M0 Scale Conversion</code> | <code>声明值/类型 __nv_bfloat162 scale = __nv_cvt_e8m0x2_to_bf162raw(e8m0_scale);</code> |
| <a id="decision-bf0256a1df82"></a><code>vectorized-loads · Complete NVFP4 GEMV Example</code> | <code>声明值/类型 float acc = 0.0f;</code> |
| <a id="decision-22852c3ba003"></a><code>wgmma-to-tcgen05 · Step 1: Replace Accumulator Storage</code> | <code>声明值/类型 float acc&#91;4&#93;&#91;32&#93;;</code> |

固定源码示例。[llm-inference-kernel-optimization.md L141-L142](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/llm-inference-kernel-optimization.md?plain=1#L141-L142) · [nvfp4-gemv.md L124-L127](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/kernel-opt/kernels/nvfp4-gemv.md?plain=1#L124-L127)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-fad0c86ef616"></a><code>blackwell-cutedsl-sm100 · 5.3 Participant Determination</code> | <code>声明值/类型 IsParticipant is_participant = { (warp_category == WarpCategory::MMA), (warp_category == WarpCategory::Sched) &amp;&amp; is_first_cta_in_cluster, (warp_category == WarpCategory::MainloopLoad), (warp_category == WarpCategory::EpilogueLoad) &amp;&amp; is_epi_load_needed, (warp_category == WarpCategory::Epilogue) };</code> |
| <a id="decision-ef2ac322ae34"></a><code>cute-cutlass-blackwell-tensor-core-programming · 4.2 Complete Kernel Assembly</code> | <code>关联类型 using GemmKernel = cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape, CollectiveMainloop, CollectiveEpilogue, Scheduler&gt;;</code> |
| <a id="decision-3acbba88aa60"></a><code>cutlass-3x-architecture · Assembling a 3.x GEMM Kernel</code> | <code>关联类型 using Gemm = cutlass::gemm::device::GemmUniversalAdapter&lt;GemmKernel&gt;;</code> |
| <a id="decision-852b32dfabda"></a><code>cutlass-tile-scheduling · GroupScheduler</code> | <code>关联类型 using Gemm = cutlass::gemm::device::GemmUniversalAdapter&lt; cutlass::gemm::kernel::GemmUniversal&lt; GroupProblemShape, CollectiveMainloop, CollectiveEpilogue, cutlass::gemm::GroupScheduler &gt;&gt;;</code> |
| <a id="decision-76d5a5f6ee48"></a><code>cutlass-tile-scheduling · PersistentScheduler (Default)</code> | <code>关联类型 using Gemm = cutlass::gemm::device::GemmUniversalAdapter&lt; cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape, CollectiveMainloop, CollectiveEpilogue, cutlass::gemm::PersistentScheduler &gt;&gt;;</code> |
| <a id="decision-29cd8c30ef0a"></a><code>cutlass-tile-scheduling · StreamKScheduler</code> | <code>关联类型 using Gemm = cutlass::gemm::device::GemmUniversalAdapter&lt; cutlass::gemm::kernel::GemmUniversal&lt; ProblemShape, CollectiveMainloop, CollectiveEpilogue, cutlass::gemm::StreamKScheduler &gt;&gt;;</code> |
| <a id="decision-333b3c741d5a"></a><code>epilogue-fusion · CUTLASS Epilogue Patterns</code> | <code>关联类型 using CollectiveEpilogue = cutlass::epilogue::collective::Sm100EpilogueTmaWarpSpecialized&lt; cutlass::gemm::TagToStrideC_t&lt;cutlass::layout::RowMajor&gt;, cutlass::gemm::TagToStrideC_t&lt;cutlass::layout::RowMajor&gt;, EpilogueOp, cutlass::gemm::EpilogueDefault &gt;;</code> |
| <a id="decision-cecaf6c4cd5b"></a><code>grouped-gemm · CUTLASS Grouped GEMM on SM100</code> | <code>关联类型 using GemmKernel = cutlass::gemm::kernel::GemmGrouped&lt; cutlass::gemm::GemmShape&lt;128, 256, 128&gt;, cutlass::arch::Sm100, cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::layout::RowMajor, cutlass::layout::ColumnMajor &gt;;</code> <br> <code>关联类型 using Schedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmNvf4Sm100;</code> |
| <a id="decision-2ed6d379ceee"></a><code>nvfp4-gemm · CUTLASS SM100 Schedule</code> | <code>关联类型 using Kernel = cutlass::gemm::device::GemmUniversal&lt; ElementA, cutlass::layout::RowMajor, ElementB, cutlass::layout::ColumnMajor, ElementC, cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm100, TileShape, ClusterShape, Schedule &gt;;</code> <br> <code>关联类型 using Schedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecialized1SmNvf4Sm100;</code> |
| <a id="decision-b2c91a712bd4"></a><code>quack-gemm-epilogue · 2. SM90 Hopper GEMM (`GemmSm90`)</code> | <code>调用 self.pingpong_barrier_sync(warp_group_idx, stage='mma')；调用 self.pingpong_barrier_arrive(1 - warp_group_idx, stage='mma')</code> |
| <a id="decision-96377c3a9b72"></a><code>sm120-tma-warp-spec-pitfalls · fix</code> | <code>赋型/赋值 num_row_tiles ← cute.ceil_div(padded_M, _TMA_ROW_TILE)</code> |
| <a id="decision-8cd877991d9b"></a><code>tile-scheduling · CUTLASS Tile Schedulers</code> | <code>关联类型 using Scheduler_Default = cutlass::gemm::PersistentTileSchedulerSm100;</code> <br> <code>关联类型 using Scheduler_Grouped = cutlass::gemm::GroupedTileSchedulerSm100;</code> <br> <code>关联类型 using Scheduler_StreamK = cutlass::gemm::StreamKSchedulerSm100;</code> |
| <a id="decision-11cfc13dcad8"></a><code>wgmma-to-tcgen05 · CUTLASS Migration</code> | <code>关联类型 using GemmBlackwell = cutlass::gemm::device::GemmUniversal&lt; cutlass::arch::Sm100, cutlass::gemm::collective::KernelScheduleSm100CpAsyncWarpSpecialized &gt;;</code> <br> <code>关联类型 using GemmHopper = cutlass::gemm::device::GemmUniversal&lt; cutlass::arch::Sm90, cutlass::gemm::collective::KernelScheduleSm90CpAsyncWarpSpecialized &gt;;</code> |

固定源码示例。[sm120-tma-warp-spec-pitfalls.md L129](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-tma-warp-spec-pitfalls.md?plain=1#L129) · [grouped-gemm.md L66-L67](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/grouped-gemm.md?plain=1#L66-L67)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-491ca559801c"></a><code>cutlass-quantization-block-scaled · 2.4 Scale Factor MMA (TiledMMA_SF)</code> | <code>调用或更新 cute::gemm(tiled_mma.with(tiled_mma.accumulate_, tCtSFA(_,_,k_block), tCtSFB_mma(_,_,k_block)), tCrA(_,_,k_block,read_stage), tCrB(_,_,k_block,read_stage), accumulators);</code> |
| <a id="decision-01ecb64ec43a"></a><code>cutlass-tile-scheduling · How to Enable</code> | <code>调用或更新 gemm.run(stream, nullptr, true);</code> |

固定源码示例。[cutlass-quantization-block-scaled.md L141-L147](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-quantization-block-scaled.md?plain=1#L141-L147) · [cutlass-tile-scheduling.md L310](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-tile-scheduling.md?plain=1#L310)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-3ade01c3772c"></a><code>cutlass-gemm-optimization · Mainloop Implementation</code> | <code>调用或更新 gemm(tCsA, tCsB, tCrC);</code> |
| <a id="decision-0ccb60544a49"></a><code>cutlass-gemm-optimization · Math Partitioning (Computation)</code> | <code>调用或更新 gemm(tCsA, tCsB, tCrC);</code> |
| <a id="decision-d244e349bf46"></a><code>flash-attention-hopper · Pattern: TMA + WGMMA-based FMHA</code> | <code>赋型/赋值 m_new ← cute.max(s, axis=1)；赋型/赋值 p ← cute.exp2((s - m_new) * log2e)</code> |
| <a id="decision-8c10bf79ae10"></a><code>gated-delta-net · Delta Rule Mechanism</code> | <code>赋型/赋值 S_new ← beta * S + alpha * (delta&#91;:, None&#93; @ k&#91;None, :&#93;)</code> |
| <a id="decision-2320a0a32967"></a><code>gemm-optimization-guide · 6.1 Core Idea of Double Buffering</code> | <code>调用或更新 mma(frag_a&#91;1&#93;, frag_b&#91;1&#93;, c);</code> |
| <a id="decision-536d5e3c838c"></a><code>hierarchical-reduction-memory-bound · 6.1 Online Softmax</code> | <code>赋型/赋值 max_final ← max(max_a, max_b)；赋型/赋值 sum_final ← sum_a * exp(max_a - max_final) + sum_b * exp(max_b - max_final)</code> |
| <a id="decision-e59c1c3dffc3"></a><code>quack-reduction-kernels · 3.2 Backward</code> | <code>调用或更新 # reduction</code> |

固定源码示例。[gemm-optimization-guide.md L282-L283](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gemm-optimization-guide.md?plain=1#L282-L283) · [gated-delta-net.md L52-L55](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/gated-delta-net.md?plain=1#L52-L55)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-975c1b682040"></a><code>block-scaled-mma · Mode: MXF8/MXF4/NVF4 Block-Scaled Matrix Multiplication</code> | <code>赋型/赋值 acc ← cute.gemm(tiled_mma, data_smem, scale_smem, acc)</code> |
| <a id="decision-213bce0346e8"></a><code>epilogue-fusion · TMEM-to-Register Epilogue Path</code> | <code>调用或更新 acc *= scale;；调用或更新 acc += bias&#91;tile_n * TILE_N + c&#93;;；调用或更新 acc = fmaxf(acc, 0.0f);</code> |
| <a id="decision-8b6565353610"></a><code>flash-attention-hopper · Pattern: TMA + WGMMA-based FMHA</code> | <code>赋型/赋值 acc ← cute.gemm(pv_mma, p_smem, v_smem, acc)</code> <br> <code>赋型/赋值 s ← cute.gemm(qk_mma, q_smem, k_smem)</code> |
| <a id="decision-f4a533761bd6"></a><code>nvfp4-gemm · 128-Byte TMA Alignment</code> | <code>编译要求 static_assert((K / 16) % 128 == 0, "Scale array must align to 128 bytes");</code> |
| <a id="decision-b1ef5e84c1ba"></a><code>tcgen05-mma-tmem · Pattern: Tensor Memory (TMEM) Accumulator</code> | <code>赋型/赋值 acc ← cute.make_fragment_like(tiled_mma.accumulator())；调用 cute.clear(acc)</code> |

固定源码示例。[block-scaled-mma.md L21-L22](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/block-scaled-mma.md?plain=1#L21-L22) · [tcgen05-mma-tmem.md L16-L18](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/hands-on/tcgen05-mma-tmem.md?plain=1#L16-L18)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-3cb152e68773"></a><code>cutlass-cute-fundamentals · Partitioning with TiledMMA</code> | <code>调用或更新 cute::gemm(mma, tCsA, tCsB, tCrC);</code> |
| <a id="decision-43ef8900663e"></a><code>cutlass-fmha-mla · CausalMask Trip Count Optimization</code> | <code>声明值/类型 int max_blocks_q = ceil_div((blk_coord_m + 1) * tile_M, tile_N);；返回 return min(max_blocks_k, max_blocks_q);</code> <br> <code>返回 return min(trip_count, ceil_div(tile_M, tile_N));</code> |
| <a id="decision-41cc4cf159eb"></a><code>grouped-gemm · Persistent Kernel)</code> | <code>声明值/类型 int eff_m = min(BLOCK_M, M_e - info.tile_m_start);</code> |

固定源码示例。[grouped-gemm.md L138-L139](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/grouped-gemm.md?plain=1#L138-L139) · [cutlass-cute-fundamentals.md L293](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L293)
