# 存储、搬运与缓存参数

[返回主题](memory.md#memory-system) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## smem_bandwidth：按原下标读曲线

| 确切原字段 | 返回下标 → 原值 | 单位、来源与测量轴 | 回查一个实见点 |
| --- | --- | --- | --- |
| <a id="v-b55f55d67fcf"></a>`smem_bandwidth.conflict_penalty.curve` | 0→62.6，1→62.3，2→32.0，3→16.0 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/smem_bandwidth.conflict_penalty.curve[0]` · `q:arch/smem_bandwidth.conflict_penalty.curve` + 表内方括号下标 |
| <a id="v-464f9c64f5fa"></a>`smem_bandwidth.ldmatrix.by_shape.curve` | 0→123.8，1→242.6，2→255.7，3→255.6 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/smem_bandwidth.ldmatrix.by_shape.curve[0]` · `q:arch/smem_bandwidth.ldmatrix.by_shape.curve` + 表内方括号下标 |
| <a id="v-2716b4b9ac91"></a>`smem_bandwidth.ldmatrix.warp_scaling.curve` | 0→65.0，1→130.0，2→250.0，3→256.3，4→255.6 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/smem_bandwidth.ldmatrix.warp_scaling.curve[0]` · `q:arch/smem_bandwidth.ldmatrix.warp_scaling.curve` + 表内方括号下标 |
| <a id="v-72a9a90dbf0d"></a>`smem_bandwidth.peak_by_access_width.by_width` | 0→62.6，1→128.3，2→173.7 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/smem_bandwidth.peak_by_access_width.by_width[0]` · `q:arch/smem_bandwidth.peak_by_access_width.by_width` + 表内方括号下标 |
| <a id="v-404e1626e8d5"></a>`smem_bandwidth.store.peak_Bpcyc_per_sm.by_width` | 0→32.0，1→108.6 | 原单位 B/cyc/SM · unknown | `get q:arch/smem_bandwidth.store.peak_Bpcyc_per_sm.by_width[0]` · `q:arch/smem_bandwidth.store.peak_Bpcyc_per_sm.by_width` + 表内方括号下标 |
| <a id="v-2df0bb516ba2"></a>`smem_bandwidth.warp_scaling.curve` | 0→11.1，1→22.1，2→44.3，3→52.5，4→62.8 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/smem_bandwidth.warp_scaling.curve[0]` · `q:arch/smem_bandwidth.warp_scaling.curve` + 表内方括号下标 |

## smem_read_ceiling：按原下标读曲线

单位、来源与测量轴：原单位 B/cyc/SM · unknown。

| 确切原字段 | 返回下标 → 原值 | 回查一个实见点 |
| --- | --- | --- |
| <a id="v-44ec4a42cf9c"></a>`smem_read_ceiling.curve.items` | 0→8.0，1→30.3，2→32.0，3→115.6，4→124.7，5→127.9 | `get q:arch/smem_read_ceiling.curve.items[0]` · `q:arch/smem_read_ceiling.curve.items` + 表内方括号下标 |
| <a id="v-3bb7e777fc04"></a>`smem_read_ceiling.curve.items` | 6→124.0，7→127.8，8→128.0，9→127.9 | `get q:arch/smem_read_ceiling.curve.items[6]` · `q:arch/smem_read_ceiling.curve.items` + 表内方括号下标 |
| <a id="v-3aa0d63e527c"></a>`smem_read_ceiling.ldmatrix_same_ceiling.curve.items` | 0→9.7，1→33.8，2→127.9，3→122.2，4→127.9，5→127.9 | `get q:arch/smem_read_ceiling.ldmatrix_same_ceiling.curve.items[0]` · `q:arch/smem_read_ceiling.ldmatrix_same_ceiling.curve.items` + 表内方括号下标 |

## tmem_access_model：按原下标读曲线

| 确切原字段 | 返回下标 → 原值 | 单位、来源与测量轴 | 回查一个实见点 |
| --- | --- | --- | --- |
| <a id="v-e7055c7a9b7e"></a>`tmem_access_model.exclusive_sm_figures_not_usable.isolated_read_Bpcyc_per_sm.curve` | 0→89.2，1→554.9，2→1013.1，3→1613.7 | 原单位 B/cyc/SM · unknown | `get q:arch/tmem_access_model.exclusive_sm_figures_not_usable.isolated_read_Bpcyc_per_sm.curve[0]` · `q:arch/tmem_access_model.exclusive_sm_figures_not_usable.isolated_read_Bpcyc_per_sm.curve` + 表内方括号下标 |
| <a id="v-30aadd730276"></a>`tmem_access_model.little_law.curve_with_mma.curve` | 0→45.4，1→88.3，2→174.0，3→272.5 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/tmem_access_model.little_law.curve_with_mma.curve[0]` · `q:arch/tmem_access_model.little_law.curve_with_mma.curve` + 表内方括号下标 |
| <a id="v-fa416cd167ac"></a>`tmem_access_model.little_law.curve_with_neutral_warp.curve` | 0→33.3，1→66.6，2→112.7，3→209.7 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/tmem_access_model.little_law.curve_with_neutral_warp.curve[0]` · `q:arch/tmem_access_model.little_law.curve_with_neutral_warp.curve` + 表内方括号下标 |

## tmem_bandwidth：按原下标读曲线

| 确切原字段 | 返回下标 → 原值 | 单位、来源与测量轴 | 回查一个实见点 |
| --- | --- | --- | --- |
| <a id="v-2f2bacb579c2"></a>`tmem_bandwidth.read.pipe_occupancy_cyc_per_x8.variants` | 0→0.9，1→5.77 | 原单位 cyc/x8 · unknown | `get q:arch/tmem_bandwidth.read.pipe_occupancy_cyc_per_x8.variants[0]` · `q:arch/tmem_bandwidth.read.pipe_occupancy_cyc_per_x8.variants` + 表内方括号下标 |
| <a id="v-fae210cc0a13"></a>`tmem_bandwidth.read.warp_scaling.curve` | 0→283.7，1→562.6，2→1134.8 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/tmem_bandwidth.read.warp_scaling.curve[0]` · `q:arch/tmem_bandwidth.read.warp_scaling.curve` + 表内方括号下标 |

## memory_system 的参数与测量口径

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-4361279649bb"></a>`get q:arch/memory_system.hbm.total_bw_tb_per_s` | 6.92 TB/s measured |
| <a id="v-b84ce62ace0b"></a>`get q:arch/memory_system.hbm.total_capacity_gb` | 288 GB measured |
| <a id="v-4d8505f19441"></a>`get q:arch/memory_system.l2.partitions` | 4 count reference-derived |
| <a id="v-4ff975cd4d55"></a>`get q:arch/memory_system.l2.total_capacity_mb` | 126.5 MB measured |
| <a id="v-ffdce133c245"></a>`get q:arch/memory_system.nvlink.total_bw_gbps_per_dir` | 956.25 GB/s measured |

## mma_tmem_write_port 的参数与测量口径

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-a1fc5cc8b314"></a>`get q:arch/mma_tmem_write_port.contends_with_tcgen05_st` | false measured | — |

## smem_bandwidth 的参数与测量口径

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-c02ef08a45fc"></a>`get q:arch/smem_bandwidth.bank_limit_scope_correction` | 128 B/cyc 适用于标量 b32 的重放粒度，宽访问需用自己的上限。 measured | — |
| <a id="v-9e30cb329839"></a>`get q:arch/smem_bandwidth.conflict_penalty.closed_form` | 吞吐取指令限额与 bank 带宽除以冲突路数两者的较小值。 measured | gpu=[cc10.3, GPU3, GPU4]，toolkit=[driver=580.105.08, nvcc=13.2.51]，workload=[ILP=8, warp 饱和, NREP=3000, NREP=6000, warp 扫描一致到]，probe=[smem_bw_probe] |
| <a id="v-673db7d68278"></a>`get q:arch/smem_bandwidth.conflict_penalty.deep_conflict_unstable` | 无单标量；unknown | gpu=[GPU3, GPU4]，timing=[min-of-5, ncu] |
| <a id="v-c382fdae9601"></a>`get q:arch/smem_bandwidth.ldmatrix.peak_Bpcyc_per_sm` | 255.7 B/cyc/SM measured | gpu=[cc10.3]，toolkit=[driver=580.105.08, nvcc=13.2.51]，workload=[ILP=8,, NREP=3000]，probe=[smem_bw2_probe] |
| <a id="v-cffa264dc002"></a>`get q:arch/smem_bandwidth.ldmatrix.transpose_is_free` | True measured | gpu=[cc10.3]，toolkit=[driver=580.105.08, nvcc=13.2.51]，workload=[ILP=8,, NREP=3000]，probe=[smem_bw2_probe] |
| <a id="v-04dd564a673c"></a>`get q:arch/smem_bandwidth.store.read_write_asymmetry` | 1.6 x measured | gpu=[cc10.3]，toolkit=[driver=580.105.08, nvcc=13.2.51]，workload=[ILP=8,, NREP=3000]，probe=[smem_bw2_probe] |
| <a id="v-39d565639159"></a>`get q:arch/smem_bandwidth.swizzle_recovery` | 15.6 x measured | gpu=[cc10.3, GPU3, GPU4]，toolkit=[driver=580.105.08, nvcc=13.2.51]，workload=[ILP=8, warp 饱和, NREP=3000, NREP=6000, warp 扫描一致到]，probe=[smem_bw_probe] |

## smem_layout 的参数与测量口径

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-db5dc2c5156e"></a>`get q:arch/smem_layout.bank_geometry` | 共享内存按 32 bank、4 B/bank 编址。 measured | probe=[smem_bw_probe]，dimensions=[32×4] |
| <a id="v-796657fb7fb5"></a>smem_layout.descriptor_swizzle_modes · /value/0 · `get q:arch/smem_layout.descriptor_swizzle_modes` | none/INTER unknown | — |
| <a id="v-656e56328025"></a>smem_layout.descriptor_swizzle_modes · /value/1 · `get q:arch/smem_layout.descriptor_swizzle_modes` | SW32 unknown | — |
| <a id="v-8e7a6f9a03db"></a>smem_layout.descriptor_swizzle_modes · /value/2 · `get q:arch/smem_layout.descriptor_swizzle_modes` | SW64 unknown | — |
| <a id="v-5d9662704006"></a>smem_layout.descriptor_swizzle_modes · /value/3 · `get q:arch/smem_layout.descriptor_swizzle_modes` | SW128 unknown | — |
| <a id="v-5b6520024ebd"></a>`get q:arch/smem_layout.xor_swizzle.perf_consequence` | 此探针的 XOR 布局使吞吐恢复到无冲突对照。 unknown | probe=[smem_bw_probe]，dimensions=[62.4 B] |

## smem_read_ceiling 的参数与测量口径

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-856f0e91a34c"></a>`get q:arch/smem_read_ceiling` | 128.0 B/cyc/SM measured | workload=[warp 独占, warp 1..16, ILP 1..8, NACC 4..64, warp 计时的最大值作分母]，probe=[smem_fp32_probe]，dimensions=[4KB] |
| <a id="v-7c0af944cbd8"></a>`get q:arch/smem_read_ceiling.ldmatrix_same_ceiling` | 128.0 B/cyc/SM measured | workload=[warp 独占, warp 1..16, ILP 1..8, NACC 4..64, warp 计时的最大值作分母]，probe=[smem_fp32_probe]，dimensions=[4KB] |
| <a id="v-395939ef1864"></a>`get q:arch/smem_read_ceiling.ldmatrix_same_ceiling.curve.items[6]` | 128.0 B/cyc/SM unknown | b300kb://q:arch/smem_read_ceiling.ldmatrix_same_ceiling@sources/memory/smem_fp32-b300-2026-08-09.yaml:62 |

## tmem_access_model 的参数与测量口径

原条件与窗口：workload=[warp 对照, ILP 1/2/4/8]，probe=[tmem_bw_probe]

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-8cf2948966ea"></a>`get q:arch/tmem_access_model.little_law.latency_cyc` | 145 cyc measured |
| <a id="v-5f705e811acf"></a>`get q:arch/tmem_access_model.read_write_symmetric` | True measured |
| <a id="v-a1fe02bdacab"></a>`get q:arch/tmem_access_model.regime` | latency_bound measured |

## tmem_bandwidth 的参数与测量口径

原条件与窗口：gpu=[cc10.3]，toolkit=[driver=580.105.08, nvcc=13.2.51]，workload=[ILP=4, NREP=3000]，probe=[tmem_bw_probe]，dimensions=[32x32, 1024 B]

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-24440555c419"></a>`get q:arch/tmem_bandwidth.read.coactive_with_mma` | 177.5 B/cyc/SM unknown |
| <a id="v-4827bc6cc159"></a>`get q:arch/tmem_bandwidth.read.isolated_Bpcyc_per_sm` | 1134.8 B/cyc/SM measured |
| <a id="v-ae88a746ffb2"></a>`get q:arch/tmem_bandwidth.read.pipe_occupancy_cyc_per_x8` | 5.77 cyc unknown |
| <a id="v-007931ed39b4"></a>`get q:arch/tmem_bandwidth.write.Bpcyc_per_sm_4warp` | 472.2 B/cyc/SM measured |
| <a id="v-24f206a8f65a"></a>`get q:arch/tmem_bandwidth.write.read_write_ratio` | 2.4 x measured |

## tmem_layout 的参数与测量口径

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-4a50bbe264d4"></a>`get q:arch/tmem_layout.accumulator_readout.layout_F.perf_consequence` | layout F 的结果读出只用一半 datapath。 measured | probe=[mma_shape_probe] |
