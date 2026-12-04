# B300 · 怎样从同一实例核对资源上限、拓扑与工具版本？

Moral 的设备属性按原 CSV 列读。CUDA 能力表、occupancy 模型与编译工具的接受条件分别标来源及版本。 [B300 九项规格](../../../hardware/nvidia/B300_hardware_datasheet.md) · [Wiki 入口](../../../README.md)

用共享内存时，Moral 单个 block 默认 49,152 B，opt-in 可达 232,448 B，每个 SM 为 233,472 B。寄存器准入还要看按 warp 分配的取整；138 reg32/thread 的 416 线程案例给出静态记账与准入检查的差别。[实例预算](#reading-reg-smem) · [138 个寄存器的反例](#v-90cbd07dd912) · [数组与纹理字段](#array-limits)

<a id="array-limits"></a>

### 数组与纹理资源上限

<details>
<summary>采集实例或工作负载</summary>

适用范围：Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 34/34 同一研究机报告、原 CSV 与重导入一致；设备级字段 · [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz)

Moral 的 `campaign-1/ncu/00_ldgsts_s2_bif16.ncu-rep`，同名 CSV 第 3 行，列号从 1 计。 表内字段的 CSV 单位行为空。

| NCU 设备字段 | 报告值 | CSV 列 |
| --- | --- | --- |
| <a id="v-dbbaf80da5fc"></a>device__attribute_maximum_surface1d_layered_layers | 2048.00 | 104 |
| <a id="v-6db32b826eed"></a>device__attribute_maximum_surface1d_layered_width | 32768.00 | 105 |
| <a id="v-084dc9599455"></a>device__attribute_maximum_surface1d_width | 32768.00 | 106 |
| <a id="v-d91887e0cb2d"></a>device__attribute_maximum_surface2d_height | 65536.00 | 107 |
| <a id="v-37457c281151"></a>device__attribute_maximum_surface2d_layered_height | 32768.00 | 108 |
| <a id="v-010b03e24638"></a>device__attribute_maximum_surface2d_layered_layers | 2048.00 | 109 |
| <a id="v-1930a10b2ffe"></a>device__attribute_maximum_surface2d_layered_width | 32768.00 | 110 |
| <a id="v-dc0d73d89c57"></a>device__attribute_maximum_surface2d_width | 131072.00 | 111 |
| <a id="v-2731b1448293"></a>device__attribute_maximum_surface3d_depth | 16384.00 | 112 |
| <a id="v-3deabf562392"></a>device__attribute_maximum_surface3d_height | 16384.00 | 113 |
| <a id="v-bcef49fbb655"></a>device__attribute_maximum_surface3d_width | 16384.00 | 114 |
| <a id="v-dea995157c04"></a>device__attribute_maximum_surfacecubemap_layered_layers | 2046.00 | 115 |
| <a id="v-523974ef2f51"></a>device__attribute_maximum_surfacecubemap_layered_width | 32768.00 | 116 |
| <a id="v-f5810d5063b8"></a>device__attribute_maximum_surfacecubemap_width | 32768.00 | 117 |
| <a id="v-15a15ca4137a"></a>device__attribute_maximum_texture1d_layered_layers | 2048.00 | 118 |
| <a id="v-3f57dbfd2d83"></a>device__attribute_maximum_texture1d_layered_width | 32768.00 | 119 |
| <a id="v-555a0b8dd0da"></a>device__attribute_maximum_texture1d_linear_width | 268435456.00 | 120 |
| <a id="v-2507caeb959b"></a>device__attribute_maximum_texture1d_mipmapped_width | 32768.00 | 121 |
| <a id="v-80604bf7febb"></a>device__attribute_maximum_texture1d_width | 131072.00 | 122 |
| <a id="v-b22a2eeacf51"></a>device__attribute_maximum_texture2d_gather_height | 32768.00 | 123 |
| <a id="v-0b2af5d464be"></a>device__attribute_maximum_texture2d_gather_width | 32768.00 | 124 |
| <a id="v-b9522b1afa70"></a>device__attribute_maximum_texture2d_height | 65536.00 | 125 |
| <a id="v-1110a23786fc"></a>device__attribute_maximum_texture2d_layered_height | 32768.00 | 126 |
| <a id="v-d2879cc1b49b"></a>device__attribute_maximum_texture2d_layered_layers | 2048.00 | 127 |
| <a id="v-002c214f5345"></a>device__attribute_maximum_texture2d_layered_width | 32768.00 | 128 |
| <a id="v-b95ed491f750"></a>device__attribute_maximum_texture2d_linear_height | 65000.00 | 129 |
| <a id="v-919a00c627c1"></a>device__attribute_maximum_texture2d_linear_pitch | 2097120.00 | 130 |
| <a id="v-3222b3e45a0b"></a>device__attribute_maximum_texture2d_linear_width | 131072.00 | 131 |
| <a id="v-ab943a353207"></a>device__attribute_maximum_texture2d_mipmapped_height | 32768.00 | 132 |
| <a id="v-40dd4b414651"></a>device__attribute_maximum_texture2d_mipmapped_width | 32768.00 | 133 |
| <a id="v-aa02ce3dc71b"></a>device__attribute_maximum_texture2d_width | 131072.00 | 134 |
| <a id="v-776a25dd4ed5"></a>device__attribute_maximum_texture3d_depth | 16384.00 | 135 |
| <a id="v-810fd7a608ee"></a>device__attribute_maximum_texture3d_depth_alternate | 32768.00 | 136 |
| <a id="v-2ccaa1128f00"></a>device__attribute_maximum_texture3d_height | 16384.00 | 137 |
| <a id="v-45b98a7dd929"></a>device__attribute_maximum_texture3d_height_alternate | 8192.00 | 138 |
| <a id="v-7e8b8e8b300e"></a>device__attribute_maximum_texture3d_width | 16384.00 | 139 |
| <a id="v-3f6aa3d316d7"></a>device__attribute_maximum_texture3d_width_alternate | 8192.00 | 140 |
| <a id="v-5e59d8433f92"></a>device__attribute_maximum_texturecubemap_layered_layers | 2046.00 | 141 |
| <a id="v-6df6f0d31404"></a>device__attribute_maximum_texturecubemap_layered_width | 32768.00 | 142 |
| <a id="v-f8ba9f2674aa"></a>device__attribute_maximum_texturecubemap_width | 32768.00 | 143 |

</details>

<a id="details-execution-limits"></a>

### 执行资源与启动上限 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#execution-limits)

<a id="reading-sm-count"></a>

Blackwell Ultra 系列最多 160 SM。Moral、gpu004 具名设备及 ATH 各报 148。ATH 另报 8 GPC、18,944 CUDA 核。旧档的 20,480 是 160×128 的上限模型。 公开 Moral 返回 74 TPC、4 schedulers/SM。具名机的完整 smid→GPC 映射与 L20D 启用 GPC 未取得。

<a id="reading-reg-smem"></a>

Moral 实验机的默认共享内存 49,152 B/block，opt-in 上限 232,448 B/block，全 SM 233,472 B。每 CTA 预留 1,024 B。CC 10.x 每 SM 与每 block 的寄存器上限各为 65,536 个 32-bit 寄存器。 函数寄存器、静态/动态 SMEM、carveout 与分配粒度共同限制驻留。FlashKDA 的 2/6 CTA/SM 是另一对特定函数的 occupancy API 结果。

<a id="result-sm"></a>

系列最多 160 SM；Moral 和 gpu004 各报 148 SM；ATH 原键报 148 SM、8 GPC 启用 SM 和 GPC。架构规格、原机设备查询；34 个 report 来自同一研究机。8 GPC 是 ATH 自报；外部卡 GPC、私有 L20D 的商品 SKU 对应仍缺；同一实例

[实例资源与函数请求的条件](../../../programming/cuda-cpp/launch-and-data-movement.md#resources) · [设备与模型的适用范围](../../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#occupancy)

**固定测量或模型曲线的逐点值**

| 确切原字段 | 返回下标 → 原值 | 单位、来源与测量轴 | 回查一个实见点 |
| --- | --- | --- | --- |
| <a id="v-0425828a63d4"></a>`clock_model.prologue.kernel_launch_us.variants` | 0→0.97，1→1.89 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/clock_model.prologue.kernel_launch_us.variants[0]` · `q:arch/clock_model.prologue.kernel_launch_us.variants` + 表内方括号下标 |

**固定测量或模型曲线的逐点值**

| 确切原字段 | 返回下标 → 原值 | 单位、来源与测量轴 | 回查一个实见点 |
| --- | --- | --- | --- |
| <a id="v-779ea58edd34"></a>`droop_model.curve.curve` | 0→2.0171，1→1.8927，2→1.8916，3→1.8952，4→1.8978 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/droop_model.curve.curve[0]` · `q:arch/droop_model.curve.curve` + 表内方括号下标 |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-1a7aaa23df36"></a>`get q:arch/clock_model.prologue.kernel_launch_us` | 0.97 us measured | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-114978980df2"></a>`get q:arch/derivations.total_register_per_chip_kb` | 无单标量；unknown |
| <a id="v-de2652c0bc60"></a>`get q:arch/derivations.total_smem_per_chip_kb` | 37888 reference-derived |
| <a id="v-14f1d5905468"></a>`get q:arch/derivations.total_tmem_per_chip_kb` | 37888 reference-derived |

**参数选择**

原条件与窗口：[clock64, cudaEvent, 148 CTA, NREP=8000, cc10.3]

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-415e8c224db7"></a>`get q:arch/droop_model.active_state_ghz` | 1.892 measured |
| <a id="v-13ec4abc5716"></a>`get q:arch/droop_model.curve` | GHz 无单标量；measured；["clock64","cudaEvent","148 CTA","NREP=8000","cc10.3"] |
| <a id="v-7e21b1d95ede"></a>`get q:arch/droop_model.form` | "step_on_tensor_activity" measured |
| <a id="v-b943936a722d"></a>`get q:arch/droop_model.idle_state_ghz` | 2.0171 measured |
| <a id="v-6a9128bd0ee6"></a>`get q:arch/droop_model.transition_unresolved_range` | [0.0, 0.155] measured |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-535a44fd87b1"></a>`get q:arch/identity.die_layout` | "dual-die" measured | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-9ee86c238fcf"></a>`get q:arch/prologue.kernel_launch_us` | us 无单标量；unknown |
| <a id="v-1e9de199fa97"></a>`get q:arch/prologue.mma_cold_latency_cyc` | 733 measured |
| <a id="v-1bcde483e85c"></a>`get q:arch/prologue.tcgen05_launch_overhead_cyc` | 507 measured |
| <a id="v-a2cf41fb635a"></a>`get q:arch/prologue.tma_cold_latency_cyc` | 1550 measured |
| <a id="v-531634bbc37b"></a>`get q:arch/prologue.tmem_alloc_cyc` | 298 measured |

<details>
<summary>条件、模型字段与读数</summary>

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-afd4773f87e3"></a>`get q:code/facts.ArchFacts.lat_l2_cyc` | 293 cyc measured；代码/跨架构表 |
| <a id="v-0f29dc7ee12d"></a>`get q:code/facts._build_b300.capacity%2Eregisters%2Ealloc_unit` | 256 unknown；代码/跨架构表 |
| <a id="v-27b5cbcace32"></a>`get q:code/facts._build_b300.capacity%2Eregisters%2Etotal` | 65536 unknown；代码/跨架构表 |
| <a id="v-6c6ac8bf31b8"></a>`get q:code/facts._build_b300.capacity%2Esmem%2Egranularity_bytes` | 128 unknown；代码/跨架构表 |
| <a id="v-99c2f3ee9440"></a>`get q:code/facts._build_b300.capacity%2Esmem%2Eoptin_max_per_block` | 232448 unknown；代码/跨架构表 |
| <a id="v-136e58a8d51a"></a>`get q:code/facts._build_b300.capacity%2Esmem%2Ereserved_per_block_bytes` | 1024 unknown；代码/跨架构表 |
| <a id="v-e27b77c2c433"></a>`get q:code/facts._build_b300.capacity%2Esmem%2Etotal` | 233472 unknown；代码/跨架构表 |
| <a id="v-dfa417d69502"></a>`get q:code/facts._build_b300.capacity%2Etmem%2Etotal` | 512 unknown；代码/跨架构表 |
| <a id="v-9d2a3cac04d8"></a>`get q:code/facts._build_b300.capacity%2Ewarps%2Emax_blocks_per_sm` | 32 unknown；代码/跨架构表 |
| <a id="v-d9006ee96b04"></a>`get q:code/facts._build_b300.capacity%2Ewarps%2Etotal` | 64 unknown；代码/跨架构表 |
| <a id="v-ff97d9dcb03d"></a>`get q:code/facts._build_b300.cc` | sm_103 measured &#124; 程序/模型引用；代码/跨架构表 |
| <a id="v-357952f07116"></a>`get q:code/facts._build_b300.cluster_nonportable_max` | 16 CTA reference-derived；代码/跨架构表 |
| <a id="v-06463d75b2c8"></a>`get q:code/facts._build_b300.cluster_portable_max` | 8 CTA reference-derived；代码/跨架构表 |
| <a id="v-187df62534a8"></a>`get q:code/facts._build_b300.max_threads_per_sm` | 2048 thread/SM derived；代码/跨架构表 |
| <a id="v-832cceb1b1c3"></a>`get q:code/facts._build_b300.memory_system%2El2%2Epartitions` | 4 unknown；代码/跨架构表 |
| <a id="v-92701559c261"></a>`get q:code/facts._build_b300.memory_system%2El2%2Etotal_capacity_mb` | 126.5 unknown；代码/跨架构表 |
| <a id="v-d119df490ac5"></a>`get q:code/facts._build_b300.memory_system%2Envlink%2Etotal_bw_gbps_per_dir` | 956.25 unknown；代码/跨架构表 |
| <a id="v-accceec3e4d3"></a>`get q:code/facts._build_b300.name` | "B300" measured；代码/跨架构表 |
| <a id="v-29cfcef371aa"></a>`get q:code/facts._build_b300.sm_per_gpc` | [16, 18, 18, 18, 18, 20, 20, 20] SM/GPC measured；代码/跨架构表 |
| <a id="v-9aad3af50154"></a>`get q:code/facts._build_b300.warp_alloc_gran` | 4 warp reference-derived；代码/跨架构表 |

</details>

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-7b20876c1f3e"></a>`get q:code/hwinfo.FP32_FMA_PER_CYC_SM` | 128.0 FMA/cyc/SM reference-derived；代码/跨架构表 | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-4373790c0937"></a>`get q:l2/gpu.pcie%2Ebw_gbps_per_dir` | 57 measured |
| <a id="v-e384d2f51455"></a>`get q:l2/gpu.pcie%2Egen` | 5 measured |
| <a id="v-16ad091d239e"></a>`get q:l2/gpu.pcie%2Elanes` | 16 measured |
| <a id="v-ac9e0cd22220"></a>`get q:l2/gpu.pcie%2Enote` | 该项以 copy engine 的 H2D/D2H 拷贝作为主机 PCIe 路径的间接测量，具体速率须取相同缓冲类型和传输方向。 unknown |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-78b91549abba"></a>`get q:xarch/sm_100/hbm_copy_tb_s` | 7.6 TB/s vendor-spec；代码/跨架构表 | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-937c68b72fad"></a>`get q:xarch/sm_100/hbm_read_tb_s` | 8.0 TB/s vendor-spec；代码/跨架构表 | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-004f18d8ec29"></a>`get q:xarch/sm_103/hbm_copy_tb_s` | 6.59 TB/s measured；代码/跨架构表 | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-be1b3dac08cd"></a>`get q:xarch/sm_103/hbm_read_tb_s` | 6.92 TB/s measured；代码/跨架构表 | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-ea17fa15a273"></a>`get q:xarch/sm_103/name` | "B300 / GB110 (Blackwell Ultra, sm_103)" measured；代码/跨架构表 | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-496208e883b1"></a>`get q:xarch/sm_80/hbm_copy_tb_s` | 1.9 TB/s vendor-spec；代码/跨架构表 | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-0e592bb96872"></a>`get q:xarch/sm_80/hbm_read_tb_s` | 2.0 TB/s vendor-spec；代码/跨架构表 | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-9975a0dfc363"></a>`get q:xarch/sm_89/hbm_copy_tb_s` | 0.82 TB/s vendor-spec；代码/跨架构表 | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-5cca079b1304"></a>`get q:xarch/sm_89/hbm_read_tb_s` | 0.864 TB/s vendor-spec；代码/跨架构表 | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-184fef627a8f"></a>`get q:xarch/sm_90/hbm_copy_tb_s` | 3.2 TB/s vendor-spec；代码/跨架构表 | — |

**参数选择**

| 参数、探针或派生请求 | 量、单位及状态 | 原条件与窗口 | 正式入口 |
| --- | --- | --- | --- |
| <a id="v-f3a8b7a6054d"></a>arch/droop_model.form · /also_measured/superseded/0 | "linear_in_tensor_duty" 旧模型假设 | — | `get q:arch/droop_model.form` |

<details>
<summary>历史规格</summary>

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-6981fcb25093"></a>B300 | Graphics Processing Clusters (GPCs) | Value = 8 | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units · [hardware_specs_b300.md L51](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L51) |
| <a id="v-66f4b892d56b"></a>B300 | Streaming Multiprocessors (SMs) | Value = 160 (consistent with 20,480 CUDA cores at 128 cores/SM) | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units；160 是整系列最高值；Moral 及 gpu004 报 148。 规格或系统对照见 H17。 · [hardware_specs_b300.md L52](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L52) |
| <a id="v-14c5f7f92992"></a>B300 | CUDA Cores | Value = 20,480 | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units；按 160×128 的上限模型；ATH 记录 18944，具体启用卡据设备。 · [hardware_specs_b300.md L53](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L53) |
| <a id="v-7b0a72fad975"></a>B300 | Tensor Cores (5th gen) | Value = 640 | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units · [hardware_specs_b300.md L54](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L54) |
| <a id="v-852d601ecbcd"></a>B300 | RT Cores (4th gen) | Value = 160 | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units · [hardware_specs_b300.md L55](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L55) |
| <a id="v-f4b40c398439"></a>B300 | Texture Units | Value = 640 | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units · [hardware_specs_b300.md L56](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L56) |
| <a id="v-e6853d087ba6"></a>B300 | CUDA Cores per SM | Value = 128 | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units · [hardware_specs_b300.md L57](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L57) |
| <a id="v-d1b6af055687"></a>B300 | Tensor Cores per SM | Value = 4 (5th gen) | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units · [hardware_specs_b300.md L58](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L58) |
| <a id="v-77a1a5b53b94"></a>B300 | RT Cores per SM | Value = 1 | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units · [hardware_specs_b300.md L59](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L59) |
| <a id="v-b967ec65a957"></a>Blackwell Ultra / SM103 | Warp size | Value = 32 threads | Blackwell Ultra Architecture Key Parameters (sm_103) / Execution Units；32 threads per warp · [hardware_specs_b300.md L96](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L96) |
| <a id="v-05dc0d157317"></a>Blackwell Ultra / SM103 | CUDA Cores per SM | Value = 128 | Blackwell Ultra Architecture Key Parameters (sm_103) / Execution Units；Basis for FP32/INT32/element-wise throughput · [hardware_specs_b300.md L97](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L97) |
| <a id="v-7e492b44e468"></a>Blackwell Ultra / SM103 | Tensor Cores per SM | Value = 4 (5th gen, enhanced FP4) | Blackwell Ultra Architecture Key Parameters (sm_103) / Execution Units；Enhanced FP4 throughput vs sm_100 · [hardware_specs_b300.md L98](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L98) |
| <a id="v-d57680954937"></a>Blackwell Ultra / SM103 | RT Cores per SM | Value = 1 (4th gen) | Blackwell Ultra Architecture Key Parameters (sm_103) / Execution Units；Ray tracing acceleration · [hardware_specs_b300.md L99](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L99) |
| <a id="v-808a695e3511"></a>Blackwell Ultra / SM103 | Warp Schedulers per SM | Value = 4 | Blackwell Ultra Architecture Key Parameters (sm_103) / Execution Units；Supports concurrent warp execution · [hardware_specs_b300.md L103](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L103) |
| <a id="v-47b95e6feb2e"></a>B300 | TMA | SM103 (B300 Blackwell Ultra) = Supported | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L116](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L116) |
| <a id="v-30731200ab17"></a>Blackwell Ultra / SM103 | Registers | Size = 256 KB / SM, up to 255 regs/thread；Bandwidth/Latency = Fastest Bandwidth/Latency | Blackwell Ultra Architecture Key Parameters (sm_103) / Memory Hierarchy；High register pressure rapidly reduces occupancy · [hardware_specs_b300.md L124](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L124) |
| <a id="v-3039b2f8a684"></a>Blackwell Ultra / SM103 | Attention | FA / SM103 Path = Dedicated SM103 UMMA fast path | Blackwell Ultra Architecture Key Parameters (sm_103) / Tensor Core / MMA Programming Tips；Leverage TMEM for persistent accumulators · [hardware_specs_b300.md L138](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L138) |

</details>

<details>
<summary>这台设备模型中的组件负责什么</summary>

| 模型内标识 | 组件的技术作用与取证边界 | 正式原键 |
| --- | --- | --- |
| <a id="v-e6affdf8d4fb"></a>`gpu` | 设备模型从 GPC 的执行组织、L2/HBM 的存储路径、互联及功耗管理解释同一 launch。顶层组件列表和数量记录需各自回设备或探针。 | `get n:gpu` |
| <a id="v-c2126f327274"></a>`gpu.cluster_cga` | 同一 cluster 的 CTA 共同驻留后启动，可用 DSMEM、cluster.sync 和 rank。可移植 cluster 上限 8 CTA，ATH 此机的非可移植配置到 16。用目标配置的 occupancy 检查准入。 | `get n:gpu.cluster_cga` |
| <a id="v-5e3c0a080182"></a>`gpu.cluster_cga.dsmem_network` | mapa 将本 CTA 的共享地址映射到同 cluster 的目标 rank。文中 30–50 cycle 的来源是 Hopper，B300 该路径单独计时。 | `get n:gpu.cluster_cga.dsmem_network` |
| <a id="v-19e59ac1177e"></a>`gpu.cluster_launch_control` | 持久 CTA 可尝试取消尚未派发的 CTA 工作并查询结果，再接受下一 tile。一次请求不保证获取成功。 | `get n:gpu.cluster_launch_control` |
| <a id="v-d19ea7192541"></a>`gpu.gigathread_engine` | 全局调度为 grid 分发 CTA；启动与迁移角色来自组件模型，程序指定线程块与集群形状，具体 SM 放置由硬件决定。 | `get n:gpu.gigathread_engine` |
| <a id="v-1918091caf81"></a>`gpu.gpc` | CTA 整体驻同一 SM；cluster 以一个 GPC 为界同时准入。ATH 机报 8 GPC，SM 数落入 16/18/20；满尺寸 cluster 受最小 GPC 限制，空闲 SM 可被碎片化。其 size-16 cluster 所见 smid 跨 2–109，连续编号不足以判断归属。完整 smid→GPC 尚缺。作者 occupancy 模型对 CUDA API 校 17/17。 | `get n:gpu.gpc` |
| <a id="v-2d685e4c514a"></a>`gpu.gpc.tpc` | ATH 每 TPC 模型为双 SM；smid 曾成对出现。知识页把双 CTA 配对描述为同 TPC，GPC 章仍标放置亲和是推测；硬件路由、共享哪侧以及实际增益待同机验证。 | `get n:gpu.gpc.tpc` |
| <a id="v-69b7956822c2"></a>`gpu.gpc.tpc.intra_tpc_network` | 双 SM 操作数共享是 ATH TPC 模型中的路径；物理协议、带宽或周期未由该图测得。 | `get n:gpu.gpc.tpc.intra_tpc_network` |
| <a id="v-4e95000b04e7"></a>`gpu.gpc.tpc.sm` | SM 由四个子分区发射 warp，驻留需要寄存器、共享内存和线程等同时容纳。Moral 的逐 SM 设备字段可对照。 | `get n:gpu.gpc.tpc.sm` |
| <a id="v-a0de4e1dc056"></a>`gpu.gpc.tpc.sm.collector_buffer` | 作者用 fill/use/lastuse/discard 描述 .ws 路径对 B 操作数的复用；该页未确定片上物理位置和容量。 | `get n:gpu.gpc.tpc.sm.collector_buffer` |
| <a id="v-280666f379f2"></a>`gpu.gpc.tpc.sm.decompression_engine` | ATH 汇报 nvCOMP 5.1 九种格式，ANS 数据通路约 747 GB/s。输入压缩和输出解压字节不同；文中实验标识与 B200 论文应分别引用。 | `get n:gpu.gpc.tpc.sm.decompression_engine` |
| <a id="v-b33a05f6b631"></a>`gpu.gpc.tpc.sm.mbarrier_hw` | mbarrier 的到达数、事务字节及 phase/parity 分别参与完成判断；TMA 生产者和等待者必须遵守同一阶段的协议。 | `get n:gpu.gpc.tpc.sm.mbarrier_hw` |
| <a id="v-4d77bb4ed90a"></a>`gpu.gpc.tpc.sm.smem` | 矩阵共享内存描述符以 64 bit 编码基址、步长、布局版本和 swizzle。源示意的 32/64/128 B 模式须回具体类型和编码合同；共享 SRAM 池、每 SM 及每 block 限额分列。 | `get n:gpu.gpc.tpc.sm.smem` |
| <a id="v-bc7b5f8cadca"></a>`gpu.gpc.tpc.sm.subpartition` | 模型把一个 SM 划为四个 issue 子分区，各有 warp 选择和寄存器路径；整 SM 与单调度器的并发和速率口径分开。 | `get n:gpu.gpc.tpc.sm.subpartition` |
| <a id="v-82adf657c87f"></a>`gpu.gpc.tpc.sm.subpartition.fp32_pipe` | FFMA、FADD 和 FMUL 走单精度运算；频率用同一加载窗口的 SM 实钟。 | `get n:gpu.gpc.tpc.sm.subpartition.fp32_pipe` |
| <a id="v-dc15fb79767a"></a>`gpu.gpc.tpc.sm.subpartition.ibuffer` | 作者把指令缓冲挂在子分区。队列或 fetch/decode 宽度须凭另一个参数或实验定量。 | `get n:gpu.gpc.tpc.sm.subpartition.ibuffer` |
| <a id="v-861009f7214c"></a>`gpu.gpc.tpc.sm.subpartition.int_pipe` | 按 opcode 查实际管线。ATH 的特定 IMAD 观察归 fmaheavy，不能用一条早期 INT/FP32 lane 比覆盖整数指令。 | `get n:gpu.gpc.tpc.sm.subpartition.int_pipe` |
| <a id="v-314a235192b8"></a>`gpu.gpc.tpc.sm.subpartition.l0i_cache` | 组件模型将第一级指令缓存及相关预取归子分区；代码工作集与数据缓存分开判断。 | `get n:gpu.gpc.tpc.sm.subpartition.l0i_cache` |
| <a id="v-acba8b02d830"></a>`gpu.gpc.tpc.sm.subpartition.ldst_unit` | global/shared/constant load-store 和 atomic 对应多种后端，字节和事务必须按具体地址空间、缓存和操作分母读。 | `get n:gpu.gpc.tpc.sm.subpartition.ldst_unit` |
| <a id="v-e414731d372b"></a>`gpu.gpc.tpc.sm.subpartition.register_file` | 设备报告 65536 个 32-bit reg/SM；作者 FFMA 三源与 FADD/FMUL 双源均约 107.8 ops/cyc/SM，只能说明该工作负载未见额外读惩罚。物理 bank / 读口数被 collector/reuse 遮蔽。 | `get n:gpu.gpc.tpc.sm.subpartition.register_file` |
| <a id="v-c235ea746ca2"></a>`gpu.gpc.tpc.sm.subpartition.rf_cache` | operand-reuse 行为可作寄存器读压力的候选解释，B300 上独立物理 RF cache 仍待确认。 | `get n:gpu.gpc.tpc.sm.subpartition.rf_cache` |
| <a id="v-554b8511f7af"></a>`gpu.gpc.tpc.sm.subpartition.tensor_core` | idesc 用于选 MMA 形状与数据类型；NVFP4 用 E4M3 block scale、MX 用 E8M0。SS/TS 从不同路径供给 A。旧 UTC/Q/O 简写须经同版反汇编核对。旧独立 TC 时钟说法已由 H-003 更正。 | `get n:gpu.gpc.tpc.sm.subpartition.tensor_core` |
| <a id="v-c031a165170f"></a>`gpu.gpc.tpc.sm.subpartition.uniform_pipe` | warp 内读取一致数值时可出现 uniform datapath；实际选择以编译目标和 SASS 为准。 | `get n:gpu.gpc.tpc.sm.subpartition.uniform_pipe` |
| <a id="v-0b790a0c9557"></a>`gpu.gpc.tpc.sm.subpartition.warp_scheduler` | ready warp 能否 issue 还取决于依赖、执行管线和 barrier 等。stall/yield、读写 barrier index、wait mask、reuse 是来源的编码分类，具体位域和代际须另核。 | `get n:gpu.gpc.tpc.sm.subpartition.warp_scheduler` |
| <a id="v-32ffafc051df"></a>`gpu.gpc.tpc.sm.tma_engine` | TMA 把 tensor map 描述的全局 tile 异步搬至共享内存，可用事务 mbarrier 等待。前史猜测直接进 TMEM 需另证。 | `get n:gpu.gpc.tpc.sm.tma_engine` |
| <a id="v-4c3fde748bce"></a>`gpu.gpc.tpc.sm.tmem` | 作者 TMEM 资源为 512 列、256 KB/SM。tcgen05.ld 的约 6.56 TB/s 与 TC↔TMEM 的内部读写模型 16/8 TB/s 属不同路径。M=128 与另一 layout 的 lane permutation 为模型，地址映射仍待读回。 | `get n:gpu.gpc.tpc.sm.tmem` |
| <a id="v-b3135bda4707"></a>`gpu.gsp` | 组件图把片上微控制器列入调度辅助；B300 的具体职责来自推测，缺独立验证。 | `get n:gpu.gsp` |
| <a id="v-75e6b02d6f1a"></a>`gpu.pmu` | APIs 的功率限制、采样板功耗及 DVFS 下实际 SM 时钟各有采样边界。 | `get n:gpu.pmu` |
| <a id="v-db2df2075658"></a>`gpu.sm_clock_domain` | 整数、FP32、LD/ST 等运行时钟按实际负载求得；不能用设备最大频率替持续时钟。 | `get n:gpu.sm_clock_domain` |
| <a id="v-6a7add61bdd2"></a>`gpu.tc_clock_domain` | H-003 更正：该 ATH 测试 FMA 负载 SM 约 2.028 GHz，MMA 时 SM 约 1.902 GHz，反算有效张量约 1.894 GHz。用同载荷实钟，不能据两种数断言两个独立物理时钟。 | `get n:gpu.tc_clock_domain` |

</details>

<details>
<summary>组件之间传递什么或同步什么</summary>

| 起点 | 关系和全部具名端点 | 正式原键 |
| --- | --- | --- |
| <a id="v-7a160484443d"></a>`gpu.cluster_cga` | 包含 gpu.cluster_cga.dsmem_network。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.cluster_cga~contains~gpu.cluster_cga.dsmem_network` |
| <a id="v-2fcd8a79f35d"></a>`gpu.cluster_launch_control` | 控制 gpu.cluster_cga。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.cluster_launch_control~controls~gpu.cluster_cga` · `get n:gpu.cluster_launch_control~controls~gpu.cluster_cga#1` |
| <a id="v-d4e7e311ae11"></a>`gpu.gigathread_engine` | 控制 gpu.gpc.tpc.sm。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gigathread_engine~controls~gpu.gpc.tpc.sm` |
| <a id="v-e83c5db2fe76"></a>`gpu.gpc.tpc.sm.decompression_engine` | 数据流向 gpu.gpc.tpc.sm.smem、gpu.gpc.tpc.sm.tmem。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.decompression_engine~flows_to~gpu.gpc.tpc.sm.smem` · `get n:gpu.gpc.tpc.sm.decompression_engine~flows_to~gpu.gpc.tpc.sm.tmem` |
| <a id="v-84635445abe7"></a>`gpu.gpc.tpc.sm.mbarrier_hw` | 与对方同步 gpu.gpc.tpc.sm.subpartition.ldst_unit、gpu.gpc.tpc.sm.subpartition.tensor_core、gpu.gpc.tpc.sm.tma_engine。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.mbarrier_hw~synchronizes_with~gpu.gpc.tpc.sm.subpartition.ldst_unit` · `get n:gpu.gpc.tpc.sm.mbarrier_hw~synchronizes_with~gpu.gpc.tpc.sm.subpartition.tensor_core` · `get n:gpu.gpc.tpc.sm.mbarrier_hw~synchronizes_with~gpu.gpc.tpc.sm.tma_engine` |
| <a id="v-accc02c9e38f"></a>`gpu.gpc.tpc.sm.subpartition.ibuffer` | 数据流向 gpu.gpc.tpc.sm.subpartition.warp_scheduler。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.subpartition.ibuffer~flows_to~gpu.gpc.tpc.sm.subpartition.warp_scheduler` |
| <a id="v-6cf7bca843ca"></a>`gpu.gpc.tpc.sm.subpartition.l0i_cache` | 数据流向 gpu.gpc.tpc.sm.subpartition.ibuffer。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.subpartition.l0i_cache~flows_to~gpu.gpc.tpc.sm.subpartition.ibuffer` |
| <a id="v-7a8bf9b489a6"></a>`gpu.gpc.tpc.sm.subpartition.ldst_unit` | 与对方双向连接 gpu.gpc.tpc.sm.smem。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.subpartition.ldst_unit~bidi~gpu.gpc.tpc.sm.smem` |
| <a id="v-15aa91e60cca"></a>`gpu.gpc.tpc.sm.subpartition.ldst_unit` | 读取其描述符 gpu.mmu。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.subpartition.ldst_unit~reads_descriptor_for~gpu.mmu` · `get n:gpu.gpc.tpc.sm.subpartition.ldst_unit~reads_descriptor_for~gpu.mmu#1` |
| <a id="v-f9e12f3504dc"></a>`gpu.gpc.tpc.sm.subpartition.register_file` | 与对方双向连接 fp64_pipe、gpu.gpc.tpc.sm.subpartition.fp32_pipe、gpu.gpc.tpc.sm.subpartition.int_pipe、gpu.gpc.tpc.sm.subpartition.ldst_unit、sfu。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.subpartition.register_file~bidi~fp64_pipe` · `get n:gpu.gpc.tpc.sm.subpartition.register_file~bidi~gpu.gpc.tpc.sm.subpartition.fp32_pipe` · `get n:gpu.gpc.tpc.sm.subpartition.register_file~bidi~gpu.gpc.tpc.sm.subpartition.int_pipe` · `get n:gpu.gpc.tpc.sm.subpartition.register_file~bidi~gpu.gpc.tpc.sm.subpartition.ldst_unit` · `get n:gpu.gpc.tpc.sm.subpartition.register_file~bidi~sfu` |
| <a id="v-b4b57e468fc6"></a>`gpu.gpc.tpc.sm.subpartition.register_file` | 数据流向 gpu.gpc.tpc.sm.subpartition.tensor_core。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.subpartition.register_file~flows_to~gpu.gpc.tpc.sm.subpartition.tensor_core` |
| <a id="v-fac923395d85"></a>`gpu.gpc.tpc.sm.subpartition.tensor_core` | 与对方双向连接 gpu.gpc.tpc.sm.tmem。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.subpartition.tensor_core~bidi~gpu.gpc.tpc.sm.tmem` |
| <a id="v-7a1795a3bb56"></a>`gpu.gpc.tpc.sm.subpartition.tensor_core` | 数据流向 gpu.gpc.tpc.sm.collector_buffer、gpu.gpc.tpc.sm.smem。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.subpartition.tensor_core~flows_to~gpu.gpc.tpc.sm.collector_buffer` · `get n:gpu.gpc.tpc.sm.subpartition.tensor_core~flows_to~gpu.gpc.tpc.sm.smem` |
| <a id="v-034ae158833d"></a>`gpu.gpc.tpc.sm.subpartition` | 将对方作为组件参数 fp64_pipe、l1_constant_cache、sfu。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.subpartition~contains_as_param~fp64_pipe` · `get n:gpu.gpc.tpc.sm.subpartition~contains_as_param~l1_constant_cache` · `get n:gpu.gpc.tpc.sm.subpartition~contains_as_param~sfu` |
| <a id="v-f9b5c69d00bd"></a>`gpu.gpc.tpc.sm.subpartition` | 包含 gpu.gpc.tpc.sm.subpartition.fp32_pipe、gpu.gpc.tpc.sm.subpartition.ibuffer、gpu.gpc.tpc.sm.subpartition.int_pipe、gpu.gpc.tpc.sm.subpartition.l0i_cache、gpu.gpc.tpc.sm.subpartition.ldst_unit、gpu.gpc.tpc.sm.subpartition.register_file、gpu.gpc.tpc.sm.subpartition.rf_cache、gpu.gpc.tpc.sm.subpartition.tensor_core、gpu.gpc.tpc.sm.subpartition.uniform_pipe、gpu.gpc.tpc.sm.subpartition.warp_scheduler。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.subpartition~contains~gpu.gpc.tpc.sm.subpartition.fp32_pipe` · `get n:gpu.gpc.tpc.sm.subpartition~contains~gpu.gpc.tpc.sm.subpartition.ibuffer` · `get n:gpu.gpc.tpc.sm.subpartition~contains~gpu.gpc.tpc.sm.subpartition.int_pipe` · `get n:gpu.gpc.tpc.sm.subpartition~contains~gpu.gpc.tpc.sm.subpartition.l0i_cache` · `get n:gpu.gpc.tpc.sm.subpartition~contains~gpu.gpc.tpc.sm.subpartition.ldst_unit` · `get n:gpu.gpc.tpc.sm.subpartition~contains~gpu.gpc.tpc.sm.subpartition.register_file` · `get n:gpu.gpc.tpc.sm.subpartition~contains~gpu.gpc.tpc.sm.subpartition.rf_cache` · `get n:gpu.gpc.tpc.sm.subpartition~contains~gpu.gpc.tpc.sm.subpartition.tensor_core` · `get n:gpu.gpc.tpc.sm.subpartition~contains~gpu.gpc.tpc.sm.subpartition.uniform_pipe` · `get n:gpu.gpc.tpc.sm.subpartition~contains~gpu.gpc.tpc.sm.subpartition.warp_scheduler` |
| <a id="v-d419da546a4e"></a>`gpu.gpc.tpc.sm.tma_engine` | 数据流向 gpu.cluster_cga、gpu.gpc.tpc.sm.smem、gpu.gpc.tpc.sm.tma_engine、gpu.gpc.tpc.sm.tmem。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.tma_engine~flows_to~gpu.cluster_cga` · `get n:gpu.gpc.tpc.sm.tma_engine~flows_to~gpu.gpc.tpc.sm.smem` · `get n:gpu.gpc.tpc.sm.tma_engine~flows_to~gpu.gpc.tpc.sm.tma_engine` · `get n:gpu.gpc.tpc.sm.tma_engine~flows_to~gpu.gpc.tpc.sm.tmem` |
| <a id="v-8e0ac66805bb"></a>`gpu.gpc.tpc.sm.tma_engine` | 读取其描述符 gpu.l2_cache、gpu.mmu。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm.tma_engine~reads_descriptor_for~gpu.l2_cache` · `get n:gpu.gpc.tpc.sm.tma_engine~reads_descriptor_for~gpu.mmu` · `get n:gpu.gpc.tpc.sm.tma_engine~reads_descriptor_for~gpu.mmu#1` |
| <a id="v-93f29f5468cb"></a>`gpu.gpc.tpc.sm` | 将对方作为组件参数 l1_texture_cache。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm~contains_as_param~l1_texture_cache` |
| <a id="v-15a0fe4fc7a4"></a>`gpu.gpc.tpc.sm` | 包含 gpu.gpc.tpc.sm.collector_buffer、gpu.gpc.tpc.sm.decompression_engine、gpu.gpc.tpc.sm.mbarrier_hw、gpu.gpc.tpc.sm.smem、gpu.gpc.tpc.sm.tma_engine、gpu.gpc.tpc.sm.tmem。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm~contains~gpu.gpc.tpc.sm.collector_buffer` · `get n:gpu.gpc.tpc.sm~contains~gpu.gpc.tpc.sm.decompression_engine` · `get n:gpu.gpc.tpc.sm~contains~gpu.gpc.tpc.sm.mbarrier_hw` · `get n:gpu.gpc.tpc.sm~contains~gpu.gpc.tpc.sm.smem` · `get n:gpu.gpc.tpc.sm~contains~gpu.gpc.tpc.sm.tma_engine` · `get n:gpu.gpc.tpc.sm~contains~gpu.gpc.tpc.sm.tmem` |
| <a id="v-573f70a84a82"></a>`gpu.gpc.tpc.sm` | 包含 gpu.gpc.tpc.sm.subpartition。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm~contains~gpu.gpc.tpc.sm.subpartition` |
| <a id="v-021c84252105"></a>`gpu.gpc.tpc.sm` | 与对方协作 gpu.gpc.tpc.sm。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm~cooperates_with~gpu.gpc.tpc.sm` · `get n:gpu.gpc.tpc.sm~cooperates_with~gpu.gpc.tpc.sm#1` |
| <a id="v-1af7dcf09a87"></a>`gpu.gpc.tpc.sm` | 共享地址空间 gpu.gpc.tpc.sm。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc.sm~shares_address_space_with~gpu.gpc.tpc.sm` · `get n:gpu.gpc.tpc.sm~shares_address_space_with~gpu.gpc.tpc.sm#1` |
| <a id="v-4b6475953551"></a>`gpu.gpc.tpc` | 包含 gpu.gpc.tpc.intra_tpc_network。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc~contains~gpu.gpc.tpc.intra_tpc_network` |
| <a id="v-38a4672e3764"></a>`gpu.gpc.tpc` | 包含 gpu.gpc.tpc.sm。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gpc.tpc~contains~gpu.gpc.tpc.sm` |
| <a id="v-73bdee625f52"></a>`gpu.gsp` | 控制 gpu.cluster_launch_control、gpu.gigathread_engine。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.gsp~controls~gpu.cluster_launch_control` · `get n:gpu.gsp~controls~gpu.gigathread_engine` |
| <a id="v-78738ef5309d"></a>`gpu.pmu` | 控制 gpu.sm_clock_domain、gpu.tc_clock_domain。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.pmu~controls~gpu.sm_clock_domain` · `get n:gpu.pmu~controls~gpu.tc_clock_domain` |
| <a id="v-dc8de463f53f"></a>`gpu` | 将对方作为组件参数 pcie。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu~contains_as_param~pcie` |
| <a id="v-56490bfa3b35"></a>`gpu` | 包含 gpu.cluster_cga、gpu.cluster_launch_control、gpu.gigathread_engine、gpu.gsp、gpu.pmu、gpu.sm_clock_domain、gpu.tc_clock_domain。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu~contains~gpu.cluster_cga` · `get n:gpu~contains~gpu.cluster_launch_control` · `get n:gpu~contains~gpu.gigathread_engine` · `get n:gpu~contains~gpu.gsp` · `get n:gpu~contains~gpu.pmu` · `get n:gpu~contains~gpu.sm_clock_domain` · `get n:gpu~contains~gpu.tc_clock_domain` |
| <a id="v-2905036fc0fe"></a>`gpu` | 包含 gpu.gpc。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu~contains~gpu.gpc` |

</details>

<details>
<summary>元件说明中已经有原证的结论</summary>

| 具名元件 | 原说明的技术结论与限制 | 对应的公开查询入口 |
| --- | --- | --- |
| <a id="v-7a97299c24f2"></a>`gpu` · README.md | 设备模型从 GPC 的执行组织、L2/HBM 的存储路径、互联及功耗管理解释同一 launch。顶层组件列表和数量记录需各自回设备或探针。 | `get p:data/arch/layer2_components/gpu/README.md` |
| <a id="v-653033178cbf"></a>`gpu/cluster_cga` · README.md、knowledge.md | 同一 cluster 的 CTA 共同驻留后启动，可用 DSMEM、cluster.sync 和 rank。可移植 cluster 上限 8 CTA，ATH 此机的非可移植配置到 16。用目标配置的 occupancy 检查准入。 | `get p:data/arch/layer2_components/gpu/cluster_cga/README.md` · `get p:data/arch/layer2_components/gpu/cluster_cga/knowledge.md` |
| <a id="v-2d3db896ca86"></a>`gpu/cluster_cga/dsmem_network` · README.md | mapa 将本 CTA 的共享地址映射到同 cluster 的目标 rank。文中 30–50 cycle 的来源是 Hopper，B300 该路径单独计时。 | `get p:data/arch/layer2_components/gpu/cluster_cga/dsmem_network/README.md` |
| <a id="v-1e11ab1bfe2c"></a>`gpu/cluster_cga` · link.md | 绝大部分关系已拆为实名 component；保留源图层级、端点和对应逐边结论。 | `get p:data/arch/layer2_components/gpu/cluster_cga/link.md` |
| <a id="v-a6ef10027c36"></a>`gpu/cluster_launch_control` · README.md | 持久 CTA 可尝试取消尚未派发的 CTA 工作并查询结果，再接受下一 tile。一次请求不保证获取成功。 | `get p:data/arch/layer2_components/gpu/cluster_launch_control/README.md` |
| <a id="v-3d44e93c2cb9"></a>`gpu/copy_engine` · README.md | DMA 路径承担 host/device 和 peer 拷贝。旧文约 775 GB/s 属特定 P2P 拷贝，选行还需核 CE/SM、方向和载荷。 | `get p:data/arch/layer2_components/gpu/copy_engine/README.md` |
| <a id="v-0312ec81d999"></a>`gpu/gigathread_engine` · README.md | 全局调度为 grid 分发 CTA；启动与迁移角色来自组件模型，程序指定线程块与集群形状，具体 SM 放置由硬件决定。 | `get p:data/arch/layer2_components/gpu/gigathread_engine/README.md` |
| <a id="v-a2638b53c674"></a>`gpu/gpc` · README.md、knowledge.md | CTA 整体驻同一 SM；cluster 以一个 GPC 为界同时准入。ATH 机报 8 GPC，SM 数落入 16/18/20；满尺寸 cluster 受最小 GPC 限制，空闲 SM 可被碎片化。其 size-16 cluster 所见 smid 跨 2–109，连续编号不足以判断归属。完整 smid→GPC 尚缺。作者 occupancy 模型对 CUDA API 校 17/17。 | `get p:data/arch/layer2_components/gpu/gpc/README.md` · `get p:data/arch/layer2_components/gpu/gpc/knowledge.md` |
| <a id="v-e01c5ffca8cb"></a>`gpu/gpc` · link.md | 绝大部分关系已拆为实名 component；保留源图层级、端点和对应逐边结论。 | `get p:data/arch/layer2_components/gpu/gpc/link.md` |
| <a id="v-e9249bc21741"></a>`gpu/gpc/tpc` · README.md、knowledge.md | ATH 每 TPC 模型为双 SM；smid 曾成对出现。知识页把双 CTA 配对描述为同 TPC，GPC 章仍标放置亲和是推测；硬件路由、共享哪侧以及实际增益待同机验证。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/README.md` · `get p:data/arch/layer2_components/gpu/gpc/tpc/knowledge.md` |
| <a id="v-a9876b4ddfe6"></a>`gpu/gpc/tpc/intra_tpc_network` · README.md | 双 SM 操作数共享是 ATH TPC 模型中的路径；物理协议、带宽或周期未由该图测得。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/intra_tpc_network/README.md` |
| <a id="v-499a19486ef2"></a>`gpu/gpc/tpc` · link.md | 绝大部分关系已拆为实名 component；保留源图层级、端点和对应逐边结论。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/link.md` |
| <a id="v-d0fe65082ed8"></a>`gpu/gpc/tpc/sm` · README.md | SM 由四个子分区发射 warp，驻留需要寄存器、共享内存和线程等同时容纳。Moral 的逐 SM 设备字段可对照。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/README.md` |
| <a id="v-d5cb5a22c6c1"></a>`gpu/gpc/tpc/sm/collector_buffer` · README.md | 作者用 fill/use/lastuse/discard 描述 .ws 路径对 B 操作数的复用；该页未确定片上物理位置和容量。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/collector_buffer/README.md` |
| <a id="v-f6a36ad4a3de"></a>`gpu/gpc/tpc/sm/decompression_engine` · README.md | ATH 汇报 nvCOMP 5.1 九种格式，ANS 数据通路约 747 GB/s。输入压缩和输出解压字节不同；文中实验标识与 B200 论文应分别引用。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/decompression_engine/README.md` |
| <a id="v-3f5073c5a82b"></a>`gpu/gpc/tpc/sm` · link.md | 绝大部分关系已拆为实名 component；保留源图层级、端点和对应逐边结论。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/link.md` |
| <a id="v-8c35aa25251b"></a>`gpu/gpc/tpc/sm/mbarrier_hw` · README.md | mbarrier 的到达数、事务字节及 phase/parity 分别参与完成判断；TMA 生产者和等待者必须遵守同一阶段的协议。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/mbarrier_hw/README.md` |
| <a id="v-3a7c72671e3a"></a>`gpu/gpc/tpc/sm/smem` · README.md、knowledge.md | 矩阵共享内存描述符以 64 bit 编码基址、步长、布局版本和 swizzle。源示意的 32/64/128 B 模式须回具体类型和编码合同；共享 SRAM 池、每 SM 及每 block 限额分列。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/smem/README.md` · `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/smem/knowledge.md` |
| <a id="v-66d5ee153d33"></a>`gpu/gpc/tpc/sm/subpartition` · README.md | 模型把一个 SM 划为四个 issue 子分区，各有 warp 选择和寄存器路径；整 SM 与单调度器的并发和速率口径分开。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/README.md` |
| <a id="v-a6d16a018a62"></a>`gpu/gpc/tpc/sm/subpartition/fp32_pipe` · README.md | FFMA、FADD 和 FMUL 走单精度运算；频率用同一加载窗口的 SM 实钟。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/fp32_pipe/README.md` |
| <a id="v-98fe0fe00ffa"></a>`gpu/gpc/tpc/sm/subpartition/ibuffer` · README.md | 作者把指令缓冲挂在子分区。队列或 fetch/decode 宽度须凭另一个参数或实验定量。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/ibuffer/README.md` |
| <a id="v-af163b9d5ddc"></a>`gpu/gpc/tpc/sm/subpartition/int_pipe` · README.md | 按 opcode 查实际管线。ATH 的特定 IMAD 观察归 fmaheavy，不能用一条早期 INT/FP32 lane 比覆盖整数指令。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/int_pipe/README.md` |
| <a id="v-d9a4a6b829fb"></a>`gpu/gpc/tpc/sm/subpartition/l0i_cache` · README.md | 组件模型将第一级指令缓存及相关预取归子分区；代码工作集与数据缓存分开判断。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/l0i_cache/README.md` |
| <a id="v-1d13abbdb55a"></a>`gpu/gpc/tpc/sm/subpartition/ldst_unit` · README.md | global/shared/constant load-store 和 atomic 对应多种后端，字节和事务必须按具体地址空间、缓存和操作分母读。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/ldst_unit/README.md` |
| <a id="v-e34935af4865"></a>`gpu/gpc/tpc/sm/subpartition` · link.md | 绝大部分关系已拆为实名 component；保留源图层级、端点和对应逐边结论。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/link.md` |
| <a id="v-d06d45a78e1f"></a>`gpu/gpc/tpc/sm/subpartition/register_file` · README.md | 设备报告 65536 个 32-bit reg/SM；作者 FFMA 三源与 FADD/FMUL 双源均约 107.8 ops/cyc/SM，只能说明该工作负载未见额外读惩罚。物理 bank / 读口数被 collector/reuse 遮蔽。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/register_file/README.md` |
| <a id="v-5446d4d7160b"></a>`gpu/gpc/tpc/sm/subpartition/rf_cache` · README.md | operand-reuse 行为可作寄存器读压力的候选解释，B300 上独立物理 RF cache 仍待确认。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/rf_cache/README.md` |
| <a id="v-03e0bf5f6155"></a>`gpu/gpc/tpc/sm/subpartition/tensor_core` · README.md、knowledge.md | idesc 用于选 MMA 形状与数据类型；NVFP4 用 E4M3 block scale、MX 用 E8M0。SS/TS 从不同路径供给 A。旧 UTC/Q/O 简写须经同版反汇编核对。旧独立 TC 时钟说法已由 H-003 更正。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/tensor_core/README.md` · `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/tensor_core/knowledge.md` |
| <a id="v-3c1ade4cfcef"></a>`gpu/gpc/tpc/sm/subpartition/uniform_pipe` · README.md | warp 内读取一致数值时可出现 uniform datapath；实际选择以编译目标和 SASS 为准。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/uniform_pipe/README.md` |
| <a id="v-12067b8e14c2"></a>`gpu/gpc/tpc/sm/subpartition/warp_scheduler` · README.md、knowledge.md | ready warp 能否 issue 还取决于依赖、执行管线和 barrier 等。stall/yield、读写 barrier index、wait mask、reuse 是来源的编码分类，具体位域和代际须另核。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/warp_scheduler/README.md` · `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/subpartition/warp_scheduler/knowledge.md` |
| <a id="v-4f370725d989"></a>`gpu/gpc/tpc/sm/tma_engine` · README.md | TMA 把 tensor map 描述的全局 tile 异步搬至共享内存，可用事务 mbarrier 等待。前史猜测直接进 TMEM 需另证。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/tma_engine/README.md` |
| <a id="v-b51cc9c602a5"></a>`gpu/gpc/tpc/sm/tmem` · README.md、knowledge.md | 作者 TMEM 资源为 512 列、256 KB/SM。tcgen05.ld 的约 6.56 TB/s 与 TC↔TMEM 的内部读写模型 16/8 TB/s 属不同路径。M=128 与另一 layout 的 lane permutation 为模型，地址映射仍待读回。 | `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/tmem/README.md` · `get p:data/arch/layer2_components/gpu/gpc/tpc/sm/tmem/knowledge.md` |
| <a id="v-df8195e67674"></a>`gpu/gsp` · README.md | 组件图把片上微控制器列入调度辅助；B300 的具体职责来自推测，缺独立验证。 | `get p:data/arch/layer2_components/gpu/gsp/README.md` |
| <a id="v-3345724a753b"></a>`gpu/hbm_controller` · README.md | HBM 访问经过控制器，具体 channel 地址映射及启用堆栈数在该拓扑中待核。 | `get p:data/arch/layer2_components/gpu/hbm_controller/README.md` |
| <a id="v-23e1480ea20f"></a>`gpu/hbm_controller/hbm_stack` · README.md | ATH 以 287 GB 报告容量，按 7680 bit×3996 MHz×2÷8 推出约 7.67 TB/s，持续读探针约 6.78 TB/s。保留观测、计算与产品额定 7.7 TB/s 三种条件。 | `get p:data/arch/layer2_components/gpu/hbm_controller/hbm_stack/README.md` |
| <a id="v-0737abf4df2a"></a>`gpu/hbm_controller` · link.md | 绝大部分关系已拆为实名 component；保留源图层级、端点和对应逐边结论。 | `get p:data/arch/layer2_components/gpu/hbm_controller/link.md` |
| <a id="v-a47d347e9c85"></a>`gpu/l2_cache` · README.md、knowledge.md | L2 全 GPU 可见。A100/H100 dual 对照与 B300 四分区模型按代际署名；B300 该页把四分区明标暂定。 | `get p:data/arch/layer2_components/gpu/l2_cache/README.md` · `get p:data/arch/layer2_components/gpu/l2_cache/knowledge.md` |
| <a id="v-4c71fe3dba67"></a>`gpu/l2_cache/l2_partition` · README.md | ATH 模型暂列四个 L2 分区、跨区惩罚估计约 150–250 cycle；归属和时钟条件须用探针确认。设备的 slice 数不等同于这四个逻辑分区。 | `get p:data/arch/layer2_components/gpu/l2_cache/l2_partition/README.md` |
| <a id="v-cebc1cb71609"></a>`gpu/l2_cache` · link.md | 绝大部分关系已拆为实名 component；保留源图层级、端点和对应逐边结论。 | `get p:data/arch/layer2_components/gpu/l2_cache/link.md` |
| <a id="v-9286fe4b8950"></a>`gpu/l2_residency_controller` · README.md | access policy window 与 cache policy 可提高数据保留优先级；驻留受并发工作集和设备可用空间约束。 | `get p:data/arch/layer2_components/gpu/l2_residency_controller/README.md` |
| <a id="v-9540e89bdb6a"></a>`gpu` · link.md | 绝大部分关系已拆为实名 component；保留源图层级、端点和对应逐边结论。 | `get p:data/arch/layer2_components/gpu/link.md` |
| <a id="v-0466256616a8"></a>`gpu/mmu` · README.md | 地址转换由 MMU/TLB 模型承担，普通 load 与 TMA 的虚址行为应按各自访问模式量。 | `get p:data/arch/layer2_components/gpu/mmu/README.md` |
| <a id="v-03def97da40b"></a>`gpu/mmu` · link.md | 绝大部分关系已拆为实名 component；保留源图层级、端点和对应逐边结论。 | `get p:data/arch/layer2_components/gpu/mmu/link.md` |
| <a id="v-d6196cde7c05"></a>`gpu/mmu/tlb` · README.md | 普通地址和 TMA 地址均涉及翻译。前代 A100 的 14 组及约 2 GB 线索不直接填入 B300 容量。 | `get p:data/arch/layer2_components/gpu/mmu/tlb/README.md` |
| <a id="v-9671b4124dbc"></a>`gpu/nvlink_controller` · README.md、knowledge.md | 原作者以 18×53.125 推出单向 956.25 GB/s；原厂架构按 18×100 GB/s 双向标称。CE、peer TMA 与 LD/ST 的有效载荷和并发各异，实际吞吐各归相应格。 | `get p:data/arch/layer2_components/gpu/nvlink_controller/README.md` · `get p:data/arch/layer2_components/gpu/nvlink_controller/knowledge.md` |
| <a id="v-5754ddb5250a"></a>`gpu/pmu` · README.md | APIs 的功率限制、采样板功耗及 DVFS 下实际 SM 时钟各有采样边界。 | `get p:data/arch/layer2_components/gpu/pmu/README.md` |
| <a id="v-6d548c57308a"></a>`gpu/sm_clock_domain` · README.md | 整数、FP32、LD/ST 等运行时钟按实际负载求得；不能用设备最大频率替持续时钟。 | `get p:data/arch/layer2_components/gpu/sm_clock_domain/README.md` |
| <a id="v-85addb0d6aa8"></a>`gpu/tc_clock_domain` · README.md | H-003 更正：该 ATH 测试 FMA 负载 SM 约 2.028 GHz，MMA 时 SM 约 1.902 GHz，反算有效张量约 1.894 GHz。用同载荷实钟，不能据两种数断言两个独立物理时钟。 | `get p:data/arch/layer2_components/gpu/tc_clock_domain/README.md` |
| <a id="v-1b3c5149ef08"></a>`gpu/xbar` · README.md | 组件模型用 SM↔L2 的互连解释远近惩罚；四分区和 150–250 cycle 数依原模型/计时核实。 | `get p:data/arch/layer2_components/gpu/xbar/README.md` |

</details>

**原厂架构级上限**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-ae9b46968574"></a>Blackwell Ultra GPU | 2 dies，208B transistors（TSMC 4NP），NV-HBI 带宽 10 TB/s；系列可达 160 SM 和 288 GB，原脚注称启用 SM 和 HBM 容量随 SKU 而异。 dies；billion transistors；TB/s；SM；GB | Blackwell Ultra GPU；原厂架构级上限；#dual-reticle_design_one_gpu；Fig 1 脚注；#nvidia_gpu_chip_summary_comparison / 表 2 | [厂商原列](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/#nvidia_gpu_chip_summary_comparison) |

**原厂架构可用上限**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-866593e127fe"></a>CC 10.3 | warp 32，最多 1024 threads/block；最多 32 blocks、64 warps、2048 threads/SM；标量 FP32:FP64 吞吐比表列 64:1（脚注 2 指 Non-Tensor Core throughputs）。 threads/block；blocks/SM；warps/SM；threads/SM；ratio | CC 10.3；原厂架构可用上限；#compute-capabilities-table-device-and-streaming-multiprocessor-sm-information-per-compute-capability；10.3 列 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-device-and-streaming-multiprocessor-sm-information-per-compute-capability) |

**原厂工具静态模型**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-2815b5cc0250"></a>sm_103 / GB11x | Nsight Compute 2025.4.1 模型给 registers_per_sm=65536、reg_allocation_unit_size=256、reg_allocation_granularity=warp、warps_allocation_granularity=4。 reg32；warp | sm_103 / GB11x；原厂工具静态模型；实际调用 get_gpu_data(10,3)；模型实现见 occ_so；方法见 occup#ncu_occupancy.get_gpu_data | `Nsight Compute 2025.4.1 / extras/python/ncu_occupancy.py` |

**此处离线计算，无真机运行**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-3c21d317accf"></a>sm_103 | 138 regs/thread，416/448 线程的模型 registers/block 分别 59904/64512，模型均分配 0 CTA。将同形状改成 128 regs 时各 1 CTA；138 regs、384 线程也是 1 CTA。 regs/thread；threads；regs/block；CTA/SM | sm_103；此处离线计算，无真机运行；此处 原版本记录 /（6 条）；occup#ncu_occupancy.OccupancyCalculator.get_resource_utilization | `Nsight Compute 2025.4.1 / extras/python/_ncu_occupancy.so` |

**原厂准入算法＋代入推导**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-a3d20f3615ad"></a>CC 10.x；本例代入 10.3 资源 | 每 warp 的寄存器按 256 向上取整。138×32=4416，实际每 warp 算 4608。416/448 线程给 13/14 warp，分配记账分别 59904/64512；硬件准入检查对 warp 数按 4 个子分区向上取整，两者各算 16×4608=73728&gt;65536。该分支会把 CTA 上限置零。 reg32/warp；reg32/CTA | CC 10.x；本例代入 10.3 资源；原厂准入算法＋代入推导；include/cuda_occupancy.h:675–732、1523–1546；cudaOccMaxBlocksPerSMRegsLimit | [厂商原列](https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-13.1.80-archive.tar.xz) |

<details>
<summary>采集实例或工作负载</summary>

Moral 的 `campaign-1/ncu/00_ldgsts_s2_bif16.ncu-rep`，同名 CSV 第 3 行，列号从 1 计。 Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 34/34 同一研究机报告、原 CSV 与重导入一致；设备级字段 [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz)

| NCU 设备字段 | 报告值 | CSV 列 |
| --- | --- | --- |
| <a id="v-b420da50f94c"></a>device__attribute_can_use_host_pointer_for_registered_mem | 1.00 CSV 单位行为空 | 21 |
| <a id="v-27682aaabc0c"></a>device__attribute_cluster_launch | 1.00 CSV 单位行为空 | 27 |
| <a id="v-13ba6d5e4dff"></a>device__attribute_cooperative_launch | 1.00 CSV 单位行为空 | 35 |
| <a id="v-98f488bf3a01"></a>device__attribute_cooperative_multi_device_launch | 1.00 CSV 单位行为空 | 36 |
| <a id="v-9858d8c9b052"></a>device__attribute_host_register_supported | 1.00 CSV 单位行为空 | 69 |
| <a id="v-ebc4cb034791"></a>device__attribute_limits_max_cta_per_sm | 32.00 CSV 单位行为空 | 76 |
| <a id="v-7a7a56132c2c"></a>device__attribute_max_block_dim_x | 1024.00 CSV 单位行为空 | 81 |
| <a id="v-f7728a696d70"></a>device__attribute_max_block_dim_y | 1024.00 CSV 单位行为空 | 82 |
| <a id="v-bf7b849bf860"></a>device__attribute_max_block_dim_z | 64.00 CSV 单位行为空 | 83 |
| <a id="v-c891ae296790"></a>device__attribute_max_blocks_per_multiprocessor | 32.00 CSV 单位行为空 | 84 |
| <a id="v-60373a6281ff"></a>device__attribute_max_grid_dim_x | 2147483647.00 CSV 单位行为空 | 86 |
| <a id="v-506c7a5335f1"></a>device__attribute_max_grid_dim_y | 65535.00 CSV 单位行为空 | 87 |
| <a id="v-1ed69025879d"></a>device__attribute_max_grid_dim_z | 65535.00 CSV 单位行为空 | 88 |
| <a id="v-e483501ddfbb"></a>device__attribute_max_ipc_per_multiprocessor | 4.00 CSV 单位行为空 | 89 |
| <a id="v-b8e12dfac370"></a>device__attribute_max_ipc_per_scheduler | 1.00 CSV 单位行为空 | 90 |
| <a id="v-c82b8ac495ce"></a>device__attribute_max_registers_per_block | 65536.00 CSV 单位行为空 | 94 |
| <a id="v-aa8c833be457"></a>device__attribute_max_registers_per_multiprocessor | 65536.00 CSV 单位行为空 | 95 |
| <a id="v-c112fda27005"></a>device__attribute_max_registers_per_thread | 255.00 CSV 单位行为空 | 96 |
| <a id="v-d7275926abc1"></a>device__attribute_max_shared_memory_per_block | 49152.00 CSV 单位行为空；byte（字段定义） | 97 |
| <a id="v-48ea34f81b32"></a>device__attribute_max_shared_memory_per_block_optin | 232448.00 CSV 单位行为空；byte（字段定义） | 98 |
| <a id="v-1b641e9514fe"></a>device__attribute_max_shared_memory_per_multiprocessor | 233472.00 CSV 单位行为空；byte（字段定义） | 99 |
| <a id="v-27942b237f95"></a>device__attribute_max_threads_per_block | 1024.00 CSV 单位行为空 | 100 |
| <a id="v-cbce76350903"></a>device__attribute_max_threads_per_multiprocessor | 2048.00 CSV 单位行为空 | 101 |
| <a id="v-34e2aedb462e"></a>device__attribute_max_warps_per_multiprocessor | 64.00 CSV 单位行为空 | 102 |
| <a id="v-704adff6419b"></a>device__attribute_max_warps_per_scheduler | 16.00 CSV 单位行为空 | 103 |
| <a id="v-6c18527689ce"></a>device__attribute_multiprocessor_count | 148.00 CSV 单位行为空 | 152 |
| <a id="v-96a24cd4ab90"></a>device__attribute_num_schedulers_per_multiprocessor | 4.00 CSV 单位行为空 | 154 |
| <a id="v-923a6f5ae121"></a>device__attribute_num_tex_per_multiprocessor | 1.00 CSV 单位行为空 | 155 |
| <a id="v-8fcb1f975472"></a>device__attribute_reserved_shared_memory_per_block | 1024.00 CSV 单位行为空；byte（字段定义） | 164 |
| <a id="v-d65d60ccc598"></a>device__attribute_warp_size | 32.00 CSV 单位行为空 | 179 |

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-990fa547707c"></a>ctas_per_sm | 2 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/0/ctas_per_sm` |
| <a id="v-1d9aecb7f3f7"></a>dynamic_smem | 0 byte（字段口径） | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/0/dynamic_smem` · [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/1/dynamic_smem` |
| <a id="v-52afc25f7dad"></a>label | "api" 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/0/label` · [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/1/label` |
| <a id="v-d6f26d4a56e1"></a>name | "cfbi::rows_kernel" 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/0/name` |
| <a id="v-ef17e7c7592d"></a>registers | 128 reg32/thread | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/0/registers` |
| <a id="v-385ebb7593c4"></a>static_smem | 8192 byte（字段口径） | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/0/static_smem` · [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/1/static_smem` |
| <a id="v-6eee13455638"></a>threads | 256 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/0/threads` · [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/1/threads` |
| <a id="v-6c11145390be"></a>ctas_per_sm | 6 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/1/ctas_per_sm` |
| <a id="v-44ba7295cb44"></a>name | "cfbi::ref::rows_kernel" 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/1/name` |
| <a id="v-830d7d17a943"></a>registers | 40 reg32/thread | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/1/registers` |
| <a id="v-dc5c6bb07775"></a>kernel | "cfbi::rows_kernel" 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/carveout/b300/kernel` |
| <a id="v-5ad29c80ceba"></a>label | "measured" 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/carveout/b300/label` |
| <a id="v-fc1fd07b8611"></a>reports | 6 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/carveout/b300/reports` |
| <a id="v-617e9e6c23e2"></a>shared_mem_config_bytes | 65536 byte（字段口径） | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/carveout/b300/shared_mem_config_bytes` |
| <a id="v-6e2b9b96b304"></a>commit | "800250b" 原键计数或标签 | B300 (sm_103a compiler values are static)；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/devices/sm_103a/commit` |
| <a id="v-f8d71579670b"></a>device | "b300" 原键计数或标签 | B300 (sm_103a compiler values are static)；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/devices/sm_103a/device` |
| <a id="v-a4da3a3bdf09"></a>label | "api" 原键计数或标签 | B300 (sm_103a compiler values are static)；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/devices/sm_103a/label` |
| <a id="v-b630b73b703f"></a>registers_per_sm | 65536 regs/SM | B300 (sm_103a compiler values are static)；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/devices/sm_103a/registers_per_sm` |
| <a id="v-96446447c8d1"></a>reserve_per_cta | 1024 byte（字段口径） | B300 (sm_103a compiler values are static)；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/devices/sm_103a/reserve_per_cta` |
| <a id="v-3796860c9fe5"></a>shared_per_sm | 233472 byte（字段口径） | B300 (sm_103a compiler values are static)；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/devices/sm_103a/shared_per_sm` |
| <a id="v-7ab96af54ec9"></a>sm_count | 148 原键计数或标签 | B300 (sm_103a compiler values are static)；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/devices/sm_103a/sm_count` |
| <a id="v-8a34fc2def80"></a>threads_per_sm | 2048 原键计数或标签 | B300 (sm_103a compiler values are static)；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | [作者记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/devices/sm_103a/threads_per_sm` |
| <a id="v-6a9c6a88877b"></a>cc | "10.3" 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | `ea8683469a7a:docs/cfbi-single-launch-table.json#/meta/devices/b300/cc` |
| <a id="v-67e21a682339"></a>gating | true 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | `ea8683469a7a:docs/cfbi-single-launch-table.json#/meta/devices/b300/gating` |
| <a id="v-84afb7fed975"></a>gpu | "NVIDIA B300 SXM6 AC" 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | `ea8683469a7a:docs/cfbi-single-launch-table.json#/meta/devices/b300/gpu` |
| <a id="v-2b509227e9d8"></a>sm_count | 148 原键计数或标签 | B300；kernel 配置见同一 api_instances index；0 为 rows_kernel、1 为 ref::rows_kernel。 | `ea8683469a7a:docs/cfbi-single-launch-table.json#/meta/devices/b300/sm_count` |

</details>

<details>
<summary>历史字段</summary>

适用范围：b300；arch=blackwell-ultra; sm_arch=sm_103; cc=10.3

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-29d2eff9cffd"></a>summary | NVIDIA B300 GPU Hardware Compute Specification Table (Blackwell Ultra) | [b300.json L14](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L14-L14) |
| <a id="v-1f3e9bb6ac5f"></a>gpcs | 8 count | [b300.json L84](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L84-L84) |
| <a id="v-547a72f654a3"></a>sm_count | 160 count | [b300.json L85](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L85-L85) |
| <a id="v-0b9bf21b7dbe"></a>cuda_cores | 20480 count | [b300.json L86](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L86-L86) |
| <a id="v-7224a7175915"></a>tensor_cores | 640 count | [b300.json L87](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L87-L87) |
| <a id="v-5e8480567ba3"></a>rt_cores | 160 count | [b300.json L88](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L88-L88) |
| <a id="v-c453093992af"></a>texture_units | 640 count | [b300.json L89](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L89-L89) |
| <a id="v-0c334948c3bb"></a>cuda_cores_per_sm | 128 /SM | [b300.json L90](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L90-L90) |
| <a id="v-e8fb5e786ed1"></a>tensor_cores_per_sm | 4 /SM | [b300.json L91](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L91-L91) |
| <a id="v-c0200326c01a"></a>rt_cores_per_sm | 1 /SM | [b300.json L92](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L92-L92) |
| <a id="v-7027455a9b0c"></a>usage_notes | utilization = measured throughput / the peak that matches the kernel's dominant compute type. | [b300.json L102](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L102-L102) |
| <a id="v-82219f8862f2"></a>usage_notes | Values are architecture-analysis: verify against cudaDeviceProp or the vendor tool on the deployed GPU before hard-coding launch geometry. | [b300.json L103](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L103-L103) |

</details>

<details>
<summary>ATH 实例与模型</summary>

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="ath-c9f45ce74c5b"></a>README.md | 方法、探针或资料导航；原数字按关联探针键核。 | ATH B300 / sm_103 系列；ATH B300 / sm_103 系列 · 1–9, 10–22, 23–28, 29–33 | `get p:data/knowledge/README.md` |
| <a id="ath-5ba47a8f2437"></a>b300-needs-reprobe.md | 列出前代参数切换到 B300 时待重测的时钟、资源或机制，前代值不作新卡观测。 | ATH B300 / sm_103 系列；ATH B300 / sm_103 系列 · 1–9, 10–14, 15–21, 22–35, 36–48, 49–57, 58–68, 69–77, 78–88 | `get p:data/knowledge/b300-needs-reprobe.md` |
| <a id="ath-f9246f3eac8c"></a>cost-model-hardware-params-schema.md | 成本模型 schema 和字段定义，供参数溯源；该页不构成设备采样。 | ATH B300 / sm_103 系列；ATH B300 / sm_103 系列 · 1–11, 12–15, 16–18, 19–24, 25–31, 32–38, 39–49, 50–58, 59–64, 65–73, 74–84, 85–112, 113–119, 120–127, 128–133, 134–137, 138–142, 143–143, 144–145, 146–156, 157–163, 164–168, 169–178, 179–185, 186–208, 209–214 | `get p:data/knowledge/cost-model-hardware-params-schema.md` |
| <a id="ath-71c1347a6b68"></a>README.md | 原资料为数据或模型使用导航；synthetic 示例是校验工具的构造数据。 | ATH B300 / sm_103 系列；ATH B300 / sm_103 系列 · 1–2, 3–19, 20–31, 32–56, 57–73, 74–84, 85–87, 88–90, 91–93, 94–96, 97–99 | `get p:data/model/datasets/README.md` |
| <a id="ath-0117059e5f16"></a>pipeline_deepening_notes.md | 流水加深设计笔记；量值需回各 probe 或同机工况。 | ATH B300 / sm_103 系列；ATH B300 / sm_103 系列 · 1–4, 5–6, 7–12, 13–30, 31–34, 35–44, 45–51, 52–60, 61–71, 72–74, 75–86, 87–92, 93–106, 107–121, 122–128, 129–131, 132–138, 139–153, 154–162, 163–179, 180–187, 188–194, 195–200, 201–204, 205–208, 209–214, 215–219, 220–222, 223–232, 233–236, 237–243, 244–250, 251–257, 258–259, 260–273, 274–283, 284–298, 299–302 | `get p:docs/pipeline_deepening_notes.md` |
| <a id="ath-0fac0d83526f"></a>stage1_dependency_analysis.md | 工具依赖图和 SSA 分析接口，属实现/方法；不形成板卡测量。 | ATH B300 / sm_103 系列；ATH B300 / sm_103 系列 · 1–11, 12–23, 24–36, 37–63, 64–86, 87–105, 106–110, 111–120, 121–133, 134–141, 142–156, 157–170, 171–191 | `get p:docs/stage1_dependency_analysis.md` |

</details>

**原件的适用条件**

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-fc172cd522cb"></a>2 dies，208B transistors（TSMC 4NP），NV-HBI 带宽 10 TB/s；系列可达 160 SM 和 288 GB，原脚注称启用 SM 和 HBM 容量随 SKU 而异。 | 160 是架构上限。未取得单 GPU 额定 148、实际 148 所属板卡的公开映射，也未取到 GPC 启用数。 | [厂商原列](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/#nvidia_gpu_chip_summary_comparison) #dual-reticle_design_one_gpu；Fig 1 脚注；#nvidia_gpu_chip_summary_comparison / 表 2 |
| <a id="v-e914ba8940a2"></a>warp 32，最多 1024 threads/block；最多 32 blocks、64 warps、2048 threads/SM；标量 FP32:FP64 吞吐比表列 64:1（脚注 2 指 Non-Tensor Core throughputs）。 | 具名 kernel 的 resident blocks、选择的线程数与 SKU 使用率仍须查询或单测。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-device-and-streaming-multiprocessor-sm-information-per-compute-capability) #compute-capabilities-table-device-and-streaming-multiprocessor-sm-information-per-compute-capability；10.3 列 |
| <a id="v-54d79e8244bd"></a>Nsight Compute 2025.4.1 模型给 registers_per_sm=65536、reg_allocation_unit_size=256、reg_allocation_granularity=warp、warps_allocation_granularity=4。 | GB11x 是该模型的家族标签；参数源为离线模型。实际资源错误码未提供。 | `Nsight Compute 2025.4.1 / extras/python/ncu_occupancy.py` 实际调用 get_gpu_data(10,3)；模型实现见 occ_so；方法见 occup#ncu_occupancy.get_gpu_data |
| <a id="v-36a15172810d"></a>138 regs/thread，416/448 线程的模型 registers/block 分别 59904/64512，模型均分配 0 CTA。将同形状改成 128 regs 时各 1 CTA；138 regs、384 线程也是 1 CTA。 | 控制 SMEM 配置 233472 B、申请 SMEM 0 B、1 个 barrier。模型在零占用时列四种 limiter；该结果进一步支持资源门禁假设，不能还原原 launch error。 | `Nsight Compute 2025.4.1 / extras/python/_ncu_occupancy.so` 本轮 r07_a_occupancy.py / 原字段复核（6 条）；occup#ncu_occupancy.OccupancyCalculator.get_resource_utilization |
| <a id="v-90cbd07dd912"></a>每 warp 的寄存器按 256 向上取整。138×32=4416，实际每 warp 算 4608。416/448 线程给 13/14 warp，分配记账分别 59904/64512；硬件准入检查对 warp 数按 4 个子分区向上取整，两者各算 16×4608=73728&gt;65536。该分支会把 CTA 上限置零。 | 这是明确可复算的失败条件。原运行的属性、CUDA 错误码和实测 launch 未重取，仍需证实触发了这一分支。 | [厂商原列](https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-13.1.80-archive.tar.xz) include/cuda_occupancy.h:675–732、1523–1546；cudaOccMaxBlocksPerSMRegsLimit |

<a id="details-identity"></a>

### 芯片与实例身份 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#identity)

<a id="reading-sku-names"></a>

NVIDIA 的 MIG 620 将 B300 列为 GB110、CC 10.3。CUDA 产品表中的 B300 和 GB300 都列在 10.3。HGX、DGX 表示系统，SXM6 AC 是具体产品行。L20D 用作本任务历史检索名。 字段分存产品、原设备名、CC、编译目标和系统。8 卡 HGX 与 NVL72 在规格表有不同的列。

<a id="reading-sku-case"></a>

原案 NCU 五次均报 NVIDIA L20D、CC 10.3。对同驱动及参考驱动的公开支持表作就地核验，公开产品行不足以确定原板的 OEM SKU。 受众限原授权范围。实际报告缺部署方的 OEM 对照；公开 Moral 实例三项均匹配 SXM6 AC。

<a id="result-sku"></a>

GB110；3182/10DE/20E6 是一个 SXM6 AC 支持项 按产品列和 PCI Device/Subsystem Vendor/Subsystem Device。发布支持表。产品身份主行；查具体部署需该部署同批标识

[一次部署的原设备字段](../../../profile/nsight-compute/nvidia-sm103/2025.4.1.0/b300-mxfp4-gemm.md#launch) · [同一公开设备回显](../../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#one-launch)

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-ab7c6908170d"></a>`get q:arch/chip_scale.cuda_core_count` | 18944 measured | — |
| <a id="v-cbe44b254157"></a>`get q:arch/chip_scale.gpc_count` | 8 measured | [B300] |
| <a id="v-db8cdaaea958"></a>`get q:arch/chip_scale.sm_count` | 148 SM measured | — |
| <a id="v-d9251b8b5905"></a>`get q:arch/chip_scale.tdp_w` | 1100 measured | [B300] |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-decdd94ca419"></a>`get q:code/facts._build_b300.chip_scale%2Egpc_count` | 8 unknown；代码/跨架构表 | — |
| <a id="v-5c87def553f8"></a>`get q:code/facts._build_b300.chip_scale%2Esm_count` | 148 unknown；代码/跨架构表 | — |

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-f159475a6a0a"></a>B300 | Form Factor | Value = SXM (revision depends on the deployed HGX/DGX platform) | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Memory Specifications · [hardware_specs_b300.md L42](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L42) |
| <a id="v-ecdf9d061bb0"></a>B300 | Compute Capability | B300 (GB300 / sm_103) = 10.3 (sm_103) | B300 vs B200 Key Differences · [hardware_specs_b300.md L81](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L81) |
| <a id="v-264d58fe1f76"></a>Blackwell Ultra / SM103 | Compute Capability | Value = 10.3 (sm_103) | Blackwell Ultra Architecture Key Parameters (sm_103) / Execution Units；Blackwell Ultra data center / inference-optimized · [hardware_specs_b300.md L95](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L95) |

**历史记录的架构与指令适用范围**

| 具名对象 | 原声明的供应商、架构或产品 | 准入条件 | 来源 |
| --- | --- | --- | --- |
| <a id="v-e4536ff34302"></a>`b300` | nvidia / blackwell-ultra / b300 / sm_103 / 10.3 | — | [b300.json L7](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L7-L7) |

**原厂产品支持表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-34dde89de85d"></a>B300 / Blackwell / GB110 | Compute Capability 10.3；Memory Size 288GB；最多 7 个 MIG 实例。 GB；实例数；CC | B300 / Blackwell / GB110；原厂产品支持表；#supported-gpus；表 Product=B300 | [厂商原列](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/620/supported-gpus.html#supported-gpus) |
| <a id="v-317ec5fd7955"></a>NVIDIA B300；NVIDIA GB300 | 两个产品均被列在 10.3。 CC | NVIDIA B300；NVIDIA GB300；原厂产品支持表；#ieiyg5；Data Center / 10.3 / NVIDIA B300 | [厂商原列](https://developer.nvidia.com/cuda/gpus#ieiyg5) |

**原厂驱动支持表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-46c35272c867"></a>NVIDIA B300 SXM6 AC | 3182 / 10DE / 20E6 分别是十六进制 Device、Subsystem Vendor、Subsystem Device ID。 十六进制 ID | NVIDIA B300 SXM6 AC；原厂驱动支持表；#devid3182_10DE_20E6；Appendix A / Device PCI ID 脚注 | [厂商原列](https://download.nvidia.com/XFree86/Linux-x86_64/580.95.05/README/supportedchips.html#devid3182_10DE_20E6) |

**跨源标识匹配**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-06dc85c81bd4"></a>PCI 产品三元组 | 3182 / 10DE / 20E6 hex；Device / Subsystem Vendor / Subsystem Device | NVIDIA B300 SXM6 AC；ext_device_id 12674=0x3182；830607582=0x318210de；551948510=0x20e610de。按高低 16 位复算。 | `34 个报告同场，Linux 580.95.05 Appendix A 同产品行` |

**既有报告的非识别性字段比较**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-e95cf60cc0e9"></a>三个 PCI 字段与 H03 的一致性 | 原案 NCU 五次均报 NVIDIA L20D、CC 10.3。对同驱动及参考驱动的公开支持表作就地核验，公开产品行不足以确定原板的 OEM SKU。 原受众的三态见 内部附注仅供原授权受众。私有 packed device 与子系统组合命中公开 NVIDIA L20 行，ext device 单字段命中 B300 SXM6 AC，ext 加原子系统无完整匹配。缺同窗板卡 SKU、驱动枚举语义及部署方对照。Moral 三字段另有完整 SXM6 AC 匹配。 | NVIDIA L20D；原案例五次 capture；PCI 产品映射仅回授权原包核对 | `448ab852500e244b07dff024418c27e6d097f320:kernel_wiki/aka-cuda-operators-20261030/operators/gemm/dense/mxfp4_gemm/performance/ncu/0.csv:4,5,6–10` |

**ATH 实例与模型**

<details>
<summary>原件的适用条件</summary>

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-66d7563b6363"></a>两个产品均被列在 10.3。 | 只凭 major/minor 无法分辨这两个产品。 | [厂商原列](https://developer.nvidia.com/cuda/gpus#ieiyg5) #ieiyg5；Data Center / 10.3 / NVIDIA B300 |
| <a id="v-39159583ac05"></a>Compute Capability 10.3；Memory Size 288GB；最多 7 个 MIG 实例。 | 该命名不含 L20D；公开表没有把案件设备字符串绑定到 PCI SKU。 | [厂商原列](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/620/supported-gpus.html#supported-gpus) #supported-gpus；表 Product=B300 |
| <a id="v-a31f958ac7cf"></a>3182 / 10DE / 20E6 分别是十六进制 Device、Subsystem Vendor、Subsystem Device ID。 | 单行识别该 subsystem；不能把 CUDA PCI 总线设备位址当作这组三 ID。 | [厂商原列](https://download.nvidia.com/XFree86/Linux-x86_64/580.95.05/README/supportedchips.html#devid3182_10DE_20E6) #devid3182_10DE_20E6；Appendix A / Device PCI ID 脚注 |
| <a id="v-6e5dcd4c02ee"></a>name NVIDIA B300 SXM6 AC text | 同一采集指纹；2026-10-21；build nvcc 13.1.80，环境和 session 的 CUDA 各自引用 &#124; 独立 SKU 条件；不将 NVIDIA L20D 映射到此 SKU | [发布者原件](https://github.com/Antoniomv7/gb300-microbench/tree/b6d72b970142dbed778212e25b1e73cb0abf3a38) runs/study-20261021T202311Z/gemm-profile-hot/metadata.json gpu.name |
| <a id="v-39e4f7a4f67e"></a>power_limit 1100.00 W | 同一采集指纹；2026-10-21；build nvcc 13.1.80，环境和 session 的 CUDA 各自引用 &#124; 独立 SKU 条件；不将 NVIDIA L20D 映射到此 SKU | [发布者原件](https://github.com/Antoniomv7/gb300-microbench/tree/b6d72b970142dbed778212e25b1e73cb0abf3a38) runs/study-20261021T202311Z/gemm-profile-hot/metadata.json gpu.power_limit |
| <a id="v-13a629300e69"></a>driver_version 610.43.02 version | 同一采集指纹；2026-10-21；build nvcc 13.1.80，环境和 session 的 CUDA 各自引用 &#124; 独立 SKU 条件；不将 NVIDIA L20D 映射到此 SKU | [发布者原件](https://github.com/Antoniomv7/gb300-microbench/tree/b6d72b970142dbed778212e25b1e73cb0abf3a38) runs/study-20261021T202311Z/gemm-profile-hot/metadata.json gpu.driver_version |
| <a id="v-cdbcb0768e89"></a>sm_count 148 SM | 2×SXM6 AC, 2026-10-12T22:50:21Z; driver 610.57.04, CUDA 12.9; root fields; gemm_shapes has a different driver &#124; 独立软件可见配置；同名 148 SM 公开工程与 ATH 按各自设备 | [发布者原件](https://github.com/gpu004/napkin-math-gpu/tree/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7) $.sm_count |
| <a id="v-6a82f734ec61"></a>memory_bytes 287416123392 byte | 2×SXM6 AC, 2026-10-12T22:50:21Z; driver 610.57.04, CUDA 12.9; root fields; gemm_shapes has a different driver &#124; 独立软件可见配置；同名 148 SM 公开工程与 ATH 按各自设备 | [发布者原件](https://github.com/gpu004/napkin-math-gpu/tree/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7) $.memory_bytes |
| <a id="v-3b70041992c3"></a>compute_capability 10.3 CC | 2×SXM6 AC, 2026-10-12T22:50:21Z; driver 610.57.04, CUDA 12.9; root fields; gemm_shapes has a different driver &#124; 独立软件可见配置；同名 148 SM 公开工程与 ATH 按各自设备 | [发布者原件](https://github.com/gpu004/napkin-math-gpu/tree/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7) $.compute_capability |
| <a id="v-4a8f9dea98e6"></a>device_name NVIDIA B300 SXM6 AC text | 2×SXM6 AC, 2026-10-12T22:50:21Z; driver 610.57.04, CUDA 12.9; root fields; gemm_shapes has a different driver &#124; 独立软件可见配置；同名 148 SM 公开工程与 ATH 按各自设备 | [发布者原件](https://github.com/gpu004/napkin-math-gpu/tree/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7) $.device_name |

</details>

### GPC 放置和 cluster 上限的实例返回

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="instance-gpc-cluster-gang-scheduled"></a><a id="v-bfad04879d72"></a>`get q:l2/gpu.gpc.cluster_gang_scheduled` | true measured | [16 CTA] |
| <a id="instance-gpc-count-per-gpu"></a><a id="v-98f4d61d717c"></a>`get q:l2/gpu.gpc.count_per_gpu` | 8 measured | [B300] |
| <a id="instance-gpc-is-cluster-scope-boundary"></a><a id="v-4309b896b609"></a>`get q:l2/gpu.gpc.is_cluster_scope_boundary` | true measured | — |
| <a id="instance-gpc-max-cluster-size"></a><a id="v-5c69fded767e"></a>`get q:l2/gpu.gpc.max_cluster_size` | 16 measured | [B300] |
| <a id="instance-gpc-max-cluster-size-portable"></a><a id="v-970cfc5dbd0c"></a>`get q:l2/gpu.gpc.max_cluster_size_portable` | 8 measured | — |
| <a id="instance-gpc-sm-per-gpc-distribution"></a><a id="v-bea57dee16a6"></a>`get q:l2/gpu.gpc.sm_per_gpc_distribution` | [16, 18, 18, 18, 18, 20, 20, 20] measured | [B300] |

<a id="instance-query"></a>

### 实例设备查询

**原厂字段定义**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-7221ea868737"></a>cudaDeviceProp::totalGlobalMem；multiProcessorCount | CUDA 查询的 totalGlobalMem 以 bytes 给设备可用 global memory；multiProcessorCount 给设备 SM 数；l2CacheSize 以 bytes，uuid 是 16-byte 标识。 bytes；SM；bytes/UUID | cudaDeviceProp::totalGlobalMem；multiProcessorCount；原厂字段定义；#structcudaDeviceProp_1983c292e2078dd5a4240f49c41d647f3；multiProcessorCount、l2CacheSize、uuid 各具名成员 | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/structcudaDeviceProp.html#structcudaDeviceProp_1983c292e2078dd5a4240f49c41d647f3) |

<details>
<summary>采集实例或工作负载</summary>

Moral 的 `campaign-1/ncu/00_ldgsts_s2_bif16.ncu-rep`，同名 CSV 第 3 行，列号从 1 计。 Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 34/34 同一研究机报告、原 CSV 与重导入一致；设备级字段 表内字段的 CSV 单位行为空。 [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz)

| NCU 设备字段 | 报告值 | CSV 列 |
| --- | --- | --- |
| <a id="v-3919e15773e2"></a>device__attribute_architecture | 416.00 | 14 |
| <a id="v-604c06108749"></a>device__attribute_can_flush_remote_writes | 0.00 | 16 |
| <a id="v-73dafbe32e42"></a>device__attribute_can_tex2d_gather | 1.00 | 18 |
| <a id="v-ad56b12f5c13"></a>device__attribute_can_use_stream_wait_value_nor | 1.00 | 23 |
| <a id="v-7d5f0b69aff4"></a>device__attribute_can_use_stream_wait_value_nor_v1 | 0.00 | 24 |
| <a id="v-6dc3f5f10326"></a>device__attribute_chip | 419.00 | 25 |
| <a id="v-d5460f1ffa0d"></a>device__attribute_compute_capability_major | 10.00 | 28 |
| <a id="v-7222e77da1e7"></a>device__attribute_compute_capability_minor | 3.00 | 29 |
| <a id="v-a19908aeae19"></a>device__attribute_compute_mode | 0.00 | 30 |
| <a id="v-e4db88ae0c23"></a>device__attribute_compute_preemption_supported | 1.00 | 31 |
| <a id="v-897d3c6fcae5"></a>device__attribute_concurrent_kernels | 1.00 | 32 |
| <a id="v-f6a57553833c"></a>device__attribute_concurrent_managed_access | 1.00 | 33 |
| <a id="v-acdce69106d1"></a>device__attribute_confidential_computing_mode | No-CC | 34 |
| <a id="v-b3601455c830"></a>device__attribute_device_index | 只保留字段定位 | 38 |
| <a id="v-fa2fb0a741df"></a>device__attribute_display_name | NVIDIA B300 SXM6 AC | 40 |
| <a id="v-7cc4133f5563"></a>device__attribute_generic_compression_supported | 1.00 | 45 |
| <a id="v-bd9a25ab5ed5"></a>device__attribute_gpu_overlap | 1.00 | 52 |
| <a id="v-9cdaca9be664"></a>device__attribute_handle_type_fabric_supported | 1.00 | 63 |
| <a id="v-3fdfd34347b2"></a>device__attribute_handle_type_posix_file_descriptor_supported | 1.00 | 64 |
| <a id="v-1f7a39add602"></a>device__attribute_handle_type_win32_handle_supported | 0.00 | 65 |
| <a id="v-217f4c812a9f"></a>device__attribute_handle_type_win32_kmt_handle_supported | 0.00 | 66 |
| <a id="v-2dfb0b30801a"></a>device__attribute_host_native_atomic_supported | 0.00 | 67 |
| <a id="v-42c904653e82"></a>device__attribute_implementation | 419.00 | 70 |
| <a id="v-a149793df313"></a>device__attribute_integrated | 0.00 | 71 |
| <a id="v-529619d0dd1a"></a>device__attribute_ipc_event_supported | 1.00 | 72 |
| <a id="v-89d6f8066f06"></a>device__attribute_kernel_exec_timeout | 0.00 | 73 |
| <a id="v-57d4054f8a4b"></a>device__attribute_limits_num_tpcs | 74.00 | 77 |
| <a id="v-eb84904b23e1"></a>device__attribute_max_access_policy_window_size | 134217728.00 | 80 |
| <a id="v-fcfa8e84d3c3"></a>device__attribute_mempool_supported_handle_types | 9.00 | 147 |
| <a id="v-bc05a1eb660c"></a>device__attribute_mps_enabled | 0.00 | 148 |
| <a id="v-3a39d02b3c88"></a>device__attribute_multi_gpu_board | 0.00 | 149 |
| <a id="v-be8dfb942bd7"></a>device__attribute_multi_gpu_board_group_id | 只保留字段定位 | 150 |
| <a id="v-d6f1a7caed98"></a>device__attribute_multicast_supported | 1.00 | 151 |
| <a id="v-ceeb2996f00c"></a>device__attribute_numa_config | 0.00 | 156 |
| <a id="v-53f9a1bbe823"></a>device__attribute_ram_location | 1.00 | 162 |
| <a id="v-79595ed02da5"></a>device__attribute_ram_type | 0.00 | 163 |
| <a id="v-649390d50bc4"></a>device__attribute_sass_level | 10.00 | 165 |
| <a id="v-d17eceddfd8b"></a>device__attribute_single_to_double_precision_perf_ratio | 64.00 | 166 |
| <a id="v-24f56d7269fe"></a>device__attribute_stream_priorities_supported | 1.00 | 168 |
| <a id="v-3c18cdda78c2"></a>device__attribute_tcc_driver | 0.00 | 170 |
| <a id="v-ebc789ad6172"></a>device__attribute_tensor_map_access_supported | 1.00 | 171 |
| <a id="v-97c88cdc0ce3"></a>device__attribute_unified_addressing | 1.00 | 176 |
| <a id="v-6e71762df4bb"></a>device__attribute_unified_function_pointers | 1.00 | 177 |
| <a id="v-36a9abf0e58a"></a>device__attribute_virtual_address_management_supported | 1.00 | 178 |

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-5a632d65b0c4"></a>sm | 148 SM | NVIDIA B300 SXM6 AC；2026-10-12T22:50:21Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/b300.measured.json) `/ (sm)` |
| <a id="v-4080fd125afd"></a>driver | 610.57.04 driver | NVIDIA B300 SXM6 AC；2026-10-12T22:50:21Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/b300.measured.json) `/ (driver)` |
| <a id="v-4364c1ffa3b5"></a>cuda | 12.9 version | NVIDIA B300 SXM6 AC；2026-10-12T22:50:21Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/b300.measured.json) `/ (cuda)` |
| <a id="v-891d26b2d8b0"></a>sm | 148 SM | NVIDIA B300 SXM6 AC；2026-11-05T23:44:00Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234400Z-ta-01M6Q1BPGET0ETMDBH4WR5Q56R.json) `/measured (sm)` |
| <a id="v-debcda3d6819"></a>driver | 610.57.04 driver | NVIDIA B300 SXM6 AC；2026-11-05T23:44:00Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234400Z-ta-01M6Q1BPGET0ETMDBH4WR5Q56R.json) `/measured (driver)` |
| <a id="v-7fff0c06606c"></a>cuda | 12.9 version | NVIDIA B300 SXM6 AC；2026-11-05T23:44:00Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234400Z-ta-01M6Q1BPGET0ETMDBH4WR5Q56R.json) `/measured (cuda)` |
| <a id="v-2d27cfcd7fc0"></a>sm | 148 SM | NVIDIA B300 SXM6 AC；2026-11-05T23:46:50Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234650Z-ta-01M6Q1HEMPAX3R3FWZM43NG4KR.json) `/measured (sm)` |
| <a id="v-1f4c2c1d0dce"></a>driver | 610.57.04 driver | NVIDIA B300 SXM6 AC；2026-11-05T23:46:50Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234650Z-ta-01M6Q1HEMPAX3R3FWZM43NG4KR.json) `/measured (driver)` |
| <a id="v-d00d6d5de8d0"></a>cuda | 12.9 version | NVIDIA B300 SXM6 AC；2026-11-05T23:46:50Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234650Z-ta-01M6Q1HEMPAX3R3FWZM43NG4KR.json) `/measured (cuda)` |
| <a id="v-b58152c48b21"></a>sm | 148 SM | NVIDIA B300 SXM6 AC；2026-11-05T23:46:52Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234652Z-ta-01M6Q1HFDMYN52R84H4Y878ARR.json) `/measured (sm)` |
| <a id="v-11efd6b7af87"></a>driver | 610.57.04 driver | NVIDIA B300 SXM6 AC；2026-11-05T23:46:52Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234652Z-ta-01M6Q1HFDMYN52R84H4Y878ARR.json) `/measured (driver)` |
| <a id="v-2e2333e30b17"></a>cuda | 12.9 version | NVIDIA B300 SXM6 AC；2026-11-05T23:46:52Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234652Z-ta-01M6Q1HFDMYN52R84H4Y878ARR.json) `/measured (cuda)` |
| <a id="v-b02ca6ded052"></a>name | NVIDIA B300 SXM6 AC 源字段字符串 | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/name` |
| <a id="v-ac70c3c8031a"></a>sm_count | 148 原键计数 | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/sm_count` |
| <a id="v-32ab82dc6ea3"></a>smem_per_sm_bytes | 233472 byte（字段定义） | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/smem_per_sm_bytes` |
| <a id="v-a29ef60c228c"></a>smem_per_block_bytes | 49152 byte（字段定义） | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/smem_per_block_bytes` |
| <a id="v-69fc589992a9"></a>smem_per_block_optin_bytes | 232448 byte（字段定义） | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/smem_per_block_optin_bytes` |
| <a id="v-769a1eb9e143"></a>registers_per_sm | 65536 原键计数 | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/registers_per_sm` |
| <a id="v-64cf49ceda78"></a>registers_per_block | 65536 原键计数 | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/registers_per_block` |
| <a id="v-ba9b1a4add6f"></a>max_threads_per_sm | 2048 原键计数 | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/max_threads_per_sm` |
| <a id="v-b4053e548be5"></a>max_threads_per_block | 1024 原键计数 | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/max_threads_per_block` |
| <a id="v-e798515eeda0"></a>clock_rate_khz | 2032000 kHz（设备属性） | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/clock_rate_khz` |
| <a id="v-ec233a1a5dbe"></a>memory_clock_rate_khz | 3996000 kHz（设备属性） | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/memory_clock_rate_khz` |
| <a id="v-08d66e49df47"></a>memory_bus_width_bits | 7680 bit（设备属性） | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/memory_bus_width_bits` |
| <a id="v-a39abae0a6cf"></a>driver_version | 13.2 源字段字符串 | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/driver_version` |
| <a id="v-e7d0070c3b3c"></a>cuda_version | 13.2 源字段字符串 | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/cuda_version` |

</details>

**原件的适用条件**

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-aab02f18379c"></a>CUDA 查询的 totalGlobalMem 以 bytes 给设备可用 global memory；multiProcessorCount 给设备 SM 数；l2CacheSize 以 bytes，uuid 是 16-byte 标识。 | 前期资料 可在获准设备内本地核配置、单位和脱敏标识。未公开本例的返回值、映射关系或 UUID。 | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/structcudaDeviceProp.html#structcudaDeviceProp_1983c292e2078dd5a4240f49c41d647f3) #structcudaDeviceProp_1983c292e2078dd5a4240f49c41d647f3；multiProcessorCount、l2CacheSize、uuid 各具名成员 |

<a id="mig"></a>

### MIG 实例配置

**原厂 MIG profile 支持**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="mig-profile-374584b3d380"></a>B300 288 GB product | 1g.34gb 的 memory 1/8、SM 1/7，可 7 实例；7g.269gb 的 memory、SM、L2 标 Full，至多 1 实例。 profile 名；资源份额；实例数 | B300 288 GB product；原厂 MIG profile 支持；#b300-mig-profiles；Table 6 / MIG 1g.34gb，MIG 7g.269gb | [厂商原列](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/620/supported-mig-profiles.html#b300-mig-profiles) |

**原件的适用条件**

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-0cb2debf0f5b"></a>1g.34gb 的 memory 1/8、SM 1/7，可 7 实例；7g.269gb 的 memory、SM、L2 标 Full，至多 1 实例。 | 269gb、34gb 是 profile 名。尚无证据显示 case 0 开启 MIG。 | [厂商原列](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/620/supported-mig-profiles.html#b300-mig-profiles) #b300-mig-profiles；Table 6 / MIG 1g.34gb，MIG 7g.269gb |

<a id="occupancy"></a>

### 驻留与资源分配

**API 实例的启动资源**

| 配置或入口 | 实际字段、单位与限制 | 原件 |
| --- | --- | --- |
| <a id="api-adb6669a049e"></a>cfbi::rows_kernel | ctas_per_sm=2 CTA/SM；dynamic_smem=0 B；label=api；registers=128 regs/thread；static_smem=8192 B；threads=256 | [作者决策记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/0` |
| <a id="api-6075a444b1e3"></a>cfbi::ref::rows_kernel | ctas_per_sm=6 CTA/SM；dynamic_smem=0 B；label=api；registers=40 regs/thread；static_smem=8192 B；threads=256 | [作者决策记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json) `/budget_table/api_instances/b300/1` |

<details>
<summary>工作负载、架构或预算条件</summary>

[作者决策记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json)

| 配置或入口 | 实际字段、单位与限制 | 原件 |
| --- | --- | --- |
| <a id="v-4336b4aa5569"></a>carveout/b300 | kernel=cfbi::rows_kernel；label=measured；reports=6；shared_mem_config_bytes=65536 | `/budget_table/carveout/b300` |
| <a id="v-48b12aa3a702"></a>launch/b300 | commit=800250b；dynamic_smem=0 B；label=source；path=csrc/cfbi/cfbi_launch.cu；threads=256 | `/budget_table/launch/b300` |
| <a id="v-d5e823e2e2e8"></a>production/b300 | arch=sm_103a | `/budget_table/production/b300` |
| <a id="v-64fefb5b8b79"></a>production/b300/base | label=compiler；registers=128 regs/thread；same_as_conda=True；spill_loads=8；spill_stores=12；stack=112；static_smem=8192 B | `/budget_table/production/b300/base` |
| <a id="v-ec090280b320"></a>production/b300/reference | label=compiler；registers=40 regs/thread；same_as_conda=False；spill_loads=0；spill_stores=0；stack=0；static_smem=8192 B | `/budget_table/production/b300/reference` |
| <a id="v-0a98ca5c8f56"></a>b300 | commit=800250b；label=api；registers_per_sm=65536；reserve_per_cta=1024；shared_per_sm=233472；sm_count=148；threads_per_sm=2048 | `/budget_table/devices/sm_103a` |
| <a id="v-591314c5cfea"></a>base | ctas_per_sm=2 CTA/SM；ctas_per_sm_label=api；dynamic_bytes=0；formula=row_smem；l1_after_measured_carveout_bytes=196608；l1_after_measured_carveout_label=model；l1_label=arithmetic；l1_upper_bound_bytes=243712；label=compiler；per_cta_bytes=9216；slack_bytes=215040；static_bytes=8192；static_within_cap=True；two_ctas_bytes=18432；two_ctas_fit=True | `/budget_table/configurations/sm_103a/0` |
| <a id="v-cb2a0ab12e3e"></a>e_tile | ctas_per_sm=2 CTA/SM；ctas_per_sm_label=arithmetic_at_the_register_ceiling；dynamic_bytes=67584；formula=row_smem + e_tile；l1_label=arithmetic；l1_upper_bound_bytes=108544；label=arithmetic；per_cta_bytes=76800；slack_bytes=79872；static_bytes=8192；static_within_cap=True；two_ctas_bytes=153600；two_ctas_fit=True | `/budget_table/configurations/sm_103a/1` |
| <a id="v-4598744b2b52"></a>kd_tile | ctas_per_sm=2 CTA/SM；ctas_per_sm_label=arithmetic_at_the_register_ceiling；dynamic_bytes=0；formula=row_smem + kd_tile；l1_label=arithmetic；l1_upper_bound_bytes=178176；label=arithmetic；per_cta_bytes=41984；slack_bytes=149504；static_bytes=40960；static_within_cap=True；two_ctas_bytes=83968；two_ctas_fit=True | `/budget_table/configurations/sm_103a/2` |
| <a id="v-4081638266c8"></a>a_fragments | ctas_per_sm=2 CTA/SM；ctas_per_sm_label=arithmetic_at_the_register_ceiling；dynamic_bytes=0；formula=row_smem + a_fragments；l1_label=arithmetic；l1_upper_bound_bytes=231424；label=arithmetic_with_plan_estimate；per_cta_bytes=15360；slack_bytes=202752；static_bytes=14336；static_within_cap=True；two_ctas_bytes=30720；two_ctas_fit=True | `/budget_table/configurations/sm_103a/3` |
| <a id="v-e88049925d37"></a>e_tile_a_fragments | ctas_per_sm=2 CTA/SM；ctas_per_sm_label=arithmetic_at_the_register_ceiling；dynamic_bytes=67584；formula=row_smem + e_tile + a_fragments；l1_label=arithmetic；l1_upper_bound_bytes=96256；label=arithmetic_with_plan_estimate；per_cta_bytes=82944；slack_bytes=67584；static_bytes=14336；static_within_cap=True；two_ctas_bytes=165888；two_ctas_fit=True | `/budget_table/configurations/sm_103a/4` |
| <a id="v-c651e4e32aba"></a>e_tile_kd_tile_aliased_with_a_fragments | ctas_per_sm=2 CTA/SM；ctas_per_sm_label=arithmetic_at_the_register_ceiling；dynamic_bytes=67584；formula=row_smem + e_tile + max(kd_tile, a_fragments)；l1_label=arithmetic；l1_upper_bound_bytes=43008；label=arithmetic_with_plan_estimate；per_cta_bytes=109568；slack_bytes=14336；static_bytes=40960；static_within_cap=True；two_ctas_bytes=219136；two_ctas_fit=True | `/budget_table/configurations/sm_103a/5` |
| <a id="v-4d7f39014b68"></a>e_tile_kd_tile_a_fragments_without_alias | ctas_per_sm=2 CTA/SM；ctas_per_sm_label=arithmetic_at_the_register_ceiling；dynamic_bytes=67584；formula=row_smem + e_tile + kd_tile + a_fragments；l1_label=arithmetic；l1_upper_bound_bytes=30720；label=arithmetic_with_plan_estimate；per_cta_bytes=115712；slack_bytes=2048；static_bytes=47104；static_within_cap=True；two_ctas_bytes=231424；two_ctas_fit=True | `/budget_table/configurations/sm_103a/6` |
| <a id="v-5b0a9cf73704"></a>/meta/devices/b300 | cc=10.3；gating=True；gpu=NVIDIA B300 SXM6 AC；sm_count=148 | `/meta/devices/b300` |

</details>

<details>
<summary>独立编译实例</summary>

[作者决策记录](https://github.com/junyimei/FlashKDA/blob/ea8683469a7ab9a0f4241c8ecd8a1aab0cd28bb0/docs/cfbi-decode-decision-record.json)

| 配置 / 入口 | 寄存器与静态 SMEM | spill loads / stores / stack（原字段） | 适用条件和来源 |
| --- | --- | --- | --- |
| <a id="v-fa3d156a7033"></a>base / cfbi::rows_kernel | 128 regs/thread；static 8192 B | 8 / 12 / 112 | the optimised row engine of the base tree · compiler · `7ebb5892843b556342652c753343e66f2289f66e` ·  `/budget_table/compiled/sm_103a/0` |
| <a id="v-a86731f6f4a9"></a>trims / cfbi::rows_kernel | 128 regs/thread；static 8192 B | 24 / 32 / 24 | the trims prototype as committed · compiler · gate_excess/0=spill_loads；gate_excess/1=spill_stores；prototype=row-critical-path-re-pipelining；step=trims · `3362c169aad5c7e7afd7544846b93acf595a584f` ·  `/budget_table/compiled/sm_103a/1` |
| <a id="v-d93a207cf785"></a>e_tile_with_paired_m_loads / cfbi::rows_kernel | 128 regs/thread；static 8192 B | 232 / 428 / 336 | the staged E tile prototype as committed: it also carries the paired-column loads of the M tiles, which are not part of the tile step · compiler · gate_excess/0=stack；gate_excess/1=spill_loads；gate_excess/2=spill_stores；prototype=coalesced-state-access-path；step=e_tile · `3a3fdd50b7b99e7d19c22df0545935b01f99c930` ·  `/budget_table/compiled/sm_103a/2` |
| <a id="v-b15c2e1e8c5e"></a>kd_tile / cfbi::rows_kernel | 128 regs/thread；static 40960 B | 60 / 152 / 160 | the chunk-end KD tile prototype as committed · compiler · gate_excess/0=stack；gate_excess/1=spill_loads；gate_excess/2=spill_stores；prototype=chunk-end-row-offload；step=kd_tile · `a5a930aed45605fcb1f62986b70e8b58b8c45f94` ·  `/budget_table/compiled/sm_103a/3` |
| <a id="v-5ad0893b7f7f"></a>single_launch_off / cfbi::rows_kernel&lt;Lb0E&gt; | 128 regs/thread；static 8192 B | 8 / 12 / 112 | the single-launch prototype with the decode path compiled out · compiler · prototype=launch-chain-collapse；step=single_launch · `363c39bf8c5381ee3059d48c548d128b1b3b2b42` ·  `/budget_table/compiled/sm_103a/4` |
| <a id="v-aa7abf5f8e52"></a>single_launch_on / cfbi::rows_kernel&lt;Lb1E&gt; | 128 regs/thread；static 8192 B | 0 / 0 / 96 | the single-launch prototype with the decode path compiled in · compiler · prototype=launch-chain-collapse；step=single_launch · `363c39bf8c5381ee3059d48c548d128b1b3b2b42` ·  `/budget_table/compiled/sm_103a/5` |
| <a id="v-258de6f4acae"></a>operand_swap_off / cfbi::rows_kernel&lt;Lb0E&gt; | 128 regs/thread；static 8192 B | 8 / 12 / 112 | the operand-swap prototype with the swap compiled out · compiler · prototype=operand-swapped-mma-tiles；step=operand_swap · `a8820262da1c6f220e36630531cdb7f9ab167bfd` ·  `/budget_table/compiled/sm_103a/6` |
| <a id="v-16abcb6652e9"></a>operand_swap_on / cfbi::rows_kernel&lt;Lb1E&gt; | 128 regs/thread；static 8192 B | 16 / 20 / 48 | the operand-swap prototype with the swap compiled in · compiler · gate_excess/0=spill_loads；gate_excess/1=spill_stores；prototype=operand-swapped-mma-tiles；step=operand_swap · `a8820262da1c6f220e36630531cdb7f9ab167bfd` ·  `/budget_table/compiled/sm_103a/7` |
| <a id="v-323c47059cfb"></a>value_split_128 / cfbi::rows_kernel&lt;Li128E&gt; | 128 regs/thread；static 8192 B | 8 / 12 / 112 | the value-split prototype with one slice of 128 value columns · compiler · prototype=value-split-decode-ctas；step=value_split · `013d2d442d0751dec7aa71457fd3db7274a9f7dc` ·  `/budget_table/compiled/sm_103a/8` |
| <a id="v-7ec5c2d08830"></a>value_split_64 / cfbi::rows_kernel&lt;Li64E&gt; | 128 regs/thread；static 8192 B | 12 / 12 / 80 | the value-split prototype with slices of 64 value columns · compiler · gate_excess/0=spill_loads；prototype=value-split-decode-ctas；step=value_split · `013d2d442d0751dec7aa71457fd3db7274a9f7dc` ·  `/budget_table/compiled/sm_103a/9` |
| <a id="v-8ba4c51739b3"></a>value_split_32 / cfbi::rows_kernel&lt;Li32E&gt; | 128 regs/thread；static 8192 B | 12 / 12 / 80 | the value-split prototype with slices of 32 value columns · compiler · gate_excess/0=spill_loads；prototype=value-split-decode-ctas；step=value_split · `013d2d442d0751dec7aa71457fd3db7274a9f7dc` ·  `/budget_table/compiled/sm_103a/10` |
| <a id="v-6bebb35c078d"></a>value_split_16 / cfbi::rows_kernel&lt;Li16E&gt; | 128 regs/thread；static 8192 B | 24 / 32 / 96 | the value-split prototype with slices of 16 value columns · compiler · gate_excess/0=spill_loads；gate_excess/1=spill_stores；prototype=value-split-decode-ctas；step=value_split · `013d2d442d0751dec7aa71457fd3db7274a9f7dc` ·  `/budget_table/compiled/sm_103a/11` |
| <a id="v-e33a91126d6e"></a>reference / cfbi::ref::rows_kernel | 48 regs/thread；static 8192 B | 0 / 0 / 0 | the frozen reference row engine · compiler · `7ebb5892843b556342652c753343e66f2289f66e` ·  `/budget_table/compiled/sm_103a/12` |

</details>

<a id="resource-registers"></a>

### 寄存器分配与驻留

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-0df4a8bec95d"></a>`get q:arch/capacity.registers.alloc_unit` | 256 reg32/warp measured | workload=[warp 取整单元] |
| <a id="v-8db1eb998b15"></a>`get q:arch/capacity.registers.budget_scope` | per_sm measured | — |
| <a id="v-e7d82a41e480"></a>capacity.registers.setmaxnreg_range · /value/0 · `get q:arch/capacity.registers.setmaxnreg_range` | 24 reg32/thread measured | — |
| <a id="v-3b782aad5c7f"></a>capacity.registers.setmaxnreg_range · /value/1 · `get q:arch/capacity.registers.setmaxnreg_range` | 256 reg32/thread measured | — |
| <a id="v-801b4911d7fe"></a>`get q:arch/capacity.registers.total` | 65536 reg32/SM measured | — |

<a id="resource-smem"></a>

### 共享内存分配

**固定测量或模型曲线的逐点值**

| 确切原字段 | 返回下标 → 原值 | 单位、来源与测量轴 | 回查一个实见点 |
| --- | --- | --- | --- |
| <a id="v-757257ad9cae"></a>`capacity.smem.effective_l1_kb.curve.items` | 0→240，1→240，2→208，3→160，4→128，5→96 | 原单位 KB · unknown | `get q:arch/capacity.smem.effective_l1_kb.curve.items[0]` · `q:arch/capacity.smem.effective_l1_kb.curve.items` + 表内方括号下标 |
| <a id="v-cf2680183c43"></a>`capacity.smem.effective_l1_kb.curve.items` | 6→56，7→24，8→24 | 原单位 KB · unknown | `get q:arch/capacity.smem.effective_l1_kb.curve.items[6]` · `q:arch/capacity.smem.effective_l1_kb.curve.items` + 表内方括号下标 |

<details>
<summary>条件、模型字段与读数</summary>

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-d11c1933882c"></a>`get q:arch/capacity.smem.budget_scope` | per_sm measured | — |
| <a id="v-4651a8a645ca"></a>`get q:arch/capacity.smem.carveout_step` | 32 KB_of_L1_per_12.5pct_carveout measured | probe=[carveout_probe]，dimensions=[288 KB] |
| <a id="v-8c4bd8d0bd7b"></a>`get q:arch/capacity.smem.effective_l1_kb` | KB 无单标量；measured | probe=[carveout_probe] |
| <a id="v-ad31589b2ce5"></a>`get q:arch/capacity.smem.effective_l1_kb.derived_unified_l1_smem_kb` | 256 KB measured | — |
| <a id="v-1424e2db46e2"></a>`get q:arch/capacity.smem.granularity_bytes` | 128 B measured | — |
| <a id="v-7a7eac018139"></a>`get q:arch/capacity.smem.max_dynamic_smem_1cta_bytes` | 232448 B measured | gpu=[cc10.3]，toolkit=[driver=580.105.08, nvcc=13.2.51]，probe=[smem_carveout_probe]，dimensions=[1KB] |
| <a id="v-ec1854bb8604"></a>`get q:arch/capacity.smem.max_dynamic_smem_2cta_bytes` | 115712 B measured | gpu=[cc10.3]，toolkit=[driver=580.105.08, nvcc=13.2.51]，probe=[smem_carveout_probe]，dimensions=[1KB] |
| <a id="v-3120fab7f72b"></a>`get q:arch/capacity.smem.occupancy_ladder` | 每 SM 的 SMEM 预算整除每 block 的动态请求与预留量之和。 measured | gpu=[cc10.3]，toolkit=[driver=580.105.08, nvcc=13.2.51]，probe=[smem_carveout_probe]，dimensions=[1KB] |
| <a id="v-77d32ea4544a"></a>`get q:arch/capacity.smem.optin_max_per_block` | 232448 B/block measured | — |
| <a id="v-69a5281283ae"></a>`get q:arch/capacity.smem.reserved_per_block_bytes` | 1024 B measured | — |
| <a id="v-3f8682996174"></a>`get q:arch/capacity.smem.tma_write_path_shares_lsu_read_port` | False measured | gpu=[GPU2]，workload=[nrep=4000, warp 共同原点, grid=1]，probe=[async_occupancy_probe]，dimensions=[1GB] |
| <a id="v-b545c17762e5"></a>`get q:arch/capacity.smem.total` | 233472 B/SM measured | dimensions=[228KB] |

</details>

<a id="resource-tmem"></a>

### Tensor Memory 分配

<details>
<summary>条件、模型字段与读数</summary>

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-23b961942a1d"></a>`get q:arch/capacity.tmem.alloc_cost_cyc` | 298 cyc measured | — |
| <a id="v-ec838ffd4e64"></a>`get q:arch/capacity.tmem.alloc_cost_cyc_cta_group2` | 343 cyc measured | — |
| <a id="v-3c270edc210c"></a>`get q:arch/capacity.tmem.budget_scope` | per_sm measured | — |
| <a id="v-c23303adf788"></a>`get q:arch/capacity.tmem.dealloc_cost_cyc` | 206 cyc measured | — |
| <a id="v-6aa023888fc8"></a>`get q:arch/capacity.tmem.dealloc_mandatory` | True measured | — |
| <a id="v-7597bc08aa82"></a>capacity.tmem.legal_sizes · /value/0 · `get q:arch/capacity.tmem.legal_sizes` | 32 col measured | — |
| <a id="v-8c40c9ce1372"></a>capacity.tmem.legal_sizes · /value/1 · `get q:arch/capacity.tmem.legal_sizes` | 64 col measured | — |
| <a id="v-a96ff619ad9b"></a>capacity.tmem.legal_sizes · /value/2 · `get q:arch/capacity.tmem.legal_sizes` | 128 col measured | — |
| <a id="v-67f394a19e84"></a>capacity.tmem.legal_sizes · /value/3 · `get q:arch/capacity.tmem.legal_sizes` | 256 col measured | — |
| <a id="v-2eac565192e7"></a>capacity.tmem.legal_sizes · /value/4 · `get q:arch/capacity.tmem.legal_sizes` | 512 col measured | — |
| <a id="v-10b55c52fe20"></a>`get q:arch/capacity.tmem.port_scope` | per_subpartition_bound_to_warp_id measured | gpu=[GPU2]，workload=[nrep=4000, warp 共同原点, grid=1]，probe=[async_occupancy_probe]，dimensions=[1GB] |
| <a id="v-96877d8feb2b"></a>`get q:arch/capacity.tmem.relinquish_cost_cyc` | 31 cyc measured | — |
| <a id="v-f4e22e50246b"></a>`get q:arch/capacity.tmem.total` | 512 col/SM measured | dimensions=[256KB] |

</details>

<a id="resource-warps"></a>

### warp 驻留

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-9b8fd60093ce"></a>`get q:arch/capacity.warps.max_blocks_per_sm` | 32 measured | — |
| <a id="v-8b97b579f025"></a>`get q:arch/capacity.warps.total` | 64 warp/SM measured | — |

<a id="details-synchronization"></a>

### 同步与参与条件 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#synchronization)

<a id="reading-cluster"></a>

可移植 cluster 上限 8 CTA，ATH 的特定机器另给非可移植 16。CTA group 的两个 peer 参与要求来自 PTX。ATH 对 TPC 放置在组件页作肯定描述，GPC 页仍有假设。 具体 SMID 配对、GPC 分布和 peer 带宽提升需要同一部署的实测映射。

**原厂 TMEM 集体协议**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="tmem-77de26b1c752"></a>P12 | ::1 每 CTA 一 warp；::2 每个 peer CTA 各一 warp 共同申请/释放，且释放前使两 CTA 的 TMEM 访问同步；两方 warp 最终都要参与。全 warp 活跃、全 lane 同指令同 nCols，.sync 等待全 warp，.aligned 分支须一致。 版本／格式／合同；数值及单位见原事实 | tcgen05.alloc / dealloc.cta_group::2.sync.aligned | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-issue-granularity) |

**原厂资源与完成合同**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-c3944045c655"></a>P13 | 申请分配粒度 32 列，nCols 为 [32,512] 中 2 的幂；同 CTA 后继申请列数不得增加；退出前显式归还所有申请，dealloc 指向此前分配。relinquish 放弃该 CTA 以后分配的权限；commit 让 mbarrier 跟踪本发出线程先前同 CTA group 的受支持异步操作，完成后 arrive::one。 版本／格式／合同；数值及单位见原事实 | tcgen05.relinquish_alloc_permit / commit | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen-async-sync-operations-commit) |

**原厂 descriptor 与形状表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="descriptor-4111aea3ae7d"></a>P14 | 位 4–5 的 dtype 对该列可 F16=0 或 F32=1；bits 7–9 A、10–12 B 可 E4M3=0、E5M2=1、E2M3=3、E3M2=4、E2M1=5。dense no-ws、group1 可 M64/128、N 为 8 的倍数至 256、K32。D 是 TMEM accumulation/destination，enable-input-d 决定是否读原 D。 版本／格式／合同；数值及单位见原事实 | .kind::f8f6f4 / non-blockscaled / D | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma) |

**原厂读回布局**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-9880f3734a64"></a>P15 | 16-bit D 在 TMEM 每 32-bit word 仅低半字有一个元素；tcgen05.ld 可选择把两个 16-bit chunk 打包进一个寄存器。warpgroup 的 warp 0/1/2/3 分别可读 TMEM lanes 0–31/32–63/64–95/96–127；M=128 group1 的地址见 Fig 211–212。 版本／格式／合同；数值及单位见原事实 | Matrix D in Tensor Memory / tcgen05.ld.pack::16b | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-data-path-layout-d) |

**原件的适用条件**

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-df496beb59b9"></a>::1 每 CTA 一 warp；::2 每个 peer CTA 各一 warp 共同申请/释放，且释放前使两 CTA 的 TMEM 访问同步；两方 warp 最终都要参与。全 warp 活跃、全 lane 同指令同 nCols，.sync 等待全 warp，.aligned 分支须一致。 | 文档允许 dealloc 阻塞。T-5-E7 leader-only 后续 5/5 是该报告的行为；即使能运行，也不改变文档合作参与要求。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-issue-granularity) #tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit；#tcgen05-issue-granularity |
| <a id="v-c5cfee0e1fa4"></a>申请分配粒度 32 列，nCols 为 [32,512] 中 2 的幂；同 CTA 后继申请列数不得增加；退出前显式归还所有申请，dealloc 指向此前分配。relinquish 放弃该 CTA 以后分配的权限；commit 让 mbarrier 跟踪本发出线程先前同 CTA group 的受支持异步操作，完成后 arrive::one。 | 释放、放弃许可、异步完成是三个动作。后继 kernel 5/5、0/5 是 H2 观测，模型手册不生成次数。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen-async-sync-operations-commit) #tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit；#tcgen-async-sync-operations-commit |
| <a id="v-9ebcfde17c5b"></a>位 4–5 的 dtype 对该列可 F16=0 或 F32=1；bits 7–9 A、10–12 B 可 E4M3=0、E5M2=1、E2M3=3、E3M2=4、E2M1=5。dense no-ws、group1 可 M64/128、N 为 8 的倍数至 256、K32。D 是 TMEM accumulation/destination，enable-input-d 决定是否读原 D。 | 这确立允许的 D 表示。内部逐步累加精度、一个未辨 descriptor 的实际指令及长 K 的舍入结论仍需原实测。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma) #tcgen05-instuction-desc-kind-tf32-f16-f8f6f4；#tcgen05-kind-shapes；#tcgen05-mma-instructions-mma |
| <a id="v-b9caff20015d"></a>16-bit D 在 TMEM 每 32-bit word 仅低半字有一个元素；tcgen05.ld 可选择把两个 16-bit chunk 打包进一个寄存器。warpgroup 的 warp 0/1/2/3 分别可读 TMEM lanes 0–31/32–63/64–95/96–127；M=128 group1 的地址见 Fig 211–212。 | 物理 TMEM 存放和寄存器读回分开。不能从 N128 占列数、数到半字错误或一次全零测试推断累加格式。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-data-path-layout-d) #tcgen05-packing-formats-mat-d；#tcgen05-tensor-memory-ld-st-packing-unpacking；#tcgen05-tensor-memory-ld-st-access-restrictions；#tcgen05-data-path-layout-d |

<a id="details-toolchain"></a>

### 编译与采集版本 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#toolchain)

<a id="reading-env"></a>

L20D 历史案的 build_target 为 10.3a，设备 CC 为 10.3。原元数据载 nvcc 13.1.115、驱动 580.105.08、NCU 2025.4.1.0。Moral 实验用 nvcc 13.1.80、CuTe DSL 4.6.1、驱动 610.43.02。Session 写 CUDA 13.3、采集器 2025.4.0.0，复读工具为 2025.4.1.0。 CycleScope 具名 trace 的 driver_version 与 cuda_version 都写 13.2。其 suite 另有明确驱动与 profiler 版本。gpu004 主运行和内嵌 GEMM 环境分列。

**CUDA 原厂发布项**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="cuda-16bf4f19b9e4"></a>P01 | 12.9 GA 新增 SM 10.3 三种 compiler target；分发组件 CUDA NVCC 12.9.41、cuobjdump 12.9.26、nvdisasm 12.9.19。 版本／格式／合同；数值及单位见原事实 | sm_103, sm_103f, sm_103a | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-component-versions) |

**原厂分发组件表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-eef9d4d697c0"></a>P02 | NVCC 12.9.86；cuobjdump 12.9.82；nvdisasm 12.9.88。 版本／格式／合同；数值及单位见原事实 | CUDA 12.9 Update 1 | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-components) |
| <a id="v-2b9cf616a387"></a>P03 | NVCC、cuobjdump、nvdisasm 均 13.2.51；13.2.0 归档 PTX ISA 9.2（ptx）。 版本／格式／合同；数值及单位见原事实 | CUDA 13.2 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-components) |

**原厂编译目标表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-53ac6c15c863"></a>P04 | 前者是 NVCC 虚拟架构表中的三个独立拼写，后者是实际 GPU 架构表中的三个独立拼写；--gpu-code 控制嵌入实际或虚拟目标。 版本／格式／合同；数值及单位见原事实 | compute_103{,f,a}；sm_103{,f,a} | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-compiler-driver-nvcc/index.html#gpu-code-code-code) |

**原厂兼容表**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-c1cda2761af1"></a>P05 | 表列 compute_100f 覆盖 CC 10.0 和 10.3；compute_103f 仅列 10.3。a 类代码要求精确 CC。 版本／格式／合同；数值及单位见原事实 | compute_100f / compute_103f / architecture-specific | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-family-specific-compatibility) |

**原厂 ISA 引入**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="isa-71b20e8f163a"></a>P06 | 8.8 新增 103/103a 和 family f targets；用于 tcgen05 新增 .block16/.block32 和 K=96；K=96 的专用目标是 sm_103a。 版本／格式／合同；数值及单位见原事实 | sm_103 / sm_103a / sm_103f | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html#tcgen05-matrix-shape-target-isa-note) |

**原厂发行支持＋已固定源码**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-24c6764e5054"></a>P22 | 2025-09-18 发布的 CUTLASS v4.2.0 宣布 B300 SM103 kernels；列 example 89/90 与 sm103 单测。cpp:503–520 将示例运行条件写为 CUDA≥12.9、实机 CC exactly 10.3，另受 CUTLASS_ARCH_MMA_SM103_SUPPORTED 编译门控。 版本／格式／合同；数值及单位见原事实 | CUTLASS C++ / Blackwell SM103 / B300 GPUs | [厂商原列](https://github.com/NVIDIA/cutlass/releases/tag/v4.2.0) |

**原厂 CUDA C++ 示例配置**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="cuda-c-90964641cd2b"></a>P23 | 默认 A/B E2M1 配 UE4M3 scale、VS16，A row-major/B column-major 且连续 32 元素，C/D BF16，累加 float；tile 128×128×768、cluster 2×4×1。向 mainloop 分别给 A/B stride 和 SFA/SFB layout；can_implement、run、host blockscaled ref 是独立步骤。 版本／格式／合同；数值及单位见原事实 | example 89 / Sm103 / KernelTmaWarpSpecialized1SmBlockScaledMxNvf4UltraVs16Sm103 | [厂商原列](https://github.com/NVIDIA/cutlass/blob/59b61c606fe7aa4d33e60d3e6352cbfde98361c3/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L449) |

**原厂具名发行支持**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-2da5be838421"></a>P24 | 2026-02-26 的公告称 CuTe DSL 以 CTK 13.1 支持 GB300；同节链接 SM103 batched 3xFP4 blockscaled GEMM。源码自身写 Blackwell SM103 并有 MXF4 格式/参考路径。 版本／格式／合同；数值及单位见原事实 | CuTe DSL / GB300 / CTK 13.1；SM103 dense blockscaled GEMM | [厂商原列](https://github.com/NVIDIA/cutlass/releases/tag/v4.4.0) |

**原厂 Python 示例源码**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="python-d7bc8694dab8"></a>P25 | MXF4 使用 E2M1、E8M0、scale vector 32；A[M,K,L] 与 B[N,K,L] 的 K 连续。tile M/N 各 128 或 256；M=256 的 cluster M 为偶数，M/N 为 2 的幂且各≤4、乘积≤16。实装 A/B 连续维 16 B、C 32 B。可执行参考以每侧数据乘 scale 后 einsum；有 --skip_ref_check 跳过开关。 版本／格式／合同；数值及单位见原事实 | Sm103BlockScaledPersistentDenseGemmKernel | [厂商原列](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2848) |

**原厂示例计量公式**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-6eea8c8e9166"></a>P26 | 该例以每次乘加 2 FLOP，用 2×M×N×K/1e9 除以秒（batch 固定 1）；未额外计 scale、访存或 epilogue。老 Toolkit、错误 CC、缺编译宏时存在 0 退出而未执行 kernel 的路径。 版本／格式／合同；数值及单位见原事实 | CUTLASS example 89 GFLOP/s；CUDA C++ 验证入口 | [厂商原列](https://github.com/NVIDIA/cutlass/blob/59b61c606fe7aa4d33e60d3e6352cbfde98361c3/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L538) |

**原厂 scale 矩阵形状**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="scale-08f0193bc18c"></a>P27 | K=96，block32 的 scale_A 为 M×3、scale_B 为 3×N；mxf4nvf4 block16 对应 M×6、6×N。SMEM descriptor 的 leading dimension stride 使用 byte-address mode 的 Target ISA Note 明列 sm_103a。 版本／格式／合同；数值及单位见原事实 | .block16 / .block32 / K=96 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-shared-memory-descriptor-target-isa-note) |

**后续版本原厂复对**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-58597e218e77"></a>P28 | 9.3 仍把 group2 的 alloc、dealloc、relinquish 列为两个 peer CTA 各一 warp 的集体操作；.kind::i8 专用清单继续没有 103；base .ashift 的 M 与 A collector 限制仍在。 版本／格式／合同；数值及单位见原事实 | ISA 9.3 / sm_103 / CTA group::2 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma) |

**实调原厂已核哈希的工具（CPU）**

适用范围：ptxas --version / --help，Linux x86_64

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="cpu-73971b174ba8"></a>P29 | 12.9, V12.9.41 Build cuda_12.9.r12.9/compiler.35813241_0；--help 的 gpu-name 枚举含 sm_103、sm_103a、sm_103f。 版本／格式／合同；数值及单位见原事实 | [厂商原列](https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.41-archive.tar.xz) |
| <a id="cpu-ef52decb9295"></a>P30 | 12.9, V12.9.86 Build cuda_12.9.r12.9/compiler.36037853_0；--help 的 gpu-name 枚举含 sm_103、sm_103a、sm_103f。 版本／格式／合同；数值及单位见原事实 | [厂商原列](https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.86-archive.tar.xz) |
| <a id="cpu-cc15b75cd35c"></a>P31 | 13.2, V13.2.51 Build cuda_13.2.r13.2/compiler.37434383_0；--help 的 gpu-name 枚举含 sm_103、sm_103a、sm_103f。 版本／格式／合同；数值及单位见原事实 | [厂商原列](https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-13.2.51-archive.tar.xz) |

<details>
<summary>采集实例或工作负载</summary>

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-fd9079af9c03"></a>cuda_toolkit | Cuda compilation tools, release 13.1, V13.1.80 | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/cuda_toolkit` |
| <a id="v-d4f3adaaa3c5"></a>cutlass_commit | e05f953a5b3d38adc240df2ff928e0421c2abba3 | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/cutlass_commit` |
| <a id="v-9f696d6787fa"></a>python | 3.12.3 | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/python` |
| <a id="v-ed26777f5b12"></a>packages/torch | 2.10.0+cu130 | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/packages/torch` |
| <a id="v-965a8758243a"></a>packages/nvidia-cutlass-dsl | 4.6.1 | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/packages/nvidia-cutlass-dsl` |
| <a id="v-cbeaaf5bdbac"></a>packages/cuda-python | 13.0.3 | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/packages/cuda-python` |
| <a id="v-0bcda23f6dea"></a>packages/cuda-bindings | 13.0.3 | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/packages/cuda-bindings` |
| <a id="v-a5a4f79240f3"></a>packages/nvidia-cublas | 13.1.0.3 | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/packages/nvidia-cublas` |
| <a id="v-74bd9608247e"></a>nsight_compute | Version 2025.4.0.0 (build 36690805) (public-release) | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/nsight_compute` |
| <a id="v-ab31678568ac"></a>gpu/driver_version | 610.43.02 | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/gpu/driver_version` |
| <a id="v-8a3cb3323eec"></a>gpu/power_limit | 1100.00 W | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/gpu/power_limit` |
| <a id="v-fefba9acd479"></a>gpu/clocks_max_sm | 2032 MHz | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/gpu/clocks_max_sm` |
| <a id="v-7abac35732e2"></a>gpu/clocks_max_memory | 3996 MHz | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/gpu/clocks_max_memory` |
| <a id="v-ca89b58073fe"></a>gpu/ecc_mode_current | Enabled | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/gpu/ecc_mode_current` |
| <a id="v-a6bd88497985"></a>gpu/vbios_version | 97.10.41.00.02 | NVIDIA B300 SXM6 AC；2026-10-21；capture metadata | [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz) `gemm-profile-hot/metadata.json#/gpu/vbios_version` |
| <a id="v-86d33b4b036f"></a>name | NVIDIA L20D 标签／版本 | NVIDIA L20D；历史 MXFP4 测量环境；原显示名 NVIDIA L20D | `448ab852500e244b07dff024418c27e6d097f320:kernel_wiki/aka-cuda-operators-20261030/operators/gemm/dense/mxfp4_gemm/performance/ncu/result.json#/environment/name` |
| <a id="v-1082739af310"></a>build_target | 10.3a 标签／版本 | NVIDIA L20D；历史 MXFP4 测量环境；原显示名 NVIDIA L20D | `448ab852500e244b07dff024418c27e6d097f320:kernel_wiki/aka-cuda-operators-20261030/operators/gemm/dense/mxfp4_gemm/performance/ncu/result.json#/environment/build_target` |
| <a id="v-a78d1eabab03"></a>driver | 580.105.08 标签／版本 | NVIDIA L20D；历史 MXFP4 测量环境；原显示名 NVIDIA L20D | `448ab852500e244b07dff024418c27e6d097f320:kernel_wiki/aka-cuda-operators-20261030/operators/gemm/dense/mxfp4_gemm/performance/ncu/result.json#/environment/driver` |
| <a id="v-e0c67c949870"></a>torch | 2.9.0+cu130 标签／版本 | NVIDIA L20D；历史 MXFP4 测量环境；原显示名 NVIDIA L20D | `448ab852500e244b07dff024418c27e6d097f320:kernel_wiki/aka-cuda-operators-20261030/operators/gemm/dense/mxfp4_gemm/performance/ncu/result.json#/environment/torch` |
| <a id="v-eff840733e27"></a>torch_cuda | 13.0 标签／版本 | NVIDIA L20D；历史 MXFP4 测量环境；原显示名 NVIDIA L20D | `448ab852500e244b07dff024418c27e6d097f320:kernel_wiki/aka-cuda-operators-20261030/operators/gemm/dense/mxfp4_gemm/performance/ncu/result.json#/environment/torch_cuda` |
| <a id="v-c52b1708c99f"></a>nvcc | V13.1.115 标签／版本 | NVIDIA L20D；历史 MXFP4 测量环境；原显示名 NVIDIA L20D | `448ab852500e244b07dff024418c27e6d097f320:kernel_wiki/aka-cuda-operators-20261030/operators/gemm/dense/mxfp4_gemm/performance/ncu/result.json#/environment/nvcc` |
| <a id="v-f9760e6a5208"></a>ncu | 2025.4.1.0 标签／版本 | NVIDIA L20D；历史 MXFP4 测量环境；原显示名 NVIDIA L20D | `448ab852500e244b07dff024418c27e6d097f320:kernel_wiki/aka-cuda-operators-20261030/operators/gemm/dense/mxfp4_gemm/performance/ncu/result.json#/environment/ncu` |

</details>

<details>
<summary>原件的适用条件</summary>

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-623e16282e06"></a>12.9 GA 新增 SM 10.3 三种 compiler target；分发组件 CUDA NVCC 12.9.41、cuobjdump 12.9.26、nvdisasm 12.9.19。 | 安装包组件版本；历史 H2 报告的 ptxas 小版本需从该机或原构建响应取得。 | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-component-versions) #general-cuda；#cuda-toolkit-major-component-versions |
| <a id="v-764ab9989d8c"></a>NVCC 12.9.86；cuobjdump 12.9.82；nvdisasm 12.9.88。 | 同一 12.9 主次号包含不同工具修订；P01/P02 不合并为同一二进制。 | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-components) #cuda-toolkit-major-components；表的 Update 1 各组件 |
| <a id="v-17084749a949"></a>NVCC、cuobjdump、nvdisasm 均 13.2.51；13.2.0 归档 PTX ISA 9.2（ptx）。 | 包表与某案 nvcc 同号仍不证明同一 ptxas、cubin 或 PC。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-components) #cuda-toolkit-major-components；13.2 GA component table |
| <a id="v-ca698cce79ab"></a>前者是 NVCC 虚拟架构表中的三个独立拼写，后者是实际 GPU 架构表中的三个独立拼写；--gpu-code 控制嵌入实际或虚拟目标。 | 记录 -arch/-code、.target、ELF 架构和运行设备为四项。三后缀的特性集合有区别。 | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-compiler-driver-nvcc/index.html#gpu-code-code-code) #gpu-feature-list；#virtual-architecture-feature-list；#gpu-code-code-code |
| <a id="v-5a23937aeb8e"></a>表列 compute_100f 覆盖 CC 10.0 和 10.3；compute_103f 仅列 10.3。a 类代码要求精确 CC。 | 10.3 CC 号本身不携带 a/f 后缀。10.0 专用 a 指令不能直接按“10.3 数字更高”归类。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-family-specific-compatibility) #architecture-specific-features；#compute-capabilities-family-specific-compatibility；§5.1.2.3 |
| <a id="v-b814f752ee57"></a>8.8 新增 103/103a 和 family f targets；用于 tcgen05 新增 .block16/.block32 和 K=96；K=96 的专用目标是 sm_103a。 | 同算子 mainloop tile 的 K=768 与单指令 K=96 各有分母；先检查 kind、shape 和 CTAs。 | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html#tcgen05-matrix-shape-target-isa-note) #changes-in-ptx-isa-version-8-8；#tcgen05-matrix-shape-target-isa-note |
| <a id="v-6dac4027eb7c"></a>K=96，block32 的 scale_A 为 M×3、scale_B 为 3×N；mxf4nvf4 block16 对应 M×6、6×N。SMEM descriptor 的 leading dimension stride 使用 byte-address mode 的 Target ISA Note 明列 sm_103a。 | 这是单次 MMA 的布局，不等同于批量输入的 host scale tensor 或 CUTLASS mainloop tile 布局。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-shared-memory-descriptor-target-isa-note) #tcgen05-mma-scale-valid-comb；#tcgen05-shared-memory-descriptor-target-isa-note |
| <a id="v-28ceeeb9c685"></a>2025-09-18 发布的 CUTLASS v4.2.0 宣布 B300 SM103 kernels；列 example 89/90 与 sm103 单测。cpp:503–520 将示例运行条件写为 CUDA≥12.9、实机 CC exactly 10.3，另受 CUTLASS_ARCH_MMA_SM103_SUPPORTED 编译门控。 | 目标支持证明与实际 case 0 正确性证书各自独立。此 release 不证明跑过该 case。 | [厂商原列](https://github.com/NVIDIA/cutlass/releases/tag/v4.2.0) 公开 release v4.2.0；release body 的 Support for Blackwell SM103 kernels for B300 GPUs；source cpp#L33 |
| <a id="v-14966b6de9f3"></a>2026-02-26 的公告称 CuTe DSL 以 CTK 13.1 支持 GB300；同节链接 SM103 batched 3xFP4 blockscaled GEMM。源码自身写 Blackwell SM103 并有 MXF4 格式/参考路径。 | 保留发布项原产品名；B300 与 GB300 共享 CC 10.3，不能把发布说明当 B300 case 0 原机结果。 | [厂商原列](https://github.com/NVIDIA/cutlass/releases/tag/v4.4.0) v4.4.0 release notes / CuTe DSL；dsl#L48 |
| <a id="v-13a67e6d10ea"></a>默认 A/B E2M1 配 UE4M3 scale、VS16，A row-major/B column-major 且连续 32 元素，C/D BF16，累加 float；tile 128×128×768、cluster 2×4×1。向 mainloop 分别给 A/B stride 和 SFA/SFB layout；can_implement、run、host blockscaled ref 是独立步骤。 | 默认配置是 NVF4 型 scale，不能把 example 89 名称直接当 MXFP4 VS32。H1 的 VS32 工况按其本身 commit 单列。 | [厂商原列](https://github.com/NVIDIA/cutlass/blob/59b61c606fe7aa4d33e60d3e6352cbfde98361c3/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L449) #L84，#L103，#L127，#L365，#L387，#L449；Git tag v4.2.0 |
| <a id="v-c1f9bde22e40"></a>该例以每次乘加 2 FLOP，用 2×M×N×K/1e9 除以秒（batch 固定 1）；未额外计 scale、访存或 epilogue。老 Toolkit、错误 CC、缺编译宏时存在 0 退出而未执行 kernel 的路径。 | 这给出算子算术强度分子的约定。B300 数据表单行未给其标定 kernel、operand form、FMA 计法或时钟；验证还应看实际 launch 和 reference。 | [厂商原列](https://github.com/NVIDIA/cutlass/blob/59b61c606fe7aa4d33e60d3e6352cbfde98361c3/examples/89_sm103_fp4_ultra_gemm/89_sm103_fp4_ultra_gemm.cu#L538) #L253–258；#L483–491；#L505–520；#L538–542 |
| <a id="v-9b160a77e9cc"></a>MXF4 使用 E2M1、E8M0、scale vector 32；A[M,K,L] 与 B[N,K,L] 的 K 连续。tile M/N 各 128 或 256；M=256 的 cluster M 为偶数，M/N 为 2 的幂且各≤4、乘积≤16。实装 A/B 连续维 16 B、C 32 B。可执行参考以每侧数据乘 scale 后 einsum；有 --skip_ref_check 跳过开关。 | 此处未构建或运行，公开源不证明任意尾 tile 或所有输入。在所用修订逐个核 can_implement、控制台参数、reference 及 scale layout。 | [厂商原列](https://github.com/NVIDIA/cutlass/blob/c213bfdfc1f4ffb156c69d51d07efcf7f367f2fb/examples/python/CuTeDSL/blackwell/sm103_dense_blockscaled_gemm_persistent.py#L2848) #L48、#L136、#L2364、#L2405、#L2472、#L2848，tag v4.4.0 |
| <a id="v-dbc322c1cd5d"></a>9.3 仍把 group2 的 alloc、dealloc、relinquish 列为两个 peer CTA 各一 warp 的集体操作；.kind::i8 专用清单继续没有 103；base .ashift 的 M 与 A collector 限制仍在。 | 用 9.2 解释原报告的目标时代；9.3 的复对提供版本参照，同一厂商的手册不计作独立原机复现。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma) #tcgen05-issue-granularity；#tcgen05-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit；#tcgen05-mma-instructions-mma |
| <a id="v-8574b14a3a47"></a>12.9, V12.9.41 Build cuda_12.9.r12.9/compiler.35813241_0；--help 的 gpu-name 枚举含 sm_103、sm_103a、sm_103f。 | 这里只执行版本和选项查询。没有生成 cubin、使用 GPU 或证明 ATH 现场正好使用该发行件。 | [厂商原列](https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.41-archive.tar.xz) 原字段复核 12.9.0 行；包内 cuda_nvcc-linux-x86_64-12.9.41-archive/bin/ptxas |
| <a id="v-6366f72be345"></a>12.9, V12.9.86 Build cuda_12.9.r12.9/compiler.36037853_0；--help 的 gpu-name 枚举含 sm_103、sm_103a、sm_103f。 | 这里只执行版本和选项查询。没有生成 cubin、使用 GPU 或证明 ATH 现场正好使用该发行件。 | [厂商原列](https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.86-archive.tar.xz) 原字段复核 12.9.1 行；包内 cuda_nvcc-linux-x86_64-12.9.86-archive/bin/ptxas |
| <a id="v-9cbdcc366620"></a>13.2, V13.2.51 Build cuda_13.2.r13.2/compiler.37434383_0；--help 的 gpu-name 枚举含 sm_103、sm_103a、sm_103f。 | 这里只执行版本和选项查询。没有生成 cubin、使用 GPU 或证明 ATH 现场正好使用该发行件。 | [厂商原列](https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-13.2.51-archive.tar.xz) 原字段复核 13.2.0 行；包内 cuda_nvcc-linux-x86_64-13.2.51-archive/bin/ptxas |

</details>

[由 FlashKDA 两个函数的理论驻留返回报告条件与缺失的冷热窗](../../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#other-captures)
