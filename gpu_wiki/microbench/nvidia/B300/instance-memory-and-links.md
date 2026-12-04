# B300 · 这台 B300 的拷贝、缓存与通信路径分别测到了什么？

拷贝方向以请求方和端点为准。HBM 控制器、L2 分区、TLB、NVLink 与跨栏模型分别给出实例返回的数值、推导或缺项。 [B300 九项规格](../../../hardware/nvidia/B300_hardware_datasheet.md) · [Wiki 入口](../../../README.md)

同一实例的 H2D 与 D2H 分别为 55.8、57.4 GB/s，其中 H2D 行注明 64GB。固定页内存拷贝的 64B、1KB 小载荷另有 10.33 µs 开销。[H2D](#instance-copy-engine-h2d-bandwidth-gbps) · [D2H](#v-264a652e32f2) · [页锁定小载荷](#v-0d527de2a669)

### 拷贝方向和 CE 启动开销的实例返回

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="instance-copy-engine-d2d-bandwidth-gbps"></a><a id="v-9d95898be588"></a>`get q:l2/gpu.copy_engine.d2d_bandwidth_gbps` | 3286 GB/s measured | — |
| <a id="instance-copy-engine-d2h-bandwidth-gbps"></a><a id="v-264a652e32f2"></a>`get q:l2/gpu.copy_engine.d2h_bandwidth_gbps` | 57.4 GB/s measured | — |
| <a id="instance-copy-engine-h2d-bandwidth-gbps"></a><a id="v-ceca6de39bb5"></a>`get q:l2/gpu.copy_engine.h2d_bandwidth_gbps` | 55.8 GB/s measured | dimensions=[64GB] |
| <a id="instance-copy-engine-host-interconnect"></a><a id="v-2fa5e853785d"></a>`get q:l2/gpu.copy_engine.host_interconnect` | PCIe5 x16 measured | dimensions=[56GB, 450GB] |
| <a id="instance-copy-engine-tau-memcpy-h2d-pinned-us"></a><a id="v-0d527de2a669"></a>`get q:l2/gpu.copy_engine.tau_memcpy_h2d_pinned_us` | 10.33 µs measured | dimensions=[64B, 1KB] |
| <a id="instance-copy-engine-tau-memcpy-us"></a><a id="v-c6c9a122d531"></a>`get q:l2/gpu.copy_engine.tau_memcpy_us` | 2.93 µs measured | dimensions=[1MB] |
| <a id="instance-copy-engine-tau-sync-us"></a><a id="v-8f1ad9cf94a1"></a>`get q:l2/gpu.copy_engine.tau_sync_us` | 1.5 µs measured | — |

### HBM 控制器、容量与流量的实例返回

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="instance-hbm-controller-channel-count"></a><a id="v-9877a705fa5c"></a>`get q:l2/gpu.hbm_controller.channel_count` | 无单标量；blocked | — |
| <a id="instance-hbm-controller-hbm-read-latency-cycles"></a><a id="v-2dfac70e8ef9"></a>`get q:l2/gpu.hbm_controller.hbm_read_latency_cycles` | 746 cyc measured | dimensions=[256MB] |
| <a id="instance-hbm-controller-memory-bus-width-bits"></a><a id="v-fcf97493aa38"></a>`get q:l2/gpu.hbm_controller.memory_bus_width_bits` | 7680 bit measured | — |
| <a id="instance-hbm-controller-memory-clock-mhz"></a><a id="v-d211f48fd858"></a>`get q:l2/gpu.hbm_controller.memory_clock_mhz` | 3996 MHz measured | — |
| <a id="instance-hbm-controller-sustained-copy-bw-gbps"></a><a id="v-16cb72732579"></a>`get q:l2/gpu.hbm_controller.sustained_copy_bw_gbps` | 6446 GB/s measured | — |
| <a id="instance-hbm-controller-sustained-read-bw-gbps"></a><a id="v-b4bfcc7a3281"></a>`get q:l2/gpu.hbm_controller.sustained_read_bw_gbps` | 6784 GB/s measured | dimensions=[4GB] |
| <a id="instance-hbm-controller-theoretical-peak-bw-tbps"></a><a id="v-71b4c49e92ab"></a>`get q:l2/gpu.hbm_controller.theoretical_peak_bw_tbps` | 7.67 TB/s measured | — |
| <a id="instance-hbm-controller-total-hbm-gb"></a><a id="v-5d6a97496451"></a>`get q:l2/gpu.hbm_controller.total_hbm_gb` | 287 GB measured | dimensions=[287428771840 B, 267.7 GiB, 287 GB] |

<a id="instance-hbm-controller-hbm-stack"></a>

### HBM stack 的模型

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-bc824f64cd64"></a>`get q:l2/gpu.hbm_controller.hbm_stack.note` | HBM 参数页给出理论 7.67、实测读 6.78 TB/s，位宽 7680 bit、内存时钟 3996 MHz。 unknown |
| <a id="v-d0add155b347"></a>`get q:l2/gpu.hbm_controller.hbm_stack.stack_count` | 无单标量；blocked |
| <a id="v-75af6ce4ab20"></a>`get q:l2/gpu.hbm_controller.hbm_stack.total_capacity_gb` | 287 GB measured |
| <a id="v-1425c31a795f"></a>`get q:l2/gpu.hbm_controller.hbm_stack.type` | HBM3e reference-derived |

**ATH 实例与模型**

### L2 容量、分区与延迟的实例返回

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="instance-l2-cache-hbm-latency-cycles"></a><a id="v-34aa89cc7648"></a>`get q:l2/gpu.l2_cache.hbm_latency_cycles` | 746 cyc measured | dimensions=[256MB] |
| <a id="instance-l2-cache-llc-latency-cycles"></a><a id="v-9b57fcdc7ca7"></a>`get q:l2/gpu.l2_cache.llc_latency_cycles` | 309 cyc measured | dimensions=[64KB, 4MB] |
| <a id="instance-l2-cache-partitions"></a><a id="v-043e119afd45"></a>`get q:l2/gpu.l2_cache.partitions` | 4 count reference-derived | — |
| <a id="instance-l2-cache-total-capacity-mb"></a><a id="v-4c930311d4e4"></a>`get q:l2/gpu.l2_cache.total_capacity_mb` | 126.5 MB measured | dimensions=[132644864 B, 126.5MB] |

<a id="instance-l2-cache-l2-partition"></a>

### L2 分区的模型与实例字段

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-def5eacf654f"></a>`get q:l2/gpu.l2_cache.l2_partition.count_per_l2` | 4 count reference-derived |
| <a id="v-6db1a55817bf"></a>`get q:l2/gpu.l2_cache.l2_partition.far_hit_latency_cycles` | cyc 无单标量；blocked |
| <a id="v-4b2de22ea802"></a>`get q:l2/gpu.l2_cache.l2_partition.far_miss_latency_cycles` | cyc 无单标量；blocked |
| <a id="v-afd70ca3c122"></a>`get q:l2/gpu.l2_cache.l2_partition.near_hit_latency_cycles` | cyc 无单标量；blocked |
| <a id="v-18f759feee7b"></a>`get q:l2/gpu.l2_cache.l2_partition.near_miss_latency_cycles` | cyc 无单标量；blocked |

**ATH 实例与模型**

适用范围：ATH B300 / sm_103 系列；原机/编译版本只取该键明示内容。

### L2 访问策略和保留窗口的实例返回

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="instance-l2-residency-controller-createpolicy-available"></a><a id="v-7d8f8e4468ad"></a>`get q:l2/gpu.l2_residency_controller.createpolicy_available` | True measured | — |
| <a id="instance-l2-residency-controller-max-access-policy-window-mb"></a><a id="v-fa4c3d47576f"></a>`get q:l2/gpu.l2_residency_controller.max_access_policy_window_mb` | 128.0 MB measured | dimensions=[134217728B] |
| <a id="instance-l2-residency-controller-max-persisting-l2-carveout-mb"></a><a id="v-ea5e01ab658e"></a>`get q:l2/gpu.l2_residency_controller.max_persisting_l2_carveout_mb` | 79.1 MB measured | dimensions=[82914304B] |
| <a id="instance-l2-residency-controller-per-load-evict-last-hint-effect"></a><a id="v-24f2b8e449c1"></a>`get q:l2/gpu.l2_residency_controller.per_load_evict_last_hint_effect` | none-measurable measured | dimensions=[256MB] |
| <a id="instance-l2-residency-controller-persistent-pinning-api"></a><a id="v-e88b90947d56"></a>`get q:l2/gpu.l2_residency_controller.persistent_pinning_api` | cudaAccessPolicyWindow measured | — |

### MMU 与页访问的实例返回

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="instance-mmu-page-size-probed"></a><a id="v-e88915888be6"></a>`get q:l2/gpu.mmu.page_size_probed` | 2MB reference-derived | — |
| <a id="instance-mmu-tlb-pagewalk-penalty-cycles-at-16gb"></a><a id="v-7436895737d3"></a>`get q:l2/gpu.mmu.tlb_pagewalk_penalty_cycles_at_16gb` | 54 cyc measured | — |
| <a id="instance-mmu-tlb-pressure-onset-pages"></a><a id="v-456c29a5f56d"></a>`get q:l2/gpu.mmu.tlb_pressure_onset_pages` | 512 pages measured | dimensions=[2GB, 2MB] |
| <a id="instance-mmu-tlb-sharp-cliff-within-16gb"></a><a id="v-223f4987d0e8"></a>`get q:l2/gpu.mmu.tlb_sharp_cliff_within_16gb` | False measured | dimensions=[2MB] |

<a id="instance-mmu-tlb"></a>

### 地址转换的模型与实例字段

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-193736874d39"></a>`get q:l2/gpu.mmu.tlb.pagewalk_penalty_cycles_at_16gb` | 54 cyc measured | — |
| <a id="v-5db24102d3c0"></a>`get q:l2/gpu.mmu.tlb.post_cliff_throughput_gbps` | 无单标量；blocked | — |
| <a id="v-b6188b91d39b"></a>`get q:l2/gpu.mmu.tlb.pressure_onset_pages` | 512 pages measured | — |
| <a id="v-70a98033b1a2"></a>`get q:l2/gpu.mmu.tlb.reach_no_sharp_cliff_gb` | 16 GB measured | dimensions=[2MB] |
| <a id="v-ad83c7f26523"></a>`get q:l2/gpu.mmu.tlb.stable_throughput_gbps` | 无单标量；blocked | — |

**ATH 实例与模型**

### NVLink 的端点和传输机制的实例返回

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="instance-nvlink-controller-bw-per-mechanism-gbps-2ecopy-engine"></a><a id="v-d6709d751131"></a>`get q:l2/gpu.nvlink_controller.bw_per_mechanism_gbps%2Ecopy_engine` | 775 GB/s measured | gpu=[gpu0, gpu1] |
| <a id="instance-nvlink-controller-bw-per-mechanism-gbps-2enote"></a><a id="v-fcaf74c6a518"></a>`get q:l2/gpu.nvlink_controller.bw_per_mechanism_gbps%2Enote` | 多请求饱和的 copy engine/寄存器访问约 775/759 GB/s，单发 TMA 受时延影响。 GB/s unknown | — |
| <a id="instance-nvlink-controller-bw-per-mechanism-gbps-2eregister-level"></a><a id="v-7143fc66ebc1"></a>`get q:l2/gpu.nvlink_controller.bw_per_mechanism_gbps%2Eregister_level` | 759.2 GB/s measured | gpu=[GPU0, GPU1]，dimensions=[2GB] |
| <a id="instance-nvlink-controller-bw-per-mechanism-gbps-2etma-available"></a><a id="v-1ee0b440b1b2"></a>`get q:l2/gpu.nvlink_controller.bw_per_mechanism_gbps%2Etma_available` | True GB/s measured | gpu=[GPU0, GPU1]，workload=[tile 成功,] |
| <a id="instance-nvlink-controller-bw-per-mechanism-gbps-2etma-per-call-gbps"></a><a id="v-cdfccfacaaba"></a>`get q:l2/gpu.nvlink_controller.bw_per_mechanism_gbps%2Etma_per_call_gbps` | 26.0 GB/s measured | workload=[tile 防缓存] |
| <a id="instance-nvlink-controller-bw-per-mechanism-gbps-2etma-sustained-gbps"></a><a id="v-d2b4a63886fe"></a>`get q:l2/gpu.nvlink_controller.bw_per_mechanism_gbps%2Etma_sustained_gbps` | 784 GB/s measured | dimensions=[4.3GB] |
| <a id="instance-nvlink-controller-encoding-2ecopy-engine"></a><a id="v-4025a00e7dfc"></a>`get q:l2/gpu.nvlink_controller.encoding%2Ecopy_engine` | DMA 大块 P2P 可接近该测试的链路上限。 reference-derived | — |
| <a id="instance-nvlink-controller-encoding-2eregister-level"></a><a id="v-08902344fae7"></a>`get q:l2/gpu.nvlink_controller.encoding%2Eregister-level` | 此项描述由发起线程执行的细粒度 peer 访存。 reference-derived | — |
| <a id="instance-nvlink-controller-encoding-2etma"></a><a id="v-608b129add94"></a>`get q:l2/gpu.nvlink_controller.encoding%2ETMA` | 跨设备的张量搬运经 NVLink。 reference-derived | — |
| <a id="instance-nvlink-controller-nccl-overhead-factor"></a><a id="v-9c0eaa00896f"></a>`get q:l2/gpu.nvlink_controller.nccl_overhead_factor` | 1.7 ratio reference-derived | — |
| <a id="instance-nvlink-controller-nvshmem-overhead-factor"></a><a id="v-5658326061b4"></a>`get q:l2/gpu.nvlink_controller.nvshmem_overhead_factor` | 4.5 ratio reference-derived | — |
| <a id="instance-nvlink-controller-p2p-available"></a><a id="v-2efa70f94622"></a>`get q:l2/gpu.nvlink_controller.p2p_available` | True measured | gpu=[gpu0, gpu1] |
| <a id="instance-nvlink-controller-p2p-copy-engine-bw-gbps"></a><a id="v-6b5b573c96a0"></a>`get q:l2/gpu.nvlink_controller.p2p_copy_engine_bw_gbps` | 775 GB/s measured | — |
| <a id="instance-nvlink-controller-p2p-small-4kb-latency-us"></a><a id="v-b0bbb8e639bb"></a>`get q:l2/gpu.nvlink_controller.p2p_small_4kb_latency_us` | 8.3 µs measured | dimensions=[4KB] |
| <a id="instance-nvlink-controller-topology"></a><a id="v-0db815482a69"></a>`get q:l2/gpu.nvlink_controller.topology` | GPU 之间走 NVLink，主机使用 PCIe 5。 measured | dimensions=[775GB, 56GB] |
| <a id="instance-nvlink-controller-version"></a><a id="v-c5ce08809455"></a>`get q:l2/gpu.nvlink_controller.version` | NVLink5 unknown | — |

<a id="instance-xbar-observability"></a>

### 片上互联的可观察量

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-da7c59927f23"></a>`get q:l2/gpu.xbar.observability` | blocked | — |

<a id="details-interconnect"></a>

### 互联与方向 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#interconnect)

<a id="reading-link"></a>

NVLink 5 单 GPU 双向额定 1.8 TB/s，18 链×100 GB/s。假设两向对称才折成 900 GB/s/方向。ATH 模型以每链每向 53.125 GB/s 得 956.25 GB/s。PCIe Gen6×16 额定双向 256 GB/s，HGX 八卡 NVLink 汇总 14.4 TB/s。 系统拓扑图解释标准 DGX。gpu004 的 topo -m 退出 255，实测端点可达不提供完整交换路由。

<a id="result-ports"></a>

单 GPU NVLink 1.8 TB/s 双向，PCIe Gen6 x16 双向 256 GB/s；DGX/HGX 8 GPU 的 14.4 TB/s；单向 900/128 GB/s 是对称折算 单卡 18 链、板级汇总、原机 peer status。标称与探测各按原报告。gpu004 topo -m exit 255，p2p n 双向 OK；完整原机交换图未知

[多卡通信的实现前提](../../../programming/cuda-cpp/launch-and-data-movement.md#copy)

**历史规格**

**B300**

| 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- |
| <a id="v-757ea77afa66"></a>NVLink 5 | Value = 18 links × 100 GB/s = 1.8 TB/s (bidirectional) | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Memory Specifications · [hardware_specs_b300.md L44](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L44) |
| <a id="v-eaab96a2b7f2"></a>PCIe | Value = Gen 6 (architecture-analysis value; verify the deployed platform) | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Memory Specifications · [hardware_specs_b300.md L45](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L45) |
| <a id="v-d4618a8fb7c9"></a>PCIe | B300 (GB300 / sm_103) = Gen 6 (provisional) | B300 vs B200 Key Differences · [hardware_specs_b300.md L78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L78) |
| <a id="v-2da5e6353c90"></a>PCIe generation | SM103 (B300 Blackwell Ultra) = Gen 6 (provisional) | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L113](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L113) |

**原厂架构互联口径**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-52dfe618af5c"></a>Blackwell Ultra GPU | 每 GPU NVLink 5 共 18 链 × 100 GB/s（双向），总 1.8 TB/s 双向；PCIe Gen6 ×16 报 256 GB/s 双向。 GB/s；TB/s；链／方向 | Blackwell Ultra GPU；原厂架构互联口径；#nvlink_5_specifications；#host_connectivity；表 1 | [厂商原列](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/#host_connectivity) |

**原厂规格＋对称方向折算**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-61f9a5f7c27b"></a>Fifth-Generation NVLink；PCIe Gen6；HGX B300 | 单 GPU 标称 NVLink 1.8 TB/s、PCIe Gen6 256 GB/s；按 H18 的双向合计并假设两向相同，算术折合单向分别为 900 GB/s、128 GB/s。整 HGX 的 14.4 TB/s 单列。 TB/s；GB/s；双向→对称单向 | Fifth-Generation NVLink；PCIe Gen6；HGX B300；原厂规格＋对称方向折算；#page=5；单 GPU Interconnect / 平台 Total NVLink Switch Bandwidth | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5) |

**原厂系统实现**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-795f64e5e7c7"></a>DGX B300 | 10 RU 风冷、8 个 GPU；GPU 到 ConnectX-8 直接走 PCIe Gen6，NIC 标称 800 Gb/s；8 GPU 经第 5 代 NVLink Switch，整机总 14.4 TB/s。 RU；Gb/s；TB/s | DGX B300；原厂系统实现；#page=13；GPU tray、ConnectX-8；#page=14 Conclusion | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/reof7qjn8r1ht44ud4qc1gt7twrs6x1w.pdf#page=14) |

**原厂拓扑图，自写观察**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-16d1018093c8"></a>DGX B300 System Topology | GPU0–3 一侧对应 CPU0，GPU4–7 对应 CPU1；图示每卡关联一个 ConnectX-8；八 GPU 各连接两颗 NVSwitch。 端口映射 | DGX B300 System Topology；原厂拓扑图，自写观察；源图（见 intro#dgx-b300-system-topology）；实读图例 PCIe Gen6/5 与两色 NVLink 连接 | [厂商原列](https://docs.nvidia.com/dgx/dgxb300-user-guide/_images/dgx-b300-system-topology.png) |

<details>
<summary>采集实例或工作负载</summary>

Moral 的 `campaign-1/ncu/00_ldgsts_s2_bif16.ncu-rep`，同名 CSV 第 3 行，列号从 1 计。 Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 34/34 同一研究机报告、原 CSV 与重导入一致；设备级字段 表内字段的 CSV 单位行为空。 [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz)

| NCU 设备字段 | 报告值 | CSV 列 |
| --- | --- | --- |
| <a id="v-1fc659a7e45b"></a>device__attribute_async_engine_count | 4.00 | 15 |
| <a id="v-54f8857f0774"></a>device__attribute_dma_buf_supported | 1.00 | 41 |
| <a id="v-43840a4a0a6c"></a>device__attribute_gpu_direct_rdma_flush_writes_options | 1.00 | 48 |
| <a id="v-6921053c0a0c"></a>device__attribute_gpu_direct_rdma_supported | 1.00 | 49 |
| <a id="v-80c1d54604d1"></a>device__attribute_gpu_direct_rdma_with_cuda_vmm_supported | 1.00 | 50 |
| <a id="v-5bc1eac1e153"></a>device__attribute_gpu_direct_rdma_writes_ordering | 100.00 | 51 |
| <a id="v-c6869fea5554"></a>device__attribute_gpu_pci_device_id | 830607582.00 | 53 |
| <a id="v-0def865ca4e1"></a>device__attribute_gpu_pci_ext_device_id | 12674.00 | 54 |
| <a id="v-ad1ece39c338"></a>device__attribute_gpu_pci_ext_downstream_link_rate | 16000.00 | 55 |
| <a id="v-b7516594ae22"></a>device__attribute_gpu_pci_ext_downstream_link_width | 32.00 | 56 |
| <a id="v-1f274bbd356d"></a>device__attribute_gpu_pci_ext_gen | 5.00 | 57 |
| <a id="v-0cb5f47edfdc"></a>device__attribute_gpu_pci_ext_gpu_gen | 5.00 | 58 |
| <a id="v-2f1532506762"></a>device__attribute_gpu_pci_ext_gpu_link_rate | 64000.00 | 59 |
| <a id="v-24b985168cdb"></a>device__attribute_gpu_pci_ext_gpu_link_width | 16.00 | 60 |
| <a id="v-a24d1f6c7532"></a>device__attribute_gpu_pci_revision_id | 161.00 | 61 |
| <a id="v-a452da7ffa8d"></a>device__attribute_gpu_pci_sub_system_id | 551948510.00 | 62 |
| <a id="v-72ce27e6ca8d"></a>device__attribute_host_numa_id | 只保留字段定位 | 68 |
| <a id="v-8ccb4627afd3"></a>device__attribute_pci_bus_id | 只保留字段定位 | 159 |
| <a id="v-c3c20eec70ac"></a>device__attribute_pci_device_id | 只保留字段定位 | 160 |
| <a id="v-a86cdbd14a44"></a>device__attribute_pci_domain_id | 只保留字段定位 | 161 |

值与原单位：5 PCIe generation。

| 参数或技术问题 | 适用范围 | 证据 |
| --- | --- | --- |
| <a id="v-825a5b796825"></a>host_pcie_gen_max | NVIDIA B300 SXM6 AC；2026-10-12T22:50:21Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/b300.measured.json) `/ (host_pcie_gen_max)` |
| <a id="v-2684bc512d8d"></a>host_pcie_gen_max | NVIDIA B300 SXM6 AC；2026-11-05T23:46:50Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234650Z-ta-01M6Q1HEMPAX3R3FWZM43NG4KR.json) `/measured (host_pcie_gen_max)` |
| <a id="v-1ea93d86422f"></a>host_pcie_gen_max | NVIDIA B300 SXM6 AC；2026-11-05T23:46:52Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234652Z-ta-01M6Q1HFDMYN52R84H4Y878ARR.json) `/measured (host_pcie_gen_max)` |

</details>

**原件的适用条件**

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-98961932378f"></a>每 GPU NVLink 5 共 18 链 × 100 GB/s（双向），总 1.8 TB/s 双向；PCIe Gen6 ×16 报 256 GB/s 双向。 | HGX 单 GPU 1.8 TB/s 另见 H19；芯片端口能力不能直接填 peer-to-peer 有效 BW。 | [厂商原列](https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/#host_connectivity) #nvlink_5_specifications；#host_connectivity；表 1 |
| <a id="v-b864a85c5e8d"></a>单 GPU 标称 NVLink 1.8 TB/s、PCIe Gen6 256 GB/s；按 H18 的双向合计并假设两向相同，算术折合单向分别为 900 GB/s、128 GB/s。整 HGX 的 14.4 TB/s 单列。 | 折算无 sender/receiver、工作集和拥塞保证；勿与 local TMA 138.71、remote TMA 30.24 GB/s 互代。 | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5) #page=5；单 GPU Interconnect / 平台 Total NVLink Switch Bandwidth |
| <a id="v-5adcfa602a15"></a>10 RU 风冷、8 个 GPU；GPU 到 ConnectX-8 直接走 PCIe Gen6，NIC 标称 800 Gb/s；8 GPU 经第 5 代 NVLink Switch，整机总 14.4 TB/s。 | 800 Gb/s 是适配器网络速率，不能和 GPU NVLink、host DMA 速率混用。 | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/reof7qjn8r1ht44ud4qc1gt7twrs6x1w.pdf#page=14) #page=13；GPU tray、ConnectX-8；#page=14 Conclusion |
| <a id="v-f9fee29afc1f"></a>GPU0–3 一侧对应 CPU0，GPU4–7 对应 CPU1；图示每卡关联一个 ConnectX-8；八 GPU 各连接两颗 NVSwitch。 | 仅 DGX 标准配置。原机 GPU 编号、NUMA、PCIe 链路协商与 peer 路由须查同机。 | [厂商原列](https://docs.nvidia.com/dgx/dgxb300-user-guide/_images/dgx-b300-system-topology.png) 源图（见 intro#dgx-b300-system-topology）；实读图例 PCIe Gen6/5 与两色 NVLink 连接 |
| <a id="v-62575cd2efdc"></a>P2P status OK/OK status | GPU0→GPU1 和回程 OK, topo -m exit 255; 2×18 link status entries, 53.125 GB/s/link；状态不是复制实验的实传速率 &#124; 完整主机拓扑未知；本部署方向由矩阵给出 | [发布者原件](https://github.com/gpu004/napkin-math-gpu/tree/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7) nvidia-smi topo -m / topo -p2p n / nvlink -s |

<a id="details-memory"></a>

### 显存与带宽 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#memory)

<a id="reading-capacity"></a>

HGX B300 的单 GPU 资料列 270 GB HBM3E。同一表的 GB300 NVL72 单 GPU 列为 279 GB。MIG 620 的 B300 288 GB 产品与 DGX B300 用户指南的 8×288 GB 分列。Moral 与 gpu004 各报 287,416,123,392 B，CycleScope 五个同 blob 的示例报 287,428,640,768 B。 两可见值相差 12,517,376 B（11.9375 MiB），分别约 267.6771、267.6888 GiB。ATH 的 287 沿字段原单位 GB。7g.269gb 为 MIG profile 名。本批没有同板/同驱动 ECC、MIG、保留量与物理容量的配对定义。

<a id="reading-hbm-bw"></a>

HGX B300 单 GPU 标称 7.7 TB/s。同页 GB300 NVL72 为 8 TB/s。ATH 的接口频率推导约 7.67 TB/s，另有持续读字段 6,784 GB/s。H1 历史 B300 参考模型用 8.0 TB/s。 复制的有效字节、DRAM 读写计数、实际 kernel 用时与额定分母须分别保留。历史资料与另一产品数值相同不足以确认其来自该产品。

<a id="result-hbm"></a>

HGX 单卡 270 GB、7.7 TB/s；DGX 指南 8×288 GB、2.3 TB，DGX 数据表 2.1 TB；MIG 产品 288GB、7g.269gb；两公开实例各 287416123392 B 额定容量、profile 名和实际 device-visible 全局内存。发布表、device__attribute、napkin 元数据。可见 287.416123392 GB，267.677 GiB（约）；ATH 287 沿原单位。来源未给 270 与 288 间 ECC/MIG/SKU 转换因果

<a id="result-external-visible"></a>

五份 CycleScope 都给 287428640768 B、132644864 B L2、148 SM；Moral 与 gpu004 各报 287416123392 B。两值差 12517376 B 各 capture 的 total_mem_bytes，Moral report 的 device_visible_bytes，gpu004 主快照 memory_bytes。每例设备元数据或设备查询；5 个 case 不等于5台不同主机。这项差值仅描述报数，不推导 SKU/ECC/MIG；设备名相同也不能对齐私有 L20D。标称规格仍用 hbm

[额定与实取流量的比较](../../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#gemm-hot)

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-ea39ffe086a8"></a>B300 | VRAM | Value = 288 GB HBM3e (8 stacks, 12-high) | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Memory Specifications · [hardware_specs_b300.md L37](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L37) |
| <a id="v-2cd65b682f56"></a>B300 | Memory Interface | Value = 4096-bit | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Memory Specifications；历史 4096-bit；Moral 公开实例 global_memory_bus_width 字段为 7680。 · [hardware_specs_b300.md L38](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L38) |
| <a id="v-f6ad35f91b5f"></a>B300 | Memory Bandwidth | Value = 8.0 TB/s | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Memory Specifications；历史模型用 8.0 TB/s；HGX 单 GPU 额定 7.7 TB/s。 规格或系统对照见 H13。 · [hardware_specs_b300.md L39](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L39) |
| <a id="v-a34e74b03caf"></a>B300 | VRAM | B300 (GB300 / sm_103) = 288 GB HBM3e | B300 vs B200 Key Differences · [hardware_specs_b300.md L70](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L70) |
| <a id="v-d44379cdc72d"></a>B300 | Memory capacity | SM103 (B300 Blackwell Ultra) = 288 GB | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L112](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L112) |
| <a id="v-1160c912989f"></a>Blackwell Ultra / SM103 | HBM3e | Size = 288 GB (8 stacks, 12-high)；Bandwidth/Latency = 8.0 TB/s | Blackwell Ultra Architecture Key Parameters (sm_103) / Memory Hierarchy；50% more capacity than B200; same bandwidth · [hardware_specs_b300.md L128](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L128) |

<details>
<summary>这台设备模型中的组件负责什么</summary>

| 模型内标识 | 组件的技术作用与取证边界 | 正式原键 |
| --- | --- | --- |
| <a id="v-e5f16a5b47ba"></a>`gpu.copy_engine` | DMA 路径承担 host/device 和 peer 拷贝。旧文约 775 GB/s 属特定 P2P 拷贝，选行还需核 CE/SM、方向和载荷。 | `get n:gpu.copy_engine` |
| <a id="v-d09593ffc581"></a>`gpu.hbm_controller` | HBM 访问经过控制器，具体 channel 地址映射及启用堆栈数在该拓扑中待核。 | `get n:gpu.hbm_controller` |
| <a id="v-6cdb2f94ac1f"></a>`gpu.hbm_controller.hbm_stack` | ATH 以 287 GB 报告容量，按 7680 bit×3996 MHz×2÷8 推出约 7.67 TB/s，持续读探针约 6.78 TB/s。保留观测、计算与产品额定 7.7 TB/s 三种条件。 | `get n:gpu.hbm_controller.hbm_stack` |
| <a id="v-6d6f5f5547ce"></a>`gpu.l2_cache` | L2 全 GPU 可见。A100/H100 dual 对照与 B300 四分区模型按代际署名；B300 该页把四分区明标暂定。 | `get n:gpu.l2_cache` |
| <a id="v-4022dbc13df2"></a>`gpu.l2_cache.l2_partition` | ATH 模型暂列四个 L2 分区、跨区惩罚估计约 150–250 cycle；归属和时钟条件须用探针确认。设备的 slice 数不等同于这四个逻辑分区。 | `get n:gpu.l2_cache.l2_partition` |
| <a id="v-9f45088d2540"></a>`gpu.l2_residency_controller` | access policy window 与 cache policy 可提高数据保留优先级；驻留受并发工作集和设备可用空间约束。 | `get n:gpu.l2_residency_controller` |
| <a id="v-50f9903a8785"></a>`gpu.mmu` | 地址转换由 MMU/TLB 模型承担，普通 load 与 TMA 的虚址行为应按各自访问模式量。 | `get n:gpu.mmu` |
| <a id="v-fcc6b0def5e7"></a>`gpu.mmu.tlb` | 普通地址和 TMA 地址均涉及翻译。前代 A100 的 14 组及约 2 GB 线索不直接填入 B300 容量。 | `get n:gpu.mmu.tlb` |
| <a id="v-8a28ba6216b9"></a>`gpu.nvlink_controller` | 原作者以 18×53.125 推出单向 956.25 GB/s；原厂架构按 18×100 GB/s 双向标称。CE、peer TMA 与 LD/ST 的有效载荷和并发各异，实际吞吐各归相应格。 | `get n:gpu.nvlink_controller` |
| <a id="v-2765396a6e8e"></a>`gpu.xbar` | 组件模型用 SM↔L2 的互连解释远近惩罚；四分区和 150–250 cycle 数依原模型/计时核实。 | `get n:gpu.xbar` |

</details>

<details>
<summary>组件之间传递什么或同步什么</summary>

| 起点 | 关系和全部具名端点 | 正式原键 |
| --- | --- | --- |
| <a id="v-e7c45b7569ef"></a>`gpu.copy_engine` | 与对方双向连接 gpu.hbm_controller.hbm_stack、gpu.nvlink_controller、pcie。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.copy_engine~bidi~gpu.hbm_controller.hbm_stack` · `get n:gpu.copy_engine~bidi~gpu.hbm_controller.hbm_stack#1` · `get n:gpu.copy_engine~bidi~gpu.nvlink_controller` · `get n:gpu.copy_engine~bidi~pcie` |
| <a id="v-07c14aba7d3d"></a>`gpu.hbm_controller` | 与对方双向连接 gpu.hbm_controller.hbm_stack。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.hbm_controller~bidi~gpu.hbm_controller.hbm_stack` |
| <a id="v-5728b2e8326a"></a>`gpu.hbm_controller` | 包含 gpu.hbm_controller.hbm_stack。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.hbm_controller~contains~gpu.hbm_controller.hbm_stack` |
| <a id="v-29ea3b00e32a"></a>`gpu.l2_cache.l2_partition` | 与对方双向连接 gpu.hbm_controller。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.l2_cache.l2_partition~bidi~gpu.hbm_controller` · `get n:gpu.l2_cache.l2_partition~bidi~gpu.hbm_controller#1` |
| <a id="v-50ce521bd478"></a>`gpu.l2_cache` | 包含 gpu.l2_cache.l2_partition。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.l2_cache~contains~gpu.l2_cache.l2_partition` |
| <a id="v-85a77facc021"></a>`gpu.l2_residency_controller` | 控制 gpu.l2_cache。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.l2_residency_controller~controls~gpu.l2_cache` · `get n:gpu.l2_residency_controller~controls~gpu.l2_cache#1` |
| <a id="v-d12ba4e477c6"></a>`gpu.mmu` | 包含 gpu.mmu.tlb。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.mmu~contains~gpu.mmu.tlb` |
| <a id="v-b971ebeada77"></a>`gpu.nvlink_controller` | 与对方双向连接 gpu.l2_cache、pcie。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.nvlink_controller~bidi~gpu.l2_cache` · `get n:gpu.nvlink_controller~bidi~gpu.l2_cache#1` · `get n:gpu.nvlink_controller~bidi~pcie` |
| <a id="v-90387832cd05"></a>`gpu.xbar` | 与对方双向连接 gpu.l2_cache.l2_partition。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu.xbar~bidi~gpu.l2_cache.l2_partition` · `get n:gpu.xbar~bidi~gpu.l2_cache.l2_partition#1` |
| <a id="v-acfe06d64658"></a>`gpu` | 包含 gpu.copy_engine、gpu.hbm_controller、gpu.l2_cache、gpu.l2_residency_controller、gpu.mmu、gpu.nvlink_controller、gpu.xbar。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:gpu~contains~gpu.copy_engine` · `get n:gpu~contains~gpu.hbm_controller` · `get n:gpu~contains~gpu.l2_cache` · `get n:gpu~contains~gpu.l2_residency_controller` · `get n:gpu~contains~gpu.mmu` · `get n:gpu~contains~gpu.nvlink_controller` · `get n:gpu~contains~gpu.xbar` |
| <a id="v-c14c039a94fa"></a>`pcie` | 与对方双向连接 gpu.l2_cache。本条来自该版组件拓扑，带宽与延迟须回相应路径的计时工况。 | `get n:pcie~bidi~gpu.l2_cache` · `get n:pcie~bidi~gpu.l2_cache#1` |

</details>

**原厂单 GPU 规格**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="gpu-b973200808e3"></a>HGX B300，Individual Blackwell Ultra GPU Specifications | 270 GB HBM3E，7.7 TB/s；TDP 可配置至 1,100 W。 GB；TB/s；W | HGX B300，Individual Blackwell Ultra GPU Specifications；原厂单 GPU 规格；#page=5；单 GPU GPU Memory；Bandwidth、Max Thermal Design Power / HGX B300 | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5) |

<details>
<summary>采集实例或工作负载</summary>

Moral 的 `campaign-1/ncu/00_ldgsts_s2_bif16.ncu-rep`，同名 CSV 第 3 行，列号从 1 计。 Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 34/34 同一研究机报告、原 CSV 与重导入一致；设备级字段 [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz)

| NCU 设备字段 | 报告值 | CSV 列 |
| --- | --- | --- |
| <a id="v-2ab304692f4b"></a>device__attribute_can_map_host_memory | 1.00 CSV 单位行为空 | 17 |
| <a id="v-64ab84706f6f"></a>device__attribute_can_use_64_bit_stream_mem_ops | 1.00 CSV 单位行为空 | 19 |
| <a id="v-9c8ba22ae526"></a>device__attribute_can_use_64_bit_stream_mem_ops_v1 | 0.00 CSV 单位行为空 | 20 |
| <a id="v-efa3c54f94e7"></a>device__attribute_can_use_stream_mem_ops_v1 | 0.00 CSV 单位行为空 | 22 |
| <a id="v-ac6fb6d57aac"></a>device__attribute_deferred_mapping_cuda_array_supported | 1.00 CSV 单位行为空 | 37 |
| <a id="v-48ac547290e8"></a>device__attribute_direct_managed_mem_access_from_host | 0.00 CSV 单位行为空 | 39 |
| <a id="v-ee3440afecb1"></a>device__attribute_ecc_enabled | 1.00 CSV 单位行为空 | 42 |
| <a id="v-2bc9fd8aa2dd"></a>device__attribute_fb_bus_width | 7680.00 CSV 单位行为空；bit（设备属性） | 43 |
| <a id="v-3cc26ac62e20"></a>device__attribute_fbp_count | 16.00 CSV 单位行为空 | 44 |
| <a id="v-aeefba6f6671"></a>device__attribute_global_memory_bus_width | 7680.00 CSV 单位行为空；bit（设备属性） | 47 |
| <a id="v-d258d71103d5"></a>device__attribute_managed_memory | 1.00 CSV 单位行为空 | 79 |
| <a id="v-23631996cf69"></a>device__attribute_max_pitch | 2147483647.00 CSV 单位行为空 | 93 |
| <a id="v-3ce62f4b4742"></a>device__attribute_mem_sync_domain_count | 4.00 CSV 单位行为空 | 144 |
| <a id="v-7817cbd43072"></a>device__attribute_memory_pools_supported | 1.00 CSV 单位行为空 | 146 |
| <a id="v-9c88a8415887"></a>device__attribute_pageable_memory_access | 1.00 CSV 单位行为空 | 157 |
| <a id="v-0dd638b09356"></a>device__attribute_pageable_memory_access_uses_host_page_tables | 0.00 CSV 单位行为空 | 158 |
| <a id="v-969a95629120"></a>device__attribute_sparse_cuda_array_supported | 1.00 CSV 单位行为空 | 167 |
| <a id="v-5c73c27ba14c"></a>device__attribute_surface_alignment | 512.00 CSV 单位行为空 | 169 |
| <a id="v-2cf221ce1b8b"></a>device__attribute_texture_alignment | 512.00 CSV 单位行为空 | 172 |
| <a id="v-18f4832716b8"></a>device__attribute_texture_pitch_alignment | 32.00 CSV 单位行为空 | 173 |
| <a id="v-72079c3e4c41"></a>device__attribute_total_constant_memory | 65536.00 CSV 单位行为空；byte（字段定义） | 174 |
| <a id="v-8a532c802ab2"></a>device__attribute_total_memory | 287416123392.00 CSV 单位行为空；byte（字段定义） | 175 |

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-aa8d2d21eded"></a>visible_bytes | 287416123392 B | NVIDIA B300 SXM6 AC；2026-10-12T22:50:21Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/b300.measured.json) `/ (visible_bytes)` |
| <a id="v-798e81749403"></a>visible_bytes | 287416123392 B | NVIDIA B300 SXM6 AC；2026-11-05T23:44:00Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234400Z-ta-01M6Q1BPGET0ETMDBH4WR5Q56R.json) `/measured (visible_bytes)` |
| <a id="v-76e350042ecb"></a>visible_bytes | 287416123392 B | NVIDIA B300 SXM6 AC；2026-11-05T23:46:50Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234650Z-ta-01M6Q1HEMPAX3R3FWZM43NG4KR.json) `/measured (visible_bytes)` |
| <a id="v-c91abbaa2bf8"></a>visible_bytes | 287416123392 B | NVIDIA B300 SXM6 AC；2026-11-05T23:46:52Z；driver 610.57.04；CUDA 12.9 | [gpu004 原运行](https://github.com/gpu004/napkin-math-gpu/blob/f2b4f8fbb8ac1316f339a34f75c254aac5bd7bd7/profiles/repeats/b300/2026-11-05T234652Z-ta-01M6Q1HFDMYN52R84H4Y878ARR.json) `/measured (visible_bytes)` |
| <a id="v-6e694e399691"></a>total_mem_bytes | 287428640768 byte（字段定义） | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/total_mem_bytes` |

</details>

**历史字段**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-6095c7f58ac1"></a>capacity_gb | 288 GB | b300；arch=blackwell-ultra; sm_arch=sm_103; cc=10.3 | [b300.json L79](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L79-L79) |

**原件的适用条件**

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-1b9e3c098dbb"></a>270 GB HBM3E，7.7 TB/s；TDP 可配置至 1,100 W。 | 发布表未说明 270 与 CUDA bytes 的换算，TDP 未给运行时电力和频率。 | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5) #page=5；单 GPU GPU Memory &#124; Bandwidth、Max Thermal Design Power / HGX B300 |

<a id="details-on-chip-memory"></a>

### 片上存储 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#on-chip-memory)

<a id="reading-bus-l2"></a>

Moral 与 CycleScope 都给 7,680 bit 内存接口和 132,644,864 B L2，即 126.5 MiB。H1 旧档则写 4,096 bit、126 MB。 缺旧值的实物、精确 L2 口径或另一 SKU 证据。不据此重命名历史卡。

<details>
<summary>历史规格</summary>

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-291603109fc7"></a>B300 | L2 Cache | Value = 126 MB | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Memory Specifications；旧 MB 与 132644864 B 的设备字段单位不同；后者为 126.5 MiB。 · [hardware_specs_b300.md L40](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L40) |
| <a id="v-cc0d7eb48281"></a>B300 | Register File per SM | Value = 256 KB | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units · [hardware_specs_b300.md L60](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L60) |
| <a id="v-dc1de6c97111"></a>B300 | L1 | Shared Memory per SM / Value = Not published on the cited DGX B300 product page; query the CUDA device attribute at runtime instead of reusing SM120's 128 KB value B, KB | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units · [hardware_specs_b300.md L61](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L61) |
| <a id="v-f5695707d6d3"></a>B300 | Total Register File | Value = 40,960 KB | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Compute Units · [hardware_specs_b300.md L62](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L62) |
| <a id="v-4df1e5b26a7d"></a>Blackwell Ultra / SM103 | Register File per SM | Value = 256 KB | Blackwell Ultra Architecture Key Parameters (sm_103) / Execution Units；Core constraint for register pressure and occupancy · [hardware_specs_b300.md L100](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L100) |
| <a id="v-7084f4a613ce"></a>Blackwell Ultra / SM103 | Max Registers per Thread | Value = 255 | Blackwell Ultra Architecture Key Parameters (sm_103) / Execution Units；Register spill threshold · [hardware_specs_b300.md L101](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L101) |
| <a id="v-ccc4a4e62f97"></a>Blackwell Ultra / SM103 | L1 | Shared Memory per SM / Value = Verify with the CUDA device attributes for the deployed B300 | Blackwell Ultra Architecture Key Parameters (sm_103) / Execution Units；The cited SM100 and SM120 limits must not be silently reused for SM103 · [hardware_specs_b300.md L102](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L102) |
| <a id="v-2666ffb89031"></a>B300 | TMEM | SM103 (B300 Blackwell Ultra) = Supported | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L115](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L115) |
| <a id="v-eb227d930a0c"></a>Blackwell Ultra / SM103 | Shared Memory | Size = Runtime-reported SM103 value；Bandwidth/Latency = High throughput Bandwidth/Latency | Blackwell Ultra Architecture Key Parameters (sm_103) / Memory Hierarchy；Query capacity before selecting pipeline depth · [hardware_specs_b300.md L125](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L125) |
| <a id="v-01f6848966e1"></a>Blackwell Ultra / SM103 | L1/TEX Cache | Size = Shares physical SRAM with Shared Memory；Bandwidth/Latency = Medium Bandwidth/Latency | Blackwell Ultra Architecture Key Parameters (sm_103) / Memory Hierarchy；Automatic caching of global loads · [hardware_specs_b300.md L126](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L126) |
| <a id="v-fd30082bb6a7"></a>Blackwell Ultra / SM103 | L2 Cache | Size = 126 MB；Bandwidth/Latency = Medium Bandwidth/Latency | Blackwell Ultra Architecture Key Parameters (sm_103) / Memory Hierarchy；Very large L2 benefits working set locality · [hardware_specs_b300.md L127](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L127) |

</details>

**原厂架构资源上限**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-030072f30820"></a>CC 10.x | 每 SM 与每 block 均最多 64 K × 32-bit 寄存器；每线程最多 255。SM 共享内存 228 KB，单 block 227 KB；bank 32；统一数据缓存 256 KB，可配置 SMEM carveout。 32-bit 寄存器；KB；bank 数 | CC 10.x；原厂架构资源上限；#compute-capabilities-table-memory-information-per-compute-capability；#compute-capabilities-table-shared-memory-capacity-per-compute-capability | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-shared-memory-capacity-per-compute-capability) |

**采集实例或工作负载**

Moral 的 `campaign-1/ncu/00_ldgsts_s2_bif16.ncu-rep`，同名 CSV 第 3 行，列号从 1 计。 Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 34/34 同一研究机报告、原 CSV 与重导入一致；设备级字段 [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz)

| NCU 设备字段 | 报告值 | CSV 列 |
| --- | --- | --- |
| <a id="v-0b3709c4c0ba"></a>device__attribute_global_l1_cache_supported | 1.00 CSV 单位行为空 | 46 |
| <a id="v-24e1bf117c17"></a>device__attribute_l2_cache_size | 132644864.00 CSV 单位行为空；byte（字段定义） | 74 |
| <a id="v-0055897d3416"></a>device__attribute_l2s_count | 192.00 CSV 单位行为空 | 75 |
| <a id="v-4cbf95c72066"></a>device__attribute_local_l1_cache_supported | 1.00 CSV 单位行为空 | 78 |
| <a id="v-e077903234da"></a>device__attribute_max_persisting_l2_cache_size | 82903040.00 CSV 单位行为空；byte（字段定义） | 92 |
| <a id="v-0f72d389dce6"></a>device__attribute_num_l2s_per_fbp | 12.00 CSV 单位行为空 | 153 |

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-f4550d292b60"></a>l2_cache_bytes | 132644864 byte（字段定义） | NVIDIA B300 SXM6 AC；两版本字段 driver_version/cuda_version 均为 13.2，不能解读为 Linux 驱动分支。 | `8cc965b1593e5e050b178bb62fbbdc9be0d184e8:examples/captures/blackwell/CUF-DSL-DENSE-F16-2CTA-C02/device.json#/l2_cache_bytes` |

**历史字段**

适用范围：b300；arch=blackwell-ultra; sm_arch=sm_103; cc=10.3

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-b6755a2825c3"></a>l2_cache_mb | 126 MB | [b300.json L80](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L80-L80) |
| <a id="v-6e2e7138ef2b"></a>register_file_kb_per_sm | 256 KB/SM | [b300.json L93](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L93-L93) |
| <a id="v-4e1305640304"></a>shared_memory_kb_per_sm | None KB/SM | [b300.json L94](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L94-L94) |
| <a id="v-619a882f3764"></a>register_file_kb_total | 40960 KB | [b300.json L95](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L95-L95) |
| <a id="v-28b7c7972c21"></a>shared_memory_kb_per_sm | 源缺；部署时查询设备属性 KB/SM | [b300.json L99](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L99-L99) |

**原件的适用条件**

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-885606b6c5a9"></a>每 SM 与每 block 均最多 64 K × 32-bit 寄存器；每线程最多 255。SM 共享内存 228 KB，单 block 227 KB；bank 32；统一数据缓存 256 KB，可配置 SMEM carveout。 | KB 按原表；脚注 3 要求超过 48 KB/block 时采用动态共享内存并显式 opt-in。上限不能直接替代 kernel 分配数。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-shared-memory-capacity-per-compute-capability) #compute-capabilities-table-memory-information-per-compute-capability；#compute-capabilities-table-shared-memory-capacity-per-compute-capability |
