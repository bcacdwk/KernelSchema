# B300 · SM 模型、两 CTA 协作与精度怎样影响峰值分母？

实机测值、软件模型与系列规格在各表带有来源。双 CTA 的操作数分布、线程束发射、FP4 的 scale 和操作数来源分别选择。 [B300 九项规格](../../../hardware/nvidia/B300_hardware_datasheet.md) · [Wiki 入口](../../../README.md)

双 SM 的一项协作 GEMM 记录 1.18× 加速，另列 L2 read 比 0.78。相同标签下的平方形流量折算系数为 1.33，原字段标为推导。改 tile 或地址映射时要核实际分享的 A/B 数据。[实机加速](#v-ce134c205d7f) · [L2 读量比](#v-d925207362e0) · [形状与流量换算](#v-242cafcfd00e)

<a id="comparison"></a>

### 原架构对照

<details>
<summary>历史规格</summary>

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-7627c9730f92"></a>B300 vs B200 Key Differences | VRAM | Delta = +60% | B300 vs B200 Key Differences · [hardware_specs_b300.md L70](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L70) |
| <a id="v-1c8d132c0376"></a>B300 vs B200 Key Differences | FP4 Peak (dense) | Delta = +50% | B300 vs B200 Key Differences · [hardware_specs_b300.md L71](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L71) |
| <a id="v-ba5d97e27d2e"></a>B300 vs B200 Key Differences | FP4 Peak (sparse) | Delta = Same | B300 vs B200 Key Differences · [hardware_specs_b300.md L72](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L72) |
| <a id="v-36b555ae1b65"></a>B300 vs B200 Key Differences | FP16/BF16 Tensor | Delta = Same | B300 vs B200 Key Differences · [hardware_specs_b300.md L73](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L73) |
| <a id="v-42e456a7dc7f"></a>B300 vs B200 Key Differences | FP8 Tensor | Delta = Same | B300 vs B200 Key Differences · [hardware_specs_b300.md L74](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L74) |
| <a id="v-de518d1b1a7a"></a>B300 vs B200 Key Differences | INT8 Tensor | Delta = −95.8%; Blackwell Ultra prioritizes FP4 rather than INT8 | B300 vs B200 Key Differences · [hardware_specs_b300.md L75](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L75) |
| <a id="v-bdbd8a6dc599"></a>B300 vs B200 Key Differences | FP32 CUDA | Delta = Same | B300 vs B200 Key Differences · [hardware_specs_b300.md L76](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L76) |
| <a id="v-5de89876a1a3"></a>B300 vs B200 Key Differences | FP64 CUDA | Delta = −96.6% (inference-optimized) | B300 vs B200 Key Differences · [hardware_specs_b300.md L77](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L77) |
| <a id="v-0b8ba94da6af"></a>B300 vs B200 Key Differences | PCIe | Delta = Verify against the deployed platform documentation | B300 vs B200 Key Differences · [hardware_specs_b300.md L78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L78) |
| <a id="v-7c395d5c13d2"></a>B300 vs B200 Key Differences | TDP | Delta = Power limits are platform-specific | B300 vs B200 Key Differences · [hardware_specs_b300.md L79](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L79) |
| <a id="v-0870c9adecd9"></a>B300 vs B200 Key Differences | Cooling | Delta = Mandatory liquid cooling | B300 vs B200 Key Differences；原比较行对液冷作了普遍化推断；DGX 标准系统资料明确风冷。 · [hardware_specs_b300.md L80](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L80) |
| <a id="v-2a49fc69c9ff"></a>B300 vs B200 Key Differences | Compute Capability | Delta = Minor arch revision | B300 vs B200 Key Differences · [hardware_specs_b300.md L81](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L81) |
| <a id="v-960038c3c00b"></a>Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) | FP4 Tensor throughput | Optimization Implication = B300 has +50% FP4 dense throughput | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L109](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L109) |
| <a id="v-dcd2f37f9135"></a>Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) | FP64 CUDA throughput | Optimization Implication = B300 NOT suitable for FP64 HPC | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L110](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L110) |
| <a id="v-4a1a55677682"></a>Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) | FP32 CUDA throughput | Optimization Implication = Same | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L111](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L111) |
| <a id="v-dffa0689277a"></a>Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) | Memory capacity | Optimization Implication = B300 fits larger models without sharding | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L112](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L112) |
| <a id="v-0873ec8bdfad"></a>Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) | PCIe generation | Optimization Implication = Verify the host interface exposed by the deployed platform | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L113](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L113) |
| <a id="v-2056e0f74b2a"></a>Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) | tcgen05.mma | UMMA / Optimization Implication = Same Tensor Core instruction path | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L114](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L114) |
| <a id="v-6e41a979a195"></a>Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) | TMEM | Optimization Implication = Accumulators in Tensor Memory | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L115](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L115) |
| <a id="v-b1a16e41063b"></a>Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) | TMA | Optimization Implication = Bulk global-to-shared memory transfers | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L116](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L116) |

</details>

<a id="details-compute"></a>

### 执行单元与算术精度 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#compute)

<a id="reading-fp32-fp64"></a>

HGX B300 单 GPU 的 FP32 为 75 TFLOPS，八卡 600÷8 得到同值。该列的 FP64/FP64 Tensor Core 合列为 1.2 TFLOPS，旧档的 FP64 项为 1.25。GB300 NVL72 相邻单 GPU 列是 FP32 80、FP64 合列 1.3 TFLOPS。 CC 表的 64∶1 限非 Tensor FP32∶FP64。合列不足以认定专门 FP64 Tensor 管线。

<a id="result-fp32"></a>

单卡 75 TFLOPS；八卡 600 TFLOPS；旧稿 600÷8=75 FP32 CUDA 峰值。单卡原表；八卡厂商总量；旧档均摊。单卡主引 H06，H05 与 H1 保留推导链；持续时钟/单指令速度另证

**历史规格**

**B300**

| 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- |
| <a id="v-38293c858431"></a>FP64 (CUDA Core) | Peak TFLOPS / TOPS = 1.25 TFLOPS；With 2:4 Sparsity = 原列 — | NVIDIA B300 Data Center GPU (GB300 / sm_103)；历史整机均摊 1.25，HGX 单卡原表合列 FP64/FP64 Tensor Core 1.2 TFLOPS。 规格或系统对照见 H12。；Compatibility only; inference-optimized design minimizes FP64 · [hardware_specs_b300.md L25](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L25) · [FP64 dense，cuda-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L20](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L20-L20) |
| <a id="v-5467b852615e"></a>FP32 (CUDA Core) | Peak TFLOPS / TOPS = 75 TFLOPS；With 2:4 Sparsity = 原列 — | NVIDIA B300 Data Center GPU (GB300 / sm_103)；600÷8 的历史均摊；HGX 单 GPU 另有 75 TFLOPS。 规格或系统对照见 H06。；Official HGX B300 total (600 TFLOPS / 8 GPUs) · [hardware_specs_b300.md L26](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L26) · [FP32 dense，cuda-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L28](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L28-L28) |
| <a id="v-c50307f1212b"></a>FP32 CUDA | B300 (GB300 / sm_103) = 75 TFLOPS | B300 vs B200 Key Differences · [hardware_specs_b300.md L76](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L76) |
| <a id="v-a8ffc555939e"></a>FP64 CUDA | B300 (GB300 / sm_103) = 1.25 TFLOPS | B300 vs B200 Key Differences · [hardware_specs_b300.md L77](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L77) |
| <a id="v-6252e4f10e08"></a>FP64 CUDA throughput | SM103 (B300 Blackwell Ultra) = 1.25 TFLOPS | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L110](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L110) |
| <a id="v-709ae19abaed"></a>FP32 CUDA throughput | SM103 (B300 Blackwell Ultra) = 75 TFLOPS | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L111](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L111) |

**原厂单 GPU 规格**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="gpu-7136ac7dd183"></a>Individual Blackwell Ultra GPU Specifications / HGX B300 | FP32 75 TFLOPS；此行未列 Tensor 或 sparsity 脚注。 TFLOPS | Individual Blackwell Ultra GPU Specifications / HGX B300；原厂单 GPU 规格；#page=5；Individual Blackwell Ultra GPU Specifications / FP32 / HGX B300 | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5) |

**原件的适用条件**

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-83ef72542b3a"></a>FP32 75 TFLOPS；此行未列 Tensor 或 sparsity 脚注。 | 归于该表的 HGX B300 单 GPU。未给基频、boost、持续功耗和实机时钟；勿用额定峰值回算具体 SM 数。 | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5) #page=5；Individual Blackwell Ultra GPU Specifications / FP32 / HGX B300 |

**SFU 吞吐的归一分母**

| 测量对象 | 原定量字段 | 原实验给出的分母与用途 | 正式查询 |
| --- | --- | --- | --- |
| <a id="sfu-throughput-per-sm"></a>SFU，近饱和测量 | throughput_per_cycle = 16，get 未另列 unit | 2026-07-09 的 compute_throughput_fp32_fp64_int_sfu 来源给 achieved **15.84/cyc/SM**，约为 **16/cyc/SM**。SFU 的组件路径经过 subpartition，原实测按每个完整 SM 归一。估算整机时采用实际活跃 SM 数；单条 MUFU 的依赖延迟须另按指令查。 | `get q:l2/gpu.gpc.tpc.sm.subpartition.sfu%2Ethroughput_per_cycle` |

<a id="cross-architecture-peaks"></a>

### 跨架构代码采用的峰值

**参数选择**

原条件与窗口：精度/架构的来源字面量；由 derive 的具体形式计算整卡上限。

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-65d7d968e2d7"></a>`get q:xarch/sm_100/tensor_peak_tflops.bf16` | 2250.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-7e9ed239dd59"></a>`get q:xarch/sm_100/tensor_peak_tflops.fp16` | 2250.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-f19faa743e2f"></a>`get q:xarch/sm_100/tensor_peak_tflops.fp4` | 9000.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-3f5663a3e7bb"></a>`get q:xarch/sm_100/tensor_peak_tflops.fp8` | 4500.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-87f90ee05db6"></a>`get q:xarch/sm_100/tensor_peak_tflops.nvfp4` | 9000.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-17aef0b75c15"></a>`get q:xarch/sm_100/tensor_peak_tflops.tf32` | 1125.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |

**参数选择**

原条件与窗口：精度/架构的来源字面量；由 derive 的具体形式计算整卡上限。

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-2f6c2d13169e"></a>`get q:xarch/sm_80/tensor_peak_tflops.bf16` | 312.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-fb18b1285c49"></a>`get q:xarch/sm_80/tensor_peak_tflops.fp16` | 312.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-ed561ea984bd"></a>`get q:xarch/sm_80/tensor_peak_tflops.tf32` | 156.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |

**参数选择**

原条件与窗口：精度/架构的来源字面量；由 derive 的具体形式计算整卡上限。

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-0cb595179a2e"></a>`get q:xarch/sm_89/tensor_peak_tflops.bf16` | 366.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-9a1dbd6e0c8d"></a>`get q:xarch/sm_89/tensor_peak_tflops.fp16` | 366.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-2eb359aaf5ee"></a>`get q:xarch/sm_89/tensor_peak_tflops.fp8` | 733.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-5076854ccfd9"></a>`get q:xarch/sm_89/tensor_peak_tflops.tf32` | 183.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |

**参数选择**

原条件与窗口：精度/架构的来源字面量；由 derive 的具体形式计算整卡上限。

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-8a706155bcf4"></a>`get q:xarch/sm_90/tensor_peak_tflops.bf16` | 989.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-3bd2796e5db8"></a>`get q:xarch/sm_90/tensor_peak_tflops.fp16` | 989.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-bd1f06142315"></a>`get q:xarch/sm_90/tensor_peak_tflops.fp8` | 1979.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-07ce74849fc3"></a>`get q:xarch/sm_90/tensor_peak_tflops.tf32` | 495.0 TFLOPS vendor-spec &#124; 原标签下的峰值来源声明；代码/跨架构表 |

<a id="instance-gpc-tpc"></a>

### 双 CTA 和 SM 子部件的模型与实测

<details>
<summary>条件、模型字段与读数</summary>

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-62cf719ad705"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.cta_pair_2sm%2Ecompute_ceiling_2sm_51pct_REFUTED` | true measured | — |
| <a id="v-229a8fc7e759"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.cta_pair_2sm%2Ecompute_ceiling_2sm_vs_1sm_ratio` | 无单标量；unknown | — |
| <a id="v-a573f706cf9a"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.cta_pair_2sm%2Eh007_net_gemm_speedup_verdict` | "CONFIRMED" measured | [B300] |
| <a id="v-ce134c205d7f"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.cta_pair_2sm%2Emeasured_speedup_b300` | 1.18 measured | — |
| <a id="v-8ffb3ac1e8e9"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.cta_pair_2sm%2Esupported` | true reference-derived | [b300] |
| <a id="v-acf87fc08f85"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.cta_pair_2sm%2Etraffic_l2read_ratio_2sm_over_1sm` | 0.78 measured | [NCU] |
| <a id="v-242cafcfd00e"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.cta_pair_2sm%2Etraffic_reduction_factor_square` | 1.33 reference-derived | — |
| <a id="v-d925207362e0"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.cta_pair_2sm%2Etraffic_sharing_mechanism_real` | true measured | [NCU] |
| <a id="v-a542f09a74d7"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.cta_pair_2sm%2Etwo_sm_atom_layout` | 该两 SM atom 对 A 的 M 和 B 的 N 各分半；两侧都持有本侧 C 的全 N，C 采用 tmem_frg_2sm。与按 N 剥半的其他 kernel 配置分列。 reference-derived | — |
| <a id="v-40363633e04f"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.operand_share_bw_bytes_per_cycle` | 11 measured | — |
| <a id="v-db822d1baf1b"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.operand_share_latency_cycles` | 223 measured | — |
| <a id="v-6f21ad477bc1"></a>`get q:l2/gpu.gpc.tpc.intra_tpc_network.protocol` | 无单标量；blocked | — |
| <a id="v-4efb4644a9b6"></a>`get q:l2/gpu.gpc.tpc.sm.collector_buffer.capacity` | 无单标量；blocked | [SASS] |
| <a id="v-38679268d5e0"></a>`get q:l2/gpu.gpc.tpc.sm.collector_buffer.present` | true reference-derived | [SASS] |
| <a id="v-f075d6e4f387"></a>`get q:l2/gpu.gpc.tpc.sm.collector_buffer.role` | 作者把 collector 描述为缓冲 MMA 源操作数的结构。是否提高吞吐应查 M077–M084 及带 B 复用的具体探针。 unknown | — |
| <a id="v-6921d4901bda"></a>`get q:l2/gpu.gpc.tpc.sm.decompression_engine.highest_throughput_format` | "ans" unknown | — |
| <a id="v-9bdcae874ffc"></a>`get q:l2/gpu.gpc.tpc.sm.decompression_engine.highest_throughput_gbps` | 747 measured | — |
| <a id="v-2704aaada98c"></a>`get q:l2/gpu.gpc.tpc.sm.decompression_engine.lowest_latency_format_100mb_ms` | 0.187 measured | — |
| <a id="v-e841dbe08f99"></a>`get q:l2/gpu.gpc.tpc.sm.decompression_engine.output_bandwidth_bound` | true reference-derived | — |
| <a id="v-afc7aed95f91"></a>`get q:l2/gpu.gpc.tpc.sm.decompression_engine.supported_formats` | [lz4, snappy, zstd, gzip, cascaded, bitcomp, ans, deflate, gdeflate] measured | — |
| <a id="v-599c35fabd03"></a>`get q:l2/gpu.gpc.tpc.sm.fence_proxy%2Ealias_cycles` | 2515 measured | — |
| <a id="v-13a2e2ca061f"></a>`get q:l2/gpu.gpc.tpc.sm.fence_proxy%2Easync_cycles` | 168 measured | — |
| <a id="v-954473c5af4f"></a>`get q:l2/gpu.gpc.tpc.sm.fence_proxy%2Etcgen05_fence_cycles` | 21 measured | — |
| <a id="v-5d4d3a15ef97"></a>`get q:l2/gpu.gpc.tpc.sm.l1_texture_cache%2Ecapacity_kb` | 256 measured | — |
| <a id="v-edbbf3c77eb1"></a>`get q:l2/gpu.gpc.tpc.sm.l1_texture_cache%2Elatency_cycles` | 38 measured | — |
| <a id="v-61932c0d378f"></a>`get q:l2/gpu.gpc.tpc.sm.l1_texture_cache%2Enote` | 这条组件记录把 L1 数据/纹理缓存与共享存储放在同一 256 KB 池中。可用 L1 的阶梯和实测转折另见 carveout 曲线。 unknown | — |
| <a id="v-0fee5a31c05e"></a>`get q:l2/gpu.gpc.tpc.sm.max_resident_warps_per_sm` | 64 measured | — |
| <a id="v-a6775c9f53b4"></a>`get q:l2/gpu.gpc.tpc.sm.mbarrier_hw.arrive_count_mode%2Eavailable` | true measured | — |
| <a id="v-d224e1ff3139"></a>`get q:l2/gpu.gpc.tpc.sm.mbarrier_hw.arrive_count_mode%2Eblock_barrier_cycles_by_nthreads` | n1024=299，n128=110，n256=136，n32=101，n512=187，n64=101 measured | — |
| <a id="v-2ddf49f4dc9a"></a>`get q:l2/gpu.gpc.tpc.sm.mbarrier_hw.commit_latency_cycles` | 56 measured | — |
| <a id="v-fc8ed1fe6da0"></a>`get q:l2/gpu.gpc.tpc.sm.mbarrier_hw.mbar_arrive_wait_roundtrip_cycles` | 56 measured | — |
| <a id="v-2e1e7fb20267"></a>`get q:l2/gpu.gpc.tpc.sm.mbarrier_hw.mbar_latency_cycles` | 26 measured | — |
| <a id="v-e50c503062f1"></a>`get q:l2/gpu.gpc.tpc.sm.mbarrier_hw.modes` | [arrive_count, transaction_count, phase_parity] unknown | — |
| <a id="v-6df1e00005da"></a>`get q:l2/gpu.gpc.tpc.sm.mbarrier_hw.tcgen05_fence_latency_cycles` | 21 measured | — |
| <a id="v-ec840716547f"></a>`get q:l2/gpu.gpc.tpc.sm.smem.async_bulk_dsmem%2Eavailable` | true measured | [2 CTA] |
| <a id="v-00a08f8e09f7"></a>`get q:l2/gpu.gpc.tpc.sm.smem.async_bulk_dsmem%2Ebandwidth_gbps` | 42 measured | — |
| <a id="v-d334a6821c0f"></a>`get q:l2/gpu.gpc.tpc.sm.smem.async_bulk_dsmem%2Eissue_latency_cycles` | 48 measured | — |
| <a id="v-8aed862e7deb"></a>`get q:l2/gpu.gpc.tpc.sm.smem.bank_stride_bytes` | 4 reference-derived | — |
| <a id="v-c932c7d8be45"></a>`get q:l2/gpu.gpc.tpc.sm.smem.banks` | 32 measured | — |
| <a id="v-674e4cf6368e"></a>`get q:l2/gpu.gpc.tpc.sm.smem.capacity_kb_per_sm` | 256 measured | — |
| <a id="v-d7921b79eb0e"></a>`get q:l2/gpu.gpc.tpc.sm.smem.encoding%2ELBO` | "主维步长" reference-derived | — |
| <a id="v-9108cf1cb3c1"></a>`get q:l2/gpu.gpc.tpc.sm.smem.encoding%2ESBO` | "次维步长" reference-derived | — |
| <a id="v-697b2e5244a2"></a>`get q:l2/gpu.gpc.tpc.sm.smem.encoding%2Ebase` | "SMEM 基址（编码后的）" reference-derived | — |
| <a id="v-71f21bd2b2ab"></a>`get q:l2/gpu.gpc.tpc.sm.smem.encoding%2Eswizzle` | 列出的 swizzle 选择为无、32 B、64 B、128 B。能否用于具体张量与布局需查描述符和对应操作的合同。 reference-derived | — |
| <a id="v-c0dccd7b1b6d"></a>`get q:l2/gpu.gpc.tpc.sm.smem.encoding%2Eversion` | "descriptor 版本" reference-derived | — |
| <a id="v-cc01fc02ae99"></a>`get q:l2/gpu.gpc.tpc.sm.smem.l1_latency_cycles` | 29 measured | — |
| <a id="v-8a1ea4517512"></a>`get q:l2/gpu.gpc.tpc.sm.smem.smem_read_bw_bytes_per_cycle_per_sm` | 90.7 measured | — |
| <a id="v-13d0718d2b48"></a>`get q:l2/gpu.gpc.tpc.sm.smem.static_default_kb` | 48 reference-derived | — |
| <a id="v-909cd1e7746e"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.fp32_pipe.ffma_per_cycle_per_sm_achieved` | 87.28 measured | — |
| <a id="v-043450922655"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.fp32_pipe.lanes_per_sm` | 128 reference-derived | — |
| <a id="v-7801000d4c11"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.fp64_pipe%2Ecount` | 2 reference-derived | — |
| <a id="v-7f0b56fb476a"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.fp64_pipe%2Enote` | 向量 FP64 管线运行 DFMA，Tensor Core 的 DMMA 是另一条路径。吞吐与 FLOP 分母沿各自探针。 unknown | — |
| <a id="v-2f14d0e89967"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.fp64_pipe%2Eops` | [fp64 add/mul/fma (CUDA core)] unknown | — |
| <a id="v-10ad8c99f0c7"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.fp64_pipe%2Ethroughput_per_cycle` | 1.68 measured | — |
| <a id="v-4c313d55fb43"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ibuffer.depth_instructions` | 无单标量；blocked | — |
| <a id="v-4044f9237278"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ibuffer.per_warp` | true reference-derived | — |
| <a id="v-b9f09b134ece"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.int_pipe.imad_per_cycle_per_sm_achieved` | 63.18 measured | — |
| <a id="v-51f204792048"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.int_pipe.int32_units_per_sm` | 64 measured | — |
| <a id="v-1c38280e0707"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.int_pipe.note` | 早期组件表用 64 对 128 lane 描述 INT/FP32 发射关系。B300 指令实测在 gap_spec_v2 的 U-1 把 IMAD 归入 fmaheavy；不要把该旧描述推广至全部整数 opcode。 unknown | — |
| <a id="v-da715dc3e341"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.l0i_cache.capacity_kb_effective` | 32 measured | — |
| <a id="v-d1fcb39e4111"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.l0i_cache.icache_miss_penalty_ratio` | 2.1 measured | — |
| <a id="v-0ecbd97547fb"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.l1_constant_cache%2Ecapacity_kb` | 2 measured | — |
| <a id="v-2dc3736eff05"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.l1_constant_cache%2Elatency_cycles` | 34 measured | — |
| <a id="v-a1afa78d8889"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.l1_constant_cache%2Enote` | "L0/L1 常量 cache(L0C)，per-subpartition" unknown | — |
| <a id="v-3c9e0e94398f"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.atomic%2Econtended_throughput_gatomics_s` | 1.57 measured | — |
| <a id="v-00a1dfcab0a3"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.atomic%2Econtention_penalty_x` | 485 measured | — |
| <a id="v-709176778d03"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.atomic%2Eglobal_atomicadd_serial_latency_cycles` | 791 measured | — |
| <a id="v-e0bc8e6c3813"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.atomic%2Eglobal_curve_gatomics_per_s_by_contention` | C1=912，C1024=35，C128=256，C16=574，C2=853，C256=140，C32=517，C4=735，C4096=14，C512=69，C64=461，C8=601，Call=1.48 measured | — |
| <a id="v-ac2432747465"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.atomic%2Eindependent_throughput_gatomics_s` | 759.5 measured | — |
| <a id="v-f6c12ed988ff"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.atomic%2Eshared_atomic_gatomics_per_s` | 9200 measured | — |
| <a id="v-3380163e8425"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing%2Ecoalesced_stride1_gbps` | 2334 measured | — |
| <a id="v-c826ce470245"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing%2Estride32_efficiency` | 0.088 measured | — |
| <a id="v-199eb6b9ea5e"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps · /value/s1 · `get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing%2Ethroughput_by_stride_gbps` | 2334 GB/s measured | — |
| <a id="v-804010b21d61"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps · /value/s16 · `get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing%2Ethroughput_by_stride_gbps` | 411 GB/s measured | — |
| <a id="v-0f861f5c960d"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps · /value/s2 · `get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing%2Ethroughput_by_stride_gbps` | 1583 GB/s measured | — |
| <a id="v-da5a5317fbe6"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps · /value/s32 · `get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing%2Ethroughput_by_stride_gbps` | 206 GB/s measured | — |
| <a id="v-11a950007a9a"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps · /value/s4 · `get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing%2Ethroughput_by_stride_gbps` | 1313 GB/s measured | — |
| <a id="v-49829349a311"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps · /value/s8 · `get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing%2Ethroughput_by_stride_gbps` | 805 GB/s measured | — |
| <a id="v-b9cd6161643d"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.cp_async_available` | true measured | — |
| <a id="v-ea620c263bca"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.cp_async_commit_wait_roundtrip_cycles` | 54.0 measured | — |
| <a id="v-741ed4f933c6"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.l1_read_bw_lower_bound_bytes_per_cyc_per_sm` | 745 measured | — |
| <a id="v-e088cd9ac4cb"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.ldmatrix_available` | true measured | [m8n8] |
| <a id="v-0c0502c4d42c"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.ldmatrix_x4_latency_cycles` | 37.0 measured | — |
| <a id="v-ffb623a06a6d"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.lsu_request_throughput_req_per_cyc_per_sm` | 45 measured | [16 warp] |
| <a id="v-a51ff650243d"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.lsu_throughput_req_per_cycle_per_sm_prior_achieved` | 18.2 measured | — |
| <a id="v-37f7bca31327"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.smem_ld_throughput_bytes_per_cycle_per_sm` | 90.7 measured | — |
| <a id="v-c7d9c7c7c2d0"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.stmatrix_available` | true measured | [m8n8, ptxas] |
| <a id="v-41028fa9169d"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.register_file.banks` | 无单标量；blocked | [SASS] |
| <a id="v-5dfa15dbc9f1"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.register_file.ffma_readport_penalty` | false measured | — |
| <a id="v-92f37451e445"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.register_file.read_ports_per_bank` | 无单标量；blocked | — |
| <a id="v-5fb5a9fbb2cf"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.register_file.regs_per_sm` | 65536 measured | — |
| <a id="v-6ea24b2aadbb"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.register_file.setmaxnreg%2Eavailable` | true measured | — |
| <a id="v-ba3c78168a44"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.register_file.setmaxnreg%2Edec_inc_pair_cycles` | 104 measured | — |
| <a id="v-ac7c403a1f85"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.register_file.size_per_sm_kb` | 256 measured | — |
| <a id="v-4280935f450c"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.register_file.write_ports_per_bank` | 无单标量；blocked | — |
| <a id="v-313cc7565ccb"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.rf_cache.capacity` | 无单标量；blocked | [SASS] |
| <a id="v-e323487b0410"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.rf_cache.present` | true measured | [SASS] |
| <a id="v-b01e2efbaa8c"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.rf_cache.role` | 操作数复用缓存是解释 RF 读取及 bank 冲突的模型。该组件页对 B300 实物是否存在仍标需复测。 unknown | — |
| <a id="v-994113f746e9"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.sfu%2Eops` | [rcp, rsqrt, sin, cos, ex2, lg2] unknown | — |
| <a id="v-3d6e8fd60104"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.shfl_sync%2Eavailable` | true measured | — |
| <a id="v-4eb24cf5f867"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.shfl_sync%2Ebfly_dep_chain_latency_cycles` | 26.0 measured | — |
| <a id="v-0a41236d5f28"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.commit_scope%2Ecovers_all_prior_uncommitted_mma` | true measured | — |
| <a id="v-862f05f462c3"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.commit_scope%2Equeue_depth_limit_upto_n32` | false measured | — |
| <a id="v-23304c2314d4"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.commit_scope%2Esingle_commit_fixed_overhead_cycles` | 342 measured | — |
| <a id="v-27054724d448"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.encoding%2EIMMA` | "整数 MMA" reference-derived | — |
| <a id="v-911827f55afb"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.encoding%2EOMMA` | "8-bit（octal）" reference-derived | — |
| <a id="v-36754974ab41"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.encoding%2Em_dim_%2F_n_dim` | "MMA tile 的 M、N 维" reference-derived | — |
| <a id="v-3264691ccd77"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.legacy_isa_on_sm103%2Emma_sp_ampere_sparse_2of4%2Eavailable` | true measured | [m16n8k32] |
| <a id="v-9a80fb366668"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.legacy_isa_on_sm103%2Emma_sp_ampere_sparse_2of4%2Eeffective_speedup_vs_dense` | 1.87 measured | [m16n8k16, m16n8k32]；["m16n8k16","m16n8k32"] |
| <a id="v-eaa071f7e04f"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.legacy_isa_on_sm103%2Emma_sync_volta_warp_mma%2Eavailable` | true measured | — |
| <a id="v-6f9bb6abfcbb"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.legacy_isa_on_sm103%2Emma_sync_volta_warp_mma%2Ecyc_per_mma_m16n8k16_bf16` | 11.25 measured | — |
| <a id="v-c1b015ecd3ff"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.legacy_isa_on_sm103%2Ewgmma_hopper_warpgroup_mma%2Eavailable` | false measured | [ptxas, sm_103a]；["ptxas","sm_103a","B300"] ["ptxas","sm_103a"] |
| <a id="v-83044e31ca6c"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Eaccumulator_halving_on_b300` | false measured | — |
| <a id="v-c1a51cfe20bc"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Emma_latency_cycles_measured_by_N%2EM128_N128` | 64.0 measured | — |
| <a id="v-8604dc235839"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Emma_latency_cycles_measured_by_N%2EM128_N16` | 45.5 measured | — |
| <a id="v-fe1a69c63c4c"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Emma_latency_cycles_measured_by_N%2EM128_N256` | 128.0 measured | — |
| <a id="v-3298287c30bb"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Emma_latency_cycles_measured_by_N%2EM128_N64` | 48.0 measured | — |
| <a id="v-ddf35a521182"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Emma_latency_cycles_measured_by_N%2Enote` | 旧模型给小 N 约 45、N128 约 64、N256 约 128 个周期，并标 N128 吞吐饱和。与 E1 的 issue 与 pipe、带 commit/wait 的真正依赖实验分别对照后引用；该字段名自身不足以确定测量窗口。 unknown | — |
| <a id="v-ecbd0485ee63"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Emma_latency_cycles_measured_by_N%2Ewithin_sm_no_pipeline` | true measured | — |
| <a id="v-2a72afc532a2"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma_sp%2Ecyc_per_mma_m128n128_k32logical` | 96 measured | [clock64] |
| <a id="v-c68e3a6bade6"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.uniform_pipe.ops` | [uniform int add/mul, uniform compare/branch, address calc] unknown | — |
| <a id="v-3cbff721076f"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.uniform_pipe.present` | true reference-derived | [SASS] |
| <a id="v-9e176e914924"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.uniform_pipe.throughput_per_cycle_per_sm` | 1.66 measured | [32warp] |
| <a id="v-e900a0ca95da"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.uniform_pipe.uniform_op_latency_cyc` | 11.5 measured | — |
| <a id="v-327c990a8a5b"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.dual_issue` | false measured | — |
| <a id="v-8a4bf0da0008"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.elect_sync_cost` | "≈free" measured | — |
| <a id="v-903f22906a04"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.encoding%2Eread%2Fwrite_barrier_index` | "记分牌屏障号" reference-derived | — |
| <a id="v-ed6581fa7e3f"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.encoding%2Ereuse` | "操作数复用缓存标志（配合 rf_cache）" reference-derived | — |
| <a id="v-1857db764696"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.encoding%2Estall_count` | "固定停顿周期数" reference-derived | — |
| <a id="v-865dcc25f0ad"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.encoding%2Ewait_barrier_mask` | "等待哪些屏障" reference-derived | — |
| <a id="v-9dfcfd15be3a"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.encoding%2Eyield` | "让出发射槽标志" reference-derived | — |
| <a id="v-84c45730d5bb"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.issue_width_per_cycle` | 1 measured | — |
| <a id="v-548dd5ca0038"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.max_warps_per_scheduler` | 16 reference-derived | — |
| <a id="v-f50afcbd4bea"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.predicate_extra_latency_cycles` | 2 measured | — |
| <a id="v-37b18e62f504"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.schedulers_per_sm` | 4 reference-derived | — |
| <a id="v-2c72e4711acd"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.scheduling_control%2Edefault_dependency_mechanism` | "scoreboard" measured | — |
| <a id="v-81c6f0da60af"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.scheduling_control%2Edepbar_only_for_async` | true measured | — |
| <a id="v-4bfdc94509bf"></a>`get q:l2/gpu.gpc.tpc.sm.subpartition.warp_scheduler.scheduling_control%2Estall_count_yield_exact_bits` | 无单标量；blocked | [CUDA 13.2] |
| <a id="v-0703ffe16d07"></a>`get q:l2/gpu.gpc.tpc.sm.tensor_cores_per_sm` | 4 reference-derived | [b300] |
| <a id="v-bb7a18053289"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.descriptor_size_bytes` | 128 measured | — |
| <a id="v-7e74043d0e51"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.latency_cycles` | 878 measured | — |
| <a id="v-6ecaf1c0a379"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.launch_latency_cycles` | 51 measured | — |
| <a id="v-f9f00290607c"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.multicast%2Eavailable` | true measured | [2 CTA] |
| <a id="v-c486897ae411"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.multicast%2Edelivers_to_all_masked_ctas` | true measured | — |
| <a id="v-91e2412277db"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.multicast_mask_semantics%2Eis_silent_wrong` | false measured | — |
| <a id="v-e9ad86e0ccfe"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.multicast_mask_semantics%2Epartial_mask_uncovered_cta_receives` | false measured | — |
| <a id="v-71d6e889d7f2"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.peak_bw_per_call_gbps` | 151.7 measured | — |
| <a id="v-bcdce8d1e39f"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.prefetch_tensor_issue_latency_cycles` | 116 measured | — |
| <a id="v-b0f77df1e3b5"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.tensormap_host_encode_us` | 0.053 measured | — |
| <a id="v-4dc8dbde9d60"></a>`get q:l2/gpu.gpc.tpc.sm.tma_engine.tensormap_setup_cycles` | 无单标量；reference-derived | [B300] |
| <a id="v-795e61e16ace"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.capacity_kb_per_sm` | 256 measured | — |
| <a id="v-e29149d51360"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.memory_interface_bits` | 1024 reference-derived | — |
| <a id="v-50a0e78fe5fa"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.multi_phase_threshold_tile_shape` | "128x128" reference-derived | — |
| <a id="v-b60fcc8ab6c1"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.optimal_tile_shape` | "64x64" reference-derived | — |
| <a id="v-21e2622ff9b1"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.read_bw_tb_per_s_per_sm` | 16.0 reference-derived | — |
| <a id="v-e9695ad3b67c"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.subpartitions` | 4 reference-derived | — |
| <a id="v-e21e73e5d4d7"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.tcgen05_cp_s2t%2Eavailable` | true measured | — |
| <a id="v-7e230d2eb803"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.tcgen05_cp_s2t%2Ebandwidth_gbps` | 115.6 measured | — |
| <a id="v-e06dc6797ae0"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.tcgen05_cp_s2t%2Ecyc_per_cp` | 72 cyc/cp measured | timing=[clock64]，dimensions=[128x256, 4KB] |
| <a id="v-947ff69464aa"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.tcgen05_cp_s2t%2Eshape` | "128x256b" measured | — |
| <a id="v-88778621e65f"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.tcgen05_ld_read_bw_tb_per_s_per_sm` | 6.56 measured | — |
| <a id="v-3e7eded5cb0a"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.tcgen05_st_write_bw_tb_per_s_per_sm` | 1.79 measured | — |
| <a id="v-291d299bd96f"></a>`get q:l2/gpu.gpc.tpc.sm.tmem.write_bw_tb_per_s_per_sm` | 8.0 reference-derived | — |

</details>

<details>
<summary>ATH 实例与模型</summary>

ATH B300 / sm_103 系列；原机/编译版本只取该键明示内容。

证据：`get q:l2/gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing%2Ethroughput_by_stride_gbps`。

| 参数或技术问题 | 值与原单位 |
| --- | --- |
| <a id="ath-903f736169c5"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps /value/s16 | 411 GB/s |
| <a id="ath-f302ab637f6c"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps /value/s2 | 1583 GB/s |
| <a id="ath-64a2efe2547a"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps /value/s32 | 206 GB/s |
| <a id="ath-7336e430ddd4"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps /value/s4 | 1313 GB/s |
| <a id="ath-64831db9c9eb"></a>gpu.gpc.tpc.sm.subpartition.ldst_unit.coalescing.throughput_by_stride_gbps /value/s8 | 805 GB/s |

</details>

<a id="details-numeric-behavior"></a>

### 精度、数值转换与输入宽度 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#numeric-behavior)

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-9c13e0895590"></a>B300 | FP4 (Tensor Core, FP32 Accumulate) | Peak TFLOPS / TOPS = 13,500 TOPS；With 2:4 Sparsity = 18,000 TOPS | NVIDIA B300 Data Center GPU (GB300 / sm_103)；原表本行用 TOPS；同一前史比较表改用 TFLOPS，厂商单卡列 18/14 PFLOPS，平台 dense 108÷8=13.5。 规格或系统对照见 H07。；Official DGX B300 system figures divided by 8 GPUs · [hardware_specs_b300.md L30](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L30) · [FP4 dense，tensor-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L63](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L63-L63) · [FP4 2:4，tensor-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L65](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L65-L65) |

**原厂 Target ISA 变体界限**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="target-isa-2f08b0ab4e2e"></a>P07 | 8.8（ptx129 同锚）把 i8 排除在 family 兼容集合，仅列 sm_100a、sm_101a；9.2 保留该限制，另记 sm_101a 改名 sm_110a 并列 sm_110a。两版 i8 精确支持清单均未列 103a/f。 版本／格式／合同；数值及单位见原事实 | tcgen05.mma…kind::i8 / .ws | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma-ws) |

**原厂操作数合同**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-5688b83c5a55"></a>P08 | 基础 redux 7.0、要求 sm_80+；8.6 加 .f32、.abs/.NaN；f32 语法只有 min/max，8.8 起在 sm_100f 可用（P05）。相同 membermask、同助记符的 warp 内参与线程配合，有 NaN 选项时按具体条款。 版本／格式／合同；数值及单位见原事实 | redux.sync.{min,max}.f32 / redux.sync.add.{u32,s32} | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#changes-in-ptx-isa-8-8-family-specific-features) |

**原厂类型与目标**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-4d5b0333e873"></a>P09 | 四个 packed 操作从 ISA 8.6 起、目标 sm_100+。fma 语法需显式 rounding 修饰符（如 .rn），其余三个可选；max 条的语法为 f32/f64 等已列变体，无 max.f32x2。 版本／格式／合同；数值及单位见原事实 | {add,sub,mul,fma}.f32x2 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#floating-point-instructions-max) |

**原厂 base 浮点卷积语法**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="base-8ae1d3625021"></a>P10 | 不使用 block scale 的 f16、tf32、f8f6f4 可用 TMEM A 与 SMEM B；顺序为 .cta_group::1 或 ::2、.kind、.ashift、可选 A collector。M 只许 128/256；默认 discard，.ashift 与 A collector 的 use/fill 非法；按实际 kind 的合法 M/K。8.8 起 .ashift 随 sm_100f 家族（表 61）。 版本／格式／合同；数值及单位见原事实 | tcgen05.mma.cta_group.kind.ashift{.collector_usage} | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#changes-in-ptx-isa-8-8-family-specific-features) |

**原厂另一语法及独立指令**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-d3f662c3c436"></a>P11 | .ws 语法限定 .cta_group::1，B collector 是 b0–b3，语法没有 .ashift。独立 shift 支持 sm_103a，语法栏为 tcgen05.shift.cta_group.down，示例的 .down 位于 .cta_group 之前；每个 32-byte 单元向下一行，除末行外，taddr lane 对齐 32。 版本／格式／合同；数值及单位见原事实 | tcgen05.mma.ws；tcgen05.shift | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-shift) |

**原厂 blockscale 合同**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="blockscale-d34770eb2db7"></a>P16 | MXF4 E2M1×UE8M0 用 .block32；mxf4nvf4 的 UE8M0 可 block32 或 block16，UE4M3 用 block16。K=96 的 dense 形状在表 39 的非 .ws、group2、M=256 行，且限 sm_103a。 版本／格式／合同；数值及单位见原事实 | .kind::mxf4；.kind::mxf4nvf4 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-matrix-shape-target-isa-note) |

**原厂操作数形式**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-1a75511725a7"></a>P17 | SMEM A/B 的 .kind::mxf4 与 mxf4nvf4 以两个 4-bit 元素装一个字节，无填充；TMEM A 的 packing 亦为两个元素/byte。a-desc、b-desc 描述 SMEM，替换 A 为 a-tmem 指向 TMEM；scale-A/B-tmem 和 D 另给。 版本／格式／合同；数值及单位见原事实 | SS (a-desc,b-desc)；TS ([a-tmem],b-desc) | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma) |

**原厂路径合同**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-c8040d7594d8"></a>P18 | global→shared::cta 或 shared::cluster 用 mbarrier::complete_tx::bytes，完成量为实际拷贝字节。反向 shared::cta→global 用 bulk_group。multicast 的 16-bit mask 以 cluster_ctarank 为位号，各目的 CTA 同一 dst 偏移。 版本／格式／合同；数值及单位见原事实 | cp.async.bulk.tensor；.mbarrier::complete_tx::bytes；.bulk_group | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor) |

**原厂 barrier 作用域**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="barrier-56e76f5b6d3d"></a>P19 | ::1 给各目的 CTA 相同 shared offset 的 mbarrier 发信号；::2 按源 mbar 所处分组的 CTA rank 奇偶，在目标与其 peer 之间选对应 parity 的 barrier。 版本／格式／合同；数值及单位见原事实 | .cta_group::1, .cta_group::2 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor) |

**原厂 store / phase 合同**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="store-phase-bd8da11c9051"></a>P20 | weak shared::cluster store 要求 destination 和 mbarrier 位于同 cluster 的同一 CTA，cluster 至少 2 CTA；完成按写入字节 complete-tx。阶段完成同时要求 pending arrivals=0 和 tx-count=0，之后进入下一 phase。 版本／格式／合同；数值及单位见原事实 | st.async.weak.shared::cluster；mbarrier phase | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion) |

**原厂 CUDA Driver API 合同**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="cuda-driver--d87c558e9b3d"></a>P21 | CC≥9.0；tensorMap 对齐 64 B，rank 1–5（有 interleave 至少 3），base 通常 16 B 对齐、strides 为 16 B 倍数且 &lt;2^40。16U4_ALIGN16B 例外需 base/strides 各 32 B、globalDim[0] 为 128 倍数、boxDim[0]=128；16U4_ALIGN8B 要求 globalDim[0] 为 2 倍数。 版本／格式／合同；数值及单位见原事实 | cuTensorMapEncodeTiled | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7) |

**历史字段**

<details>
<summary>原件的适用条件</summary>

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-7751e7fa2faa"></a>8.8（ptx129 同锚）把 i8 排除在 family 兼容集合，仅列 sm_100a、sm_101a；9.2 保留该限制，另记 sm_101a 改名 sm_110a 并列 sm_110a。两版 i8 精确支持清单均未列 103a/f。 | 广告单卡 INT8 TOPS 和 CC Tensor Core INT8 输入支持均无法给这一条 tcgen05 编译许可。静态汇编错误、原机实测要另立证据。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma-ws) #tcgen05-mma-instructions-mma；#tcgen05-mma-instructions-mma-ws；Target ISA Notes |
| <a id="v-aee4f488833f"></a>基础 redux 7.0、要求 sm_80+；8.6 加 .f32、.abs/.NaN；f32 语法只有 min/max，8.8 起在 sm_100f 可用（P05）。相同 membermask、同助记符的 warp 内参与线程配合，有 NaN 选项时按具体条款。 | 未列 redux.sync.add.f32；吞吐 1.70–1.71 和真依赖 31 cyc 保持原实测条件。PTX 不承诺 SASS 形态、时延或吞吐。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#changes-in-ptx-isa-8-8-family-specific-features) #parallel-synchronization-and-communication-instructions-redux-sync；#changes-in-ptx-isa-8-8-family-specific-features |
| <a id="v-9ff4ef90d720"></a>四个 packed 操作从 ISA 8.6 起、目标 sm_100+。fma 语法需显式 rounding 修饰符（如 .rn），其余三个可选；max 条的语法为 f32/f64 等已列变体，无 max.f32x2。 | 手册支持的 sub 另列；此处未反汇编。不能把类型支持换成 FFMA2 等一条 SASS 或任何实测速率。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#floating-point-instructions-max) #floating-point-instructions-add；#floating-point-instructions-sub；#floating-point-instructions-mul；#floating-point-instructions-fma；#floating-point-instructions-max |
| <a id="v-a20a8237e9df"></a>不使用 block scale 的 f16、tf32、f8f6f4 可用 TMEM A 与 SMEM B；顺序为 .cta_group::1 或 ::2、.kind、.ashift、可选 A collector。M 只许 128/256；默认 discard，.ashift 与 A collector 的 use/fill 非法；按实际 kind 的合法 M/K。8.8 起 .ashift 随 sm_100f 家族（表 61）。 | M128N128K16 对应的 kind 需回看。实际 PTX 拼写、是否正确移一次、SASS 对应 PC 各需同构建原件。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#changes-in-ptx-isa-8-8-family-specific-features) #tcgen05-mma-instructions-mma；卷积语法 3 和描述；#changes-in-ptx-isa-8-8-family-specific-features |
| <a id="v-96419902f893"></a>.ws 语法限定 .cta_group::1，B collector 是 b0–b3，语法没有 .ashift。独立 shift 支持 sm_103a，语法栏为 tcgen05.shift.cta_group.down，示例的 .down 位于 .cta_group 之前；每个 32-byte 单元向下一行，除末行外，taddr lane 对齐 32。 | 保留语法栏和例子的原顺序。H2 观测的 UTCSHIFT.DOWN 属其独立指令对象。融合的 PC/cubin 未给。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-instructions-tcgen05-shift) #tcgen05-mma-instructions-mma-ws；#tcgen05-instructions-tcgen05-shift |
| <a id="v-9a16ac48e70c"></a>MXF4 E2M1×UE8M0 用 .block32；mxf4nvf4 的 UE8M0 可 block32 或 block16，UE4M3 用 block16。K=96 的 dense 形状在表 39 的非 .ws、group2、M=256 行，且限 sm_103a。 | 按 K 与版本区分 .block32 与旧 .scale_vec::2X 的 target notes。D 为 f32 的 blockscaled 类型与 P14 的非 blockscaled 分开。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-matrix-shape-target-isa-note) #tcgen05-mma-scale-valid-comb-detail；#tcgen05-kind-shapes；#tcgen05-matrix-shape-target-isa-note |
| <a id="v-124d10a4918d"></a>SMEM A/B 的 .kind::mxf4 与 mxf4nvf4 以两个 4-bit 元素装一个字节，无填充；TMEM A 的 packing 亦为两个元素/byte。a-desc、b-desc 描述 SMEM，替换 A 为 a-tmem 指向 TMEM；scale-A/B-tmem 和 D 另给。 | SS/TS 为本文按操作数记法；无独立官方 SS/TS TFLOPS。吞吐、转置和布局跟具体 descriptor 及探针。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#tcgen05-mma-instructions-mma) #tcgen05-packing-formats-mxf4-smem；#tcgen05-packing-formats-mxf4-tmem；#tcgen05-mma-instructions-mma / operand description |
| <a id="v-f8ac954ae962"></a>global→shared::cta 或 shared::cluster 用 mbarrier::complete_tx::bytes，完成量为实际拷贝字节。反向 shared::cta→global 用 bulk_group。multicast 的 16-bit mask 以 cluster_ctarank 为位号，各目的 CTA 同一 dst 偏移。 | 描述功能上的送达集合，既未返回 DRAM 事务数，也不能把 mask 位数直接折为 HBM 读取节省。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor) #data-movement-and-conversion-instructions-cp-async-bulk-tensor；completion mechanism 表和 multicast 段 |
| <a id="v-5458394c6112"></a>::1 给各目的 CTA 相同 shared offset 的 mbarrier 发信号；::2 按源 mbar 所处分组的 CTA rank 奇偶，在目标与其 peer 之间选对应 parity 的 barrier。 | 需要核原例实际 .cta_group、mask、mbar 地址和源/目的 CTA。多播同一输入不能推出 L2 命中或全板速率。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor) #data-movement-and-conversion-instructions-cp-async-bulk-tensor；.multicast::cluster 的 .cta_group::1/2 子项 |
| <a id="v-d6c8eb070fa9"></a>weak shared::cluster store 要求 destination 和 mbarrier 位于同 cluster 的同一 CTA，cluster 至少 2 CTA；完成按写入字节 complete-tx。阶段完成同时要求 pending arrivals=0 和 tx-count=0，之后进入下一 phase。 | 这条 store 可指向 peer；未授权把它的目的 CTA 条件当作所有 TMA load 变体的要求。H2 local/peer 的自相矛盾按 前期资料 更正。 | [厂商原列](https://docs.nvidia.com/cuda/archive/13.2.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion) #data-movement-and-conversion-instructions-st-async；#parallel-synchronization-and-communication-instructions-mbarrier-phase-completion |
| <a id="v-de7cd3efe2b0"></a>CC≥9.0；tensorMap 对齐 64 B，rank 1–5（有 interleave 至少 3），base 通常 16 B 对齐、strides 为 16 B 倍数且 &lt;2^40。16U4_ALIGN16B 例外需 base/strides 各 32 B、globalDim[0] 为 128 倍数、boxDim[0]=128；16U4_ALIGN8B 要求 globalDim[0] 为 2 倍数。 | 这些是具名 TensorMap 枚举的要求。调用方选 packed-scalar 还是字节描述符应依其源码，不据类型名反推。 | [厂商原列](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7) #group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7；cuTensorMapEncodeTiled Parameters/Description |

</details>

**逻辑宽度**

| 输入 | 每元素载荷 | 来源和条件 |
| --- | --- | --- |
| <a id="payload-fp8"></a>`fp8` | 1.0 B/elem | `get q:code/facts.bytes_per_elem.fp8` · reference-derived，逻辑 payload，scale、对齐及内存事务各自计。 |
| <a id="payload-int8"></a>`int8` | 1.0 B/elem | `get q:code/facts.bytes_per_elem.int8` · reference-derived，逻辑 payload，scale、对齐及内存事务各自计。 |

<a id="details-roofline"></a>

### 计算访存比与脊点 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#roofline)

**历史规格**

**B300** · Roofline Analysis Assistance / Identifying Bottlenecks

| 参数 | 值与原单位 | 出处 |
| --- | --- | --- |
| <a id="v-421aa3d21915"></a>B300 | Precision = FP16/BF16 Tensor；Ridge Point (FLOPs/Byte) = 2,250 / 8.0 ≈ 281.25 | [hardware_specs_b300.md L165](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L165) |
| <a id="v-d1d4e3fbdb8f"></a>B300 | Precision = FP8 Tensor；Ridge Point (FLOPs/Byte) = 4,500 / 8.0 ≈ 562.5 | [hardware_specs_b300.md L166](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L166) |
| <a id="v-0dc751d3acf2"></a>B300 | Precision = FP4 Tensor；Ridge Point (FLOPs/Byte) = 13,500 / 8.0 ≈ 1,688 | [hardware_specs_b300.md L167](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L167) |
| <a id="v-cc4705d548c8"></a>B300 | Precision = FP32 CUDA；Ridge Point (FLOPs/Byte) = 75 / 8.0 ≈ 9.4 | [hardware_specs_b300.md L168](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L168) |
| <a id="v-64b9ac92798e"></a>B300 | Precision = TF32 Tensor；Ridge Point (FLOPs/Byte) = 1,100 / 8.0 ≈ 137.5 | [hardware_specs_b300.md L169](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L169) |

**此处算术推导**

证据：`4169750 Oct25 p.5 单 GPU 各精度与带宽列`

| 参数或技术问题 | 值与原单位 | 适用范围 |
| --- | --- | --- |
| <a id="v-7f83e39781ad"></a>额定 Roofline 脊点 / FP64 合列 | 0.155844 FLOP/byte | HGX B300 单 GPU；1.2 TFLOPS ÷ 7.7 TB/s；两个发行表值均有舍入 |
| <a id="v-b679c3248c62"></a>额定 Roofline 脊点 / FP32 CUDA | 9.740260 FLOP/byte | HGX B300 单 GPU；75 TFLOPS ÷ 7.7 TB/s；两个发行表值均有舍入 |
| <a id="v-c5cbcb73f295"></a>额定 Roofline 脊点 / TF32 dense，sparse/2 | 142.857143 FLOP/byte | HGX B300 单 GPU；1100 TFLOPS ÷ 7.7 TB/s；两个发行表值均有舍入 |
| <a id="v-20af82a6bafd"></a>额定 Roofline 脊点 / FP16 / BF16 dense，sparse/2 | 292.207792 FLOP/byte | HGX B300 单 GPU；2250 TFLOPS ÷ 7.7 TB/s；两个发行表值均有舍入 |
| <a id="v-5f21b8150030"></a>额定 Roofline 脊点 / FP8 / FP6 dense，sparse/2 | 584.415584 FLOP/byte | HGX B300 单 GPU；4500 TFLOPS ÷ 7.7 TB/s；两个发行表值均有舍入 |
| <a id="v-95580cc241b5"></a>额定 Roofline 脊点 / FP4 dense，单 GPU 印值 | 1818.181818 FLOP/byte | HGX B300 单 GPU；14000 TFLOPS ÷ 7.7 TB/s；两个发行表值均有舍入 |

<a id="details-tensor-core"></a>

### 矩阵计算与乘加 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#tensor-core)

<a id="reading-fp4"></a>

HGX 单 GPU FP4 Tensor Core 原表以 sparse、dense 顺序给出 18、14 PFLOPS。HGX 八卡为 144、108 PFLOPS，dense 均摊 13.5。相邻 GB300 NVL72 单 GPU 为 20、15 PFLOPS。 旧档 L30 写 TOPS，L71–72 比较栏写 TFLOPS。保留原列并以厂商 PFLOPS 作主规格。额定表没有给实钟、具体 SS/TS、依赖链或持续值。

<a id="reading-other-peak"></a>

HGX B300 单 GPU BF16/FP16 原印 4.5 PLFOPS。八卡 36 PFLOPS 与稀疏脚注支持校读为 4.5 PFLOPS sparse、2.25 PFLOPS dense。单 GPU INT8 307 TOPS sparse，按脚注为 153.5 dense。八卡 3 POPS 均摊为 375，再折半为 187.5。 FP8/FP6 为 9 sparse、4.5 dense PFLOPS，TF32 为 2.2 sparse、1.1 dense PFLOPS。ATH BF16 2290 TFLOPS 属作者输入。额定与 workload 数值分别取原形状、时钟及窗口。

<a id="reading-ath-peak"></a>

固定 ATH 的 derive 在其 148 SM 模型中给 FP4 的 SS/TS 估算上界 9164.0/8196.7 TFLOPS，BF16 为 2290.0/2048.3 TFLOPS。该公式让经 tcgen05.cp 向 A 供数的 TS 受约 72 cyc/cp 的节奏约束，MMA 参数为 64.4 cyc/tile-MMA。 将其标为 ATH 自身按 operand form 的推导。该模型使用的接口与时钟参数不能给厂商 18/14 PFLOPS 额定添加未披露 SS/TS，也不能当作任意 kernel 的持续量。

<a id="result-fp4"></a>

单卡 18 sparse、14 dense PFLOPS；整机 144/108 PFLOPS；整机 dense 均摊 13.5 FP4 Tensor Core sparse/dense。额定，整卡分母；原厂原整数精度。两种表示并列；形状、SS/TS、频率和实作吞吐有独立分母

<a id="result-bf16"></a>

单 GPU dense 折算 2.25 PFLOPS；全核 2108.57/2102.74 TFLOP/s；隔离单/双 SM 15.50/30.75 额定 BF16 与 148 SM 全设备 UMMA BF16 日期分列。峰值原表标 4.5 PLFOPS，按 36 PFLOPS/8 和脚注校单位；CUDA events 全核；独立功耗约 30s。测量与规格各归原行；运行功率约 1095.55/1091.37 W，原机 limit 1100 W

[规格与精度选型](../../../programming/cute-cpp/b300-blockscaled-gemm-layout.md#example-89)

**参数选择**

原条件与窗口：精度/架构的来源字面量；由 derive 的具体形式计算整卡上限。

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-89a4765782aa"></a>`get q:code/facts._build_b300.tensor_peak_tflops%2Ebf16` | 2290.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-338a6d8a5c2a"></a>`get q:code/facts._build_b300.tensor_peak_tflops%2Efp16` | 2290.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-a7e4c9d65503"></a>`get q:code/facts._build_b300.tensor_peak_tflops%2Efp4` | 9164.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-34f7cd2bf82d"></a>`get q:code/facts._build_b300.tensor_peak_tflops%2Efp8` | 4581.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-e3b17579c2c7"></a>`get q:code/facts._build_b300.tensor_peak_tflops%2Envfp4` | 9164.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-154864d79f9b"></a>`get q:code/facts._build_b300.tensor_peak_tflops%2Etf32` | 1146.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |

**参数选择**

原条件与窗口：精度/架构的来源字面量；由 derive 的具体形式计算整卡上限。

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-29b9b5b40817"></a>`get q:xarch/sm_103/tensor_peak_tflops.bf16` | 2290.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-f987927f8a5e"></a>`get q:xarch/sm_103/tensor_peak_tflops.fp16` | 2290.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-dc7dd156fa26"></a>`get q:xarch/sm_103/tensor_peak_tflops.fp4` | 9164.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-ca02593eedfb"></a>`get q:xarch/sm_103/tensor_peak_tflops.fp8` | 4581.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-55d519853341"></a>`get q:xarch/sm_103/tensor_peak_tflops.nvfp4` | 9164.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |
| <a id="v-45fe4e056fb9"></a>`get q:xarch/sm_103/tensor_peak_tflops.tf32` | 1146.0 TFLOPS measured &#124; 原标签下的峰值来源声明；代码/跨架构表 |

<details>
<summary>历史规格</summary>

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-695921723370"></a>B300 | TF32 (Tensor Core) | Peak TFLOPS / TOPS = 1,100 TFLOPS；With 2:4 Sparsity = 2,200 TFLOPS | NVIDIA B300 Data Center GPU (GB300 / sm_103)；Training / inference matrix multiply · [hardware_specs_b300.md L27](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L27) · [TF32 dense，tensor-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L36](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L36-L36) · [TF32 2:4，tensor-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L38](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L38-L38) |
| <a id="v-21880e068f0e"></a>B300 | FP16 | BF16 (Tensor Core) / Peak TFLOPS / TOPS = 2,250 TFLOPS；BF16 (Tensor Core) / With 2:4 Sparsity = 4,500 TFLOPS | NVIDIA B300 Data Center GPU (GB300 / sm_103)；Training / inference · [hardware_specs_b300.md L28](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L28) · [BF16 dense，tensor-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L45](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L45-L45) · [BF16 2:4，tensor-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L47](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L47-L47) |
| <a id="v-ba8cfefebbe8"></a>B300 | FP8 | FP6 (Tensor Core, FP32 Accumulate) / Peak TFLOPS / TOPS = 4,500 TFLOPS；FP6 (Tensor Core, FP32 Accumulate) / With 2:4 Sparsity = 9,000 TFLOPS | NVIDIA B300 Data Center GPU (GB300 / sm_103)；Inference / low-precision training · [hardware_specs_b300.md L29](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L29) · [FP8 dense，tensor-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L54](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L54-L54) · [FP8 2:4，tensor-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L56](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L56-L56) |
| <a id="v-05846378cbb0"></a>B300 | INT8 (Tensor Core) | Peak TFLOPS / TOPS = 187.5 TOPS；With 2:4 Sparsity = 375 TOPS | NVIDIA B300 Data Center GPU (GB300 / sm_103)；3 POPS÷8 的 sparse 375、再半为 187.5 TOPS；HGX 单 GPU sparse 307 TOPS。 规格或系统对照见 H12。；Official HGX B300 total (3 sparse POPS / 8 GPUs; dense is half) · [hardware_specs_b300.md L31](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L31) · [INT8 dense，tensor-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L72](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L72-L72) · [INT8 2:4，tensor-core，b300, blackwell-ultra, sm_103, 10.3，b300.json L74](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-ultra/b300.json#L74-L74) |
| <a id="v-43ec96f79e1f"></a>B300 | FP4 Peak (dense) | B300 (GB300 / sm_103) = 13,500 TFLOPS (13.5 PFLOPS) TFLOPS, PFLOPS | B300 vs B200 Key Differences；按数据格式、执行单元及稠密／结构稀疏选择矩阵计算分母。 规格或系统对照见 H07。 · [hardware_specs_b300.md L71](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L71) |
| <a id="v-7db6c575f073"></a>B300 | FP4 Peak (sparse) | B300 (GB300 / sm_103) = 18,000 TFLOPS (18 PFLOPS) TFLOPS, PFLOPS | B300 vs B200 Key Differences；按数据格式、执行单元及稠密／结构稀疏选择矩阵计算分母。 规格或系统对照见 H07。 · [hardware_specs_b300.md L72](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L72) |
| <a id="v-84adde0d9675"></a>B300 | FP16/BF16 Tensor | B300 (GB300 / sm_103) = 2,250 TFLOPS | B300 vs B200 Key Differences · [hardware_specs_b300.md L73](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L73) |
| <a id="v-dd15b16feb6d"></a>B300 | FP8 Tensor | B300 (GB300 / sm_103) = 4,500 TFLOPS | B300 vs B200 Key Differences · [hardware_specs_b300.md L74](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L74) |
| <a id="v-f117eb289acd"></a>B300 | INT8 Tensor | B300 (GB300 / sm_103) = 187.5 TOPS | B300 vs B200 Key Differences · [hardware_specs_b300.md L75](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L75) |
| <a id="v-5b28a2e59ae5"></a>B300 | FP4 Tensor throughput | SM103 (B300 Blackwell Ultra) = 13.5 PFLOPS dense / 18 PFLOPS sparse | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L109](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L109) |
| <a id="v-86ec0b9b9a29"></a>B300 | tcgen05.mma | UMMA / SM103 (B300 Blackwell Ultra) = Supported | Blackwell Ultra Architecture Key Parameters (sm_103) / Key Differences from SM100 (B200) · [hardware_specs_b300.md L114](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L114) |
| <a id="v-fb4a113bc41a"></a>Blackwell Ultra / SM103 | FP16 | BF16 GEMM / SM103 Path = tcgen05.mma (UMMA) | Blackwell Ultra Architecture Key Parameters (sm_103) / Tensor Core / MMA Programming Tips；Warp-group level MMA with TMEM accumulators · [hardware_specs_b300.md L134](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L134) |
| <a id="v-065874b04e66"></a>Blackwell Ultra / SM103 | TF32 GEMM | SM103 Path = tcgen05.mma (UMMA) | Blackwell Ultra Architecture Key Parameters (sm_103) / Tensor Core / MMA Programming Tips；TF32 path with FP32 accumulate · [hardware_specs_b300.md L135](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L135) |
| <a id="v-8119ea879007"></a>Blackwell Ultra / SM103 | FP8 | FP6 GEMM / SM103 Path = Block-scaled UMMA | Blackwell Ultra Architecture Key Parameters (sm_103) / Tensor Core / MMA Programming Tips；Handle scale factors; FP6 support added in sm_103 · [hardware_specs_b300.md L136](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L136) |
| <a id="v-71d0855a96ed"></a>Blackwell Ultra / SM103 | FP4 GEMM | SM103 Path = NVFP4 / MXFP4 enhanced UMMA | Blackwell Ultra Architecture Key Parameters (sm_103) / Tensor Core / MMA Programming Tips；Primary inference target; +50% dense throughput vs sm_100 · [hardware_specs_b300.md L137](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L137) |

</details>

**原厂单 GPU 规格**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="gpu-aa05288a44bb"></a>FP4 Tensor Core / HGX B300 | 18 PFLOPS sparse、14 PFLOPS dense（原表整数精度）。 PFLOPS | FP4 Tensor Core / HGX B300；原厂单 GPU 规格；#page=5；同一单 GPU 表 / FP4 Tensor Core¹；脚注 1 | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5) |
| <a id="gpu-2bad155db55e"></a>INT8；TF32；FP64/FP64 Tensor Core | INT8 307 TOPS sparse；TF32 2.2 PFLOPS sparse。合并标签 FP64/FP64 Tensor Core 为 1.2 TFLOPS。 TOPS；PFLOPS；TFLOPS | INT8；TF32；FP64/FP64 Tensor Core；原厂单 GPU 规格；#page=5；单 GPU INT8 Tensor Core²、TF32 Tensor Core²、FP64/FP64 Tensor Core | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5) |

**原厂单 GPU 规格＋脚注换算**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="gpu-29042ff8f146"></a>FP8/FP6 Tensor Core | 9 PFLOPS sparse；依据脚注 2 换算 4.5 PFLOPS dense。 PFLOPS | FP8/FP6 Tensor Core；原厂单 GPU 规格＋脚注换算；#page=5；单 GPU FP8/FP6 Tensor Core² / HGX B300 | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5) |

**原厂单 GPU 原表印字**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="gpu-f885f40e42fd"></a>FP16/BF16 Tensor Core | 原页单位印作 4.5 PLFOPS；结合 HGX 八卡页 36 PFLOPS sparse ÷8，单位可校读为 PFLOPS；再按脚注得到 2.25 PFLOPS dense。 PLFOPS（原误植）；PFLOPS | FP16/BF16 Tensor Core；原厂单 GPU 原表印字；#page=5；单 GPU FP16/BF16 Tensor Core² / HGX B300 | [厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5) |

<details>
<summary>采集实例或工作负载</summary>

适用范围：Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 · [Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz)

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-b0325348061b"></a>active_sms | 1 count | `analysis/umma_device_scaling.csv:2#active_sms` |
| <a id="v-e5005ac35dc0"></a>cluster_count | 0 count | `analysis/umma_device_scaling.csv:2#cluster_count` |
| <a id="v-5816d0544c93"></a>mean_tflops | 15.501544 TFLOP/s | `analysis/umma_device_scaling.csv:2#mean_tflops` |
| <a id="v-a5cb1c7888f5"></a>mean_tflops_per_sm | 15.501544 TFLOP/s/SM | `analysis/umma_device_scaling.csv:2#mean_tflops_per_sm` |
| <a id="v-e9ebc866ba9f"></a>mean_effective_sm_clock_mhz | 1916.987440 MHz | `analysis/umma_device_scaling.csv:2#mean_effective_sm_clock_mhz` |
| <a id="v-3769f84962af"></a>smi_mean_sm_clock_mhz | 2032.000000 MHz | `analysis/umma_device_scaling.csv:2#smi_mean_sm_clock_mhz` |
| <a id="v-a041b39edbeb"></a>mean_temperature_c | 48.214815 °C | `analysis/umma_device_scaling.csv:2#mean_temperature_c` |
| <a id="v-d06ff2dde9be"></a>active_sms | 148 count | `analysis/umma_device_scaling.csv:3#active_sms` |
| <a id="v-aadccd8c14c8"></a>cluster_count | 0 count | `analysis/umma_device_scaling.csv:3#cluster_count` |
| <a id="v-42a9eef206ef"></a>mean_tflops | 2108.574292 TFLOP/s | `analysis/umma_device_scaling.csv:3#mean_tflops` |
| <a id="v-eb0c002b891c"></a>mean_tflops_per_sm | 14.247124 TFLOP/s/SM | `analysis/umma_device_scaling.csv:3#mean_tflops_per_sm` |
| <a id="v-c4abe6273f86"></a>mean_effective_sm_clock_mhz | 1766.893242 MHz | `analysis/umma_device_scaling.csv:3#mean_effective_sm_clock_mhz` |
| <a id="v-a1b2d25fae5b"></a>smi_mean_sm_clock_mhz | 1906.765152 MHz | `analysis/umma_device_scaling.csv:3#smi_mean_sm_clock_mhz` |
| <a id="v-22bb27d6a580"></a>mean_temperature_c | 65.909091 °C | `analysis/umma_device_scaling.csv:3#mean_temperature_c` |
| <a id="v-9c04a7ae077a"></a>active_sms | 2 count | `analysis/umma_device_scaling.csv:4#active_sms` |
| <a id="v-228cfcb64b17"></a>cluster_count | 1 count | `analysis/umma_device_scaling.csv:4#cluster_count` |
| <a id="v-103493d2868a"></a>mean_tflops | 30.747125 TFLOP/s | `analysis/umma_device_scaling.csv:4#mean_tflops` |
| <a id="v-194817cb01db"></a>mean_tflops_per_sm | 15.373562 TFLOP/s/SM | `analysis/umma_device_scaling.csv:4#mean_tflops_per_sm` |
| <a id="v-93b8e52a83fb"></a>mean_effective_sm_clock_mhz | 1916.912615 MHz | `analysis/umma_device_scaling.csv:4#mean_effective_sm_clock_mhz` |
| <a id="v-83fdcae52e6a"></a>smi_mean_sm_clock_mhz | 2032.000000 MHz | `analysis/umma_device_scaling.csv:4#smi_mean_sm_clock_mhz` |
| <a id="v-c62b828848d7"></a>mean_temperature_c | 48.939394 °C | `analysis/umma_device_scaling.csv:4#mean_temperature_c` |
| <a id="v-22c389b0afb2"></a>active_sms | 148 count | `analysis/umma_device_scaling.csv:5#active_sms` |
| <a id="v-6feced75da78"></a>cluster_count | 74 count | `analysis/umma_device_scaling.csv:5#cluster_count` |
| <a id="v-6631fe28264b"></a>mean_tflops | 2102.743555 TFLOP/s | `analysis/umma_device_scaling.csv:5#mean_tflops` |
| <a id="v-0a084d3459a0"></a>mean_tflops_per_sm | 14.207727 TFLOP/s/SM | `analysis/umma_device_scaling.csv:5#mean_tflops_per_sm` |
| <a id="v-5c01e0d47203"></a>mean_effective_sm_clock_mhz | 1776.411565 MHz | `analysis/umma_device_scaling.csv:5#mean_effective_sm_clock_mhz` |
| <a id="v-baa387af7711"></a>smi_mean_sm_clock_mhz | 1920.646465 MHz | `analysis/umma_device_scaling.csv:5#smi_mean_sm_clock_mhz` |
| <a id="v-93de75251a2a"></a>mean_temperature_c | 66.618687 °C | `analysis/umma_device_scaling.csv:5#mean_temperature_c` |

</details>

**ATH 实例与模型**

适用范围：ATH B300 / sm_103 系列；精度/架构的来源字面量；由 derive 的具体形式计算整卡上限。

**原件的适用条件**

[厂商原列](https://dam-cdn.nvd.orangelogic.com/AssetLink/1k0p832eq8r5ca0u5383ie5o4tp3bst1.pdf#page=5)

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-23c0ca716ed7"></a>18 PFLOPS sparse、14 PFLOPS dense（原表整数精度）。 | 原行写 FP4；未指定 SS/TS、矩阵形状和功率时钟。此处采用 sparse&#124;dense 两个明示值。 | #page=5；同一单 GPU 表 / FP4 Tensor Core¹；脚注 1 |
| <a id="v-b2517cf3722e"></a>9 PFLOPS sparse；依据脚注 2 换算 4.5 PFLOPS dense。 | 脚注的二分之一只用于 ² 的行；各 operand form 实际吞吐另证。 | #page=5；单 GPU FP8/FP6 Tensor Core² / HGX B300 |
| <a id="v-e014b3183864"></a>原页单位印作 4.5 PLFOPS；结合 HGX 八卡页 36 PFLOPS sparse ÷8，单位可校读为 PFLOPS；再按脚注得到 2.25 PFLOPS dense。 | “PLFOPS”保留为源误植。2.25 为换算，非来自特定 BF16 probe。 | #page=5；单 GPU FP16/BF16 Tensor Core² / HGX B300 |
| <a id="v-72b9ba8bb39b"></a>INT8 307 TOPS sparse；TF32 2.2 PFLOPS sparse。合并标签 FP64/FP64 Tensor Core 为 1.2 TFLOPS。 | 前两行按脚注 2 dense 为一半。FP64 源行未拆出独立 Tensor Core 通路；CC 手册类型表和具体指令另核。 | #page=5；单 GPU INT8 Tensor Core²、TF32 Tensor Core²、FP64/FP64 Tensor Core |
