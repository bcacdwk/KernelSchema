# RTX-PRO-6000-Blackwell-Workstation 硬件与适用口径

选 Workstation 版的原列计算预算。涉及其他版本的架构比较保留原型号和列标题。 [Wiki 入口](../../README.md)

<a id="architecture-comparison"></a>

### 架构和指令形态

**历史规格**

**SM100 / SM103 (B200 / B300)** · Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Key Differences from SM100 Data Center Blackwell

| 参数 | 值与原单位 | 出处 |
| --- | --- | --- |
| <a id="v-85963a7de596"></a>Tensor Core Instruction Route | tcgen05.mma / UMMA | [hardware_specs_sm120.md L174](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L174) |
| <a id="v-a8008ece327e"></a>TMEM | Supported | [hardware_specs_sm120.md L175](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L175) |
| <a id="v-0a2ef4ee454f"></a>TMA | Supported | [hardware_specs_sm120.md L176](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L176) |
| <a id="v-5223cbb6898f"></a>cp.async | Supported | [hardware_specs_sm120.md L177](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L177) |
| <a id="v-2a45f78cdecf"></a>FP4 / FP6 | Supported | [hardware_specs_sm120.md L178](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L178) |

<a id="comparison"></a>

### 原架构对照

**历史规格**

**Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Key Differences from SM100 Data Center Blackwell** · Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Key Differences from SM100 Data Center Blackwell

| 参数 | 值与原单位 | 出处 |
| --- | --- | --- |
| <a id="v-97e86d7926c8"></a>Tensor Core Instruction Route | Optimization Implication = Do not copy SM100 UMMA kernels directly | [hardware_specs_sm120.md L174](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L174) |
| <a id="v-b29edccd50f4"></a>TMEM | Optimization Implication = Accumulators stay in registers | [hardware_specs_sm120.md L175](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L175) |
| <a id="v-ea12154de6de"></a>TMA | Optimization Implication = Usable for bulk global-to-shared memory transfers | [hardware_specs_sm120.md L176](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L176) |
| <a id="v-c7fd66d17a2e"></a>cp.async | Optimization Implication = Suitable for hand-rolled multi-stage G2S pipelines | [hardware_specs_sm120.md L177](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L177) |
| <a id="v-a73d595d3343"></a>FP4 / FP6 | Optimization Implication = SM120 supports NVFP4 / MXFP4 block-scaled MMA | [hardware_specs_sm120.md L178](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L178) |

<a id="compute"></a>

### 执行单元与算术精度

**历史规格**

**RTX-PRO-6000-Blackwell-Workstation**

| 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- |
| <a id="v-fcb36accf2d1"></a>FP64 (CUDA Core) | Peak TFLOPS / TOPS = 1.97 TFLOPS；With Sparsity = 原列 — | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120)；Program correctness / compatibility; not suitable for high-throughput FP64 (officially 1/64 of FP32) · [hardware_specs_sm120.md L23](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L23) · [FP64 dense，cuda-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L20](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L20-L20) |
| <a id="v-6e3750d49911"></a>FP32 (CUDA Core) | Peak TFLOPS / TOPS = 126.0 TFLOPS；With Sparsity = 原列 — | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120)；General-purpose compute, element-wise, reduction · [hardware_specs_sm120.md L24](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L24) · [FP32 dense，cuda-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L28](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L28-L28) |

<a id="execution-limits"></a>

### 执行资源与启动上限

<details>
<summary>历史规格</summary>

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-e44225362e52"></a>RTX-PRO-6000-Blackwell-Workstation | Graphics Processing Clusters (GPCs) | Value = 12 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L47](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L47) |
| <a id="v-53a1f60f3357"></a>RTX-PRO-6000-Blackwell-Workstation | Texture Processing Clusters (TPCs) | Value = 94 (product-enabled value) | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L48](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L48) |
| <a id="v-eb67e9440923"></a>RTX-PRO-6000-Blackwell-Workstation | Streaming Multiprocessors (SMs) | Value = 188 (product-enabled value; GB202 full chip has 192) | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L49](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L49) |
| <a id="v-631785446858"></a>RTX-PRO-6000-Blackwell-Workstation | CUDA Cores | Value = 24,064 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L50](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L50) |
| <a id="v-b23ad029182f"></a>RTX-PRO-6000-Blackwell-Workstation | Tensor Cores (5th gen) | Value = 752 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L51](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L51) |
| <a id="v-a4949f50bdc2"></a>RTX-PRO-6000-Blackwell-Workstation | RT Cores (4th gen) | Value = 188 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L52](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L52) |
| <a id="v-7e18869356c4"></a>RTX-PRO-6000-Blackwell-Workstation | Texture Units | Value = 752 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L53](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L53) |
| <a id="v-ccc3efd549d6"></a>RTX-PRO-6000-Blackwell-Workstation | ROPs | Value = 192 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L54](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L54) |
| <a id="v-e621121fc07a"></a>RTX-PRO-6000-Blackwell-Workstation | GPU Boost Clock | Value = 2,617 MHz | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L55](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L55) |
| <a id="v-1e856f76e0d2"></a>RTX-PRO-6000-Blackwell-Workstation | CUDA Cores per SM | Value = 128 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L56](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L56) |
| <a id="v-a2ac19446104"></a>RTX-PRO-6000-Blackwell-Workstation | Tensor Cores per SM | Value = 4 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L57](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L57) |
| <a id="v-51e92273d39d"></a>RTX-PRO-6000-Blackwell-Workstation | RT Cores per SM | Value = 1 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L58](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L58) |
| <a id="v-aa872af9bf61"></a>GB202 / SM120 | Warp size | Value = 32 threads | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Execution Units；32 threads per warp · [hardware_specs_sm120.md L161](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L161) |
| <a id="v-3dfd0cfb6693"></a>GB202 / SM120 | CUDA Cores per SM | Value = 128 | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Execution Units；Basis for FP32/INT32/element-wise throughput · [hardware_specs_sm120.md L162](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L162) |
| <a id="v-285303c3b76a"></a>GB202 / SM120 | Tensor Cores per SM | Value = 4 (5th gen) | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Execution Units；Basis for FP16/BF16/TF32/FP8/FP4 matrix throughput · [hardware_specs_sm120.md L163](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L163) |
| <a id="v-b4625baa226c"></a>GB202 / SM120 | RT Cores per SM | Value = 1 (4th gen) | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Execution Units；Ray tracing / neural rendering · [hardware_specs_sm120.md L164](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L164) |
| <a id="v-8719dae6512b"></a>GB202 / SM120 | Max Registers per Thread | Value = 255 | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Execution Units；Register spill threshold · [hardware_specs_sm120.md L166](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L166) |
| <a id="v-2658f669426e"></a>GB202 / SM120 | Registers | Size = 256 KB / SM, up to 255 regs/thread；Bandwidth/Latency = Fastest Bandwidth/Latency | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Memory Hierarchy；High register pressure rapidly reduces occupancy · [hardware_specs_sm120.md L186](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L186) |
| <a id="v-a5279fd629b3"></a>GB202 / SM120 | Attention | FA / SM120 Path = Dedicated SM120 fast path | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Tensor Core / MMA Programming Tips；H100/B200 WGMMA/UMMA fast path is not applicable to SM120 · [hardware_specs_sm120.md L199](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L199) |

</details>

<details>
<summary>历史字段</summary>

适用范围：sm120；arch=blackwell-geforce; sm_arch=sm_120; cc=12.0

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-2fa820d07c8f"></a>summary | NVIDIA Blackwell GeForce / RTX PRO Hardware Compute Specification Table | [sm120.json L14](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L14-L14) |
| <a id="v-1d0964d33aea"></a>gpcs | 12 count | [sm120.json L84](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L84-L84) |
| <a id="v-9c5c110af0f8"></a>sm_count | 188 count | [sm120.json L85](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L85-L85) |
| <a id="v-663d52050ec7"></a>cuda_cores | 24064 count | [sm120.json L86](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L86-L86) |
| <a id="v-bc2cd002759f"></a>tensor_cores | 752 count | [sm120.json L87](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L87-L87) |
| <a id="v-9b795c5786e5"></a>rt_cores | 188 count | [sm120.json L88](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L88-L88) |
| <a id="v-f441eaef49b3"></a>texture_units | 752 count | [sm120.json L89](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L89-L89) |
| <a id="v-b59bd2303833"></a>cuda_cores_per_sm | 128 /SM | [sm120.json L90](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L90-L90) |
| <a id="v-88e2b69f24be"></a>tensor_cores_per_sm | 4 /SM | [sm120.json L91](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L91-L91) |
| <a id="v-54516c257bdc"></a>rt_cores_per_sm | 1 /SM | [sm120.json L92](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L92-L92) |
| <a id="v-1dd7ad39ff0d"></a>usage_notes | utilization = measured throughput / the peak that matches the kernel's dominant compute type. | [sm120.json L99](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L99-L99) |
| <a id="v-38576f97034a"></a>usage_notes | Values are architecture-analysis: verify against cudaDeviceProp or the vendor tool on the deployed GPU before hard-coding launch geometry. | [sm120.json L100](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L100-L100) |

</details>

<a id="identity"></a>

### 芯片与实例身份

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-65bf835649fe"></a>GB202 / SM120 | Compute Capability | Value = 12.0 (sm_120 / sm_120a) | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Execution Units；Blackwell client / GeForce lineup · [hardware_specs_sm120.md L160](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L160) |

**历史记录的架构与指令适用范围**

| 具名对象 | 原声明的供应商、架构或产品 | 准入条件 | 来源 |
| --- | --- | --- | --- |
| <a id="v-0a8929c8702f"></a>`sm120` | nvidia / blackwell-geforce / sm120 / sm_120 / 12.0 | — | [sm120.json L7](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L7-L7) |

<a id="interconnect"></a>

### 互联与方向

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-902caee395df"></a>RTX-PRO-6000-Blackwell-Workstation | PCIe | Value = Gen 5 | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Memory Specifications · [hardware_specs_sm120.md L41](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L41) |

<a id="memory"></a>

### 显存与带宽

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-0506e082f124"></a>RTX-PRO-6000-Blackwell-Workstation | VRAM | Value = 96 GB GDDR7 ECC | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Memory Specifications · [hardware_specs_sm120.md L35](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L35) |
| <a id="v-ab5293c9c10d"></a>RTX-PRO-6000-Blackwell-Workstation | Memory Interface | Value = 512-bit | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Memory Specifications · [hardware_specs_sm120.md L36](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L36) |
| <a id="v-6485b5827a1c"></a>RTX-PRO-6000-Blackwell-Workstation | Memory Data Rate | Value = 28 Gbps | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Memory Specifications · [hardware_specs_sm120.md L37](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L37) |
| <a id="v-5dc534bcba72"></a>RTX-PRO-6000-Blackwell-Workstation | Memory Bandwidth | Value = 1.792 TB/s | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Memory Specifications · [hardware_specs_sm120.md L38](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L38) |
| <a id="v-eef5d69e2517"></a>GB202 / SM120 | GDDR7 | Size = 48-96 GB；Bandwidth/Latency = 1.344-1.792 TB/s | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Memory Hierarchy；Lower bandwidth compared to HBM; streaming kernels are typically bandwidth-bound · [hardware_specs_sm120.md L190](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L190) |

**历史字段**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-f045f5e81423"></a>capacity_gb | 96 GB | sm120；arch=blackwell-geforce; sm_arch=sm_120; cc=12.0 | [sm120.json L79](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L79-L79) |

<a id="numeric-behavior"></a>

### 精度、数值转换与输入宽度

**历史规格**

**RTX-PRO-6000-Blackwell-Workstation**

| 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- |
| <a id="v-42be603951ac"></a>FP8 (Tensor Core, FP32 Accumulate) | Peak TFLOPS / TOPS = 1,007.6 TFLOPS；With Sparsity = 2,015.2 TFLOPS | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120)；Inference / low-precision training · [hardware_specs_sm120.md L27](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L27) · [FP8 dense，tensor-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L54](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L54-L54) · [FP8 2:4，tensor-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L56](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L56-L56) |
| <a id="v-7de1146471d9"></a>FP4 (Tensor Core, FP32 Accumulate) | Peak TFLOPS / TOPS = 2,015.2 TOPS；With Sparsity = 4,030.4 TOPS | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120)；NVFP4 / MXFP4 quantized inference · [hardware_specs_sm120.md L28](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L28) · [FP4 dense，tensor-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L63](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L63-L63) · [FP4 2:4，tensor-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L65](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L65-L65) |

<a id="on-chip-memory"></a>

### 片上存储

<details>
<summary>历史规格</summary>

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-bb7c25bc9315"></a>RTX-PRO-6000-Blackwell-Workstation | L2 Cache | Value = 128 MB | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Memory Specifications · [hardware_specs_sm120.md L39](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L39) |
| <a id="v-5011a9e2811d"></a>RTX-PRO-6000-Blackwell-Workstation | Register File per SM | Value = 256 KB | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L59](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L59) |
| <a id="v-5a23add288ed"></a>RTX-PRO-6000-Blackwell-Workstation | L1 Data Cache | Shared Memory per SM / Value = 128 KB physical pool | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L60](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L60) |
| <a id="v-53671fd2584c"></a>RTX-PRO-6000-Blackwell-Workstation | Total L1 Data Cache | Shared Memory / Value = 24,064 KB | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L61](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L61) |
| <a id="v-eee5c211ef9e"></a>RTX-PRO-6000-Blackwell-Workstation | Total Register File | Value = 48,128 KB | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Compute Units · [hardware_specs_sm120.md L62](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L62) |
| <a id="v-a0db18c3da71"></a>GB202 / SM120 | Register File per SM | Value = 256 KB | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Execution Units；Core constraint for register pressure and occupancy · [hardware_specs_sm120.md L165](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L165) |
| <a id="v-5748081628dd"></a>GB202 / SM120 | L1 | Shared Memory per SM / Value = 128 KB physical pool | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Execution Units；L1 and shared memory share physical SRAM · [hardware_specs_sm120.md L167](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L167) |
| <a id="v-fad6ae5a34d1"></a>GB202 / SM120 | Dynamic Shared Memory Limit | Value = 99 KB / block | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Execution Units；Direct constraint for large-tile / multi-stage pipelines · [hardware_specs_sm120.md L168](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L168) |
| <a id="v-c8f6ef4d4f73"></a>GB202 / SM120 | Shared Memory | Size = 128 KB L1/SMEM physical pool, dynamic cap 99 KB/block；Bandwidth/Latency = High throughput Bandwidth/Latency | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Memory Hierarchy；Bank conflicts and shared loads affect L1/TEX stat interpretation · [hardware_specs_sm120.md L187](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L187) |
| <a id="v-f85aca75decf"></a>GB202 / SM120 | L1/TEX Cache | Size = Shares physical SRAM with Shared Memory；Bandwidth/Latency = Medium Bandwidth/Latency | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Memory Hierarchy；sm_120 Some NCU L1/TEX hit rates are polluted by shared loads · [hardware_specs_sm120.md L188](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L188) |
| <a id="v-17cfe57da1cb"></a>GB202 / SM120 | L2 Cache | Size = 128 MB（RTX PRO 6000）；Bandwidth/Latency = Medium Bandwidth/Latency | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Memory Hierarchy；Large L2 benefits tile locality / rasterization locality · [hardware_specs_sm120.md L189](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L189) |

</details>

**历史字段**

适用范围：sm120；arch=blackwell-geforce; sm_arch=sm_120; cc=12.0

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-58b2a3bda71a"></a>l2_cache_mb | 128 MB | [sm120.json L80](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L80-L80) |
| <a id="v-78b5b3ddf5ec"></a>register_file_kb_per_sm | 256 KB/SM | [sm120.json L93](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L93-L93) |
| <a id="v-426fb45923b9"></a>shared_memory_kb_per_sm | 128 KB/SM | [sm120.json L94](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L94-L94) |
| <a id="v-b67a2283c3e2"></a>register_file_kb_total | 48128 KB | [sm120.json L95](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L95-L95) |

<a id="power-thermal"></a>

### 功耗、稳态和温度

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-dabaeed3614a"></a>RTX-PRO-6000-Blackwell-Workstation | TGP | Value = 600 W | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120) / Memory Specifications · [hardware_specs_sm120.md L40](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L40) |

<a id="roofline"></a>

### 计算访存比与脊点

**历史规格**

**RTX-PRO-6000-Blackwell-Workstation** · Roofline Analysis Assistance / Identifying Bottlenecks

| 参数 | 值与原单位 | 出处 |
| --- | --- | --- |
| <a id="v-22537a17fdb1"></a>RTX PRO 6000 Workstation | Precision = FP16/BF16 Tensor；Ridge Point (FLOPs/Byte) = 503.8 / 1.792 ≈ 281 | [hardware_specs_sm120.md L226](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L226) |
| <a id="v-8a8fd92ab192"></a>RTX PRO 6000 Workstation | Precision = FP8 Tensor；Ridge Point (FLOPs/Byte) = 1007.6 / 1.792 ≈ 562 | [hardware_specs_sm120.md L227](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L227) |
| <a id="v-e24288fc6e99"></a>RTX PRO 6000 Workstation | Precision = FP4 Tensor；Ridge Point (FLOPs/Byte) = 2015.2 / 1.792 ≈ 1125 | [hardware_specs_sm120.md L228](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L228) |
| <a id="v-fd311b1a9690"></a>RTX PRO 6000 Workstation | Precision = FP32 CUDA；Ridge Point (FLOPs/Byte) = 126.0 / 1.792 ≈ 70 | [hardware_specs_sm120.md L229](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L229) |

<a id="tensor-core"></a>

### 矩阵计算与乘加

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-979f4c91c65a"></a>RTX-PRO-6000-Blackwell-Workstation | TF32 (Tensor Core) | Peak TFLOPS / TOPS = 251.9 TFLOPS；With Sparsity = 503.8 TFLOPS | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120)；Training / inference matrix multiply · [hardware_specs_sm120.md L25](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L25) · [TF32 dense，tensor-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L36](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L36-L36) · [TF32 2:4，tensor-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L38](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L38-L38) |
| <a id="v-494baee3d329"></a>RTX-PRO-6000-Blackwell-Workstation | FP16 / BF16 (Tensor Core) | Peak TFLOPS / TOPS = 503.8 TFLOPS；With Sparsity = 1,007.6 TFLOPS | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120)；Training / inference · [hardware_specs_sm120.md L26](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L26) · [BF16 dense，tensor-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L45](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L45-L45) · [BF16 2:4，tensor-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L47](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L47-L47) |
| <a id="v-dbfcc85a2526"></a>RTX-PRO-6000-Blackwell-Workstation | INT8 (Tensor Core) | Peak TFLOPS / TOPS = 1,007.6 TOPS；With Sparsity = 2,015.2 TOPS | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (GB202 / sm_120)；Quantized inference · [hardware_specs_sm120.md L29](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L29) · [INT8 dense，tensor-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L72](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L72-L72) · [INT8 2:4，tensor-core，sm120, blackwell-geforce, sm_120, 12.0，sm120.json L74](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/nvidia/blackwell-geforce/sm120.json#L74-L74) |
| <a id="v-de0234103a01"></a>GB202 / SM120 | FP16 | BF16 GEMM / SM120 Path = mma.sync.aligned.m16n8k16 | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Tensor Core / MMA Programming Tips；warp-level MMA path · [hardware_specs_sm120.md L196](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L196) |
| <a id="v-24512c93472d"></a>GB202 / SM120 | FP8 GEMM | SM120 Path = block-scaled / mixed-input MMA | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Tensor Core / MMA Programming Tips；Pay attention to scale layout and shared memory unpack · [hardware_specs_sm120.md L197](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L197) |
| <a id="v-6280165a4e01"></a>GB202 / SM120 | FP4 GEMM | SM120 Path = NVFP4 / MXFP4 block-scaled MMA | Blackwell GeForce / RTX PRO Architecture Key Parameters (sm_120) / Tensor Core / MMA Programming Tips；Requires handling e2m1 packed data with e4m3/e8m0 scale factors · [hardware_specs_sm120.md L198](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/hardware-specs/hardware_specs_sm120.md?plain=1#L198) |
