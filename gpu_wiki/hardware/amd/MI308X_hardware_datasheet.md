# MI308X 硬件与适用口径

读 MI308X 的原卡列时区分矩阵算力、显存带宽和 FLOP/byte 脊点。迁移数据曾将若干备注和带宽列写入 sparse 字段，下面按原作者物理列判读。 [Wiki 入口](../../README.md)

<a id="comparison"></a>

### 原架构对照

**历史规格**

**MI308X vs MI300X Quick Comparison** · MI308X vs MI300X Quick Comparison

| 参数 | 值与原单位 | 出处 |
| --- | --- | --- |
| <a id="v-05729c0082d8"></a>XCDs | Ratio = 0.5× | [hardware_specs_mi308x.md L140](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L140) |
| <a id="v-77d5ed9d1d1b"></a>CUs | Ratio = 0.26× | [hardware_specs_mi308x.md L141](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L141) |
| <a id="v-6d9ffe39489d"></a>BF16 Peak TFLOPS | Ratio = 0.16× | [hardware_specs_mi308x.md L142](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L142) |
| <a id="v-32a45c8d64be"></a>HBM Bandwidth | Ratio = 1.0× | [hardware_specs_mi308x.md L143](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L143) |
| <a id="v-d23997c79062"></a>VRAM | Ratio = 0.67× | [hardware_specs_mi308x.md L144](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L144) |
| <a id="v-b0743191b5ff"></a>BF16 Ridge Point | Ratio = 0.16× | [hardware_specs_mi308x.md L145](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L145) |
| <a id="v-4a03358994f4"></a>LDS | CU / Ratio = 1.0× | [hardware_specs_mi308x.md L146](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L146) |

<a id="compute"></a>

### 执行单元与算术精度

**历史规格**

**MI308X**

| 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- |
| <a id="v-2afb70d91492"></a>FP64 (Vector) | Peak TFLOPS = 21.5 TFLOPS | AMD Instinct MI308X (gfx942 / CDNA3)；80 CUs × 64 lanes × 2100 MHz · [hardware_specs_mi308x.md L25](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L25) · [FP64 dense，cuda-core，mi308x, cdna3，mi308x.json L20](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L20-L20) |
| <a id="v-15cdeaea1bb4"></a>FP64 (Matrix) | Peak TFLOPS = 43.0 TFLOPS | AMD Instinct MI308X (gfx942 / CDNA3)；2× FP64 vector · [hardware_specs_mi308x.md L26](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L26) · [FP64 dense，tensor-core，mi308x, cdna3，mi308x.json L28](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L28-L28) |
| <a id="v-934506077a35"></a>FP32 (Vector) | Peak TFLOPS = 43.0 TFLOPS | AMD Instinct MI308X (gfx942 / CDNA3)；General-purpose computation · [hardware_specs_mi308x.md L27](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L27) |

**历史字段**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-7cbee66180c6"></a>fp32 dense | 43 TFLOPS | mi308x；arch=cdna3; sm_arch=None; cc=None; dtype=fp32; raw engine=cuda-core; provenance=architecture-analysis | [mi308x.json L36](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L36-L36) |

<a id="execution-limits"></a>

### 执行资源与启动上限

<details>
<summary>历史规格</summary>

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-940fa05fc5f7"></a>MI308X | Memory Type | Value = HBM3 | AMD Instinct MI308X (gfx942 / CDNA3) / Memory Specifications · [hardware_specs_mi300x.md L64](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi300x/hardware-specs/hardware_specs_mi300x.md?plain=1#L64) |
| <a id="v-8c67173551a6"></a>MI308X | XCD Count | Value = 4 | AMD Instinct MI308X (gfx942 / CDNA3) / Compute Units · [hardware_specs_mi308x.md L44](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L44) |
| <a id="v-94b371008c03"></a>MI308X | Compute Units | Value = 80 (20 per XCD) | AMD Instinct MI308X (gfx942 / CDNA3) / Compute Units · [hardware_specs_mi308x.md L45](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L45) |
| <a id="v-4687f7b833a1"></a>MI308X | Stream Processors | Value = 5,120 | AMD Instinct MI308X (gfx942 / CDNA3) / Compute Units · [hardware_specs_mi308x.md L46](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L46) |
| <a id="v-72d19c41e674"></a>MI308X | Peak Clock | Value = 2,100 MHz | AMD Instinct MI308X (gfx942 / CDNA3) / Compute Units · [hardware_specs_mi308x.md L48](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L48) |
| <a id="v-57ba2104f125"></a>CDNA3 / gfx942 | 16×16×4 | Execution Cycles = 32 Execution Cycles | CDNA3 Architecture Key Parameters (gfx942) / MFMA Instruction Specifications · [hardware_specs_mi308x.md L96](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L96) |
| <a id="v-5b4cad743520"></a>CDNA3 / gfx942 | 32×32×2 | Execution Cycles = 64 Execution Cycles | CDNA3 Architecture Key Parameters (gfx942) / MFMA Instruction Specifications · [hardware_specs_mi308x.md L97](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L97) |
| <a id="v-e294e26b16b3"></a>CDNA3 / gfx942 | 16×16×16 | Execution Cycles = 16 Execution Cycles | CDNA3 Architecture Key Parameters (gfx942) / MFMA Instruction Specifications · [hardware_specs_mi308x.md L98](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L98) |
| <a id="v-dc854862543e"></a>CDNA3 / gfx942 | 32×32×8 | Execution Cycles = 32 Execution Cycles | CDNA3 Architecture Key Parameters (gfx942) / MFMA Instruction Specifications · [hardware_specs_mi308x.md L99](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L99) |
| <a id="v-ea55faca8e1e"></a>CDNA3 / gfx942 | 16×16×32 | Execution Cycles = 16 Execution Cycles | CDNA3 Architecture Key Parameters (gfx942) / MFMA Instruction Specifications · [hardware_specs_mi308x.md L100](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L100) |
| <a id="v-0836b29e12ff"></a>CDNA3 / gfx942 | 32×32×16 | Execution Cycles = 32 Execution Cycles | CDNA3 Architecture Key Parameters (gfx942) / MFMA Instruction Specifications · [hardware_specs_mi308x.md L101](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L101) |
| <a id="v-3678b8b379a9"></a>MI308X | XCDs | 4 | MI308X vs MI300X Quick Comparison · [hardware_specs_mi308x.md L140](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L140) |
| <a id="v-7ec048450b6a"></a>MI308X | CUs | 80 | MI308X vs MI300X Quick Comparison · [hardware_specs_mi308x.md L141](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L141) |
| <a id="v-68107149e8a0"></a>MI308X | Compute Units | CDNA3 MI308X (gfx942) = 80 (20/XCD, 4 XCD) | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L7](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L7) |
| <a id="v-971dd7e66ef9"></a>MI308X | Wavefront Size | CDNA3 MI308X (gfx942) = 64 | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L8](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L8) |
| <a id="v-a2a4b7d63916"></a>MI308X | Async DMA | CDNA3 MI308X (gfx942) = No | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L21](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L21) |

</details>

**历史字段**

适用范围：mi308x；arch=cdna3; sm_arch=None; cc=None

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-ab44d578fa8a"></a>summary | AMD MI308X (gfx942 / CDNA3) Hardware Compute Specifications | [mi308x.json L14](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L14-L14) |
| <a id="v-25eeaa5b3d2d"></a>sm_count | 80 count | [mi308x.json L86](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L86-L86) |
| <a id="v-999ba7e9abf5"></a>cuda_cores | 5120 count | [mi308x.json L87](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L87-L87) |
| <a id="v-3db83b158cf2"></a>usage_notes | utilization = measured throughput / the peak that matches the kernel's dominant compute type. | [mi308x.json L91](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L91-L91) |
| <a id="v-1870157709e7"></a>usage_notes | Values are architecture-analysis: verify against cudaDeviceProp or the vendor tool on the deployed GPU before hard-coding launch geometry. | [mi308x.json L92](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L92-L92) |

<a id="identity"></a>

### 芯片与实例身份

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-ae8e537e893e"></a>MI308X | LLVM Target | CDNA3 MI308X (gfx942) = gfx942 | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L18](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L18) |

**历史记录的架构与指令适用范围**

| 具名对象 | 原声明的供应商、架构或产品 | 准入条件 | 来源 |
| --- | --- | --- | --- |
| <a id="v-927af87d6720"></a>`mi308x` | amd / cdna3 / mi308x | 原记录未给 compute_capability, sm_arch | [mi308x.json L7](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L7-L7) |

<a id="memory"></a>

### 显存与带宽

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-02c85e3c041c"></a>MI308X | Memory Bandwidth | Value = 5.3 TB/s | AMD Instinct MI308X (gfx942 / CDNA3) / Memory Specifications · [hardware_specs_mi300x.md L65](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi300x/hardware-specs/hardware_specs_mi300x.md?plain=1#L65) · AMD Instinct MI308X (gfx942 / CDNA3) / Memory Specifications · [hardware_specs_mi308x.md L37](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L37) |
| <a id="v-9e2644ca6afd"></a>MI308X | VRAM | Value = 128 GB HBM3 | AMD Instinct MI308X (gfx942 / CDNA3) / Memory Specifications · [hardware_specs_mi308x.md L36](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L36) |
| <a id="v-d993e5c33b54"></a>CDNA3 / gfx942 | HBM3 (Global Memory) | Size = 128 GB | CDNA3 Architecture Key Parameters (gfx942) / Memory Hierarchy；Slowest, masked by pipelining · [hardware_specs_mi308x.md L80](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L80) |
| <a id="v-f0b06c99c67f"></a>MI308X | HBM Bandwidth | 5.3 TB/s | MI308X vs MI300X Quick Comparison · [hardware_specs_mi308x.md L143](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L143) |
| <a id="v-c5d0a195820a"></a>MI308X | VRAM | 128 GB | MI308X vs MI300X Quick Comparison · [hardware_specs_mi308x.md L144](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L144) |
| <a id="v-2a31409bf891"></a>MI308X | VRAM | CDNA3 MI308X (gfx942) = 128 GB HBM3 | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L9](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L9) |

**历史字段**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-1f494252732b"></a>capacity_gb | 128 GB | mi308x；arch=cdna3; sm_arch=None; cc=None | [mi308x.json L82](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L82-L82) |

<a id="numeric-behavior"></a>

### 精度、数值转换与输入宽度

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-3d7e7faa678c"></a>MI308X | FP8 Format | CDNA3 MI308X (gfx942) = FNUZ (non-standard) | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L20](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L20) |

<a id="on-chip-memory"></a>

### 片上存储

<details>
<summary>历史规格</summary>

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-d5f21713758e"></a>MI308X | Total VGPRs per CU | Value = 512 × 4 SIMD = 2048 32-bit VGPRs | AMD Instinct MI308X (gfx942 / CDNA3) / Compute Units · [hardware_specs_mi308x.md L49](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L49) |
| <a id="v-0671a9dffbca"></a>MI308X | Max VGPRs per Wave | Value = 512 | AMD Instinct MI308X (gfx942 / CDNA3) / Compute Units · [hardware_specs_mi308x.md L50](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L50) |
| <a id="v-6cc030c872df"></a>MI308X | LDS per CU | Value = 64 KB | AMD Instinct MI308X (gfx942 / CDNA3) / Compute Units · [hardware_specs_mi308x.md L51](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L51) |
| <a id="v-c0117623598c"></a>MI308X | L2 Cache | Value = 16 MB (4 MB per XCD) | AMD Instinct MI308X (gfx942 / CDNA3) / Compute Units · [hardware_specs_mi308x.md L52](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L52) |
| <a id="v-52f2f5d32994"></a>MI308X | L3 Cache (Infinity Cache) | Value = 128 MB | AMD Instinct MI308X (gfx942 / CDNA3) / Compute Units · [hardware_specs_mi308x.md L53](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L53) |
| <a id="v-2e5dcfc3a3e9"></a>CDNA3 / gfx942 | VGPR | SIMD / Value = 512 (arch) | CDNA3 Architecture Key Parameters (gfx942) / Execution Units；Register spill threshold · [hardware_specs_mi308x.md L67](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L67) |
| <a id="v-54bd828a8937"></a>CDNA3 / gfx942 | L2 Cache (TCC) | Size = 16 MB (total) | CDNA3 Architecture Key Parameters (gfx942) / Memory Hierarchy；4 MB per XCD · [hardware_specs_mi308x.md L78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L78) |
| <a id="v-e4ab09a11f52"></a>CDNA3 / gfx942 | L3 (Infinity Cache) | Size = 128 MB；Bandwidth/Latency = Medium Bandwidth/Latency | CDNA3 Architecture Key Parameters (gfx942) / Memory Hierarchy；Shared across XCDs · [hardware_specs_mi308x.md L79](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L79) |
| <a id="v-9efab9b98f8f"></a>CDNA3 / gfx942 | LDS Size per CU | Value = 64 KB | CDNA3 Architecture Key Parameters (gfx942) / LDS Specifications · [hardware_specs_mi308x.md L86](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L86) |
| <a id="v-c9ab43679a00"></a>CDNA3 / gfx942 | LDS Banks | Value = 32 | CDNA3 Architecture Key Parameters (gfx942) / LDS Specifications · [hardware_specs_mi308x.md L87](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L87) |
| <a id="v-6ecb9bb45317"></a>CDNA3 / gfx942 | LDS Bank Width | Value = 4 bytes | CDNA3 Architecture Key Parameters (gfx942) / LDS Specifications · [hardware_specs_mi308x.md L88](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L88) |
| <a id="v-828407b00dac"></a>CDNA3 / gfx942 | LDS Read Bandwidth | Value = 128 bytes/clock | CDNA3 Architecture Key Parameters (gfx942) / LDS Specifications · [hardware_specs_mi308x.md L89](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L89) |
| <a id="v-3eecf9fedf4f"></a>CDNA3 / gfx942 | LDS Write Bandwidth | Value = 64 bytes/clock | CDNA3 Architecture Key Parameters (gfx942) / LDS Specifications · [hardware_specs_mi308x.md L90](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L90) |
| <a id="v-0a6f329d1ada"></a>MI308X | LDS | CU / MI308X = 64 KB | MI308X vs MI300X Quick Comparison · [hardware_specs_mi308x.md L146](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L146) |
| <a id="v-1d58ab5c9bfb"></a>MI308X | LDS/CU | CDNA3 MI308X (gfx942) = 64 KB | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L10](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L10) |
| <a id="v-20498d65585e"></a>MI308X | LDS Bank Count | CDNA3 MI308X (gfx942) = 32 | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L11](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L11) |
| <a id="v-500311f1d7a5"></a>MI308X | LDS Read Bandwidth | CDNA3 MI308X (gfx942) = 128 bytes/clock | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L12](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L12) |
| <a id="v-e4908bb4df80"></a>MI308X | L1 Vector Cache | CDNA3 MI308X (gfx942) = 32 KB | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L13](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L13) |
| <a id="v-9d5c04a8479b"></a>MI308X | L2 Cache | CDNA3 MI308X (gfx942) = 16 MB (4/XCD) | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L14](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L14) |
| <a id="v-5e1680905a1d"></a>MI308X | L3 Cache | CDNA3 MI308X (gfx942) = 128 MB | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L15](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L15) |
| <a id="v-aadafd8e2bf3"></a>MI308X | VGPR File | CDNA3 MI308X (gfx942) = 512 KB | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L16](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L16) |
| <a id="v-52f0c90e5a2d"></a>MI308X | SGPR File | CDNA3 MI308X (gfx942) = 12.5 KB | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L17](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L17) |

</details>

<a id="power-thermal"></a>

### 功耗、稳态和温度

**历史规格**

| 板型或原架构 | 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- | --- |
| <a id="v-3a03809c5d38"></a>MI308X | TDP | Value = 500 W | AMD Instinct MI308X (gfx942 / CDNA3) / Memory Specifications · [hardware_specs_mi308x.md L38](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L38) |

<a id="roofline"></a>

### 计算访存比与脊点

要从 MI308X 原表选择算力分母，应如何辨认迁移时读错的 Notes 和 Bandwidth 列？

<a id="reading-history-mi308"></a>

MI308X 旧文写的是仓内矩阵参考配置，BF16 206 TFLOPS、FP8 412，roofline 示例带宽 5.3 TB/s。迁移后的 sparse 字段抽到了 Notes 中的 80、2、型号片段 308 或带宽 5.3，另有两个 dense 被放入错误执行单元。 六 sparse 与两个错分 dense 在数据覆盖层全部撤出卡规格。原作者没有给这批数的厂商设备证明。

**历史规格**

**MI308X**

| 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- |
| <a id="v-ab8edd185593"></a>FP16/BF16 | Peak TFLOPS = 206 TFLOPS；Bandwidth = 5.3 TB/s；Ridge Point (FLOPs/Byte) = 206 / 5.3 ≈ 38.9 | Roofline Analysis Aid / Roofline Ridge Points · [hardware_specs_mi308x.md L119](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L119) |
| <a id="v-b490d523219a"></a>FP8 | Peak TFLOPS = 412 TFLOPS；Bandwidth = 5.3 TB/s；Ridge Point (FLOPs/Byte) = 412 / 5.3 ≈ 77.7 | Roofline Analysis Aid / Roofline Ridge Points · [hardware_specs_mi308x.md L120](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L120) |
| <a id="v-d1ef067c5b14"></a>FP32 | Peak TFLOPS = 43.0 TFLOPS；Bandwidth = 5.3 TB/s；Ridge Point (FLOPs/Byte) = 43.0 / 5.3 ≈ 8.1 | Roofline Analysis Aid / Roofline Ridge Points · [hardware_specs_mi308x.md L121](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L121) |
| <a id="v-e09445168e30"></a>BF16 Ridge Point | ~39 | MI308X vs MI300X Quick Comparison · [hardware_specs_mi308x.md L145](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L145) |
| <a id="v-669cb3663fc7"></a>BF16 Ridge Point | CDNA3 MI308X (gfx942) = ~39&lt;sup&gt;†&lt;/sup&gt; | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L22](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L22) |

<a id="roofline-model"></a>

### 软件使用的 roofline 分母

<details>
<summary>固定软件选型或实现条件</summary>

适用范围：AMD Instinct MI308X (gfx942, CDNA3)（库或项目条件）；工具内置 roofline 假设；对应版本、精度和稀疏条件须核。

| 参数或技术问题 | 值与原单位 | 证据 |
| --- | --- | --- |
| <a id="v-7a875e15ddb8"></a>fp16 | 232.0 TFLOPS（原工具函数命名；整数原表另核 TOPS） | [compute_utilization.py L111](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/common/compute_utilization.py#L111) · [compute_utilization.py L111](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/tools/compute_utilization.py#L111) |
| <a id="v-7527ce3693a5"></a>bf16 | 232.0 TFLOPS（原工具函数命名；整数原表另核 TOPS） | [compute_utilization.py L112](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/common/compute_utilization.py#L112) · [compute_utilization.py L112](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/tools/compute_utilization.py#L112) |
| <a id="v-7672827abc92"></a>fp8 | 465.0 TFLOPS（原工具函数命名；整数原表另核 TOPS） | [compute_utilization.py L113](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/common/compute_utilization.py#L113) · [compute_utilization.py L113](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/tools/compute_utilization.py#L113) |
| <a id="v-8603407b640c"></a>int8 | 465.0 TFLOPS（原工具函数命名；整数原表另核 TOPS） | [compute_utilization.py L114](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/common/compute_utilization.py#L114) · [compute_utilization.py L114](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/tools/compute_utilization.py#L114) |
| <a id="v-b0bec7adedb6"></a>memory_bandwidth_tb_s | 5.3 TB/s | [compute_utilization.py L115](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/common/compute_utilization.py#L115) · [compute_utilization.py L115](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/tools/compute_utilization.py#L115) |
| <a id="v-57b34b433a74"></a>num_units | 80 CU | [compute_utilization.py L116](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/common/compute_utilization.py#L116) · [compute_utilization.py L116](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/tools/compute_utilization.py#L116) |
| <a id="v-f6e1b51cdcfa"></a>unit_type | CU | [compute_utilization.py L117](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/common/compute_utilization.py#L117) · [compute_utilization.py L117](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/tools/compute_utilization.py#L117) |
| <a id="v-95570524b05c"></a>description | AMD Instinct MI308X (gfx942, CDNA3) | [compute_utilization.py L118](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/common/compute_utilization.py#L118) · [compute_utilization.py L118](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/resources/tools/compute_utilization.py#L118) |

</details>

<a id="tensor-core"></a>

### 矩阵计算与乘加

<details>
<summary>历史规格</summary>

**MI308X**

| 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- |
| <a id="v-9a91964dfb25"></a>FP16 / BF16 (Matrix) | Peak TFLOPS = 206 TFLOPS | AMD Instinct MI308X (gfx942 / CDNA3)；Repository reference peak; verify on deployed MI308X · [hardware_specs_mi300x.md L57](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi300x/hardware-specs/hardware_specs_mi300x.md?plain=1#L57) · AMD Instinct MI308X (gfx942 / CDNA3)；Repository reference peak; verify on deployed MI308X · [hardware_specs_mi308x.md L29](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L29) |
| <a id="v-9fb9637fe338"></a>FP8 / INT8 (Matrix) | Peak TFLOPS = 412 TFLOPS | AMD Instinct MI308X (gfx942 / CDNA3)；Based on CDNA3 architecture 2× BF16 ratio · [hardware_specs_mi300x.md L58](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi300x/hardware-specs/hardware_specs_mi300x.md?plain=1#L58) · AMD Instinct MI308X (gfx942 / CDNA3)；2× BF16 ratio per CDNA3 architecture · [hardware_specs_mi308x.md L30](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L30) |
| <a id="v-bd282da24bc1"></a>TF32 (Matrix) | Peak TFLOPS = 172.0 TFLOPS | AMD Instinct MI308X (gfx942 / CDNA3)；Low-precision matmul training · [hardware_specs_mi308x.md L28](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L28) · [TF32 dense，tensor-core，mi308x, cdna3，mi308x.json L43](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L43-L43) |
| <a id="v-dd628f523cff"></a>MFMA Units | Value = 320 (4 per CU) | AMD Instinct MI308X (gfx942 / CDNA3) / Compute Units · [hardware_specs_mi308x.md L47](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L47) |
| <a id="v-1285068117a4"></a>BF16 Peak TFLOPS | 206 | MI308X vs MI300X Quick Comparison · [hardware_specs_mi308x.md L142](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L142) |
| <a id="v-d0bcfb3600a5"></a>MFMA Max K | CDNA3 MI308X (gfx942) = 32 (BF16) | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L19](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L19) |
| <a id="v-ea2010bcc194"></a>BF16 vs FP16 Performance | CDNA3 MI308X (gfx942) = BF16 is faster | Architecture Parameter Comparison Table · [hardware-comparison-cdna3-cdna4.md L23](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L23) |

</details>

**历史字段**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-1b419857e545"></a>bf16 dense | 206 TFLOPS | mi308x；arch=cdna3; sm_arch=None; cc=None; dtype=bf16; raw engine=tensor-core; provenance=architecture-analysis | [mi308x.json L50](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L50-L50) |
| <a id="v-b451647fece8"></a>fp8 dense | 412 TFLOPS | mi308x；arch=cdna3; sm_arch=None; cc=None; dtype=fp8; raw engine=tensor-core; provenance=architecture-analysis | [mi308x.json L58](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/gpu-wiki/hardware_wiki/records/spec-sheet/amd/cdna3/mi308x.json#L58-L58) |

<a id="legacy-mfma-stage-placement"></a>

## MI308X 旧 GEMM 笔记的 204.7 TFLOP/s 是哪一项比较？

旧文把起始方案具名为 MI308X、BF16、256×256×64 GEMM。其后按 MFMA 与 LDS 搬运的 stage 安排依次比较；末窗报告 204.7 TFLOP/s、较上一步 +5.8%，同文的 202 是另一实现。缺样本、计时器、驱动、时钟及完整运行记录，引用时只保留作者原窗。 [旧章原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/gluon/warp_pipeline_stage.md?plain=1#L37-L147)

<a id="pmc-dkdv-loads"></a>

## dK/dV 同一个 dO 被读两次时怎样证明等待来自哪条路径？

旧作者对 MI308X 的 dK+dV 观察到每 wave 172 条 VMEM、约 60% 等待。一条路径协作装入 lds_dot，另一条为 dP 的 MFMA B 独立做 8 次 VMEM；每 wave 平均 5.5 轮，模型给重复读 44 次。把 dP 提到 Qᵀ 覆盖 lds_dot 之前，保留同一 B 布局从 LDS 读，作者报 7.66→6.52 ms（约 −14.9%）。复核时同时查 SQ_INSTS_VMEM、SQ_WAIT_ANY 和正确性，原计数不能独立证明因果。这里只归作者观测，不接入 FlyDSL 编程前端。

[attention-backward-dkdv-pitfalls.md L129](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/attention-backward-dkdv-pitfalls.md?plain=1#L129-L140)

<a id="gdn-trace-window"></a>

## MI308X 的 chunk GDN 怎么选可比 dispatch 窗和 V 轴并行度？

两端都从已备好 a/g_cumsum 的后半段入手；旧基线窗口合计 recompute_w_u_fwd、fwd_h 与 fwd_o，同一 rocprofv3 --kernel-trace 按匹配 dispatch duration 求和。PyTorch 只作数值参考，输入构造与前半段另列。对热形状 (8,32,128,128) 作者保留 BLOCK_DV=64；(2,8,128,128)、(8,16,128,128) 在该方案只有 16/32 CTA，而原机有 80 CU，改用 BDV32 可增加并行度。V47 后的静态 LDS/VGPR 减少不保证大 T 更快，应核各形状的 SQ_LDS_BANK_CONFLICT、VMEM/TCP 和 wait；一 CTA/CU 与递归依赖仍能限制。旧文为 2026-05-09 的作者实践，自述不再保存全版本 changelog。

[chunk-gdn-mi308x-wave-specialization-pitfalls.md L49](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/chunk-gdn-mi308x-wave-specialization-pitfalls.md?plain=1#L49-L65) · [chunk-gdn-mi308x-wave-specialization-pitfalls.md L66](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/chunk-gdn-mi308x-wave-specialization-pitfalls.md?plain=1#L66-L81) · [chunk-gdn-mi308x-wave-specialization-pitfalls.md L82](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/chunk-gdn-mi308x-wave-specialization-pitfalls.md?plain=1#L82-L95) · [cdna3-chunk-gdn-mi308x-wave-specialized-megakernel-optimization.md L13](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-chunk-gdn-mi308x-wave-specialized-megakernel-optimization.md?plain=1#L13-L29)

<a id="lds-counter-denominators"></a>

## 为何 72.7% 的 LDS 指令比不等于 72.7% 的墙钟损失？

旧 V7 位压缩 mask 的 100×SQ_LDS_BANK_CONFLICT/SQ_INSTS_LDS 给 72.7%，而作者按 GPU 时间定义的派生 LDSBankConflict 仅 3.7%。改变 VT_STRIDE 或用 K_PAD=0 的 XOR 后还须看墙钟。另一窗删去 37 个 s_nop cycles，作者观测反而慢约 1.78%；四条 MFMA 链有 16–31 cycle 的 drain，替代掩码的 VALU 从 96 条增至 128 条。旁证 MfmaUtil 约 29.6%。将指令数、指令间等待和时间占比分开，不能把每个静态 NOP 都算入关键路径。

[flash-attn-pitfalls.md L925](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/flash-attn-pitfalls.md?plain=1#L925-L946) · [flash-attn-pitfalls.md L969](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/flash-attn-pitfalls.md?plain=1#L969-L993)

<a id="moe-host-scalar"></a>

## 为何导出 valid_blocks 会污染 MoE 的版本比较？

原 profile 路径在热循环里读取 num_valid_ids[0].item() 会引入宿主同步/传输。保留 v2 对照时把 exact valid_blocks 的诊断放在测量以外，按原路径使用已缓存或上界的 launch 策略，并逐项配平 routing、量化和各 stage 窗口。

[fused-moe-fp8-ptpc-pitfalls.md L89](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/fused-moe-fp8-ptpc-pitfalls.md?plain=1#L89-L98)

<a id="rocprof-library-pair"></a>

## 遇到 profiler configuration period 的 SIGABRT，应核哪两套库？

该案例载入了 PyTorch 自带的 librocprofiler-sdk.so 及 register 库与系统 ROCm 的另一套组合。保留可复原的环境，对照进程实际加载的库及 ROCm/rocprofv3 版本；作者在原环境调整链接后重试。该故障发生在 profiler 初始化阶段，不能填某个 GPU kernel 的执行时长。

[flash-attn-d256-pitfalls.md L112](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna4/pitfalls/flydsl/flash-attn-d256-pitfalls.md?plain=1#L112-L128)

<a id="attention-output-scope"></a>

## 同为 MI308X attention，应先对齐哪一条输出合同？

BF16 mask+LSE 的旧记述从 V0–V7 的 50.6→71.8 TFLOP/s 延续，约 +42%。另一支明确是 D64 BF16 无 mask；作者指出早期 CK/SDPA 的无 mask 数字是 FP16，不能当该 BF16 验收基线。SageAttention 又使用量化；gfx942/80 CU 上 S=8192 与 32768 分别报 191.9 与 199.1 TFLOP/s（后者约 42.7% 原峰值），其 62–64 TFLOP/s 是另一路对照。以上原作者汇总没有在这个投影里提供可复导的报告。

[cdna3-flash-attention-bf16-mask-lse-optimization.md L1](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-mask-lse-optimization.md?plain=1#L1-L7) · [cdna3-flash-attention-bf16-nomask-isa-scheduling.md L1](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-nomask-isa-scheduling.md?plain=1#L1-L10) · [cdna3-sage-attention-flydsl-optimization.md L1](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-sage-attention-flydsl-optimization.md?plain=1#L1-L8)

<a id="archived-method-427"></a>

## Core Optimization Workflow 的原测法适用于什么范围？

旧指南按总工作量/最小读写字节先做 roofline，再从原 trace 的单个 kernel 或 ISA 段检查地址、等待和占用，最后在固定 shape/精度下做参考数值与计时回归。compute_utilization 的模型只给上界，表内的 profiling 脚本/CLI 是步骤，不能替代运行产物。 固定原节为 Core Optimization Workflow。 其具名工具、选项或计数包括 rocprofv3。

[optimization-guide.md L50](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/kernel-opt/gluon/optimization-guide.md?plain=1#L50-L98)

<a id="archived-method-430"></a>

## Step 1: Bottleneck Analysis and Utilization Assessment (Roofline Model) 的原测法适用于什么范围？

先固定输入规模与原精度，以算法有效 FLOP/字节计算算术强度，与同卡峰值算力/带宽之比比较；再看并行工作块相对实际 CU/SM 数、每组共享/LDS 与寄存器、是否只剩下填不满一波的工作量。上下界是推导，不能用单个指令计数断定整卡饱和。重复实验应对齐同一计时边界。 固定原节为 Step 1: Bottleneck Analysis and Utilization Assessment (Roofline Model)。 其具名工具、选项或计数包括 --wrapper-name, --setup-name, --bytes, --dtype, --emit-flag, --flops, --time-ms, --gpu, --measured-bandwidth-tb-s, --flops-expr, --bytes-expr, --grid-blocks, --num-cus, ---, -------------------, ---------------------, --------------------。

[optimization-guide.md L99](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/kernel-opt/gluon/optimization-guide.md?plain=1#L99-L229)

<a id="archived-method-431"></a>

## Step 2: Instruction-Level Profile Analysis 的原测法适用于什么范围？

先从 trace 中按设备与 dispatch/launch 确定单一 kernel，取该范围的指令位置、stall 分类及对应资源。原指南的命令是采集方法；相同源码行可映到多条 ISA，HIT、LATENCY、STALL 和 stall 原因必须保留各自分母。没有报告或指令序列时只能按操作类型提出下一次采集。 固定原节为 Step 2: Instruction-Level Profile Analysis。 其具名工具、选项或计数包括 rocprofv3, --wrapper-name, --output-dir, --att, --att-library-path, rocprof, --pmc, SQ_LDS_BANK_CONFLICT, SQ_INSTS_VMEM_RD, SQ_INSTS_VMEM_WR, ------, ----------, ---------, -------------。

[optimization-guide.md L230](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/kernel-opt/gluon/optimization-guide.md?plain=1#L230-L298)

<a id="archived-method-435"></a>

## Validation And Inspection Guidance 的原测法适用于什么范围？

旧指南按总工作量/最小读写字节先做 roofline，再从原 trace 的单个 kernel 或 ISA 段检查地址、等待和占用，最后在固定 shape/精度下做参考数值与计时回归。compute_utilization 的模型只给上界，表内的 profiling 脚本/CLI 是步骤，不能替代运行产物。 固定原节为 Validation And Inspection Guidance。 其具名工具、选项或计数包括 ------, ---------, ----------------, rocprofv3, ---。

[optimization-guide.md L648](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/kernel-opt/gluon/optimization-guide.md?plain=1#L648-L662)

<a id="archived-method-442"></a>

## Bottleneck Characteristics: CU Utilization Insufficiency 的原测法适用于什么范围？

先固定输入规模与原精度，以算法有效 FLOP/字节计算算术强度，与同卡峰值算力/带宽之比比较；再看并行工作块相对实际 CU/SM 数、每组共享/LDS 与寄存器、是否只剩下填不满一波的工作量。上下界是推导，不能用单个指令计数断定整卡饱和。重复实验应对齐同一计时边界。 固定原节为 Bottleneck Characteristics: CU Utilization Insufficiency。 其具名工具、选项或计数包括 ---------, -----------, -------------, ---。

[pattern_overview.md L31](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/kernel-opt/gluon/pattern_overview.md?plain=1#L31-L59)

<a id="gdn-p50-trace"></a>

## MI308X 的 397B-TP2 时间窗怎样定义？

作者原形状 (B,Hg,H,K,V)=(1,8,32,128,128)，预先算好 a/g_cumsum。调用 rocprofv3 --kernel-trace -f csv，2 次 warmup、5 次 target，取末 5 次 P50；比较前要将基线的 recompute_w_u_fwd、chunk_gated_delta_rule_fwd_kernel_h、fwd_o 对齐到同一后半段。

[cdna3-chunk-gdn-mi308x-wave-specialized-megakernel-optimization.md L199](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-chunk-gdn-mi308x-wave-specialized-megakernel-optimization.md?plain=1#L199)

<a id="gfx942-ck-att"></a>

## CK 与手写 D64 的 ATT、ISA 和 P50 分别可证明什么？

gfx942 的无 mask 路径要以同 dtype 和同 D 的 CK 实际 ATT 为对照，以对应 HSACO 的 llvm-objdump 确认 ISA。FP16 文档分别给一组 P50 3.327254 ms 和另一组 3.5877335 ms；输入及版本在原段分别列明，不能混为一份 BF16 的基线。该文规范 10 次热身、50 次被测 dispatch，另一个 BF16 无 mask 轮次的可见收益约 0.7%，须看噪声。pairpack、K dword-to-LDS、K chunk32 和 swizzle 等开关应在有限正确性和 P50 同时通过后才改变默认值。

[cdna3-flash-attention-bf16-mask-optimization.md L261](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-mask-optimization.md?plain=1#L261) · [cdna3-flash-attention-bf16-nomask-isa-scheduling.md L87](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-nomask-isa-scheduling.md?plain=1#L87-L184) · [cdna3-flash-attention-fp16-nomask-ck-isa-optimization.md L36](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-fp16-nomask-ck-isa-optimization.md?plain=1#L36-L186)

<a id="historic-limits-hardware-specs-mi308x"></a>

## gfx942 相同的两块板可以复用同一个 ridge point 吗？

旧库对 MI308X 的 80 CU/4 XCD、206 BF16 matrix TFLOP/s、43.0 FP32 vector TFLOP/s、5.3 TB/s 给的是库内参考。206/5.3≈38.9 FLOP/B；只有设备、时钟、dtype 与同条件带宽核齐才可用作板级分界。MI300X 同属 gfx942，而规模不同。gfx942 FP8/FNUZ 与 gfx950 的编码也应按具体指令和软件类型处理。

[旧章及其证据等级](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/hardware-specs/hardware_specs_mi308x.md?plain=1#L1-L169)

<a id="historic-limits-hardware-comparison-cdna3-cdna4"></a>

## 怎样读跨代对照中的 MI308X 脚注？

统一 ISA 不能让设备规模、LDS 和峰值互换。MI308X 栏的约 39 FLOP/B 来自库内估计，横向表中 MI300X、MI355X 与 RDNA4 的值继续沿各自型号。

[旧章及其证据等级](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/common/hardware-specs/hardware-comparison-cdna3-cdna4.md?plain=1#L1-L38)

<a id="historic-quantitative-headings"></a>

## 旧标题里的速度、百分比和资源如何回到同一次比较？

下列历史标题包含独立数字、分母或容易误读的结论。保留原作者的版本标签和单位，回同节的测试输入、正确性与对照方法解释。

<details>
<summary>optimization-guide</summary>

历史 AMD 案例/指南中的停止或优化条件；90% 是作者的经验判断，不能替代该 kernel 的计数证据。

| 旧章所述的改动或数值 | 固定章节 |
| --- | --- |
| <a id="old-heading-cf2ee208611843"></a>When utilization reaches 90% or Checklist is exhausted | [L609](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/kernel-opt/gluon/optimization-guide.md?plain=1#L609-L614) |

</details>

<details>
<summary>attention-backward-dkdv-pitfalls</summary>

旧 MI308X FlyDSL 的作者观察；分两遍、改变 wave 数、BLOCK_M、LDS 复用或指令顺序属于不同对照。单 wave 删 barrier 的旧题目只对依赖与可见性已满足的原实现成立。

| 旧章所述的改动或数值 | 固定章节 |
| --- | --- |
| <a id="old-heading-4c0f53b098e9ae"></a>1. Two-Pass (split dV/dK loops) regresses 46% despite improving occupancy | [L14](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/attention-backward-dkdv-pitfalls.md?plain=1#L14-L19) |
| <a id="old-heading-60fa8d8b181400"></a>4. Multi-wave (4 waves) is 2.9× slower for backward despite working for forward | [L49](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/attention-backward-dkdv-pitfalls.md?plain=1#L49-L54) |
| <a id="old-heading-a0db1c6056e19b"></a>6. Not hoisting loop-invariant global loads wastes 33% performance | [L61](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/attention-backward-dkdv-pitfalls.md?plain=1#L61-L66) |
| <a id="old-heading-9959b191cb88af"></a>8. All Barriers in a 1-wave Kernel Are Redundant — Removing Them Gains +5-7% | [L83](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/attention-backward-dkdv-pitfalls.md?plain=1#L83-L88) |
| <a id="old-heading-4b8cc716b75991"></a>9. Dead LDS Buffer Causes -15% Performance Loss (No Error, No Crash) | [L95](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/attention-backward-dkdv-pitfalls.md?plain=1#L95-L100) |
| <a id="old-heading-b9f291a5fbbdc4"></a>10. Strided Scalar LDS Reads Can Eliminate Transpose Buffers (dQ lds_kt: -37%) | [L107](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/attention-backward-dkdv-pitfalls.md?plain=1#L107-L112) |

</details>

<details>
<summary>flash-attn-pitfalls</summary>

旧 MI308X FlyDSL 的作者观察；分两遍、改变 wave 数、BLOCK_M、LDS 复用或指令顺序属于不同对照。单 wave 删 barrier 的旧题目只对依赖与可见性已满足的原实现成立。

| 旧章所述的改动或数值 | 固定章节 |
| --- | --- |
| <a id="old-heading-981c29379d80b7"></a>1. VT_STRIDE = BLOCK_N + 8 from the SageAttention recipe regresses bf16 by 5–12% | [L21](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/flash-attn-pitfalls.md?plain=1#L21-L26) |
| <a id="old-heading-839f279c869244"></a>18. K/V LDS sharing with extra barriers regresses 30% | [L575](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/flash-attn-pitfalls.md?plain=1#L575-L580) |
| <a id="old-heading-ed2d7b148b777f"></a>25. Persistent kernel regresses −3.1% on flash attention | [L735](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/flash-attn-pitfalls.md?plain=1#L735-L740) |
| <a id="old-heading-7a332320529103"></a>26. P-pack reorder (before V store) regresses −0.7% | [L763](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/flash-attn-pitfalls.md?plain=1#L763-L768) |
| <a id="old-heading-ce4b4566c7721a"></a>27. sched_group_barrier MFMA/DSRD interleave regresses −0.7% | [L786](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/flash-attn-pitfalls.md?plain=1#L786-L791) |
| <a id="old-heading-7edc106f1ba4ac"></a>32. BLOCK_M=64 doubles KV iterations — 28 TFLOPS regression on small D | [L900](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/pitfalls/flydsl/flash-attn-pitfalls.md?plain=1#L900-L905) |

</details>

<details>
<summary>cdna3-attention-backward-dkdv-bf16-causal-mask-optimization</summary>

BF16 causal，B=1024、H=8、S=326（补齐至 352）、D=64。dQ 与 dK+dV 分开；V2 虽快却正确性失败。V11 的 4.834 至 V12 的 4.690 ms 按这两项约 −2.98%，标题的 −1.6% 未给出同样分母。

| 旧章所述的改动或数值 | 固定章节 |
| --- | --- |
| <a id="old-heading-959ccdc37897c6"></a>V0 — Initial baseline (11.08 ms, 46.92 TFLOPS, 22.8% peak) | [L44](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L44-L49) |
| <a id="old-heading-f7e86fe4532bcc"></a>V1 — Two-Pass split dV/dK (16.23 ms, 32.01 TFLOPS — reverted) | [L50](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L50-L55) |
| <a id="old-heading-f077b51a30af82"></a>V2 — Larger block_n=64 (10.78 ms, 57.39 TFLOPS — reverted, correctness failure) | [L56](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L56-L61) |
| <a id="old-heading-f26976d6ac901a"></a>V4 — Barrier removal for dK+dV (10.509 ms, 49.45 TFLOPS, +5.4%) | [L64](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L64-L69) |
| <a id="old-heading-5120a6e59af815"></a>V5 — dQ baseline (11.052 ms, 35.27 TFLOPS) | [L67](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L67-L72) |
| <a id="old-heading-b8f41629a4c28c"></a>V6 — K^T transpose merged (9.048 ms, 43.08 TFLOPS, -18.1%) | [L70](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L70-L75) |
| <a id="old-heading-c6937b7a29025a"></a>V7 — Vectorized dS LDS write (8.757 ms, 44.51 TFLOPS, -3.2%) | [L73](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L73-L78) |
| <a id="old-heading-74b147f1663a09"></a>V8 — Dead LDS buffer removal (7.433 ms, 52.43 TFLOPS, -15.1% 🔥) | [L76](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L76-L81) |
| <a id="old-heading-c4fdd22d7bb3a7"></a>V9 — Loop-invariant hoisting (4.982 ms, 78.23 TFLOPS, -33.0% 🔥🔥) | [L79](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L79-L84) |
| <a id="old-heading-23273b2349b275"></a>V10 — Softmax FMA fusion (4.899 ms, 79.56 TFLOPS, -1.7%) | [L82](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L82-L87) |
| <a id="old-heading-c316e59882ee7d"></a>V11 — Scale deferral (4.834 ms, 80.63 TFLOPS, -1.3%) | [L85](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L85-L90) |
| <a id="old-heading-e88555ba13429d"></a>V12 — Full barrier removal (4.690 ms, 83.11 TFLOPS, -1.6%) | [L88](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L88-L93) |
| <a id="old-heading-a0418585e9533d"></a>V12c — dS register bypass (4.655 ms, 83.74 TFLOPS, +0.76%) | [L91](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L91-L96) |
| <a id="old-heading-ee7eb34c615690"></a>V13 — dK+dV: lds_qt → lds_dot merge (7.66 ms dK+dV, -27.1%) | [L98](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L98-L103) |
| <a id="old-heading-ef05e724a12706"></a>V14 — dQ: lds_kt elimination via strided scalar reads (2.93 ms dQ, -37.0% 🔥🔥) | [L101](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L101-L106) |
| <a id="old-heading-df5bc63808bea2"></a>V15 — dK+dV: dO B-operand from LDS (6.52 ms dK+dV, -14.9% 🔥) | [L106](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-attention-backward-dkdv-bf16-causal-mask-optimization.md?plain=1#L106-L111) |

</details>

<details>
<summary>cdna3-flash-attention-bf16-mask-optimization</summary>

独立的 free-mask 前向，FP32 mask 按头广播。5.25→4.14 ms 属作者的 vec mask 与 bit-packed 二元掩码路径；换掩码语义须重验。

| 旧章所述的改动或数值 | 固定章节 |
| --- | --- |
| <a id="old-heading-69926fb76d7d01"></a>V0 — Initial baseline with D=128 padding (20.3 ms, 10.4 TFLOPS) | [L61](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-mask-optimization.md?plain=1#L61-L66) |
| <a id="old-heading-75073e4c57129a"></a>V1 — Mask index hoisting (20.5 ms, no improvement) | [L71](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-mask-optimization.md?plain=1#L71-L76) |
| <a id="old-heading-6b30bde2ce0168"></a>V3 — Vectorized mask loading + final tuning (5.25 ms, 39.9 TFLOPS) ✅ | [L90](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-mask-optimization.md?plain=1#L90-L95) |
| <a id="old-heading-ad597698d2a2c4"></a>Grid=(B×H) experiment (5.74 ms, 9.3% regression — reverted) | [L104](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-mask-optimization.md?plain=1#L104-L109) |
| <a id="old-heading-33d23c9cec5354"></a>V4 — Mask bounds-check removal (5.47 ms, neutral — reverted) | [L115](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-mask-optimization.md?plain=1#L115-L120) |
| <a id="old-heading-45f54abdf913c0"></a>V6 — K inter-block prefetch (5.41 ms, neutral — reverted) | [L148](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-mask-optimization.md?plain=1#L148-L153) |
| <a id="old-heading-2d9e55c621a040"></a>V7 — Bit-packed binary mask (4.14 ms, 50.6 TFLOPS) ✅ | [L162](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attention-bf16-mask-optimization.md?plain=1#L162-L167) |

</details>

<details>
<summary>cdna3-flash-attn-bwd-bf16-arbitrary-mask-integration</summary>

BF16 arbitrary mask，Q/K/V=(1024,8,316,64)。F.pad 在 API 内外会改变计时边界，最终 11.7 ms 是组合路径；dQ 与 dK/dV 的 kernel 时长另核。

| 旧章所述的改动或数值 | 固定章节 |
| --- | --- |
| <a id="old-heading-5cc10547770f66"></a>V0 — Naive integration with F.pad (12.8 ms) | [L57](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attn-bwd-bf16-arbitrary-mask-integration.md?plain=1#L57-L62) |
| <a id="old-heading-32dabaedcc1f60"></a>V1 — Pre-allocate + move F.pad outside loop (12.1 ms, -5.5%) | [L61](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attn-bwd-bf16-arbitrary-mask-integration.md?plain=1#L61-L66) |
| <a id="old-heading-acf10e7edb10c7"></a>V2 — F.pad inside API, pre-allocated outputs (11.9 ms, -1.7%) | [L65](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attn-bwd-bf16-arbitrary-mask-integration.md?plain=1#L65-L70) |
| <a id="old-heading-6eccc9ece833d5"></a>V3 — OOB guards, eliminate F.pad entirely (11.7 ms, -1.7%) | [L69](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attn-bwd-bf16-arbitrary-mask-integration.md?plain=1#L69-L74) |
| <a id="old-heading-0829c0e3baa887"></a>V3 result — Final (11.7 ms, 44.7 TFLOPS) | [L87](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-flash-attn-bwd-bf16-arbitrary-mask-integration.md?plain=1#L87-L92) |

</details>

<details>
<summary>cdna3-sage-attention-flydsl-optimization</summary>

旧 SageAttention 实验的版本演化。不同 VT stride、V/K 缓冲和调度同时影响 LDS/VGPR，输入精度、shape 与比较基线必须沿原例。

| 旧章所述的改动或数值 | 固定章节 |
| --- | --- |
| <a id="old-heading-df30d91ce06c34"></a>V4: Core Arithmetic Optimization → 69.3 TFLOPS | [L96](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-sage-attention-flydsl-optimization.md?plain=1#L96-L101) |
| <a id="old-heading-52ff4ade6966a0"></a>V5: V Pre-transpose → ~2.5% Improvement | [L105](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-sage-attention-flydsl-optimization.md?plain=1#L105-L110) |
| <a id="old-heading-70be5b4cbbb438"></a>V6: PV Scheduling Hint → 73.8 TFLOPS | [L109](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-sage-attention-flydsl-optimization.md?plain=1#L109-L114) |
| <a id="old-heading-66f2f15e7371e3"></a>V7: VT_STRIDE Alignment Fix → 131.3 TFLOPS (+78%) | [L113](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-sage-attention-flydsl-optimization.md?plain=1#L113-L118) |
| <a id="old-heading-f5e19d2f90d8e7"></a>V8: P Value Pre-packing → 133.9 TFLOPS (+2%) | [L124](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-sage-attention-flydsl-optimization.md?plain=1#L124-L129) |
| <a id="old-heading-e54008efb1161e"></a>V12: Single-buffer V → 168 TFLOPS (+25%) | [L136](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-sage-attention-flydsl-optimization.md?plain=1#L136-L141) |
| <a id="old-heading-22f690cb39e190"></a>V13: Single-buffer K+V → 186.1 TFLOPS (+11%) | [L144](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-sage-attention-flydsl-optimization.md?plain=1#L144-L149) |
| <a id="old-heading-6bd42cab137be9"></a>V14-V27: Fine-tuning Phase (186 → 192 TFLOPS) | [L159](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/amd/cdna3/mi308x/ref-docs/flydsl/cdna3-sage-attention-flydsl-optimization.md?plain=1#L159-L164) |

</details>
