# 注意力与量化库的接口、作者基准和版本边界

同一字段在算法说明、作者测试与运行时 API 中承担不同作用。各节标出受影响的设备、分支和观测口径，表列原输入及固定源码。

[编程首页](launch-and-data-movement.md) · [GPU Wiki](../../README.md#by-problem)

### DeepGEMM 的 SM90 和 SM100 需要同一 CUDA 版本吗？

该修订列 Python≥3.8、CUTLASS≥4.0；SM90 的 CUDA 起于 12.3，SM100 起于 12.9。新闻中的低 CPU 开销 JIT C++ 重构是当时的实现变更，不能把最低 CUDA 版本错用于另一目标。

[README.md L28–38](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/README.md?plain=1#L28-L38)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-dbb218710ecd2"></a><code> SM90 SM100、SM90、SM100</code>；<code> Python 3.8、Python 3.8</code>；<code> CUDA 12.3、CUDA 12.3、SM90</code>；<code> CUDA 12.9、CUDA 12.9、SM100</code>；<code> CUTLASS 4.0、CUTLASS 4.0</code> | [L1](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/README.md?plain=1#L1-L1) |

</details>

### FlashMLA 的 H800 decode 与 B200 prefill 应按哪套报告比较？

原 README 分开 dense/sparse decode 和 prefill 的运行入口。H800 的约 3000 GB/s 是 memory-bound 配置，660 TFLOP/s 属 compute-bound 配置；B200 dense prefill 给 forward 1460、backward 1000 TFLOP/s。H800 SXM5/CUDA 12.8 与 B200 的 sparse prefill 窗又是另一组。发布日、输入与方向随数字保留。

[README.md L31–54](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/README.md?plain=1#L31-L54)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-8d680a6fa8474"></a><code>640 TFlops、410 TFlops</code> | [L21](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/README.md?plain=1#L21-L21) |
| <a id="doc-decision-1039ab7f7ba72"></a><code>660 TFlops</code> | [L24](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/README.md?plain=1#L24-L24) |
| <a id="doc-decision-0ab4f146c4979"></a><code>CUDA 12.8、3000 GB/s、660 TFLOPS、410 TFLOPS、350 TFlops</code> | [L35](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/README.md?plain=1#L35-L35) |
| <a id="doc-decision-9ac42d7b676b0"></a><code>1460 TFlops、1000 TFlops</code> | [L43](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/README.md?plain=1#L43-L43) |
| <a id="doc-decision-61aa7c5e8dc38"></a><code>CUDA 12.8、CUDA 12.9、640 TFlops、1450 TFlops</code> | [L51](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/README.md?plain=1#L51-L51) |
| <a id="doc-decision-def7946caedda"></a><code> SM100、SM100</code>；<code> CUDA 12.8、CUDA 12.8、3000 GB/s、660 TFLOPS、410 TFLOPS、350 TFlops</code>；<code> CUDA 12.9、CUDA 12.8、CUDA 12.9、640 TFlops、1450 TFlops</code>；<code> SM90、SM90、SM100</code>；<code> FlashAttention</code> | [L1](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/README.md?plain=1#L1-L1) |

</details>

### head128 的 README 提供了哪些实现证据？

固定文件只把读者指向 sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations 下的实现。它足以说明代码的归属位置，不能补出 head128 解码的用时或误差结果。

[README.md L1–1](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/sm100/decode/head128/README.md?plain=1#L1-L1)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-62a824662d889"></a><code>csrc/sm100/prefill/sparse/fwd_for_small_topk/head128/instantiations/phase1_decode_k512.cu、sm100、2x</code> | [L1](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/sm100/decode/head128/README.md?plain=1#L1-L1) |

</details>

### FlashMLA 的 80% 分母是什么？

Hopper dense 例通过两 warpgroup 交错 QK/softmax/PV，合理分配寄存器并设 TMA 缓存提示。作者的 80% 按降频后的理论 Tensor Core 峰值，约 3 TB/s 为相应 memory-bound 窗；旧版本和新版本的提升限定算法及形状。

[20250422-new-kernel-deep-dive.md L52–58](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250422-new-kernel-deep-dive.md?plain=1#L52-L58)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-013682a3ba26e"></a><code>3000 GB/s、580 TFlops、660 TFlops</code> | [L3](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250422-new-kernel-deep-dive.md?plain=1#L3-L3) |
| <a id="doc-decision-8487c670327e4"></a><code>3 TB/s</code> | [L57](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250422-new-kernel-deep-dive.md?plain=1#L57-L57) |
| <a id="doc-decision-d4a3dde594a7a"></a><code> FlashAttention</code>；<code> cute::TMA::CacheHintSm90::EVICT_FIRST、cute::TMA::CacheHintSm90::EVICT_FIRST</code> | [L1](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250422-new-kernel-deep-dive.md?plain=1#L1-L1) |

</details>

### Hopper FP8 sparse 比旧 BF16 dense 更低是否证明量化失败？

稀疏 decode 额外执行间接选择、反量化并可能交换 shared 数据，处理的 token 及工作量不同。作者把结果与此前 BF16 dense 的约 640 TFLOP/s 作参照。这不是同一数据和执行路径的精度消融。

[20250929-hopper-fp8-sparse-deep-dive.md L42–51](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250929-hopper-fp8-sparse-deep-dive.md?plain=1#L42-L51)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-409c52169e66d"></a><code>640 TFLOPS、460 TFLOPS</code> | [L50](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250929-hopper-fp8-sparse-deep-dive.md?plain=1#L50-L50) |
| <a id="doc-decision-dc1ca127e940e"></a>本段的限定条件 | [L1](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250929-hopper-fp8-sparse-deep-dive.md?plain=1#L1-L1) · [L42–51](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250929-hopper-fp8-sparse-deep-dive.md?plain=1#L42-L51) |

</details>

### GELU 的 f16 与 float4 路径分别改什么？

仓库区分 f32/f32x4、f16/f16x2/f16x8 及 pack/unpack。半精度近似 tanh 的表达式可借 FP32 转换或半精度指数构造，最终按输出类型舍入；向量宽度和计算精度是两个开关。

[README.md L7–28](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/gelu/README.md?plain=1#L7-L28)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-83d48d80e6bf8"></a>本段的限定条件 | [L1](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/gelu/README.md?plain=1#L1-L1) · [L7–28](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/gelu/README.md?plain=1#L7-L28) |

</details>

### NMS 的示例能证明到哪一级？

该页包含基础 CPU/GPU NMS 和 PyTorch binding，并给 Ada 构建/调用例。实际抑制要按同一个 boxes、scores、IoU 阈值和排序核对；示例的 TORCH_CUDA_ARCH_LIST 不证明其他卡的性能。

[README.md L5–17](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/nms/README.md?plain=1#L5-L17)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-f04c8513ddfe7"></a>本段的限定条件 | [L1](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/nms/README.md?plain=1#L1-L1) · [L5–17](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/nms/README.md?plain=1#L5-L17) |

</details>

### SGEMM 的 sliced K、tile 与 bank 配置分别约束什么？

旧实现并列 naive、shared sliced-K、每线程小 tile 与宽读写；K 切片改变归约/同步，shared padding 或 bank 宽度针对实际存取。cudaDeviceSetSharedMemConfig 的支持依设备，不能从设置调用推出吞吐提升。

[README.md L20–49](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/sgemm/README.md?plain=1#L20-L49)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-ac55519890110"></a><code> cudaDeviceSetSharedMemConfig cudaSharedMemBankSizeFourByte cudaSharedMemBankSizeEightByte、cudaDeviceSetSharedMemConfig()</code> | [L1](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/sgemm/README.md?plain=1#L1-L1) |

</details>

### warp-specialized HGEMM 的打印值能证明什么？

例调用 ws_hgemm.py 并把该 CUDA/CuTe 版本与 torch FP16 结果并列。几个打印的 4096.0 是样本值，未覆盖全部输出误差或其他 GPU 的吞吐；必须按相同问题尺寸与计时口径对照。

[README.md L5–23](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/ws-hgemm/README.md?plain=1#L5-L23)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-b63c74f0be29e"></a>本段的限定条件 | [L1](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/ws-hgemm/README.md?plain=1#L1-L1) · [L5–23](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/ws-hgemm/README.md?plain=1#L5-L23) |

</details>

### 多个 rank 的 torch.distributed 输出如何对齐？

每个进程以实际 rank、device 与 NCCL 后端初始化，再执行相应 collective。日志由多个进程交错输出，不能据打印先后推断某个 rank 的 GPU 时间或网络同步已经完成。

[README.md L9–35](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/others/pytorch/distributed/README.md?plain=1#L9-L35)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-b6cabfcca6266"></a>本段的限定条件 | [L1](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/others/pytorch/distributed/README.md?plain=1#L1-L1) · [L9–35](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/others/pytorch/distributed/README.md?plain=1#L9-L35) |

</details>

### FFPA 的包安装条件和 Split-D 范围分别是什么？

作者展示 split-D 的长 head 维目标，以及 Ampere/Ada/Hopper/Blackwell 上的已试范围。示例预编译包列 CUDA 13.0+、PyTorch 2.11+，不代表所有 dtype、dropout、causal 或所有后端都接受 D≤1024。构建环境、后端选择和端到端训练各核各自入口。

[README.md L5–20](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/README.md?plain=1#L5-L20) · [index.md L5–20](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/index.md?plain=1#L5-L20)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-73c79dd106a57"></a><code>3x</code> | [L11](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/README.md?plain=1#L11-L11) · [L13](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/index.md?plain=1#L13-L13) |
| <a id="doc-decision-f0ccbf5602069"></a><code>Ampere、Ada、Hopper、Blackwell、1.5~3×↑🎉、N&lt;512、D&lt;=256</code> | [L72](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/README.md?plain=1#L72-L72) · [L216](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/index.md?plain=1#L216-L216) |
| <a id="doc-decision-33027e25ec8bd"></a><code>D=512、1.4x-1.5x🎉、1.4x、1.5x</code> | [L123](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/README.md?plain=1#L123-L123) |
| <a id="doc-decision-e3a6a24b56f59"></a><code>pip3 install -U ffpa-attn # CUDA 13.0+, PyTorch 2.11+、 CUDA 13.0、CUDA 13.0、PyTorch 2.11</code>；<code> FlashAttention</code> | [L36](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/README.md?plain=1#L36-L36) · [L34](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/index.md?plain=1#L34-L34) |
| <a id="doc-decision-53bac6b85c51c"></a>本段的限定条件 | [L67](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/index.md?plain=1#L67-L67) |

</details>

### 同名 FFPA 入口怎样选择后端？

稠密与 varlen 函数、CuTeDSLBackend 与其他可用后端是独立 API 实体。wrapper 提供入口并检查设备、head shape 和 dtype；API 索引只说明导出的名字，精度/计时需具体实现或结果。

[ffpa_attn.md L1–25](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/api/ffpa_attn.md?plain=1#L1-L25)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-d7f5aae813189"></a>本段的限定条件 | [L21](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/api/ffpa_attn.md?plain=1#L21-L21) |

</details>

### 哪些 FFPA 环境变量需要重新构建？

编译时读取 ENABLE_FFPA_CUDA_IMPL 和 FFPA_SKIP_CUDA_EXT，两者分别申请/跳过 native CUDA 扩展。运行时配置只在已生成模板中选择；FFPA_SKIP_PERSISIT_TUNED_CONFIG 旁路持久配置，原拼法含 PERSISIT。PERSIST_Q_G2S 默认开且用于 D≤320，Q_S2R 默认关、D<512，V_S2R 小 D 默认开。布尔按 0/1 解析，运行时切换不补出未编译模板。

构建开关改变实际生成的翻译单元；默认未构建的 extension 不能靠运行时环境变量重新生成。

[env.md L7–16](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/env.md?plain=1#L7-L16)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-14abdc31f033d"></a><code>pip install .、python setup.py build_ext</code> | [L7](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/env.md?plain=1#L7-L7) |
| <a id="doc-decision-64b7c86c94d49"></a><code>False (0)、ffpa_attn._C</code> | [L10](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/env.md?plain=1#L10-L10) |
| <a id="doc-decision-0fdd10bf82ec8"></a><code>False (0)、ENABLE_FFPA_CUDA_IMPL=1、check-mkdocs、ffpa_attn</code> | [L11](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/env.md?plain=1#L11-L11) |
| <a id="doc-decision-27eca3078bc81"></a><code>env.py、0、1</code> | [L31](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/env.md?plain=1#L31-L31) |
| <a id="doc-decision-43f336f707576"></a><code>False (0)、1、lookup_persistent_config()、None</code> | [L33](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/env.md?plain=1#L33-L33) |
| <a id="doc-decision-8fbe2079ee033"></a><code>True (1)、&lt;= 320</code> | [L53](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/env.md?plain=1#L53-L53) |
| <a id="doc-decision-402b562a9646b"></a><code>False (0)、&lt; 512</code> | [L55](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/env.md?plain=1#L55-L55) |
| <a id="doc-decision-e15ad5b3854ad"></a><code>True (1)</code> | [L56](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/env.md?plain=1#L56-L56) |
| <a id="doc-decision-f8e3c9b6ecc41"></a><code>ENABLE_FFPA_*、FFPA_PTXAS_VERBOSE、1、True、0、False、ENABLE_FFPA_ALL_STAGES、ENABLE_FFPA_ALL_HEADDIM、FFPA_CLEAN=1 bash tools/build_fast.sh、ENABLE_FFPA_CUDA_IMPL=1、FFPA_SKIP_CUDA_EXT=1、FFPA_BUILD_ARCH、setup.py、ENABLE_FFPA_FORCE_QK_F16、ENABLE_FFPA_FORCE_PV_F16、FFPA_PTXAS_VERBOSE=1</code> | [L65–70](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/env.md?plain=1#L65-L70) |

</details>

### FFPA 调优表没有精确 D 或序列长度命中时用什么？

作者给 D=384→320、448→512、900→1024 的查表例；序列长 3000→4096、32768 取已生成的 8192 或 16384 桶，后者只在设备至少 48 GiB 的生成流程加入。dropout_p=0.1 走其 dropout 路径，MQA 键为 Hq=H、Hkv=1。查表桶只选择配置，不能悄悄改变真实输入张量尺寸。

[autotune.md L289–307](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/user_guide/autotune.md?plain=1#L289-L307)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-a0774a030b413"></a><code>Case=dropout；Shape / variant=dropout_p=0.1, using the Triton dropout path.</code> | [L252](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/user_guide/autotune.md?plain=1#L252-L252) |
| <a id="doc-decision-fa4578bc93149"></a><code>Case=mqa；Shape / variant=Hq=H, Hkv=1.</code> | [L254](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/user_guide/autotune.md?plain=1#L254-L254) |
| <a id="doc-decision-b3312bc3abc97"></a><code>Runtime D=384；Persisted D=320</code> | [L296](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/user_guide/autotune.md?plain=1#L296-L296) |
| <a id="doc-decision-534663394b7fd"></a><code>Runtime D=448；Persisted D=512</code> | [L297](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/user_guide/autotune.md?plain=1#L297-L297) |
| <a id="doc-decision-a99be1205e8c0"></a><code>Runtime D=900；Persisted D=1024</code> | [L298](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/user_guide/autotune.md?plain=1#L298-L298) |
| <a id="doc-decision-cd3caca432b9c"></a><code>Runtime seqlen=3000；Persisted seqlen=4096</code> | [L306](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/user_guide/autotune.md?plain=1#L306-L306) |
| <a id="doc-decision-0516925e741f8"></a><code>Runtime seqlen=32768；Persisted seqlen=8192 or 16384, depending on what was generated</code> | [L307](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/user_guide/autotune.md?plain=1#L307-L307) |
| <a id="doc-decision-778875ecaefcf"></a><code>48 GiB</code> | [L232](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/user_guide/autotune.md?plain=1#L232-L232) |

</details>

### 设备通过 FFPA 的 SM≥80 检查后，D=320 是否一定能跑？

设备 helper 只查 CC≥8.0。固定 dense CuTe 路径需 FP16/BF16、320≤D≤该版上限 1024，通用 SM80 fallback 的 forward D 必须被 32 整除，backward 再核其形状。SM90 有专门路径，扩大 Arch.sm_90a 的比较不能给 SM120 自动生成合法 WGMMA 模块。

SM80 dense fallback 还要求 q/k/v 的 head_dim 对称、forward 按 32 整除。

[README.md L159–179](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/README.md?plain=1#L159-L179)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-1d63c35e623a9"></a><code>compute capability &gt;= 8.0</code> | [L99](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/README.md?plain=1#L99-L99) |
| <a id="doc-decision-93b29859d1bd6"></a><code>SM80/SM89/SM100/SM103/SM120/...、SM80、SM89、SM100、SM103、SM120</code> | [L130](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/README.md?plain=1#L130-L130) |
| <a id="doc-decision-0958a5e472e1a"></a><code>SM80</code> | [L131](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/README.md?plain=1#L131-L131) |
| <a id="doc-decision-8f79530f2d136"></a><code>Constraint=GPU；Detail=Device-level gate is sm &gt;= 80. SM90 gets specialised kernels; other supported archs use the SM80 fallback.</code> | [L169](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/README.md?plain=1#L169-L169) |
| <a id="doc-decision-6a384f098e09e"></a><code>Constraint=Dense head dim；Detail=320 &lt;= D &lt;= cute_max_supported_head_dim(). Today that ceiling is 1024 via the SM80 fallback.</code> | [L170](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/README.md?plain=1#L170-L170) |
| <a id="doc-decision-2173736e0517d"></a><code>Constraint=SM80 fallback divisibility；Detail=Dense fallback requires D % 32 == 0 in forward and symmetric q/k/v head-dim.</code> | [L172](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/README.md?plain=1#L172-L172) |
| <a id="doc-decision-de283b8fb3620"></a><code>Constraint=Dtype；Detail=fp16 or bf16 only.</code> | [L174](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/README.md?plain=1#L174-L174) |
| <a id="doc-decision-6df13756073cf"></a><code>Arch.sm_90a、&gt;= Arch.sm_90a、sm_90a</code> | [L199](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/README.md?plain=1#L199-L199) |

</details>

### cuLA 的 KDA 在 SM90 与 SM100 如何选函数？

固定 usage 将 SM100 modular forward 指向 cula.kda.chunk_kda，Hopper fused forward 指向 kda_prefill_hopper。两者的软件依赖、形状和可用 wheel 要按实际安装复核，早期版本/计划状态不作硬件能力证明。

[README.md L7–18](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/README.md?plain=1#L7-L18) · [USAGE.md L7–18](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/USAGE.md?plain=1#L7-L18)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-e67504e1304d3"></a><code> SM90、SM90</code>；<code> Python 3.12 CUDA Toolkit 12.9、Python 3.12、PyTorch 2.9.1</code>；<code> SM100 SM103、manylinux_2_28、SM90、SM100、SM103</code>；<code> CUDA 13.0、CUDA 13.0</code>；<code> CUDA 12.9、CUDA 12.9</code> | [L5](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/README.md?plain=1#L5-L5) |
| <a id="doc-decision-4e65a43e26379"></a><code>Kernel=Modular Forward；GPU=Blackwell (SM100)；Import=from cula.kda import chunk_kda</code>；<code>Kernel=Fused Forward；GPU=Hopper (SM90)；Import=from cula.kda import kda_prefill_hopper</code> | [L1](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/USAGE.md?plain=1#L1-L1) |

</details>

### ChunkDeltaRuleFwdH 需要保存哪一份状态？

设计的 register-carry V2 先求 wh=h×W、v_new=u−wh，再由 v_new 与 K 更新状态，按门控衰减带入下块。消除中间 GMEM round trip 要求 h 的存活和跨阶段顺序成立；流程图不是实跑计时。

[chunk_delta_h_pipeline.md L3–17](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/chunk_delta_h_pipeline.md?plain=1#L3-L17)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-02020b75d2e53"></a>本段的限定条件 | [L1](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/chunk_delta_h_pipeline.md?plain=1#L1-L1) · [L3–17](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/chunk_delta_h_pipeline.md?plain=1#L3-L17) |

</details>

### FwdO 的 inter-chunk 和 intra-chunk 项如何合并？

该页给 o=scale·(q⊙2^g)@h + tril(A_qk)@v。前项取上块状态，后项只取当前块的因果三角部分，必须用一致的尺度和有效 token 范围再相加。

[fwd_o_pipeline.md L3–15](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/fwd_o_pipeline.md?plain=1#L3-L15)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-1ede4821aec78"></a>本段的限定条件 | [L1](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/fwd_o_pipeline.md?plain=1#L1-L1) · [L3–15](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/fwd_o_pipeline.md?plain=1#L3-L15) |

</details>

### Lightning Attention 的衰减作用于哪个维度？

这是逐 head 的指数衰减：块内以带 mask 的 QK 计算 P@V，块间对旧线性状态及新 K/V 更新应用正确的时间间隔再读出。CUDA pipeline 文档列的是该 kernel 数据依赖，不等价于无衰减的 attention。

[lightning_attn_pipeline.md L3–23](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/lightning_attn_pipeline.md?plain=1#L3-L23)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-074fe00dd2ec1"></a>本段的限定条件 | [L1](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/lightning_attn_pipeline.md?plain=1#L1-L1) · [L3–23](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/lightning_attn_pipeline.md?plain=1#L3-L23) |

</details>

### cutez 的 trace 配置和设备输出如何配对？

宿主建 session、buffer 与 trace_config，传给实际生成的 kernel；设备 tracer 以每 warp 一致的 segment 索引写入一维 Int64 缓冲。scope_id 在 0…255，字符串需注册，enter/exit 成对。宿主等 device 完成再解码，不能从进入 scope 的事件读出未记录的 GPU 动作。

数值 scope_id 区间 0–255 与最多 255 个独立字符串名称是原作者的两个不同约束。

[README.md L14–34](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/README.md?plain=1#L14-L34) · [README.md L14–34](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/cutez/trace/README.md?plain=1#L14-L34)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-47e19ef57ebed"></a><code>@cute.jit、 cute.jit</code>；<code> cute.compile</code>；<code>torch.cuda.synchronize()、 cuda.synchronize</code>；<code> cute.kernel</code>；<code>def my_kernel(out: cute.Tensor, trace_cfg: TraceConfig):、 cute.Tensor</code>；<code> cute.arch.make_warp_uniform cute.arch.warp_idx</code>；<code> cutlass.utils.SmemAllocator</code>；<code> cute.arch.sync_threads</code> | [L1](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/README.md?plain=1#L1-L1) |
| <a id="doc-decision-041f8927bc14f"></a><code>Parameter=scope_id；Type=str or int；Description=Scope name (string) or numeric ID (0-255). Strings are interned to a unique ID on first use. Up to 255 distinct scope names are supported.</code> | [L88](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/cutez/trace/README.md?plain=1#L88-L88) |
| <a id="doc-decision-ae39fd104813a"></a><code> cute.kernel、@cute.kernel、CutezTracer.create</code>；<code>Parameter=out；Type=cute.Tensor；Description=The output tensor (e.g. session.buffer from host). Must be a 1-D Int64 tensor with buffer_numel elements.</code>；<code>Parameter=seg_idx；Type=cutlass.Int32；Description=The segment index for this warp. Typically cute.arch.warp_idx(). Must be warp-uniform.</code>；<code>Parameter=smem；Type=SmemAllocator；Description=A cutlass.utils.SmemAllocator instance for SMEM allocation.</code>；<code> cute.compile</code>；<code>torch.cuda.synchronize()、 cuda.synchronize</code>；<code> cute.arch.make_warp_uniform</code>；<code> cute.arch.sync_threads</code> | [L1](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/cutez/trace/README.md?plain=1#L1-L1) |

</details>

### 从 epilogue tile helper 到共享存储还缺哪些实参？

compute_epilogue_tile_shape 为 TMEM load 与后继 TMA store 选 tile。返回的是 M layout 和 coalesce 后的 N layout；shared 结构还需真实 dtype/layout、stage barrier 与 TMEM 地址槽。宿主分配字节依据 cosize 和存储类型，而不是 tile 的二维名字。

[compute_epilogue_tile_shape_analysis.md L12–28](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/docs/compute_epilogue_tile_shape_analysis.md?plain=1#L12-L28) · [GEMM.md L12–28](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/modal/blackwell/GEMM.md?plain=1#L12-L28)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-c4f3acb811c7f"></a><code>compute_epilogue_tile_shape</code>；<code> SM100、compute_epilogue_tile_shape、SM100</code>；<code> cute.Shape</code>；<code> cute.Tile</code>；<code> cute.make_layout</code>；<code>return (tile_m_layout, cute.coalesce(tile_n_layout, loc=loc, ip=ip))、 cute.coalesce</code> | [L1](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/docs/compute_epilogue_tile_shape_analysis.md?plain=1#L1-L1) |
| <a id="doc-decision-9449c50784f4e"></a><code>@cute.struct、 cute.struct</code>；<code> cute.struct.MemRange cutlass.Int64</code>；<code> cutlass.Int32</code>；<code> cutlass.utils.SmemAllocator</code>；<code> cutlass.Float16</code>；<code> cute.arch.mbarrier_init</code>；<code> cute.arch.mbarrier_init_fence</code>；<code> cute.arch.sync_threads</code>；<code> cute.arch.mbarrier_wait</code>；<code> cute.copy</code>；<code> cute.arch.elect_one</code> | [L1](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/modal/blackwell/GEMM.md?plain=1#L1-L1) |

</details>

### 输入张量相同，为什么 autotuner 仍可能选择不同 kernel？

在给定 tensor、stream、dtype、tile、cluster、设备/已编译候选集合下枚举并计时，代码中的 get-best 只是调优入口。缓存键必须区分决定选型的输入，不能把一个已调形状/设备的结果宣称为全域最优。

[guidance.md L20–44](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/ref/guidance.md?plain=1#L20-L44)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-fa4a174924515"></a><code> cute.compile</code>；<code> cute.Tensor</code>；<code> cuda.CUstream</code>；<code> cutlass.Float32</code>；<code> cutlass.utils.HardwareInfo</code> | [L22](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/ref/guidance.md?plain=1#L22-L22) |

</details>

### racecheck 的两个 G2S 例显示了哪项差异？

旧作者把 raw-address cp.async.bulk 与 descriptor-based cp.async.bulk.tensor.1d 分别运行，条件为 2 warp、4 block、两级 pipeline；记录前者 1 报告、后者 0 hazards。报告是这两份例程与工具版的诊断结果，需结合具体交接与行位；不能据此宣称一切 bulk copy 都有数据竞争。

[RACECHECK_TMA_HAZARD.md L68–79](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/AI/RACECHECK_TMA_HAZARD.md?plain=1#L68-L79) · [RACECHECK_TMA_HAZARD.md L68–79](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/RACECHECK_TMA_HAZARD.md?plain=1#L68-L79)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-1569abfd37715"></a><code>File=racecheck_repro_1d_bulk.py；Copy instruction=cp.async.bulk (raw address)；Result=1 error</code> | [L73](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/AI/RACECHECK_TMA_HAZARD.md?plain=1#L73-L73) · [L73](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/RACECHECK_TMA_HAZARD.md?plain=1#L73-L73) |
| <a id="doc-decision-fbb5013cab221"></a><code>File=racecheck_repro_1d_tensor.py；Copy instruction=cp.async.bulk.tensor.1d (TMA descriptor)；Result=0 hazards</code> | [L74](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/AI/RACECHECK_TMA_HAZARD.md?plain=1#L74-L74) · [L74](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/RACECHECK_TMA_HAZARD.md?plain=1#L74-L74) |
| <a id="doc-decision-a23d639c77b32"></a><code>2 warps</code> | [L76](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/RACECHECK_TMA_HAZARD.md?plain=1#L76-L76) |
| <a id="doc-decision-63bd01a149bc4"></a><code>cp.async.bulk</code>；<code> CopyBulkG2SOp CopyBulkTensorTileG2SOp、CopyBulkG2SOp、cp.async.bulk、CopyBulkTensorTileG2SOp</code>；<code> SM100、flash_attn/cute/flash_bwd_sm100.py、SM100</code>；<code> cute.copy、cute.copy(atom, src, s, mbar_ptr=...)</code>；<code> cute.make_copy_atom</code> | [L1](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/RACECHECK_TMA_HAZARD.md?plain=1#L1-L1) |

</details>

### H100 backward 的 num_wg 怎样挤压寄存器和 tile？

每 CTA 另有一个 128 线程 producer warpgroup。作者两组例 num_wg=2 对应 M128、384 threads、216 registers/thread 与 D≤128；num_wg=3 对应 M192、512 threads、128 registers/thread 与 D=129…192。约 228 KiB shared 还需为 LSE、dPsum 和 barrier 留余。MMA M 的 64 粒度、N 是否可交换、B operand 的 bytes 都要在合法 tile 内核。

交换 A/B 后真正的 M 仍必须按 64 整除，N 受 atom_layout_n×8 约束。前向 tile_m=num_wg×64，SdP 例自然 M=80 不能直接作为指令 M；3 WG、hdimv=128 的另例用 tile_n=96，约 212K shared。

[SM90_BLOCK_SIZE_TUNING.md L34–47](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L34-L47) · [SM90_BLOCK_SIZE_TUNING.md L34–47](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L34-L47)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-3a25f6a785a75"></a><code>num_wg=2；tile_m (fwd)=128；Threads=384；Reg budget=216/thread；Best for=hdim &lt;= 128</code> | [L43](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L43-L43) · [L43](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L43-L43) |
| <a id="doc-decision-7385a74358225"></a><code>num_wg=3；tile_m (fwd)=192；Threads=512；Reg budget=128/thread；Best for=hdim 129-192</code> | [L44](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L44-L44) · [L44](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L44-L44) |
| <a id="doc-decision-ec8a12028f1ac"></a><code>228 KB、3 KB、224 KB</code> | [L22](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L22-L22) |
| <a id="doc-decision-29ac0cda296f8"></a><code>num_wg + 1、SM90</code> | [L30](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L30-L30) |
| <a id="doc-decision-a6a5206634bad"></a><code>2 bytes</code> | [L76](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L76-L76) |
| <a id="doc-decision-8a234c850fb6a"></a><code>atom_layout_n * 8</code> | [L26](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L26-L26) |
| <a id="doc-decision-6522729461acf"></a>本段的限定条件 | [L50](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L50-L50) |
| <a id="doc-decision-076c0774363c6"></a><code>原选题 SM90、SM90</code>；<code> FlashAttention、SM90</code> | [L1](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L1-L1) |

</details>

### 为什么 2CTA 的 transaction byte 不能沿用单 CTA 数？

此 SM100、hdim=128 的示例两 CTA 将传输完成信号送到同一 cluster barrier。若每 CTA 实发一段，期望字节必须按真实参与组的总传输量计算，还要区分只有 leader 发出的无重复动作。producer_tail 按 stage/phase 等待归还，非参与 warp 再次等待可能让 drain 无法结束。宿主源码打印与设备 printf 位点分开核。

[CLAUDE.md L68–79](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/CLAUDE.md?plain=1#L68-L79) · [DEBUG_2CTA.md L68–79](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/DEBUG_2CTA.md?plain=1#L68-L79)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-917c1901bcce9"></a><code>cta_group_size、SM100</code> | [L123](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/CLAUDE.md?plain=1#L123-L123) · [L127](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/CLAUDE.md?plain=1#L127-L127) |
| <a id="doc-decision-f37e81ddf3e98"></a><code>N * cta_group_size、N</code> | [L73](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/DEBUG_2CTA.md?plain=1#L73-L73) |
| <a id="doc-decision-491022fc0f5ca"></a><code>producer_tail、producer_acquire、sm90</code> | [L106](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/DEBUG_2CTA.md?plain=1#L106-L106) |
| <a id="doc-decision-e573fd031f106"></a><code> cute.printf、printf、cute.printf</code>；<code> cute.arch.thread_idx</code>；<code> cute.arch.elect_one</code>；<code> cute.arch.block_idx、cute.arch.block_idx()&#91;0&#93;</code> | [L1](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/DEBUG_2CTA.md?plain=1#L1-L1) |

</details>

### FA4 的 cu13 安装说明能证明哪一项？

作者为 Hopper 和 Blackwell 的 CuTeDSL 实现列 flash-attn-4 package，CUDA 13 可按该版本指定 cu13 extra。导入成功与 fp16/bf16、head 维、SM90/SM100 分派成功及 benchmark 结果是不同条件。

[README.md L3–17](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/README.md?plain=1#L3-L17) · [README.md L3–17](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/README.md?plain=1#L3-L17)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-2f4d9fba6b549"></a>来源定位、工况或导航 | [L3](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/README.md?plain=1#L3-L3) |
| <a id="doc-decision-3973faf222ab2"></a><code>原选题 FlashAttention</code> | [L1](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/README.md?plain=1#L1-L1) |
| <a id="doc-decision-386b75e8e2b63"></a>来源定位、工况或导航 | [L3](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/README.md?plain=1#L3-L3) |

</details>

### CLC 日志的 cta 和 m_blk 是同一个编号吗？

启用 FA_LOG_LEVEL=3 并等设备输出；cta 是物理 blockIdx.x，cluster 内多个 CTA 可属于同一逻辑 tile。m_blk/h/b/s 是映射后的工作坐标，valid=0 表示这次调度器查询已无新工作。不能单凭相邻日志行推断两个 CTAs 重复算同一结果。

[CLC_TRACE_DEBUG.md L45–55](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/CLC_TRACE_DEBUG.md?plain=1#L45-L55)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-4623ed5137d88"></a>本段的限定条件 | [L3](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/CLC_TRACE_DEBUG.md?plain=1#L3-L3) |
| <a id="doc-decision-af58af13cc50a"></a><code>FA_LOG_LEVEL=3、&#91;CLC&#93; query ...</code> | [L20](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/CLC_TRACE_DEBUG.md?plain=1#L20-L20) |
| <a id="doc-decision-f66d8326f00b3"></a><code>valid=0</code> | [L50](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/CLC_TRACE_DEBUG.md?plain=1#L50-L50) |
| <a id="doc-decision-236dca6eda909"></a><code>m_blk、h、b、s</code> | [L51](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/CLC_TRACE_DEBUG.md?plain=1#L51-L51) |
| <a id="doc-decision-183211c1c5fb5"></a><code>cta、blockIdx.x</code> | [L52](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/CLC_TRACE_DEBUG.md?plain=1#L52-L52) |
| <a id="doc-decision-b9813b2514f82"></a><code> SM100、FA_LOG_LEVEL=3、SM100</code>；<code>from flash_attn.cute.interface import flash_attn_func、 cute.interface</code>；<code>torch.cuda.synchronize()、 cuda.synchronize</code> | [L1](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/CLC_TRACE_DEBUG.md?plain=1#L1-L1) |

</details>

### 从 HGMMA 反汇编怎样恢复 dK 的 M、N 和 K？

固定例中 3 组 accumulator（R120/R72/R24）给 M=3×64=192，每组 4 条沿 K16 的 HGMMA 对应 K=64。总计 47 条的章节给 40 条 64×112×16 与 7 条 64×192×16；这是同一函数的静态类别，动态执行次数仍需报告。

[SASS_MMA_ANALYSIS.md L64–76](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SASS_MMA_ANALYSIS.md?plain=1#L64-L76)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-b28940e36d39c"></a>本段的限定条件 | [L19](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SASS_MMA_ANALYSIS.md?plain=1#L19-L19) |
| <a id="doc-decision-5bc3bcf113399"></a><code>64×、112×、192×</code> | [L100](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SASS_MMA_ANALYSIS.md?plain=1#L100-L100) |

</details>

### R2P 为何能减少 local/causal mask 的谓词生成？

先把 lane 边界组装成寄存器位图，再从各 byte 的低 7 位生成 P0…P6，selector 0x7f。旧 SASS 例以 4 个 R2P 替换 33 个 ISETP，local mask 有左右两个界；实际节省要按同版目标与同函数编译。

[SM90_R2P_MASKING_SASS.md L39–65](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_R2P_MASKING_SASS.md?plain=1#L39-L65)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-afb4cac1b468e"></a>本段的限定条件 | [L18](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_R2P_MASKING_SASS.md?plain=1#L18-L18) · [L44](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_R2P_MASKING_SASS.md?plain=1#L44-L44) |
| <a id="doc-decision-1f7257a546fc4"></a><code>R2P、ISETP、FSEL</code> | [L61](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_R2P_MASKING_SASS.md?plain=1#L61-L61) |
| <a id="doc-decision-6beecd035889f"></a><code>0x7f、LOP3.LUT、ISETP、4 bytes</code> | [L65](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_R2P_MASKING_SASS.md?plain=1#L65-L65) |

</details>

### varlen backward 为什么地址合法仍会有 NaN？

dq_accum 在各样本间有按 tile 对齐的空隙，preprocess 与 backward 必须使用同一 tile 高度计算 padded_offset。错误的高度仍可落在分配区内，所以 sanitizer 可以报 0 错但清零了别人的区间，合法位置却保留 NaN。

[VARLEN_PREPROCESS_TILE_BUG.md L6–34](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/VARLEN_PREPROCESS_TILE_BUG.md?plain=1#L6-L34)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-3ff1ae9679f03"></a>本段的限定条件 | [L9](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/VARLEN_PREPROCESS_TILE_BUG.md?plain=1#L9-L9) |
| <a id="doc-decision-b05591f8f6122"></a><code>padded_offset、SeqlenInfo.create、tile=128、m_block_size != 128</code> | [L41](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/VARLEN_PREPROCESS_TILE_BUG.md?plain=1#L41-L41) |
| <a id="doc-decision-4e87b9429a7bc"></a><code> SM90、SeqlenInfo.create、flash_bwd_preprocess.py、tile=128、tile_m=m_block_size、SM90</code> | [L1](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/VARLEN_PREPROCESS_TILE_BUG.md?plain=1#L1-L1) |

</details>

### FlashAttention 的训练、推理和显存倍数可以合并吗？

固定材料分别写项目采用、训练 wall-clock 和维度相关的显存对比。8×A100 80 GB、批量、模型和比较基线与推理窗口需分别保留；2K/4K 序列的 10×/20× 是 attention 中间存储量示例，不能读成整个模型吞吐加速。外部用户自行报告的效果保持其原证据级。

训练 README 的 norm 例写 hidden dim 可被 8 整除且≤6144；独立 layer_norm 扩展当前页写≤8192，两条版本/入口不能混写。2.7B 是文中模型规模，8 卡 A100 的训练吞吐不能当每 GPU inference 吞吐。

[README.md L3–24](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/README.md?plain=1#L3-L24) · [README.md L3–24](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/training/README.md?plain=1#L3-L24) · [usage.md L3–24](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/usage.md?plain=1#L3-L24)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-b29672ae6b660"></a>本段的限定条件 | [L493](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/README.md?plain=1#L493-L493) |
| <a id="doc-decision-9063c6c977571"></a><code>10X、20X</code> | [L501](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/README.md?plain=1#L501-L501) |
| <a id="doc-decision-afec4530751b9"></a><code>8 x</code> | [L179](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/training/README.md?plain=1#L179-L179) |
| <a id="doc-decision-4718497aafe99"></a><code>189 TFLOPs</code> | [L6](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/training/README.md?plain=1#L6-L6) |
| <a id="doc-decision-2e37c5b287ded"></a>本段的限定条件 | [L23](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/training/README.md?plain=1#L23-L23) · [L85](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/training/README.md?plain=1#L85-L85) |
| <a id="doc-decision-0ab19c1082cac"></a><code> FlashAttention</code>；<code> CUDA &gt;= 11.8、CUDA &gt;= 11.8</code>；<code> Python 3.8、Python 3.8、Pytorch 1.12</code>；<code> CUDA 11.8、CUDA 11.8</code> | [L1](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/training/README.md?plain=1#L1-L1) |
| <a id="doc-decision-fbe1de5e58b0d"></a><code>2.7x</code> | [L50](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/usage.md?plain=1#L50-L50) |
| <a id="doc-decision-242cf0a7b2469"></a><code>2x</code> | [L79](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/usage.md?plain=1#L79-L79) |
| <a id="doc-decision-99d23b20aae60"></a><code>5.3x</code> | [L62](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/usage.md?plain=1#L62-L62) |
| <a id="doc-decision-e95882f828fe8"></a><code>6.5x、7x</code> | [L84](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/usage.md?plain=1#L84-L84) |
| <a id="doc-decision-df89391b0a49b"></a><code>原选题 FlashAttention</code> | [L1](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/usage.md?plain=1#L1-L1) · [L3–24](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/usage.md?plain=1#L3-L24) |

</details>

### fused dense 与 fused layer norm 各支持哪些形状？

fused-dense 扩展提供 matmul+bias 及其融合激活/反向，支持 BF16 并说明 CUDA≥11.8 的推荐搭配。layer norm 另支持可被 8 整除且不超过 8192 的 hidden dim、并行 residual 等明确变体；一个扩展的 shape 不能转给另一个。

[README.md L1–12](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/fused_dense_lib/README.md?plain=1#L1-L12) · [README.md L1–12](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/README.md?plain=1#L1-L12)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-909dc2a62b4fa"></a>本段的限定条件 | [L1–4](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/fused_dense_lib/README.md?plain=1#L1-L4) |
| <a id="doc-decision-f34bb3fda63c3"></a><code> CUDA &gt;= 11.8、CUDA &gt;= 11.8</code> | [L1](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/fused_dense_lib/README.md?plain=1#L1-L1) |
| <a id="doc-decision-182d9f62101e6"></a>本段的限定条件 | [L6](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/README.md?plain=1#L6-L6) · [L8](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/README.md?plain=1#L8-L8) |
| <a id="doc-decision-ed2d121614e7f"></a><code> FlashAttention</code> | [L1](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/layer_norm/README.md?plain=1#L1-L1) |

</details>

### CI 中的 GPU 名称能否证明所有功能已通过？

FA4 在固定自托管 GPU runner/容器运行指定 CI；FlashInfer 表分别列 RTX 5090 与 RTX PRO 6000 Blackwell、cu129/cu130。job 名与镜像说明待测配置，具体测试是否执行与通过要从该次 CI 回执查。

[README.md L3–15](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tools/ci/README.md?plain=1#L3-L15) · [CONTRIBUTING.md L3–15](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/CONTRIBUTING.md?plain=1#L3-L15)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-a3b890624c185"></a>来源定位、工况或导航 | [L1](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tools/ci/README.md?plain=1#L1-L1) · [L3–15](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/tools/ci/README.md?plain=1#L3-L15) |
| <a id="doc-decision-cd11f5693c4db"></a><code>Test=unit_test_5090；GPU=RTX 5090；CUDA=cu129, cu130</code> | [L84](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/CONTRIBUTING.md?plain=1#L84-L84) |
| <a id="doc-decision-f53a18a412b85"></a><code>Test=unit_test_rtx_pro_6000；GPU=RTX PRO 6000 Blackwell；CUDA=cu129, cu130</code> | [L85](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/CONTRIBUTING.md?plain=1#L85-L85) |

</details>

### FlashInfer 的整库 GPU 支持表和单个 kernel 能否共用门槛？

CompilationContext 可用 supported_major_versions 筛选编译目标，wrapper 再按特性（如 SM90a）检查。SM80 请求 Hopper-only 模块可以在编译目标选择阶段失败。总表的 Turing 7.5、Ampere 8.0/8.6、Ada 8.9、Hopper 9.0 及 Blackwell 10.x/12.x 只表明库覆盖；BF16 GEMM、MX 或新数据路径要看该子模块。示例开发约定限定该固定项目。

[SKILL.md L8–26](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L8-L26) · [README.md L8–26](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/README.md?plain=1#L8-L26)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-21a5ad702eb48"></a><code>CompilationContext、SM90、SM100</code> | [L241](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L241-L241) |
| <a id="doc-decision-54cfc3047e566"></a><code>SM90</code> | [L270](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L270-L270) · [L320](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L320-L320) |
| <a id="doc-decision-10a3bba34aab6"></a><code>SM90、SM100、SM110、SM120</code> | [L277](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L277-L277) · [L351](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L351-L351) |
| <a id="doc-decision-cf81b5e5388a8"></a><code>SM100</code> | [L287](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L287-L287) · [L293](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L293-L293) |
| <a id="doc-decision-facd13c3c35dd"></a><code>RuntimeError: No supported CUDA architectures found for major versions &#91;9, 10, 11, 12&#93;、SM80</code> | [L321](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L321-L321) |
| <a id="doc-decision-005861a0cfd06"></a><code>SM100、SM110</code> | [L329](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L329-L329) |
| <a id="doc-decision-22c99bf4e1aec"></a><code>SM120</code> | [L340](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L340-L340) |
| <a id="doc-decision-d78543708d949"></a><code>Supported Versions=&#91;10, 11, 12&#93;；Architectures=SM100, SM110, SM120；Use Case=Blackwell only</code> | [L366](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L366-L366) |
| <a id="doc-decision-6035b49c3e809"></a><code>Supported Versions=&#91;12&#93;；Architectures=SM120；Use Case=Specific architecture only</code> | [L367](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L367-L367) |
| <a id="doc-decision-de2754cb1d685"></a><code>from flashinfer.utils import is_sm90a_supported</code> | [L377](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L377-L377) |
| <a id="doc-decision-cea492873299b"></a>本段的限定条件 | [L380](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L380-L380) |
| <a id="doc-decision-cd4761ed12d8e"></a><code>SM90a</code> | [L381](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/add-cuda-kernel/SKILL.md?plain=1#L381-L381) |
| <a id="doc-decision-9a067791a324d"></a><code>Architecture=Turing；Compute Capability=SM 7.5；Example GPUs=T4, RTX 20 series</code> | [L67](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/README.md?plain=1#L67-L67) |
| <a id="doc-decision-641af344e3483"></a><code>Architecture=Ampere；Compute Capability=SM 8.0, 8.6；Example GPUs=A100, A10, RTX 30 series</code> | [L68](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/README.md?plain=1#L68-L68) |
| <a id="doc-decision-c8156e06a9e6e"></a><code>Architecture=Ada Lovelace；Compute Capability=SM 8.9；Example GPUs=L4, L40, RTX 40 series</code> | [L69](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/README.md?plain=1#L69-L69) |
| <a id="doc-decision-68c9a08258f3b"></a><code>Architecture=Hopper；Compute Capability=SM 9.0；Example GPUs=H100, H200</code> | [L70](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/README.md?plain=1#L70-L70) |
| <a id="doc-decision-288b8727d2478"></a><code>Architecture=Blackwell；Compute Capability=SM 10.0, 10.3；Example GPUs=B200, B300</code> | [L71](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/README.md?plain=1#L71-L71) |
| <a id="doc-decision-ba264bc789d9a"></a><code>Architecture=Blackwell；Compute Capability=SM 11.0；Example GPUs=Jetson Thor</code> | [L72](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/README.md?plain=1#L72-L72) |
| <a id="doc-decision-87d3a033b9f1e"></a><code>Architecture=Blackwell；Compute Capability=SM 12.0, 12.1；Example GPUs=RTX 50 series, DGX Spark</code> | [L73](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/README.md?plain=1#L73-L73) |
| <a id="doc-decision-99f8b1256e020"></a><code> FlashAttention</code>；<code> SM75、SM75</code>；<code> SM10、SM10</code>；<code> SM100、CUDA 13、SM100</code> | [L18](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/README.md?plain=1#L18-L18) |

</details>

### 为什么一次调试 printf 或同步会改变微秒级计时？

源文的 5–50 μs 快 kernel 对同步和插桩的固定开销敏感。用统一流与多次迭代比较；threadIdx.x==0 是每 block 一个打印者，若只要全 grid 一条还要限制 blockIdx。CUPTI 不可用时的替代计时不能补回缺失的硬件 counter。

[SKILL.md L1–12](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/benchmark-kernel/SKILL.md?plain=1#L1-L12) · [SKILL.md L1–12](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/debug-cuda-crash/SKILL.md?plain=1#L1-L12)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-0f59ecbdb152c"></a>本段的限定条件 | [L248](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/benchmark-kernel/SKILL.md?plain=1#L248-L248) |
| <a id="doc-decision-fd5a744d6c567"></a><code>Kernel Type=Simple kernel；Print Condition=threadIdx.x == 0；Notes=One thread per block</code> | [L366](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/.claude/skills/debug-cuda-crash/SKILL.md?plain=1#L366-L366) |

</details>

### 哪些 FlashInfer 开关能改变受测路径？

FLASHINFER_VALIDATE_INPUTS 增加 MLA wrapper 的宿主检查，AUTOTUNER_LOAD_FROM_FILE 关系到已保存配置，USE_CUDA_NORM 将 norm 切至旧 CUDA 路径，B12X_MICRO_SHARE_INPUT 控微批输入共享。四者不是同一变量；保留其默认值、实际设置和使用模块再比较耗时。

[CLAUDE.md L15–28](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/CLAUDE.md?plain=1#L15-L28)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-91db9a2e03e93"></a><code>Variable=FLASHINFER_VALIDATE_INPUTS；Default=0；Read in=flashinfer/mla/_core.py (MLA wrapper)；Effect=Non-zero / non-empty value enables defensive input validation inside the MLA wrapper. Adds host-side overhead; intended for debugging.</code> | [L532](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/CLAUDE.md?plain=1#L532-L532) |
| <a id="doc-decision-2eadb057ab062"></a><code>Variable=FLASHINFER_AUTOTUNER_LOAD_FROM_FILE；Default=0；Read in=flashinfer/autotuner.py；Effect=1 loads previously serialized autotune results from disk instead of re-running the search.</code> | [L533](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/CLAUDE.md?plain=1#L533-L533) |
| <a id="doc-decision-249da7d3e7b43"></a><code>Variable=FLASHINFER_USE_CUDA_NORM；Default=0；Read in=flashinfer/norm/__init__.py；Effect=1 switches the norm path from the default backend to the legacy CUDA-only kernels. Diagnostic toggle.</code> | [L536](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/CLAUDE.md?plain=1#L536-L536) |
| <a id="doc-decision-d69b133b3f3bc"></a><code>Variable=FLASHINFER_B12X_MICRO_SHARE_INPUT；Default=1；Read in=flashinfer/fused_moe/cute_dsl/blackwell_sm12x/moe_dispatch.py；Effect=0 disables the B12x MoE micro-batch input-sharing optimization. Internal/experimental — leave at the default unless investigating an SM12x MoE regression.</code> | [L538](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/CLAUDE.md?plain=1#L538-L538) |

</details>

### 同一条 FlashInfer 测试列表为何跳过某个 backend？

routine、实际 compute capability、dtype、paged/ragged layout 与可用后端共同决定候选。示例日志的 fa3 warning 是该测试配置不支持，不能记作一次 kernel 失败或成功。GDN decode T=1 异于 chunk varlen prefill；MoE all-to-all dispatch+combine 多 GPU 需 mpirun，FP8/FP4 分组和 q/out dtype 有各自参数；以实际记录的 routine/参数/单位归账。

量化/benchmark 中 --k 须可被 32 整除是对应 routine 的列数合同。使用 FP8 Q 时还须显式给出受支持的 --out_dtype。样例 fa3 警告跳过 compute capability 10.0 的特定 routine。

[README.md L8–26](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L8-L26) · [sample_testlist_output.txt L8–26](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L8-L26)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-fc589c6ca7f7e"></a><code>moe_a2a_dispatch_combine、mpirun</code> | [L36](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L36-L36) |
| <a id="doc-decision-53efa8f14451c"></a><code>gated_delta_rule_decode、--state_layout、gated_delta_rule_decode_pretranspose、--state_dtype bfloat16、flashinfer、triton</code> | [L81](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L81-L81) |
| <a id="doc-decision-91c456a11c7e8"></a><code>chunk_gated_delta_rule、--s_qo、flashinfer、fla、SM90、SM100</code> | [L83](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L83-L83) |
| <a id="doc-decision-1ee89ec170f93"></a>本段的限定条件 | [L119](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L119-L119) · [L281](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L281-L281) |
| <a id="doc-decision-1621cfbf75f0f"></a><code>Flag=--out_dtype；Description=Data type for the output tensor. Default: same as q_dtype. Supports bfloat16, float16. Required when q_dtype is FP8.</code> | [L218](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L218-L218) |
| <a id="doc-decision-63de0871966f0"></a><code>Flag=--quantized_input；Description=For nvfp4 only: quantize input activations to FP4</code> | [L261](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L261-L261) |
| <a id="doc-decision-971295d4a0a64"></a><code>Routing Method=deepseek_v3；Requirements=top_k &lt;= 8, topk_group &lt;= 4, requires --n_group, --topk_group, --routed_scaling_factor, --use_routing_bias；Compatible MOE Types=FP4, FP8 Block Scale</code> | [L273](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L273-L273) |
| <a id="doc-decision-8f0322f3d33d1"></a><code>Routing Method=llama4；Requirements=top_k == 1, requires --routed_scaling_factor, --use_routing_bias, --use_routing_scales_on_input. Do NOT use --n_group or --topk_group；Compatible MOE Types=FP8 Per-Tensor</code> | [L275](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L275-L275) |
| <a id="doc-decision-a98cc1aef0b58"></a><code>Flag=--use_global_scale；Description=Use global scale factor for NVFP4 format (FP4 routines only)</code> | [L384](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L384-L384) |
| <a id="doc-decision-8fb674a31f1a8"></a><code>Flag=--is_sf_swizzled_layout；Description=Use swizzled scale factor layout for tensor core GEMM (FP4 routines only)</code> | [L385](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L385-L385) |
| <a id="doc-decision-97c9e100ad39b"></a><code>Flag=--update_state；Description=MTP only: write the final state back (disable_state_update=False). BF16 state always updates in-place</code> | [L475](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L475-L475) |
| <a id="doc-decision-ac3b2c8aff041"></a><code>SM10</code> | [L573](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L573-L573) · [L574](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L574-L574) |
| <a id="doc-decision-75a7b941e4eb2"></a><code>Flag=--k；Description=Number of columns in input tensor (must be divisible by 32)</code> | [L392](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/README.md?plain=1#L392-L392) |
| <a id="doc-decision-1033c7e438ed3"></a>本段的限定条件 | [L7](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L7-L7) |

</details>

### 一个模块能导入，哪些算子仍需另外的 backend 或架构？

comm 提供分布式通信原语，green_ctx 创建 CUDA green context；两者都不等于运行 GEMM。cudnn attention 经相应 cuDNN runtime，cute_dsl 和部分 MoE/GEMM 导出还要存在匹配的 nvidia-cutlass-dsl 包与架构。grouped_mm 是 MoE 的多问题矩阵乘；quantization 的表示/scale 与 logits processor 的采样前处理各由其参数决定。以该模块在此版本的具体入口为准。

mxfp8_grouped_quantize 还需文中所指的 cuTile backend、SM100+ 与可选依赖；原 API 导出表不能替其实际配置作证。

[comm.rst L5–23](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/comm.rst#L5-L23) · [cudnn.rst L5–17](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/cudnn.rst#L5-L17) · [cute_dsl.rst L5–23](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/cute_dsl.rst#L5-L23) · [fused_moe.rst L5–23](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/fused_moe.rst#L5-L23) · [gemm.rst L5–23](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/gemm.rst#L5-L23) · [green_ctx.rst L5–17](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/green_ctx.rst#L5-L17) · [grouped_mm.rst L5–23](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/grouped_mm.rst#L5-L23) · [logits_processor.rst L5–23](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/logits_processor.rst#L5-L23) · [quantization.rst L5–23](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/quantization.rst#L5-L23)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-38a6bbfc9e41c"></a>本段的限定条件 | [L8](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/comm.rst#L8-L8) |
| <a id="doc-decision-5bad30dcd4263"></a><code>BatchPrefillWithPagedKVCacheWrapper、BatchDecodeWithPagedKVCacheWrapper</code> | [L6–9](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/cudnn.rst#L6-L9) |
| <a id="doc-decision-0e3e71624a3ec"></a><code>nvidia-cutlass-dsl、is_cute_dsl_available()</code> | [L6–9](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/cute_dsl.rst#L6-L9) |
| <a id="doc-decision-0b898c6b7fe76"></a><code>grouped_gemm_nt_masked、Sm100BlockScaledPersistentDenseGemmKernel、create_scale_factor_tensor、flashinfer.cute_dsl、gemm、flashinfer.gemm</code> | [L13–17](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/cute_dsl.rst#L13-L17) |
| <a id="doc-decision-567428b088bbc"></a>本段的限定条件 | [L8](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/fused_moe.rst#L8-L8) |
| <a id="doc-decision-ab165d0b683a7"></a><code>nvidia-cutlass-dsl</code> | [L71–72](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/fused_moe.rst#L71-L72) |
| <a id="doc-decision-65a52ab874002"></a>本段的限定条件 | [L8](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/gemm.rst#L8-L8) |
| <a id="doc-decision-0969f09aaa3a1"></a>本段的限定条件 | [L8](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/green_ctx.rst#L8-L8) |
| <a id="doc-decision-d621183f97eec"></a><code>m_indptr</code> | [L8–10](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/grouped_mm.rst#L8-L10) |
| <a id="doc-decision-123de837c8987"></a><code>def legalize(self, input_type: TensorType) -&gt; List&#91;&quot;Op&quot;&#93;: return &#91;CustomOp(**self.params)&#93;</code> | [L80–81](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/logits_processor.rst#L80-L81) |
| <a id="doc-decision-d1ee9cd28ca14"></a><code>return CustomOp()</code> | [L106](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/logits_processor.rst#L106-L106) |
| <a id="doc-decision-9b43d6e81cacf"></a><code>mxfp8_grouped_quantize、SM100</code> | [L84](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/api/quantization.rst#L84-L84) |

</details>

### 两个 profile/cache 同时命中时选哪个 tactic？

固定版本优先本进程实测缓存，其次是 load_configs/autotune(cache=...) 导入的用户文件。第三层 bundled 配置只有显式 FLASHINFER_AUTOTUNER_LOAD_FROM_FILE=1 且当前不在调优时才查询，最后用 runner 必须实现的 tactic −1。cache key 含 op、输入 profile 与 runner，不能把未测配置写成此次实跑；版本或 GPU 变化时要重验。

增量调优先读既有文件，以新实测覆盖同键后再保存；启用 tuning 时命中可跳过重复 profiling，具体命中/缓存版本按文中规则。

[autotuning.rst L72–89](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L72-L89)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-929ac79824249"></a>本段的限定条件 | [L12–15](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L12-L15) |
| <a id="doc-decision-621173ba85951"></a><code>tune_mode=False、flashinfer.autotune(False)</code> | [L49–50](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L49-L50) |
| <a id="doc-decision-e0f87ee45583f"></a><code>load_configs()、autotune(cache=...)、.py、FLASHINFER_AUTOTUNER_LOAD_FROM_FILE=1</code> | [L78–85](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L78-L85) |
| <a id="doc-decision-48a65d0f8194d"></a><code>cache</code> | [L96–99](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L96-L99) |
| <a id="doc-decision-8f25a64e1e58f"></a><code>autotune(True, cache=path)</code> | [L164–166](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L164-L166) |
| <a id="doc-decision-40a169d1f1f4d"></a><code>(operation, runner)</code> | [L170–171](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L170-L171) |
| <a id="doc-decision-3c7e516c1cb21"></a><code>--autotune_cache</code> | [L176](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L176-L176) |
| <a id="doc-decision-d82dffbf19a8f"></a><code>(custom_op, runner_class_name, optimization_profile)、&#91;runner_class_name, tactic&#93;</code> | [L201–203](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L201-L203) |
| <a id="doc-decision-0b888286eb9a3"></a><code>_metadata</code> | [L231–238](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L231-L238) |
| <a id="doc-decision-e26a2a71cd074"></a><code>(tile_size, gemm1_tactic, gemm2_tactic)</code> | [L245–247](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L245-L247) |
| <a id="doc-decision-6a7ac0e2dfb01"></a><code>tune_mode=True</code> | [L279–281](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L279-L281) |
| <a id="doc-decision-8f06cdf35c9c7"></a><code>AutoTuner、threading.RLock、search_cache、choose_one、save_configs、load_configs、clear_cache、autotune()</code> | [L349–353](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L349-L353) |
| <a id="doc-decision-a87fc7bba11d5"></a><code>AutoTuner</code> | [L362–364](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L362-L364) |
| <a id="doc-decision-012e2e63214d7"></a><code>os.replace</code> | [L366–368](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L366-L368) |
| <a id="doc-decision-43fdb86dbcbab"></a><code>save_configs</code> | [L369–373](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L369-L373) |
| <a id="doc-decision-ddc755a8ac856"></a><code>torchrun</code> | [L386–387](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L386-L387) |
| <a id="doc-decision-e607954db40a9"></a><code>os.replace()、rename()</code> | [L403–406](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/autotuning.rst#L403-L406) |

</details>

### 安装与 CLI 检查通过后是否已有实机结果？

FlashInfer 以 PyTorch 和相应 CUDA 后端发布，CLI 管理/检查模块与构建产物。固定 requirements 对 apache-tvm-ffi 限制 ≥0.1.6、<0.2、排除 0.1.8 和 0.1.8.post0；其他模块另有例外。包可加载只是依赖阶段，实际设备选择、输入及正确性仍需核。

[cli.rst L1–15](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/cli.rst#L1-L15) · [index.rst L1–15](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/index.rst#L1-L15) · [installation.rst L1–15](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/installation.rst#L1-L15) · [requirements.txt L1–14](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/requirements.txt#L1-L14)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-124b402f79da5"></a>本段的限定条件 | [L6](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/cli.rst#L6-L6) |
| <a id="doc-decision-98264ff031dc9"></a>来源定位、工况或导航 | [L11](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/index.rst#L11-L11) |
| <a id="doc-decision-4e2cb876fd33c"></a><code>PyTorch &lt;https://pytorch.org/&gt;</code> | [L8–9](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/installation.rst#L8-L9) |
| <a id="doc-decision-55e94e7194277"></a>本段的限定条件 | [L4](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/installation.rst#L4-L4) · [L1–15](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/installation.rst#L1-L15) |
| <a id="doc-decision-ea87080ac7e11"></a>本段的限定条件 | [L1](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/requirements.txt#L1-L1) |

</details>

### MoELayer 的自动 winner 与同形状最快毫秒数一定相同吗？

设计文档针对 DeepSeek-V3、B200、hidden=7168、intermediate=2048、256 专家、top_k=8、NVFP4+SwiGLU、EP=1 比较两 backend。1 token 表中 0.046/0.042 ms，但 winner 标了另一项并注明噪声；应对照每 token 桶、tactic 的同一工况及 winner_backend/reset_winner。设计草案中的未来 API 与作者本次 benchmark 命令的实际结果分开。

固定 EP=1 扫描的 winner 在 512–1024 token 间翻转；t=1 两候选约差 4 μs，在噪声内。EP=16 的错误基准用全局 0…255 ID 配 16 个本地专家、offset=0，跳过许多 token；改成本地 routing 的 MVP 仍不代表跨 rank 的真实 wide-EP。legacy 与 unified、候选重计时与 selector 自选时长分开，不能把跳过计算计为带宽。

[flashinfer_moe_api.md L738–766](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L738-L766)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-a99fe757bcb1f"></a><code>EP16 tokens=1；CuteDSL (ms)=0.045；TRTLLM-gen (ms)=0.045；winner=~tie；bandwidth=~4.4 TB/s</code> | [L769](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L769-L769) |
| <a id="doc-decision-92c38c1ebc09a"></a><code>EP16 tokens=16；CuteDSL (ms)=0.077；TRTLLM-gen (ms)=0.073；winner=trtllm_fp4_routed；bandwidth=~5.5 TB/s</code> | [L770](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L770-L770) |
| <a id="doc-decision-c1bfb79c95f6e"></a><code>EP16 tokens=4096；CuteDSL (ms)=0.696；TRTLLM-gen (ms)=0.975；winner=cute_dsl_nvfp4；bandwidth=~0.68 TB/s</code> | [L771](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L771-L771) |
| <a id="doc-decision-8ff815c21abb2"></a><code>num_tokens=1；legacy trtllm_fp4_block_scale_moe=0.047 ms；unified trtllm_fp4_routed=0.041 ms；Δ (unified − legacy)=−13%；unified cute_dsl_nvfp4=0.045 ms；MoELayer winner=trtllm_fp4_routed</code> | [L789](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L789-L789) |
| <a id="doc-decision-e61f1803c4eb9"></a><code>num_tokens=1024；legacy trtllm_fp4_block_scale_moe=1.412 ms；unified trtllm_fp4_routed=1.300 ms；Δ (unified − legacy)=−8%；unified cute_dsl_nvfp4=1.199 ms；MoELayer winner=cute_dsl_nvfp4</code> | [L790](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L790-L790) |
| <a id="doc-decision-3347fef6e244d"></a><code>--refcheck、compute_reference_moe_fp4、&#91;REFCHECK&#93; unified/&lt;backend&gt;: PASS/FAIL、--allow_output_mismatch、cute_dsl_nvfp4、trtllm_fp4_routed</code> | [L736](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L736-L736) |
| <a id="doc-decision-dcda9acdaa612"></a><code>--refcheck、1024 tokens、512 tokens</code> | [L757](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L757-L757) |
| <a id="doc-decision-4f77a3fb9aacd"></a><code>4 µs</code> | [L759](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L759-L759) |
| <a id="doc-decision-42ae5f42ede82"></a><code>offset=0、selected ∈ &#91;0, local_num_experts)、50 TB/s</code> | [L765](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L765-L765) |
| <a id="doc-decision-5c860af8e9dfc"></a><code>--refcheck、moe_ep、compute_reference_moe_fp4、num_local_experts、local_expert_offset、bench_moe_deepseek.py、local_fraction = num_local_experts/num_experts、6 TB/s</code> | [L773](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L773-L773) |
| <a id="doc-decision-f9942dda8858e"></a>本段的限定条件 | [L792](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L792-L792) · [L796](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L796-L796) |
| <a id="doc-decision-c1ad61644fea6"></a><code>6 µs、0.11 ms</code> | [L794](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/design_docs/flashinfer_moe_api.md?plain=1#L794-L794) |

</details>

### fi_trace 导出的 definition 与 Trace Apply 的替换何时一致？

导出以 JSON 描述操作、dtype、固定/变量轴与调用合同，环境开关在实际调用时读取。Apply 显式将 definition_name 关联到 callable/Solution，或从受选目录扫描；重复定义应按原规则处理。const axes 决定专用名，batch/seq 等变量轴允许变化；替换必须保持原 API 的值返回、out/lse 缓冲或 in-place 副作用。记录 schema 并不自动执行替换。

const 轴如 hidden_size 或 head_dim 决定 definition 名；没有解或检查不匹配时原 wrapper 的 fallback 行为按本版本处理。一个目录不能用两个可应用解偷偷覆盖同一 definition。

[fi_trace.rst L8–28](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/fi_trace.rst#L8-L28) · [trace_apply.rst L8–28](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/trace_apply.rst#L8-L28)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-832a61e155443"></a><code>flashinfer-bench &lt;https://github.com/flashinfer-ai/flashinfer-bench&gt;</code> | [L11–14](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/fi_trace.rst#L11-L14) |
| <a id="doc-decision-b5332f9006d84"></a><code>import flashinfer、python -m</code> | [L59–60](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/fi_trace.rst#L59-L60) |
| <a id="doc-decision-2764057d4a90a"></a><code>rmsnorm、hidden_size=7168</code> | [L65–66](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/fi_trace.rst#L65-L66) |
| <a id="doc-decision-287345e9b69ac"></a><code>&quot;var&quot;、&quot;const&quot;、&quot;value&quot;</code> | [L109–111](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/fi_trace.rst#L109-L111) |
| <a id="doc-decision-7edd7f3eeedcb"></a><code>def my_dispatch(**kwargs): return _TEMPLATES.get(int(kwargs.get(&quot;routing_method_type&quot;, 0)))</code> | [L291–292](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/fi_trace.rst#L291-L292) |
| <a id="doc-decision-071bb2816b4b8"></a><code>param=、Const、.fi_trace()、dtype == &quot;unknown&quot;</code> | [L312–318](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/fi_trace.rst#L312-L318) |
| <a id="doc-decision-ff73019e1ab70"></a>本段的限定条件 | [L4](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/fi_trace.rst#L4-L4) · [L8–28](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/fi_trace.rst#L8-L28) |
| <a id="doc-decision-8ff3af4e5cdef"></a><code>enable_apply、{definition_name: solution}、~flashinfer.trace.Solution</code> | [L16–18](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/trace_apply.rst#L16-L18) |
| <a id="doc-decision-3f7421a364d38"></a><code>def my_rmsnorm(hidden_states, weight, eps=1e-6): x = hidden_states.float() y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) return (y * weight.float()).to(hidden_states.dtype)</code> | [L26–29](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/trace_apply.rst#L26-L29) |
| <a id="doc-decision-27a18aa7cda3a"></a>本段的限定条件 | [L31–35](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/trace_apply.rst#L31-L35) |
| <a id="doc-decision-aec0f691257b6"></a><code>FLASHINFER_TRACE_APPLY、1、FLASHINFER_TRACE_APPLY_PATH</code> | [L43–48](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/trace_apply.rst#L43-L48) |
| <a id="doc-decision-191ac2715b908"></a><code>FLASHINFER_TRACE_APPLY_PATH、solutions/</code> | [L53–56](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/trace_apply.rst#L53-L56) |
| <a id="doc-decision-dd62eaf639e03"></a><code>TraceTemplate、name_prefix、rmsnorm、hidden_size=4096、&quot;rmsnorm_h4096&quot;</code> | [L61–66](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/trace_apply.rst#L61-L66) |
| <a id="doc-decision-099591faf0e0f"></a><code>hidden_size、head_dim</code> | [L68–71](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/trace_apply.rst#L68-L71) |
| <a id="doc-decision-b882ec05a2685"></a><code>~flashinfer.trace.Solution、python、triton、cutedsl、cutile、tilelang、cpp、cuda、cutlass、flashinfer.jit</code> | [L83–87](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/trace_apply.rst#L83-L87) |
| <a id="doc-decision-3b05cc8d1971b"></a><code>out=、lse=、fused_add_rmsnorm、return_lse、rmsnorm(x, w, out=buf)、buf</code> | [L89–94](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/trace_apply.rst#L89-L94) |

</details>

### 日志过滤通过后为何仍可能无法按原 stride 回放？

Level 10 才走输入/输出 dump 配置。若设置 INCLUDE 必须先命中，再以 EXCLUDE 排除；类方法按 ClassName.method_name 匹配。SafeTensors 把张量存成连续表示，会丢原 stride 或非连续布局，需保留布局时使用合适格式。graph capture 的 pending_flush 与已写完整数据不同。回放必须核对保存的 dtype、shape、stride 与调用状态。

恢复图中 captured 但尚未 flush 的记录不会凭空保存所有原张量；session.jsonl 与每个 metadata.jsonl 各有自己的状态。

[logging.rst L90–115](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L90-L115)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-9e07a0766ed6c"></a>本段的限定条件 | [L79](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L79-L79) |
| <a id="doc-decision-db4b4b6bf6072"></a><code>torch.save()</code> | [L117–118](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L117-L118) |
| <a id="doc-decision-5e72e85eecea6"></a><code>torch.save</code> | [L124–127](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L124-L127) |
| <a id="doc-decision-e04c8cf54290a"></a><code>ClassName.method_name</code> | [L167](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L167-L167) |
| <a id="doc-decision-443c2564a1801"></a><code>FLASHINFER_DUMP_INCLUDE、FLASHINFER_DUMP_EXCLUDE</code> | [L171–173](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L171-L173) |
| <a id="doc-decision-8fdc5d994a9ee"></a><code>printf、torch.cuda.graph(...)</code> | [L239–241](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L239-L241) |
| <a id="doc-decision-8077d46151309"></a><code>torch.cuda.CUDAGraph.replay、flashinfer.api_logging.flush_graph_dumps、graph_flushes/flush_XXXX/、inputs.pt、outputs.pt</code> | [L273–278](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L273-L278) |
| <a id="doc-decision-c3c3c5882e888"></a><code>torch.cuda.CUDAGraph.capture_begin、capture_end</code> | [L284–288](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L284-L288) |
| <a id="doc-decision-4e4745f89ede2"></a><code>&lt;dump_dir&gt;/graph_flushes/flush_0001/inputs.pt、&lt;dump_dir&gt;/graph_flushes/flush_0002/inputs.pt、flashinfer.api_logging.flush_graph_dumps、flashinfer.api_logging.clear_graph_dumps</code> | [L305–312](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L305-L312) |
| <a id="doc-decision-fecc71187a749"></a><code>bmm_fp8</code> | [L487](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L487-L487) |
| <a id="doc-decision-8b3b5e45b8818"></a><code> cuda.graph、torch.cuda.graph(...)</code>；<code> cuda.CUDAGraph.replay、torch.cuda.CUDAGraph.replay</code>；<code> cuda.CUDAGraph.capture_begin、torch.cuda.CUDAGraph.capture_begin、capture_end</code>；<code>torch.cuda.synchronize()、 cuda.synchronize</code>；<code> cuda.CUDAGraph</code> | [L4](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/logging.rst#L4-L4) |

</details>

### JAX TVM-FFI 文档构建成功是否意味着 GPU 样例执行过？

该教程用 jax-tvm-ffi 调用 FlashInfer GPU kernel，列 CUDA≥12.6、Python≥3.10 等先决条件。默认文档构建不执行 Sphinx-Gallery 示例；需要匹配 CUDA/JAX 环境加载并用正确输出才能形成运行证据。

[README.rst L3–20](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/jax_tvm_ffi/README.rst#L3-L20)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-b5deb71105c97"></a>本段的限定条件 | [L27–29](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/jax_tvm_ffi/README.rst#L27-L29) |
| <a id="doc-decision-fda555a10652e"></a><code> CUDA 12.6、CUDA 12.6</code>；<code> Python 3.10、Python 3.10</code> | [L2](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/jax_tvm_ffi/README.rst#L2-L2) |

</details>

### paged KV 和 ragged KV 的 indptr 是否表示相同的数量？

NHD 的末三轴为 token、head、head_dim，HND 为 head、token、head_dim。ragged 数据紧凑连接，indptr 相邻之差是该请求 token 数；paged 的 kv_indptr 则索引页表，最后一页长度另存。非空请求序列长=(页数−1)×page_size+last_page_len。MLA 的 latent/rope 与多头 KV 分开，custom mask flatten 后使用自己的 q×kv 长度/指针。不要以页号或 indptr 当原 token 地址。

ragged mask 按 query 主轴、KV 次轴 flatten。每个请求的 mask 区间长度是该请求 Q_len×KV_len，不能照抄 kv_indptr 作为 mask_indptr。

[kv_layout.rst L99–132](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L99-L132)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-256e2dbfddc03"></a><code>NHD、HND</code> | [L9](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L9-L9) |
| <a id="doc-decision-e0edc0d6aa59e"></a><code>NHD、(seq_len, num_heads, head_dim)</code> | [L11](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L11-L11) |
| <a id="doc-decision-44c63ce64d93f"></a><code>HND、(num_heads, seq_len, head_dim)</code> | [L12](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L12-L12) |
| <a id="doc-decision-ad7bf629d3f31"></a><code>NHD、xW_k、xW_v、HND</code> | [L14–20](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L14-L20) |
| <a id="doc-decision-6da55c0ad7a84"></a>本段的限定条件 | [L27](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L27-L27) |
| <a id="doc-decision-7c9d763a26338"></a><code>data、indptr、num_requests+1、indptr&#91;i+1&#93;-indptr&#91;i&#93;、i、(indptr&#91;-1&#93;, num_heads, head_dim)、NHD</code> | [L34–38](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L34-L38) |
| <a id="doc-decision-c485390a68128"></a><code>flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper、flashinfer.prefill.BatchPrefillWithRaggedKVCacheWrapper、qo_indptr、kv_indptr、custom_mask、begin_forward</code> | [L87–89](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L87-L89) |
| <a id="doc-decision-73b75017b161b"></a><code>vLLM &lt;https://arxiv.org/pdf/2309.06180.pdf&gt;、CSR format &lt;https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html&gt;</code> | [L99–104](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L99-L104) |
| <a id="doc-decision-ddddebd59c3f9"></a><code>page_indices、last_page_len、i、page_size * (len(page_indices&#91;i&#93;) - 1) + last_page_length&#91;i&#93;</code> | [L111–113](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L111-L113) |
| <a id="doc-decision-b0d19d550d722"></a><code>last_page_len、page_size</code> | [L115–116](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L115-L116) |
| <a id="doc-decision-9e56f495cf6c4"></a><code>kv_indptr、num_requests+1、&#91;0, len(page_indices&#91;0&#93;), len(page_indices&#91;0&#93;)+len(page_indices&#91;1&#93;), ...&#93;、kv_page_indices、kv_indptr&#91;-1&#93;、page_indices、kv_last_page_lens、num_requests、last_page_length</code> | [L118–121](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L118-L121) |
| <a id="doc-decision-84248f492d4b1"></a><code>max_num_pages、page_size、2</code> | [L141–142](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L141-L142) |
| <a id="doc-decision-b3821b9d8e18f"></a><code>indptr、int32、int64、kv_page_indices、kv_last_page_lens</code> | [L144–145](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L144-L145) |
| <a id="doc-decision-950e1652c6806"></a><code>flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper、flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper</code> | [L177–178](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L177-L178) |
| <a id="doc-decision-11d02832c4f42"></a><code>cascade inference &lt;https://flashinfer.ai/2024/02/02/cascade-inference.html&gt;、qo_indptr、kv_page_indptr、kv_page_indices、kv_last_page_len、page-layout</code> | [L185–191](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/kv_layout.rst#L185-L191) |

</details>

### 两块 attention 的结果可以直接取均值吗？

相同 query 的不相交 KV 集合各给归一化输出 v_i 与 LSE s_i；合并使用 s=logsumexp(s_i)，以 exp(s_i−s) 组合各 v_i。用相同对数底、缩放与 mask，空集要处理。这个摘要的结合/交换性支持 KV 序列分片、共享前缀与 cascade；普通算术平均只在权重恰好相等时成立。

[recursive_attention.rst L21–55](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/recursive_attention.rst#L21-L55)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-653f5d58c42de"></a><code>s_i = \mathbf{q}\mathbf{k}_i^T、\mathbf{q}、\mathbf{k}_i、i、I</code> | [L12–14](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/recursive_attention.rst#L12-L14) |
| <a id="doc-decision-78b2a4ad9ddb7"></a><code>softmax、I、\mathbf{v}(\{1,2,\cdots, n\})、(s(I), \mathbf{v}(I))、\oplus、s</code> | [L26–27](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/recursive_attention.rst#L26-L27) |
| <a id="doc-decision-2e135b7a80b92"></a>本段的限定条件 | [L38](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/recursive_attention.rst#L38-L38) |
| <a id="doc-decision-9f4eb7ae46bcc"></a><code>s、lse</code> | [L47](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/recursive_attention.rst#L47-L47) |
| <a id="doc-decision-2275ee8854537"></a><code>\oplus</code> | [L52–54](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/recursive_attention.rst#L52-L54) |
| <a id="doc-decision-0f434cb099d34"></a><code>blog post &lt;https://crfm.stanford.edu/2023/10/12/flashdecoding.html&gt;</code> | [L67–73](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/recursive_attention.rst#L67-L73) |
| <a id="doc-decision-13eade27a3c3b"></a><code>apiattention、_return_lse、v、s</code> | [L81–82](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/tutorials/recursive_attention.rst#L81-L82) |

</details>

### routing_replay_out 大于本次 num_tokens 为什么合法？

固定实现允许 dim0≥num_tokens，以便 CUDA Graph 按最大容量预分配；只消费/写本次有效前缀，字段为各 token 的 top-k expert IDs。非 Triton 的指定 MoE 路径才接受这个可选 buffer，shape、dtype 与视图的 stride 仍需满足真实 wrapper。

[vllm_routing_replay_integration.md L31–49](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/vllm_routing_replay_integration.md?plain=1#L31-L49)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-cde12d6951456"></a><code>routing_replay_out</code> | [L5–8](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/vllm_routing_replay_integration.md?plain=1#L5-L8) · [L47](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/vllm_routing_replay_integration.md?plain=1#L47-L47) |
| <a id="doc-decision-cff2184d59f0e"></a><code>num_tokens、max_num_batched_tokens、routing_logits.shape&#91;0&#93;、routing_replay_out.shape&#91;0&#93;</code> | [L36–38](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/vllm_routing_replay_integration.md?plain=1#L36-L38) |
| <a id="doc-decision-91312eec8d18a"></a><code>dim0 == num_tokens、dim0 &gt;= num_tokens、dim1 == top_k</code> | [L40–41](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/vllm_routing_replay_integration.md?plain=1#L40-L41) |
| <a id="doc-decision-0bcfebcbb24a5"></a>本段的限定条件 | [L1](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/vllm_routing_replay_integration.md?plain=1#L1-L1) · [L31–49](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/docs/vllm_routing_replay_integration.md?plain=1#L31-L49) |

</details>

### FlashInfer profiler 和参考实现各自可以验证什么？

内核内 trace 可观察特定 warp/scope，插入 threadfence_block 等会扰动测量，Chrome trace 同 track 重叠也有限制。reference correctness 按每项真实 dtype、atol/rtol 和原 unit test 交涉；表里列测试名不代表本次已跑 profiler 或覆盖全部输入。

[README.md L4–17](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/profiler/README.md?plain=1#L4-L17) · [reference_correctness_standards.md L4–17](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/reference_correctness_standards.md?plain=1#L4-L17)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-53f39caf9c367"></a>本段的限定条件 | [L3](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/profiler/README.md?plain=1#L3-L3) · [L7](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/profiler/README.md?plain=1#L7-L7) |
| <a id="doc-decision-55fa07f9d65d3"></a><code>__threadfence_block()</code> | [L39](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/profiler/README.md?plain=1#L39-L39) |
| <a id="doc-decision-3728b2b68b7c3"></a>来源定位、工况或导航 | [L43](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/profiler/README.md?plain=1#L43-L43) |
| <a id="doc-decision-834f07cc072a5"></a><code>Reference test file=test_batch_pod_run_reference_correctness.py；Unit test source=tests/utils/test_pod_kernels.py；Unit-test-source standard=fp16 POD output close at 1e-3/1e-3.；Old trace standard=Decode output close only: atol=1e-3, rtol=1e-3.；New trace standard=Decode output close only: atol=1e-3, rtol=1e-3.</code> | [L26](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/reference_correctness_standards.md?plain=1#L26-L26) |
| <a id="doc-decision-dba631a475cdb"></a>本段的限定条件 | [L1](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/reference_correctness_standards.md?plain=1#L1-L1) · [L4–17](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/tests/trace/reference_correctness_standards.md?plain=1#L4-L17) |

</details>

### QuACK TVM-FFI 怎么决定要不要重新编译？

@jit_cache 使用进程 dict 和文件 .o，dtype、布局 major、tile、cluster、激活等决定特化。不同 tensor 共用同一个 sym_int 表示运行时维数应相等；gather 后 row count 可需另建符号。NamedTuple/ParamsBase 在重建时依模板顺序切 MLIR 值，Constexpr 字段值固化，调用时可传 None。冷构图、PTX/JIT link 与热 callable 分开记，作者约 100 ms 属特定 kernel。

用户 epilogue_args 的 NamedTuple 与 lowered ParamsBase 不是同一构造入口，new_from_mlir_values 应按每个动态字段消耗的 MLIR 项数切片。

[caching_and_parallel_compilation.md L6–22](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/caching_and_parallel_compilation.md?plain=1#L6-L22) · [tvm_ffi_compilation.md L6–22](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/tvm_ffi_compilation.md?plain=1#L6-L22)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-a96eeae2ec5bd"></a><code>100ms</code> | [L4](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/caching_and_parallel_compilation.md?plain=1#L4-L4) |
| <a id="doc-decision-e2e73dd8516ef"></a><code>@jit_cache、.o</code> | [L9–10](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/tvm_ffi_compilation.md?plain=1#L9-L10) |
| <a id="doc-decision-f315da2044fed"></a><code>@mlir_namedtuple、__new_from_mlir_values__</code> | [L62–64](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/tvm_ffi_compilation.md?plain=1#L62-L64) |
| <a id="doc-decision-998e08a736dd4"></a><code>_namedtuple_new_from_mlir_values(self, values)、self、None、StaticTypes、cutlass.new_from_mlir_values(field_val, values&#91;:n_items&#93;)</code> | [L77–82](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/tvm_ffi_compilation.md?plain=1#L77-L82) |
| <a id="doc-decision-f6f75031a784d"></a><code>cutlass.Constexpr&#91;T&#93;、None</code> | [L86–87](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/tvm_ffi_compilation.md?plain=1#L86-L87) |
| <a id="doc-decision-f9358e79baf86"></a><code>act_fn、Constexpr&#91;Callable&#93;</code> | [L98–99](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/tvm_ffi_compilation.md?plain=1#L98-L99) |
| <a id="doc-decision-fc81c4d900bbf"></a><code>tuple、epilogue_args: tuple、type(arg)</code> | [L103–105](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/tvm_ffi_compilation.md?plain=1#L103-L105) |
| <a id="doc-decision-7acc44b4c0e7e"></a><code>ParamsBase、epi_to_underlying_arguments</code> | [L115–117](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/tvm_ffi_compilation.md?plain=1#L115-L117) |
| <a id="doc-decision-1706afd601fb3"></a><code>@jit_cache</code> | [L152–153](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/tvm_ffi_compilation.md?plain=1#L152-L153) |
| <a id="doc-decision-aca2f4c12c77e"></a><code> cute.sym_int、cute.sym_int()</code>；<code> cute.Tensor</code>；<code> cutlass.Constexpr</code>；<code> cutlass.new_from_mlir_values、cutlass.new_from_mlir_values(field_val, values&#91;:n_items&#93;)</code>；<code> cutlass.extract_mlir_values</code>；<code> cute.compile</code> | [L1](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/tvm_ffi_compilation.md?plain=1#L1-L1) |

</details>

### 用 f64 承载 complex64 时，为什么从 shared view 读写仍可能走错类型？

这个设计把两个 FP32 分量保存在 64 位存储里。MLIR MemRef 的 f64 未保留 Python Complex64 标识；smem 分配或 recast 返回的张量要由相应 wrapper 恢复 dtype。否则 _cvt_to_dest 的 .to(element_type) 可能按实数转换；已是 Complex64 时应保留分量，不能把载体当普通 double 做算术。FFT 的 tuned float32 interleaved/split-real 布局是另一表示。

对 f64 容器进行数值 cast 与按位取出两个 f32 分量不同。文中 proposed 与已进入 tuned path 的 smem 表示按章节区别。

[complex64_design_notes.md L43–70](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L43-L70)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-f32c4ad29cbfe"></a><code>cute.MemRefType.get(value_type, layout_type)、make_tensor、make_rmem_tensor、recast_tensor、allocate_tensor、int、float、ptr、sparse_elem、complex&lt;f32&gt;</code> | [L20–24](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L20-L24) |
| <a id="doc-decision-589d1a9ec0f55"></a><code>f64、tensor&#91;i&#93;、Complex64、Float64、_Tensor、element_type、Numeric.from_mlir_type</code> | [L51–55](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L51-L55) |
| <a id="doc-decision-fa84854266d7c"></a><code>make_fake_tensor、make_rmem_tensor、_dtype、Complex64.mlir_type == T.f64()、Complex64、SmemAllocator.allocate_tensor、cute.recast_tensor、make_tensor、Numeric.from_mlir_type(f64)、Float64</code> | [L59–66](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L59-L66) |
| <a id="doc-decision-5bd5d688d0f7c"></a><code>allocate_smem_complex(...)、recast_to_complex64(...)、t._dtype = Complex64; return t</code> | [L68–70](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L68-L70) |
| <a id="doc-decision-2b50029e1921e"></a><code>smem&#91;i&#93; = c、c: Complex64、_cvt_to_dest、cute/tensor.py:308、data.to(self.element_type)、Complex64.to(Float64)</code> | [L72–77](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L72-L77) |
| <a id="doc-decision-d4d2f961f546c"></a><code>__add__、__mul__、Complex64.__mul__(other)</code> | [L86–88](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L86-L88) |
| <a id="doc-decision-0e0f0b56d00a4"></a><code>Float32、Complex64、Complex64.__rmul__(Float32)、Float32.__mul__(Complex64)</code> | [L101–104](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L101-L104) |
| <a id="doc-decision-a0a7b3948fbb5"></a><code>_cvt_to_dest、data.to(element_type)、Complex64、Complex64(complex_instance)、__init__、Numeric、Float32(x)、(real_view, 0)</code> | [L115–120](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L115-L120) |
| <a id="doc-decision-1bd9bf280eb2b"></a><code>conj()、c * c.conj()、real()、imag()、from_re_im</code> | [L142–143](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L142-L143) |
| <a id="doc-decision-877a770fdbdbd"></a><code>width=64、is_float=True、mlir_type == T.f64()、isinstance(c, Float32) is True、is_same_kind(Float32 / Float64) is True</code> | [L144–145](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L144-L145) |
| <a id="doc-decision-1125708afc68c"></a><code>SM90</code> | [L169](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L169-L169) |
| <a id="doc-decision-53242c18b72d8"></a><code>Float32、AI/complex64_fft_migration_plan.md</code> | [L174–178](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L174-L178) |
| <a id="doc-decision-cedd83c70554b"></a><code>Float32、__rmul__</code> | [L179–182](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L179-L182) |
| <a id="doc-decision-5bc6e1596f7a1"></a><code>quack/complex.py、_retag_as_complex64(t)、isinstance(c, Float32) is True、nvvm_wrappers.py:441、is_same_kind(Complex64, Float32) is True、is_float=True、tensor&#91;i&#93; = some_float32、_cvt_to_dest、Complex64(float32_instance)、(re=value, im=0)、__setitem__、Float32 OP Complex64、Complex64、Float32、Numeric.from_mlir_type、__c_pointers__</code> | [L188–217](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/complex64_design_notes.md?plain=1#L188-L217) |

</details>

### Hadamard 的 shuffle 和 shared 路线该怎样核 roofline？

先数各 lane 的实际指令宽度、地址跨度、sector/transaction，再按整 warp 的请求合并。Hadamard 作者分别建立 global、SMEM/MIO 与 shuffle 屋顶；模型采用 SM 局部 128 B/clk/SM，不能直接除全芯片 HBM bytes。staged-SMEM 减 shuffle 可能增加 shared 流量；这些是模型上限，不是实机 latency 或 occupancy。

[global_memory_coalescing_notes.md L7–34](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/global_memory_coalescing_notes.md?plain=1#L7-L34) · [hadamard_roofline_analysis.md L7–34](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/hadamard_roofline_analysis.md?plain=1#L7-L34)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-ff60f9f5b00d7"></a>本段的限定条件 | [L1](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/global_memory_coalescing_notes.md?plain=1#L1-L1) · [L7–34](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/global_memory_coalescing_notes.md?plain=1#L7-L34) |
| <a id="doc-decision-168ed15f1c3c5"></a>本段的限定条件 | [L1](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/hadamard_roofline_analysis.md?plain=1#L1-L1) · [L7–34](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/hadamard_roofline_analysis.md?plain=1#L7-L34) |

</details>

### 四层 checkpoint 的 1074 MB 是峰值显存实测吗？

作者 H100 BF16 的例子每层 preact 约 268 MB，四层合计约 1074 MB 的 forward 保存量。full/recompute 模式减少保存，反向会增加 GEMM；要把并行存活张量、allocator 与实测 peak memory 分开。

[mlp_activation_checkpointing.md L62–75](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/mlp_activation_checkpointing.md?plain=1#L62-L75)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-9c213e22d7e3d"></a><code>268 MB、1074 MB</code> | [L69](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/mlp_activation_checkpointing.md?plain=1#L69-L69) |
| <a id="doc-decision-c22e885dab056"></a>本段的限定条件 | [L1](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/mlp_activation_checkpointing.md?plain=1#L1-L1) · [L62–75](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/mlp_activation_checkpointing.md?plain=1#L62-L75) |

</details>

### 作者的 ragged TMA 指针偏移为什么不能从 store 推断 load？

文档的 stride_r=2048、每元素 2 B，big_int=262144 时偏移量恰为 1 GiB。模板可编码该地址，不保证向后平移的基址仍属于已映射缓冲。作者在相同布局对读、写和扩大的 backing 分开核验；使用时应在合法分配区间内构造描述符，不能把某次 store 成功推广给 load。

[ragged_tma_ptr_shift_finding.md L38–57](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/ragged_tma_ptr_shift_finding.md?plain=1#L38-L57)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-c740b7568eecf"></a><code>262144 * 2048 * 2 = 1 GB</code> | [L44](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/ragged_tma_ptr_shift_finding.md?plain=1#L44-L44) |
| <a id="doc-decision-d5bfaa9444511"></a>本段的限定条件 | [L1](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/ragged_tma_ptr_shift_finding.md?plain=1#L1-L1) · [L38–57](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/ragged_tma_ptr_shift_finding.md?plain=1#L38-L57) |

</details>

### RTX 5090 的 8-CTA cluster 是不是 SM100 TMEM 的证据？

该 SM120 笔记给单块 shared 上限约 99 KB、cluster size 1/2/4/8 的 max_active_clusters 为 170/85/41/19，属于其设备查询。warp MMA 16×8×16 与 SM100 的 tcgen05/TMEM 是不同架构路径。M=4096 归约表以 GB/s 和作者模型 I/O 计，rmsnorm fwd 的字节 2MNd_b+4N，不能用同一分母比较带 residual 的版本。

[sm120_hardware.md L5–19](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/sm120_hardware.md?plain=1#L5-L19) · [sm120_cluster_benchmark.md L5–19](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/benchmarks/sm120_cluster_benchmark.md?plain=1#L5-L19)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-164a44ab2eeff"></a>本段的限定条件 | [L15](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/sm120_hardware.md?plain=1#L15-L15) |
| <a id="doc-decision-cf4247b305d14"></a><code>原选题 SM120、SM120</code>；<code> SM90、99 KB、228 KB、SM90</code>；<code> MmaF16BF16Op、MmaF16BF16Op</code>；<code> SM100、SM90、SM100</code> | [L1](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/sm120_hardware.md?plain=1#L1-L1) |
| <a id="doc-decision-dcbbed05ab762"></a><code>SM120</code> | [L7](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/benchmarks/sm120_cluster_benchmark.md?plain=1#L7-L7) |

</details>

### QuACK 的变长 blockscaled scale buffer 如何给最后一个专家留足空间？

固定文档只对 MXFP8 的 varlen_m/varlen_k 布局建立公式。以 M 为例，tile 外轴可用 ceil(total_m/128)+(L−1)；total_m 非 128 倍数时与 floor(total_m/128)+L 相同，恰好整除时新界少一块。再乘非变轴的 tile 数及 512 B 内部块。各专家起点和 padded stride 与实际 tile 对齐；需要 K-major 的 MXFP4/NVFP4 不在该 varlen 支持内。

以 total_m=256、L=3 为例，新上界 ceil(256/128)+2=4，而 floor(256/128)+3=5；若 total_m=257 二式都为 5。

[varlen_blockscaled_sf_layout.md L39–65](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L39-L65)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-90259ee355c22"></a><code>varlen_m、varlen_k、SM100</code> | [L3–8](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L3-L8) |
| <a id="doc-decision-f6d9cfb254844"></a>本段的限定条件 | [L13–14](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L13-L14) |
| <a id="doc-decision-ac894095af700"></a><code>offset_padded、off&#91;L&#93;</code> | [L28–32](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L28-L32) |
| <a id="doc-decision-cf4d643ea2266"></a><code>total_m、total_m//128 + L、total_padded_rm × rk × 512</code> | [L51–54](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L51-L54) |
| <a id="doc-decision-3e0b355d8fbb4"></a><code>rk_const、rn、varlen_sf_layout_proof.md、BlockScaledBasicChunk</code> | [L63–65](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L63-L65) |
| <a id="doc-decision-dc6b027126c0c"></a><code>total_m // 128 + L、off&#91;L&#93;、off&#91;L−1&#93; + rm_{L−1} ≤ off&#91;L&#93;、== ⌈total_m/128⌉ + (L−1)、total_m % 128 &gt; 0、total_m</code> | [L106–111](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L106-L111) |
| <a id="doc-decision-91c60614decf6"></a><code>tile_atom_to_shape_SF_strided、rm、varlen_m、rk、varlen_k、((32, 4), rm_or_rk)、cute.domain_offset</code> | [L115–118](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L115-L118) |
| <a id="doc-decision-360b58de0232b"></a><code>* 128、s_rm、s_rk</code> | [L131–133](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L131-L133) |
| <a id="doc-decision-d91411e7cd93b"></a><code>total_m</code> | [L52](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L52-L52) |
| <a id="doc-decision-734bb09ddf57d"></a><code> SM100、SM100</code>；<code> cute.domain_offset、cute.domain_offset</code> | [L1](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/varlen_blockscaled_sf_layout.md?plain=1#L1-L1) |

</details>

### 运行时值能传给 cutlass.const_expr 吗？

Constexpr 的值在构图时选分支，动态 IR scalar 不能作为 Python 编译常量。动态循环/条件需要支持的 DSL 类型和一致的跨分支值；普通容器结构需静态，元素可为允许的动态值。QuACK 包/JAX 部分支持只说明哪些入口可用，不证明任意 Python 控制流或所有后端均能编译。

[README.md L12–34](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/README.md?plain=1#L12-L34) · [dsl_control_flow.rst L12–34](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/dsl_control_flow.rst#L12-L34) · [limitations.rst L12–34](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/limitations.rst#L12-L34)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-d30b8fbdccbef"></a>本段的限定条件 | [L47](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/README.md?plain=1#L47-L47) |
| <a id="doc-decision-f33b1e14b51c2"></a><code> CUDA 12.9、CUDA 12.9</code>；<code> Python 3.12、Python 3.12</code> | [L1](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/README.md?plain=1#L1-L1) |
| <a id="doc-decision-c24d5bc851e8d"></a>本段的限定条件 | [L100–101](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/dsl_control_flow.rst#L100-L101) · [L154–155](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/dsl_control_flow.rst#L154-L155) |
| <a id="doc-decision-0f6c5a395dfda"></a><code> cutlass.range、cutlass.range、range</code>；<code> cutlass.range_constexpr、cutlass.range_constexpr</code>；<code>@cute.jit、 cute.jit</code>；<code>def control_flow_examples(bound: cutlass.Int32):、 cutlass.Int32</code>；<code> cute.printf</code>；<code> cutlass.const_expr、cutlass.const_expr</code>；<code>def main(const_var: cutlass.Constexpr, dynamic_var: cutlass.Int32):、 cutlass.Constexpr</code>；<code>@cute.kernel、 cute.kernel</code>；<code>def control_flow_negative_examples(predicate: cutlass.Boolean):、 cutlass.Boolean</code> | [L8](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/dsl_control_flow.rst#L8-L8) |
| <a id="doc-decision-3d7b3396a3e2b"></a>本段的限定条件 | [L16–21](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/limitations.rst#L16-L21) |
| <a id="doc-decision-37c2cd9ef88f8"></a><code>@cute.jit def foo(): return 1 # Currently unsupported in CuTe DSL</code> | [L73–75](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/limitations.rst#L73-L75) |
| <a id="doc-decision-42473dfd38686"></a><code>def get_a(self): return self.a</code> | [L169–170](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/limitations.rst#L169-L170) |
| <a id="doc-decision-e33aa9e2c0488"></a><code>Tensor、Pointer、Shape、Stride、Coord、IntTuple、ScacledBasis、Layout</code> | [L195–200](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/limitations.rst#L195-L200) |
| <a id="doc-decision-c52f31a5a4ce1"></a><code>@cute.jit、 cute.jit</code>；<code>def foo(a: Float32, b: Float32, i: Int32, res: cute.Tensor):、 cute.Tensor</code> | [L4](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/docs/limitations.rst#L4-L4) |

</details>

### H100 上为什么需要区分实测 DRAM 和模型有效带宽？

同一 QuACK 固定文章在 16K×131K FP32 softmax 的 NCU 报告中给物理 DRAM 3.01 TB/s，占标称 3.35 的约 89.7%（作者原值）。torch.compile 维持高 DRAM 流量却需多读一遍，模型有效带宽约 2 对 3 TB/s。线程局部→warp→CTA shared→cluster DSMEM 的分层归约只传中间量；数据能否驻留与硬件 cluster 上限要随实现。

[2025-07-10-membound-sol.md L427–450](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L427-L450)

<details>
<summary>逐项参数和固定来源</summary>

| 接口、版本、参数或作者值 | 适用证据 |
|---|---|
| <a id="doc-decision-98a53390bf0cd"></a><code>256 KB</code> | [L55](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L55-L55) |
| <a id="doc-decision-9cfcb3beb8c92"></a><code>Execution Granularity=Threads；Operating Memory=Registers (1st memory tier)；Description=Each thread can own up to 255 registers.</code> | [L73](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L73-L73) |
| <a id="doc-decision-d33ebb2d17692"></a><code>Execution Granularity=Thread Blocks；Operating Memory=Shared Memory (2nd memory tier)；Description=Each thread block can contain up to 1024 threads or 32 warps. All threads within each thread block are executed on the same SM and can read/write to the same shared memory.</code> | [L75](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L75-L75) |
| <a id="doc-decision-48a3ff02263cf"></a><code>Execution Granularity=Thread Block Clusters；Operating Memory=Distributed Shared Memory (3rd memory tier)；Description=Neighboring (up to 16) thread blocks can read and write to others’ shared memory via a dedicated SM-to-SM network. This abstraction is “distributed shared memory”.</code> | [L76](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L76-L76) |
| <a id="doc-decision-2d43e44b66e64"></a><code>4x、8x</code> | [L109](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L109-L109) |
| <a id="doc-decision-963578163fdd9"></a>本段的限定条件 | [L233](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L233-L233) · [L275](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L275-L275) |
| <a id="doc-decision-a2f8e7d8c197e"></a><code> cutlass.utils.SmemAllocator</code>；<code> cute.make_copy_atom</code>；<code> cute.nvgpu.cpasync.CopyG2SOp</code>；<code> cute.make_tiled_copy</code>；<code> cute.make_rmem_tensor_like</code>；<code> cute.copy</code>；<code> cute.arch.cp_async_commit_group</code>；<code> cute.arch.cp_async_wait_group</code>；<code> cute.autovec_copy</code>；<code> cute.ReductionOp.MAX</code>；<code>@cute.jit、 cute.jit</code>；<code>def warp_reduce(val: cute.Numeric,、 cute.Numeric</code> | [L1](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L1-L1) |

</details>
