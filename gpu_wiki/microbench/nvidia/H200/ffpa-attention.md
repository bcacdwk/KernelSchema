# H200 · FFPA 用 CuTe DSL 对照 SDPA 的前向和反向

同一 H200 原表用 PyTorch 2.11、CUDA 13.0、D=512，同时报告 FP16 和 BF16。TFLOP/s 的分子只计作者定义的 attention 主矩阵乘，前向和反向各自求速率；LeetCUDA MMA 的默认分子另计 softmax 等操作。每格依次是 FFPA 和 SDPA 各自的报告时间（ms）、主矩阵乘速率（TFLOP/s）及作者给的 SDPA/FFPA 倍数。原表没有每行的重复次数与离散度。

<a id="ffpa-metric"></a>

8K 的 FP16 self-attention 前向是 11.42 对 33.10 ms；反向是 48.67 对 239.57 ms。8K 的 BF16 GQA 前向为 10.92 对 32.52 ms。non-aligned 使用 8191 或 16383 的实际长度，复现时须同时核 batch、head 数与 mask。

[作者环境与分母](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/bench/README.md?plain=1#L18-L24) · [FFPA Apache 2.0](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/LICENSE#L1-L4) · [H200 卡档](../../../hardware/nvidia/H200_hardware_datasheet.md) · [各实现计时口径](../../../programming/cuda-cpp/attention-measurement-windows.md#laptop-stages)

## 8K 前向

| 输入 | 精度 | Q / KV 长度 | FFPA / SDPA (ms) | FFPA / SDPA (TFLOP/s) | 速度比 |
| --- | --- | --- | --- | --- | --- |
| <a id="ffpa-71"></a>self-attn | fp16 | 8192/8192 | 11.42 / 33.10 | 385 / 133 | 2.90x |
| <a id="ffpa-72"></a>self-attn | bf16 | 8192/8192 | 11.82 / 32.47 | 372 / 135 | 2.75x |
| <a id="ffpa-73"></a>cross-attn | fp16 | 1024/8192 | 2.25 / 4.07 | 244 / 135 | 1.81x |
| <a id="ffpa-74"></a>cross-attn | bf16 | 1024/8192 | 2.22 / 4.03 | 247 / 137 | 1.81x |
| <a id="ffpa-75"></a>gqa | fp16 | 8192/8192 | 11.46 / 33.36 | 384 / 132 | 2.91x |
| <a id="ffpa-76"></a>gqa | bf16 | 8192/8192 | 10.92 / 32.52 | 403 / 135 | 2.98x |
| <a id="ffpa-77"></a>causal | fp16 | 8192/8192 | 6.54 / 16.99 | 336 / 129 | 2.60x |
| <a id="ffpa-78"></a>causal | bf16 | 8192/8192 | 6.34 / 16.76 | 347 / 131 | 2.64x |
| <a id="ffpa-79"></a>non-aligned | fp16 | 8191/8191 | 3.05 / 8.05 | 361 / 137 | 2.64x |
| <a id="ffpa-80"></a>non-aligned | bf16 | 8191/8191 | 3.06 / 7.93 | 359 / 139 | 2.59x |

[作者表与具体形状](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/bench/README.md?plain=1#L67-L80) · [同版文档的同窗](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/bench/README.md?plain=1#L67-L80)

## 8K 反向

| 输入 | 精度 | Q / KV 长度 | FFPA / SDPA (ms) | FFPA / SDPA (TFLOP/s) | 速度比 |
| --- | --- | --- | --- | --- | --- |
| <a id="ffpa-86"></a>self-attn | fp16 | 8192/8192 | 48.67 / 239.57 | 226 / 46 | 4.92x |
| <a id="ffpa-87"></a>self-attn | bf16 | 8192/8192 | 48.38 / 239.17 | 227 / 46 | 4.94x |
| <a id="ffpa-88"></a>cross-attn | fp16 | 1024/8192 | 7.13 / 29.59 | 193 / 46 | 4.15x |
| <a id="ffpa-89"></a>cross-attn | bf16 | 1024/8192 | 7.11 / 29.49 | 193 / 47 | 4.15x |
| <a id="ffpa-90"></a>gqa | fp16 | 8192/8192 | 46.38 / 239.77 | 237 / 46 | 5.17x |
| <a id="ffpa-91"></a>gqa | bf16 | 8192/8192 | 46.16 / 239.07 | 238 / 46 | 5.18x |
| <a id="ffpa-92"></a>causal | fp16 | 8192/8192 | 25.84 / 130.43 | 213 / 42 | 5.05x |
| <a id="ffpa-93"></a>causal | bf16 | 8192/8192 | 25.38 / 130.72 | 217 / 42 | 5.15x |
| <a id="ffpa-94"></a>non-aligned | fp16 | 8191/8191 | 11.88 / 71.09 | 231 / 39 | 5.98x |
| <a id="ffpa-95"></a>non-aligned | bf16 | 8191/8191 | 11.81 / 70.83 | 233 / 39 | 6.00x |

[作者表与具体形状](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/bench/README.md?plain=1#L82-L95) · [同版文档的同窗](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/bench/README.md?plain=1#L82-L95)

## 16K 前向

| 输入 | 精度 | Q / KV 长度 | FFPA / SDPA (ms) | FFPA / SDPA (TFLOP/s) | 速度比 |
| --- | --- | --- | --- | --- | --- |
| <a id="ffpa-101"></a>self-attn | fp16 | 16384/16384 | 43.11 / 144.70 | 408 / 122 | 3.36x |
| <a id="ffpa-102"></a>self-attn | bf16 | 16384/16384 | 42.28 / 143.35 | 416 / 123 | 3.39x |
| <a id="ffpa-103"></a>cross-attn | fp16 | 1024/16384 | 4.06 / 8.72 | 271 / 126 | 2.15x |
| <a id="ffpa-104"></a>cross-attn | bf16 | 1024/16384 | 4.16 / 8.64 | 264 / 127 | 2.08x |
| <a id="ffpa-105"></a>gqa | fp16 | 16384/16384 | 42.17 / 144.28 | 417 / 122 | 3.42x |
| <a id="ffpa-106"></a>gqa | bf16 | 16384/16384 | 41.31 / 142.98 | 426 / 123 | 3.46x |
| <a id="ffpa-107"></a>causal | fp16 | 16384/16384 | 23.89 / 74.92 | 368 / 117 | 3.14x |
| <a id="ffpa-108"></a>causal | bf16 | 16384/16384 | 23.09 / 74.20 | 381 / 119 | 3.21x |
| <a id="ffpa-109"></a>non-aligned | fp16 | 16383/16383 | 11.16 / 34.46 | 394 / 128 | 3.09x |
| <a id="ffpa-110"></a>non-aligned | bf16 | 16383/16383 | 10.90 / 33.67 | 403 / 131 | 3.09x |

[作者表与具体形状](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/bench/README.md?plain=1#L97-L110) · [同版文档的同窗](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/bench/README.md?plain=1#L97-L110)

## 16K 反向

| 输入 | 精度 | Q / KV 长度 | FFPA / SDPA (ms) | FFPA / SDPA (TFLOP/s) | 速度比 |
| --- | --- | --- | --- | --- | --- |
| <a id="ffpa-116"></a>self-attn | fp16 | 16384/16384 | 188.43 / 937.25 | 233 / 47 | 4.97x |
| <a id="ffpa-117"></a>self-attn | bf16 | 16384/16384 | 187.01 / 933.86 | 235 / 47 | 4.99x |
| <a id="ffpa-118"></a>cross-attn | fp16 | 1024/16384 | 13.92 / 56.94 | 197 / 48 | 4.09x |
| <a id="ffpa-119"></a>cross-attn | bf16 | 1024/16384 | 13.87 / 56.95 | 198 / 48 | 4.10x |
| <a id="ffpa-120"></a>gqa | fp16 | 16384/16384 | 184.66 / 933.70 | 238 / 47 | 5.06x |
| <a id="ffpa-121"></a>gqa | bf16 | 16384/16384 | 183.01 / 934.03 | 240 / 47 | 5.10x |
| <a id="ffpa-122"></a>causal | fp16 | 16384/16384 | 98.89 / 496.05 | 222 / 44 | 5.02x |
| <a id="ffpa-123"></a>causal | bf16 | 16384/16384 | 97.10 / 497.01 | 226 / 44 | 5.12x |
| <a id="ffpa-124"></a>non-aligned | fp16 | 16383/16383 | 46.30 / 252.40 | 237 / 44 | 5.45x |
| <a id="ffpa-125"></a>non-aligned | bf16 | 16383/16383 | 45.80 / 253.24 | 240 / 43 | 5.53x |

[作者表与具体形状](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/bench/README.md?plain=1#L112-L125) · [同版文档的同窗](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/docs/bench/README.md?plain=1#L112-L125)
