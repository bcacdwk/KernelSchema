# L20 · LeetCUDA attention 的线程分工与流水级数

这段原件标的是 NVIDIA L20。标题把 N 与 D 写为 8192 和 16384，实际打印的形状为 H=48、N=16384、D=512。该段未附独立 argv。对 split-Q + tiling-QK 的 stage2，swizzle Q 得到 318.7205 ms，同时 swizzle Q/K 得到 321.8044 ms；换到 tiling-QKV 的 stage2 为 290.3107 ms。逐项改动时须保留 tiling 与 swizzle 的组合。

作者以 FP16 输入，热身一次后连续执行十次，用 GPU 同步包住主机 wall time，再除以迭代数。表中 TFLOP/s 是作者按 shape 和 wall 计算的工作量速率。默认分子包含 QKᵀ、缩放、safe softmax 和 PV；脚本另有只计两次矩阵乘的选项。显示的输出取开头两个元素和末元素，精度比较仍需指定参考与误差范围。

[工作量](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/flash_attn_mma.py#L241-L277) · [计时、输出取样和提升比例](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/flash_attn_mma.py#L347-L405) · [LeetCUDA GPL 3](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/LICENSE#L1-L5) · [跨实现计时](../../../programming/cuda-cpp/attention-measurement-windows.md#laptop-stages) · [Wiki 入口](../../../README.md)

[L20 卡档](../../../hardware/nvidia/L20_hardware_datasheet.md)

## B=1, H=48, N=16384, D=512

| 实现与 stage | 平均 ms | TFLOP/s | 作者输出 |
| --- | --- | --- | --- |
| <a id="attn-184"></a>mma(split-q+tiling-qk+stage1) | 374.5436 | 70.63 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L184) |
| <a id="attn-185"></a>mma(split-q+tiling-qk+stage2) | 320.5431 | 82.52 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L185) |
| <a id="attn-186"></a>mma(split-q+tiling-qk+swizzle-q+stage1) | 370.0427 | 71.48 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L186) |
| <a id="attn-187"></a>mma(split-q+tiling-qk+swizzle-q+stage2) | 318.7205 | 83.00 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L187) |
| <a id="attn-188"></a>mma(split-q+tiling-qk+swizzle-qk+stage1) | 374.6879 | 70.60 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L188) |
| <a id="attn-189"></a>mma(split-q+tiling-qk+swizzle-qk+stage2) | 321.8044 | 82.20 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L189) |
| <a id="attn-190"></a>mma(split-q+tiling-qkv+stage1) | 383.5075 | 68.97 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L190) |
| <a id="attn-191"></a>mma(split-q+tiling-qkv+stage2) | 290.3107 | 91.12 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L191) |
| <a id="attn-192"></a>(sdpa) | 452.0751 | 58.51 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L192) |

<a id="leet-attention-shapes"></a>

## 作者形状表中的三组吞吐

下表保留作者按 GPU 栏给出的整数量级；只有形状与实现都相符时才可与同一作者的详细计时对照。
[三卡汇总](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L17-L25) · [计时窗口](../../../programming/cuda-cpp/attention-measurement-windows.md#laptop-stages)

| 形状 (B,H,N,D) | 实现 | TFLOP/s |
| --- | --- | --- |
| (1,8,8192,64) | FlashAttention-2 | 100 |
| (1,8,8192,64) | share-qkv+stage2 | 99 |
| (1,48,8192,64) | FlashAttention-2 | 109 |
| (1,48,8192,64) | share-qkv+stage2 | 107 |
| (1,48,8192,512) | SDPA(EFFICIENT ATTENTION) | 58 |
| (1,48,8192,512) | ffpa-attn-mma | 104 |

相同的 GPU 对照表还可查看 [RTX 3080 Laptop](../RTX-3080-Laptop/attention.md#leet-attention-shapes) 与 [RTX 4090](../RTX-4090/attention.md#leet-attention-shapes) 的原卡读数。
