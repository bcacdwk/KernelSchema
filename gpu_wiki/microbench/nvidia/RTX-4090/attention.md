# RTX 4090 · LeetCUDA attention 的作者速率

[RTX 4090 卡档](../../../hardware/nvidia/RTX-4090_hardware_datasheet.md) · [Wiki 入口](../../../README.md)

<a id="leet-attention-shapes"></a>

## 作者形状表中的三组吞吐

下表保留作者按 GPU 栏给出的整数量级；只有形状与实现都相符时才可与同一作者的详细计时对照。
[三卡汇总](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L17-L25) · [计时窗口](../../../programming/cuda-cpp/attention-measurement-windows.md#laptop-stages)

| 形状 (B,H,N,D) | 实现 | TFLOP/s |
| --- | --- | --- |
| (1,8,8192,64) | FlashAttention-2 | 145 |
| (1,8,8192,64) | share-qkv+stage2 | 221 |
| (1,48,8192,64) | FlashAttention-2 | 163 |
| (1,48,8192,64) | share-qkv+stage2 | 224 |
| (1,48,8192,512) | SDPA(EFFICIENT ATTENTION) | 85 |
| (1,48,8192,512) | ffpa-attn-mma | 200 |
