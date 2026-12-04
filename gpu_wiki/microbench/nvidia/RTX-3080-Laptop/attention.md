# RTX 3080 Laptop · LeetCUDA attention 的线程分工与流水级数

D=64、H=8 时普通 split-Q 的一级和二级由 3.462291 变为 3.658915 ms，换成 Q/K/V 共用 shared memory 时则由 2.551699 变为 2.532172 ms。H=48 时，共用 Q/K/V 的二级反而从 17.338157 上升到 17.652464 ms。加深流水的收益取决于线程如何分工和复用。D=512 段的标题写 H=48，命令和打印配置都给 H=8。

作者以 FP16 输入，热身一次后连续执行十次，用 GPU 同步包住主机 wall time，再除以迭代数。表中 TFLOP/s 是作者按 shape 和 wall 计算的工作量速率。默认分子包含 QKᵀ、缩放、safe softmax 和 PV；脚本另有只计两次矩阵乘的选项。显示的输出取开头两个元素和末元素，精度比较仍需指定参考与误差范围。

[工作量](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/flash_attn_mma.py#L241-L277) · [计时、输出取样和提升比例](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/flash_attn_mma.py#L347-L405) · [LeetCUDA GPL 3](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/LICENSE#L1-L5) · [跨实现计时](../../../programming/cuda-cpp/attention-measurement-windows.md#laptop-stages) · [Wiki 入口](../../../README.md)

## B=1, H=8, N=8192, D=64

| 实现与 stage | 平均 ms | TFLOP/s | 作者输出 |
| --- | --- | --- | --- |
| <a id="attn-142"></a>torch(unfused) | 20.999861 | 6.67 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L142) |
| <a id="attn-143"></a>mma(split-kv+stage1) | 5.120730 | 27.36 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L143) |
| <a id="attn-144"></a>mma(split-kv+stage2) | 5.004287 | 28.00 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L144) |
| <a id="attn-145"></a>mma(split-q+stage1) | 3.462291 | 40.47 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L145) |
| <a id="attn-146"></a>mma(split-q+stage2) | 3.658915 | 38.30 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L146) |
| <a id="attn-147"></a>mma(split-q+share-qkv+stage1) | 2.551699 | 54.91 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L147) |
| <a id="attn-148"></a>mma(split-q+share-qkv+stage2) | 2.532172 | 55.34 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L148) |
| <a id="attn-149"></a>mma(split-q+share-kv+stage1) | 2.776575 | 50.46 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L149) |
| <a id="attn-150"></a>mma(split-q+share-kv+stage2) | 2.596927 | 53.96 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L150) |
| <a id="attn-151"></a>(flash) | 3.776550 | 37.10 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L151) |

## B=1, H=48, N=8192, D=64

| 实现与 stage | 平均 ms | TFLOP/s | 作者输出 |
| --- | --- | --- | --- |
| <a id="attn-159"></a>torch(unfused) | 1708.712411 | 0.49 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L159) |
| <a id="attn-160"></a>mma(split-kv+stage1) | 32.308507 | 26.02 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L160) |
| <a id="attn-161"></a>mma(split-kv+stage2) | 31.260324 | 26.89 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L161) |
| <a id="attn-162"></a>mma(split-q+stage1) | 23.505139 | 35.77 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L162) |
| <a id="attn-163"></a>mma(split-q+stage2) | 24.225831 | 34.70 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L163) |
| <a id="attn-164"></a>mma(split-q+share-qkv+stage1) | 17.338157 | 48.49 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L164) |
| <a id="attn-165"></a>mma(split-q+share-qkv+stage2) | 17.652464 | 47.63 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L165) |
| <a id="attn-166"></a>mma(split-q+share-kv+stage1) | 18.073559 | 46.52 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L166) |
| <a id="attn-167"></a>mma(split-q+share-kv+stage2) | 17.378855 | 48.38 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L167) |
| <a id="attn-168"></a>(flash) | 22.468138 | 37.42 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L168) |

## B=1, H=8, N=8192, D=512

| 实现与 stage | 平均 ms | TFLOP/s | 作者输出 |
| --- | --- | --- | --- |
| <a id="attn-175"></a>mma(split-q+tiling-qk+stage1) | 48.775554 | 22.60 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L175) |
| <a id="attn-176"></a>mma(split-q+tiling-qk+stage2) | 47.503424 | 23.20 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L176) |
| <a id="attn-177"></a>(sdpa) | 66.486573 | 16.58 | [原行](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L177) |

<a id="leet-attention-shapes"></a>

## 作者形状表中的三组吞吐

下表保留作者按 GPU 栏给出的整数量级；只有形状与实现都相符时才可与同一作者的详细计时对照。
[三卡汇总](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L17-L25) · [计时窗口](../../../programming/cuda-cpp/attention-measurement-windows.md#laptop-stages)

| 形状 (B,H,N,D) | 实现 | TFLOP/s |
| --- | --- | --- |
| (1,8,8192,64) | FlashAttention-2 | 37 |
| (1,8,8192,64) | share-qkv+stage2 | 55 |
| (1,48,8192,64) | FlashAttention-2 | 37 |
| (1,48,8192,64) | share-qkv+stage2 | 48 |
| (1,48,8192,512) | SDPA(EFFICIENT ATTENTION) | 16 |
| (1,48,8192,512) | ffpa-attn-mma | 39 |

<a id="leet-hgemm"></a>

## 同卡 HGEMM 的选择随 shape 怎样变化？

Windows WSL2、RTX 3080 Laptop 的例子用 mma4x4_warp4x4、64×64 warp tile、16 次 WMMA m16n16k16 和 thread-block swizzle。作者称多数 shape 接近或超过默认 Tensor Core cuBLAS，图外没有给逐点时长。 这里的 cuBLAS 比较设置是 CUBLAS_GEMM_DEFAULT_TENSOR_OP。 [作者原件](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/README.md?plain=1#L242-L250) · [原项目许可](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/LICENSE#L1-L4)

<a id="leet-hgemm-summary"></a>

## 该项目的跨卡 HGEMM 汇总范围如何回到原卡？

仓库总介把 L20、RTX 4090 与 RTX 3080 Laptop 放在一起，称相对默认 Tensor Core cuBLAS 约 98%–100%。各卡同一修订的详细测试有不同区间和 shape 依赖；L20 的 WMMA、MMA、CuTe 数和 RTX 4090 的尺寸条件分别回原卡细节。 [作者原件](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/README.md?plain=1#L104-L110) · [原项目许可](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/LICENSE#L1-L4)

[RTX 3080 Laptop 的身份及作者运行条件](../../../hardware/nvidia/RTX-3080-Laptop_hardware_datasheet.md#identity)
