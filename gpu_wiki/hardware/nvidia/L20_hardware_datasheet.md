# L20 硬件与适用口径

这里的 L20 来自具名工作负载预算。用于移植前应核原精度、运算和代码所用分母。 [Wiki 入口](../../README.md)

<a id="tensor-core"></a>

### 矩阵计算与乘加

**固定软件选型或实现条件**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-51a82d43dee5"></a>FP16 Tensor Core theoretical | 119.5 TFLOPS | L20（库或项目条件）；源作者对 HGEMM 的理论分母；与任务别名 L20D 区分。 | [README.md L194](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/README.md?plain=1#L194) |

[同卡 attention 输入、实现及计时](../../microbench/nvidia/L20/attention.md#leet-attention-shapes)

[同卡 SGEMM 的 FP32/TF32 与 swizzle 实测](../../microbench/nvidia/L20/sgemm-windows.md#timings-sgemm)

<a id="leet-hgemm"></a>

## 同卡 HGEMM 的选择随 shape 怎样变化？

作者以 L20 的 119.5 TFLOP/s 作理论 FP16 Tensor Core 参照。WMMA 约 105–113 TFLOP/s，对照 cuBLAS 105–115；MMA 可达 115，带 block 与 SMEM swizzle 的 CuTe 大矩阵可达 116–117。各区间是作者不同 shape 的归纳。NN 使用 SMEM padding，TN 使用 CuTe swizzle。 这里的 cuBLAS 比较设置是 CUBLAS_GEMM_DEFAULT_TENSOR_OP。 [作者原件](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/README.md?plain=1#L194-L205) · [原项目许可](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/LICENSE#L1-L4)

<a id="leet-bank-mapping"></a>

## HGEMM 的 shared memory padding 针对哪种 bank 访问？

作者以 32 lanes、32 banks、每个 bank 每周期 4 B 的模型解释 warp 中不同地址落同一 bank 的额外服务。padding 和地址 swizzle 改变同一 warp 的映射；是否发生冲突取决于访问地址和单次事务。 [作者原件](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/README.md?plain=1#L289-L301) · [原项目许可](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/LICENSE#L1-L4)
