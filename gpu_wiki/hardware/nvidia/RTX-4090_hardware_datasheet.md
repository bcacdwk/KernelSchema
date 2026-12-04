# RTX-4090 硬件与适用口径

按原案例的精度与矩阵路径读 RTX 4090 的估算分母。 [Wiki 入口](../../README.md)

<a id="tensor-core"></a>

### 矩阵计算与乘加

**固定软件选型或实现条件**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-00535a55863f"></a>FP16 Tensor Core theoretical | 330 TFLOPS | RTX 4090（库或项目条件）；源作者的性能分母；无额定模式与官方前提。 | [README.md L226](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/README.md?plain=1#L226) |

[同卡 attention 输入、实现及计时](../../microbench/nvidia/RTX-4090/attention.md#leet-attention-shapes)

<a id="leet-hgemm"></a>

## 同卡 HGEMM 的选择随 shape 怎样变化？

在 RTX 4090 上，作者报告大部分设置达默认 Tensor Core cuBLAS 的 95%–99%。作者对大矩阵的描述为“MNK >= 8192”，并称 WMMA m16n16k16 较优，小矩阵下 MMA m16n8k16 较优；原句没有逐轴定义阈值，移植时按实际 M、N、K 复核。 这里的 cuBLAS 比较设置是 CUBLAS_GEMM_DEFAULT_TENSOR_OP。 [作者原件](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/README.md?plain=1#L223-L235) · [原项目许可](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/LICENSE#L1-L4)
