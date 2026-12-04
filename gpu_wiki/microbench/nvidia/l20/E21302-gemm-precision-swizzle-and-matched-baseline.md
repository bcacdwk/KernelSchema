# E21302 L20 GEMM 的精度、swizzle 与同形状基线

L20 的 SGEMM 可按 M/N/K、FP32/TF32 与实现查询 378 个组合。FP16 HGEMM 的另一组作者预算以 119.5 TFLOP/s 为理论值，WMMA 约 105–113、cuBLAS 约 105–115 TFLOP/s，区间跨多个 shape。

**FP32、TF32、FP16 三组配置分别能与哪一个 cuBLAS 参考比较？**

逐实现查询覆盖 27 个 M/N/K 与 14 种实现，键为 (m,n,k,reported_math_path,implementation)。mean_ms 是平均时间，reported_tflops 是作者速率，swizzle 保留其整型参数或 NOOP。框架 FP32 输出行未给内部数学模式，无法仅凭输出类型判定用 TF32。

[按工况查询完整 TSV](E21302-gemm-precision-swizzle-and-matched-baseline.tsv)

<a id="hgemm-shapes"></a>

## 矩阵计算与乘加

作者以 L20 的 119.5 TFLOP/s 作理论 FP16 Tensor Core 参照。 WMMA 约 105–113 TFLOP/s，对照 cuBLAS 105–115，MMA 可达 115，带 block 与 SMEM swizzle 的 CuTe 大矩阵可达 116–117。 各区间是作者不同 shape 的归纳。 NN 使用 SMEM padding，TN 使用 CuTe swizzle。 这里的 cuBLAS 比较设置是 CUBLAS_GEMM_DEFAULT_TENSOR_OP。

<a id="shared-bank-mapping"></a>

## HGEMM 的 shared memory padding 针对哪种 bank 访问？

作者以 32 lanes、32 banks、每个 bank 每周期 4 B 的模型解释 warp 中不同地址落同一 bank 的额外服务。 padding 和地址 swizzle 改变同一 warp 的映射，是否发生冲突取决于访问地址和单次事务。

<a id="timings-sgemm"></a>

## 同形状的 SGEMM 时间与速率

作者在性能说明中具名 L20，展示命令指定 Ada，逐窗口没有单独的 device 查询。 FP32 CUDA core 和 TF32 路径各有各自的 cuBLAS 对照。 4096×4096×2048 时 FP32 双缓冲 1.877713 ms，FP32 cuBLAS 2.229022 ms，TF32 二级流水加动态 shared 与 swizzle 512 的窗口为 1.627850 ms，不能由这个整核差值单独推算某种指令延迟。

每格依次给平均 ms / 作者 TFLOP/s / swizzle 参数，NOOP 为该窗未使用 swizzle。

SGEMM 的每一形状、实现、平均 ms、作者 TFLOP/s 和 swizzle 在同名 TSV 按 M/N/K 查。

<a id="leet-sgemm-headline"></a>

## L20 的 SGEMM 中 FP32 和 TF32 应与哪一个基线比较？

作者在 L20 的性能说明中估计其 CUDA Core FP32 版本约为相应 cuBLAS 的 85%–90%，TF32 Tensor Core 路径约 80%，文中给 FP32/TF32 额定参照 59.8 TFLOP/s。 下方每种 shape 的原窗口可独立检验。 源表列 WMMA m16n16k16、MMA m16n8k16、128-bit 打包读取及 padding 作为实现能力对照，warp 的冲突需分别检查不同地址的 bank。

## 相关实验与规格

[L20 的 FP16 Tensor Core 吞吐预算](../../../hardware/nvidia/E10010-l20-hardware-specifications.md)
