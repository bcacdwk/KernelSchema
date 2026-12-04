# E50028　矩阵、重排和索引算子计时

按 M/N/K 与 layout 选择同一 GEMV/GEMM，按边长和访问方式选择同一 transpose/embedding。NMS 另有 keep 数，候选若保留不同目标即改变工作与结果。表中已有时间但标记失败的格只说明运行完成了计时。

适用条件为 CUDA C++，机型未披露；仅同算子、同形状、同计时方法比较。

<a id="timings"></a>

## 同一形状的原报告均值

| 操作 | 形状×实现格 | 有时长的格 | 比较输入 | 实现与时长（ms） |
| --- | --- | --- | --- | --- |
| embedding | 64 | 64 | MaxV=1024, SeqLen=2048, EmbSize=512 | out_f32 0.005317 / out_f32x4 0.004125 |
| hgemv | 14 | 11 | M=1024,N=1,K=128（脚本） | out_k32f16 0.00324011 / out_k128f16x4 0.00322700 |
| mat-transpose | 426 | 420 | M=1024, N=1024 | out_f32_col2row 0.03734207 / out_f32_row2col 0.02030921 |
| nms | 8 | 8 | nboxes=1024 | out_nms 0.26456594 / out_nms_th 0.19218683 |
| rope | 12 | 12 | M=4096, N=512 | out_f32 0.006247 / out_f32x4_pack 0.005484 |
| sgemv | 8 | 5 | M=1024,N=1,K=128（脚本） | out_k32f32 0.00372529 / out_k128f32x4 0.00376225 |
| ws-hgemm | 2 | 2 | M=N=K=4096（脚本） | out_ws_hgemm_naive_cute 3.71974587 / out_f16_th 5.05561471 |

<a id="data"></a>

## 查自己的形状

在 [完整逐格表](E50028-matrix-and-index-timings.tsv) 中按 operator、shape、variant 匹配。mean_ms 是 LeetCUDA 热身后同步窗的单次均值，留空表示未报告；original_check 保留明确的通过或失败，keep 是 NMS 原保留数。全组 20 个操作共 1573 格，1541 有时长、32 缺值、404 显式通过、16 有时长但标失败，另 8 格有 keep。作者 xlite-dev/LeetCUDA，观测版本 a7d8838d。

## 相关条目

[逐元素和激活向量化的原始比较](E50026-elementwise-vector-timings.md) · [归约、归一化和 softmax 比较](E50027-normalization-and-reduction-timings.md)
