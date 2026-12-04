# E40009　参考 active.max 的实际测窗和序号

CycleScope 在 B300 SXM6 AC 上取 `sm__cycles_active.max`。每次读各 SM 至少一个 warp 活动的周期数，再取各 SM 的最大，三个独立重复给 min/median/max。套件环境为 nvcc 13.2.78、驱动 580.159.03、NCU 2026.1.1.0 build 37634170，cache-control all、clock-control none。每案有 SM 时钟 kHz；忙 SM 的 active cycles 不能直接充作 kernel 全程或除以 SM 数。

适用条件为 Nsight Compute，B300 SM103，NCU 2026.1.1.0，7 套 500 个参考 case；无逐案 Session。

案例摘要来自 The CycleScope authors 的 Blackwell full_gpu 参考数据（Copyright 2026，MIT），本库按工作负载重排。许可全文随目录提供。[本地许可](CycleScope-LICENSE.txt)

<a id="measurement"></a>

## 测量与判读

七套共 500 个有参考计数的 case。先按 suite、case 与输入参数匹配，再查 ordinal、grid/block/cluster。形状字段 SQ/SK 分别代表查询/键序列长度，decode 的短 SQ 和长 SK 不应折成方阵。原逐案 Session 未提供，表可回答所列窗口和测值；跨 trace 地址或动态指令归因须由自己的报告确定。

<a id="active-cycles"></a>

## CycleScope 的 active.max 能与 duration 互换吗

CycleScope 版本 8cc965b1 中，CUF-DSL-BS-SM103-C04 三次 active.max 的 min/median/max 为 32772/33190/33219 cycles，launch ordinal 为 17，grid 为 2×4×15，block 为 224×1×1，cluster 为 2×4×1。这里取各 SM 活跃周期的最大值；原本的逐案 NCU Session 没有随参考摘要提供。五个另行采集的 trace 仅有一组与相应参考的名字和几何同时相同，ordinal 仍不同。

## 相关条目

[cuBLASLt 的形状、布局与周期](E40010-cublas-active-cycles.md) · [CUTLASS GEMM、分组与卷积周期](E40011-cutlass-active-cycles.md) · [DeepGEMM 按形状、转置与 expert 数查周期](E40012-deepgemm-active-cycles.md) · [FlashAttention 的前向、反向与变长周期](E40013-flashattention-active-cycles.md) · [FlashInfer attention、GEMM 与融合算子周期](E40014-flashinfer-active-cycles.md) · [FlashMLA 的 split、latent 与预填充周期](E40015-flashmla-active-cycles.md) · [Triton/Gluon 示例的活跃周期](E40016-triton-active-cycles.md) · [指针链与工作集延迟 · pointer-chase](../../../../microbench/nvidia/b300/memory/E20002-pointer-chase-latency-by-working-set.md#pointer-chase) · [依赖、发射、差分与负对照 · dependency-and-issue](../../../../microbench/nvidia/b300/measurement/E20050-dependency-chain-and-independent-issue-windows.md#dependency-and-issue)
