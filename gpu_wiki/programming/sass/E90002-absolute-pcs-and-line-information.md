# E90002　从同一 action 的绝对 PC 找源行

同一 NCU action 的绝对 PC 可交给 sass_by_pc、ptx_by_pc、source_info。B300 的 LDGSTS 0x100055df970 对应 LDGSTS.E.BYPASS.128、16 B cp.async.cg.shared.global 和 ldgsts.cu:20。该 action 的三个聚合计数无 IDs；launch__registers_per_thread 的 ID 0 对应 32 regs/thread，不指向 PC。

适用条件为 SASS，B300 SM103 NCU 2025.4.0.0，绝对 PC 随模块与 action 确定。

B300 采集使用 Nsight Compute 2025.4.0.0。具名报告来自 Antonio Moral 的 GB300 microbench 研究。

[复算时窗或读取自己的报告](../../examples/profiling/ncu_action.py)

<a id="contract"></a>

## 输入和验证

另一 BF16 GEMM 报告的 161 个选中地址能读出 SASS，PTX/源行缺失。即使另一个报告有同一 opcode 及源码也不能借来填这个 action 的缺项。只有逐 PC 指标的实例和值配对后，才可在采样口径内归因热点。

<a id="report-source"></a>

## 已有报告时，用绝对 PC 回作者源码

Antonio Moral 发布的 第一轮双 stage、16 KiB 在途的 LDGSTS 报告 内只有一个 action，函数为 `ldgsts_benchmark_kernel`。采集版 CUDA 源的 `ldgsts.cu:20` 发出 16 B 的 `cp.async.cg.shared.global`。在这个 action 的绝对 PC `0x100055df970`，NCU 同时返回该源行、这条 PTX 和 SASS `LDGSTS.E.BYPASS.128`。使用报告随附的映射时，只需把三个接口传给同一个 action 和 PC。在 `examples/profiling` 对自己的报告运行 `python3 ncu_action.py "my capture.ncu-rep" --range-index 0 --action-index 0 --pc 0x100055df970`，将索引与地址换为自己 action 的实际值。[SDK 安装目录和人工 PC 例](../../examples/profiling/README.md)

<a id="detail-3"></a>

这里有 12 个静态 LDGSTS 位置；三个整核指标的 `has_correlation_ids()` 均为 `False`。若真要找等待热点，需要同一模块可定位的 PC 采样以及对应样本的计数语义。字节与 duration 都按这个 launch 取值。

<a id="detail-4"></a>

| SASS | 同报告 PTX | 源级位置 | 同类报告的静态分布 |
| --- | --- | --- | --- |
| `LDGSTS.E.BYPASS.128` | `cp.async.cg.shared.global` | `ldgsts.cu` 第 20 行 | 12 处 × 9 份 |
| `UTCHMMA` | `tcgen05.mma.cta_group::1.kind::f16` | `umma_1sm.cu` 第 67 行 | 1 处 × 3 份 |
| `UTCHMMA` | `tcgen05.mma.cta_group::1.kind::f16` | `umma_1sm.cu` 第 70 行 | 255 处 × 3 份 |
| `UTCBAR` | `tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64` | `umma_1sm.cu` 第 71 行 | 1 处 × 3 份 |
| `UTMALDG.2D` | `cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes` | `cp_async_bulk_tensor.h` 第 260 行 | 1 处 × 10 份 |
| `UTCHMMA.2CTA` | `tcgen05.mma.cta_group::2.kind::f16` | `umma_2sm.cu` 第 79 行 | 1 处 × 3 份 |
| `UTCHMMA.2CTA` | `tcgen05.mma.cta_group::2.kind::f16` | `umma_2sm.cu` 第 82 行 | 255 处 × 3 份 |
| `UTCBAR.2CTA.MULTICAST` | `tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64` | `umma_2sm.cu` 第 83 行 | 1 处 × 3 份 |
| `UTMALDG.3D.2CTA` | `未返回` | 此报告未恢复源行 | 2 处 × 8 份, 4 处 × 1 份 |
| `UTCHMMA.2CTA` | `未返回` | 此报告未恢复源行 | 8 处 × 2 份, 12 处 × 6 份, 16 处 × 1 份 |
| `UTCBAR.2CTA.MULTICAST` | `未返回` | 此报告未恢复源行 | 3 处 × 3 份, 4 处 × 6 份 |
| `UTMALDG.3D.MULTICAST.2CTA` | `未返回` | 此报告未恢复源行 | 2 处 × 2 份 |

<a id="report-limits"></a>

## 没有 lineinfo 时最多知道什么

九份 BF16 要以各自的报告和函数核静态位置，共见五种符号文本。某地址有 SASS 映射只能说明可定位那条静态指令。动态归因还要有该 action 自己的计数或采样。

## 相关条目

[NCU 的相关 ID、绝对 PC 和源码](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/E40007-pc-correlation-and-source-lines.md) · [LDGSTS、TMA 和 UMMA 的采集范围](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/E40005-async-copy-traffic-by-launch.md) · [同一 cubin 的函数和相对 PC](E90001-cubin-function-offsets.md)
