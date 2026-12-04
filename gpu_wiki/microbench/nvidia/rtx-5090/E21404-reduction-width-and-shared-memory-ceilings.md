# E21404 RTX 5090 的归约宽度与 shared 上限

RTX 5090 的 BF16 变换模型每行 N=2ᴸ，读写张量共 4N B，每次 staged shared 交换另计 8N B。8K/16K 需要 2 轮，32K 需要 3 轮；取 GMEM、SM-local 等屋顶的最小值再与整核实测比。

**哪个归约宽度接近 shared 上限，何时整核仍受别处限制？**

<a id="hadamard-ceiling"></a>

## 片上存储

作者对 N=2ᴸ 的每行计 N×L 个加减，BF16 输入输出共搬 4N B。 假定 SM-local 屋顶 128 B/clk/SM。 每个 staged shared 交换要 8N B，8K/16K 的尾部直接写回使 S=2，32K 下 S=3。 旧 shuffle-heavy 路径需 48N B，每个点的预测取 GMEM、SM-local 等上界的最小值。 该模型对 RTX 5090 取 170 SM、2.41 GHz、GMEM 1.792 TB/s，即 4.37 B/clk/SM，全设备 SMEM 估计 52.44 TB/s，SMEM/GMEM=29.26x。 staged-SMEM 在 N=8K、16K、32K 的预测依次为 14.2 GMEM / 15.3 GMEM / 16.4 GMEM op/clk/SM，标签指出限制该点的资源。 旧 shuffle-heavy 在 N=8K、16K、32K 的预测依次为 14.2 GMEM / 15.3 GMEM / 16.4 GMEM op/clk/SM，标签指出限制该点的资源。 同顺序预测速度比为 1.00x / 1.00x / 1.00x。 这些是模型结果，真实时间还受驻留、依赖和末段可行性影响。

<a id="reduction-width"></a>

## QuACK 的 RTX 5090 reduction 何时受 shared memory 限制？

作者的 SM120 实例列 170 SM、32 GB GDDR7、约 1.8 TB/s，每 block 99 KB shared。 cluster 尺寸 1/2/4/8 对应作者查询的 max_active_clusters 170/85/41/19。 该库的 warp MMA 用 32 线程和 16×8×16 的 MmaF16BF16Op，经 ldmatrix 从 SMEM 读入寄存器。 原表中，1 张量归约的 FP32 最大 N 为 131072、BF16 标为 unlimited（只限此实现的表项），两张量归约为 65536/131072，双张量、双 stage 的 RMSNorm backward 为 32768/65536。 先按每 CTA 动态 shared 验证目标路径，再调整 FP32 的 cluster 阈值。

<a id="shared-ceiling"></a>

## RTX 5090 的归约在什么宽度会达到 shared 上限？

M=4096。 该版本用 triton.testing.do_bench 计时 QuACK reduction，换算的是算法有用 GB/s。 以 b 表示每个 dtype 的字节数，softmax 前向/反向分别计 2MNb / 3MNb，RMSNorm 前向、加残差前向、反向分别计 2MNb+4N、4MNb+4N、3MNb+4N，交叉熵前、反向分别计 MNb+12M 和 2MNb+16M。 SMEM 表示即使 cluster_n=8 也超出 99 KB/block 的条件。

| dtype、N | RMSNorm 前向 / 含残差 / 反向 (GB/s) | softmax 前向 / 反向 (GB/s) | 交叉熵 前向 / 反向 (GB/s) |
| --- | --- | --- | --- |
| BF16 4096 | 1477 / 1480 / 1292 | 1552 / 1473 | 1289 / 1485 |
| BF16 8192 | 1531 / 1512 / 1441 | 1527 / 1542 | 1402 / 1482 |
| BF16 16384 | 1539 / 1480 / 1474 | 1504 / 1555 | 1453 / 1495 |
| BF16 32768 | 1520 / 1521 / 1370 | 1523 / 1568 | 1517 / 1466 |
| BF16 65536 | 1521 / 1524 / 1387 | 1528 / 1572 | 1579 / 1487 |
| BF16 131072 | 1524 / 1528 / SMEM | 1531 / 1577 | 1617 / 1497 |
| FP32 4096 | 1488 / 1500 / 1324 | 1481 / 1526 | 1373 / 1471 |
| FP32 8192 | 1522 / 1521 / 1436 | 1500 / 1554 | 1463 / 1501 |
| FP32 16384 | 1521 / 1524 / 1396 | 1513 / 1567 | 1517 / 1517 |
| FP32 32768 | 1523 / 1523 / 1468 | 1523 / 1572 | 1575 / 1515 |
| FP32 65536 | 1525 / 1526 / SMEM | 1525 / 1575 | 1610 / 1504 |
| FP32 131072 | 1530 / SMEM / SMEM | 1530 / SMEM | 1642 / 1512 |

FP32 的调度阈值按 (N,cluster_n) 配对。 作者的 32K、64K 等写法按表保留。

| 算子 | 默认阈值 | SM12x 阈值 | shared 用途 |
| --- | --- | --- | --- |
| CE / Softmax fwd | (32K,1) (64K,2) (128K,4) (256K,8) | (16K,1) (32K,2) (64K,4) (128K,8) | 1 SMEM tensor |
| Softmax bwd | (16K,1) (32K,2) (64K,4) (128K,8) | (8K,1) (16K,2) (32K,4) (64K,8) | 2 SMEM tensors |
| RMSNorm fwd | (32K,1) (64K,2) (128K,4) (256K,8) | (8K,1) (16K,2) (32K,4) (64K,8) | conservative for residual |
| RMSNorm bwd | (8K,1) (16K,2) (32K,4) (64K,8) | (1K,1) (8K,2) (16K,4) (32K,8) | 2 tensors x 2 stages |

cluster size 为 1/2/4/8 时 max_active_clusters 分别 170/85/41/19。 本实现的 FP32/BF16 最大 N，CE、softmax 和 RMSNorm 前向为 131072/all，softmax 反向与带残差 RMSNorm 前向为 65536/131072，RMSNorm 反向为 32768/65536。 all 指原表列的测试范围。

## 相关实验与规格

[RTX-5090 的硬件规格与适用条件](../../../hardware/nvidia/E10014-rtx-5090-hardware-specifications.md)
