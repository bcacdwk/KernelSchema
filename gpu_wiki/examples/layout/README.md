# 枚举 scale 地址与 CuTe 切片坐标

[样例目录](../README.md) › [layout](README.md)

| 源文件或输入 | 关联条目、用途与先决条件 |
| --- | --- |
| [scale_layout.py](scale_layout.py) | E60001 · SFA/SFB 物理偏移。Python 3.9+ 标准库，SM103 例 89 的 K-major、M128/N256/K64/L1，对照 K=64 与 K=80 的填充和 batch stride。 |
| [slice_coordinates.py](slice_coordinates.py) | E70002 / E70007 · Python 3.9+ 标准库。整模、分层省略号和 setter 转发，五组被拒输入。 |
| [tmem_x8.py](tmem_x8.py) | E20014 / E60009 / E80007 · 枚举普通与 packed x8 的列、M64 的两种 lane 对齐。 |

<a id="run"></a>

在本目录使用 Python 3.9 或更新版本运行。

```sh
python3 scale_layout.py
```

给 SM103 的一个 K-major 布局 M=128、N=256、K=64、L=1，scale 为 UE4M3，每个占 1 B。A 沿 M 选行，B 沿 N 选行，两侧每 16 个 K 元素共享一个 scale。把行号拆成 `row=128×tile+32×strip4+8×quad4+lane8`。本形状的物理元素偏移为 `512×tile+4×strip4+128×quad4+16×lane8+floor(k/16)`。

主机程序逐个遍历逻辑坐标。SFA 的唯一偏移覆盖 0–511，SFB 覆盖 0–1023，因此实际容量分别是 512 和 1024 B。(0,0) 与 (0,15) 都指向 0，(0,16) 指向 1，(1,0) 指向 16，SFB 下一组 128 行的首元素 (128,0) 指向 512。形状中的逻辑 K=64，允许的坐标为 0–63；其他 K、L、major 或 atom 的地址式需另行展开。

再运行 `python3 scale_layout.py --k 80 --batches 2`。SFA 每批触及 640 个有效 scale，却须留出 1,024 B；SFB 为 1,280 个和 2,048 B。用 `--k 128` 比较，同一批的物理容量相同，有效量则填满分配。脚本输出的最大已访问偏移与完整预留容量可分别检查。它仅枚举这组固定 M、N 和 VS 的地址。

[源码](scale_layout.py) · [E60001 scale 布局及模板准入](../../programming/cute-cpp/E60001-blockscaled-scale-layout.md#scale-layout)

<a id="slice"></a>

## 检查冒号、setter 和省略号

在本目录运行 `python3 slice_coordinates.py`。输入 shape=(4,5)、((4,5),6) 和 (2,3,4)。第一行应为 `get None (1, 2) ((None, 1), None)`。第二行显示坐标 (None,1,2)、(0,None,2) 与原样传入的两个值。随后五行 reject 分别来自区间、显式步长 1、同层两个省略号、显式项多于 rank、缺 shape。程序是自写的静态整数/tuple 坐标演示，使用接收器记录 setter 数据，运行不需要 CuTe DSL、MLIR 或 GPU。[补丁适用版本和原接口的限制](../../programming/cute-dsl/E70007-jit-targets-and-ffi-inputs.md#slice-canonicalization)

<a id="tmem-x8"></a>

## 一次 TMEM x8 传输沿列前进多少？

运行 `python3 tmem_x8.py`。普通 .32x32b.x8 的四个 warp 从 0 列扫过 128 列，得到 16,384 个不同的 (row,column)。w=2、t=5、step=2、r=3 应得 (69,19)，按一字节行主序写出时为 byte 8851、sector 276。pack 的同一步与同一寄存器应得列 (38,39)，连续八步要前进 16 列才覆盖 128 列，错用步长 8 只覆盖 72 列。末行显示 M64 Layout F 在两种对齐下逻辑 m=37 所在的 TMEM lane。[纯 Python 3 坐标例](tmem_x8.py) · [PTX 的形状、pack 与对齐](../../programming/ptx/E80007-tensor-memory-allocation-and-completion.md#x8-fragment)
