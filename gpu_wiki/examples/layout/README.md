# 枚举例 89 的 K-major scale 地址

[样例目录](../README.md) › [layout](README.md)

| 源文件或输入 | 关联条目、用途与先决条件 |
| --- | --- |
| [scale_layout.py](scale_layout.py) | E60001 · SFA/SFB 物理偏移。Python 3.9+ 标准库，SM103 例 89 的 K-major、M128/N256/K64/L1，核 512/1,024 B。 |

<a id="run"></a>

在本目录使用 Python 3.9 或更新版本运行。

```sh
python3 scale_layout.py
```

给 SM103 的一个 K-major 布局 M=128、N=256、K=64、L=1，scale 为 UE4M3，每个占 1 B。A 沿 M 选行，B 沿 N 选行，两侧每 16 个 K 元素共享一个 scale。把行号拆成 `row=128×tile+32×strip4+8×quad4+lane8`。本形状的物理元素偏移为 `512×tile+4×strip4+128×quad4+16×lane8+floor(k/16)`。

主机程序逐个遍历逻辑坐标。SFA 的唯一偏移覆盖 0–511，SFB 覆盖 0–1023，因此实际容量分别是 512 和 1024 B。(0,0) 与 (0,15) 都指向 0，(0,16) 指向 1，(1,0) 指向 16，SFB 下一组 128 行的首元素 (128,0) 指向 512。形状中的逻辑 K=64，允许的坐标为 0–63；其他 K、L、major 或 atom 的地址式需另行展开。

[源码](scale_layout.py) · [E60001 scale 布局及模板准入](../../programming/cute-cpp/E60001-blockscaled-scale-layout.md#scale-layout)
