# E10021 PPU001 的 shared bank 与软件调度预设

PPU001 的 shared 映射以 32 个 bank、每个 4 B 解释同一 warp 的地址。对齐地址的 bank 可按 (字节地址 ÷ 4) mod 32 求。原配置仅给若干搬运和冲突测试条件，实际 GB/s 随实测输入读取。

**怎样由字节地址确定 shared bank，软件预设能说明什么？**

<a id="specifications"></a>

## 规格与适用边界

确定是否发生共享内存 bank conflict 时，按 PPU001 的 32 个 bank 与每 bank 4 B 映射地址。 PPU0015 的项目路径限制单独标注。

<a id="shared-memory"></a>

## shared 容量、档位与限制

**实验设置与作者报告**

| 对象或问题 | 数值或结论 | 设备、方法与输入 |
| --- | --- | --- |
| SMEM banks | 32 banks | ppu001, ppu0015 · 项目说明：同 warp 不同地址命中同 bank 的 stride 实验，计有效 GB/s 与相对效率，未见实值。 测试配置 |
| bank width | 4 B | ppu001, ppu0015 · 项目说明：同 warp 不同地址命中同 bank 的 stride 实验，计有效 GB/s 与相对效率，未见实值。 测试配置 |

**软件实现或预算条件**

| 属性或实验项 | 值与单位 | 适用范围 |
| --- | --- | --- |
| SMEM banks | 32 banks | ppu001, ppu0015（库或项目条件），项目说明：同 warp 不同地址命中同 bank 的 stride 实验，计有效 GB/s 与相对效率，未见实值。 |
| bank width | 4 B | ppu001, ppu0015（库或项目条件），项目说明：同 warp 不同地址命中同 bank 的 stride 实验，计有效 GB/s 与相对效率，未见实值。 |

<a id="software-target-presets-sm-count-20"></a>

## 软件目标预设的 sm_count_20

FlashMLA 的 PPU 解码、稀疏解码和预填实现将软件调度使用的 SM 数设为 20。该常量只说明这些内核的编译假设。

适用范围：FlashMLA 的 PPU 稠密解码、稀疏解码及稀疏预填实现

**软件实现或预算条件**

| 属性或实验项 | 值与单位 |
| --- | --- |
| sm_count = 20 | sm_count=20 |

## 相关实验与规格

[PPU001 的 shared bank 与 AIU 搬运](../../microbench/t-head/ppu001/E21601-shared-bank-and-aiu-transfer-patterns.md)
