# E21601 PPU001 的 shared bank 与 AIU 搬运

PPU001 的 shared 地址按 32 个 4 B bank 分组。固定 warp 与字节宽度、改变跨距时，应分开同址与同 bank 不同字。AIU 测例在 PPU001 对 2–32 KB 的 GMEM→SMEM→GMEM 搬运，将 warp 级 bulk 与逐线程 4 B cp.async 比较。实验未提供可把 LBM 单列为计时端点的定义或读数。

**何种访存模式暴露 bank 冲突，AIU 搬运的端点在哪里？**

<a id="measurement-conditions"></a>

## 设备、计时与输入

按数据源、目的层、工作集和并行度找工况。 比较带宽时对齐逻辑载荷口径，比较指针链时对齐实际依赖访问数。

<a id="access-patterns"></a>

## PPU001 · 访存工况

**实验设置与作者报告**

| 对象或问题 | 数值或结论 | 设备、方法与输入 |
| --- | --- | --- |
| stride sweep | 1…32 FP32 elements | ppu001, ppu0015 · 项目说明：同 warp 不同地址命中同 bank 的 stride 实验，计有效 GB/s 与相对效率，未见实值。 测试配置 |
| allocation/copy strategies | 256KB–4MB working set | ppu001, ppu0015 · managed、zero-copy、pinned async、pageable sync，测例目的与范围，未发布数表。 测试配置 |
| coalesced/strided device clocks | cycle counter cycles | ppu001, ppu0015 · 两种编译路径共享访问模式，不据此编造延迟。 测试配置 |

**软件实现或预算条件**

| 属性或实验项 | 值与单位 | 适用范围 |
| --- | --- | --- |
| stride sweep | 1…32 FP32 elements | ppu001, ppu0015（库或项目条件），项目说明：同 warp 不同地址命中同 bank 的 stride 实验，计有效 GB/s 与相对效率，未见实值。 |
| allocation/copy strategies | 256KB–4MB working set | ppu001, ppu0015（库或项目条件），managed、zero-copy、pinned async、pageable sync，测例目的与范围，未发布数表。 |
| coalesced/strided device clocks | cycle counter cycles | ppu001, ppu0015（库或项目条件），两种编译路径共享访问模式，不据此编造延迟。 |

<a id="aiu-transfer"></a>

## aiu transfer

**实验设置与作者报告**

| 对象或问题 | 数值或结论 | 设备、方法与输入 |
| --- | --- | --- |
| GMEM→SMEM→GMEM comparison | 2–32 KB | ppu001 · bf16、五种张量，逐线程 4-byte cp.async 对比按 warp 的 AIU bulk，README 指 ppu0015 不支持相关指令。 测试配置 |

**软件实现或预算条件**

| 属性或实验项 | 值与单位 | 适用范围 |
| --- | --- | --- |
| GMEM→SMEM→GMEM comparison | 2–32 KB | ppu001（库或项目条件），bf16、五种张量，逐线程 4-byte cp.async 对比按 warp 的 AIU bulk，README 指 ppu0015 不支持相关指令。 |

## 相关实验与规格

[PPU001 的 shared bank 与软件调度预设](../../../hardware/t-head/E10021-ppu001-hardware-specifications.md)
