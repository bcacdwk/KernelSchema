# 从 PTX 入口追到同一函数的操作数与相对 PC

[样例目录](../README.md) › [disassembly](README.md)

| 源文件或输入 | 关联条目、用途与先决条件 |
| --- | --- |
| [blockscaled.ptx](blockscaled.ptx) | E80001 / E80002 / E90001 · 完整的单 CTA 教学输入。PTX 9.1、sm_103a，CUDA 13.1.115 可离线重组。该模块只用于汇编。 |
| [probe_excerpt.sass](probe_excerpt.sass) | E90001 · 教学对象的真实两行反汇编。含 probe_block16 函数名及首条 UTCOMMA.BLOCK16，相对偏移 0xb0。 |
| [sass_offsets.py](sass_offsets.py) | E80001 / E90001 · 按完整符号和 CTA group 配对。Python 3.9+ 标准库，传同一构建的 PTX 和 SASS 文本，输出静态次数和相对偏移。 |
| [multimem_fp32.ptx](multimem_fp32.ptx) | E80004 · 标量 FP32 取回和到本地输出，查 acquire / relaxed 顺序。 |
| [multimem.ptx](multimem.ptx) | E80004 / E90001 · 两个独立入口，各以 4×b32 做 FP16/BF16 多播归约及写回。目标对照见下。 |
| [fp4_pair.ptx](fp4_pair.ptx) | E80003 / E20014 · 从 src、src+4 各读 FP32，再打包 E2M1x2。PTX 9.1、sm_103a。 |
| [tmem_x8.ptx](tmem_x8.ptx) | E80007 · 一套普通和 pack/unpack x8 操作数。两种可接受目标、无后缀目标及七个寄存器的对照见[编译例](#tmem-x8-build)。 |

<a id="run"></a>

仓内的 PTX 定义一个单 CTA 组入口 `probe_block16`。汇编器以参数接收 SMEM 描述符、TMEM 地址及指令描述字。此模块专用于离线汇编，未建立设备运行所需的 TMEM 分配、有效描述符、参与线程及完成同步。在本目录，使用 Python 3.9 或更新版本即可读取随附的两行反汇编摘录。

```sh
python3 sass_offsets.py blockscaled.ptx probe_excerpt.sass
```

输出为 `probe_block16 group=1 PTX=1 SASS=1 first_relative_pc=0xb0`。摘录保留这一人工入口的真实 Function 头和唯一的 UTCOMMA.BLOCK16 行。0xb0 是指令相对本函数入口的字节偏移。PTX 操作数中的 block16 表示每个分组有 16 个 K 元素；K96 时每侧每个相应外轴坐标要 6 个 scale。

如已安装支持 sm_103a 与 PTX 9.1 的 CUDA Toolkit，在同目录重新生成单目标对象。在 CUDA 13.1.115 实编时得到上面的位置。本步骤无需 GPU。

```sh
ptxas -arch=sm_103a blockscaled.ptx -o probe.cubin
cuobjdump --dump-sass probe.cubin > probe.sass
python3 sass_offsets.py blockscaled.ptx probe.sass
```

对自己的对象，反汇编刚由该 PTX 组装的 cubin。脚本按完整 .entry、Function 名和 CTA group 配对，扫描这里展示的 `.block16` 拼写；超长符号用摘要显示。它报告静态条数，优化可改变条数。名称相同不足以验证两个不同构建同源。例 89 的另一对象在两函数中的首偏移为 0xc080、0xf380，报告 action 的绝对 PC 则由该次运行定位。

[完整 PTX](blockscaled.ptx) · [本模块的反汇编摘录](probe_excerpt.sass) · [配对程序](sass_offsets.py) · [E80001 操作数与 scale](../../programming/ptx/E80001-blockscaled-mma-operands.md) · [E80002 目标与汇编器](../../programming/ptx/E80002-target-and-assembler-matrix.md) · [E90001 同一 cubin 的相对 PC](../../programming/sass/E90001-cubin-function-offsets.md)

<a id="multimem-fp32"></a>

## 标量多播读的顺序

在本目录用 CUDA 13.1 的 ptxas/ cuobjdump 运行下面的命令。原程序使用 PTX 9.1、目标 sm_103a。比较同一函数内的 LDGMC、随后的 CCTL 和 STG，最后一条命令预期因 release 读而失败。

```sh
out=$(mktemp -d)
for order in relaxed acquire; do
  sed "s/ld_reduce.acquire/ld_reduce.$order/" multimem_fp32.ptx > "$out/$order.ptx"
  ptxas -arch=sm_103a "$out/$order.ptx" -o "$out/$order.cubin" &&
    cuobjdump -sass "$out/$order.cubin"
done
sed 's/ld_reduce.acquire/ld_reduce.release/' multimem_fp32.ptx > "$out/release.ptx"
ptxas -arch=sm_103a "$out/release.ptx" -o "$out/release.cubin"
```

[三版编译器的目标、相对 PC 与结果](../../programming/ptx/E80004-barriers-fences-and-memory-orders.md#multimem-fp32-order)

<a id="multimem"></a>

## 独立组装 multimem，在各自函数配对两行 SASS

模块以两个 64 位地址为参数，含 `multicast_half8` 与 `multicast_bfloat8`。在本目录用支持 PTX 9.1 的 Toolkit 重组。目标指令守卫看 PTX 的 `.target`，故对三种试验分别生成对应声明。在读者自己的临时目录保存构建输出。

```sh
out=$(mktemp -d)
for sm in sm_90 sm_103; do
  sed "s/^\.target sm_90/.target $sm/" multimem.ptx > "$out/$sm.ptx"
  ptxas -arch="$sm" "$out/$sm.ptx" -o "$out/$sm.cubin" &&
    cuobjdump --dump-sass "$out/$sm.cubin"
done
sed 's/^\.target sm_90/.target sm_80/' multimem.ptx > "$out/sm_80.ptx"
ptxas -arch=sm_80 "$out/sm_80.ptx" -o "$out/sm_80.cubin"
```

最后一条命令预期失败，两种精度的 ld_reduce 与 st 均需 sm_90 或更高。在 CUDA 13.1.115 的两个成功目标内，找到每个 Function 头，half8 函数 0x20 是 LDGMC.E.ADD.F16x8.RN.STRONG.SYS，bfloat8 函数 0x20 是 BF16x8 的同类指令；各自 0x50 都是 STG.E.128。示例用于静态组装。实机还需输入与输出 multicast VA、同组映射、有效同步与成员设备；普通单卡指针无法检验此归约。[完整地址条件](../../programming/ptx/E80004-barriers-fences-and-memory-orders.md#multimem-code-and-address) · [相对 PC](../../programming/sass/E90001-cubin-function-offsets.md#multimem-functions)

<a id="fp4"></a>

## 对照 FP4 逻辑次序和物理源寄存器

```sh
out=$(mktemp -d)
ptxas -arch=sm_103a fp4_pair.ptx -o "$out/fp4.cubin" &&
  cuobjdump --dump-sass "$out/fp4.cubin"
```

在 CUDA 13.1.115 的 `pack_logical_pair` 中，0x30 取 src→R0，0x40 取 src+4→R7，0x60 的 F2FP 取有序源 R7、R0，0x70 的 STG.E.U8 存 R7。两个逻辑 FP32 为 1、−3 时按编码应写 0xD2。离线复读的对象提供静态次序；字节值另经 CUDA 13.1 的宿主 float2 转换核对。[完整 PTX](fp4_pair.ptx) · [转换参数和字节反例](../../programming/ptx/E80003-async-bulk-copy-and-address-spaces.md#conversion)

<a id="tmem-x8-build"></a>

## 八个数据寄存器的 TMEM 形式如何复编？

本例依次组装 .32x32b.x8 的普通读写与 pack/unpack 读写。在这里使用 CUDA 13.1 的 ptxas 13.1.115（build 37061995）和 cuobjdump。PTX 入口的参数是已分配的源、目的 TMEM 地址，这份静态例只用来检查编译与反汇编。[自写 PTX](tmem_x8.ptx) · [四版 PTX 的规范图表](../../programming/ptx/E80007-tensor-memory-allocation-and-completion.md#x8-versions)

```sh
ptxas -arch=sm_103a tmem_x8.ptx -o /tmp/tmem-x8.cubin
cuobjdump --dump-sass /tmp/tmem-x8.cubin
```

该构建的函数相对 PC 0x20、0x40、0x60、0x80 依次为 LDTM.x8、STTM.x8、LDTM.x8.PACK16BIT、STTM.x8.EXPAND16BIT。将 .target 和命令行同改为 sm_103f 也通过；同改为 sm_103 时汇编器拒绝该形状及 ld/st。回到 sm_103a 或 sm_103f，仅删除四个数据列表的 `,r7`，各 ld 的操作数 0、各 st 的操作数 1 均报 `Argument vector size mismatch`。
