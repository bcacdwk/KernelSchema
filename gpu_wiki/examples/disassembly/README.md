# 从 .entry 找同一个函数里的 block16

[样例目录](../README.md) › [disassembly](README.md)

| 源文件或输入 | 关联条目、用途与先决条件 |
| --- | --- |
| [blockscaled.ptx](blockscaled.ptx) | E80001 / E80002 / E90001 · 完整的单 CTA 教学输入。PTX 9.1、sm_103a，CUDA 13.1.115 可离线重组。该模块只用于汇编。 |
| [probe_excerpt.sass](probe_excerpt.sass) | E90001 · 教学对象的真实两行反汇编。含 probe_block16 函数名及首条 UTCOMMA.BLOCK16，相对偏移 0xb0。 |
| [sass_offsets.py](sass_offsets.py) | E80001 / E90001 · 按完整符号和 CTA group 配对。Python 3.9+ 标准库，传同一构建的 PTX 和 SASS 文本，输出静态次数和相对偏移。 |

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
