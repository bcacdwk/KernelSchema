# CuTe 坐标 · 把原始布局表还原为可计算的关系

<a id="cpp-composition"></a>

### 什么时候可以合并 mode 或复合布局

composition 把内布局给出的坐标/索引继续映到外布局；coalesce 可在保持地址映射的条件下合并 mode。变换后按逻辑坐标逐个核对偏移。

(2,3):(1,2) 的六个点可作为连续一维访问，stride=(1,4) 的空洞使同样的合并不再成立。 [layout_composed.hpp L373-L374](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout_composed.hpp#L373-L374) · [layout_composed.hpp L363-L365](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/layout_composed.hpp#L363-L365)

先区分逻辑坐标、被选中的 tile 及真实偏移。以下把原教程各格变成可以代入新坐标检查的公式；公式仅对明列的原 shape 与 stride 有效。

<a id="nested"></a>

### 一维索引 9 在嵌套 shape (3,(2,3)) 中是什么坐标

CuTe 的 colex 次序先使最内所选 mode 的低位坐标变化。对原例 i∈[0,17]，二维写成 (i mod 3, ⌊i/3⌋)，自然坐标为 (i mod 3, (⌊i/3⌋ mod 2, ⌊i/6⌋))。i=9 给 (0,3) 及 (0,(1,1))；i=17 给 (2,5) 及 (2,(1,2))。这一步只转换逻辑坐标。最终物理偏移还要按对应 stride 作内积，不能默认它就是 i。[定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/01_layout.md?plain=1#L385-L387)

<a id="blocked"></a>

### 怎样重算 blocked 与重切 tile 的表中任意偏移

固定示例标为 row=(r0,r1)、column=(c0,c1)，各坐标从 0 起，范围上界（不含）分别是 (2, 3, 2, 4)。此表的偏移为 r0 + 16·r1 + 2·c0 + 4·c1。取 (1, 2, 1, 3) 得偏移 47。改变的是 tile/剩余 mode 如何组合，不能把另一布局的行列标签机械照抄。本公式在原表的 48 个坐标上逐格相符。[独立官方修订 e0aaa3c3](https://github.com/NVIDIA/cutlass/blob/e0aaa3c3b38db9a89c31f04fef91e92123ad5e2e/media/docs/cute/02_layout_operations.md?plain=1#L444-L446)

<a id="logical"></a>

### 怎样重算 logical product 和该次 zipped divide 的表中任意偏移

固定示例标为 row=(r0,r1)、column=(c0,c1)，各坐标从 0 起，范围上界（不含）分别是 (2, 2, 3, 4)。此表的偏移为 r0 + 2·r1 + 16·c0 + 4·c1。取 (1, 1, 2, 3) 得偏移 47。改变的是 tile/剩余 mode 如何组合，不能把另一布局的行列标签机械照抄。本公式在原表的 48 个坐标上逐格相符。[独立官方修订 e0aaa3c3](https://github.com/NVIDIA/cutlass/blob/e0aaa3c3b38db9a89c31f04fef91e92123ad5e2e/media/docs/cute/02_layout_operations.md?plain=1#L473-L475)

<a id="raked"></a>

### 怎样重算 raked product 的表中任意偏移

固定示例标为 row=(r0,r1)、column=(c0,c1)，各坐标从 0 起，范围上界（不含）分别是 (3, 2, 4, 2)。此表的偏移为 16·r0 + r1 + 4·c0 + 2·c1。取 (2, 1, 3, 1) 得偏移 47。改变的是 tile/剩余 mode 如何组合，不能把另一布局的行列标签机械照抄。本公式在原表的 48 个坐标上逐格相符。[独立官方修订 e0aaa3c3](https://github.com/NVIDIA/cutlass/blob/e0aaa3c3b38db9a89c31f04fef91e92123ad5e2e/media/docs/cute/02_layout_operations.md?plain=1#L499-L501)

<a id="complement"></a>

### 补布局是否就是“所有原布局没有去过的位置”

原例 4:2 的四个偏移为 {0,2,4,6}。相对于大小 24，取补布局偏移 {0,1,8,9,16,17}：它与前者只在原点重合，两者逐项作和恰覆盖 0…23 且各一次。这与直接收集其余 20 个位置不同。用这个加和检验可以复算原表的 codomain 和空格。[独立官方修订 e0aaa3c3](https://github.com/NVIDIA/cutlass/blob/e0aaa3c3b38db9a89c31f04fef91e92123ad5e2e/media/docs/cute/02_layout_operations.md?plain=1#L625-L627)

<a id="basis"></a>

### TMA 的 E<0,1> 为什么显示为 1@1@0

E<> 是标量 1；E<0>、E<1> 分别选当前 tuple 的第 0、1 个方向。嵌套时 E<a,b> 先到外层 a 再到内层 b，打印从基向量的内层往外写成 1@b@a。例如 E<0,1> 令第 0 个子 tuple 内的第 1 项为 1，显示 1@1@0；E<1,0> 则为 1@0@1。这样的 stride 表达 TMA 坐标如何随逻辑索引改变，不能把它当作普通 byte stride。[定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/0z_tma_tensors.md?plain=1#L141-L143)

[返回CuTe 坐标 专题](layout-and-pipelines.md#layout) · [GPU Wiki 目录](../../README.md)
