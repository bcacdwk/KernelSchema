# E60019　布局组合、乘积与逻辑除法

设内层 layout I 把坐标变成索引，composition(O,I) 给出 O(I(x)) 的物理偏移。logical_divide 把原坐标拆成 tile 内坐标与剩余 tile 编号；tile 形状相同但 stride 不同，映射出的物理偏移也会不同。

适用条件为 CuTe C++，CuTe 具名静态布局与步幅；用带洞或广播的人工坐标验映射。

<a id="contract"></a>

## 输入和验证

例如长度 8、步长 2 的一维布局，分成长度 4 的 tile，tile 内 t 与 tile 号 q 的地址为 2*(t+4q)。从 tile 1 的 t=0/3 读到 8/14；把这四项当内存连续便会读错。对广播/带洞布局先列逻辑输入→偏移，再判可写别名。

<a id="native-left-inverse"></a>

## left_inverse

<a id="native-right-inverse"></a>

布局代数的逆映射遵守各自的定义域；对 right_inverse，composition(layout,result) 在 result 的域上等价于相应紧致布局。带空洞或广播时不能据此假定任意物理偏移有唯一原坐标。先在实际 result 域内逐点复合，再检查是否为按逻辑坐标的连续映射。

<a id="detail-4"></a>

## flat_divide

将相应的 tile/余量部分展开成 flatter mode 序列，后续选择轴要按返回布局的实际 rank 检查。

<a id="detail-5"></a>

## logical_divide

在相应原 mode 形成 tile 和 remainder 两层，原 layout 的线性映射仍参与坐标解码。

<a id="detail-6"></a>

## tiled_divide

按 tile 切分，并保留 tile mode 与其余坐标的组织；不要将其返回的层级直接当成 flat_divide 的轴序。

<a id="detail-7"></a>

## zipped_divide

把 tile 内与剩余坐标组织为对应的嵌套部分；阶段或批次轴属于哪一部分取决于实际 tiler。

<a id="products"></a>

## logical_divide 与 logical_product

以紧凑一维 A=(4:1)、B=(2:1) 作 logical_product，可构造 tile 内 4 项与外层 2 份的 8 项紧凑域，偏移 a+4b。对相同 8 项重新按 4 划分，logical_divide 的域分成 (块内,块号)。组合布局时先代入内层的坐标映射。例如把内层步长改成 2、起点取 1，再经外层步长 3，局部坐标 0,1,2 对物理位置 3,9,15。

## 相关条目

[CuTe 逻辑坐标与地址跨度](E60002-tensor-layout-span-and-stride.md) · [tile、thread 切片与 copy atom](E60003-thread-partition-and-copy-atoms.md)
