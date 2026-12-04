# E80007　TMEM 分配、读写、提交与完成

按 CTA group 协议分配 TMEM，各参与者从指定 shared 地址取得分配结果，使用者遵守线程角色与所需对齐。tcgen05.mma 异步写 accumulator；commit 到 mbarrier，再等对应 phase 后才能读结果。tcgen05.ld/st 对应 wait::ld/st，地址复用不能提早到指令刚发出。

适用条件为 PTX，Blackwell 按 CTA group、shape、重复数、scope 分别处理。

<a id="contract"></a>

## 输入和验证

释放前确认所有有效消费者、异步读取和写入已经完成，用分配时同组和列数执行 dealloc，再按协议交还 allocation permit。双 CTA 路径还需双方成对参与，不能拿单 CTA 的 barrier/释放位置直接套用。

<a id="two-cta-lifecycle"></a>

## 释放 TMEM 要等到什么时候

规范要求双 CTA 两侧各一整 warp 参与，分配列数在 [32,512] 且为二次幂，两侧在释放前完成使用与 cluster 同步。每侧实际申请地址与时序仍缺。relinquish 管后续申请权，单独调用不能当数据已释放。

<a id="detail-3"></a>

## TMEM load-reduce 如何同时取得普通输出和 row extremum

固定 CCCL 头的 .32x32b.x2 形式返回两个普通数据寄存器及一个 reduction 结果，操作是 .min 或 .max。FP32 的 .abs/.NaN 与整数 u32/s32 形式有不同条件；.16x32bx2 另有 half-split offset。在 CUDA 13.1 中，我们把 .f32.max 和 .u32.min 的结果写到 global 防止删除；sm_103f/103a 均组装为 LDTM.STAT 系指令，sm_90a/100a/103/120a 均拒绝这份输入。该结果可供分块量化求范围，但没有证明市场名称“新 attention 指令”指的就是它，也未测试 101 类目标。源声明中的 shape3 是 .32x32b，shape4 是 .16x32bx2，模板的 num/redOp 须代入具体拼法后才能汇编。本次 12 次仅四个 cubin，未取得 B300 板级延迟或量化结果。

<a id="tmem"></a>

## tcgen05.ld/st/cp 的方向怎样从操作数辨认

ld 把 TMEM 数据送入 warp 寄存器，st 反向写 TMEM，cp 按共享描述符向 TMEM 搬运。访问形状与 .xR 给出参与 datapath、模式宽度和重复数，pack::16b/unpack::16b 改变 16 位元素装字。独立 wait::ld、wait::st 管各自的读写，MMA 的完成可通过 commit 关联到 mbarrier；group::1/2 的发起、分配与释放参与者有自己的要求。MMA 的 kind、idesc 和 A 来自 shared 或 TMEM 会改变合法变体，不能从同样的助记符补造实际精度。[TMEM 传输的寄存器字数](../cute-cpp/E60009-tmem-transfer-register-width.md)

<a id="detail-5"></a>

## tcgen05.commit 是否可以仿照 WGMMA 只写 CTA group

SM100 的 tcgen05.mma 由一个 elected thread 为 1CTA 或已配对的 2CTA 发起，accumulator 位于 TMEM。对应 commit 需采用实际 mbarrier 完成形式及地址；旧伪码单写 tcgen05.commit.cta_group::1 在本次汇编对照被拒。tcgen05.wait::ld.sync.aligned 是线程自己的 TMEM load 等待，不能当作 MMA 完成通知。分配列数和共享返回槽、ld/st 的数据组织、释放顺序均须完整。

<a id="enum-operands"></a>

## 包装器接受的操作数枚举

按 [具名 wrapper、参数与允许值](E80007-wrapper-enums.tsv) 同时匹配函数名和 argument。只有该特化接受的值才可代入；例如目的空间、CTA group、kind 或 scope 是各自独立的约束。这里的 C++ 枚举集合不代替对应目标 ptxas 对整条指令的检查。

## 相关条目

[TMEM 传输形状和寄存器宽度](../cute-cpp/E60009-tmem-transfer-register-width.md) · [mbarrier、fence、atom 和 cluster 同步](E80004-barriers-fences-and-memory-orders.md)
