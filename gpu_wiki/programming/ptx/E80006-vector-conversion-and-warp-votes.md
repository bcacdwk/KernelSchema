# E80006　PTX 数值、位操作与 warp 集合指令

把 PTX 助记符的类型、舍入模式和打包次序一起保存。cvt.rn.satfinite 的饱和语义与普通 IEEE 溢出到 Inf 不同；两路窄化能同时改变数值与字内位置。给正负、可溢出值和一个中点，分别检查两个子字段。

适用条件为 PTX，PTX 语法、target 与 lane mask；SASS 另看同一 cubin。

<a id="contract"></a>

## 输入和验证

redux.sync、shfl.sync、vote.sync 的成员 mask 必须与执行集合相容；shfl 的源 lane 也须有效。逻辑掩码不同但活跃数相同可给不同结果。REDUX/CREDUX 的 SASS 还受整数/浮点与 target 影响，应在同一 cubin 中读取。

<a id="f8f6f4-accumulator"></a>

## 同一静态 opcode 能确定舍入吗

非 blockscaled E4M3/E4M3 的 D 从 F16 改为 F32，descriptor bits 4–5 改变；两个对象的 UTCQMMA 拼写仍同。检查 TMEM 读回时还需读 LDTM 或 PACK16BIT。人工 oracle 先得到 2048，再逐 issue 加 1 共 32 次，两种假设可给出 2048 或 2080；尚缺四 warp 的同机输出。

<a id="detail-3"></a>

## 同为 32 位，addc、mul.hi、mul.wide 与 dp4a 分别返回什么

add.cc/sub.cc 更新 carry，addc/subc 消费 carry/borrow 实现多字运算。mul.lo/hi 截取乘积的低/高半，mul.wide 给双宽乘积，mad 再加相应宽度累加器。div/rem 按 signed/unsigned 模式解释；popc、clz、brev、bfind 是位统计/重排。dp4a 对打包的四个字节作内积并累加到 32 位值，dp2a 的 half/byte lane 取决于 lo/hi 及数据类型。浮点 add/mul/fma 须核舍入与 FTZ。

<a id="detail-4"></a>

## lop3 的 LUT 0x96、shf 与近似数学怎样验算

令 a=0xf0、b=0xcc、c=0xaa，则异或得到 0x96，代表每一位的三输入 XOR。shl/shr 区分符号扩展，shf 组合两 32-bit 字，wrap/clamp 处理超范围移位。primitives 如 ex2、lg2、rcp、sqrt 依 .approx/.rn 与类型精度；f16x2 是两个独立 packed lane。selp 读谓词，slct 读第三操作数的符号，不能互换。

<a id="detail-5"></a>

## 向量 load/store、缓存修饰与 prmt 做什么

v4.f32 的每 lane 载入 16 B，数据寄存器数量、地址对齐和有效尾部须满足；v2 store 类似。ca/cg/cs 等给缓存/逐出策略提示，relaxed/acquire/release 与 scope 约束内存可见性，是独立字段。mov 转送相同位表示；prmt.b32 从两个 32 位源选取四个字节，按 selector nibble 排列。映成几个 SASS 指令和真实周期要从目标产物与运行窗口得到。

<a id="enum-operands"></a>

## 包装器接受的操作数枚举

按 [具名 wrapper、参数与允许值](E80006-wrapper-enums.tsv) 同时匹配函数名和 argument。只有该特化接受的值才可代入；例如目的空间、CTA group、kind 或 scope 是各自独立的约束。这里的 C++ 枚举集合不代替对应目标 ptxas 对整条指令的检查。

## 相关条目

[half、BF16 与窄格式的转换边界](../cuda-cpp/E50021-half-conversion-and-rounding.md) · [SASS 类别、估算吞吐与物理分母](../sass/E90003-instruction-classes-and-throughput-units.md)
