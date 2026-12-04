# B300 算术与 warp 指令

| 条目或数据 | 读者问题 | 关键词或适用条件 |
| --- | --- | --- |
| [E20001 CREDUX 归约](E20001-warp-reduction-latency-and-throughput.md) | 同一 warp 等结果和独立归约连续发射各是多少？ | 31 cyc，1.70–1.71 warp-inst/clk/SM |
| [E20007 FP32 与 FFMA](E20007-fp32-alu-dependencies-and-issue-rate.md) | 怎样由 FFMA 依赖链、独立累加器和活跃 lane 算吞吐？ | 4.06 cyc/op，两个活动 warp、64 个累加器 |
| [E20008 FP64 与 DFMA](E20008-fp64-alu-and-dfma-launch-limits.md) | DADD 有多慢，为什么另一组 DFMA 不能启动？ | 单 CTA/SM，138 regs/thread、分区取整 |
| [E20009 半精度双元素算术](E20009-packed-half-and-bfloat-arithmetic.md) | 一个 bf16x2 FMA 的 warp 指令率如何换算为元素率？ | 每 lane 两个元素，FP16/BF16 |
| [E20010 IMAD 与 uniform 操作](E20010-integer-multiply-add-and-uniform-issue.md) | 输入统一时热循环实际发了哪类整数指令？ | IMAD、LOP3、IADD3，独立链与依赖链 |
| [E20011 位运算与解量化](E20011-bitwise-dequantization-and-permutation.md) | 低位解包里哪些移位和字节重排占用 ALU？ | PRMT、LOP3、SHF，回边 SASS |
| [E20012 普通倒数与无 FTZ 倒数](E20012-reciprocal-latency-and-noftz-composite.md) | 同样含 RCP，为什么差分为 20.04 和 42.0 cyc/op？ | FFMA 对照，无 FTZ 回边另含乘、选择、比较 |
| [E20013 特殊函数与激活](E20013-special-function-and-activation-throughput.md) | 单链延迟和饱和吞吐分别怎样解释 EX2、SIN 等操作？ | MUFU、XU，32 thread-op/warp-inst |
| [E20014 打包转换与舍入](E20014-packed-conversion-rounding-and-control.md) | 怎样拆开 FP4/FP8 单向打包、往返转换和对照开销？ | 舍入模式、回边 SASS，XOR 对照 |
