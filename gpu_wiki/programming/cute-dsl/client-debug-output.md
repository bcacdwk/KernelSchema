# 限定调试输出的线程与范围

<a id="printf"></a>

### 怎样有选择地打印一个线程的状态

打印位于 kernel 内时，控制条件决定哪些 lane 和 CTA 执行。对于同一标量，先把打印收窄到一个已知 lane，再核值及其所在迭代。

在 lane 0 且 block 0 打印一次，再解除 block 条件查看每个 CTA 的结果。输出行的显示次序不能用作跨 CTA 同步。 [fa_logging.py L97](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/fa_logging.py#L97) · [core.py L61](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/cutez/trace/core.py#L61)

<a id="caller-operands"></a>

## 怎样判断这里的实际输入、作用域及结果？

按实际操作选择。API 解释查固定 CUTLASS 参考版本，各项目的实参及控制条件回各自父修订。读者行给一例真实拼法；只有局部名字替换、操作数槽、索引/常量、关键字及控制条件一致时才合并，copy/MMA 另外区分真实 atom 和源/目的。按静态调用得不到延迟、并行度或正确性通过。

[CuTe DSL 入口](layout-and-pipelines.md) · [Wiki](../../README.md)
