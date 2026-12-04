# E60021　CUTLASS epilogue builder 与融合回调

选 epilogue builder 前确认 C 是否读取、D 的格式和对齐、aux 与 bias 的广播轴，以及融合回调的顺序。一个分叉树可先计算 z=α·acc+β·C+b，既写 Aux=z，又写 D=activation(z)；若只写 ReLU 之后的值，将丢失训练所需负值。

适用条件为 CuTe C++，按 CUTLASS 修订、输出类型与 target，绑定具体 kernel 与 fusion trait。

<a id="contract"></a>

## 输入和验证

direct store、TMA store 与 visitor 是不同 schedule/输出协议。给负、零、正三种累加值，同查主输出和 Aux；TMA 的异步写还需在重用共享槽前完成相应 store-group 的等待。

<a id="predicates"></a>

## 具名实现的准入与分支

在 [按操作名查准入与选择条件](E60021-predicates.tsv) 中先匹配 operation，再在该实现分支代入 condition。“满足时拒绝”列出触发异常的表达式；“入口要求”需为真；“真 / 假的类型”的 outcome 依次给两种选择。implementation 有值时给出声明该选择的实现。空单元格表示此表只给出了接口或字段和局部条件。同名函数的外层分支条件仍需同时满足，这些记录描述静态接口。

<a id="aux-store"></a>

## 由输出树确定副作用写入

Sm90SplitTreeVisitor 先产生公共 frg_input，所有辅助树和主输出树各读一次。输入 [-2,3]、辅助存激活前、主树 ReLU 时，Aux 应为 [-2,3] 而 D 为 [0,3]；让 Aux 的 store 订阅主树结果会丢失负数。

<a id="type-selections"></a>

## 例 75 的 epilogue tile 位于哪个模板位置

CUTLASS e8ecfad7 例 75 的 grouped block-scaled GEMM 给 epilogue CollectiveBuilder 的开头五项依次为 ArchTag、OperatorClass、MMA1SMConfig 或 MMA2SMConfig 的 MmaTileShape、ClusterShape、`Shape<_128,_64>`。第五项指定 epilogue tile。末端 schedule 随 1SM/2SM 选 PtrArrayTmaWarpSpecialized1Sm/2Sm，C 与 D 的 layout 均以指针形式传入。

## 相关条目

[epilogue 输出类型、存储宽度与数值语义](E60011-epilogue-vector-width-and-types.md) · [由输入选择 mainloop、kernel 和流水](E60012-collective-mainloop-selection.md)
