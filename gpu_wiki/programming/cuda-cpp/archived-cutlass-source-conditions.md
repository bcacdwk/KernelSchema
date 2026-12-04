# 如何读定版 Doxygen 保存的旧 CUTLASS 实现

这里使用提交中的原始 HTML 文档和内部 lNNNNN 源行。它们有独立 blob 身份，不能仅凭原文件名断定等于当代 include 树。链接落在实际 HTML 物理行；内部行标识再定位到绑定、操作或断言。

[返回指标/编译判断](target-selection.md) · [Wiki 入口](../../README.md#by-problem)

<a id="decide-isa"></a>

## 指令的操作数、地址空间与完成条件

先按完整助记符辨认方向、操作数类型和作用域。一个 load、store 或 fence 只承诺对应指令的效果；另查依赖操作的完成点。

### 元素类型、数值与转换

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-6728ffcc9c84"></a><code>MmaOperandA::kElements 应等于 1；在这道边界取 1 通过，取 2 拒绝。</code> | <code>MmaOperandA::kElements == 1</code> |
| <a id="decision-b431ceb7293f"></a><code>MmaOperandB::kElements 应等于 1；在这道边界取 1 通过，取 2 拒绝。</code> | <code>MmaOperandB::kElements == 1</code> |
| <a id="decision-e13cfd7e2abd"></a><code>kElementsPerAccess 应大于 1；在这道边界取 2 通过，取 1 拒绝。</code> | <code>kElementsPerAccess &gt; 1</code> |
| <a id="decision-30c3085d6a6d"></a><code>kElementsPerAccess 应等于 1；在这道边界取 1 通过，取 2 拒绝。</code> | <code>kElementsPerAccess == 1</code> |
| <a id="decision-60ae49a16810"></a><code>kEpilogueElementsPerAccess 应等于 1；在这道边界取 1 通过，取 2 拒绝。</code> | <code>kEpilogueElementsPerAccess == 1</code> |
| <a id="decision-c9756405cd33"></a><code>固定旧模板要求这个条件在实例化时为真，读源形状、类型和该处作用域来判断。</code> | <code>OutputTileIterator::kElementsPerAccess</code> |
| <a id="decision-64fe5e159d17"></a><code>按具体模板类型比较。数值位宽相同或布局元素个数相同，仍可能是不同类型；保留否定和候选分支。</code> | <code>(platform::is_same&lt;result_type, int32_t&gt;::value &#124;&#124; platform::is_same&lt;result_type, int8_t&gt;::value &#124;&#124; platform::is_same&lt;result_type, cutlass::int4b_t&gt;::value)</code> <br> <code>platform::is_same&lt;TensorCoord, MatrixCoord&gt;::value</code> <br> <code>platform::is_same&lt;cutlass::gemm::GemmShape&lt;8, 8, 〈x〉&gt;, Shape&gt;::value；x 取 128、32</code> <br> <code>platform::is_same&lt;cutlass::half_t, ElementC&gt;::value &#124;&#124; platform::is_same&lt;float, ElementC&gt;::value</code> |
| <a id="decision-43aae5cfe1c9"></a><code>按具体模板类型比较。数值位宽相同或布局元素个数相同，仍可能是不同类型；保留否定和候选分支。</code> | <code>platform::is_same&lt;cutlass::layout::RowMajor, Layout&gt;::value &#124;&#124; platform::is_same&lt;cutlass::layout::ColumnMajor, Layout&gt;::value</code> |
| <a id="decision-a072e49b97e8"></a><code>按列出的各轴逐一计算余数。能铺满前一轴仍可能在另一轴留尾，须以完整合取/析取决定是否拒绝。</code> | <code>!((Shape::kContiguous * Shape::kStrided) % (kThreads * kElementsPerAccess))</code> <br> <code>!(FragmentC::kElements % kElementsPerAccess)</code> <br> <code>!(OutputTileIterator::Fragment::kElements % OutputTileIterator::kElementsPerAccess)</code> <br> <code>!(Shape::kContiguous % kElementsPerAccess)</code> <br> <code>!(ThreadMap::kElementsPerAccess % AccessType::kElements)</code> <br> <code>!(kElementCount % TransposeShape::kCount)</code> <br> <code>!(kElementsPerAccess % 4)</code> |
| <a id="decision-3ca16155d47b"></a><code>按列出的各轴逐一计算余数。能铺满前一轴仍可能在另一轴留尾，须以完整合取/析取决定是否拒绝。</code> | <code>(Shape::kContiguous % (Threads * ElementsPerAccess)) == 0</code> |
| <a id="decision-77c104a1168a"></a><code>按该固定嵌入头的原类型或模板形状解释，不继承新版类型选择。</code> | <code>Element = float</code> <br> <code>Element = half_t</code> <br> <code>Element = int8_t</code> <br> <code>ElementA = cutlass::half_t</code> <br> <code>ElementA = half_t</code> <br> <code>ElementA = int8_t</code> <br> <code>ElementA = uint8_t</code> |
| <a id="decision-c727f47019c2"></a><code>按该固定嵌入头的原类型或模板形状解释，不继承新版类型选择。</code> | <code>ElementAccumulator = float</code> <br> <code>ElementAccumulator = half_t</code> <br> <code>ElementAccumulator = int32_t</code> <br> <code>ElementB = cutlass::half_t</code> <br> <code>ElementB = half_t</code> <br> <code>ElementB = int8_t</code> <br> <code>ElementB = uint8_t</code> |
| <a id="decision-3df07acad1a9"></a><code>按该固定嵌入头的原类型或模板形状解释，不继承新版类型选择。</code> | <code>ElementC = float</code> <br> <code>ElementC = half_t</code> <br> <code>ElementC = int32_t</code> <br> <code>ElementCompute = float</code> |
| <a id="decision-8e2135aa2ef4"></a><code>按该类型/索引/计数之间的实际比较判断。边界的等号和原操作数次序均参与结果。</code> | <code>FragmentC::kElements == 2 * MmaIterations::kCount * Policy::Operator::FragmentC::kElements</code> <br> <code>FragmentCD::kElements == FragmentAccumulator::kElements</code> <br> <code>kAccessWidth * kElementsPerAccess &lt;= Shape::kColumn</code> |

固定源码示例。[mma__sm75_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/mma__sm75_8h_source.html#L101-L101) · [pitch__linear__thread__map_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/pitch__linear__thread__map_8h_source.html#L101-L101)

### 参考值与误差

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-21ab0e27d86d"></a><code>按该类型/索引/计数之间的实际比较判断。边界的等号和原操作数次序均参与结果。</code> | <code>kPredicateStart + kPredicatesPerByte &lt;= 8</code> |

固定源码示例。[predicate__vector_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/predicate__vector_8h_source.html#L101-L101)

### 生产者、消费者与完成

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-dbe0774cec92"></a><code>ThreadMap::Iterations::kCluster 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>ThreadMap::Iterations::kCluster &gt; 0</code> |
| <a id="decision-1da4d8dda501"></a><code>以该实例的真实 stage 数代入边界。主循环、变换或 epilogue 的 stage 可彼此独立；缺其中一项不能由另一条流水的深度补足。</code> | <code>(Base::kStages==1)</code> <br> <code>(Base::kStages==2)</code> |

固定源码示例。[epilogue_2threadblock_2predicated__tile__iterator_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/epilogue_2threadblock_2predicated__tile__iterator_8h_source.html#L101-L101) · [mma__pipelined_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/mma__pipelined_8h_source.html#L101-L101)

### 返回值、状态与作用域

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-ee12dc66b76b"></a><code>PartitionsK 应等于 1；在这道边界取 1 通过，取 2 拒绝。</code> | <code>PartitionsK == 1</code> |
| <a id="decision-2f5c88cd1764"></a><code>kIterationsColumn 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>kIterationsColumn &gt; 0</code> |
| <a id="decision-8272eb23f49f"></a><code>kIterationsRow 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>kIterationsRow &gt; 0</code> |
| <a id="decision-43219694f70c"></a><code>kOpDelta 应等于 1；在这道边界取 1 通过，取 2 拒绝。</code> | <code>kOpDelta == 1</code> |
| <a id="decision-01d37d67284e"></a><code>kPredicateWordCount 应至多为 4；在这道边界取 4 通过，取 5 拒绝。</code> | <code>kPredicateWordCount &lt;= 4</code> |
| <a id="decision-f146267aacf9"></a><code>kPredicatesPerByte 应至多为 8；在这道边界取 8 通过，取 9 拒绝。</code> | <code>kPredicatesPerByte &lt;= 8</code> |
| <a id="decision-c7cae6904047"></a><code>从global读入结果。类型 s32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ld.global.cg.s32</code> |
| <a id="decision-b26ef3743bad"></a><code>写入global存储。类型 s32。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>st.global.cg.s32</code> |
| <a id="decision-35dea45b2ea4"></a><code>列举允许的替代项。至少一项为真才通过；把全部候选都排除会在此断言拒绝。</code> | <code>kOperand == Operand::kA &#124;&#124; kOperand == Operand::kB</code> <br> <code>kOperand == Operand::kA &#124;&#124; kOperand== Operand::kB</code> |
| <a id="decision-a485457b8195"></a><code>固定旧模板要求这个条件在实例化时为真，读源形状、类型和该处作用域来判断。</code> | <code>Iterations::kCount</code> <br> <code>false</code> |
| <a id="decision-58c39e55f0ea"></a><code>按 selector 取/重排两个 32-bit 源中的字节；无专用模式时每个目的字节取一个 4-bit 选择字段。 本模板的 selector=0x0040。</code> | <code>prmt.b32</code> |
| <a id="decision-e8c8bc3ebab3"></a><code>按列出的各轴逐一计算余数。能铺满前一轴仍可能在另一轴留尾，须以完整合取/析取决定是否拒绝。</code> | <code>!(N % 4)</code> <br> <code>!(N % 8)</code> <br> <code>(Dividend % Divisor == 0)</code> |
| <a id="decision-1ee27a28a8b7"></a><code>按列出的源与目的格式转换，保留舍入、饱和或打包修饰。目的类型在源类型之前。</code> | <code>cvt.pack.sat.s4.s32.b32</code> <br> <code>cvt.pack.sat.s8.s32.b32</code> |
| <a id="decision-4de7c3e5e04a"></a><code>按该类型/索引/计数之间的实际比较判断。边界的等号和原操作数次序均参与结果。</code> | <code>kOperand == Operand::kA</code> <br> <code>kOperand == Operand::kB</code> |

固定源码示例。[mma__tensor__op__tile__iterator_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/mma__tensor__op__tile__iterator_8h_source.html#L101-L101) · [numeric__conversion_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/numeric__conversion_8h_source.html#L101-L101)

### 存储空间、地址与对齐

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-68b0c744fb2b"></a><code>kSharedMemAlignment 应等于 8；在这道边界取 8 通过，取 9 拒绝。</code> | <code>kSharedMemAlignment == 8</code> |
| <a id="decision-c3b73e76ef40"></a><code>warp 协作从shared读入矩阵寄存器片段。类型 b16。修饰符影响可见性、完成/缓存或空间范围，不能仅用相同字节数互换。</code> | <code>ldmatrix.sync.aligned.x1.m8n8.shared.b16</code> <br> <code>ldmatrix.sync.aligned.x1.trans.m8n8.shared.b16</code> <br> <code>ldmatrix.sync.aligned.x2.m8n8.shared.b16</code> <br> <code>ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16</code> <br> <code>ldmatrix.sync.aligned.x4.m8n8.shared.b16</code> <br> <code>ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16</code> |
| <a id="decision-896b46a4831f"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×8，A/B 布局 row/col，依源形式列出的类型序列 f16/f16/f16/f16。</code> | <code>mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16</code> |
| <a id="decision-60f51eaf247e"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 16×8×8，A/B 布局 row/col，依源形式列出的类型序列 f32/f16/f16/f32。</code> | <code>mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32</code> |
| <a id="decision-f0c447293389"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/s8/s32。</code> | <code>mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32</code> |
| <a id="decision-10cac221dc45"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/s8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32</code> |
| <a id="decision-214f53759c05"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/s8/u8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.u8.s32</code> |
| <a id="decision-4a33dd4ea55b"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/s8/s32。</code> | <code>mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32</code> |
| <a id="decision-a00f8d0d292d"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/s8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.s8.s32</code> |
| <a id="decision-eab646531ec3"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/u8/s32。</code> | <code>mma.sync.aligned.m8n8k16.row.col.s32.u8.u8.s32</code> |
| <a id="decision-9858717c5137"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s32/u8/u8/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k16.row.col.satfinite.s32.u8.u8.s32</code> |
| <a id="decision-0afe101f55e2"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×16，A/B 布局 row/col，依源形式列出的类型序列 s8/u8。</code> | <code>mma.sync.aligned.m8n8k16.row.col.s8.u8</code> |
| <a id="decision-dda40fc31111"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/s4/s32。</code> | <code>mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32</code> |
| <a id="decision-1d5341c22e7f"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/s4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.s4.s32</code> |
| <a id="decision-de3aef231033"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/s4/u4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k32.row.col.satfinite.s32.s4.u4.s32</code> |
| <a id="decision-9b3d6504016d"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/s4/s32。</code> | <code>mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32</code> |
| <a id="decision-93c972cbceaa"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/s4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k32.row.col.satfinite.s32.u4.s4.s32</code> |
| <a id="decision-5abf8547c886"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/u4/s32。</code> | <code>mma.sync.aligned.m8n8k32.row.col.s32.u4.u4.s32</code> |
| <a id="decision-298b8144d4ac"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×32，A/B 布局 row/col，依源形式列出的类型序列 s32/u4/u4/s32，含 satfinite 模式。</code> | <code>mma.sync.aligned.m8n8k32.row.col.satfinite.s32.u4.u4.s32</code> |
| <a id="decision-e855964b4d64"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×4，A/B 布局 col/col，依源形式列出的类型序列 f16/f16/f16/f16。</code> | <code>mma.sync.aligned.m8n8k4.col.col.f16.f16.f16.f16</code> |
| <a id="decision-2043150ab246"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×4，A/B 布局 col/col，依源形式列出的类型序列 f32/f16/f16/f32。</code> | <code>mma.sync.aligned.m8n8k4.col.col.f32.f16.f16.f32</code> |
| <a id="decision-39affadd6336"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×4，A/B 布局 col/row，依源形式列出的类型序列 f16/f16/f16/f16。</code> | <code>mma.sync.aligned.m8n8k4.col.row.f16.f16.f16.f16</code> |
| <a id="decision-39a724e70f73"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×4，A/B 布局 col/row，依源形式列出的类型序列 f32/f16/f16/f32。</code> | <code>mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32</code> |
| <a id="decision-d168b2d2bc62"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×4，A/B 布局 row/col，依源形式列出的类型序列 f16/f16/f16/f16。</code> | <code>mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16</code> |
| <a id="decision-9e9db5acff15"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×4，A/B 布局 row/col，依源形式列出的类型序列 f32/f16/f16/f32。</code> | <code>mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32</code> |
| <a id="decision-4746e9803632"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×4，A/B 布局 row/row，依源形式列出的类型序列 f16/f16/f16/f16。</code> | <code>mma.sync.aligned.m8n8k4.row.row.f16.f16.f16.f16</code> |
| <a id="decision-4c129e944268"></a><code>warp 级同步 MMA。指令逻辑 M×N×K 为 8×8×4，A/B 布局 row/row，依源形式列出的类型序列 f32/f16/f16/f32。</code> | <code>mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32</code> |
| <a id="decision-98b9ded67428"></a><code>按列出的各轴逐一计算余数。能铺满前一轴仍可能在另一轴留尾，须以完整合取/析取决定是否拒绝。</code> | <code>!(sizeof_bits&lt;Storage&gt;::value % sizeof_bits&lt;Element&gt;::value)</code> |
| <a id="decision-479d10d06016"></a><code>按字节 sizeof 或按 bit 的 sizeof_bits 分开计算，并按表达式中的乘除换算；子字节逻辑元素与其宿主存储容器须区分。</code> | <code>kAlignmentA == 128 / sizeof_bits&lt;ElementA&gt;::value</code> <br> <code>kAlignmentB ==128 / sizeof_bits&lt;ElementB&gt;::value</code> <br> <code>sizeof_bits&lt;Element&gt;::value &lt;= sizeof_bits&lt;Storage&gt;::value</code> <br> <code>sizeof_bits&lt;Element_&gt;::value * ThreadMap::kElementsPerAccess == kAccessSizeInBits</code> <br> <code>sizeof_bits&lt;T&gt;::value * N &gt;= 8</code> |
| <a id="decision-97c3cd680082"></a><code>按该固定嵌入头的原类型或模板形状解释，不继承新版类型选择。</code> | <code>SmemLayoutA = layout::ColumnMajor</code> <br> <code>SmemLayoutB = layout::RowMajor</code> |
| <a id="decision-646334f411eb"></a><code>按该旧入口给出的 grid、block、动态 shared 与 stream 顺序恢复发射配置；没有设备实跑证明。</code> | <code>kernel=Kernel; launch operands=grid, block, 0, stream</code> <br> <code>kernel=Kernel; launch operands=grid, block, smem_size, stream</code> <br> <code>kernel=batched_reduction_kernel; launch operands=grid, block, 0, stream</code> <br> <code>kernel=cutlass::Kernel; launch operands=grid, block, smem_size, stream</code> <br> <code>kernel=kernel::〈x〉; launch operands=grid, block；x 取 BlockCompareEqual、BlockCompareRelativelyEqual、BlockForEach、TensorDiagonalForEach、TensorForEach</code> |
| <a id="decision-49788f6d5044"></a><code>按该类型/索引/计数之间的实际比较判断。边界的等号和原操作数次序均参与结果。</code> | <code>SharedLoadIterator::Fragment::kElements == OutputTileIterator::Fragment::kElements</code> |

固定源码示例。[mma__sm75_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/mma__sm75_8h_source.html#L101-L101) · [mma__sm70_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/mma__sm70_8h_source.html#L101-L101)

### 坐标、布局与分块

| 操作与效果 | 有此效果的指令形式 |
|---|---|
| <a id="decision-25f0baaa3e0a"></a><code>Layout::kRank 应等于 2；在这道边界取 2 通过，取 3 拒绝。</code> | <code>Layout::kRank == 2</code> |
| <a id="decision-1fabf2accfa9"></a><code>Policy::WarpShape::kColumn 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>Policy::WarpShape::kColumn &gt; 0</code> |
| <a id="decision-934e535a01e9"></a><code>Policy::WarpShape::kRow 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>Policy::WarpShape::kRow &gt; 0</code> |
| <a id="decision-5f98d14ea4e4"></a><code>Shape::kColumn 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>Shape::kColumn &gt; 0</code> |
| <a id="decision-ed27b310e0e7"></a><code>Shape::kRow 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>Shape::kRow &gt; 0</code> |
| <a id="decision-ad00e4378f17"></a><code>ThreadMap::Iterations::kColumn 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>ThreadMap::Iterations::kColumn &gt; 0</code> |
| <a id="decision-179623896458"></a><code>ThreadMap::Iterations::kGroup 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>ThreadMap::Iterations::kGroup &gt; 0</code> |
| <a id="decision-269cb7c17ce7"></a><code>ThreadMap::Iterations::kRow 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>ThreadMap::Iterations::kRow &gt; 0</code> |
| <a id="decision-e06c52cdaaba"></a><code>kRank 应大于 0；在这道边界取 1 通过，取 0 拒绝。</code> | <code>kRank &gt; 0</code> |
| <a id="decision-00a4b8216a0e"></a><code>kThreads 须是 32 的倍数。64 通过整除检查，65 会拒绝。</code> | <code>kThreads % 32 == 0</code> |
| <a id="decision-43af7022b92e"></a><code>warp 级同步 MMA。。</code> | <code>mma.h</code> |
| <a id="decision-a4cad9ab06a0"></a><code>列举允许的替代项。至少一项为真才通过；把全部候选都排除会在此断言拒绝。</code> | <code>((ThreadShape::kK == 1) &#124;&#124; (ThreadShape::kK == 2) &#124;&#124; (ThreadShape::kK == 4) &#124;&#124; (ThreadShape::kK == 8) &#124;&#124; (ThreadShape::kK == 16) &#124;&#124; (ThreadShape::kK == 32) )</code> <br> <code>AdvanceRank == 0 &#124;&#124; AdvanceRank == 1</code> <br> <code>kAdvanceRank == 0 &#124;&#124; kAdvanceRank == 1</code> |
| <a id="decision-087609c50dbc"></a><code>按列出的各轴逐一计算余数。能铺满前一轴仍可能在另一轴留尾，须以完整合取/析取决定是否拒绝。</code> | <code>!((Shape::kContiguous * Shape::kStrided) % (kThreads * ThreadAccessShape::kCount))</code> <br> <code>!(Shape::kColumn % Policy::WarpShape::kColumn)</code> <br> <code>!(Shape::kContiguous % InstructionShape::kContiguous)</code> <br> <code>!(Shape::kContiguous % ThreadAccessShape::kContiguous)</code> <br> <code>!(Shape::kContiguous % kLdsmOpOuter)</code> <br> <code>!(Shape::kK % 2)</code> <br> <code>!(Shape::kM % 2)</code> |
| <a id="decision-3d55dbfdab37"></a><code>按列出的各轴逐一计算余数。能铺满前一轴仍可能在另一轴留尾，须以完整合取/析取决定是否拒绝。</code> | <code>!(Shape::kM % InterleavedTileShape::kM) &amp;&amp; !(Shape::kN % InterleavedTileShape::kN)</code> <br> <code>!(Shape::kM % Policy::Operator::Shape::kM) &amp;&amp; !(Shape::kN % Policy::Operator::Shape::kN)</code> <br> <code>!(Shape::kM % WarpShape::kM) &amp;&amp; !(Shape::kN % WarpShape::kN)</code> <br> <code>!(Shape::kN % 2)</code> <br> <code>!(Shape::kRow % InstructionShape::kM) &amp;&amp; !(Shape::kColumn % InstructionShape::kN)</code> <br> <code>!(Shape::kRow % InterleavedTile::kRow) &amp;&amp; !(Shape::kColumn % InterleavedTile::kColumn)</code> <br> <code>!(Shape::kRow % Policy::WarpShape::kRow)</code> |
| <a id="decision-cde27314a659"></a><code>按列出的各轴逐一计算余数。能铺满前一轴仍可能在另一轴留尾，须以完整合取/析取决定是否拒绝。</code> | <code>!(Shape::kStrided % kLdsmOpInner)</code> <br> <code>!(ThreadAccessShape::kContiguous % 4)</code> <br> <code>!(ThreadShape::kColumn % Policy::LaneMmaShape::kN)</code> <br> <code>!(ThreadShape::kColumn % Policy::LaneMmaShape::kN) &amp;&amp; !(ThreadShape::kRow % Policy::LaneMmaShape::kK)</code> <br> <code>!(ThreadShape::kRow % Policy::LaneMmaShape::kM)</code> <br> <code>!(ThreadShape::kRow % Policy::LaneMmaShape::kM) &amp;&amp; !(ThreadShape::kColumn % Policy::LaneMmaShape::kK)</code> <br> <code>!(ThreadblockShape::kM % WarpShape::kM) &amp;&amp; !(ThreadblockShape::kM % WarpShape::kM)</code> |
| <a id="decision-279157d81ea3"></a><code>按列出的各轴逐一计算余数。能铺满前一轴仍可能在另一轴留尾，须以完整合取/析取决定是否拒绝。</code> | <code>!(WarpShape::kM % MmaSimtPolicy::WarpShape::kRow)</code> <br> <code>!(WarpShape::kM % WarpNumThreadsM) &amp;&amp; !(WarpShape::kN % WarpNumThreadsN)</code> <br> <code>!(WarpShape::kN % MmaSimtPolicy::WarpShape::kColumn)</code> <br> <code>(!(Shape::kRow % Policy::WarpShape::kRow)) &amp;&amp; (!(Shape::kColumn % Policy::WarpShape::kColumn))</code> <br> <code>(!(ThreadShape::kRow % Policy::LaneMmaShape::kM)) &amp;&amp; (!(ThreadShape::kColumn % Policy::LaneMmaShape::kN))</code> <br> <code>(Shape::kStrided % Threads == 0)</code> |
| <a id="decision-b7b2122c5c56"></a><code>按列出的各轴逐一计算余数。能铺满前一轴仍可能在另一轴留尾，须以完整合取/析取决定是否拒绝。</code> | <code>(Threads &lt; ShapeVec::kContiguous &amp;&amp; !(ShapeVec::kContiguous % kThreads)) &#124;&#124; (!(kThreads % ShapeVec::kContiguous) &amp;&amp; !(ShapeVec::kStrided % (kThreads / ShapeVec::kContiguous)))</code> <br> <code>OutputTile::kW % SubTile::kW == 0</code> <br> <code>Shape::kK % ThreadShape::kK == 0</code> <br> <code>SubTile::kW % ThreadShape::kW == 0</code> |
| <a id="decision-ee34d603fa85"></a><code>按该固定嵌入头的原类型或模板形状解释，不继承新版类型选择。</code> | <code>GemmShape = gemm::GemmShape&lt;1,1,2&gt;</code> <br> <code>InstructionShape = GemmShape&lt;1, 1, 1&gt;</code> <br> <code>InstructionShape = GemmShape&lt;1, 1, 4&gt;</code> <br> <code>InstructionShape = GemmShape&lt;16, 16, 4&gt;</code> <br> <code>InstructionShape = GemmShape&lt;16, 8, 8&gt;</code> <br> <code>InstructionShape = GemmShape&lt;8, 8, 16&gt;</code> <br> <code>InstructionShape = GemmShape&lt;8, 8, 32&gt;</code> |
| <a id="decision-2803fb1f3811"></a><code>按该固定嵌入头的原类型或模板形状解释，不继承新版类型选择。</code> | <code>InterleavedTileShape = GemmShape&lt;32, 32, 4&gt;</code> <br> <code>InterleavedTileShape = gemm::GemmShape&lt;32, 32, 4&gt;</code> <br> <code>Layout = cutlass::layout::ColumnMajor</code> <br> <code>Layout = cutlass::layout::RowMajor</code> <br> <code>Layout = layout::ColumnMajor</code> <br> <code>Layout = layout::RowMajor</code> <br> <code>LayoutA = layout::ColumnMajor</code> |
| <a id="decision-241395edd18a"></a><code>按该固定嵌入头的原类型或模板形状解释，不继承新版类型选择。</code> | <code>LayoutA = layout::RowMajor</code> <br> <code>LayoutB = layout::ColumnMajor</code> <br> <code>LayoutB = layout::RowMajor</code> <br> <code>LayoutC = layout::ColumnMajor</code> <br> <code>LayoutC = layout::RowMajor</code> <br> <code>Shape = gemm::GemmShape&lt;1, 1, 1&gt;</code> <br> <code>Shape = gemm::GemmShape&lt;1, 1, 2&gt;</code> |
| <a id="decision-1d81f476f595"></a><code>按该固定嵌入头的原类型或模板形状解释，不继承新版类型选择。</code> | <code>Shape = gemm::GemmShape&lt;1, 1, 4&gt;</code> <br> <code>Shape = gemm::GemmShape&lt;1, 2, 1&gt;</code> <br> <code>Shape = gemm::GemmShape&lt;16, 16, 4&gt;</code> <br> <code>Shape = gemm::GemmShape&lt;16, 8, 8&gt;</code> <br> <code>Shape = gemm::GemmShape&lt;2, 1, 1&gt;</code> <br> <code>Shape = gemm::GemmShape&lt;2, 2, 1&gt;</code> <br> <code>Shape = gemm::GemmShape&lt;8, 8, 16&gt;</code> |
| <a id="decision-11ca5c8b8d67"></a><code>按该固定嵌入头的原类型或模板形状解释，不继承新版类型选择。</code> | <code>Shape = gemm::GemmShape&lt;8, 8, 4&gt;</code> <br> <code>Shape = gemm::GemmShape&lt;8,8,128&gt;</code> <br> <code>Shape = gemm::GemmShape&lt;8,8,16&gt;</code> <br> <code>Shape = gemm::GemmShape&lt;8,8,32&gt;</code> <br> <code>ThreadblockShape = GemmShape&lt;128, 128, 32&gt;</code> <br> <code>ThreadblockShape = GemmShape&lt;128, 128, 8&gt;</code> <br> <code>ThreadblockShape = GemmShape&lt;128, 256, 128&gt;</code> |
| <a id="decision-c0f93a32cd8b"></a><code>按该固定嵌入头的原类型或模板形状解释，不继承新版类型选择。</code> | <code>ThreadblockShape = GemmShape&lt;128, 256, 32&gt;</code> <br> <code>ThreadblockShape = GemmShape&lt;128, 256, 64&gt;</code> <br> <code>WarpShape = GemmShape&lt;32, 64, 32&gt;</code> <br> <code>WarpShape = GemmShape&lt;32, 64, 8&gt;</code> <br> <code>WarpShape = GemmShape&lt;64, 64, 128&gt;</code> <br> <code>WarpShape = GemmShape&lt;64, 64, 32&gt;</code> <br> <code>WarpShape = GemmShape&lt;64, 64, 64&gt;</code> |
| <a id="decision-db2c07c1e2e7"></a><code>按该类型/索引/计数之间的实际比较判断。边界的等号和原操作数次序均参与结果。</code> | <code>(Shape::kM == 1)</code> <br> <code>(ThreadShape::kM == 1)</code> <br> <code>ReductionSize * ThreadShape::kW &lt;= maxInReg</code> <br> <code>Shape::kColumn / Policy::WarpShape::kColumn &gt; 0</code> <br> <code>Shape::kRow / Policy::WarpShape::kRow &gt; 0</code> <br> <code>ThreadShape::kW &lt;= maxOutReg</code> |
| <a id="decision-239999758dd3"></a><code>核指定层的 rank。合并两个 mode 或改变单个嵌套轴，会让元素总数不变而 rank 检查变化。</code> | <code>LayoutA::kRank == 2 &amp;&amp; LayoutB::kRank == 2 &amp;&amp; LayoutC::kRank == 2</code> <br> <code>TensorRefCollectionA::kRank == 2 &amp;&amp; TensorRefCollectionB::kRank == 2 &amp;&amp; TensorRefCollectionC::kRank == 2</code> |

固定源码示例。[default__gemm__configuration_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/default__gemm__configuration_8h_source.html#L101-L101) · [mma__simt__tile__iterator_8h_source.html L101-L101](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/docs/mma__simt__tile__iterator_8h_source.html#L101-L101)
