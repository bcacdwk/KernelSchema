# 从 CUTLASS 手册找到可检验的实现决定

同一手册在多个父工程中可能有不同修订。以下问题按其真实含义共用答案；出处保留不同的原文对象。工具配置、静态布局、实现选择与实机运行分别解释。

[CuTe 与 CUDA 编程](layout-and-pipelines.md) · [GPU Wiki](../../README.md#by-problem)

<a id="manual-02-layout-algebra"></a>

### coalesce 后能否保持同一线性访问次序

把 shape=(2,3)、stride=(1,2) 的每个线性坐标映成 0…5；可将相容的相邻模式并成一个长度 6 的模式。composition 则将前一映射的输出作为后一映射输入，divide 与 product 还会改变 tile 层级。 [e8ecfad7 原章 L17–20](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/02_layout_algebra.md?plain=1#L17-L20) · [df18f5e4 原章 L17–20](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/cute/02_layout_algebra.md?plain=1#L17-L20)

<a id="manual-03-tensor"></a>

### 复制 Tensor 对象会不会移动底层数据

Tensor 由 engine 与 layout 配对。非 owning 指针视图复制的是视图状态；指向同一地址的两份视图仍能读到同一数据。要生成独立值需与目标空间匹配的 copy。owning engine 有自己的静态存储。 [e8ecfad7 原章 L6–9](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/03_tensor.md?plain=1#L6-L9) · [df18f5e4 原章 L6–9](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/cute/03_tensor.md?plain=1#L6-L9)

<a id="manual-04-algorithms"></a>

### 相同数组大小能否直接套一个 copy 或 MMA

先用同一 atom/tiled operation 的线程和值布局分片，再按源、目的、数据位宽与各自 mode 核对应关系。若生产者先写 shared、另一 warp 再消费，应使用适合该实现的可见性与完成协议。 [e8ecfad7 原章 L11–14](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/04_algorithms.md?plain=1#L11-L14) · [df18f5e4 原章 L11–14](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/cute/04_algorithms.md?plain=1#L11-L14)

<a id="manual-0t-mma-atom"></a>

### 每个线程的 MMA fragment 从哪里来

atom 有硬件运算形状和 A/B/C 的线程—值映射，tiled MMA 才将其扩成更大的线程/值 tile。一个 m16n8k16 的形状不是某线程独占 16×8 个输出。 [e8ecfad7 原章 L44–47](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/0t_mma_atom.md?plain=1#L44-L47) · [df18f5e4 原章 L44–47](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/cute/0t_mma_atom.md?plain=1#L44-L47)

<a id="manual-0y-predication"></a>

### 边缘 tile 中哪些 lane 可以写回

对 identity tensor 做和真实数据完全相同的 tile、partition、slice，逐个用所得原问题坐标与实际边界比较。M=129、M tile=128 时，第二个完整逻辑 tile 只有原行 128 在界内。 [e8ecfad7 原章 L23–26](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/0y_predication.md?plain=1#L23-L26) · [df18f5e4 原章 L47–50](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/media/docs/cute/0y_predication.md?plain=1#L47-L50)

<a id="manual-building-in-windows-with-visual-studio"></a>

### 配置 Visual Studio 是否已经选定设备代码

生成器、工具集、host 编译器与 CUDA 目标分开。成功生成工程只证明 host 构建配置已被接受；目标内核还需按选中的架构实际编译。 [e8ecfad7 原章 L2–5](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/build/building_in_windows_with_visual_studio.md?plain=1#L2-L5) · [f3fde583 原章 L2–5](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/build/building_in_windows_with_visual_studio.md?plain=1#L2-L5)

<a id="manual-building-with-clang-as-host-compiler"></a>

### Clang 当 host compiler 对 device 架构有什么影响

host 编译器负责 CUDA 代码的主机部分，device 目标按 NVCC/CMake 架构参数另外决定。能编译宿主头与能生成所需 cubin 的证据不同。 [e8ecfad7 原章 L3–6](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/build/building_with_clang_as_host_compiler.md?plain=1#L3-L6) · [f3fde583 原章 L3–6](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/build/building_with_clang_as_host_compiler.md?plain=1#L3-L6)

<a id="manual-code-organization"></a>

### 库头、参考工具和测试目录应分别用来判断什么

核心 include 提供模板实现；tools/util 包含参考计算和宿主辅助；examples 和 test 提供具体输入/调用。要核算法正确性，看被选的 reference 和实际结果，不能由目录名断定已执行。 [e8ecfad7 原章 L11–14](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/code_organization.md?plain=1#L11-L14) · [f3fde583 原章 L11–14](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/code_organization.md?plain=1#L11-L14)

<a id="manual-cutlass-3x-design"></a>

### 3.x GEMM 要在哪一层改写回而不动 MMA

atom 与 tiled operation 给分片运算；collective mainloop 与 epilogue 在 kernel 层组成算法，device adapter 给调用接口。改变输出 dtype 或添加 bias 时核实际 epilogue 和 D buffer，改 A 的共享布局时核 mainloop。 [e8ecfad7 原章 L83–86](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cutlass_3x_design.md?plain=1#L83-L86) · [f3fde583 原章 L83–86](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/cutlass_3x_design.md?plain=1#L83-L86)

<a id="manual-dependent-kernel-launch"></a>

### PDL 提前启动后，消费者可在等待前读取哪些数据

主 kernel 表示依赖可释放，次 kernel 对依赖数据的消费受等待操作约束。启动许可与数据可读点分别判断。FlashInfer 的 LayerNorm 和 GQA 的具体触发相对于 store 的顺序在各自固定实现不同。 [e8ecfad7 原章 L14–17](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/dependent_kernel_launch.md?plain=1#L14-L17) · [f3fde583 原章 L14–17](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/dependent_kernel_launch.md?plain=1#L14-L17)

<a id="manual-efficient-gemm"></a>

### tile 大小、流水深度和尾波为什么必须分开看

CTA、warp、instruction 的 tile 位于不同层级；K 循环可让下一 tile 的搬运与当前 MMA 重叠。加大 tile 或 stage 的资源代价可能降低驻留数量，小问题的尾波也可能主导总时间。 [e8ecfad7 原章 L15–18](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/efficient_gemm.md?plain=1#L15-L18) · [f3fde583 原章 L15–18](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/efficient_gemm.md?plain=1#L15-L18)

<a id="manual-fundamental-types"></a>

### packed 子字节元素的 C++ 指针加一会跨多少逻辑值

逻辑元素位宽与 C++ storage/array 元素粒度分开。两个 4-bit 值可占一个字节，从低/高 nibble 换位并不会等于把字节指针增一；取元素应按该版 subbyte reference 和布局。 [e8ecfad7 原章 L80–83](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/fundamental_types.md?plain=1#L80-L83) · [f3fde583 原章 L80–83](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/fundamental_types.md?plain=1#L80-L83)

<a id="manual-gemm-api"></a>

### 2.x device GEMM 的 A/B 布局和 epilogue 怎样传递

按正式模板的 A、B、C 元素/布局、accumulator、架构、CTA/warp/instruction tile 依次核，再看 epilogue 和实际调用的 alpha、beta。C 的布局不会自动决定 A/B 的访存。 [e8ecfad7 原章 L5–8](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/gemm_api.md?plain=1#L5-L8) · [f3fde583 原章 L5–8](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/gemm_api.md?plain=1#L5-L8)

<a id="manual-grouped-scheduler"></a>

### 持久 grouped GEMM 如何把全局 tile 归给有不同工作量的问题

按每组实际 tile 数做前缀。三组有 2、0、3 个 tile 时，编号 2 属第三组的局部 0。设备端查找与 host 预计算的成本依原问题列表和计算/传输边界。 [e8ecfad7 原章 L4–7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/grouped_scheduler.md?plain=1#L4-L7) · [f3fde583 原章 L4–7](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/grouped_scheduler.md?plain=1#L4-L7)

<a id="manual-heuristics"></a>

### 某候选被启发式推荐就一定更快吗

形状、数据类型、布局和目标架构作为筛选输入；候选还须可编译、可运行及按相同工作量与计时窗比较。启发式顺序不提供目标设备的独立性能数据。 [e8ecfad7 原章 L5–8](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/heuristics.md?plain=1#L5-L8)

<a id="manual-ide-setup"></a>

### IDE 索引或代码补全可否证明模板在目标卡可执行

索引/工程配置帮助定位声明；选中的 include、宏和 device target 要在实际翻译单元查。验证正确性与性能还需真正执行。 [e8ecfad7 原章 L40–43](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/ide_setup.md?plain=1#L40-L43)

<a id="manual-layout"></a>

### ld、逻辑坐标和实际地址怎样区分

对 row-major，有效偏移为 row×ld+column；column-major 相反。shape 2×3 的两张视图若 ld 不同，逻辑元素数相同但末元素地址可不同。 [e8ecfad7 原章 L3–6](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/layout.md?plain=1#L3-L6) · [f3fde583 原章 L3–6](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/layout.md?plain=1#L3-L6)

<a id="manual-pipeline"></a>

### ring 的 index 回到 0 是不是就能重用共享区

流水 state 还包含 phase。idx 环回后要匹配这一轮的 full/empty barrier 与生产/消费参与者；上一轮同一 idx 的完成不能替代本轮条件。 [e8ecfad7 原章 L61–64](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/pipeline.md?plain=1#L61-L64)

<a id="manual-programming-guidelines"></a>

### host/device 修饰符和真实编译目标如何对照

CUTLASS_HOST_DEVICE 的接口可在两端形成编译实例；内部受 __CUDA_ARCH__ 和工具版本保护的分支仍依具体 device 编译目标。只运行 host 参考不产生该 device 实现的结果。 [e8ecfad7 原章 L26–29](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/programming_guidelines.md?plain=1#L26-L29) · [f3fde583 原章 L26–29](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/programming_guidelines.md?plain=1#L26-L29)

<a id="manual-quickstart"></a>

### 从构建示例到得到正确输出还缺哪一步

配置 include 和 CUDA target 后编译指定示例或 profiler，再按原输入运行并查看 reference 判定。只看到目标文件、help 或生成名称不能当作一次通过。 [e8ecfad7 原章 L24–27](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/quickstart.md?plain=1#L24-L27) · [f3fde583 原章 L24–27](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/quickstart.md?plain=1#L24-L27)

<a id="manual-terminology"></a>

### 标注 M、N、K 的形状时必须写明哪一层

一个 threadblock tile 可以包含多个 warp tile，每个 warp 又发多条 MMA。epilogue 处理已累加的输出。比较 m16n8k16 指令形状与 128×128×64 CTA tile 时，两者的参与者和计量粒度不同。 [e8ecfad7 原章 L18–21](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/terminology.md?plain=1#L18-L21) · [f3fde583 原章 L18–21](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/terminology.md?plain=1#L18-L21)

<a id="manual-tile-iterator-concept"></a>

### 访问粒度和 predication 有什么关系

iterator 的元素向量宽度、坐标步进和有效掩码共同决定一次访问。尾部只有部分元素在界内时，要检查此迭代器允许的掩码粒度和对齐，不能以完整 tile 大小替代实际范围。 [e8ecfad7 原章 L4–7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/tile_iterator_concept.md?plain=1#L4-L7) · [f3fde583 原章 L4–7](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/tile_iterator_concept.md?plain=1#L4-L7)

<a id="manual-utilities"></a>

### 参考计算、HostTensor 和正式计时应该怎样分开

tools/util 可以生成输入或保存 host/device tensor，用已知 reference 验输出。初始化、拷贝、参考和运行区间通常不同，报告 kernel-only 性能时核函数与实际计时边界。 [e8ecfad7 原章 L3–6](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/utilities.md?plain=1#L3-L6) · [f3fde583 原章 L3–6](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/utilities.md?plain=1#L3-L6)

<a id="r16-manual-source-conditions"></a>

### 如何从原章节的条件回到这份实现

先按原列名、单位和架构，再应用到真实输入。 [原作者限定、命令与支持数据](documented-constraints-and-use-cases.md)

<a id="r16-grounded-source-questions"></a>

### 原章与源码选择器还对应哪些具体类型、拒绝条件与 PTX

按物理语句读各自的结果。 [按原 Python 调用、实参和分支核接口](../cute-dsl/source-python-call-choices.md) · [由原声明核类型、形状和接口关联](../cute-cpp/source-type-and-layout-choices.md) · [由源码控制点判断编译门限、运行前提与实际返回](../cute-cpp/source-branch-and-validation-choices.md) · [区分文档、字符串与实际 PTX 形式](../ptx/source-ptx-and-assembly-forms.md)

<a id="old-condition-cdb0feb704e5"></a>

### Layout 与递归 IntTuple 分别描述什么？

Layout 的 shape/stride 都可以是递归整数元组，以坐标与 stride 的内积求索引。整数、单元素 tuple、多 mode 的嵌套要保留结构；同样 shape 可因 stride 有不同行列顺序。Int<N>、C<Value> 可参与静态传播，int/size_t 的值则从运行时来。CuTe C++ 与 DSL 共享概念，API 与支持要分版本核。

[教程原段 11–53](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L11-L53) · [固定实现中的 IntTuple](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/01_layout.md?plain=1#L41-L48)

<a id="old-condition-2965ae6ccca0"></a>

### 同一坐标 (1,1) 在 4×2 布局里会落哪？

列主 (1,4) 的偏移为 5，行主 (2,1) 为 3。LayoutLeft 由左至右算前缀积，LayoutRight 相反。对 (3,(2,3)):(3,(12,1))，自然坐标 (1,(1,2)) 对应偏移 17；域内序号 16 也可先分解成该坐标。idx2crd 与 crd2idx 要分别传相应 shape 与 stride，域内序号未必等于地址偏移。

[教程原段 57–100](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L57-L100) · [固定实现中的 LayoutLeft](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/01_layout.md?plain=1#L140-L147)

<a id="old-condition-787de0ceb837"></a>

### 哪些 adjacent modes 能 coalesce？

静态 unit extent 可去掉；若第二步长等于第一 extent×步长，可将两项相乘，否则保留。例 (2,(1,6)):(1,(6,2)) 变为 12:1。若给 profile，则分别在指明的 mode 内合并；保留对所有输入坐标的线性索引映射。

[教程原段 108–119](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L108-L119) · [固定实现中的 coalesce](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/02_layout_algebra.md?plain=1#L11-L18)

<a id="old-condition-2800fc070622"></a>

### composition 如何把 B 的 stride 变成 A 中的步长？

A∘B 在 c 处取 A(B(c))。旧例 A=(6,2):(8,2)，对 B 的 4:3 支路得到 (2,2):(24,2)，其序列为 0,24,2,26；3:1 支路给 (3,1):(8,2)，序列 0,8,16。多 mode 的逐次整除、取余调整 A 的 extent，能否表示为 layout 需核其可整除条件，不能交换 A/B。 在该分解里 (6,2)/2=(3,2)，(3,6,2,8)/72=(1,1,1,4)；以长度 3 或 16 做形状裁取，对应 (3,1) 与 (1,2,2,4)。

[教程原段 123–141](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L123-L141) · [固定实现中的 composition](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/02_layout_algebra.md?plain=1#L7-L14)

<a id="old-condition-ad5d4599b787"></a>

### complement、divide 与 product 如何区分？

对 4:1、目标长度 24，补布局 6:4；与原布局相加的坐标覆盖 0…23，两者在 0 有共同值，不能字面说值域不相交。logical_divide 用 tiler 与它的补布局生成 tile 内/外坐标，zipped_divide 把相应 mode 聚成两组。product 保留原单块并按新布局复制，blocked 与 raked 改变块与 lane 的交错次序。 若原布局为 4:2，以 24 为目标，补布局 (2,3):(1,8) 填各奇偶与 8 个元素之间的间隔。

[教程原段 146–194](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L146-L194) · [固定实现中的 complement](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/02_layout_algebra.md?plain=1#L336-L343)

<a id="old-condition-5d380b574d65"></a>

### 复制 tensor 视图与生成寄存器 tensor 有何区别？

tensor 存取是 engine(layout(coord))，迭代器或 gmem/smem/rmem 指针决定存储。给同一指针构造两个 view 仍可能别名。make_tensor_like 或 make_rmem_tensor_like 建线程局部值，copy/fill/clear/axpby 等操作在对应元素上产生实际读写；仅复制指针视图不复制数据。 axpby 的目标是 y←αx+βy，fill 写同一给定值，clear 写零。

[教程原段 203–360](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L203-L360) · [固定实现中的 make_tensor_like](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/03_tensor.md?plain=1#L159-L166)

<a id="old-condition-fc4517840a24"></a>

### MMA 与 Copy 的线程切片为什么不能混用？

MMA operation 是目标指令封装，traits 分别定义 D/A/B/C 类型、Shape_MNK、ThrID、各 (thread,value) 布局；atom 和 tiled MMA 再按 layout 展开。SM70_8x8x4 是该指令层的形状。对真实 threadIdx 的 get_slice 形成 partition_A/B/C。TiledCopy 有自己的 partition_S/D，首 mode 是该指令一次消耗的值；4×FP32=128 bit，还需地址/布局允许宽访存。 该 SM70 例的 D/C 为 FP32、A/B 为 FP16；8×8×4 是整个 MMA，而非每个 lane 的输出面积。

[教程原段 239–318](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L239-L318) · [固定实现中的 ThrID](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/0t_mma_atom.md?plain=1#L163-L170)

<a id="old-condition-1dda293bde54"></a>

### 同一个 gemm 名字怎样按 mode 改变运算？

向量 V 的 atom/FMA、长度 M 与 N 两向量的 outer product、含 K 的矩阵乘以及另有 V 子 mode 的 tile 都按操作和 rank 选择重载。copy 可在内存空间、静态连续性、对齐和谓词允许时向量化；copy_if 对无效元素不发相应写操作。总元素数相同不保证所选 atom 的线程、类型与布局相容。

[教程原段 334–354](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-cute-fundamentals.md?plain=1#L334-L354) · [固定实现中的 copy_if](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/cute/04_algorithms.md?plain=1#L127-L134)
