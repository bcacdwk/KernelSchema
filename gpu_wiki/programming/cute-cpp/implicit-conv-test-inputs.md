# 隐式 GEMM 卷积实际选择哪些迭代器、格式和验证条件

固定卷积 kernel 的 Fprop、Dgrad、Wgrad 角色取决于所选类和 iterator algorithm。对齐按模板元素个数读取，含 stride、dilation 或分组时还应核用例实际调用的 testbed；shape 用例是编译/运行输入的来源。 这里给出原代码的选取与核验条件，测试源码不构成一次目标设备成功记录。

[返回集合操作](../cute-cpp/selecting-a-collective.md#r16-unit-levels) · [GPU Wiki](../../README.md#by-problem)

<a id="old-condition-1862df45331b"></a>

### 隐式 GEMM 怎样避免物化 im2col？

2D 正向把输出像素展为 NPQ 行，归约 RSC，列为输出通道 K；3D 对应 NZPQ、TRSC、K。加载一块时才将 GEMM 坐标变回激活/滤波坐标并做越界谓词。显式矩阵为 NPQ×RSC，尺寸与步长、padding、输出空间共同决定，不能一律按原激活的 R×S 倍估算。仓库真实方向映射另见 selecting-a-collective 的卷积段。

[教程原段 3–78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-conv-implicit-gemm.md?plain=1#L3-L78) · [固定实现中的 NPQ](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/implicit_gemm_convolution.md?plain=1#L39-L46)

<a id="old-condition-863cf6f55d84"></a>

### 换成 wgrad 以后哪些 tensor 的 shape/stride 要一起换？

设 X 输入激活、W 滤波器、Y 正向输出形状。fprop A/B/C=X/W/Y，dgrad=Y/W/X，wgrad=Y/X/W；Y 槽在梯度路径持有 dY 数据。ConvProblemShape 同时携带各 extent/stride、lower/upper padding、遍历 stride、dilation、空间维数和 convolution/cross-correlation 模式，不能只换一个别名。

[教程原段 92–347](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-conv-implicit-gemm.md?plain=1#L92-L347) · [固定实现中的 kWgrad](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/conv/convnd_problem_shape.hpp#L350-L357)

<a id="old-condition-42376e6c42fa"></a>

### NHWC 的 128-bit 访问究竟要求什么？

NHWC 的 C 连续；宽读还需实际地址和 stride 对齐并有足够有效元素。教程的 128-bit alignment、C/K 为 32 的倍数是特定 TensorOp 建议，不能代替目标实例 can_implement。2.x 例选 TensorNHWC，3.x 用将通道置于连续轴的 stride tuple。

[教程原段 113–136](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-conv-implicit-gemm.md?plain=1#L113-L136) · [固定实现中的 128-bit](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/implicit_gemm_convolution.md?plain=1#L157-L164)

<a id="old-condition-1a98cc5cdbd1"></a>

### 有 dilation 和非对称 padding 时输入 h、w 怎么算？

交叉相关正向 h=p·stride_h+r·dilation_h−pad_lower_h，w=q·stride_w+s·dilation_w−pad_lower_w；任一越界补零。upper padding 影响输出尺寸，起点用 lower padding。CuTe 通过基础 DHW stride 分别乘输出遍历/滤波膨胀步长得到两个仿射部分。RSC/TRSC 的迭代顺序取实际迭代器，卷积翻转模式还改滤波坐标。

[教程原段 145–199](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-conv-implicit-gemm.md?plain=1#L145-L199) · [固定实现中的 lower_padding](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/conv/convnd_problem_shape.hpp#L87-L94)

<a id="old-condition-3e597375199c"></a>

### optimized iterator 为什么用三个指针增量？

analytic 每次由输出与滤波坐标求地址；optimized 在 host 参数中算出推进 s、s 绕回推进 r、r/s 绕回推进 channel tile 的字节增量，device 用相应分支和 fast divmod。若改 dilation、stride、filter shape 或卷积方向，需要重算增量。

[教程原段 204–226](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-conv-implicit-gemm.md?plain=1#L204-L226) · [固定实现中的 inc_next](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/implicit_gemm_convolution.md?plain=1#L467-L474)

<a id="old-condition-ced4ff16678d"></a>

### depthwise 和普通 grouped convolution 归约哪些通道？

G 个组只配对本组 C/G 输入与 K/G 输出。SingleGroup 的 CTA 处理一组的一部分，MultipleGroup 的 tile 可跨多个组但私有归约不能串组。depthwise 每输入通道独立，空间滤波仍归约；有 channel multiplier 时同一输入通道可产生多个输出。原 CTA 内覆盖通道数取决于 tile。

[教程原段 232–254](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-conv-implicit-gemm.md?plain=1#L232-L254) · [固定实现中的 GroupMode](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/conv/kernel/default_conv2d_group_fprop.h#L76-L83)

<a id="old-condition-78e7973f1e59"></a>

### 59 号 gather/scatter 示例改变算术还是地址？

其 composed layout 的 inner map 给逻辑位置，outer map 查索引而得到实际行，使同一计算体可接 dense 或间接布局。CTA 实际读写与索引分布会影响合并访问。旧章对 RTX 3080 Ti 的速度只作作者定性比较，未给本段可重放的输入、采样或性能计数器。

[教程原段 260–291](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-conv-implicit-gemm.md?plain=1#L260-L291) · [固定实现中的 composition](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/59_ampere_gather_scatter_conv/ampere_conv_kernel.h#L121-L128)

<a id="old-condition-c32cd400b71c"></a>

### wgrad 的 parallel Split-K 分的是什么？

求单个 dW[k,r,s,c] 要汇总批与所有输出空间位置，2D 为 NPQ。parallel split 把这个归约域切片，CTA 写部分 dW，再由 reduction 合并；serial/none 有不同协议。NPQ 在这里是隐式 GEMM 的归约轴，不能沿用 fprop 的 GEMM-M 名字。

[教程原段 300–319](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-conv-implicit-gemm.md?plain=1#L300-L319) · [固定实现中的 split_k_slices](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/implicit_gemm_convolution.md?plain=1#L249-L256)

<a id="old-condition-1fa4f2b2895e"></a>

### 从文件名怎么找到真正的 Conv 实现？

ConvUniversal 封装 collective，2.x 的默认 fprop/dgrad/wgrad、depthwise/group 构造与 3.x rank-generic ConvProblemShape 不同。Hopper collective 的 GMMA SS 与 Blackwell 的 UMMA/TMEM 路径各有操作方向和 stride 推导。09 是 Turing int4 正向，59 是 Ampere gather/scatter 示例；目录和头文件导航本身只作为来源。

[教程原段 357–425](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/cutedsl/cutlass-conv-implicit-gemm.md?plain=1#L357-L425) · [固定实现中的 ConvOp](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/conv/collective/sm100_implicit_gemm_umma_warpspecialized.hpp#L61-L68)

<a id="decide-fixtures"></a>

## 哪些配置确实进入了这个测试驱动

按同一行读取 dtype、布局、CTA/warp/MMA tile、调度和实际测试调用。R/C 分别为 row-major/column-major，A、B、C 或 D 后逐项列出。不同的输入组合各有自己的驱动与验证条件。

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-1a78ab93b770"></a><code>A float；A layout TensorNDHWC；B float；B layout TensorNDHWC；C float；C layout TensorNDHWC；acc float</code> | <code>OpClassSimt；Sm80；swizzle gemm::threadblock::identity；stages 4；MathOperatorTag=OpMultiplyAdd；epilogue LinearCombinationBiasElementwise&lt;float,float,float,float,float,1,ReLu&lt;float&gt;&gt;；IteratorAlgorithm=conv::IteratorAlgorithm::kAnalytic；StrideSupport=conv::StrideSupport::kStrided；DefaultConv3dFpropWithBroadcast CTA 128×128×8,warp 32×64×8,MMA 1×1×1；EXPECT_TRUE(test::conv::device::TestAllConv3dWithBroadcast&lt;conv::device::ImplicitGemmConvolution&lt;DefaultConv3dFpropWithBroadcast&gt;&gt;())</code> |
| <a id="decision-3c43263ca369"></a><code>A float；A layout TensorNHWC；B float；B layout TensorNHWC；C float；C layout TensorNHWC；acc float</code> | <code>OpClassSimt；Sm80；swizzle gemm::threadblock::identity；stages 4；MathOperatorTag=OpMultiplyAdd；epilogue LinearCombinationBiasElementwise&lt;float,float,float,float,float,1,ReLu&lt;float&gt;&gt;；IteratorAlgorithm=conv::IteratorAlgorithm::kAnalytic；StrideSupport=conv::StrideSupport::kStrided；DefaultConv2dFpropWithBroadcast CTA 128×128×8,warp 32×64×8,MMA 1×1×1；EXPECT_TRUE(test::conv::device::TestAllConv2dWithBroadcast&lt;conv::device::ImplicitGemmConvolution&lt;DefaultConv2dFpropWithBroadcast&gt;&gt;())</code> |
| <a id="decision-d65cad0401a3"></a><code>A half_t；A layout TensorNHWC；B half_t；B layout TensorNHWC；C half_t；C layout TensorNHWC；acc float</code> | <code>OpClassTensorOp；Sm75；swizzle gemm::threadblock::identity；stages 2；MathOperatorTag=OpMultiplyAdd；epilogue LinearCombinationBiasElementwise&lt;half_t,float,float,half_t,half_t,8,ReLu&lt;float&gt;&gt;；IteratorAlgorithm=conv::IteratorAlgorithm::kAnalytic；DefaultConv2dFpropWithBroadcast CTA 128×128×32,warp 64×64×32,MMA 16×8×8；EXPECT_TRUE(test::conv::device::TestAllConv2dWithBroadcast&lt;conv::device::ImplicitGemmConvolution&lt;DefaultConv2dFpropWithBroadcast&gt;&gt;())</code> |

固定源码示例。[conv2d_with_broadcast_testbed.h L560-L564](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/conv/device/conv2d_with_broadcast_testbed.h#L560-L564) · [conv2d_with_broadcast_testbed.h L560-L564](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/test/unit/conv/device/conv2d_with_broadcast_testbed.h#L560-L564)
