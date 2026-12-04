# 区分编译宏、未启用的备选、测试注册与真实执行

先看所选名字被预处理器、类型系统、基准注册器，还是设备执行语句消费。诊断文字可以完整打印一个形似 kernel<<<...>>> 的串，也不会据此在 GPU 上提交该 launch。

[返回架构与工具目标](target-selection.md) · [GPU Wiki](../../README.md#by-problem)

<a id="preprocessor"></a>

## 宏的函数式拼写是不是一次运行时调用

例如 CCCL 的 _CCCL_CUDA_COMPILER(NVHPC) 检查编译器，Thrust 的 host/device detail-header 宏在 include 位置选择实现。命名空间前缀、宏实参和实际后端运行的证据要分开。[CCCL 架构/工具门禁](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__cccl/ptx_isa.h#L188-L209)

<a id="test-registration"></a>

## CUTLASS_TEST_L0/L1/L2 的登记意味着什么

固定测试头根据 CUTLASS_TEST_LEVEL 将不同级别的宏映到启用或空形式，启用后仍需正常实例化与执行测试。TYPED_TEST 的元素类型与 fixture 体实际消费的模板参数分别核。[原宏定义与三个级别](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/common/cutlass_unit_test.h#L64-L86)

<a id="benchmark-registration"></a>

## 类型轴和计时区为什么要分开判断

NVBENCH_BENCH_TYPES 和 NVBENCH_TYPE_AXES 给出基准函数及类型组合。某一次计时是否包括初始化、存储查询或填充，要看实际 state.exec lambda 和 stream。仅注册某个 block 或 dtype 不证明测得速率。[CUB FindIf 的独立输入与计时区](stream-event-and-validation.md#r16-vector-findif)

<a id="inactive-builder"></a>

## 为什么同名 schedule 出现两次却只有一条生效

在有此旧注释的 SM90 builder 中，M==64 时选 PingPong、其余选 Cooperative 的 conditional_t 位于已被注释的备选实现。核对应修订注释结束后的实际 KernelWarpSpecializedSchedule 别名，不能把注释内两个分支作为已启用目标。 [被注释的选择和随后生效的别名](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/conv/collective/builders/sm90_gmma_builder.inl#L222-L235)

<a id="option-7c65a310122af"></a>

**BlasMode**　<code>kGemm, kSymmetric, kHermitian, kTriangular, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/blas3_types.h#L41-L47)

<a id="option-0853c5e0d85f7"></a>

**ComplexTransform**　<code>kNone, kConjugate, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L123-L127)

<a id="option-8df792b513f5d"></a>

**ConvKind**　<code>kUnknown, kFprop, kDgrad, kWgrad, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L235-L241)

<a id="option-e6c96faef4afd"></a>

**ConvModeID**　<code>kCrossCorrelation, kConvolution, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L243-L247)

<a id="option-3799dc4481978"></a>

**DecompositionMode**　<code>Heuristic, DataParallel, SplitK, StreamK</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/tile_scheduler_detail.hpp#L75-L84)

<a id="option-2cbe4a6ffff53"></a>

**DiagType**　<code>kNonUnit, kUnit, kZero, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/blas3_types.h#L60-L65)

<a id="option-ddb8149dde405"></a>

**DualGemmMode**　<code>kGemm, kBatched, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/examples/45_dual_gemm/dual_gemm_common.h#L41-L45)

<a id="option-9d53a1be8dfe2"></a>

**EpilogueKind**　<code>kUnknown, kConversion, kLinearCombination, kLinearCombinationClamp, kLinearCombinationPlanarComplex, kLinearCombinationRelu, kLinearCombinationSigmoid, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L260-L269)

<a id="option-f1ba4bd816791"></a>

**FillMode**　<code>kFull, kLower, kUpper, kDiagonal, kNone, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/blas3_types.h#L50-L57)

<a id="option-57b7a536d0901"></a>

**ForceInclusive**　<code>Yes, No</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/dispatch/dispatch_common.cuh#L44-L48)

<a id="option-704589d1bdd48"></a>

**GemmKind**　<code>kGemm, kBlockScaledGemm, kSparse, kUniversal, kPlanarComplex, kPlanarComplexArray, kGrouped, kBlockScaledSparseGemm, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L204-L214)

<a id="option-3caddc1cc8f56"></a>

**GemmKind**　<code>kGemm, kBlockScaledGemm, kSparse, kUniversal, kPlanarComplex, kPlanarComplexArray, kGrouped, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/tools/library/include/cutlass/library/types.h#L204-L213)

<a id="option-202775de8a0fe"></a>

**GemmUniversalMode**　<code>kGemm, kGemmSplitKParallel, kBatched, kArray, kGrouped, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/gemm_enumerated_types.h#L57-L64)

<a id="option-c9b2b10b85156"></a>

**IteratorAlgorithmID**　<code>kNone, kAnalytic, kOptimized, kFixedChannels, kFewChannels, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L250-L257)

<a id="option-f2e662a638e21"></a>

**KernelPrefetchType**　<code>TmaPrefetch, Disable</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/detail/collective/sm103_kernel_type.hpp#L40-L43)

<a id="option-1694c63e2a928"></a>

**Kind**　<code>Always, Global, Streaming, LastUse, Volatile, WriteBack, WriteThrough</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/arch/cache_operation.h#L45-L60)

<a id="option-e02e1d0c73bdc"></a>

**Kind**　<code>Default, NoBetaScaling, OnlyAlphaScaling, PerChannelScaling, OnlyAlphaPerChannelScaling, Nothing</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/epilogue/thread/scale_type.h#L52-L59)

<a id="option-2d5181b07e385"></a>

**LayoutTypeID**　<code>kUnknown, kColumnMajor, kRowMajor, kBlockScalingTensor, kColumnMajorInterleavedK2, kRowMajorInterleavedK2, kColumnMajorInterleavedK4, kRowMajorInterleavedK4, kColumnMajorInterleavedK16, kRowMajorInterleavedK16, kColumnMajorInterleavedK32, kRowMajorInterleavedK32, kColumnMajorInterleavedK64, kRowMajorInterleavedK64, kTensorNCHW, kTensorNCDHW, kTensorNHWC, kTensorNDHWC, kTensorNC32HW32, kTensorC32RSK32, kTensorNC64HW64, kTensorC64RSK64, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L42-L66)

<a id="option-5c02c30c79177"></a>

**MathOperationID**　<code>kAdd, kMultiplyAdd, kMultiplyAddSaturate, kMultiplyAddMixedInputUpcast, kMultiplyAddFastBF16, kMultiplyAddFastF16, kMultiplyAddFastF32, kMultiplyAddComplex, kMultiplyAddComplexFastF32, kMultiplyAddGaussianComplex, kXorPopc, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L186-L199)

<a id="option-40a6440631f2a"></a>

**NumericTypeID**　<code>kUnknown, kVoid, kB1, kU2, kU4, kU8, kU16, kU32, kU64, kS2, kS4, kS8, kS16, kS32, kS64, kFE4M3, kFE5M2, kFE2M3, kFE3M2, kFE2M1, kFUE8M0, kFUE4M3, kF8, kF6, kF4, kF16, kBF16, kTF32, kF32, kF64, kCF16, kCBF16, kCF32, kCTF32, kCF64, kCS2, kCS4, kCS8, kCS16, kCS32, kCS64, kCU2, kCU4, kCU8, kCU16, kCU32, kCU64, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L69-L120)

<a id="option-b814aaddd3b97"></a>

**OpcodeClassID**　<code>kSimt, kTensorOp, kWmmaTensorOp, kSparseTensorOp, kBlockScaledOp, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L177-L184)

<a id="option-890507bf6be5b"></a>

**Operand**　<code>kA, kB, kC, kD</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/gemm_enumerated_types.h#L48-L53)

<a id="option-df49dadea84da"></a>

**OperationKind**　<code>kGemm, kBlockScaledGemm, kBlockwiseGemm, kRankK, kRank2K, kTrmm, kSymm, kConv2d, kConv3d, kEqGemm, kSparseGemm, kReduction, kGroupedGemm, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L143-L158)

<a id="option-e1b432aece4b0"></a>

**OperationKind**　<code>kGemm, kBlockScaledGemm, kRankK, kRank2K, kTrmm, kSymm, kConv2d, kConv3d, kEqGemm, kSparseGemm, kReduction, kGroupedGemm, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/tools/library/include/cutlass/library/types.h#L143-L157)

<a id="option-a3134d7ecb18a"></a>

**Provider**　<code>kNone, kCUTLASS, kReferenceHost, kReferenceDevice, kCUBLAS, kCUDNN, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L130-L138)

<a id="option-9fae9bafd7ba0"></a>

**RankKKind**　<code>kUniversal, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L217-L220)

<a id="option-9dca346777a82"></a>

**RasterOrder**　<code>AlongM, AlongN</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/tile_scheduler_detail.hpp#L38-L41)

<a id="option-70aa73659bf3b"></a>

**RasterOrder**　<code>kAlongN, kAlongM, kHeuristic, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L284-L289)

<a id="option-6f67b1e63851b"></a>

**RasterOrderOptions**　<code>Heuristic, AlongM, AlongN</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/tile_scheduler_detail.hpp#L43-L47)

<a id="option-a1fe48b03c7cb"></a>

**ReductionMode**　<code>Deterministic, Nondeterministic</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/tile_scheduler_detail.hpp#L52-L70)

<a id="option-3451bc4004ffb"></a>

**RuntimeDatatype**　<code>kStatic, kE4M3, kE5M2, kE3M2, kE2M3, kE2M1, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L272-L281)

<a id="option-7638429d4c7a5"></a>

**ScalarPointerMode**　<code>kHost, kDevice, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L161-L165)

<a id="option-5eb16c2eb4af8"></a>

**SelectImpl**　<code>Select, SelectPotentiallyInPlace, Partition</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/dispatch/dispatch_common.cuh#L33-L41)

<a id="option-311db83f1afd3"></a>

**SharedMemoryClearOption**　<code>kNone, kZfill, kClearLastStage</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/gemm_enumerated_types.h#L69-L73)

<a id="option-9af2ea8268693"></a>

**SideMode**　<code>kLeft, kRight, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/blas3_types.h#L68-L72)

<a id="option-7328bb7cf0d5f"></a>

**SortOrder**　<code>Ascending, Descending</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/dispatch/dispatch_common.cuh#L26-L30)

<a id="option-ee02a9abae287"></a>

**SplitKMode**　<code>kNone, kSerial, kParallel, kParallelSerial, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L168-L174)

<a id="option-bb09169a1c949"></a>

**SymmKind**　<code>kUniversal, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L229-L232)

<a id="option-11d6d615b1b49"></a>

**TrmmKind**　<code>kUniversal, kInvalid</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/tools/library/include/cutlass/library/types.h#L223-L226)

<a id="option-7a79f91f6790b"></a>

**select**　<code>min, max</code>。该固定 enum 声明提供这些状态/选择值。某枚举存在不意味着所有组合均有可发射的实现。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/dispatch/dispatch_common.cuh#L53-L59)

<a id="option-438634c2becc5"></a>

**,**　<code>#define _CCCL_PP_COMMA() , #define _CCCL_PP_LBRACE() {</code>。该宏决定当前翻译的源路径，读取原条件/定义；不由函数式拼法推出运行调用。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__cccl/preprocessor.h#L82-L83)

<a id="option-e4ca6c2ef3044"></a>

**CUTLASS_TEST_L0**　<code>#define CUTLASS_TEST_L0(NAME_STATIC,NAME_DYNAMIC,...) CUTLASS_TEST_LEVEL_ACTIVE(0,NAME_STATIC,NAME_DYNAMIC,__VA_ARGS__)</code>。测试类型/等级和 GTest 登记。启用该目标后，还要核实际测试体、资源跳过与执行结果。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/common/cutlass_unit_test.h#L75-L75)

<a id="option-72b0a10e4f0b8"></a>

**CUTLASS_TEST_L1**　<code>#define CUTLASS_TEST_L1(NAME_STATIC,NAME_DYNAMIC,...) CUTLASS_TEST_LEVEL_ACTIVE(1,NAME_STATIC,NAME_DYNAMIC,__VA_ARGS__)</code>。测试类型/等级和 GTest 登记。启用该目标后，还要核实际测试体、资源跳过与执行结果。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/common/cutlass_unit_test.h#L80-L80)

<a id="option-ace94bca82766"></a>

**CUTLASS_TEST_L1**　<code>#define CUTLASS_TEST_L1(NAME_STATIC,NAME_DYNAMIC,...) CUTLASS_TEST_LEVEL_DISABLED(1,NAME_STATIC,NAME_DYNAMIC,__VA_ARGS__)</code>。测试类型/等级和 GTest 登记。启用该目标后，还要核实际测试体、资源跳过与执行结果。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/common/cutlass_unit_test.h#L76-L76)

<a id="option-9746d6d8ecac9"></a>

**CUTLASS_TEST_L2**　<code>#define CUTLASS_TEST_L2(NAME_STATIC,NAME_DYNAMIC,...) CUTLASS_TEST_LEVEL_ACTIVE(2,NAME_STATIC,NAME_DYNAMIC,__VA_ARGS__)</code>。测试类型/等级和 GTest 登记。启用该目标后，还要核实际测试体、资源跳过与执行结果。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/common/cutlass_unit_test.h#L85-L85)

<a id="option-8139e86012c17"></a>

**CUTLASS_TEST_L2**　<code>#define CUTLASS_TEST_L2(NAME_STATIC,NAME_DYNAMIC,...) CUTLASS_TEST_LEVEL_DISABLED(2,NAME_STATIC,NAME_DYNAMIC,__VA_ARGS__)</code>。测试类型/等级和 GTest 登记。启用该目标后，还要核实际测试体、资源跳过与执行结果。 [原件](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/test/unit/common/cutlass_unit_test.h#L77-L77)

<a id="option-5608a82b50867"></a>

**_CCCL_CUDACC_BELOW**　<code>#if _CCCL_CUDACC_BELOW(12, 6)</code>。该宏决定当前翻译的源路径，读取原条件/定义；不由函数式拼法推出运行调用。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/ccclrt/algorithm/common.cuh#L171-L171)

<a id="option-0c98a0d8831a8"></a>

**_CCCL_CUDACC_BELOW**　<code>#if _CCCL_CUDACC_BELOW(12, 9)</code>。该宏决定当前翻译的源路径，读取原条件/定义；不由函数式拼法推出运行调用。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__execution/let_value.cuh#L466-L466)

<a id="option-a7444652d8ae4"></a>

**_CCCL_CUDA_COMPILATION**　<code># if !_CCCL_CUDA_COMPILATION()</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__type_traits/is_vector_type.h#L26-L26)

<a id="option-ab9d4d663919e"></a>

**_CCCL_CUDA_COMPILATION**　<code># if _CCCL_CUDA_COMPILATION()</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__numeric/add_overflow.h#L263-L263)

<a id="option-94028cdd50c7a"></a>

**_CCCL_CUDA_COMPILATION**　<code>#elif _CCCL_CUDA_COMPILATION() &amp;&amp; _CCCL_CUDA_COMPILER(NVHPC)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/utility/cuda_attributes.cuh#L25-L25)

<a id="option-36c927314d208"></a>

**_CCCL_CUDA_COMPILATION**　<code>#if !_CCCL_CUDA_COMPILATION()</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/examples/include/host_device.h#L8-L8)

<a id="option-a98e3108ac755"></a>

**_CCCL_CUDA_COMPILATION**　<code>#if _CCCL_CUDA_COMPILATION()</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/system/cuda/detail/parallel_for.h#L16-L16)

<a id="option-d8d51a3bc5dd0"></a>

**_CCCL_CUDA_COMPILATION**　<code>#if _CCCL_CUDA_COMPILATION() &amp;&amp; !_CCCL_CUDA_COMPILER(NVHPC)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/utility/cuda_attributes.cuh#L23-L23)

<a id="option-ea99ede88308d"></a>

**_CCCL_CUDA_COMPILATION**　<code>#if _CCCL_CUDA_COMPILATION() &amp;&amp; _CCCL_DEVICE_COMPILATION()</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/detail/allocator/temporary_allocator.h#L30-L30)

<a id="option-c1911ae166814"></a>

**_CCCL_CUDA_COMPILATION**　<code>#if _CCCL_CUDA_COMPILATION() &#124;&#124; !defined(_CCCL_BUILTIN_ADD_OVERFLOW)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__numeric/add_overflow.h#L276-L276)

<a id="option-59acea2e9a43a"></a>

**_CCCL_CUDA_COMPILER**　<code># if _CCCL_CUDA_COMPILER(NVHPC)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__device/compute_capability.h#L210-L210)

<a id="option-9ca59fa7882e4"></a>

**_CCCL_CUDA_COMPILER**　<code># if _CCCL_CUDA_COMPILER(NVHPC) &#124;&#124; __CUDA_ARCH__ &gt;= 350</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/instructions/generated/get_sreg.h#L136-L136)

<a id="option-83b2730f91891"></a>

**_CCCL_CUDA_COMPILER**　<code># if _CCCL_CUDA_COMPILER(NVHPC) &#124;&#124; __CUDA_ARCH__ &gt;= 500</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/instructions/generated/bfind.h#L17-L17)

<a id="option-1beef10e07e27"></a>

**_CCCL_CUDA_COMPILER**　<code># if _CCCL_CUDA_COMPILER(NVHPC) &#124;&#124; __CUDA_ARCH__ &gt;= 700</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/instructions/generated/bmsk.h#L18-L18)

<a id="option-ea54785a7895d"></a>

**_CCCL_CUDA_COMPILER**　<code># if _CCCL_CUDA_COMPILER(NVHPC) &#124;&#124; __CUDA_ARCH__ &gt;= 750</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/pragmas/enable_smem_spilling.h#L33-L33)

<a id="option-b62f8f62de135"></a>

**_CCCL_CUDA_COMPILER**　<code># if _CCCL_CUDA_COMPILER(NVHPC) &#124;&#124; __CUDA_ARCH__ &gt;= 900</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/instructions/generated/barrier_cluster.h#L17-L17)

<a id="option-07edd1caf9ed3"></a>

**_CCCL_CUDA_COMPILER**　<code># if _CCCL_HAS_INT128() &amp;&amp; !_CCCL_CUDA_COMPILER(CLANG) // clang-cuda crashes with int128 in generator.cu</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/c2h/include/c2h/extended_types.h#L24-L24)

<a id="option-f725b4f340b20"></a>

**_CCCL_CUDA_COMPILER**　<code>#elif _CCCL_CUDA_COMPILATION() &amp;&amp; _CCCL_CUDA_COMPILER(NVHPC)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/utility/cuda_attributes.cuh#L25-L25)

<a id="option-02a0d7e21dba3"></a>

**_CCCL_CUDA_COMPILER**　<code>#elif _CCCL_CUDA_COMPILER(NVHPC)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__execution/thread.cuh#L39-L39)

<a id="option-187de66dc9d11"></a>

**_CCCL_CUDA_COMPILER**　<code>#if !(_CCCL_CUDA_COMPILER(NVCC, ==, 12, 0) &amp;&amp; _CCCL_COMPILER(GCC, ==, 11, 4) &amp;&amp; _CCCL_STD_VER == 2020)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/test/catch2_test_device_partition_flagged.cu#L63-L63)

<a id="option-16ffd2d5c016d"></a>

**_CCCL_CUDA_COMPILER**　<code>#if !_CCCL_CUDA_COMPILER(CLANG)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/test/common/testing.cuh#L43-L43)

<a id="option-b52b377ee5630"></a>

**_CCCL_CUDA_COMPILER**　<code>#if (_CCCL_CUDA_COMPILER(NVCC) &#124;&#124; _CCCL_CUDA_COMPILER(CLANG)) &amp;&amp; _CCCL_DEVICE_COMPILATION()</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__memory/align_down.h#L37-L37)

<a id="option-8159339260fc4"></a>

**_CCCL_CUDA_COMPILER**　<code>#if _CCCL_CUDA_COMPILATION() &amp;&amp; !_CCCL_CUDA_COMPILER(NVHPC)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/utility/cuda_attributes.cuh#L23-L23)

<a id="option-3e7b81a61a100"></a>

**_CCCL_CUDA_COMPILER**　<code>#if _CCCL_CUDA_COMPILER(CLANG)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/ccclrt/common/testing.cuh#L30-L30)

<a id="option-74601885fda93"></a>

**_CCCL_CUDA_COMPILER**　<code>#if _CCCL_CUDA_COMPILER(NVCC)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__execution/visit.cuh#L47-L47)

<a id="option-75731e5f24a81"></a>

**_CCCL_CUDA_COMPILER**　<code>#if _CCCL_CUDA_COMPILER(NVCC) &amp;&amp; _CCCL_DEVICE_COMPILATION()</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__memory/is_aligned.h#L35-L35)

<a id="option-9a40cf746192c"></a>

**_CCCL_CUDA_COMPILER**　<code>#if _CCCL_CUDA_COMPILER(NVCC, &lt;, 12, 6)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/test/algorithm/common.cuh#L65-L65)

<a id="option-998ec5198621b"></a>

**_CCCL_CUDA_COMPILER**　<code>#if _CCCL_CUDA_COMPILER(NVHPC)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__execution/prologue.cuh#L33-L33)

<a id="option-f5bf94321b944"></a>

**_CCCL_CUDA_COMPILER**　<code>#if _CCCL_DEVICE_COMPILATION() &amp;&amp; !_CCCL_CUDA_COMPILER(NVHPC)</code>。编译器或编译模式 gate；匹配 NVCC/NVHPC、版本或 device pass 不证明实机上已发射指令。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__execution/thread.cuh#L37-L37)

<a id="option-0c36c7e3f730f"></a>

**_CCCL_HOST_128_ATOMICS_ENABLED**　<code># if _CCCL_HOST_128_ATOMICS_ENABLED()</code>。该宏决定当前翻译的源路径，读取原条件/定义；不由函数式拼法推出运行调用。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__atomic/functions/host.h#L41-L41)

<a id="option-7b08d02d0356e"></a>

**_CCCL_HOST_128_ATOMICS_MAYBE**　<code># elif _CCCL_HOST_128_ATOMICS_MAYBE()</code>。该宏决定当前翻译的源路径，读取原条件/定义；不由函数式拼法推出运行调用。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__atomic/functions/host.h#L44-L44)

<a id="option-7365e0ab2049f"></a>

**_CCCL_PP_EXPAND(_CCCL_PP_EVAL(_CCCL_PP_SPLICE_WITH_IMPL_DISPATCH, _CCCL_PP_COUNT(__VA_ARGS__))(SEP, __VA_ARGS__))**　<code>#define _CCCL_PP_SPLICE_WITH(SEP, ...) \ _CCCL_PP_EXPAND(_CCCL_PP_EVAL(_CCCL_PP_SPLICE_WITH_IMPL_DISPATCH, _CCCL_PP_COUNT(__VA_ARGS__))(SEP, __VA_ARGS__))</code>。该宏决定当前翻译的源路径，读取原条件/定义；不由函数式拼法推出运行调用。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__cccl/preprocessor.h#L1279-L1281)

<a id="option-855745e9b7033"></a>

**_CCCL_PP_IIF(_Xp)(_CCCL_PP_COMMA, _CCCL_PP_EMPTY)()**　<code>#define _CCCL_PP_COMMA_IIF(_Xp) _CCCL_PP_IIF(_Xp)(_CCCL_PP_COMMA, _CCCL_PP_EMPTY)()</code>。该宏决定当前翻译的源路径，读取原条件/定义；不由函数式拼法推出运行调用。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__cccl/preprocessor.h#L85-L86)

<a id="option-1a649e76e5298"></a>

**_CCCL_PP_SPLICE_WITH_IMPL##N**　<code>#define _CCCL_PP_SPLICE_WITH_IMPL_DISPATCH(N) _CCCL_PP_SPLICE_WITH_IMPL##N</code>。该宏决定当前翻译的源路径，读取原条件/定义；不由函数式拼法推出运行调用。 [原件](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/std/__cccl/preprocessor.h#L1275-L1276)
