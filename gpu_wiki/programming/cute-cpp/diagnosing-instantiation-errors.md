# 定位 CUTLASS 实例化失败的原条件

<a id="read-first-failing-predicate"></a>

## 第一条失败断言指向哪一层

先从第一条触发的断言取出实际特化、操作数和 mode，再对照输入。`CUTE_STATIC_ASSERT(expr)` 检查静态布尔条件；`CUTE_STATIC_ASSERT_V(expr)` 从表达式类型的静态常量取真值。只看模板错误最后一行常会看到上层 `GemmUniversalAdapter`，那里没有失败的尺寸。[固定宏定义 L125–126](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/config.hpp#L125-L126)

| 实际失败条件 | 可控对照与下一步 |
|---|---|
| CTA tile 必须被 warp tile 逐模整除 | 在同一 SM80 FP64 特化，用 64×64 的 CTA 和 32×32 的 warp 得 4 个 warp；改成同大小的两个 tile 只得 1 个，触发多 warp 门槛。[特化及反例](../cuda-cpp/target-selection.md#sm80-fp64-warp-count) |
| A 和 B 的流水级配对 | 固定同一个 SM90 SS consumer，将 A、B 的第 3 个零基 mode 分别设为 3、2 会失败。两侧都设为 3 后，还要核对 producer 的写槽和 consumer 的读槽。[PIPE 与回收](partition-and-stage-checks.md#pipe) |
| shared、寄存器或 TMEM 的 operand 位置 | 从 RS/SS 与 atom 的 A、B 来源核 iterator；同一标量 dtype 不能把 shared 描述符当作 register fragment。[GMMA 操作数](hopper-mma-operands.md#ss-rs) |
| 元素数、地址跨度与访问对齐 | (2,3):(1,4) 的 size=6、cosize=10。两个 6 元素视图若 stride 不同，用线性大小不足以验证分片。[布局与分区](tile-and-thread-partition.md#layout-view) |

[copy/atom 门禁](atom-compile-conditions.md) · [布局与 iterator](layout-compile-conditions.md) · [collective MMA](mma-collective-compile-conditions.md) · [epilogue](epilogue-compile-conditions.md) · [示例特化](example-compile-conditions.md)

SM80 头文件还区分两层预处理门槛：这个修订在 CUDA 编译器 major≥11 时声明 CUTLASS_ARCH_MMA_SM80_SUPPORTED；设备编译同时满足 __CUDA_ARCH__≥800 时才定义 CUTLASS_ARCH_MMA_SM80_ENABLED。因此可见测试登记、通过某个静态断言、实际为指定目标产生 MMA 指令需要分别检查。[两个宏的定义](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/arch/mma_sm80.h#L47-L53)

<a id="static-layout-counterexample"></a>

### 仅改变 stride，哪条断言会失效？

下例只实例化 CuTe 的静态布局。把第二个 stride 从 4 改为 2，逻辑元素数仍是 6，地址跨度改为 6，最后一条断言会在编译时失败。

```cpp
#include <cute/tensor.hpp>
using namespace cute;
using L = decltype(make_layout(make_shape(Int<2>{}, Int<3>{}),
                               make_stride(Int<1>{}, Int<4>{})));
CUTE_STATIC_ASSERT_V(size(L{}) == Int<6>{});
CUTE_STATIC_ASSERT_V(cosize(L{}) == Int<10>{});
```

先在诊断中找到第一个触发断言的文件和模板特化，对照该源中的实参。以下用例说明对应谓词怎样判断，表中条件仅适用于实际含该约束的代码路径。相同类型名在不同代的 producer/consumer 或迭代器中可以有不同含义。

[按更上层的 mainloop、epilogue、kernel 选择条件](selecting-a-collective.md) · [Wiki 入口](../../README.md#by-problem)

<a id="r16-native-errors"></a>

### 按被拒绝的组件找具体谓词

在诊断栈保留原特化和第一个失败源行。比较邻近案例时，只更换此门限的一个参数，再核其他层。 [MMA 与 Copy Atom 的源操作数条件](../cute-cpp/atom-compile-conditions.md) · [CCCL 设备接口的编译准入与类型性质](../cuda-cpp/cccl-device-compile-conditions.md) · [epilogue 在哪一层拒绝布局、类型与存储配置](../cute-cpp/epilogue-compile-conditions.md) · [固定 CUDA 示例对迭代器、分片和流水的检查](../cute-cpp/example-compile-conditions.md) · [布局、分区与变换的编译门限](../cute-cpp/layout-compile-conditions.md) · [主循环、卷积和矩阵迭代器的编译拒绝条件](../cute-cpp/mma-collective-compile-conditions.md) · [PTX wrapper 的参与范围、语义与类型条件](../ptx/typed-ptx-static-constraints.md)
