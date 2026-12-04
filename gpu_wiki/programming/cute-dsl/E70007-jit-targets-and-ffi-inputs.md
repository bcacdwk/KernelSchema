# E70007　JIT 目标、静态参数和 FFI 注册

CuTe DSL 编译键要区分目标架构、静态参数、shape/stride/dtype、对齐承诺和 kernel 配置；DLPack 的 tensor 指针与当前 stream 属实际调用寿命。改变静态 head_dim 或 tile 会生成不同 specialization，改变同类型数据值未必需要重编。

适用条件为 CuTe DSL，CuTe DSL 各修订和项目调用；编译缓存条件独立。

<a id="contract"></a>

## 输入和验证

用同一 shape 的转置 view 检验 FFI 是否传递真实 stride，跨 stream 使用时建立生产者与消费者依赖。主机 JIT 能生成模块只证所用编译器接受；加载、launch、正确性和计时各自需检查。

<a id="dispatch"></a>

## 怎样知道 Python 前端产生了 kernel

沿实际 import 和 wrapper 找所选 kernel，再核导入的发行 overlay、目标、编译日志和生成物。FlashInfer 0cb2bc9b 的 C++ JIT 有 CC 10.3 的 FP4 候选，但同版本的 CuTe DSL 后端将专用 Sm103Kernel 设为 None。独立的 NVIDIA CUTLASS DSL 4.4.0 示例在 sm_103a 能生成 cubin，在 103/103f 的同形状描述符则被前端拒绝。[block-scaled DSL 的三个编译目标](E70001-blockscaled-gemm-reference.md#compile-target)

<a id="detail-3"></a>

## DLPack 和裸指针接入各保留什么信息

DLPack 视图携带 dtype、shape、stride 和设备；显式 from_dlpack 可给布局动态性标记，隐式包装发生在调用适配处。裸 data_ptr 还须自行给 dtype、地址空间、布局和正确的 assumed alignment，并维持对象生命周期。旧段称每次约 2–3 μs，未给设备、宿主采样方法和版本，不能作为当前转换开销。教程的张量是 CPU 上的 (30,20,32)，这段仅演示视图转换与末轴单位 stride，不能作为 GPU kernel 已启动的证据。

<a id="predicates"></a>

## 具名实现的准入与分支

在 [按操作名查准入与选择条件](E70007-predicates.tsv) 中先匹配 operation，再在该实现分支代入 condition。“满足时拒绝”列出触发异常的表达式；“入口要求”需为真；“真 / 假的类型”的 outcome 依次给两种选择。谓词中的变量沿用所列接口或特化的参数名。同名函数的外层分支条件仍需同时满足，这些记录描述静态接口。

## 相关条目

[SM103 指令形式与汇编目标](../ptx/E80002-target-and-assembler-matrix.md) · [张量入口的输入拒绝条件](../cuda-cpp/E50032-tensor-interface-rejection-conditions.md)
