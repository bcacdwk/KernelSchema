# Blockwise GEMM · scale 的 M/N/K 粒度与转置

例 81 使用软件对 accumulator 精度的缩放。它与 native blockscaled MMA 的硬件 scale 编码是两份独立合同，比较两者时必须先对上实际展开的值。

<a id="broadcast"></a>

## 如何由逻辑位置取 SFA 和 SFB

对 A 的 (m,k)，scale 由该 M 块和 K 块选择；对 B 的 (n,k) 改用 N 块与 K 块。CuTe 嵌套 shape 的块内 stride 为 0，同一分组中的多个逻辑坐标会访问同一个 scale。例如 scale 粒度 (64,1,128)，A 的 (63,127) 和 (0,0) 仍共享 SFA；A 的 (64,127) 进入下一行组，B 的 n 每加 1 即进入另一 N 组。传 Torch 存储时要匹配实际 stride/major；Sm100BlockwiseScaleConfig 默认 M/N-major，可独立把 SFA 改作 K-major 而让 SFB 维持 N-major。 [定版文档第 9–49 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/81_blackwell_gemm_blockwise/README.md?plain=1#L9-L49)

<a id="profiler"></a>

## 从 profiler 名字找回实际配置

原示例 8192³ 将 scale_vec_size_m/n/k 设为 1/128/128，并显式关闭验证。单有时长不能据以判正确。另一个名字中的 64x128f32xe4m3 和 1x128f32xe4m3 分别描述 A、B 的 FP32 scale 及其二维粒度、E4M3 payload。其 epilogue 以 FP32 计算，C/D 为 FP16；MMA tile 64×128×128、cluster 1×1×1、1SM，A/B/C/D 皆列主序，major mode 对齐 16 个元素。无需 beta*C 时可选择 C=void。 [定版文档第 58–89 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/81_blackwell_gemm_blockwise/README.md?plain=1#L58-L89)

<a id="transpose"></a>

## M 很小时怎样避免空算

若所选矩阵指令最小 M 为 64，而该路径有更窄的 N，考虑改算转置问题 Dᵀ=α BᵀAᵀ+β Cᵀ。除了交换 M/N 和矩阵角色，也必须交换两个 scale 的 M/N 粒度。原 A 行主、B 列主、D 行主的例子，转置后左矩阵仍为行主、右矩阵列主、输出变成列主。原 scale M=1、N=128 要随之改成 M=128、N=1。取不对称 scale 的合成输入验证，否则误交换很难在均匀数据中暴露。 [定版文档第 91–104 行](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/81_blackwell_gemm_blockwise/README.md?plain=1#L91-L104)

[返回Blockwise GEMM 专题](b300-blockscaled-gemm-layout.md#scale-layout) · [GPU Wiki 目录](../../README.md)

<a id="r16-scale-layout-pair"></a>

### SM90 Hopper 软件 FP8 blockwise 怎样取两端的 scale 粒度？

e8 的 cooperative/ptr-array、pingpong/ptr-array 指定分支还要满足 A 不走 RMEM。A/B 布局各用一个普通矩阵 layout 和一个 scale layout；两端 scale layout 解指针后 depth=2，K 组长相同；M/N 组长分别整除 tile 的 M/N，另有 FP8 与 TMA 对齐等要求。

在 e8 锁版头，以 E4M3、row-A/column-B、各16元素对齐、tile=128³、cluster=(1,2,1)、A/B 的 K 组长皆128，得 M=128、N=1、K=128。只换 B 的 K=64，nvcc 在 K 相等断言拒绝。

[选择器、nested layout 和 K 约束](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/builders/sm90_gmma_builder.inl#L1064-L1108) · [FP8](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/builders/sm90_gmma_builder.inl#L1110-L1123) · [M/N 整除、阶段计算](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/builders/sm90_gmma_builder.inl#L1149-L1156) · [完整示例 67 的 layout pair 与 schedule](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling.cu#L122-L159)

<a id="r16-scale-schedule-static"></a>

### df18 的 M 粒度为零是什么意思？

df18 Hopper 软件 block scaling 从 schedule 的 ScaleGranularityM/N 和 ScalePromotionInterval 取值，M 或 N 为零时分别用整个 tile.M 或 tile.N。e8 中旧 schedule 名是非模板类型别名，scale 布局成为实参。

df18 的 KernelTmaWarpSpecializedCooperativeFP8BlockScaledAccum<0,1>、tile 128³ 真编译得 M=128、N=1。直接按字面把 M=0 放进模型会得到错误的除数。

[模板默认含义](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cutlass/gemm/dispatch_policy.hpp#L119-L135) · [schedule 成员来源](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cutlass/gemm/collective/builders/sm90_gmma_builder.inl#L1064-L1075) · [0 解成 tile 轴](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cutlass/gemm/collective/builders/sm90_gmma_builder.inl#L1118-L1131) · [该版例 67](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/examples/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling/67_hopper_fp8_warp_specialized_gemm_with_blockwise_scaling.cu#L122-L151) · [新头旧名是 alias](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/dispatch_policy.hpp#L128-L138)

<a id="r16-scale-stage"></a>

### 两端 scale 已对齐，还能直接指定 3 个 stage 吗？

e8 的此 SM90 blockwise builder 调 compute_stage_count_with_blockwise_scale，其可见签名接 StageCountAutoCarveout<b>，每 stage 的 A/B payload 和本 tile 两端 scale 占用均入预算，再计 128 B 向上对齐与 pipeline 存储。

其余参数完全相同，StageCountAutoCarveout<0> 可实例化，改 StageCount<3> 就在 stage helper 的实参匹配处编译失败。0 是 carveout bytes，此处不是 stage 数。

[stage helper 实参类型与字节公式](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/builders/sm90_gmma_builder.inl#L87-L106) · [实际调用](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/collective/builders/sm90_gmma_builder.inl#L1149-L1156)
