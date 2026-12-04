# Blackwell GEMM · 按乘数表示和布局选择对齐

先选稠密或稀疏、是否使用 scale，再选 A、B 的准确类型。下文 A×B 只压缩经原逐行验证的完整矩形；两组参数是有序的。A 或 B 为窄格式时，其 N-major、K-major 的对齐要求可不同，单位是元素而非字节。选出 kind 与布局后，再进入 [按同一输入找 MMA tile](blackwell-mainloop-tiles.md)。

## 常规 MMA：输入与对齐

| 实际出现的 A × B 类型组合 | 稠密性 | A/B 布局 | A / B 元素对齐 | kind | 原版本 |
|---|---|---|---|---|---|
| <a id="alignment-8b8fa61d8dbb"></a>{int8_t} × {int8_t}；{uint8_t} × {uint8_t} | Dense | TN, NN, NT, TT | 16 / 16 | `i8` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L82) 等 3 个定版正文 |
| <a id="alignment-5acfc0aa04fb"></a>{tfloat32_t} × {tfloat32_t} | Dense | TN, NN, NT, TT | 4 / 4 | `tf32` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L79) 等 3 个定版正文 |
| <a id="alignment-8e37b9421206"></a>{bfloat16_t} × {bfloat16_t}；{half_t} × {half_t} | Dense | TN, NN, NT, TT | 8 / 8 | `f16` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L80) 等 3 个定版正文 |
| <a id="alignment-7b8ca5a34971"></a>{int8_t} × {int8_t}；{uint8_t} × {uint8_t} | Sparse | TN, NN, NT, TT | 16 (N) / 32 (T) / 16 | `i8` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L87) 等 3 个定版正文 |
| <a id="alignment-1cc089156580"></a>{tfloat32_t} × {tfloat32_t} | Sparse | TN, NN, NT, TT | 4  (N) / 8 (T) / 4 | `tf32` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L84) 等 3 个定版正文 |
| <a id="alignment-050c0e78e192"></a>{bfloat16_t} × {bfloat16_t}；{half_t} × {half_t} | Sparse | TN, NN, NT, TT | 8  (N) / 16 (T) / 8 | `f16` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L85) 等 3 个定版正文 |

## 不带 block scale 的窄精度 MMA：输入与对齐

| 实际出现的 A × B 类型组合 | 稠密性 | A/B 布局 | A / B 元素对齐 | kind | 原版本 |
|---|---|---|---|---|---|
| <a id="alignment-293b1d8afbd4"></a>{float4_t, float6_t} × {float4_t, float6_t} | Dense | TN, NN, NT, TT | 128 / 128 | `f8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L101) 等 3 个定版正文 |
| <a id="alignment-720c4e81c2ac"></a>{float4_t, float6_t} × {float8_t} | Dense | TN, NN, NT, TT | 128 / 16 | `f8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L104) 等 3 个定版正文 |
| <a id="alignment-686f4cdf01cf"></a>{float8_t} × {float4_t, float6_t} | Dense | TN, NN, NT, TT | 16 / 128 | `f8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L105) 等 3 个定版正文 |
| <a id="alignment-d3871f4cae7a"></a>{float8_t} × {float8_t} | Dense | TN, NN, NT, TT | 16 / 16 | `f8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L109) 等 3 个定版正文 |
| <a id="alignment-5a40e410495c"></a>{float4_t, float6_t} × {float4_t, float6_t} | Sparse | TN, NN, NT, TT | 128 (N) / 256 (T) / 128 | `f8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L110) 等 3 个定版正文 |
| <a id="alignment-e9b99c1125df"></a>{float4_t, float6_t} × {float8_t} | Sparse | TN, NN, NT, TT | 128 (N) / 256 (T) / 16 | `f8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L113) 等 3 个定版正文 |
| <a id="alignment-97d44e84c9c5"></a>{float8_t} × {float4_t, float6_t} | Sparse | TN, NN, NT, TT | 16  (N) / 32  (T) / 128 | `f8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L114) 等 3 个定版正文 |
| <a id="alignment-f54830078c17"></a>{float8_t} × {float8_t} | Sparse | TN, NN, NT, TT | 16  (N) / 32  (T) / 16 | `f8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L118) 等 3 个定版正文 |

## 带 block scale 的窄精度 MMA：输入与对齐

| 实际出现的 A × B 类型组合 | 稠密性 | A/B 布局 | A / B 元素对齐 | kind | 原版本 |
|---|---|---|---|---|---|
| <a id="alignment-94590d6ed3ce"></a>{mx_float4_t} × {mx_float4_t} | Dense | TN | 32 / 32 | `mxf4, mxf4nvf4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L125) 等 3 个定版正文 |
| <a id="alignment-e67ca706c2f7"></a>{nv_float4_t} × {nv_float4_t} | Dense | TN | 32 / 32 | `mxf4nvf4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L124) 等 3 个定版正文 |
| <a id="alignment-5c74e7ec0856"></a>{mx_float4_t, mx_float6_t} × {mx_float4_t, mx_float6_t} | Dense | TN, NN, NT, TT | 128 / 128 | `mxf8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L126) 等 3 个定版正文 |
| <a id="alignment-6f93bc139539"></a>{mx_float4_t, mx_float6_t} × {mx_float8_t} | Dense | TN, NN, NT, TT | 128 / 16 | `mxf8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L129) 等 3 个定版正文 |
| <a id="alignment-990fa96a17f2"></a>{mx_float8_t} × {mx_float4_t, mx_float6_t} | Dense | TN, NN, NT, TT | 16 / 128 | `mxf8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L130) 等 3 个定版正文 |
| <a id="alignment-4e1cd4ff9d01"></a>{mx_float8_t} × {mx_float8_t} | Dense | TN, NN, NT, TT | 16 / 16 | `mxf8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L134) 等 3 个定版正文 |
| <a id="alignment-0c1fd676c877"></a>{mx_float4_t} × {mx_float4_t} | Sparse | TN | 32  (N) / 64  (T) / 32 | `mxf4, mxf4nvf4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L136) 等 3 个定版正文 |
| <a id="alignment-6aa513a5f804"></a>{nv_float4_t} × {nv_float4_t} | Sparse | TN | 32  (N) / 64  (T) / 32 | `mxf4nvf4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L135) 等 3 个定版正文 |
| <a id="alignment-a7f043bf6784"></a>{mx_float4_t, mx_float6_t} × {mx_float4_t, mx_float6_t} | Sparse | TN, NN, NT, TT | 128 (N) / 256 (T) / 128 | `mxf8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L137) 等 3 个定版正文 |
| <a id="alignment-2e633db8902a"></a>{mx_float4_t, mx_float6_t} × {mx_float8_t} | Sparse | TN, NN, NT, TT | 128 (N) / 256 (T) / 16 | `mxf8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L140) 等 3 个定版正文 |
| <a id="alignment-248293af1178"></a>{mx_float8_t} × {mx_float4_t, mx_float6_t} | Sparse | TN, NN, NT, TT | 16  (N) / 32  (T) / 128 | `mxf8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L141) 等 3 个定版正文 |
| <a id="alignment-1c0050de7f20"></a>{mx_float8_t} × {mx_float8_t} | Sparse | TN, NN, NT, TT | 16  (N) / 32  (T) / 16 | `mxf8f6f4` | [代表 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L145) 等 3 个定版正文 |

[返回Blackwell GEMM 专题](b300-blockscaled-gemm-layout.md#versioned-sources) · [GPU Wiki 目录](../../README.md)

## 选 payload 时先数逻辑位宽

有符号格式的总位数包含符号位；unsigned scale 和运行时选择的类型有独立意义。数据位宽与 scale 元数据、函数对齐和物理访存分开计。

| 原类型 | 指数位 | 尾数位 | 有符号 | 总位数 | 来源 |
|---|---|---|---|---|---|
| <a id="format-float-e4m3-t"></a>`float_e4m3_t` | 4 | 3 | Yes | 8 | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L45-L47) |
| <a id="format-float-e5m2-t"></a>`float_e5m2_t` | 5 | 2 | Yes | 8 | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L45-L48) |
| <a id="format-float-e2m3-t"></a>`float_e2m3_t` | 2 | 3 | Yes | 6 | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L45-L49) |
| <a id="format-float-e3m2-t"></a>`float_e3m2_t` | 3 | 2 | Yes | 6 | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L45-L50) |
| <a id="format-float-e2m1-t"></a>`float_e2m1_t` | 2 | 1 | Yes | 4 | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L45-L51) |
| <a id="format-float-ue8m0-t-1"></a>`float_ue8m0_t[^1]` | 8 | 0 | No | 8 | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L45-L52) |
| <a id="format-float-ue4m3-t-1"></a>`float_ue4m3_t[^1]` | 4 | 3 | No | 8 | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L45-L53) |
| <a id="format-mx-float8-t-any-f8type"></a>`mx_float8_t\<Any F8type\>` | — | — | — | — | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L60-L62) |
| <a id="format-mx-float6-t-any-f6type"></a>`mx_float6_t\<Any F6Type\>` | — | — | — | — | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L60-L63) |
| <a id="format-mx-float4-t"></a>`mx_float4_t` | — | — | — | — | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L60-L64) |
| <a id="format-nv-float4-t"></a>`nv_float4_t` | — | — | — | — | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L60-L65) |

## Blackwell SM100 GEMMs 的相对 Tensor Core 口径

倍率保留原比较对象及累加精度；不能把 Hopper、Ada 或另一种格式的分母移作本机 kernel 的 wall-time 速度比。

| 指令族 | 原相对基线 | 该行输入或布局 | 原表 |
|---|---|---|---|
| <a id="relative-8155a95c"></a>`tcgen05.mma(.sp).cta_group::[1&#124;2].kind::tf32` | `2x Hopper Tf32 Tensor Core` | A={tf32}, B={tf32}, TN, NT, TT, NN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L12-L14) |
| <a id="relative-90e93249"></a>`tcgen05.mma(.sp).cta_group::[1&#124;2].kind::f16` | `2x Hopper Fp16 Tensor Core` | A={f16}, B={f16}, A={bf16}, B={bf16}, TN, NT, TT, NN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L12-L15) |
| <a id="relative-2d845b71"></a>`tcgen05.mma(.sp).cta_group::[1&#124;2].kind::i8` | `2x Hopper I8 Tensor Core` | A={i8}, B={i8}, A={u8}, B={u8}, TN, NT, TT, NN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L12-L16) |
| <a id="relative-5efc885b"></a>`tcgen05.mma(.sp).cta_group::[1&#124;2].kind::f8f6f4` | `2x Hopper Fp8 Tensor Core` | A={f4,f6,f8}, B={f4,f6,f8}, TN, NT, TT, NN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L12-L17) |
| <a id="relative-d447f9b6"></a>`tcgen05.mma(.sp).cta_group::[1&#124;2].kind::mxf8f6f4.block_scale` | `2x Hopper Fp8 Tensor Core` | TN, NT, TT, NN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L12-L18) |
| <a id="relative-a3c1ca36"></a>`tcgen05.mma(.sp).cta_group::[1&#124;2].kind::mxf4.block_scale` | `4x Hopper Fp8 Tensor Core` | A={mxf4}, B={mxf4}, TN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L12-L19) |
| <a id="relative-59493121"></a>`tcgen05.mma(.sp).cta_group::[1&#124;2].kind::mxf4nvf4.block_scale.scale_vec_size::[2X&#124;4X]` | `4x Hopper Fp8 Tensor Core` | A={mxf4}, B={mxf4}, A={nvf4}, B={nvf4}, TN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L12-L20) |

## Blackwell SM120 GEMMs 的相对 Tensor Core 口径

倍率保留原比较对象及累加精度；不能把 Hopper、Ada 或另一种格式的分母移作本机 kernel 的 wall-time 速度比。

| 指令族 | 原相对基线 | 该行输入或布局 | 原表 |
|---|---|---|---|
| <a id="relative-1ae6c5f0"></a>`mma.sync.aligned.kind::f8f6f4` | `1x Ada Fp8 Tensor Core(2x for FP32 accumulator)` | A={f4,f6,f8}, B={f4,f6,f8}, TN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L661-L663) |
| <a id="relative-a8b1b2bd"></a>`mma.sync.aligned.kind::mxf8f6f4.block_scale` | `1x Ada Fp8 Tensor Core(2x for FP32 accumulator)` | A={mxf4,mxf6,mxf8}, B={mxf4,mxf6,mxf8}, TN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L661-L664) |
| <a id="relative-370639d5"></a>`mma.sync.aligned.kind::mxf4.block_scale` | `2x Ada Fp8 Tensor Core(4x for FP32 accumulator)` | A={mxf4}, B={mxf4}, TN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L661-L665) |
| <a id="relative-25c8b8de"></a>`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::[2X&#124;4X]` | `2x Ada Fp8 Tensor Core(4x for FP32 accumulator)` | A={mxf4}, B={mxf4}, A={nvf4}, B={nvf4}, TN | [定版示例](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/blackwell_functionality.md?plain=1#L661-L666) |

<a id="arch-case-6de06e04b2c3"></a>

### 从 254 到 1476 TFLOP/s，哪个阶段真的改变了什么？

同一旧 B200 教程记录起点约 254、swizzle 后 695、流水 940、warp specialization 1209、双 CTA 1302、持久 1476，对照 cuBLAS 约 1507 TFLOP/s。后两项比值 1476/1507≈97.94%；各步改变不同的资源与依赖。host tensor map、transaction bytes、core-matrix 的 base/LBO/SBO、swizzle、K 环、producer/consumer 与 grid 遍历要逐步核。只有作者记载和构建示例，未见同次 NCU 原采样，不能将整段增益归给最后一个开关。 其旧 v1 254/1507≈16.86%，v2 695/1507≈46.12%，v3/v4/v5 分别约 62.38%、80.23%、86.40%。这四个比值都沿 1507 TFLOP/s 的同一作者参照。

[旧章 blackwell-tcgen05-gemm-from-scratch L3–355](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L3-L355) · [固定源码 01_mma_sm100.cu L261](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L261-L269)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>mbarrier.init.shared::cta.b64 &#91;%0&#93;, %1</code> | 针对 mbarrier 的 init.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L93](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L93-L98) |
| <code>mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, &#91;%0&#93;, %1</code> | 针对 mbarrier 的 arrive.expect_tx.release.cta.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L100](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L100-L114) |
| <code>mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, &#91;%0&#93;, %1, %2</code> | 针对 mbarrier 的 try_wait.parity.acquire.cta.shared::cta.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L120](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L120-L132) |
| <code>bra.uni DONE</code> | 分支到指定标签，可由谓词保护。 | [L120](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L120-L132) |
| <code>bra.uni LAB_WAIT</code> | 分支到指定标签，可由谓词保护。 | [L120](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L120-L132) |
| <code>tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, &#91;%8&#93;</code> | TMEM → 寄存器。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L194](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L194-L206) |

</details>

<a id="arch-case-6a61acbce1f1"></a>

### 第一次 MMA 和最后一次 TMEM 读出要分别做什么？

按 tile 与地址空间构建 TiledMMA 的 A/B descriptor、绑定累加器 TMEM 基址。第一块将 accumulate 设为覆盖，随后的 K-block 合入同一累加器。最后等待 MMA 后用与 accumulator layout 匹配的 TMEM→RMEM atom；读出完成后才能应用缩放和写回。每 lane 的结果分布与提交 MMA 的 elected 线程不同。

[旧章 blackwell-tcgen05-gemm-from-scratch L141–166](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L141-L166) · [旧章 cute-cutlass-blackwell-tensor-core-programming L55–102](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cute-cutlass-blackwell-tensor-core-programming.md?plain=1#L55-L102) · [固定源码 01_mma_sm100.cu L261](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/cute/tutorial/blackwell/01_mma_sm100.cu#L261-L269)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 &#91;%0&#93;, %1</code> | TMEM 分配、释放或交还分配权中的 alloc。变体的 tile/宽度、CTA group 和同步限定取本行的完整拼写。 | [L159](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/blackwell-tcgen05-gemm-from-scratch.md?plain=1#L159-L166) |

</details>

<a id="arch-case-4a178d9ea12d"></a>

### Grouped、block scale 与 im2col 在 builder 中分别改哪个槽？

3.x 的 mainloop 可分别选择 Sm100TmaUmmaWarpSpecialized、其 block-scaled 版本、支持指针数组的 grouped 版本或二者组合。卷积 im2col 另有算子和 stride 映射；fast emulated FP32 与原生 FP32 不是同一种计算。epilogue builder 要与存储/scale/fusion 类型、shared carveout 相容。GemmUniversal 组装 mainloop/epilogue/scheduler，device adapter 的 Arguments 传实际指针、layout、workspace。由 schedule tag 成功组装不能推出实机已运行。

[旧章 cute-cutlass-blackwell-tensor-core-programming L108–195](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/cutedsl/cute-cutlass-blackwell-tensor-core-programming.md?plain=1#L108-L195) · [固定源码 gemm_api_3x.md L115](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/gemm_api_3x.md?plain=1#L115-L123)
