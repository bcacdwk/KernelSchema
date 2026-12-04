# TensorOp · 从全局行列主序选择 shared 的实际布局

不能仅根据 GMEM 是 row-major 认定 shared 也是普通 row-major。矩阵乘数 A/B 可因加载指令形状与位宽选择 Congruous 或 Crosswise，累加输出 C 则可保持不同的布局。以下只在同一指令形状、元素和映射下合并角色。

| 该版指令形状 | 操作数 | 元素 | GMEM layout | SMEM layout | 原表 |
|---|---|---|---|---|---|
| <a id="layout-3adad309ba"></a>SpTensorOp 16-by-8-by-128. | C | `int32_t` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L252) |
| <a id="layout-5590dcfc9b"></a>SpTensorOp 16-by-8-by-128. | B | `int4b_t` | `ColumnMajor` | `ColumnMajorTensorOpCrosswise<4, 256>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L251) |
| <a id="layout-d5deb033e8"></a>SpTensorOp 16-by-8-by-128. | A | `int4b_t` | `RowMajor` | `RowMajorTensorOpCrosswise<4, 256>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L250) |
| <a id="layout-93b4fe108d"></a>SpTensorOp 16-by-8-by-16. | C | `float` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L228) |
| <a id="layout-e38754107c"></a>SpTensorOp 16-by-8-by-16. | B | `tfloat32_t` | `ColumnMajor` | `ColumnMajorTensorOpCrosswise<32, 32>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L227) |
| <a id="layout-65b776910c"></a>SpTensorOp 16-by-8-by-16. | A | `tfloat32_t` | `RowMajor` | `RowMajorTensorOpCrosswise<32, 32>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L226) |
| <a id="layout-96f4212744"></a>SpTensorOp 16-by-8-by-32. | C | `float` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L236) |
| <a id="layout-12b6311cae"></a>SpTensorOp 16-by-8-by-32. | B | `half_t` | `ColumnMajor` | `ColumnMajorTensorOpCrosswise<16, 64>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L235) |
| <a id="layout-f100e40215"></a>SpTensorOp 16-by-8-by-32. | A | `half_t` | `RowMajor` | `RowMajorTensorOpCrosswise<16, 64>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L234) |
| <a id="layout-bb6d3cb9ed"></a>SpTensorOp 16-by-8-by-64. | C | `int32_t` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L244) |
| <a id="layout-7439527c12"></a>SpTensorOp 16-by-8-by-64. | B | `int8_t` | `ColumnMajor` | `ColumnMajorTensorOpCrosswise<8, 128>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L243) |
| <a id="layout-a8b5230ea7"></a>SpTensorOp 16-by-8-by-64. | A | `int8_t` | `RowMajor` | `RowMajorTensorOpCrosswise<8, 128>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L242) |
| <a id="layout-e0ceabcf71"></a>TensorOp 16-by-8-by-16. | C | `float` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L169) |
| <a id="layout-1933651555"></a>TensorOp 16-by-8-by-16. | C | `half_t` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L168) |
| <a id="layout-c743a747ba"></a>TensorOp 16-by-8-by-16. | A | `half_t, bfloat16_t` | `ColumnMajor` | `ColumnMajorTensorOpCongruous<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L164) |
| <a id="layout-5822e04b70"></a>TensorOp 16-by-8-by-16. | B | `half_t, bfloat16_t` | `ColumnMajor` | `ColumnMajorTensorOpCrosswise<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L166) |
| <a id="layout-442c6244ad"></a>TensorOp 16-by-8-by-16. | B | `half_t, bfloat16_t` | `RowMajor` | `RowMajorTensorOpCongruous<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L167) |
| <a id="layout-d5474d4cb0"></a>TensorOp 16-by-8-by-16. | A | `half_t, bfloat16_t` | `RowMajor` | `RowMajorTensorOpCrosswise<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L165) |
| <a id="layout-ca7023da21"></a>TensorOp 16-by-8-by-32. | C | `int32_t` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L195) |
| <a id="layout-c23518ac44"></a>TensorOp 16-by-8-by-32. | B | `int8_t` | `ColumnMajor` | `ColumnMajorTensorOpCongruous<8>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L194) |
| <a id="layout-955701e283"></a>TensorOp 16-by-8-by-32. | A | `int8_t` | `RowMajor` | `RowMajorTensorOpCrosswise<8>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L193) |
| <a id="layout-82b93ec60e"></a>TensorOp 16-by-8-by-64. | C | `int32_t` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L211) |
| <a id="layout-f78fdcf027"></a>TensorOp 16-by-8-by-64. | B | `int4b_t` | `ColumnMajor` | `ColumnMajorTensorOpCongruous<4>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L210) |
| <a id="layout-4d9671b0fd"></a>TensorOp 16-by-8-by-64. | A | `int4b_t` | `RowMajor` | `RowMajorTensorOpCrosswise<4>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L209) |
| <a id="layout-ee3efc443f"></a>TensorOp 16-by-8-by-8. | C | `float` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L147) |
| <a id="layout-2bdd589871"></a>TensorOp 16-by-8-by-8. | A | `half_t` | `ColumnMajor` | `ColumnMajorTensorOpCongruous<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L142) |
| <a id="layout-8d989982f2"></a>TensorOp 16-by-8-by-8. | B | `half_t` | `ColumnMajor` | `ColumnMajorTensorOpCrosswise<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L144) |
| <a id="layout-17d3ef5b39"></a>TensorOp 16-by-8-by-8. | C | `half_t` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L146) |
| <a id="layout-b2843cef22"></a>TensorOp 16-by-8-by-8. | B | `half_t` | `RowMajor` | `RowMajorTensorOpCongruous<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L145) |
| <a id="layout-3cc5fbb885"></a>TensorOp 16-by-8-by-8. | A | `half_t` | `RowMajor` | `RowMajorTensorOpCrosswise<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L143) |
| <a id="layout-e4256a06de"></a>TensorOp 16-by-8-by-8. | A | `tfloat32_t` | `ColumnMajor` | `ColumnMajorTensorOpCongruous<32>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L153) |
| <a id="layout-cea6403e2a"></a>TensorOp 16-by-8-by-8. | B | `tfloat32_t` | `ColumnMajor` | `ColumnMajorTensorOpCrosswise<32>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L155) |
| <a id="layout-441dd9b6b6"></a>TensorOp 16-by-8-by-8. | B | `tfloat32_t` | `RowMajor` | `RowMajorTensorOpCongruous<32>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L156) |
| <a id="layout-f3209a3f4b"></a>TensorOp 16-by-8-by-8. | A | `tfloat32_t` | `RowMajor` | `RowMajorTensorOpCrosswise<32>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L154) |
| <a id="layout-51f71f15aa"></a>TensorOp 8-by-8-by-128. | B | `bin1_t` | `ColumnMajor` | `ColumnMajorTensorOpCongruous<4>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L218) |
| <a id="layout-f16fe452f9"></a>TensorOp 8-by-8-by-128. | A | `bin1_t` | `RowMajor` | `RowMajorTensorOpCrosswise<4>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L217) |
| <a id="layout-6192902236"></a>TensorOp 8-by-8-by-128. | C | `int32_t` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L219) |
| <a id="layout-021c20f6b9"></a>TensorOp 8-by-8-by-16. | C | `int32_t` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L187) |
| <a id="layout-6a7b6a3b10"></a>TensorOp 8-by-8-by-16. | B | `int8_t` | `ColumnMajor` | `ColumnMajorTensorOpCongruous<8>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L186) |
| <a id="layout-13066b2ada"></a>TensorOp 8-by-8-by-16. | A | `int8_t` | `RowMajor` | `RowMajorTensorOpCrosswise<8>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L185) |
| <a id="layout-65142b93e5"></a>TensorOp 8-by-8-by-32. | C | `int32_t` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L203) |
| <a id="layout-7ba8290d88"></a>TensorOp 8-by-8-by-32. | B | `int4b_t` | `ColumnMajor` | `ColumnMajorTensorOpCongruous<4>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L202) |
| <a id="layout-a52ba03f8c"></a>TensorOp 8-by-8-by-32. | A | `int4b_t` | `RowMajor` | `RowMajorTensorOpCrosswise<4>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L201) |
| <a id="layout-5bd3e03dd5"></a>TensorOp 8-by-8-by-4. | A | `double` | `ColumnMajor` | `ColumnMajorTensorOpCongruous<64>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L175) |
| <a id="layout-8ffe9f05ae"></a>TensorOp 8-by-8-by-4. | B | `double` | `ColumnMajor` | `ColumnMajorTensorOpCrosswise<64>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L177) |
| <a id="layout-34e50a88ef"></a>TensorOp 8-by-8-by-4. | C | `double` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L179) |
| <a id="layout-6327ee480e"></a>TensorOp 8-by-8-by-4. | B | `double` | `RowMajor` | `RowMajorTensorOpCongruous<64>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L178) |
| <a id="layout-b1b665e9a1"></a>TensorOp 8-by-8-by-4. | A | `double` | `RowMajor` | `RowMajorTensorOpCrosswise<64>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L176) |
| <a id="layout-d1751ed75f"></a>TensorOp 8-by-8-by-4. | C | `float` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L136) |
| <a id="layout-e1863f88c7"></a>TensorOp 8-by-8-by-4. | A | `half_t` | `ColumnMajor` | `ColumnMajorVoltaTensorOpCongruous<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L131) |
| <a id="layout-ec7c3715e0"></a>TensorOp 8-by-8-by-4. | B | `half_t` | `ColumnMajor` | `ColumnMajorVoltaTensorOpCrosswise<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L133) |
| <a id="layout-4b01470159"></a>TensorOp 8-by-8-by-4. | C | `half_t` | `RowMajor` | `RowMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L135) |
| <a id="layout-bca5e9e401"></a>TensorOp 8-by-8-by-4. | B | `half_t` | `RowMajor` | `RowMajorVoltaTensorOpCongruous<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L134) |
| <a id="layout-16581df801"></a>TensorOp 8-by-8-by-4. | A | `half_t` | `RowMajor` | `RowMajorVoltaTensorOpCrosswise<16>` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L132) |
| <a id="layout-3772311176"></a>WmmaTensorOp (all matrix sizes and data types). | A,B,C | 由原运算类型给定 | `RowMajor, ColumnMajor` | `RowMajor, ColumnMajor` | [原行 e8ecfad7](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/functionality.md?plain=1#L276) |

[返回TensorOp 专题](layout-and-architecture-compatibility.md#major) · [GPU Wiki 目录](../../README.md)

<a id="bank-example"></a>

### 128 B 行距下，旧教程的 XOR 把第 1 行移了几个 bank？

取旧例 8 行、行宽 64 个 half、列 0、32 个 4 B bank。未改地址时各行首址为 128 B 的整数倍，均落在 bank 0。代入文中 offset XOR ((row & 7) << 4) 后，第 0…7 行的 bank 依次为 0、4、8、12、16、20、24、28。第 1 行移动四个 bank。更宽的指令需按实际事务和广播规则分析；32/64/128 B swizzle 由 tensor map 和消费 atom 的合法组合选择。内部授权旧树 `ebce3d75`，原文件 `swizzling.md`，第 20–83 行。

<a id="arch-case-82fab25b6682"></a>

### 为何 32 行转置会撞 bank，而读取同一字可能广播？

以 32 个 4 B bank、32 位字为例，bank=(byte_address/4) mod 32。32 个线程按 stride=32 个 float 读同一列会访问同一 bank 的 32 个不同字；所有线程读取同一字则是广播。64-bit/128-bit 或矩阵指令按实际拆分的事务与 lane 布局分析。把 bank 说成 32 B 的旧表述应改为 bank 数 32、示例 bank 宽 4 B。

[旧章 swizzling L3–152](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/techniques/swizzling.md?plain=1#L3-L152) · [旧章 smem-swizzling-bank-conflicts L5–109](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/smem-swizzling-bank-conflicts.md?plain=1#L5-L109) · [固定源码 swizzle.hpp L53](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/swizzle.hpp#L53-L61)

<a id="arch-case-d7c4ba30069c"></a>

### 分配 shared float tile[32][33] 多花多少？

每行加一个 float，32×32→32×33，多 128 B，占原数组 3.125%；列访问的 stride 从 32 变 33，bank index 每 lane 递增 1。padding 改实际分配和 stride，写方读方要用同一布局。异或 swizzle 则改变地址置换，可在合适布局中不增加元素数，两者的条件不同。

[旧章 smem-swizzling-bank-conflicts L116–159](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/smem-swizzling-bank-conflicts.md?plain=1#L116-L159)

<a id="arch-case-0c8ca680a603"></a>

### B128 与 B128_32B 保留多少个低地址位？

Swizzle<3,4,3> 用第 7–9 位异或 4–6 位，保留低四位。例 FP16[8][64] 的地址为 128·row+2·col；对 col=0，八行原 bank 均为 0，变换后为 0、4、8、12、16、20、24、28。B128_32B 对应 <2,5,2>，保留低五位。TMA layout 与 MMA/shared 读方要表达相同置换，否则数据即使无 bank conflict 也会读错。合法的无 swizzle、32/64/128 B 选择视描述符及指令而定。

[旧章 smem-swizzling-bank-conflicts L163–398](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/smem-swizzling-bank-conflicts.md?plain=1#L163-L398) · [固定源码 swizzle.hpp L53](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cute/swizzle.hpp#L53-L61)
