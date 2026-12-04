# E50032　张量入口的输入拒绝条件

先按该 routine 的 rank、dtype、device 与实际 stride 逐个核 host guard。仅要求最后一维 stride=1 与要求整个张量 contiguous 有不同接受集合。用一块 [5,8] 存储取 [:, :4] 得 shape [5,4]、stride [8,1]，可满足前者，不满足标准行主 contiguous。

适用条件为 CUDA C++，按具名调用的 guard/exception；接受该关不保证整个调用可运行。

<a id="contract"></a>

## 输入和验证

分页 KV 检 page_table dtype、有效长度、page_size、head 映射和输出容量；量化 GEMM 另外检查 packed 逻辑 K、scale dtype/shapes 和对齐。一个 guard 通过仍需余下的检查、工具目标和已选实现。

<a id="host-guards"></a>

## FlashInfer 页表、稀疏索引与 dtype

FlashInfer 0cb2bc9b 的 DSv4 sparse MLA 要 head_dim=512，头数属于 {8,16,32,64,128}，稀疏索引 int32、末轴至少 128 且整除 4。宽 127 和 130 分别违反下界和对齐，132 只通过这两项。SM90 的 fp8_blockscale_gemm_sm90 还需二维 input/weight、K 对齐 BLOCK_SIZE；输入已是 FP8 时，缺 input_scale、scale 是 BF16 或位于异设备均被拒。输入为 BF16 时则必须省略 input_scale。FP8 输入配 BF16 weight 直接被拒；满足 K 对齐不能使这一类型组合被接受。按函数检索 [完整条件矩阵](E50032-flashinfer-guards.tsv)。active_branch 中各外层条件须同时满足，然后按 test 判 expression 的真假。

## 相关条目

[FP8、FP4 与分组 GEMM 的缩放轴](E50007-quantized-gemm-scale-contracts.md) · [attention 形状、类型和编译特化](E50031-attention-kernel-specializations.md)
