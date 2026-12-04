# B200 · FlashInfer 0.6.2 的算子计时窗口

每个 run 的日志均打印 NVIDIA_B200、FlashInfer 0.6.2，参数为 5 次 dry run、30 次迭代、种子 42。中位数和标准差单位为 ms；TFLOP/s 与 TB/s 使用作者为该例程定义的运算量和问题字节数。采集的 HBM 字节量需独立的设备计数。CSV 的 use_cupti=True 对应同窗日志初始 Namespace 的 False；固定源码在解析后默认启用 CUPTI。每行可查原命令、运行参数与打印精度。表中 0 是原值，打印成 0.000 的标准差保留 CSV 中的高精度值。

[计时后端默认值](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/flashinfer_benchmark.py#L286-L300) · [GEMM 的问题规模与分母](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/routines/gemm.py#L380-L393) · [采样计量](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/routines/sampling.py#L291-L302) · [FlashInfer Apache 2.0](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/LICENSE#L1-L4) · [B200 卡档](../../../hardware/nvidia/B200_hardware_datasheet.md) · [注意力计时、失败与回退](../../../programming/cuda-cpp/attention-measurement-windows.md#b200-rejected)

## FP8 矩阵乘如何按相同输入比较后端？

对同一个 B=64、M=4、N=1024、K=7168 的 FP8 BMM，cuDNN、cuBLAS、CUTLASS 的中位数分别是 0.084528、0.084641、0.086208 ms。后两种 groupwise 例程改了 M 和缩放方式，另作工况。

### bmm_fp8

共同 CSV 参数为 n=1024，batch_size=64，input_dtype=torch.float8_e4m3fn，out_dtype=torch.bfloat16，m=4，k=7168。

同行变更／参考开关：refcheck=True。

| 后端与工况 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- |
| <a id="fi-row-15"></a>cudnn | 0.0845280000 | 0.000442383073 | 44.4597812 | 0.0872716260 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L15) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L101-L114) |
| <a id="fi-row-16"></a>cublas | 0.084641 | 0.000445384807 | 44.4004251 | 0.0871551140 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L16) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L101-L115) |
| <a id="fi-row-17"></a>cutlass | 0.0862085 | 0.000424943140 | 43.5931072 | 0.0855704020 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L17) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L101-L116) |

### gemm_fp8_nt_groupwise

共同 CSV 参数为 n=1024，tile_size=128，scale_major_mode=MN，mma_sm=1，batch_size=1，input_dtype=fp8_e4m3，out_dtype=torch.bfloat16，m=16，k=7168。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-18"></a>cutlass | refcheck=True | 0.016048 | 0.000118207652 | 14.6361555 | 0.466568295 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L18) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L117-L128) |

### group_gemm_fp8_nt_groupwise

共同 CSV 参数为 n=1024，group_size=2，tile_size=128，scale_major_mode=MN，mma_sm=1，batch_size=1，input_dtype=fp8_e4m3，out_dtype=torch.bfloat16，m=16，k=7168。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-19"></a>cutlass | refcheck=True | 0.0228325 | 0.000197622898 | 20.5742712 | 0.655862302 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L19) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L129-L141) |

## 专家路由和权重格式怎样改变 MoE 的计时窗口？

先对齐 token 数、专家数、top-k 与路由方式，再看精度、分片和量化位置。两组 TRT-LLM FP4 虽用相同的 case tag，实际专家数和路由都变了。

### trtllm_fp4_block_scale_moe

共同 CSV 参数为 num_tokens=1024，intermediate_size=1024，top_k=8，routed_scaling_factor=2.5，local_expert_offset=0，use_shuffled_weight=True，weight_layout=0，use_routing_scales_on_input=False，weight_dtype=torch.bfloat16，gated_act=swiglu，hidden_size=1024，input_dtype=torch.bfloat16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-26"></a>trtllm · trtllm_moe_sample | num_experts=256，n_group=8，topk_group=4，local_num_experts=256，routing_method=deepseek_v3，use_routing_bias=True；refcheck=False | 0.131376 | 0.000772055643 | 392.306110 | 3.47643697 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L26) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L175-L186) |
| <a id="fi-row-27"></a>trtllm · trtllm_moe_sample | num_experts=128，local_num_experts=128，routing_method=renormalize_naive，use_routing_bias=False；refcheck=False | 0.0968960000 | 0.000823255195 | 531.906452 | 2.36791546 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L27) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L187-L198) |

### trtllm_fp8_block_scale_moe

共同 CSV 参数为 num_tokens=1024，intermediate_size=1024，num_experts=256，top_k=8，n_group=8，topk_group=4，routed_scaling_factor=2.5，local_expert_offset=0，local_num_experts=256，routing_method=deepseek_v3，use_shuffled_weight=True，weight_layout=0，use_routing_bias=True，use_routing_scales_on_input=False，weight_dtype=torch.bfloat16，hidden_size=1024，input_dtype=torch.bfloat16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-28"></a>trtllm · trtllm_moe_sample | refcheck=False | 0.303024500 | 0.00174124633 | 170.083962 | 2.67140337 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L28) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L199-L210) |

### trtllm_fp8_per_tensor_scale_moe

共同 CSV 参数为 num_tokens=1024，intermediate_size=1024，num_experts=128，top_k=1，routed_scaling_factor=2.5，local_expert_offset=0，local_num_experts=128，routing_method=llama4，use_routing_bias=True，use_routing_scales_on_input=True，weight_dtype=torch.bfloat16，hidden_size=1024，input_dtype=torch.bfloat16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-29"></a>trtllm · trtllm_moe_sample | refcheck=False | 0.092 | 0.000381245632 | 70.0266407 | 4.41370713 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L29) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L211-L222) |

### cutlass_fused_moe

共同 CSV 参数为 num_tokens=32，intermediate_size=128，top_k=2，use_shuffled_weight=False，weight_layout=0，use_routing_scales_on_input=False，weight_dtype=torch.float16，tp_rank=0，ep_rank=0，hidden_size=128，input_dtype=torch.float16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-30"></a>cutlass · cutlass_moe_base | num_experts=2，cutlass_variant=base，quantized_input=False，tp_size=1，ep_size=1；refcheck=False | 0.027808 | 0.000271681147 | 0.226246260 | 0.00766398159 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L30) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L235-L244) |
| <a id="fi-row-31"></a>cutlass · cutlass_moe_fp8_scale | num_experts=2，cutlass_variant=fp8，quantized_input=False，tp_size=1，ep_size=1；refcheck=False | 0.028432 | 0.000192735135 | 0.221280810 | 0.00389420371 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L31) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L245-L254) |
| <a id="fi-row-32"></a>cutlass · cutlass_moe_nvfp4_weights | num_experts=2，cutlass_variant=nvfp4，quantized_input=False，tp_size=1，ep_size=1；refcheck=False | 0.029984 | 0.000341667415 | 0.209827108 | 0.00219850587 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L32) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L255-L264) |
| <a id="fi-row-33"></a>cutlass · cutlass_moe_nvfp4_weights_quantized | num_experts=2，cutlass_variant=nvfp4，quantized_input=True，tp_size=1，ep_size=1；refcheck=False | 0.0283200000 | 0.000310337658 | 0.222155932 | 0.00232768362 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L33) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L265-L274) |
| <a id="fi-row-34"></a>cutlass · cutlass_moe_nvfp4_ep_tp | num_experts=8，cutlass_variant=base，quantized_input=False，tp_size=2，ep_size=4；refcheck=False | 0.026368 | 0.000292574399 | 0.238601942 | 0.0304660194 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L34) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L275-L284) |

## RMSNorm、残差与 FP8 输出怎样对齐？

同一 BF16 宽度下，普通 RMSNorm、写量化输出和带残差加法是三条不同的读写路径。每行的参考开关只代表作者请求执行的校验，标准差仍按原 ms 读。

### rmsnorm

共同 CSV 参数为 eps=1e-06，out_dtype=fp8_e4m3，is_sf_swizzled_layout=False。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-35"></a>cuda · rmsnorm_llama_hidden | batch_size=32，hidden_size=4096，input_dtype=torch.bfloat16，enable_pdl=False；refcheck=True | 0.002912 | 0.0000781201994 | 0.225054945 | 0.182857143 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L35) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L285-L293) |
| <a id="fi-row-36"></a>cuda · rmsnorm_large_hidden | batch_size=64，hidden_size=8192，input_dtype=torch.bfloat16，enable_pdl=False；refcheck=True | 0.003424 | 0.0000836869564 | 0.765607477 | 0.617271028 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L36) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L294-L302) |
| <a id="fi-row-37"></a>cuda · rmsnorm_3d_gqa | num_heads=32，batch_size=32，hidden_size=128，input_dtype=torch.bfloat16，enable_pdl=False；refcheck=True | 0.00256 | 0.0000779049563 | 0.256 | 0.2049 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L37) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L303-L311) |
| <a id="fi-row-38"></a>cuda · rmsnorm_3d_mha | num_heads=64，batch_size=16，hidden_size=128，input_dtype=torch.float16，enable_pdl=False；refcheck=True | 0.00256 | 0.0000852402878 | 0.256 | 0.2049 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L38) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L312-L320) |
| <a id="fi-row-39"></a>cuda · rmsnorm_pdl | batch_size=32，hidden_size=4096，input_dtype=torch.bfloat16，enable_pdl=True；refcheck=True | 0.002912 | 0.000113213054 | 0.225054945 | 0.182857143 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L39) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L321-L329) |

### rmsnorm_quant

共同 CSV 参数为 scale=1.0，eps=1e-06，enable_pdl=False，is_sf_swizzled_layout=False。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-40"></a>cuda · rmsnorm_quant_fp8_e4m3 | batch_size=32，hidden_size=4096，input_dtype=torch.bfloat16，out_dtype=torch.float8_e4m3fn；refcheck=True | 0.002944 | 0.0000503949292 | 0.222608696 | 0.136347826 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L40) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L330-L340) |
| <a id="fi-row-41"></a>cuda · rmsnorm_quant_large | batch_size=64，hidden_size=8192，input_dtype=torch.bfloat16，out_dtype=torch.float8_e4m3fn；refcheck=True | 0.00347150000 | 0.0000892896971 | 0.755131787 | 0.457798646 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L41) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L341-L351) |
| <a id="fi-row-42"></a>cuda · rmsnorm_quant_fp8_e5m2 | batch_size=32，hidden_size=4096，input_dtype=torch.float16，out_dtype=torch.float8_e5m2；refcheck=True | 0.002912 | 0.000101429362 | 0.225054945 | 0.137846154 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L42) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L352-L362) |

### fused_add_rmsnorm_quant

共同 CSV 参数为 scale=1.0，eps=1e-06，input_dtype=torch.bfloat16，out_dtype=torch.float8_e4m3fn，is_sf_swizzled_layout=False。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-43"></a>cuda · fused_add_rmsnorm_quant_fp8_e4m3 | batch_size=32，hidden_size=4096，enable_pdl=False；refcheck=True | 0.003232 | 0.000102543373 | 0.243326733 | 0.286415842 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L43) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L363-L374) |
| <a id="fi-row-44"></a>cuda · fused_add_rmsnorm_quant_large | batch_size=64，hidden_size=8192，enable_pdl=False；refcheck=True | 0.003936 | 0.0000617563402 | 0.799219512 | 0.936585366 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L44) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L375-L386) |
| <a id="fi-row-45"></a>cuda · fused_add_rmsnorm_quant_pdl | batch_size=32，hidden_size=4096，enable_pdl=True；refcheck=True | 0.0032 | 0.0000837124974 | 0.24576 | 0.28928 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L45) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L387-L398) |

## FP4 归一化何时能直接比较布局或融合？

固定形状后再核 scale 格式、global scale、swizzle 与激活形状。两种 add_rmsnorm_fp4quant 表项即便同名，也可能另有输出 scale factor。原命令及形状逐行列证。

### rmsnorm_fp4quant

共同 CSV 参数为 eps=1e-06，input_dtype=torch.bfloat16，enable_pdl=False。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-46"></a>cute-dsl · rmsnorm_fp4quant_nvfp4 | use_global_scale=False，batch_size=32，hidden_size=4096，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.00601650000 | 0.000153779481 | 0.108927117 | 0.0571867365 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L46) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L399-L411) |
| <a id="fi-row-47"></a>cute-dsl · rmsnorm_fp4quant_nvfp4_large | use_global_scale=False，batch_size=64，hidden_size=8192，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.006656 | 0.000105794187 | 0.393846154 | 0.204307692 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L47) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L412-L424) |
| <a id="fi-row-48"></a>cute-dsl · rmsnorm_fp4quant_nvfp4_global | use_global_scale=True，batch_size=32，hidden_size=4096，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.004512 | 0.000125889264 | 0.145248227 | 0.0762553191 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L48) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L425-L437) |
| <a id="fi-row-49"></a>cute-dsl · rmsnorm_fp4quant_nvfp4_swizzled | use_global_scale=False，batch_size=32，hidden_size=4096，out_dtype=nvfp4，is_sf_swizzled_layout=True；refcheck=False | 0.0063035 | 0.000116773327 | 0.103967637 | 0.0545830094 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L49) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L438-L450) |
| <a id="fi-row-50"></a>cute-dsl · rmsnorm_fp4quant_mxfp4 | use_global_scale=False，batch_size=32，hidden_size=4096，out_dtype=mxfp4，is_sf_swizzled_layout=False；refcheck=False | 0.005344 | 0.000217729110 | 0.122634731 | 0.0636167665 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L50) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L451-L463) |
| <a id="fi-row-51"></a>cute-dsl · rmsnorm_fp4quant_3d | num_heads=32，use_global_scale=False，batch_size=32，hidden_size=128，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.004032 | 0.000129551813 | 0.162539683 | 0.0833650794 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L51) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L464-L476) |

### add_rmsnorm_fp4quant

共同 CSV 参数为 eps=1e-06，input_dtype=torch.bfloat16，enable_pdl=False。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-52"></a>cute-dsl · add_rmsnorm_fp4quant_nvfp4 | use_global_scale=False，batch_size=32，hidden_size=4096，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.005248 | 0.000105703721 | 0.149853659 | 0.165463415 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L52) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L477-L491) |
| <a id="fi-row-53"></a>cute-dsl · add_rmsnorm_fp4quant_nvfp4_large | use_global_scale=False，batch_size=64，hidden_size=8192，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.005792 | 0.000105710133 | 0.543116022 | 0.596861878 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L53) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L492-L506) |
| <a id="fi-row-54"></a>cute-dsl · add_rmsnorm_fp4quant_nvfp4_global | use_global_scale=True，batch_size=32，hidden_size=4096，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.003616 | 0.0000885677644 | 0.217486726 | 0.240141593 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L54) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L507-L521) |
| <a id="fi-row-55"></a>cute-dsl · add_rmsnorm_fp4quant_nvfp4_swizzled | use_global_scale=False，batch_size=32，hidden_size=4096，out_dtype=nvfp4，is_sf_swizzled_layout=True；refcheck=False | 0.005536 | 0.000109422301 | 0.142057803 | 0.156855491 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L55) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L522-L536) |
| <a id="fi-row-56"></a>cute-dsl · add_rmsnorm_fp4quant_mxfp4 | use_global_scale=False，batch_size=32，hidden_size=4096，out_dtype=mxfp4，is_sf_swizzled_layout=False；refcheck=False | 0.005344 | 0.000155921879 | 0.147161677 | 0.161724551 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L56) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L537-L551) |
| <a id="fi-row-57"></a>cute-dsl · add_rmsnorm_fp4quant_3d | num_heads=32，use_global_scale=False，batch_size=32，hidden_size=128，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.003968 | 0.000134402067 | 0.198193548 | 0.216838710 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L57) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L552-L566) |
| <a id="fi-row-58"></a>cute-dsl · add_rmsnorm_fp4quant_both_sf | use_global_scale=False，batch_size=32，hidden_size=4096，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.005248 | 0.000135311148 | 0.149853659 | 0.167024390 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L58) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L567-L581) |
| <a id="fi-row-59"></a>cute-dsl · add_rmsnorm_fp4quant_both_sf_large | use_global_scale=False，batch_size=64，hidden_size=8192，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.005632 | 0.000138227928 | 0.558545455 | 0.619636364 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L59) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L582-L596) |
| <a id="fi-row-60"></a>cute-dsl · add_rmsnorm_fp4quant_both_sf_global | use_global_scale=True，batch_size=32，hidden_size=4096，out_dtype=nvfp4，is_sf_swizzled_layout=False；refcheck=False | 0.00379150000 | 0.0000935393500 | 0.207419755 | 0.231186602 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L60) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L597-L611) |
| <a id="fi-row-61"></a>cute-dsl · add_rmsnorm_fp4quant_mxfp4_both_sf | use_global_scale=False，batch_size=32，hidden_size=4096，out_dtype=mxfp4，is_sf_swizzled_layout=False；refcheck=False | 0.005376 | 0.0000977930297 | 0.146285714 | 0.161523810 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L61) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L612-L626) |

## 量化和 scale 布局的代价在哪个输入量得？

将矩阵或 batched 输入形状与 scale 布局一起对齐。只有原图、PDL 选项、输入类型也一致的窗口才可用作复现实验的基线。

### mxfp8_quantize

共同 CSV 参数为 alignment=32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-62"></a>cuda · mxfp8_quantize_basic | input_dtype=torch.bfloat16，m=1024，k=4096，enable_pdl=False，is_sf_swizzled_layout=True；refcheck=False | 0.006784 | 0.0000718285691 | 1.85479245 | 1.87411321 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L62) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L627-L637) |
| <a id="fi-row-63"></a>cuda · mxfp8_quantize_large | input_dtype=torch.bfloat16，m=2048，k=8192，enable_pdl=False，is_sf_swizzled_layout=True；refcheck=False | 0.014832 | 0.000210556672 | 3.39344984 | 3.42879827 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L63) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L638-L648) |
| <a id="fi-row-64"></a>cuda · mxfp8_quantize_fp16 | input_dtype=torch.float16，m=1024，k=4096，enable_pdl=False，is_sf_swizzled_layout=True；refcheck=False | 0.00672 | 0.000121752481 | 1.87245714 | 1.89196190 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L64) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L649-L659) |
| <a id="fi-row-65"></a>cuda · mxfp8_quantize_no_swizzle | input_dtype=torch.bfloat16，m=1024，k=4096，enable_pdl=False，is_sf_swizzled_layout=False；refcheck=False | 0.00656 | 0.000157123674 | 1.91812683 | 1.93810732 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L65) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L660-L670) |
| <a id="fi-row-66"></a>cuda · mxfp8_quantize_pdl | input_dtype=torch.bfloat16，m=2048，k=8192，enable_pdl=True，is_sf_swizzled_layout=True；refcheck=False | 0.014864 | 0.000174249964 | 3.38614424 | 3.42141658 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L66) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L671-L681) |
| <a id="fi-row-67"></a>cuda · mxfp8_quantize_refcheck | input_dtype=torch.bfloat16，m=1024，k=4096，enable_pdl=False，is_sf_swizzled_layout=True；refcheck=True | 0.006816 | 0.000117873869 | 1.84608451 | 1.86531455 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L67) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L682-L694) |

### mxfp4_quantize

共同 CSV 参数为 input_dtype=torch.bfloat16，enable_pdl=False，is_sf_swizzled_layout=True。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-68"></a>cuda · mxfp4_quantize_basic | m=1024，k=4096；refcheck=False | 0.048032 | 0.000527633328 | 0.261969354 | 0.221036642 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L68) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L695-L702) |
| <a id="fi-row-69"></a>cuda · mxfp4_quantize_large | m=2048，k=8192；refcheck=False | 0.123456000 | 0.00110420293 | 0.407688958 | 0.343987558 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L69) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L703-L710) |
| <a id="fi-row-70"></a>cuda · mxfp4_quantize_refcheck | m=1024，k=4096；refcheck=True | 0.0486560000 | 0.000374380145 | 0.258609668 | 0.218201907 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L70) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L711-L720) |

### nvfp4_batched_quantize

共同 CSV 参数为 global_scale=1.0，sf_vec_size=16，enable_pdl=False，is_sf_swizzled_layout=True。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-76"></a>cuda · nvfp4_batched_basic | batch_size=4，input_dtype=torch.bfloat16，m=1024，k=4096；refcheck=False | 0.021888 | 0.000148539273 | 2.29950877 | 1.96416393 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L76) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L787-L796) |
| <a id="fi-row-77"></a>cuda · nvfp4_batched_large | batch_size=8，input_dtype=torch.bfloat16，m=2048，k=8192；refcheck=False | 0.0788000000 | 0.000607097356 | 5.10981198 | 4.36463112 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L77) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L797-L806) |
| <a id="fi-row-78"></a>cuda · nvfp4_batched_fp16 | batch_size=4，input_dtype=torch.float16，m=1024，k=4096；refcheck=False | 0.01984 | 0.000126939010 | 2.53687742 | 2.16691633 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L78) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L807-L816) |

## 采样时应按哪个原语与词表比较？

概率、logits、掩码、重归一化和取索引给出的结果不同。原脚本把多种访存主导的采样运算的 FLOP 分子设为零。同形状的时长和逻辑字节率仍可读。

### softmax

共同 CSV 参数为 input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-79"></a>cuda · softmax_llama | vocab_size=32000，temperature=1.0，batch_size=32；refcheck=False | 0.012064 | 0.000155321802 | 0 | 0.679045093 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L79) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L817-L824) |
| <a id="fi-row-80"></a>cuda · softmax_llama3_temp | vocab_size=128256，temperature=0.8，batch_size=64；refcheck=False | 0.035552 | 0.000397030119 | 0 | 1.84707111 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L80) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L825-L832) |

### sampling_from_probs

共同 CSV 参数为 input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-81"></a>cuda · sampling_from_probs_llama | vocab_size=32000，batch_size=32；refcheck=False | 0.0135365 | 0.000160648422 | 0 | 0.302598752 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L81) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L833-L840) |
| <a id="fi-row-82"></a>cuda · sampling_from_probs_llama3 | vocab_size=128256，batch_size=64；refcheck=False | 0.042753 | 0.000350136634 | 0 | 0.767988024 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L82) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L841-L848) |

### sampling_from_logits

参数按各行各自的输入读取。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-83"></a>cuda · sampling_from_logits_llama | vocab_size=32000，batch_size=32，input_dtype=float32；refcheck=False | 0.0161925 | 0.000132206085 | 0 | 0.252964521 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L83) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L849-L856) |
| <a id="fi-row-84"></a>cuda · sampling_from_logits_llama3 | vocab_size=128256，batch_size=64，input_dtype=bfloat16；refcheck=False | 0.0778400000 | 0.000284854951 | 0 | 0.210907297 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L84) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L857-L864) |

### top_k_sampling_from_probs

共同 CSV 参数为 batch_size=32，input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-85"></a>cuda · top_k_sampling_k50 | top_k=50，vocab_size=32000；refcheck=False | 0.1495995 | 0.000193520143 | 0 | 0.0273806263 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L85) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L865-L873) |
| <a id="fi-row-86"></a>cuda · top_k_sampling_k100 | top_k=100，vocab_size=128256；refcheck=False | 0.498001 | 0.00177543581 | 0 | 0.0329655884 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L86) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L874-L882) |

### top_p_sampling_from_probs

共同 CSV 参数为 batch_size=32，input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-87"></a>cuda · top_p_sampling_p09 | vocab_size=32000，top_p=0.9；refcheck=False | 0.022912 | 0.000223449037 | 0 | 0.178776536 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L87) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L883-L891) |
| <a id="fi-row-88"></a>cuda · top_p_sampling_p095 | vocab_size=128256，top_p=0.95；refcheck=False | 0.071664 | 0.000484692805 | 0 | 0.229081491 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L88) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L892-L900) |

### top_k_top_p_sampling_from_probs

共同 CSV 参数为 top_k=50，vocab_size=32000，top_p=0.9，filter_apply_order=top_k_first，batch_size=32，input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-89"></a>cuda · top_k_top_p_probs | refcheck=False | 0.0435680000 | 0.000130049755 | 0 | 0.0940168931 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L89) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L901-L911) |

### top_k_top_p_sampling_from_logits

共同 CSV 参数为 top_k=50，vocab_size=32000，top_p=0.9，filter_apply_order=top_k_first，batch_size=32，input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-90"></a>cuda · top_k_top_p_logits | refcheck=False | 0.050304 | 0.000163212271 | 0 | 0.0814274809 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L90) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L912-L922) |

### min_p_sampling_from_probs

共同 CSV 参数为 batch_size=32，input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-91"></a>cuda · min_p_sampling_p01 | vocab_size=32000，min_p=0.1；refcheck=False | 0.0127045 | 0.000104465539 | 0 | 0.322415522 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L91) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L923-L931) |
| <a id="fi-row-92"></a>cuda · min_p_sampling_p005 | vocab_size=128256，min_p=0.05；refcheck=False | 0.041808 | 0.000171568480 | 0 | 0.392673555 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L92) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L932-L940) |

### top_k_renorm_probs

共同 CSV 参数为 top_k=50，vocab_size=32000，batch_size=32，input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-93"></a>cuda · top_k_renorm | refcheck=False | 0.023552 | 0.000161192845 | 0 | 0.347826087 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L93) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L941-L949) |

### top_p_renorm_probs

共同 CSV 参数为 vocab_size=32000，top_p=0.9，batch_size=32，input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-94"></a>cuda · top_p_renorm | refcheck=False | 0.08048 | 0.000157178738 | 0 | 0.101789264 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L94) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L950-L958) |

### top_k_mask_logits

共同 CSV 参数为 top_k=50，vocab_size=32000，batch_size=32，input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-95"></a>cuda · top_k_mask | refcheck=False | 0.020448 | 0.000107837821 | 0 | 0.400625978 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L95) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L959-L967) |

### chain_speculative_sampling

共同 CSV 参数为 input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-96"></a>cuda · chain_spec_sampling_5 | vocab_size=32000，num_speculate_tokens=5，batch_size=16；refcheck=False | 0.027168 | 0.000452438106 | 0 | 0.829241461 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L96) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L968-L977) |
| <a id="fi-row-97"></a>cuda · chain_spec_sampling_8 | vocab_size=128256，num_speculate_tokens=8，batch_size=32；refcheck=False | 0.078304 | 0.000417870002 | 0 | 3.56415366 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L97) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L978-L987) |

### top_k

参数按各行各自的输入读取。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-98"></a>cuda · top_k_radix | top_k=50，vocab_size=32000，batch_size=32，input_dtype=float32；refcheck=False | 0.0175520000 | 0.000147826043 | 0 | 0.234457612 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L98) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L988-L996) |
| <a id="fi-row-99"></a>cuda · top_k_radix_large | top_k=100，vocab_size=128256，batch_size=64，input_dtype=bfloat16；refcheck=False | 0.038896 | 0.000198242469 | 0 | 0.423713698 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L99) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L997-L1005) |

### top_k_page_table_transform

共同 CSV 参数为 top_k=64，max_len=4096，num_rows=16，batch_size=16，input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-100"></a>cuda · top_k_page_table | refcheck=False | 0.0080005 | 0.000128967011 | 0 | 0.0660438723 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L100) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1006-L1016) |

### top_k_ragged_transform

共同 CSV 参数为 top_k=64，max_len=4096，num_rows=16，batch_size=16，input_dtype=float32。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-101"></a>cuda · top_k_ragged | refcheck=False | 0.007424 | 0.000118584339 | 0 | 0.0358620690 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L101) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1017-L1027) |

## RoPE 与量化写 KV cache 的分子如何选？

普通旋转、按位置 ID 旋转、量化以及写入分页 KV 的路径涉及不同输出。对齐 head 数、rotary_dim、KV 布局与形状后使用相应行。

### apply_rope

共同 CSV 参数为 head_dim=128，rotary_dim=128，rope_theta=10000.0，rope_scale=1.0，interleave=False，quant_dtype=fp8_e4m3，num_kv_heads=8，page_size=16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-102"></a>cuda · apply_rope_llama | seq_len=1024，batch_size=16，input_dtype=float16，num_qo_heads=32；refcheck=False | 0.122912 | 0.000660996272 | 0 | 2.72995574 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L102) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1028-L1041) |
| <a id="fi-row-103"></a>cuda · apply_rope_llama70b | seq_len=2048，batch_size=32，input_dtype=bfloat16，num_qo_heads=64；refcheck=False | 0.559969000 | 0.00225329076 | 0 | 4.31438009 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L103) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1042-L1055) |

### apply_rope_pos_ids

共同 CSV 参数为 head_dim=128，rotary_dim=128，rope_theta=10000.0，rope_scale=1.0，quant_dtype=fp8_e4m3，num_kv_heads=8，page_size=16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-104"></a>cuda · apply_rope_pos_ids | seq_len=1024，interleave=False，batch_size=16，input_dtype=float16，num_qo_heads=32；refcheck=False | 0.0809755 | 0.000502080637 | 0 | 4.14458516 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L104) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1056-L1068) |
| <a id="fi-row-105"></a>cuda · apply_rope_pos_ids_interleave | seq_len=2048，interleave=True，batch_size=32，input_dtype=bfloat16，num_qo_heads=64；refcheck=False | 0.412465000 | 0.000526059692 | 0 | 5.85790612 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L105) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1069-L1081) |

### apply_llama31_rope

共同 CSV 参数为 seq_len=1024，head_dim=128，rotary_dim=128，rope_theta=500000.0，rope_scale=1.0，interleave=False，batch_size=16，input_dtype=bfloat16，quant_dtype=fp8_e4m3，num_qo_heads=32，num_kv_heads=8，page_size=16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-106"></a>cuda · apply_llama31_rope | refcheck=False | 0.1242245 | 0.000484101070 | 0 | 2.70111226 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L106) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1082-L1098) |

### apply_llama31_rope_pos_ids

共同 CSV 参数为 seq_len=1024，head_dim=128，rotary_dim=128，rope_theta=500000.0，rope_scale=1.0，interleave=False，batch_size=16，input_dtype=bfloat16，quant_dtype=fp8_e4m3，num_qo_heads=32，num_kv_heads=8，page_size=16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-107"></a>cuda · apply_llama31_rope_pos_ids | refcheck=False | 0.081233 | 0.000597402466 | 0 | 4.13144727 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L107) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1099-L1114) |

### mla_rope_quantize_fp8

共同 CSV 参数为 seq_len=1024，head_dim=192，no_rope_dim=64，interleave=False，batch_size=16，input_dtype=bfloat16，quant_dtype=fp8_e4m3，num_qo_heads=128，num_kv_heads=128，page_size=16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-108"></a>cuda · mla_rope_fp8_deepseek | refcheck=False | 0.441457 | 0.00144163439 | 0 | 2.75901517 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L108) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1139-L1153) |

### rope_quantize_fp8

共同 CSV 参数为 head_dim=128，rotary_dim=128，no_rope_dim=0，interleave=False，input_dtype=bfloat16，quant_dtype=fp8_e4m3，num_kv_heads=8，page_size=16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-109"></a>cuda · rope_fp8_llama | seq_len=1024，batch_size=16，num_qo_heads=32；refcheck=False | 0.08296 | 0.000557386935 | 0 | 3.04059865 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L109) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1154-L1168) |
| <a id="fi-row-110"></a>cuda · rope_fp8_llama70b | seq_len=2048，batch_size=32，num_qo_heads=64；refcheck=False | 0.5697295 | 0.00243576380 | 0 | 3.18265080 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L110) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1169-L1183) |

### rope_quantize_fp8_append_paged_kv_cache

共同 CSV 参数为 seq_len=64，head_dim=128，rotary_dim=128，no_rope_dim=0，interleave=False，input_dtype=bfloat16，quant_dtype=fp8_e4m3，num_kv_heads=8，page_size=16。

| 后端与工况 | 同行变更／参考开关 | 中位 ms | 标准差 ms | TFLOP/s | TB/s | 原件 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="fi-row-111"></a>cuda · rope_fp8_paged_kv | kv_layout=NHD，batch_size=16，num_qo_heads=32；refcheck=False | 0.0097445 | 0.000128602009 | 0 | 1.94070830 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L111) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1184-L1207) |
| <a id="fi-row-112"></a>cuda · rope_fp8_paged_kv_hnd | kv_layout=HND，batch_size=32，num_qo_heads=64；refcheck=False | 0.0262405 | 0.000166484664 | 0 | 2.39917380 | [CSV](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L112) · [运行日志](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1208-L1231) |
