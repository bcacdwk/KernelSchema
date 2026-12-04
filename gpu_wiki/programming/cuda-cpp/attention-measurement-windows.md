# 注意力实现 · 哪些计时可用于判断 wrapper、状态布局和变长代价

先固定卡、软件版、输入及计时边界，再改变一个可控因素。以下选择 cuLA 固定提交 6cacc37f 中能形成这些对照的结果；原文独立报告的跨项目速度比分母不作为指令或设备参数。

## Wrapper 与 kernel-only

以下均是 H=64、D=128、BF16、T=1 的 Lightning Attention decode。每个数对单位 µs，前项是 kernel-only，后项是完整 wrapper。例：GB300 的 B=1 从约 11 µs 变为约 15 µs，包装成本在小任务明显；B=256 的两个独立读数可以反向，不能用单次差当作固定 host 开销。只在相同配置比较，重测应以相同 stream、预热及采样边界配对。

| 作者 GPU / 版本 | B → kernel / wrapper（µs） | 出处 |
|---|---|---|
| <a id="wrapper-nvidia-gb200-12-9"></a>NVIDIA GB200, CUDA 12.9 | 1 → 12.9000/17.9000；4 → 12.9000/17.9000；16 → 21.0000/21.8000；64 → 84.3000/84.5000；256 → 313.4000/312.1000 | [两种作者窗口](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L143-L157) |
| <a id="wrapper-nvidia-gb200-13-0"></a>NVIDIA GB200, CUDA 13.0 | 1 → 14.9000/19.4000；4 → 14.7000/19.3000；16 → 20.9000/23.3000；64 → 84.3000/84.6000；256 → 312.3000/313.3000 | [两种作者窗口](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L143-L157) |
| <a id="wrapper-nvidia-gb300-12-9"></a>NVIDIA GB300, CUDA 12.9 | 1 → 11.0000/15.5000；4 → 11.2000/15.6000；16 → 21.8000/21.9000；64 → 96.7000/97.1000；256 → 355.0000/351.5000 | [两种作者窗口](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L143-L157) |

## K-last 与 V-last 的状态布局

一次 decode 的 T=1，下面两份原件固定 K=128、V=128 和各自的 query/value 头数，并在同一个 N 上比较两种状态布局。H20-3e、H=8 的 N=1 时 v-last/k-last 为 32.2/30.9 µs；N=256 则为 2,145.1/1,767.8 µs。这个差值属于同一实现族的布局改动，不能归因给一次特定内存指令。

| 作者 GPU / CUDA | H / HV / K / V | N → v-last / k-last（µs） | 原出处 |
|---|---|---|---|
| <a id="layout-nvidia-gb200-13-0-32"></a>NVIDIA GB200, CUDA 13.0 | 32 / 128 / 128 / 128 | 1 → 52.2000/50.2000；4 → 58.5000/54.6000；8 → 54.1000/50.9000；16 → 73.6000/64.6000；32 → 130.8000/112.3000；64 → 252.8000/220.7000；128 → 466.9000/391.1000；256 → 901.7000/758.2000 | [原布局对照](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_KDA_DECODE_GB200.md?plain=1#L65-L72) |
| <a id="layout-nvidia-gb200-13-0-64"></a>NVIDIA GB200, CUDA 13.0 | 64 / 128 / 128 / 128 | 1 → 52.1000/52.4000；4 → 56.8000/52.6000；8 → 46.9000/45.7000；16 → 67.9000/59.2000；32 → 130.9000/113.8000；64 → 240.1000/201.1000；128 → 458.7000/382.8000；256 → 892.3000/743.5000 | [原布局对照](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_KDA_DECODE_GB200.md?plain=1#L106-L113) |
| <a id="layout-nvidia-gb200-13-0-8"></a>NVIDIA GB200, CUDA 13.0 | 8 / 128 / 128 / 128 | 1 → 51.8000/51.0000；4 → 58.6000/54.4000；8 → 51.2000/49.4000；16 → 70.5000/61.1000；32 → 136.0000/119.1000；64 → 262.0000/230.1000；128 → 500.0000/424.3000；256 → 975.9000/833.1000 | [原布局对照](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_KDA_DECODE_GB200.md?plain=1#L24-L31) |
| <a id="layout-nvidia-h20-3e-12-8-32"></a>NVIDIA H20-3e, CUDA 12.8 | 32 / 128 / 128 / 128 | 1 → 32.6000/31.2000；4 → 39.4000/33.4000；8 → 76.2000/62.8000；16 → 135.0000/109.6000；32 → 287.0000/217.2000；64 → 522.8000/412.4000；128 → 1022.1000/813.3000；256 → 2009.9000/1771.5000 | [原布局对照](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_KDA_DECODE_H203E.md?plain=1#L65-L72) |
| <a id="layout-nvidia-h20-3e-12-8-64"></a>NVIDIA H20-3e, CUDA 12.8 | 64 / 128 / 128 / 128 | 1 → 32.7000/31.5000；4 → 39.2000/33.2000；8 → 72.7000/59.1000；16 → 144.9000/111.9000；32 → 259.1000/203.6000；64 → 502.3000/404.8000；128 → 990.7000/805.6000；256 → 1973.7000/1804.7000 | [原布局对照](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_KDA_DECODE_H203E.md?plain=1#L106-L113) |
| <a id="layout-nvidia-h20-3e-12-8-8"></a>NVIDIA H20-3e, CUDA 12.8 | 8 / 128 / 128 / 128 | 1 → 32.2000/30.9000；4 → 38.9000/33.3000；8 → 73.4000/59.5000；16 → 138.7000/110.4000；32 → 286.4000/225.9000；64 → 525.0000/425.5000；128 → 1156.0000/863.2000；256 → 2145.1000/1767.8000 | [原布局对照](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_KDA_DECODE_H203E.md?plain=1#L24-L31) |

## 固定序列长度和变长请求如何选参

同一 B 只改 T；同样的请求数与总 token 数只改长度分布。表中为 cuLA 原生实现的换算 µs，没有把另一种前端的排名当成硬件结论。某个变长分布用时间更长时，下一步在相同划分下检查末波与每组 tile 数。

| 作者 GPU / CUDA | 算子和测窗 | 固定条件 | T 或分布 → µs | 来源 |
|---|---|---|---|---|
| <a id="sweep-d4a29446f0"></a>NVIDIA GB200 / 12.9 | KDA (Kimi Delta Attention) / Fixed-Length (H=64, D=128, bf16) | B=1 | 512 → 449.000；1024 → 445.000；4096 → 531.000；8192 → 984.000；16384 → 1883.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L17-L21) |
| <a id="sweep-5b76b13e16"></a>NVIDIA GB200 / 12.9 | KDA (Kimi Delta Attention) / Fixed-Length (H=64, D=128, bf16) | B=2 | 512 → 460.000；1024 → 452.000；4096 → 990.000；8192 → 1899.000；16384 → 3766.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L22-L26) |
| <a id="sweep-d3a1775f34"></a>NVIDIA GB200 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=10，总 T=4096 | uniform [409..415] avg=409 → 573.000；random [24..1201] avg=409 → 567.000；skewed [227..2053] avg=409 → 565.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L35-L37) |
| <a id="sweep-c2c6c2e5ff"></a>NVIDIA GB200 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=20，总 T=4096 | uniform [204..220] avg=204 → 622.000；random [5..787] avg=204 → 606.000；skewed [107..2063] avg=204 → 586.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L38-L40) |
| <a id="sweep-86a60bc6f6"></a>NVIDIA GB200 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=10，总 T=8192 | uniform [819..821] avg=819 → 1004.000；random [48..2401] avg=819 → 1024.000；skewed [455..4097] avg=819 → 1028.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L41-L43) |
| <a id="sweep-40d85041f1"></a>NVIDIA GB200 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=20，总 T=8192 | uniform [409..421] avg=409 → 1052.000；random [9..1574] avg=409 → 1056.000；skewed [215..4107] avg=409 → 1061.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L44-L46) |
| <a id="sweep-b97f2b3b94"></a>NVIDIA GB200 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=10，总 T=16384 | uniform [1638..1642] avg=1638 → 1915.000；random [95..4802] avg=1638 → 1916.000；skewed [910..8194] avg=1638 → 1916.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L47-L49) |
| <a id="sweep-edf7d1ddd8"></a>NVIDIA GB200 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=20，总 T=16384 | uniform [819..823] avg=819 → 1913.000；random [19..3147] avg=819 → 1937.000；skewed [431..8195] avg=819 → 1918.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L50-L52) |
| <a id="sweep-aaede51dda"></a>NVIDIA GB200 / 12.9 | Lightning Attention / Prefill (H=64, D=128, bf16) | B=1 | 1024 → 71.000；4096 → 157.000；8192 → 293.000；16384 → 563.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L69-L72) |
| <a id="sweep-233c1c3012"></a>NVIDIA GB200 / 12.9 | Lightning Attention / Prefill (H=64, D=128, bf16) | B=2 | 1024 → 62.000；4096 → 176.000；8192 → 328.000；16384 → 632.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L73-L76) |
| <a id="sweep-afea82b819"></a>NVIDIA GB200 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=5 | 1020 → 85.000；2045 → 112.000；4095 → 164.000；8190 → 265.000；16380 → 465.000；32765 → 860.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L84-L89) |
| <a id="sweep-ffb5145ac6"></a>NVIDIA GB200 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=8 | 1024 → 85.000；2048 → 113.000；4096 → 158.000；8192 → 243.000；16384 → 412.000；32768 → 759.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L90-L95) |
| <a id="sweep-cd25b864dd"></a>NVIDIA GB200 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=10 | 1020 → 106.000；2040 → 135.000；4090 → 182.000；8190 → 267.000；16380 → 441.000；32760 → 791.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L96-L101) |
| <a id="sweep-4e92914892"></a>NVIDIA GB200 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=12 | 1020 → 119.000；2040 → 146.000；4092 → 192.000；8184 → 278.000；16380 → 456.000；32760 → 796.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L102-L107) |
| <a id="sweep-56a1f28a21"></a>NVIDIA GB200 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=16 | 1024 → 124.000；2048 → 151.000；4096 → 189.000；8192 → 270.000；16384 → 426.000；32768 → 743.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L108-L113) |
| <a id="sweep-4b30a1f76f"></a>NVIDIA GB200 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=20 | 1020 → 164.000；2040 → 193.000；4080 → 236.000；8180 → 320.000；16380 → 483.000；32760 → 806.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L114-L119) |
| <a id="sweep-c3a229b207"></a>NVIDIA GB200 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=25 | 1000 → 194.000；2025 → 223.000；4075 → 262.000；8175 → 350.000；16375 → 522.000；32750 → 836.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L120-L125) |
| <a id="sweep-48b4214a35"></a>NVIDIA GB200 / 13.0 | KDA (Kimi Delta Attention) / Fixed-Length (H=64, D=128, bf16) | B=1 | 512 → 604.000；1024 → 571.000；4096 → 564.000；8192 → 1026.000；16384 → 1965.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L17-L21) |
| <a id="sweep-22e68968b9"></a>NVIDIA GB200 / 13.0 | KDA (Kimi Delta Attention) / Fixed-Length (H=64, D=128, bf16) | B=2 | 512 → 555.000；1024 → 562.000；4096 → 1034.000；8192 → 1978.000；16384 → 3877.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L22-L26) |
| <a id="sweep-997c74fc41"></a>NVIDIA GB200 / 13.0 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=10，总 T=4096 | uniform [409..415] avg=409 → 600.000；random [24..1201] avg=409 → 587.000；skewed [227..2053] avg=409 → 590.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L35-L37) |
| <a id="sweep-cb93098199"></a>NVIDIA GB200 / 13.0 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=20，总 T=4096 | uniform [204..220] avg=204 → 649.000；random [5..787] avg=204 → 634.000；skewed [107..2063] avg=204 → 608.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L38-L40) |
| <a id="sweep-05d43a1632"></a>NVIDIA GB200 / 13.0 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=10，总 T=8192 | uniform [819..821] avg=819 → 1045.000；random [48..2401] avg=819 → 1070.000；skewed [455..4097] avg=819 → 1068.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L41-L43) |
| <a id="sweep-2662a327fe"></a>NVIDIA GB200 / 13.0 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=20，总 T=8192 | uniform [409..421] avg=409 → 1095.000；random [9..1574] avg=409 → 1097.000；skewed [215..4107] avg=409 → 1101.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L44-L46) |
| <a id="sweep-0633887e59"></a>NVIDIA GB200 / 13.0 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=10，总 T=16384 | uniform [1638..1642] avg=1638 → 1988.000；random [95..4802] avg=1638 → 1990.000；skewed [910..8194] avg=1638 → 2000.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L47-L49) |
| <a id="sweep-3044b57f60"></a>NVIDIA GB200 / 13.0 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=20，总 T=16384 | uniform [819..823] avg=819 → 1998.000；random [19..3147] avg=819 → 2023.000；skewed [431..8195] avg=819 → 2001.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L50-L52) |
| <a id="sweep-376e604371"></a>NVIDIA GB200 / 13.0 | Lightning Attention / Prefill (H=64, D=128, bf16) | B=1 | 1024 → 73.000；4096 → 157.000；8192 → 292.000；16384 → 563.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L69-L72) |
| <a id="sweep-f1dcbd30d5"></a>NVIDIA GB200 / 13.0 | Lightning Attention / Prefill (H=64, D=128, bf16) | B=2 | 1024 → 68.000；4096 → 176.000；8192 → 327.000；16384 → 632.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L73-L76) |
| <a id="sweep-81d4e0a84c"></a>NVIDIA GB200 / 13.0 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=5 | 1020 → 95.000；2045 → 112.000；4095 → 164.000；8190 → 266.000；16380 → 464.000；32765 → 860.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L84-L89) |
| <a id="sweep-44a005b017"></a>NVIDIA GB200 / 13.0 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=8 | 1024 → 96.000；2048 → 111.000；4096 → 157.000；8192 → 241.000；16384 → 412.000；32768 → 757.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L90-L95) |
| <a id="sweep-6764b48e73"></a>NVIDIA GB200 / 13.0 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=10 | 1020 → 105.000；2040 → 133.000；4090 → 180.000；8190 → 266.000；16380 → 440.000；32760 → 789.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L96-L101) |
| <a id="sweep-e40be8689c"></a>NVIDIA GB200 / 13.0 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=12 | 1020 → 118.000；2040 → 142.000；4092 → 189.000；8184 → 280.000；16380 → 454.000；32760 → 795.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L102-L107) |
| <a id="sweep-d1645ed14b"></a>NVIDIA GB200 / 13.0 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=16 | 1024 → 121.000；2048 → 149.000；4096 → 188.000；8192 → 267.000；16384 → 424.000；32768 → 742.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L108-L113) |
| <a id="sweep-e64e880965"></a>NVIDIA GB200 / 13.0 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=20 | 1020 → 162.000；2040 → 191.000；4080 → 235.000；8180 → 319.000；16380 → 481.000；32760 → 804.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L114-L119) |
| <a id="sweep-a1b3cb6db4"></a>NVIDIA GB200 / 13.0 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=25 | 1000 → 193.000；2025 → 223.000；4075 → 260.000；8175 → 349.000；16375 → 520.000；32750 → 834.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L120-L125) |
| <a id="sweep-703b92b66c"></a>NVIDIA GB300 / 12.9 | KDA (Kimi Delta Attention) / Fixed-Length (H=64, D=128, bf16) | B=1 | 512 → 300.000；1024 → 294.000；4096 → 556.000；8192 → 1027.000；16384 → 1969.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L17-L21) |
| <a id="sweep-102e29ffab"></a>NVIDIA GB300 / 12.9 | KDA (Kimi Delta Attention) / Fixed-Length (H=64, D=128, bf16) | B=2 | 512 → 294.000；1024 → 312.000；4096 → 1030.000；8192 → 1975.000；16384 → 3870.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L22-L26) |
| <a id="sweep-e2c2933215"></a>NVIDIA GB300 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=10，总 T=4096 | uniform [409..415] avg=409 → 593.000；random [24..1201] avg=409 → 587.000；skewed [227..2053] avg=409 → 583.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L35-L37) |
| <a id="sweep-72c31492e0"></a>NVIDIA GB300 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=20，总 T=4096 | uniform [204..220] avg=204 → 652.000；random [5..787] avg=204 → 632.000；skewed [107..2063] avg=204 → 617.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L38-L40) |
| <a id="sweep-5508cd80fb"></a>NVIDIA GB300 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=10，总 T=8192 | uniform [819..821] avg=819 → 1046.000；random [48..2401] avg=819 → 1061.000；skewed [455..4097] avg=819 → 1068.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L41-L43) |
| <a id="sweep-d9ce07cb2b"></a>NVIDIA GB300 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=20，总 T=8192 | uniform [409..421] avg=409 → 1110.000；random [9..1574] avg=409 → 1101.000；skewed [215..4107] avg=409 → 1099.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L44-L46) |
| <a id="sweep-cbc91f653e"></a>NVIDIA GB300 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=10，总 T=16384 | uniform [1638..1642] avg=1638 → 1989.000；random [95..4802] avg=1638 → 1998.000；skewed [910..8194] avg=1638 → 1995.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L47-L49) |
| <a id="sweep-b145da5f56"></a>NVIDIA GB300 / 12.9 | KDA (Kimi Delta Attention) / Variable-Length (H=64, D=128, bf16) | 请求=20，总 T=16384 | uniform [819..823] avg=819 → 2007.000；random [19..3147] avg=819 → 2029.000；skewed [431..8195] avg=819 → 2006.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L50-L52) |
| <a id="sweep-64c1e8ad23"></a>NVIDIA GB300 / 12.9 | Lightning Attention / Prefill (H=64, D=128, bf16) | B=1 | 1024 → 51.000；4096 → 156.000；8192 → 293.000；16384 → 568.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L69-L72) |
| <a id="sweep-3b28382efc"></a>NVIDIA GB300 / 12.9 | Lightning Attention / Prefill (H=64, D=128, bf16) | B=2 | 1024 → 58.000；4096 → 173.000；8192 → 327.000；16384 → 636.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L73-L76) |
| <a id="sweep-e1301e9b09"></a>NVIDIA GB300 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=5 | 1020 → 73.000；2045 → 102.000；4095 → 152.000；8190 → 252.000；16380 → 454.000；32765 → 855.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L84-L89) |
| <a id="sweep-2a1348a650"></a>NVIDIA GB300 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=8 | 1024 → 73.000；2048 → 98.000；4096 → 143.000；8192 → 229.000；16384 → 403.000；32768 → 755.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L90-L95) |
| <a id="sweep-459ac1cef5"></a>NVIDIA GB300 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=10 | 1020 → 91.000；2040 → 119.000；4090 → 164.000；8190 → 249.000；16380 → 423.000；32760 → 772.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L96-L101) |
| <a id="sweep-f9a271a74f"></a>NVIDIA GB300 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=12 | 1020 → 104.000；2040 → 127.000；4092 → 176.000；8184 → 259.000；16380 → 434.000；32760 → 779.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L102-L107) |
| <a id="sweep-49cad5108b"></a>NVIDIA GB300 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=16 | 1024 → 103.000；2048 → 133.000；4096 → 170.000；8192 → 247.000；16384 → 408.000；32768 → 732.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L108-L113) |
| <a id="sweep-5f9ef8d5b2"></a>NVIDIA GB300 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=20 | 1020 → 140.000；2040 → 169.000；4080 → 214.000；8180 → 295.000；16380 → 455.000；32760 → 787.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L114-L119) |
| <a id="sweep-fe7c88a599"></a>NVIDIA GB300 / 12.9 | Lightning Attention / Variable-Length (H=64, D=128, bf16) | 请求=25 | 1000 → 166.000；2025 → 196.000；4075 → 234.000；8175 → 322.000；16375 → 490.000；32750 → 813.000 | [原工况](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L120-L125) |

[返回注意力实现 专题](target-selection.md#libraries) · [GPU Wiki 目录](../../README.md)

<a id="b200-fp4-tuning"></a>

### B200 样例中开启 autotune，三个 FP4 后端是否都变快？

FlashInfer 0.6.2 在 NVIDIA_B200 上的两条命令只切换 autotune。两者 M/N/K=512/1024/7168，NVFP4、128×4 SF layout、BF16 输出，A、B 的 uint8 末维均为 3584。CSV 中位数从 ms 换成 µs 后，cuDNN 为 9.152→9.1355，CUTLASS 为 10.176→9.936，TRT-LLM 为 11.840→14.048。这个形状的最后一项增加约 18.65%。样例 stdout 的三位小数会让前两条 cuDNN 时间都显示 0.009 ms，须用同行 CSV 计算。原 std 描述各自样本波动，细小的中位数差还需要独立重复；TB/s 是 benchmark 算量，DRAM 硬件计数另取同次报告。[同形状及两次真实运行](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L143-L166) · [完整精度的六行](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.csv#L20-L25)。

<a id="b200-prefill-length"></a>

### 同标称 1024 的 paged 与 ragged prefill，可以用同一个有效长度吗？

B200 的 Llama paged 例为 B=1、Q/KV heads=64/8、D=128、BF16 causal、page size=16。随机实际长度为 103，KV 有 7 个有效页索引。fa2、cuDNN、trtllm-gen 各得 11.616、20.448、10.416 µs；fa3 被版本对 CC 10.0 的检查跳过。ragged 的 DeepSeek 例是 B=16、Q/KV heads=128/128、QK/VO 维度=192/128，平均实际长度 327，fa2/CUTLASS/cuDNN 得 507.7125/515.7455/291.505 µs。它们的工作量不同。原命令允许 refcheck 的结果不匹配后继续运行；先核具体样本的输出，再用这些窗口比较后端。该版还把旧名 trtllm-gen-native 重定向到 trtllm-native。[paged 的 shape、索引和警告](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L3-L27) · [ragged 的请求条件](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L29-L51)。

<a id="b200-rejected"></a>

### 运行命令后没有 PERF，是零时长还是参数被拒绝？

B200 样例有三次输入合同错误。一个 MoE 路径给了 FP32 routing_logits，而后端要求 BF16；两次 RoPE 的 cos_sin_cache 需要 FP32，其中一次使用 interleave，输入 Q/K 用 BF16，另一组用 FP16。修复应针对报错的那一项；只有新运行确实给出 PERF 才能比较时长。[MoE 类型错误](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L224-L238) · [两份 RoPE 错误](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L1116-L1140)。

<a id="laptop-stages"></a>

### 同一份 attention 的第二个 stage 会改变哪一种 split 的时间？

RTX 3080 Laptop 的这些作者命令均热身 1 次、计 10 次。普通 split-Q 和让 Q/K/V 共用 shared 的 split-Q，在 D=64 下改变 stage 后的方向可以不同。D=512 的标题写 H=48，实际命令和打印配置都为 H=8，表里取后两者。要检验误差需从 reference 比对全张量。

| 实际配置 | 实现 | 一级 ms | 二级 ms | 原证 |
|---|---|---|---|---|
| B=1, H=8, N=8192, D=64 | mma(split-q+stage1/2) | 3.462291 | 3.658915 | [同窗](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L145-L146) |
| B=1, H=8, N=8192, D=64 | mma(split-q+share-qkv+stage1/2) | 2.551699 | 2.532172 | [同窗](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L147-L148) |
| B=1, H=48, N=8192, D=64 | mma(split-q+stage1/2) | 23.505139 | 24.225831 | [同窗](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L162-L163) |
| B=1, H=48, N=8192, D=64 | mma(split-q+share-qkv+stage1/2) | 17.338157 | 17.652464 | [同窗](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L164-L165) |
| B=1, H=8, N=8192, D=512 | mma(split-q+tiling-qk+stage1/2) | 48.775554 | 47.503424 | [同窗](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L175-L176) |

<a id="wrong-transpose"></a>

### 实现打印了时长，如何先排除数值错误？

LeetCUDA 转置示例的 16 个 out_original 时间行都打印 validate False：它们保留的是原矩阵，不能当成验证通过的转置。非方阵可用 A[i,j]=i×N+j 检查 B[j,i]，同时核输出尺寸与所有哨兵。在另一份 GELU 例，S=2048、K=4096 的首个 FP16 输出，标量/x2 与 torch 是 −0.08197021，而 x8 及 pack 是 −0.08251953。作者只展示部分元素；若只据时间选实现会漏掉这个差异。[转置的负对照](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/mat-transpose/README.md?plain=1#L40-L53) · [GELU 的实际输出](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/gelu/README.md?plain=1#L23-L37)。

<a id="h200-fused-kda"></a>

### H200 的 KDA fused forward 对短序列和长序列收益相同吗？

cuLA 作者 H200、BF16、H=64、D=128 这份表给出相同输入下 FLA 参考和 fused 候选的毫秒数。固定 B=1 时，T=512 为 0.556/0.224，T=16384 为 3.576/3.492。变长时序列总长相同，分布仍会改变候选时长；每个工况保留最短和最长请求。比较仅适用于此作者的实现和时窗。

| 实际输入 | 工作量 → 参考 / fused (ms) | 固定原表 |
|---|---|---|
| 固定 B=1 | T=512 → 0.556/0.224；T=1024 → 0.581/0.248；T=4096 → 0.936/0.896；T=8192 → 1.810/1.754；T=16384 → 3.576/3.492 | [原表](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_H200.md?plain=1#L19-L23) |
| 固定 B=2 | T=512 → 0.567/0.226；T=1024 → 0.585/0.315；T=4096 → 1.815/1.170；T=8192 → 3.576/2.283；T=16384 → 7.115/4.408 | [原表](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_H200.md?plain=1#L24-L28) |
| 变长 10 请求，总 T=4096，平均 409 | uniform [409..415] → 1.019/0.707；random [24..1201] → 1.013/0.669；skewed [227..2053] → 1.010/0.681 | [原表](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_H200.md?plain=1#L34-L36) |
| 变长 20 请求，总 T=4096，平均 204 | uniform [204..220] → 1.098/0.932；random [5..787] → 1.074/0.748；skewed [107..2063] → 1.048/0.732 | [原表](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_H200.md?plain=1#L37-L39) |
| 变长 10 请求，总 T=8192，平均 819 | uniform [819..821] → 1.851/1.174；random [48..2401] → 1.890/1.217；skewed [455..4097] → 1.905/1.225 | [原表](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_H200.md?plain=1#L40-L42) |
| 变长 20 请求，总 T=8192，平均 409 | uniform [409..421] → 1.960/1.406；random [9..1574] → 1.953/1.290；skewed [215..4107] → 1.957/1.300 | [原表](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_H200.md?plain=1#L43-L45) |
| 变长 10 请求，总 T=16384，平均 1638 | uniform [1638..1642] → 3.642/2.162；random [95..4802] → 3.609/2.279；skewed [910..8194] → 3.625/2.354 | [原表](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_H200.md?plain=1#L46-L48) |
| 变长 20 请求，总 T=16384，平均 819 | uniform [819..823] → 3.644/2.320；random [19..3147] → 3.681/2.293；skewed [431..8195] → 3.634/2.371 | [原表](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_H200.md?plain=1#L49-L51) |

<a id="b200-graph-fallback"></a>

### 请求了 graph 或给了旧后端名，这份 B200 样例实际走了哪条路？

NVFP4 量化在 BF16、M=1024、K=4096、global_scale=1 下，128×4、8×4、128×4+PDL 的中位分别为 7.9835、8.000、8.031 µs。启用 shuffle 得 3708.8235 µs：CSV 的 no_cuda_graph 仍为 False，但 stdout 明示这条路径禁用 graph。该差值同时含路径和计时方式变化，不能当成 shuffle 的单指令开销。M=2048、K=8192 的 128×4 另得 13.8085 µs。[每次命令、shape 与实际回退](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L722-L785)。

同一套件的 paged decode 是 B=16、平均有效 KV 长度 501，五个后端 fa2/fa2_tc/cuDNN/trtllm-gen/trtllm-native 的中位数分别为 50.480/21.8245/15.152/13.504/13.488 µs。旧别名在运行中提示将改名。MLA 的 Q 则拆为 512 个 NoPE 与 64 个 RoPE 分量，page size=32。fa3 因 CC 10.0 被跳过，只得到 native 与 fa2 的 24.3205/39.1525 µs。两种 wrapper 的参数和可用后端要分别核。[两个 decode 的参数、告警与有效后端](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/samples/sample_testlist_output.txt#L52-L100)。

<a id="by-original-device"></a>

### 同一份示例里怎样找到原设备和同窗输入

FlashInfer 的 B200 样例按运行例程、backend、形状和计时模式查。LeetCUDA 输出中同名 attention 可能来自不同设备，分别读各原设备的命令和作者窗口。[B200 FlashInfer](../../microbench/nvidia/B200/flashinfer-operator-windows.md) · [L20 attention](../../microbench/nvidia/L20/attention.md) · [RTX 3080 Laptop attention](../../microbench/nvidia/RTX-3080-Laptop/attention.md)

<a id="operator-timers"></a>

### 怎样比较未披露原卡的算子时间

同一作者日志中的形状、输出类型、热身与计时边界相符时，可以比较实现差异。各工况给出实际命令或脚本、输出行和原卡披露状况。[逐算子、逐形状的计时](operator-timing-comparisons.md) · [RTX 4090 的 attention](../../microbench/nvidia/RTX-4090/attention.md) · [L20 的 SGEMM](../../microbench/nvidia/L20/sgemm-windows.md)

<a id="cula-comparison-denominators"></a>

## 改变环境或 tensor layout 时如何核准 cuLA 对照的分母？

只在给定环境内计算同一任务的 FLA/cuLA 比。T=1 的 Lightning Attention decode 采用 BF16、H=64、D=128。下表保留同一 kernel-only 窗的时间，wrapper 的计时见本页对应原卡段。GB200 的两份数据同时改变了 CUDA、PyTorch 构建和 FLA 版本，单凭差值无法归因于 CUDA。

### GPU: NVIDIA GB200，CUDA: 12.9，PyTorch: 2.9.1+cu129，FLA v0.4.2

| B | FLA ms | cuLA ms | 作者比值 |
| --- | --- | --- | --- |
| <a id="cula-window-benchmark-gb200-143"></a>1 | 0.0645 | 0.0129 | 5.01x |
| <a id="cula-window-benchmark-gb200-144"></a>4 | 0.0661 | 0.0129 | 5.11x |
| <a id="cula-window-benchmark-gb200-145"></a>16 | 0.0664 | 0.0210 | 3.16x |
| <a id="cula-window-benchmark-gb200-146"></a>64 | 0.0997 | 0.0843 | 1.18x |
| <a id="cula-window-benchmark-gb200-147"></a>256 | 0.3489 | 0.3134 | 1.11x |

[同窗原表及计时合同](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L135-L147)

<a id="cula-window-benchmark-gb200-28"></a>

**KDA 固定长度，H=64、D=128、BF16，10 组**：作者给出平均 1.34×，最小 1.21×、最大 1.44×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L28)

<a id="cula-window-benchmark-gb200-54"></a>

**KDA 变长，H=64、D=128、BF16，18 组**：作者给出平均 1.39×，最小 1.37×、最大 1.40×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L54)

<a id="cula-window-benchmark-gb200-127"></a>

**Lightning Attention 均匀、偏斜和随机变长，126 组**：作者给出平均 1.48×，最小 0.93×、最大 3.84×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200.md?plain=1#L127)

### GPU: NVIDIA GB200，CUDA: 13.0，PyTorch: 2.9.1+cu130，FLA v0.5.0

| B | FLA ms | cuLA ms | 作者比值 |
| --- | --- | --- | --- |
| <a id="cula-window-benchmark-gb200-cuda-130-143"></a>1 | 0.0728 | 0.0149 | 4.88x |
| <a id="cula-window-benchmark-gb200-cuda-130-144"></a>4 | 0.0722 | 0.0147 | 4.92x |
| <a id="cula-window-benchmark-gb200-cuda-130-145"></a>16 | 0.0763 | 0.0209 | 3.66x |
| <a id="cula-window-benchmark-gb200-cuda-130-146"></a>64 | 0.0997 | 0.0843 | 1.18x |
| <a id="cula-window-benchmark-gb200-cuda-130-147"></a>256 | 0.3494 | 0.3123 | 1.12x |

[同窗原表及计时合同](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L135-L147)

<a id="cula-window-benchmark-gb200-cuda-130-28"></a>

**KDA 固定长度，H=64、D=128、BF16，10 组**：作者给出平均 1.33×，最小 1.20×、最大 1.39×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L28)

<a id="cula-window-benchmark-gb200-cuda-130-54"></a>

**KDA 变长，H=64、D=128、BF16，18 组**：作者给出平均 1.35×，最小 1.33×、最大 1.37×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L54)

<a id="cula-window-benchmark-gb200-cuda-130-127"></a>

**Lightning Attention 均匀、偏斜和随机变长，126 组**：作者给出平均 1.47×，最小 0.92×、最大 2.16×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB200_CUDA_130.md?plain=1#L127)

### GPU: NVIDIA GB300，CUDA: 12.9，PyTorch: 2.9.1+cu129，FLA v0.4.2

| B | FLA ms | cuLA ms | 作者比值 |
| --- | --- | --- | --- |
| <a id="cula-window-benchmark-gb300-143"></a>1 | 0.0533 | 0.0110 | 4.83x |
| <a id="cula-window-benchmark-gb300-144"></a>4 | 0.0530 | 0.0112 | 4.73x |
| <a id="cula-window-benchmark-gb300-145"></a>16 | 0.0581 | 0.0218 | 2.67x |
| <a id="cula-window-benchmark-gb300-146"></a>64 | 0.1039 | 0.0967 | 1.07x |
| <a id="cula-window-benchmark-gb300-147"></a>256 | 0.3709 | 0.3550 | 1.05x |

[同窗原表及计时合同](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L135-L147)

<a id="cula-window-benchmark-gb300-28"></a>

**KDA 固定长度，H=64、D=128、BF16，10 组**：作者给出平均 1.45×，最小 1.36×、最大 1.57×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L28)

<a id="cula-window-benchmark-gb300-54"></a>

**KDA 变长，H=64、D=128、BF16，18 组**：作者给出平均 1.32×，最小 1.29×、最大 1.35×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L54)

<a id="cula-window-benchmark-gb300-127"></a>

**Lightning Attention 均匀、偏斜和随机变长，126 组**：作者给出平均 1.45×，最小 0.90×、最大 2.19×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_GB300.md?plain=1#L127)

### GPU: NVIDIA H200，CUDA: 12.9，PyTorch: 2.9.1+cu129，FLA v0.5.0

<a id="cula-window-benchmark-h200-53"></a>

**H200 全融合前向 prefill，作者汇总 28 组**：作者给出平均 1.58×，最小 1.02×、最大 2.51×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_H200.md?plain=1#L53)

### GPU: NVIDIA GB200，CUDA: 13.0，PyTorch: 2.9.1+cu130，Python: 3.12.3

同为单 token（T=1）、K=V=128、H=8/32/64、HV=128、batch 为 1/4/8/16/32/64/128/256，layout 各自对照该运行的 FLA 实现。

<a id="cula-window-benchmark-kda-decode-gb200-11"></a>

**v-last 状态布局**：作者给出平均 1.11×，最小 1.00×、最大 1.25×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_KDA_DECODE_GB200.md?plain=1#L11)

<a id="cula-window-benchmark-kda-decode-gb200-12"></a>

**k-last 状态布局**：作者给出平均 1.24×，最小 1.14×、最大 1.41×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_KDA_DECODE_GB200.md?plain=1#L12)

### GPU: NVIDIA H20-3e，CUDA: 12.8，PyTorch: 2.9.0+cu128，Python: 3.12.3

同为单 token（T=1）、K=V=128、H=8/32/64、HV=128、batch 为 1/4/8/16/32/64/128/256，layout 各自对照该运行的 FLA 实现。

<a id="cula-window-benchmark-kda-decode-h203e-11"></a>

**v-last 状态布局**：作者给出平均 1.05×，最小 0.90×、最大 1.50×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_KDA_DECODE_H203E.md?plain=1#L11)

<a id="cula-window-benchmark-kda-decode-h203e-12"></a>

**k-last 状态布局**：作者给出平均 1.26×，最小 1.13×、最大 1.56×。[原汇总](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/BENCHMARK_KDA_DECODE_H203E.md?plain=1#L12)

<a id="source-p-cula"></a>

## cuLA 的 --ncu 是否自己启动采集器，又是否每次都包含状态重置？

KDA decode 计时对象先做正确性对照（包括最终 state）；--ncu 把 30/200 默认 warmup/rep 改成 1/1。计时 helper 每次先在同一流做 setup 拷贝，才 record start、调用和 record end，默认 IQR 平均；单样本不能估散布。另一 intracard_cp 用一对事件围起整段 n_iters 后除以次数；--ncu 和 sanitizer 均使默认变为 1/1。工具标志本身不能证明已经取得 .ncu-rep。

[bench_kda_decode.py L19–39](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L19-L39) · [utils.py L63–103](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L63-L103) · [bench_intracard_cp.py L117–132](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_intracard_cp.py#L117-L132)

<a id="source-h-orin-e2e"></a>

## 标有 B200 的旧文件里，27% 指哪个设备和计时边界？

实际叙述为 Jetson AGX Orin/SM8.7 上的 wall-x 3B BF16，单张 640×480 图、最多 64 新 token、3 次预热及 10 个计时样本、GPU 锁定 1300.5 MHz。作者表给端到端均值 8681→6360 ms，降幅约 26.74%，另列吞吐 7.4→10.1 tok/s。不要并入 B200/B300；记录为作者旧表，原生产 profiler 版和逐次样本未见。 同一 VQA 提示的两栏标准差为 109、25 ms。由表列 tok/s 算约 +36.5%，这个比例与以慢基线为分母的时延下降约 26.74% 分开。

[orin-profiling-decode-gemm-b200.md L70–87](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L70-L87)

<a id="source-h-orin-window"></a>

## Orin 上 isolated prefill 和端到端 FA2 改动会给相反信号吗？

同文隔离 batch=1、16 heads、D=128、S=420 的 prefill 给 TRT-LLM 0.075、cuDNN 0.127、FA2 0.306 ms。作者另试不传 attn_mask、传 is_causal=True，叙述得到 0.076 ms。端到端 27% 的基线含框架调度和实际后端，两组数字各保留其基线和版本。FlashInfer 一行仅标 TBD，保留未测。

[orin-profiling-decode-gemm-b200.md L184–204](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L184-L204)

<a id="source-h-orin-time"></a>

## “67% 框架开销”是由哪两个测窗相减的？

逐步的原表是 97.2 ms wall 与 29.7 ms kernel，差 67.5 ms，除 wall=69.44%，按 64 步为 4320 ms。段落还给 32.7% 利用率，若采用该量会得另一个补数；原件未提供能将所有余量独归 Python、GIL 或 launch 的逐事件时间线。旧作者另记 FA2 的空闲/高 CPU load 平均值 6360/16289 ms，变慢约 2.56 倍，因果成分仍为作者解释。 29.7/97.2≈30.56%；该页还将 64 步间隙与 1,643 ms 的另一 GEMM 合计比较。

[orin-profiling-decode-gemm-b200.md L157–172](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L157-L172) · [orin-profiling-decode-gemm-b200.md L244–253](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L244-L253)

<a id="source-h-orin-traffic"></a>

## 作者称某步只达到 72% 带宽，能否由同页重量和耗时重算？

原模型约 4.3 GB 权重读量、168 GB/s 参照、约 25.7 ms 的 GEMM 窗。由此算下界 25.60 ms、有效量约 167.32 GB/s，相对所列 168 为 99.59%。72% 缺独立峰值或不同字节分母；不回填。64 MB、256 MB、1 GB 单独缓冲测窗也各有原配置，不能代替模型权重的实测 DRAM 计数。

[orin-profiling-decode-gemm-b200.md L117–141](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L117-L141)

<a id="cula-timing-vs-launch"></a>

## cuLA 的 --ncu 如何改变计时与正确性判断？

chunk_delta_h、fwd_o、intracard_cp、KDA 和其前后向用 --ncu 缩短热身、计时到 1/1。各脚本独立处理 mode；KDA 及部分端到端脚本在 --ncu/--sanitizer 时跳过常规汇总。decode 的 timed() 在每次 start event 之前重置输入或 state，intracard_cp 以单对事件围住 n_iters。应检查实际 invocation 和输出，单点不提供分布。

[bench_chunk_delta_h.py L30](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_chunk_delta_h.py#L30-L464) · [bench_fwd_o.py L35](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_fwd_o.py#L35-L438) · [bench_intracard_cp.py L27](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_intracard_cp.py#L27-L310) · [bench_kda.py L31](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda.py#L31-L446) · [bench_kda_bwd_wy_dqkg_sm100.py L31](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_bwd_wy_dqkg_sm100.py#L31-L405) · [bench_kda_decode.py L33](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L33-L360) · [bench_kda_fused_fwd.py L39](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_fused_fwd.py#L39-L425) · [bench_kda_fwd_bwd_e2e.py L35](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_fwd_bwd_e2e.py#L35-L599)

<a id="history-orin-build"></a>

## 怎样定位 Orin 上罕见的 no kernel image？

这份 wall-x 笔记所述设备是 Jetson AGX Orin（SM8.7、aarch64），沿用 FA2 v2.8.3。作者当时未找到可直接安装的 aarch64 wheel，其 setup 的缺省架构串为 80/90/100/120。实际报 no kernel image 时先检查当前 fatbin 中 cubin/PTX 和平台 ABI。作者为 87 加 compute_87→sm_87 的 gencode，在缺少可导入的 Triton 时改用 PyTorch rotary；以 FLASH_ATTN_CUDA_ARCHS=87、强制源码构建、MAX_JOBS=6、NVCC_THREADS=2 构建 73 个 .cu，约 50 分钟。该错误属作者具体包，不能从一次失败推出所有同主版本小版本 cubin 的兼容性，也不能推出 aarch64 永远不支持 Triton。旧章后文另有 3.6.0 可运行的记录。

[固定旧章与原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L1-L68)

<a id="history-orin-whole-vs-tiles"></a>

## 420 token 的端到端响应与单个 attention tile 该如何配对？

wall-x 3B BF16、640×480 的一张图、VQA、最多生成 64 token，3 次热身、10 次测量、GPU 1300.5 MHz。SDPA→FA2 的时延 8681±109→6360±25 ms，吞吐 7.4→10.1 tok/s，峰值显存 8.19→8.14 GB。RTX 5090 的 59.8 tok/s 是另一系统；不能拿跨卡速度比证明某种 tile 或缓存的贡献。原章按 Orin 的 16 SM、4 MB L2 与约 204 GB/s 规格讨论 420×420 个 FP16 分值（约 344.5 KiB），以及多模态 RoPE 生成的非连续 Q/K 可能多一次 contiguous 拷贝。以下依次是作者报告的 L2 read hit、SM throughput 和 occupancy，生产工具版本与原报告未提供。

| Kernel Type | L2 Read Hit | SM Throughput | Occupancy |
|-------------|-------------|---------------|-----------|
| Prefill (head_dim=96) | 64.9% | 28% | 16.5% |
| ViT (head_dim=96) | 95.9% | 64.2% | 16.9% |
| Decode splitkv | 11.5% | 7.3% | 10% |

[固定旧章与原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L70-L113)

<a id="history-orin-decode-bytes"></a>

## decode 的权重带宽和 kernel 总时长有哪些不同分母？

作者的 GEMM 总和是 6,264 次、1,643 ms，排名列出的四项只是一部分。独立缓冲大小为 64 MB、256 MB、1 GB 时分别给 178.9、168.9、168.1 GB/s。decode 读约 4.3 GB 有效权重的模型用 168 GB/s 得下界约 25.60 ms，25.7 ms 对应约 167.32 GB/s、为 168 的 99.59%；文中另写的 72% 缺少能复算的不同峰值或字节分子。不要以显式读量取代采集的 DRAM 事务。

| Rank | Kernel | Calls | Time (ms) | % GEMM | Characteristic |
|------|--------|-------|-----------|--------|----------------|
| 1 | bf16 64x64 sliced | 3240 | 869 | 52.9% | Decode batch=1 GEMV |
| 2 | bf16 128x128 | 288 | 204 | 12.4% | Prefill/ViT large GEMM |
| 3 | gemv2T | 30 | 112 | 6.8% | LM head projection |
| 4 | cutlass 256x128 | 128 | 98 | 5.9% | Custom dual_asym_gemm |

[固定旧章与原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L115-L141)

<a id="history-orin-quant-path"></a>

## 量化在这份 Orin 案例中做到哪一步？

当前 BF16 走 cuBLAS s16816。旧作者对 INT8 cublasLt、INT4 权重配 FP16 计算列出的约 2×、3–4×属流量模型或计划，INT4 还需要对应 Marlin 实现；原文另列 FP8 的理论约 2×但该卡缺相应 FP8 Tensor Core。作者的 torch.compile 改动只快 1.7%，将其归因于自定义 CUDA op 的 graph break；torch._int_mm 在这个 M=1 GEMV 路径未被支持，bitsandbytes 缺对应预编译核而崩溃。这些失败不等于其他包或以后版本的普遍上限。

[固定旧章与原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L143-L155)

<a id="history-orin-wall-breakdown"></a>

## 67.5 ms 的差值能证明 Python 独占了多少时间？

每步 97.2 ms wall 减 GPU kernels 的 29.7 ms 是 67.5 ms，约为 69.44%；乘 64 为 4,320 ms。32.7% 是旧文另一个利用率，不能不加区分地取补数。作者记每轮 52,280 次 launch、20.7 µs 调度时延，列 generate 调度、动态 KV、GIL/回收等可能因素；需要同一进程流与 kernel 的时间线才能给每项分摊。

[固定旧章与原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L157-L172)

<a id="history-orin-mask-backend"></a>

## 切换 mask 与编译后端时，哪个 prefill 数能复用？

作者称 TRT-LLM 包含 180 个 SM8.7 专用 cubin，开源 FA2 v2.8.3 采用通用 sm8x 模板，两个来源的编译方式和布局优化不同。隔离 B=1、16 heads、D=128、S=420 时，TRT-LLM FMHA / cuDNN SDPA / 开源 FA2 分别 0.075/0.127/0.306 ms。去掉 attn_mask 并设 is_causal=True 时另报 0.076 ms。FlashInfer 只列通过架构环境变量尝试的 Python 入口，时长 TBD。作者称整轮 attention 仅占 GPU 时间约 1.4%，并估计单换 cubin 节省约 20 ms；全模型 27% 的下降不能仅按这组单核数归因。

[固定旧章与原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L174-L204)

<a id="history-orin-full-model-scope"></a>

## wall-x 的运行时迁移缺哪些部件？

该代 wall-x 包含标准 Qwen2.5 视觉编码器和带 GQA 的文本 decoder，另外还有 TokenTypeRouter、自定义 CUDA 算子、Flow Matching 的 Euler 更新和动态 KV 截断。旧文称 TRT-LLM 的 VQA 需要 MoE 插件，原集成中静态图缺 ODE 动态替换，llama.cpp 对当时六个自定义操作及路由也缺直接路径。这限定到当时的方案，不能宣布一般运行时永远不可实现。旧文按 C++ 运行时、INT8、CUDA Graph 的顺序列约 4320、800、260 ms 的预估；GEMM 占 GPU 时间 78.8% 与 GPU 时间占 wall 32.7% 的分母不同，三项节省不能相加为实测速度。

[固定旧章与原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L206-L228)

<a id="history-orin-load-state"></a>

## 高 CPU 负载时 GPU 响应的变化属于什么证据？

同一旧案例 FA2 的系统负载均值 <5 时为 6360±25 ms，约 18 时为 16289±1410 ms，均值约 2.56 倍。作者提出统一内存带宽竞争和 launch doorbell 等解释；没有进程级时间线/硬件计数将它们逐项归因。本例可把 CPU 负载、编译路径和 mask 后端列为复测条件，并分别测吞吐/延迟；自述的总体最优路线和未实施的估计不充当跑分。

[固定旧章与原条件](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L244-L264)

<a id="sm120-source-fa-dispatch"></a>

## vLLM 的 SM120 调用为何需要另查实际分派？

该 BF16 causal GQA 样例的 vLLM 调用完成并产生对应形状，可作数值参考。约 99 µs 是作者把约 100 MB 除以 1010 GB/s 的内存估算，未计 attention 计算；1645.72 µs 与该数的比值约 16.6，不能证明选中了通用 fallback。需要固定二进制、实际 kernel 名与 ISA/调度路径才能确定。SM120 这条实现按 warp MMA 和本卡可用 shared 做 tile 选择，不能直接搬 SM90 WGMMA 或 SM100 TMEM 的实现。

[sm120-flash-attn-vllm-no-fast-path](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/sm120-flash-attn-vllm-no-fast-path.md?plain=1#L5-L54) · [sm120-fused-fa-epilogue-nvfp4-bf16-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L115-L121)

<a id="sm120-source-fa-delivery"></a>

## SM120 的两个注意力阶段合起来实际快多少？

RTX PRO 5000 的原例使用 causal GQA，Q=(6144,16,256)，K/V=(6144,2,256)，下游乘 BF16 sigmoid gate，再按 16 元素打包 e2m1 与 e4m3 scale。按旧表的两段相加，SDPA+V0 为 1824.88 µs，vLLM+V2 为 1734.85 µs，前者除以后者为 **1.052×**；注意力单段为 1736.83/1645.72≈1.055×。旧表把总体写成 1.07×。结案修订 acf6e79 明确保留 V0 独立量化，混合路径 0412f33 列作历史试验。

[sm120-fused-fa-epilogue-nvfp4-bf16-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L3-L213)

<a id="sm120-source-fa-traffic"></a>

## 改用 cp.async 和 TMA 后，独立量化的瓶颈移到哪里？

V0 每个线程处理一个 scale block，向量读 attn/gate，求 amax 后写打包 FP4 与 swizzled scale。计数窗报读 100.66 MB、写 14.16 MB，工具列 1010 GB/s，除以另测 D2D 1099 GB/s 为 91.9%。三个计数窗 V0/V1/V2 时长为 103.58/105.02/103.94 µs；V0 的 event 窗另为 88.05 µs。V1 单 stage commit/wait；V2 2 stages、1 producer + 8 consumer，等待约从 42 减至 10 周期，achieved occupancy 从 83.59% 降至 18.58%。以活跃 warp 除以每指令周期只能作归因估算。输入/输出实际字节合计与不同来源列的速率、时间不能强行互算；另查该 action 的计时与分母。

[sm120-fused-fa-epilogue-nvfp4-bf16-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L28-L213)

<a id="sm120-source-fa-l1"></a>

## 怎样查 TMA 流是否真在 LSU 全局读路径命中？

V2 的历史记录有 6144 次 TMA、990 次 global load 和 196608 次 shared load，LSU global load 为 990 sectors、lookup hit 为 880（88.89%），对应少量标量等路径。headline L1/TEX 49.92% 的分母与这两个窄计数不同。不能只由这组数断言所有地址/所有架构上的 shared 命中如何计入总体指标。查原指标的单位、pipe、space、op 与 sector，再归因给传输。

[sm120-fused-fa-epilogue-nvfp4-bf16-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L59-L70)

<a id="sm120-source-fa-sweep"></a>

## 固定 K 的六个长度分别通过了什么验收？

Stage 4 在 512/1024/2048/4096/8192 报 bit-exact，6144 报 rel_err≈1.6e−4，门限 5e−3。原表的 event P50 为 56.4/54.7/61.0/67.4/129.1/163.0 µs，各行 end-to-end 为 1.26/1.65/1.85/1.61/1.55/1.43×，全窗跨度是 **1.26–1.85×**。单独 epilogue 在 512 仅 0.90×；“Stage 0 sum”与“fused-epilogue speedup”分母不同，不能互除代替相应对照。计数带宽 566→1031 GB/s，相对 1099 GB/s 为 51.5%→93.8%。原先另提的变 K、M=1/128 和非整齐尾部并无这六项的验收。

[sm120-fused-fa-epilogue-nvfp4-bf16-optimization](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L219-L297)

<a id="native-method-bench-kda-decode"></a>

## KDA 解码怎样将 reset、state 布局和统计分开？

同一配置下分别建立 cuLA 的 v-last、k-last 和 FLA 的 v-last closure，setup 闭包复原各自状态，计时与输出/状态比较分开。k-last 的结果须重排到 v-last 再比；速比两列共用 FLA 分子。报告保存设备、Torch/CUDA、N/H/HV/K/V、warmup/rep，列里的均值是已算 speedup 的平均，不是两个平均时间的商。

<details>
<summary>原函数、直接消费与分支</summary>

| 原函数 | 同文件调用/框架入口 | 选取的条件与返回 | 固定原文 |
|---|---|---|---|
| <a id="native-method-bench-kda-decode-64"></a><code>make_inputs</code> | run_config L213 | <code>(q, k, v, a, b, A_log, dt_bias, state)</code> | [64–75](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L64-L75) |
| <a id="native-method-bench-kda-decode-78"></a><code>to_v_last_state</code> | run_config L294 | <code>layout == &#x27;kv&#x27; / layout == &#x27;vk&#x27; → state</code> | [78–83](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L78-L83) |
| <a id="native-method-bench-kda-decode-86"></a><code>normalize_gpu_type</code> | default_report_path L203 | <code>re.fullmatch(&#x27;H\\d+&#x27;, left) and re.fullmatch(&#x27;\\d+[A-Z]+&#x27;, right) / &#x27;RTX&#x27; in tokens → f&#x27;{left}{right}&#x27;</code> | [86–108](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L86-L108) |
| <a id="native-method-bench-kda-decode-111"></a><code>write_markdown_report</code> | main L444 | <code>按原作用域执行</code> | [111–199](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L111-L199) |
| <a id="native-method-bench-kda-decode-128"></a><code>write_markdown_report.summary</code> | write_markdown_report L144；write_markdown_report L145 | <code>not vals → &#x27;n/a&#x27;</code> | [128–131](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L128-L131) |
| <a id="native-method-bench-kda-decode-202"></a><code>default_report_path</code> | main L443 | <code>pathlib.Path(f&#x27;BENCHMARK_KDA_DECODE_{normalize_gpu_type(gpu_name)}.md&#x27;)</code> | [202–203](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L202-L203) |
| <a id="native-method-bench-kda-decode-209"></a><code>run_config</code> | main.print_section L398 | <code>ncu_mode → 按原作用域执行</code> | [209–345](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L209-L345) |
| <a id="native-method-bench-kda-decode-229"></a><code>run_config.call_cula_v_last</code> | run_config L286；run_config L317 | <code>按原作用域执行</code> | [229–246](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L229-L246) |
| <a id="native-method-bench-kda-decode-248"></a><code>run_config.call_cula_k_last</code> | run_config L287；run_config L320 | <code>按原作用域执行</code> | [248–265](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L248-L265) |
| <a id="native-method-bench-kda-decode-267"></a><code>run_config.call_fla_v_last</code> | run_config L288；run_config L323 | <code>按原作用域执行</code> | [267–283](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L267-L283) |
| <a id="native-method-bench-kda-decode-306"></a><code>run_config.setup_cula_v_last</code> | run_config L317 | <code>按原作用域执行</code> | [306–307](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L306-L307) |
| <a id="native-method-bench-kda-decode-309"></a><code>run_config.setup_cula_k_last</code> | run_config L320 | <code>按原作用域执行</code> | [309–310](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L309-L310) |
| <a id="native-method-bench-kda-decode-312"></a><code>run_config.setup_fla_v_last</code> | run_config L323 | <code>按原作用域执行</code> | [312–313](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L312-L313) |
| <a id="native-method-bench-kda-decode-351"></a><code>build_parser</code> | main L372 | <code>parser</code> | [351–368](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L351-L368) |
| <a id="native-method-bench-kda-decode-371"></a><code>main</code> | &lt;module&gt; L451 | <code>args.K != 128 or args.V != 128 / args.output is not None → (args, gpu_name, all_sections)</code> | [371–447](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L371-L447) |
| <a id="native-method-bench-kda-decode-387"></a><code>main.print_section</code> | main L439 | <code>按原作用域执行</code> | [387–436](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_kda_decode.py#L387-L436) |

</details>

<a id="native-method-utils"></a>

## 同一份 cuLA 工具中的相对误差与 event 毫秒怎样复算？

计时用同一 rep 的 begin/end event 计毫秒；setup_fn 在 begin 之前。空表返回 0，mean 对所有样本求均值，iqr_mean 在样本数大于 2 时先排序取 [n//4:3*n//4]。ncu 或 sanitizer 模式的通用助手将 warmup/rep 设为 1/1。误差先把 ref/out 转 FP32，按 diff 算 max、mean 和 RMS；relative RMS 除以 RMS(ref)+1e−8。relative max 通常除以 max(abs(ref))，带 rhs 的变体除以 max(abs(out))，分母≤0 时 _relative_max 返回 0。这是各 wrapper 选择的返回值，比较时保留元组顺序。

<details>
<summary>原函数、直接消费与分支</summary>

| 原函数 | 同文件调用/框架入口 | 选取的条件与返回 | 固定原文 |
|---|---|---|---|
| <a id="native-method-utils-29"></a><code>get_gpu_name</code> | get_env_info L47 | <code>torch.cuda.is_available() → torch.cuda.get_device_name(0)</code> | [29–33](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L29-L33) |
| <a id="native-method-utils-36"></a><code>get_env_info</code> | 模块导出 get_env_info | <code>&#x27;release&#x27; in line → {&#x27;gpu&#x27;: get_gpu_name(), &#x27;cuda&#x27;: cuda_version, &#x27;torch&#x27;: torch.__version__}</code> | [36–50](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L36-L50) |
| <a id="native-method-utils-57"></a><code>set_seed</code> | prepare_safe_gate_inputs L444；prepare_intra_inputs L505；prepare_bwd_wy_dqkg_fused_inputs L571 | <code>按原作用域执行</code> | [57–60](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L57-L60) |
| <a id="native-method-utils-63"></a><code>benchmark_cuda_fn</code> | benchmark_cuda_mode_fn L119；time_cuda_fn L131 | <code>setup_fn is not None / setup_fn is not None → 0.0</code> | [63–93](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L63-L93) |
| <a id="native-method-utils-96"></a><code>resolve_benchmark_repeats</code> | benchmark_cuda_mode_fn L113 | <code>ncu_mode or sanitizer_mode → (1, 1)</code> | [96–100](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L96-L100) |
| <a id="native-method-utils-103"></a><code>benchmark_cuda_mode_fn</code> | 模块导出 benchmark_cuda_mode_fn | <code>benchmark_cuda_fn(fn, setup_fn=setup_fn, warmup=warmup, rep=rep, aggregate=&#x27;mean&#x27;)</code> | [103–119](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L103-L119) |
| <a id="native-method-utils-122"></a><code>triton_bench_fn</code> | 模块导出 triton_bench_fn | <code>triton.testing.do_bench(fn, **kwargs)</code> | [122–126](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L122-L126) |
| <a id="native-method-utils-129"></a><code>time_cuda_fn</code> | 模块导出 time_cuda_fn | <code>benchmark_cuda_fn(fn, warmup=warmup, rep=iters, aggregate=&#x27;mean&#x27;)</code> | [129–131](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L129-L131) |
| <a id="native-method-utils-134"></a><code>_error_stats</code> | rmse_rel_max L152；relative_rms_error L159；relative_rms_error_rel_max L165；rmse_rel_max_mean_abs L173；rmse_rel_max_mean_abs_rhs L180 | <code>(ref_f, out_f, max_diff, mean_diff, rmse, ref_rms)</code> | [134–143](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L134-L143) |
| <a id="native-method-utils-146"></a><code>_relative_max</code> | rmse_rel_max L153；relative_rms_error_rel_max L167；rmse_rel_max_mean_abs L174；rmse_rel_max_mean_abs_rhs L181；relative_rms_error_rel_max_mean_abs L189 | <code>max_diff / denom if denom &gt; 0 else 0.0</code> | [146–147](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L146-L147) |
| <a id="native-method-utils-150"></a><code>rmse_rel_max</code> | 模块导出 rmse_rel_max | <code>(rmse, rel_max)</code> | [150–154](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L150-L154) |
| <a id="native-method-utils-157"></a><code>relative_rms_error</code> | relative_rms_error_rel_max L166；relative_rms_error_rel_max_mean_abs L188；relative_rms_error_rel_max_mean_abs_rhs L196；relative_rms_error_max_mean_abs L204；relative_rms_error_max_rel_mean_abs L211 | <code>rmse / (ref_rms + 1e-08)</code> | [157–160](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L157-L160) |
| <a id="native-method-utils-163"></a><code>relative_rms_error_rel_max</code> | 模块导出 relative_rms_error_rel_max | <code>(relative_rms, rel_max)</code> | [163–168](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L163-L168) |
| <a id="native-method-utils-171"></a><code>rmse_rel_max_mean_abs</code> | 模块导出 rmse_rel_max_mean_abs | <code>(rmse, rel_max, mean_diff)</code> | [171–175](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L171-L175) |
| <a id="native-method-utils-178"></a><code>rmse_rel_max_mean_abs_rhs</code> | 模块导出 rmse_rel_max_mean_abs_rhs | <code>(rmse, rel_max, mean_diff)</code> | [178–182](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L178-L182) |
| <a id="native-method-utils-185"></a><code>relative_rms_error_rel_max_mean_abs</code> | 模块导出 relative_rms_error_rel_max_mean_abs | <code>(relative_rms, rel_max, mean_diff)</code> | [185–190](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L185-L190) |
| <a id="native-method-utils-193"></a><code>relative_rms_error_rel_max_mean_abs_rhs</code> | 模块导出 relative_rms_error_rel_max_mean_abs_rhs | <code>(relative_rms, rel_max, mean_diff)</code> | [193–198](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L193-L198) |
| <a id="native-method-utils-201"></a><code>relative_rms_error_max_mean_abs</code> | 模块导出 relative_rms_error_max_mean_abs | <code>(relative_rms_error(ref, out), max_diff, mean_diff)</code> | [201–204](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L201-L204) |
| <a id="native-method-utils-207"></a><code>relative_rms_error_max_rel_mean_abs</code> | 模块导出 relative_rms_error_max_rel_mean_abs | <code>(relative_rms_error(ref, out), max_diff, rel_max_diff, mean_diff)</code> | [207–211](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L207-L211) |
| <a id="native-method-utils-214"></a><code>max_mean_abs_diff</code> | 模块导出 max_mean_abs_diff | <code>(max_diff, mean_diff)</code> | [214–217](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L214-L217) |
| <a id="native-method-utils-220"></a><code>max_rel_mean_abs_diff</code> | 模块导出 max_rel_mean_abs_diff | <code>(max_diff, rel_max_diff, mean_diff)</code> | [220–224](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L220-L224) |
| <a id="native-method-utils-227"></a><code>exclusive_cumsum</code> | 模块导出 exclusive_cumsum | <code>r</code> | [227–231](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L227-L231) |
| <a id="native-method-utils-234"></a><code>multidist_randn</code> | 模块导出 multidist_randn | <code>data.T.contiguous()</code> | [234–238](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L234-L238) |
| <a id="native-method-utils-241"></a><code>multidist_randu</code> | gen_qkv L249 | <code>data.T.contiguous()</code> | [241–244](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L241-L244) |
| <a id="native-method-utils-247"></a><code>gen_qkv</code> | 模块导出 gen_qkv | <code>(q, k, v)</code> | [247–260](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L247-L260) |
| <a id="native-method-utils-263"></a><code>generate_random_seq_lens</code> | 模块导出 generate_random_seq_lens | <code>total_len &gt;= num_seqs * min_seq_len / variance == 0.0 → seq_lens</code> | [263–352](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L263-L352) |
| <a id="native-method-utils-360"></a><code>gen_uniform</code> | build_varlen_configs L406 | <code>lens</code> | [360–365](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L360-L365) |
| <a id="native-method-utils-368"></a><code>gen_skewed</code> | build_varlen_configs L408 | <code>N == 1 → [T]</code> | [368–374](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L368-L374) |
| <a id="native-method-utils-377"></a><code>gen_random</code> | build_varlen_configs L410 | <code>lens.tolist()</code> | [377–385](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L377-L385) |
| <a id="native-method-utils-388"></a><code>build_varlen_configs</code> | 模块导出 build_varlen_configs | <code>T // N &lt; 1 / d == &#x27;uniform&#x27; → configs</code> | [388–414](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L388-L414) |
| <a id="native-method-utils-422"></a><code>prepare_safe_gate_inputs</code> | 模块导出 prepare_safe_gate_inputs | <code>HV &gt;= H and HV % H == 0 / batch_size != 1 → 按原作用域执行</code> | [422–482](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L422-L482) |
| <a id="native-method-utils-485"></a><code>prepare_intra_inputs</code> | 模块导出 prepare_intra_inputs | <code>HV &gt;= H and HV % H == 0 / batch_size != 1 → (q, k, v, g, beta, scale, cu_seqlens, chunk_indices)</code> | [485–538](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L485-L538) |
| <a id="native-method-utils-541"></a><code>prepare_bwd_wy_dqkg_fused_inputs</code> | 模块导出 prepare_bwd_wy_dqkg_fused_inputs | <code>HV is None / cu_seqlens is not None → dict(q=q, k=k, v=v, v_new=v_new, g=g, beta=beta, A=A, h=h, dh=dh, do=do, dv=dv, scale=scale, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices)</code> | [541–639](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/utils.py#L541-L639) |

</details>

<a id="native-method-bench-intracard-cp"></a>

## 预测 intracard CP 与原基准实际执行分别观察什么？

预测先用 seq_lens 的 exclusive cumsum、num_sms、H 和 BT 检查开关，未通过返回 (False,0)。通过后由最大序长、序列数计算子段长度并返回 split_info 与 total_subseqs。执行路径在同一输入开/关 CP，output_final_state=False；计时一对 CUDA event 包围 n_iters 次执行，再除以 n_iters。预测的子段数不证明实际时长。

<details>
<summary>原函数、直接消费与分支</summary>

| 原函数 | 同文件调用/框架入口 | 选取的条件与返回 | 固定原文 |
|---|---|---|---|
| <a id="native-method-bench-intracard-cp-98"></a><code>cp_on</code> | run_cp L136 | <code>enable / old is None → 按原作用域执行</code> | [98–111](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_intracard_cp.py#L98-L111) |
| <a id="native-method-bench-intracard-cp-117"></a><code>time_kernel</code> | bench_cp L208；bench_cp L209 | <code>warmup is None / n_iters is None → start_evt.elapsed_time(end_evt) / n_iters</code> | [117–132](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_intracard_cp.py#L117-L132) |
| <a id="native-method-bench-intracard-cp-135"></a><code>run_cp</code> | bench_cp L208；bench_cp L209 | <code>按原作用域执行</code> | [135–153](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_intracard_cp.py#L135-L153) |
| <a id="native-method-bench-intracard-cp-156"></a><code>predict_cp</code> | bench_cp L193 | <code>not should_use_intracard_cp(cu, num_sms, H, BT) → (False, 0)</code> | [156–166](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_intracard_cp.py#L156-L166) |
| <a id="native-method-bench-intracard-cp-172"></a><code>bench_cp</code> | main L315 | <code>results</code> | [172–226](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_intracard_cp.py#L172-L226) |
| <a id="native-method-bench-intracard-cp-232"></a><code>print_report</code> | main L316 | <code>not h_results / triggered → 按原作用域执行</code> | [232–287](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_intracard_cp.py#L232-L287) |
| <a id="native-method-bench-intracard-cp-293"></a><code>main</code> | &lt;module&gt; L321 | <code>args.ncu / args.sanitizer → results</code> | [293–317](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/benchmarks/bench_intracard_cp.py#L293-L317) |

</details>

<a id="native-method-bench-ssu-sweep-mtp"></a>

## MTP 的 NCU 单次返回值能否当成零毫秒？

这里用保留 stride 的 state 副本、预分配 out 和公共 kwargs，分别适配 Triton/FlashInfer。ncu 分支只调用一次后同步并返回 0.0 占位；常规分支在 dry_run=100 ms 后测重复操作，返回样本 median（ms），RuntimeError 用 infinity 标记。中间状态槽位、cache_steps、Philox 与 disable_state_update 必须随这条路径传递。

<details>
<summary>原函数、直接消费与分支</summary>

| 原函数 | 同文件调用/框架入口 | 选取的条件与返回 | 固定原文 |
|---|---|---|---|
| <a id="native-method-bench-ssu-sweep-mtp-28"></a><code>create_benchmark_inputs</code> | run_measurement L234 | <code>按原作用域执行</code> | [28–56](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_mtp.py#L28-L56) |
| <a id="native-method-bench-ssu-sweep-mtp-59"></a><code>benchmark_kernel</code> | run_measurement L264 | <code>ncu → 0.0</code> | [59–118](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_mtp.py#L59-L118) |
| <a id="native-method-bench-ssu-sweep-mtp-121"></a><code>make_triton_wrapper</code> | run_measurement L255 | <code>wrapper</code> | [121–167](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_mtp.py#L121-L167) |
| <a id="native-method-bench-ssu-sweep-mtp-124"></a><code>make_triton_wrapper.wrapper</code> | make_triton_wrapper L167 | <code>按原作用域执行</code> | [124–165](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_mtp.py#L124-L165) |
| <a id="native-method-bench-ssu-sweep-mtp-170"></a><code>make_flashinfer_wrapper</code> | run_measurement L256；run_measurement L257；run_measurement L258；run_measurement L259 | <code>wrapper</code> | [170–217](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_mtp.py#L170-L217) |
| <a id="native-method-bench-ssu-sweep-mtp-173"></a><code>make_flashinfer_wrapper.wrapper</code> | make_flashinfer_wrapper L217 | <code>按原作用域执行</code> | [173–215](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_mtp.py#L173-L215) |
| <a id="native-method-bench-ssu-sweep-mtp-220"></a><code>run_measurement</code> | &lt;module&gt; L384 | <code>philox_rounds is not None → results</code> | [220–276](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_mtp.py#L220-L276) |
| <a id="native-method-bench-ssu-sweep-mtp-346"></a><code>parse_dtype_spec</code> | &lt;module&gt; L363 | <code>m / spec not in _dtype_name_to_torch → (spec, _dtype_name_to_torch[base], rounds)</code> | [346–360](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_mtp.py#L346-L360) |

</details>

<a id="native-method-bench-ssu-sweep-sol"></a>

## SSU 的 SOL 分母如何随中间状态缓冲和 z 改变？

bytes 用 tensor 大小计读写。输出按 x 形状，带 intermediate buffer 时写被索引的中间状态，否则按读入状态大小计回写；这是算法流量模型。FLOPs 以 B×T×H×D 为外层，逐个 dstate 计状态更新 3 和归约 2，另计预处理 7、D*x 累加 2、存在 z 时另加 5。峰值按设备表的 SIMT FP32 和带宽分别折算。模型字节和等价 FLOPs 均不代表报告测得的 DRAM 字节或 tensor-core 指令。

<details>
<summary>原函数、直接消费与分支</summary>

| 原函数 | 同文件调用/框架入口 | 选取的条件与返回 | 固定原文 |
|---|---|---|---|
| <a id="native-method-bench-ssu-sweep-sol-51"></a><code>_lookup_gpu</code> | get_peak_simt_fp32_tflops L73 | <code>override is not None / key.lower() in gpu_name.lower() → override</code> | [51–61](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L51-L61) |
| <a id="native-method-bench-ssu-sweep-sol-64"></a><code>get_peak_bandwidth_tb_s</code> | &lt;module&gt; L490 | <code>override is not None → override</code> | [64–68](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L64-L68) |
| <a id="native-method-bench-ssu-sweep-sol-71"></a><code>get_peak_simt_fp32_tflops</code> | &lt;module&gt; L491 | <code>_lookup_gpu(_PEAK_SIMT_FP32_TFLOPS, gpu_name, override, &#x27;TFLOPS&#x27;)</code> | [71–73](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L71-L73) |
| <a id="native-method-bench-ssu-sweep-sol-76"></a><code>tensor_size_bytes</code> | compute_problem_bytes L106；compute_problem_bytes L116；compute_problem_bytes L110；compute_problem_bytes L112；compute_problem_bytes L114 | <code>n_elems * t.element_size()</code> | [76–85](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L76-L85) |
| <a id="native-method-bench-ssu-sweep-sol-88"></a><code>compute_problem_bytes</code> | &lt;module&gt; L533 | <code>inputs.get(&#x27;z&#x27;) is not None / inputs.get(&#x27;intermediate_slot_idx&#x27;) is not None → read_bytes + write_bytes</code> | [88–127](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L88-L127) |
| <a id="native-method-bench-ssu-sweep-sol-130"></a><code>compute_problem_flops</code> | &lt;module&gt; L534 | <code>x.dim() == 4 → flops_precompute + flops_state + flops_output + flops_gating</code> | [130–175](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L130-L175) |
| <a id="native-method-bench-ssu-sweep-sol-178"></a><code>create_benchmark_inputs</code> | run_measurement L335 | <code>按原作用域执行</code> | [178–206](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L178-L206) |
| <a id="native-method-bench-ssu-sweep-sol-209"></a><code>benchmark_kernel</code> | run_measurement L364 | <code>ncu → 0.0</code> | [209–268](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L209-L268) |
| <a id="native-method-bench-ssu-sweep-sol-271"></a><code>make_flashinfer_wrapper</code> | run_measurement L356；run_measurement L357；run_measurement L358；run_measurement L359 | <code>wrapper</code> | [271–318](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L271-L318) |
| <a id="native-method-bench-ssu-sweep-sol-274"></a><code>make_flashinfer_wrapper.wrapper</code> | make_flashinfer_wrapper L318 | <code>按原作用域执行</code> | [274–316](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L274-L316) |
| <a id="native-method-bench-ssu-sweep-sol-321"></a><code>run_measurement</code> | &lt;module&gt; L515 | <code>philox_rounds is not None → (results, inputs)</code> | [321–376](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L321-L376) |
| <a id="native-method-bench-ssu-sweep-sol-458"></a><code>parse_dtype_spec</code> | &lt;module&gt; L475 | <code>m / spec not in _dtype_name_to_torch → (spec, _dtype_name_to_torch[base], rounds)</code> | [458–472](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_ssu_sweep_sol.py#L458-L472) |

</details>

<a id="native-method-bench-checkpointing-ssu"></a>

## checkpointing SSU 的 graph、eager 和 CUPTI 三种微秒窗口如何区分？

graph 路径先 eager 触发 autotune，再把 warmup 和逐次 external event 对捕获到同一图，replay 一次；reset 与可选 L2 flush 在各自 begin 前。eager 每次同步后取 elapsed_time×1000。CUPTI 两个 callback 分别请求 8 MiB buffer、读取活动记录与 correlation ID；同一 run closure 的每次 launch 仍要按活动种类/关联窗口归并。median 用 statistics.median，P95/P99 为排序后索引 int(.95n)/int(.99n)。格式化、tee、文件输出沿已有样本，不增加采集。

<details>
<summary>原函数、直接消费与分支</summary>

| 原函数 | 同文件调用/框架入口 | 选取的条件与返回 | 固定原文 |
|---|---|---|---|
| <a id="native-method-bench-checkpointing-ssu-113"></a><code>parse_state_spec</code> | _run_benchmark L1244 | <code>not m or m.group(1) not in STATE_DTYPE_MAP / philox &gt; 0 and dtype not in _PHILOX_STATE_DTYPES → (dtype, philox, s)</code> | [113–139](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L113-L139) |
| <a id="native-method-bench-checkpointing-ssu-142"></a><code>_init_l2_flush</code> | _flush_l2 L150；_time_kernel L960；_run_benchmark L1263 | <code>按原作用域执行</code> | [142–144](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L142-L144) |
| <a id="native-method-bench-checkpointing-ssu-147"></a><code>_flush_l2</code> | _time_kernel_eager L822 | <code>_l2_flush is None → 按原作用域执行</code> | [147–152](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L147-L152) |
| <a id="native-method-bench-checkpointing-ssu-160"></a><code>_build_tensors</code> | build_kernel_inputs L454 | <code>is_quantized / state_dtype == torch.float8_e4m3fn → 按原作用域执行</code> | [160–303](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L160-L303) |
| <a id="native-method-bench-checkpointing-ssu-408"></a><code>KernelInputs.reset</code> | time_kernel L551 | <code>self.state_scale_work is not None → 按原作用域执行</code> | [408–418](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L408-L418) |
| <a id="native-method-bench-checkpointing-ssu-421"></a><code>build_kernel_inputs</code> | _bench_config L1019 | <code>按原作用域执行</code> | [421–496](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L421-L496) |
| <a id="native-method-bench-checkpointing-ssu-499"></a><code>time_kernel</code> | _bench_config L1048；_bench_config L1148；_bench_config L1178；_bench_config L1116 | <code>timing is None / autotune is None → _time_kernel(timing, run_fn, inputs.reset, tag)</code> | [499–551](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L499-L551) |
| <a id="native-method-bench-checkpointing-ssu-554"></a><code>_make_run_closure</code> | time_kernel L544 | <code>kernel == &#x27;cuda-incr&#x27; / kernel == &#x27;incremental&#x27; → _run</code> | [554–721](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L554-L721) |
| <a id="native-method-bench-checkpointing-ssu-568"></a><code>_make_run_closure._run</code> | _make_run_closure L592；_make_run_closure L653；_make_run_closure L689；_make_run_closure L719 | <code>按原作用域执行</code> | [568–590](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L568-L590) |
| <a id="native-method-bench-checkpointing-ssu-618"></a><code>_make_run_closure._one_launch</code> | _make_run_closure._run L651 | <code>按原作用域执行</code> | [618–647](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L618-L647) |
| <a id="native-method-bench-checkpointing-ssu-649"></a><code>_make_run_closure._run</code> | _make_run_closure L592；_make_run_closure L653；_make_run_closure L689；_make_run_closure L719 | <code>按原作用域执行</code> | [649–651](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L649-L651) |
| <a id="native-method-bench-checkpointing-ssu-669"></a><code>_make_run_closure._run</code> | _make_run_closure L592；_make_run_closure L653；_make_run_closure L689；_make_run_closure L719 | <code>按原作用域执行</code> | [669–687](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L669-L687) |
| <a id="native-method-bench-checkpointing-ssu-698"></a><code>_make_run_closure._run</code> | _make_run_closure L592；_make_run_closure L653；_make_run_closure L689；_make_run_closure L719 | <code>inputs.state_scale_work is not None → 按原作用域执行</code> | [698–717](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L698-L717) |
| <a id="native-method-bench-checkpointing-ssu-729"></a><code>_compute_stats</code> | _time_kernel_cuda_graph L798；_time_kernel_eager L830；_time_kernel_cupti L942 | <code>(median_us, p95_us, p99_us)</code> | [729–735](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L729-L735) |
| <a id="native-method-bench-checkpointing-ssu-738"></a><code>_time_kernel_cuda_graph</code> | _time_kernel L976 | <code>args.l2_flush / args.l2_flush → _compute_stats(latencies_us)</code> | [738–798](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L738-L798) |
| <a id="native-method-bench-checkpointing-ssu-801"></a><code>_time_kernel_eager</code> | _time_kernel L977 | <code>args.l2_flush → _compute_stats(latencies_us)</code> | [801–830](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L801-L830) |
| <a id="native-method-bench-checkpointing-ssu-833"></a><code>_time_kernel_cupti</code> | _time_kernel L974 | <code>args.l2_flush / cid in corr_to_kernels → _compute_stats(latencies_us)</code> | [833–942](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L833-L942) |
| <a id="native-method-bench-checkpointing-ssu-844"></a><code>_time_kernel_cupti._buf_requested</code> | _time_kernel_cupti L893 | <code>(8 * 1024 * 1024, 0)</code> | [844–845](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L844-L845) |
| <a id="native-method-bench-checkpointing-ssu-847"></a><code>_time_kernel_cupti._buf_completed</code> | _time_kernel_cupti L893 | <code>a.kind in (cupti.ActivityKind.CONCURRENT_KERNEL, cupti.ActivityKind.MEMCPY, cupti.ActivityKind.MEMSET) / a.kind in (cupti.ActivityKind.RUNTIME, cupti.ActivityKind.DRIVER) → 按原作用域执行</code> | [847–856](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L847-L856) |
| <a id="native-method-bench-checkpointing-ssu-948"></a><code>_time_kernel</code> | time_kernel L551 | <code>args.l2_flush and _l2_flush is None / args.cupti → _time_kernel_cupti(args, run_fn, reset_fn, tag)</code> | [948–977](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L948-L977) |
| <a id="native-method-bench-checkpointing-ssu-985"></a><code>_bench_config</code> | _run_benchmark L1302 | <code>baseline_fn is not None / bsm is not None → 按原作用域执行</code> | [985–1196](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L985-L1196) |
| <a id="native-method-bench-checkpointing-ssu-1070"></a><code>_bench_config._parse_sweep</code> | _bench_config L1075；_bench_config L1076；_bench_config L1077；_bench_config L1078；_bench_config L1079 | <code>val is None → [None]</code> | [1070–1073](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1070-L1073) |
| <a id="native-method-bench-checkpointing-ssu-1199"></a><code>_print_row</code> | _bench_config L1057；_bench_config L1157；_bench_config L1185；_bench_config L1126 | <code>按原作用域执行</code> | [1199–1218](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1199-L1218) |
| <a id="native-method-bench-checkpointing-ssu-1226"></a><code>_run_benchmark</code> | &lt;module&gt; L1543 | <code>args.nheads % args.tp_size == 0 / args.ngroups % args.tp_size == 0 → 按原作用域执行</code> | [1226–1316](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1226-L1316) |
| <a id="native-method-bench-checkpointing-ssu-1324"></a><code>_parse_args</code> | &lt;module&gt; L1522 | <code>parser.parse_args()</code> | [1324–1496](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1324-L1496) |
| <a id="native-method-bench-checkpointing-ssu-1502"></a><code>_Tee.__init__</code> | &lt;module&gt; L1537 | <code>parent → 按原作用域执行</code> | [1502–1507](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1502-L1507) |
| <a id="native-method-bench-checkpointing-ssu-1509"></a><code>_Tee.write</code> | _Tee.write L1510；_Tee.write L1511 | <code>按原作用域执行</code> | [1509–1511](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1509-L1511) |
| <a id="native-method-bench-checkpointing-ssu-1513"></a><code>_Tee.flush</code> | _Tee.flush L1514；_Tee.flush L1515 | <code>按原作用域执行</code> | [1513–1515](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1513-L1515) |
| <a id="native-method-bench-checkpointing-ssu-1517"></a><code>_Tee.close</code> | _Tee.close L1518；&lt;module&gt; L1547 | <code>按原作用域执行</code> | [1517–1518](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_checkpointing_ssu.py#L1517-L1518) |

</details>

<a id="project-reading-1b853f9031299"></a>

## FFPA 的 1.8–3× 在什么比较范围内？

旧 LeetCUDA README 以 head_dim>256 的 prefill 与 PyTorch SDPA 的 EA 后端相较，列 1.8–3×，L20 一例约 1.9×。优化路线是头维切片/warp MMA；作者引用不能外推至任意 SDPA 后端、decode 或同一机器的所有输入。

[README.md L478](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/README.md?plain=1#L478-L493)

<a id="project-reading-74c38567c9ad5"></a>

## cuLA 的性能汇总、warp 配置和 varlen 输入各依哪组工况？

作者表列 Blackwell KDA modular 固定长/变长平均 1.33×/1.35×（后者 18 个长度分布配置）、Lightning prefill 在 B=2 最高 2.08×、varlen 在 126 配置平均 1.47×；Hopper KDA fused 平均 1.58×另算。三份管线笔记各用 256 线程/8 warp，寄存器分工仍沿本算子。cu_seqlens 要 int32。warp_idx=threadIdx.x/32、lane_idx=threadIdx.x%32 属线性 x 维示例。FlashMLA 的另一个 head128 入口对 k_dim=512 指向专门实例，另一方案模拟两次 head64，不能将它计入 cuLA 的速度。

[README.md L1](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/sm100/decode/head128/README.md?plain=1#L1) · [README.md L133](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/README.md?plain=1#L133-L136) · [chunk_delta_h_pipeline.md L27](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/chunk_delta_h_pipeline.md?plain=1#L27) · [fwd_o_pipeline.md L24](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/fwd_o_pipeline.md?plain=1#L24) · [lightning_attn_pipeline.md L33](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/lightning_attn_pipeline.md?plain=1#L33) · [USAGE.md L22](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/USAGE.md?plain=1#L22-L165) · [RECOMMENDED_CODING_STYLE.md L3](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/RECOMMENDED_CODING_STYLE.md?plain=1#L3-L129) · [REPO_LAYOUT.md L94](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/REPO_LAYOUT.md?plain=1#L94)

<a id="historic-quantitative-headings"></a>

## 旧标题里的速度、百分比和资源如何回到同一次比较？

下列历史标题包含独立数字、分母或容易误读的结论。保留原作者的版本标签和单位，回同节的测试输入、正确性与对照方法解释。

<details>
<summary>operator-optimization-cookbook</summary>

社区 A100 FP32 softmax，shape=(49152,128)。标题的小数经舍入；算 speedup 取表内同 shape、同入口的未舍入时间，独立测量身份未给。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-b34520bf343f22"></a>2.1 From 0.44ms to 0.04ms: 10x Optimization on A100 | [L118](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/operator-optimization-cookbook.md?plain=1#L118-L123) |

</details>

<details>
<summary>sm100-blackwell-primitives-pitfalls</summary>

原作者将此数用于具名算法的比较、阈值或测量；设备、编译、输入与时间边界只有原章明确给出时才能继承。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-358a96a91bc402"></a>1. `gl.dot_fma` is ~60-80× slower than `tl.dot` — it has no tensor cores | [L14](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/pitfalls/gluon/sm100-blackwell-primitives-pitfalls.md?plain=1#L14-L19) |

</details>

<details>
<summary>flash-attention-4-blackwell-hardware-imbalance</summary>

20–30× 比较 CuTe DSL 与 C++ 模板编译，须固定缓存、镜像、目标、编译器与工作量；不属于 attention kernel 运行时加速。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-51a95d2282cc5c"></a>4. CuTe-DSL: What 20-30× Faster Compilation Costs | [L53](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/flash-attention-4-blackwell-hardware-imbalance.md?plain=1#L53-L58) |

</details>

<details>
<summary>gdn-decode-kernel-no-tensor-core</summary>

原 decode 为逐 token 的 state-vector 更新，padding 到 MMA tile 可能浪费计算且主流量来自状态；是否能用 tensor 指令与是否有端到端收益是两问。此例没有证明全部 decode 实现物理上都不能使用 tensor core。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-791b5498fc5bab"></a>B200 GDN Kernel Optimization: Why Decode Cannot Use Tensor Core | [L1](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/gdn-decode-kernel-no-tensor-core.md?plain=1#L1-L6) |
| <a id="old-heading-f249a2b2ddd8a5"></a>3. Decode: Why Tensor Core Fails | [L46](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/gdn-decode-kernel-no-tensor-core.md?plain=1#L46-L51) |

</details>

<details>
<summary>orin-profiling-decode-gemm-b200</summary>

设备为 Jetson AGX Orin；FA2 与 SDPA 的数据形状、速比和延迟缩短的定义须从相同阶段读。框架时间用完整墙钟减具名 GPU 窗，分母不能换成设备时间。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-5152a02f43cfaa"></a>5. Why FA2 is &quot;Only&quot; 27% Faster | [L89](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L89-L94) |
| <a id="old-heading-df7ee389258f67"></a>8. The Real Bottleneck: 67% Framework Overhead | [L157](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/orin-profiling-decode-gemm-b200.md?plain=1#L157-L162) |

</details>

<details>
<summary>tca-51-mfu-8-hidden-performance-loss</summary>

tensor core active 与 MFU 使用不同分子和分母；51% 活动占比不能推出 MFU 等于 51%。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-ea55246ec60932"></a>TCA 51% but MFU Under 8%: Hidden GPU Performance Losses | [L1](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/tca-51-mfu-8-hidden-performance-loss.md?plain=1#L1-L6) |

</details>

<details>
<summary>nvidia-cuda-toolkit-blackwell-support</summary>

CUDA 12.8 条件 graph 节点可避免某些 GPU→host 决策往返；2× 为旧指南示例，缺同卡工作负载不可推广。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-276270205ba06e"></a>3. CUDA Graphs: Runtime Kernel Selection with 2x Speedup | [L29](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/ref-docs/nvidia-cuda-toolkit-blackwell-support.md?plain=1#L29-L34) |

</details>

<details>
<summary>optimization-guide</summary>

原作者将此数用于具名算法的比较、阈值或测量；设备、编译、输入与时间边界只有原章明确给出时才能继承。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-40e4e54f1f0086"></a>When utilization reaches 90% or no further optimization opportunities exist | [L297](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/kernel-opt/gluon/optimization-guide.md?plain=1#L297-L302) |

</details>

<details>
<summary>pitfalls</summary>

原作者将此数用于具名算法的比较、阈值或测量；设备、编译、输入与时间边界只有原章明确给出时才能继承。

| 旧章所述的改动或数值 | 固定章节 |
|---|---|
| <a id="old-heading-005965114332ab"></a>Pitfall 9: The Most Effective Optimization for Latency-Bound Kernels Is Increasing chunk_size — Measured +20% [Recurrent] | [L195](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/ref-docs/gluon/pitfalls.md?plain=1#L195-L200) |
| <a id="old-heading-1e7e3e4399bd93"></a>Pitfall 10: Increasing BV Can Be a Negative Optimization for Latency-Bound Kernels — Measured -30% [Recurrent] | [L228](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/hopper/ref-docs/gluon/pitfalls.md?plain=1#L228-L233) |

</details>

<a id="decide-history"></a>

## 原工况的假设与结果

原作者表行按同一输入、单位和时间窗取数。采用前先检查设备、版本、操作数及所用分母。

### 元素类型、数值与转换

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-1dcd0892118c"></a><code>DSM Crossover FP8 Dequantization · 1 张有独立条件的表</code> | <code>DSM crossover (2 CTA) → Tensor Core Utilization=~65%；TFLOPS (H800)=410</code> <br> <code>No crossover (single CTA dequant) → Tensor Core Utilization=~40%；TFLOPS (H800)=~250</code> |
| <a id="decision-aebca3a2f716"></a><code>DeepGEMM -- FP8 GEMM with Fine-Grained Scaling · 1 张有独立条件的表</code> | <code>H800 → Dtype=FP8；Shape=M=4096, N=4096, K=4096；TFLOPS=1550；Utilization=~90%</code> |
| <a id="decision-abe876575863"></a><code>FlashAttention-4 · 1 张有独立条件的表</code> | <code>seqlen=8192, headdim=128 → GPU=B200；Dtype=BF16；TFLOPS=1605；Utilization=71%；vs cuDNN=1.1-1.3x；vs Triton=2.1-2.7x</code> |
| <a id="decision-2d6c75392d1e"></a><code>FlashMLA -- Multi-head Latent Attention · 1 张有独立条件的表</code> | <code>Dense decode → GPU=H800；Dtype=BF16；TFLOPS=660；Bandwidth=3000 GB/s</code> <br> <code>Dense prefill bwd → GPU=B200；Dtype=BF16；TFLOPS=1000；Bandwidth=--</code> <br> <code>Dense prefill fwd → GPU=B200；Dtype=BF16；TFLOPS=1460；Bandwidth=--</code> <br> <code>Sparse decode → GPU=B200；Dtype=FP8；TFLOPS=350；Bandwidth=--</code> <br> <code>Sparse decode → GPU=H800；Dtype=FP8；TFLOPS=410；Bandwidth=--</code> <br> <code>Sparse prefill → GPU=B200；Dtype=FP8；TFLOPS=1450；Bandwidth=--</code> <br> <code>Sparse prefill → GPU=H800；Dtype=FP8；TFLOPS=640；Bandwidth=--</code> |
| <a id="decision-9827bd676099"></a><code>Fused MoE -- FP8 Block-Scale Routing + Dual GEMM · 1 张有独立条件的表</code> | <code>FlashInfer CuTe DSL → Batch 4096 TFLOPS=1225；Batch 1 Latency=481.9us；Kernel Launches=1-2 (fully fused)</code> <br> <code>SGLang → Batch 4096 TFLOPS=1262；Batch 1 Latency=206.9us；Kernel Launches=5 (fused)</code> <br> <code>vLLM → Batch 4096 TFLOPS=1117；Batch 1 Latency=369.5us；Kernel Launches=7 (unfused)</code> |
| <a id="decision-fc46be2162c9"></a><code>Vendoring `flash_attn.cute` on cutlass &lt;4.5: API private-name rename trap · 1 张有独立条件的表</code> | <code>Total → time=~half a day；yield=0 working imports</code> |

固定源码示例。[cute-442-vendor-flash-attn-pitfalls.md L52](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/cute-442-vendor-flash-attn-pitfalls.md?plain=1#L52) · [deepgemm.md L145](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/deepgemm.md?plain=1#L145)

### 参考值与误差

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-c7a8c9d66e92"></a><code>Sparse MLA (DeepSeek V3.2 Sparse Attention) · 1 张有独立条件的表</code> | <code>Dense MLA decode → GPU=H800；TFLOPS=660 (BF16)；Notes=3000 GB/s, compute-bound</code> <br> <code>Dense prefill → GPU=B200；TFLOPS=1460 (BF16)；Notes=tcgen05 peak</code> <br> <code>Sparse MLA decode → GPU=B200；TFLOPS=350 (FP8)；Notes=Lower because bandwidth dominates decode</code> <br> <code>Sparse MLA decode → GPU=H800；TFLOPS=410 (FP8)；Notes=Token-level sparsity</code> <br> <code>Sparse prefill → GPU=B200；TFLOPS=1450 (FP8)；Notes=FP8 sparse matches BF16 dense</code> |

固定源码示例。[sparse-mla.md L85](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/sparse-mla.md?plain=1#L85) · [sparse-mla.md L86](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/kernel-opt/kernels/sparse-mla.md?plain=1#L86)

### 调度、目标与后端

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-25df062fe94a"></a><code>Achieving Peak Tensor Core Performance for GEMM on Blackwell via CUTLASS Python · 1 张有独立条件的表</code> | <code>Persistent Scheduler → Principle=Persistent cluster processes multiple tiles; hides prologue/epilogue；TFLOPS Achieved=1468</code> |
| <a id="decision-e3ae26ab1a2d"></a><code>CuTeDSL GDN Decode on sm_120 — Pitfalls · 1 张有独立条件的表</code> | <code>V13 (via cp.async copy) → L1 hit=33.6%；L2 throughput=81%；DRAM throughput=87.7%；Wall-clock=246 μs</code> <br> <code>V6 (direct load) → L1 hit=81%；L2 throughput=96% (saturated)；DRAM throughput=34%；Wall-clock=389 μs</code> |
| <a id="decision-92baeb4ed0ea"></a><code>CuTeDSL Gated DeltaNet Chunk Forward (bf16, Precomputed Neumann) on SM120 · 2 张有独立条件的表</code> | <code>FLA same-process baseline → P50 ms=0.8041-0.8046；Speedup vs FLA=1.0000x</code> <br> <code>K0 preprocess_kk → nsys one-call time=78.080 us</code> <br> <code>K1 fused_chunk_h_v31_final_state → nsys one-call time=383.456 us</code> <br> <code>K_inv precompute_inv → nsys one-call time=42.720 us</code> <br> <code>Previous V31 CuTeDSL path → P50 ms=0.6142-0.6152；Speedup vs FLA=1.42x</code> <br> <code>Total kernel time → nsys one-call time=504.256 us</code> <br> <code>V113 accepted no-cache CuTeDSL path → P50 ms=0.5316；Speedup vs FLA=1.5128x</code> |
| <a id="decision-1c26c8a61f20"></a><code>CuTeDSL Gated DeltaNet Chunk Forward (bf16, Precomputed Neumann) on SM120 · 2 张有独立条件的表</code> | <code>V113 stop-hook rerun → P50 ms=0.5315；Speedup vs FLA=1.5138x</code> |
| <a id="decision-6aca87bbdaf1"></a><code>FlashAttention 1–4: GPU Generational Evolution · 1 张有独立条件的表</code> | <code>FA1 → Year=2022；Target GPU=A100；Architecture Gen=Ampere (3rd)；Peak TFLOPS=~124；GPU Utilization=25-40%；vs Previous=—</code> <br> <code>FA2 → Year=2023；Target GPU=A100；Architecture Gen=Ampere (3rd)；Peak TFLOPS=~230；GPU Utilization=50-73%；vs Previous=~2×</code> <br> <code>FA3 → Year=2024；Target GPU=H100；Architecture Gen=Hopper (4th)；Peak TFLOPS=~740；GPU Utilization=~75%；vs Previous=~2× (vs FA2 on H100)</code> |
| <a id="decision-44af7ecc800c"></a><code>FlashAttention 1–4: GPU Generational Evolution · 1 张有独立条件的表</code> | <code>FA4 → Year=2026；Target GPU=B200；Architecture Gen=Blackwell (5th)；Peak TFLOPS=~1,605；GPU Utilization=~71%；vs Previous=~2×</code> |
| <a id="decision-9d69c4a08230"></a><code>PTX MMA Instruction Evolution (NVIDIA General) · 1 张有独立条件的表</code> | <code>SM100 (Blackwell) → Instruction=tcgen05；M×N×K=—；FP16 TFLOPS (typical)=~2500+</code> <br> <code>SM70 (Volta) → Instruction=wmma；M×N×K=16×16×16；FP16 TFLOPS (typical)=~125</code> <br> <code>SM75 (Turing) → Instruction=mma.sync；M×N×K=16×8×8；FP16 TFLOPS (typical)=~130</code> <br> <code>SM80 (Ampere) → Instruction=mma.sync；M×N×K=16×8×16；FP16 TFLOPS (typical)=~312</code> <br> <code>SM89 (Ada) → Instruction=mma.sync；M×N×K=16×8×32 (FP8)；FP16 TFLOPS (typical)=~660</code> <br> <code>SM90 (Hopper) → Instruction=wgmma；M×N×K=64×N×16；FP16 TFLOPS (typical)=~990</code> |
| <a id="decision-6f2372bda7ab"></a><code>SM120 CUDA NVFP4 Split-K GEMV (BF16 out) on RTX PRO 5000 · 1 张有独立条件的表</code> | <code>TP=1 operator C2 warm → Baseline=95.872 us；C1 CUTLASS + C2 Split-K=31.840 us；Delta=3.01x；Notes=exact=true, cosine=1.0</code> <br> <code>TP=1 same-parameter served → Baseline=27.773214 ms/token；C1 CUTLASS + C2 Split-K=27.476403 ms/token；Delta=-1.069%；Notes=fifth split-K set was noisy; weaker evidence</code> <br> <code>TP=2 task_27 paired E2E → Baseline=16.1652 ms/token；C1 CUTLASS + C2 Split-K=15.8394 ms/token；Delta=-2.02%；Notes=p &lt; 0.000001, CG enabled</code> |
| <a id="decision-6fe095d43fca"></a><code>SM120 CUDA NVFP4 Split-K GEMV (BF16 out) on RTX PRO 5000 · 1 张有独立条件的表</code> | <code>TP=2 task_32 accepted E2E → Baseline=16.720385 ms/token；C1 CUTLASS + C2 Split-K=15.866395 ms/token；Delta=-5.107%；Notes=gate_v2 exact + semantic smoke pass</code> |
| <a id="decision-e9c5cb3aa814"></a><code>SM120 GDN Decode: cp.async + GLOBAL Cache Quick Reference (kernel-opt) · 1 张有独立条件的表</code> | <code>+ 4-piece set → 原表记载：wall-clock=246 μs；DRAM throughput=87.7%；Memory throughput=1.04 TB/s = 100.8% memcpy ceiling。复核原义：Speed-of-Light 汇总有自己的峰值分母。独立 memcpy 比值和具名 DRAM 指标需分别读取。</code> <br> <code>baseline (default ld.ca) → wall-clock=389 μs；DRAM throughput=34%；Memory throughput=411 GB/s</code> |
| <a id="decision-b7a7fc15e90a"></a><code>SM120 INT32 MoE Data-Prep — Optimization Journey · 2 张有独立条件的表</code> | <code>1 → vLLM event (µs)=16.40；vLLM CG (µs)=12.35；V9 CG (µs)=8.21；V9 / vLLM CG=0.666×</code> <br> <code>1024 → vLLM event (µs)=22.54；vLLM CG (µs)=18.44；V9 CG (µs)=14.35；V9 / vLLM CG=0.778×</code> <br> <code>128 → vLLM event (µs)=20.49；vLLM CG (µs)=14.36；V9 CG (µs)=10.25；V9 / vLLM CG=0.714×</code> <br> <code>2 → vLLM event (µs)=16.40；vLLM CG (µs)=12.37；V9 CG (µs)=8.20；V9 / vLLM CG=0.663×</code> <br> <code>2048 → vLLM event (µs)=24.59；vLLM CG (µs)=20.51；V9 CG (µs)=18.46；V9 / vLLM CG=0.900×</code> |
| <a id="decision-78fb432187e9"></a><code>SM120 INT32 MoE Data-Prep — Optimization Journey · 2 张有独立条件的表</code> | <code>256 → vLLM event (µs)=20.48；vLLM CG (µs)=15.74；V9 CG (µs)=10.26；V9 / vLLM CG=0.652×</code> <br> <code>32 → vLLM event (µs)=16.39；vLLM CG (µs)=14.35；V9 CG (µs)=8.21；V9 / vLLM CG=0.572×</code> <br> <code>4096 → vLLM event (µs)=32.79；vLLM CG (µs)=28.69；V9 CG (µs)=26.73；V9 / vLLM CG=0.932×</code> <br> <code>512 → vLLM event (µs)=20.49；vLLM CG (µs)=16.40；V9 CG (µs)=12.30；V9 / vLLM CG=0.750×</code> <br> <code>6144 → vLLM event (µs)=40.95；vLLM CG (µs)=34.85；V9 CG (µs)=24.61；V9 / vLLM CG=0.706×</code> |
| <a id="decision-c855b191b5b4"></a><code>SM120 INT32 MoE Data-Prep — Optimization Journey · 2 张有独立条件的表</code> | <code>64 → vLLM event (µs)=18.43；vLLM CG (µs)=14.36；V9 CG (µs)=8.21；V9 / vLLM CG=0.572×</code> <br> <code>8 → vLLM event (µs)=16.39；vLLM CG (µs)=14.35；V9 CG (µs)=8.20；V9 / vLLM CG=0.572×</code> <br> <code>Naive CuTeDSL V0 → Time=202.96；Note=5.83× SLOWER than vLLM CG</code> <br> <code>vLLM CUDA Graph → Time=34.85；Note=the canonical baseline to beat</code> <br> <code>vLLM event → Time=40.95；Note=reference Python+CUDA implementation</code> |
| <a id="decision-94fa56e9227c"></a><code>SM120 INT32 MoE Data-Prep — Pitfalls · 1 张有独立条件的表</code> | <code>V10 → Rule attacked=Uncoalesced global stores (48.85%)；NCU est.=-48.85%；Targeted-metric outcome=a_map uncoalesced 68% → 61% but absolute sectors UP; sort 5.8× inst inflation dominates；Wall time delta=+41.5%</code> <br> <code>V11-A → Rule attacked=Stall Barrier (45.27%)；NCU est.=-45.27%；Targeted-metric outcome=Warp Cyc/Inst -43%; Achieved Occupancy 64% → 21%; LongScoreboard exposed；Wall time delta=+25.1%</code> |
| <a id="decision-4491331236c0"></a><code>SM120 INT32 MoE Data-Prep — Pitfalls · 1 张有独立条件的表</code> | <code>V8 → Rule attacked=Smem bank conflicts (27.52%)；NCU est.=-27.52%；Targeted-metric outcome=bank conflict wavefronts unchanged (lesson 1: wrong intra/inter axis) → primitive itself MIO-bound；Wall time delta=+24.5%</code> |
| <a id="decision-a4e39bbafdb4"></a><code>SM120 MoE Data-Prep — Quick Reference · 1 张有独立条件的表</code> | <code>1..64 → vLLM CG (µs)=12.3..14.4；V9 (µs)=8.2；Ratio=0.57..0.67×</code> <br> <code>256..2048 → vLLM CG (µs)=15.7..20.5；V9 (µs)=10.3..18.5；Ratio=0.65..0.90×</code> <br> <code>4096 → vLLM CG (µs)=28.7；V9 (µs)=26.7；Ratio=0.93×</code> <br> <code>6144 → vLLM CG (µs)=34.85；V9 (µs)=24.61；Ratio=0.706×</code> |
| <a id="decision-3db92cadfaa0"></a><code>Software Pipeline Depth Optimization · 2 张有独立条件的表</code> | <code>HMMA → Architecture=Ampere；Shape=16x8x16；Latency (cycles)=~32；Throughput (per SM per cycle)=1/warp-group</code> <br> <code>MFMA → Architecture=MI300X；Shape=32x32x16；Latency (cycles)=~64；Throughput (per SM per cycle)=4/CU</code> <br> <code>UMMA/tcgen05 → Architecture=Blackwell；Shape=128x256x32；Latency (cycles)=~64；Throughput (per SM per cycle)=1/SM</code> <br> <code>WGMMA → Architecture=Hopper；Shape=64x256x16；Latency (cycles)=~64；Throughput (per SM per cycle)=1/SM</code> |
| <a id="decision-fed811be4294"></a><code>Stage 3 Closeout — Path-1 fused sigmoid·gate + NVFP4 quant on sm_120 · 3 张有独立条件的表</code> | <code>1024 → DRAM GB/s=780；% memcpy ceiling=71.0 %；Notes=crossover into DRAM-streaming regime</code> <br> <code>1024 → 原表记载：V_final fused (us)=54.7；Stage 0 sum (us)=177.7；Fused-epilogue speedup=1.26×；End-to-end speedup=1.65×。复核原义：按本表各行列值，完整六个长度的端到端范围是 1.26–1.85×。Stage 0 sum 与单 epilogue 加速比分母不同。</code> <br> <code>2048 → DRAM GB/s=787；% memcpy ceiling=71.6 %；Notes=（原格为空）</code> |
| <a id="decision-e94f7412b026"></a><code>Stage 3 Closeout — Path-1 fused sigmoid·gate + NVFP4 quant on sm_120 · 3 张有独立条件的表</code> | <code>2048 → 原表记载：V_final fused (us)=61.0；Stage 0 sum (us)=480.9；Fused-epilogue speedup=3.41×；End-to-end speedup=1.85×。复核原义：按本表各行列值，完整六个长度的端到端范围是 1.26–1.85×。Stage 0 sum 与单 epilogue 加速比分母不同。</code> <br> <code>4096 → DRAM GB/s=933；% memcpy ceiling=84.9 %；Notes=approaching ceiling</code> <br> <code>4096 → 原表记载：V_final fused (us)=67.4；Stage 0 sum (us)=1301.3；Fused-epilogue speedup=6.82×；End-to-end speedup=1.61×。复核原义：按本表各行列值，完整六个长度的端到端范围是 1.26–1.85×。Stage 0 sum 与单 epilogue 加速比分母不同。</code> |
| <a id="decision-a6ff2b665969"></a><code>Stage 3 Closeout — Path-1 fused sigmoid·gate + NVFP4 quant on sm_120 · 3 张有独立条件的表</code> | <code>512 → DRAM GB/s=566；% memcpy ceiling=51.5 %；Notes=L2-resident (small traffic, doesn't reach HBM saturation)</code> <br> <code>512 → 原表记载：V_final fused (us)=56.4；Stage 0 sum (us)=113.3；Fused-epilogue speedup=0.90×；End-to-end speedup=1.26×。复核原义：按本表各行列值，完整六个长度的端到端范围是 1.26–1.85×。Stage 0 sum 与单 epilogue 加速比分母不同。</code> <br> <code>6144 (canonical) → DRAM GB/s=977；% memcpy ceiling=88.9 %；Notes=matches V0 Stage 2 baseline (~91.9 %); confirms V_final preserves the memory-bound win at canonical Path-1 shape</code> |
| <a id="decision-3072abb4f449"></a><code>Stage 3 Closeout — Path-1 fused sigmoid·gate + NVFP4 quant on sm_120 · 3 张有独立条件的表</code> | <code>6144 (canonical) → 原表记载：V_final fused (us)=129.1；Stage 0 sum (us)=2602.0；Fused-epilogue speedup=6.53×；End-to-end speedup=1.55×。复核原义：按本表各行列值，完整六个长度的端到端范围是 1.26–1.85×。Stage 0 sum 与单 epilogue 加速比分母不同。</code> <br> <code>8192 → DRAM GB/s=1031；% memcpy ceiling=93.8 %；Notes=best ceiling utilization across the sweep — large batch saturates HBM cleanly</code> |
| <a id="decision-73cf8a4b9f30"></a><code>Stage 3 Closeout — Path-1 fused sigmoid·gate + NVFP4 quant on sm_120 · 3 张有独立条件的表</code> | <code>8192 → 原表记载：V_final fused (us)=163.0；Stage 0 sum (us)=4181.3；Fused-epilogue speedup=7.15×；End-to-end speedup=1.43×。复核原义：按本表各行列值，完整六个长度的端到端范围是 1.26–1.85×。Stage 0 sum 与单 epilogue 加速比分母不同。</code> <br> <code>Estimated true V3 cute-DSL fusion (deferred — blocked on cutlass 4.5+) → 原表记载：Wall-clock=~130 us projected；vs SDPA+V0=~14×；Note=requires cutlass upgrade。复核原义：此项为作者未执行的计划估算。</code> |
| <a id="decision-a8919b9baa7c"></a><code>Stage 3 Closeout — Path-1 fused sigmoid·gate + NVFP4 quant on sm_120 · 3 张有独立条件的表</code> | <code>Estimated true V3 with vendor-shipped fast FA → 原表记载：Wall-clock=~200 us projected；vs SDPA+V0=~9×；Note=requires either vendor fast FA OR cute-DSL fusion。复核原义：此项为作者未执行的计划估算。</code> <br> <code>SDPA + V0 standalone (baseline) → Wall-clock=1736.83 + 88.05 = 1824.88 us；vs SDPA+V0=1.00×；Note=starting point</code> |
| <a id="decision-da1cde66486a"></a><code>Stage 3 Closeout — Path-1 fused sigmoid·gate + NVFP4 quant on sm_120 · 3 张有独立条件的表</code> | <code>vllm.flash_attn_varlen_func + V2-TMA (V3 hybrid, shipped) → 原表记载：Wall-clock=1645.72 + 89.13 = 1734.85 us；vs SDPA+V0=1.07×；Note=shipped Stage 3。复核原义：按同表端到端时间 1824.88/1734.85=1.052×。结案 acf6e79 交付 V0；混合路径归档。16 倍是对字节数估算的比值，实际分派未证。</code> |
| <a id="decision-8241d7009605"></a><code>TMA Gather Sparse Decode · 1 张有独立条件的表</code> | <code>Dense MHA Prefill Fwd → GPU=B200 (SM100)；TFLOPS=1460</code> <br> <code>Sparse MLA Decode (FP8) → GPU=B200 (SM100, TMA Gather)；TFLOPS=350*</code> <br> <code>Sparse MLA Decode (FP8) → GPU=H800 (SM90, no TMA Gather)；TFLOPS=410</code> <br> <code>Sparse MLA Prefill → GPU=B200 (SM100)；TFLOPS=1450</code> |
| <a id="decision-bd30ccdd922a"></a><code>sm_120 trap: `vllm.vllm_flash_attn.flash_attn_varlen_func` has no fast path on Blackwell-Geforce · 1 张有独立条件的表</code> | <code>memcpy ceiling for ~100 MB Q+K+V+O traffic on sm_120 (1099 GB/s) → 原表记载：Wall-clock=~99 us estimated lower bound；Implied DRAM throughput=1099 GB/s。复核原义：作者仅以字节数和带宽估算理想时间，未由此观测实际后端分派。</code> <br> <code>torch.nn.functional.scaled_dot_product_attention (PyTorch SDPA, FP32 fallback) → Wall-clock=1736 us；Implied DRAM throughput=(compute-bound, never reaches DRAM)</code> <br> <code>vllm.vllm_flash_attn.flash_attn_varlen_func → Wall-clock=1645 us；Implied DRAM throughput=~60 GB/s effective</code> |

固定源码示例。[sm120-gdn-decode-cpasync-cache-mode.md L71](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/kernel-opt/cutedsl/sm120-gdn-decode-cpasync-cache-mode.md?plain=1#L71) · [sm120-gdn-decode-cpasync-cache-mode.md L72](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/kernel-opt/cutedsl/sm120-gdn-decode-cpasync-cache-mode.md?plain=1#L72)

### 生产者、消费者与完成

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-2facf1850446"></a><code>Achieving Peak Tensor Core Performance for GEMM on Blackwell via CUTLASS Python · 1 张有独立条件的表</code> | <code>Preferred &amp; Fallback Clusters → Principle=Large cluster → higher TMA multicast; small cluster fills device；TFLOPS Achieved=1597</code> |
| <a id="decision-dafda1a0dbc3"></a><code>Software Pipeline Depth Optimization · 2 张有独立条件的表</code> | <code>HBM Read (H100) → Typical Latency=~400-600 cycles</code> <br> <code>L2 Cache Hit → Typical Latency=~200 cycles</code> <br> <code>MFMA 32x32x16 (FP16, MI300X) → Typical Latency=~64 cycles</code> <br> <code>WGMMA 16x256x16 (FP16) → Typical Latency=~16 cycles</code> |
| <a id="decision-a4c6f5f1cb59"></a><code>Warp Specialization Design Principles · 1 张有独立条件的表</code> | <code>Named barrier → Latency=~5 cycles；Use Case=Synchronize a subset of threads</code> <br> <code>OrderedSequenceBarrier → Latency=~10 cycles；Use Case=Ordered execution within the same role</code> <br> <code>mbarrier arrive/wait → Latency=~5 cycles；Use Case=Producer-consumer signaling</code> |

固定源码示例。[cutlass-python-blackwell-gemm-peak-performance.md L299](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell/b200/ref-docs/cutlass-python-blackwell-gemm-peak-performance.md?plain=1#L299) · [software-pipeline-depth-optimization.md L15](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/software-pipeline-depth-optimization.md?plain=1#L15)

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-965dc24216fb"></a><code>Building a tcgen05 GEMM from Scratch: Reaching 98% of cuBLAS on Blackwell · 1 张有独立条件的表</code> | <code>cuBLAS → TFLOPS=1506.74；% of cuBLAS=100%</code> <br> <code>v1 (basic tcgen05 + 16B TMA) → TFLOPS=254.62；% of cuBLAS=17%</code> <br> <code>v3 (pipelining) → TFLOPS=939.61；% of cuBLAS=62%</code> <br> <code>v5 (2-SM MMA) → TFLOPS=1302.29；% of cuBLAS=86%</code> <br> <code>v6 (persistent kernel) → TFLOPS=1475.93；% of cuBLAS=98%</code> |
| <a id="decision-73e36a10785d"></a><code>CuTeDSL Programming Model · 1 张有独立条件的表</code> | <code>for i in cutlass.range_constexpr(n) → Runtime (emit IR)=❌；Compile-time (Python execution)=✅ Fully unrolled</code> <br> <code>for i in 〈x〉(n) → Runtime (emit IR)=✅；Compile-time (Python execution)=❌；x 取 cutlass.range、range</code> <br> <code>〈x〉 cutlass.const_expr(...) → Runtime (emit IR)=❌；Compile-time (Python execution)=✅；x 取 if、while</code> <br> <code>〈x〉 pred → Runtime (emit IR)=✅；Compile-time (Python execution)=❌；x 取 if、while</code> |
| <a id="decision-75986efa797e"></a><code>NVFP4 Batched GEMV · 1 张有独立条件的表</code> | <code>Coalesced access → Technique=Fix memory access patterns；Latency=443us -&gt; 39us</code> <br> <code>CuTe DSL baseline → Technique=Basic CuTe partition/copy；Latency=~100us</code> <br> <code>Final submission → Technique=All combined；Latency=22.392us</code> <br> <code>Hardware intrinsics → Technique=cvt.rn.f16x2.e2m1x2；Latency=~39us</code> <br> <code>ILP optimization → Technique=Instruction-level parallelism；Latency=~22.9us</code> <br> <code>PTX assembly → Technique=Full PTX with byte unpacking；Latency=~27us</code> |
| <a id="decision-39d219c86351"></a><code>Native Sparse Attention (NSA) · 1 张有独立条件的表</code> | <code>64K → Forward Speedup=9.0x；Backward Speedup=6.0x；Decoding Speedup=11.6x</code> |
| <a id="decision-30cd40d01b45"></a><code>PyTorch Performance Profiling, Tuning, and Scaling · 3 张有独立条件的表</code> | <code>All-reduce (gradient sync) → Time (ms)=4.0；Percentage=16.7%</code> <br> <code>Backward → Time (ms)=9.0；Percentage=37.5%</code> <br> <code>Forward → Time (ms)=10.5；Percentage=43.8%</code> <br> <code>Other overhead → Time (ms)=0.5；Percentage=2.1%</code> <br> <code>Total step time → Time (ms)=24.0；Percentage=100%</code> <br> <code>backward → GPU Time (ms)=58.3；Self GPU Time (ms)=58.3；Instances=130</code> <br> <code>default → Description=Balanced (good speed, moderate compile time)；Compile Time=Low-Med；Notable Features=General fusion, basic autotune</code> |
| <a id="decision-941f201ebf87"></a><code>PyTorch Performance Profiling, Tuning, and Scaling · 3 张有独立条件的表</code> | <code>forward → GPU Time (ms)=60.5；Self GPU Time (ms)=60.5；Instances=130</code> <br> <code>max-autotune → Description=Maximize runtime (long-running tasks)；Compile Time=High；Notable Features=Aggressive Triton autotune + CUDA graphs</code> <br> <code>optimizer_step → GPU Time (ms)=19.2；Self GPU Time (ms)=19.2；Instances=1</code> <br> <code>reduce-overhead → Description=Minimize per-iteration overhead (small batch ideal)；Compile Time=Med；Notable Features=Uses CUDA graphs</code> |
| <a id="decision-d56e98106343"></a><code>PyTorch Performance Profiling, Tuning, and Scaling · 3 张有独立条件的表</code> | <code>train_step → GPU Time (ms)=138.0；Self GPU Time (ms)=0.0；Instances=1</code> |
| <a id="decision-0abae7292835"></a><code>Vendoring `flash_attn.cute` on cutlass &lt;4.5: API private-name rename trap · 1 张有独立条件的表</code> | <code>Diagnosis of P4 (private-name root cause) → time=30 min；yield=route declared infeasible</code> <br> <code>Initial vendor copy (3186 LoC forward-only) → time=30 min；yield=hits P1</code> <br> <code>Shim P1 (ampere_helpers) → time=30 min；yield=hits P2</code> |
| <a id="decision-acac0d3a812f"></a><code>vectorized-loads · 1 张有独立条件的表</code> | <code>Baseline → Technique=Naive C++；Latency=2000 us；Speedup=1.0x</code> <br> <code>Hardware intrinsics → Technique=FP4 decode；Latency=39 us；Speedup=51x</code> <br> <code>PTX assembly → Technique=Vectorized loads + cache policy；Latency=27 us；Speedup=74x</code> <br> <code>Speed of light → Technique=（原格为空）；Latency=~8.6 us；Speedup=233x</code> |

固定源码示例。[cute-442-vendor-flash-attn-pitfalls.md L47](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/cute-442-vendor-flash-attn-pitfalls.md?plain=1#L47) · [cute-442-vendor-flash-attn-pitfalls.md L48](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/cute-442-vendor-flash-attn-pitfalls.md?plain=1#L48)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-51ce7ffc8735"></a><code>Achieving Peak Tensor Core Performance for GEMM on Blackwell via CUTLASS Python · 1 张有独立条件的表</code> | <code>2CTA + Multicast → Principle=Reduce B SMEM for larger ab_stages; TMA multicast reduces L2 traffic；TFLOPS Achieved=1393</code> |
| <a id="decision-ea5fa297559c"></a><code>GPU Execution Model and Thread Optimization · 1 张有独立条件的表</code> | <code>Shared memory latency → Typical Cycles=~5 cycles；Hiding Method=ILP or TLP</code> |
| <a id="decision-2608cea9d26e"></a><code>Register Budgeting · 1 张有独立条件的表</code> | <code>1 → Register count=32；Latency=18.5μs</code> <br> <code>3 → Register count=45；Latency=~20μs</code> |
| <a id="decision-52acf7268e8b"></a><code>Software Pipeline Depth Optimization · 2 张有独立条件的表</code> | <code>SMEM Read → Typical Latency=~20-30 cycles</code> |
| <a id="decision-e19fa38c2320"></a><code>Software Pipelining and Multi-Stage Buffering · 1 张有独立条件的表</code> | <code>2 → SMEM Usage=2x base；Latency Hiding=Partial；Best For=Small tiles, limited SMEM</code> <br> <code>3 → SMEM Usage=3x base；Latency Hiding=Full for most GEMMs；Best For=Standard choice on Blackwell</code> <br> <code>4-5 → SMEM Usage=4-5x base；Latency Hiding=Full with margin；Best For=Large K, high memory latency</code> <br> <code>&gt;5 → SMEM Usage=Excessive；Latency Hiding=Diminishing returns；Best For=Rarely justified</code> |
| <a id="decision-2f798b97b357"></a><code>Vendoring `flash_attn.cute` on cutlass &lt;4.5: API private-name rename trap · 1 张有独立条件的表</code> | <code>Shim P2 (get_smem_capacity_in_bytes) → time=30 min；yield=hits P3</code> <br> <code>Shim P3 (cutlass.utils re-export + submodule register) → time=1.5 hr；yield=hits P4</code> |
| <a id="decision-9c98ebb08f30"></a><code>vectorized-loads · 1 张有独立条件的表</code> | <code>ILP + register tuning → Technique=Unrolling + maxrregcount；Latency=22.4 us；Speedup=89x</code> |

固定源码示例。[gpu-execution-model.md L93](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-execution-model.md?plain=1#L93) · [cute-442-vendor-flash-attn-pitfalls.md L49](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cutedsl/cute-442-vendor-flash-attn-pitfalls.md?plain=1#L49)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-57dac984575f"></a><code>Achieving Peak Tensor Core Performance for GEMM on Blackwell via CUTLASS Python · 1 张有独立条件的表</code> | <code>Warp Specialization + TMA STG → Principle=Intra-CTA warp task parallelism; efficient instruction issue；TFLOPS Achieved=1429</code> |
| <a id="decision-726aeea53b05"></a><code>Building a tcgen05 GEMM from Scratch: Reaching 98% of cuBLAS on Blackwell · 1 张有独立条件的表</code> | <code>v2 (128B swizzled TMA) → TFLOPS=695.43；% of cuBLAS=46%</code> <br> <code>v4 (warp specialization) → TFLOPS=1208.83；% of cuBLAS=80%</code> |
| <a id="decision-5c725963876e"></a><code>GPU Execution Model and Thread Optimization · 1 张有独立条件的表</code> | <code>Arithmetic instruction latency → Typical Cycles=~10 cycles；Hiding Method=ILP (other independent instructions in the same thread)</code> <br> <code>Branch latency → Typical Cycles=~20 cycles；Hiding Method=TLP</code> <br> <code>Global memory latency → Typical Cycles=400-800 cycles；Hiding Method=TLP (switching to other warps)</code> |
| <a id="decision-43ca1ec567b0"></a><code>PyTorch Performance Profiling, Tuning, and Scaling · 3 张有独立条件的表</code> | <code>max-autotune-no-cudagraphs → Description=Same but no graph capture；Compile Time=High；Notable Features=Maintains flexibility for dynamic shapes</code> |
| <a id="decision-1d9d42938a2c"></a><code>Warp Specialization Design Principles · 1 张有独立条件的表</code> | <code>__syncthreads() → Latency=~20 cycles；Use Case=Synchronize all threads within CTA (not suitable for warp spec)</code> <br> <code>__syncwarp() → Latency=~1 cycle；Use Case=Intra-warp synchronization</code> |
| <a id="decision-a585edc8090a"></a><code>vectorized-loads · 1 张有独立条件的表</code> | <code>Coalesced access → Technique=Memory layout fix；Latency=443 us；Speedup=4.5x</code> |

固定源码示例。[gpu-execution-model.md L91](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-execution-model.md?plain=1#L91) · [gpu-execution-model.md L92](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/generic/ref-docs/gpu-execution-model.md?plain=1#L92)
