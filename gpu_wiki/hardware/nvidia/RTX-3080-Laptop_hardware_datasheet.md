# NVIDIA GeForce RTX 3080 Laptop · 作者实机与已知工况

<a id="identity"></a>

LeetCUDA 的 HGEMM 记录给出的设备全名是 NVIDIA GeForce RTX 3080 Laptop，环境为 Windows WSL2。它用 64×64 warp tile、16 条 WMMA m16n16k16 和 thread-block swizzle 与默认 Tensor Core cuBLAS 比较。该记录未列驱动版本、板卡功率、实际时钟、显存容量或启用 SM 数。[具名 Laptop 及操作系统](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/README.md?plain=1#L242-L250)

<a id="workloads"></a>

同项目在单独的 attention 输出中把原卡写为 NVIDIA RTX 3080 Laptop。D=64、B=1、H=8、N=8192、热身 1 次及测量 10 次时，共用 Q/K/V 的二级流水为 2.532172 ms、55.34 TFLOP/s。这是作者按整次调用给出的算法速率。HGEMM 的 WSL2 标注只关联它自己的运行。[具名 attention 配置及输出](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/README.md?plain=1#L138-L177)

[各形状与实现的同窗对照](../../microbench/nvidia/RTX-3080-Laptop/attention.md#attn-148) · [Wiki 入口](../../README.md)
