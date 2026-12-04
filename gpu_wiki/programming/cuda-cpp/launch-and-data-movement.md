# CUDA 的数据路径、启动配置与验收

<a id="cuda-runtime-decisions"></a>

## 用一个设备、一个 stream 验证异步调用

先确定当前 host 线程的设备，再用同一 stream 排序写入和读取。下面的片段接收调用者在该设备创建的 stream 和至少 4 B 的设备内存，将字节填充和完成检查分开。`cudaMemsetAsync` 填 1 后，一个 32 位字的位型是 `0x01010101`。

```cpp
cudaError_t fill_word(int* word, cudaStream_t stream) {
  cudaError_t result = cudaMemsetAsync(word, 1, sizeof(*word), stream);
  if (result != cudaSuccess) return result;
  return cudaStreamSynchronize(stream);
}
```

改用另一个 stream 读取时，在原 stream 记录 event 并让读者 stream 等待。确认执行门禁时按具体问题进入 [grid 与占用](launch-geometry-and-status.md)、[运行时缓冲与返回](runtime-status-and-buffer-calls.md)、[dtype 和模板门禁](sm-specific-library-preconditions.md)、[通信提交及错误清理](communication-build-and-error-paths.md) 或 [库重载与实参](library-call-and-template-inputs.md)。

<a id="current-device"></a>

### 当前线程选了哪块 GPU

cudaGetDevice(&ordinal) 把当前 host 线程所选设备的 ordinal 写入整型输出，函数本身返回 cudaError_t。PyTorch 的 current_device() 直接返回 ordinal。用它索引设备属性，切换设备前保存原 ordinal，结束时恢复。

在可见设备至少两块的进程，先保存 ordinal，再 cudaSetDevice(1)，第二次查询应得 1。CUDA_VISIBLE_DEVICES 会重编号。NCCL 这一版的 commDeregister 在 reg 为空时直接退出；非空则保存设备并切到 comm->cudaDev。若找不到 handle，或递减后仍有 localRefs/graphRefs，都会先于恢复原设备的 L191 返回。blocking group 则在 groupLaunch 成功后才恢复，失败转 fail。移植时用这些提前返回逐条验证线程设备是否按调用方预期恢复。[注销引用与恢复](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/register/register.cc#L171-L193) · [blocking group](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/group.cc#L845-L852) [cuda_safe_call.cuh L278-L278](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/utility/cuda_safe_call.cuh#L278-L278) · [group.cc L848](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/group.cc#L848)

<a id="select-device"></a>

### 怎样切换并恢复设备

传目标设备的可见 ordinal。检查返回状态后，再创建 stream、分配设备内存或启动 kernel。多线程调用者需各自设定。

作用域入口读原 ordinal、切到目标，成功退出与提前返回都恢复原 ordinal。 [test_all_to_all_single.py L23](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/others/pytorch/distributed/test_all_to_all_single.py#L23) · [_autotune_worker.py L47](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/ray/_autotune_worker.py#L47)

<a id="device-attributes"></a>

### 设备可见性、能力与函数预算

设备计数与属性查询回答不同问题。CUDA runtime 的单属性接口接收结果指针、属性键和设备号。PyTorch 的 get_device_capability 返回 (major, minor)。要判断某个函数能否驻留还需同实例的 block、寄存器与动态 shared 请求。

选定 ordinal 后分别读默认每块与 opt-in 每块 shared 上限。把上限和该函数的请求比，不能拿 GPU 的 shared/SM 直接批准单 CTA 请求。 [conftest.py L8](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/tests/conftest.py#L8) · [flash_attn_interface.py L34](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/flash_attn_interface.py#L34)

<a id="cuda-error"></a>

### 启动提交和异步失败怎样分开

cudaGetLastError 取出并清除当前 host 线程的 runtime 错误，cudaPeekAtLastError 保留该状态。cudaGetErrorString 只把已有错误码译为文本。显式同步调用的返回值才能捕获该等待范围内的延迟错误。

保留 launch 后的检查结果，再保留 cudaStreamSynchronize(stream) 的结果；调用错误与执行期间越界可能在不同位置出现。 [error.inl L48-L48](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/system/cuda/detail/error.inl#L48-L48) · [error.inl L49-L49](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/system/cuda/detail/error.inl#L49-L49)

<a id="device-alloc"></a>

### 内存分配的单位与寿命

cudaMalloc/Async 的大小是字节，成功时写出设备指针。异步申请和释放受指定 stream 排序。Managed 分配还涉及访问者和迁移。empty_cache 释放分配器缓存中可回收的块，仍被张量持有的存储继续存活。

64 个 float 的裸空间为 256 B。另一 stream 第一次使用之前建立依赖，最后使用之后才排入释放。 [util_allocator.cuh L512-L512](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/util_allocator.cuh#L512-L512) · [memcpy_async.pass.cpp L111-L111](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/annotated_ptr/memcpy_async.pass.cpp#L111-L111)

<a id="cuda-memcpy"></a>

### 怎样确定复制的方向、字节与等待方

runtime 一维复制的前三个操作数依次是目的、源和字节数。kind 确定地址空间，Async 的 stream 决定队内顺序。Peer 接口还单列两端的设备号，二维复制的 width 按字节且与行距 pitch 分开。

拷 64 个 float 用 256 B；D2H 异步后要让 host 等待完成才能读取。跨流消费者可等待 producer 记录的 event。 [gpu_pipe_microbench.cu L449-L450](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/gpu_pipe_microbench.cu#L449-L450) · [slice.cuh L244-L244](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/stream/interfaces/slice.cuh#L244-L244)

<a id="cuda-fill"></a>

### 填充值按什么单位重复

一维 cudaMemset 在指定字节数内重复低八位。异步版本还接收 stream，二维版本分别指定 pitch、width 与行数。

向一个 float 的四个字节填 1，位型为 0x01010101；写 1.0f 应使用类型化写入。 [hybrid_ep.cuh L4400-L4502](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L4400-L4502) · [hybrid_ep.cuh L4502](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L4502)

<a id="function-opt-in"></a>

### 动态 shared 的 opt-in 绑定到谁

cudaFuncAttributeMaxDynamicSharedMemorySize 作用于传入的具体 kernel 实例，值按字节。切换特化后要对新的函数检查属性、设备 opt-in 上限和实际 launch 请求。

设 98,304 B 上限再以较小动态 shared 启动，只分配 launch 请求的字节数。改变函数实例或超出设备 opt-in 上限时重新检查返回码。 [util_device.cuh L298-L298](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/util_device.cuh#L298-L298) · [cuda_kernel_scope.cuh L226-L226](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/cuda_kernel_scope.cuh#L226-L226)

<a id="launch-configuration"></a>

### grid、block、动态 shared 与 stream 如何进入启动

普通启动传函数、grid、block、实参区、动态 shared 字节和 stream。扩展启动将相应配置与可选 cluster 属性放进 config；协作启动还受协作能力和同时驻留约束。

固定 block 和工作集，改变 grid 前先算每个 CTA 的 tile 和尾块覆盖；调整 cluster 后要再核 grid 的整组切分。 [launch.cuh L66-L66](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cudax/include/cuda/experimental/__stf/internal/launch.cuh#L66-L66) · [ln_bwd_kernels.cuh L514](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/layer_norm/ln_bwd_kernels.cuh#L514)

<a id="occupancy"></a>

### 每个 SM 能驻留几个 CTA

输入必须是具体函数、每块线程数和动态 shared 字节数，输出为该配置每个 SM 理论可同时驻留的 block 数。

要换算活跃 warp 比例，用 blocks/SM 乘每 CTA 的 warp 数再除以设备的最大 warps/SM；此上界不能代替一次 kernel 的实测利用率。 [fmha.hpp L143](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/csrc/sm100/prefill/dense/device/fmha.hpp#L143) · [base_grouped.h L247](https://github.com/reed-lau/cute-gemm/blob/37f3a01eeef7ac7f404343b2cc67e8f0c21018f2/3rd/cutlass/include/cutlass/gemm/device/base_grouped.h#L247)

<a id="shuffle"></a>

### 怎样指定参与 shuffle 的 lane

掩码列出应参与这一条 intrinsic 的 lane；width 按二次幂划分子组。直接取 lane、按距离向上/下移与按位异或选择不同来源。读取未参与或无有效来源的 lane 不可作有效数据。

width=16 将 warp 分成两组。以 xor 1 交换每组中相邻 lane 时，两端均须参与同一条指令。 [utils.h L660](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/utils.h#L660) · [math.cuh L105](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/include/deep_gemm/common/math.cuh#L105)

<a id="warp-mask"></a>

### 活跃掩码与参与者在哪里确定

ballot_sync 收集给定掩码中谓词为真的 lane，activemask 返回当前发散位置的活跃掩码。syncwarp 的会合范围是其掩码，syncthreads 要求 CTA 的参与线程按同一控制协议到达。

条件分支前对参与谓词 ballot，然后用同一组的掩码作 warp 操作；跨 CTA 通信另需匹配范围的协议。 [grouped_problem_visitor.h L305-L305](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/gemm/kernel/grouped_problem_visitor.h#L305-L305) · [tile_scheduler.hpp L678](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/tile_scheduler.hpp#L678)

#### 怎样确定复制的方向、字节与等待方的实参对照

| 会改变动作的实参 | 该选择的结果 |
|---|---|
| <a id="cuda-memcpy-d49cb36c3"></a><code>cudaMemcpyDefault</code> | 按两端指针属性判断；本调用的复制方向由 kind 固定 |
| <a id="cuda-memcpy-8db14b986"></a><code>cudaMemcpyDefault，Async</code> | 按两端指针属性判断；成功提交后在传入 stream 上排队，消费者还需等待完成 |
| <a id="cuda-memcpy-60c8a4ea1"></a><code>cudaMemcpyDeviceToDevice</code> | device→device；本调用的复制方向由 kind 固定 |
| <a id="cuda-memcpy-8fd498335"></a><code>cudaMemcpyDeviceToDevice，Async</code> | device→device；成功提交后在传入 stream 上排队，消费者还需等待完成 |
| <a id="cuda-memcpy-f81a04db9"></a><code>cudaMemcpyDeviceToHost</code> | device→host；本调用的复制方向由 kind 固定 |
| <a id="cuda-memcpy-934dc70cc"></a><code>cudaMemcpyDeviceToHost，Async</code> | device→host；成功提交后在传入 stream 上排队，消费者还需等待完成 |
| <a id="cuda-memcpy-fe380df89"></a><code>cudaMemcpyHostToDevice</code> | host→device；本调用的复制方向由 kind 固定 |
| <a id="cuda-memcpy-a04f105e3"></a><code>cudaMemcpyHostToDevice，Async</code> | host→device；成功提交后在传入 stream 上排队，消费者还需等待完成 |

[gpu_pipe_microbench.cu L449-L450](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/gpu_pipe_microbench.cu#L449-L450) · [hybrid_ep.cuh L4510](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L4510)

#### 填充值按什么单位重复的实参对照

| 会改变动作的实参 | 该选择的结果 |
|---|---|
| <a id="cuda-fill-e9f1496e6"></a><code>-1</code> | 每个字节为 0xff，连续四字节的位型是 0xffffffff |
| <a id="cuda-fill-ff5689823"></a><code>0</code> | 每个字节为 0x00，连续四字节的位型是 0x00000000 |
| <a id="cuda-fill-d6faf34e6"></a><code>0x0</code> | 每个字节为 0x00，连续四字节的位型是 0x00000000 |
| <a id="cuda-fill-c48a189fa"></a><code>0x33</code> | 每个字节为 0x33，连续四字节的位型是 0x33333333 |
| <a id="cuda-fill-c3ea960ef"></a><code>0x66</code> | 每个字节为 0x66，连续四字节的位型是 0x66666666 |
| <a id="cuda-fill-b92e8a644"></a><code>0xFF</code> | 每个字节为 0xff，连续四字节的位型是 0xffffffff |
| <a id="cuda-fill-771f7db70"></a><code>0xbb</code> | 每个字节为 0xbb，连续四字节的位型是 0xbbbbbbbb |
| <a id="cuda-fill-2ae8740bc"></a><code>0xda</code> | 每个字节为 0xda，连续四字节的位型是 0xdadadada |
| <a id="cuda-fill-551da58ce"></a><code>0xff</code> | 每个字节为 0xff，连续四字节的位型是 0xffffffff |

[hybrid_ep.cuh L4400-L4502](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L4400-L4502) · [hybrid_ep.cuh L4502](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L4502)

#### 动态 shared 的 opt-in 绑定到谁的实参对照

| 会改变动作的实参 | 该选择的结果 |
|---|---|
| <a id="function-opt-in-106875bcf"></a><code>cudaFuncAttributeMaxDynamicSharedMemorySize = 98304</code> | 向这一 kernel 实例申请 98304 B 的动态 shared 上限；再核实际 launch 的动态字节数和返回码 |

[flash_attn_mma_share_kv.cu L937-L945](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_kv.cu#L937-L945) · [flash_attn_mma_share_kv_F32F16F16F32.cu L949-L957](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_kv_F32F16F16F32.cu#L949-L957)

#### 怎样指定参与 shuffle 的 lane的实参对照

| 会改变动作的实参 | 该选择的结果 |
|---|---|
| <a id="shuffle-e868ae18e"></a><code>__shfl_down_sync，width=32，全 warp mask，操作数=1</code> | 从相对更高 1 个 lane 的来源读取（组界处按指令语义处理）；被读取的 lane 须有效参与 |
| <a id="shuffle-1310029cd"></a><code>__shfl_down_sync，width=32，操作数=16</code> | 从相对更高 16 个 lane 的来源读取（组界处按指令语义处理）；被读取的 lane 须有效参与 |
| <a id="shuffle-1f3d82554"></a><code>__shfl_down_sync，width=32，操作数=8</code> | 从相对更高 8 个 lane 的来源读取（组界处按指令语义处理）；被读取的 lane 须有效参与 |
| <a id="shuffle-00e9ca730"></a><code>__shfl_sync，width=32，全 warp mask，操作数=0</code> | 从子组中指定 lane 0 读取；被读取的 lane 须有效参与 |
| <a id="shuffle-3069eafd1"></a><code>__shfl_sync，width=32，全 warp mask，操作数=31</code> | 从子组中指定 lane 31 读取；被读取的 lane 须有效参与 |
| <a id="shuffle-daaf87458"></a><code>__shfl_sync，width=32，操作数=0</code> | 从子组中指定 lane 0 读取；被读取的 lane 须有效参与 |
| <a id="shuffle-97b638d88"></a><code>__shfl_sync，width=4，操作数=0</code> | 从子组中指定 lane 0 读取；被读取的 lane 须有效参与 |
| <a id="shuffle-7827162bc"></a><code>__shfl_xor_sync，width=32，全 warp mask，操作数=0x1</code> | 与 lane 0x1 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-0599ef007"></a><code>__shfl_xor_sync，width=32，全 warp mask，操作数=0x10</code> | 与 lane 0x10 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-675cb9c17"></a><code>__shfl_xor_sync，width=32，全 warp mask，操作数=0x2</code> | 与 lane 0x2 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-0b38e461b"></a><code>__shfl_xor_sync，width=32，全 warp mask，操作数=0x4</code> | 与 lane 0x4 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-027103d56"></a><code>__shfl_xor_sync，width=32，全 warp mask，操作数=0x8</code> | 与 lane 0x8 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-0b1122e6d"></a><code>__shfl_xor_sync，width=32，全 warp mask，操作数=1</code> | 与 lane 1 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-5fab3c331"></a><code>__shfl_xor_sync，width=32，全 warp mask，操作数=16</code> | 与 lane 16 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-2c4f0ab95"></a><code>__shfl_xor_sync，width=32，全 warp mask，操作数=2</code> | 与 lane 2 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-6ee5ca6bb"></a><code>__shfl_xor_sync，width=32，全 warp mask，操作数=4</code> | 与 lane 4 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-775b16e38"></a><code>__shfl_xor_sync，width=32，全 warp mask，操作数=8</code> | 与 lane 8 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-3eea1e572"></a><code>__shfl_xor_sync，width=32，操作数=0x1</code> | 与 lane 0x1 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-a5f548748"></a><code>__shfl_xor_sync，width=32，操作数=0x2</code> | 与 lane 0x2 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-bda3d0f06"></a><code>__shfl_xor_sync，width=32，操作数=1</code> | 与 lane 1 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-57a13e96f"></a><code>__shfl_xor_sync，width=32，操作数=16</code> | 与 lane 16 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-d98903eb3"></a><code>__shfl_xor_sync，width=32，操作数=2</code> | 与 lane 2 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-59d43a65a"></a><code>__shfl_xor_sync，width=32，操作数=4</code> | 与 lane 4 位异或选来源；被读取的 lane 须有效参与 |
| <a id="shuffle-8f8efa940"></a><code>__shfl_xor_sync，width=32，操作数=8</code> | 与 lane 8 位异或选来源；被读取的 lane 须有效参与 |

[utils.h L128](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/flash_attn/src/utils.h#L128) · [flash_prepare_scheduler.cu L104](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/hopper/flash_prepare_scheduler.cu#L104)

### 当前设备被后续哪一步消费

| 改一个输入 | 从调用端可以确定的行为 |
|---|---|
| <a id="device-ordinal-default"></a>调用者省略设备，还是显式指定设备？ | NCCL 的 PyTorch 包装器在未指定设备或 CUDA device 没有 index 时取线程当前 ordinal；显式有 index 的 CUDA device 用自己的 index，非 CUDA 设备会被拒绝。FlashInfer 的 trace_apply 也把 None、int 和已有 device 分开。NCCL EP 无 torch 的路径另试可见列表第一项，解析失败取 0。 [torch.py L145–160](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/bindings/nccl4py/nccl/core/interop/torch.py#L145-L160) |
| <a id="device-visible-list"></a>可见设备重排后，子进程应选哪个标识？ | QuACK 用逻辑 ordinal 索引父进程的 CUDA_VISIBLE_DEVICES，越界返回 None；未设列表时返回 ordinal 的字符串。tune_ex2_emu 的 nvidia-smi 选择器遇越界改取 entries[0]。同一逻辑编号不能直接当作全机编号。 [autotuner.py L48–59](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/autotuner.py#L48-L59) |
| <a id="device-count-query"></a>给 SM 数查询函数传 1 会固定查询 GPU 1 吗？ | 这些 CUTLASS 修订先将 cudaGetDevice 的输出写回形参 device_id，然后才取 cudaDevAttrMultiProcessorCount。如果线程当前设备为 0，即使传入 1 也查询 0；设备或属性查询失败返回 0。FlashAttention 的 split-K 扫描也从当前设备属性取 SM 数。 [kernel_hardware_info.h L63–80](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/kernel_hardware_info.h#L63-L80) |
| <a id="device-cta-budget"></a>SM 数怎样进入注意力调度？ | HPC-OPS 用当前设备 SM 数乘 kMaxCtaPerSm 作可调度 CTA 上限。按 64-token 最小 tile 得最坏任务数 batch×KV heads×ceil(max_seqlen/64)，每 CTA 的任务上界还与 min_process_len/64 比较。 [attention.py L539–550](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/hpc/attention.py#L539-L550) |
| <a id="device-l2-sizing"></a>buffer 或 autotune 输入上限是由哪种显存量决定？ | FlashInfer 的 L2 查询在未传 device_id 时用当前设备。QuACK 取 ceil(target_ratio×L2_bytes/tensor_bytes)，再以空闲显存的一半和 min/max_buffers 限制轮换数量。FFPA 的序列扫描则按设备总显存：至少 48 GiB 保留全部默认长度，否则只留小于 16,384 的项。 [autotune.py L139–145](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/autotune.py#L139-L145) |
| <a id="device-local-resource"></a>哪些对象应跟随创建时的当前设备？ | STF 逐设备设置默认 mempool，pdgemm 按设备号缓存 cuBLAS handle，green-context 测试把当前设备与每个上下文 8 SM 同传。FlashInfer 的两处 MoE workspace 在当前设备分配 int8 缓冲，TVM FFI 以 (kDLCUDA, ordinal) 取 stream，通信控制张量在当前设备分配 uint32。更换 ordinal 时也要更换相应资源。 [tvm_ffi_utils.h L340–347](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/tvm_ffi_utils.h#L340-L347) |
| <a id="device-restore"></a>正常路径恢复了设备，提前返回也会恢复吗？ | STF 的 activate/deactivate 测试分别比较切换前、切到 1、恢复后的 ordinal，还用递归验证 runtime ordinal 与 driver context 都恢复。NCCL blocking group 成功后恢复。commDeregister 的 handle 缺失或引用仍在会早于恢复位置返回；reg 为空则在切换前退出。 [register.cc L171–193](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/register/register.cc#L171-L193) |
| <a id="device-error-state"></a>设备查询失败会得到零值、错误还是仅日志？ | NCCL 的能力 helper 任一查询失败均返回 0，成功才计算 major×10+minor。Inspector 在 ordinal 获取失败时返回 inspectorCudaError，成功才填写通信信息并继续找 driver 句柄。debug 日志在 TRACE/CALL 组合跳过这次查询；普通日志路径有意忽略查询状态。 [utils.cc L18–26](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/misc/utils.cc#L18-L26) |
| <a id="device-fabric-gate"></a>拿到 ordinal 就能启用 fabric 吗？ | NCCL 把 runtime ordinal 转为 CUdevice，再查 fabric handle 支持，任一 rank 的 fabric state 未完成也提前成功返回，不启用该路径。FlashInfer 的 support_nvlink 改用 NVML 逐链检查 P2P 能力和 active 状态；CUDA 可见设备顺序与 NVML 编号是否一致需单独配准。 [mnnvl.cc L20–35](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/mnnvl.cc#L20-L35) |
| <a id="device-nvshmem-allocation"></a>显式请求其他 GPU 上的 NVSHMEM 张量会怎样？ | FlashInfer 把无 index 的设备解析为当前设备，再将请求 index 和当前值比较。不同就抛 ValueError；相同才把 shape 和 dtype 交给 nvshmem.core.tensor。 [nvshmem.py L72–88](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/comm/nvshmem.py#L72-L88) |
| <a id="device-backend"></a>不同入口怎样拿当前设备做后端筛选？ | FlashInfer TRT-LLM MoE 在 major<10 时返回 false，并继续筛权重与激活格式；FFPA 的基础可用性还区分 CUDA device 与 major≥8。其命令行在 cute_forward_available 为假时报告检测到的设备并退出。另一个分布式测试在无 CUDA 时改走 CPU/Gloo，有 CUDA 时选当前设备/NCCL。 [core.py L108–124](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/fused_moe/core.py#L108-L124) |
| <a id="device-display"></a>设备名字、算力字符串和日志中的编号各能说明什么？ | STF 绘图按 ordinal 索引颜色，先检查索引小于颜色数。几套 benchmark 用当前设备记名称、rank 或缓存元数据：FlashInfer 名称查询异常时写 unknown，FFPA 无 CUDA 时显示 CUDA Unavailable。LeetCUDA 仅在显示名含 Laptop 时附加 WSL2；实际 capability 单查 (major,minor)，FFPA 构建参数将二者拼作字符串。 [flash_attn_mma.py L68–80](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/flash_attn_mma.py#L68-L80) |
| <a id="device-nvtx-peer"></a>NVTX 的 devicePeer 是运行时切换吗？ | 该头的 devicePeer 是权限描述中的设备编号槽，允许传具体 ordinal 或 NVTX_MEM_CUDA_PEER_ALL_DEVICES；这里只定义注释和参数，没有调用 cudaGetDevice 或切换设备。 [nvToolsExtMemCudaRt.h L122–128](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/include/nvtx3/nvToolsExtMemCudaRt.h#L122-L128) |

<a id="copy"></a>

## 向量化访问究竟要对齐什么

一个 128-bit cp.async 搬八个 bf16。除了第一条源地址，还要检查相邻线程的访问宽度、shared 下一行的 stride 和尾部。旧 SM120 GDN 示例的 stride 为 130 个 bf16，每行前进 260 B，破坏下一行所需的 16 B 对齐。TMA 的 tensor map 则核类型、维度、byte stride、box 和原语版本。

[多卡通信的实现前提](../../hardware/nvidia/B300_hardware_datasheet.md#interconnect)。源/目的 GPU、发起方、方向、CE/SM 分列；无同运行匹配时仅作方法导航。

[方向和参与者](../../microbench/nvidia/B300/memory.md#p2p)。nvbandwidth 原行的发起 GPU 与载荷方向分别核，read_ce 的远端为源。

| 原文、实作或模型怎样限定这个判断 | 回源 |
|---|---|
| <a id="source-nv-tensor-p21"></a>CC≥9.0；tensorMap 对齐 64 B，rank 1–5（有 interleave 至少 3），base 通常 16 B 对齐、strides 为 16 B 倍数且 <2^40。16U4_ALIGN16B 例外需 base/strides 各 32 B、globalDim[0] 为 128 倍数、boxDim[0]=128；16U4_ALIGN8B 要求 globalDim[0] 为 2 倍数。 这些是具名 TensorMap 枚举的要求。调用方选 packed-scalar 还是字节描述符应依其源码，不据类型名反推。 | [固定原来源](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7) |

[N=1025 时，增大 grid 为什么仍不够](vector-copy-tail.md)。

<a id="types"></a>

## 输入、累加、回写的精度分别是谁定的

以实际参数和消费端定解码方式。FP4 payload 的存储宽度可相同，scale 却可能是逻辑 FP32 powers of two、packed UE8M0 或 UE4M3。输入转换、累加器、epilogue 缩放、最后 cast 按运算顺序测试。

[按 float、int、unsigned 与反向转换选择路径](half-conversion.md#conversion-path) · [用七个边界值检验 FP16 舍入](half-conversion.md#ties)。

FP8 与 INT8 的紧凑 payload 均为 **1 B/元素**；给 128 个元素预留 128 B 是裸数据量。额外 scale、对齐和实际内存事务各有分母。[FP8 数据宽度](../../microbench/nvidia/B300/tensor-and-sm-models.md#payload-fp8) · [INT8 数据宽度](../../microbench/nvidia/B300/tensor-and-sm-models.md#payload-int8)。

<a id="geometry"></a>

## grid、block 和 cluster 怎样对应工作量

核绑定到实际 kernel 的 launch 配置、每 CTA 处理的 tile、尾块谓词及 cluster 维度。小 grid 在只量一或两个 SM 的探针有意如此；对完整算子要另外评估剩余波次与各组行数。

[分组 GEMM · 将全局 tile 还原到 expert 和局部坐标](grouped-tile-scheduling.md)。

## 几个 lane、warp 或 CTA 共同工作

| 条件和事实 | 证据类型或适用范围 | 固定修订的出处或编译结果 |
|---|---|---|
| <a id="impl-97737b863e26"></a>1SM cluster MMA mainloop 可与 direct-store 的 no-smem epilogue 配对。 | 作者对该实现的说明 | [71_blackwell_gemm_with_collective_builder.cu L501](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/examples/71_blackwell_gemm_with_collective_builder/71_blackwell_gemm_with_collective_builder.cu#L501) |
| <a id="impl-d54eed6806a7"></a>2SM cluster MMA mainloop 的这里也支持 direct-store 的 no-smem epilogue。 | 作者对该实现的说明 | [71_blackwell_gemm_with_collective_builder.cu L512](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/examples/71_blackwell_gemm_with_collective_builder/71_blackwell_gemm_with_collective_builder.cu#L512) |
| <a id="impl-fa7542bea202"></a>主循环先用 multicasted TMA.2SM 将 A 和 B 从 global 搬入共享内存。 | 作者对该实现的说明 | [04_mma_tma_2sm_sm100.cu L89](https://github.com/NVIDIA/cutlass/blob/147f5673d0c1c3dcf66f78d677fd647e4a020219/examples/cute/tutorial/blackwell/04_mma_tma_2sm_sm100.cu#L89) · [05_mma_tma_epi_sm100.cu L87](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/examples/cute/tutorial/blackwell/05_mma_tma_epi_sm100.cu#L87) |
| <a id="impl-021520b8fb57"></a>CUTLASS KernelScheduleAuto 按 MMA tile、dtype 与 layout 选择 mxf8f6f4、mxf4 或 nvf4mxf4，以及 1/2 SM 的 tcgen05.mma(.sp)。 | 作者对该实现的说明 | [blackwell_functionality.md L422](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/blackwell_functionality.md?plain=1#L422) |

ATH 的同一 B300 原机对照把 148 个常驻 CTA 的原子任务队列与普通多波 grid 相比，每 CTA 128 线程、上限 1 CTA/SM。条件固定为 296 个均匀任务：每任务 200 次 FFMA 时普通/常驻为 8.608/8.544 µs，改为 2,000 次则是 20.736/20.864 µs，差异方向反转。先匹配每块工作量，再判断队列开销是否明显。其余三个独立输入仍各保留原工况。[88f088a9](../../microbench/nvidia/B300/probe-grid-sched.md#grid-88f088a9) · [917b2697](../../microbench/nvidia/B300/probe-grid-sched.md#grid-917b2697) · [5ab85e42](../../microbench/nvidia/B300/probe-grid-sched.md#grid-5ab85e42) · [caa13613](../../microbench/nvidia/B300/probe-grid-sched.md#grid-caa13613) · [f172f6c4](../../microbench/nvidia/B300/probe-grid-sched.md#grid-f172f6c4)。

<a id="synchronization"></a>

## 异步错误和数据可见性在哪里查

CTA 会合、warp 掩码和 stream event 分属不同范围。核调用返回及后续同步的异步错误，再看生产者完成、消费者何时读以及 buffer 何时允许覆盖。跨 stream 的事件依赖要对上实际 record 和 wait。

[host 等待、流间依赖和 event 计时的区别](stream-event-and-validation.md#events)。

<a id="resources"></a>

## 资源是设备上限还是这个 kernel 的请求

cudaFuncSetAttribute 挂在具体函数。CTA 申请的 SMEM、workspace 和 register allocation 是不同字段。先查目标实例上限，再用同函数属性和原 launch 验证 residency，软件模型的拒绝仍需原错误码确认。

[实例资源与函数请求的条件](../../hardware/nvidia/B300_hardware_datasheet.md#execution-limits)。同一报告的 SMEM/寄存器字段可核；launch 可行性另需该函数、CTA/warp 分配粒度。

## 具体实现怎样处理资源预算

| 条件和事实 | 证据类型或适用范围 | 固定修订的出处或编译结果 |
|---|---|---|
| <a id="impl-0bf0801f5095"></a>局部声明把 num_sms、tc_util 初始化为 0；SM 数需要后续查询或赋值。 | 分支或运行时参数 | [device_runtime.hpp L15](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/csrc/jit/device_runtime.hpp#L15) |
| <a id="impl-eed4687a02c0"></a>QK 点积中每四个 lane 作一组 reduce max。4 是算法子组宽度。 | 作者对该实现的说明 | [flash_attn_mma_share_kv.cu L533](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_kv.cu#L533) · [flash_attn_mma_share_kv_F32F16F16F32.cu L538](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_kv_F32F16F16F32.cu#L538) · [flash_attn_mma_share_kv_F32F16F16F32_rr.cu L538](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/others/flash_attn_mma_share_kv_F32F16F16F32_rr.cu#L538) · [flash_attn_mma_share_kv_swizzle_q.cu L608](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_kv_swizzle_q.cu#L608) · [flash_attn_mma_share_kv_swizzle_qk.cu L624](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_kv_swizzle_qk.cu#L624) · [flash_attn_mma_share_kv_swizzle_qkv.cu L637](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_kv_swizzle_qkv.cu#L637) · [flash_attn_mma_share_qkv.cu L468](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_qkv.cu#L468) · [flash_attn_mma_share_qkv_F32F16F16F32.cu L471](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_qkv_F32F16F16F32.cu#L471) · [flash_attn_mma_share_qkv_F32F16F16F32_rr.cu L472](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/others/flash_attn_mma_share_qkv_F32F16F16F32_rr.cu#L472) · [flash_attn_mma_share_qkv_Os2g.cu L461](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/others/flash_attn_mma_share_qkv_Os2g.cu#L461) · [flash_attn_mma_share_qkv_swizzle_q.cu L532](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_qkv_swizzle_q.cu#L532) · [flash_attn_mma_share_qkv_swizzle_qk.cu L546](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_qkv_swizzle_qk.cu#L546) · [flash_attn_mma_share_qkv_swizzle_qkv.cu L557](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_qkv_swizzle_qkv.cu#L557) · [flash_attn_mma_split_kv.cu L416](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_split_kv.cu#L416) · [flash_attn_mma_split_q.cu L427](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_split_q.cu#L427) · [flash_attn_mma_tiling_qk.cu L490](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_tiling_qk.cu#L490) · [flash_attn_mma_tiling_qk_F32F16F16F32.cu L493](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_tiling_qk_F32F16F16F32.cu#L493) · [flash_attn_mma_tiling_qk_F32F16F16F32_rr.cu L441](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/others/flash_attn_mma_tiling_qk_F32F16F16F32_rr.cu#L441) · [flash_attn_mma_tiling_qk_swizzle_q.cu L628](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qk_swizzle_q.cu#L628) · [flash_attn_mma_tiling_qk_swizzle_qk.cu L629](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qk_swizzle_qk.cu#L629) · [flash_attn_mma_tiling_qk_swizzle_qkv.cu L630](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qk_swizzle_qkv.cu#L630) · [flash_attn_mma_tiling_qkv.cu L437](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_tiling_qkv.cu#L437) · [flash_attn_mma_tiling_qkv_F32F16F16F32.cu L440](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_tiling_qkv_F32F16F16F32.cu#L440) · [flash_attn_mma_tiling_qkv_swizzle_q.cu L577](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_q.cu#L577) · [flash_attn_mma_tiling_qkv_swizzle_q_F32F16F16F32.cu L547](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_q_F32F16F16F32.cu#L547) · [flash_attn_mma_tiling_qkv_swizzle_qk.cu L580](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_qk.cu#L580) · [flash_attn_mma_tiling_qkv_swizzle_qk_F32F16F16F32.cu L550](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_qk_F32F16F16F32.cu#L550) · [flash_attn_mma_tiling_qkv_swizzle_qkv.cu L578](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_qkv.cu#L578) · [flash_attn_mma_tiling_qkv_swizzle_qkv_F32F16F16F32.cu L580](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_qkv_F32F16F16F32.cu#L580) · [prefill.cuh L741](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/csrc/cuffpa/prefill.cuh#L741) |
| <a id="impl-ffbbf340c862"></a>softmax 求和沿每四个 lane 的子组做归约；用组宽计算交叉 lane 的交换步数。 | 作者对该实现的说明 | [flash_attn_mma_share_kv.cu L579](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_kv.cu#L579) · [flash_attn_mma_share_kv_F32F16F16F32.cu L587](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_kv_F32F16F16F32.cu#L587) · [flash_attn_mma_share_kv_F32F16F16F32_rr.cu L587](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/others/flash_attn_mma_share_kv_F32F16F16F32_rr.cu#L587) · [flash_attn_mma_share_kv_swizzle_q.cu L654](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_kv_swizzle_q.cu#L654) · [flash_attn_mma_share_kv_swizzle_qk.cu L670](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_kv_swizzle_qk.cu#L670) · [flash_attn_mma_share_kv_swizzle_qkv.cu L683](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_kv_swizzle_qkv.cu#L683) · [flash_attn_mma_share_qkv.cu L514](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_qkv.cu#L514) · [flash_attn_mma_share_qkv_F32F16F16F32.cu L520](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_share_qkv_F32F16F16F32.cu#L520) · [flash_attn_mma_share_qkv_F32F16F16F32_rr.cu L521](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/others/flash_attn_mma_share_qkv_F32F16F16F32_rr.cu#L521) · [flash_attn_mma_share_qkv_Os2g.cu L505](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/others/flash_attn_mma_share_qkv_Os2g.cu#L505) · [flash_attn_mma_share_qkv_swizzle_q.cu L578](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_qkv_swizzle_q.cu#L578) · [flash_attn_mma_share_qkv_swizzle_qk.cu L592](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_qkv_swizzle_qk.cu#L592) · [flash_attn_mma_share_qkv_swizzle_qkv.cu L603](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_share_qkv_swizzle_qkv.cu#L603) · [flash_attn_mma_split_kv.cu L487](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_split_kv.cu#L487) · [flash_attn_mma_split_q.cu L474](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_split_q.cu#L474) · [flash_attn_mma_tiling_qk.cu L536](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_tiling_qk.cu#L536) · [flash_attn_mma_tiling_qk_F32F16F16F32.cu L542](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_tiling_qk_F32F16F16F32.cu#L542) · [flash_attn_mma_tiling_qk_F32F16F16F32_rr.cu L490](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/others/flash_attn_mma_tiling_qk_F32F16F16F32_rr.cu#L490) · [flash_attn_mma_tiling_qk_swizzle_q.cu L674](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qk_swizzle_q.cu#L674) · [flash_attn_mma_tiling_qk_swizzle_qk.cu L675](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qk_swizzle_qk.cu#L675) · [flash_attn_mma_tiling_qk_swizzle_qkv.cu L676](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qk_swizzle_qkv.cu#L676) · [flash_attn_mma_tiling_qkv.cu L483](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_tiling_qkv.cu#L483) · [flash_attn_mma_tiling_qkv_F32F16F16F32.cu L489](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/basic/flash_attn_mma_tiling_qkv_F32F16F16F32.cu#L489) · [flash_attn_mma_tiling_qkv_swizzle_q.cu L623](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_q.cu#L623) · [flash_attn_mma_tiling_qkv_swizzle_q_F32F16F16F32.cu L596](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_q_F32F16F16F32.cu#L596) · [flash_attn_mma_tiling_qkv_swizzle_qk.cu L626](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_qk.cu#L626) · [flash_attn_mma_tiling_qkv_swizzle_qk_F32F16F16F32.cu L599](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_qk_F32F16F16F32.cu#L599) · [flash_attn_mma_tiling_qkv_swizzle_qkv.cu L624](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_qkv.cu#L624) · [flash_attn_mma_tiling_qkv_swizzle_qkv_F32F16F16F32.cu L629](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/flash-attn/mma/swizzle/flash_attn_mma_tiling_qkv_swizzle_qkv_F32F16F16F32.cu#L629) · [prefill.cuh L785](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/csrc/cuffpa/prefill.cuh#L785) |
| <a id="impl-76e5ff64c8f0"></a>TiledCopy、BlockM、BlockK 的模板把 WARP_SIZE 的缺省值设为 32。 | 固定源中的构建或调用条件 | [hgemv_cute.cu L38](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemv/hgemv_cute.cu#L38) |
| <a id="impl-23ead79d7781"></a>该特化可由调用者显式给 WARP_SIZE，省略时取 32。 | 固定源中的构建或调用条件 | [hgemv_cute.cu L111](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemv/hgemv_cute.cu#L111) |
| <a id="impl-f12c824f9d69"></a>此 kernel 采用 block(32,4)。K 为 32 的整数倍时每次内迭可整段覆盖，否则按 NUM_WARPS 循环补齐。 | 作者对该实现的说明 | [notes-v2.cu L827](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L827) |
| <a id="impl-eff6b8f9e125"></a>ROW_PER_WARP=2 且 K_WARP_SIZE=16，一 warp 的前后两组 16 个 lane 分别处理一行。 | 作者对该实现的说明 | [notes-v2.cu L889](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L889) |
| <a id="impl-a5a1beb84882"></a>K_WARP_SIZE=16 时分成两组求和，各组的 k==0 lane 写回。 | 作者对该实现的说明 | [notes-v2.cu L904](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L904) |
| <a id="impl-c5d402cc7ade"></a>Q×Kᵀ 的 warp max 使用 4-lane 子组，操作的归约宽度是 4。 | 作者对该实现的说明 | [notes-v2.cu L2443](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L2443) |
| <a id="impl-d61190a40595"></a>该 warp sum 用与 max 同样的 4-lane 子组。 | 作者对该实现的说明 | [notes-v2.cu L2487](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L2487) |
| <a id="impl-05760d3a5ef1"></a>此类或函数的实现选择 32 lanes 作为一组，相关索引、归约或数据搬运按该组宽计算。 | 固定源中的构建或调用条件 | [air_top_p.cuh L345](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/air_top_p.cuh#L345) · [alpha.py L23](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/delta_rule_dsl/alpha.py#L23) · [fuse_allreduce_rmsnorm_low_latency.h L370](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/allreduce/fuse_allreduce_rmsnorm_low_latency.h#L370) · [global_memory_coalescing.py L295](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/global_memory_coalescing.py#L295) · [gpu_pipe_microbench.py L67](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/microbenchmarks/gpu_pipe_microbench.py#L67) · [hybrid_ep.cuh L1525](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/contrib/nccl_ep/device/hybrid_ep.cuh#L1525) · [kda_fully_fused_sm100_wip.py L86](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/cula/ops/kda_fully_fused_sm100_wip.py#L86) · [ln_silu_headers.cuh L471](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/norm/ln_silu_headers.cuh#L471) · [mixed_comm.py L480](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/comm/mixed_comm.py#L480) · [mixed_comm_decl.cuh L36](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/comm/mixed_comm_decl.cuh#L36) · [moeCommKernelsCommon.h L40](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/nv_internal/tensorrt_llm/kernels/moeCommKernelsCommon.h#L40) · [moeTopKFuncs.cuh L32](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/fused_moe/moeTopKFuncs.cuh#L32) · [noAuxTcKernels.cu L18](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/fused_moe/noAuxTcKernels.cu#L18) · [norm.cuh L155](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/norm.cuh#L155) · [prefill.cuh L68](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/prefill.cuh#L68) · [quantization_cute_dsl_utils.py L43](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/quantization/quantization_cute_dsl_utils.py#L43) · [trtllm_allreduce.cuh L33](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/comm/trtllm_allreduce.cuh#L33) · [trtllm_alltoall.cuh L44](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/comm/trtllm_alltoall.cuh#L44) · [trtllm_mnnvl_allreduce.cuh L601](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/comm/trtllm_mnnvl_allreduce.cuh#L601) · [utils.cuh L256](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/xqa/utils.cuh#L256) · [warp_shuffle.h L105](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__warp/warp_shuffle.h#L105) |
| <a id="impl-c0efcac36036"></a>cluster 容量例使用 max_sm_per_gpc=20、cluster_size=8、sm_count=148 三个假设来说明按 GPC 放置。 | 作者对该实现的说明 | [tile_scheduler_params.h L62](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/include/cutlass/gemm/kernel/tile_scheduler_params.h#L62) · [tile_scheduler_params.h L62](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/gemm/kernel/tile_scheduler_params.h#L62) |
| <a id="impl-3c88c82d0a1c"></a>内核列表生成器以 sm_count=16 枚举不足半波的 stream-K／单独 reduction 情形。 | 固定源中的构建或调用条件 | [emit_kernel_listing.py L632](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/python/cutlass_library/emit_kernel_listing.py#L632) |
| <a id="impl-18eb2c31f322"></a>fake mode 返回 132；正常运行通过 torch.cuda.get_device_properties(device).multi_processor_count 查询当前设备。 | 分支或运行时参数 | [interface.py L499](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/flash_attn/cute/interface.py#L499) · [interface.py L566](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/interface.py#L566) |
| <a id="impl-6971a29d751c"></a>num_sms 的局部初值为零。决定实际并发数需要查看随后设备查询或调用者回填。 | 分支或运行时参数 | [cascade.cuh L692](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/cascade.cuh#L692) · [dispatch_radix_sort.cuh L697](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/dispatch/dispatch_radix_sort.cuh#L697) · [dispatch_topk.cuh L352](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/dispatch/dispatch_topk.cuh#L352) · [launch.cuh L28](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/cute_sm120_mxfp8_groupwise/sm120_blockscaled/launch.cuh#L28) · [launcher.h L111](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/sm120/nvfp4_attention_sm120/api/launcher.h#L111) · [page.cuh L337](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/page.cuh#L337) · [pos_enc.cuh L1051](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/pos_enc.cuh#L1051) |
| <a id="impl-ecf0769b0430"></a>仅在 sm_count&lt;=0 的分支回退到 188。此常量用于该工作路径的调度。 | 分支或运行时参数 | [sparse_mla_sm120_decode_dsv3_2.cu L84](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/sparse_mla_sm120_decode_dsv3_2.cu#L84) |
| <a id="impl-cc37b318b563"></a>barrier 初始化的第一个参与参数依 isHeadPadded 选择 warp_size 或 1，另一参数为 nbMathWarps×warp_size。 | 固定源中的构建或调用条件 | [mha_sm90.cu L1449](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/csrc/xqa/mha_sm90.cu#L1449) |
| <a id="impl-184579ed0c96"></a>调用者保留正数 sm_count；传入零或负数时此处回退为 148。 | 分支或运行时参数 | [gqa_decode.py L2023](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode.py#L2023) · [gqa_decode_paged.py L1926](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/cute_dsl/attention/gqa_decode_paged.py#L1926) |
| <a id="impl-f281d2a31827"></a>kLOG2_WARP_SIZE=5 是 32-lane 分组的二进制位数。 | 固定源中的构建或调用条件 | [fuse_allreduce_rmsnorm_low_latency.h L371](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/src/allreduce/fuse_allreduce_rmsnorm_low_latency.h#L371) · [trtllm_mnnvl_allreduce.cuh L602](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/comm/trtllm_mnnvl_allreduce.cuh#L602) |
| <a id="impl-1d132e8e2ba6"></a>num_blocks_per_sm、num_sms 和 dev_id 在此处均初始化为零；运行值需要接下来的查询。 | 分支或运行时参数 | [norm.cuh L366](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/norm.cuh#L366) |
| <a id="impl-4465f099876a"></a>这条 traits 赋值将当前 warp_size 配成 32。 | 固定源中的构建或调用条件 | [arch_traits.h L171](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__device/arch_traits.h#L171) |
| <a id="impl-55782da91992"></a>单节点为网络发送分配 0 个线程；跨节点已注册网络缓冲使用 1 个 warp，其余用 6 个 warp。 | 固定源中的构建或调用条件 | [all_gather.h L251](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/device/all_gather.h#L251) |
| <a id="impl-66ec054b0363"></a>MaxSend&gt;0 且 nthreads 达到 NCCL_SIMPLE_EXTRA_GROUP_IF_NTHREADS_GE 时，nworkers 扣除一个 warp。 | 固定源中的构建或调用条件 | [prims_simple.h L597](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/device/prims_simple.h#L597) |
| <a id="impl-d9cd1363b955"></a>单节点为网络接收分配 0 个线程；跨节点按 netRegUsed 选择 1 或 6 个 warp。 | 固定源中的构建或调用条件 | [reduce_scatter.h L221](https://github.com/NVIDIA/nccl/blob/1933fdd6360a8bfccaa0166bd71bce363d32e5b6/src/device/reduce_scatter.h#L221) |
| <a id="impl-701e89450d4b"></a>函数缺省分片起点 sm_id=0、分片数 num_sms=1，另有 offset=0。 | 固定源中的构建或调用条件 | [buffer.cuh L70](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/examples/device/ep/csrc/kernels/buffer.cuh#L70) · [buffer.cuh L81](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/examples/device/ep/csrc/kernels/buffer.cuh#L81) |
| <a id="impl-e4a8ca39dc2e"></a>调用可覆盖参数 sm_id 和 num_sms，省略时分别为 0 和 1。 | 固定源中的构建或调用条件 | [buffer.cuh L136](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/examples/device/ep/csrc/kernels/buffer.cuh#L136) |
| <a id="impl-ec8b3530a5ad"></a>该实例在编译期固定 num_sms=1，反映这里的工作分片数。 | 固定源中的构建或调用条件 | [nixl_ep_ll.cu L1086](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/examples/device/ep/csrc/kernels/nixl_ep_ll.cu#L1086) |
| <a id="impl-7065a6d96345"></a>作者按 512 个元素及四类原生指令的倒吞吐 1/64、1/64、1/16、1/256 相加，估得约 50 cycles。该式是吞吐下界估算。 | 作者对该实现的说明 | [20250929-hopper-fp8-sparse-deep-dive.md L25](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250929-hopper-fp8-sparse-deep-dive.md?plain=1#L25) |
| <a id="impl-ee079e969d56"></a>该实例将静态 shared 分配控制在 48 KB 以下。 | 作者对该实现的说明 | [hgemm_wmma_stage.cu L1019](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/wmma/hgemm_wmma_stage.cu#L1019) |
| <a id="impl-b93eb7fc1578"></a>128×128 tile、MMA 4×2 与 warp 2×4 (32,64) 的实现请求 98,304 B 动态共享内存。 | 作者对该实现的说明 | [hgemm_wmma_stage.cu L1095](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/wmma/hgemm_wmma_stage.cu#L1095) |
| <a id="impl-d02d75da029c"></a>256×256 tile、MMA 4×4 与 warp 4×4 (64,64,16) 的实现请求 98,304 B 动态共享内存。 | 作者对该实现的说明 | [hgemm_wmma_stage.cu L1233](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/wmma/hgemm_wmma_stage.cu#L1233) |
| <a id="impl-8f35bebaf32e"></a>256×128 tile、warp 4×4 的配置申请 98,304 B 动态共享内存。 | 作者对该实现的说明 | [hgemm_wmma_stage.cu L1355](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/hgemm/wmma/hgemm_wmma_stage.cu#L1355) |
| <a id="impl-9cc80b0ed0b1"></a>此教学估算以每 SM 65,536 个 32-bit 寄存器计算 256 KiB。 | 作者对该实现的说明 | [notes-v2.cu L30](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L30) |
| <a id="impl-c6082c809bda"></a>此教程按 Hopper 共享内存/L1 的 carveout 解释约 228 KB 的每 SM 资源预算。 | 作者对该实现的说明 | [notes-v2.cu L31](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L31) |
| <a id="impl-f51ddd18e8fa"></a>教程给出的 L2 模型为跨 SM 共享的 50 MB、约 12 TB/s；该文件未给同窗实测。 | 作者对该实现的说明 | [notes-v2.cu L37](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L37) |
| <a id="impl-c93d8b34ebdb"></a>教程的 L1/SMEM 对照假设约 19 TB/s、约 228 KB/SM，用于分析层级带宽。 | 作者对该实现的说明 | [notes-v2.cu L38](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L38) |
| <a id="impl-e2e61255fd41"></a>s_a[BM][BK] 与 s_b[BK][BN] 各以 float 分配；单个 32×32 float tile 需要 4 KiB。总量应加上两数组。 | 固定源中的构建或调用条件 | [notes-v2.cu L943](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/interview/notes-v2.cu#L943) |
| <a id="impl-d5baecd865d6"></a>128×128 的该配置需要动态共享内存 98,304 B (96 KiB)。 | 作者对该实现的说明 | [sgemm_wmma_tf32_stage.cu L529](https://github.com/xlite-dev/LeetCUDA/blob/a7d8838dd18acc923a55d5584c1a3d69b3e8888a/kernels/sgemm/sgemm_wmma_tf32_stage.cu#L529) |
| <a id="impl-2d5f5baf3ddd"></a>BV=64、occupancy 目标为 1、预算 228 KB 时，源实现预定 pipeline stage 分配。 | 作者对该实现的说明 | [chunk_delta_h_sm100.py L143](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/cula/ops/chunk_delta_h_sm100.py#L143) |
| <a id="impl-98ba01d9bb52"></a>该实现按 occupancy 目标 1 给共享存储留约 228 KB。 | 作者对该实现的说明 | [chunk_delta_h_pipeline.md L102](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/chunk_delta_h_pipeline.md?plain=1#L102) |
| <a id="impl-34bdf8bb636a"></a>以 persistent 执行时模型共享用量约 192 KB，非 persistent 配置约 120 KB。 | 作者对该实现的说明 | [fwd_o_pipeline.md L87](https://github.com/inclusionAI/cuLA/blob/6cacc37fd420e72c859c1dec6c870a13dc2a0e9a/docs/fwd_o_pipeline.md?plain=1#L87) |
| <a id="impl-40a7dd453cb9"></a>启用 TMA store 的 epilogue 将数据分为 8 KB 块，按这一块的字节数估算每个 stage 的 buffer。 | 作者对该实现的说明 | [dense_gemm_5.py L548](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/modal/blackwell/dense_gemm_5.py#L548) · [dense_gemm_6.py L624](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/modal/blackwell/dense_gemm_6.py#L624) · [dense_gemm_7.py L686](https://github.com/deciding/cutex/blob/1690d578bd07f7cb01de46616510646b9bef63c1/modal/blackwell/dense_gemm_7.py#L686) |
| <a id="impl-9999493a7ac4"></a>此 Blackwell 样例展示两个 SM 协同的张量计算模式。 | 作者对该实现的说明 | [README.md L53](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/examples/77_blackwell_fmha/README.md?plain=1#L53) |
| <a id="impl-642f310cde21"></a>样例将 TMEM 组织表为 128 lanes×512 columns×4 B，即 256 KiB。 | 作者对该实现的说明 | [tgv_gqa.cuh L796](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/93_blackwell_low_latency_gqa/tgv_gqa.cuh#L796) · [tgv_gqa.cuh L883](https://github.com/NVIDIA/cutlass/blob/73c59c055c0fec87792470dbf33325158113db5e/examples/93_blackwell_low_latency_gqa/tgv_gqa.cuh#L883) |
| <a id="impl-729709435e5a"></a>这些 SM100 集合式 kernel 将 barrier 放进 shared memory 的低 8 KiB，布局时为它保留这段地址。 | 作者对该实现的说明 | [sm100_gemm_array_tma_warpspecialized.hpp L189](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cutlass/gemm/kernel/sm100_gemm_array_tma_warpspecialized.hpp#L189) · [sm100_gemm_array_tma_warpspecialized_mma_transform.hpp L200](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cutlass/gemm/kernel/sm100_gemm_array_tma_warpspecialized_mma_transform.hpp#L200) · [sm100_gemm_array_tma_warpspecialized_mma_transform.hpp L200](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/gemm/kernel/sm100_gemm_array_tma_warpspecialized_mma_transform.hpp#L200) · [sm100_gemm_tma_warpspecialized.hpp L184](https://github.com/NVIDIA/cutlass/blob/df18f5e4f5de76bed8be1de8e4c245f2f5ec3020/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized.hpp#L184) · [sm100_gemm_tma_warpspecialized_mma_transform.hpp L189](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized_mma_transform.hpp#L189) · [sm100_gemm_tma_warpspecialized_mma_transform.hpp L189](https://github.com/NVIDIA/cutlass/blob/7127592069c2fe01b041e174ba4345ef9b279671/include/cutlass/gemm/kernel/sm100_gemm_tma_warpspecialized_mma_transform.hpp#L189) · [sm100_sparse_gemm_tma_warpspecialized.hpp L189](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/gemm/kernel/sm100_sparse_gemm_tma_warpspecialized.hpp#L189) · [sm100_sparse_gemm_tma_warpspecialized.hpp L189](https://github.com/NVIDIA/cutlass/blob/7127592069c2fe01b041e174ba4345ef9b279671/include/cutlass/gemm/kernel/sm100_sparse_gemm_tma_warpspecialized.hpp#L189) · [sm103_blockscaled_gemm_array_tma_warpspecialized.hpp L198](https://github.com/NVIDIA/cutlass/blob/7127592069c2fe01b041e174ba4345ef9b279671/include/cutlass/gemm/kernel/sm103_blockscaled_gemm_array_tma_warpspecialized.hpp#L198) · [sm103_blockscaled_gemm_array_tma_warpspecialized.hpp L198](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/gemm/kernel/sm103_blockscaled_gemm_array_tma_warpspecialized.hpp#L198) · [sm103_blockscaled_gemm_tma_warpspecialized.hpp L184](https://github.com/Tencent/hpc-ops/blob/383b07ad43201a2f691e07b0fbc723a4ef63ff34/3rd/cutlass/include/cutlass/gemm/kernel/sm103_blockscaled_gemm_tma_warpspecialized.hpp#L184) · [sm103_blockscaled_gemm_tma_warpspecialized.hpp L184](https://github.com/NVIDIA/cutlass/blob/147f5673d0c1c3dcf66f78d677fd647e4a020219/include/cutlass/gemm/kernel/sm103_blockscaled_gemm_tma_warpspecialized.hpp#L184) |
| <a id="impl-439ca1eefe3a"></a>CUTLASS 例用 16816 Tensor Core 类型筛选 Ampere 卷积 kernel。 | 作者对该实现的说明 | [quickstart.md L639](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/quickstart.md?plain=1#L639) · [quickstart.md L639](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/quickstart.md?plain=1#L639) |
| <a id="impl-f224229f0806"></a>fprop 筛选例另要求 FP16 输入、FP32 累加和 Ampere 16816。 | 作者对该实现的说明 | [quickstart.md L649](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/media/docs/cpp/quickstart.md?plain=1#L649) · [quickstart.md L649](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/media/docs/cpp/quickstart.md?plain=1#L649) |
| <a id="impl-4db5f29f8f1e"></a>SM86/89 的这条 99 KB 路径关闭 dropout，V 驻寄存器，且关闭双缓冲。 | 固定源中的构建或调用条件 | [flash_bwd_launch_template.h L300](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/flash_bwd_launch_template.h#L300) |
| <a id="impl-f9203cae05da"></a>SM86/89 的源注释将 causal 的 64×64 与 non-causal 的 128×32 区分；后者耗 48 KB，可让 2 CTA/SM 驻留。 | 作者对该实现的说明 | [flash_fwd_launch_template.h L232](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/flash_attn/src/flash_fwd_launch_template.h#L232) · [flash_fwd_launch_template.h L245](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/flash_fwd_launch_template.h#L245) |
| <a id="impl-1e332d4ee63a"></a>A100 上该分支选择 128×64、128 KB shared 的 tile。 | 作者对该实现的说明 | [flash_fwd_launch_template.h L291](https://github.com/Dao-AILab/flash-attention/blob/5301a359f59ef8fa10f211618d9f7a69716a8898/csrc/flash_attn/src/flash_fwd_launch_template.h#L291) · [flash_fwd_launch_template.h L304](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/flash_fwd_launch_template.h#L304) |
| <a id="impl-c6e2c2b2625f"></a>该模块复用 SM80 算法时把 163 KB 预算收紧至 99 KB。 | 作者对该实现的说明 | [flash_bwd_sm120.py L5](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_bwd_sm120.py#L5) · [flash_fwd_sm120.py L5](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_fwd_sm120.py#L5) |
| <a id="impl-9ed9a846971d"></a>此处在 SM120 上沿用 SM80 逻辑，以 99 KB 的 shared 预算选择可用配置。 | 固定源中的构建或调用条件 | [flash_bwd_sm120.py L30](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_bwd_sm120.py#L30) · [flash_fwd_sm120.py L33](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/flash_attn/cute/flash_fwd_sm120.py#L33) |
| <a id="impl-3e17dda658a0"></a>hdim=128、80×128 时对齐可把 shared 总量从 227 推至 228 KB。实现沿用 non-GQA epilogue 的对齐以避免多占空间。 | 作者对该实现的说明 | [epilogue_bwd.hpp L351](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/epilogue_bwd.hpp#L351) |
| <a id="impl-22ec35e99696"></a>源注释将 shared 总用量由 227 到 228 KB 的变化与该 launch 的 invalid argument 联系。 | 作者对该实现的说明 | [mainloop_fwd_sm90_tma_gmma_ws.hpp L306](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L306) |
| <a id="impl-f2013896990d"></a>gated-delta-net 的固定布局预算合计 225.5 KB；其中 Q 槽为 32,768 B、1 stage。 | 固定源中的构建或调用条件 | [gated_delta_net_chunked.py L57](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/gdn_kernels/blackwell/gated_delta_net_chunked.py#L57) |
| <a id="impl-799607b062f6"></a>D≤64 这一支以 KV_BUF=3 估 16+96+96≈208 KB，以约 228 KB 作本实现上限。 | 作者对该实现的说明 | [fmha_library.py L255](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/jit/attention/fmha_v2/fmha_library.py#L255) |
| <a id="impl-cc2a94af65ac"></a>D=128 这一支用 KV_BUF=2，32+64+64≈160 KB。 | 作者对该实现的说明 | [fmha_library.py L259](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/jit/attention/fmha_v2/fmha_library.py#L259) |
| <a id="impl-a1da4660f01b"></a>D=192 时三个 48 KB 区段合计约 144 KB。 | 作者对该实现的说明 | [fmha_library.py L262](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/jit/attention/fmha_v2/fmha_library.py#L262) |
| <a id="impl-208bfd63c993"></a>D=256 时三个 64 KB 区段合计约 192 KB。 | 作者对该实现的说明 | [fmha_library.py L263](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/jit/attention/fmha_v2/fmha_library.py#L263) |
| <a id="impl-4d25beb9da56"></a>该 dtype 支的 D≤64 取 KV_BUF=4，四区段 8+64+64+16≈152 KB。 | 作者对该实现的说明 | [fmha_library.py L267](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/jit/attention/fmha_v2/fmha_library.py#L267) |
| <a id="impl-b4cfa87d3bd8"></a>同一支 D≤128 取 KV_BUF=2，16+64+64+32≈176 KB。 | 作者对该实现的说明 | [fmha_library.py L271](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/jit/attention/fmha_v2/fmha_library.py#L271) |
| <a id="impl-6c980bb3daf0"></a>KV_BUF=2 的该基础布局为 32+64+64+32≈192 KB。 | 作者对该实现的说明 | [fmha_library.py L278](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/jit/attention/fmha_v2/fmha_library.py#L278) |
| <a id="impl-0a56f5b32ff2"></a>固定分配 32 行，约多用 2 KB shared，避免 D=64、V_TILE=16 的越界；读写仍依据有效行数。 | 作者对该实现的说明 | [recurrent_kda.py L1200](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/kda_kernels/recurrent_kda.py#L1200) |
| <a id="impl-3ad229195a9c"></a>此处保留 ties 时的稳定 behavior；强制额外 tie-break 约需 128 KB/block。 | 作者对该实现的说明 | [sampling.py L1384](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/flashinfer/sampling.py#L1384) |
| <a id="impl-97918a6b891b"></a>head_dim=512 单个或 ragged kernel 的 K/V tiles 要在 99 KB SKU 上放下，实现有条件共享 K/V 布局。 | 作者对该实现的说明 | [prefill.cuh L108](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/prefill.cuh#L108) |
| <a id="impl-c348aaad3cd9"></a>99 KB shared 且 NUM_WARPS_KV=2 时也让 FP8 使用这条布局。 | 作者对该实现的说明 | [prefill.cuh L2048](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/prefill.cuh#L2048) · [prefill.cuh L3431](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/prefill.cuh#L3431) |
| <a id="impl-1648b58fd5be"></a>SG 的编译期断言要求 TOTAL≤101,376 B（99 KiB/block）。 | 固定源中的构建或调用条件 | [smem_layout.cuh L98](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/sparse_mla_sm120/common/smem_layout.cuh#L98) |
| <a id="impl-c56138623ec0"></a>MG 的编译期断言同样要求 TOTAL≤101,376 B。 | 固定源中的构建或调用条件 | [smem_layout.cuh L148](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/attention/sparse_mla_sm120/common/smem_layout.cuh#L148) |
| <a id="impl-72f194cecced"></a>此布局允许多个 CTA 为 SM100 的 2SM MMA 共享相应的操作数布局。 | 作者对该实现的说明 | [tgv_gemm.cuh L230](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/gemm/tgv_gemm.cuh#L230) |
| <a id="impl-ee123790b091"></a>当 NPREDICTED≤ATOM_ROWS 时，行 tile 模式可省至多 2 KB shared；多出的输出行在写 global 时屏蔽。 | 作者对该实现的说明 | [kernel_checkpointing_ssu.cuh L137](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/mamba/kernel_checkpointing_ssu.cuh#L137) |
| <a id="impl-ab423ec9db4b"></a>另一行 tile 优化用 stride 0 复用首行，可省至多 1 KB，NPREDICTED&gt;ATOM_ROWS 时无该收益。 | 作者对该实现的说明 | [kernel_checkpointing_ssu.cuh L153](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/mamba/kernel_checkpointing_ssu.cuh#L153) |
| <a id="impl-66880a44a123"></a>K_BIG 处按 warp 切 B，降低每次 replay 的 shared 读取 18→12 KB（约 33%），并允许 D_PER_CTA&lt;64。 | 作者对该实现的说明 | [kernel_checkpointing_ssu.cuh L266](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/include/flashinfer/mamba/kernel_checkpointing_ssu.cuh#L266) |
| <a id="impl-57e087439dbe"></a>使用 --redux-op 选择操作；别名只能指示测量意图，还要核实际 SASS。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L144](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L144) |
| <a id="impl-6504fc5288c1"></a>C++ 入口的整数和选择 --single --redux 4 --redux-op sum_s32。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L147](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L147) |
| <a id="impl-4cfd7c31206d"></a>Python 驱动的整数和选择 --no-suite --redux --redux-op sum_s32。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L151](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L151) |
| <a id="impl-2541774fa9e2"></a>调用测试时以 --single --smem none --cred-f32 4 选独立的四链浮点归约。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L201](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L201) |
| <a id="impl-5269d981eab9"></a>该命令的附加条件为 rep=1、warmup=0、每 block 另预留 1 KiB shared。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L226](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L226) |
| <a id="impl-963efa506c10"></a>先在生成的 PTX 中计数精确 redux.sync.max.f32。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L228](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L228) |
| <a id="impl-ce002b8cbdc2"></a>再反汇编同一对象并计数 CREDUX.MAX.F32，验证后端指令是否出现。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L229](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L229) |
| <a id="impl-780ca5ed8bdb"></a>发行记录的修复针对超过 48 KB 的动态共享申请，需显式为函数 opt in。 | 作者对该实现的说明 | [README.md L117](https://github.com/NVIDIA/cutlass/blob/7127592069c2fe01b041e174ba4345ef9b279671/README.md?plain=1#L117) · [README.md L119](https://github.com/NVIDIA/cutlass/blob/147f5673d0c1c3dcf66f78d677fd647e4a020219/README.md?plain=1#L119) |
| <a id="impl-0f5852eaa1f9"></a>该工作负载在约 100 KB/SM 的架构上扩大 chunk 会占据更多 shared、降低驻留；作者比较了 D=640 的 L20。 | 作者对该实现的说明 | [_utils.py L66](https://github.com/xlite-dev/ffpa-attn/blob/3f960c618b80a447061039c6397b095b311b8e0d/src/ffpa_attn/cute/_utils.py#L66) |
| <a id="impl-18bd6c3ad0a6"></a>该实现构建时限制静态 shared memory/block≤48 KB。 | 固定源中的构建或调用条件 | [kernel_batched_topk.cuh L160](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/cub/cub/device/dispatch/kernels/kernel_batched_topk.cuh#L160) |
| <a id="impl-5f149563c287"></a>在此路径超过可移植的 48 kB shared 需要开启 opt-in。 | 作者对该实现的说明 | [configuration.h L238](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__launch/configuration.h#L238) |
| <a id="impl-b4815d85552b"></a>测试先访问 256 MB 数据刷 L2；比较测量时应复现这个预处理工作集。 | 作者对该实现的说明 | [utils.py L117](https://github.com/ai-dynamo/nixl/blob/05e4243f5ed305a245912361ace20ba354ec0808/examples/device/ep/tests/utils.py#L117) |

[寄存器总乘积足够但因分配粒度不能驻留的一组控制](stream-event-and-validation.md#rounding)。

<a id="dispatch"></a>

## 怎样识别实际后端

从 forward 或导入的实际 callable 追到 native binding、构建参数、运行门禁与被选函数。一个 header 中有若干 specialization，运行条件或 NCU 窗才能确定哪支被测。

<a id="validation"></a>

## 怎样发现只在尾块出错的实现

按调用合同比较可观察输出，含写回 D、LSE 或持久 state。零长度分段、末块谓词、最后一组 scale、别名和 graph replay 的输出覆盖是不同条件。缓存中有 reference 哈希只说明已有基准数据；还要核候选树、执行模式及 compare 成功的范围。

[返回 GPU Wiki 目录](../../README.md#by-problem)

## 固定实现如何使用 validation

| 条件和事实 | 证据类型或适用范围 | 固定修订的出处或编译结果 |
|---|---|---|
| <a id="impl-9dedeeece91c"></a>测试先访问 256 MB 数据刷 L2；比较测量时应复现这个预处理工作集。 | 作者对该实现的说明 | [bench.py L9](https://github.com/deepseek-ai/DeepGEMM/blob/54e22612409371d6364144b69086735beb54e98b/deep_gemm/testing/bench.py#L9) |
| <a id="impl-5d9f2256f7f1"></a>测试池远大于所估 SM120 L2（约 96 MB），随机 top-k 索引用于产生 DRAM 工作集。 | 作者对该实现的说明 | [bench_sparse_mla_sm120.py L142](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_sparse_mla_sm120.py#L142) · [bench_sparse_mla_sm120.py L319](https://github.com/flashinfer-ai/flashinfer/blob/0cb2bc9baee7ee3f8a09bafcb940fed1cf2d2bcf/benchmarks/bench_sparse_mla_sm120.py#L319) |

[参考哈希的有效条件以及未写区域的反例](stream-event-and-validation.md#hash-oracle)。

<a id="independent-acceptance"></a> **排行榜或单个 benchmark 结果不证明实现正确。** 以候选实际输入运行独立参考，核全部应写输出、状态与边界；数据预处理若是可执行合同的一部分也要重新计算。把 benchmark 的分数、工件选型和原机计时留在各自证据层。

<a id="access-property-size"></a>

### 把每个 access_property 标签存成一个运行时对象需要多少字节

在 CCCL 的固定测试中，shared、global、persisting、normal、streaming 五个标签各 sizeof=1、alignof=1，能携带属性的 cuda::access_property 对象则 sizeof=8、alignof=8。按 object 保存 32 项要预留 256 B，不能按 32 个空标签估算。标签对 cache 的实际效果还取决于访问和硬件。[固定断言](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/annotated_ptr/access_property.pass.cpp#L38-L55)

<a id="thrust-overload-check"></a>

### Thrust 测试返回 13 或 sys.is_valid()，验证了什么

显式执行策略测试向算法传 my_system，替代重载调用 validate_dispatch，随后 sys.is_valid() 应为真。隐式版本给迭代器加 my_tag；替代重载会在目标位置写 13，调用者用 vec.front() 的 13 检查是否走到了这条重载。partition 的正确性要另用可分的真实序列和返回的分界迭代器验证。输入 [1,2,1,1,2] 按偶数分区，应有两个元素在分界之前。[显式与隐式分发](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/testing/partition.cu#L925-L995) · [算法结果与 split 位置](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/testing/partition.cu#L26-L52)

<a id="r16-lane-active"></a>

### 21 个活跃 lane 时，lane mask 哪些位能用于当前参与者？

CCCL lane_mask::all() 固定32位置一，all_active() 读当前 __activemask()，all_less/all_greater 读相对 lane ID 的特殊寄存器，能包含不活动位。对特定时点取交可限于实际活跃且满足方位的 lane；mask 的 uint32_t 转入转出都需显式。

在原测试规定的 1×32、lane 21–31 已退出、剩余 0–20 同时活跃的时点，all_active=0x001fffff；lane 20 的 all_greater=0xffe00000，两者交为零。另用 nvcc 编出 activemask.b32 与 %lanemask_lt。给 Mask 直接赋 7u 被拒绝，Mask{7u} 才符合构造约束。

53 条投影到返回类型、noexcept 或可转换性。其中第 34、45、57、58 行见证公开的 uint32_t 转换及值类型合同，先落同一正文；其余 49 条作为 API 形式见证。另有一条在说明 lane_mask 的注释下真正检查 is_nothrow_constructible_v<uint32_t>，并无 lane_mask 实参。运行时取哪一位要看返回实现、实际启动与条件。

[CUDA 编译路径、显式转换](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__warp/lane_mask.h#L24-L64) · [常量/活跃/相对集合](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__warp/lane_mask.h#L66-L113) · [相对大于](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__warp/lane_mask.h#L128-L149) · [21 lanes 与构造测试](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/warp/lane_mask.pass.cpp#L18-L38) · [固定和活跃 mask 原断言](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/warp/lane_mask.pass.cpp#L194-L216) · [greater 系列](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/warp/lane_mask.pass.cpp#L234-L248) · [launch 与提前返回](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/warp/lane_mask.pass.cpp#L269-L285) · [固定 trait 输入](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/warp/lane_mask.pass.cpp#L21-L46) · [同一方法的类型断言与值断言](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/test/libcudacxx/cuda/warp/lane_mask.pass.cpp#L67-L86) · [显式构造](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__warp/lane_mask.h#L38-L46)

<a id="r16-thrust-retag"></a>

### retag 了迭代器，是否发生数据搬运？测试中的 13 从何而来？

固定 Thrust 通过两个 system tag 任一方向可隐式转换的 enable_if，再包装原迭代器或原指针。指向的位置和数据保持原样，改变 tag 用于后续 overload 选择。测试里 lower_bound(my_tag,...) 明写 *output=13，用此 sentinel 验证选中测试重载。

device_ptr<int> 配与 device_execution_policy<Region> 关联的 tag 可编译，换成无关类型 Other 会被拒绝。单个 int 的容器加自定义 tag 被改成13并不能当标准 lower_bound 的查找结果。swap_ranges 的 cpp::tag 是另一个只在 OMP 后端编入的案例。

[双向任一可转换+包装](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/iterator/detail/retag.h#L21-L32) · [受约束的 overload 和行为](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/thrust/iterator/detail/retag.h#L48-L87) · [测试标签实际基类](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/testing/unittest/special_types.h#L164-L171) · [重载写13](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/testing/binary_search_vector.cu#L84-L102) · [OMP 专用例外](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/thrust/testing/swap_ranges.cu#L81-L98)

<a id="r16-real-kernel-calls"></a>

### 核配置、函数属性和随后等待属于同一项吗

比较核函数的实际 grid、block、动态 shared 与 stream，再对照设置属性的目标和 occupancy 查询的实参。代码里的错误文字不会提交工作。[按真实调用核四个槽](launch-geometry-and-status.md)

<a id="r16-thrust-ranges"></a>

### 同一组迭代器传入哪个算法，如何核结果边界

显式策略、按 key 分段、稳定性和返回的尾迭代器会改变判断。 [查 Thrust 的范围与参数](iterator-arguments-and-policy.md)

<a id="r16-native-bounded-arguments"></a>

### 从一个实际调用追形参、分派和结果

先核它是执行、构造类型还是仅出现于声明；实参和明确的重载才决定输入和结果。 [CCCL 原生对象的作用域、原子与队列参数](cccl-scope-and-call-arguments.md) · [CUDA 错误、资源与事件调用的实际输入](runtime-status-and-buffer-calls.md) · [CUTLASS 工具与原生算法的输入和返回](library-call-and-template-inputs.md) · [常用 C++ 类型在 CUDA 调用处如何使用](standard-type-projections.md) · [固定 fixture 的调用方式与控制输入](fixture-call-inputs.md) · [迭代器构造与并行算法的实际重载](iterator-overload-arguments.md)

<a id="native-client-interfaces"></a>

## 怎样核对通信、分派、内存和宿主包装器真正传给下层的值？

用实际被调用对象、实参及返回去向辨别配置。跨进程插件接口可因运行时加载的 provider 改变实现，静态源码只对具名调用和本地分支负责。返回状态、字节大小、stream 与对象拥有者分别读取。

<a id="r16-final-native-domains"></a>

### 原子、graph、库 handle 及 scheduler 中的源码选择

用实际参与范围、存储位置、完成通道或资源所有者核调用。 [源用例和反例](atomic-resources-and-control-fixtures.md)

<a id="arch-case-aea3d729a95a"></a>

### global→shared 的异步拷贝在哪一级等待？

SM80 cp.async 将按线程提交的有对齐要求的数据从 global 带到 shared，可少用中间寄存器；等已提交组后，若其他线程读取还要合适的线程同步。SM90 cluster 保证 cluster 内 CTA 的协作驻留，可对远端 shared 地址显式映射。TMA 用 tensor map、多维坐标和 mbarrier 字节完成，multicast 指定目标 CTA。结束前保证远端访问完成，不能跨任意 CTA 推断合法。

[旧章 async-global-to-shared-copy L3–36](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/kernel-opt/async-global-to-shared-copy.md?plain=1#L3-L36) · [旧章 thread-block-cluster L3–28](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/kernel-opt/thread-block-cluster.md?plain=1#L3-L28)

<a id="arch-case-9cce306d501f"></a>

### accessPolicyWindow.hitRatio=1 会把数据永久锁进 L2 吗？

在支持的设备上为 persisting L2 设限，并给对应 stream 设置窗口起址、num_bytes、hitRatio、hitProp/missProp。hitRatio 是访问策略命中的提示，和实测命中率不同；多条 stream 的热集还会竞争 set-aside。结束时恢复策略并在适用时清理 persisting 状态。旧文“热集恰好装入时改善约 50%”缺工作集、对照时间与硬件采样，不能由 hitRatio 计算。

[旧章 l2-cache-persistence L3–40](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/kernel-opt/l2-cache-persistence.md?plain=1#L3-L40)

<a id="r16-client-plugin-requests"></a>

### 如何核对 NCCL/NIXL 的版本、注册与实际完成

[通信与张量库的目标门槛、拒绝条件和工具窗口](communication-build-and-error-paths.md) · [通信请求、注册窗口与完成条件](communication-requests-and-window-lifetimes.md) · [按输入、返回和状态核对通信库调用](communication-source-inputs.md) · [调用方内嵌 CUTLASS 的布局与实例合同](../cute-cpp/client-layout-and-type-contracts.md)

<a id="project-doc-specific-results"></a>

### 作者手册给出的版本、形状与采集窗口怎样核对

[FlashAttention、FlashInfer、cuLA、ffpa 与 QuACK 的分项条件](attention-library-interfaces-and-author-results.md)

[通信成功返回和非空连接何时同时成立](communication-requests-and-window-lifetimes.md#net-connect-status)
