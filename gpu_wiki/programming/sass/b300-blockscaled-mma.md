# SASS · 找到属于这个函数或这次 launch 的指令

<a id="same-cubin"></a>

## 从例 89 的 PTX 找同一函数的相对偏移

完成例 89 的 `103a` 构建后，先用 `sha256sum 103a.ptx 103a.cubin` 核对。该构建的 PTX 摘要为 `23f58b9dddfd83f2f3e847489bfa9eadb4cc73a0efa6524911f3ca59a33c6808`，cubin 为 `013a901c9d00e8717112707155e0b1ede2b3a9788f71b4d16c1c64e5ce71f9f9`。PTX 里的 `.entry` 与 cuobjdump 里的 `Function :` 是完整的 mangled symbol。同名配对后，单 CTA 函数中能找到八个 `UTCOMMA.BLOCK16`，首处相对函数入口 `0xc080`。双 CTA 函数中能找到八个 `UTCOMMA.2CTA.BLOCK16`，首处 `0xf380`。[从定版输入到 PTX/cubin 的命令](../ptx/b300-blockscaled-mma.md#build-target)

在同一输出目录运行这个小检查。它逐函数统计 PTX 和 SASS 的静态位置，并打印完整符号的 SHA-256 前 12 位，避免屏幕上两个很长的模板名被截断后看起来一样。

```python
import hashlib
import re
from pathlib import Path

def sites(path, header, opcode):
    groups = {}
    for line in Path(path).read_text().splitlines():
        if match := re.search(header, line):
            function = match[1]
        if match := re.search(opcode, line):
            groups.setdefault(function, []).append(match[1])
    return groups

p = sites("103a.ptx", r"\.entry\s+(\S+?)\(",
          r"tcgen05\.mma\.cta_group::([12])\.kind::mxf4nvf4\.block_scale\.block16")
s = sites("103a.sass", r"^\s*Function : (\S+)",
          r"/\*([a-fA-F0-9]+)\*/\s+(?:@!?\w+\s+)?UTCOMMA(?:\.2CTA)?\.BLOCK16\b")
assert p.keys() == s.keys() and len(p) == 2
for name, positions in p.items():
    print(hashlib.sha256(name.encode()).hexdigest()[:12], positions[0],
          len(positions), len(s[name]), hex(int(s[name][0], 16)))
```

两行的符号摘要分别为 `d8ee41e53128`（组 1）和 `bbdc42f373f6`（组 2）。这个检查把同一目标、PTX、输入模块、函数和 SASS opcode 关联起来。两个“八处”只能作为函数内的静态计数。逐行优化映射要看该构建行表，动态发射次数及用时要看相应的采集窗口。[微测的 MMA issue 窗](../../microbench/nvidia/B300/instructions.md#mma-issue)

## 源操作、编译目标与静态编码如何对应

| 条件和事实 | 证据类型或适用范围 | 固定修订的出处或编译结果 |
|---|---|---|
| <a id="impl-0f3119a32579"></a>PTX 的 redux.sync.* 同时涵盖会降成 REDUX 与 CREDUX 的形式；看操作类型和实际目标。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L137](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L137) |
| <a id="impl-f2cd8e053a51"></a>SM90 的整数 AND/OR/XOR/SUM/MIN/MAX 对应 REDUX 类。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L140](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L140) |
| <a id="impl-30ced10dcae0"></a>作者将 SM100+ 的 min/max 集合式归约与 CREDUX 对应；浮点形态另受架构目标约束。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L141](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L141) |
| <a id="impl-6986aa9b4789"></a>同一个 --cred 在 H100/SM90 降为 REDUX.MAX.S32。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L156](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L156) |
| <a id="impl-f089abef498a"></a>SM100+ 的整数 max/min 可降成 CREDUX；浮点对应指令依赖 family/specific 目标。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L157](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L157) |
| <a id="impl-1faecf59d2b0"></a>B300 的通用 -arch=native 可选成 sm_103，该目标被 ptxas 拒浮点 CREDUX。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L160](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L160) |
| <a id="impl-99b4e5c82553"></a>该构建的准确失败条件是 .target sm_103 上的 redux.f32。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L163](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L163) |
| <a id="impl-ed0d23c8942e"></a>本记录识别 CREDUX.MAX.F32，保存 MAX 操作与 F32 类型。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L178](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L178) |
| <a id="impl-822000ae6a92"></a>本例的绝对值最大归约拼作 CREDUX.MAXABS.F32。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L179](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L179) |
| <a id="impl-33c5ea6fae60"></a>本例的最小值归约拼作 CREDUX.MIN.F32。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L180](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L180) |
| <a id="impl-5b55aa52e264"></a>本例的绝对值最小归约拼作 CREDUX.MINABS.F32。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L181](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L181) |
| <a id="impl-abf4abd0a1d3"></a>CUDA 的浮点 CREDUX 样例所标目标为 B300/SM103a。 | 作者对该实现的说明 | [gpu_pipe_microbench_notes.md L194](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/AI/gpu_pipe_microbench_notes.md?plain=1#L194) |

<a id="report-source"></a>

## 已有报告时，用绝对 PC 回作者源码

Antonio Moral 发布的 `campaign-1/ncu/00_ldgsts_s2_bif16.ncu-rep` 内只有一个 action，函数为 `ldgsts_benchmark_kernel`。采集版 CUDA 源的 `memory_paths/ldgsts.cu:20` 发出 16 B 的 `cp.async.cg.shared.global`。在这个 action 的绝对 PC `0x100055df970`，NCU 同时返回该源行、这条 PTX 和 SASS `LDGSTS.E.BYPASS.128`。使用报告随附的映射时，只需把三个接口传给同一个 action 和 PC。下面在 Nsight Compute 2025.4.1 的 Linux 安装上可离线执行。[采集提交的作者源行](https://github.com/Antoniomv7/gb300-microbench/blob/5f6902c536a2d35183d2d2cbe0ec2561364f4884/memory_paths/ldgsts.cu#L16-L22) · [取得原报告](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#one-launch) · [NCU Python 报告接口](https://archive.docs.nvidia.com/nsight-compute/2025.4/PythonReportInterface/index.html#ncu_report.IAction.ptx_by_pc)

```bash
copy_rep="$study/campaign-1/ncu/00_ldgsts_s2_bif16.ncu-rep"
PYTHONPATH=/opt/nvidia/nsight-compute/2025.4.1/extras/python python3 - "$copy_rep" <<'PY'
import sys
import ncu_report

report = ncu_report.load_report(sys.argv[1])
action = report.range_by_idx(0).action_by_idx(0)
assert action.name() == "ldgsts_benchmark_kernel"
pc = 0x100055df970
source = action.source_info(pc)
print(source.file_name(), source.line(), action.ptx_by_pc(pc), action.sass_by_pc(pc))
for metric in ("dram__bytes_read.sum", "dram__bytes_write.sum", "gpu__time_duration.sum"):
    print(metric, action[metric].has_correlation_ids())
PY
```

这里有 12 个静态 LDGSTS 位置；三个整核指标的 `has_correlation_ids()` 均为 `False`。该报告能识别实际模块里的拷贝路径，不能把某一份 DRAM 字节或等待时间分给上述 PC。若真要找等待热点，需要同一模块可定位的 PC 采样以及对应样本的计数语义。[这些字节属于哪一次 launch](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-async-copy.md#traffic-window)

[按编程问题回目录](../../README.md#by-problem)

**静态地址只在自己那份报告中成立。** 把同一 SASS、PTX 拼写、调试源位置且同证据强度的组放在一行。最后一列给一份可重导的报告和该份首个选中 PC；其余报告的独立地址仍按各自 SHA 查询。

| SASS | 同报告 PTX | 源级位置 | 同类报告的静态分布 | 一个复查入口 |
|---|---|---|---|---|
| <a id="link-29d5782f3c69"></a>`LDGSTS.E.BYPASS.128` | `cp.async.cg.shared.global` | `memory_paths/ldgsts.cu` 第 20 行 | 12 处 × 9 份 | [00_ldgsts_s2_bif16](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-async-copy.md#campaign-1-ncu-00-ldgsts-s2-bif16) @ `0x100055df970` |
| <a id="link-1eebdeb334ea"></a>`UTCHMMA` | `tcgen05.mma.cta_group::1.kind::f16` | `umma_throughput/umma_1sm.cu` 第 67 行 | 1 处 × 3 份 | [00_umma_1sm_n256_d256](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-async-copy.md#campaign-1-ncu-00-umma-1sm-n256-d256) @ `0x100055ddc00` |
| <a id="link-cf11f10dd231"></a>`UTCHMMA` | `tcgen05.mma.cta_group::1.kind::f16` | `umma_throughput/umma_1sm.cu` 第 70 行 | 255 处 × 3 份 | [00_umma_1sm_n256_d256](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-async-copy.md#campaign-1-ncu-00-umma-1sm-n256-d256) @ `0x100055ddc60` |
| <a id="link-f8a6b39371d3"></a>`UTCBAR` | `tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64` | `umma_throughput/umma_1sm.cu` 第 71 行 | 1 处 × 3 份 | [00_umma_1sm_n256_d256](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-async-copy.md#campaign-1-ncu-00-umma-1sm-n256-d256) @ `0x100055e3c70` |
| <a id="link-32535cbb6b6f"></a>`UTMALDG.2D` | `cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes` | `cccl/cuda/__ptx/instructions/generated/cp_async_bulk_tensor.h` 第 260 行 | 1 处 × 10 份 | [01_tma_s2_bif16](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-async-copy.md#campaign-1-ncu-01-tma-s2-bif16) @ `0x100055dfe00` |
| <a id="link-84fec0077788"></a>`UTCHMMA.2CTA` | `tcgen05.mma.cta_group::2.kind::f16` | `umma_throughput/umma_2sm.cu` 第 79 行 | 1 处 × 3 份 | [01_umma_2sm_n256_d256](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-async-copy.md#campaign-1-ncu-01-umma-2sm-n256-d256) @ `0x100055dd7f0` |
| <a id="link-4be1e5d74f11"></a>`UTCHMMA.2CTA` | `tcgen05.mma.cta_group::2.kind::f16` | `umma_throughput/umma_2sm.cu` 第 82 行 | 255 处 × 3 份 | [01_umma_2sm_n256_d256](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-async-copy.md#campaign-1-ncu-01-umma-2sm-n256-d256) @ `0x100055dd850` |
| <a id="link-9eef7181e9a3"></a>`UTCBAR.2CTA.MULTICAST` | `tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64` | `umma_throughput/umma_2sm.cu` 第 83 行 | 1 处 × 3 份 | [01_umma_2sm_n256_d256](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-async-copy.md#campaign-1-ncu-01-umma-2sm-n256-d256) @ `0x100055e3830` |
| <a id="link-b14b504c786f"></a>`UTMALDG.3D.2CTA` | `未返回` | 此报告未恢复源行 | 2 处 × 8 份, 4 处 × 1 份 | [00_4096x4096x4096_persistent_2cta](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#gemm-profile-hot-00-4096x4096x4096-persistent-2cta) @ `0x10012b43e40` |
| <a id="link-bfd84f518587"></a>`UTCHMMA.2CTA` | `未返回` | 此报告未恢复源行 | 8 处 × 2 份, 12 处 × 6 份, 16 处 × 1 份 | [00_4096x4096x4096_persistent_2cta](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#gemm-profile-hot-00-4096x4096x4096-persistent-2cta) @ `0x10012b44b20` |
| <a id="link-a3b2e79a8515"></a>`UTCBAR.2CTA.MULTICAST` | `未返回` | 此报告未恢复源行 | 3 处 × 3 份, 4 处 × 6 份 | [00_4096x4096x4096_persistent_2cta](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#gemm-profile-hot-00-4096x4096x4096-persistent-2cta) @ `0x10012b44ba0` |
| <a id="link-b2360299cff3"></a>`UTMALDG.3D.MULTICAST.2CTA` | `未返回` | 此报告未恢复源行 | 2 处 × 2 份 | [02_4096x4096x4096_heuristic_first_supported](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#gemm-profile-hot-02-4096x4096x4096-heuristic-first-supported) @ `0x10012b47450` |

<a id="report-limits"></a>

## 没有 lineinfo 时最多知道什么

九份 BF16 原件各有一个 launch，完整 mangled symbol 文本分成五种，频数 3、3、1、1、1。对所选 161 个地址，SASS 可读，PTX/源行未取到。其他 25 份所选地址有 PTX，其中 15 份可回作者原 .cu，10 份指发行依赖头。跨报告的同名或同偏移只能帮助检索。

九份 BF16 各以自己的报告和函数核静态位置，五种符号文本。[IAction 能解出一条指令就有动态样本吗](../../profile/nsight-compute/nvidia-sm103/2025.4.0.0/b300-bf16-gemm.md#hotspots)

<a id="opcode-model"></a>

## 操作类、回退周期与实测如何区分

CUDA Binary Utilities 13.1.1 表 8 的章节指定 CC10.0/12.0。要写 10.3 的确切后缀，应读同目标反汇编。ATH 的 opclass、operand-form、代码回退周期和布尔配置给软件解释，例如某类指令回退值为 4；实际依赖时延要回有单位、变体与测法的原探针。

[采集版 .cu 第20行](https://github.com/Antoniomv7/gb300-microbench/blob/5f6902c536a2d35183d2d2cbe0ec2561364f4884/memory_paths/ldgsts.cu#L20)

[返回 GPU Wiki 目录](../../README.md#by-problem)

| 版本化原条目 | 操作、适用条件和证明范围 |
|---|---|
| <a id="manual-fadd2"></a> [FADD2](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 打包 FP32 加 |
| <a id="manual-ffma2"></a> [FFMA2](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 打包 FP32 融合乘加 |
| <a id="manual-fmul2"></a> [FMUL2](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 打包 FP32 乘 |
| <a id="manual-hmma"></a> [HMMA](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 半精度矩阵乘加 |
| <a id="manual-imma"></a> [IMMA](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 整数矩阵乘加 |
| <a id="manual-movm"></a> [MOVM](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 矩阵寄存器移动 |
| <a id="manual-ldsm"></a> [LDSM](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | shared memory 矩阵读 |
| <a id="manual-stsm"></a> [STSM](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | shared memory 矩阵写 |
| <a id="manual-stas"></a> [STAS](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 显式同步的异步 distributed shared store |
| <a id="manual-membar"></a> [MEMBAR](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 存储屏障 |
| <a id="manual-credux"></a> [CREDUX](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 向 uniform register 归约 vector register |
| <a id="manual-ugetnextworkid"></a> [UGETNEXTWORKID](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 获取下一工作 ID |
| <a id="manual-ublkcp"></a> [UBLKCP](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | bulk data copy |
| <a id="manual-utmaldg"></a> [UTMALDG](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | global→shared tensor load |
| <a id="manual-utmastg"></a> [UTMASTG](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | shared→global tensor store |
| <a id="manual-ldtm"></a> [LDTM](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | TMEM 矩阵读至寄存器 |
| <a id="manual-sttm"></a> [STTM](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | 寄存器写 TMEM 矩阵 |
| <a id="manual-utcatomsws"></a> [UTCATOMSWS](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | TMEM 原子管理 |
| <a id="manual-utcbar"></a> [UTCBAR](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | UMMA 完成用 barrier |
| <a id="manual-utccp"></a> [UTCCP](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | TMEM 拷贝 |
| <a id="manual-utchmma"></a> [UTCHMMA](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | uniform matrix multiply and accumulate |
| <a id="manual-utcomma"></a> [UTCOMMA](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | uniform matrix multiply and accumulate |
| <a id="manual-utcqmma"></a> [UTCQMMA](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | uniform matrix multiply and accumulate |
| <a id="manual-utcshift"></a> [UTCSHIFT](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-binary-utilities/index.html#blackwell-instruction-set) | TMEM 内移位 |

### 哪些变换只重排现有元素

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-a79a4e51a27987"></a>`broadcast`、`concat`、`gather`、`reshape`、`scatter`、`select`、`slice`、`transpose` | 重排坐标时模型保留每个元素的数据格式。通过 layout 变化或搬运实现时，另核实际地址映射和事务宽度。    [原键](#keys-7ff6cb6a704f) |

### 模型将哪些链归到同一种停顿

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-82fdbf3e61c29d"></a>`cp_async_bulk_tensor`、`tma_gather_scatter`、`vectorized_ldst` | 串行步数 `1`；停顿归类 `long_scoreboard`    [原键](#keys-488fbb54c98d) |
| <a id="ath-a7b547a93b5d6b"></a>`activation_math` | 关联指令 `ex2.approx.f32、fma.rn.f32`；串行步数 `1`；停顿归类 `wait`    [原键](#keys-adfa52508f9b) |
| <a id="ath-2be058340dd7d9"></a>`atomics` | 关联指令 `atom.global.add.f32`；串行步数 `1`；停顿归类 `long_scoreboard`    [原键](#keys-f4334a086545) |
| <a id="ath-885a212fde9380"></a>`cluster_dsmem` | 串行步数 `1`；停顿归类 `barrier`    [原键](#keys-1e0a1bcd03a3) |
| <a id="ath-1ba16e0c0fcaff"></a>`cvt_quant` | 关联指令 `cvt.rn.bf16x2.f32`；串行步数 `1`；停顿归类 `short_scoreboard`    [原键](#keys-27816ad4b5d5) |
| <a id="ath-7303ceabfac844"></a>`dequant_bitops` | 关联指令 `prmt.b32、lop3.b32、mul.f16x2`；串行步数 `1`；停顿归类 `short_scoreboard`    [原键](#keys-0f44ab65958a) |
| <a id="ath-71844f01ef2724"></a>`mma_sync_ldmatrix` | 关联指令 `mma.sync.m16n8k16`；串行步数 `1`；停顿归类 `wait`    [原键](#keys-388302ffd021) |
| <a id="ath-a6534e3e2dbc23"></a>`packed_half_math` | 关联指令 `fma.rn.f16x2`；串行步数 `1`；停顿归类 `short_scoreboard`    [原键](#keys-d3efdeebfc9b) |
| <a id="ath-02275d7405560d"></a>`tcgen05_cp` | 关联指令 `tcgen05.cp`；串行步数 `1`；停顿归类 `long_scoreboard`    [原键](#keys-4e1d35f01c15) |
| <a id="ath-119f57551ceba2"></a>`tcgen05_mma` | 关联指令 `tcgen05.mma.block_scale`；串行步数 `1`；停顿归类 `wait`    [原键](#keys-e64e669298c5) |
| <a id="ath-480a70ea8fd214"></a>`warp_reduction` | 关联指令 `shfl.sync.bfly.b32`；串行步数 `5`；停顿归类 `barrier`    [原键](#keys-971a1d5dd704) |

### 从整核机制追到哪些指令族

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-bc92fb4717b8ab"></a>`TMEM 生命周期` | `tcgen05_alloc`、`tcgen05_dealloc`、`tcgen05_relinquish`、`tmem-lifecycle`、`tcgen05_ld`、`tcgen05_st`    [原键](#keys-6cbec36296f8) |
| <a id="ath-d8dbaf7800c80f"></a>`async 搬运/流水` | `cp_async_bulk_tensor`、`cp_async_legacy`、`tcgen05_cp`、`mbarrier`    [原键](#keys-bdb112f7785a) |
| <a id="ath-ec6e8a8384df08"></a>`占用率/寄存器` | `setmaxnreg`、`special_registers`    [原键](#keys-d223b7bcf4c5) |
| <a id="ath-51a14e6563ab9b"></a>`同步(子集/栅栏)` | `named_barrier`、`mbarrier`、`fence`、`elect_sync`、`tcgen05_commit`、`tcgen05_wait`、`tcgen05_fence`    [原键](#keys-a38c5de47190) |
| <a id="ath-9faf06706deb67"></a>`缓存/驻留` | `cache_control`    [原键](#keys-8ce859906eb2) |
| <a id="ath-e198c834753f94"></a>`调度/负载均衡` | `persistent_sched`、`special_registers`    [原键](#keys-e710eaee4b83) |
| <a id="ath-261c1ae6b5d4c0"></a>`跨SM协作` | `cluster_dsmem`    [原键](#keys-d1603a950251) |

### 某个算子动作应优先查什么指令

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-45efb3eb9173d1"></a>`reduce`、`scan`、`topk` | `warp_reduction`    [原键](#keys-58f37f3dadb0) |
| <a id="ath-bda90077d08807"></a>`broadcast` | `cluster_dsmem`    [原键](#keys-44893d3ae30d) |
| <a id="ath-9f7a761ab8c145"></a>`gather` | `tma_gather_scatter`    [原键](#keys-3d61b86da2f5) |
| <a id="ath-6e1cdb67d19d1e"></a>`matmul` | `tcgen05_mma`    [原键](#keys-274b0d0235d0) |
| <a id="ath-a866ceb1a0731c"></a>`scatter` | `atomics`    [原键](#keys-5ff9122b8318) |
| <a id="ath-df1e2477cf75d8"></a>`select` | `dequant_bitops`    [原键](#keys-cf3d320cb95d) |

### 同一动作可能由哪些实际机制实现

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-11d99f89db209c"></a>`concat`、`reshape`、`slice`、`transpose` | ldmatrix/stmatrix/movmatrix (寄存器转置)（layout）；smem swizzle 布局（layout）；TMA swizzle（layout）；tcgen05.shift (TMEM 行移)（layout）；(view, 常为免费)（layout）    [原键](#keys-3dad8c72d3f7) |
| <a id="ath-6fcba1be302773"></a>`broadcast` | DSMEM multicast (cluster)（memory）；TMA multicast（memory）；向量化复制 ld（memory）    [原键](#keys-62167fd47933) |
| <a id="ath-14c0e9303cf72d"></a>`gather` | cp.async.bulk.tensor.tile::gather4（memory）；ld.global.v4 (索引向量化)（memory）；cp.async.ca/.cg (LDGSTS)（memory）    [原键](#keys-3d2123017684) |
| <a id="ath-62e6451a50f69a"></a>`matmul` | tcgen05.mma (kind by dtype; cta_group 1/2; block_scale)（compute）；mma.sync + ldmatrix (warp级)（compute）；跨代 MMA 选择（compute）    [原键](#keys-57d53a3acd82) |
| <a id="ath-34a432185a9981"></a>`reduce` | redux.sync / shfl.sync 树 (sum)（compute）；red/atom.sum (跨CTA)（compute）；bar.red / 命名 barrier 块级规约（compute）    [原键](#keys-c6777a73513b) |
| <a id="ath-1e60296050c2cd"></a>`scan` | shfl 前缀扫描 / 顺序递推（compute）    [原键](#keys-73294ec8b398) |
| <a id="ath-cd65351d0a0f09"></a>`scatter` | cp.reduce.async.bulk（memory）；red.global.add (scatter-add)（compute）    [原键](#keys-85e60f0f742f) |
| <a id="ath-83426b049cb76f"></a>`select` | lop3/prmt 掩码（compute）；selp/slct 谓词选择（compute）    [原键](#keys-7e74dd53690e) |
| <a id="ath-414a49141225c8"></a>`topk` | shfl/vote/match.sync 选择（compute）    [原键](#keys-afe9cc038ca6) |

### SASS 名在模型中如何归类

按这些类别筛选同类 PC。若要比较实测延迟，另核同一指令变体与依赖链。

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-78178f3fef47c6"></a>`BFE`、`BFI`、`FLO`、`IADD`、`IADD3`、`IMAD`、`IMNMX`、`IMUL`、`ISETP`、`LEA`、`LOP`、`LOP3`、`POPC`、`PRMT`、`SEL`、`SHF`、`SHL`、`SHR` | `int`    [原键](#keys-03cb8913cd1c) |
| <a id="ath-1b977d1109bbf9"></a>`CS2R`、`LDC`、`LDCU`、`LDL`、`MOV`、`P2R`、`PLOP3`、`R2P`、`R2UR`、`REDUX`、`S2R`、`S2UR`、`STL`、`UMOV`、`VOTE` | `misc`    [原键](#keys-42bb1e0e7424) |
| <a id="ath-b68857e4638cac"></a>`DADD`、`DFMA`、`DMUL`、`F2F`、`F2FP`、`F2I`、`FADD`、`FFMA`、`FMNMX`、`FMUL`、`FSETP`、`HADD2`、`HFMA2`、`HMUL2`、`I2F` | `fp`    [原键](#keys-ae0dff672d7c) |
| <a id="ath-1d377e30d09957"></a>`BRA`、`BREAK`、`BRX`、`BSSY`、`BSYNC`、`CALL`、`CCTL`、`EXIT`、`JMP`、`JMX`、`KILL`、`NOP`、`RET`、`YIELD` | `control`    [原键](#keys-2b1b1e1d9775) |
| <a id="ath-899eecfe7ceec6"></a>`ATOMG`、`LDG`、`LDGDEPBAR`、`LDGSTS`、`RED`、`STG`、`TMA`、`TMAPF`、`UBLKCP`、`UTMALDG` | `mem_global`    [原键](#keys-631db6794e3b) |
| <a id="ath-a0c28a49c8d210"></a>`ARRIVE`、`BAR`、`DEPBAR`、`ELECT`、`ERRBAR`、`MEMBAR`、`WARPSYNC` | `sync`    [原键](#keys-058305f219a6) |
| <a id="ath-418db946a4074c"></a>`BMMA`、`HMMA`、`IMMA`、`OMMA`、`TCGEN`、`UTCGEN`、`UTCOMMA` | `tensor`    [原键](#keys-5372d76033ef) |
| <a id="ath-10f23ec3fd3392"></a>`ATOMS`、`LDS`、`LDSM`、`STS`、`STSM` | `mem_shared`    [原键](#keys-e70cc245cc61) |
| <a id="ath-fe4486d1214722"></a>`LDTM`、`STTM` | `mem_tmem`    [原键](#keys-319ec1c78e01) |
| <a id="ath-e8112a81a7d39d"></a>`MUFU` | `mufu`    [原键](#keys-9b1bdd22137e) |

### 模型怎样标记寄存器目的

这是软件模型的标记。实际读写寄存器须回同一函数的操作数和数据依赖。

原授权软件模型按下列关系组织问题；分类或候选并不自动构成某次运行使用它的证据。

| 输入或具名对象 | 原模型给出的解释 / 可检查的条件 |
|---|---|
| <a id="ath-6de52a5b706ed0"></a>`ARRIVE`、`ATOMS.CAS`、`BAR`、`BMMA`、`BRA`、`BREAK`、`BRX`、`BSSY`、`BSYNC`、`CALL`、`CCTL`、`DEPBAR`、`ERRBAR`、`EXIT`、`HMMA`、`IMMA`、`JMP`、`JMX`、`KILL`、`LDGSTS`、`MEMBAR`、`NOP`、`OMMA`、`RED`、`RET`、`STG`、`STL`、`STS`、`STSM`、`STTM`、`TCGEN`、`TMA`、`TMAPF`、`UBLKCP`、`UTCOMMA`、`UTMALDG`、`WARPSYNC`、`YIELD` | `no_reg_dst`    [原键](#keys-6abffe8a95f5) |
| <a id="ath-d68c04e56ee63d"></a>`PT`、`RZ`、`UPT`、`URZ` | `always_zero_reg`    [原键](#keys-57aa13585698) |

### block-scale 工况的占用与发射

只在原 shape/供数条件判断 SF 的 TMEM 列占用及 cyc/MMA；它们不能按字节、每线程寄存器或整卡吞吐解释。

| 对象 | 按本模型原字段解释 |
|---|---|
| <a id="ath-304d669842b9f3"></a>`sf_read_contends_with_accumulator_read` | `False`    [原键](#keys-cd67e578e633) |
| <a id="ath-fd6651bf2aef5b"></a>`sf_tmem_footprint_cols` | `4` col    [原键](#keys-3297ffb54da9) |
| <a id="ath-82211a03a76a7d"></a>`throughput_at_M128N128K64` | `64.0` cyc_per_mma    [原键](#keys-925475530dcc) |

### 能力布尔值能回答到什么层次

这是固定模型的布尔标记。若要决定某条代码可用，还要核具体 PTX 修饰、目标 guard 和真实编译。

| 对象 | 按本模型原字段解释 |
|---|---|
| <a id="ath-c5bfc41a1aa9a1"></a>`block_scaled_mma` | `True`    [原键](#keys-a951cbe75d9c) |
| <a id="ath-6ffb06f456448a"></a>`cluster_cga` | `True`    [原键](#keys-2db51e019734) |
| <a id="ath-4d51ae57d2616c"></a>`cluster_launch_control` | `True`    [原键](#keys-7662b16a85ce) |
| <a id="ath-f8f37b1b2312b4"></a>`cta_group_2` | `True`    [原键](#keys-8e33655e403d) |
| <a id="ath-5716952a7cf2dc"></a>`decompression_engine` | `True`    [原键](#keys-9d44aad80f6b) |
| <a id="ath-4d07f915bc3c3f"></a>`dsmem` | `True`    [原键](#keys-f304d4d81a3d) |
| <a id="ath-da9b3e9b9b8927"></a>`mma_sync_legacy` | `True`    [原键](#keys-39dd90cbee88) |
| <a id="ath-ba8940dd174d08"></a>`setmaxnreg` | `True`    [原键](#keys-92dbb65d9bae) |
| <a id="ath-819ccb7f5cdb26"></a>`sparse_mma_2of4` | `True`    [原键](#keys-a07086a0c073) |
| <a id="ath-ac3c7f8b016f87"></a>`tcgen05_mma` | `True`    [原键](#keys-3faab721c96d) |
| <a id="ath-e2a07acd3a3056"></a>`tma_engine` | `True`    [原键](#keys-8490c03a497b) |
| <a id="ath-36acab525c29fe"></a>`wgmma_legacy` | `False`    [原键](#keys-7e236f3cd6ac) |

### 描述符与公式模型的输入

描述符骨架与派生入口用来选择原模型，不作为有单位的观测。

| 对象 | 按本模型原字段解释 |
|---|---|
| <a id="ath-d9a55cbcf2d49d"></a>`operand_skeleton` | `[d-tmem], A, b-desc, idesc, <mask/scale>, enable-input-d`    [原键](#keys-a397cf1b2771) |
| <a id="ath-a3c063c43b9a83"></a>`peak_tflops_per_precision` | `原条目没有标量结果`    [原键](#keys-c462a019e7e5) |

### 同一份代码的格式、scale 与吞吐口径

这是代码表的静态参数。同一 precision 的 payload 位宽、scale 格式、scale 覆盖范围和 peak 模型分别读；没有记录的数值保持缺项。

| 对象 | 按本模型原字段解释 |
|---|---|
| <a id="ath-8db4a2a8b11705"></a>`bf16` | tflops `2290.0` TFLOPS；value_bits `16` bit    [原键](#keys-dd786f3bc29c) |
| <a id="ath-dea36691b70cbe"></a>`fp16` | tflops `2290.0` TFLOPS；value_bits `16` bit    [原键](#keys-fb2fc666afcd) |
| <a id="ath-7439adabca254c"></a>`fp32` | tflops `原条目没有标量结果` TFLOPS；value_bits `32` bit    [原键](#keys-219ff36424e3) |
| <a id="ath-97a00d6987ea64"></a>`fp6` | tflops `4581.0` TFLOPS；value_bits `6` bit    [原键](#keys-730f9ac26b4a) |
| <a id="ath-bcba01ad6758c4"></a>`fp8` | tflops `4581.0` TFLOPS；value_bits `8` bit    [原键](#keys-f079689c36fa) |
| <a id="ath-ea53b7da8a5794"></a>`fp8_e4m3` | tflops `4581.0` TFLOPS；value_bits `8` bit    [原键](#keys-e66854173579) |
| <a id="ath-a9471b08c699b7"></a>`fp8_e5m2` | tflops `4581.0` TFLOPS；value_bits `8` bit    [原键](#keys-ad899da92249) |
| <a id="ath-e8e8647b492e64"></a>`int8` | scale `32-bit f32 / tensor`；value_bits `8` bit    [原键](#keys-fff29dddad88) |
| <a id="ath-fe23b8cfd67b40"></a>`mxfp4` | scale `8-bit e8m0 / 32 个元素`；tflops `9164.0` TFLOPS；value_bits `4` bit    [原键](#keys-5689383a1ec7) |
| <a id="ath-66b5b2b03ee3bf"></a>`nvfp4` | scale `8-bit fp8_e4m3 / 16 个元素；32-bit f32 / tensor`；tflops `9164.0` TFLOPS；value_bits `4` bit    [原键](#keys-19d0870ee303) |
| <a id="ath-fa40a152d9668d"></a>`tf32` | tflops `1146.0` TFLOPS；value_bits `32` bit    [原键](#keys-155ee7ab53d6) |

### 只计算裸 payload 的字节

元素数乘此值给紧凑 payload，scale、alignment/padding、缓存与物理传输是额外开销。

| 对象 | 按本模型原字段解释 |
|---|---|
| <a id="ath-a7c3e375ad41f5"></a>`bf16` | `2.0` B/elem    [原键](#keys-8ae1b24eb183) |
| <a id="ath-b4fdb01491204e"></a>`fp16` | `2.0` B/elem    [原键](#keys-3bb413511855) |
| <a id="ath-54e01dee40ad5c"></a>`nvfp4` | `0.5` B/elem    [原键](#keys-7a483f87fb63) |
| <a id="ath-49c35c9f8ac52c"></a>`tf32` | `4.0` B/elem    [原键](#keys-6089e9b93151) |

### 无更具体模型时采用的指令类延迟

软件默认值按自己的 opclass 取 cycle，不能代替同一目标上的实测依赖链；内存类尤应区分访问层级、命中及并发。

| 对象 | 按本模型原字段解释 |
|---|---|
| <a id="ath-3181351a11fb29"></a>`control` | `4.0`    [原键](#keys-c8850781684e) |
| <a id="ath-dd6a52339c003c"></a>`fp` | `8.0`    [原键](#keys-1c3ff71f2e8f) |
| <a id="ath-2c149d2082750a"></a>`int` | `6.0`    [原键](#keys-fed9f0f5909f) |
| <a id="ath-3792f0afcd63e3"></a>`mem_global` | `400.0`    [原键](#keys-5a23cebae4df) |
| <a id="ath-5150eac2e61412"></a>`mem_shared` | `30.0`    [原键](#keys-82bdd7d2d82c) |
| <a id="ath-27b47ef95429a1"></a>`mem_tmem` | `80.0`    [原键](#keys-999ac86732f5) |
| <a id="ath-e97a6cc65c7aba"></a>`misc` | `6.0`    [原键](#keys-a1db48f2f85d) |
| <a id="ath-8d4e1c68db5c17"></a>`mufu` | `40.0`    [原键](#keys-2a402c86ff5b) |
| <a id="ath-31fe1f378f6025"></a>`sync` | `50.0`    [原键](#keys-c2ec0348e941) |
| <a id="ath-154c6d4854a0b1"></a>`tensor` | `512.0`    [原键](#keys-b07b9d8ecdef) |

### scale 和 payload 分别占什么空间

按原作者的 block shape 与 scale 元数据读。每 tile 几个 scale block 和每 block 的字节分开，不能把原 GB200 工况填到 B300。

| 对象 | 按本模型原字段解释 |
|---|---|
| <a id="ath-d71afcf2ca6c0b"></a>`fp8_e4m3` | block_shape `128x128`；sf_per_block_bytes `1`；typical_overhead_pct `0.78`    [原键](#keys-fe892eb4a32b) |
| <a id="ath-aa99aa52347c88"></a>`note` | 出处 `Pedersen 2026`    [原键](#keys-f47d1d82e6e4) |
| <a id="ath-324f20dfe1a0ba"></a>`nvfp4` | block_shape `128x64`；sf_per_block_bytes `512`；typical_sf_blocks_per_tile `12`    [原键](#keys-bad0c915cdf7) |

### tcgen05 的吞吐候选必须匹配乘数和供数路径

本组是单独的原字段族。若原 unit 为空，只按派生过程核单位；FP4 dense 的 4582 与带 scale 的 9164 是不同候选。实际可达到的值还取决于 SS/TS 供给及真实时钟。

| 对象 | 按本模型原字段解释 |
|---|---|
| <a id="ath-1876bd56021bd9"></a>`bf16_to_fp32` | `2291` TFLOPS    [原键](#keys-33b5289230d0) |
| <a id="ath-010150c528b79b"></a>`fp16_to_fp32` | `2291`    [原键](#keys-3cb526e29431) |
| <a id="ath-cb04363cd23a98"></a>`fp4_e2m1_dense` | `4582`    [原键](#keys-f3189a4b7b92) |
| <a id="ath-9858d41ea17ad9"></a>`fp4_nvfp4_mxf4_blockscale` | `9164`    [原键](#keys-f7a37247dcfd) |
| <a id="ath-f2fc5c99e3c981"></a>`fp64_via_dmma` | `1.1`    [原键](#keys-33658a20f320) |
| <a id="ath-85533462f1db1c"></a>`fp6_e2m3` | `3945`    [原键](#keys-d9de6d0f4ead) |
| <a id="ath-1ea4f918bc6715"></a>`fp8_e4m3_to_fp32` | `4581`    [原键](#keys-b4a6409ed55e) |
| <a id="ath-86a8d424550cd8"></a>`int8_to_int32` | `原条目没有标量结果`    [原键](#keys-839f4ee0126a) |
| <a id="ath-501aa095c69260"></a>`tf32_to_fp32` | `1146`    [原键](#keys-b9bb52c66dbd) |

<a id="ath-01b257a120c38e"></a> **模型里有延迟字段能证明它实际参与计算吗。** 该作者文件自标设计稿。它提出从问题到字段的输入协议并讨论旧吞吐模型、fill/drain 与缺失依赖；其中的示范参数是拟议方法。读取模型时先追到实际消费字段的计算分支。仅因为有 latency 常量、findings 数量或检索命中，不能把模型值当成指令实测延迟。若要判串行依赖，应与原链式微测的计时窗及指令形态相连。 原权限键 `get p:docs/ingest_schema.md`。[相应实现或实测条件](b300-blockscaled-mma.md#opcode-model)  [原键](#keys-13cecfa30bd3)

<a id="ath-74433ec49f765a"></a> **资源、编译和通信的计量对象。** 本条作者笔记列 CC10.x 每 SM 上限 64 warp、64K 个 32 位寄存器、32 CTA，以及每线程最多 255 个寄存器。实际可驻留数量还要按分配粒度和函数请求计算。默认 48 KiB 与 opt-in 共享容量分开；非可移植 cluster 规模由函数属性及板上运行环境另行允许。启用通信的 memory synchronization domain 时，标记域会改变 fence 的排空范围，跨域同步需选择足够的 scope。通用、family 和精确架构 target 按指令逐式匹配，部分 tcgen05 形式在 103f 的在版 ptxas 有静态对象，因此旧答复所称“所有形式一律需要 a”不能推广。 原权限键 `get p:data/idioms/reference_notes.md`。[相应实现或实测条件](../cuda-cpp/target-selection.md#target-evidence)  [原键](#keys-ac7edea7f547)

<a id="ath-36251bf9712edf"></a> **给不同算术阶段选哪些拟合量。** 每个阶段先选测量对象、单位与时钟。此 B300 成本页的实验记录把核心/访存负载约 2.028 GHz、张量负载约 1.902 GHz 分开。已有端到端 TFLOP/s 使用 wall time，不能再乘一次降频比例。访问步长从 1 改 32 的那组 global load，有效速率约从 2334 变 206 GB/s；原子争用曲线的 C=1 与全部线程同址约为 912 与 1.48 G 次/s。两条曲线的分母和瓶颈不同。在真实报告先把同一窗的有效字节、物理字节、请求数分开，再决定拟合哪条曲线。 原权限键 `get p:data/arch/cost_functions.md`。[相应实现或实测条件](../cuda-cpp/kernel-optimization.md#memory)  [原键](#keys-b2c04756e830)

<a id="ath-bafa48ed6268fb"></a> GPU5 独占，发射槽由小 R 斜率、管线占用由大 R 饱和斜率估计。 此 schema 规定拟合方法，延迟与饱和吞吐是不同量。  [原键](#keys-4da211155afc)

<a id="ath-source-keys"></a>

<details>
<summary>ATH 原授权读者的逐项回查键</summary>

在 athanor 提交 `4b36474c3b9525e96d13427d5a241792c306bb60` 下运行 `bash b300kb/tools/query.sh get <UID>`，逐个传入下列键，按原回执确认状态、条件与许可。

| 正文 | UID | 证据类型 |
|---|---|---|
| <a id="keys-7ff6cb6a704f"></a>[返回条件行](#ath-a79a4e51a27987) | `m:instr_dtype_preserving/broadcast`、`m:instr_dtype_preserving/concat`、`m:instr_dtype_preserving/gather`、`m:instr_dtype_preserving/reshape`、`m:instr_dtype_preserving/scatter`、`m:instr_dtype_preserving/select`、`m:instr_dtype_preserving/slice`、`m:instr_dtype_preserving/transpose` | reference-derived |
| <a id="keys-488fbb54c98d"></a>[返回条件行](#ath-82fdbf3e61c29d) | `m:instr_family_chain/cp_async_bulk_tensor`、`m:instr_family_chain/tma_gather_scatter`、`m:instr_family_chain/vectorized_ldst` | reference-derived |
| <a id="keys-adfa52508f9b"></a>[返回条件行](#ath-a7b547a93b5d6b) | `m:instr_family_chain/activation_math` | reference-derived |
| <a id="keys-f4334a086545"></a>[返回条件行](#ath-2be058340dd7d9) | `m:instr_family_chain/atomics` | reference-derived |
| <a id="keys-1e0a1bcd03a3"></a>[返回条件行](#ath-885a212fde9380) | `m:instr_family_chain/cluster_dsmem` | reference-derived |
| <a id="keys-27816ad4b5d5"></a>[返回条件行](#ath-1ba16e0c0fcaff) | `m:instr_family_chain/cvt_quant` | reference-derived |
| <a id="keys-0f44ab65958a"></a>[返回条件行](#ath-7303ceabfac844) | `m:instr_family_chain/dequant_bitops` | reference-derived |
| <a id="keys-388302ffd021"></a>[返回条件行](#ath-71844f01ef2724) | `m:instr_family_chain/mma_sync_ldmatrix` | reference-derived |
| <a id="keys-d3efdeebfc9b"></a>[返回条件行](#ath-a6534e3e2dbc23) | `m:instr_family_chain/packed_half_math` | reference-derived |
| <a id="keys-4e1d35f01c15"></a>[返回条件行](#ath-02275d7405560d) | `m:instr_family_chain/tcgen05_cp` | reference-derived |
| <a id="keys-e64e669298c5"></a>[返回条件行](#ath-119f57551ceba2) | `m:instr_family_chain/tcgen05_mma` | reference-derived |
| <a id="keys-971a1d5dd704"></a>[返回条件行](#ath-480a70ea8fd214) | `m:instr_family_chain/warp_reduction` | reference-derived |
| <a id="keys-6cbec36296f8"></a>[返回条件行](#ath-bc92fb4717b8ab) | `m:instr_kernel_level/TMEM%20生命周期` | reference-derived |
| <a id="keys-bdb112f7785a"></a>[返回条件行](#ath-d8dbaf7800c80f) | `m:instr_kernel_level/async%20搬运%2F流水` | reference-derived |
| <a id="keys-d223b7bcf4c5"></a>[返回条件行](#ath-ec6e8a8384df08) | `m:instr_kernel_level/占用率%2F寄存器` | reference-derived |
| <a id="keys-a38c5de47190"></a>[返回条件行](#ath-51a14e6563ab9b) | `m:instr_kernel_level/同步(子集%2F栅栏)` | reference-derived |
| <a id="keys-8ce859906eb2"></a>[返回条件行](#ath-9faf06706deb67) | `m:instr_kernel_level/缓存%2F驻留` | reference-derived |
| <a id="keys-e710eaee4b83"></a>[返回条件行](#ath-e198c834753f94) | `m:instr_kernel_level/调度%2F负载均衡` | reference-derived |
| <a id="keys-d1603a950251"></a>[返回条件行](#ath-261c1ae6b5d4c0) | `m:instr_kernel_level/跨SM协作` | reference-derived |
| <a id="keys-58f37f3dadb0"></a>[返回条件行](#ath-45efb3eb9173d1) | `m:instr_kind_family/reduce`、`m:instr_kind_family/scan`、`m:instr_kind_family/topk` | reference-derived |
| <a id="keys-44893d3ae30d"></a>[返回条件行](#ath-bda90077d08807) | `m:instr_kind_family/broadcast` | reference-derived |
| <a id="keys-3d61b86da2f5"></a>[返回条件行](#ath-9f7a761ab8c145) | `m:instr_kind_family/gather` | reference-derived |
| <a id="keys-274b0d0235d0"></a>[返回条件行](#ath-6e1cdb67d19d1e) | `m:instr_kind_family/matmul` | reference-derived |
| <a id="keys-5ff9122b8318"></a>[返回条件行](#ath-a866ceb1a0731c) | `m:instr_kind_family/scatter` | reference-derived |
| <a id="keys-cf3d320cb95d"></a>[返回条件行](#ath-df1e2477cf75d8) | `m:instr_kind_family/select` | reference-derived |
| <a id="keys-3dad8c72d3f7"></a>[返回条件行](#ath-11d99f89db209c) | `m:instr_kind_impl/concat`、`m:instr_kind_impl/reshape`、`m:instr_kind_impl/slice`、`m:instr_kind_impl/transpose` | reference-derived |
| <a id="keys-62167fd47933"></a>[返回条件行](#ath-6fcba1be302773) | `m:instr_kind_impl/broadcast` | reference-derived |
| <a id="keys-3d2123017684"></a>[返回条件行](#ath-14c0e9303cf72d) | `m:instr_kind_impl/gather` | reference-derived |
| <a id="keys-57d53a3acd82"></a>[返回条件行](#ath-62e6451a50f69a) | `m:instr_kind_impl/matmul` | reference-derived |
| <a id="keys-c6777a73513b"></a>[返回条件行](#ath-34a432185a9981) | `m:instr_kind_impl/reduce` | reference-derived |
| <a id="keys-73294ec8b398"></a>[返回条件行](#ath-1e60296050c2cd) | `m:instr_kind_impl/scan` | reference-derived |
| <a id="keys-85e60f0f742f"></a>[返回条件行](#ath-cd65351d0a0f09) | `m:instr_kind_impl/scatter` | reference-derived |
| <a id="keys-7e74dd53690e"></a>[返回条件行](#ath-83426b049cb76f) | `m:instr_kind_impl/select` | reference-derived |
| <a id="keys-afe9cc038ca6"></a>[返回条件行](#ath-414a49141225c8) | `m:instr_kind_impl/topk` | reference-derived |
| <a id="keys-03cb8913cd1c"></a>[返回条件行](#ath-78178f3fef47c6) | `m:instr_opclass/BFE`、`m:instr_opclass/BFI`、`m:instr_opclass/FLO`、`m:instr_opclass/IADD`、`m:instr_opclass/IADD3`、`m:instr_opclass/IMAD`、`m:instr_opclass/IMNMX`、`m:instr_opclass/IMUL`、`m:instr_opclass/ISETP`、`m:instr_opclass/LEA`、`m:instr_opclass/LOP`、`m:instr_opclass/LOP3`、`m:instr_opclass/POPC`、`m:instr_opclass/PRMT`、`m:instr_opclass/SEL`、`m:instr_opclass/SHF`、`m:instr_opclass/SHL`、`m:instr_opclass/SHR` | reference-derived |
| <a id="keys-42bb1e0e7424"></a>[返回条件行](#ath-1b977d1109bbf9) | `m:instr_opclass/CS2R`、`m:instr_opclass/LDC`、`m:instr_opclass/LDCU`、`m:instr_opclass/LDL`、`m:instr_opclass/MOV`、`m:instr_opclass/P2R`、`m:instr_opclass/PLOP3`、`m:instr_opclass/R2P`、`m:instr_opclass/R2UR`、`m:instr_opclass/REDUX`、`m:instr_opclass/S2R`、`m:instr_opclass/S2UR`、`m:instr_opclass/STL`、`m:instr_opclass/UMOV`、`m:instr_opclass/VOTE` | reference-derived |
| <a id="keys-ae0dff672d7c"></a>[返回条件行](#ath-b68857e4638cac) | `m:instr_opclass/DADD`、`m:instr_opclass/DFMA`、`m:instr_opclass/DMUL`、`m:instr_opclass/F2F`、`m:instr_opclass/F2FP`、`m:instr_opclass/F2I`、`m:instr_opclass/FADD`、`m:instr_opclass/FFMA`、`m:instr_opclass/FMNMX`、`m:instr_opclass/FMUL`、`m:instr_opclass/FSETP`、`m:instr_opclass/HADD2`、`m:instr_opclass/HFMA2`、`m:instr_opclass/HMUL2`、`m:instr_opclass/I2F` | reference-derived |
| <a id="keys-2b1b1e1d9775"></a>[返回条件行](#ath-1d377e30d09957) | `m:instr_opclass/BRA`、`m:instr_opclass/BREAK`、`m:instr_opclass/BRX`、`m:instr_opclass/BSSY`、`m:instr_opclass/BSYNC`、`m:instr_opclass/CALL`、`m:instr_opclass/CCTL`、`m:instr_opclass/EXIT`、`m:instr_opclass/JMP`、`m:instr_opclass/JMX`、`m:instr_opclass/KILL`、`m:instr_opclass/NOP`、`m:instr_opclass/RET`、`m:instr_opclass/YIELD` | reference-derived |
| <a id="keys-631db6794e3b"></a>[返回条件行](#ath-899eecfe7ceec6) | `m:instr_opclass/ATOMG`、`m:instr_opclass/LDG`、`m:instr_opclass/LDGDEPBAR`、`m:instr_opclass/LDGSTS`、`m:instr_opclass/RED`、`m:instr_opclass/STG`、`m:instr_opclass/TMA`、`m:instr_opclass/TMAPF`、`m:instr_opclass/UBLKCP`、`m:instr_opclass/UTMALDG` | reference-derived |
| <a id="keys-058305f219a6"></a>[返回条件行](#ath-a0c28a49c8d210) | `m:instr_opclass/ARRIVE`、`m:instr_opclass/BAR`、`m:instr_opclass/DEPBAR`、`m:instr_opclass/ELECT`、`m:instr_opclass/ERRBAR`、`m:instr_opclass/MEMBAR`、`m:instr_opclass/WARPSYNC` | reference-derived |
| <a id="keys-5372d76033ef"></a>[返回条件行](#ath-418db946a4074c) | `m:instr_opclass/BMMA`、`m:instr_opclass/HMMA`、`m:instr_opclass/IMMA`、`m:instr_opclass/OMMA`、`m:instr_opclass/TCGEN`、`m:instr_opclass/UTCGEN`、`m:instr_opclass/UTCOMMA` | reference-derived |
| <a id="keys-e70cc245cc61"></a>[返回条件行](#ath-10f23ec3fd3392) | `m:instr_opclass/ATOMS`、`m:instr_opclass/LDS`、`m:instr_opclass/LDSM`、`m:instr_opclass/STS`、`m:instr_opclass/STSM` | reference-derived |
| <a id="keys-319ec1c78e01"></a>[返回条件行](#ath-fe4486d1214722) | `m:instr_opclass/LDTM`、`m:instr_opclass/STTM` | reference-derived |
| <a id="keys-9b1bdd22137e"></a>[返回条件行](#ath-e8112a81a7d39d) | `m:instr_opclass/MUFU` | reference-derived |
| <a id="keys-6abffe8a95f5"></a>[返回条件行](#ath-6de52a5b706ed0) | `m:instr_operand_form/ARRIVE`、`m:instr_operand_form/ATOMS%2ECAS`、`m:instr_operand_form/BAR`、`m:instr_operand_form/BMMA`、`m:instr_operand_form/BRA`、`m:instr_operand_form/BREAK`、`m:instr_operand_form/BRX`、`m:instr_operand_form/BSSY`、`m:instr_operand_form/BSYNC`、`m:instr_operand_form/CALL`、`m:instr_operand_form/CCTL`、`m:instr_operand_form/DEPBAR`、`m:instr_operand_form/ERRBAR`、`m:instr_operand_form/EXIT`、`m:instr_operand_form/HMMA`、`m:instr_operand_form/IMMA`、`m:instr_operand_form/JMP`、`m:instr_operand_form/JMX`、`m:instr_operand_form/KILL`、`m:instr_operand_form/LDGSTS`、`m:instr_operand_form/MEMBAR`、`m:instr_operand_form/NOP`、`m:instr_operand_form/OMMA`、`m:instr_operand_form/RED`、`m:instr_operand_form/RET`、`m:instr_operand_form/STG`、`m:instr_operand_form/STL`、`m:instr_operand_form/STS`、`m:instr_operand_form/STSM`、`m:instr_operand_form/STTM`、`m:instr_operand_form/TCGEN`、`m:instr_operand_form/TMA`、`m:instr_operand_form/TMAPF`、`m:instr_operand_form/UBLKCP`、`m:instr_operand_form/UTCOMMA`、`m:instr_operand_form/UTMALDG`、`m:instr_operand_form/WARPSYNC`、`m:instr_operand_form/YIELD` | reference-derived |
| <a id="keys-57aa13585698"></a>[返回条件行](#ath-d68c04e56ee63d) | `m:instr_operand_form/PT`、`m:instr_operand_form/RZ`、`m:instr_operand_form/UPT`、`m:instr_operand_form/URZ` | reference-derived |
| <a id="keys-4da211155afc"></a>[返回条件行](#ath-bafa48ed6268fb) | `s:mma_shape_ext._schema` | unknown |
| <a id="keys-b2c04756e830"></a>[返回条件行](#ath-36251bf9712edf) | `p:data/arch/cost_functions.md` | unknown |
| <a id="keys-ac7edea7f547"></a>[返回条件行](#ath-74433ec49f765a) | `p:data/idioms/reference_notes.md` | unknown |
| <a id="keys-13cecfa30bd3"></a>[返回条件行](#ath-01b257a120c38e) | `p:docs/ingest_schema.md` | unknown |
| <a id="keys-cd67e578e633"></a>[返回条件行](#ath-304d669842b9f3) | `q:arch/block_scale.sf_read_contends_with_accumulator_read` | measured |
| <a id="keys-3297ffb54da9"></a>[返回条件行](#ath-fd6651bf2aef5b) | `q:arch/block_scale.sf_tmem_footprint_cols` | reference-derived |
| <a id="keys-925475530dcc"></a>[返回条件行](#ath-82211a03a76a7d) | `q:arch/block_scale.throughput_at_M128N128K64` | measured |
| <a id="keys-a951cbe75d9c"></a>[返回条件行](#ath-c5bfc41a1aa9a1) | `q:arch/capabilities.block_scaled_mma` | measured |
| <a id="keys-2db51e019734"></a>[返回条件行](#ath-6ffb06f456448a) | `q:arch/capabilities.cluster_cga` | measured |
| <a id="keys-7662b16a85ce"></a>[返回条件行](#ath-4d51ae57d2616c) | `q:arch/capabilities.cluster_launch_control` | measured |
| <a id="keys-8e33655e403d"></a>[返回条件行](#ath-f8f37b1b2312b4) | `q:arch/capabilities.cta_group_2` | measured |
| <a id="keys-9d44aad80f6b"></a>[返回条件行](#ath-5716952a7cf2dc) | `q:arch/capabilities.decompression_engine` | measured |
| <a id="keys-f304d4d81a3d"></a>[返回条件行](#ath-4d07f915bc3c3f) | `q:arch/capabilities.dsmem` | measured |
| <a id="keys-39dd90cbee88"></a>[返回条件行](#ath-da9b3e9b9b8927) | `q:arch/capabilities.mma_sync_legacy` | measured |
| <a id="keys-92dbb65d9bae"></a>[返回条件行](#ath-ba8940dd174d08) | `q:arch/capabilities.setmaxnreg` | measured |
| <a id="keys-a07086a0c073"></a>[返回条件行](#ath-819ccb7f5cdb26) | `q:arch/capabilities.sparse_mma_2of4` | measured |
| <a id="keys-3faab721c96d"></a>[返回条件行](#ath-ac3c7f8b016f87) | `q:arch/capabilities.tcgen05_mma` | measured |
| <a id="keys-8490c03a497b"></a>[返回条件行](#ath-e2a07acd3a3056) | `q:arch/capabilities.tma_engine` | measured |
| <a id="keys-7e236f3cd6ac"></a>[返回条件行](#ath-36acab525c29fe) | `q:arch/capabilities.wgmma_legacy` | measured |
| <a id="keys-a397cf1b2771"></a>[返回条件行](#ath-d9a55cbcf2d49d) | `q:arch/idesc.operand_skeleton` | unknown |
| <a id="keys-c462a019e7e5"></a>[返回条件行](#ath-a3c063c43b9a83) | `q:arch/derivations.peak_tflops_per_precision` | unknown |
| <a id="keys-dd786f3bc29c"></a>[返回条件行](#ath-8db4a2a8b11705) | `q:code/arch_res.PRECISION.bf16%2Etflops`、`q:code/arch_res.PRECISION.bf16%2Evalue_bits` | measured、reference-derived |
| <a id="keys-fb2fc666afcd"></a>[返回条件行](#ath-dea36691b70cbe) | `q:code/arch_res.PRECISION.fp16%2Etflops`、`q:code/arch_res.PRECISION.fp16%2Evalue_bits` | measured、reference-derived |
| <a id="keys-219ff36424e3"></a>[返回条件行](#ath-7439adabca254c) | `q:code/arch_res.PRECISION.fp32%2Etflops`、`q:code/arch_res.PRECISION.fp32%2Evalue_bits` | measured、reference-derived |
| <a id="keys-730f9ac26b4a"></a>[返回条件行](#ath-97a00d6987ea64) | `q:code/arch_res.PRECISION.fp6%2Etflops`、`q:code/arch_res.PRECISION.fp6%2Evalue_bits` | measured、reference-derived |
| <a id="keys-f079689c36fa"></a>[返回条件行](#ath-bcba01ad6758c4) | `q:code/arch_res.PRECISION.fp8%2Etflops`、`q:code/arch_res.PRECISION.fp8%2Evalue_bits` | measured、reference-derived |
| <a id="keys-e66854173579"></a>[返回条件行](#ath-ea53b7da8a5794) | `q:code/arch_res.PRECISION.fp8_e4m3%2Etflops`、`q:code/arch_res.PRECISION.fp8_e4m3%2Evalue_bits` | measured、reference-derived |
| <a id="keys-ad899da92249"></a>[返回条件行](#ath-a9471b08c699b7) | `q:code/arch_res.PRECISION.fp8_e5m2%2Etflops`、`q:code/arch_res.PRECISION.fp8_e5m2%2Evalue_bits` | measured、reference-derived |
| <a id="keys-fff29dddad88"></a>[返回条件行](#ath-e8e8647b492e64) | `q:code/arch_res.PRECISION.int8%2Escale`、`q:code/arch_res.PRECISION.int8%2Evalue_bits` | reference-derived |
| <a id="keys-5689383a1ec7"></a>[返回条件行](#ath-fe23b8cfd67b40) | `q:code/arch_res.PRECISION.mxfp4%2Escale`、`q:code/arch_res.PRECISION.mxfp4%2Etflops`、`q:code/arch_res.PRECISION.mxfp4%2Evalue_bits` | reference-derived、measured |
| <a id="keys-19d0870ee303"></a>[返回条件行](#ath-66b5b2b03ee3bf) | `q:code/arch_res.PRECISION.nvfp4%2Escale`、`q:code/arch_res.PRECISION.nvfp4%2Etflops`、`q:code/arch_res.PRECISION.nvfp4%2Evalue_bits` | reference-derived、measured |
| <a id="keys-155ee7ab53d6"></a>[返回条件行](#ath-fa40a152d9668d) | `q:code/arch_res.PRECISION.tf32%2Etflops`、`q:code/arch_res.PRECISION.tf32%2Evalue_bits` | measured、reference-derived |
| <a id="keys-8ae1b24eb183"></a>[返回条件行](#ath-a7c3e375ad41f5) | `q:code/facts.bytes_per_elem.bf16` | reference-derived |
| <a id="keys-3bb413511855"></a>[返回条件行](#ath-b4fdb01491204e) | `q:code/facts.bytes_per_elem.fp16` | reference-derived |
| <a id="keys-7a483f87fb63"></a>[返回条件行](#ath-54e01dee40ad5c) | `q:code/facts.bytes_per_elem.nvfp4` | reference-derived |
| <a id="keys-6089e9b93151"></a>[返回条件行](#ath-49c35c9f8ac52c) | `q:code/facts.bytes_per_elem.tf32` | reference-derived |
| <a id="keys-c8850781684e"></a>[返回条件行](#ath-3181351a11fb29) | `q:code/knowledge.SASS_OPCLASS_LATENCY.rates%2Elatency%2Esass_opclass_cyc%2Eitems%2Econtrol` | unknown |
| <a id="keys-1c3ff71f2e8f"></a>[返回条件行](#ath-dd6a52339c003c) | `q:code/knowledge.SASS_OPCLASS_LATENCY.rates%2Elatency%2Esass_opclass_cyc%2Eitems%2Efp` | unknown |
| <a id="keys-fed9f0f5909f"></a>[返回条件行](#ath-2c149d2082750a) | `q:code/knowledge.SASS_OPCLASS_LATENCY.rates%2Elatency%2Esass_opclass_cyc%2Eitems%2Eint` | unknown |
| <a id="keys-5a23cebae4df"></a>[返回条件行](#ath-3792f0afcd63e3) | `q:code/knowledge.SASS_OPCLASS_LATENCY.rates%2Elatency%2Esass_opclass_cyc%2Eitems%2Emem_global` | unknown |
| <a id="keys-82bdd7d2d82c"></a>[返回条件行](#ath-5150eac2e61412) | `q:code/knowledge.SASS_OPCLASS_LATENCY.rates%2Elatency%2Esass_opclass_cyc%2Eitems%2Emem_shared` | unknown |
| <a id="keys-999ac86732f5"></a>[返回条件行](#ath-27b47ef95429a1) | `q:code/knowledge.SASS_OPCLASS_LATENCY.rates%2Elatency%2Esass_opclass_cyc%2Eitems%2Emem_tmem` | unknown |
| <a id="keys-a1db48f2f85d"></a>[返回条件行](#ath-e97a6cc65c7aba) | `q:code/knowledge.SASS_OPCLASS_LATENCY.rates%2Elatency%2Esass_opclass_cyc%2Eitems%2Emisc` | unknown |
| <a id="keys-2a402c86ff5b"></a>[返回条件行](#ath-8d4e1c68db5c17) | `q:code/knowledge.SASS_OPCLASS_LATENCY.rates%2Elatency%2Esass_opclass_cyc%2Eitems%2Emufu` | unknown |
| <a id="keys-c2ec0348e941"></a>[返回条件行](#ath-31fe1f378f6025) | `q:code/knowledge.SASS_OPCLASS_LATENCY.rates%2Elatency%2Esass_opclass_cyc%2Eitems%2Esync` | unknown |
| <a id="keys-b07b9d8ecdef"></a>[返回条件行](#ath-154c6d4854a0b1) | `q:code/knowledge.SASS_OPCLASS_LATENCY.rates%2Elatency%2Esass_opclass_cyc%2Eitems%2Etensor` | unknown |
| <a id="keys-fe892eb4a32b"></a>[返回条件行](#ath-d71afcf2ca6c0b) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.block_scaled_format_overhead%2Efp8_e4m3%2Eblock_shape`、`q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.block_scaled_format_overhead%2Efp8_e4m3%2Esf_per_block_bytes`、`q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.block_scaled_format_overhead%2Efp8_e4m3%2Etypical_overhead_pct` | unknown |
| <a id="keys-f47d1d82e6e4"></a>[返回条件行](#ath-aa99aa52347c88) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.block_scaled_format_overhead%2Enote` | unknown |
| <a id="keys-bad0c915cdf7"></a>[返回条件行](#ath-324f20dfe1a0ba) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.block_scaled_format_overhead%2Envfp4%2Eblock_shape`、`q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.block_scaled_format_overhead%2Envfp4%2Esf_per_block_bytes`、`q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.block_scaled_format_overhead%2Envfp4%2Etypical_sf_blocks_per_tile` | unknown |
| <a id="keys-33b5289230d0"></a>[返回条件行](#ath-1876bd56021bd9) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Ethroughput_tflops_per_precision%2Ebf16_to_fp32` | measured |
| <a id="keys-3cb526e29431"></a>[返回条件行](#ath-010150c528b79b) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Ethroughput_tflops_per_precision%2Efp16_to_fp32` | measured |
| <a id="keys-f3189a4b7b92"></a>[返回条件行](#ath-cb04363cd23a98) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Ethroughput_tflops_per_precision%2Efp4_e2m1_dense` | measured |
| <a id="keys-f7a37247dcfd"></a>[返回条件行](#ath-9858d41ea17ad9) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Ethroughput_tflops_per_precision%2Efp4_nvfp4_mxf4_blockscale` | measured |
| <a id="keys-33658a20f320"></a>[返回条件行](#ath-f2fc5c99e3c981) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Ethroughput_tflops_per_precision%2Efp64_via_dmma` | measured |
| <a id="keys-d9de6d0f4ead"></a>[返回条件行](#ath-85533462f1db1c) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Ethroughput_tflops_per_precision%2Efp6_e2m3` | measured |
| <a id="keys-b4a6409ed55e"></a>[返回条件行](#ath-1ea4f918bc6715) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Ethroughput_tflops_per_precision%2Efp8_e4m3_to_fp32` | measured |
| <a id="keys-839f4ee0126a"></a>[返回条件行](#ath-86a8d424550cd8) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Ethroughput_tflops_per_precision%2Eint8_to_int32` | measured |
| <a id="keys-b9bb52c66dbd"></a>[返回条件行](#ath-501aa095c69260) | `q:l2/gpu.gpc.tpc.sm.subpartition.tensor_core.tcgen05_mma%2Ethroughput_tflops_per_precision%2Etf32_to_fp32` | measured |

</details>

<a id="arch-case-b3974e62893a"></a>

### 怎样把一条 CUDA 源语句、PTX 和实际模块中的 SASS 对齐？

nvcc 可输出虚拟 PTX，ptxas 针对具体 SM 生成 cubin；cuobjdump --dump-sass 或 nvdisasm 只反汇编指定模块。JIT 或 fatbin 中不同目标可能有不同实现。编译带 -lineinfo 后，按模块、kernel 符号、地址/PC offset 到 NCU Source 页查，stall sampling、dynamic instruction count、内存事务须有对应 section。缺单次报告时只可证明静态指令和源映射。PTX 的 %r/.reg、.pred、.param 与 SASS 的 R/UR/P 命名和分配分别解释。

[旧章 ptx-sass-programming L3–453](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L3-L453)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>mov.f32 %f0, 0f3F800000</code> | 移动位表示；不做数值转换。 | [L48](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L48-L49) |
| <code>add.f32 %f2, %f0, %f1</code> | 两输入相加，cc 产生进位，addc 可消费进位。 | [L48](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L48-L49) |
| <code>fma.rn.f32 %0, %1, %2, %3</code> | 融合乘加，按目的类型及舍入模式舍入一次。 | [L58](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L58-L62) |
| <code>add.s32 %r2, %r0, %r1</code> | 两输入相加，cc 产生进位，addc 可消费进位。 | [L78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L78-L82) |
| <code>mul.lo.s32 %r2, %r0, %r1</code> | 乘积按 lo/hi/wide 或浮点类型写目的。 | [L78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L78-L82) |
| <code>mad.lo.s32 %r3, %r0, %r1, %r2</code> | 对指定宽度的乘积再加第三项。 | [L78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L78-L82) |
| <code>shl.b32 %r1, %r0, 2</code> | 左移并补零。 | [L78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L78-L82) |
| <code>bfe.u32 %r1, %r0, 8, 4</code> | 按起始 bit 与长度提取位域；有符号和无符号扩展依末尾类型。 | [L78](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L78-L82) |
| <code>bar.sync 0</code> | sync/arrive/red 分别控制等待、到达及谓词归约。 | [L99](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L99-L102) |
| <code>bar.arrive 0, 128</code> | sync/arrive/red 分别控制等待、到达及谓词归约。 | [L99](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L99-L102) |
| <code>mbarrier.init.shared.b64 &#91;%smem_addr&#93;, %thread_count</code> | 针对 mbarrier 的 init.shared.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L104](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L104-L106) |
| <code>mbarrier.arrive.shared.b64 _, &#91;%smem_addr&#93;</code> | 针对 mbarrier 的 arrive.shared.b64。以实际 barrier 地址和 phase/token 配对到达、事务字节或完成检查；一次 try_wait 还需检查返回谓词。 | [L104](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L104-L106) |
| <code>cp.async.ca.shared.global &#91;dst&#93;, &#91;src&#93;, 16</code> | global → shared；该异步拷贝对应的完成事件。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L112](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L112-L115) |
| <code>cp.async.wait_group 0</code> | 按实际源和目的空间；cp.async 的组提交或等待。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L112](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L112-L115) |
| <code>cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes &#91;dst&#93;, &#91;tensor_map, {x, y}&#93;, &#91;mbar&#93;</code> | global → shared；mbarrier 完成的事务字节。有 .tensor 的形式还须给匹配的 tensor-map 和坐标；multi-CTA 分发需遵守相应目标限定。 | [L117](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L117-L119) |

</details>

<a id="arch-case-08aad7f0cedc"></a>

### FMA、向量 load、shfl 和预取在 SASS 中各怎样辨认？

a*b+c 是否融合取决于类型、收缩/舍入选项和数据依赖。向量访问可减少每 lane 的指令数，实际 sector/合并还取决于 warp 地址；旧 H200/B200“带宽利用率提高 21–25%”未给单独窗口。SHFL 使用寄存器值与参与 mask，EX2/RCP 等特殊函数可能出现 MUFU，精度与对应 PTX 修饰需核。shared transpose 的 padding 处理 bank，global prefetch 给 cache 提示；prefetch 不返回值也不建立后继数据依赖。

[旧章 ptx-sass-programming L128–230](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L128-L230)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>fma.rn.f32 %0, %1, %2, %3</code> | 融合乘加，按目的类型及舍入模式舍入一次。 | [L134](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L134-L137) |
| <code>ld.global.v4.f32 {%0,%1,%2,%3}, &#91;%4&#93;</code> | 从指定地址空间读取，返回类型及向量长度由后缀决定。 | [L154](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L154-L158) |
| <code>shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff</code> | 在显式参与掩码内按指定 up/down/bfly/idx 方式取另一 lane 的值；参与者与可取的源 lane 要另核。 | [L173](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L173-L178) |
| <code>rcp.approx.f32 %f1, %f0</code> | 求倒数。 | [L186](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L186-L187) |
| <code>rsqrt.approx.f32 %f1, %f0</code> | 求倒平方根。 | [L189](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L189-L190) |
| <code>prefetch.global.L1 &#91;%addr&#93;</code> | 提示相应地址和缓存层级；指令本身不向调用者返回被读数据。 | [L213](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L213-L216) |
| <code>prefetch.global.L2 &#91;%addr&#93;</code> | 提示相应地址和缓存层级；指令本身不向调用者返回被读数据。 | [L213](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L213-L216) |
| <code>prefetch.global.L2 &#91;%0&#93;</code> | 提示相应地址和缓存层级；指令本身不向调用者返回被读数据。 | [L218](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L218-L219) |

</details>

<a id="arch-case-f3e1294dad0a"></a>

### 用 0x0123 如何反转 64 位网络字节序？

先 mov.b64 拆成 lo/hi，对每个 32 位半部按四个 selector nibble 倒序，再交换二者重新拼 64 位。对 0x0123456789abcdef 应得 0xefcdab8967452301。prmt 的 ISA 语义不保证在某个目标上的单周期延迟，已是大端数据时执行同样转换会再次翻转。

[旧章 ptx-sass-programming L237–285](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L237-L285)

<details>
<summary>该问题的原指令与操作数</summary>

| 指令与原操作数 | 输入、结果或作用域 | 原例 |
|---|---|---|
| <code>mov.b64 {%0, %1}, %2</code> | 移动位表示；不做数值转换。 | [L268](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L268-L270) |
| <code>prmt.b32 %0, %1, %2, 0x0123</code> | 按 selector 取/重排两个 32-bit 源中的字节；无专用模式时每个目的字节取一个 4-bit 选择字段。 本模板的 selector=0x0123。 | [L272](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L272-L277) |
| <code>mov.b64 %0, {%1, %2}</code> | 移动位表示；不做数值转换。 | [L279](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L279-L282) |

</details>

<a id="arch-case-381758d5dbff"></a>

### SASS 的 wait mask 和 PTX 的 mbarrier 是同一个 barrier 吗？

旧例为 LDG.E 的结果 R2 关联写依赖槽 0，待用 R2 的 IADD3 等该槽，固定短依赖可另用 stall count。R/W、wait mask、yield 与 reuse 是低层调度编码；它们不替代应用线程间 mbarrier。三条指令共享控制字是旧目标布局，Volta 以后的实际指令编码需按架构反汇编。单凭目测控制字段不能量出真实 latency 或 stall 周期。

[旧章 ptx-sass-programming L314–346](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L314-L346)

<a id="arch-case-a496647ad5b5"></a>

### 重排同一 cubin 的指令时，如何区分收益和编译器副作用？

旧文介绍 CuAsmRL 以指令序列为状态，候选调度需保持寄存器真依赖、内存序和目标编码，再用输出对照和实机计时验证。作者转述 CUTLASS 样本平均约 9%、最高约 26%，均未随段提供二进制、样本集合和计时窗。源码的小改动还可能改变 ptxas 的寄存器、spill、指令选择或调度；必须分别比对同目标模块，不能把差异都归因于顺序。

[旧章 ptx-sass-programming L351–367](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L351-L367)

<a id="arch-case-7133d9d75d64"></a>

### 编译器流水 pass 选 cp.async 或 TMA 后还要核哪些等待？

SM80 的按线程 global→shared 需提交/等待拷贝组；Hopper 的 TMA 依 tensor map 和 mbarrier 的到达与期望字节，随后 WGMMA 又有自己的完成组。循环可分预取、稳态、排空，新增 stage 改每 CTA shared 与尾部条件。旧例前端名称和伪码只说明期望生成的 PTX，要靠具体实例及模块确认真正路径。

[旧章 ptx-sass-programming L400–423](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L400-L423)

<a id="arch-case-f79f4e873098"></a>

### 只改 PTX 的入口名，选中函数的 SASS 是否真的会变？

对一个每线程计算一个 FP32 输出、K 上用 __fmaf_rn 的小 GEMM，用 CUDA 13.1 的 nvcc 固定生成一份 PTX。只替换 .entry 之后的名字，参数槽和指令逐字相同，再以 ptxas -O3 汇编。sm_100 与 sm_103a 的结果均为 gemm 9056 B、control_gemm 9184 B、cutlass_gemm 11960 B。前两者选中函数的 224 条反汇编记录逐条相同；cutlass_gemm 为 240 条，序列不同。同长度 control_gemm 把纯符号表长度与实际指令变化分开。这只建立这两个目标和编译器版本的静态差异；缺 GPU 计时，也没有证据确定内部优化策略名称。

[旧章 ptx-sass-programming L371–390](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/ptx-sass-programming.md?plain=1#L371-L390)
