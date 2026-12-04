# SM120 · 用服务窗口和并发控制检验改动

以下为固定旧树 ebce3d754c46287d8008352c0a012b12f4f0651c 的内部作者观察。每题按原实现、卡和版本解释，不把量化指标或故障归为 B300 的通用保证。

<a id="split-geometry"></a>

### 何时拆 K 反而增加工作

先算 N 方向已有多少工作。原形状 N=17408、TILE_N=32 给 544 个 CTA，再取四个 K 分片会变为 2,176 个部分任务，还须存/归约 partial。旧内核每个 K 步处理两次 m16n8k64，因而 K/S 必须被 128 整除。Stream-K 也可能引入部分结果协调，两者叠加时重新核还原路径。 原权限位置 `nvfp4-split-k-gemv-pitfalls.md 12-25, 41-53, 94-107`；`sm120-nvfp4-decode-gemm-production-pitfalls.md 13-27`。

<a id="scope-of-win"></a>

### 哪一层的收益能作为服务验收

冷缓存单算子、成对 kernel、完整 CUDA Graph、流式 TTFT/TPOT 的分母不同。旧 SM120 记录出现单算子改善、服务持平或退化，以及改变 A/B 测试顺序后符号翻转。用同输入、当前在线基线和双顺序比较。若算子同一形状下已较慢，先解释这一步，再把变体推入服务。 原权限位置 `nvfp4-split-k-gemv-pitfalls.md 26-40`；`sm120-nvfp4-decode-gemm-production-pitfalls.md 146-159, 28-42, 72-85`；`sm120-rmsnorm-mlp-pdl-pitfalls.md 41-55, 56-69, 98-110`。

<a id="sf-layout"></a>

### 何时必须移除旧的 scale 转换

原有一种 SM120 Split-K 二进制直接消费既定的 CUTLASS-swizzled SF_B。继续执行旧转换会再次重排 scale，即使 FP4 权重字节不变也会算错。给相邻 scale 块明显不同的二次幂，逐块核解码后再核矩阵。 原权限位置 `nvfp4-split-k-gemv-pitfalls.md 54-66`；`sm120-nvfp4-decode-gemm-production-pitfalls.md 43-57`。

<a id="graph-allocation"></a>

### 内部分支仍用同一 GEMM，为什么图级行为会变

将 partial workspace 申请放在 capture/replay 热段会改变分配与计时；先按同时存活的上界准备再复用。重新包一层 custom op 即便最终走同一 CUTLASS，也会改变 graph 边界或编译表面，应在固定 prompt/种子下检查完整输出以及实际图形。 原权限位置 `nvfp4-split-k-gemv-pitfalls.md 67-79, 80-93`；`sm120-nvfp4-decode-gemm-production-pitfalls.md 58-71`。

<a id="moe-buckets"></a>

### 按 N/K 固定 dispatch 是否覆盖动态 M

tactic 可能只在某些 M bucket 上可行/快。编译的 symbolic M 不一定允许沿用一次精确 M 分支。若一组形状已受分波与 DRAM 供给限制，局部寄存器改动不能证明对齐和未对齐、稠密与稀疏所有 bucket 都有收益。逐桶核退路、workspace 和数据流。 原权限位置 `sm120-nvfp4-decode-gemm-production-pitfalls.md 86-100, 101-115`。

<a id="prefetch-residency"></a>

### 增加预取级数或修改 shared padding 能解决带宽问题吗

加深预取会消耗每 CTA shared，可能使驻留 CTA 减少、并发的 DRAM 请求下降。旧例中冲突牵涉给 MMA 端口喂 scale 的标量 LDS；普通 padding/swizzle 可能破坏其他对齐。先定位真指令、shared 路径和驻留数，再比较同一工况的整核。 原权限位置 `sm120-nvfp4-decode-gemm-production-pitfalls.md 116-129, 130-145`。

<a id="pdl"></a>

### PDL 的最小就绪单位是什么

原实验的生产信号覆盖整块 A 和全部 scale；消费者即便能提前 launch，也须在真正读取两者前等待生产。拆得更细会重复启动与调度，并让等待未就绪 tile 的 CTA 占用槽位。缓存 acquire 状态只减少部分轮询，不能消掉整块 handoff 的真实依赖。 原权限位置 `sm120-rmsnorm-mlp-pdl-pitfalls.md 11-25, 26-40, 70-83, 84-97`。

<a id="histogram"></a>

### 同样是 histogram，先改 warp 聚合、排序还是 barrier

先算同 warp 输入的重复率；若冲突主要跨 warp，__match_any_sync 做额外分组也减少不了主要争用。另一个控制将 6144 个键排序，会带来多遍 radix scan/scatter 和临时空间。将后半阶段只留一个 warp 可降低每发射指令的 barrier 成本，却减少能发射的 warp。应把 stall 组成、指令总数、驻留与整核时间放在同一原工况，不能把 NCU 的 estimated speedup 百分比逐项相加。 原权限位置 `sm120-moe-data-prep-pitfalls.md 17-55, 56-110, 111-176, 177-238`。

[返回SM120 专题](historical-techniques.md#correctness) · [GPU Wiki 目录](../../README.md)

<a id="expert-scatter"></a>

### 什么时候值得把单 CTA 的专家散射拆成 histogram 与 scatter？

该 SM120 旧实现的分派量是 topk_length=T×K。E=256、K=8 时，T=4096 恰到 32,768，走单 CTA；T=6144 达 49,152，走两次 kernel。先以每 CTA 对各专家的计数建立不重叠的 (CTA,expert) 基址，再加上 CTA 内局部 rank。用同一输入核 token 的去向与每个专家的总数。最后这个 T 的原 graph 给出候选与 vLLM 的时长比约 0.706。排序、分组 atomic、减少参与 warp 都会改变付出的代价。捕获后以不同 token 值复放并核输出，才能确认计算实际入图。内部授权旧树 `ebce3d75`，原文件 `sm120-moe-data-prep.md`，第 4–100 行。

<a id="pdl-whole-a"></a>

### 先释放整个 A 与逐行发布，分别怎样改变下游等待？

原 SM120 RMSNorm/MLP 的 whole-A 设计等整个量化 payload 和 scale 都生产完才触发下游，只能缩短两次发射间隙。row-ready 让 C1 按行块等待；缓存相邻 N tile 已取得的 ready 状态能减少重复 acquire，等待尚未 ready 行的 CTA 仍占用资源。作者同配置的 paired median 显示缓存后的差值仍为正（更慢），若干组件的小收益也没有转成服务首 token 的收益。分别检查回写顺序、graph 中两条真实 launch、同进程组件时间与端到端 TTFT。内部授权旧树 `ebce3d75`，原文件 `sm120-rmsnorm-mlp-pdl-fusion-report.md`，第 54–96 行。

<a id="nvfp4-production-window"></a>

## C2 decode 的 Split-K 如何与 vLLM 真实 CUDA Graph 对齐？

旧例 C2 为 M=1、N=5120、K=8704 或 17408。未拆 K 时有 160 个输出 CTA，拆到 640 可改善并行；另一变体保留 S=8、tile_n=8，将每个 split 的小 B TMA 改成每 K block 一个 CTA 级 3D 请求，graph 窗约 43.8 µs/call。与同次 b12x C2 比较时须计第二步 reduce、workspace 和完整输入。冷 cache 或 tight loop 的胜负不直接给出生产 token 时间。

[sm120-nvfp4-decode-gemm-production-pitfalls.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-nvfp4-decode-gemm-production-pitfalls.md?plain=1#L40-L165) · [sm120-nvfp4-decode-gemm-production-lessons.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-decode-gemm-production-lessons.md?plain=1#L21-L172) · [sm120-nvfp4-split-k-gemv-bf16-optimization.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-split-k-gemv-bf16-optimization.md?plain=1#L117-L121)

<a id="fa-fused-quant-traffic"></a>

## 融合 epilogue 的 memcpy 上界和 TMA 次数如何复算？

旧 SM120 案例 V0 读 100.66 MB、写 14.16 MB，共 114.82 MB；与同规模 D2D memcpy 1,099 GB/s 比，作者报 1,010 GB/s 即约 91.9%。M=6144、K=4096 的 event 88 µs、NCU 103.58 µs 各有时间窗。V2 的 384 CTA×8 col_chunks×2 buffers=6,144 条 TMA；global LSU load/sector 990，其中 hit 880，shared load 196,608。不能把总 L1/TEX 的约 49.92% 或 49.93% 当作 TMA 路径的命中率。另有 ≤130 µs 的计划，77 MB/1,099 GB/s 的约 70 µs 是流量下界。

[sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-fused-fa-epilogue-nvfp4-bf16-optimization.md?plain=1#L35-L204) · [v3-fa-fusion-deferred-plan.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/v3-fa-fusion-deferred-plan.md?plain=1#L149)

<a id="moe-versioned-counter-windows"></a>

## 同样 T=6144 时，MoE prepare 的哪个百分比对应哪个版本？

V3 只有 1/110 SM 工作，作者报 SM Busy 0.20%、No Eligible 76.68%、L1/TEX 59.80%。V6 的 NCU 合计 43.23 µs，对 V3 的 56.10 µs；其 scatter 由 8 CTA×1024 threads 争用 global_offsets，No Eligible 90.28%。V7 graph 24.62 对 V6 28.70 µs，NCU 合计另为 36.67 对 43.23 µs。V9 graph 24.61、NCU 36.86 µs。V8/V10/V11-A 分别试 warp 原子聚合、排序与 barrier 重排。27.52%、48.85%、45.27% 是规则估算，不等于 68.4% 不合并 sector 或 wall 改善。

[sm120-moe-data-prep-optimization.md 原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cutedsl/sm120-moe-data-prep-optimization.md?plain=1#L113-L292)

<a id="nvfp4-split-k-gemv-pitfalls-grid"></a>

## 在哪些 M=1 形状上拆 K 才可能增加有效并行？

M=1、N=17408、TILE_N=32 的 C1 已有 544 个 CTA，S=4 会增到 2176 个并额外写 FP32 partial/reduce。C2 的 N=5120 只有 160 个 CTA，在原 110-SM 实机相当于 1.45 CTA/SM，S=4 后 640（5.82/SM）。对 N≤8192 且符合 K/S 对齐的候选再比较；M>1、prefill 与大 N 仍走各自的原路径。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/nvfp4-split-k-gemv-pitfalls.md?plain=1#L1-L25)

<a id="nvfp4-split-k-gemv-pitfalls-wall"></a>

## 冷窗、graph 与服务窗分别如何验收？

原档 C2 cold-cache 73.8→35.8 µs、GPU CUDA Graph 41.9→26.8 µs 分属不同窗。TP=2 task_27 的配对 E2E 为 16.1652→15.8394 ms/token（−2.02%），task_32 为 16.720385→15.866395（−5.107%）；TP=1 同参数 27.773214→27.476403（−1.069%，该批噪声较大）。TP=1 C2 warm 的 95.872→31.840 µs 与 exact/cosine=1.0 只代表这个算子窗。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/nvfp4-split-k-gemv-pitfalls.md?plain=1#L26-L40)

<a id="nvfp4-split-k-gemv-pitfalls-align"></a>

## K/S 约束能否解释原报告跳过的 S=2？

令 K=8704，则 S=2 时 Ksplit=4352=34×128，S=4 时 2176=17×128，两者都对齐。旧文称 S=2 因 4352 不能被 128 整除而跳过，与算术冲突；这不证明 S=2 实际跑通，跳过的其他原因也未取得。固定 CUDA 核沿 K_CHUNK×2 前进并取第二个 64 元素块，host 用整数 K/S；需另核 K 能否整除 S、每 split 的尾部与 scale 的分组。 [固定热循环](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/reference-kernels/nvidia/blackwell-geforce/cuda/nvfp4_splitk_gemv/gemm_v3_splitk_sm120.cu#L70-L136) [实际 launch 参数](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/reference-kernels/nvidia/blackwell-geforce/cuda/nvfp4_splitk_gemv/gemm_v3_splitk_sm120.cu#L209-L225)

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/nvfp4-split-k-gemv-pitfalls.md?plain=1#L41-L53)

<a id="nvfp4-split-k-gemv-pitfalls-sf"></a>

## 同一 packed B 在哪种 scale 布局下会算错？

权重的两个 4-bit 值和 scale factor 的物理布局分开处理，已按 CUTLASS-swizzled 布局传 SF_B 的版本不能再套旧转换。核 scale、A/B 排列、alpha 和最终 BF16 D；只确认 packed B 一致不等于反量化或 prompt 输出相同。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/nvfp4-split-k-gemv-pitfalls.md?plain=1#L54-L66)

<a id="nvfp4-split-k-gemv-pitfalls-workspace"></a>

## 两个 kernel 的 partial workspace 如何定容量和生命周期？

每 split 每个输出 N 写一个 FP32，S=4、N=5120 给 81,920 B（80 KiB）。保留同一 graph capture/replay 的 workspace 存活期和传入指针；热路径重新申请会把 allocator/同步或 pointer 变化带入验收。旧实现的 alpha、BF16 写回及第二次 launch 各另核。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/nvfp4-split-k-gemv-pitfalls.md?plain=1#L67-L79)

<a id="nvfp4-split-k-gemv-pitfalls-wrapper"></a>

## 为何保留 C1 的旧调用路径？

C1 保持库的原入口时可保持图结构与旧 prompt 行为，给所有 shape 再套一个 custom op 会改变编译/graph 边界，即使里面仍调 CUTLASS。实测备选要同当前 b12x 后端比，而不是只比较早 fallback。强制 tactic 应按真实运行态 M、N、K、安全桶及回退分支核，不能由一个短 M 的结果全局覆盖。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/nvfp4-split-k-gemv-pitfalls.md?plain=1#L80-L93)

<a id="nvfp4-split-k-gemv-pitfalls-split-vs-stream"></a>

## Split-K 和 Stream-K 如何辨别？

Split-K 固定将同一输出 tile 的 K 维拆为 S 份并合并 partial；Stream-K 按全局工作索引分配 K 工作与 tile 的交接。这里的两次 launch、workspace/S 维度与索引属于前一种。改变 S 会同时改变 CTA 数与额外流量。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/nvfp4-split-k-gemv-pitfalls.md?plain=1#L94-L117)

<a id="sm120-nvfp4-decode-gemm-production-pitfalls-grid"></a>

## C2 的切分分母能带给 C1 吗？

M=1、N=17408、TILE_N=32 的 C1 已有 544 个 CTA，S=4 会增到 2176 个并额外写 FP32 partial/reduce。C2 的 N=5120 只有 160 个 CTA，在原 110-SM 实机相当于 1.45 CTA/SM，S=4 后 640（5.82/SM）。对 N≤8192 且符合 K/S 对齐的候选再比较；M>1、prefill 与大 N 仍走各自的原路径。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-nvfp4-decode-gemm-production-pitfalls.md?plain=1#L1-L27)

<a id="sm120-nvfp4-decode-gemm-production-pitfalls-window"></a>

## 判断 decode 的基线该取哪次运行？

原档 C2 cold-cache 73.8→35.8 µs、GPU CUDA Graph 41.9→26.8 µs 分属不同窗。TP=2 task_27 的配对 E2E 为 16.1652→15.8394 ms/token（−2.02%），task_32 为 16.720385→15.866395（−5.107%）；TP=1 同参数 27.773214→27.476403（−1.069%，该批噪声较大）。TP=1 C2 warm 的 95.872→31.840 µs 与 exact/cosine=1.0 只代表这个算子窗。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-nvfp4-decode-gemm-production-pitfalls.md?plain=1#L28-L42)

<a id="sm120-nvfp4-decode-gemm-production-pitfalls-scales"></a>

## 什么时候再转换 SF_B 是重复变换？

权重的两个 4-bit 值和 scale factor 的物理布局分开处理，已按 CUTLASS-swizzled 布局传 SF_B 的版本不能再套旧转换。核 scale、A/B 排列、alpha 和最终 BF16 D；只确认 packed B 一致不等于反量化或 prompt 输出相同。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-nvfp4-decode-gemm-production-pitfalls.md?plain=1#L43-L57)

<a id="sm120-nvfp4-decode-gemm-production-pitfalls-tactic"></a>

## custom op 和固定 tactic 怎样影响真实图？

C1 保持库的原入口时可保持图结构与旧 prompt 行为，给所有 shape 再套一个 custom op 会改变编译/graph 边界，即使里面仍调 CUTLASS。实测备选要同当前 b12x 后端比，而不是只比较早 fallback。强制 tactic 应按真实运行态 M、N、K、安全桶及回退分支核，不能由一个短 M 的结果全局覆盖。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-nvfp4-decode-gemm-production-pitfalls.md?plain=1#L58-L100)

<a id="sm120-nvfp4-decode-gemm-production-pitfalls-residency"></a>

## 供数受限时，缩 CTA_N 和加预取为什么可能方向相反？

原 cold 权重流式 gate/up 窗把 CTA_N=128/64/32 依次配到约 2/5/10 block/SM 和作者列的 DRAM 占比 54.57/72.99/89.51%。预取更深若扩大 shared 可降低驻留；M=1..16、N=16384、K=5120 的另一已有后端接近 DRAM 上限，增加本地流水或调 tactic 未必缩短全 token。当数值和 wall 都受实验边界控制时，冷结果留给冷窗，仍需同次 served graph。 对 scalar scale-factor LDS 冲突，先查真实 lane 与 bank，再改地址；冲突比例单独变化不说明整核变快。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-nvfp4-decode-gemm-production-pitfalls.md?plain=1#L101-L145)

<a id="sm120-nvfp4-decode-gemm-production-pitfalls-acceptance"></a>

## cold-cache 的 NCU 结果何时仍不足以投产？

同一 shape 保留图内实际后端、模型输出、prompt、cache、TP/rank 以及 paired 顺序；单算子冷-cache 速度只作用于该实验，不证明端到端回归不存在。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-nvfp4-decode-gemm-production-pitfalls.md?plain=1#L146-L169)

<a id="sm120-nvfp4-decode-gemm-production-lessons-taxonomy"></a>

## 大 N gate/up、C1、小并行 C2 如何先分型？

M=1、N=17408、TILE_N=32 的 C1 已有 544 个 CTA，S=4 会增到 2176 个并额外写 FP32 partial/reduce。C2 的 N=5120 只有 160 个 CTA，在原 110-SM 实机相当于 1.45 CTA/SM，S=4 后 640（5.82/SM）。对 N≤8192 且符合 K/S 对齐的候选再比较；M>1、prefill 与大 N 仍走各自的原路径。 原 gate/up 还含 M=1..8、N=34816、K=5120；按列读取它自己的条件。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-decode-gemm-production-lessons.md?plain=1#L1-L25)

<a id="sm120-nvfp4-decode-gemm-production-lessons-align"></a>

## dispatch 应按实际哪个 K 长度校准？

令 K=8704，则 S=2 时 Ksplit=4352=34×128，S=4 时 2176=17×128，两者都对齐。旧文称 S=2 因 4352 不能被 128 整除而跳过，与算术冲突；这不证明 S=2 实际跑通，跳过的其他原因也未取得。固定 CUDA 核沿 K_CHUNK×2 前进并取第二个 64 元素块，host 用整数 K/S；需另核 K 能否整除 S、每 split 的尾部与 scale 的分组。 [固定热循环](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/reference-kernels/nvidia/blackwell-geforce/cuda/nvfp4_splitk_gemv/gemm_v3_splitk_sm120.cu#L70-L136) [实际 launch 参数](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/reference-kernels/nvidia/blackwell-geforce/cuda/nvfp4_splitk_gemv/gemm_v3_splitk_sm120.cu#L209-L225)

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-decode-gemm-production-lessons.md?plain=1#L26-L51)

<a id="sm120-nvfp4-decode-gemm-production-lessons-graph"></a>

## 生产方法为何保留相同运行顺序和二步输出？

每 split 每个输出 N 写一个 FP32，S=4、N=5120 给 81,920 B（80 KiB）。保留同一 graph capture/replay 的 workspace 存活期和传入指针；热路径重新申请会把 allocator/同步或 pointer 变化带入验收。旧实现的 alpha、BF16 写回及第二次 launch 各另核。 原档 C2 cold-cache 73.8→35.8 µs、GPU CUDA Graph 41.9→26.8 µs 分属不同窗。TP=2 task_27 的配对 E2E 为 16.1652→15.8394 ms/token（−2.02%），task_32 为 16.720385→15.866395（−5.107%）；TP=1 同参数 27.773214→27.476403（−1.069%，该批噪声较大）。TP=1 C2 warm 的 95.872→31.840 µs 与 exact/cosine=1.0 只代表这个算子窗。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-decode-gemm-production-lessons.md?plain=1#L52-L73)

<a id="sm120-nvfp4-decode-gemm-production-lessons-tma"></a>

## CTA 级 TMA 的同工况比较怎么读？

另一个 CTA 级 3D TMA 源将每 split 的多次小 B 请求整合到 K block，保留 S=8/tile_n=8 的计算并行。作者在同轮 C2 CUDA Graph 报约 43.8 µs/call，对 b12x 约 50.3 µs/call（约 1.15×）；C2 只占 token 一部分，不能据此给全部 served TPOT 加 15%。 [CTA 分派和 TMA 参数](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/reference-kernels/nvidia/blackwell-geforce/cuda/nvfp4_splitk_gemv/gemm_v3_splitk_cta3d_tma_sm120_shape_m1_n5120_k17408.cu#L1503-L1544)

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-decode-gemm-production-lessons.md?plain=1#L74-L92)

<a id="sm120-nvfp4-decode-gemm-production-lessons-roof"></a>

## 哪些源配置更改了真实的驻留与 DRAM 上限？

原 cold 权重流式 gate/up 窗把 CTA_N=128/64/32 依次配到约 2/5/10 block/SM 和作者列的 DRAM 占比 54.57/72.99/89.51%。预取更深若扩大 shared 可降低驻留；M=1..16、N=16384、K=5120 的另一已有后端接近 DRAM 上限，增加本地流水或调 tactic 未必缩短全 token。当数值和 wall 都受实验边界控制时，冷结果留给冷窗，仍需同次 served graph。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-decode-gemm-production-lessons.md?plain=1#L93-L134)

<a id="sm120-nvfp4-decode-gemm-production-lessons-serve"></a>

## prefill、decode 与融合能用同一速度目标吗？

C1 保持库的原入口时可保持图结构与旧 prompt 行为，给所有 shape 再套一个 custom op 会改变编译/graph 边界，即使里面仍调 CUTLASS。实测备选要同当前 b12x 后端比，而不是只比较早 fallback。强制 tactic 应按真实运行态 M、N、K、安全桶及回退分支核，不能由一个短 M 的结果全局覆盖。 对阶段融合还需相同的前/后处理数据、量化格式与终态，原参考 kernel 的路径仅定位实现。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-decode-gemm-production-lessons.md?plain=1#L135-L173)

<a id="sm120-nvfp4-split-k-gemv-bf16-optimization-formula"></a>

## 应用 split-K 前，普通 grid 是否已经填满？

M=1、N=17408、TILE_N=32 的 C1 已有 544 个 CTA，S=4 会增到 2176 个并额外写 FP32 partial/reduce。C2 的 N=5120 只有 160 个 CTA，在原 110-SM 实机相当于 1.45 CTA/SM，S=4 后 640（5.82/SM）。对 N≤8192 且符合 K/S 对齐的候选再比较；M>1、prefill 与大 N 仍走各自的原路径。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-split-k-gemv-bf16-optimization.md?plain=1#L1-L45)

<a id="sm120-nvfp4-split-k-gemv-bf16-optimization-workspace"></a>

## 固定原实现的线程数和 partial 字节怎样读？

每 split 每个输出 N 写一个 FP32，S=4、N=5120 给 81,920 B（80 KiB）。保留同一 graph capture/replay 的 workspace 存活期和传入指针；热路径重新申请会把 allocator/同步或 pointer 变化带入验收。旧实现的 alpha、BF16 写回及第二次 launch 各另核。 TILE_N=32、每输出列 4 个线程时是 128 threads/CTA，还有依 K_split 和 TILE_N 的动态 shared。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-split-k-gemv-bf16-optimization.md?plain=1#L46-L63)

<a id="sm120-nvfp4-split-k-gemv-bf16-optimization-epochs"></a>

## S=2 的文字判断和正常 C1/C2 入口是否一致？

令 K=8704，则 S=2 时 Ksplit=4352=34×128，S=4 时 2176=17×128，两者都对齐。旧文称 S=2 因 4352 不能被 128 整除而跳过，与算术冲突；这不证明 S=2 实际跑通，跳过的其他原因也未取得。固定 CUDA 核沿 K_CHUNK×2 前进并取第二个 64 元素块，host 用整数 K/S；需另核 K 能否整除 S、每 split 的尾部与 scale 的分组。 [固定热循环](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/reference-kernels/nvidia/blackwell-geforce/cuda/nvfp4_splitk_gemv/gemm_v3_splitk_sm120.cu#L70-L136) [实际 launch 参数](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/reference-kernels/nvidia/blackwell-geforce/cuda/nvfp4_splitk_gemv/gemm_v3_splitk_sm120.cu#L209-L225) C1 保持库的原入口时可保持图结构与旧 prompt 行为，给所有 shape 再套一个 custom op 会改变编译/graph 边界，即使里面仍调 CUTLASS。实测备选要同当前 b12x 后端比，而不是只比较早 fallback。强制 tactic 应按真实运行态 M、N、K、安全桶及回退分支核，不能由一个短 M 的结果全局覆盖。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-split-k-gemv-bf16-optimization.md?plain=1#L64-L102)

<a id="sm120-nvfp4-split-k-gemv-bf16-optimization-numbers"></a>

## 四个旧对照如何区分？

原档 C2 cold-cache 73.8→35.8 µs、GPU CUDA Graph 41.9→26.8 µs 分属不同窗。TP=2 task_27 的配对 E2E 为 16.1652→15.8394 ms/token（−2.02%），task_32 为 16.720385→15.866395（−5.107%）；TP=1 同参数 27.773214→27.476403（−1.069%，该批噪声较大）。TP=1 C2 warm 的 95.872→31.840 µs 与 exact/cosine=1.0 只代表这个算子窗。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-split-k-gemv-bf16-optimization.md?plain=1#L103-L114)

<a id="sm120-nvfp4-split-k-gemv-bf16-optimization-future"></a>

## 为什么还需当前二进制的 ncu 与服务报告？

另一个 CTA 级 3D TMA 源将每 split 的多次小 B 请求整合到 K block，保留 S=8/tile_n=8 的计算并行。作者在同轮 C2 CUDA Graph 报约 43.8 µs/call，对 b12x 约 50.3 µs/call（约 1.15×）；C2 只占 token 一部分，不能据此给全部 served TPOT 加 15%。 [CTA 分派和 TMA 参数](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/reference-kernels/nvidia/blackwell-geforce/cuda/nvfp4_splitk_gemv/gemm_v3_splitk_cta3d_tma_sm120_shape_m1_n5120_k17408.cu#L1503-L1544) 原 cold 权重流式 gate/up 窗把 CTA_N=128/64/32 依次配到约 2/5/10 block/SM 和作者列的 DRAM 占比 54.57/72.99/89.51%。预取更深若扩大 shared 可降低驻留；M=1..16、N=16384、K=5120 的另一已有后端接近 DRAM 上限，增加本地流水或调 tactic 未必缩短全 token。当数值和 wall 都受实验边界控制时，冷结果留给冷窗，仍需同次 served graph。 后续分批比较应保留原 stride、scale 与 workspace，判词属于当时的版本。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-nvfp4-split-k-gemv-bf16-optimization.md?plain=1#L115-L154)

<a id="rmsnorm-pdl-study-contract"></a>

## whole-A PDL 和 tile-level fusion 的合同相同吗？

PDL 可以提前让消费者 kernel 开始执行。读真实 FP4 payload 和 scale 前仍须等对应依赖满足，生产者还要按协议发布可见数据。原 whole-A 模式只在完整 A 和 scale 就绪后交给 C1，不能自动变成逐 tile 数据流。固定 CUDA/原实现的设备端 wait 以及 I/O 读写次序需要与宿主 launch 门禁配对。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-rmsnorm-mlp-pdl-fusion-report.md?plain=1#L1-L43)

<a id="rmsnorm-pdl-study-ttft"></a>

## 组件占优何时仍会让 TTFT 回退？

对原 SM120 residual add→RMSNorm→NVFP4 量化→MLP C1，先核 prompt 和语义，再核同一生产 CUDA Graph 的 paired TTFT/TPOT。no-PDL fused quant 的约 0.3 ms 差值变号；whole-A 组件在较小 M 的约 10–12 µs 优势和大 M 约 1.5 µs 不能抵消实际 TTFT 约 260.5→262.7 ms。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-rmsnorm-mlp-pdl-fusion-report.md?plain=1#L44-L66)

<a id="rmsnorm-pdl-study-row"></a>

## 等待缓存能消掉所有行分块开销吗？

行分块使 producer/consumer 可在不同 chunk 工作，但增添 flags、每块检查与驻留中的等待者。作者小/中/大三窗分别回退约 23/11/121 µs。对 C1 缓存已就绪 chunk，将约 +9.4 µs 的差降为约 +8.2 µs，回收约 1.1–1.2 µs/层后仍慢，不能将瓶颈全归为重复 acquire。需分清 operator regression 和服务指标是否测过。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-rmsnorm-mlp-pdl-fusion-report.md?plain=1#L67-L96)

<a id="rmsnorm-pdl-study-future"></a>

## 这份旧报告哪些仅属未来方向？

组件负向时原项目没有为该分支继续报 served 通过。更细调度、下一版本的硬件/库能力与跨算子数据布局仍是候选；收录只保留已测窗与实际输入合同。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/ref-docs/cuda/sm120-rmsnorm-mlp-pdl-fusion-report.md?plain=1#L97-L129)

<a id="rmsnorm-pdl-choices-order"></a>

## 早发起的 C1 能否立即消费全部 A？

PDL 可以提前让消费者 kernel 开始执行。读真实 FP4 payload 和 scale 前仍须等对应依赖满足，生产者还要按协议发布可见数据。原 whole-A 模式只在完整 A 和 scale 就绪后交给 C1，不能自动变成逐 tile 数据流。固定 CUDA/原实现的设备端 wait 以及 I/O 读写次序需要与宿主 launch 门禁配对。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-rmsnorm-mlp-pdl-pitfalls.md?plain=1#L1-L40)

<a id="rmsnorm-pdl-choices-go"></a>

## 哪些结果可以送入下一层 served 验收？

对原 SM120 residual add→RMSNorm→NVFP4 量化→MLP C1，先核 prompt 和语义，再核同一生产 CUDA Graph 的 paired TTFT/TPOT。no-PDL fused quant 的约 0.3 ms 差值变号；whole-A 组件在较小 M 的约 10–12 µs 优势和大 M 约 1.5 µs 不能抵消实际 TTFT 约 260.5→262.7 ms。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-rmsnorm-mlp-pdl-pitfalls.md?plain=1#L41-L69)

<a id="rmsnorm-pdl-choices-chunks"></a>

## 更小 chunk 有时为什么反而更慢？

行分块使 producer/consumer 可在不同 chunk 工作，但增添 flags、每块检查与驻留中的等待者。作者小/中/大三窗分别回退约 23/11/121 µs。对 C1 缓存已就绪 chunk，将约 +9.4 µs 的差降为约 +8.2 µs，回收约 1.1–1.2 µs/层后仍慢，不能将瓶颈全归为重复 acquire。需分清 operator regression 和服务指标是否测过。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-rmsnorm-mlp-pdl-pitfalls.md?plain=1#L70-L97)

<a id="rmsnorm-pdl-choices-noise"></a>

## 多次换序后 TTFT 的符号相反时应怎样记录？

原配置的 sign-flipping 差值只说明趋势待确认。同一镜像/卡/负载、交错 A/B 顺序、warmup、图捕获及数值合同应一起重放；不能仅保留有利的子窗口。

[原作者范围及固定原文](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-geforce/pitfalls/cuda/sm120-rmsnorm-mlp-pdl-pitfalls.md?plain=1#L98-L119)
