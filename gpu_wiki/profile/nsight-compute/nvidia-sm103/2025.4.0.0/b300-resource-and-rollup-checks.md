# B300 · 资源约束、硬件实例间的分布与计时窗口

同一份 NCU 报告可同时包含设备能力、kernel 配置、理论资源模型、采到的计数和多实例结果。先决定比较哪一项，再选单位和分母。以下把值完全相同的配置合并，独立实测仍保留其报告身份。

<a id="identities"></a>

### 怎样逆查每个工况

G 是 gemm-profile-hot，C1–C3 是各独立 campaign 的 ncu 子目录。短名最后的数字是该目录的原报告前缀，cal 是 TMA 流读校准。点击短名可回本次 launch 的读数与工况。原包文件、SHA、grid/block 和采集模式另有 [报告清单](b300-report-provenance.md)。

<a id="resources"></a>

### 报告的 53 个寄存器怎样对应 56 个已分配寄存器

registers_per_thread 与 allocated 不是同一列；分配给 warp/CTA 的资源有粒度。六个 persistent BF16 工况均是 53 / 56 registers/thread，动态 shared 229,632 B/block，加 driver 预留后分配 230,656 B/block。此条件相同但两种 tile 用时不同，不能用寄存器数独自解释差异。以下九组按完整资源元组逐件验证。

| 原报告（同一组字段全部相同才并行） | 请求/分配寄存器每线程 | 动态 / 静态 / driver 预留 B/block | 实际分配 B/block |
|---|---|---|---|
| <a id="alloc-1"></a>[C1-01](b300-async-copy.md#campaign-1-ncu-01-tma-s2-bif16)、[C1-02](b300-async-copy.md#campaign-1-ncu-02-tma-s4-bif32)、[C1-05](b300-async-copy.md#campaign-1-ncu-05-tma-s8-bif64)、[C2-01](b300-async-copy.md#campaign-2-ncu-01-tma-s2-bif16)、[C2-02](b300-async-copy.md#campaign-2-ncu-02-tma-s4-bif32)、[C2-05](b300-async-copy.md#campaign-2-ncu-05-tma-s8-bif64)、[C3-01](b300-async-copy.md#campaign-3-ncu-01-tma-s2-bif16)、[C3-02](b300-async-copy.md#campaign-3-ncu-02-tma-s4-bif32)、[C3-05](b300-async-copy.md#campaign-3-ncu-05-tma-s8-bif64)、[G-cal](b300-bf16-gemm.md#gemm-profile-hot-calibration-tma-stream) | 16 / 16 | 116864 / 0 / 1024 | 117888 |
| <a id="alloc-2"></a>[C1-03](b300-async-copy.md#campaign-1-ncu-03-ldgsts-s4-bif32)、[C2-03](b300-async-copy.md#campaign-2-ncu-03-ldgsts-s4-bif32)、[C3-03](b300-async-copy.md#campaign-3-ncu-03-ldgsts-s4-bif32) | 23 / 24 | 116864 / 0 / 1024 | 117888 |
| <a id="alloc-3"></a>[G-02](b300-bf16-gemm.md#gemm-profile-hot-02-4096x4096x4096-heuristic-first-supported)、[G-05](b300-bf16-gemm.md#gemm-profile-hot-05-8192x8192x8192-heuristic-first-supported) | 255 / 256 | 205120 / 0 / 1024 | 206208 |
| <a id="alloc-4"></a>[G-08](b300-bf16-gemm.md#gemm-profile-hot-08-32768x512x4096-heuristic-first-supported) | 255 / 256 | 213288 / 0 / 1024 | 214400 |
| <a id="alloc-5"></a>[C1-04](b300-async-copy.md#campaign-1-ncu-04-ldgsts-s8-bif64)、[C2-04](b300-async-copy.md#campaign-2-ncu-04-ldgsts-s8-bif64)、[C3-04](b300-async-copy.md#campaign-3-ncu-04-ldgsts-s8-bif64) | 26 / 32 | 116864 / 0 / 1024 | 117888 |
| <a id="alloc-6"></a>[C1-00](b300-async-copy.md#campaign-1-ncu-00-ldgsts-s2-bif16)、[C2-00](b300-async-copy.md#campaign-2-ncu-00-ldgsts-s2-bif16)、[C3-00](b300-async-copy.md#campaign-3-ncu-00-ldgsts-s2-bif16) | 32 / 32 | 116864 / 0 / 1024 | 117888 |
| <a id="alloc-7"></a>[G-00](b300-bf16-gemm.md#gemm-profile-hot-00-4096x4096x4096-persistent-2cta)、[G-01](b300-bf16-gemm.md#gemm-profile-hot-01-4096x4096x4096-persistent-2cta-256x256)、[G-03](b300-bf16-gemm.md#gemm-profile-hot-03-8192x8192x8192-persistent-2cta)、[G-04](b300-bf16-gemm.md#gemm-profile-hot-04-8192x8192x8192-persistent-2cta-256x256)、[G-06](b300-bf16-gemm.md#gemm-profile-hot-06-32768x512x4096-persistent-2cta)、[G-07](b300-bf16-gemm.md#gemm-profile-hot-07-32768x512x4096-persistent-2cta-256x256) | 53 / 56 | 229632 / 0 / 1024 | 230656 |
| <a id="alloc-8"></a>[C1-01](b300-async-copy.md#campaign-1-ncu-01-umma-2sm-n256-d256)、[C2-01](b300-async-copy.md#campaign-2-ncu-01-umma-2sm-n256-d256)、[C3-01](b300-async-copy.md#campaign-3-ncu-01-umma-2sm-n256-d256) | 54 / 56 | 8192 / 128 / 1024 | 9344 |
| <a id="alloc-9"></a>[C1-00](b300-async-copy.md#campaign-1-ncu-00-umma-1sm-n256-d256)、[C2-00](b300-async-copy.md#campaign-2-ncu-00-umma-1sm-n256-d256)、[C3-00](b300-async-copy.md#campaign-3-ncu-00-umma-1sm-n256-d256) | 56 / 56 | 12288 / 128 / 1024 | 13440 |

<a id="limits"></a>

### 哪些资源先限制 block 驻留，怎样与实际活跃 warp 区分

同一 launch 对 barrier、block 上限、寄存器、shared、warp 容量各算一个允许驻留的 block 数，取最小值定位理论限制。其后两列为理论每 SM/SMSP 的 warp 和理论百分比，实际 achieved occupancy 仍需另外采键。单/双 SM 的 UMMA probe 有意只发 1 或 2 CTA；显示的 waves/SM 经 raw 四舍五入后可能接近零。

| 原报告（同一组字段全部相同才并行） | 各上限（barrier / blocks / regs / shared / warps） | waves/SM | 理论 warps/SM、warps/SMSP | 理论 % |
|---|---|---|---|---|
| <a id="limit-1"></a>[G-00](b300-bf16-gemm.md#gemm-profile-hot-00-4096x4096x4096-persistent-2cta)、[G-01](b300-bf16-gemm.md#gemm-profile-hot-01-4096x4096x4096-persistent-2cta-256x256)、[G-03](b300-bf16-gemm.md#gemm-profile-hot-03-8192x8192x8192-persistent-2cta)、[G-04](b300-bf16-gemm.md#gemm-profile-hot-04-8192x8192x8192-persistent-2cta-256x256)、[G-06](b300-bf16-gemm.md#gemm-profile-hot-06-32768x512x4096-persistent-2cta)、[G-07](b300-bf16-gemm.md#gemm-profile-hot-07-32768x512x4096-persistent-2cta-256x256) | 21 / 32 / 6 / 1 / 10 | 1 | 6 / 1.5 | 9.38 |
| <a id="limit-2"></a>[G-05](b300-bf16-gemm.md#gemm-profile-hot-05-8192x8192x8192-heuristic-first-supported) | 32 / 32 / 1 / 1 / 8 | 13.84 | 8 / 2 | 12.5 |
| <a id="limit-3"></a>[G-02](b300-bf16-gemm.md#gemm-profile-hot-02-4096x4096x4096-heuristic-first-supported)、[G-08](b300-bf16-gemm.md#gemm-profile-hot-08-32768x512x4096-heuristic-first-supported) | 32 / 32 / 1 / 1 / 8 | 3.46 | 8 / 2 | 12.5 |
| <a id="limit-4"></a>[C1-00](b300-async-copy.md#campaign-1-ncu-00-ldgsts-s2-bif16)、[C1-04](b300-async-copy.md#campaign-1-ncu-04-ldgsts-s8-bif64)、[C2-00](b300-async-copy.md#campaign-2-ncu-00-ldgsts-s2-bif16)、[C2-04](b300-async-copy.md#campaign-2-ncu-04-ldgsts-s8-bif64)、[C3-00](b300-async-copy.md#campaign-3-ncu-00-ldgsts-s2-bif16)、[C3-04](b300-async-copy.md#campaign-3-ncu-04-ldgsts-s8-bif64) | 32 / 32 / 16 / 1 / 16 | 1 | 4 / 1 | 6.25 |
| <a id="limit-5"></a>[C1-03](b300-async-copy.md#campaign-1-ncu-03-ldgsts-s4-bif32)、[C2-03](b300-async-copy.md#campaign-2-ncu-03-ldgsts-s4-bif32)、[C3-03](b300-async-copy.md#campaign-3-ncu-03-ldgsts-s4-bif32) | 32 / 32 / 21 / 1 / 16 | 1 | 4 / 1 | 6.25 |
| <a id="limit-6"></a>[C1-01](b300-async-copy.md#campaign-1-ncu-01-tma-s2-bif16)、[C1-02](b300-async-copy.md#campaign-1-ncu-02-tma-s4-bif32)、[C1-05](b300-async-copy.md#campaign-1-ncu-05-tma-s8-bif64)、[C2-01](b300-async-copy.md#campaign-2-ncu-01-tma-s2-bif16)、[C2-02](b300-async-copy.md#campaign-2-ncu-02-tma-s4-bif32)、[C2-05](b300-async-copy.md#campaign-2-ncu-05-tma-s8-bif64)、[C3-01](b300-async-copy.md#campaign-3-ncu-01-tma-s2-bif16)、[C3-02](b300-async-copy.md#campaign-3-ncu-02-tma-s4-bif32)、[C3-05](b300-async-copy.md#campaign-3-ncu-05-tma-s8-bif64)、[G-cal](b300-bf16-gemm.md#gemm-profile-hot-calibration-tma-stream) | 32 / 32 / 32 / 1 / 16 | 1 | 4 / 1 | 6.25 |
| <a id="limit-7"></a>[C1-00](b300-async-copy.md#campaign-1-ncu-00-umma-1sm-n256-d256)、[C2-00](b300-async-copy.md#campaign-2-ncu-00-umma-1sm-n256-d256)、[C3-00](b300-async-copy.md#campaign-3-ncu-00-umma-1sm-n256-d256) | 32 / 32 / 9 / 10 / 16 | 0 | 36 / 9 | 56.25 |
| <a id="limit-8"></a>[C1-01](b300-async-copy.md#campaign-1-ncu-01-umma-2sm-n256-d256)、[C2-01](b300-async-copy.md#campaign-2-ncu-01-umma-2sm-n256-d256)、[C3-01](b300-async-copy.md#campaign-3-ncu-01-umma-2sm-n256-d256) | 32 / 32 / 9 / 14 / 16 | 0 | 36 / 9 | 56.25 |

<a id="dimensions"></a>

### 原始 grid、block 和 cluster 字段分别以什么为单位

grid 各分量数 CTA，block 各分量数线程，cluster 各分量数 CTA。原字段 0/0/0 不能直接当成每簇零个正在运行的 CTA。cluster_max_active 和 max_potential_size 是这次启动的资源模型值，cluster 与全 GPU 的百分比分母也不同。

| 原报告（同一组字段全部相同才并行） | grid | block | cluster 原分量 | 最大 active / 潜在规模 | cluster 全 GPU / cluster % |
|---|---|---|---|---|---|
| <a id="geom-1"></a>[C1-00](b300-async-copy.md#campaign-1-ncu-00-umma-1sm-n256-d256)、[C2-00](b300-async-copy.md#campaign-2-ncu-00-umma-1sm-n256-d256)、[C3-00](b300-async-copy.md#campaign-3-ncu-00-umma-1sm-n256-d256) | 1×1×1 | 128×1×1 | 0×0×0 | 0 / 8 | 0 / 0 |
| <a id="geom-2"></a>[C1-00](b300-async-copy.md#campaign-1-ncu-00-ldgsts-s2-bif16)、[C1-01](b300-async-copy.md#campaign-1-ncu-01-tma-s2-bif16)、[C1-02](b300-async-copy.md#campaign-1-ncu-02-tma-s4-bif32)、[C1-03](b300-async-copy.md#campaign-1-ncu-03-ldgsts-s4-bif32)、[C1-04](b300-async-copy.md#campaign-1-ncu-04-ldgsts-s8-bif64)、[C1-05](b300-async-copy.md#campaign-1-ncu-05-tma-s8-bif64)、[C2-00](b300-async-copy.md#campaign-2-ncu-00-ldgsts-s2-bif16)、[C2-01](b300-async-copy.md#campaign-2-ncu-01-tma-s2-bif16)、[C2-02](b300-async-copy.md#campaign-2-ncu-02-tma-s4-bif32)、[C2-03](b300-async-copy.md#campaign-2-ncu-03-ldgsts-s4-bif32)、[C2-04](b300-async-copy.md#campaign-2-ncu-04-ldgsts-s8-bif64)、[C2-05](b300-async-copy.md#campaign-2-ncu-05-tma-s8-bif64)、[C3-00](b300-async-copy.md#campaign-3-ncu-00-ldgsts-s2-bif16)、[C3-01](b300-async-copy.md#campaign-3-ncu-01-tma-s2-bif16)、[C3-02](b300-async-copy.md#campaign-3-ncu-02-tma-s4-bif32)、[C3-03](b300-async-copy.md#campaign-3-ncu-03-ldgsts-s4-bif32)、[C3-04](b300-async-copy.md#campaign-3-ncu-04-ldgsts-s8-bif64)、[C3-05](b300-async-copy.md#campaign-3-ncu-05-tma-s8-bif64)、[G-cal](b300-bf16-gemm.md#gemm-profile-hot-calibration-tma-stream) | 148×1×1 | 128×1×1 | 0×0×0 | 0 / 8 | 0 / 0 |
| <a id="geom-3"></a>[C1-01](b300-async-copy.md#campaign-1-ncu-01-umma-2sm-n256-d256)、[C2-01](b300-async-copy.md#campaign-2-ncu-01-umma-2sm-n256-d256)、[C3-01](b300-async-copy.md#campaign-3-ncu-01-umma-2sm-n256-d256) | 2×1×1 | 128×1×1 | 2×1×1 | 74 / 8 | 1.76 / 3.12 |
| <a id="geom-4"></a>[G-00](b300-bf16-gemm.md#gemm-profile-hot-00-4096x4096x4096-persistent-2cta)、[G-01](b300-bf16-gemm.md#gemm-profile-hot-01-4096x4096x4096-persistent-2cta-256x256)、[G-03](b300-bf16-gemm.md#gemm-profile-hot-03-8192x8192x8192-persistent-2cta)、[G-04](b300-bf16-gemm.md#gemm-profile-hot-04-8192x8192x8192-persistent-2cta-256x256)、[G-06](b300-bf16-gemm.md#gemm-profile-hot-06-32768x512x4096-persistent-2cta)、[G-07](b300-bf16-gemm.md#gemm-profile-hot-07-32768x512x4096-persistent-2cta-256x256) | 2×1×74 | 192×1×1 | 2×1×1 | 74 / 16 | 0.29 / 3.12 |
| <a id="geom-5"></a>[G-05](b300-bf16-gemm.md#gemm-profile-hot-05-8192x8192x8192-heuristic-first-supported) | 2048×1×1 | 256×1×1 | 2×1×1 | 74 / 16 | 0.39 / 3.12 |
| <a id="geom-6"></a>[G-02](b300-bf16-gemm.md#gemm-profile-hot-02-4096x4096x4096-heuristic-first-supported)、[G-08](b300-bf16-gemm.md#gemm-profile-hot-08-32768x512x4096-heuristic-first-supported) | 512×1×1 | 256×1×1 | 4×1×1 | 33 / 16 | 0.35 / 2.79 |

<a id="traffic"></a>

### 如何复算各个 copy campaign 的物理速率

每格依次是同一 action 的 **(DRAM 读 B + 写 B) / GPU ns**。例如 C1 的 LDGSTS S2 / 16 KiB，可直接把两项字节相加再除最后一项。不要用某一轮 NCU 字节除另外一次 event 窗的时长。

| stages / 在途 KiB / 方法 | C1 | C2 | C3 |
|---|---|---|---|
| 2 / 16 / ldgsts | <a id="traffic-c1-00"></a>17,226,318,080 + 5,102,848 / 5,534,048 | <a id="traffic-c2-00"></a>17,227,313,152 + 5,296,128 / 5,531,744 | <a id="traffic-c3-00"></a>17,226,469,632 + 5,347,072 / 5,529,024 |
| 2 / 16 / tma | <a id="traffic-c1-01"></a>17,226,060,032 + 5,372,672 / 5,695,040 | <a id="traffic-c2-01"></a>17,227,451,136 + 5,337,600 / 5,693,792 | <a id="traffic-c3-01"></a>17,226,168,832 + 5,159,936 / 5,688,960 |
| 4 / 32 / ldgsts | <a id="traffic-c1-03"></a>17,226,031,872 + 5,133,824 / 3,359,680 | <a id="traffic-c2-03"></a>17,226,151,680 + 5,175,296 / 3,369,664 | <a id="traffic-c3-03"></a>17,226,024,192 + 5,261,312 / 3,372,928 |
| 4 / 32 / tma | <a id="traffic-c1-02"></a>17,226,200,064 + 5,270,784 / 3,688,288 | <a id="traffic-c2-02"></a>17,226,046,464 + 5,128,192 / 3,688,992 | <a id="traffic-c3-02"></a>17,226,027,264 + 5,314,048 / 3,689,696 |
| 8 / 64 / ldgsts | <a id="traffic-c1-04"></a>17,227,116,288 + 5,175,552 / 2,573,280 | <a id="traffic-c2-04"></a>17,226,024,960 + 5,131,776 / 2,572,608 | <a id="traffic-c3-04"></a>17,226,169,856 + 5,331,456 / 2,576,160 |
| 8 / 64 / tma | <a id="traffic-c1-05"></a>17,226,094,336 + 5,213,440 / 3,594,720 | <a id="traffic-c2-05"></a>17,227,416,832 + 5,303,552 / 3,591,072 | <a id="traffic-c3-05"></a>17,227,416,576 + 5,345,792 / 3,591,328 |

<a id="clock"></a>

### 为何 298 GHz 的 sum 不能当作这块 GPU 的芯片时钟

Moral 的 15 份时钟采集保留所有 SM 实例的 min/avg/max/sum；把 Hz 除 10⁹ 得 GHz。单个 SM 的时钟可在约 2 GHz，而各 SM 速率相加的 sum 可达数百 GHz。选择平均 SM 时钟换算模型时，还要核时钟来自所用负载。另一方面，对同时给四个 gpu__time_duration rollup 的 15 份报告，min/avg/max/sum 在各自报告内完全相等；那是同一次采集，不是四次重复。

| 原 action | 最低 GHz | 平均 GHz | 最高 GHz | 各实例相加 GHz |
|---|---|---|---|---|
| <a id="clock-c1-00"></a>[C1-00](b300-async-copy.md#campaign-1-ncu-00-umma-1sm-n256-d256) | 1.920013 | 2.019173 | 2.032489 | 298.837558 |
| <a id="clock-c1-01"></a>[C1-01](b300-async-copy.md#campaign-1-ncu-01-umma-2sm-n256-d256) | 1.919895 | 2.018997 | 2.032491 | 298.811540 |
| <a id="clock-c2-00"></a>[C2-00](b300-async-copy.md#campaign-2-ncu-00-umma-1sm-n256-d256) | 1.916086 | 2.018117 | 2.030400 | 298.681354 |
| <a id="clock-c2-01"></a>[C2-01](b300-async-copy.md#campaign-2-ncu-01-umma-2sm-n256-d256) | 1.915785 | 2.018081 | 2.030378 | 298.676015 |
| <a id="clock-c3-00"></a>[C3-00](b300-async-copy.md#campaign-3-ncu-00-umma-1sm-n256-d256) | 1.919865 | 2.019221 | 2.032493 | 298.844640 |
| <a id="clock-c3-01"></a>[C3-01](b300-async-copy.md#campaign-3-ncu-01-umma-2sm-n256-d256) | 1.919751 | 2.019463 | 2.032490 | 298.880521 |
| <a id="clock-g-00"></a>[G-00](b300-bf16-gemm.md#gemm-profile-hot-00-4096x4096x4096-persistent-2cta) | 1.801871 | 1.822162 | 1.840898 | 269.680029 |
| <a id="clock-g-01"></a>[G-01](b300-bf16-gemm.md#gemm-profile-hot-01-4096x4096x4096-persistent-2cta-256x256) | 1.809238 | 1.830701 | 1.849849 | 270.943764 |
| <a id="clock-g-02"></a>[G-02](b300-bf16-gemm.md#gemm-profile-hot-02-4096x4096x4096-heuristic-first-supported) | 1.817070 | 1.835076 | 1.851593 | 271.591229 |
| <a id="clock-g-03"></a>[G-03](b300-bf16-gemm.md#gemm-profile-hot-03-8192x8192x8192-persistent-2cta) | 1.867608 | 1.877975 | 1.885567 | 277.940356 |
| <a id="clock-g-04"></a>[G-04](b300-bf16-gemm.md#gemm-profile-hot-04-8192x8192x8192-persistent-2cta-256x256) | 1.826174 | 1.836133 | 1.844432 | 271.747654 |
| <a id="clock-g-05"></a>[G-05](b300-bf16-gemm.md#gemm-profile-hot-05-8192x8192x8192-heuristic-first-supported) | 1.830592 | 1.842310 | 1.853547 | 272.661813 |
| <a id="clock-g-06"></a>[G-06](b300-bf16-gemm.md#gemm-profile-hot-06-32768x512x4096-persistent-2cta) | 1.891287 | 1.896799 | 1.903603 | 280.726309 |
| <a id="clock-g-07"></a>[G-07](b300-bf16-gemm.md#gemm-profile-hot-07-32768x512x4096-persistent-2cta-256x256) | 1.871765 | 1.880974 | 1.890362 | 278.384147 |
| <a id="clock-g-08"></a>[G-08](b300-bf16-gemm.md#gemm-profile-hot-08-32768x512x4096-heuristic-first-supported) | 1.844209 | 1.853457 | 1.863328 | 274.311686 |

<a id="distribution"></a>

### 读写总字节相似时，计量实例之间分布也均匀吗

min / avg / max 在原报告的硬件计量实例间聚合，而不是在多次 kernel 执行间取统计值。三项同单位 B；比较同一条路径的最大与平均值可发现偏斜，再结合源地址、步长和工作集判断。某份报告未采 TMA 时留空，不能补成零。

| 原 report | DRAM 读 min / avg / max（B） | DRAM 写 min / avg / max（B） | global TMA load min / avg / max（B） |
|---|---|---|---|
| <a id="distribution-c1-00"></a>[C1-00](b300-async-copy.md#campaign-1-ncu-00-ldgsts-s2-bif16) | 143558144 / 269161220 / 287119872 | 38912 / 79732 / 90624 | 未采 |
| <a id="distribution-c1-01"></a>[C1-01](b300-async-copy.md#campaign-1-ncu-01-tma-s2-bif16) | 143557120 / 269157188 / 287115008 | 45056 / 83948 / 96768 | 未采 |
| <a id="distribution-c1-02"></a>[C1-02](b300-async-copy.md#campaign-1-ncu-02-tma-s4-bif32) | 143557632 / 269159376 / 287117312 | 43264 / 82356 / 91136 | 未采 |
| <a id="distribution-c1-03"></a>[C1-03](b300-async-copy.md#campaign-1-ncu-03-ldgsts-s4-bif32) | 143556608 / 269156748 / 287114496 | 41984 / 80216 / 91904 | 未采 |
| <a id="distribution-c1-04"></a>[C1-04](b300-async-copy.md#campaign-1-ncu-04-ldgsts-s8-bif64) | 143565312 / 269173692 / 287139584 | 40448 / 80868 / 93440 | 未采 |
| <a id="distribution-c1-05"></a>[C1-05](b300-async-copy.md#campaign-1-ncu-05-tma-s8-bif64) | 143557120 / 269157724 / 287115008 | 41728 / 81460 / 94464 | 未采 |
| <a id="distribution-c2-00"></a>[C2-00](b300-async-copy.md#campaign-2-ncu-00-ldgsts-s2-bif16) | 143566336 / 269176768 / 287140096 | 39936 / 82752 / 94720 | 未采 |
| <a id="distribution-c2-01"></a>[C2-01](b300-async-copy.md#campaign-2-ncu-01-tma-s2-bif16) | 143567872 / 269178924 / 287141632 | 43776 / 83400 / 94208 | 未采 |
| <a id="distribution-c2-02"></a>[C2-02](b300-async-copy.md#campaign-2-ncu-02-tma-s4-bif32) | 143556608 / 269156976 / 287114752 | 39936 / 80128 / 90880 | 未采 |
| <a id="distribution-c2-03"></a>[C2-03](b300-async-copy.md#campaign-2-ncu-03-ldgsts-s4-bif32) | 143557120 / 269158620 / 287117056 | 43008 / 80864 / 93696 | 未采 |
| <a id="distribution-c2-04"></a>[C2-04](b300-async-copy.md#campaign-2-ncu-04-ldgsts-s8-bif64) | 143556608 / 269156640 / 287114496 | 39424 / 80184 / 94464 | 未采 |
| <a id="distribution-c2-05"></a>[C2-05](b300-async-copy.md#campaign-2-ncu-05-tma-s8-bif64) | 143567360 / 269178388 / 287141632 | 42752 / 82868 / 93952 | 未采 |
| <a id="distribution-c3-00"></a>[C3-00](b300-async-copy.md#campaign-3-ncu-00-ldgsts-s2-bif16) | 143558656 / 269163588 / 287124992 | 42496 / 83548 / 97024 | 未采 |
| <a id="distribution-c3-01"></a>[C3-01](b300-async-copy.md#campaign-3-ncu-01-tma-s2-bif16) | 143557120 / 269158888 / 287116800 | 39424 / 80624 / 93952 | 未采 |
| <a id="distribution-c3-02"></a>[C3-02](b300-async-copy.md#campaign-3-ncu-02-tma-s4-bif32) | 143556608 / 269156676 / 287114240 | 44032 / 83032 / 94208 | 未采 |
| <a id="distribution-c3-03"></a>[C3-03](b300-async-copy.md#campaign-3-ncu-03-ldgsts-s4-bif32) | 143556608 / 269156628 / 287114240 | 43264 / 82208 / 91904 | 未采 |
| <a id="distribution-c3-04"></a>[C3-04](b300-async-copy.md#campaign-3-ncu-04-ldgsts-s8-bif64) | 143557632 / 269158904 / 287118080 | 40704 / 83304 / 94720 | 未采 |
| <a id="distribution-c3-05"></a>[C3-05](b300-async-copy.md#campaign-3-ncu-05-tma-s8-bif64) | 143567872 / 269178384 / 287142656 | 42752 / 83528 / 95488 | 未采 |
| <a id="distribution-g-00"></a>[G-00](b300-bf16-gemm.md#gemm-profile-hot-00-4096x4096x4096-persistent-2cta) | 260864 / 680464 / 760064 | 445952 / 1053392 / 1149952 | 9437184 / 10882518.49 / 11010048 |
| <a id="distribution-g-01"></a>[G-01](b300-bf16-gemm.md#gemm-profile-hot-01-4096x4096x4096-persistent-2cta-256x256) | 358912 / 959600 / 1082880 | 448256 / 1060132 / 1165568 | 6291456 / 7255012.32 / 8388608 |
| <a id="distribution-g-02"></a>[G-02](b300-bf16-gemm.md#gemm-profile-hot-02-4096x4096x4096-heuristic-first-supported) | 331776 / 926196 / 1036544 | 408320 / 1058804 / 1167616 | 0 / 7255012.32 / 8388608 |
| <a id="distribution-g-03"></a>[G-03](b300-bf16-gemm.md#gemm-profile-hot-03-8192x8192x8192-persistent-2cta) | 23610880 / 54717880 / 59428096 | 2272000 / 4257788 / 4549376 | 84934656 / 87060147.89 / 88080384 |
| <a id="distribution-g-04"></a>[G-04](b300-bf16-gemm.md#gemm-profile-hot-04-8192x8192x8192-persistent-2cta-256x256) | 15272960 / 32092500 / 34472960 | 2275072 / 4277340 / 4569344 | 54525952 / 58040098.59 / 58720256 |
| <a id="distribution-g-05"></a>[G-05](b300-bf16-gemm.md#gemm-profile-hot-05-8192x8192x8192-heuristic-first-supported) | 7953152 / 18186608 / 19679488 | 2260736 / 4254888 / 4558592 | 54525952 / 58040098.59 / 58720256 |
| <a id="distribution-g-06"></a>[G-06](b300-bf16-gemm.md#gemm-profile-hot-06-32768x512x4096-persistent-2cta) | 8477952 / 16837456 / 18046464 | 598784 / 1125868 / 1208320 | 9437184 / 10882518.49 / 11010048 |
| <a id="distribution-g-07"></a>[G-07](b300-bf16-gemm.md#gemm-profile-hot-07-32768x512x4096-persistent-2cta-256x256) | 4399616 / 8527928 / 9120000 | 574208 / 1066868 / 1155328 | 6291456 / 7255012.32 / 8388608 |
| <a id="distribution-g-08"></a>[G-08](b300-bf16-gemm.md#gemm-profile-hot-08-32768x512x4096-heuristic-first-supported) | 2258944 / 4329020 / 4642304 | 574976 / 1072028 / 1154048 | 0 / 9068765.41 / 10485760 |
| <a id="distribution-g-cal"></a>[G-cal](b300-bf16-gemm.md#gemm-profile-hot-calibration-tma-stream) | 143556608 / 269157864 / 287117056 | 44288 / 86064 / 97536 | 116391936 / 116391936 / 116391936 |

<a id="structure"></a>

### 哪些原始字段不能直接读成 occupancy 或链路速率

launch__occupancy_per_block_size 等 occupancy_per_* 是扫描曲线的数据结构；raw 无单位字段的标量不能读作可驻留 CTA/warp 数或 occupancy 百分比，需用 Report API 的相应实例/相关 ID。34 份原报告内并无带 PC sampling 语义的原始 stall 样本，可解码成指令的数字 ID 也不自动是 PC。

互连字段同理：本批 nvlink__enabled_mask 的 raw 为 262143，18 个置位是掩码；同页的 count_physical 汇总标量为 0，单靠这组输出不能还原端点矩阵或带宽。主机、PID、主机 NUMA 亲和性只在原环境定位，报告内的函数完整名以 Kernel Name/IAction.name() 为准。已有 P2P 带宽另按发起端、远端和方向读。[原 P2P 工况](../../../../microbench/nvidia/B300/memory.md#p2p)。

<a id="settings"></a>

### 哪些启动选项在这批报告中没有变化

本批所有报告返回相同值的字段，分为几何/资源配置与功能开关。它们本身没有生成独立测时。组成维度与派生规模逐报告对过：可复算的 grid/block/线程数按上面的具体几何使用。

| 具名启动属性 | 这 34 个 action 共同返回的原值 |
|---|---|
| `launch__cluster_scheduling_policy` | `PolicySpread` |
| `launch__execution_model` | `SIMT` |
| `launch__func_cache_config` | `CachePreferNone` |
| `launch__persisting_l2_cache_size` | `24870912` |
| `launch__preferred_cluster_dim_x` | `0` |
| `launch__preferred_cluster_dim_y` | `0` |
| `launch__preferred_cluster_dim_z` | `0` |
| `launch__preferred_cluster_size` | `0` |
| `launch__sm_count` | `148` |
| `launch__stack_size` | `1024` |
| `launch__tpc_count` | `74` |
| `launch__tpc_enabled` | `all` |
| `launch__user_grid_dim_y` | `1` |
| `launch__uses_blocks_as_clusters` | `0` |
| `launch__uses_cdp` | `0` |
| `launch__uses_green_context` | `0` |
| `launch__uses_mps` | `0` |
| `launch__uses_vgpu` | `0` |

| 会变化的其余配置 | 逐值的原 action |
|---|---|
| `launch__barrier_count` | `1`：C1-00, C1-00, C1-01, C1-01, C1-02, C1-03, C1-04, C1-05, C2-00, C2-00, C2-01, C2-01, C2-02, C2-03, C2-04, C2-05, C3-00, C3-00, C3-01, C3-01, C3-02, C3-03, C3-04, C3-05, G-cal；`3`：G-00, G-01, G-03, G-04, G-06, G-07；`2`：G-02, G-05, G-08 |
| `launch__shared_mem_config_size` | `135168`：C1-00, C1-00, C1-01, C1-01, C1-02, C1-03, C1-04, C1-05, C2-00, C2-00, C2-01, C2-01, C2-02, C2-03, C2-04, C2-05, C3-00, C3-00, C3-01, C3-01, C3-02, C3-03, C3-04, C3-05, G-cal；`233472`：G-00, G-01, G-02, G-03, G-04, G-05, G-06, G-07, G-08 |
| `launch__shared_mem_per_block` | `117888`：C1-00, C1-01, C1-02, C1-03, C1-04, C1-05, C2-00, C2-01, C2-02, C2-03, C2-04, C2-05, C3-00, C3-01, C3-02, C3-03, C3-04, C3-05, G-cal；`13440`：C1-00, C2-00, C3-00；`9344`：C1-01, C2-01, C3-01；`230656`：G-00, G-01, G-03, G-04, G-06, G-07；`206144`：G-02, G-05；`214312`：G-08 |

[返回B300 专题](b300-bf16-gemm.md#occupancy) · [GPU Wiki 目录](../../../../README.md)

<a id="source-p-axes"></a>

## API 给出 correlation IDs 就能解释为指令 PC 吗？

正式 06 号非方阵报告的同一 action，launch__block_dim_x 值 192、1 个相关实例，ID=0；launch__occupancy_per_register_count 有 257 个实例，起始 ID 为 0、1、2。dram__bytes_read.sum 有整核读量，但 instances=0、没有相关 ID。只有具名 per-PC 指标与对应地址/源行才进 SASS 轴；行和文件只汇总可加指标。原 helper 会分别报告 not-a-source-counter 与 non-additive-rollup。 公开包 gemm-profile-hot/06 非方阵报告 SHA-256 为 c2b25bdad678e671c1efc2c0a2a47d2f285dba1aa336f76c9a54699632bc37d6，Range 0/action 0 的 dram__bytes_read.sum=1,077,597,184 byte。读取端为 2025.4.1.0，生产端为 2025.4.0.0。

[ncu_utils.py L490–508](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L490-L508) · [source_metrics.py L135–194](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L135-L194)

<a id="report-sass-lookup"></a>

## 源文件和捕获报告哪一个能标识运行过的 SASS？

AKA 报告模式通过 ncu_report 在对应 action 按 PC 读出 SASS；同名源码重新组装可能改变实例化目标、寄存器分配和地址。读取端延迟导入 ncu_report，允许从安装路径发现 .py 或 Python 扩展；只处理既有汇编文本的模式不需要报告模块。用报告自身或原 cubin 对代码地址；CPU 上解析成功只证明能解码。

[extract_nvidia_asm.py L23](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/extract_nvidia_asm.py#L23-L744) · [ncu_utils.py L15](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L15-L772)

<a id="native-method-source-metrics"></a>

## 逐 PC、行和文件为何不能对同一列一律求和？

先固定 action 与匹配的 counter。placement 以 source_ref 判可归属，有 SASS 但无源码的留在 in_cubin_no_source，cubin 外的进入独立桶。相对地址仅在 base 已知且 pc≥base 时可算。按指令保留实例值，line/file 只累计可加指标，并记录不同地址覆盖；缺 counter 对应 None。文件汇总要与相应行和无归属项核对；排序、摘要或关联 ID 自身不产生采样。

<details>
<summary>原函数、直接消费与分支</summary>

| 原函数 | 同文件调用/框架入口 | 选取的条件与返回 | 固定原文 |
|---|---|---|---|
| <a id="native-method-source-metrics-75"></a><code>_match_counters</code> | run L310 | <code>any((fnmatch.fnmatchcase(n, p) or n == p for p in pats)) → sorted(set(matched))</code> | [75–86](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L75-L86) |
| <a id="native-method-source-metrics-89"></a><code>_disasm_maps</code> | collect L120 | <code>(addr_to_source, addr_to_instr)</code> | [89–100](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L89-L100) |
| <a id="native-method-source-metrics-103"></a><code>_placement</code> | collect L154 | <code>U.source_ref(action, pc) is not None / U.sass_by_pc(action, pc) == U.SASS_OUT_OF_CUBIN → (&#x27;out_of_cubin&#x27;, None)</code> | [103–114](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L103-L114) |
| <a id="native-method-source-metrics-117"></a><code>collect</code> | run L322 | <code>not pcs / pc is None → 按原作用域执行</code> | [117–197](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L117-L197) |
| <a id="native-method-source-metrics-200"></a><code>_full_counter_map</code> | build_line_rows L214；build_sass_rows L236；build_file_rows L267 | <code>{n: present.get(n) if n in present else None for n in matched}</code> | [200–202](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L200-L202) |
| <a id="native-method-source-metrics-205"></a><code>build_line_rows</code> | run L329 | <code>(rows, line_counters_for_file)</code> | [205–229](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L205-L229) |
| <a id="native-method-source-metrics-232"></a><code>build_sass_rows</code> | run L333 | <code>s[&#x27;source&#x27;] is not None → rows</code> | [232–251](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L232-L251) |
| <a id="native-method-source-metrics-254"></a><code>build_file_rows</code> | run L335 | <code>rows</code> | [254–278](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L254-L278) |
| <a id="native-method-source-metrics-281"></a><code>_sort_rows</code> | run L354 | <code>sort_spec → rows</code> | [281–304](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L281-L304) |
| <a id="native-method-source-metrics-291"></a><code>_sort_rows._val</code> | _sort_rows L303 | <code>v if isinstance(v, (int, float)) else -math.inf</code> | [291–293](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L291-L293) |
| <a id="native-method-source-metrics-295"></a><code>_sort_rows._tie</code> | _sort_rows L302 | <code>by == &#x27;line&#x27; / by == &#x27;sass&#x27; → (r.get(&#x27;file&#x27;, &#x27;&#x27;), r.get(&#x27;line&#x27;, 0))</code> | [295–300](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L295-L300) |
| <a id="native-method-source-metrics-307"></a><code>run</code> | main L447 | <code>base is None / not matched → E.envelope(&#x27;ncu.source-metrics&#x27;, report, count=len(rows), total_matched=total_matched, rows=rows, auxiliary=aux, axis=by)</code> | [307–378](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L307-L378) |
| <a id="native-method-source-metrics-381"></a><code>_assert_file_reconciles</code> | run L361 | <code>isinstance(v, (int, float)) / abs(want - got) &gt; 1e-06 → 按原作用域执行</code> | [381–398](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L381-L398) |
| <a id="native-method-source-metrics-401"></a><code>_digest</code> | main L453 | <code>by == &#x27;line&#x27; / by == &#x27;sass&#x27; → &#x27;\n&#x27;.join(lines) + &#x27;\n&#x27;</code> | [401–421](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L401-L421) |
| <a id="native-method-source-metrics-424"></a><code>main</code> | &lt;module&gt; L460 | <code>not args.report.exists() → 1</code> | [424–456](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/source_metrics.py#L424-L456) |

</details>

<a id="native-method-ncu-utils"></a>

## 从原 action 取实例、PC、launch 身份和规则时有哪些缺值？

safe/safe_many 取当前 action 的可用值或默认值；per_instance_values 与各类 per-PC 读取须核 metric 存在、实例数、相关 ID 和可转换的数值，不能用普通实例 ID 冒充 PC。cubin 基址、逐地址 SASS 和源码映射都允许缺失。加法先查 metric 枚举、失败再用名称与单位；百分比、平均或速率不能直接按文件相加。launch_identity 记录实际 action 的 launch 维度、kernel 与 ordinal；rule_speedups 来自已有 rule results。

<details>
<summary>原函数、直接消费与分支</summary>

| 原函数 | 同文件调用/框架入口 | 选取的条件与返回 | 固定原文 |
|---|---|---|---|
| <a id="native-method-ncu-utils-39"></a><code>_has_ncu_report</code> | _locate_ncu_report L86 | <code>not p.is_dir() / (p / &#x27;ncu_report.py&#x27;).exists() or (p / &#x27;ncu_report&#x27; / &#x27;__init__.py&#x27;).exists() → False</code> | [39–51](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L39-L51) |
| <a id="native-method-ncu-utils-54"></a><code>_locate_ncu_report</code> | _import_ncu_report L106 | <code>env / ncu_bin → c</code> | [54–88](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L54-L88) |
| <a id="native-method-ncu-utils-93"></a><code>_import_ncu_report</code> | _classify_enum L651；timed_warp_samples L603；_kernel_demangled L731；load_report L138 | <code>_ncu_report is not None / not found → _ncu_report</code> | [93–112](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L93-L112) |
| <a id="native-method-ncu-utils-124"></a><code>load_report</code> | load_report L138；load_action L171 | <code>_want / v → (r, act_i)</code> | [124–161](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L124-L161) |
| <a id="native-method-ncu-utils-164"></a><code>load_action</code> | 模块导出 load_action | <code>action</code> | [164–176](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L164-L176) |
| <a id="native-method-ncu-utils-181"></a><code>safe</code> | safe_many L191；metric_or_none L198；launch_identity._i L752 | <code>action[name].value()</code> | [181–186](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L181-L186) |
| <a id="native-method-ncu-utils-189"></a><code>safe_many</code> | 模块导出 safe_many | <code>{n: safe(action, n, default) for n in names}</code> | [189–191](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L189-L191) |
| <a id="native-method-ncu-utils-194"></a><code>metric_or_none</code> | 模块导出 metric_or_none | <code>v is not None → v</code> | [194–201](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L194-L201) |
| <a id="native-method-ncu-utils-206"></a><code>metric_value_at</code> | instance_value_f64 L516；per_instance_values L237；per_pc_values L292 | <code>k == m.ValueKind_UINT64 / k in (m.ValueKind_DOUBLE, m.ValueKind_FLOAT) → m.as_uint64(i)</code> | [206–222](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L206-L222) |
| <a id="native-method-ncu-utils-225"></a><code>per_instance_values</code> | 模块导出 per_instance_values | <code>n == 0 → [metric_value_at(m, i) for i in range(n)]</code> | [225–237](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L225-L237) |
| <a id="native-method-ncu-utils-242"></a><code>dump_all_metrics</code> | 模块导出 dump_all_metrics | <code>len(out)</code> | [242–264](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L242-L264) |
| <a id="native-method-ncu-utils-269"></a><code>per_pc_values</code> | 模块导出 per_pc_values | <code>n == 0 or not m.has_correlation_ids() → []</code> | [269–296](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L269-L296) |
| <a id="native-method-ncu-utils-299"></a><code>pc_to_source_line</code> | 模块导出 pc_to_source_line | <code>si is None → (&#x27;?&#x27;, 0)</code> | [299–310](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L299-L310) |
| <a id="native-method-ncu-utils-464"></a><code>sass_by_pc</code> | sass_by_pc L467；walk_cubin L566；cubin_load_base L546 | <code>action.sass_by_pc(pc)</code> | [464–469](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L464-L469) |
| <a id="native-method-ncu-utils-472"></a><code>source_ref</code> | walk_cubin L575 | <code>si is None → {&#x27;file&#x27;: si.file_name(), &#x27;line&#x27;: int(si.line())}</code> | [472–487](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L472-L487) |
| <a id="native-method-ncu-utils-490"></a><code>correlation_pcs</code> | cubin_load_base L543 | <code>not m.has_correlation_ids() or m.num_instances() == 0 → []</code> | [490–508](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L490-L508) |
| <a id="native-method-ncu-utils-511"></a><code>instance_value_f64</code> | 模块导出 instance_value_f64 | <code>isinstance(v, str) or v is None → float(v)</code> | [511–522](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L511-L522) |
| <a id="native-method-ncu-utils-525"></a><code>cubin_load_base</code> | 模块导出 cubin_load_base | <code>pc is None / sass_by_pc(action, pc) != SASS_OUT_OF_CUBIN → base</code> | [525–548](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L525-L548) |
| <a id="native-method-ncu-utils-551"></a><code>walk_cubin</code> | 模块导出 walk_cubin | <code>base is None / text == SASS_OUT_OF_CUBIN → None</code> | [551–576](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L551-L576) |
| <a id="native-method-ncu-utils-581"></a><code>_stall_reason_names</code> | timed_warp_samples L603 | <code>n.startswith(&#x27;StallReason_&#x27;) / isinstance(v, int) → out</code> | [581–590](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L581-L590) |
| <a id="native-method-ncu-utils-593"></a><code>timed_warp_samples</code> | timed_warp_samples L600 | <code>([], {})</code> | [593–614](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L593-L614) |
| <a id="native-method-ncu-utils-626"></a><code>_enum_name_map</code> | _classify_enum L652；_classify_enum L653；_classify_enum L654 | <code>key in _NAME_MAPS / imetric is not None → _NAME_MAPS[key]</code> | [626–645](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L626-L645) |
| <a id="native-method-ncu-utils-648"></a><code>_classify_enum</code> | is_additive L700 | <code>(t, st, ru)</code> | [648–668](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L648-L668) |
| <a id="native-method-ncu-utils-656"></a><code>_classify_enum._resolve</code> | _classify_enum L665；_classify_enum L666；_classify_enum L667 | <code>not isinstance(code, int) → &#x27;unknown&#x27;</code> | [656–663](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L656-L663) |
| <a id="native-method-ncu-utils-671"></a><code>_is_non_additive_by_name</code> | is_additive L718 | <code>n.endswith(&#x27;.pct&#x27;) or &#x27;.pct_&#x27; in n or n.endswith(&#x27;_pct&#x27;) or (&#x27;_pct_&#x27; in n) / n.endswith(suf) → True</code> | [671–685](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L671-L685) |
| <a id="native-method-ncu-utils-688"></a><code>is_additive</code> | 模块导出 is_additive | <code>m is not None / st in (&#x27;pct&#x27;, &#x27;ratio&#x27;, &#x27;per_second&#x27;) → not _is_non_additive_by_name(name, unit)</code> | [688–718](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L688-L718) |
| <a id="native-method-ncu-utils-729"></a><code>_kernel_demangled</code> | launch_identity L758 | <code>base is not None → action.name(base)</code> | [729–740](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L729-L740) |
| <a id="native-method-ncu-utils-743"></a><code>launch_identity</code> | 模块导出 launch_identity | <code>&#x27;launch:{name}&#124;grid={g}&#124;block={b}&#124;n={ord}&#x27;.format(name=name, g=&#x27;x&#x27;.join((str(x) for x in grid)), b=&#x27;x&#x27;.join((str(x) for x in block)), ord=ordinal)</code> | [743–766](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L743-L766) |
| <a id="native-method-ncu-utils-751"></a><code>launch_identity._i</code> | launch_identity L759；launch_identity L760 | <code>int(v)</code> | [751–756](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L751-L756) |
| <a id="native-method-ncu-utils-771"></a><code>rule_results</code> | rule_speedups L783 | <code>list(action.rule_results_as_dicts())</code> | [771–776](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L771-L776) |
| <a id="native-method-ncu-utils-779"></a><code>rule_speedups</code> | 模块导出 rule_speedups | <code>est is None → out</code> | [779–795](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/nvidia/ncu_helpers/ncu_utils.py#L779-L795) |

</details>

<a id="source-counter-version-and-use"></a>

## 源码里列出的 NCU 指标怎样和实际采集值对齐？

工具代码和旧指南可能在一个文件中同时包含目录、默认查询及诊断举例。下列单位来自 NCU 2025.4.1 对 GB110 的离线查询，不能据此填入另一 action 的值。生产版本和计数窗口仍沿对应原报告。

<a id="decide-metrics"></a>

## 怎样区分所请求的指标与实际采到的值

指标名称还要配 action、单位、rollup 和实际样本。代码请求某个键时，先核它在目标报告内是否可取。

### 返回值、状态与作用域

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-5d932a7f306d"></a><code>源码里列出的 NCU 指标怎样和实际采集值对齐？</code> | <code>Compute Throughput → 旧指南中的查询或解释示例，未附该 action 的实报；当前原段</code> <br> <code>Memory Throughput → 旧指南中的查询或解释示例，未附该 action 的实报；当前原段</code> <br> <code>Metric Name Mapping → 旧指南中的查询或解释示例，未附该 action 的实报；当前原段</code> <br> <code>Quick Metrics Only (Faster) → 旧指南中的查询或解释示例，未附该 action 的实报；当前原段</code> <br> <code>Reading Profile Results → 旧指南中的查询或解释示例，未附该 action 的实报；当前原段</code> <br> <code>View specific metrics → 旧指南中的查询或解释示例，未附该 action 的实报；当前原段</code> <br> <code>classify → 以此键向 _get 请求值；当前原段</code> |
| <a id="decision-475d5f66610e"></a><code>源码里列出的 NCU 指标怎样和实际采集值对齐？</code> | <code>format_summary → 以此键向 _get 请求值；当前原段</code> <br> <code>format_summary → 登记到 stall_metrics；当前原段</code> <br> <code>kernels → 以此键向 counter 请求值；kernel ∈ parsed.values() ∧ 'l2_bytes' not in traffic</code> <br> <code>kernels → 以此键向 kernel&#91;'metrics'&#93;.get 请求值；kernel ∈ parsed.values()</code> |
| <a id="decision-9b3706497456"></a><code>源码里列出的 NCU 指标怎样和实际采集值对齐？</code> | <code>kernels → 以此键向 {'dram_bytes': ('dram__bytes.sum',), 'dram_bytes_read': ('dram__bytes_read.sum', 'dram__bytes_op_read.sum'), 'dram_bytes_write': ('dram__bytes_write.sum', 'dram__bytes_op_write.sum'), 'l2_bytes': ('lts__t_bytes.sum',)}.items 请求值；kernel ∈ parsed.values() ∧ (field, names) ∈ {'dram_bytes': ('dram__bytes.sum',), 'dram_bytes_read': ('dram__bytes_read.sum', 'dram__bytes_op_read.sum'), 'dram_bytes_write': ('dram__bytes_write.sum', 'dram__bytes_op_write.sum'), 'l2_bytes': ('lts__t_bytes.sum',)}.items()</code> |
| <a id="decision-7a55aac9c534"></a><code>源码里列出的 NCU 指标怎样和实际采集值对齐？</code> | <code>模块 → 以此键向 ','.join 请求值；当前原段</code> <br> <code>模块 → 登记到 B200_KEY_METRICS；当前原段</code> <br> <code>模块 → 该函数的说明文字或输出标签；当前原段</code> <br> <code>源码注释 → 原源行以注释/文本举例；当前原段</code> |

固定源码示例。[ncu_profile.py L105](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/evaluation/ncu_profile.py#L105) · [ncu_profile.py L106](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/evaluation/ncu_profile.py#L106)

### 存储空间、地址与对齐

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-eabe76ba4b8d"></a><code>源码里列出的 NCU 指标怎样和实际采集值对齐？</code> | <code>Shared Memory Bank Conflicts → 旧指南中的查询或解释示例，未附该 action 的实报；当前原段</code> |
| <a id="decision-b3c66e578b39"></a><code>源码里列出的 NCU 指标怎样和实际采集值对齐？</code> | <code>kernels → 以此键向 {'compute_sol_pct': ('sm__throughput.avg.pct_of_peak_sustained_elapsed',), 'memory_sol_pct': ('gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed',), 'dram_throughput_pct': ('dram__throughput.avg.pct_of_peak_sustained_elapsed', 'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'), 'achieved_occupancy_pct': ('sm__warps_active.avg.pct_of_peak_sustained_active',), 'registers_per_thread': ('launch__registers_per_thread',), 'shared_memory_bytes': ('launch__shared_mem_per_block',), 'waves_per_sm': ('launch__waves_per_multiprocessor',)}.items 请求值；kernel ∈ parsed.values() ∧ (field, names) ∈ {'compute_sol_pct': ('sm__throughput.avg.pct_of_peak_sustained_elapsed',), 'memory_sol_pct': ('gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed',), 'dram_throughput_pct': ('dram__throughput.avg.pct_of_peak_sustained_elapsed', 'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'), 'achieved_occupancy_pct': ('sm__warps_active.avg.pct_of_peak_sustained_active',), 'registers_per_thread': ('launch__registers_per_thread',), 'shared_memory_bytes': ('launch__shared_mem_per_block',), 'waves_per_sm': ('launch__waves_per_multiprocessor',)}.items()</code> |

固定源码示例。[ncu_profile.py L82](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/evaluation/ncu_profile.py#L82) · [ncu_profile.py L83](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/evaluation/ncu_profile.py#L83)

### 坐标、布局与分块

| 接口或输入 | 条件、实参与结果 |
|---|---|
| <a id="decision-ba8798047353"></a><code>源码里列出的 NCU 指标怎样和实际采集值对齐？</code> | <code>Warp Stall Reasons → 旧指南中的查询或解释示例，未附该 action 的实报；当前原段</code> |

固定源码示例。[profile_guide.md L453](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/profile_guide.md?plain=1#L453) · [profile_guide.md L454](https://github.com/alibaba/atrex-kernel-agent/blob/e09aea9a1c888171d188559398e9d9ebe5b9eadf/src/aka/execution/profiling/profile_guide.md?plain=1#L454)

[回到非方阵两种 tile 的时长和字节](b300-bf16-gemm.md#rectangular)
