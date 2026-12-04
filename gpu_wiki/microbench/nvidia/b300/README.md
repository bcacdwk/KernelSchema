# B300 微基准与模型

## 按要回答的问题查找

六组收录 66 篇。已有 E 号时，可从下方的编号表直达正文。

| 入口 | 收录编号 | 读者问题 | 关键词或条件 |
| --- | --- | --- | --- |
| [算术与 warp 指令](arithmetic/README.md) | E20001、E20007–20014 | 等待前一条指令与发射多条独立指令各要多久？ | CREDUX、FFMA、MUFU、整数与转换 |
| [访存与数据搬运](memory/README.md) | E20002、E20040 等 | 访问哪些地址、搬多少字节，带宽或延迟才可比较？ | 指针链、TMA、shared、NVLink、PCIe |
| [调度、驻留与同步](scheduling/README.md) | E20015、E20054 等 | CTA 能否驻留，warp 在哪里争发射，屏障何时释放？ | SMSP、寄存器、mbarrier、尾波 |
| [张量指令与矩阵运算](tensor/README.md) | E20003、E20049 等 | TMEM 怎样读写，MMA 何时完成，怎样折算矩阵吞吐？ | tcgen05、SS/TS、CTA group、FP4 |
| [设备查询与计时方法](measurement/README.md) | E20042、E20111 等 | 该用哪个时钟、计数和分母解释整核或局部测量？ | clock64、CUDA event、FlashKDA、SASS 校准 |
| [按条件查询模型参数](models/README.md) | E20101–20109 | 给定 SASS 或矩阵形状，模型取什么值，哪些格是回退？ | CycleScope、准入间隔、完成周期、guard |

## 按 E 号直达正文

| 条目 | 条目 | 条目 |
| --- | --- | --- |
| [E20001 CREDUX 归约](arithmetic/E20001-warp-reduction-latency-and-throughput.md) | [E20002 随机指针与索引链](memory/E20002-pointer-chase-latency-by-working-set.md) | [E20003 TCGEN05 MMA 的发射与完成](tensor/E20003-tcgen05-mma-issue-and-completion.md) |
| [E20004 LDGSTS 与 TMA 流水](memory/E20004-ldgsts-and-tma-pipeline-bandwidth.md) | [E20005 双卡 NVLink](memory/E20005-peer-transfers-and-nvlink-direction.md) | [E20006 TMEM 读写与等待](tensor/E20006-tensor-memory-load-store-and-wait.md) |
| [E20007 FP32 与 FFMA](arithmetic/E20007-fp32-alu-dependencies-and-issue-rate.md) | [E20008 FP64 与 DFMA](arithmetic/E20008-fp64-alu-and-dfma-launch-limits.md) | [E20009 半精度双元素算术](arithmetic/E20009-packed-half-and-bfloat-arithmetic.md) |
| [E20010 IMAD 与 uniform 操作](arithmetic/E20010-integer-multiply-add-and-uniform-issue.md) | [E20011 位运算与解量化](arithmetic/E20011-bitwise-dequantization-and-permutation.md) | [E20012 普通倒数与无 FTZ 倒数](arithmetic/E20012-reciprocal-latency-and-noftz-composite.md) |
| [E20013 特殊函数与激活](arithmetic/E20013-special-function-and-activation-throughput.md) | [E20014 打包转换与舍入](arithmetic/E20014-packed-conversion-rounding-and-control.md) | [E20015 同一调度器上的竞争](scheduling/E20015-warp-placement-and-contended-scheduler-issue.md) |
| [E20016 满波与尾波](scheduling/E20016-grid-waves-and-tail-occupancy.md) | [E20017 全局向量读写](memory/E20017-global-vector-access-and-alignment.md) | [E20018 缓存驻留与驱逐](memory/E20018-cache-persistence-eviction-and-partitions.md) |
| [E20019 shared 的 bank 与向量读写](memory/E20019-shared-memory-bank-service-and-vector-access.md) | [E20020 原子返回值与争用](memory/E20020-atomic-contention-returned-values-and-reductions.md) | [E20021 TMA bulk 与预取](memory/E20021-tensor-memory-accelerator-bulk-and-prefetch.md) |
| [E20022 TMA gather4 与 scatter](memory/E20022-tensor-memory-accelerator-gather-and-scatter.md) | [E20023 簇内 shared 与多播](memory/E20023-cluster-shared-memory-and-multicast.md) | [E20024 主机与设备拷贝](memory/E20024-copy-engine-endpoints-and-startup.md) |
| [E20025 低精度载荷与 scale](memory/E20025-packed-payload-scale-and-transfer-bytes.md) | [E20026 硬件解压](memory/E20026-hardware-decompression-format-and-bytes.md) | [E20027 异步资源竞争](scheduling/E20027-asynchronous-resource-occupancy-and-interference.md) |
| [E20028 TMEM 列的分配与归还](tensor/E20028-tensor-memory-allocation-and-release.md) | [E20029 SMEM 到 TMEM 的搬运](tensor/E20029-tensor-memory-copy-and-shift.md) | [E20030 Tensor Core 的同步](tensor/E20030-tensor-core-commit-wait-and-fence.md) |
| [E20031 warp 矩阵与 fragment](tensor/E20031-warp-matrix-instructions-and-fragment-loads.md) | [E20032 每线程 cp.async](memory/E20032-asynchronous-per-thread-global-to-shared-copy.md) | [E20033 特殊寄存器与 GPU 时钟](scheduling/E20033-special-registers-identities-and-clocks.md) |
| [E20034 具名 barrier](scheduling/E20034-named-barriers-warp-and-cta-participants.md) | [E20035 fence 的作用域](scheduling/E20035-memory-fence-scope-and-proxy-visibility.md) | [E20036 mbarrier 的代翻转](scheduling/E20036-mbarrier-arrival-transaction-and-parity.md) |
| [E20037 常驻 CTA 与动态寄存器](scheduling/E20037-persistent-cta-cancellation-and-register-reallocation.md) | [E20038 指令缓存拐点](memory/E20038-instruction-cache-capacity-and-loop-size.md) | [E20039 常量地址广播](memory/E20039-constant-cache-broadcast-and-divergent-addresses.md) |
| [E20040 TLB 页转换](memory/E20040-tlb-reach-page-size-and-address-translation.md) | [E20041 FP4 操作数与 scale 布局](tensor/E20041-fp4-matrix-operand-layout-and-scale.md) | [E20042 设备身份与拓扑查询](measurement/E20042-device-attributes-identity-and-topology.md) |
| [E20043 CTA 驻留预算](scheduling/E20043-resident-warps-blocks-and-launch-resource-limits.md) | [E20044 sm_103 编译与运行](measurement/E20044-sm103-compiler-target-and-runtime-compatibility.md) | [E20045 有效时钟与活跃 SM](measurement/E20045-effective-clock-power-and-active-sm-scaling.md) |
| [E20046 屋顶线与 stage 数](measurement/E20046-roofline-bandwidth-compute-and-stage-budgets.md) | [E20047 启动与流同步](measurement/E20047-kernel-launch-events-and-synchronization-time.md) | [E20048 整核 GEMM](tensor/E20048-whole-kernel-gemm-shape-and-clock.md) |
| [E20049 SS/TS 与张量峰值](tensor/E20049-tensor-peak-by-cta-group-and-operand-source.md) | [E20050 依赖链与独立发射](measurement/E20050-dependency-chain-and-independent-issue-windows.md) | [E20051 扫描点与物理横轴](measurement/E20051-calibrated-sweep-coordinates-and-unknown-axes.md) |
| [E20052 FlashKDA 分相](measurement/E20052-flashkda-phase-and-kernel-timing.md) | [E20053 极值与工况覆盖](measurement/E20053-probe-family-maxima-coverage-and-repeat-observations.md) | [E20054 跨 CTA 屏障](scheduling/E20054-grid-barrier-timing-and-convergence.md) |
| [E20055 整负载复查](measurement/E20055-reported-workload-observations-and-reproduction-limits.md) | [E20101 模型中的 MMA 准入](models/E20101-tensor-pipeline-issue-interval-by-kind.md) | [E20102 模型中的 MMA 完成](models/E20102-tensor-completion-latency-by-kind.md) |
| [E20103 指令服务与结果可用](models/E20103-instruction-service-result-and-completion.md) | [E20104 warp 队列与释放](models/E20104-warp-queue-admission-and-release.md) | [E20105 缓存与 DRAM 模型](models/E20105-cache-dram-capacity-residency-and-service.md) |
| [E20106 数据搬运与可见性模型](models/E20106-data-movement-issue-completion-and-visibility.md) | [E20107 控制流与同步释放模型](models/E20107-control-flow-launch-and-synchronization.md) | [E20108 取指与寄存器读模型](models/E20108-instruction-fetch-and-register-read-service.md) |
| [E20109 TMEM 数据服务模型](models/E20109-tensor-memory-allocation-copy-and-service.md) | [E20110 SASS 依赖与发射校准](measurement/E20110-sass-dependency-and-issue-calibration.md) | [E20111 UBLKCP 热缓存校准](measurement/E20111-ublkcp-hot-cache-service-and-burst-completion.md) |
