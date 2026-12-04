# B300 访存与数据搬运

| 条目或数据 | 读者问题 | 关键词或适用条件 |
| --- | --- | --- |
| [E20002 随机指针与索引链](E20002-pointer-chase-latency-by-working-set.md) | 怎样按地址宽度、工作集和计时器选择每次加载的延迟？ | 8 B 地址、clock64，4 B 索引、CUDA event |
| [E20004 LDGSTS 与 TMA 流水](E20004-ldgsts-and-tma-pipeline-bandwidth.md) | 固定在途字节和 stage 后，两条流水的有效带宽相差多少？ | 64 KiB/SM、4 stages，整核 CUDA event |
| [E20005 双卡 NVLink](E20005-peer-transfers-and-nvlink-direction.md) | 矩阵的行和列怎样对应发起卡、供数卡和接收卡？ | 512 MiB CE read/write，2 MiB 远端链 |
| [E20017 全局向量读写](E20017-global-vector-access-and-alignment.md) | 宽度、偏移和跨距怎样改变同一逻辑载荷的事务数？ | v4/v8、自然对齐，sector/request |
| [E20018 缓存驻留与驱逐](E20018-cache-persistence-eviction-and-partitions.md) | 复用和容量不同，怎样读取 persisting L2 的两个峰值？ | 82,837,504 B 复用 8 次，64 MiB 复用 32 次 |
| [E20019 shared 的 bank 与向量读写](E20019-shared-memory-bank-service-and-vector-access.md) | 同一 bank 的广播、不同字冲突与宽向量怎样区分？ | 每 lane 地址，ldmatrix 依赖下一行 |
| [E20020 原子返回值与争用](E20020-atomic-contention-returned-values-and-reductions.md) | 返回旧值决定下个地址时测到的是哪个原子操作窗口？ | 单线程 532.7 cyc，两次 clock64 的 RMW 另列 |
| [E20021 TMA bulk 与预取](E20021-tensor-memory-accelerator-bulk-and-prefetch.md) | 改变 tile、预取距离和在途数，哪些值衡量带宽或完成？ | linear、2D tensor map，4 stages、4 KiB 预取 |
| [E20022 TMA gather4 与 scatter](E20022-tensor-memory-accelerator-gather-and-scatter.md) | 四个离散行怎样排列，何种流水下能达到所报带宽？ | random4、512 B/行，grid 148 |
| [E20023 簇内 shared 与多播](E20023-cluster-shared-memory-and-multicast.md) | 本地与远端指针链各等多久，八目标多播应算几份流量？ | 32 位链，8 CTA multicast |
| [E20024 主机与设备拷贝](E20024-copy-engine-endpoints-and-startup.md) | 如何把小拷贝启动开销和单向 PCIe 稳态带宽分开？ | H2D/D2H、固定页内存，64 GB/s 理论参考 |
| [E20025 低精度载荷与 scale](E20025-packed-payload-scale-and-transfer-bytes.md) | MXFP4 的 scale 占 payload 的多少，应该算哪些字节？ | 每 32 元素一个 scale，有效字节、元素率 |
| [E20026 硬件解压](E20026-hardware-decompression-format-and-bytes.md) | 同一个 DEFLATE chunk 用压缩前后哪一边计 GB/s？ | 输入 165,920 B、输出 4,194,304 B，驱动格式 |
| [E20032 每线程 cp.async](E20032-asynchronous-per-thread-global-to-shared-copy.md) | 每 lane 拷几字节、选 ca 或 cg，对 global→shared 有何影响？ | 1 GiB、4 stages，冷 DRAM 测试另列 |
| [E20038 指令缓存拐点](E20038-instruction-cache-capacity-and-loop-size.md) | FFMA 循环展开到多大时每条静态指令开始变慢？ | 四累加器，16 B/指令、16–256 KiB |
| [E20039 常量地址广播](E20039-constant-cache-broadcast-and-divergent-addresses.md) | 每 warp 访问几个唯一地址会如何影响常量加载？ | 64 KiB 表、uniform，固定驻留状态 |
| [E20040 TLB 页转换](E20040-tlb-reach-page-size-and-address-translation.md) | 每页只放一个链节点时，哪个拐点与地址转换有关？ | 2 MiB 页、约 3–4 GB，页数与数据驻留 |

## 可复现实例

E20002 用 clock64 测 4 B 的 .cg 索引环。[源码](../../../../examples/memory/pointer_chase.cu) · [运行方法与输出](../../../../examples/memory/README.md)
