# B300 调度、驻留与同步

| 条目或数据 | 读者问题 | 关键词或适用条件 |
| --- | --- | --- |
| [E20015 同一调度器上的竞争](E20015-warp-placement-and-contended-scheduler-issue.md) | 施压 warp 放在相同或不同 SMSP 后，哪条发射路径变慢？ | solo/共跑，固定掩码与累加器 |
| [E20016 满波与尾波](E20016-grid-waves-and-tail-occupancy.md) | 为什么 296 个 CTA 与 297 个 CTA 的整核时间会跳变？ | 148 SM、每 SM 两块，最慢 CTA 与整核 |
| [E20027 异步资源竞争](E20027-asynchronous-resource-occupancy-and-interference.md) | 怎样从中性负载和偏移扫描看出 TMA 或 TMEM 竞争？ | 148 CTA、四连发 tcgen05.cp，发起窗与完成窗 |
| [E20033 特殊寄存器与 GPU 时钟](E20033-special-registers-identities-and-clocks.md) | warp 标识、SM 局部周期和全局时间各应读哪个寄存器？ | %smid、%warpid，clock64 与 globaltimer |
| [E20034 具名 barrier](E20034-named-barriers-warp-and-cta-participants.md) | 只到达与等待全部线程的费用各是多少？ | bar.arrive、bar.sync，立即数或寄存器 count |
| [E20035 fence 的作用域](E20035-memory-fence-scope-and-proxy-visibility.md) | 相同前后操作下如何选择代理可见性和排序范围？ | CTA/GPU/cluster/SYS，async proxy |
| [E20036 mbarrier 的代翻转](E20036-mbarrier-arrival-transaction-and-parity.md) | 期待的到达数、事务字节和 parity 如何共同解除等待？ | arrive.expect_tx，每代计数和并发线程数 |
| [E20037 常驻 CTA 与动态寄存器](E20037-persistent-cta-cancellation-and-register-reallocation.md) | 怎样分派下一块工作，以及何时能重新分配寄存器？ | 原子队列、取消工作，warpgroup setmaxnreg |
| [E20043 CTA 驻留预算](E20043-resident-warps-blocks-and-launch-resource-limits.md) | 给定线程、寄存器与 shared，究竟能常驻几个 CTA？ | 每 CTA 预留 1,024 B，寄存器按粒度分配 |
| [E20054 跨 CTA 屏障](E20054-grid-barrier-timing-and-convergence.md) | 怎样从成对循环求一次全网格屏障开销并检查收敛？ | cooperative barrier、200 次，空循环与 timeout |
