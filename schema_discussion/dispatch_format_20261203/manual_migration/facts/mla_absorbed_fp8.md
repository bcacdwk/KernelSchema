# mla_absorbed_fp8：事实去向

三份 plan 未改；旧五条与新五条对应，下文保留细节与证据界。

| 事实 | 可验证落点 |
| --- | --- |
| 共享域与数值 | root Contract及三份Math；simt自然域、无P量化，不能套用v1的64/6/2.75/2.0常量链。原生对照8 passed/6 native_unsupported不缩小候选任务域。 |
| v1单split/多split | dispatch.cuh::mla_v1_launch；两份when为保守登记，workspace按rows_cap*(kPartWords+2)*items不足一份时by_ws=0钳回1，root正文未逐字涵盖这一边界；不造第四设计，也不声称when全覆盖。 |
| v0路径 | kernel_simt.cuh::mla_v0_launch/map_row；源码reference-grade，无GPU验收。varlen按Contract必有cum_q；无cum_q且uniform_q=0是域外脆弱点，两设备路径共有。 |
| HILO关闭 | 新残差字条，kernel_tcgen.cuh::mla_v1_attention_body；删除lo项及相应Cost，槽预留不减，split发布/归并与dsum无结构变化。 |
| 缓存 | 新图缓存条，launch.cu::GraphKey；九指针、workspace_floats、全部几何与split_request、hilo、qk_scale/bmm2、stream入键。单锁、私有非阻塞捕获流、ThreadLocal、属性预热；16槽LRU逐出exec有意泄漏，64总捕获预算。任何非图发射清token/C缓存；固定录制流不等于跟随调用流。 |
| slab及CTA目标 | 新两条；dispatch.cuh发射器。128MiB工作区与默认目标推得shape0/1/6为d512、5为d256、4/9为d32；整算子计时不能称各slab单独收益。target改后的by_grid/by_ws仍硬界，临界路径下限可抬回；非默认split子域未被when保证。 |

编译旋钮只对v1生效，默认行为已有正文，不再在索引逐项抄写。可从 cuda_primitives.cuh、kernel_tcgen.cuh、combine.cuh 的同名定义核查：

| 组 | 默认/关联与禁用条件 |
| --- | --- |
| PV/写出/掩码 | PV_EARLY=2、EPI_STAGE=1且MINROWS=32、SM_OWNFIRST=1、UNIFORM_BRANCH=1、PAD_FULL=1、LO_F16=1、PART_FP16=1、SHIFT_HEAD=2、NTHREADS=256、EPI_BATCH=RSC_BATCH=1、EX2_FTZ=1。UNIFORM_BRANCH=0仅使所有tile走mask专门化，不关闭无条件any_sync rescale票。PART_FP16=0同时开启EPI_STAGE触发#error；NTHREADS≠256违反NKG static_assert。 |
| 保语义A/B | SLOT_AHEAD/SLOT_ORDER互斥；MAX_EXCHANGE要求OWNFIRST=1、SKIP_PAD=0且与MAX_TREE互斥。KV_LIN仅折叠地址步长；PROLOGUE_ORDER、EPI_SKIPWARP、TDR_SKIPWARP、WAIT_MODE、CARVEOUT等未测非默认臂不能推断收益。 |
| split/combine | SPLIT_CAP=148；SPLIT_WAVECAP同时控制两波上限与64tile临界下限；SPLIT_TRAFFIC_FP16改系数9/32为9/64；BALANCED_SPLITS=0退host粒度；TPC_WALK只改循环展开；COMB_SPEC预取统计，COMB_PUBNS=0改重算ns；UNROLL/WIDE默认4，CYCPF/NSHOIST仅预取顺序。 |
| 独立或诊断 | PERSIST=1/2轮转全部work，死索引continue；2把TMEM分配提升为CTA寿命，1按work分配，改变工作归属，须独立完整设计，默认0且未验收。FORCE_UNMASKED让不可见key参与；PROBE位1..2048可跳fence、抽干、等待、barrier、预取、commit、终写或替代页表，改变输出/副作用；两者不得并入安全参数族。 |

来源校正保持：SMEM_TOTAL为188416，旧“180224+1024”注释失效；mla_api.cu是launch.cu旧名；partial_o的“fp32, unnormalized”只属PART_FP16=0，默认是按自身dsum归一的fp16。SM103的fixed/domain各10shape×2seed为passed_sampled，只覆盖默认v1；未记录MLA_*环境，只能按默认解释，比较器组合公式缺失。
