# dual_cache_latent_bf16：事实去向

四份 plan 未改；旧八条与新八条对应，详细 selector 与来源缺陷见下文。

| 旧事实 | 当前落点 | 人工复核 |
| --- | --- | --- |
| 固定来源、四完整基线/唯一Contract、auto归口不等于when全域 | 本文/plan；designs | HB16/32、CT128、dual range等由差额归口，不将root当auto默认。 |
| 构建顺序、非a折回mma且无dual探测 | 本文/plan；tc selected_for | sm_103a→sm_100a→plain链与DSV4_TCGEN05保留。 |
| root cfg2 forced、auto满波tc或cfg6、收缩/split | root.selected_for；矩阵几何与自动选择链 | 不把KC128/STAGES1写成root的KC64/STAGES2。 |
| fused_combine、PR、forced tc+split、非生产臂 | 本文/plan；研究组合 | tagged64-bit末到CTA/CombSmem、拒DQ及fp16；cfg61/62 cluster双CTA/M128；naive/测速/dsv4_run_ptr排除保留。 |
| Host HND/非空cum_seq/保留槽、workspace identity与容量回退 | 本文/plan；原root/split Require | >=32MiB CUDA才绑定，不足私有；C++再按计划分配；非split tc不触碰workspace。 |
| bar_land/tmem_base_s/ukey重叠缺陷 | 本文/plan | 手核dsv4_kernel.cu:2111–2115,2497–2515，packed同受影响；未修固定源码，不宣称全域正确。 |
| 四完整方案的数值、网格、存储与提交机制 | designs；四份未改plan | mma直接/分裂归并、tc warp特化/packing分别保留；sink、空段、重复索引和唯一次输出不移入索引补定义。 |
| HB/KC/STAGES/QKS及auto链 | variants.矩阵几何与自动选择链 | split槽原点、深环空cp.async组、满波/缩HB/亚chunk/128与workspace上限、窄块回选及cfg6不回cfg2保留。 |
| EI_IDXPRE/EI_METAPAR | variants.早发索引与元数据 | 1152/4624B、request64、warp_max/sum复用、各自超限回退、cfg5/8及123–126。 |
| DQ2/4列分区 | variants.输出列分区 | 重复QK/gather、dq最快维、不交叠列、split重复m/l及整行combine、仅HB16且一波内、拒fused。 |
| CT128/512、CM1、FP32 partial、普通流序、COPT | variants.归并线程形态与部分和格式 | launch_combine网格门；零权重既重定向段0又按值丢弃，不读取陈旧向量作贡献。 |
| tc cfg90与force-only开发开关 | variants.张量核几何与加载开发开关 | RD/CK/STG、QP/REV/PREFETCH、TMA/MBA/QIS/QIS2/SX2、packed IS、SPIN/PV2及预算重算保留。 |
| forced tc+split | variants.张量核与分裂归并研究组合 | 同时组合tc tile与split归并；part_stride64/raw O/mrun/lrun、pfp16=0、sink归COMBINE、仅cfg13/38，非auto。 |
| probe与双流隐藏 | variants.探测门控与双流隐藏 | gt2先验、gt4/8采8组ratio阈值2.6、超时fallback、ngroups门和首波先packed、Params range/event汇合；一次调用可混用，两侧splits1，非when交集。 |
| graph/注册fastcall | variants.图重放与注册调用 | 同键第二次捕获且重读当前字节，dual/workspace/forced排除，失败永久直接启动；FASTCALL默认关、对象与标量身份、dual每次再probe。 |

输入solution.py::Model.forward须HND、非空cum_q、三保留槽None。仅CUDA且≥32MiB workspace按对象身份绑定，否则私有32MiB，C++按计划超容量再分配；非split tc不触workspace。构建按103a→100a(DSV4_TCGEN05)→非a择首成功，非a不探测dual。fused_combine默认0、tagged64-bit末CTA复用CombSmem归并，拒DQ>1/fp16 partial；PR cfg61/62强制双CTA M128并cluster交换，独立方案未展开；naive/测速/错值归因/dsv4_run_ptr不属生产。

auto精确次序见dsv4_kernel.cu::cta_plan/make_plan：满波mma先KC128/STAGES1的6/7/8，未满则HB64→32→16仅在增CTA时缩、平局少split；nchunk_max>4且base<sms向一波拆而不过波，base≥4却不足半波时允许每split≥64键的亚chunk；split≤128且受workspace硬界。末步STAGES1且仍不足波、solo/ring_fills/chunk_pads满足且不损CTA时换窄块深环4/5；6满波不回2。STAGES≥3超chunk_hi仍发空cp.async组，保持wait计数。

tc cfg90固定CK64/STG2/RD1/QP/REV/PREFETCH/TMA/MBA/QIS/QIS2/SX2，packed另IS预取索引到闲置KV环；源码bar_land与tmem_base_s同址mbar+4*STG，紧随ukey也侵入控制区（tc_attn_kernel对应2111–2115/2497–2515），packed同受影响，未修。forced tc+split用part_stride64原始O/mrun/lrun，sink仅combine执行。

dual的首波为(sms−8)*gt tokens，gt2免probe，gt4/8采8组阈2.6，超时回mma；ngroups≥2*(sms−8)且侧流/event/pinned可用才隐藏，余情况先probe再整批同流。Params.tok0/tok1/tile0均组对齐、两range split1，gt*index_width≤2560保证先跑packed合法；不是两份when交集。普通图排除dual/不足workspace/forced；fastcall默认关、dual每次重probe，失败永久direct。
