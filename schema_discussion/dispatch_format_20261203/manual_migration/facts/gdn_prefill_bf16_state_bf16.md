# gdn_prefill_bf16_state_bf16：事实去向

旧四组记录中两组包含多个独立开关，展开为十二条；组合仍直接绑定完整基线。

| old_fact | destination | review |
| --- | --- | --- |
| 固定入口、仅cu=None补元数据、可选三kernel链、无D2H、诊断不收录 | 本文/plan | 来源和host读取范围保留。 |
| 两完整设计与保守when、共享Contract/无from、GQA+segmented可达 | 本文/plan；designs；相容组合 | 完整实例不冒充全域兜底；三DESIGN区均本地，未造from关系。 |
| nullable元数据拒绝、core contiguous无copyback | 本文/plan；两plan Require | 保留Contract合法输入上的源码缺口，不以scope收窄义务。 |
| workspace/norm缓存跨流缺口 | 本文/plan；两plan Require | 同流覆写不等于跨流隔离。 |
| vt64 Lc1 stage0最终写回缺退休等待 | 本文/plan；variants.宽值块单行尾块/分段宽值块 | rank1读k0发生于唯一join之后；未修源码或借迁移宣称正确。 |
| 有限g/beta溢出、0*inf、尾扫描结合序、比较器路由缺失 | 本文/plan；两plan Math/Contract | Source only与全域误差边界保留。 |
| root单链、64-token块解、单hiBF16与FP32权威状态 | designs.root.yaml.summary；root全文 | 精确中间平面、PDL、网格、环深与final_state精度均留在正文。 |
| segmented两pass与仿射组合/回退 | designs.segmented.yaml.summary；segmented全文 | A无q/输出，C等A后组合重跑；G2有限转交、G>=3标量近似、空段a=1、sg0整链回退，阈值不是误差保证。 |
| 旧Chain表：VTT16 | variants.单链窄值块 | tile/grid/NPER/x2、KSPLIT、三槽/三通知/两预发、165016B、寄存器8192B与步距40联动。 |
| 旧Chain表：VTT64 | variants.单链宽值块 | tile/grid/NPER/x4、关闭KSPLIT及结合序、步距72、vph/swizzle、两槽/151696B/32768B、final暂存越界入stage_v508B保留。 |
| 旧Chain表：vt32三深 | variants.单链三槽环 | avg_chunks>=8、123024→171160B；初始化/相位/预发/退休槽联动，不只改depth数字。 |
| 旧Chain表：vt64迷你尾块 | variants.宽值块单行尾块 | 仅VTT64且Lc1、DU_0经rhh发布、直接o与rank1更新、省去平面/MMA；直接绑定root与segmented两完整基线，PASS_A仍不写输出。 |
| 旧Prep表：GQA共享 | variants.分组查询共享预处理 | slots_ub*H门、按KH网格、一次KQ/gram/qk/镜像、ratio头串行与vec扩容；可与分段同时组合。 |
| 旧Prep表：RATIO特化 | variants.分组查询双头锁步 | 2/3/8或泛型0、全头g/beta预取、>=4三相扫描、共享B碎片与双套sys/tinv。 |
| 旧Prep表：qhfast | variants.预处理网格次序 | Gseg1为真/分段为假，实际GX依GQA，单CTA/字节不变。 |
| 旧Prep表：KQTMA | variants.查询键直接取数 | skip_q与scratchq取消、四box/expect_tx和消费图像连动；条件排除l2norm/分段/vt16/PRE0。 |
| 旧Prep表：PRE0 | variants.首块等待前预取 | 应用vt16三槽后，预等待发KQ+v，单次expect_tx预告全部chunk字节，等待后仅补planes/vec；perm/l2norm禁用。 |
| 旧Prep表：LPT perm | variants.长请求优先排列 | PREP排序、等待后查表/载state0、稳定降序；补明源码分段n_idx=floor(blockIdx.z/G)、sg余数，不能在分段直接perm[blockIdx.z]。 |
| 旧段并行宽tile臂 | variants.分段宽值块 | 两MODE模板/网格、环深3→2及通知预取、b_seg128×64、全部vt64联动；Gw/Gc竞争门精确保留。 |
| 旧分派门相容关系 | variants.分派门相容关系及各condition | root/segmented替代；可选L2NORM排除KQTMA/PRE0；GQA正交；perm与分段门独立，148SM不共现不代表更大SM不可共现。 |

入口solution.py::Model.forward仅cu_seqlens=None时合成chunk元数据，host无D2H；已有cu却缺ci/co的Contract合法调用仍被拒，非连续core_out的contiguous临时无copyback。grow-only workspace/norm_cache仅同流复用，无跨流隔离。来源：gdn_kernel.cu::gdn_forward及宽尾块/final_state分支。

宽臂VTT64/Lc1最终stage0：唯一块join后各warp仍读stage_kq的k0，final_state直接覆盖该区，缺跨warp读退休等待，整体和两pass都受影响；迁移未修源码。有限g/beta可扫描/指数溢出，beta0不消除0*inf，尾零填扫描不保证与末有效值逐位同；hi平面及G≥3仿射近似无全域界，amax≤1e-3只查标量，空段a=1导致sg0回退的语义沿segmented Math。

selector全局T/N/H/HV与slots=ceil(T/64)+N保持；初选vt16为8HVN≤sms。宽/窄Gc/Gw、PRE0/KQTMA/perm/GQA均在新条目保留，通知计数、相位和槽归还与参数一同变化。KQTMA需真实workspace need加输入Q字节超过L2，非静态经验阈；perm与分段在148SM不共现不等于更大SM不可组合。
