# A/R3：kda_raw_prefill_state_bf16 事实去向（作者自审，待独立验收）

手读旧范围、两设计、三参数记录。历史：`git show ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_wiki/aka-cuda-operators-20261030/operators/linear_attention/kda_raw_prefill_state_bf16/dispatch.md`；../baseline.json 绑定原字节。源码短名相对 plan META_DATA.Source 的 candidate（484902855fe7be82a74fe7c394503d1d7d222dbb）。两 plan 不改，无 from。

- solution.py::Model.forward 是唯一入口；runtime 仅JIT/工作区缓存，problem 是对照。output缺省新建，beta跨步/未对齐先 aka_kda_pack_beta 值不变打包；initial_state就地更新，use_state_indices=0、use_initial_state/store_final_state=1；scale用 `scale or 128**(-0.5)`，关闭ABI用占位。
- selector 见短索引的 root.selected_for；sms 是查询值，来源没有固定数值。声明域 cadence∈{0,32,64,128}；cadence>0 时仅比较2*request_count*head_count与sms。selector真但total_tokens<32被EncodeBetaTma拒绝，是覆盖缺口，不缩Contract；prepare没有此下界，其capacity/grid校验在域内满足。
- 入口要求capability(10,3)、CUDA bf16、batch1/key_dim128、指定张量连续、四flag真、lower_bound<0、cadence非负且%16=0；checkpoint开启还校验dtype/连续。域外cadence16/48只能chain。固定例两族覆盖是按48<sms<192推导，原回执未逐样本标支路，不宣称逐例实选。
- root REALIZATION.Forbid/Prefer 已承载死代码与残留：cu_chunk_offsets两处源文本加载本身无宏守卫，因下游tape消费者关闭才消除；第三处受守卫。STORE_BACKWARD_TAPE/SPLIT_WORK_ITEMS=0；checkpoint区域偏移228352超227968B，不得激活；空beta_prefetch/aux_mma、只初始化barrier与未用phase均非活跃机制，checkpoint由COMPUTE直接写。
- prepare 的16-token因子化、编译特化、capacity/rank区间、chain的cadence/16、自然请求序和五因子交接均在 prepare_chain plan；缓存键(total,heads,sequences,device,stream,engine)及顺序同流复用不构成Contract输出。

| 旧条目 | 新索引及详细落点 |
| --- | --- |
| beta TMA 缓冲来源 | root局部参数；head%8不整除改补齐，PREP动作不变。host_helpers.cuh::PackBetaForTmaIfNeeded 与旧同名节保留token/head补零公式。engine实际需32token，域内只有head12需补齐且采样覆盖未知；chain只直绑入口归一后的beta，head12的432B box依赖640B间隙（声明槽256B），见prepare_chain.REALIZATION.Require，不能移植engine补齐分支 |
| 请求处理顺序 | root ORDER 参数；默认sort_by_length=1按长降序/同长下标升序，0仅可用未实选；MAIN映射不改。chunks/chunk_to_seq无消费者；chain无ORDER且恒自然序，不列作受此参数影响的基线 |
| 状态槽跨步与索引间接 | root状态寻址参数；当前0要求恰request_count槽与紧凑stride。非0才允许更大池，必须同池容量、连续槽内、stride/基址16B对齐、int32索引及aux不重叠；完整校验在host_helpers.cuh::ResolveAndCheckServingStatePoolForDtype与旧同名节。chain共用host校验但device固定seq_idx，索引参数只在签名且Forbid钉死null/0，不能宣称可开间接 |

长角色/存储/每条MMA复述删自索引，其定义仍在未改plan。新scope保留服务缺口、索引间接限制、样本边界。
