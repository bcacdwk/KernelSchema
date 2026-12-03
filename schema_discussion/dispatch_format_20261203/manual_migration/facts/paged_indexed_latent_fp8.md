# paged_indexed_latent_fp8：事实去向

三份 plan 未改；旧 tail 对应新 tail，未新增独立方案。

| 事实 | 当前可验证落点 |
| --- | --- |
| 路由及覆盖 | launch.cu::s4_tc_forward与三条selected_for；先split（T≤32、H≤64、topk≥1024），再D576/H128 cluster，否则m64。六kernel入口由三正文与tail覆盖；族覆盖不等于各when覆盖。 |
| ABI | root Contract；page映射为物理行，page_size透明，两个caller scratch不入扩展；split partial/stats每调用at::empty、同流消费。out=None与T=0均候选额外防御，不扩张任务域。 |
| 数值差异 | root/split的Math是−8、256倍预缩放与量化前sum；cluster无−8，用max滞后≤8与量化后概率质量sum。不得照抄。 |
| cluster角色/映射 | cluster_m128 的Role、Storage、Require及CORRECTION/QK/PV/LOAD_K/LOAD_V；实际八角色，源码头“七角色”合并了两个独立环生产者。M128折叠由warp选S列半区，O读坐标不含n_half，store才用z=n_half*4+box；与m64的lane分半不同。 |
| tail差额 | dispatch尾项；kernel_m64.cuh的S4_ROPE及kernel_m64.cu、launch.cu。Q尾偏移191104，KV尾199296+stage*16384，与原empty同寿命；每load warp分8组额外gather4，QK加4段后才commit。128B box超逻辑64B部分由源注释说明零填充，PV不读尾。 |
| 无效残迹 | 原文列的sink种子、else-if-0装V、v_col、弃读TMEM、未使用seed/pair屏障及padding均有源码位置；不建模为动作。m64仍把未用1536B交换区计入191104B资源，cluster则实际使用同名区。 |

零tile限制已有正文Forbid：m64的SOFTMAX逐tile stats到达为0，而CORRECTION无条件等待；QK首tile等永不生产的k_full，LOAD下一item又受q_empty阻挡，排空s_empty亦无到达。cluster同构且PV/LOAD_K相关，不能以inv_sum=0的数学分支证明活性。split例外：cuda_primitives.cuh::s4_split_has_work在生产与消费统一过滤空split，merge重算同一谓词、不读未写partial，零行由merge生成。input.py构造active_topk≥1，Contract seq_lens下界0却可触发限制；本次不修源码或伪造全域保证。

ACCEPTANCE.json/PRECISION.md记fixed/domain各20/20采样：shape4 cluster两seed各67108864元素零失配；shape6 split+tail各4/6元素超差、均≤786。它们旁证被测组合，不能覆盖零tile。
