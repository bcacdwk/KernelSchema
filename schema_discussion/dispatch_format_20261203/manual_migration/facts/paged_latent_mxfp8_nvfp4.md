# A/R3：paged_latent_mxfp8_nvfp4 事实去向（作者自审，待独立验收）

手读旧范围、两设计与九变体。历史：`git show ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_wiki/aka-cuda-operators-20261030/operators/sparse_attention/paged_latent_mxfp8_nvfp4/dispatch.md`；../baseline.json固定哈希。源码短名相对两plan META_DATA.Source的candidate（484902855fe7be82a74fe7c394503d1d7d222dbb）；两plan不改、无from。

Contract已定义cache记录528/288、extra配对、空选择零/+inf、原位out与新lse。plmn_forward校验连续dtype/shape、head512、head数%32、cache元素<2^31、ceil(budget/NT)≤4，实际入口比Contract宽但索引不扩域。扩展按candidate源码/flags哈希缓存；三个smem/use_hb64诊断绑定不被forward调用。

证据限制保留：最新版原题回执及最终题目哈希未确认、外部比较器与逐输出误差回执缺失；source-only atol=.01/rtol=.05不等于可补造默认公式。NCU最终配置6/10达标，0/1/3/9超限且有2026-10-25性能例外；ACCEPTANCE含每侧20样本、PCCP/CPPC顺序、kernel_count/sum/ratio/设备/时钟，SUMMARY只计GPU kernel、不含CPU/编译/copy-engine。机制级A/B原始回执缺失，注释转述不可独立验证。nsm/smem_per_sm运行时查询、固定源未给值；shape2属路径边界，不能固定SM数。

两个plan分别论证fp16与bf16操作数；源码称e4m3×ue8m0仅4位、e2m1×e4m3仅7位，解码精确而概率bf16少3位，混用f16/bf16会trap；不是全域精度证明。root ex2.approx与tc主核ex2.approx.ftz都无版本匹配误差界，tc combine仍复用root ex2，Arithmetic.Approx保持unknown。

| 旧条目→新同名条目 | 保留的差额、联动与详细去向 |
| --- | --- |
| HB=64/NT=512 几何 | head_block/worker减半、16warp、smem及常驻变1；线程主序改变求和顺序，budget>NT不能称逐位。kernel_mma.cuh、launch.cu::use_hb64_shape；旧节保留q/p/reduce槽33280→66560/4608→9216/576→1088、smem105024→143424加预算项、per从2变1、完整one-round/depth/5比6选择门 |
| 窄 combine 几何 | 一CTA/head串行split、跳-inf与零权、取消four-split batch；仅mma家族。kernel_mma.cuh combine；旧节保留shape8可达推导与两kernel回执 |
| splits = 1 直写 | 仅mma：撤partial/COMBINE/Handoff，MAIN做sink归一及零/+inf；tc永远partials→combine，不能套用 |
| split 扇出与路径选择规则 | tc→cfg64→cfg32三级门；mma按nest而tc按listn。launch.cu::plmn_forward、kernel_mma.cuh::plan_splits；旧节完整cost/minchunk/cpa/best_one_round和tc最小depth再整除公式；nest依赖input.py pages=sum(counts)+2只影响扇出，不能当结果前提 |
| Heads=128 实例 | 512TMEM的末64输出维转tail寄存器，PV=256+192+64且tail每chunk复位；q/p/score/staging联动。kernel_tcgen.cuh::launch_heads；旧节q131072/p16384/smem217088、staging133120>131072、16fp32/thread与shape0条件见证 |
| 双 64-head CTA 配对 | H128且BS*4≤nsm取nhb2；绝对head、局部staging、peer键bs*nhb+hb联动；一波split预算减半但gather重复。源码注释BS3/8/12/32赢、48输，无原始A/B |
| 融合式 split 归并 | 撤独立COMBINE，自份留q_slot、peer读global，release报到/acquire等齐，最后CTA归零；q_slot寿命延长、2*BS*nhb int32跨调用零初态。host强检同驻留和每SM一CTA，64head另需splits*512≥64*32；数学沿用plan，不复制归并公式 |
| 启动结构：CUDA 图复用与录图时直接双 launch | 非融合且未录图缓存两节点依赖，lse指针每次补丁；录图直接双launch，root不建图。kernel_tcgen.cuh::launch_heads；旧节完整key含全部地址/形状/device/stream/splits/nhb/po/ml；descriptor/设备属性缓存均不缓存数值，restore输入后仍重读 |
| cp.async Q 搬运 | descriptor查找/编码失败，16B cp.async写同SW64、越界补零，expect_tx改wait_group0，bf16/MMA不变；缓存键(q,H,BS,device)，与首chunk解码重叠 |

短索引保留关键选择与同步前提，容量明细和固定回执不重复堆入scope/summary/basis。
