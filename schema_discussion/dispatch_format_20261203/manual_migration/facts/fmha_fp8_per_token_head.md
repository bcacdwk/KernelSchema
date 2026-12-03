# fmha_fp8_per_token_head：事实去向

三份 plan 未改；旧九条与新九条对应，组合条件未扩大 when。

| 事实 | 当前落点及核对范围 |
| --- | --- |
| ABI、shape、误差、FP16 溢出及未校验索引前提 | root 的 Contract/when/Math；decode 与 tc 各自 when/Math。page/g 的幂条件与 batch≤32 不得因 stale 的 fmha_forward 检查而宣称生产入口已校验；生产走 fmha_run/capture/replay。 |
| own split 规划及直写 | root/decode Work_schedule；rows==64 不经过 merged 门，B32/H32/q64 的 base512≥148 得 split1；B1/H4/q64/kv64 由短KV得split1。两类都省 COMBINE，不只是参数差别。 |
| 默认选择 | solution.py::_pick/_plan：rows阈值d64/d128=64、d256=32；merged要求rows>64且peer_ctas达36/128/64，d128短KV另放宽至msk≤512且peer≥12、msk≤1024且peer≥96。保守未测间隙留own。 |
| merged 驱动 | fmha_pre.cu::launch_mypre：slots=(D256?1:2)*sms，diag=2*msq≥msk，band=diag且slots≤grid_orig≤2slots。默认fold仅D256 band；D128 band走W8 persist；其余persist门4grid_orig≥5slots。 |
| own 分块/数值联动 | 新“自研预填充分块”“解码分块与数值替换”；fmha.cu::DISPATCH/launch_one与solution.py::_SPLIT_RES。smem=META_B+BM*(D+8)*2+2*WK*BN*(D+8)*2，需受232448B上限约束；cfg2无MT2。cfg5 STARVE仅decode，VSHIFT发布m−k保证下游免改。 |
| 两种归并及窗口 | 新“每行一warp归并”“块归并几何与窗口”；fmha.cu::build_params/launch_plan。WPR门使用各自BM，替代block；VF16只在need>8，低窗表默认不编译；两基线联动一次记录。 |
| tc局部变化 | 新static/fold/W8/F8QK/维度五条；tc正文的单launch、TMEM/mbarrier链不重复。W8不支持F8Q；D64 persist必须W8-96；D256 fold需同时取PIPE=false、512列TMEM和1 CTA/SM。 |

固定 performance/ncu/result.json 的归属：0/9 为 D128 tc F8Q=true（persist/static），1 为 D128 W8，7 为 D64 W8；2 是 cfg4+combine_w，4/5/6 是 cfg4+block，3/8 是 cfg5/3+block。root cfg8、cfg9/2、tc 所选 cfg39 persist、D64 static/D256 merged 均无该套计时。

可达见证不等于实测：cfg9为H8/Hkv2/D64、B1、q=kv64；cfg2为H8/Hkv1/D256、B1、q=kv8；cfg39 persist为H32/Hkv8/D128、B2、每请求q1024/kv4096，grid576、非band、满足persist；cfg39 static为同几何B1、q512/kv1024、grid160。solution.py所述domain配置未附套件，不能升级成覆盖证据。6144门位于4096平/8192收益的间隙，F8Q短normal类回退仍保留。比较器公式缺失，硬件占位及sms=148需以后登记后一并复核三个节点。

未展开方案和拒用依据仍可核：prefill_tc/ 是 v4.12 对照祖先，仅关MY_PRE或PF_FORCE可达，0.60–0.64是跨job比；cfg16/17 慢1.35–1.76倍，仅override；RT2P默认不编译，peer未附测量，但fmha_pre.cu的PF2注记确引其丢第二CTA的+22%代价，不能称全无测量；cluster split试验有rank地址污染、peer生命周期竞争，未交付；fused split-merge仅1<split≤32、dim-split cfg37把MAXS上限减半512，均opt-in。VF16 prefill在tiny分布超界2–2.5倍、PF2慢13.35%、NBSYNC的case9死锁、KSFOLD精度未测、VBF16工具链拒绝、WPR>1单调变差、SPLIT_FILL_WAVE收益被归并吞没、DIRECT的分布依据反转，均不得作为默认可用优化。出处为 solution.py/fmha_pre.cu 同名宏注记。
