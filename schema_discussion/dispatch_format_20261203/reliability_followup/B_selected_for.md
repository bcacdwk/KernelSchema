# 第一轮 B：selected_for 人工判定

2026-12-03，作者直接逐条阅读并用 apply_patch 修改，未委派。依据 [DOC0 选择条件与索引](../../../schema_docs/0.common.md#选择条件与索引) 第177行；56条均为实现事实描述，不是消费者择路指令，也不替代 plan.when。独立审阅待下一步。

23目录含十八 Wiki、四模板及只读 vector_add。56条中43条原样保留、11条分离样本/见证/未测说明、2条仅澄清定位，共改9份索引的13个 selected_for。未新增或删除此字段；fa4_prefill/root 与 vector_add 两节点的缺省保持。scope、summary、variants、plan/Version、PNG、历史 receipt 均不改。

| 类别 | 原条数 | 原样 | 分离事实 | 定位澄清 |
| --- | ---: | ---: | ---: | ---: |
| FMHA | 10 | 7 | 3 | 0 |
| GEMM（dense/grouped/masked） | 10 | 8 | 2 | 0 |
| Linear attention | 7 | 4 | 3 | 0 |
| MLA | 5 | 2 | 1 | 2 |
| MoE | 7 | 5 | 2 | 0 |
| Sparse attention | 9 | 9 | 0 | 0 |
| 四模板 | 8 | 8 | 0 | 0 |

以下按实际 plan 逐条记录判定，不以检索命中代替阅读。W 表示 schema_wiki/aka-cuda-operators-20261030/operators；T 表示 schema_template/examples；省略的后缀均为 .yaml。每个 W 算子的细节沿 [原 facts 目录](../manual_migration/facts/)中同名文件；四模板沿 A_R2_template_*.md 及 A_R3_templates.md。它们是历史事实来源，其中 designs/condition/basis 等旧字段名不作为现行文档标识。

| 目录 | plan | 判定 | 保留的实现事实及防误读边界 |
| --- | --- | --- | --- |
| W/fmha/fmha_bf16 | root | 原样 | _plan/fmha_tc_run 的 d128/NT64、TMA、单split、非DH2子域 |
| 同上 | split_kv_prefill | 分离 | tc预填充 splits_ub>1；跨库注册与一次host调用两kernel保留；移出例9 |
| 同上 | mma_sync_decode | 分离 | 短query选decode；本体非fused多split，同库combine；移出例2/5 |
| 同上 | tc_prefill_cpasync | 原样 | 无tensormap d64/NT128回退；窗口/短chunk及NH4限制是真条件 |
| W/fmha/fmha_fp8_per_token_head | root | 原样 | own cfg8；rows=64边界与base/短KV不切分均为代码条件 |
| 同上 | decode_split_kv | 分离 | d64/d128/d256的rows门；cfg4多split与归并另判；移出四例 |
| 同上 | tcgen05_prefill | 原样 | merged门、6144及launch_mypre；cfg39单split无workspace |
| W/fmha/fmha_mxfp8_qkv | root | 原样 | plan_geometry的tc、fused、CTA、mask与map条件 |
| 同上 | split_kv | 原样 | workspace/nsplit/base门；flat scan/GM/PSK等为所收实现限制 |
| 同上 | mma_sync | 原样 | compile的tcg_available=false；workspace不足回fused仍保留 |
| W/gemm/dense/bf16_nvfp4_gemm | root | 原样 | cc非10.3或未匹配use的真实w4a16回退，不因未测而删 |
| 同上 | umma_single_cta | 原样 | 前序门排除后的cfg28；119/144分配失败退ws10 |
| 同上 | pair_two_pass | 原样 | pairs门与ws13_big/wall的119去向，顺序仍回指facts |
| 同上 | pair_stream_k | 原样 | 176的K/末波门及wall竞争，非样本推导 |
| 同上 | split_k_reduce | 分离 | 前两组pair后sk_pick>1；148是源码常量；保留退ws10；移出见证与未测 |
| 同上 | weight_band_mma | 原样 | 小M族及SM区间条件、几何档位，未误称全设备同路 |
| 同上 | simt_warp_row | 原样 | cc10.3/M1与载荷门170/248；NB是实现实例值 |
| W/gemm/grouped/fp8_scaled_grouped_gemm | root | 原样 | engine0及D2H/同步失败回0；三个局部门保留 |
| 同上 | wide | 原样 | n%256仅必要门，六组门后1→2；2失败当前/后续回1 |
| W/gemm/grouped_masked/fp8_mxfp4_grouped_gemm_masked | root | 分离 | host解码优先；设备b1/b2、波次与5:7门决定宽/窄，全空窄；移出例号 |
| W/linear_attention/gdn_conv_mtp_bf16_state_bf16 | root | 分离 | gdn_forward与gdn_launch共同决定n/对齐/convTotal>160；移出八例归属 |
| 同上 | fused_single_launch | 分离 | <=160准备flags，launcher再判conv_vec；门限不保证驻留；移出0/5块数 |
| 同上 | warp_row_reduction | 分离 | vec1→v1 true，vec0差额，更强对齐另选；移出无v1实测 |
| W/linear_attention/gdn_prefill_bf16_state_bf16 | root | 原样 | Gseg=1；VTT32/avg_chunks/非GQA等限定plan实例，非实验样本 |
| 同上 | segmented | 原样 | 初选vt16后Gc/CTA/每段chunk及宽窄竞争门 |
| W/linear_attention/kda_raw_prefill_state_bf16 | root | 原样 | cadence/sms门；total_tokens<32的拒绝缺口不能省 |
| 同上 | prepare_chain | 原样 | 同selector为假进入，无engine的32-token下界 |
| W/mla/mla_absorbed_fp8 | root | 原样 | v1解析splits=1；workspace/items条件只是正文保守子域 |
| 同上 | split_kv | 分离 | v1解析splits>1；workspace上界及by_ws=0钳回1保留；移出六例/整算子计时 |
| 同上 | simt | 定位 | 补solution.py::_resolve_impl；v0强制/能力fallback与旋钮排除不变 |
| W/mla/mla_expanded_fp8 | root | 定位 | _PV_MODE=0写清；scatter/LPT/网格三门仍独立 |
| W/mla/mla_nvfp4 | root | 原样 | build_work_plan的auto在8192分uniform/balanced；root不兜底 |
| W/moe/bf16_fused_moe | root | 分离 | 源码expected/covered、分块候选及完整config_5键；移出冻结例6/采样通过 |
| W/moe/fp8_scaled_fused_moe | root | 原样 | I/R到wmode39/36及ds-major限制 |
| 同上 | split_k_decode | 原样 | wmode60两个I/R带及R>256独立前缀 |
| 同上 | mma_sync_fused | 分离 | wmode0及非10.3构建的MOE_NO_UMMA fallback；移出无ncu样本 |
| W/moe/nvfp4_fused_moe | root | 原样 | 非MEGA/R>1536→97，81另判；固定附属参数是实现配方 |
| 同上 | split_k | 原样 | 非MEGA/R<=1536→99；real_tiles/capture/T等避免误称全带81/fin4 |
| 同上 | mega | 原样 | 空路由捕获优先92；非空重放仍算direct且无全域背书，属必要防误读 |
| W/sparse_attention/dual_cache_latent_bf16 | root | 原样 | cfg2仅forced；auto满波不回2，不足波缩HB/split |
| 同上 | split_kv | 原样 | cta_plan的base/nchunk门，128/workspace上界及固定HB/CT子域 |
| 同上 | tcgen05 | 原样 | a构建、H与满波条件，gt1不切key |
| 同上 | tcgen05_packed | 原样 | gt/H/index_width及满波门；替代mma须splits1，probe另判 |
| W/sparse_attention/paged_indexed_latent_fp8 | root | 原样 | 排除split后单CTA；D576须tail |
| 同上 | split8_merge | 原样 | tokens/heads/topk门；空split与merge零行是防误读限制 |
| 同上 | cluster_m128 | 原样 | 非split、D576/H128；自带tail |
| W/sparse_attention/paged_latent_mxfp8_nvfp4 | root | 原样 | tc/use64均未选的cfg32 fallback，本体多split |
| 同上 | tcgen05_tmem | 原样 | use_tc优先及head/listn/CTA门；本体Heads64/nhb1 |
| T/fa4_decode | root | 原样 | _select_policy的Q4 global，mass16→S9是源码门，不是样本号 |
| 同上 | q4_cluster | 原样 | 同selector的Q4 cluster及S取值 |
| 同上 | q4_direct | 原样 | ceil(L/256)<=1→direct |
| 同上 | q1_global | 原样 | Q1 global；cluster/direct仍有真实组合，不让root兜底 |
| T/fa4_prefill | packed_persistent | 原样 | _flash_attn_fwd的B/波次门，精确式见既有请求映射条 |
| 同上 | split_kv | 原样 | _hd256_split_heuristic的波次/KV/partial预算，S5/smax32为本体 |
| T/gdn_prefill | root | 原样 | Model.forward固定M64，B1局部臂；不把M128可用当实选 |
| T/qsa_prefill | root | 原样 | 构造默认s_stages3；不存在两槽/三槽运行时分流 |

移出事实均保留在下列既有 facts；无需修改已绑定原件。FMHA BF16 的两行同时作为这些 facts 的当期小补充，补足原页只回指旧文的采样明细。除这11条外没有移出事实。

| selected_for | 移出的事实 | 永久落点/核对处 |
| --- | --- | --- |
| fmha_bf16/split_kv_prefill | 固定例9 main 8×9×4、combine 8×9×5 | [facts](../manual_migration/facts/fmha_bf16.md)“固定十例”及“split策略取值”；当期补充即本行；固定旧MD第58/102行 |
| fmha_bf16/mma_sync_decode | 固定例2/5为非fused实例 | 同一facts“tile几何与占用参数/ split策略取值”；当期补充：例2 splits37、例5 main 1×9×16/ combine 1×9×2，固定旧MD第59/102行 |
| fmha_fp8_per_token_head/decode_split_kv | cfg4 MAIN见2/4/5/6，2另为warp-per-row归并 | [facts](../manual_migration/facts/fmha_fp8_per_token_head.md)“固定 performance/ncu/result.json 的归属”原段 |
| bf16_nvfp4_gemm/split_k_reduce | M64/N8192/K2560得sk2；固定十shape未走cfg144 | [facts](../manual_migration/facts/bf16_nvfp4_gemm.md)“未知与受限边界/实验覆盖不是选择依据”原段；可达见证非实测 |
| fp8_mxfp4_grouped_gemm_masked/root | fixed0解码、4/7/9宽、其余窄 | [facts](../manual_migration/facts/fp8_mxfp4_grouped_gemm_masked.md)表“root选窄、when与实际selector不同” |
| gdn_conv_mtp_bf16_state_bf16/root | 除0/5外八例有NCU两kernel归属 | [facts](../manual_migration/facts/gdn_conv_mtp_bf16_state_bf16.md)“原范围事实/10个固定用例”原段 |
| 同项/fused_single_launch | 固定0/5的convTotal为160/128 | 同段；160门限另核源码，未从这两个样本推导 |
| 同项/warp_row_reduction | 固定例无v1实测 | 同段的performance无v1记录，及“warp_row_reduction的标量状态访问” |
| mla_absorbed_fp8/split_kv | 默认短query六例0/1/4/5/6/9；计时为整算子 | [facts](../manual_migration/facts/mla_absorbed_fp8.md)表“slab及CTA目标”原行逐组含六例；末段限定默认v1 |
| bf16_fused_moe/root | 冻结例6 T1536/H2048/I768/E128，block_m128且采样通过 | [facts](../manual_migration/facts/bf16_fused_moe.md)“root身份config_5”原段；expected96/covered≈105.8仅是该例计算 |
| fp8_scaled_fused_moe/mma_sync_fused | S路径无scored ncu样本 | [facts](../manual_migration/facts/fp8_scaled_fused_moe.md)末段“证据边界” |

固定实现定位由现有 META_DATA.Source / facts 核对。提交全号：多数新算子 `484902855fe7be82a74fe7c394503d1d7d222dbb`；mxfp8 FMHA、grouped GEMM、GDN prefill、MLA expanded、NVFP4 MoE、dual-cache sparse 用 `24d2b3d3ca9d4907c4e7efd9607cf78cfb1a52b2`；四模板用 `3d64ad35900a0e6a66d6f93da34108fbceba0daf`。需重读源码时通过 `git show <提交>:<Source同目录/文件>` 只读取证，不依赖正被用户整理的 kernel_wiki/gpu_wiki 工作树。

重点复核：GDN conv的solution.py:1946–1982决定vec/flags，:1712–1744及:1785后的四路分支决定launch；masked kernel.cu:2770–2801及:3361–3369；BF16 MoE dispatch.cuh:810–844/914–979/1469–1484与runtime.cuh:895/905，确认完整22项特化键而非按T1536硬选；MLA absorbed的solution.py:74–90与dispatch.cuh:140–188；expanded的solution.py:1690–1717/1855–1867/2008–2024；NVFP4的plan.py:323–349。FMHA补充的旧MD来源为 `ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_wiki/aka-cuda-operators-20261030/operators/fmha/fmha_bf16/dispatch.md`，原SHA在baseline中。

当期机器证据见 [B_checks.json](B_checks.json)。其基表是原 v2 manifest（SHA256 `e0af96989ce14d7400de2a862efd0dfa9a1b67c72446e99fcbce09cfd0797e77`），逐目录仅覆盖 dispatch 哈希，plan 哈希继承该固定基表且实际复验，Version另逐项核对。没有为索引增造Version。

current装配顺序：最终索引/逐条记录/只读检查 → B_checks → 十八份current。旧 revisions/acceptance 原值分别转存 historical_v2_revisions / historical_v2_acceptance，fields_v2 原元数据也只解释历史；新的 acceptance 为 author_self_check、independent_review=pending、runner_p6_receipt=false。current.files精确绑定各目录实际plan和索引，不含自身。B_checks不反向哈希current，不冒用旧R5审阅。

复查运行 `python3 -B schema_discussion/dispatch_format_20261203/reliability_followup/B_verify.py`；加 `--validate` 可重跑全23 raw、规范化预览和Template只读CLI（仅18 Wiki skip-hardware）。[B_before.patch](B_before.patch)只反向恢复9个索引与导航，current按保留字段复原，二者逐个对原v2清单的实际哈希。`/tmp/dispatch-reliability-pre-xunmoz3u`仅用于本轮差异核对，不是永久来源；复查脚本不读取它。

测试记录只证明所绑定字节的作者检查，不替代56条事实的人工判断。未运行任何Extract、模型、业务阶段或GPU；独立验收由下一步只读进行。
