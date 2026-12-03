# A/R3 交接：手工短索引、canonical 与最终预算

本轮主代理直接apply_patch，未启动下级代理。独写common、Template及A9索引/current/facts；B9只读测量并通过既有任务消息协调。先手读完A剩余五项并写事实迁移，再手工压缩A全9与四例；未改A24 plan、模板9 plan/PNG、历史证据或baseline。独立验收仍待R5，A9 current不得当作Runner P6 receipt。

四例+A9的物理Unicode字符从149048降至43350，UTF-8字节从235074降至61708。全22从286382降至77245（减少73.0%）。FA4 prefill为4377→3756，decode3917→3035；R2稿分别8439/7080。七设计GEMM为31658→8248，R2稿21863。物理行有增有减，YAML结构行不冒充正文缩短指标。

**冻结预算与校准。** 以解码Unicode码点和splitlines计量，保留空白；普通字段200字符/6行，scope480/8，design或variant单条累计600/24，包含动态名称/文件键/每次对象引用。12条/10000总量仍软。短稿普通字段p50=28、p95=103、最大185；scope p50=267、p95=304、最大387；单条p50=269、p95=423、最大492。200用于一个短说明，480容纳边界及统一来源，600容纳差额/条件/依据和必要多基线定位；在去重后预留有限编辑余量，未按R2冗稿最大值定限。全部22无超限。逻辑行硬限为保值多行/多基线留空间，与物理折行无关。

**接口。** `tools.schema.read_task_snapshot/validate_task_snapshot/normalize_dispatch` 等入口保留；strict结构/快照新增硬预算失败，`measure_dispatch`仍可测超限草稿。budget_notices兼容可选编辑hint，但不能豁免硬限。canonical让普通安全键/文本plain，必要时引用，真实多行优先literal block，逐值保留折行/空白/尾换行且幂等。MD原样兼容，plan/index分类、future checked/unresolved与有效from检查仍严格。MAIN既是step又是role的引用改为Step::MAIN，未放松对象解析。

**事实去向。** [crosswalk](A_R3_fact_crosswalk.json)逐项列139个旧标题→150个当前条目：A保留62条Wiki+14条模板；B的GDN4→12和NVFP4 MoE5→8是复合旧表展开，依据B facts只读核对。完整机制留未改plan，重复来源只交代一次，细节落固定旧文/源码或可访问facts。A新五份facts在同目录facts下；旧四项补充见[facts/A_R3_compression.md](facts/A_R3_compression.md)，四例见[facts/A_R3_templates.md](facts/A_R3_templates.md)。没有用scope容纳旧全文；没有把可用、实际选中、已经测量相互替代。

**验证。** Template166项单测通过：包括字段/scope/单条恰限与超1、逻辑行、动态键、alias/merge与折行不可绕限、soft条数/总量、保值幂等，以及既有10/11节点、双索引、继承/future、CLI事务漂移/中断回滚。新测试曾误写换行夹具，修复后全量重跑，最终日志见[A_R3_unit_tests.json](A_R3_unit_tests.json)。A13严格原值+规范化预览+CLI只读均通过、canonical零差异，Wiki显式--skip-hardware；日志/代码身份在[A_R3_checks.json](A_R3_checks.json)。历史93与45证据从固定提交核恢复，12receipt及26占位集合/字节不变。A9 current精确绑定当前plan/index、Version、facts、规则及检查，原current/receipt含归档链仍追溯固定提交。篡改字节使清单失配的检查见[A_R3_manifest_check.json](A_R3_manifest_check.json)。

**22份测量。** [JSON](A_R3_measurements.json)逐字段/单条同时保存raw与preview统计、物理SHA、UTF-8字节、Unicode字符/逻辑行、旧MD词法分节、事实去向及分布。旧MD没有YAML解码字段，旧分节统计保留Markdown标点和空白，未伪造等价字段。下表为该文件摘要，字量均对最终字节。

| 索引 | 旧→新Unicode字符 | 旧→新UTF-8字节 | 旧→新物理行 | 新解码字符/逻辑行 | 普通字段最大 | 单条最大 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fa4_prefill (A) | 4377→3756 | 6923→5280 | 59→89 | 2899/78 | 109 | 391 |
| fa4_decode (A) | 3917→3035 | 5763→4103 | 44→65 | 2392/58 | 124 | 427 |
| gdn_prefill (A) | 2690→1390 | 4056→1988 | 29→24 | 1155/19 | 185 | 426 |
| qsa_prefill (A) | 954→747 | 1552→1107 | 19→16 | 592/12 | 78 | 243 |
| fmha_bf16 (A) | 25621→4929 | 40100→7041 | 114→95 | 3980/84 | 153 | 482 |
| fmha_fp8_per_token_head (B) | 25755→4634 | 37788→6344 | 107→96 | 3683/82 | 118 | 377 |
| fmha_mxfp8_qkv (A) | 11069→5881 | 16418→8186 | 98→128 | 4629/109 | 136 | 423 |
| bf16_nvfp4_gemm (A) | 31658→8248 | 51474→11620 | 164→173 | 6521/154 | 156 | 492 |
| fp8_scaled_grouped_gemm (B) | 7497→2292 | 10737→3416 | 66→55 | 1749/46 | 111 | 273 |
| fp8_mxfp4_grouped_gemm_masked (B) | 20163→5168 | 32274→7725 | 121→126 | 3904/109 | 113 | 289 |
| gdn_conv_mtp_bf16_state_bf16 (A) | 13574→3425 | 22790→5117 | 67→72 | 2711/63 | 119 | 377 |
| gdn_prefill_bf16_state_bf16 (B) | 8595→4920 | 12567→7083 | 67→121 | 3721/107 | 120 | 331 |
| kda_raw_prefill_state_bf16 (A) | 14293→2033 | 22298→3017 | 54→35 | 1681/29 | 167 | 401 |
| mla_absorbed_fp8 (B) | 16023→2851 | 25748→4293 | 55→61 | 2235/54 | 105 | 387 |
| mla_expanded_fp8 (A) | 4693→1935 | 7483→2845 | 53→41 | 1531/34 | 113 | 282 |
| mla_nvfp4 (A) | 9234→1572 | 13839→2186 | 53→27 | 1313/21 | 174 | 456 |
| bf16_fused_moe (A) | 9136→1915 | 14047→2754 | 57→36 | 1567/29 | 143 | 382 |
| fp8_scaled_fused_moe (B) | 25190→4869 | 39589→7153 | 107→115 | 3726/101 | 103 | 358 |
| nvfp4_fused_moe (B) | 10870→3943 | 16432→5791 | 74→93 | 3019/83 | 118 | 382 |
| dual_cache_latent_bf16 (B) | 8794→4067 | 13390→5880 | 76→98 | 3097/87 | 103 | 353 |
| paged_indexed_latent_fp8 (B) | 14447→1151 | 22451→1767 | 39→22 | 916/19 | 110 | 374 |
| paged_latent_mxfp8_nvfp4 (A) | 17832→4484 | 28331→6464 | 76→90 | 3593/77 | 146 | 398 |

**交给B。** 已直接通知Helmholtz（01a23a94-4de0-76f3-b322-b0334c6317a0）候选、canonical通过与最终阈值/规则SHA；B自修其9项，A不越权。A9 current齐备后已通知其核18/48/18及全导航；B消费者/Extract纯函数白名单由B自己的记录负责，不混入A测试数量。R4/R5若改任一产品字节，须重绑受影响current并独立复验。

未运行Extract CLI、模型/P1–P6、runner、实际恢复/发布或GPU；未建立全域数值/性能保证。
