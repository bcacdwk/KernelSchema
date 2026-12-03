B 路影响评估（2026-12-03，仅调查，未实施）

结论：新任务可以以 `dispatch.yaml` 为唯一最终目录，但必须先把“任务目录 artifact”与“完整设计 YAML”分开，再处理阶段语义；全局改扩展名会误计节点、误解析、误授权或误删文件。协作前提为：目录不计入完整设计上限，最终只有一个权威目录，既有成品及其证据不改签。

本轮只读 extract Python、内部阶段/角色/操作提示、相关测试，以及 wiki 算子文件和本地 `.extraction`；未读任何入口 Markdown、docs/template 源码、其他模块或历史 discussion，未跟随提示中的外链。下文路径缩写：`E = schema_extract/tools`，`P = schema_extract/prompt`，`W = schema_wiki/aka-cuda-operators-20261030/operators`，引用均为仓库相对路径及行号。

实际阶段边界如下；不能把真实 P5 合并成“P4 后直接最终检查”。

| 环节 | 已有责任与迁移约束 | 关键依据 |
| --- | --- | --- |
| P2 | 写目录草案及 root 的 Source/Dispatch；回执 `plan={id,instance}` 选定含 root 最多 10 个具体设计。未来节点可仅计划，不能伪造链接、对象定义或已成立的共享。新目录也要支持这种未落地状态。 | `P/phases/02_dispatch_draft.md:13`、`:20`、`:36`、`:40`；`E/artifacts.py:174` |
| P3/P4 | P3 完成 root；P4 只写目录，正式记录只能绑定真实完整基线。P4 `plan={id,wait_for}` 恰好覆盖 selected 非 root，禁止自依赖/环，不能改 P2 实例。 | `P/phases/04_dispatch_plan.md:13`、`:18`、`:33`；`E/artifacts.py:206` |
| P5 | 每个非 root 实际创建、写作、独立审阅；目录只读。`wait_for` 管首次派发，实际 `from` 来源的当前批准持续有效；本节点可合法本地化，不能把 P4 共享意向当真实内容依赖。 | `P/phases/05_branch.md:7`、`:19`；`E/stages.py:265`、`:294` |
| P6 | 新 reviewer 先审全部最终内容；必要时才授权 worker 修目录/非 root 指定字段并再审。实有设计集合必须等于 selected，无仅计划记录；单 root 跳过 P5，仍经 P4/P6。 | `P/phases/06_final.md:7`、`:15`、`:18`、`:31`；`E/artifacts.py:430`；`E/tests/test_stage_flow.py:210` |

`partial` 的实际边界是阶段快照、预览与已检查子集：P1/P2 不要求未来 Design 完整；P4 严查 root；P3/P5 解析当前节点及所需 provider；P6 才检查全目录。`checked_nodes/excluded_nodes`、selected、planned/missing 不能被统一的“YAML 可解析”替代。P2 worker 预览还明确返回 `awaiting_proposal`，并不表示 raw 已通过选择验收。见 `E/artifacts.py:655`、`:679`、`:278`，`E/reading.py:60`。

- 交接示例（建议，非现状）：草案与成品均用 `scope`、`designs`（节点 ID→摘要）及可选 `variants`；选 root+branch 时先记 `designs: {root: <代表摘要>, branch: <代表摘要>}`，不增 pending/status。
- P2：提交时用既有 `proposal.plan` 的 `{id,instance}` 对照 designs 与实物；只有 root.yaml、尚无 branch.yaml，则 branch 仅获计划认可，root 也不因文件存在就被认作完整设计，未来对象/共享不获定义认可。
- P4：以已审 `selected_designs` 对照目录，此时 root 已完整、branch 仍可缺席；写作等待只留既有 `writing_plan`，variants 只绑定已完整基线，目录不再保存一套调度状态。
- P5→P6：P5 完成并独立审阅 branch，目录仍只读；P6 要求 designs 的键＝selected ID＝实有完整设计 ID（排除 dispatch.yaml），摘要/variants 均落到真实定义、scope 清除临时计划说明，必要修订经授权 worker 后再独立终审。
- 无 proposal 的 P2 预览：只做格式和当前阶段字段检查，保留 `awaiting_proposal`，不从 designs 反推已选集合，也不宣称选择一致性、目录完整性或最终交付已通过。

仅改 artifact 名即可保留原机制的部分：阶段文件策略、提示中的可写/只读路径、证据必引路径、P2 新增文件白名单、复制白名单及合成测试目录；应统一取受版本约束的目录名，避免散落字面量。主要在 `E/stages.py:20`、`:146`，`E/receipts.py:132`，`E/reading.py:33`，`E/store.py:1089`，`E/review_eval.py:174`；角色与回执提示也需同步（`P/roles/reviewer.md:52`、`P/operations/response.md:13`）。

以下必须改语义，不能归入上述机械替换：

- 文件分类：`artifact_inventory` 允许所有 `.yaml`，`_yaml_files` 把它们全部变为设计节点（`E/artifacts.py:224`、`:257`）。新目录须参与完整 artifact manifest/hash，但从设计数、selected、节点解析、`from` 图、设计规范化及 `checked_nodes` 中精确排除；新协议还须保留 `dispatch` 文件名，拒绝同名设计冲突，不能用宽泛 `dispatch*` 排除合法设计。
- 阶段目录校验：当前 `validate_index` 调用外部 Markdown 的 `_visible/_links/_HEADING/_design_rows/validate`，以“完整设计”与“仅计划”实现早期登记/未来节点和最终闭合（`E/artifacts.py:430`）。YAML 版需表达并校验这些关系，stage 来自可信 invocation；早期允许 selected 尚无文件，最终要求 selected=实有设计=正式登记，未知基线/悬空对象/计划残留失败。
- 写入与规范化：P2/P4 的目录权限、reviewer 只读、P6 显式 `revision_scope` 仍成立；目录可先保持 `fields:["*"]` 的整文件授权，不能因为扩展名变成 YAML 就获得设计字段权限。changed/wanted/affected_nodes 的后缀推导均须改分类，否则目录被要求有 META_DATA/版本，或被算作无法进入 selected 的 affected node（`E/artifacts.py:474`、`:536`、`:642`、`:920`；`E/receipts.py:568`）。
- 维护与回流：P2 准备工作区只保留 root+目录；合并会删除不在 selected 的 `.yaml`，直接改名会删掉新目录。P1 同步分支元数据也不能扫进目录。维护仍只针对 P1–P5、受 fields 上限约束，已交付运行禁止维护，维护批准不代替 P6（`E/maintenance.py:36`、`:99`、`:307`、`:350`；`P/operations/maintenance.md:3`）。
- selected 与 writing_plan：继续由 P2/P4 已审回执及签名管理；目录若镜像这些信息，必须校验一致，不能另建可独立漂移的调度账本。writing_order 不等于真实来源图，目录条件摘要也不能覆盖各设计真实 `when`（`E/artifacts.py:174`；`E/stages.py:265`、`:522`；`P/phases/06_final.md:19`）。

对 docs/template 只提出调用边界要求：extract 依赖的目录验证、`validate_documents`、`validate_resolved_file`、规范化/解析接口必须识别任务目录并保留阶段检查能力；尤其最终全目录 API 不能把它作为设计。独立展开视图与评估合成目录也经过这些 API（`E/artifacts.py:705`、`:715`、`:767`；`E/standalone.py:28`；`E/review_eval.py:178`）。本轮未检查外部实现，不声称其已支持新格式。

缓存、回执和发布不是“文件改名后沿用批准”：

- P2/P4 的 approval projection 是选择/写作决策，P6 的 projection 是全部文件哈希；原始 raw_manifest 同时保留。因此不能把早期批准提升为最终目录内容批准，也不宜让每次目录文案变化无差别推翻所有上游责任（`E/artifacts.py:739`；`E/store.py:605`）。
- checkpoint 身份包含路径→哈希、阶段、计划修订和输入指纹；approval 绑定 accepted receipt、调用身份、generation/签名及原始证据。新名字即改变证据主体，不能补改旧 receipt/checkpoint/hash 让它“通过”（`E/store.py:468`、`:501`、`:519`）。
- 解析器缓存按规则根/identity，运行验证缓存按固定输入/执行绑定；规则快照包含 extract 提示与代码。新格式必须进入新规则/协议身份。回放只重建派生工作区，并验证 original 字节；不能把旧 validated/缓存当新目录认证（`E/artifacts.py:45`；`E/runtime.py:22`；`E/snapshots.py:23`、`:149`；`E/runner.py:183`、`:561`）。
- 发布要求 ready、当前完整独立 P6、无未结事项，并再次核对精确 selected 集合与完整检查；生成 `.extraction/receipt.json`，原子发布到新目录，同目标只接受完全相同 manifest 的幂等重放。新目录必须进入 proof.files，且不能进入 design_sources/checked_nodes（`E/runner.py:321`；`E/publication.py:41`、`:71`、`:104`、`:138`）。

哈希影响也要分层：若仅转换目录、设计正文及解析语义不变，设计 raw hash、Version、区域/有效内容身份与实际来源 manifest 应保持；任务 artifact manifest、checkpoint、P6 全文件主体和新交付 proof 则改变。不能为目录换格式批量升设计版本，或用“设计哈希没变”主张整个新交付已获旧 P6 批准（`E/artifacts.py:348`、`:739`）。

wiki 全量轻量盘点以精确文件名和直接算子目录计数；没有把 `META_DATA.Dispatch`、FP4/FP8 等邻近名称当新入口。

| 范围 | 按算子 | 按文件 | 哈希只读核对结果 |
| --- | ---: | --- | --- |
| 已有成品 | 18 | 48 份设计 YAML（18 root+30 非 root），18 份 dispatch.md；dispatch.yaml 为 0 | 18 个均已有 MD 索引 |
| 本地原 receipt | 12 | 登记 45 个文件＝33 YAML+12 MD | 9 算子共 11 文件与原哈希不同（9 YAML+2 MD）；其余 3 算子全匹配 |
| current 清单 | 15 | 登记 49 个文件＝34 YAML+15 MD | 49/49 匹配，登记集合与对应目录实有集合一致 |
| 无现成索引的占位目录 | 26 | 每个仅 .gitkeep | 不计成品、设计或既有转换对象 |

两种清单重叠 9 算子，不能相加成 27。仅本地 receipt 的 3 个为 `fmha_bf16`、`bf16_nvfp4_gemm`、`fp8_scaled_fused_moe`，均与原登记匹配；仅 current 的 6 个指向历史归档 receipt，本轮未进入 discussion 读取，故“12”仅指 wiki 内原回执。18 成品均有本地 receipt 或 current，未发现两者都缺失者。

15 份 current 均显式 `runner_p6_receipt:false`；它们登记当前字节与有限来源审阅/只读结构检查的证据，不能当 Runner P6。9 条指向本地原 receipt 的历史指针哈希全部匹配；6 条归档指针不作已核验声明。代表证据：`W/linear_attention/gdn_conv_mtp_bf16_state_bf16/.extraction/current.json:152`、`:194`，对应 `receipt.json:177`；`W/fmha/fmha_mxfp8_qkv/.extraction/current.json:28`、`:56`。

原 receipt 的不同哈希不等于本轮发现成品失效：这些差异已有 current 区分现行证据。本轮只核对字节/清单，不重审其语义结论。既有 MD、设计 YAML、原 receipt、current 及其证据指针全部保留；不得把新 YAML 塞进旧目录后重算原 hash，也不得把 current 的 false 改成 P6 批准。若未来转换旧成品，应输出另一个候选版本，经新验收建立新证据，旧交付保持原样。

最小迁移顺序建议如下：

1. 先固定新目录的格式版本与 artifact 类型，在可信运行材料/规则身份中绑定；用“旧协议+dispatch.md”识别旧运行，用“新协议+精确 dispatch.yaml+格式校验”识别新运行。最终二者并存或缺失均失败；P1 尚未建目录按阶段处理。不从 `current`、历史 P6 标签或文件后缀单独推定新批准。
2. 先打通统一分类、stage-aware 目录检查及外部 API 边界，再改权限、规范化、维护剪枝、evidence/affected_nodes、最终集合门禁；随后同步提示、fixtures、回执材料和发布 proof。保持设计 selected 上限及身份/实际共享规则，不迁移成另一个调度系统。
3. 只对新运行切换新规则快照，旧运行继续冻结的 MD 协议，新旧只读识别可并存；新运行单写 YAML，不永久双写。涉及提示/格式语义的切换不能伪装成 executor-only 修补，后者只许 extract Python 变更（`E/executor_repairs.py:50`），当前 runtime 也拒绝混入 semantic_revision/imported_draft（`E/runtime.py:110`）。
4. 新流程试点和下列验收通过后再扩大新任务覆盖；不批量重签 wiki。最终独立 P6 和新 manifest 验证完成才发布新目标，已有目录继续遵守 no-replace。

不建议把“暂留草案 MD”作为默认迁移路径。若短期只能保留 P2–P5 的 MD，必须在新协议中定义一次明确的候选转换事务、记录源/目标字节并重新独立 P6；最终目录只留 YAML，旧 MD 只留原历史 checkpoint。现有权限仅允许 P2 新增目录且禁止删除 artifact（`E/artifacts.py:548`），不能让 P6 worker 或发布函数顺手改名。其代价是两种阶段解析器、跨格式证据和转换授权/失败恢复测试；仍要实现 stage-aware 边界，不能靠保留 MD 省掉这些工作。

试点使用隔离副本或新输出，既有 wiki 不动：先用 `mla_nvfp4` 单 root 检查 P4/P6 仍执行，再用 `gdn_conv_mtp_bf16_state_bf16` 的 3 设计和真实 `Math_reshape.from:root` 检查 P5/共享，最后用 `bf16_nvfp4_gemm` 的 7 设计检查集合与目录记录。定位：`W/mla/mla_nvfp4/dispatch.md:28`；`W/linear_attention/gdn_conv_mtp_bf16_state_bf16/dispatch.md:19`、`fused_single_launch.yaml:9`；`W/gemm/dense/bf16_nvfp4_gemm/dispatch.md:60`。未来节点和 10/11 上限用合成 fixture 补齐。

可操作验收项（以下均为建议，未执行）：

- 扩展 `E/tests/test_artifact_transactions.py:75`、`:457`：10 设计+目录仍为 10，11 设计失败；额外/双格式目录失败；P2/P4 future 无实体可过、伪正式绑定失败；同样快照在 P6 缺文件或留计划必须失败。
- 扩展 `E/tests/test_prompt_materials.py:79` 和 `E/tests/test_stage_flow.py:210`、`:234`：覆盖 P2 awaiting_proposal、P4 root 只读、真实多源 P5、单 root 跳 P5 但进入 P6；目录既不计 checked/excluded 设计，也不进入 from 解析/规范化。
- 扩展 `E/tests/test_artifact_transactions.py:471` 和 `E/tests/test_maintenance_receipts.py:123`：授权目录整文件写可过，P5 越权/reviewer 写/root 越界失败；P2 回流、P1 同步与 selected 缩减后目录仍在；旧 plan/旧审批不能被维护或重试认可。
- 扩展 `E/tests/test_current_delivery.py:26`：新 proof 包含目录哈希、design_sources 不含目录；篡改目录/使用旧 P6/混协议缓存失败；原子发布后中断重放仅登记一次，目标冲突不覆盖。另覆盖 `standalone` 与 `review_eval` 调用的新目录兼容，不把格式迁移当重审成功。
- 迁移前后重复本轮 wiki 清单/哈希核对：18 成品的 66 个正文文件、12 receipt、15 current 共 93 文件逐字节不变；保留“原 receipt 9 算子/11 文件差异、current 全匹配”的原始分布，不以重算旧回执消灭差异。

主要风险依次为目录被当设计或被维护删除、草案被当最终完成、权限随扩展名扩大、旧证据被错误继承、长期双权威，以及 MD 中取舍/未展开方案/来源限制在转换中丢失。已做的是限定范围源码/测试抽查、全部 extract Python 与内部提示的轻量检索、wiki 文件枚举及本地 JSON/实际 SHA-256 交叉核验；未运行测试套件、schema 检查器或抽取/发布流程。
