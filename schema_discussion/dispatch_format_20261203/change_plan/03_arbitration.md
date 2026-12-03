# dispatch.yaml：决策前仲裁与五轮草案

2026-12-03，独立仲裁；核证仓库 `/home/shaohanyong.shy/KernelSchema`，HEAD `ef24b7f7b793cc5954e1bc14d65620f6ee82119d`。已读 [A 研究](01_authoring_template_research.md)、[B 研究](02_extract_wiki_research.md)、[旧讨论](../README.md)及两份 yaml_impact，按争议复核当前源码、提示、固定来源和 Wiki 哈希。本轮只新建本文，未实施、未启动下级、未运行模型或测试套件；以下是待决定的仲裁与编排草案，尚非正式执行计划。

**建议拍板：推进 YAML，工程契约在本稿收敛；旧 Wiki 先作隔离校准，不直接迁移正式入口。** 用户此前的“好的”及本次要求，足以把 YAML 作为研究和后续拟定方案的目标，不再重问 Markdown/YAML、字段拼写等问题；它们不等于授权扩大模块范围、发布新版或重签旧证据。A 的主要字段建议可采纳，B 的阶段与证据边界必须进入同一契约；A 的顶部入口切换不能早于消费者支持，B 推荐的“分批发布”也不能自动取代“暂不改旧”。

**只留两个用户决定。** 下面的推荐均等待确认，不是已获授权的写集。

| 问题 | 推荐答案及理由 | 改选的代价 |
| --- | --- | --- |
| 1．后续方案是否纳入已知 Design / Optimize / Workflow 的极窄兼容？ | **纳入。** 仅修已核实的目录发现、输入快照、交付集合、Optimize 比较、引用入口及相应提示/测试，使新版能沿已知使用链流转；不重构这些模块。否则顶部方法说明会指导用户交出执行工具拒收的产物。 | 不纳入也可完成 Docs / Template / Extract 和隔离试点，但必须明确这些执行消费者仍不支持 YAML 目录；不能宣称全仓切换，不能把新版交给这条执行链。后续另做接入。 |
| 2．这次拟定方案是否包含旧 Wiki 的正式新版发布？ | **不包含。** 保留全部旧成品、证据和默认入口；制作五个代表项的校准副本，并用新冻结规则完成真实 Extract 试点。这样既得到预算/可运行证据，也落实“暂不改旧”。 | 若要分批正式新版，推荐固定来源新建完整 P1–P6 run、另址发布，增加抽取和终审成本。若希望纯转换加有限人工审阅就正式收录，须明确接受新 current 的 **非 Runner P6** 承诺，并新增有限转换/发布能力与测试；现有 CLI 没有旧稿导入后只跑 P6 的捷径。 |

不再提供“18 项一次全迁”的并列方案：它没有本轮必要收益，却放大事实审阅、版本修订和发布失败面。问题 2 的两种正式发布路线也不能混称；若改选，需明确采用哪一种。仅调整版本目录名字不需要用户再决定。

**工程取舍：后续方案按这一套写，不再并列候选。**

| 项目 | 仲裁结论与理由 |
| --- | --- |
| 唯一目录 | 新协议单写 `dispatch.yaml`，旧协议保留 `dispatch.md` 读取。一个任务只能有一个权威目录，双格式报错，不按优先级选择，也不生成 MD 镜像。精确保留目录名，拒 `dispatch.yml` 别名及同名设计冲突；不能用 `dispatch*` 排除正常设计。目录不占含 root 最多十份的设计名额。 |
| `scope` | 可省；有排除项、未展开的独立候选或影响使用/证据理解的边界时必须写。省略仅表示没有额外范围说明，**不证明全域覆盖，也不让 root 兜底**。这一义务须由事实审阅核实，结构检查器不能证明“没有遗漏”。旧 MD 的范围章节要求不因此放宽。 |
| `designs` | 唯一始终必填的顶层映射，键是实际文件名（含 `.yaml` / `.yml`），值含必填 `summary`。最终键集恰好覆盖完整 plan 文件。文件名可直接定位且不再维护第二份 ID 表；Extract 内部仍用 ID，由适配层检查 ID、扩展名与文件的一一对应。关系确有用时并入摘要，不加 `relation/parent`。 |
| `selected_for` | **保留为 designs 项的可选短文本。** 摘要讲机制，真实选路单列，避免把“能承担”写成“会选中”。只有已核对的来源选路才写判别轴、去向及固定 selector 定位；没有实选事实就省略。已知且会影响选择的事实不得借“可选”删掉；变体自身的实选条件放在其 `condition`。不照抄复杂阈值，不替代节点 `when`，不从样本倒推 selector。 |
| `variants` | 无内容省略；有内容用“中文名称 → 记录”映射，不再重复 `name`。每条必填 `kind / at / delta / condition / basis`，kind 仅参数、局部、组合。条件和依据分开，避免一句笼统的“支持”混淆可构造、实选和已测。文本字段均为非空单字符串，不用字符串数组绕预算。 |
| 基线与证据 | `at` 为完整文件名 → 非空、去重的稳定对象引用列表，沿用 `owner::name` 或可唯一解析的既有名称，不用行号/序号。按每个基线的有效全文核对，覆盖真实 `from`；不存在或歧义必须拒绝。多基线共用一条 delta，由 condition 明说“替代搭配”还是“同时组合”，不按映射顺序推导。组合直接指完整设计，不能再当另一条的基线。basis 可写固定来源，原创设计可写具体推导和待验证判断，不强造实验依据。 |

固定键用英文，条目名与正文用中文；可选空项省略，拒未知键和注释。正式规范只在 `schema_docs/0.common.md` 收口，其余入口引用它。裁掉目录内的 version、status、pending、priority、default、通用 notes、新定位语言、自动选路器和变体 patch 执行器；不另建 JSON Schema 或永久研究台账。目录提供导航和差额，不能补齐未完成的 Design。

核证依据：`schema_docs/0.common.md:148` 已区分 when、selector 和样本；`:178` 已要求条件/依据；`schema_docs/6.realization.md:81` 已有稳定定位语法。`schema_template/tools/rules/symbols.py:463` 允许部分未解析语义引用，不能直接把它当新目录“对象已存在”的严格证明。正文相容性、必要联动和来源真实性仍须独立审阅。

**顶部入口与实际消费者必须同批成立。**

独立源码核证发现：`schema_design/tools/runner.py:272` 固定读取 MD，`:602` 固定要求 MD 交付；`schema_optimize/tools/runner.py:272` 同样固定读取，`:979` 拼接 MD 输入，`:1021` 比较 MD；`schema_workflow/workflow.py:95` 只把 root+MD 识别成 Schema 引用。Template 的 `tools/design_resolution.py:118` 又把所有 YAML 当设计。只改顶部 MD 或只修 Template 都不足以贯通。

若问题 1 采用推荐，极窄兼容必须覆盖上述入口的实际调用闭环，包括引用发现/复制、写作提示和权限、验收集合、变更判断及快照漂移检查；复用 Template 分类与目录 API，不另写一套解析器。新任务写 YAML，旧输入被读取或导出不代表自动获准迁移；旧运行仍服从其冻结协议。Implement 经 Template 的读取路径做回归，未核实的其他模块、外部仓库和消费方不列为已兼容，也不顺势扩写。

若问题 1 不采用推荐，common 和顶层 README 只能描述**新版限定模块/试点的适用范围**；`DESIGN_SCHEMA.md`、`OPTIMIZE_SCHEMA.md`、`IMPLEMENT_SCHEMA.md` 不能统一换名后声称执行链已支持。即使采用推荐，旧 Wiki 导航仍应写明旧 MD 事实。R1–R4 均是未发布的集成候选，顶部最终表述随 R5 验收通过的同批变更交付，不先宣布全仓切换。推荐也只是覆盖已知路径的兼容，不是“所有消费者都支持”的保证。

**阶段、消费者、回执三条边界不得合并。**

Template 负责文件分类、严格解析/格式化、目录结构、预算与文件/对象绑定；其纯 plan API 仍只接 plan，不暗中过滤误传的 index。任务快照分开 plan documents 与 index Document/原始 hash。普通完整检查默认严格；局部检查必须报告实际 checked/unresolved 范围，不能把“没有报错”输出成完整通过。

Extract 负责从可信调用、已审 proposal/selected 和完整批准集合提供阶段上下文；目录不得自报 partial 来豁免检查。保留六阶段和现有回执分工：

| 阶段 | 目录与设计的允许状态 | 谁决定，谁能写 |
| --- | --- | --- |
| P1 / P2 | P1 尚无目录正常。P2 可以登记 root 与未来文件名；root 存在也未必完整，未来对象不能正式绑定。无 proposal 的预览继续 `awaiting_proposal`、`raw_passed=false`。 | P2 的选择由 `{id, instance}` 回执及独立审阅决定，不能从 designs 反推批准；worker 按原阶段授权写目录。 |
| P3 / P4 | P3 完成并审 root；P4 对照 selected 安排后续，未来设计可缺实体，正式变体只能绑定完整基线。 | P4 的 `{id, wait_for}` 只管写作派发；不是实际 `from` 图，不可改变 P2 的实例决定。P4 仅写目录。 |
| P5 | Runner 实际创建非 root，逐节点写作、独立审有效全文；新事实经交接进入终审。 | worker 只写获准节点，目录只读；reviewer 只读。实际来源及批准须持续有效，不能用 P4 的共享意向代替。 |
| P6 | designs 文件键＝selected 映射后的文件集＝实有完整设计；无仅计划对象/悬空绑定。单 root 也须过 P4/P6。 | 新 reviewer 先审最终全文，再反查过程事实去向；修订由获 `revision_scope` 的 worker 完成后重审。root 错误返回相应上游阶段，不借目录整文件权限越权。 |

目录进入 artifact manifest、checkpoint 和最终 proof.files，却不进入设计计数、selected、from 图、checked_nodes 或 design_sources。目录授权也不等于设计字段授权。P2/P4 的选择/安排批准不能变成 P6 全文件批准；目录文字变化须更新对应字节证据，也不机械抹掉全部上游责任。原稿→规范化候选→权限检查→严格重读→独立审阅的事务不能缩成“YAML 能解析”。Template CLI 仍可能先写安全格式修正再报告普通语义/预算错误，不能额外承诺所有非零退出都零写入。

核证：`schema_extract/tools/artifacts.py:642` 目前按 YAML 后缀推 affected nodes，`:739` 起的 approval_projection 区分阶段主体；`maintenance.py:307` 的 P2 工作区和 `:350` 的回流/selected 剪枝都须适配，不能漏掉 P1 同步；`publication.py:71` 明确 proof.files 与 design_sources 分离。维护只处理未交付 run 的 P1–P5，export 只复制原批准版，均不承担格式迁移。

新格式按可信新规则/执行身份启用，不凭后缀或旧 current 猜协议，不原地热切旧 run，也不能包装成 repair-runtime。另有比报告更早的入口风险：`schema_extract/tools/store.py:277` 在读取状态时就核对全局 STATE_FORMAT，`runtime.py:162` 又先 verify_execution 才转冻结执行器。因此简单升级全局常量会在旧代码接管前拒收旧 run；必须保留可信旧协议分派/冻结入口，并以真实旧状态入口回归证明，不只测内部函数。

**Wiki：三种对象分清，旧字节与旧承诺不动。**

本轮独立复算所得与 B 一致；以下缩写仅供定位：`W=schema_wiki/aka-cuda-operators-20261030/operators`，`G=W/gemm/grouped/fp8_scaled_grouped_gemm`，`R=schema_discussion/dispatch_format_20261203`。

| 旧基线 | 核证结果及含义 |
| --- | --- |
| 成品与占位 | 18 算子、48 YAML、18 MD；另有 26 个 `.gitkeep` 占位目录。18/48 是旧正式集合，不能把新旧版本相加计数。 |
| 原 receipt | 本地 12 份、登记 45 项；9 算子共 11 文件与原哈希不同。这是已有修订分层，应保留差异，不重算回执“修复”。 |
| current | 15 份、登记 49 项，哈希及实有集合全部匹配；全部 `runner_p6_receipt=false`。其指向 Wiki/discussion 的 75 处 path+sha256、45 个唯一证据文件也全匹配，含 6 份归档 receipt。哈希吻合只证明字节身份，不重新批准历史语义。 |
| 保护集合 | 66 正文＋12 receipt＋15 current＝93 文件。按仓库相对路径→SHA256 排序序列化后再哈希：`1d7bd635e8ce218970a11adb0eea3bfd16f1d78f147e500bf8ffce54de53de6c`。这不包含 Wiki README、26 个占位或外部证据，后者也不得顺手改动。 |

**不能承诺“只换目录，所有设计副本都不变”。** `G/root.yaml:8`、`:323`，`G/wide.yaml:9`、`:254` 共四处正文把 selector/证据限制及 sampled one-CTA residency 指向 `dispatch.md`。新副本必须保留这些事实的真实落点，修正指引并独立复核；不能只改后缀却把所指证据删掉。按 `schema_extract/tools/artifacts.py:523` 的内容规则，对旧稿副本作这四处文本修订时应提升 Version（当前 root=5、wide=2），列明差异和重审范围。旧路径中的正文、Version、hash、current/receipt 均保持原样；其他未改设计不批量升版本。

Grouped GEMM 还提供选路的独立交叉证据：固定来源 `KernelSchema@24d2b3d3ca9d4907c4e7efd9607cf78cfb1a52b2:kernel_wiki/aka-cuda-operators-20261030/operators/gemm/grouped/fp8_scaled_grouped_gemm/candidate/fp8gg_umma.cu` 与工作树字节相同。`:1588–1620` 证明 n%256 只是必要条件，`:1631` 选择 engine 2，`:1707`、`:1760–1762` 保留 2→1 回退。新版必须让读者答对：两份完整设计，0→root、1→wide、2 是 wide 的局部变化；非 Blackwell 分支未收录。不能为缩短文字把它们变成第三份完整设计或无条件选路。

| 对象 | 最小可操作处理 | 能声称什么 |
| --- | --- | --- |
| 校准副本 | 在 `R/pilots/<edition>/calibration/<C>` 新建独立叶目录；C 为 catalog 的 `paths.readme` 父路径。旧材料只读，记录原路径/hash、事实去向、新副本差异、检查与审阅限制。转换出的任务只留一个 YAML 目录，旧证据通过固定原路径引用。 | 可比较表达、测预算、审转换差异；不是正式收录，也不是 Runner P6。不得复制旧 receipt 当新副本批准。 |
| 新流程试点 | 在另一隔离输出 `R/pilots/<edition>/extract/<C>`，从固定来源新建 run 走完整 P1–P6；至少一个真实非 root/P5 任务，优先用有真实共享的 GDN。 | 新 receipt 只证明该次冻结规则和最终文件。机器 fake CLI、review-eval 或校准审阅都不能代替它；不额外要求 GPU 验收。 |
| 正式新版 | 仅问题 2 改选后纳入：另建 `schema_wiki/releases/<edition>/<C>`，逐项完成选定证据政策后再提升导航，保留旧直链与证据。 | 若全新 run 才有新 Runner receipt；有限转换只能给明确非 P6 的新 current。失败候选不提升；撤回推荐只切入口，保留两版证据。 |

推荐的五个校准项为 `W/mla/mla_nvfp4`（单 root）、G（selector/回退及四处指引）、`W/linear_attention/gdn_conv_mtp_bf16_state_bf16`（真实 from）、`W/gemm/grouped_masked/fp8_mxfp4_grouped_gemm_masked`（长单 root）、`W/gemm/dense/bf16_nvfp4_gemm`（七设计、长目录）。它们用于覆盖表达压力，不承诺首批正式迁移数量。模板四例另保留其九 plan、十四条变体的事实清单，九份设计及 PNG 预期不改。

所有新输出叶目录必须原先不存在；含 `.gitkeep` 的目录也不是可覆盖的空目标。继续使用 no-replace，幂等重放只接受同一批准集合。搬深目录后重新核导航和固定证据路径，不能机械照搬相对链接。新证据须绑定原基线、全部新文件、修订范围、规则/检查器身份、独立审阅主体/日志和未复验限制；设计 hash 没变也不代表整个新交付得到旧 P6 批准。

上述推荐把 B 的“分批发布”拆成以后可能的正式动作，本次只承担校准与新流程试点；不新增有限迁移 CLI，不修改旧 Wiki 默认入口。这样不需要把“暂不改旧”重新解释为已经同意发布一批新版。

**硬预算在真实转写后冻结，不能让候选数字倒逼删事实。**

采用现有计量语义：解码字符串的 Unicode 码点与 `splitlines()` 逻辑行，保留空白；不是字节、token 或 YAML 物理行。字段限与单条总量并用；累计文本叶子及动态名称/文件名键，alias/merge 按使用处展开计，不能拆条或换排版绕限。原始严格 API 与 CLI 规范化预览的测量结果分别标明。

先定事实清单，完成模板四例＋上述五项 Wiki 的完整校准转写，再测 scope、summary、selected_for、delta、condition、basis、长对象引用和总量；人工删重复并逐事实核去向，重测后才在 **R3** 冻结字段和单条硬限，超限样本同批修好。旧报告的 150/1000/2000 等仅作软试跑值；原 MD 代理值和 QSA 小片段不足以定通用硬限。条目数 12、目录总量 10000 继续只作编辑提示，不升级为硬淘汰规则。必要联动/证据装不下，应调整表达或限值，不能截断、藏进 scope/notes，或把缺失称作精简。R4 后重新测量，但不得自行改预算契约。

**五轮分工草案：三轮 xhigh 实际修改，一轮 high 直接删减，一轮新 xhigh 独立验收。**

表内以两个角色表达责任，不要求永久沿用同一子代理。后续每轮优先用新上下文，同时最多两个代理；主代理统筹边界和交接。本轮不启动它们。A 单写 common、Template、非 Extract 顶部入口及获准的消费者兼容；B 单写 Extract、`EXTRACT_SCHEMA.md`、Wiki 试点/证据。公共接口由 A 集成、B 适配，不能各造一份规则。

| 轮次与责任 | 输入与实际交付 | 次序、并行与单写者 | 出场门槛 |
| --- | --- | --- | --- |
| R1 · xhigh：接口与分类 | 输入用户决定及随后定稿的方案；A 实现 plan/index 分离、旧读/新读、严格目录与对象接口、规范化事务及软预算；B 落阶段上下文和最小调用适配/反例。 | A 接口样本先定；B 可并行准备事实清单和阶段测试，接口稳定后接入。A 独占公共分类/API/fixture helper，B 不改 Template。 | 旧 MD 样本原样通过；root+future 在 P2/P4 合法、P6 缺 future 拒绝；10 plan+index 算十份，11 失败；同名冲突、双目录、坏对象失败。默认入口尚不切换。 |
| R2 · xhigh：运行闭环与作者候选 | 输入 R1 接口；B 实现权限、回执/缓存、维护、冻结/恢复、发布及配套提示；A 转写四例、规则候选，并按问题 1 的答案完成兼容或限定范围说明。 | A/B 各写自有文件可并行；消费者接入依赖 A 分类，Extract 提示依赖 B 合法阶段快照。顶部入口仍属候选，不提前发布。 | 双协议机器链路通过；P5/reviewer 越权、维护误删目录、旧状态入口、旧证据认新字节、覆盖目标均有反例；四例事实去向完整。 |
| R3 · xhigh：校准与集成收口 | 输入 R2 闭环与完整转写；B 完成五项校准副本/事实审阅、试点材料及最终方法提示；A 据测量冻结预算并修超限样本，收口已批准兼容与顶部表述。 | 先产出长样本与统计，再由 A 单写预算与 common；B 独占 Wiki 候选/证据；最后串行集成。遇到额外产品范围或证据降级返回决定，不塞进适配补丁。 | 规则、工具、作者示例、限定消费者和候选均一致；机器回归、事实审阅和链接检查通过。任何本轮真实试点仅证明本轮快照，不能预签 R4。 |
| R4 · high：直接删除精炼 | 输入 R3 通过快照及本次 diff；**允许直接删减新改的非核心、冗余、补丁式文字、代码和注释**，不只提建议。 | 一个 high 为整个精炼写集的唯一写者，其他实施者暂停写入；只触及前三轮新改内容。 | 不改变字段/预算/权限/失败门禁/旧协议契约，不删必要联动、来源限制、关键负例或已封存证据；重复内容注明唯一承接处。复跑受影响检查、事实清单和计数。功能缺口交原实施责任方修。 |
| R5 · 新 xhigh：独立检查、修后重验 | 输入 R4 最后快照、固定来源、完整差异与检查记录；新审阅者独立核契约、代码、事实、字节和证据。 | 审阅者不改被验收产品；缺陷交原责任方限域修复，停止并行写入后重新冻结，由审阅者重验。修复/重验属于本轮循环，不以“已五轮”为由放行。 | 模板/Extract 维护套件及获准消费者回归通过；最终冻结规则的真实 P1–P6 试点含 P5；旧 93 文件/固定证据仍匹配保护要求；最终版本的验收、proof 与入口一致。主代理随后全局复核并向用户汇报。 |

**最后字节决定当前证明。** R4 若改目录或设计，先生成新的候选清单和相应独立审阅；若改规则、提示或执行代码，按最终身份重新冻结并取得适用的运行证据。受影响 run 不能热改规则；需要时从最终规则新建真实试点，不能修改旧封存回执。新设计副本内容修订按 Version 规则处理，纯排版变化也必须更新其 raw hash 和当前证明。R5 修复同理。第三轮的 P6 只保留为历史证据，不能用“只是删字”认领第四轮产品；主代理复核若再改产品，也须触发相应重验。

主代理最终核对用户选定范围、各轮文件归属、消费者实际可读性、事实保留、预算、原子写入/回滚、旧协议恢复、旧基线及最后验收身份，再汇报通过项和未验证项。离线链路通过、真实模型/P6 通过、正式 Wiki 已发布分别陈述；缺一项不得用另一项代称。主代理复核不能替代 R5 独立验收。

**可复核入口与验收锚点。** Template 的现有维护入口是 `python3 -B -m unittest discover -s schema_template/tools/tests -t schema_template -v`，Extract 是 `python3 -B -m unittest discover -s schema_extract/tools/tests -v`；本轮未运行，后续还需所选消费者回归、四例只读检查及协议反例，不能只改测试后缀。重点配对检查：同一 future 快照早期过/最终拒绝、继承对象、替代组合、预算恰限/+1、规范化保值幂等、read-only 无写入、并发漂移/写中断回滚、目录改一字后旧 P6 不可用。Grouped 的六项阅读判断及四处指引必须独立核查，合法 YAML 不足以证明它们正确。

旧 93 文件摘要可在仓库根以以下只读代码复算；保护范围由实际旧目录定义，不含新 pilots/releases：

```python
from pathlib import Path
import hashlib, json
w = Path('schema_wiki/aka-cuda-operators-20261030/operators')
dirs = sorted(p.parent for p in w.rglob('dispatch.md'))
body = [p for d in dirs for p in d.iterdir()
        if p.is_file() and (p.suffix in {'.yaml', '.yml'} or p.name == 'dispatch.md')]
files = body + list(w.rglob('.extraction/receipt.json')) + list(w.rglob('.extraction/current.json'))
hashes = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
print(len(dirs), len(body), len(hashes))  # 18, 66, 93
print(hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest())
```

本文停在用户决定。可回复“好的”采用两个推荐项，或只指出问题 1/2 的改选；**收到回复后由同一仲裁员据此落最终修改方案，再谈执行**。本轮没有将任何推荐、校准路径或五轮分工视为实施/发布授权。
