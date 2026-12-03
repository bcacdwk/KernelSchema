# dispatch.yaml 正式修改计划（供审阅，未执行）

依据用户已定意见：“不用跑 extract，就直接先手动改 wiki；兼容修改可以改；每轮支持两个子代理分工”。本计划由同一仲裁员续写，取代 [03 仲裁](03_arbitration.md) 中的隔离试点、暂不迁旧、另建 release、真实 Extract/P6 验收及精炼后重跑要求；03 保留为历史，不修改。本轮只新增本文，不执行产品修改、不运行 Extract、不启动子代理。

**交付目标与固定边界**

- 在现有 `schema_wiki/aka-cuda-operators-20261030/operators/` 的 **18 个已发布算子原路径**手工迁移，保留 48 份完整 plan 的集合；26 个占位目录不动。最终每个算子仅有 `dispatch.yaml` 作为当前索引，导航指向它和新的人工迁移清单。旧 MD 不留作同目录第二入口。
- 同步 Docs、Template 四例、Extract 方法/提示及必要 Python 兼容、Design/Optimize/Workflow 已知链路；Implement 沿现有读取链回归。新写 YAML，旧读 MD，一个任务只认一个权威索引。旧冻结运行和原批准文件不自动迁移。
- **不运行 Extract CLI、模型、P1–P6、review-eval 或抽取/发布流程**，也不以 fake backend 驱动阶段全流程。只做人工审阅、纯函数/离线 fixture、Template 只读检查和隔离的消费者回归。不新增真实运行门槛，不把未运行项目写成通过。
- 不建 release/导入/迁移发布平台，不改 catalog 输出布局，不扩大到外部仓库或未识别的消费者。此次是获准的手工原址修订，不调用 Extract 的 publish/export；Extract 自身的发布权限和 no-replace 门禁仍须保留。

下文 `W=schema_wiki/aka-cuda-operators-20261030/operators`，`R=schema_discussion/dispatch_format_20261203`，`M=R/manual_migration`。M 只存本次基线、事实去向、测量与验收记录，不放可被当成第二套当前任务的 root/dispatch 目录树。

**目录契约：沿用 03 的取舍，不再重选**

| 项目 | 实施约束 |
| --- | --- |
| 文件身份 | 精确保留 `dispatch.yaml`，拒 `dispatch.yml` 别名及同名设计冲突；MD/YAML 双索引报错，不按优先级选择。不用 `dispatch*` 排除合法设计。索引不计入含 root 至多十份的设计数。 |
| scope / designs | `scope` 无额外边界可省；有排除、未展开独立候选或影响使用/证据解释的限制就必写。省略不表示全覆盖或 root 兜底。`designs` 始终必填，以实际文件名为键，每项必有机制与保留理由的 `summary`；最终键集精确覆盖完整 plan。 |
| selected_for | 保留可选短文本，仅记录已核实的实际选路、去向和固定 selector 定位；无实选事实则省。已知关键选路不能借“可选”删除；不替代 `when`，不由样本推导阈值。 |
| variants | 中文名称到记录的映射；每条必填 `kind / at / delta / condition / basis`，kind 仅参数、局部、组合。`at` 用完整文件名到非空、去重的稳定对象引用列表，沿用 `owner::name` 或唯一既有名称，不用行号/序号；按各基线有效全文核对，覆盖实际 `from`，不存在或歧义失败。多基线共用差额，条件明说替代或同时组合；组合不作为下一条基线。 |
| 表达与证据 | 条件与依据分开，保留必要联动和“可用/实选/已测”的差别；固定来源或具体推导均可，不编造实验。英文固定键、中文正文、非空文本、空可选项省略，拒未知键/注释。不新增 parent、status、priority、通用 notes、表达式/选路语言或 patch 执行器。 |

`schema_docs/0.common.md` 是唯一正式目录规范；其他入口引用它。目录只做导航和差额记录，不能补齐 Design，也不能靠 scope 缩小原任务交付义务。旧 125 条 Wiki 变体是逐事实核对入口，允许有据合并重复条目，不以维持标题数或压低条数代替事实保留。

**历史保全与当前字节：先建立可恢复基线，再原址修改**

固定历史提交为 `ef24b7f7b793cc5954e1bc14d65620f6ee82119d`。本轮复核旧 93 文件均与该提交一致；独立子代理的只读核查也确认 93 文件及 45 个唯一外部证据文件可从该提交逐字节恢复。使用完整提交号、原仓库相对路径和 SHA256 作为 immutable 来源，例如 `git show <完整提交号>:<原路径>`；不依赖未来 HEAD，也不批量复制一套旧 Wiki。

R1-B 在第一项迁移前单写 `M/baseline.json`：记录上述提交、旧 93 路径→哈希、45 个证据路径→哈希、26 个占位目录的文件集合/哈希；记录原 receipt 的既有差异与 current 检查结果。旧 93 摘要按 03 的排序 JSON 口径应为 `1d7bd635e8ce218970a11adb0eea3bfd16f1d78f147e500bf8ffce54de53de6c`。基线封存后不重算覆盖；开工前若实物漂移，先定位差异、保全新增前像，不拿旧摘要认证新字节。

| 集合 | 修改与验收方式 |
| --- | --- |
| 历史 93 文件 | 18 MD＋48 plan＋12 本地 receipt＋15 current。迁后从固定提交恢复或读取，再核路径/哈希和旧摘要；**不要求迁后的工作树重现旧摘要**。原 receipt 的 9 算子/11 文件差异、旧 current 的 49/49 匹配属于历史状态，不重签消除。 |
| 当前必须不变 | 12 份原 `.extraction/receipt.json`、26 个占位目录及旧讨论/外部证据保持原字节。其余 46 份 plan 默认保持 raw/Version；发现迁移必需的额外正文修订须逐文件列明原因、前后哈希/版本和复核范围，不能机械承诺全部正文不变。无关设计缺陷另记，不借迁移重写机制或数值契约。 |
| 当前合法变化 | 18 MD 被 18 YAML 索引替换；Grouped 两份 plan 作下述指引修订；15 个旧 current 在原路径被新的人工清单接替，另为原来只有 receipt 的三项新增 current；Wiki README 更新导航。旧 current 仍由固定提交与原哈希追溯，接替不等于修改旧批准。 |

Grouped GEMM 的 `W/gemm/grouped/fp8_scaled_grouped_gemm/root.yaml:8,323`、`wide.yaml:9,254` 四处旧引文必须对应新正文中的 selector/证据限制与 sampled one-CTA residency 的真实落点；不能只换后缀而删掉被引事实。两份正文版本由当前 root=5、wide=2 至少各递增一次，首次迁移对应 6/3；raw hash 和相关身份据最终内容重新核对。保留两份设计、0→root/1→wide、engine 2 局部变化及 2→1 回退，不能把 n%256 写成充分选路条件。其他未改 plan 不为索引换名批量升版本。

每个算子在原 `.extraction/current.json` 给出**新**清单，沿用现有清单容器，明确 `acceptance.basis=manual_dispatch_yaml_migration`、`runner_p6_receipt=false`。至少包含：

- 当前实际 plan＋`dispatch.yaml` 的精确文件集合、SHA256、plan Version；目录不伪装成有 Version 的设计。
- baseline 的路径/哈希，原 current 或 receipt 的固定提交、原路径/哈希；六个归档 receipt 继续可追溯。历史记录只证明其原文件，不继承为新版批准。
- 本次事实去向、必要修订及人工审阅主体/记录；实际执行的离线检查命令/用例、规则和检查器身份、结果日志/哈希。未完成独立检查时如实标明待验，不能提前写通过。
- 明确未运行 Extract、模型阶段、Runner P6 和 GPU；人工迁移不建立全域数值/性能保证。旧报告中的限制继续保留。

清单的 files 不包含自身哈希；最终验收另封存包含 current、导航、规则/代码及审阅记录的文件摘要，排除该摘要文件自身，避免循环签名。Wiki README 始终明确 current 是当前字节依据，旧 receipt/旧索引只链接到标注“历史”的固定来源；旧历史总索引不改写成新版认证。

**两个固定 Wiki 包与实际写作批次**

采用经独立复核的均衡分包：A 包 9 项/24 plan/62 变体/492 非空行，B 包 9 项/24 plan/63 变体/484 非空行。这些旧 MD 行数只衡量工作量，不是 YAML 硬预算。A/B 表示互斥归属，每轮换新作者承接；目录内的索引、必要 plan 修订、current 及该算子 `M/facts/<算子>.md` 始终由该轮对应包作者单写。

| 包 / 实改轮次 | 算子目录（相对 W） | plan / 旧变体 |
| --- | --- | ---: |
| A / R2 | `gemm/dense/bf16_nvfp4_gemm` | 7 / 15 |
| A / R2 | `linear_attention/gdn_conv_mtp_bf16_state_bf16` | 3 / 6 |
| A / R2 | `mla/mla_expanded_fp8` | 1 / 4 |
| A / R2 | `mla/mla_nvfp4` | 1 / 2 |
| A / R3 | `fmha/fmha_bf16` | 4 / 8 |
| A / R3 | `fmha/fmha_mxfp8_qkv` | 3 / 12 |
| A / R3 | `linear_attention/kda_raw_prefill_state_bf16` | 2 / 3 |
| A / R3 | `moe/bf16_fused_moe` | 1 / 3 |
| A / R3 | `sparse_attention/paged_latent_mxfp8_nvfp4` | 2 / 9 |
| B / R1 | `gemm/grouped/fp8_scaled_grouped_gemm` | 2 / 5 |
| B / R1 | `gemm/grouped_masked/fp8_mxfp4_grouped_gemm_masked` | 1 / 15 |
| B / R1 | `linear_attention/gdn_prefill_bf16_state_bf16` | 2 / 4 |
| B / R2 | `moe/nvfp4_fused_moe` | 3 / 5 |
| B / R2 | `sparse_attention/dual_cache_latent_bf16` | 4 / 8 |
| B / R3 | `fmha/fmha_fp8_per_token_head` | 3 / 9 |
| B / R3 | `mla/mla_absorbed_fp8` | 3 / 5 |
| B / R3 | `moe/fp8_scaled_fused_moe` | 3 / 11 |
| B / R3 | `sparse_attention/paged_indexed_latent_fp8` | 3 / 1 |

R1 先改 3 项/5 plan，与主工具开发并行；R2 两人再改 6 项/19 plan；R3 两人各收尾自己的 5/4 项，共 9 项/24 plan。18 项均有明确作者，不把全量手工迁移交给末轮一个人。首批覆盖复杂 selector、长单 root 和调用限制，R2 加入真实 from、七设计长目录及 Template 四例，足以尽早发现压模问题。

**共享文件归属与实施内容**

每轮同时最多两名子代理，R1–R3 为两名 xhigh，R4 为两名 high，R5 为两名此前未参与产出的独立 xhigh。主代理负责交接与汇合，不充当第三个并行产品写者。同轮内不得互改归属文件；跨轮只在上一轮明确交接后接管。遇到公共文件缺陷，由其唯一写者修，另一人只交定位和反例。

| 唯一归属（R1–R4） | 文件/目录及必要改动 |
| --- | --- |
| A：公共语言、Template 与本包 Wiki | `schema_docs/0.common.md`；`schema_template/tools/**`、`check_yaml.py`、Template README/示例总索引/四例及其公共测试和 fixture；A 包 Wiki。统一 plan/index 分类、严格目录/对象 API、raw hash 快照、目录规范化及 CLI 暂存/回读/回滚；plan API 不暗中吞 index，standalone/graph/effective 不将其当节点。预算定义、汇总测量和 common 只有 A 写。`starter.yaml`、DOC1–6、四例九 plan 和 PNG 默认不改。 |
| B：Extract、已知消费者、公共导航与本包 Wiki | `schema_extract/**`、`EXTRACT_SCHEMA.md`；Design/Optimize 已知 runner/提示/测试，Workflow 引用发现及测试；Implement 现有读取链测试，只有确有目录接入问题才作最小适配；根 README、DESIGN/OPTIMIZE/IMPLEMENT 顶部 MD 与必要模块 README；`schema_wiki/README.md`；B 包 Wiki。M 的基线/全局目录由 B 单写，A 只交自包数据。 |

A 的 Template API 先交一个含旧 MD、新 YAML、root+future、真实继承目标的正反样本；B 只用此 API，不另造目录解析器。全任务检查默认最终严格；需要 partial 的调用由可信阶段提供，结果明确 checked/unresolved，不能靠 YAML 自报状态豁免。

Extract 的适配范围必须包括实际文件分类、目录读写权限、规范化、维护复制/selected 剪枝、回执主体、冻结身份及最终集合门禁；涉及 `artifacts.py`、`reading.py`、`stages.py`、`receipts.py`、`maintenance.py`、`runner.py`、`publication.py`、`store.py`、`runtime.py`、`snapshots.py` 和必要 standalone/review-eval 接口时，只改对应调用链。方法/阶段/角色/操作提示一起对齐，但不改变六阶段责任：

- P1 可无目录；P2 的 future 来自 proposal，root 存在不等于完整；无 proposal 预览仍是 `awaiting_proposal/raw_passed=false`。
- P3 完成 root；P4 可列未来文件但正式变体只能绑定完整基线，writing_plan 不等于 from 图；P5 只写节点、目录只读；P6 才要求 designs＝selected 文件集＝实有完整设计，并保留 revision_scope/root 返回上游的权限边界。
- 目录进入 artifact/hash 和最终文件主体，不进入设计数、selected、from、checked_nodes 或 design_sources。索引修改不能借后缀获得节点权限，早期选择批准不能被当作最终字节批准。
- 新协议身份与旧冻结规则分开，不把格式切换包装成 repair-runtime，不改已有 run/state/receipt。特别核对 `store.load` 与 `frozen_run_invocation` 在冻结执行器接管前的验证；避免简单升级全局 STATE_FORMAT 导致旧协议提前被拒。此次只以离线状态 fixture 检查这些门禁，不声称实际恢复已跑通。

Design/Optimize 的最小兼容须覆盖索引发现、输入复制/快照、写作提示和权限、交付集合、Optimize 的变更判断；Workflow 更新完整 Schema 引用识别。索引格式或序列化变化本身不能被当作实质优化。新写出的候选用 YAML；旧输入只读、旧原样导出/历史证据不隐式转换。顶层说明只在相应代码及离线接入检查成立后随同交付，不声称所有外部消费者或真实 Extract 执行均已验证。

**五轮执行安排与退回规则**

轮次是依赖检查点，不是固定时长；工具故障不阻止另一位继续自己目录的人工转写。每个算子的替换、必要正文修订、current 和导航行作为一组核查；可临时暂存验证，最终落原目录，不另交付试点副本。批次未过不标已验，失败只退回对应写者和公共依赖，不丢弃其他已通过成果。

| 轮次 | A：立即可做 / 互斥写集 | B：立即可做 / 互斥写集 | 依赖、汇合与失败退回 |
| --- | --- | --- | --- |
| R1：两名 xhigh | 立即做 common 的新契约、Template 分类/双读/严格目录与对象检查、规范化事务、软预算和公共 fixture；只写 A 的公共文件。 | 先封存 M/baseline；随即手改上表 B/R1 三项及其事实去向/current，完成 Grouped 四处指引，不等主工具全部完成。单写 Wiki 导航，未通过项保留诚实状态。 | 手写依据本计划先行，机器检查待 A 的 API 接入；汇合要求首批真实样本可检查，旧读/新读、单一索引、10/11 节点和对象正反例通过。接口失败退 A，事实或指引失败退 B；不以首批可解析宣称完整验收。 |
| R2：两名新的 xhigh | 接 R1 工具，实际转换 Template 四例及本包 R2 四项；整理九 plan/十四变体事实清单、继承/多基线用例，提交真实字段统计，修必要 Template 缺陷。 | 接稳定 API，改 Extract 提示与必要 Python/状态门禁及离线 fixture；手改本包 R2 两项。统一六项已验新增导航行，A 不碰总索引。 | 累计 9 Wiki/24 plan＋四例完成转写；future/权限/维护剪枝/身份混用等离线反例通过，代码与提示无第二套契约。局部错误退各自作者，API 问题先交 A 串行修复再验 B；没有 Extract 运行门槛。 |
| R3：两名新的 xhigh | 手改本包剩余五项；汇集四例＋全部 18 项实测，删重复并复核事实，最后冻结字段/单条硬预算，同批修自己样本与公共代码/测试；收口 Template 文档。 | 手改本包剩余四项；完成 Design/Optimize/Workflow 的最小读写兼容与 Implement 离线读取回归、必要 Extract 尾项；收口顶部/模块说明、Wiki 全部导航和人工清单。 | 先完成转写和测量，再冻结预算；B 自修本包超限，A 不跨包改稿。汇合必须是 18/48 全部迁移、无同目录双索引、18 current 精确匹配、占位不动、已知接入反例通过。预算不合事实退 A 重校，内容失败退包作者；不可把未迁项拖给 R4 代做。 |
| R4：两名新的 high | 只在本次 diff 内直接删减 A 公共文件和 A 包九项的新改冗余文字、代码、注释；独占 common/预算实现/Template 公共测试，但不改变预算值或契约。 | 只在本次 diff 内直接删减 B 公共文件和 B 包九项的新改非核心/冗余/补丁式内容；独占顶部说明、Extract/消费者公共测试、Wiki 总导航。 | 两人可直接编辑，不只提建议；不跨包，不改历史证据，不删必要条件、联动、来源限制和关键失败门禁。各自重跑受影响离线检查、事实/哈希/预算核对；功能缺口退原责任方修，影响契约的改动不以精炼名义放行。 |
| R5：两名新的独立 xhigh | 检查公共语言、Template/事务/预算、四例、A 包九项的转换和历史链；只写 `M/acceptance/review_a.md`，不改被验收产品。 | 检查 Extract/消费者兼容、B 包九项、全局导航/清单与禁止运行边界；只写 `M/acceptance/review_b.md`，不改被验收产品。 | 两位均未参与前四轮产出；并行检查后共同核接口及最终全集。缺陷交原写者修，暂停另一审阅者腾出槽位，始终最多两名活跃子代理；修复者不得验收自己的修复，原独立审阅者复核最终字节。失败在本轮循环修后重验，不按“五轮已满”放行。 |

每轮交接只需具体 diff/归属、已过检查、未过项、事实去向和接口/快照身份；不用重写研究报告。R4/R5 的包归属仍是上表完整 A/B 九项，互不重叠。公共测试 helper、common、预算、示例总索引、Wiki 总索引各只有上述一个写者；修复时也先显式交接，不能让两个代理同时打公共补丁。

**预算校准与必须留下的事实**

复用解码字符串的 Unicode 码点数和 `splitlines()` 逻辑行，保留空白。字段限＋单条累计文本（含动态名称/文件名键）同时检查，alias/merge 按使用处展开；YAML 物理换行、拆条或移入 scope 不能绕限。严格 API 原值与 CLI 规范化预览的统计分开。

R1/R2 只用软试跑值；R3 在**模板四例及全部实际手改 Wiki**完成后，记录各字段分布、最大值、超限路径与删重后的事实去向，再冻结硬阈值。旧报告的 150/1000/2000 不是已批准限值；12 条/10000 总量继续只作编辑提示。必要证据装不下就重校表达或预算，不截断。R4 只能在既定预算内精炼，不能为删字修改契约。

验收重点包括：FA4 的多基线替代搭配/未展开 CLC、GDN 参数带来的通知与资源归还联动、QSA 构造器两槽不等于 host 分流；Wiki 的 Grouped 选路/失败回退、masked 写回互斥与可组合条件、真实 from、七设计目录的共同条件。每个包作者把旧事实映射到新索引、未改正文或固定证据；关键事实只在过程材料时先给可访问落点，再删复述。不得靠只测字段长度取代人工审阅。

**验收只用人工与离线证据，最后版本才有效**

| 检查面 | 允许的验证和明确限制 |
| --- | --- |
| Template / 内容 | 维护单元测试及四例＋18 算子的 `check_yaml.py <root> --read-only`；Wiki 按现行政策用 `--skip-hardware` 并记录。检查原值/预览区别、保值幂等、预算恰限/+1、10/11、双索引/保留名、继承对象、并发漂移和写中断回滚。只读前后核字节不变，不能用预览通过代替原始字节验收。 |
| Extract | 逐项审过的纯函数/离线 fixture 白名单，调用目录、阶段快照、权限、manifest/approval 投影、维护分类、状态/冻结门禁等逻辑；不得调用 CLI/main、runner.run、AgentCLI 或驱动阶段执行。可从现有测试提取安全用例，执行时封堵 Extract 的模型/阶段入口，误调用即失败。**不整体运行 Extract test discover**：现有 `test_current_delivery.py:32` 等会实际调用 runner，fake transport 也不符合本次限制。 |
| 已知消费者 | Design/Optimize 的文件发现、输入快照、输出验收和比较函数；Workflow 引用发现/摘要；Implement 经 Template 的读取，均用离线输入。需要 stub 时显式隔离模型/调度器，不启动真实业务 CLI、模型或 GPU。覆盖 MD 单索引、YAML 单索引和双索引拒绝；保留真正的旧协议 fixture。 |
| 历史与新清单 | 从固定提交复算旧 93 与 45 个证据文件；工作树核必须不变集合及逐项授权变化。当前应为 48 plan＋18 新索引、18 人工 current，12 原 receipt 原样、26 占位原样；集合、hash、Version、事实落点及导航一致。篡改一个正文字符后人工清单必须失配，旧 receipt 不得被当成新认证。 |

R4 精炼或 R5 修复只要改变产品字节，原当前清单/验收结论就不能直接沿用：由相应产品写者更新 current/哈希、必要 Version 和事实记录，独立审阅者重验受影响部分及最终集合。规则、提示或代码改变时更新其身份并复跑适用离线检查；**不因此启动 Extract 或补做 P6**。已封存历史证据不改签。

R5 的人工审阅记录绑定最终正文和规则/代码身份；原产品写者装配引用这些记录的 current，审阅者再核清单、导航和最终摘要。若发现新差异，继续修后重验，不以“只是编辑”跳过。由 R4-B 的原产品写者占用修复槽，单写 `M/acceptance/final_manifest.json`；独立审阅者核对，不另建第二份全局摘要。装配期间也遵守最多两名活跃子代理。

最后由主代理全局复核用户范围、18 项无漏项/重叠、单写者交接、只读与离线限制、历史可恢复性、计划例外、所有 current 与最终验收版本的一致性，向用户报告实际修改和实测结果。必须明确“人工迁移与离线检查完成；Extract CLI/模型/P1–P6、实际运行恢复/发布及 GPU 未运行”，不把这些未运行项写成失败，也不声称它们已经通过。主代理若发现产品仍须修改，返回对应写者与独立审阅者完成修复和重验。

本计划已吸收本轮用户决定及 A/B 只读交叉核查，不再保留已定事项的确认问题。当前交付仅为本文件，实施尚未开始。
