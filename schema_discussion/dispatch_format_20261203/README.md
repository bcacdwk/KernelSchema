# Dispatch 要记什么，才需要换格式？（历史讨论）

现行目录使用 `dispatch.yaml`，规则见 [common 的「选择条件与索引」](../../schema_docs/0.common.md#选择条件与索引)，用例见 [Template YAML 示例](../../schema_template/examples/README.md)。以下保留迁移前的讨论和测量；当时采用 Markdown 交付协议，数字与检查结论只对应原取证版本。

[清理后验：R5 清单、路径差异与旧字节复算](cleanup.md)

[字段同步 v2：A 作者自检与前像复核](fields_v2/README.md)

**当时判断：值得试写 `dispatch.yaml`，但先收紧目录职责，再决定扩展名。** 每个任务只保留一个面向读者的目录；格式规则仍由 common 定义，不另立一篇 dispatch 规范，也不把任务目录塞进 `root.yaml`。

## 看了什么

基于固定提交 `ef24b7f7b793cc5954e1bc14d65620f6ee82119d`。只比当时的 [Template 四例](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_template/examples/README.md) 和 [Wiki 实际发布集合](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_wiki/README.md)；两批来源不同，不当作同一算子迁移前后的对照。非空行按物理行计；去空白字符包括正文、标记及链接，是粗略阅读量，不是 token 数。[原取证文件与复算方法](wiki_extract_evidence.md)保留当时路径与口径，旧 MD 可用 `git show ef24b7f7b793cc5954e1bc14d65620f6ee82119d:<仓库相对路径>` 恢复。

| 语料 | 目录 / 完整设计 | 每份非空行（最少 / 中位 / 最多） | 每份去空白字符中位数 |
| --- | ---: | ---: | ---: |
| Template | 4 / 9 | 12 / 24 / 39 | 2,965 |
| Wiki | 18 / 48 | 24 / 49 / 117 | 12,529.5 |

模板四例已经表达了 **14 条变体**：FA4 Prefill 有 3 份 plan、7 条变体，另在范围中点明未展开的独立候选 CLC；FA4 Decode 是 4 份、4 条，有多基线组合；GDN 是 1 份、2 条，M128 虽是参数却连带资源释放时点；QSA 是 1 份、1 条，构造器备选不等于 host 分流。四例均通过当时的只读 checker。Wiki 的字符中位数约为模板的 4.2 倍；[masked grouped GEMM 旧 MD](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_wiki/aka-cuda-operators-20261030/operators/gemm/grouped_masked/fp8_mxfp4_grouped_gemm_masked/dispatch.md) **只有一份 root 也写了 81 个非空行**。问题不是「树太深」就能解释的。

**为什么会长？** 一部分确实有用：Wiki 的 48 份 plan 之外另有 125 条类型化变体。另一部分是同一事实多次登记：例如最长的 BF16 NVFP4 GEMM 将同组 `cfg217–219` 的 K/M 条件写了三次。反过来，MLA Expanded 曾在**不换 Markdown** 的情况下从 13,267 压到 4,693 字符（两数均含空白），做法是删共用机制复述、只写差额。这比规定“最多几行”更值得沿用。

当时流程中，[P2](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_extract/prompt/phases/02_dispatch_draft.md) 在目录里调查和选代表，[P4](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_extract/prompt/phases/04_dispatch_plan.md) 用它给后续写作定基线，[P6](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_extract/prompt/phases/06_final.md) 还要核对 P5 的新事实。当时规则已经要求去重，但检查器只认章节、节点链接和变体类型等结构；给合法条目附加八万字重复说明，目录检查仍为零诊断。**当时建议改最终交付动作，不增阶段**：调查与计划可详，终审逐条问「删去它会导致选错节点、误用变体或误判证据吗？」不会就删重复或指向已有出处；会就保留一次。重要且仅存于过程材料的事实须先落实到成品或可访问的固定依据，不能压没。

## 短目录应当回答什么

| 读者的问题 | 目录留下什么 | 哪些不再抄一遍 |
| --- | --- | --- |
| 哪些是完整方案？ | 每个实际文件一行：用什么机制、为何与其他方案分开。主计算、输出归属或主要协作需重新解释，才考虑独立方案；已研究而不展开的独立候选在范围中点名并说清取舍。 | root 只是阅读入口，不是兜底。完整方案可并列；确有派生或多基线组合才写关系，不强造父子树。整区共享看节点的 `from`，不能倒推父子或优先级。 |
| 这个 workload 看哪份？ | 设计**能承担**什么看各节点的 `META_DATA.Dispatch.when`；已知原实现**实际会选**什么，才在目录写「判别条件 → 文件或变体」。复杂判断给出区分轴、去向及固定 selector 定位，不改写一套可执行规则。 | Contract 有效域、节点承担域、原实现选路、实验样本是四件事。覆盖可重叠或有缺口；[优先 workload](../../schema_docs/1.contract.algorithm_requirement.md) 属任务材料，样本编号、跑分和代表 shape 不能倒推出阈值。单 root 的额外调用限制也不能抹掉。 |
| 没开新文件的差异是什么？ | 参数 / 局部 / 已知组合：点到**实际基线文件及其对象**，只写差额、必要联动、适用条件与依据。多基线共用一条；组合不充当下一条的基线。 | 不按参数取值或 workload 做笛卡尔积，不重讲未变主循环。某个参数若同时改变槽位归还或输出精度，联动不能因为叫「参数」就删掉。条目不是 patch。 |
| 哪些边界会让人用错？ | 对会改变选择、使用或证据解读的缺口，留下短警示和确切落点；无其他落点的关键事实宁可保留。 | 共享输入/误差回 root Contract，单节点协议回相应 Design/Realization，逐样本数据和评审经过指向已有来源/报告。不把长文移进 `scope`，也不默认另造一份说明书。 |

例如 [FP8 Grouped GEMM 旧 MD](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_wiki/aka-cuda-operators-20261030/operators/gemm/grouped/fp8_scaled_grouped_gemm/dispatch.md)：`wide` 要求 `n % 256 == 0`，但满足它**不等于**选 `wide`。原 `sched_policy` 还看非空组、行块、波次等；`engine=0` 对应 root，`1` 对应 wide，`2` 是 wide 的局部变化，启动失败还有 `2 → 1` 回退。目录应给得出这条阅读路径；六行数值门限可以只指向固定源码，而不是在目录和节点中维护两次。

## 候选写法：三个位置，不建一门选路语言

`designs` 是唯一始终出现的映射，以实际文件名为键，每项用一句 `summary` 辨认机制；有真实且有用的来源选路时才加 `selected_for`，没有就省略。`scope` 仅在有排除项、未展开候选或影响使用的边界时写；`variants` 仅在有差额时写。**允许省略空范围是相对当时 common 的候选改动**；有边界不能省。只交一个无额外边界的 root 时，两行就够。

用 [QSA Prefill 旧 MD](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_template/examples/qsa_prefill/dispatch.md) 试写：这里最重要的不是少写几行，而是读完不会把「可构造」误认成「某个 workload 会选」。同源证据路径以下相对 `root.yaml` 的 `META_DATA.Source` 所在目录，沿用它的固定版本。

```yaml
scope: 单 stream 串行 eager；workspace 无跨流隔离，Graph 重放不会推进 host ticket base。
designs:
  root.yaml: {summary: 行块 hash union + ticket 持久调度，默认三槽分数环。}
variants:
  两槽分数环:
    kind: 局部
    at: {root.yaml: [ATTENTION.MMA, accumulator]}
    delta: QK 领先 PV 由两片降至一片；S/P 别名槽由三变二，Y 起始列前移。
    condition: 构造器可取 s_stages=2，当前 host 固定取 3，无运行时分流。
    basis: [qwen38_core_qsa_cutedsl/qsa_kernel.py::QSAForward._mma_role, qwen38_core_qsa_cutedsl/operator.py]
```

这不是把研究笔记变成字段树：`at` 只指已有文件和稳定对象，不引入定位表达式；`delta` 是差额，不是第二份 Design；条件、依据按事实提供，原创设计可写推导，不造源码。父子关系先用 `summary` 中的一句说明，不设必填 `parent`、`priority`、`default` 或 workload 清单。对不带运行时选择的例子，缺省 `selected_for` 正是想表达的语义。

<details>
<summary>对照：同一组 QSA 事实，不换 Markdown 也可以怎样写？</summary>

```markdown
# 分页稀疏分组查询注意力
## 范围
单 stream 串行 eager；workspace 无跨流隔离，Graph 重放不会推进 host ticket base。
## 完整设计
| 设计 | 具体机制与保留理由 | 关系 |
| --- | --- | --- |
| [root](root.yaml) | 行块 hash union + ticket 持久调度，默认三槽分数环。 | 阅读入口 |
## 变体与组合
### 两槽分数环（局部）
[root](root.yaml) 的 `ATTENTION.MMA`、`accumulator`：QK 领先 PV 由两片降至一片；S/P 别名槽由三变二，Y 起始列前移。构造器可取 `s_stages=2`，当前 host 固定取 3，无运行时分流。依据：`qwen38_core_qsa_cutedsl/qsa_kernel.py::QSAForward._mma_role`、`qwen38_core_qsa_cutedsl/operator.py`。
```

</details>

当时实测这两段都是 **10 个非空行**；按去掉所有空白后的 Unicode 字符计，Markdown **402**、YAML **370**。Markdown 段通过当时的 dispatch 结构检查，YAML 段能解析，基线和两个源码路径均存在。原稿是 12 个非空行、841 字符；试写省掉了已有 Contract 和节点正文承接的说明，也缩短了同源引用，不能把差额全归功于 YAML。这里只比较目录读法，不是对原稿做无损迁移验收。

**把同一原则用到长的 Wiki 稿：** masked grouped GEMM 的 [root 承担域](../../schema_wiki/aka-cuda-operators-20261030/operators/gemm/grouped_masked/fp8_mxfp4_grouped_gemm_masked/root.yaml#L6) 是整个共享 Contract 域（有入口调用前提）。从 81 个非空行中抽两条试写，不代表整份都能缩到两条：

- **路由：** host 先判解码，否则设备按 `masked_m` 在窄/宽几何间选择；三者是同一计算主体的参数，不是三个设计节点。用例 `4/7/9` 走宽是观察结果，不是宽几何的定义。见固定旧 MD 的[原路由条目](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_wiki/aka-cuda-operators-20261030/operators/gemm/grouped_masked/fp8_mxfp4_grouped_gemm_masked/dispatch.md#L45)。
- **局部写回：** `TMA_STORE` 把 `cd_stage` 直写换成异步写回，须联动栅栏、提交/等待与双缓冲轮转。它会关闭 `DINTER/TJEB`，`EDR` 的写回优先，但满足自身前提的 `J0LB` 仍可和它同时编译。不能缩成「写回选项互斥」，也不能把“能编译”说成“已经测过”。见固定旧 MD 的[局部变体](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_wiki/aka-cuda-operators-20261030/operators/gemm/grouped_masked/fp8_mxfp4_grouped_gemm_masked/dispatch.md#L93)及[源码 guard](../../kernel_wiki/aka-cuda-operators-20261030/operators/gemm/grouped_masked/fp8_mxfp4_grouped_gemm_masked/candidate/kernel.cu#L562)。

## 当时建议如何定案

- **A：收紧现有 Markdown。** 保留现有标题和可点击链接；范围只写例外，每个完整节点一行，每条变体允许一句。这是迁移成本最低的对照：若同样好找、同样不漏信息，就不必改文件名。
- **B：同一批事实写成上述 YAML。** 文件集合、变体类型、基线可直接校验，不必从 Markdown 表格反推；但 `scope`、`summary`、`delta` 照样能写成长段。校验结构不证明 selector 为真、对象确实相容或 workload 已验证。不添一套 JSON Schema 或表达式求值器来解决写作问题。
- **验收方法。** 用同一份事实清单盲读 A/B：能否找齐实际 plan、分清“可用 / 实选 / 测过”、找对差额基线，并指出关键联动及未覆盖项？同时记去空白字符量、非空行和重复事实，不用硬行数淘汰真实边界。下一轮让读者独立试 QSA（无运行时分流）、FA4 Decode（多基线组合）、FP8 Grouped GEMM（重叠范围、复杂 selector、失败回退）与 masked grouped GEMM（长的单 root）。只有 B 在不丢事实的前提下更好定位或校验，才提议迁移。
- **当时若采用 B，不是一次改名。** 当时的 [Template 节点枚举](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_template/tools/design_resolution.py#L118) 把同目录所有 `.yaml/.yml` 都当 plan：需预留索引文件名、把它从节点数和节点解析中排除，并先检查是否有同名节点。同步调整 [目录校验](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_template/tools/schema.py#L51)、[Extract 草案和发布集合](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_extract/tools/runner.py#L325)、[Design 交付](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_design/tools/runner.py#L590)、[Optimize 变更判断](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_optimize/tools/runner.py#L1021) 和 [Workflow 引用发现](https://github.com/bcacdwk/KernelSchema/blob/ef24b7f7b793cc5954e1bc14d65620f6ee82119d/schema_workflow/workflow.py#L95)；Implement 经 Template 读取。旧 Markdown 及其 receipt/current 仍指原字节；可兼读旧目录，不双写两份权威索引。该讨论轮未改上述路径。
