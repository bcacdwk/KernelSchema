# 独立 Optimize

读取完整 Task、Schema、kernel 和真实反馈，决定保持设计、修复代码落实或产生新设计。方法见 [OPTIMIZE_SCHEMA.md](../OPTIMIZE_SCHEMA.md)，直接只读使用 [Template](../schema_template/README.md)。

```sh
python3 schema_optimize/optimize_schema.py --task path/to/task.md --schema path/to/schema --kernel path/to/kernel --feedback path/to/feedback.json --out path/to/new-optimize
```

`--schema` 接目录、`dispatch.yaml` 或实际节点 YAML，核对原索引、全部 raw/effective 节点及共享使用者。只改索引不能判 revise。`--kernel` 必须含完整 wrapper/dispatcher/helper/构建源码，单文件须自足。`--feedback` 可重复；result 入口会追读其源码、说明、反馈和原 request/response，按原位置解析相对引用并固定实物。反馈的源码/Schema 摘要如有声明必须匹配。只有真实无源码 Implement `design_gap` 和具体诊断才允许省略 kernel。

可重复用 `--reference` 另给自足文件或完整资料目录。Optimize 也核收当前反馈的 `materials`，按反馈文件位置找到固定包，逐项比对相对名、SHA-256 和文件映射总摘要。在输出的 `input/manifest.json` 查 `bindings.references[].snapshot`，从本次输出目录按此路径读取原文。独立手递时，每个根可作为新建 Implement 的 `--reference`，其 `--feedback` 另给本次 Optimize 的 `result.json`。后续 Optimize 读新 Implement 的结果和材料。已有语言或环境记录可直接交付，宿主也可从 checkout 选择影响判断的条目。[从 GPU Wiki 准备普通资料](../schema_design/README.md#从-gpu-wiki-准备普通资料)

首轮结果与同一次外部反馈一同交给新建 Implement 时，`bindings.feedback_closures` 标出各反馈本次实际收到的原路径，具体文件摘要在同一 manifest 的 `files`。接收者据此核对相关诊断及其附件。单独提供修复意见或普通文件仍走原有 `--feedback` 或 `--reference` 入口。

默认 Claude CLI + `qwen3.8-max[1m]` + effort `max`；可覆盖 `--model/--effort`，`--max-calls` 默认 2，`--timeout-s` 默认 3600 秒，可用正有限值覆盖。需要 Python 3.10+、PyYAML 6、jsonschema 4 和已配置 Claude CLI。绝对脚本路径可从其他 cwd 运行；help/import 不读认证或启动模型。连接沿用现有配置/登录，禁用 hooks/MCP/插件，不落盘凭据。

| 决定 | Schema | required_fix |
| --- | --- | --- |
| keep | 引用未改输入快照 | false；不代表旧 kernel 通过本次评测 |
| repair | 引用未改输入快照，notes 给具体代码修复 | 恒为 true |
| revise | 完整有效新稿，有实质解析变化 | 必须明确；仅具体必需问题为 true |

Task/完整 root CONTRACT 解析值、kernel、oracle 和原反馈不变。模型每次决定或修稿均实际查阅相关 DOC/Template；host 接受本次成功 Read，或 `Grep(output_mode="content", -n=true)` 返回的非空 DOC1–6 正文命中。目录搜索须能定位实际命中文档，文件列表、计数、无匹配和错误不计；只保存命中路径与行数，不保存整段工具返回。模型只读输入，通过仅限本次候选文件的 Write/Edit 逐层保存修订，最终 JSON 只返回文件名与决定；host 收稿并在规范化前后核对 Contract，严格重读校验。原稿、真实读取和诊断保留；非法稿/Contract 漂移/关键缺项返回 `decision=null`，不以 keep 隐藏失败。旧成绩不变成本次测量。

输出仅 `input/`、`drafts/NN.json` 和 `drafts/NN/`、新稿 `schema/`、`notes.md`、`result.json`，目录必须全新且不覆盖输入/保护资料。结果含 `status, stop_reason, calls_used, schema, notes, decision, required_fix`；路径相对结果，未有可信诊断的 required_fix 为 null。stdout 一行绝对结果路径，`0/1/2=complete/incomplete/interrupted`。有限调用无 resume，不另外执行 Reviewer 或性能验收。

CPU 检查：`python3 -m unittest discover -s schema_optimize/tools/tests -p 'test_*.py'`。

无新候选内容或最终决定的失败不自动重复相同调用；有部分稿时，修稿复制到新候选目录后继续。原始候选不被规范化覆盖，只有完整终态与 host 检查通过才可交接。
