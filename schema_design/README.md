# 独立 Design

从 Task 自动寻找互补 Schema 近邻，写出完整新 Schema。没有适用近邻也可直接设计。方法见 [DESIGN_SCHEMA.md](../DESIGN_SCHEMA.md)，字段规范只读使用现有 [DOC](../schema_docs/0.common.md) 与 [Template](../schema_template/README.md)。

```sh
python3 schema_design/design_schema.py --task path/to/task.md --out path/to/new-design
```

默认 Claude CLI + `qwen3.8-max[1m]` + effort `max`；`--reference` 可重复，`--model/--effort` 可覆盖，`--max-calls` 默认 3，`--timeout-s` 默认 3600 秒，可用正有限值覆盖。脚本按自身位置定位 checkout，可用绝对脚本路径从其他 cwd 运行。需要 Python 3.10+、PyYAML 6、jsonschema 4 和已配置的 Claude CLI；help/import 不读认证或启动模型。[从 GPU Wiki 准备普通资料](#从-gpu-wiki-准备普通资料)

host 读取 catalog，凭实际 root 和唯一 `dispatch.yaml` 发现近邻。通常各用一次调用选材、写作和按诊断修稿。作者收到最小模板和选中索引全文。固定 Task/绑定资料/原位置与摘要，保留完整 raw/effective/from；模型每次写作或修稿均实际查阅相关 DOC/Template；host 接受本次成功 Read，或 `Grep(output_mode="content", -n=true)` 返回的非空 DOC1–6 正文命中。目录搜索须能定位实际命中文档，文件列表、计数、无匹配和错误不计；只保存命中路径与行数，不保存整段工具返回。模型通过仅限本次候选文件的 Write/Edit 逐层保存草稿，最终 JSON 只返回文件名；host 收取完整文件，规范化并严格重读检查。这里只消费已有验收材料，不自动创建 oracle，不运行 kernel。

输出必须是全新目录，不覆盖输入或保护资料。`input/` 保存固定材料与来源清单，`drafts/NN.json` 保存真正回答、公开工具记录及诊断，`drafts/NN/` 保留原始候选，`schema/` 保存新候选，`notes.md` 说明边界；只有 `result.json.schema` 非空才是可交接 Schema。坏稿保留不冒充成功。材料过大明确失败，不截断。

初始化后 stdout 仅一行绝对 `result.json` 路径；退出码 `0/1/2=complete/incomplete/interrupted`。结果为 `status, stop_reason, calls_used, schema, notes`，路径相对结果。无 resume；每个调用在启动前计数，超时回收进程组，未知进程不启动替代。

保留原 HOME、Claude 配置目录及登录来源；只将配置中的连接 env 补给子进程，进程环境优先。hooks/MCP/插件禁用，凭据不进入输入、prompt、摘要或产物。CLI 工具限制不是 OS 隔离承诺。

CPU 检查：`python3 -m unittest discover -s schema_design/tools/tests -p 'test_*.py'`。

无新候选内容或最终决定的失败不自动重复相同调用；有部分稿时，修稿复制到新候选目录后继续。原始候选不被规范化覆盖，只有完整终态与 host 检查通过才可交接。

## 从 GPU Wiki 准备普通资料

持有 checkout 的准备者先确定要交给下一位的判断，例如核对一条等待边，或选取与本次采集兼容的计时口径。按具体设备、指令、报告采集版或已选编程栈进入原页，核对适用条件，再按需带上原表头和数据行。已有自足的语言文档、环境记录或手写说明可直接用 `--reference` 传入。[GPU Wiki](../gpu_wiki/README.md)

例如，从仓根取 L20D 的 Nsight Compute 2025.4.1.0 正文及 `fmha_fp8/0` 表行。先在同一提交按算子和 case 找到行号。

```sh
pin=dd4836f7c2b2cbf8d8acac29bbccc5dff78292f2
dir=gpu_wiki/profile/nsight-compute/nvidia-sm103/2025.4.1.0
page=$dir/E40002-l20d-capture-medians.md
table=$dir/E40002-l20d-capture-times.tsv
outdir=$(mktemp -d)
git show "$pin:$table" | rg -n '^fmha_fp8\s+0\s'
python3 schema_workflow/tools/wiki_excerpt.py --ref "$pin" \
  --lines "$page" 1 7 --lines "$page" 17 17 --lines "$page" 26 26 \
  --lines "$table" 1 1 --lines "$table" 22 22 --out "$outdir/e40002.json"
```

在本次 Design、Implement、Optimize 或 Workflow 首建命令加 `--reference "$outdir/e40002.json"`。附件保留原文、闭区间行号及文件和选段各自的 SHA-256。提交出处写作 `完整提交:相对文件名`，可在来源 checkout 用 `git show` 复查。正式 DOC2 绑定所需的仓库身份和授权由任务方另行确认。若需要未提交的资料，将 `--ref "$pin"` 换为 `--worktree` 并按工作树原文重新核对行号，出处只标工作树相对文件和实际摘要。

这行五次 capture 各有一次 launch，中位数为 20.832 µs。可据此要求按 capture 汇总逐 launch 纳秒数，再取同一 case 的五窗中位数。它测的是 12 头、D64、page16、返回 LSE 的历史前向。FA4 的目标形状、输出及整段前向时延须按当前 Task 和候选另验。交接时写明原文支撑哪个 Design 或实现要求，并标出影响该决定的待证条件。[采集口径](../gpu_wiki/profile/nsight-compute/nvidia-sm103/2025.4.1.0/E40002-l20d-capture-medians.md#launch)
