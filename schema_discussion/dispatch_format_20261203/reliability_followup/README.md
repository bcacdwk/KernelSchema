# 第一轮 B 装配后复核

18 份 Wiki `current` 仅由顶层 `acceptance.independent_review` 单向引用[独立凭据](selected_for_review.md)：通过本轮 `selected_for` 语义、索引及移出事实去向，不是全流程、P6 或装配后字节的独立验收。凭据固定 [B_checks.json](B_checks.json)，后者固定 [B_verify.py](B_verify.py) 本身；两者及原 `pending` 自检记录不改签。

在本目录运行 `python3 -B B_recheck.py`（需 Git、PyYAML）。无参按受审记录核实事实、各目录实际内容及 v2 前像；不导入或比对现行 Template。把装配字段换回原 `pending` 对象，可恢复 18 份装配前字节。脚本中的 `PENDING_SET` 是**作者装配前实取**的单一校验值：按仓库相对路径排序，对 `SHA256␠␠路径\n` 的 UTF-8 串再取 SHA256；不是独立凭据对 current 的反向签名。

- `--exact-tools`：另比对工作树与受审 `check_identity` 的 38 个规则/工具路径和 SHA256（含新增/缺失检查）；不运行工具。后轮不匹配不推翻历史记录。
- `--validate`：用**当前** Template 独立复测 23 目录的 raw、零改动规范化预览及只读 CLI，仅 18 Wiki 跳过硬件。输出本次规则/工具集合摘要和各目录结果，不要求输出哈希等于 R1，也不回写 R1。旧脚本仅复用其 `validate` 调用顺序，不调用其历史 `verify` 入口。
