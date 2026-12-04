# mma_handshake：已返回的原曲线能回答什么？ 等实验

[返回主题](warp-collectives.md#mma-handshake) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## mma_handshake：按原下标读曲线

| 确切原字段 | 返回下标 → 原值 | 单位、来源与测量轴 | 回查一个实见点 |
| --- | --- | --- | --- |
| <a id="v-32b7631e00f5"></a>`mma_handshake.cyc_per_mma_no_wait.curve.items` | 0→263.4，1→174.7，2→106.0，3→78.9，4→66.5，5→65.3 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/mma_handshake.cyc_per_mma_no_wait.curve.items[0]` · `q:arch/mma_handshake.cyc_per_mma_no_wait.curve.items` + 表内方括号下标 |
| <a id="v-7b5a9729e01b"></a>`mma_handshake.cyc_per_mma_wait_each_group.curve.items` | 0→394.5，1→245.2，2→140.8，3→117.5，4→85.4，5→74.7 | 原 unit 未列；下标为返回顺序，物理轴未列 · unknown | `get q:arch/mma_handshake.cyc_per_mma_wait_each_group.curve.items[0]` · `q:arch/mma_handshake.cyc_per_mma_wait_each_group.curve.items` + 表内方括号下标 |

## mma_handshake 的参数与测量口径

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-cad03be55ae9"></a>`get q:arch/mma_handshake.cyc_per_mma_no_wait` | cyc_per_mma 无单标量；measured |
| <a id="v-736e39fca0b3"></a>`get q:arch/mma_handshake.cyc_per_mma_wait_each_group` | cyc_per_mma 无单标量；measured |
| <a id="v-0d25b5132786"></a>`get q:arch/mma_handshake.depth_does_not_help` | true measured |
| <a id="v-9d1f6e71ceed"></a>`get q:arch/mma_handshake.steady_state_no_wait_cyc_per_mma` | 64.2 cyc measured |
| <a id="v-c478395df779"></a>`get q:arch/mma_handshake.try_wait_instruction_cyc` | 31.7 cyc measured |
| <a id="v-fe756b3dadeb"></a>`get q:arch/mma_handshake.wait_for_mma_completion_exposed_cyc` | 179.2 cyc measured |
