# 向量访问的对齐

向量访问须区分自然对齐与错位情形，并核 256-bit 形态是否实际生成。 [返回主题](memory.md#v8-align) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：block=256；bytes=536870912；dim=1D；格式=fp32(4B)；访问模式=contiguous；执行单元=LSU；稀疏性=dense；探针=v8_align.cu；page_gpu=GPU2 (memory.md:320)。

固定条件：DRAM-&gt;reg &#124; cold-DRAM &#124; load &#124; default；原格未给具体计时边界。

| 原操作、窗口与状态 | 操作数、并发及工作集 | txn_bytes (B) | bw_gbps (GB/s) | sector_util_pct (%) | conflict/sectors_per_req (sector/request) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-02904f976462"></a>ld.global.v8.f32(LDG.E.256) · ["LDG.E.ENL2.256"] &#124; LDG.E.ENL2.256<br>measured | grid=592；vec_bits=256；per_thread_bytes=32；对齐=offset=32B (natural=32B) | 32 | 6184.01 | 100.0 | 8 | `get c:v8_align/10ff58c7` · [未报告字段](#missing-67f3ff6342f7) |
| <a id="v-7c59ec177cd5"></a>ld.global.v8.f32(LDG.E.256) · ["LDG.E.ENL2.256"] &#124; LDG.E.ENL2.256<br>measured | grid=296；vec_bits=256；per_thread_bytes=32；对齐=offset=0B (natural=32B) | 32 | 4224.93 | 100.0 | 8 | `get c:v8_align/2ddf94ba` · [未报告字段](#missing-67f3ff6342f7) |
| <a id="v-d264b64f271c"></a>ld.global.v8.f32(LDG.E.256) · ["LDG.E.ENL2.256"] &#124; LDG.E.ENL2.256<br>measured | grid=1184；vec_bits=256；per_thread_bytes=32；对齐=offset=0B (natural=32B) | 32 | 6756.83 | 100.0 | 8 | `get c:v8_align/2e654524` · [未报告字段](#missing-67f3ff6342f7) |
| <a id="v-933708d6dd62"></a>ld.global.v8.f32(LDG.E.256) · ["LDG.E.ENL2.256"] &#124; LDG.E.ENL2.256<br>阻塞或无有效目标数；错位会失败 · 受阻；按 ATH 的 vector/alignment 条件；外部访存或 compiler 对象没有同一 lane 对齐 sweep。 | grid=592；vec_bits=256；per_thread_bytes=32；对齐=offset=4B (natural=32B) | 32 | — | — | 8 | `get c:v8_align/427ee31b` · [未报告字段](#missing-3272624a4dd9) |
| <a id="v-82ef4d896a50"></a>ld.global.v8.f32(LDG.E.256) · ["LDG.E.ENL2.256"] &#124; LDG.E.ENL2.256<br>阻塞或无有效目标数；错位会失败 · 受阻；按 ATH 的 vector/alignment 条件；外部访存或 compiler 对象没有同一 lane 对齐 sweep。 | grid=592；vec_bits=256；per_thread_bytes=32；对齐=offset=48B (natural=32B) | 32 | — | — | 8 | `get c:v8_align/44d0b857` · [未报告字段](#missing-3272624a4dd9) |
| <a id="v-0df22e85c40f"></a>ld.global.v8.f32(LDG.E.256) · ["LDG.E.ENL2.256"] &#124; LDG.E.ENL2.256<br>measured | grid=148；vec_bits=256；per_thread_bytes=32；对齐=offset=0B (natural=32B) | 32 | 2361.33 | 100.0 | 8 | `get c:v8_align/7112f968` · [未报告字段](#missing-67f3ff6342f7) |
| <a id="v-a361c18e855b"></a>ld.global.v8.f32(LDG.E.256) · ["LDG.E.ENL2.256"] &#124; LDG.E.ENL2.256<br>阻塞或无有效目标数；错位会失败 · 受阻；按 ATH 的 vector/alignment 条件；外部访存或 compiler 对象没有同一 lane 对齐 sweep。 | grid=592；vec_bits=256；per_thread_bytes=32；对齐=offset=16B (natural=32B) | 32 | — | — | 8 | `get c:v8_align/74aae979` · [未报告字段](#missing-3272624a4dd9) |
| <a id="v-9ac1dade8202"></a>ld.global.v4.f32(LDG.E.128) · ["LDG.E.128.CONSTANT"] &#124; LDG.E.128<br>measured | grid=592；vec_bits=128；per_thread_bytes=16；对齐=offset=0B (natural=16B) | 16 | 4473.92 | 100.0 | — | `get c:v8_align/89c04cf4` · [未报告字段](#missing-0e212074e4ee) |
| <a id="v-9258a8ccdd6a"></a>ld.global.v4.f32(LDG.E.128) · ["LDG.E.128.CONSTANT"] &#124; LDG.E.128<br>阻塞或无有效目标数；错位会失败 · 受阻；按 ATH 的 vector/alignment 条件；外部访存或 compiler 对象没有同一 lane 对齐 sweep。 | grid=592；vec_bits=128；per_thread_bytes=16；对齐=offset=4B (natural=16B) | 16 | — | — | — | `get c:v8_align/9541527b` · [未报告字段](#missing-1ebd950e60a9) |
| <a id="v-3c4328d65661"></a>ld.global.v4.f32(LDG.E.128) · ["LDG.E.128.CONSTANT"] &#124; LDG.E.128<br>阻塞或无有效目标数；错位会失败 · 受阻；按 ATH 的 vector/alignment 条件；外部访存或 compiler 对象没有同一 lane 对齐 sweep。 | grid=592；vec_bits=128；per_thread_bytes=16；对齐=offset=8B (natural=16B) | 16 | — | — | — | `get c:v8_align/afe40d71` · [未报告字段](#missing-1ebd950e60a9) |
| <a id="v-f615fa8f7c44"></a>ld.global.v8.f32(LDG.E.256) · ["LDG.E.ENL2.256"] &#124; LDG.E.ENL2.256<br>measured | grid=592；vec_bits=256；per_thread_bytes=32；对齐=offset=0B (natural=32B) | 32 | 6216.09 | 100.0 | 8 | `get c:v8_align/d7600442` · [未报告字段](#missing-67f3ff6342f7) |
| <a id="v-87dfb185fcf3"></a>ld.global.v8.f32(LDG.E.256) · ["LDG.E.ENL2.256"] &#124; LDG.E.ENL2.256<br>阻塞或无有效目标数；错位会失败 · 受阻；按 ATH 的 vector/alignment 条件；外部访存或 compiler 对象没有同一 lane 对齐 sweep。 | grid=592；vec_bits=256；per_thread_bytes=32；对齐=offset=8B (natural=32B) | 32 | — | — | 8 | `get c:v8_align/d8fd1918` · [未报告字段](#missing-3272624a4dd9) |
| <a id="v-70cea66e28c6"></a>ld.global.v8.f32(LDG.E.256) · ["LDG.E.ENL2.256"] &#124; LDG.E.ENL2.256<br>measured | grid=592；vec_bits=256；per_thread_bytes=32；对齐=offset=0B (natural=32B) | 32 | 6186.29 | 100.0 | 8 | `get c:v8_align/db43c407` · [未报告字段](#missing-67f3ff6342f7) |
| <a id="v-1c8395cc5523"></a>ld.global.v4.f32(LDG.E.128) · ["LDG.E.128.CONSTANT"] &#124; LDG.E.128<br>measured | grid=592；vec_bits=128；per_thread_bytes=16；对齐=offset=16B (natural=16B) | 16 | 4418.55 | 100.0 | — | `get c:v8_align/fc3a3ee0` · [未报告字段](#missing-0e212074e4ee) |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-67f3ff6342f7"></a>ld.global.v8.f32(LDG.E.256) | latency_cyc、occupancy_pct 为 null | 6 |
| <a id="missing-3272624a4dd9"></a>ld.global.v8.f32(LDG.E.256) | bw_gbps、latency_cyc、occupancy_pct、sector_util_pct 为 null | 4 |
| <a id="missing-0e212074e4ee"></a>ld.global.v4.f32(LDG.E.128) | conflict/sectors_per_req、latency_cyc、occupancy_pct 为 null | 2 |
| <a id="missing-1ebd950e60a9"></a>ld.global.v4.f32(LDG.E.128) | bw_gbps、conflict/sectors_per_req、latency_cyc、occupancy_pct、sector_util_pct 为 null | 2 |
