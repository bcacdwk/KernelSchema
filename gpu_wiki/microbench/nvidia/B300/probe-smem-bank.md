# 共享内存 bank 冲突

按 lane 的地址、bank 映射和每个 lane 的读写宽度区分冲突度，LDSM 的静态证据不能给出未采的冲突计数。 [返回主题](memory.md#smem-bank-ld-shared-b32) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：稀疏性=dense。

固定条件：原格未给具体计时边界。

| 原操作、窗口与状态 | 操作数、并发及工作集 | latency_cyc (cyc) | txn_bytes (B) | conflict/bank_conflicts (count) | conflict/N_way_replay (ratio) | conflict/shared_ld_inst (count) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-9ed994bec95c"></a>ldmatrix.m8n8.x1(LDSM.16.M88) · ["LDSM.16.M88"]<br>SMEM-&gt;reg(matrix) &#124; SMEM &#124; load &#124; default；measured | warp=1；shape=m8n8；x=1；格式=b16(matrix)；访问模式=dependency-chain(loaded data feeds next row addr)；对齐=natural；执行单元=LSU；探针=lat_extra.cu | 39.54 | — | — | — | — | `get c:smem_bank/1ea8984b` · [未报告字段](#missing-7b2db5662b73) |
| <a id="v-6091d7b90fca"></a>ldmatrix.m8n8.x2 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured(SASS static); conflict-metric N/A for LDSM；涉及冲突/重放；按银行冲突、进程级 wavefront、宽度、布局和并发区分。工程中读写/归约混跑是另一窗口。 · CycleScope shared.b300.r1/r2/r2b | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=1；格式=b16(matrix)；访问模式=2x 8x8 b16 matrix；对齐=2B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 64 | — | — | — | `get c:smem_bank/28675ace` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-4d61525d31f7"></a>ld.shared.b32 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88","LDS","LDS.64"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=2；格式=b32；访问模式=stride S=2 (bank=(tid*2)%32)；对齐=4B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 128 | 1.0 | 2.0 | 1.0 | `get c:smem_bank/64b6ea38` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-b44f97b60882"></a>ldmatrix.m8n8.x1 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured(SASS static); conflict-metric N/A for LDSM；涉及冲突/重放；按银行冲突、进程级 wavefront、宽度、布局和并发区分。工程中读写/归约混跑是另一窗口。 · CycleScope shared.b300.r1/r2/r2b | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=1；格式=b16(matrix)；访问模式=8x8 b16 matrix load；对齐=2B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 64 | — | — | — | `get c:smem_bank/6c8442af` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-be760160debf"></a>ld.shared.b32 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88","LDS","LDS.64"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured；涉及冲突/重放 | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=1；格式=b32；访问模式=stride S=1 (bank=(tid*1)%32)；对齐=4B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 128 | 0.0 | 1.0 | 1.0 | `get c:smem_bank/7abe2c80` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-0d73a8887512"></a>ld.shared.b32 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88","LDS","LDS.64"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=4；格式=b32；访问模式=stride S=4 (bank=(tid*4)%32)；对齐=4B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 128 | 3.0 | 4.0 | 1.0 | `get c:smem_bank/8e0115bb` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-b92956fec5be"></a>ld.shared.b32(XOR-swizzle) · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88","LDS","LDS.64"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured；涉及冲突/重放 | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=2；格式=b32；访问模式=stride2 + XOR swizzle；对齐=4B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 128 | 0.0 | 1.0 | 1.0 | `get c:smem_bank/b695abcd` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-3eba8513e8fc"></a>ld.shared.v4.b32 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88","LDS","LDS.64"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured；涉及冲突/重放 | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=1；格式=b128；访问模式=contiguous 128-bit (4-phase)；对齐=16B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 512 | 3.0 | 4.0 | 1.0 | `get c:smem_bank/c05dc1bc` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-08b459fcd6d5"></a>ld.shared.b32 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88","LDS","LDS.64"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=16；格式=b32；访问模式=stride S=16 (bank=(tid*16)%32)；对齐=4B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 128 | 15.0 | 16.0 | 1.0 | `get c:smem_bank/c0f885c7` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-cd21b00fe0b0"></a>ld.shared.b32 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88","LDS","LDS.64"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=8；格式=b32；访问模式=stride S=8 (bank=(tid*8)%32)；对齐=4B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 128 | 7.0 | 8.0 | 1.0 | `get c:smem_bank/ce001289` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-68390e23c690"></a>ld.shared.v2.b32 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88","LDS","LDS.64"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=1；格式=b64；访问模式=contiguous 64-bit (2-phase)；对齐=8B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 256 | 0.0 | 1.0 | 1.0 | `get c:smem_bank/e081b874` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-bb4c60ee25d7"></a>ldmatrix.m8n8.x4 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured(SASS static); conflict-metric N/A for LDSM；涉及冲突/重放；按银行冲突、进程级 wavefront、宽度、布局和并发区分。工程中读写/归约混跑是另一窗口。 · CycleScope shared.b300.r1/r2/r2b | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=1；格式=b16(matrix)；访问模式=4x 8x8 b16 matrix；对齐=2B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 64 | — | — | — | `get c:smem_bank/e9258f4e` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-c668b522fee0"></a>ld.shared.b32(XOR-swizzle) · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88","LDS","LDS.64"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured；涉及冲突/重放 | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=32；格式=b32；访问模式=stride32 + XOR swizzle on bank bits；对齐=4B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 128 | 0.0 | 1.0 | 1.0 | `get c:smem_bank/eae7bbf9` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-bd67872bd8e9"></a>ld.shared.b32 · ["LDSM.16.M88.4","LDSM.16.M88.2","LDSM.16.M88","LDS","LDS.64"]<br>SMEM-&gt;reg &#124; SMEM &#124; load &#124; default；measured | 活动 warp=1；lanes=32；smem_words=8192；elem_stride=32；格式=b32；访问模式=stride S=32 (bank=(tid*32)%32)；对齐=4B；执行单元=LSU(shared)；探针=smem_bank.cu | — | 128 | 31.0 | 32.0 | 1.0 | `get c:smem_bank/fa182914` · [未报告字段](#missing-b44fe1aba5f4) |

## 执行旁证与缺项

状态：核验。执行条件或原格未给的量：sass/measured_shared_ld_inst=1.0 counter native count。

| 对应工况 |
| --- |
| <a id="v-f3d2ade0a2cc"></a>`get c:smem_bank/64b6ea38` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-3880028dc69c"></a>`get c:smem_bank/7abe2c80` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-176614303d70"></a>`get c:smem_bank/8e0115bb` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-c2a2b75e676a"></a>`get c:smem_bank/b695abcd` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-25b404f37d91"></a>`get c:smem_bank/c05dc1bc` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-4a981f61993f"></a>`get c:smem_bank/c0f885c7` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-0184dfb1da13"></a>`get c:smem_bank/ce001289` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-09a2bfbb1f91"></a>`get c:smem_bank/e081b874` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-b3c92744914d"></a>`get c:smem_bank/eae7bbf9` · [未报告字段](#missing-b44fe1aba5f4) |
| <a id="v-3f7e0a63f098"></a>`get c:smem_bank/fa182914` · [未报告字段](#missing-b44fe1aba5f4) |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-7b2db5662b73"></a>ldmatrix.m8n8.x1(LDSM.16.M88) | bw_gbps、conflict、occupancy_pct、sector_util_pct、txn_bytes 为 null | 1 |
| <a id="missing-b44fe1aba5f4"></a>ldmatrix.m8n8.x2、ld.shared.b32、ldmatrix.m8n8.x1、ld.shared.b32(XOR-swizzle)、ld.shared.v4.b32、ld.shared.v2.b32、ldmatrix.m8n8.x4 | bw_gbps、latency_cyc、occupancy_pct、sector_util_pct 为 null | 13 |
