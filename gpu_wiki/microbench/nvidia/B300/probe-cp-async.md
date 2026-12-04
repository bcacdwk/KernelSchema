# 异步 global→shared

一次搬运的线宽、cache 形态、stage 数和 wait group 决定热窗口。 [返回主题](memory.md#cp-async) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：grid=592；block=256；nTilesPerCTA=64；格式=byte-agnostic；访问模式=contiguous；执行单元=LSU(LDGSTS)；稀疏性=dense；探针=cp_async.cu。

固定条件：原格未给具体计时边界；measured。

| 原操作、窗口与状态 | 操作数、并发及工作集 | txn_bytes (B) | bw_gbps (GB/s) | conflict/sectors_per_req (sector/request) | 授权查询 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-eced2694159e"></a>cp.async.cg.shared.global(16B/LDGSTS.BYPASS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; cg/L1-bypass | stages=2；smem_bytes=16400；occ_pct=47.57；tile_bytes=8192；cp_size_B=16；chunks_per_thread=2；对齐=16B | 512 | 5702.13 | 0.0 | `get c:cp_async/0ff7f3af` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-cb16a225c85a"></a>cp.async.ca.shared.global(16B/LDGSTS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; ca/L1-cache | stages=4；smem_bytes=32784；occ_pct=44.28；tile_bytes=8192；cp_size_B=16；chunks_per_thread=2；对齐=16B | 512 | 5189.58 | 16.0 | `get c:cp_async/11f87788` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-1355941e76f6"></a>cp.async.cg.shared.global(16B/LDGSTS.BYPASS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; cg/L1-bypass | stages=4；smem_bytes=131088；occ_pct=12.47；tile_bytes=32768；cp_size_B=16；chunks_per_thread=8；对齐=16B | 512 | 4604.48 | 0.0 | `get c:cp_async/1f18aeae` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-8131235a45a9"></a>cp.async.cg.shared.global(16B/LDGSTS.BYPASS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; cg/L1-bypass | stages=4；smem_bytes=32784；occ_pct=46.56；tile_bytes=8192；cp_size_B=16；chunks_per_thread=2；对齐=16B | 512 | 6181.85 | 0.0 | `get c:cp_async/25652efd` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-ef02558edbf2"></a>cp.async.ca.shared.global(16B/LDGSTS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; ca/L1-cache | stages=4；smem_bytes=32784；occ_pct=44.34；tile_bytes=8192；cp_size_B=16；chunks_per_thread=2；对齐=16B | 512 | 5178.5 | 16.0 | `get c:cp_async/31046b01` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-793206a97b5b"></a>cp.async.cg.shared.global(16B/LDGSTS.BYPASS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; cg/L1-bypass | stages=1；smem_bytes=8208；occ_pct=48.59；tile_bytes=8192；cp_size_B=16；chunks_per_thread=2；对齐=16B | 512 | 4157.45 | 0.0 | `get c:cp_async/3c7b83f8` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-52bc7ab6da19"></a>cp.async.ca.shared.global(4B/LDGSTS.32b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; ca/L1-cache | stages=4；smem_bytes=32784；occ_pct=41.52；tile_bytes=8192；cp_size_B=4；chunks_per_thread=8；对齐=4B | 128 | 2344.53 | 4.0 | `get c:cp_async/450ba080` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-5054b57b81ab"></a>cp.async.cg.shared.global(16B/LDGSTS.BYPASS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; cg/L1-bypass | stages=4；smem_bytes=16400；occ_pct=43.06；tile_bytes=4096；cp_size_B=16；chunks_per_thread=1；对齐=16B | 512 | 4536.64 | 0.0 | `get c:cp_async/4652c197` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-c71efbe965ff"></a>cp.async.cg.shared.global(16B/LDGSTS.BYPASS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; cg/L1-bypass | stages=4；smem_bytes=65552；occ_pct=33.17；tile_bytes=16384；cp_size_B=16；chunks_per_thread=4；对齐=16B | 512 | 5564.73 | 0.0 | `get c:cp_async/79c41ef0` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-0d456c457fa6"></a>cp.async.cg.shared.global(16B/LDGSTS.BYPASS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; cg/L1-bypass | stages=4；smem_bytes=32784；occ_pct=47.25；tile_bytes=8192；cp_size_B=16；chunks_per_thread=2；对齐=16B | 512 | 6119.45 | 0.0 | `get c:cp_async/ad2088c8` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-84acf8b7b2f1"></a>cp.async.cg.shared.global(16B/LDGSTS.BYPASS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; cg/L1-bypass | stages=8；smem_bytes=65552；occ_pct=28.82；tile_bytes=8192；cp_size_B=16；chunks_per_thread=2；对齐=16B | 512 | 5131.92 | 0.0 | `get c:cp_async/bcd5fed8` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-1118254162ba"></a>cp.async.ca.shared.global(8B/LDGSTS.64b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; ca/L1-cache | stages=4；smem_bytes=32784；occ_pct=41.23；tile_bytes=8192；cp_size_B=8；chunks_per_thread=4；对齐=8B | 256 | 3933.22 | 8.0 | `get c:cp_async/e63e7291` · [未报告字段](#missing-cef34eef45cf) |
| <a id="v-0ee21cbdb69a"></a>cp.async.cg.shared.global(16B/LDGSTS.BYPASS.128b) · ["LDGSTS.E","LDGSTS.E.64","LDGSTS.E.128","LDGSTS.E.BYPASS.128"]<br>DRAM-&gt;SMEM(cp.async) &#124; cold-DRAM(&gt;L2) &#124; load(g-&gt;smem) &#124; cg/L1-bypass | stages=12；smem_bytes=98320；occ_pct=24.31；tile_bytes=8192；cp_size_B=16；chunks_per_thread=2；对齐=16B | 512 | 5041.23 | 0.0 | `get c:cp_async/ec0be7a1` · [未报告字段](#missing-cef34eef45cf) |

## 执行旁证与缺项

| 对应工况 | 状态 | occupancy_pct (%) | sass/measured_ldgsts_inst (counter native count) | sass/measured_bypass_inst (counter native count) |
| --- | --- | --- | --- | --- |
| <a id="v-5618a7f1e0a9"></a>`get c:cp_async/0ff7f3af` · [未报告字段](#missing-cef34eef45cf) | 核验 | 47.57 | 303104.0 | 303104.0 |
| <a id="v-3b085581221e"></a>`get c:cp_async/11f87788` · [未报告字段](#missing-cef34eef45cf) | 核验 | 44.28 | 303104.0 | 0.0 |
| <a id="v-7aa7747c78aa"></a>`get c:cp_async/1f18aeae` · [未报告字段](#missing-cef34eef45cf) | 核验 | 12.47 | 1212416.0 | 1212416.0 |
| <a id="v-6950cda1c540"></a>`get c:cp_async/25652efd` · [未报告字段](#missing-cef34eef45cf) | 核验 | 46.56 | 303104.0 | 303104.0 |
| <a id="v-daa1d2e1efba"></a>`get c:cp_async/31046b01` · [未报告字段](#missing-cef34eef45cf) | 核验 | 44.34 | 303104.0 | 0.0 |
| <a id="v-4b9f8bf69d86"></a>`get c:cp_async/3c7b83f8` · [未报告字段](#missing-cef34eef45cf) | 核验 | 48.59 | 303104.0 | 303104.0 |
| <a id="v-b5ec9bedf4a1"></a>`get c:cp_async/450ba080` · [未报告字段](#missing-cef34eef45cf) | 核验 | 41.52 | 1212416.0 | 0.0 |
| <a id="v-ee5aa6ea636a"></a>`get c:cp_async/4652c197` · [未报告字段](#missing-cef34eef45cf) | 核验 | 43.06 | 151552.0 | 151552.0 |
| <a id="v-521d2076e234"></a>`get c:cp_async/79c41ef0` · [未报告字段](#missing-cef34eef45cf) | 核验 | 33.17 | 606208.0 | 606208.0 |
| <a id="v-a2115a0b17d9"></a>`get c:cp_async/ad2088c8` · [未报告字段](#missing-cef34eef45cf) | 核验 | 47.25 | 303104.0 | 303104.0 |
| <a id="v-5a5ba40e7a37"></a>`get c:cp_async/bcd5fed8` · [未报告字段](#missing-cef34eef45cf) | 核验 | 28.82 | 303104.0 | 303104.0 |
| <a id="v-18991c9361fa"></a>`get c:cp_async/e63e7291` · [未报告字段](#missing-cef34eef45cf) | 核验 | 41.23 | 606208.0 | 0.0 |
| <a id="v-8822baca9dd1"></a>`get c:cp_async/ec0be7a1` · [未报告字段](#missing-cef34eef45cf) | 核验 | 24.31 | 303104.0 | 303104.0 |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-cef34eef45cf"></a>cp.async.cg.shared.global(16B/LDGSTS.BYPASS.128b)、cp.async.ca.shared.global(16B/LDGSTS.128b)、cp.async.ca.shared.global(4B/LDGSTS.32b)、cp.async.ca.shared.global(8B/LDGSTS.64b) | latency_cyc、sector_util_pct 为 null | 13 |
