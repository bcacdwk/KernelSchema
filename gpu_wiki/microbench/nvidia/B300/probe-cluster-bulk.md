# cluster bulk 与多目的

多目的拷贝区分 rank0 自身完成和所有目的端到达，再比较 tile 与在途数。 [返回主题](memory.md#cluster-bulk) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：稀疏性=dense；探针=cluster_bulk.cu；page_gpu=GPU3 (memory.md:358)。

固定条件：原格未给具体计时边界；measured。

| 原操作、窗口与状态 | 操作数、并发及工作集 | txn_bytes (B) | bw_gbps (GB/s) | latency_cyc (cyc) | B_per_cyc (B/cyc) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-5a8c86a0622c"></a>cp.async.bulk.tensor.2d.tile.multicast::cluster · ["UTMALDG.2D.MULTICAST"]<br>DRAM-&gt;N-CTA SMEM(multicast) &#124; cold-DRAM(&gt;L2) &#124; load(multicast) &#124; default；受时延限制 | cluster_dim=8；stages=1；tileBytes=8192；ctaMask_targets=8；nTiles=512；格式=fp16(2B)；访问模式=broadcast(1 read -&gt; N CTA)；对齐=128B(TMA box)；执行单元=TMA-unit | 8192 | 77.39 | 1709.4 | — | `get c:cluster_bulk/0e0b8ab3` · [未报告字段](#missing-160d471a5606) |
| <a id="v-57ff8d84c701"></a>cp.async.bulk.tensor.2d.tile.multicast::cluster · ["UTMALDG.2D.MULTICAST"]<br>DRAM-&gt;N-CTA SMEM(multicast) &#124; cold-DRAM(&gt;L2) &#124; load(multicast) &#124; default；受时延限制 | cluster_dim=8；stages=1；tileBytes=16384；ctaMask_targets=8；nTiles=512；格式=fp16(2B)；访问模式=broadcast(1 read -&gt; N CTA)；对齐=128B(TMA box)；执行单元=TMA-unit | 16384 | 116.03 | 2279.7 | — | `get c:cluster_bulk/138dc07f` · [未报告字段](#missing-160d471a5606) |
| <a id="v-6672971471eb"></a>cp.async.bulk.tensor.2d.tile.multicast::cluster · ["UTMALDG.2D.MULTICAST"]<br>DRAM-&gt;N-CTA SMEM(multicast) &#124; cold-DRAM(&gt;L2) &#124; load(multicast) &#124; default；受时延限制 | cluster_dim=4；stages=1；tileBytes=8192；ctaMask_targets=4；nTiles=512；格式=fp16(2B)；访问模式=broadcast(1 read -&gt; N CTA)；对齐=128B(TMA box)；执行单元=TMA-unit | 8192 | 38.96 | 1696.6 | — | `get c:cluster_bulk/1c73e0ae` · [未报告字段](#missing-160d471a5606) |
| <a id="v-952a8b9058b0"></a>cp.async.bulk.tensor.2d.tile.multicast::cluster · ["UTMALDG.2D.MULTICAST"]<br>DRAM-&gt;N-CTA SMEM(multicast) &#124; cold-DRAM(&gt;L2) &#124; load(multicast) &#124; default；受时延限制 | cluster_dim=2；stages=1；tileBytes=4096；ctaMask_targets=2；nTiles=512；格式=fp16(2B)；访问模式=broadcast(1 read -&gt; N CTA)；对齐=128B(TMA box)；执行单元=TMA-unit | 4096 | 10.05 | 1646.0 | — | `get c:cluster_bulk/4142ee63` · [未报告字段](#missing-160d471a5606) |
| <a id="v-527b10be3357"></a>cp.async.bulk.tensor.2d.tile.multicast::cluster · ["UTMALDG.2D.MULTICAST"]<br>DRAM-&gt;N-CTA SMEM(multicast) &#124; cold-DRAM(&gt;L2) &#124; load(multicast) &#124; default；受时延限制 | cluster_dim=4；stages=1；tileBytes=16384；ctaMask_targets=4；nTiles=512；格式=fp16(2B)；访问模式=broadcast(1 read -&gt; N CTA)；对齐=128B(TMA box)；执行单元=TMA-unit | 16384 | 58.0 | 2280.6 | — | `get c:cluster_bulk/4a726103` · [未报告字段](#missing-160d471a5606) |
| <a id="v-9e562fa7552d"></a>cp.async.bulk.tensor.2d.tile.multicast::cluster · ["UTMALDG.2D.MULTICAST"]<br>DRAM-&gt;N-CTA SMEM(multicast) &#124; cold-DRAM(&gt;L2) &#124; load(multicast) &#124; default；受时延限制 | cluster_dim=2；stages=1；tileBytes=16384；ctaMask_targets=2；nTiles=512；格式=fp16(2B)；访问模式=broadcast(1 read -&gt; N CTA)；对齐=128B(TMA box)；执行单元=TMA-unit | 16384 | 29.79 | 2220.4 | — | `get c:cluster_bulk/6c1b0fb3` · [未报告字段](#missing-160d471a5606) |
| <a id="v-d1793e3ddc51"></a>cp.async.bulk.tensor.2d.tile.multicast::cluster · ["UTMALDG.2D.MULTICAST"]<br>DRAM-&gt;N-CTA SMEM(multicast) &#124; cold-DRAM(&gt;L2) &#124; load(multicast) &#124; default；受时延限制 | cluster_dim=2；stages=1；tileBytes=8192；ctaMask_targets=2；nTiles=512；格式=fp16(2B)；访问模式=broadcast(1 read -&gt; N CTA)；对齐=128B(TMA box)；执行单元=TMA-unit | 8192 | 19.89 | 1662.3 | — | `get c:cluster_bulk/72f43428` · [未报告字段](#missing-160d471a5606) |
| <a id="v-910d714f135f"></a>cp.async.bulk.shared::cluster.shared::cta · ["UBLKCP.S.S"]<br>SMEM-&gt;peer-SMEM(cluster bulk) &#124; on-chip SMEM &#124; store(peer) &#124; default；m5 是成对 expect_tx + 异步 peer 拷贝的连续发射间隔。 | cluster_dim=2；tileBytes=4096；格式=u32；访问模式=cluster peer-write；对齐=128B；执行单元=TMA/bulk-engine；bit_exact=consumer received producer tile (dbg0=0,dbgN=nW-1) | 4096 | — | 191.07 | 21.44 | `get c:cluster_bulk/87d4e310` · [未报告字段](#missing-2ad493fd03b5) |
| <a id="v-a491be944f81"></a>cp.async.bulk.tensor.2d.tile.multicast::cluster · ["UTMALDG.2D.MULTICAST"]<br>DRAM-&gt;N-CTA SMEM(multicast) &#124; cold-DRAM(&gt;L2) &#124; load(multicast) &#124; default；受时延限制 | cluster_dim=8；stages=1；tileBytes=4096；ctaMask_targets=8；nTiles=512；格式=fp16(2B)；访问模式=broadcast(1 read -&gt; N CTA)；对齐=128B(TMA box)；执行单元=TMA-unit | 4096 | 39.04 | 1693.9 | — | `get c:cluster_bulk/aa25c6fc` · [未报告字段](#missing-160d471a5606) |
| <a id="v-1d82d6732ccd"></a>cp.async.bulk.shared::cluster.shared::cta · ["UBLKCP.S.S"]<br>SMEM-&gt;peer-SMEM(cluster bulk) &#124; on-chip SMEM &#124; store(peer) &#124; default；受发射限制；m5 是成对 expect_tx + 异步 peer 拷贝的连续发射间隔。 | cluster_dim=2；tileBytes=1024；格式=u32；访问模式=cluster peer-write；对齐=128B；执行单元=TMA/bulk-engine；bit_exact=consumer received producer tile (dbg0=0,dbgN=nW-1) | 1024 | — | 50.82 | 20.15 | `get c:cluster_bulk/d425ffa2` · [未报告字段](#missing-2ad493fd03b5) |
| <a id="v-b0fee86cf764"></a>cp.async.bulk.tensor.2d.tile.multicast::cluster · ["UTMALDG.2D.MULTICAST"]<br>DRAM-&gt;N-CTA SMEM(multicast) &#124; cold-DRAM(&gt;L2) &#124; load(multicast) &#124; default；受时延限制 | cluster_dim=4；stages=1；tileBytes=4096；ctaMask_targets=4；nTiles=512；格式=fp16(2B)；访问模式=broadcast(1 read -&gt; N CTA)；对齐=128B(TMA box)；执行单元=TMA-unit | 4096 | 19.66 | 1681.2 | — | `get c:cluster_bulk/f57dd69b` · [未报告字段](#missing-160d471a5606) |
| <a id="v-900592cadac6"></a>cp.async.bulk.shared::cluster.shared::cta · ["UBLKCP.S.S"]<br>SMEM-&gt;peer-SMEM(cluster bulk) &#124; on-chip SMEM &#124; store(peer) &#124; default；m5 是成对 expect_tx + 异步 peer 拷贝的连续发射间隔。 | cluster_dim=2；tileBytes=16384；格式=u32；访问模式=cluster peer-write；对齐=128B；执行单元=TMA/bulk-engine；bit_exact=consumer received producer tile (dbg0=0,dbgN=nW-1) | 16384 | — | 764.19 | 21.44 | `get c:cluster_bulk/fc4ae1eb` · [未报告字段](#missing-2ad493fd03b5) |

## 执行旁证与缺项

| 对应工况 | 状态 | provenance/clean_raw token cyc_per_tile (cyc/tile) | provenance/clean_raw token dram_saving (x (reported traffic model)) | provenance/dram_saving_x (x (reported traffic model)) | provenance/clean_raw token issue_cyc_per_op (cyc/op issue) | provenance/clean_raw token B_per_cyc (B/cyc) |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-9db9999abd8c"></a>`get c:cluster_bulk/0e0b8ab3` · [未报告字段](#missing-160d471a5606) | 核验 | 1709.4 | 8.0 | 8 | — | — |
| <a id="v-abe4d73c4d76"></a>`get c:cluster_bulk/138dc07f` · [未报告字段](#missing-160d471a5606) | 核验 | 2279.7 | 8.0 | 8 | — | — |
| <a id="v-d9e5d90e6ee9"></a>`get c:cluster_bulk/1c73e0ae` · [未报告字段](#missing-160d471a5606) | 核验 | 1696.6 | 4.0 | 4 | — | — |
| <a id="v-0a693d60b336"></a>`get c:cluster_bulk/4142ee63` · [未报告字段](#missing-160d471a5606) | 核验 | 1646.0 | 2.0 | 2 | — | — |
| <a id="v-afc72a96e562"></a>`get c:cluster_bulk/4a726103` · [未报告字段](#missing-160d471a5606) | 核验 | 2280.6 | 4.0 | 4 | — | — |
| <a id="v-8d3b214658f6"></a>`get c:cluster_bulk/6c1b0fb3` · [未报告字段](#missing-160d471a5606) | 核验 | 2220.4 | 2.0 | 2 | — | — |
| <a id="v-5467f514da44"></a>`get c:cluster_bulk/72f43428` · [未报告字段](#missing-160d471a5606) | 核验 | 1662.3 | 2.0 | 2 | — | — |
| <a id="v-e127e3fab4e6"></a>`get c:cluster_bulk/87d4e310` · [未报告字段](#missing-2ad493fd03b5) | 核验 | — | — | — | 191.07 | 21.44 |
| <a id="v-d9cdf373c1b5"></a>`get c:cluster_bulk/aa25c6fc` · [未报告字段](#missing-160d471a5606) | 核验 | 1693.9 | 8.0 | 8 | — | — |
| <a id="v-817ded952c41"></a>`get c:cluster_bulk/d425ffa2` · [未报告字段](#missing-2ad493fd03b5) | 核验 | — | — | — | 50.82 | 20.15 |
| <a id="v-4268077bae84"></a>`get c:cluster_bulk/f57dd69b` · [未报告字段](#missing-160d471a5606) | 核验 | 1681.2 | 4.0 | 4 | — | — |
| <a id="v-be2d1779a13a"></a>`get c:cluster_bulk/fc4ae1eb` · [未报告字段](#missing-2ad493fd03b5) | 核验 | — | — | — | 764.19 | 21.44 |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-160d471a5606"></a>cp.async.bulk.tensor.2d.tile.multicast::cluster | conflict、occupancy_pct、sector_util_pct 为 null | 9 |
| <a id="missing-2ad493fd03b5"></a>cp.async.bulk.shared::cluster.shared::cta | bw_gbps、conflict、occupancy_pct、sector_util_pct 为 null | 3 |
