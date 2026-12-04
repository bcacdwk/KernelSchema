# 远端共享内存

shared 地址位于本地或远端 CTA 会改变路径；必须核 cluster 大小和目标 rank。 [返回主题](memory.md#dsmem) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：cluster_dim=2；格式=b32；对齐=4B；执行单元=LSU(cluster shared)；稀疏性=dense；探针=dsmem.cu。

固定条件：原格未给具体计时边界；measured。

| 原操作、窗口与状态 | 操作数、并发及工作集 | latency_cyc (cyc) | txn_bytes (B) | conflict/B_per_cyc (B/cyc) | 授权查询 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-46f4c3df13ab"></a>ld.shared.b32(local)<br>local SMEM-&gt;reg &#124; peer-SMEM(cluster) &#124; load &#124; default | 访问模式=pointer-chase(single cycle) | 38.01 | — | — | `get c:dsmem/5e6c0f4f` · [未报告字段](#missing-4c2db28bf589) |
| <a id="v-a812d6e970a3"></a>ld.shared.v4(local)<br>local SMEM-&gt;reg &#124; peer-SMEM(cluster) &#124; load &#124; default | block=256；访问模式=128-bit streaming (256 thr) | — | 512 | 86.1 | `get c:dsmem/9a23b9cd` · [未报告字段](#missing-c15b57137bf6) |
| <a id="v-d42b6c996cad"></a>ld.shared::cluster.b32(peer)<br>DSMEM peer(SM-&gt;SM)-&gt;reg &#124; peer-SMEM(cluster) &#124; load &#124; default | 访问模式=pointer-chase(single cycle) | 201.01 | — | — | `get c:dsmem/a5652521` · [未报告字段](#missing-4c2db28bf589) |
| <a id="v-2ac34c91d9f7"></a>ld.shared::cluster.v4(peer)<br>DSMEM peer(SM-&gt;SM)-&gt;reg &#124; peer-SMEM(cluster) &#124; load &#124; default | block=256；访问模式=128-bit streaming (256 thr) | — | 512 | 18.4 | `get c:dsmem/b63885d9` · [未报告字段](#missing-c15b57137bf6) |

## 执行旁证与缺项

状态：核验。

| 对应工况 | 执行条件或原格未给的量 |
| --- | --- |
| <a id="v-bc8ea4c8491a"></a>`get c:dsmem/5e6c0f4f` · [未报告字段](#missing-4c2db28bf589) | provenance/clean_raw token cyc_per_load=38.01 cyc/load |
| <a id="v-9b6af76a406c"></a>`get c:dsmem/9a23b9cd` · [未报告字段](#missing-c15b57137bf6) | provenance/clean_raw token B_per_cyc=86.10 B/cyc |
| <a id="v-4e268e6a0cd6"></a>`get c:dsmem/a5652521` · [未报告字段](#missing-4c2db28bf589) | provenance/clean_raw token cyc_per_load=201.01 cyc/load |
| <a id="v-dd31ced6736d"></a>`get c:dsmem/b63885d9` · [未报告字段](#missing-c15b57137bf6) | provenance/clean_raw token B_per_cyc=18.40 B/cyc |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-4c2db28bf589"></a>ld.shared.b32(local)、ld.shared::cluster.b32(peer) | bw_gbps、conflict、occupancy_pct、sector_util_pct、txn_bytes 为 null | 2 |
| <a id="missing-c15b57137bf6"></a>ld.shared.v4(local)、ld.shared::cluster.v4(peer) | bw_gbps、latency_cyc、occupancy_pct、sector_util_pct 为 null | 2 |
