# 拷贝引擎与端点

区分 CE 与 SM 发起拷贝、host 与 device 端点、pinned 与 pageable、单向与双向载荷。 [返回主题](memory.md#copy-engine) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：格式=bytes；访问模式=contiguous；对齐=page；执行单元=copy-engine/DMA；稀疏性=dense；探针=copy_engine.cu；page_gpu=GPU3 (memory.md:358)。

固定条件：原格未给具体计时边界；measured。

| 原操作、窗口与状态 | 操作数、并发及工作集 | txn_bytes (B) | bw_gbps (GB/s) | fixed_us (µs) | 授权查询 |
| --- | --- | --- | --- | --- | --- |
| <a id="v-e19b8d948047"></a>cudaMemcpyAsync<br>DRAM-&gt;DRAM &#124; DMA &#124; d2d &#124; default | nstreams=1；bytes=1048576；host_mem=pinned | 1048576 | 85.56 | — | `get c:copy_engine/00512011` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-4d4fa0112dbc"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；接近平稳吞吐 | nstreams=1；bytes=8388608；host_mem=pinned | 8388608 | 52.86 | — | `get c:copy_engine/0092d930` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-ad1c1ccbd838"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；接近平稳吞吐 | nstreams=1；bytes=1073741824；host_mem=pinned | 1073741824 | 56.85 | — | `get c:copy_engine/03d98f8f` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-2cc358345ccc"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=8388608；host_mem=pinned | 8388608 | 50.29 | — | `get c:copy_engine/0cedafc8` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-cb9a523d67fb"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；固定开销 | nstreams=1；bytes=65536；host_mem=pageable | 65536 | 2.26 | 28.96 | `get c:copy_engine/1017a728` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-cb368a31980a"></a>cudaMemcpyAsync<br>DRAM-&gt;DRAM &#124; DMA &#124; d2d &#124; default；接近平稳吞吐 | nstreams=4；bytes=268435456；host_mem=pinned | 268435456 | 2876.75 | — | `get c:copy_engine/10f619e6` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-0a90b0d83d6a"></a>cudaMemcpyAsync<br>DRAM-&gt;DRAM &#124; DMA &#124; d2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=67108864；host_mem=pinned | 67108864 | 1991.6 | — | `get c:copy_engine/1d68dc68` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-2327151e2a8e"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；接近平稳吞吐 | nstreams=1；bytes=8388608；host_mem=pageable | 8388608 | 11.86 | — | `get c:copy_engine/276e7ff3` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-8cfc38195f7e"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default | nstreams=1；bytes=1048576；host_mem=pinned | 1048576 | 33.4 | — | `get c:copy_engine/2ba9b463` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-06068edf58cc"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；接近平稳吞吐 | nstreams=1；bytes=67108864；host_mem=pinned | 67108864 | 56.73 | — | `get c:copy_engine/2fffa9af` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-81e95f702c2f"></a>cudaMemcpyAsync<br>DRAM-&gt;DRAM &#124; DMA &#124; d2d &#124; default；固定开销 | nstreams=1；bytes=65536；host_mem=pinned | 65536 | 5.75 | 11.392 | `get c:copy_engine/37c51120` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-c0f5489339a0"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=67108864；host_mem=pageable | 67108864 | 12.94 | — | `get c:copy_engine/3f020a63` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-20870ff19ec6"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；固定开销 | nstreams=1；bytes=4096；host_mem=pageable | 4096 | 0.39 | 10.4 | `get c:copy_engine/489a0bb6` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-80f7ac59702c"></a>cudaMemcpyAsync<br>DRAM-&gt;DRAM &#124; DMA &#124; d2d &#124; default；接近平稳吞吐 | nstreams=2；bytes=268435456；host_mem=pinned | 268435456 | 2908.67 | — | `get c:copy_engine/4a3a529a` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-41c197bb252c"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；固定开销 | nstreams=1；bytes=65536；host_mem=pinned | 65536 | 4.79 | 13.696 | `get c:copy_engine/4a8c87eb` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-dd6bff7bf248"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；接近平稳吞吐 | nstreams=1；bytes=1073741824；host_mem=pageable | 1073741824 | 10.38 | — | `get c:copy_engine/4d1a8c76` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-8a179df96d65"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=268435456；host_mem=pinned | 268435456 | 55.66 | — | `get c:copy_engine/4dae4f3b` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-128155454bb0"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=268435456；host_mem=pinned | 268435456 | 55.62 | — | `get c:copy_engine/64dcc819` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-a9ba640b4615"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default | nstreams=1；bytes=1048576；host_mem=pageable | 1048576 | 11.14 | — | `get c:copy_engine/6a984bbe` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-d6752ffe07ed"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；接近平稳吞吐 | nstreams=1；bytes=268435456；host_mem=pinned | 268435456 | 57.19 | — | `get c:copy_engine/75da0865` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-0496ed955058"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=1073741824；host_mem=pinned | 1073741824 | 55.45 | — | `get c:copy_engine/7d8b553a` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-be68d4ff6bf1"></a>cudaMemcpyAsync<br>DRAM-&gt;DRAM &#124; DMA &#124; d2d &#124; default；固定开销 | nstreams=1；bytes=4096；host_mem=pinned | 4096 | 0.35 | 11.68 | `get c:copy_engine/9180c015` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-22aacad48e93"></a>cudaMemcpyAsync<br>DRAM-&gt;DRAM &#124; DMA &#124; d2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=268435456；host_mem=pinned | 268435456 | 2918.79 | — | `get c:copy_engine/937d4f5b` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-8175174248cd"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；接近平稳吞吐 | nstreams=1；bytes=268435456；host_mem=pageable | 268435456 | 10.96 | — | `get c:copy_engine/96924d3e` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-2e291756c24a"></a>cudaMemcpyAsync<br>DRAM-&gt;DRAM &#124; DMA &#124; d2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=8388608；host_mem=pinned | 8388608 | 625.64 | — | `get c:copy_engine/a00443e1` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-471cb0d70d0c"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=67108864；host_mem=pinned | 67108864 | 55.2 | — | `get c:copy_engine/adb0bf54` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-cbb6fdd60aaf"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=4；bytes=268435456；host_mem=pinned | 268435456 | 55.41 | — | `get c:copy_engine/b0be6f75` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-bfd8f2fceada"></a>cudaMemcpyAsync<br>DRAM-&gt;DRAM &#124; DMA &#124; d2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=268435456；host_mem=pinned | 268435456 | 2898.62 | — | `get c:copy_engine/b386bc86` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-3454f5995da0"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；固定开销 | nstreams=1；bytes=4096；host_mem=pinned | 4096 | 0.41 | 10.08 | `get c:copy_engine/b424b747` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-eeb3fecaa5ee"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；接近平稳吞吐 | nstreams=1；bytes=67108864；host_mem=pageable | 67108864 | 11.11 | — | `get c:copy_engine/bc050202` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-cf9a9dbf322f"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；固定开销 | nstreams=1；bytes=4096；host_mem=pageable | 4096 | 0.23 | 18.048 | `get c:copy_engine/bde5f5cb` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-599d59fa9e88"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；固定开销 | nstreams=1；bytes=65536；host_mem=pinned | 65536 | 4.62 | 14.176 | `get c:copy_engine/c09cc707` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-9d450dbe7668"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；固定开销 | nstreams=1；bytes=65536；host_mem=pageable | 65536 | 3.01 | 21.792 | `get c:copy_engine/c149d5e2` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-4ffd946f5575"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default | nstreams=1；bytes=1048576；host_mem=pageable | 1048576 | 9.14 | — | `get c:copy_engine/c5fe757c` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-4707b679c3da"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=8388608；host_mem=pageable | 8388608 | 12.51 | — | `get c:copy_engine/c9d5b5cb` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-1f205e1b6a4e"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default | nstreams=1；bytes=1048576；host_mem=pinned | 1048576 | 33.61 | — | `get c:copy_engine/cc687592` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-b195bf5cf52e"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=1073741824；host_mem=pageable | 1073741824 | 11.16 | — | `get c:copy_engine/d8f4b89f` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-aed75ffe61f1"></a>cudaMemcpyAsync<br>DRAM-&gt;Host &#124; DMA &#124; d2h &#124; default；固定开销 | nstreams=1；bytes=4096；host_mem=pinned | 4096 | 0.31 | 13.056 | `get c:copy_engine/e5b658ab` · [未报告字段](#missing-275d5c50abcd) |
| <a id="v-deff0c75c219"></a>cudaMemcpyAsync<br>DRAM-&gt;DRAM &#124; DMA &#124; d2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=1073741824；host_mem=pinned | 1073741824 | 3193.53 | — | `get c:copy_engine/ecf00296` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-909f7446d85a"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=1；bytes=268435456；host_mem=pageable | 268435456 | 12.56 | — | `get c:copy_engine/f5c34a78` · [未报告字段](#missing-6e815820f4b0) |
| <a id="v-58051ced7333"></a>cudaMemcpyAsync<br>Host-&gt;DRAM &#124; DMA &#124; h2d &#124; default；接近平稳吞吐 | nstreams=2；bytes=268435456；host_mem=pinned | 268435456 | 55.58 | — | `get c:copy_engine/f8b0e895` · [未报告字段](#missing-275d5c50abcd) |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-6e815820f4b0"></a>cudaMemcpyAsync | conflict、fixed_us、latency_cyc、occupancy_pct、sector_util_pct 为 null | 25 |
| <a id="missing-275d5c50abcd"></a>cudaMemcpyAsync | conflict、latency_cyc、occupancy_pct、sector_util_pct 为 null | 16 |
