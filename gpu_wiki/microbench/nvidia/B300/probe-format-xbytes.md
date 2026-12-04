# payload 与事务字节

比较逻辑输入、实际事务字节和指令操作数宽度，打包元素与 block scale 分开计算。 [返回主题](memory.md#format) · [Wiki 入口](../../../README.md)

ATH 选取的读数与工程判断面向原授权读者。通过固定版本 `4b36474c` 的 `bash b300kb/tools/query.sh get <原键>` 回查各条。

## 测量工况

本表各工况的共同条件：grid=1184；block=512；elements=1073741824；访问模式=contiguous；对齐=16B；执行单元=LSU；稀疏性=dense；探针=format_xbytes.cu。

固定条件：DRAM-&gt;reg &#124; cold-DRAM &#124; load &#124; default；原格未给具体计时边界；measured；ld.global.v4(128-bit LDG, uint4) · ["LDG.E.128.CONSTANT","LDG.E.64.CONSTANT"]。

共同值：conflict/sectors_per_req = 16.0 sector/request。

| 操作数、并发及工作集 | txn_bytes/bytes_per_elem (B/elem) | txn_bytes/elem_per_txn128 (elem/128-bit txn) | txn_bytes/elem_per_32B_sector (elem/32 B sector) | bw_gbps (GB/s) | elem_throughput_Gelem_s (Gelem/s) | scale_overhead_pct (%) | sector_util_pct (%) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <a id="v-2c63615e0e01"></a>occ_pct=96.3；data_bytes=2147483648；scale_bytes=0；格式=fp16(2B) | 2.0 | 8.0 | 16.0 | 6670.2 | 3335.1 | 0.0 | 100.0 | `get c:format_xbytes/43b64317` · [未报告字段](#missing-b0c5870c9345) |
| <a id="v-8bbe1c3b9ba5"></a>occ_pct=94.11；data_bytes=536870912；scale_bytes=67108864；格式=nvfp4(0.5B+fp8 scale/16) | 0.5 | 32.0 | 64.0 | 6323.07 | 11241.02 | 12.5 | 94.44 | `get c:format_xbytes/51d3d8f6` · [未报告字段](#missing-b0c5870c9345) |
| <a id="v-730e848d673f"></a>occ_pct=93.89；data_bytes=536870912；scale_bytes=33554432；格式=mxfp4(0.5B+e8m0/32) | 0.5 | 32.0 | 64.0 | 6232.79 | 11732.32 | 6.25 | 97.06 | `get c:format_xbytes/6e1dc864` · [未报告字段](#missing-b0c5870c9345) |
| <a id="v-8008aebc4b28"></a>occ_pct=96.36；data_bytes=2147483648；scale_bytes=0；格式=bf16(2B) | 2.0 | 8.0 | 16.0 | 6704.85 | 3352.43 | 0.0 | 100.0 | `get c:format_xbytes/ad7c418e` · [未报告字段](#missing-b0c5870c9345) |
| <a id="v-d564d8af1bba"></a>occ_pct=94.71；data_bytes=805306368；scale_bytes=0；格式=fp6(0.75B) | 0.75 | 21.3 | 42.7 | 6388.89 | 8518.52 | 0.0 | 100.0 | `get c:format_xbytes/c89aeb72` · [未报告字段](#missing-b0c5870c9345) |
| <a id="v-822bbe89d962"></a>occ_pct=95.18；data_bytes=1073741824；scale_bytes=0；格式=fp8_e4m3(1B) | 1.0 | 16.0 | 32.0 | 6525.56 | 6525.56 | 0.0 | 100.0 | `get c:format_xbytes/f6f084c0` · [未报告字段](#missing-b0c5870c9345) |

## 执行旁证与缺项

| 对应工况 | 状态 | occupancy_pct (%) | sass/measured_inst (counter native count) |
| --- | --- | --- | --- |
| <a id="v-af11c6756410"></a>`get c:format_xbytes/43b64317` · [未报告字段](#missing-b0c5870c9345) | 核验 | 96.3 | 4194304.0 |
| <a id="v-62e2e2e2c93c"></a>`get c:format_xbytes/51d3d8f6` · [未报告字段](#missing-b0c5870c9345) | 核验 | 94.11 | 1179648.0 |
| <a id="v-7bbf8c9f856a"></a>`get c:format_xbytes/6e1dc864` · [未报告字段](#missing-b0c5870c9345) | 核验 | 93.89 | 1114112.0 |
| <a id="v-8b97d6fd150f"></a>`get c:format_xbytes/ad7c418e` · [未报告字段](#missing-b0c5870c9345) | 核验 | 96.36 | 4194304.0 |
| <a id="v-ccfb030d48f3"></a>`get c:format_xbytes/c89aeb72` · [未报告字段](#missing-b0c5870c9345) | 核验 | 94.71 | 1572864.0 |
| <a id="v-dab3e8cb3a4f"></a>`get c:format_xbytes/f6f084c0` · [未报告字段](#missing-b0c5870c9345) | 核验 | 95.18 | 2097152.0 |

## 哪些字段在所选工况缺测

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-b0c5870c9345"></a>ld.global.v4(128-bit LDG, uint4) | latency_cyc 为 null | 6 |
