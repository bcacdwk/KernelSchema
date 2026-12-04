# 访存发射与完成模型

[返回主题](memory.md#model-storage-async-service-start) · [Wiki 入口](../../../README.md)

## CycleScope · storage.async.service_start · 模型参数

[storage.async.service_start.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.async.service_start.json)

| 适用操作或分支 | 守卫和坐标 | 模型字段与值 | 字段证据 |
| --- | --- | --- | --- |
| <a id="v-f1cac8233124"></a>operation_class=LDGSTS/destination_count=0-1 | sm | enabled = 1 | configuration/classification · tma_forms.b300.r3 |
| <a id="v-c881cce8d26b"></a>operation_class=STAS/destination_count=0-1；operation_class=UBLKCP/bulk_direction=store/destination_count=0-1；operation_class=UBLKCP/bulk_direction=load/destination_count=0-1；operation_class=UBLKRED/destination_count=0-1；operation_class=UTMAREDG/destination_count=0-1；operation_class=UTMASTG/tma_form=tile/destination_count=0-1；operation_class=UTMASTG/tma_form=scatter4/destination_count=0-1；operation_class=UTMASTG/tma_form=im2col/destination_count=0-1 | sm | enabled = 1 | structural convention · structural.v10.ldgsts_service_start |
| <a id="v-a7162682fd3f"></a>operation_class=UBLKCP/bulk_direction=load/destination_count=2-4294967295 | sm | enabled = 1 | configuration/classification · tma_forms.b300.r5 |
| <a id="v-91023e7e01a3"></a>operation_class=UTMALDG/tma_form=tile/destination_count=0-1 | sm | enabled = 1 | configuration/classification · mechtree.tma_bytes.service.dc1 |
| <a id="v-26cc27f65364"></a>operation_class=UTMALDG/tma_form=gather4/destination_count=0-1；operation_class=UTMALDG/tma_form=im2col/destination_count=0-1 | sm | enabled = 1 | configuration/classification · mechtree.w4.tma.service_start |
| <a id="v-391a8c2316f9"></a>operation_class=UTMALDG/tma_form=tile/destination_count=2-4294967295；operation_class=UTMALDG/tma_form=gather4/destination_count=2-4294967295；operation_class=UTMALDG/tma_form=im2col/destination_count=2-4294967295 | sm | enabled = 1 | configuration/classification · mechtree.w2.async.service_start.destination_count.2 |
| <a id="v-0d2df845a2cf"></a>operation_class=LDGSTS/destination_count=0-1 | sm · transfer_bytes=0 | cycles = 32.984747023809526 cycles | 发布模型值，来源按字段登记 · tma_forms.b300.r3 |

共同守卫：sm。

| 适用操作或分支 | 输入 → 模型量 | 坐标 → 值 | 字段来源 |
| --- | --- | --- | --- |
| operation_class=STAS/destination_count=0-1；operation_class=UBLKRED/destination_count=0-1；operation_class=UTMASTG/tma_form=scatter4/destination_count=0-1；operation_class=UTMASTG/tma_form=im2col/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-e75553058060"></a>1→1.0，<a id="v-6354862dbab1"></a>1048576→1.0 | 发布模型值，来源按字段登记 · structural.v10.ldgsts_service_start&#124;form.reexpressed.2026-11-05 |
| operation_class=UBLKCP/bulk_direction=store/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-75570fe717c1"></a>2048→71.0，<a id="v-1cfde5bd54d0"></a>8192→256.0，<a id="v-dd2786807cd5"></a>16384→512.0，<a id="v-3259c3a7339f"></a>32768→1024.0 | 发布模型值，来源按字段登记 · tma_forms.b300.r2&#124;tma_forms.b300.r3 |
| operation_class=UBLKCP/bulk_direction=load/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-bb5cc222c5bb"></a>1024→67.71，<a id="v-8ed21bab9a6b"></a>4096→68.93，<a id="v-555dafd96a90"></a>16384→126.65，<a id="v-ff8d1f1c021e"></a>32768→260.76 | 发布模型值，来源按字段登记 · tma_forms.b300.r5&#124;tma_forms.b300.r5.experimental |
| operation_class=UBLKCP/bulk_direction=load/destination_count=2-4294967295 | transfer_bytes → cycles (cycles) | <a id="v-785ddf4d6c5d"></a>4096→67.02，<a id="v-64be6c4ef963"></a>16384→124.54 | 发布模型值，来源按字段登记 · tma_forms.b300.r5.experimental |
| operation_class=UTMALDG/tma_form=tile/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-25e4e3ef5404"></a>4096→55.932203389830505，<a id="v-c0bc377d14ae"></a>16384→132.30372748940678，<a id="v-8c9dc1bade3f"></a>32768→260.6920352224576 | 发布模型值，来源按字段登记 · tma_forms.b300.r3 |
| operation_class=UTMALDG/tma_form=tile/destination_count=0-1；operation_class=UTMALDG/tma_form=tile/destination_count=2-4294967295 | cut_rows → cut_service_cycles (cycles) | <a id="v-e4fcbaa08eb1"></a>0→0，<a id="v-7d68522a5c23"></a>128→257.7，<a id="v-894d3ce55cb7"></a>4096→8246 | 发布模型值，来源按字段登记 · tma_oob.b300.r1 |
| operation_class=UTMALDG/tma_form=gather4/destination_count=0-1；operation_class=UTMALDG/tma_form=im2col/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-a70c0066cb4b"></a>128→3.8036，<a id="v-3fb73c8654dd"></a>256→4.8071，<a id="v-cce60d93af3a"></a>512→6.8139，<a id="v-79d49990da8b"></a>1024→10.8275，<a id="v-ed185bbe5c8a"></a>2048→18.8547，<a id="v-09d88a81184d"></a>4096→34.9092，<a id="v-6dcf7611d926"></a>8192→67.0181，<a id="v-be27fcbda33c"></a>16384→131.236，<a id="v-217b60006d65"></a>32768→259.6717，<a id="v-0fe63c73ccae"></a>65536→516.5431，<a id="v-cbbe446d1fe0"></a>1048576→8222.6858 | 发布模型值，来源按字段登记 · mechtree.w4.tma.service_start&#124;form.reexpressed.2026-11-05 |
| operation_class=UTMALDG/tma_form=tile/destination_count=2-4294967295 | transfer_bytes → cycles (cycles) | <a id="v-0b25d74b1fe6"></a>512→59.33310122282609，<a id="v-0d13f05e215c"></a>2048→56.78989470108696，<a id="v-7023ae3516d9"></a>8192→67.9105808423913，<a id="v-35f566aa54d7"></a>16384→136.42348845108697，<a id="v-cbab938b59d2"></a>32768→258.25195312500006 | 发布模型值，来源按字段登记 · tma_forms.b300.r3 |
| operation_class=UTMALDG/tma_form=gather4/destination_count=2-4294967295；operation_class=UTMALDG/tma_form=im2col/destination_count=2-4294967295 | transfer_bytes → cycles (cycles) | <a id="v-88e70f300ac8"></a>1→136.596435546875，<a id="v-daf5b78f1eaf"></a>1048576→136.596435546875 | 发布模型值，来源按字段登记 · mechtree.w2.async.service_start.destination_count.2&#124;form.reexpressed.2026-11-05 |
| operation_class=UTMAREDG/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-e8ba565ba4a6"></a>2048→80.0，<a id="v-242946f9ef3a"></a>8192→320.0，<a id="v-b7a0dcfd1567"></a>16384→640.0，<a id="v-dee2f31c4f14"></a>32768→1280.0 | 发布模型值，来源按字段登记 · tma_forms.b300.r3 |
| operation_class=UTMASTG/tma_form=tile/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-45d515c9d518"></a>2048→64.0，<a id="v-185a00587c7c"></a>8192→256.0，<a id="v-00b613a1615f"></a>16384→511.8474576271187，<a id="v-40a2d1e59198"></a>32768→1024.0 | 发布模型值，来源按字段登记 · tma_forms.b300.r3 |

## CycleScope · storage.atomic.issue · 模型参数

[storage.atomic.issue.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.atomic.issue.json)

| 适用操作或分支 | 守卫和坐标 | 模型字段与值 | 字段证据 |
| --- | --- | --- | --- |
| <a id="v-b7004cc950bd"></a>operation_class=ATOM；operation_class=ATOMG；operation_class=ATOMS；operation_class=RED；operation_class=REDG；operation_class=REDS | — | enabled = 1 | configuration/classification · atomic_issue.b300.r1 |

| 适用操作或分支 | 输入 → 模型量 | 坐标 → 值 | 字段来源 |
| --- | --- | --- | --- |
| operation_class=ATOM | cache_line_count → cycles (cycles) | <a id="v-f6e3765fb22c"></a>1→4.77，<a id="v-4ce53453ec69"></a>2→7.71，<a id="v-ee18ea831432"></a>4→15.21，<a id="v-340cbe19eb2a"></a>8→30.05，<a id="v-60b24bf3d7ad"></a>16→44.71，<a id="v-c3b7b73e9bfc"></a>32→57.77 | 发布模型值，来源按字段登记 · atomic_issue.b300.r5 |
| operation_class=ATOMG | cache_line_count → cycles (cycles) | <a id="v-4eaa70bd345d"></a>1→4.67，<a id="v-758628856720"></a>2→7.55，<a id="v-fee1be76bbd3"></a>4→14.88，<a id="v-486c5a7beebf"></a>8→29.68，<a id="v-4b79b66651ef"></a>16→43.38，<a id="v-c500bba49a5f"></a>32→55.67 | 发布模型值，来源按字段登记 · atomic_issue.b300.r5 |
| operation_class=ATOMS | atomic_same_address_lanes → cycles (cycles) | <a id="v-cdab136d3e98"></a>1→0.99，<a id="v-b6a756f59df0"></a>2→1.88，<a id="v-cc8eb136c6c3"></a>4→3.78，<a id="v-f45efdea5526"></a>8→7.57，<a id="v-840b313fe8ea"></a>16→15.15，<a id="v-bc93079c19a9"></a>32→30.32 | 发布模型值，来源按字段登记 · atomic_issue.b300.r1 |
| operation_class=RED；operation_class=REDG | cache_line_count → cycles (cycles) | <a id="v-0afff93b3b99"></a>1→5.08，<a id="v-3ed8689e15ed"></a>2→8.07，<a id="v-3d6bfc9bad26"></a>4→16.06，<a id="v-e5621bfbbc0c"></a>8→31.99，<a id="v-ca4a4c914ae1"></a>16→31.99，<a id="v-738931eb02f5"></a>32→31.99 | 发布模型值，来源按字段登记 · atomic_issue.b300.r3&#124;atomic_issue.b300.r2 |
| operation_class=REDS | atomic_same_address_lanes → cycles (cycles) | <a id="v-0bfbd15d6923"></a>1→1.28，<a id="v-3be8a0fe9847"></a>2→2.05，<a id="v-1c228e18be36"></a>4→4.12，<a id="v-f5a66b5e5aca"></a>8→8.32，<a id="v-2a0eb0a97967"></a>16→16.83，<a id="v-6470f5a336c8"></a>32→33.74 | 发布模型值，来源按字段登记 · atomic_issue.b300.r1 |

## CycleScope · storage.global.store_issue · 模型参数

[storage.global.store_issue.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.global.store_issue.json)

| 适用操作或分支 | 守卫和坐标 | 模型字段与值 | 字段证据 |
| --- | --- | --- | --- |
| <a id="v-31c0b362317b"></a>storage.global.store_issue.root | smsp | enabled = 0 | configuration/classification · lsu_accept.b300.v5r1&#124;store_scatter.b300.r1&#124;queue_basic.b300.v1 |

| 适用操作或分支 | 共同守卫 | 输入 → 模型量 | 坐标 → 值 | 字段来源 |
| --- | --- | --- | --- | --- |
| storage.global.store_issue.root | smsp | width_bytes → cycles (cycles) | <a id="v-72e1ee3b535c"></a>2→3.0，<a id="v-9f8632c45fb6"></a>4→3.0，<a id="v-264404da7656"></a>8→6.0，<a id="v-f4aa18c8f72d"></a>16→23.0 | 发布模型值，来源按字段登记 · lsu_accept.b300.v5r1&#124;store_scatter.b300.r1 |

## CycleScope · storage.ldgsts.completion · 模型参数

[storage.ldgsts.completion.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.ldgsts.completion.json)

| 适用操作或分支 | 守卫和坐标 | 模型字段与值 | 字段证据 |
| --- | --- | --- | --- |
| <a id="v-63b53dcfd178"></a>storage.ldgsts.completion.root | — | enabled = 1 | configuration/classification · tma_forms.b300.r3 |

| 适用操作或分支 | 共同守卫 | 输入 → 模型量 | 坐标 → 值 | 字段来源 |
| --- | --- | --- | --- | --- |
| storage.ldgsts.completion.root | — | copies_per_group → cycles (cycles) | <a id="v-b58d23ce41b9"></a>0→309.0，<a id="v-536c582d76aa"></a>3→376.9，<a id="v-252946eb3c79"></a>7→572.9，<a id="v-d065caff50c2"></a>15→851.7，<a id="v-eb2ac9af2240"></a>31→1419.75 | 发布模型值，来源按字段登记 · tma_forms.b300.r3&#124;tma_basic.b300.s5.v1 |

## CycleScope · storage.shared.acceptance_sm · 模型参数

[storage.shared.acceptance_sm.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.shared.acceptance_sm.json)

| 适用操作或分支 | 守卫和坐标 | 模型字段与值 | 字段证据 |
| --- | --- | --- | --- |
| <a id="v-8698eb158d29"></a>operation_class=LDS/remote_smem=0 | sm · shared_wavefronts=0 | cycles = {"slope":0.9749,"intercept":0.0} cycles | 发布模型值，来源按字段登记 · shared.b300.r1.experimental |
| <a id="v-d8806bacafc0"></a>operation_class=LDS/remote_smem=0；operation_class=LDSM/remote_smem=0；operation_class=STS/remote_smem=0；operation_class=STSM/remote_smem=0 | sm | enabled = 1 | configuration/classification · shared.b300.r1 |
| <a id="v-d86d9406b8a1"></a>operation_class=LDS/remote_smem=1；operation_class=LDSM/remote_smem=1；operation_class=STS/remote_smem=1；operation_class=STSM/remote_smem=1 | sm · shared_wavefronts=0 | cycles = {"slope":0.0,"intercept":12.0} cycles | structural convention · structural.v10.lds_sts_cta_window |
| <a id="v-9adddaf1417f"></a>operation_class=LDS/remote_smem=1；operation_class=LDSM/remote_smem=1；operation_class=STS/remote_smem=1；operation_class=STSM/remote_smem=1 | sm | enabled = 1 | structural convention · structural.v10.lds_sts_cta_window |
| <a id="v-6e7459f0c680"></a>operation_class=LDSM/remote_smem=0 | sm · shared_wavefronts=0 | cycles = {"slope":1.0481684874685984,"intercept":0.0} cycles | 发布模型值，来源按字段登记 · shared.b300.r2 |
| <a id="v-a0ed5057dace"></a>operation_class=STS/remote_smem=0 | sm · shared_wavefronts=0 | cycles = {"slope":1.0021,"intercept":0.0} cycles | 发布模型值，来源按字段登记 · shared.b300.r1.experimental |
| <a id="v-12b27093177d"></a>operation_class=STSM/remote_smem=0 | sm · shared_wavefronts=0 | cycles = {"slope":1.0425016065899397,"intercept":0.0} cycles | 发布模型值，来源按字段登记 · shared.b300.r2 |
| <a id="v-3492c90df8fe"></a>operation_class=LD/remote_smem=0 | sm · shared_wavefronts=0 | cycles = {"slope":0.9749,"intercept":0.0} cycles | 发布模型值，来源按字段登记 · structural.generic_shared_alias&#124;shared.b300.r1.experimental |
| <a id="v-a20dec94287b"></a>operation_class=LD/remote_smem=0；operation_class=ST/remote_smem=0 | sm | enabled = 1 | configuration/classification · structural.generic_shared_alias&#124;shared.b300.r1 |
| <a id="v-cf2a77d9a148"></a>operation_class=LD/remote_smem=1；operation_class=ST/remote_smem=1 | sm · shared_wavefronts=0 | cycles = {"slope":0.0,"intercept":12.0} cycles | structural convention · structural.generic_shared_alias&#124;structural.v10.lds_sts_cta_window |
| <a id="v-a32740ac5bcf"></a>operation_class=LD/remote_smem=1；operation_class=ST/remote_smem=1 | sm | enabled = 1 | structural convention · structural.generic_shared_alias&#124;structural.v10.lds_sts_cta_window |
| <a id="v-6f4ffc7d9261"></a>operation_class=ST/remote_smem=0 | sm · shared_wavefronts=0 | cycles = {"slope":1.0021,"intercept":0.0} cycles | 发布模型值，来源按字段登记 · structural.generic_shared_alias&#124;shared.b300.r1.experimental |

## CycleScope · storage.shared.acceptance_smsp · 模型参数

[storage.shared.acceptance_smsp.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.shared.acceptance_smsp.json)

守卫和坐标：smsp。模型字段与值：enabled = 1。

| 适用操作或分支 | 字段证据 |
| --- | --- |
| <a id="v-46a84710933c"></a>operation_class=STS/remote_smem=0/width_bytes=0-4；operation_class=STS/remote_smem=0/width_bytes=9-4294967295 | configuration/classification · shared.b300.store_wave |
| <a id="v-bd68c531a2cd"></a>operation_class=STS/remote_smem=0/width_bytes=5-8 | configuration/classification · shared.b300.store_wave.experimental |
| <a id="v-0ebcb410dfe1"></a>operation_class=ST/remote_smem=0/width_bytes=0-4；operation_class=ST/remote_smem=0/width_bytes=9-4294967295 | configuration/classification · structural.generic_shared_alias&#124;shared.b300.store_wave |
| <a id="v-35257ad83114"></a>operation_class=ST/remote_smem=0/width_bytes=5-8 | configuration/classification · structural.generic_shared_alias&#124;shared.b300.store_wave.experimental |

共同守卫：smsp。输入 → 模型量：shared_wavefronts → cycles (cycles)。

| 适用操作或分支 | 坐标 → 值 | 字段来源 |
| --- | --- | --- |
| operation_class=STS/remote_smem=0/width_bytes=0-4 | <a id="v-9431badaae5c"></a>1→4.388，<a id="v-9de3733b205e"></a>2→4.388，<a id="v-44c3c59dba26"></a>3→6.0，<a id="v-0d0de889bdd8"></a>4→8.0，<a id="v-47d2ac945387"></a>8→15.99，<a id="v-02337baa5976"></a>16→31.98，<a id="v-bca888851a18"></a>32→63.95 | 发布模型值，来源按字段登记 · shared.b300.store_wave |
| operation_class=STS/remote_smem=0/width_bytes=5-8 | <a id="v-2b999a454557"></a>1→7.89，<a id="v-3510ae42a1f4"></a>3→7.89，<a id="v-c64609b9dcfa"></a>4→8.13，<a id="v-f8af21c6dc8a"></a>8→16.0，<a id="v-965fdad31084"></a>16→32.0，<a id="v-57506f852a2d"></a>32→64.0 | 发布模型值，来源按字段登记 · shared.b300.store_wave.experimental |
| operation_class=STS/remote_smem=0/width_bytes=9-4294967295 | <a id="v-273faf3951c5"></a>1→12.8，<a id="v-d5bada4b3e12"></a>6→12.8，<a id="v-c2d5e564b519"></a>7→14.0，<a id="v-3c3426c2239f"></a>8→16.0，<a id="v-3d7e167309f8"></a>16→31.99，<a id="v-38b892f540bf"></a>32→63.97 | 发布模型值，来源按字段登记 · shared.b300.store_wave |
| operation_class=ST/remote_smem=0/width_bytes=0-4 | <a id="v-7568ad689df4"></a>1→4.388，<a id="v-107817f0a85f"></a>2→4.388，<a id="v-1851bc77fe83"></a>3→6.0，<a id="v-4b886ae84b38"></a>4→8.0，<a id="v-99f37dd8132d"></a>8→15.99，<a id="v-5eae793081f7"></a>16→31.98，<a id="v-d10db463ac44"></a>32→63.95 | 发布模型值，来源按字段登记 · structural.generic_shared_alias&#124;shared.b300.store_wave |
| operation_class=ST/remote_smem=0/width_bytes=5-8 | <a id="v-03084228a85e"></a>1→7.89，<a id="v-136a44413625"></a>3→7.89，<a id="v-000f372add2d"></a>4→8.13，<a id="v-3e585209e53e"></a>8→16.0，<a id="v-e9b034dd438c"></a>16→32.0，<a id="v-018b859cdc39"></a>32→64.0 | 发布模型值，来源按字段登记 · structural.generic_shared_alias&#124;shared.b300.store_wave.experimental |
| operation_class=ST/remote_smem=0/width_bytes=9-4294967295 | <a id="v-e7e47d9440c5"></a>1→12.8，<a id="v-010206d07aab"></a>6→12.8，<a id="v-210ecfd4e7a6"></a>7→14.0，<a id="v-298b7ee859c3"></a>8→16.0，<a id="v-4c8fe690b227"></a>16→31.99，<a id="v-5278a06f1f83"></a>32→63.97 | 发布模型值，来源按字段登记 · structural.generic_shared_alias&#124;shared.b300.store_wave |

## CycleScope · storage.shared.fence · 模型参数

[storage.shared.fence.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.shared.fence.json)

守卫和坐标：cta。

| 适用操作或分支 | 模型字段与值 | 字段证据 |
| --- | --- | --- |
| <a id="v-b15f5523a9a9"></a>storage.shared.fence.root | cycles = 0.0 cycles | 发布模型值，来源按字段登记 · membar_fence_drain.b300.v1 |
| <a id="v-cccbdc77300f"></a>storage.shared.fence.root | enabled = 1 | configuration/classification · membar_fence_drain.b300.v1 |
| <a id="v-cd679a255def"></a>storage.shared.fence.root | service_interval_cycles = 1.0 cycles | 发布模型值，来源按字段登记 · membar_fence_drain.b300.v1 |

## CycleScope · storage.shared.issue · 模型参数

[storage.shared.issue.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.shared.issue.json)

守卫和坐标：smsp。

| 适用操作或分支 | 模型字段与值 | 字段证据 |
| --- | --- | --- |
| <a id="v-34c8e06d65fc"></a>operation_class=LDS/remote_smem=0 | cycles = 1.91 cycles | 发布模型值，来源按字段登记 · shared.b300.r1.experimental |
| <a id="v-afaa9adddfdc"></a>operation_class=LDS/remote_smem=0；operation_class=STS/remote_smem=0；operation_class=STSM/remote_smem=0 | enabled = 1 | configuration/classification · shared.b300.r1 |
| <a id="v-f8f95eb4ee5f"></a>operation_class=LDS/remote_smem=1；operation_class=STS/remote_smem=1；operation_class=STSM/remote_smem=1 | cycles = 16.0 cycles | 发布模型值，来源按字段登记 · blackwell.derived.shared_wavefront_affine |
| <a id="v-62bfa4eb9e38"></a>operation_class=LDS/remote_smem=1；operation_class=STS/remote_smem=1；operation_class=STSM/remote_smem=1 | enabled = 1 | configuration/classification · blackwell.derived.shared_wavefront_affine |
| <a id="v-debe771ab374"></a>operation_class=STS/remote_smem=0 | cycles = 4.388 cycles | 发布模型值，来源按字段登记 · shared.b300.r1.experimental |
| <a id="v-9d27a99ea23a"></a>operation_class=STSM/remote_smem=0 | cycles = 4.170006426359759 cycles | 发布模型值，来源按字段登记 · shared.b300.r2 |
| <a id="v-e8e0ff46387b"></a>operation_class=LD/remote_smem=0 | cycles = 1.91 cycles | 发布模型值，来源按字段登记 · structural.generic_shared_alias&#124;shared.b300.r1.experimental |
| <a id="v-5c0386f386e1"></a>operation_class=LD/remote_smem=0；operation_class=ST/remote_smem=0 | enabled = 1 | configuration/classification · structural.generic_shared_alias&#124;shared.b300.r1 |
| <a id="v-e80d399d9410"></a>operation_class=LD/remote_smem=1；operation_class=ST/remote_smem=1 | cycles = 16.0 cycles | 发布模型值，来源按字段登记 · structural.generic_shared_alias&#124;blackwell.derived.shared_wavefront_affine |
| <a id="v-45c21e0539f4"></a>operation_class=LD/remote_smem=1；operation_class=ST/remote_smem=1 | enabled = 1 | configuration/classification · structural.generic_shared_alias&#124;blackwell.derived.shared_wavefront_affine |
| <a id="v-5a3ccdefb334"></a>operation_class=ST/remote_smem=0 | cycles = 4.388 cycles | 发布模型值，来源按字段登记 · structural.generic_shared_alias&#124;shared.b300.r1.experimental |

## CycleScope · storage.shared.visibility · 模型参数

[storage.shared.visibility.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.shared.visibility.json)

守卫和坐标：cta。

| 适用操作或分支 | 模型字段与值 | 字段证据 |
| --- | --- | --- |
| <a id="v-6cee5535adb8"></a>operation_class=LDS/remote_smem=0；operation_class=STS/remote_smem=0；operation_class=STSM/remote_smem=0 | cycles = 0.0 cycles | 发布模型值，来源按字段登记 · shared.b300.r2 |
| <a id="v-e8f88cbfe472"></a>operation_class=LDS/remote_smem=0；operation_class=STS/remote_smem=0；operation_class=STSM/remote_smem=0 | enabled = 1 | configuration/classification · shared.b300.r1 |
| <a id="v-cae45cde8637"></a>operation_class=LDS/remote_smem=1；operation_class=STS/remote_smem=1；operation_class=STSM/remote_smem=1 | cycles = 24.0 cycles | structural convention · structural.v10.lds_sts_cta_window |
| <a id="v-78442078a862"></a>operation_class=LDS/remote_smem=1；operation_class=STS/remote_smem=1；operation_class=STSM/remote_smem=1 | enabled = 1 | structural convention · structural.v10.lds_sts_cta_window |
| <a id="v-7002f0d758e4"></a>operation_class=LD/remote_smem=0；operation_class=ST/remote_smem=0 | cycles = 0.0 cycles | 发布模型值，来源按字段登记 · structural.generic_shared_alias&#124;shared.b300.r2 |
| <a id="v-20da698d517c"></a>operation_class=LD/remote_smem=0；operation_class=ST/remote_smem=0 | enabled = 1 | configuration/classification · structural.generic_shared_alias&#124;shared.b300.r1 |
| <a id="v-3cc00c7ead84"></a>operation_class=LD/remote_smem=1；operation_class=ST/remote_smem=1 | cycles = 24.0 cycles | structural convention · structural.generic_shared_alias&#124;structural.v10.lds_sts_cta_window |
| <a id="v-ab8713e43b9a"></a>operation_class=LD/remote_smem=1；operation_class=ST/remote_smem=1 | enabled = 1 | structural convention · structural.generic_shared_alias&#124;structural.v10.lds_sts_cta_window |

## CycleScope · storage.tma.completion · 模型参数

[storage.tma.completion.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.tma.completion.json)

| 适用操作或分支 | 守卫和坐标 | 模型字段与值 | 字段证据 |
| --- | --- | --- | --- |
| <a id="v-aee5b3816fec"></a>operation_class=UBLKCP/bulk_direction=store/destination_count=0-1；operation_class=UBLKCP/bulk_direction=load/destination_count=0-1 | sm | enabled = 1 | configuration/classification · mechtree.tma_store.completion.ublkcp |
| <a id="v-27ec76551d60"></a>operation_class=UBLKCP/bulk_direction=load/destination_count=2-4294967295 | sm | enabled = 1 | configuration/classification · tma_forms.b300.r5 |
| <a id="v-9d8807f26d29"></a>operation_class=UBLKRED/destination_count=0-1 | sm | enabled = 1 | configuration/classification · mechtree.w2.tma.completion.destination_count.1.shared |
| <a id="v-6ba0c725043c"></a>operation_class=UTMALDG/tma_form=tile/destination_count=0-1 | sm | enabled = 1 | configuration/classification · mechtree.tma_bytes.completion.dc1 |
| <a id="v-fe7e8af17e54"></a>operation_class=UTMALDG/tma_form=gather4/destination_count=0-1；operation_class=UTMALDG/tma_form=im2col/destination_count=0-1；operation_class=UTMASTG/tma_form=scatter4/destination_count=0-1；operation_class=UTMASTG/tma_form=im2col/destination_count=0-1 | sm | enabled = 1 | configuration/classification · mechtree.w4.tma.completion.shared |
| <a id="v-83a05de3b18e"></a>operation_class=UTMALDG/tma_form=tile/destination_count=2-4294967295；operation_class=UTMALDG/tma_form=gather4/destination_count=2-4294967295；operation_class=UTMALDG/tma_form=im2col/destination_count=2-4294967295 | sm | enabled = 1 | configuration/classification · mechtree.w2.tma.completion.destination_count.2 |
| <a id="v-7a999287a922"></a>operation_class=UTMAREDG/destination_count=0-1 | sm | enabled = 1 | configuration/classification · mechtree.tma_store.completion.utmaredg |
| <a id="v-e74a63de54db"></a>operation_class=UTMASTG/tma_form=tile/destination_count=0-1 | sm | enabled = 1 | configuration/classification · mechtree.tma_store.completion.utmastg |
| <a id="v-fab8baa6a893"></a>operation_class=UTMALDG/tma_form=tile/destination_count=2-4294967295 | sm · transfer_bytes=16384 | cycles = 473.443359375 cycles | 发布模型值，来源按字段登记 · tma_forms.b300.r3 |

共同守卫：sm。

| 适用操作或分支 | 输入 → 模型量 | 坐标 → 值 | 字段来源 |
| --- | --- | --- | --- |
| operation_class=UBLKCP/bulk_direction=store/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-d06a013b1c5a"></a>512→53.0，<a id="v-dfa3a2d6ec8b"></a>2048→101.0，<a id="v-b16d486b59f3"></a>8192→293.0，<a id="v-9edd4f177864"></a>16384→549.0，<a id="v-de74c9e70950"></a>32768→1061.0 | 发布模型值，来源按字段登记 · mechtree.tma_store.completion.ublkcp&#124;tma_forms.b300.r2&#124;tma_forms.b300.r3 |
| operation_class=UBLKCP/bulk_direction=load/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-33a4e3a3e50b"></a>1024→408.04，<a id="v-f24ecc284cb6"></a>4096→422.65，<a id="v-0c055f8fda67"></a>16384→515.56，<a id="v-b3dfc8f5dfd9"></a>32768→594.86 | 发布模型值，来源按字段登记 · tma_forms.b300.r5&#124;tma_forms.b300.r5.experimental |
| operation_class=UBLKCP/bulk_direction=load/destination_count=2-4294967295 | transfer_bytes → cycles (cycles) | <a id="v-3484e691e36b"></a>4096→419.83，<a id="v-8f11166689da"></a>16384→564.15 | 发布模型值，来源按字段登记 · tma_forms.b300.r5 |
| operation_class=UBLKRED/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-aa1f55074b1f"></a>1024→121.0，<a id="v-658e56bc967e"></a>4096→241.0，<a id="v-c4ac8a31bcef"></a>16384→721.0 | 发布模型值，来源按字段登记 · tma_forms.b300.r3 |
| operation_class=UTMALDG/tma_form=tile/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-c520b5c0d2c1"></a>256→312.9，<a id="v-e46f2d3dd118"></a>8192→387.4，<a id="v-f888fa9b652f"></a>16384→466.076171875 | 发布模型值，来源按字段登记 · tma_forms.b300.r3&#124;tma_basic.b300.s5.v1 |
| operation_class=UTMALDG/tma_form=tile/destination_count=0-1 | transfer_bytes → cold_extra_cycles (cycles) | <a id="v-23306379ead6"></a>128→605.774，<a id="v-0e335788ee78"></a>256→310.023，<a id="v-c315c7d3828c"></a>512→332.676，<a id="v-3e2595364c69"></a>1024→346.883，<a id="v-82343581f74a"></a>2048→359.368，<a id="v-cf90bcb135e8"></a>4096→359.283，<a id="v-9bd8d0247d54"></a>8192→494.966，<a id="v-0cc1891c0ebf"></a>16384→492.149，<a id="v-cf0dd0a18d1d"></a>32768→497.72 | 发布模型值，来源按字段登记 · tma_cold.b300.r1 |
| operation_class=UTMALDG/tma_form=tile/destination_count=0-1；operation_class=UTMALDG/tma_form=tile/destination_count=2-4294967295 | cut_rows → cut_extra_cycles (cycles) | <a id="v-1b46aac19dd3"></a>0→0，<a id="v-1d5b19e64776"></a>1→178，<a id="v-c771239158ef"></a>4096→178 | 发布模型值，来源按字段登记 · tma_oob.b300.r1 |
| operation_class=UTMALDG/tma_form=gather4/destination_count=0-1；operation_class=UTMALDG/tma_form=im2col/destination_count=0-1；operation_class=UTMASTG/tma_form=scatter4/destination_count=0-1；operation_class=UTMASTG/tma_form=im2col/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-2bda49429793"></a>128→277.099，<a id="v-d70668ddab93"></a>256→278.1769，<a id="v-e2fcd3194a14"></a>512→280.3326，<a id="v-fa39f4598809"></a>1024→284.6442，<a id="v-d13f2dbec293"></a>2048→293.2672，<a id="v-92402aece53f"></a>4096→310.5134，<a id="v-01a15bb51532"></a>8192→345.0057，<a id="v-086156c5be4c"></a>16384→413.9904，<a id="v-1bf19008c0f2"></a>32768→551.9597，<a id="v-617ef388f61d"></a>65536→827.8983，<a id="v-ae7645abd647"></a>1048576→9106.057 | 发布模型值，来源按字段登记 · mechtree.w4.tma.completion.shared&#124;form.reexpressed.2026-11-05 |
| operation_class=UTMALDG/tma_form=gather4/destination_count=0-1；operation_class=UTMALDG/tma_form=im2col/destination_count=0-1；operation_class=UTMALDG/tma_form=tile/destination_count=2-4294967295；operation_class=UTMALDG/tma_form=gather4/destination_count=2-4294967295；operation_class=UTMALDG/tma_form=im2col/destination_count=2-4294967295 | transfer_bytes → cold_extra_cycles (cycles) | <a id="v-1018d1f04a0c"></a>128→605.774，<a id="v-04b9dca720c0"></a>256→310.023，<a id="v-f5a344e40ebd"></a>512→332.676，<a id="v-8995bcf5ff9c"></a>1024→346.883，<a id="v-de95451800f7"></a>2048→359.368，<a id="v-f72529ebcaba"></a>4096→359.283，<a id="v-53d769c95dd8"></a>8192→494.966，<a id="v-e8df193283db"></a>16384→492.149，<a id="v-54619a7de8b5"></a>32768→497.72 | 发布模型值，来源按字段登记 · tma_cold.b300.r1.prior |
| operation_class=UTMALDG/tma_form=gather4/destination_count=2-4294967295；operation_class=UTMALDG/tma_form=im2col/destination_count=2-4294967295 | transfer_bytes → cycles (cycles) | <a id="v-24216efe9310"></a>1→464.02685546875，<a id="v-d4d1f743117f"></a>1048576→464.02685546875 | 发布模型值，来源按字段登记 · mechtree.w2.tma.completion.destination_count.2&#124;form.reexpressed.2026-11-05 |
| operation_class=UTMAREDG/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-0be17d065ed1"></a>2048→103.0，<a id="v-f3697a15c6fc"></a>8192→343.0，<a id="v-57c29c0dfa6f"></a>16384→663.0，<a id="v-840d96e0e606"></a>32768→1303.0 | 发布模型值，来源按字段登记 · tma_forms.b300.r3 |
| operation_class=UTMASTG/tma_form=tile/destination_count=0-1 | transfer_bytes → cycles (cycles) | <a id="v-1b943ff2b513"></a>2048→76.0，<a id="v-08d87651f9b3"></a>8192→275.0，<a id="v-4faf6e6fb014"></a>16384→524.0，<a id="v-9fdd6e4d1e4b"></a>32768→1036.0 | 发布模型值，来源按字段登记 · tma_forms.b300.r3 |

## CycleScope · storage.tma.descriptor_refetch · 模型参数

| 适用操作或分支 | 守卫和坐标 | 模型字段与值 | 字段证据 |
| --- | --- | --- | --- |
| <a id="v-fe92c7f1de4b"></a>storage.tma.descriptor_refetch.root | — | cycles = 612.9 cycles | 发布模型值，来源按字段登记 · [storage.tma.descriptor_refetch.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.tma.descriptor_refetch.json) · crossings.descriptor_refetch.b300.r2 |
| <a id="v-6ef502ec9436"></a>storage.tma.descriptor_refetch.root | — | enabled = 1 | configuration/classification · [storage.tma.descriptor_refetch.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.tma.descriptor_refetch.json) · crossings.descriptor_refetch.b300.r2 |

## CycleScope · storage.tma.reduce · 模型参数

| 适用操作或分支 | 守卫和坐标 | 模型字段与值 | 字段证据 |
| --- | --- | --- | --- |
| <a id="v-73639d4faf50"></a>storage.tma.reduce.root | sm | enabled = 1 | configuration/classification · [storage.tma.reduce.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.tma.reduce.json) · tma_store_loaded.b300.store_dest |
| <a id="v-73cad9d75010"></a>storage.tma.reduce.root | sm | sector_cost_ratio = 1.25 | 发布模型值，来源按字段登记 · [storage.tma.reduce.json](https://github.com/CycleScope-project/CycleScope/blob/8cc965b1593e5e050b178bb62fbbdc9be0d184e8/configs/mechanism_tree/blackwell/leaves/storage.tma.reduce.json) · tma_store_loaded.b300.store_dest |
