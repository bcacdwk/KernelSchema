# A/R3 旧四项压缩核对

旧四项的完整事实清单及固定来源继续使用同目录 bf16_nvfp4_gemm.md、gdn_conv_mtp_bf16_state_bf16.md、mla_expanded_fp8.md、mla_nvfp4.md；不改写R2证据。27条原变体逐条保留（15+6+4+2；另四例14条，A全部九项62条），名称/原文可从 ../A_R3_preimages.json 与固定旧MD恢复。

删除的重复内容分三类：Contract/完整Design正文回到未改plan；固定提交/路径每项仅由scope与META_DATA.Source交代一次；详细selector、容量、原回执、研究候选和误差限制留在既有facts及固定源。索引的at只指实际变化的step、role或符号，不将背景对象列成受影响对象。真实from仍按effective图验收：GDN融合数学from root，四例另有两条数学继承；其余A方案关系不补造继承。

| 项目 | 旧条目→新条目与关键事实 | 详细去向 |
| --- | --- | --- |
| 七设计GEMM | 15标题一一对应；共用cc/SM/流序边界只写scope。pair内联+专职epilogue必须同时应用；249和217-219保留所有组合轴及普通/PDL差异 | bf16_nvfp4_gemm.md的原范围/逐条事实，固定kernels.cu::launch_mm；完整旧同名节可恢复 |
| GDN conv MTP | 6标题一一对应；标量conv触发移末尾但消费者仍等grid完成；vec0只删state对齐，mixed/gate/out前提保留；融合不能与弱state/标量conv组合 | gdn_conv_mtp_bf16_state_bf16.md、固定solution.py::gdn_launch及各kernel |
| MLA expanded | 4标题一一对应；三道host门独立，scatter必3槽+head-major，静态即使不用队列也须跨调用完成隔离 | mla_expanded_fp8.md、固定solution.py的Model.forward/Meta及队列分支 |
| MLA NVFP4 | 2标题一一对应；balanced跨piece补Q/O归还，舍入点随切分；prepare覆写不是绑定Model实选 | mla_nvfp4.md、固定plan.py/runtime.py及未改root |

GEMM持久门的精确细节从delta去重后仍在固定旧同名节：ws26 epi计数8为八epilogue warp leader，j>0的issuer等读TMEM完成；ws10fw计数256为全部解码/epilogue线程。band使用stg_done[2]，smv10/11/13计数4（kh1四leader）、smv12计数6，索引jb&1、phase(jb>>1)&1；warps0..3等后合并，smv10/11另有每band两次syncthreads。非持久smv9没有stg_done，仅合并点一次同步。短索引保留归还协议必须随引擎调整，不能只改grid。

GEMM源记录的其余容量/形状数值仍可沿每个同名旧节定位：内联BP两槽2×128×64B/BDQ两槽64KB；专职epilogue计数/成员及113寄存器；TMA slab全族2–5盒、gvt4两行与越界guard；BK512宽盒W128B×64行×2chunk、A64 f16×MP×8chunk、SF32B；MP8/16/32环阶梯、BNw/kb部分和重结合、tile/group_m/st8/L2 promotion对照；split cost公式已留索引。f16幅值约350/下溢tie-flip、249的约2.4e-7/元素与rel_l2<=1e-5均为源码主张，无新数值验证。

GDN图键为48个8B字，14指针、21 stride/几何、scale/eps位模式、gate/vec/flags/device，其余零；只缓存启动结构，flags扩容必须重录，融合靠末离开者清零。len0不写、非活跃零out不写checkpoint、out=None先zeros_like、14张量借用、len>8域内空回退、生产baseline numerical_failure背景、false实例不启动等仍在原facts，不塞回scope。源同步风险及host未检查4B out对齐仍在索引。

NVFP4 balanced的units=max(1,min(num_sms//2,total//8))，若ceil(max tiles/(total/units))+1>64则折半；unit u取[u*total//units,(u+1)*total//units)。容量角落B32/q16/heads128/seq32768仅partial O即128MiB，uniform约50MiB且max_splits<=8；拒绝仅balanced可达，不能缩Contract。18组30barrier、未引用宏/设备函数、构造期seq_lens.cpu和workspace雕刻等原事实继续在plan/原facts，未改证据。

作者自审不代替R5独立验收；A9人工current将重新绑定R3最终字节/规则/检查记录。
