# fp8_mxfp4_grouped_gemm_masked：事实去向

十五条变体逐条保留；重复基线机制回到原 root，调用与 guard 细节见下文。

| old_fact | destination | review |
| --- | --- | --- |
| 单launch原位d/返回None，nvcc/ctypes及哈希缓存，无graph/独立scale pass | 本文/plan | NCU仅两核名、每形状5次各1kernel作为历史证据。 |
| 默认认证flag、148×256、动态/总shared及布局对齐 | 本文/plan | 明确默认开关、自动关闭和实验臂，230400/232448/214016B不混淆。 |
| root整体机制、四role、块缩放/UE8M0、五通知及单缓冲 | designs.root.yaml.summary；root 三DESIGN区/REALIZATION | full65、scale-landing1、slot-release1、acc-ready1、acc-release128、全空在TMEM分配前退出均在原正文保留。 |
| root选窄、when与实际selector不同 | selected_for；variants.几何两级路由 | 仅1完整设计；0解码、4/7/9宽、其余窄，DROUTE=0单几何依据不变。 |
| 未展开2SM独立组织 | 本文/plan；root REALIZATION.Forbid | cg2、eff/2、SF复制/分片、leader full129/tmem_empty8、cluster调度/进入退出/分配释放/写128列及开关条件均保留；不是MCAST局部臂。 |
| 调用拒绝、ragged N与STAIL组数限制 | 本文/plan；root CONTRACT/when | 六张量/五指针对齐、返回码、N%256、冻结G<=64而实现上限256；不扩Contract或宣称全域保证。 |
| 无用SF_PF、DCS只接EDR | 本文/plan；variants.输出写回代理/缓存与预取提示 | 不补造SF预取深度，不把DCS塞进默认store。 |
| host/Python缓存、掩码重读 | 本文/plan；root Require | descriptor/Params缓存不省设备工作、不冻结mask。 |
| 已修BMSHIFT/E116历史缺陷 | 本文/plan | 当前用真除法和加BM，不能按旧注释回退正文。 |
| 二幂scale精确与逐lane边界 | 本文/plan；root Math_reshape/Require | UE8M0无损不等于FP32产品有限；地址位运算不补进plan。 |
| 宽激活tile | variants.宽激活块 | 224/3、69632B、二组SFA/3584B tx、464列、map/ABOX/g_group=8联动。 |
| 解码tile | variants.解码块 | 16/5、214016B、128行SFA槽但仅填16、至多8次权重复取、map/启动属性联动，advisory门保留。 |
| 几何路由 | variants.几何两级路由 | host先解码；设备每warp归约b1/b2，b2>0、多于一波、5b1>=7b2，CTA/grid一致；E119/E121来由及三barrier成本保留。 |
| stage K/N_B参数 | variants.块宽与权重块数 | BK256优先三深+DUALN0+acc双缓冲；仅BK128单N才六深；N_B3三深且与DESCROLL冲突。 |
| 分组/计数 | variants.调度分组与行块计数 | 8/16目标式、GG固定、二幂前提、DROUTE降级、MMC256B与E70证据。 |
| STAIL | variants.尾波拆分；root MAIN/EPILOGUE | R门、T+R→T、半区r非映射h、一次归还、s_mblocks及FASTEXIT/J0LA互斥。 |
| EBOX/ABOX | variants.激活取数阶梯 | 完整阶梯/切换/仅SFA、eff..eff_a padding写回与槽尾陈旧分清，历史负面数据保留。 |
| LDGSF | variants.尺度交付路径 | TMA/scale-landing/等待一起删除，两代LDG及零填、full/slot-release不变，未捏造A/B结论。 |
| PKELECT | variants.尺度打包到达者 | 65→3与64lane→2lane同时变，逐lane fence+syncwarp发布，血统验证与本树未测分清。 |
| J0LB/J0LA/EDR/TJEB/LDBATCH | variants.累加器释放与排空 | 列{0,268}、两类128到达、ring回收不变、早释放及批读；报错互斥与自动关闭分别登记。 |
| TMA_STORE/DCS | variants.输出写回代理 | 两4KiB槽、commit/wait_group.read、写代理改变；DINTER/TJEB自动关、EDR路径优先、J0LB可同时编译三者不混为互斥。 |
| BMERGE | variants.权重请求合并 | 6→4请求、字节/expect_tx不变、整pair条件、STAIL半tile回退及LEVICT冲突。 |
| MCAST | variants.集群多播与对等中继 | 对等pempty先等本槽再通知peer、对称pair_ok、5/7硬件commit、启动失败回普通；MCAST自身guard与DROUTE guard分属，BMV128/DROUTE0下EBOX/EDR/LDBATCH未被拒绝。 |
| MCAST3及E101b否决 | 同上 condition/basis；root Forbid | 3无中继死锁须显式允许；265.30→523.28→506.88µs只为历史记录。 |
| TCP/LEVICT/PROMO/BPF | variants.缓存与预取提示 | 载入侧提示和DCS写回分开；默认TCP及其收益、PROMO/BPF否决与LEVICT无结论分别保留。 |
| PDL/FASTEXIT/EPAD/EWSLEEP/NKBH/诊断 | variants.启动前缀与退出 | 前驱只写d才允许PDL重叠；FASTEXIT先warp归约再分支且缺s_mblocks；提示、打点、刻意错误消融不冒充生产设计。 |

默认认证DROUTE/DEC16/DUALN/N_B2、BK128/STAGES4/ACC1、DESCROLL/DINTER/STAIL/ABOX/TCP开启，TMA_STORE关闭，DROUTE自动关BMSHIFT/J0LB。采样148×256，主路动态230400B/总232448B、解码214016B；static_assert opt-in上限232448B。六连续CUDA张量、五16B对齐指针、dtype/scale shape、正几何、masked_m及K%128守卫违例抛错或−10..−13；n-pair需N%256。Python按data_ptr/shape/expected_m命中跳重复校验，host八槽仅缓存描述符，设备重读mask。

未展开2SM：kernel.cu::fmggm_kernel2sm/SharedStorage2用STAGES2=7、cg2共256权重行，激活N各半、SFA复制128行/SFW各半；leader full129接远程到达，仅leader warp1发UTCCP/UMMA，multicast通知两侧，tmem_empty8。cluster worker=blockIdx.x>>1，禁STAIL、进入/退出cluster barrier、成对TMEM及各CTA写128列。默认g_use_2sm=0；FMGGM_KERNEL=2sm还需N%256和偶数SM，NCU未出现，源码barrier约280ns/stage、cg2 TMA约530ns/stage，取舍留Forbid；不能混为MCAST局部臂。

写回guard：J0LB与J0LA/EDR/LDBATCH互斥，EDR与LDBATCH/J0LA及J0LA与LDBATCH互斥；TJEB遇EXPER/EDR/LDBATCH/TMA_STORE/J0LA自动关。DINTER与TJEB在TMA_STORE开启时自动关；EDR可编译但其自带store优先，J0LB可与TMA_STORE共存。MCAST自身排除BK256/BMERGE/LDGSF/J0LA并要求DUALN/N_B2/STAIL；DROUTE另排除MCAST/EBOX/EDR/LDBATCH/DRAIN2，BMV128且关DROUTE时不能凭此声称MCAST与EBOX/EDR/LDBATCH互斥。MCAST3须ALLOW_DEADLOCK才编译，缺中继确会死锁。出处kernel.cu同名guard和epilogue。

SF_PF无使用点，DCS仅EDR store；当前已修bm224移位前提及dcol_j1旧固定128（现加BM），不可按旧注释倒退。UE8M0二幂域无损不保证乘积有限；eff..eff_a会写无契约padding，≥eff_a不写。实验拒用数据沿固定源码：EBOX双峰、TJEB中性、J0LA中性、J0LB旧收益的域尾未测、PROMO/BPF更差；R3未重跑性能。
