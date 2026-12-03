# nvfp4_fused_moe：事实去向

三份 plan 未改；索引保留八组差额，详细条件与证据界见下文。

| 旧事实 | 当前落点 | 人工复核 |
| --- | --- | --- |
| 固定入口、当前参数接口、声明域、R口径、未收录域外家族 | 本文/plan；root Contract | R=route_capacity，非route_count；声明域H%512/K8前提保留，旧46字段ABI不混入当前。 |
| 默认MEGA优先、97/99分带、cfg2独立选择与其他轴 | 三项selected_for；GEMM2叶子与两轴配对；其余差额 | when仅为具体实例；不把整个SK带写成81/fin4实选。 |
| root代表配方及非默认大准备/fin8/PDL | designs.root.yaml.selected_for | SMALL_THRESH=1、FIN16MB=1024、PDL=1、PDL_BIG_R=-1，不覆盖CFG/CFG2，完整保留。 |
| capture-time统计与动态重读、MEGA数值未全域验 | 本文/plan；mega.selected_for | 空路由配置不证明非空重放通过；G2GATE/零探针只在捕获时决定配置。 |
| WS3无cp.async回退、733/738、drain map门 | 本文/plan；叶子配对condition；原Require | 81需H>=64/R>=32；非81替换同步移除相关Require及R>=32，非WS3回退另区分。 |
| MEGA自清/等待、无跨流隔离、48KiB、域内隐含条件 | 本文/plan；mega Math/Require | acc32/cnt仅分配时清零，每次ticket自清；复用先等待前次完成。 |
| activation 3/10并集、Source only、比较器缺口 | 本文/plan；root Contract | 不套用默认容差，不声称GPU或全域数值/性能保证。 |
| 三完整设计的机制、线程/环深/中间物化/舍入/when | designs.summary及selected_for；三份未改plan | 七节点97/81、五节点99/ACT/81与单核92分别保留，完整算术和协议留正文。 |
| GEMM2 81/57/44/23表与组合门 | variants.GEMM2叶子与两轴配对 | 实际route-tile门、57删sink和合并等待、44单MAIN/cp.async、23跨item环及仅NK1，均保留。 |
| 大/小准备、置换等价、scatter/gather/PREP2 | variants.路由准备与聚集划分 | counts等确定相同与route映射仅置换等价分清；3000/6500默认门及阈值1覆盖保留。 |
| fin4/8/16、STAGES/SFS/DEEP/SFCH/SFPF/NPAIR/CPHOIST、ACTV2、PDL/graph缓存 | variants.宽度环深归约与调用旋钮 | PP互斥、99关闭、R>=16E在SK带恒假、40MiB/T128/49152门、SK带T129–192 fin8和身份失配慢回退完整保留。 |
| 零输入验证、ZGUARD、dirty重算、两图host自旋 | variants.零输入前缀与两图重放 | 无override、cfg/cfg2/K8门、两基线when排除、T*H>=2^20及2e8超时，MEGA不适用。 |
| 88/95/98；91与MEGA_GRID；46/47 REDF；96 SELFPREP | 四个“未交付”条目 | 95的2stage/深3、91的R64/96M/227KiB/H7168排除、REDF侧流清零等待/原子序/732、96的R256及旧78门默认不可达均在condition/delta。 |

G2灰区：per_unit=(H/128)*max(1,I/256)，下界ceil(R/128)*per_unit，上界min(E,R)*per_unit；下界<3072≤上界时才按捕获real_tiles判ws_g2。81需H≥64/R≥32且map成功；57关闭TSTORE/DEEP/EPITB/CPHOIST/EARLYDONE，删sink/drain，shared114960→106640B并合payload/scale等待；44为128线程单MAIN、每stage两块会合/三深SFCP；23只生产NK1，跨item的g连续与t%3元数据环，前item排空在当前首MMA退休后、下次发射前。出处nvfp4_moe.cu::f4_body_ws/k_gemm_f4_tma/f4_flat_g2。

R是route_capacity。WS3 97/99/81失败733/738无cp.async回退，回退仅非WS3单体/flat23。MEGA无TMA/PDL，48KiB内，acc32/cnt仅分配清零后ticket自清；复用要等前次、无跨流隔离，仍分配未用常规缓冲，步长H%512与最多8slot依赖域。空路由捕获不证明非空重放正确。

细旋钮：STAGES/SFS联动payload/scale深，DEEP分开释放，SFCH/SFPF改B-scale划分/预取；NPAIR与Forbid的双acc PP互斥，99编译期关CPHOIST/EARLYDONE，运行R≥16E门在SK带恒假。ACTV2默认先发全部part再查expert，0退SKT0逐slice；持久网格296只改跨步。fin4/8/16分别每线程4/8/16元素，阈40MiB先判16、否则T≤128判4、余8，SK的T129..192也8。关PDL退kernel_done；同键第二次捕图，NO_GRAPH走eager，身份失配/连续化回慢路径，旋钮入键。NVFP4_MOE_为各env共同前缀。

零前缀只在无override、cfg74/78/97/99且cfg2为23/44/57/81、K8可用，非MEGA；ZERO默认2，T*H≥2^20为两图，其余单图前缀，当前verify重读。所有实验保持默认关与原条件，activation3/10并集、比较器公式缺口和容差Source only不变。
