# A/R3 四例短索引事实去向

作者逐条复核，未委派；独立验收仍待绑定。九plan及PNG原字节不变，十四变体逐条保留。旧文由 `git show ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_template/examples/<例名>/dispatch.md` 恢复；原哈希及完整源码身份分别见 A_R2_template_<例名>.md 与 ../A_R2_evidence.json。R2稿前像另封于 ../A_R3_preimages.json，未重写旧证据。

同源身份只在scope/plan出现一次。四例固定源码提交均为3d64ad35900a0e6a66d6f93da34108fbceba0daf，目录为 `kernel_wiki/aka-four-problems-20261019/<例名>/aka_solution/`。FA4 prefill的短文件名相对flash_attn/cute，kernel指sm100_hd256_2cta_fmha_forward.py::BlackwellFusedMultiHeadAttentionForward；decode相对qoder_greenfield_decode_attention。QSA的qsa_kernel.py位于qwen38_core_qsa_cutedsl。来源版本沿各plan，不混用44题的相近实现。

| 例 | 保留在短索引的关键事实 | 详细落点 |
| --- | --- | --- |
| fa4_prefill | static/persistent/split三完整主线，7条差额；共同加载分别替代，四种组合互斥搭配 | A_R2_template_fa4_prefill.md逐条记录、固定旧文同名节及未改plan |
| fa4_decode | global/cluster/direct/Q1双WG四主线，4条差额；Q1与两输出组织择一同时组合 | A_R2_template_fa4_decode.md、operator.py::_select_policy/_compile_kernel、两个GQA类 |
| gdn_prefill | B1通知合并与覆写链、M128后移qk归还；公开host固定M64 | A_R2_template_gdn_prefill.md、gated_delta_net_chunked.py对应函数 |
| qsa_prefill | s/p槽3→2与y起点联动；仅显式构造可用、没有host分流或双槽实测 | A_R2_template_qsa_prefill.md、QSAForward.__init__/_mma_role |

FA4 prefill 七条旧标题与新variants同名对应。删去的主体流水线复述在完整plan；packed_persistent.Math_reshape真实from root，online等按effective核对。数值/传输开发开关的基线值仍为native exp2、ldred、offset=tau=4、四槽KV、条件correction、合并写出/提前释放、page64 TMA。CLC(persist_mode4)默认关但需专职scheduler warp和待启动cluster取消/保位，改变领取与退出，故仍为未展开独立设计。解码/排序/token/alpha的详细源码定位沿R2记录；索引不重复SHA或行号串。空split不写partial O、combine预取但只累计正权重，native exp2/log/division无独立误差界，均留scope/README。

FA4 decode 的门表不被压缩成样本阈值。`operator.py::_select_policy` 定义C=ceil(L/256)、mass=B*ceil(Q/2)、E=64P、skew=(2E<BL)。C<=1为direct；Q1按长序列小批、非skew平均长度、skew长链与B9..17中长带选择global/cluster；Q4按L<=2048、2048<L<24576与长序列wave/skew选择。长序列Q4 wave的mass10/12/14/16/24/26/28/30/32依次S14/12/10/9/6/5/5/9/9。精确分支仍见固定函数，完整when只承接核对子域。

compact Q4 的有效worksplit：S32取max(4,ceil(L_b*S/Lmax))；S8且min>=3max/4时，B10/11取7/6、B12按比例缩放；其他情形B10也按比例缩放，其余保持S。名义workspace不改；serial combine仅mpartial>-inf时读取opartial。新condition保留完整触发门，删除的重复公式在此可访问。首次launcher的FP32分段范数测试是(d/n if n>1e-6 else d)<=1e-2，失败/异常恢复原out；此阈值非Contract容差。稳态限制与空槽/PageIndex风险没有删去。

GDN B1 的细节：CTA直接定位(head,value_half)，区间[0,T)，核心不读cu32但INDEX_CAST仍提交。alpha/beta各两槽[64,4] FP32 raw TMA，预取0/1，stage=c%2、phase=(c//2)%2；取当前head后sync_warp/async.shared fence再预取c+2。gate/beta五槽按c%5/(c//5)%2等联合ready，不回empty；四块前瞻与store:o(c)推进承担覆写安全。RECURRENCE→MMA1的stateoperand、r、ubar/udec三通知phase依次c&1/(c+1)&1/c&1，末次同发ubar/udec，撤独立udec等待并靠ks/u/s链防套圈。上述是必要联动，短索引概括关系、此处保留精确phase。static_scale检查Python scale==key_dim**-.5，与input的1/math.sqrt差1 ULP binary64但转FP32相同。仅T%128=0取消尾predicate；仅%64=0仍含全padding块。M128的qk归还在bmat写后，不能保留M64的早归还。

QSA仍限定固定BF16 FIT v3、串行eager及两个CP rank拟合规律；初始终止票使部分CTA无工作不等于允许空union，Graph重放不推进host ticket base。三个槽和两个槽的ahead分别2/1，y起点必须随S/P别名布局改变，其他工作领取与双KV环不变。

本轮仅文字去重与索引canonical，未运行模型或GPU。最终文件哈希、原值/预览与物理字量见 ../A_R3_checks.json / ../A_R3_measurements.json。
