# AMD Instinct 硬件规格

| 条目或数据 | 读者问题 | 关键词或适用条件 |
| --- | --- | --- |
| [E10018 MI300X](E10018-mi300x-hardware-specifications.md) | 按 gfx942 的 BF16 MFMA 和 HBM 带宽如何算脊点？ | CDNA3、5.3 TB/s，FP64 vector/matrix 分列 |
| [E10019 MI308X](E10019-mi308x-hardware-specifications.md) | 库内模型的 CU、XCD 与 BF16 脊点各是多少？ | 80 CU、4 XCD，206 TFLOP/s 为建模输入 |
| [E10020 MI355X](E10020-mi355x-hardware-specifications.md) | gfx950 的 LDS 容量与 bank 数怎样和 CDNA3 对照？ | 160 KB、64 banks，访存另看指令宽度 |

[MI355X 的 64-bank 地址与 wave 分相](E10020-mi355x-hardware-specifications.md#lds-bank-groups)给出同相与异相的 16 B 读取入口。
