# NVIDIA 硬件规格

| 条目或数据 | 读者问题 | 关键词或适用条件 |
| --- | --- | --- |
| [E10001 B300 SXM6 AC](E10001-b300-hardware-specifications.md) | 一个 block 的 shared 申请上限是多少，启用的 SM 有几个？ | 默认、opt-in、每 SM 预算，148 SM 实机 |
| [E10002 B200](E10002-b200-hardware-specifications.md) | 引用 FP8 或 FP4 峰值时该取哪一列？ | SM100，dense 与 2:4 稀疏 |
| [E10003 A100 SXM 80 GB](E10003-a100-sxm-80gb-hardware-specifications.md) | 怎样从整卡 HBM 带宽折算每 SM 的字节数？ | 108 SM、1.41 GHz，shared 单独计 |
| [E10004 H100，板型未注明](E10004-h100-hardware-specifications.md) | 怎样用带宽与延迟估算每 SM 要有多少在途数据？ | 3 TB/s、500 ns，132 个等效活跃 SM |
| [E10005 H100 PCIe](E10005-h100-pcie-hardware-specifications.md) | 这块 GH100 的 HBM 与每 SM 的 FP32、FP64 资源是多少？ | PCIe 80 GB HBM2e，执行单元数 |
| [E10006 H100 SXM](E10006-h100-sxm-hardware-specifications.md) | 怎样由 dense BF16 与 HBM 带宽求屋顶线脊点？ | 989.4 TFLOP/s、3.35 TB/s |
| [E10007 H200](E10007-h200-hardware-specifications.md) | 哪些 Hopper 精度有额定值，怎样配 H200 的带宽？ | HBM3e，FP4、FP6 留空 |
| [E10008 H20](E10008-h20-hardware-specifications.md) | 这组 H20 配置的 BF16 计算与带宽在哪个强度交界？ | 78 SM、148 TFLOP/s，约 4 TB/s |
| [E10009 H800 SXM5](E10009-h800-sxm5-hardware-specifications.md) | 怎样计算 FlashMLA 每 token 的流量并选带宽分母？ | E4M3、FP32 scale、BF16 RoPE，656 B/token |
| [E10010 L20](E10010-l20-hardware-specifications.md) | HGEMM 的 FP16 利用率以哪个理论吞吐为分母？ | 119.5 TFLOP/s，具名 L20 |
| [E10011 RTX 3080 Laptop](E10011-rtx-3080-laptop-hardware-specifications.md) | 这台移动卡的 HGEMM 对照确认了哪些板型与环境条件？ | WSL2、64×64 warp tile，时钟与功率未给 |
| [E10012 RTX 4090](E10012-rtx-4090-hardware-specifications.md) | HGEMM 如何同时与作者理论分母和实测 cuBLAS 比较？ | FP16 330 TFLOP/s，默认 Tensor Core |
| [E10013 RTX 5080](E10013-rtx-5080-hardware-specifications.md) | GB203 上有哪些执行单元和显存可用于解释微测？ | 16 GB GDDR7，每 SM 两个 FP64 单元 |
| [E10014 RTX 5090](E10014-rtx-5090-hardware-specifications.md) | 变换模型怎样从整卡和每 SM 资源给出带宽上限？ | 170 SM、2.41 GHz，shared 128 B/clk/SM |
| [E10015 RTX PRO 5000 Blackwell](E10015-rtx-pro-5000-blackwell-hardware-specifications.md) | 工作站资料如何区分容量选项、位宽和各精度峰值？ | 48/72 GB、512 bit，部分吞吐由相邻精度推导 |
| [E10016 RTX PRO 6000 Blackwell Max-Q](E10016-rtx-pro-6000-blackwell-max-q-hardware-specifications.md) | Max-Q 版的带宽及精度峰值怎样选？ | 96 GB GDDR7 ECC，Max-Q 功率与时钟 |
| [E10017 RTX PRO 6000 Blackwell Workstation](E10017-rtx-pro-6000-blackwell-workstation-hardware-specifications.md) | 工作站版 FP8 dense 和稀疏峰值各是多少？ | FP32 累加、2:4，与 SM100/103 的支持对照 |
