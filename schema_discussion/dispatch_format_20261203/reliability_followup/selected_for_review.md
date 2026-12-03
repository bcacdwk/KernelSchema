# 第一轮 B：selected_for 独立审阅凭据

2026-12-03，独立复核通过，无必要修复。受审 [B_checks.json](B_checks.json) 的 SHA256 为 `01b359ae2be938b62ed24d849a2ca0884099a88f21f65a33bda0da9d2d21bcbd`。

- 索引身份逐目录见 `B_checks.json` 的 `tasks[目录].dispatch_sha256`。[逐条记录](B_selected_for.md)（SHA256 `086bb9b2fc49478d74ec837c3de8b66044f59868ee7181d17fb57441a9fb97c5`）列出全部 23 目录、56 条 `selected_for`；9 目录仅改 13 条，其中 11 条移出样本等事实、2 条澄清定位。
- 11 条移出事实均有稳定去向；25 份历史 facts 的 SHA256 可在[旧迁移清单](../manual_migration/acceptance/final_manifest.json)（SHA256 `a31625761a29940b83a79578fde45639589d22eb0aa6a10376e9727db55e5a88`）逐项核对。对照前像与固定源码，未见 Task 或样本混入选路；GDN 的 160 门限与采样归属、BF16 MoE 完整特化键、masked 的 host 解码优先及设备宽窄门均相符，未见条件、回退或定位丢失。
- 23 目录原值与规范化预览通过，预览零差异，CLI 退出码与输出哈希均匹配；仅 18 个 Wiki 跳过硬件检查。59 份 plan、9 张 PNG、18 份旧收据字节未变。独立复核过程只读、未委派，未运行 Extract、runner、业务阶段、模型或 GPU。
- 18 份受审 `current` 的文件哈希、Version 与作者自检状态相符；独立审阅当时均为 `pending`。旧索引和旧 `current` 可从附录在内存中复原，逐一匹配[原 v2 清单](../fields_v2/manifest.json)（SHA256 `e0af96989ce14d7400de2a862efd0dfa9a1b67c72446e99fcbce09cfd0797e77`）。
- 第一轮工具身份由 `B_checks.json` 的 `check_identity` 固定；后轮工具字节如有变化，重跑结果须另记，不得替换第一轮证据。本凭据未审后轮或作者最终装配。
- `current` 可单向引用本凭据；本凭据不反向绑定任何现有或未来引用它的 `current` 的 SHA256。
