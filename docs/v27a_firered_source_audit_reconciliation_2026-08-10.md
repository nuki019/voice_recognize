# V27a FireRedASR2-AED 来源审计补充说明

日期：2026-08-10

本文件是 V27a FireRedASR2-AED 的**补充来源审计 reconciliation**，不是对缺失原始 receipt 的伪造或替换。原始路径 `D:\XH-202615_V27a_source_audit\source_audit_receipt.json` 当前不存在，因此本文件明确保留该缺口。

## 已核对证据

- 官方代码仓库：<https://github.com/FireRedTeam/FireRedASR2S>。
- 官方模型来源：<https://www.modelscope.cn/models/xukaituo/FireRedASR2-AED>。
- 官方 README 声明：Apache License 2.0；README SHA256 为 `CE7BBDEFAF5A0846595D5DD80956A9C638A6CC032958885EDD8D7604C802A624`。
- 模型 revision：`4312e58c90c1c2c917429914a43840c2888ba0be`。
- 代码 revision：`4e7d9aaf4482a47cec1724807026b9b151926eb5` 为预期 revision；本地代码快照没有可读取的 Git HEAD，改以 code-tree manifest `47E756FC768625499B04C24E8CF9AA738DDB2CB3F8E2D1394576A59C26BABED6` 追溯。
- 五个模型文件的大小、SHA256 与 `model_manifest_sha256=14EA0B381447B64605AB905C711B899E0AE8103572DE30E3AEA0900B35D60778` 一致，详见同目录 JSON reconciliation。
- V27a 外部预检和 A shadow 的离线加载 receipt 均记录 `offline_load=true`，且 raw shadow receipt 记录未读取 A 标签、V5 CSV、evaluation key 或后处理配置。

## 许可边界

模型目录没有单独的 `LICENSE` 文件，因此这里不把 Apache 结论表述为独立权重 LICENSE 文件验证，而是保留为官方 README/source evidence。若后续要把 FireRed 接入正式提交，仍应向上游索取或保存独立权重许可文本；本轮 V27a 已经 No-Go，不进入集成。

## 结论

来源、版本、模型文件哈希和离线运行证据已经补充对齐；原始 receipt 缺失被显式记录，未被覆盖。该 reconciliation 不重跑模型、不修改 V27a raw/evaluation/completion receipt，也不改变最终门禁结论：`NO_GO_FIREREDASR2_KEEP_V5`。

机器可读证据：[source_audit_reconciliation.json](D:/XH-202615_V27a_source_audit/source_audit_reconciliation.json)。
