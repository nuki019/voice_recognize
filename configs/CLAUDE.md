# configs

[Root Directory](../CLAUDE.md) > **configs**

## Change Log (Changelog)

- 2026-08-28T14:30:00+08:00：清单约 194 个文件。相对 08-27 **无新协议 JSON**。B 活迭代写在提交包 `config/r2g4.json`，不在本目录。V5 yaml 未改。
- 2026-08-27T12:20:00+08:00：编目约 193 个配置；精读 V5 yaml、A 调参全链路、R2G1 wake/replay/eval、V28 FireRed 协议、R2 prompt ablation。

## Module Responsibilities

存放正式 profile、校准模型、领域实体，以及预注册实验协议 JSON。协议文件本身不是成绩；`status` 字段区分预注册、计划记录与可执行冻结。

## Entry and Startup

正式运行不直接读 `speaker_aware_v5_post_block.yaml` 作为 CLI 主配置；`run_final.ps1` 把 V5 行为展开成 `src.infer` 参数，校准模型指向 `speaker_aware_v4_calibrated.yaml`。`speaker_aware_v5_post_block.yaml` 是锁定说明与历史证据索引（`rule_locked: true`）。

B 包不读本目录的 V5 yaml 作为主配置；读 `submission/r2g4_track/config/r2g4.json`。在线领域词来自 `domain_entities.yaml`（固定先验），禁止 `commands_from_dev.txt`。

## External Interfaces

- YAML：`speaker_aware_v*.yaml`（V2–V22e、V41、V61 等研究 profile）。
- JSON 协议：`v28_*`、`v27*`、`multitrack_*`、`r2g1_*`、`a_tuning_*`。
- 文本：`domain_entities.yaml`、`hotwords_domain.txt`、`commands_from_dev.txt`（A 派生，竞赛干净候选禁用）。
- `final_sensevoice_campp.yaml`：SenseVoice+CAM++ 组合说明。

## Key Dependencies and Configuration

近期高信号协议（状态相对 08-27 未变）：

| 文件 | status | 证据类 |
| --- | --- | --- |
| `speaker_aware_v5_post_block.yaml` | 锁定 | 正式默认行为说明 |
| `speaker_aware_v4_calibrated.yaml` | 运行时加载 | V5 决策模型 |
| `a_tuning_r2g1_full_chain_protocol.json` | `PREREGISTERED_CONTROLLED_A_TUNING` | R3 输出根已 NO_GO；协议文件仍在 |
| `r2g1_wake_*.json` | 预注册 | 唤醒多尺度；W2 未进 B runtime |
| `r2_prompt_ablation_protocol.json` | `PREREGISTERED_BEFORE_NEW_RUN` | 只读既有 Qwen freeze |
| `v28_firered_asnorm_rescue_protocol.json` | 草稿 | 阈值来自 V27h |
| `multitrack_a_domain_r2_gate_recall.json` / `*_text_pool.json` | R2 门与文本池 | A 调参输入哈希绑定 |

受保护文件哈希（多协议重复）：`src/infer.py` `09AB7A48...`，`run_final.ps1` `1C4B364C...`，`speaker_aware_v5_post_block.yaml` `D2F84522...`。

## Data Models

协议 JSON 常见字段：`protocol_id`、`status`、`evidence_class`、`protected_files`、输入 SHA256、`output_root`（多为 `D:/XH-202615_*`）、`forbidden_trace_keys`。

## Testing and Quality

`tests/test_a_tuning_campaign.py` 等会加载协议并校验候选计数、禁键、promotion 门。改变协议哈希会使已绑定 receipt 失效。

## Frequently Asked Questions (FAQ)

**出现 `a_tuned_r2g1_v2_profile.json` 是否已晋升？** 否。R3 为 NO_GO，正式默认仍是 V5。

**08-28 活迭代配在哪？** `submission/r2g4_track/config/r2g4.json`，不是本目录新 JSON。

## Related File List

`speaker_aware_v5_post_block.yaml`、`speaker_aware_v4_calibrated.yaml`、`domain_entities.yaml`、`commands_from_dev.txt`、`a_tuning_r2g1_full_chain_protocol.json`、`r2g1_wake_*.json`、`v28_firered_asnorm_rescue_protocol.json`、`multitrack_a_domain_r2_*.json`。其余约 160+ 历史战役配置仅路径编目。
