# V12 当前执行状态

本轮根据人工试听特征继续优化，但仍遵守根目录 FAQ：负样本只看 RR，正样本只看 CER，最终 JSON 不增加 `RR/label/cer/ref_chars` 等本地字段，默认提交 profile 仍为 `v5_post_block`。

## 已完成

1. **手工特征拒识 guard replay**
   - 输入依据：Round 1 试听中 06/07/08 的长独白、广播、弱唤醒、无有效命令现象。
   - 产物：`src/evaluate_manual_feature_guards.py`、`docs/v12_manual_feature_guard_results.md`、`configs/speaker_aware_v12_manual_feature_guards.yaml`。
   - 结论：不接入默认。虽然能救部分负样本 RR，但会误伤正样本，并在 `stress_ind10x10` 上出现明显 CER 回退。

2. **after-decision 文本纠错 replay**
   - 输入依据：Round 1 试听中的方言/平翘舌和数字表达问题。
   - 产物：`src/evaluate_text_correction_replay.py`、`docs/v12_text_correction_replay_results.md`、`configs/speaker_aware_v12_text_correction.yaml`。
   - 结论：只接入 `number_5000_boundary`，不接入领域近音集合。

3. **真实提交链路 smoke**
   - manifest：`work/v12_text_smoke.jsonl`
   - 输出：`outputs/v12_text_smoke_submission.json`
   - validation：`outputs/v12_text_smoke_validation.json`
   - 结论：strict final validation 通过，最终 JSON 无 `label/cer/ref_chars/识别文本` 字段。

4. **Full A 真实回归**
   - 正样本：`outputs/v12_full_a_pos_errors.csv`、`outputs/v12_full_a_pos_runtime.json`
   - 负样本：`outputs/v12_full_a_neg_errors.csv`、`outputs/v12_full_a_neg_runtime.json`
   - 汇总：`outputs/v12_full_a_regression_summary.json`
   - 结论：CER `0.395606`，RR `0.930380`；与旧 V5 相比，决策变化 `0`，只发生预期文本规范化。

## 当前收益边界

- `pos/cmd_50.wav` 已从旧链路的 `灯着色温调到5000` 修到真实输出 `灯的色温调到五千`。
- `pos/cmd_241.wav` 证明边界规则不会误改 `45000K`。
- `neg/cmd_5277.wav` 仍会输出内容，因此本轮不是 RR 修复，只是一个低风险 CER 修复。

## 下一步

1. 继续保持 V12 拒识 guard 为 research-only，不再调 `long_*` 或 `weak_wake_*` 阈值。
2. 若继续优化，应优先做“不会改变拒识边界”的文本层修复，或者进入效率优化；不要继续扩大低分救援。
3. 若准备封板，使用 `run_preflight.ps1` 和 `docs/final_test_runbook.md` 的固定流程，不在测试集身份上切换 profile。
