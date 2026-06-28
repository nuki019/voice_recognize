# XH-202615 V6.1 Target Consistency 离线探针报告

本文档记录 `docs/future_version_roadmap.md` 中 V6.1 方向的第一轮实现与小样本验证。结论先行：**目标加权/soft-gate 二路 ASR 一致性可以暴露部分负样本误接受风险，但当前 probe 中正样本救援很弱、负样本 RR 仍几乎没有改善，二次 ASR 成本也不适合进入默认提交链路。V6.1 当前只能作为离线诊断工具。**

## 1. 目标与边界

V6.1 的目标不是直接上 TSE，而是比较两路输出：

```text
原始 command audio -> ASR -> baseline text
target-weighted / soft-gated audio -> ASR -> target text
二者比较文本相似度、slot 一致性、speaker/segment evidence
```

本轮边界：

- 不重跑全量 ASR。
- 不修改 `run_final.ps1`。
- 不替换 V5 post-block。
- 不自动拒识或替换文本。
- 只用已有 soft-gate probe CSV 做 paired analysis。

## 2. 实现内容

新增文件：

```text
src/target_consistency_probe.py
configs/speaker_aware_v61_target_consistency.yaml
```

脚本读取 baseline CSV 和 target-weighted CSV，按 `id` 配对，输出：

- `text_similarity`
- `raw_text_similarity`
- `slot_consistent`
- `target_empty_after_base_accept`
- baseline / target 的 `slot_complete`
- baseline / target 的 `command_like_score`
- baseline / target 的 `reject_risk_score`
- `risky_disagreement`

当前 `risky_disagreement` 仅作为分析标记，不改变任何提交输出。

## 3. 复现实验命令

Soft gate default：

```powershell
python -m src.target_consistency_probe --baseline-pos-csv outputs\pos_v4_grammar_online_full_errors.csv --baseline-neg-csv outputs\neg_v4_grammar_online_full_errors.csv --target-pos-csv outputs\soft_gate_probe_pos_errors.csv --target-neg-csv outputs\soft_gate_probe_neg_errors.csv --pos-output outputs\v61_consistency_soft_default_pos.csv --neg-output outputs\v61_consistency_soft_default_neg.csv --summary-output outputs\v61_consistency_soft_default_summary.json
```

Soft gate strict：

```powershell
python -m src.target_consistency_probe --baseline-pos-csv outputs\pos_v4_grammar_online_full_errors.csv --baseline-neg-csv outputs\neg_v4_grammar_online_full_errors.csv --target-pos-csv outputs\soft_gate_probe_pos_strict_errors.csv --target-neg-csv outputs\soft_gate_probe_neg_strict_errors.csv --pos-output outputs\v61_consistency_soft_strict_pos.csv --neg-output outputs\v61_consistency_soft_strict_neg.csv --summary-output outputs\v61_consistency_soft_strict_summary.json
```

输入说明：

- baseline 使用 `outputs/pos_v4_grammar_online_full_errors.csv` 和 `outputs/neg_v4_grammar_online_full_errors.csv`。
- target 使用已有 soft-gate probe 输出。
- probe 共 `20` 个正样本和 `20` 个负样本，属于高风险小样本，不代表全量结果。

## 4. 结果

| Probe | Pos pairs | Baseline CER | Target CER | Pos target better | Pos target worse | Neg baseline RR | Neg target RR | Neg risky disagreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| soft default | `20` | `1.000000` | `0.958042` | `2` | `1` | `0.000000` | `0.050000` | `2` |
| soft strict | `20` | `1.000000` | `0.944056` | `1` | `0` | `0.000000` | `0.050000` | `4` |

一致性统计：

| Probe | Pos text similarity mean | Neg text similarity mean | Pos slot inconsistent | Neg slot inconsistent |
| --- | ---: | ---: | ---: | ---: |
| soft default | `0.850000` | `0.864786` | `1` | `1` |
| soft strict | `0.900000` | `0.840140` | `1` | `3` |

## 5. 关键样本观察

正样本中，soft gate 能救回少量文本，但不稳定：

| ID | Label | Baseline | Target | 判断 |
| --- | --- | --- | --- | --- |
| `pos/cmd_2935.wav` | `吃什么有利于安胎` | 空 | `吃什么有利于安胎` | 明确救回 |
| `pos/cmd_2097.wav` | `吃什么可以补铁` | 空 | `可民` | 编辑距离略好但不可用 |
| `pos/cmd_2517.wav` | `风向右吹` | 空 | `向有要在谁听到` | 变差 |

负样本中，一致性探针能标出部分高风险误接受：

| ID | Baseline | Target | 信号 |
| --- | --- | --- | --- |
| `neg/cmd_1023.wav` | `呃你那你你就控制喽我差不多这到这位置有变变更我没看手机证` | 空 | target empty after base accept |
| `neg/cmd_5331.wav` | `麻烦帮我把空调度但界上` | `麻烦帮我把空调温度但这世界上比熊光雪汗` | 文本和 slot 不一致 |
| `neg/cmd_5277.wav` | `他具备了一台5000瓦用瞬间的` | `他去备了一台5000瓦给我一瞬间的` | strict 下 slot 不一致 |

## 6. 判断

V6.1 当前不推荐进入默认策略：

- Probe 正样本只救回极少数样本，且存在变差样本。
- Probe 负样本 RR 只从 `0.0` 到 `0.05`，远低于可用拒识增强。
- 二路 ASR 需要额外推理成本，若全量触发会直接影响效率 20%。
- soft-gate target audio 并不等价于真正 TSE，可能破坏 ASR 可懂度。

因此当前定位：

```text
V6.1 target consistency: offline diagnostic only
final default: keep v5_post_block
```

## 7. 后续条件

只有同时满足以下条件，才值得继续投入二路 ASR：

1. 触发率控制在 `<=10%`，最多 `<=20%`。
2. 只在 V5 已接受且高风险的样本上触发，例如长文本、低 segment evidence、V9 high reject risk。
3. 在 locked stress 上 RR 明显提升，同时 Full A CER 不差于 V5。
4. runtime 增量 `<=15%`。
5. target audio 使用更可靠的 V7/CAM++ target mask 或真正 TSE，而不是仅靠 light/soft gate smoke。

## 8. 产物 SHA256

| 文件 | SHA256 |
| --- | --- |
| `outputs/v61_consistency_soft_default_summary.json` | `EAD34FBF3AF78EDFB636DB0B013A32BC8D5CF921164D6D50F2C4AE1AA0742CE0` |
| `outputs/v61_consistency_soft_strict_summary.json` | `5E7C699967BC1FA2D50150C2A8A0666DEEC7F463D73816E909E64A8F7F5F6C88` |
| `outputs/v61_consistency_soft_default_pos.csv` | `3D4601BDF3A7E39AFFCA6227036572B92BA6900E73E3D5DD8EAF02F23CFD452A` |
| `outputs/v61_consistency_soft_default_neg.csv` | `37DD3806BA72929C3AF8E12C328F2A6DC6A4789AEF26F0B67A5C7696EA07CF08` |
| `outputs/v61_consistency_soft_strict_pos.csv` | `2E8248E869F852FC2F5DDEB10627AA1E6BBE3D21D89A1D184286C499118AE784` |
| `outputs/v61_consistency_soft_strict_neg.csv` | `C251906A10F10E21EC99F5D55636228863815C596545E335304F4D568463026E` |
