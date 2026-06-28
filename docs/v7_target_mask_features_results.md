# XH-202615 V7 Target Mask Features 离线预研报告

本文档记录 `docs/future_version_roadmap.md` 中 V7 方向的第一轮工程实现与 smoke 验证。结论先行：**V7 已完成“滑窗目标说话人证据特征”的离线提取工具，但当前只完成 light speaker 后端 smoke；light 后端区分度不足，不能作为模型效果证据，也不能接入最终默认 `v5_post_block`。**

## 1. 目标与边界

V7 目标是用唤醒音频作为 enrollment，对识别音频做滑窗目标说话人相似度估计，产出可供后续 router/TSE 参考的特征：

- `target_active_ratio`
- `target_active_duration_s`
- `target_confidence_mean/max/top2_mean`
- `non_target_speech_ratio`
- `overlap_risk`
- `target_speech_continuity`
- `low_confidence_run_s`

本轮明确不做以下事情：

- 不修改 ASR 音频。
- 不做硬切片或拼接。
- 不修改 `run_final.ps1`。
- 不替换 V5 post-block 默认策略。
- 不声称训练了 TS-VAD。当前没有人工帧级标签，因此这只是滑窗目标证据 proxy。

## 2. 实现内容

新增文件：

```text
src/target_mask_features.py
src/evaluate_target_mask_features.py
configs/speaker_aware_v7_target_mask.yaml
```

核心流程：

```text
唤醒音频 + 识别音频
  -> 固定滑窗 0.8s / hop 0.4s
  -> 过滤低 RMS 窗口
  -> 每个窗口与唤醒音频做 speaker similarity
  -> 聚合 target mask 统计特征
  -> 写出 CSV + summary JSON
```

默认后端为 `light`，仅用于快速 smoke。正式效果验证应使用 `funasr_campp`，否则相似度分数过高、正负样本区分度不足。

## 3. Smoke 命令

Full A 小样本：

```powershell
python -m src.evaluate_target_mask_features --data-root datasetA --input-jsonl datasetA\pos.jsonl --output-csv outputs\v7_target_mask_light_pos10.csv --summary-output outputs\v7_target_mask_light_pos10_summary.json --speaker-backend light --limit 10

python -m src.evaluate_target_mask_features --data-root datasetA --input-jsonl datasetA\neg.jsonl --output-csv outputs\v7_target_mask_light_neg10.csv --summary-output outputs\v7_target_mask_light_neg10_summary.json --speaker-backend light --limit 10
```

Locked-B stress 小样本：

```powershell
python -m src.evaluate_target_mask_features --data-root . --input-jsonl outputs\stress_eval_pos_locked_b.jsonl --output-csv outputs\v7_target_mask_light_locked_b_pos10.csv --summary-output outputs\v7_target_mask_light_locked_b_pos10_summary.json --speaker-backend light --limit 10

python -m src.evaluate_target_mask_features --data-root . --input-jsonl outputs\stress_eval_neg_locked_b.jsonl --output-csv outputs\v7_target_mask_light_locked_b_neg10.csv --summary-output outputs\v7_target_mask_light_locked_b_neg10_summary.json --speaker-backend light --limit 10
```

## 4. Smoke 结果

| 数据 | 行数 | fallback | 平均耗时/条 | target_active_ratio mean | confidence_mean mean | overlap_risk mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full A pos10 | `10` | `0` | `0.0348s` | `1.0000` | `0.9351` | `0.0000` |
| Full A neg10 | `10` | `0` | `0.0290s` | `1.0000` | `0.8947` | `0.0000` |
| locked-B pos10 | `10` | `0` | `0.0586s` | `1.0000` | `0.8848` | `0.0000` |
| locked-B neg10 | `10` | `0` | `0.0513s` | `1.0000` | `0.8821` | `0.0000` |

解释：

- 工具链可正常读取原始 A 集和 locked-B stress JSONL。
- 所有样本均成功生成窗口特征，没有 fallback。
- `light` 后端的相似度普遍偏高，导致 `target_active_ratio=1.0`，无法区分目标/非目标说话人。
- 因此当前 smoke 只能证明工程可用，不能证明 V7 对 CER/RR 有收益。

## 5. 当前判断

V7 当前状态：

```text
target mask feature extractor: available
model-quality evidence: insufficient
default profile: keep v5_post_block
```

不推荐上线的原因：

- 尚未用 CAM++/ERes2NetV2 做正式全量或 locked stress 特征验证。
- 尚未证明 V7 特征加入 V6 router 后能提高 locked stress quality。
- 当前 light smoke 暴露了弱后端分数饱和问题，不能作为拒识依据。
- V7 只应输出特征，不应直接硬剪音频。

## 6. 下一步正式验证

若继续推进 V7，应按以下顺序做：

1. 用 `funasr_campp` 在 locked-B stress 小样本上重跑，确认分数不再饱和。
2. 若小样本有区分度，再跑 locked-B 全量或至少 `100 pos + 100 neg`。
3. 将 V7 特征 join 到 V5/V6 error CSV，只做离线 router/ablation。
4. 验收门槛：
   - feature coverage 缺失率 `<1%`。
   - 加入 V7 特征后 Full A 不低于 V5。
   - locked stress quality 高于 V5。
   - segment evidence / target mask 总耗时增加 `<=20%`，否则只能保留为研究特征。

正式 CAM++ 小样本命令示例：

```powershell
python -m src.evaluate_target_mask_features --data-root . --input-jsonl outputs\stress_eval_pos_locked_b.jsonl --output-csv outputs\v7_target_mask_campp_locked_b_pos20.csv --summary-output outputs\v7_target_mask_campp_locked_b_pos20_summary.json --speaker-backend funasr_campp --device cuda --limit 20

python -m src.evaluate_target_mask_features --data-root . --input-jsonl outputs\stress_eval_neg_locked_b.jsonl --output-csv outputs\v7_target_mask_campp_locked_b_neg20.csv --summary-output outputs\v7_target_mask_campp_locked_b_neg20_summary.json --speaker-backend funasr_campp --device cuda --limit 20
```

## 7. 产物 SHA256

| 文件 | SHA256 |
| --- | --- |
| `outputs/v7_target_mask_light_pos10_summary.json` | `D4DD9736E28BC4B977F90B151780ADA578F8AA8B3D844A24BFB10E059750DAF1` |
| `outputs/v7_target_mask_light_neg10_summary.json` | `0E1FFAB10FCCDDC7D0A72700550CA44E47CE8E0F5947ADE4FE354976E659777C` |
| `outputs/v7_target_mask_light_locked_b_pos10_summary.json` | `B306E40FD7AC6394B6FB05DAD7E37A3A6F7A8A29A057D61CE706756BB88843FB` |
| `outputs/v7_target_mask_light_locked_b_neg10_summary.json` | `579686E5370ED8CE8532273A0B89D8AC75E72606397E1AD6792F906D8CB56BE5` |
