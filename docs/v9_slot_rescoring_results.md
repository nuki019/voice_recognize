# XH-202615 V9 Slot-Level Confidence 离线评估报告

本文档记录 `docs/future_version_roadmap.md` 中 V9 方向的第一轮实现与验证。结论先行：**V9 slot-level confidence 能识别一部分长文本 ASR 幻觉和干扰说话人误接受，在 locked-B stress 上显著提升 RR；但 Full A 上会误伤少量合法长文本，CER 明显变差，因此当前只能作为离线研究产物，不能替换 `run_final.ps1` 默认的 `v5_post_block`。**

## 1. 边界

本轮遵守最终提交封板约束：

- 不修改 V5 post-block 锁定规则 `text_len>=11 AND segment_mean_score<=0.28`。
- 不修改 `run_final.ps1` 默认 profile，仍为 `v5_post_block`。
- 不接入新模型，不改变在线推理链路。
- V9 只读取已有 error CSV 做离线 replay，不使用 `label`、`cer`、`ref_chars` 作为推理特征。
- 不把完整 dev 标签词典作为接受信号，只使用设备、动作、单位、媒体、生活查询等槽位规则。

## 2. 实现内容

新增文件：

```text
src/slot_confidence.py
src/evaluate_slot_confidence.py
src/asr_rescore.py
configs/speaker_aware_v9_slot_confidence.yaml
```

`src/slot_confidence.py` 输出以下核心信号：

- `slot_complete`：设备+动作/单位/场景、媒体+播放类动作、生活查询、数值+单位等是否成立。
- `command_like_score`：命令可信度分数。
- `reject_risk_score`：长文本、闲聊片段、黑名单、槽位残缺、多命令拼接、数值/单位异常等合成风险。
- `long_text_risk`、`chatty_text_risk`、`blacklist_hits`、`value_without_unit_risk` 等可解释风险标签。

`src/asr_rescore.py` 预留 N-best rescoring 接口。当前 SenseVoice 输出链路没有稳定 N-best/token confidence 字段，因此该模块只作为未来接口，不接入本次评估和最终提交。

## 3. 离线候选规则

本轮只评估一个保守候选：

```text
accepted
AND text_len >= 11
AND segment_mean_score <= 0.34
AND slot_complete == false
AND reject_risk_score >= 0.45
```

该规则只拦截已经被 V5 接受的文本，不救援已拒识样本。

## 4. 复现实验命令

Full A：

```powershell
python -m src.evaluate_slot_confidence --pos-csv outputs\pos_v5_post_block_online_full_errors.csv --neg-csv outputs\neg_v5_post_block_online_full_errors.csv --pos-output outputs\v9_slot_full_a_pos_errors.csv --neg-output outputs\v9_slot_full_a_neg_errors.csv --summary-output outputs\v9_slot_full_a_summary.json --candidate conservative_block

python -m src.paired_significance --baseline-pos-csv outputs\pos_v5_post_block_online_full_errors.csv --baseline-neg-csv outputs\neg_v5_post_block_online_full_errors.csv --candidate-pos-csv outputs\v9_slot_full_a_pos_errors.csv --candidate-neg-csv outputs\v9_slot_full_a_neg_errors.csv --output outputs\paired_significance_v9_slot_vs_v5_full_a.json --bootstrap-iters 1000 --seed 202615
```

Locked-B stress：

```powershell
python -m src.evaluate_slot_confidence --pos-csv outputs\stress_eval_pos_locked_b_v5_post_block_errors.csv --neg-csv outputs\stress_eval_neg_locked_b_v5_post_block_rerun1_errors.csv --pos-output outputs\v9_slot_locked_b_pos_errors.csv --neg-output outputs\v9_slot_locked_b_neg_errors.csv --summary-output outputs\v9_slot_locked_b_summary.json --candidate conservative_block

python -m src.paired_significance --baseline-pos-csv outputs\stress_eval_pos_locked_b_v5_post_block_errors.csv --baseline-neg-csv outputs\stress_eval_neg_locked_b_v5_post_block_rerun1_errors.csv --candidate-pos-csv outputs\v9_slot_locked_b_pos_errors.csv --candidate-neg-csv outputs\v9_slot_locked_b_neg_errors.csv --output outputs\paired_significance_v9_slot_vs_v5_locked_b.json --bootstrap-iters 1000 --seed 202615
```

## 5. 结果

### 5.1 Full A

| 配置 | CER | RR | 正样本误拒 | 负样本误接受 | 近似质量分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V5 post-block | `0.396131` | `0.930380` | `312/1364` | `33/474` | `0.613699` |
| V9 conservative block | `0.401493` | `0.936709` | `315/1364` | `30/474` | `0.614086` |

显著性：

| 对比 | CER bootstrap p(candidate better) | RR McNemar p |
| --- | ---: | ---: |
| V9 vs V5 Full A | `0.908` | `0.25` |

解释：V9 多拦截了 `3` 条正样本和 `3` 条负样本。RR 小幅上升，但 CER 退化；且 RR 提升不显著，不能称为稳定优于 V5。

### 5.2 Locked-B Stress

| 配置 | CER | RR | 正样本误拒 | 负样本误接受 | 近似质量分 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V5 post-block | `0.741628` | `0.874444` | `466/900` | `113/900` | `0.453127` |
| V9 conservative block | `0.741628` | `0.887778` | `466/900` | `101/900` | `0.458460` |

显著性：

| 对比 | CER bootstrap p(candidate better) | RR McNemar p |
| --- | ---: | ---: |
| V9 vs V5 locked-B | `1.0` | `0.00048828125` |

解释：V9 在 locked-B stress 上额外拦截 `12` 条负样本，没有额外拦截正样本，因此 RR 显著提升。但这只是本地合成 stress，不能覆盖真实隐藏 B 的合法长命令分布。

## 6. 分布观察

Full A accepted 样本：

| Split | accepted | slot complete | blacklist | long text risk | chatty risk | reject risk p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正样本 | `1052` | `606` (`57.60%`) | `14` | `4` | `6` | `0.10` |
| 负样本 | `33` | `20` (`60.61%`) | `1` | `1` | `3` | `0.43` |

Locked-B accepted 样本：

| Split | accepted | slot complete | blacklist | long text risk | chatty risk | reject risk p90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 正样本 | `434` | `301` (`69.35%`) | `0` | `0` | `1` | `0.10` |
| 负样本 | `113` | `78` (`69.03%`) | `9` | `3` | `24` | `0.61` |

关键判断：slot 完整度本身不能区分正负样本，因为负样本干扰文本也会含有“音乐、播放、空调、关闭”等合法槽位。更有用的是 `chatty_text_risk`、`blacklist_hits`、低 segment evidence 与长文本残缺槽位的组合。

## 7. 决策

当前不推荐把 V9 替换为最终默认策略：

- Full A CER 从 `0.396131` 退化到 `0.401493`。
- Full A RR 提升不显著，McNemar p=`0.25`。
- V9 主要收益来自拦截干扰人长文本，但 hidden B 可能存在合法开放式生活查询和长命令，当前规则仍有误伤风险。
- 当前最终提交阶段更看重固定、可复核、低漂移；V5 已经完成 locked-B、效率和提交脚本验证。

保留 V9 的方式：

```text
V5 post-block: keep final default
V9 slot confidence: offline research only
```

## 8. 后续建议

若比赛后或拿到新的独立验证集继续做 V9，建议只推进以下方向：

1. 不再直接用长度阈值扩大拒识范围，改为学习型 router 的一个特征源。
2. 对开放式生活查询单独建白名单槽位，避免“告诉我/帮我/推荐”等合法长文本被误清空。
3. 仅在 V5 灰区附近触发 slot block，而不是覆盖所有 accepted 样本。
4. 若 ASR 后续能输出 N-best/token confidence，再使用 `src/asr_rescore.py` 做候选重排，而不是直接清空。
5. 所有新规则必须同时报告 Full A、locked stress、独立 stress 和真实测试 dry-run 的 CER/RR/RTF。

## 9. 产物 SHA256

| 文件 | SHA256 |
| --- | --- |
| `outputs/v9_slot_full_a_summary.json` | `A0141CFF5655AF3A5DF2AF92C57346C18D245289761986AF7E8E18823670F4C5` |
| `outputs/v9_slot_locked_b_summary.json` | `D168CA9C2CED89B649EC0D3720CDD52BFECAAA31CCD9EA0D918B0951091E6D44` |
| `outputs/paired_significance_v9_slot_vs_v5_full_a.json` | `60DB3A8A300141C749A7C003E5CBF5FE3CA7F8A54CFD793E6C773AE3DBDC3D30` |
| `outputs/paired_significance_v9_slot_vs_v5_locked_b.json` | `4AED73A8CF987D1989BFAB927F3C66F27C45D3BC3AF9B0F35FD5AD37738335B0` |
