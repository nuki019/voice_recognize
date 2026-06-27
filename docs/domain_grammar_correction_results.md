# XH-202615 领域语法纠错消融结果与下一步计划

本文档记录阶段 3 的领域语法纠错实现、离线消融结果、风险回滚和后续上线计划。结论先行：**领域语法纠错可以作为 V4 决策后文本归一模块，当前不建议作为拒识前低分救援或负样本接受信号。**

## 1. 背景与目标

V4 online full A 已经达到：

| 指标 | V4 online |
| --- | ---: |
| 正样本 CER | `0.390980` |
| 负样本 RR | `0.898734` |
| 正样本误拒 | `295/1364` |
| 负样本误接受 | `48/474` |

V4.1 ERes2NetV2 融合没有显著优于 V4 默认链路，因此阶段 3 转向低风险的领域语法纠错。目标不是使用完整 dev 标签词典做整句最近邻替换，而是把 ASR 中稳定出现的局部实体错误做保守归一，例如：

```text
公单 -> 烘干
上来 -> 纱帘
颜节 -> 烟机
室温 -> 色温
```

该阶段遵守三条约束：

- 不把 `label`、`cer`、`ref_chars` 或人工修正文本作为推理特征。
- 不把 `configs/commands_from_dev.txt` 作为隐藏集强依赖。
- 纠错只允许降低已接受文本 CER，不能新增负样本误接受。

## 2. 实现内容

新增配置：

```text
configs/domain_entities.yaml
```

配置拆分为：

- `devices`：空调、灯、窗帘、洗衣机、烟机、烤箱等设备实体。
- `actions`：打开、关闭、暂停、继续、播放、调到、查询等动作实体。
- `units`：度、百分之、分钟、模式、风量、亮度、色温等单位实体。
- `scenes`：制冷、制热、除湿、送风、无风感、智清洁等场景实体。
- `media`：歌、音乐、儿歌、故事、专辑、周杰伦、权志龙等媒体实体。
- `life`：菜谱、天气、医院、儿童、皮肤、便秘等生活查询实体。
- `corrections`：局部近音/错字替换表。
- `blacklist`：闲聊或无意义短文本黑名单。

扩展模块：

```text
src/domain_grammar.py
```

新增能力：

- `load_domain_entities()`：从 YAML 加载领域实体，失败时回退到代码内置实体表。
- `correct_domain_text()`：对 ASR 输出执行局部实体归一，并返回替换记录、黑名单命中和语法有效性。
- `_apply_correction()`：对补全类规则做防重复保护，例如 `干衣 -> 干衣机` 不会把 `干衣机` 改成 `干衣机机`。

新增评估脚本：

```text
src/evaluate_domain_correction.py
```

支持两种模式：

- `accepted_only`：保留 V4 原始拒识决策，只纠错已接受文本。
- `raw_asr_all`：对所有 raw ASR 文本做纠错，用来估计纠错表的上限和负样本风险。

## 3. 消融结果

输入文件固定为 V4 online full A 输出：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/pos_v4_online_full_errors.csv` | `1364` | `07DCF9B931A653E2355D641674ABFACB84C5157B9AD456BFE1BC9CF00AD119B0` |
| `outputs/neg_v4_online_full_errors.csv` | `474` | `5F5B21EFB56D0097A3E513A0B733003182687609E24574B7EB5BF7CAB6E3AE7D` |

### 3.1 V4 accepted-only 纠错

命令：

```powershell
python -m src.evaluate_domain_correction --pos-csv outputs\pos_v4_online_full_errors.csv --neg-csv outputs\neg_v4_online_full_errors.csv --output outputs\domain_grammar_v4_accepted_eval.csv --diff-output outputs\domain_grammar_v4_accepted_diff.csv --mode accepted_only
```

结果：

| 指标 | V4 baseline | V4 + grammar |
| --- | ---: | ---: |
| 正样本 CER | `0.3909798149705635` | `0.3894028595458368` |
| CER delta | - | `-0.0015769554247266893` |
| 负样本 RR | `0.8987341772151899` | `0.8987341772151899` |
| RR delta | - | `0.0` |
| 负样本误接受 | `48` | `48` |
| 正样本改动行数 | - | `9` |
| 负样本改动行数 | - | `0` |

输出文件：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/domain_grammar_v4_accepted_eval.csv` | `1` | `A8F3593D382026FDF699384753B3AAEF050AC6629D982FD354447E0F98089BE0` |
| `outputs/domain_grammar_v4_accepted_diff.csv` | `9` | `6D9C460EF78FEFF5AE8B1A423033E88D116CD3902A6A10F7C353ED63F8139E36` |

该结果满足上线前置底线：**不改变 V4 拒识决策时，CER 小幅下降，RR 不变，负样本没有任何文本改动。**

### 3.2 Raw ASR 全量纠错

命令：

```powershell
python -m src.evaluate_domain_correction --pos-csv outputs\pos_v4_online_full_errors.csv --neg-csv outputs\neg_v4_online_full_errors.csv --output outputs\domain_grammar_raw_asr_eval.csv --diff-output outputs\domain_grammar_raw_asr_diff.csv --mode raw_asr_all
```

结果：

| 指标 | raw ASR baseline | raw ASR + grammar |
| --- | ---: | ---: |
| 正样本 CER | `0.4190496215306981` | `0.4169470142977292` |
| CER delta | - | `-0.0021026072329689005` |
| 估算 RR | `0.620253164556962` | `0.620253164556962` |
| 负样本误接受 | `180` | `180` |
| 正样本改动行数 | - | `14` |
| 负样本改动行数 | - | `2` |

输出文件：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/domain_grammar_raw_asr_eval.csv` | `1` | `2AFBB1E59E3188764DB422ED4C80E6EBDEF4970EBFB565D53967CCD77C1DBAF3` |
| `outputs/domain_grammar_raw_asr_diff.csv` | `16` | `0CD663CCBCAD663BEE3C85DE6D913432B0F5682712664D6D9D902489808DD9B3` |

raw ASR 模式的正样本收益略大，但暴露了负样本风险：`室温 -> 色温` 会改动负样本中的“变温室温度...”类文本。因此该模式只能作为离线上限分析，不能进入默认在线链路。

### 3.3 `infer.py` 在线全 A 复核

已在 `src/infer.py` 接入显式开关：

```text
--domain-grammar-correction true|false
--domain-entity-file configs/domain_entities.yaml
--domain-grammar-stage after_decision
```

默认保持 `false`。开启后只在 `final.rejected=False` 之后修改 `final.content`，不重新计算 speaker score、domain score、V4 posterior 或接受/拒识决策。为避免 V4 校准特征被新 YAML 悄悄改变，`score_domain_command()` 默认仍使用原内置实体表；只有显式传入 `domain_entity_file` 的纠错路径会读取 `configs/domain_entities.yaml`。

正样本命令：

```powershell
conda run -n voice-recognize python -m src.infer --data-root datasetA --input-jsonl datasetA\pos.jsonl --output outputs\pos_v4_grammar_online_full.json --error-csv outputs\pos_v4_grammar_online_full_errors.csv --asr-backend funasr --asr-model iic/SenseVoiceSmall --speaker-backend funasr_campp --device cuda --vad-model fsmn-vad --merge-vad true --batch-size-s 60 --language zh --use-itn true --decision-policy calibrated_model --calibrated-model-config configs\speaker_aware_v4_calibrated.yaml --gray-zone-low 0.22 --gray-zone-high 0.38 --dynamic-gray-domain-threshold 0.30 --dynamic-high-domain-threshold 0.0 --dynamic-low-domain-threshold 0.65 --dynamic-allow-low-score-rescue true --dynamic-low-rescue-min-speaker-score 0.14 --dynamic-max-command-chars 60 --dynamic-min-unique-char-ratio 0.30 --command-lexicon-file configs\commands_from_dev.txt --lexicon-apply-stage after_decision --domain-grammar-correction true --domain-entity-file configs\domain_entities.yaml --with-label
```

负样本命令同上，仅把 `--input-jsonl`、`--output`、`--error-csv` 换为 `datasetA\neg.jsonl`、`outputs\neg_v4_grammar_online_full.json`、`outputs\neg_v4_grammar_online_full_errors.csv`，并移除 `--with-label`。

在线结果：

| 指标 | V4 online | V4 + after-decision grammar |
| --- | ---: | ---: |
| 正样本 CER | `0.390980` | `0.389403` |
| 正样本编辑数 | `3719/9512` | `3704/9512` |
| CER delta | - | `-0.001577` |
| 负样本 RR | `0.898734` | `0.898734` |
| 正样本误拒 | `295/1364` | `295/1364` |
| 负样本误接受 | `48/474` | `48/474` |
| 正样本 grammar 改动 | - | `9` |
| 负样本 grammar 改动 | - | `0` |
| 决策 discordance vs V4 | - | `0` |
| CER paired bootstrap p-value vs V4 | - | `0.000000` |

输出文件：

| 文件 | 行数 | SHA256 |
| --- | ---: | --- |
| `outputs/pos_v4_grammar_online_full_errors.csv` | `1364` | `D17BDDCF8AE3D72C5705C8C1E7B63280A6037B49D429D30A2BAD44AAF7AB3A81` |
| `outputs/neg_v4_grammar_online_full_errors.csv` | `474` | `9237AA6658F0750DC94AFC988ABEF004E627E2CBE3C910D1080B26DA62534E10` |
| `outputs/pos_v4_grammar_online_full.json` | - | `6E229BFC5CAC7BB2FAA0C8F053D8823705759DEF6183FFE123025A7D69164E2C` |
| `outputs/neg_v4_grammar_online_full.json` | - | `DDF0BB80EFFE746646FF4A8F40557B8D494B33A09C91C6F1DBCA7FD173212959` |

耗时：

| split | duration |
| --- | ---: |
| 正样本 | `382.137s` |
| 负样本 | `119.672s` |

轻量回归：

- `label_oracle + domain_grammar_correction=true` 没有触发任何 grammar 替换；与 grammar 关闭时的差异均来自既有 `postprocess_text`。
- `empty + domain_grammar_correction=true` 负样本 RR 为 `1.000000`。

## 4. 已回滚和防护的规则

本轮评估中发现并清理了三类高风险规则：

| 原规则 | 问题 | 处理 |
| --- | --- | --- |
| `权志龙 -> 全智能` | 会破坏合法媒体命令，如“播放权志龙的歌” | 从默认纠错表移除 |
| `新建空调 -> 新鲜空调` | A 集同时存在“新建空调”和“星香空调”口径，隐藏集不确定 | 从默认纠错表移除 |
| `星香空调 -> 新鲜空调` | 同上，实体名过于样本特化 | 从默认纠错表移除 |
| `干衣 -> 干衣机` | 会把“干衣机”重复扩成“干衣机机” | 保留规则，但新增补全防重复逻辑 |

保留 `室温 -> 色温` 的原因是它在 V4 accepted-only 模式下只修改正样本且收益明确；但它不能用于拒识前 raw ASR 放行，因为 raw ASR 模式中会改动负样本文本。

## 5. 当前结论

当前最稳妥的使用方式：

```text
V4 决策完成
  -> 如果 final.rejected=True，保持空输出
  -> 如果 final.rejected=False，对 final.content 做领域语法纠错
  -> 不重新计算接受/拒识
  -> 写入提交 JSON
```

不推荐的使用方式：

```text
raw ASR 文本
  -> grammar 纠错
  -> 用纠错后文本救援低 speaker score 样本
```

原因是 raw ASR 全量纠错已经出现负样本改动，虽然当前估算 RR 没变，但它会放大低分救援和宽松匹配的误接受风险。

因此，阶段 3 的工程判断为：

- **领域语法纠错已接入 `infer.py`，默认关闭；V4.2 可通过显式 `--domain-grammar-correction true` 作为 after-decision 文本归一候选。**
- **不能把领域语法纠错作为 V4.2 的新拒识特征，除非后续引入更严格的模板校验并通过负样本回归。**

## 6. 下一步计划

### Step 1：在线接入开关（已完成）

在 `src/infer.py` 新增可选参数：

```text
--domain-grammar-correction true|false
--domain-entity-file configs/domain_entities.yaml
--domain-grammar-stage after_decision
```

默认建议：

```text
domain_grammar_correction=false
domain_grammar_stage=after_decision
```

验收：

- `python -m compileall src` 通过。
- `accepted_only` 离线指标可复现。
- 开关关闭时输出与 V4 online 完全一致。

### Step 2：V4 + grammar 在线全 A 复核（已完成）

只有接入 `infer.py` 后才重跑全 A。目标：

| 指标 | 目标 |
| --- | ---: |
| 正样本 CER | `<= 0.389403` 附近 |
| 负样本 RR | `>= 0.898734` |
| 负样本误接受 | `<= 48/474` |
| grammar 改动负样本 | `0` |

如果在线结果与 accepted-only 离线不一致，优先检查 stage 是否被错误放到 before-decision。

### Step 3：规则表继续收敛

后续新增规则必须满足：

- 在 V4 accepted-only 下不修改负样本。
- 不替换人名、歌手名、品牌名等开放实体，除非有明确实体表和上下文约束。
- 补全类规则必须有防重复保护。
- 每次新增规则都输出 diff CSV，人工抽查改动样本。

### Step 4：进入 V5 soft segment gate / TSE

领域纠错的收益已经接近尾部，下一阶段更应该处理声学侧瓶颈：

```text
唤醒音频
  -> 目标说话人 enrollment
识别音频
  -> VAD/滑窗切片
  -> CAM++/ERes2NetV2 分段相似度
  -> soft segment gate 或 TSE 增强
  -> SenseVoice ASR
  -> V4 calibrated_model
  -> after-decision grammar
```

优先做 soft segment gate 的低风险版本：低相似片段衰减而不是硬删除，避免早期硬 segment gate 破坏语音连续性。

### Step 5：构造 SNR/重叠压力评测

新增压力评测脚本，覆盖赛题隐藏 B 条件：

- SNR：`-5/0/5dB`
- 重叠率：`0/25/50/75/100%`
- 最多 2 个说话人

V5 的验收不只看全 A，还必须看压力集：

- `0dB`、`50%` 重叠下 CER 不差于 V4。
- RR 不低于 V4。
- 触发率和耗时可控。
