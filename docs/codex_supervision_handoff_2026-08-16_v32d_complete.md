# XH-202615 监管交接：V32d 全模型 Dataset A shadow 完成

日期：2026-08-16  
工作区：`C:\Users\wfy\Desktop\voice_recognize`  
Git 分支：`v23-faq-compliance-audit`  
Git HEAD：`52ea9c09a8a2924bdff81712427bf01df4642a9b`  
当前裁决：`V32D_ALL_MODELS_NO_GO_KEEP_V5`

## 1. 停止点

用户已明确要求：V32d 完成后停止，不启动 LLM selector。

- V5、FireRed 原音频和四个 V32 checkpoint 已在全部 1838 条 Dataset A 上完成固定候选比较。
- prediction seal 已在标签解封前生成；evaluation receipt 记录 `dataset_a_label_joins=1`。
- 当前无 `v32d_all_models_a_shadow` Python 进程，无 `WRITER.lock`。
- 未下载 Qwen2.5 或其他 LLM，未创建 LLM selector 协议、训练、推理或指标。
- 正式默认仍为 `run_final.ps1 -Profile v5_post_block`。

## 2. 本轮固定候选和结果

正样本 1364 条、参考字符 9512；负样本 474 条。`quality_equal=0.5*(1-CER)+0.5*RR`。

| 候选 | CER | 错误字符 | RR | 负样本误接受 | 等权质量 | 裁决 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| V5 | 0.394029 | 3748 | 0.930380 | 33 | **0.768176** | 保留正式默认 |
| FireRed 原音频 direct | **0.303511** | **2887** | 0.002110 | 473 | 0.349299 | No-Go：RR 崩溃 |
| V32-v1 best direct | 0.312237 | 2970 | 0.002110 | 473 | 0.344936 | No-Go：RR 崩溃 |
| V32-v1 best presence>=0.5 | 0.313604 | 2983 | 0.002110 | 473 | 0.344253 | No-Go：门没有拒掉负样本 |
| V32b epoch20 direct | 0.516190 | 4910 | 0.122363 | 416 | 0.303086 | No-Go：CER/RR 均差 |
| V32b epoch20 presence>=0.5 | 0.700484 | 6663 | 0.400844 | 284 | 0.350180 | No-Go：大量误拒且 RR 不足 |
| V32c epoch07 direct | 0.456581 | 4343 | 0.124473 | 415 | 0.333946 | No-Go：CER/RR 均差 |
| V32c epoch07 presence>=0.5 | 0.830109 | 7896 | 0.620253 | 180 | 0.395072 | No-Go：大量误拒 |
| V32c epoch08 direct | 0.546152 | 5195 | 0.168776 | 394 | 0.311312 | No-Go：CER/RR 均差 |
| V32c epoch08 presence>=0.5 | 0.846825 | 8055 | 0.607595 | 186 | 0.380385 | No-Go：大量误拒 |

2000 次 cluster bootstrap 中，所有候选相对 V5 的等权质量差 95% CI 均完全小于 0；`best_equal_quality_candidate=v5`。完整区间见 evaluation receipt 和 `experiment_matrix.csv`。

## 3. 结果解释

1. FireRed 的文本识别能力仍最强：相对 V5 少 861 个错误字符，CER 绝对下降 0.0905；但它本身不承担可靠的目标人在场判断，直接输出会误接受 473/474 个负样本。
2. V32-v1 分离后 CER 为 0.3122，比原音频 FireRed 多 83 个错误字符。因此分离没有兑现文本增益，只保留了接近 FireRed 的识别能力。
3. V32b/V32c 虽在外部混合 dev 学到一定分离/音色归属能力，但在真实 Dataset A 音频上出现明显域外失真；容量恢复 checkpoint 不能取代 V5，也不适合作为无条件并行专家。
4. 固定 `presence_probability>=0.5` 不是有效的竞赛拒识门。V32-v1 对 473 个负样本仍输出；V32c 虽拒掉更多负样本，却同时清空大量正样本，CER 高达 0.83-0.85。
5. 因此当前最有价值的互补仍是“V5 的拒识能力 + FireRed 的文本能力”，而不是把这些 V32 checkpoint 全量串入正式推理。

## 4. 外部 V32c 证据

V32c 完整外部开发此前已冻结为 `V32C_BSRNN_TSE_EXTERNAL_DEV_NO_GO`：

- 3600 train，99 speakers；3600 speaker-disjoint dev，60 speakers；
- overlap SI-SDRi `+2.5847800247 dB`；
- target attribution accuracy `0.8391666667`；
- negative attenuation `51.4961 dB`；
- presence recall@0.5 `0.8358333`，FPR@0.5 `0.105`；
- batch=8 峰值显存约 2.40GB；
- receipt：`D:\XH-202615_V32_bsrnn_tse\full_external_train_v32c\V32C_BSRNN_TSE_FULL_EXTERNAL_DEV_RECEIPT.json`。

外部 No-Go 与 A shadow 一致：模型能学到部分“谁在说话/衰减非目标”机制，但归属和 presence 可靠性不足，分离失真最终损害 ASR。

## 5. 协议与一级证据

- 协议：`configs/v32d_all_models_a_shadow_protocol.json`
  - SHA256 `07A13DEE07D7ABC925E6DDD35B8F60E8874F16F6FF2EDE36531F23040C0C6CE4`
- runner：`src/v32d_all_models_a_shadow.py`
  - SHA256 `1ED42C403C8E49F565E88C6B798FB5259E191D58D583386AE6EBD218CBF03407`
- prepare receipt：`D:\XH-202615_V32_bsrnn_tse\a_shadow_all_models_v1\V32D_A_PREPARE_RECEIPT.json`
  - SHA256 `0ABA526D96B7E0B9134E6FF169A7209CA1CC9F182817DBA53EFF70F894CEE306`
- prediction seal receipt：`D:\XH-202615_V32_bsrnn_tse\a_shadow_all_models_v1\V32D_A_PREDICTION_SEAL_RECEIPT.json`
  - SHA256 `F1BFA039E0BAC0CC4E64F305D5F4F7D7BE870F5AF326E4D8C61BD48FC2F43272`
- sealed predictions：`D:\XH-202615_V32_bsrnn_tse\a_shadow_all_models_v1\v32d_all_models_predictions_sealed.jsonl`
  - SHA256 `196F5B32EBF2405C248FA79CE3981A7374710858ACBDD94E2A5012D70B404A46`
- evaluation receipt：`D:\XH-202615_V32_bsrnn_tse\a_shadow_all_models_v1\V32D_A_EVALUATION_RECEIPT.json`
  - SHA256 `79134E9AB1C414DF63E7715F5D582610996B928CFDC73EA7FF39958624A2623E`
- evaluation rows：`D:\XH-202615_V32_bsrnn_tse\a_shadow_all_models_v1\v32d_a_evaluation_rows.csv`
  - SHA256 `9EE2A3BAA48FED280A43460AB5D57390B40F3E897E089772BDB24392A37D8618`
- 汇总矩阵：`outputs/v32d_all_models_a_shadow/experiment_matrix.csv`

四个 checkpoint 及 SHA256 已冻结在协议中：V32-v1 best、V32b epoch20、V32c epoch07、V32c epoch08。

## 6. OOM 恢复与可复现说明

长音频使大模型 batch=8 发生过 CUDA OOM。随后只做了工程容错修改，没有改变候选、阈值、音频或标签：

- 普通大模型批次使用 batch=8；
- 下一条时长大于 6 秒时 batch=2，大于 8 秒时 batch=1；
- 每批落盘后显式释放 GPU 张量；
- 对应 append-only amendment 均位于 A shadow 根目录。

prepare receipt 中 runner SHA256 为修改前的 `7677FDD8...`，seal/evaluation 使用修改后的 `1ED42C40...`。这是已记录的 OOM 容错差异，不是候选后验调整。

## 7. 验证与保护状态

当前定向测试：

```text
python -m unittest -v tests.test_v32d_all_models_a_shadow
Ran 4 tests ... OK
```

直接调用 `python -m pytest` 会得到 `No module named pytest`，这是环境缺少 pytest，不是用例失败。

保护文件哈希与历史冻结值一致：

| 文件 | SHA256 |
| --- | --- |
| `src/infer.py` | `09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B` |
| `run_final.ps1` | `1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F` |
| `configs/speaker_aware_v5_post_block.yaml` | `D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B` |

工作区原本已有大量未提交 V25-V32 文件；不得 reset、checkout 或删除。

## 8. 必须保留的限制与后续恢复点

1. 这是 Dataset A 开发 shadow，不是 Dataset B 泛化结果。
2. bootstrap 使用 `outputs/v25a/evaluation/cluster_assignments.jsonl`：1838 行、1773 簇、1737 个单例簇，单例簇占 97.97%。因此只能称 cluster-assignment bootstrap，不能声称是真实 speaker-cluster bootstrap。
3. 本轮未测各候选完整官方 batch=1 的 RTF、P50/P95、峰值 VRAM、峰值 RSS；No-Go 已由质量门触发，不能把研究 batch=8 当效率证据。
4. `src/v32d_all_models_a_shadow.py` 的 bootstrap 会在每次重采样时重新算字符编辑距离，seal 后统计耗时约 22 分钟。若未来写 successor，应先预计算逐行 V5/候选错误数，再对固定数组做相同随机种子的重采样；不得改写本轮 receipt。
5. 若未来恢复 LLM selector，只能新建独立 append-only 协议；先在外部数据冻结模型清单、prompt/selector 和触发规则，再封存有限 A 候选。禁止把 A 参考文本、CER、pos/neg、人工试听标注或 oracle winner 送入在线 selector。
6. 资源候选审计仅确认本机为 RTX 5070 Ti Laptop 12GB、`transformers/accelerate` 可用、`bitsandbytes/llama_cpp` 未安装；未下载、未运行、未选择任何 LLM。赛方 L20 46GB 的完整链路 batch=1 效率仍需将来实测。

本交接写完后应保持停止状态；不要自动启动下载、训练、推理或 LLM 实验。
