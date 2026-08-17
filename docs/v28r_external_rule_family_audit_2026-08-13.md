# XH-202615 V28r 外部规则族补充审计

## 审计范围

本说明只解释 `D:/XH-202615_V28r_external_rule_family` 已封存产物的完整性与确定性字段，不重新读取音频模型，不访问 Dataset A，不改变 V28r 的门禁结论。

- 协议：`XH-202615-V28r-external-rule-family-v1`
- Git commit：`52ea9c09a8a2924bdff81712427bf01df4642a9b`
- test raw：`12460` 行，SHA256 `A3FB068D2A70C50F60DCE24A9B2D185A59DD6C1FF58AFD7416F54EDE97B80B12`
- dev raw：`12514` 行，SHA256 `8BE8738BCAA875205F5A50C01E4B3E067F1085DDD1585DABD9C86F15FC68FEE8`
- Dataset A accessed：`false`
- `src.infer` imported：`false`
- 正式提交链路 modified：`false`

## Test 结论

开发集锁定的规则为 `top2_mean`，参数保持不变：

```text
threshold = 3.2099435650999997
raw_floor = 0.34
length_coefficient = 0.05
```

封存 test 的主要结果：

| 指标 | 结果 | 门槛 | 结论 |
| --- | ---: | ---: | --- |
| target-only recall | 0.890625 | >= 0.97 | 失败 |
| complex target-present recall | 0.634375 | >= 0.90 | 失败 |
| target identity accuracy | 0.974219 | >= 0.95 | 通过 |
| false accept | 1 / 640 | 记录 | 通过 |
| CP 单侧 95% 上界 | 0.007391 | <= 0.01 | 通过 |

因此最终状态固定为：

```text
V28R_RULE_FAMILY_NO_GO_WITH_COMPLETE_EVIDENCE
```

该结论已经由两个独立质量门失败决定，V28r 不进入 Dataset A shadow，正式默认仍为：

```powershell
.\run_final.ps1 -Profile v5_post_block
```

## 确定性字段解释

原始 `external_test_gate_receipt.json` 中的 `deterministic_repeat_exact=false` 是评估器重放元数据差异，不是 test raw 或逐条 presence 输出发生漂移：

- 首次选定规则评估使用的 bootstrap seed 为 `20260915`；
- 重复检查使用的 seed 为 `20260815`；
- 规则索引不同导致 bootstrap CI 随机样本不同，因而完整 `metrics` JSON 不相等；
- 两次评估均只读取已封存 raw，没有再次调用 CAM++。

对同一封存 raw 使用相同 seed `20260915` 做离线重放后：

- 逐条 rows 完全一致；
- metrics 完全一致；
- 1920 条 case 的 presence 决策完全一致；
- 选定规则的 presence 数为 `895`，指标仍为 target-only `0.890625`、complex `0.634375`、FPR `0.0015625`、CP 上界 `0.0073906434`。

这项审计只能说明 raw replay 的同种子确定性，不能把 V28r 的质量门失败改写为通过，也不应覆盖原始 gate receipt。若未来继续使用该执行器，应在新协议中修正重复检查的 seed 记录逻辑，并生成新的 receipt；本轮历史证据保持不变。

## 完整性检查

- `python -m compileall -q src`：通过。
- `git diff --check`：通过。
- raw JSONL 未发现 `label`、`reference`、`split`、`cer`、`pos`、`neg` 等评估字段。
- dev/test speaker、speech file、noise pool、RIR 均隔离；noise 最大复用次数为 `2`。
- source manifest 的数据集路径交集为 `0`；发现 3 对跨数据集同字节文件（dev 的 MUSAN 与 test 的 RIRS），但没有发生 dev/test MUSAN 池复用，也没有在同一输入角色中跨 split 复用。
- test raw 只执行一次；后续仅进行了规则 replay。
- 受保护文件 SHA256 保持不变：
  - `src/infer.py`：`09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B`
  - `run_final.ps1`：`1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F`
  - `configs/speaker_aware_v5_post_block.yaml`：`D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B`
