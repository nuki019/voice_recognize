# XH-202615 V23 FAQ 合规与无泄漏盲测基座审计

本审计只完成 V23，不调整 CER/RR 阈值，不修改默认 SenseVoiceSmall + CAM++ + v5_post_block 链路。

## 验收结果

| 门禁 | 结果 |
| --- | --- |
| full_path_order_label_invariance | PASS |
| reference_input_output_id_sequence | PASS |
| blind_input_output_id_sequence | PASS |
| input_order_changed | PASS |
| blind_input_has_no_label | PASS |
| blind_paths_are_semantic_free | PASS |
| both_blind_manifests_mixed | PASS |
| id_mutation_content_invariant | PASS |
| mutated_output_id_passthrough | PASS |
| static_no_leakage | PASS |
| a_local_schema_present | PASS |
| b_strict_schema_clean | PASS |
| b_strict_validation_passed | PASS |
| wake_all_manifest_complete | PASS |
| wake_all_runtime_complete | PASS |
| production_asr_metadata_not_forwarded | PASS |
| batch_1_e2e_reported | PASS |
| offline_case_passed | PASS |
| default_unchanged | PASS |

## 路径、顺序与标签不变性

- reference rows: 1838
- blind rows: 1838
- content mismatch: 0
- blind semantic path hits: 0
- id mutation mismatch: 0

## A/B JSON 口径

- A local output fields: {'id': 1838, 'content': 1838, 'label': 1838, 'cer': 1838}
- B strict-final forbidden fields: 0
- B strict validation: True
- A local CER: 0.3927670311185871
- A local RR: 0.9282700421940928

## 确定性修复

- 首轮全量审计发现 47 条 content mismatch；47 条均来自 raw ASR，speaker score 与 segment score 完全一致。
- 仅在进程启动时固定 seed 仍不足；改为每次 ASR 调用前重置 RNG 后，47 条难例反序 probe 和最终 1838 条全量对照均为 0 mismatch。
- 该修复不修改模型权重、词典、CER/RR 阈值或拒识规则。

## wake_all 与 batch=1

- wake missing rows: 0
- wake conditioned rows: 1838
- reference e2e duration: 430.119326 s
- reference e2e RTF: 0.0807564746759222
- blind e2e duration: 641.9856514999992 s
- blind e2e RTF: 0.12053515123304456
- 两次输出完全一致但 RTF 有明显波动；V23 保守记录 blind strict-final 的较慢值，不据此调模型。
- process tree RSS max: 4449.8046875 MB
- global GPU memory used max: 3134.0 MB
- process GPU memory max: None MB (Windows WDDM may report unavailable)
- CUDA allocated peak: 1024.51513671875 MB
- CUDA reserved peak: 1098.0 MB

## 结论

V23 通过。
