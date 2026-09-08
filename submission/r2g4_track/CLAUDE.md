# r2g4_track

[Root Directory](../../CLAUDE.md) > [submission](../) > **r2g4_track**

## Change Log (Changelog)

- 2026-08-28T14:30:00+08:00：活迭代改为 `20260828_firered_no_maxdomain`：关领域抢句、打开轨 FireRed 优先 + 灰区填空 + Raw challenger。新增 `runtime/text_postprocess.py`、`tests/test_runtime.py`、`compatibility/living_iteration_20260828_firered_no_maxdomain.json`。README 可能仍写旧 iteration `20260828_domain_gray_raw`——**以 `config/r2g4.json` 为准**。不改 `src/infer.py`。
- 2026-08-28：B 正式入口改为可迭代 R2G3（当日较早：曾默认打开领域选句）。
- 2026-08-27T12:20:00+08:00：精读 README、`run_test.py` 头部、`runtime/r2g4_runtime.py` 头部、`config/submission_r2g4.json`、选择/评估 receipt。未深入 `model/firered_code` vendor 树与权重。

## Module Responsibilities

测试集 B 的**隔离**离线运行时。不修改仓库正式 `src/infer.py` / `run_final.ps1`。目录名保留 `r2g4_track`；当前 B 默认 profile 为 **`r2g3_track_fixed`**（G3=0.45）加可开关的 `postprocess`。失败逐样本回退无 Dataset A 词典的 V5 clean。证据类：`A_ADAPTED_NOT_B_CLEAN`。

## Entry and Startup

```text
demo_run_test.sh          # 官方公告名
run_test.py               # load_model / infer_model + CLI
runtime/r2g4_runtime.py   # 单条唤醒/命令 → 字符串
runtime/text_postprocess.py  # junk / 领域分 / 轨优先 FireRed / Raw challenger
config/r2g4.json          # 活迭代（与 submission_r2g4.json 应对齐）
Dockerfile + build_image.ps1/sh + verify_package.ps1/sh
```

`sample` 只使用 `id`、`唤醒音频`、`唤醒文本`、`识别音频`。输出 envelope：`result.results[].id/content`，`final_cer` 为空字符串。

当前 `config/r2g4.json`：

- `iteration_id`: `20260828_firered_no_maxdomain`
- `threshold`: 0.45
- `postprocess.domain_select`: **false**
- `postprocess.prefer_track_firered`: true
- `postprocess.gray_fill`: true（灰区 `[0.42, 0.45)`，邻窗 ≤2）
- `postprocess.raw_challenger`: true（轨文本像 junk 且 Raw 领域分 ≥0.55）
- **未移植**：W2 双尺度唤醒 replay

## External Interfaces

- 官方：`load_model(model_path, device)`、`infer_model(model, device, sample)`；兼容 `CONFIG` / `load_config`。
- 环境变量：`DATA_ROOT`、`TEST_JSON`、`MODEL_PATH`、`DEVICE`、`OUTPUT`、可选 `CONFIG`。
- 离线：`HF_HUB_OFFLINE=1` 等；`network_allowed: false`；batch_size=1。
- 禁输入字段：label/cer/识别文本/split/pos/neg 等（`FORBIDDEN_INPUT_FIELDS`）。

## Key Dependencies and Configuration

Staged 模型子目录（权重通常不在 Git）：`campp`、`eres2netv2`、`sensevoice`、`paraformer`、`firered_code` / `firered_model`、`clearvoice_runtime`。ASR 含 SenseVoice、Paraformer、FireRed AED。分离器 `clearvoice_runtime`。回退 `v5_clean`。

| receipt | 含义 |
| --- | --- |
| `compatibility/r2g3_selection_receipt.json` | 裸 R2G3 A：CER 0.3116、RR 0.9367、Q≈0.813；未完成 online 全 A |
| `compatibility/living_iteration_20260828.json` | 旧迭代 `domain_gray_raw`；缓存 challenger Q 0.8498 |
| `compatibility/living_iteration_20260828_firered_no_maxdomain.json` | **当前**迭代；缓存回放 CER 0.2034 / RR 0.9072 / Q 0.8519（含 W2） |
| `compatibility/r2g3_online_shadow_status.json` | 在线 GPU shadow **NO_GO_INCOMPLETE**（15/1838）；文件内有一处多余逗号，扫描时见过，未改源码 |
| `compatibility/r2g3_gpu_smoke_receipt.json` / `package_verification_receipt.json` | 打包/烟测，不是 B 榜 |

仓库内 `xh202615_current_best_result_json_2026-08-25/R2G4_track_fixed_evaluation_receipt.json` 是 **R2G4** A 诊断（CER 0.2653、RR 0.8987），不是提交默认。

## Data Models

官方结果行：`{id, content}`。sidecar runtime：batch=1、P50/P95、峰值 RSS/VRAM、超时与降级计数。`--sample-timeout-seconds` 为 daemon watchdog（无法强杀 native CUDA）。

在线文本规则只依赖预测自身 + 固定领域先验（设备/动作词表在 `text_postprocess.py`），不用 A 词典。

## Testing and Quality

`python -m unittest submission/r2g4_track/test_run_test.py`；`tests/test_runtime.py` 测纯函数选句。`--smoke` 用 stub，不代表模型成绩。

## Frequently Asked Questions (FAQ)

**为何叫 r2g4 却跑 r2g3？** 提交路径已登记为 r2g4_track；质量选择冻结的是 R2G3_track_fixed。R2G4 有更好的 A CER，但 RR 低于 0.90。

**能否替代 `v5_post_block`？** 测试集 B 走本目录。仓库脚本默认仍是 V5，用作一键回退。改提交行为只动 `config/r2g4.json` 的 `postprocess` / `iteration_id`。

**缓存 Q 0.85 是不是线上成绩？** 不是。那是含 W2 的缓存回放；runtime 无 W2，线上 CER 可能略差。在线全 A GPU 未跑完。

## Related File List

`README.md`、`run_test.py`、`runtime/r2g4_runtime.py`、`runtime/text_postprocess.py`、`config/r2g4.json`、`config/submission_r2g4.json`、`compatibility/living_iteration_20260828_firered_no_maxdomain.json`、`compatibility/r2g3_selection_receipt.json`、`Dockerfile`、`demo_run_test.sh`、`tests/test_runtime.py`。`model/**` 以路径记录为主，本轮未精读 vendor 实现。
