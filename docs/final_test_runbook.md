# XH-202615 真实测试集提交 Runbook

本文档用于真实测试集到手后的固定执行流程。它不是调参计划，不改变 `run_final.ps1` 默认 profile，不允许临场修改 V5 post-block 阈值。

## 1. 执行原则

- 默认提交 profile 固定为 `v5_post_block`。
- V5 post-block 规则固定为 `text_len>=11 AND segment_mean_score<=0.28`。
- 不启用 V6/V6.1/V7/V8/V9/V10 研究模块。
- 不使用 `-WithLabel`，不使用 `-Limit`。
- 不根据真实测试输出临场调阈值、改词典或切换策略。
- 只有默认 V5 运行失败、strict validation 失败或提交脚本无法复核时，才使用回退 profile。
- 官方真实 B 集当前不在本地工作区；本 runbook 只规定拿到真实输入后的执行动作。

## 2. 准备变量

将下面两个路径替换成真实测试集路径。`$TestRoot` 是音频相对路径的根目录，`$TestJsonl` 是官方输入 jsonl。

```powershell
$TestRoot = "<TEST_ROOT>"
$TestJsonl = "<TEST_JSONL>"
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$OutDir = "outputs\final_$Stamp"
New-Item -ItemType Directory -Force $OutDir | Out-Null
```

如果需要固定 Python 解释器，后续命令可追加：

```powershell
-Python C:\Users\wfy\.conda\envs\voice-recognize\python.exe
```

默认脚本会优先使用 `voice-recognize` conda 环境；如果默认路径不存在，会回退到 PATH 上的 `python`。

## 3. 提交前静态检查

```powershell
.\run_preflight.ps1
```

必须看到：

```text
preflight ok: outputs\final_readiness_static_audit.json
```

该步骤会执行：

- `python -m compileall src`
- PowerShell 解析 `run_final.ps1`
- `python -m src.final_submission_schema_smoke`
- `python -m src.final_package_manifest_smoke`
- `python -m src.final_readiness_audit --output outputs\final_readiness_static_audit.json`

## 4. 默认 V5 生成提交 JSON

```powershell
.\run_final.ps1 `
  -DataRoot $TestRoot `
  -InputJsonl $TestJsonl `
  -Output "$OutDir\submission.json" `
  -RuntimeReport "$OutDir\submission_runtime.json" `
  -ValidateSubmission `
  -ValidationReport "$OutDir\submission_validation.json" `
  -PackageManifest "$OutDir\submission_manifest.json"
```

该命令会先推理，再 strict-final 校验，最后生成本地 manifest。不要追加 `-WithLabel` 或 `-Limit`。

## 5. 固定校验项

```powershell
$Validation = Get-Content "$OutDir\submission_validation.json" -Encoding UTF8 | ConvertFrom-Json
$Validation | Select-Object ok, strict_final, input_rows, submission_rows, forbidden_final_field_count, result_final_cer_empty
```

必须满足：

```text
ok == true
strict_final == true
input_rows == submission_rows
forbidden_final_field_count == 0
result_final_cer_empty == true
```

继续检查 manifest：

```powershell
$Manifest = Get-Content "$OutDir\submission_manifest.json" -Encoding UTF8 | ConvertFrom-Json
$Manifest.consistency
$Manifest.git | Select-Object branch, upstream, ahead, behind, dirty
```

必须满足：

```text
consistency.runtime_rows_match_validation == true
consistency.runtime_output_matches_submission == true
consistency.validation_input_matches_expected == true
consistency.runtime_input_matches_expected == true
consistency.validation_data_root_matches_expected == true
consistency.runtime_data_root_matches_expected == true
```

`git.dirty` 建议为 `false`。如果仅有未跟踪的本地输出文件，不应为此修改算法或重新调参；应记录当时 Git commit、manifest 和 SHA256。

## 6. 上传文件

比赛上传只上传赛题要求的提交文件和官方要求的模型/推理脚本材料。对于识别结果，上传：

```text
$OutDir\submission.json
```

本地保留以下证据，不作为默认上传项，除非官方要求：

- `$OutDir\submission_runtime.json`
- `$OutDir\submission_validation.json`
- `$OutDir\submission_manifest.json`
- `outputs\final_readiness_static_audit.json`

## 7. 回退命令

只有默认 V5 运行失败或 strict validation / package manifest 无法通过时，才执行回退。

### 7.1 回退 V4.2

```powershell
.\run_final.ps1 `
  -Profile v42_balanced `
  -DataRoot $TestRoot `
  -InputJsonl $TestJsonl `
  -Output "$OutDir\submission_v42.json" `
  -RuntimeReport "$OutDir\submission_v42_runtime.json" `
  -ValidateSubmission `
  -ValidationReport "$OutDir\submission_v42_validation.json" `
  -PackageManifest "$OutDir\submission_v42_manifest.json"
```

### 7.2 回退 V2

```powershell
.\run_final.ps1 `
  -Profile v2_safe `
  -DataRoot $TestRoot `
  -InputJsonl $TestJsonl `
  -Output "$OutDir\submission_v2.json" `
  -RuntimeReport "$OutDir\submission_v2_runtime.json" `
  -ValidateSubmission `
  -ValidationReport "$OutDir\submission_v2_validation.json" `
  -PackageManifest "$OutDir\submission_v2_manifest.json"
```

回退后仍必须检查 validation 和 manifest。不能基于“看起来像 A-like/B-like”人工选择 profile。

## 8. 禁止操作

- 禁止修改 `configs/speaker_aware_v5_post_block.yaml` 的锁定规则。
- 禁止修改 `run_final.ps1` 的默认 profile。
- 禁止把本地 `label`、`cer`、`ref_chars`、`识别文本` 写入最终 JSON。
- 禁止把完整 dev 标签词典作为真实测试集接受信号。
- 禁止在真实测试输出上搜索 `text_len`、`segment_mean_score` 或 speaker 阈值。
- 禁止因为 V6/V7/V8/V9 某个离线结果看起来更好而临场切入默认提交链路。

## 9. 失败处理

若默认命令失败，先按错误类型处理：

| 失败类型 | 处理方式 |
| --- | --- |
| Python 路径不存在 | 显式传入 `-Python <PYTHON_EXE>`，不改算法参数 |
| 音频路径找不到 | 检查 `$TestRoot` 与 `$TestJsonl` 是否匹配 |
| strict validation 失败 | 查看 `submission_validation.json`，只修提交格式或路径问题 |
| manifest consistency 失败 | 确认 runtime、validation、submission 是否来自同一次运行 |
| CUDA OOM 或模型加载失败 | 先重试同 profile；仍失败再按 V4.2、V2 顺序回退 |

任何失败处理都必须保留原始错误、命令、runtime report 和 validation report，避免无法复核。
