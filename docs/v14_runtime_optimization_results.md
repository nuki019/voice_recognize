# V14 Runtime Guard 与提交效率合规补充

本文档记录当前效率方向中已经落地的低风险工程项。它不是新的识别策略，不修改 `run_final.ps1` 默认 profile，也不改变有 GPU 时的 V5 post-block 推理路径。

## 结论

- 默认提交仍是 `run_final.ps1 -Profile v5_post_block`。
- 当前本机 CUDA 诊断结论：项目 conda 环境
  `C:\Users\wfy\.conda\envs\voice-recognize\python.exe` 使用
  `torch 2.11.0+cu128`，`torch.cuda.is_available() = true`，可见 1 张
  NVIDIA Laptop GPU；系统 Anaconda Python 则是 `torch 2.10.0+cpu`，
  不能用于 CUDA 模型测试。
- 当前新增的是入口级 runtime device guard：当请求 `cuda` 但运行环境没有可用 CUDA 时，自动回退到 `cpu`，避免提交脚本在无 GPU smoke 或异常环境中直接崩溃。
- 在官方预计 L20 GPU 环境中，如果 CUDA 可用，`effective_device` 仍为请求的 `cuda`，因此不改变 CER/RR 决策路径。
- runtime report 与 package manifest 会记录 `requested_device`、`effective_device`、`cuda_available`、`cuda_device_count`、`fallback_applied`、`fallback_reason`，便于复核推理环境。
- runtime report 还会记录阶段耗时：`audio_duration_probe`、`speaker_score`、`audio_quality`、`segment_evidence`、`enhancer`、`asr`、`post_asr_processing`。这些字段只用于效率审计，不参与决策。

## 新增文件与改动

```text
src/runtime_guard.py
src/cuda_diagnostics.py
src/infer.py
src/package_submission.py
src/final_readiness_audit.py
run_cuda_check.ps1
```

关键行为：

1. `src.runtime_guard.resolve_runtime_device()` 在推理入口解析设备。
2. 若用户请求非 CUDA 设备，保持原样。
3. 若请求 CUDA 且 `torch.cuda.is_available()` 为真，保持原样。
4. 若请求 CUDA 但 CUDA 不可用、CUDA 探测失败、或请求了不存在的 CUDA index，则回退 `cpu`。
5. `VOICE_RECOGNIZE_FORCE_CPU_FALLBACK=1` 只用于 no-model smoke，不应在正式 GPU 提交中设置。
6. `stage_seconds/stage_percent_of_duration/stage_average_s` 仅写入 runtime report 和 package manifest 摘要，不写入正式提交 JSON。
7. `run_cuda_check.ps1` 固定优先使用项目 conda Python，避免裸 `python` 落到 CPU-only Torch 后误判 CUDA 故障。

## 验收边界

本项属于工程稳健性优化，不是加速项：

- 不启用 FP16。
- 不启用 ONNX/TensorRT。
- 不跳过 segment evidence。
- 不修改 V5 post-block 阈值。
- 不把任何 A 集标签字段作为推理特征。
- 不根据阶段耗时动态改变 profile、阈值或输出文本。

后续若继续做数值型效率优化，仍必须满足：

```text
CER/RR 漂移 < 0.002
Full A + locked stress 复跑通过
runtime report 与 package manifest 正常生成
```

## 推荐 smoke

GPU 环境诊断：

```powershell
.\run_cuda_check.ps1 -MatmulSmoke
```

期望：

- `verdict = "cuda_ready"`。
- `torch.cuda_available = true`。
- `torch.version_cuda` 非空。
- `python_executable` 指向 `voice-recognize` conda 环境。
- `matmul_smoke.ok = true`。

no-model CPU fallback smoke：

```powershell
$env:VOICE_RECOGNIZE_FORCE_CPU_FALLBACK = "1"
python -m src.infer `
  --data-root datasetA `
  --input-jsonl datasetA\neg.jsonl `
  --output outputs\v14_cpu_fallback_smoke_submission.json `
  --runtime-report outputs\v14_cpu_fallback_smoke_runtime.json `
  --limit 1 `
  --asr-backend empty `
  --speaker-backend none `
  --device cuda
Remove-Item Env:\VOICE_RECOGNIZE_FORCE_CPU_FALLBACK
```

期望：

- 输出 JSON 符合提交结构。
- runtime report 中 `requested_device="cuda"`。
- runtime report 中 `effective_device="cpu"`。
- runtime report 中 `fallback_applied=true`。
- runtime report 中包含 `stage_seconds`、`stage_percent_of_duration`、`stage_average_s`。
- 该 smoke 不加载模型，不代表真实 CER/RR。
