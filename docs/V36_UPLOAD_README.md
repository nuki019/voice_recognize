# XH-202615 V36 上传包说明

## 1. 文件组成

将以下四个 ZIP 解压到同一个目录，目录结构会自动合并：

1. `01_code_results.zip`：推理脚本、必要源码、配置、FireRedASR2S 代码、测试结果和运行说明；
2. `02_model_v5.zip`：SenseVoiceSmall、FSMN-VAD、CAM++；
3. `03_model_firered.zip`：FireRedASR2-AED 权重及配置；
4. `04_model_qwen35.zip`：Qwen3.5-2B 权重及 tokenizer。

网页要求的 JSON 文件也在上传目录根部单独提供：

- `testA_result_v36.json`
- `testA_runtime_v36.json`
- `testA_metrics_v36.json`

## 2. 推理策略

1. V5 使用唤醒音频和待识别音频做目标说话人判断并生成 SenseVoice 文本；
2. V5 拒识的样本保持空输出，不调用后续选择器；
3. 仅对 V5 已接受样本运行 FireRedASR2-AED；
4. 当 V5 与 FireRed 文本不同时，Qwen3.5-2B 只看到两条匿名候选，并按“智能家居待执行指令”语义选择；
5. Qwen 异常或输出不合法时回退 FireRed；FireRed 异常时回退 V5；候选整体不可用时保持 V5 结果。

推理脚本不会读取 `识别文本`，不会根据目录名、文件名前缀或清单来源推断正负类，也不会读取 `configs/commands_from_dev.txt`。

## 3. 环境

- Python 3.10（本机实测为 3.10.20）；
- CUDA GPU；赛方预计为 NVIDIA L20 46GB；
- 本地验证环境为 NVIDIA GeForce RTX 5070 Ti Laptop GPU 12GB；
- 实测依赖版本见 `requirements-upload.txt`。

模型和推理均强制离线加载。

## 4. 一键运行

```powershell
.\run_upload_v36.ps1 `
  -DataRoot <测试集根目录> `
  -InputJsonl <测试集JSONL> `
  -Output results\test_result_v36.json `
  -RuntimeReport results\test_runtime_v36.json
```

快速检查可加 `-Limit 2`，并使用一个新的 `-WorkDir`。同一个工作目录支持复用已完成的 V5、FireRed 和 Qwen 阶段；若输入或模型路径变化，应改用新的工作目录。

输出 JSON 严格为：

```json
{
  "result": {
    "results": [{"id": "样本ID", "content": "识别结果或空字符串"}],
    "final_cer": "",
    "duration": "总推理秒数"
  }
}
```

`duration` 为 batch size=1 下 V5、按需 FireRed 和 Qwen 推理耗时之和；模型加载耗时在独立 runtime JSON 中另列。

## 5. Dataset A 历史成绩与耗时

冻结的 V36 Qwen3.5-2B 历史 A 评估：

- CER：`3583/9512 = 0.3766820858`
- RR：`441/474 = 0.9303797468`
- 等权质量：`0.7768488305`
- V5 历史对照：CER `0.3940285955`，RR `0.9303797468`

历史 batch=1 分量耗时：

- V5 正样本：`389.810097 s`
- V5 负样本：`116.144552 s`
- FireRed 全 A：`750.985463 s`
- Qwen3.5-2B 424 次选择：`173.809000 s`
- 分量求和：`1430.749112 s`

注意：该耗时是三个历史实测分量的求和，不是同一进程的完整复跑；实测机器也不是 L20。`testA_runtime_v36.json` 已明确标注这一测量边界。

此外，历史 V36 A 文本继承了旧 V5 的 A 派生词典后处理，而本上传脚本为满足 B 推理隔离要求，明确不打包、不读取该词典。因此历史 A JSON 是已完成实验的证据，不应表述为这份清洁脚本的逐字复现结果；最终以赛方 B 复核为准。

## 6. 完整性检查

上传前在 PowerShell 中运行：

```powershell
Get-Content .\SHA256SUMS.txt
Get-FileHash -Algorithm SHA256 .\01_code_results.zip, .\02_model_v5.zip, .\03_model_firered.zip, .\04_model_qwen35.zip
```

详细文件大小、SHA256、源模型清单和保护文件哈希见 `UPLOAD_MANIFEST.json` 与压缩包内 `PACKAGE_CONTENTS.json`。
