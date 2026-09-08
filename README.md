# XH-202615 抗干扰语音指令识别

赛题「复杂交互场景的抗干扰语音指令识别」。**两条入口不要混：**

| 角色 | 入口 | 说明 |
| --- | --- | --- |
| 初赛 Docker 提交包 | [`submission/r2g4_track/`](submission/r2g4_track/) | iteration `20260904_eff_asr_cascade`；评测走 `demo_run_test.sh` / `run_test.py` |
| 仓库正式回退 | `run_final.ps1 -Profile v5_post_block` | SenseVoice + CAM++ + 校准拒识；**不得静默替换** |

各探索方向的代码终点与 tag 见 **[迭代终点索引](docs/xh202615_era_endpoints_index.md)**。

## 初赛包活口径（A 诊断，不是 B）

```text
MossFormer2 双轨 -> CAM++/ERes G3=0.45 -> FireRed 优先 ASR（junk 再升 SV/PF）
-> 拼音空拒救援 + junk/latin 长清空；无 W2；失败回退无 A 词典的 V5 clean
```

| 口径 | CER | RR | FA | Q |
| --- | ---: | ---: | ---: | ---: |
| 冻结 V5 脚本 | 0.3940 | 0.9304 | 33 | — |
| **prelim `eff_asr_cascade`（A 缓存）** | **0.1911** | **0.9430** | **27** | **0.8760** |

本地一键重打：权重 `D:\XH-202615_submission_models_r2g3`；已交 tar  
`D:\XH-202615_UPLOAD_PACKAGES\20260904_effasrcascade_netdisk\魏凡轶.tar`。命令见终点索引。

## 赛题约束（摘要）

| 项目 | 约束 |
| --- | --- |
| 质量 | CER 40%，RR 40% |
| 效率 | 时间 10%，内存 10% |
| A 集 | 开发 / 调参 / 临时榜参考 |
| B 集 | 与 A 格式一致；无 pos/neg 先验 |
| 正样本误拒 | 整句删除计入 CER |
| 负样本 | 任意非空 = 误接受 |

## 快速开始

```powershell
conda env create -f environment.yml
conda activate voice-recognize
.\run_cuda_check.ps1 -MatmulSmoke
.\run_preflight.ps1
```

本机推荐 Python：`C:\Users\wfy\.conda\envs\voice-recognize\python.exe`。

### V5 回退推理

```powershell
.\run_final.ps1 `
  -Profile v5_post_block `
  -DataRoot <TEST_ROOT> `
  -InputJsonl <TEST_JSONL> `
  -Output outputs\submission.json `
  -RuntimeReport outputs\submission_runtime.json `
  -ValidateSubmission `
  -ValidationReport outputs\submission_validation.json `
  -PackageManifest outputs\submission_manifest.json
```

### 提交包 stub 烟测

```powershell
cd submission\r2g4_track
.\verify_package.ps1   # 需已 stage 的 model/ 或改验证策略；权重不在 git
bash demo_run_test.sh --smoke
```

## Git 时代标签

```text
era/v5-script-baseline
era/v25-external-holdout
era/v27-source-gates-exhausted
era/v41-enrollment-tracker
era/r2g3-multitrack-living
release/prelim-20260904-effasrcascade
```

`git fetch origin --tags` 后 `git switch --detach <tag>` 即可对齐对应方向代码终点。

## 历史口径（V5 脚本）

| Profile / 版本 | Positive CER | Negative RR | 备注 |
| --- | ---: | ---: | --- |
| Pre-V23 default | 0.394029 | 0.930380 | 历史默认提交与回退 |
| V23 deterministic | 0.392767 | 0.928270 | RNG/元数据隔离后口径 |

V27 远探索收束见 [V27 最终交接](docs/v27_final_handoff_summary_2026-08-12.md)；正式脚本仍保持 `v5_post_block`。

## 本地 A 集评估

使用 `datasetA\pos.jsonl` 与 `datasetA\neg_new.jsonl`（勿用旧 `neg.jsonl`）。示例：

```powershell
.\run_final.ps1 -Profile v5_post_block -DataRoot datasetA -InputJsonl datasetA\pos.jsonl `
  -Output outputs\pos_final.json -WithLabel -RuntimeReport outputs\pos_final_runtime.json
python -m src.evaluate --data-root datasetA --input-jsonl datasetA\pos.jsonl `
  --submission outputs\pos_final.json
```

## 代理与磁盘约定

日常约束见 [`AGENTS.md`](AGENTS.md)。2026-09-08 起 D 盘仅保留提交权重与上传包；其余实验根已删，证据以本仓 docs + git tag 为准。
