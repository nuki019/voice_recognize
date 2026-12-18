# Anti-Interference Voice Command Recognition (XH-202615)

面向复杂噪声与多说话人干扰场景的抗干扰语音指令识别与动态拒识系统，包含多轨分离 + 声纹门控 + 多 ASR 级联的提交运行时，以及基于 SenseVoice + CAM++ 的轻量回退管线。

## 系统架构

### 1. 主线级联管线（`submission/r2g4_track/`）

```text
输入音频
  -> MossFormer2 双轨分离
  -> CAM++ / ERes 声纹门控 (G3 = 0.45)
  -> FireRedASR 主识别（低置信/噪声段升级 SenseVoice / Paraformer）
  -> 拼音覆盖度空拒救援 + 冗余文本清洗
  -> 异常/超时自动降级至 V5 Clean 回退管线
```

### 2. 轻量回退管线（`src/` + `run_final.ps1`）

基于 SenseVoice + CAM++ 声纹验证与校准拒识阈值（`-Profile v5_post_block`），用于离线复现与单样本超时/资源受限时的安全兜底。

## 开发集（Dataset A）阶段评估对比

| 方案口径 | Positive CER ↓ | Negative RR ↑ | False Accept ↓ | 综合指标 Q ↑ |
| --- | ---: | ---: | ---: | ---: |
| V5 基线（`v5_post_block`） | 0.3940 | 0.9304 | 33 | — |
| 级联管线（`eff_asr_cascade`） | **0.1911** | **0.9430** | **27** | **0.8760** |

> 注：以上指标均为开发集 A 离线诊断结果，评测权重为 CER 40%、拒识率 RR 40%、推理耗时与内存效率 20%；模型权重文件未纳入 Git 仓库。

## 目录结构

```text
.
├── src/                      # V5 核心推理、特征提取与评估代码
├── submission/r2g4_track/    # 级联管线 Docker 打包与官方接口适配
├── configs/                  # 各阶段实验与评估配置
├── scripts/                  # 离线评测与数据处理脚本
├── tools/                    # 诊断分析与结果导出工具
├── tests/                    # 单元测试
├── docs/                     # 阶段性迭代记录与交接文档
├── run_final.ps1             # V5 回退推理与校验入口
├── run_cuda_check.ps1        # CUDA 环境冒烟检查
└── run_preflight.ps1         # 运行前环境预检
```

## 快速开始

### 环境配置

```powershell
conda env create -f environment.yml
conda activate voice-recognize
.\run_cuda_check.ps1 -MatmulSmoke
.\run_preflight.ps1
```

### 运行 V5 回退推理

```powershell
.\run_final.ps1 `
  -Profile v5_post_block `
  -DataRoot <DATA_ROOT> `
  -InputJsonl <INPUT_JSONL> `
  -Output outputs\submission.json `
  -RuntimeReport outputs\submission_runtime.json `
  -ValidateSubmission
```

### 提交包 Stub 冒烟测试

```bash
cd submission/r2g4_track
bash demo_run_test.sh --smoke
```

## 里程碑标签

仓库通过 Git Tag 保留各阶段关键实验终点，可通过 `git fetch origin --tags` 查看：

- `era/v5-script-baseline`
- `era/v25-external-holdout`
- `era/v27-source-gates-exhausted`
- `era/v41-enrollment-tracker`
- `era/r2g3-multitrack-living`
- `release/prelim-20260904-effasrcascade`
