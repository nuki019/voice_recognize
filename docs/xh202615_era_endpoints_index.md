# XH-202615 迭代方向终点索引

日期：2026-09-08。本文件把各探索方向的**代码终点**钉在 git tag 上。  
大型 `D:\XH-202615_*` 实验数据已清盘；**不再保证**外部 wav / 诊断缓存可重跑。  
数字均为 A 诊断或外部门禁，**不是测试集 B**。

## 一键重打初赛镜像（本地保留）

| 资源 | 路径 |
| --- | --- |
| 权重缓存 | `D:\XH-202615_submission_models_r2g3` |
| 上传三件套 | `D:\XH-202615_UPLOAD_PACKAGES\20260904_effasrcascade_netdisk\`（`魏凡轶.tar` / `魏凡轶.json` / `报名表.pdf`） |
| tar SHA256 | `B4534E8953A2603A59915BB44FA5A38061871D94186CDFCC69A25DD2783CBBC8` |

```powershell
# 方式 A：直接加载已交镜像
docker load -i D:\XH-202615_UPLOAD_PACKAGES\20260904_effasrcascade_netdisk\魏凡轶.tar

# 方式 B：从代码重打
cd submission\r2g4_track
$env:MODEL_ROOT = "D:\XH-202615_submission_models_r2g3"
.\build_image.ps1 -ApplicantName "魏凡轶" -ImageTag "r2g3-track:20260904-effasrcascade" -SkipSave
docker save -o D:\XH-202615_UPLOAD_PACKAGES\20260904_effasrcascade_netdisk\魏凡轶_rebuild.tar r2g3-track:20260904-effasrcascade
```

## Tag 一览

| Tag | 方向 | 锚点 commit（约） | 怎么复现 | 终点结论（非 B） |
| --- | --- | --- | --- | --- |
| `era/v5-script-baseline` | 正式脚本冻结 | `f064d28` Set V5 post block as final | `run_final.ps1 -Profile v5_post_block` | CER≈0.3940 / RR≈0.9304（A） |
| `era/v25-external-holdout` | 外部数据 / holdout | `0c11f62` V25b Phase 1R | 检出后看 `configs/` + docs；外部数据已删 | 外部协议冻结；非提交默认 |
| `era/v27-source-gates-exhausted` | 源门 / TSE / presence 远探索 | `d5aa1e2`（含 V27 交接文档） | [docs/v27_final_handoff_summary_2026-08-12.md](v27_final_handoff_summary_2026-08-12.md) | 23 候选 NO_GO，**保持 V5** |
| `era/v41-enrollment-tracker` | 声纹 enrollment / tracker | `51e26a9` V41g A shadow No-Go | 检出 `src/` V41 脚本；AISHELL 盘已删 | A shadow / 外部门 NO_GO |
| `era/r2g3-multitrack-living` | 多轨 R2G3 活迭代 | 与 prelim release 同 tip | `submission/r2g4_track/` | 声学门 G3=0.45 + 文本后处理 |
| `release/prelim-20260904-effasrcascade` | **初赛实际上传** | 本归档 tip | 上表一键 load/build | iteration `20260904_eff_asr_cascade`；A 缓存 CER 0.1911 / RR 0.9430 / Q 0.8760 |

检出示例：

```powershell
git fetch origin --tags
git switch --detach release/prelim-20260904-effasrcascade
```

## 方向叙事（极简）

1. **V5**：SenseVoice + CAM++ + 校准拒识 + post-ASR block；仓库正式回退入口，不得静默替换。  
2. **V25**：外部 speaker-disjoint 数据与 holdout 基建；服务后续协议，不直接改提交。  
3. **V27**：FireRed / AS-Norm / TSE / presence 大量候选；全部未过提交门，交接 **KEEP_V5**。  
4. **V41**：enrollment 锚定跟踪与 A shadow；未替换正式入口。  
5. **R2G3 / prelim**：MossFormer2 双轨 + CAM++/ERes G3=0.45 + FireRed 主 ASR + 拼音空拒救援 + junk/latin 清空 + FireRed-first ASR cascade；Docker 包 `submission/r2g4_track`。

## 已删除的 D 盘实验根

清盘前约 300GB 的 `D:\XH-202615_V*`、`MULTITRACK_*`、`LLM_models`、`external_models`、本地 `GPT6_HANDOFF`、旧 prelim tar 等已删除。  
历史数字与 NO_GO 叙述以本仓库 `docs/`、`receipts/`、本索引与 git 历史为准。
