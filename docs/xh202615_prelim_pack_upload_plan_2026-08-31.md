# 初赛 Docker 打包与上传计划

日期：2026-08-31  
性质：**执行计划**，本文件没有新的 CER/RR。  
正式默认仍是 `run_final.ps1 -Profile v5_post_block`，本计划不改它。  
提交包：`submission/r2g4_track/`，当前 iteration `20260830_long_adj_reject`。  
测试集 B 尚未下发。下面所有数字都是开发集 A 诊断。

---

## 0. 结论和下一步

**这次上传冻结 `20260831_phonetic_enroll_rescue`（长邻窗父规则 + 空拒拼音救援 N2+P3）。**  
规则已写入 `submission/r2g4_track` runtime 与 `config/r2g4.json`。A 缓存诊断：CER **0.1901**（1808/9512）、RR **0.9283**（误接受 34）、空拒 101、Q **0.8691**。不是 B。  
父输出非空不改；只对空拒用 compact 罗马覆盖度重选唤醒轨；G3 仍 0.45；新命令轨 FireRed；junk 不填。失败回退长邻窗/V5。

**现有 tar 不能改名后直接上传**，有两处必须先处理：

1. 镜像内 `doc/参赛方案说明.pdf` 与仓库根目录发榜方案 PDF 为同一文件（SHA256 `0393D554…`）。公告要求方案说明覆盖方法与创新点，发榜原文不能代替。方案里写清**本镜像含拼音空拒救援**，不要写成尚未进包。
2. 导出文件名必须是 **`魏凡轶.tar`**。仓库里已有 08-26 的同名文件，**禁止覆盖**。上传副本放到 D 盘本次目录。镜像 tag 用 `r2g3-track:20260831-rescue`。

**下一步（按序）：** 更换方案 PDF → `verify_package`（含新拼音单测）→ 新 tag 构建 → `docker save` 到本次目录 → load + smoke + 一条 GPU → 云网盘上传。

截止：沟通记录为 **9 月 4 日 24 点**；发榜方案与群公告写 **9 月 5 日前**。按 4 号晚上交完。

---

## 1. 交什么、不交什么

### 打进同一个 Docker，导出为 `魏凡轶.tar`

| 项 | 位置 |
| --- | --- |
| 权重 | 镜像 `/workspace/model/`（CAM++ / ERes2NetV2 / SenseVoice / Paraformer / FireRed / MossFormer2） |
| 入口 | `demo_run_test.sh` + `run_test.py`（`load_model(model_path, device)`、`infer_model(model, device, sample)`） |
| 环境 | CUDA 12.4，依赖预装，运行阶段离线 |
| 方案 PDF | `/workspace/doc/参赛方案说明.pdf`（本队方法，不是发榜原文） |
| README | 调用方式、输入字段、输出 `id/content` |

### 不要当作本次镜像

- D 盘 V36 / V39 ZIP（08-17 旧邮箱打包；V39 清单标明不可作为 B 提交）
- D 盘 `魏凡轶_r2g3_20260828.tar`、仓库 `魏凡轶.tar`（08-26）、`魏凡轶_failover_*.tar`
- A 周榜 `魏凡轶.json`（如需更新临时榜可另传，不能代替 Docker）
- `configs/commands_from_dev.txt`（A 派生词表，竞赛干净路径不使用）
- N2+P3 诊断预测（规则已进 runtime；全 A 在线 GPU 仍未跑完）
- 仓库正式 `v5_post_block` 作为 B 主入口（B 评测走本镜像；V5 仅作单条失败回退）

### 本次冻结行为（已在 `config/r2g4.json`）

G3=0.45；轨 FireRed 优先；灰区 `[0.42,0.45)` 邻窗≤2 填空；junk 才 Raw challenger；empty-U1 救援；`mean<0.48` 且邻窗≥4 加拒；关闭领域抢句；未接入 W2；**空拒拼音救援 + 缺缓存轨 FireRed（N2 灰区 CTC）**。

在线推理只使用官方输入：`id`、唤醒音频、唤醒文本、识别音频。不读取识别文本、split、正负类别或 CER。

---

## 2. 现有文件盘点

### 还能用

| 路径 | 用途 |
| --- | --- |
| `submission/r2g4_track/` | 唯一 B 提交树 |
| `submission/r2g4_track/魏凡轶_20260830_longadj.tar` 与镜像 `r2g3-track:20260830-longadj` | 旧代码底，换 PDF 与拼音救援后必须重新构建 |
| `D:\XH-202615_submission_models_r2g3` | `MODEL_ROOT`，约 11.4GB |
| `xh202615_r2g3_official_a_format_20260830_longadj\魏凡轶.json` | 更新 A 周榜用（含 `avg_cer` / `avg_rr`） |
| `output/pdf/xh202615_project_report_2026-08-29.pdf` | 内部汇报，可改写成方案说明底稿（数字须改为长邻窗口径） |

### 过期

| 路径 | 原因 |
| --- | --- |
| `D:\XH-202615_UPLOAD_PACKAGES\XH-202615_V36_*` | 08-17 旧路线 |
| `D:\XH-202615_UPLOAD_PACKAGES\XH-202615_V39_*` | 清单标明不可提交 |
| `D:\XH-202615_UPLOAD_PACKAGES\魏凡轶_r2g3_20260828.tar` | 早于 longadj |
| 仓库 `魏凡轶.tar`、`魏凡轶_failover_20260829_0959.tar` | 旧镜像，保留以免覆盖 |
| `xh202615_r2g3_official_a_format_20260829/`、`20260830/`、`q085_submission_2026-08-28/` | 旧周榜 JSON |

### 必须先改

`submission/r2g4_track/doc/参赛方案说明.pdf` 目前等于发榜《比赛方案》。构建前换成方法文档。

---

## 3. 方案 PDF（打包第 0 步）

公告：方法设计、创新点。评审会用文档核对实现是否与脚本一致。

建议 8～12 页：

1. 任务：唤醒适配目标人、拒识非目标、重叠只认目标  
2. 系统：MossFormer2 双轨 → CAM++/ERes、G3=0.45 → FireRed 为主 ASR → 灰区 / 长邻窗 / empty-U1 → 失败回退无 A 词典的 V5  
3. 已进包的设计：目标轨优先、灰区填空、长邻窗加拒、empty-U1；说明未使用 A 派生命令词典  
4. 开发集 A 诊断（标明不是 B）：CER 0.1901 / RR 0.9283 / Q 0.8691  
5. 效率：batch=1；历史单条 CUDA 约 20.5s、峰值显存约 8.6GB（评测卡预计 3090 24G，本机未在 3090 实测）  
6. 复现：`demo_run_test.sh`、离线环境变量、种子 20260825  

方案正文描述镜像内实际行为：长邻窗父规则 + 空拒拼音救援。W2 未进包。Q 0.8691 是 A 缓存诊断，不是 B。

覆盖 `submission/r2g4_track/doc/参赛方案说明.pdf` 后，更新 `doc/doc_manifest.json` 的 sha256、页数、日期。根目录发榜 PDF 仅作对照，不要再复制进 `doc/`。

---

## 4. 打包命令（PDF 更换之后）

工作目录：`submission/r2g4_track`。申请人：`魏凡轶`。  
不要覆盖已有 `魏凡轶.tar`。本次导出到 D 盘新目录。

```powershell
conda activate voice-recognize
$py = "C:\Users\wfy\.conda\envs\voice-recognize\python.exe"
$pkg = "C:\Users\wfy\Desktop\voice_recognize\submission\r2g4_track"
$out = "D:\XH-202615_UPLOAD_PACKAGES\20260831_prelim_submit"
New-Item -ItemType Directory -Force $out | Out-Null

$env:PYTHON_BIN = $py
$env:MODEL_ROOT = "D:\XH-202615_submission_models_r2g3"
cd $pkg
.\verify_package.ps1

.\build_image.ps1 `
  -ApplicantName "魏凡轶" `
  -ImageTag "r2g3-track:20260831-rescue" `
  -SkipSave

docker save -o "$out\魏凡轶.tar" r2g3-track:20260831-rescue
Get-FileHash -Algorithm SHA256 "$out\魏凡轶.tar" | Format-List
```

`build_image.ps1` 默认会写包目录下的 `魏凡轶.tar`，因此使用 `-SkipSave`，再 `docker save` 到 D 盘。

构建视缓存约 1～2 小时；`docker save` 约 12GB。本机 Docker Engine **29.7.2**（公告写 24.0.2），save 格式通常可被评测机 load。基础镜像 `nvidia/cuda:12.4.0-runtime-ubuntu22.04`（公告推荐 20.04-base；CUDA 已不超过 12.4）。

---

## 5. 交前本地验收

```powershell
.\verify_package.ps1

docker load -i "D:\XH-202615_UPLOAD_PACKAGES\20260831_prelim_submit\魏凡轶.tar"

docker run --rm --entrypoint bash r2g3-track:20260831-rescue /workspace/demo_run_test.sh --smoke

docker run --rm --entrypoint sha256sum r2g3-track:20260831-rescue /workspace/doc/参赛方案说明.pdf
```

方案 PDF 的 SHA256 不得再是 `0393D554FD78FBD6B9CA14013AEC798C298717A3A8AFBB2AD716A9E329F951E5`。

有 GPU 时再用 datasetA 一条 wav、`DEVICE=cuda:0` 跑通，确认主路径能加载 R2 而不是整包落到 V5。stub smoke 不是成绩。

官方评测：Linux，CUDA≤12.4，FAQ 预计 **3090 24G**。本机历史 smoke 峰值约 8.6GB。  
镜像 `ENTRYPOINT` 是 `python run_test.py`，直接 `docker run` 不会执行 `demo_run_test.sh`。README 写明：设置 `DATA_ROOT`、`TEST_JSON`、`MODEL_PATH`、`DEVICE`、`OUTPUT` 后执行 `bash demo_run_test.sh`。

B 输入：`id`、`唤醒音频`、`唤醒文本`、`识别音频`。输出：`result.results[].id/content`。测试集 B 无标签，不能在其上搜索阈值。

---

## 6. 上传

1. 云网盘群组文件：上传 **`魏凡轶.tar`**（约 11.3GB），文件名不加日期后缀。  
2. 如需更新 A 临时榜，另传 `xh202615_r2g3_official_a_format_20260830_longadj\魏凡轶.json`。该文件是缓存回放信封，不是 B。  
3. 发榜方案仍写邮箱 `zhangzf148@midea.com`；交付渠道以群公告的云网盘与 Docker 为准。  
4. 本地保留：`D:\XH-202615_UPLOAD_PACKAGES\20260831_prelim_submit\` 内 tar、SHA256、镜像 tag、git commit。

上传后不要再改 `r2g4.json`，除非准备重新构建一版。

---

## 7. 到 4 号的日程

| 何时 | 做什么 |
| --- | --- |
| 08-31 / 09-01 | 更换方案 PDF；verify（含拼音单测） |
| 09-01 / 09-02 | docker build + save；load / smoke / 一条 GPU |
| 09-02 | 云网盘上传；核对文件名与大小 |
| 09-03 | 备份 tar |
| 09-04 24:00 | 硬截止 |

不要对已上传 tar 打补丁。若还要改 runtime，整段重打。

---

## 8. 目录整理

本轮整理目标：把「可交 B 的目录」和「旧上传包」分开，不删除历史文件。

- D 盘索引：`D:\XH-202615_UPLOAD_PACKAGES\_INDEX.md`
- 旧 V36 / V39 / 08-28 tar → `archive_not_for_b_submit\`
- 本次提交目录：`D:\XH-202615_UPLOAD_PACKAGES\20260831_prelim_submit\`

可选（未自动执行）：把仓库 `submission/r2g4_track\` 下三份旧 tar 挪到 D 盘 archive，避免误加入 git；根目录发榜 PDF 与周榜 JSON 目录保留作证据。
