# XH-202615 voice_recognize

自适应初始化扫描（2026-08-28T14:30:00+08:00）。本文件是仓库地图，不是成绩单。计划、协议草稿、smoke、缓存与未封存推理不得当作指标成果。

## Change Log (Changelog)

- 2026-08-28T14:30:00+08:00：相对 08-27 增量扫描。可见文件约 1083（+48）。B 包活迭代改为 `20260828_firered_no_maxdomain`（关领域抢句、轨 FireRed 优先）；活冻结 A 诊断 CER 0.2034 / RR 0.9072 / Q 0.8519（含 W2 缓存，**未进 runtime**）。`tools/` 新增约 11 个 R2G3 诊断/烟测脚本；`docs/` 08-28 计划多数已随后执行并 STOP，勿当未跑。`src/` 相对 08-27 无新入口脚本。未扫 gitignore 下 `datasetA/`、`work/`、`outputs/`，未深入 vendor 权重。
- 2026-08-27T12:20:00+08:00：首次自适应初始化。普查可见文件约 1035 个；内容精读入口、V5 基线、R2G1/V28/A 调参协议与提交包。

## Project Vision

面向赛题「复杂交互场景的抗干扰语音指令识别」。输入为唤醒音频、唤醒文本、待识别音频；只有待识别文本是标签。正样本计 CER（误拒按整句删除），负样本计 RR（任意非空即误接受）。官方权重 CER 40%、RR 40%、效率 20%。最终入围以测试集 B 与脚本核查为准。正式默认入口不得静默替换。

## Architecture Overview

**一句话：** 仓库脚本冻结 V5 作回退；测试集 B 走隔离提交包 `r2g3_track_fixed`（G3=0.45）加可开关 postprocess，失败逐条回退无 A 词典的 V5 clean。

```text
MossFormer2 双轨 + 唤醒 coverage_top1
  -> CAM++ / ERes2NetV2 · G3=0.45
  -> FireRed / SenseVoice / Paraformer
  -> 轨 FireRed 优先 + 灰区填空 + junk 才 Raw FireRed
  -> 单条失败回退 V5 clean
```

当前 B 迭代 `20260828_firered_no_maxdomain`：**不再做领域分抢句**。W2 双尺度唤醒只在缓存 replay 里，runtime 故意不搬。仓库脚本 `run_final.ps1 -Profile v5_post_block` 仍是 SenseVoice+CAM++ 冻结入口，不静默改。

## ✨ Module Structure Diagram

```mermaid
graph TD
    A["(Root) voice_recognize"] --> B["src"]
    A --> C["configs"]
    A --> D["tests"]
    A --> E["docs"]
    A --> F["scripts"]
    A --> G["tools"]
    A --> H["submission"]
    H --> I["r2g4_track"]
    A --> J["receipts"]
    A --> K["archive"]

    click B "./src/CLAUDE.md" "src 模块文档"
    click C "./configs/CLAUDE.md" "configs 模块文档"
    click D "./tests/CLAUDE.md" "tests 模块文档"
    click E "./docs/CLAUDE.md" "docs 模块文档"
    click F "./scripts/CLAUDE.md" "scripts 模块文档"
    click G "./tools/CLAUDE.md" "tools 模块文档"
    click I "./submission/r2g4_track/CLAUDE.md" "提交包文档"
    click J "./receipts/CLAUDE.md" "receipts 模块文档"
    click K "./archive/CLAUDE.md" "archive 模块文档"
```

## Module Index

| 模块 | 路径 | 职责（一句话） |
| --- | --- | --- |
| 核心推理 | `src/` | 官方 V5 推理主路径、评估与大量隔离实验执行器 |
| 配置 | `configs/` | V5 profile、实验协议 JSON、领域实体；含 A 派生词表需隔离 |
| 测试 | `tests/` | 协议/执行器 pytest；多数是契约与哈希门，不是 Full A 成绩 |
| 文档 | `docs/` | 报告、计划、NO_GO 交接；需区分计划 vs 冻结 receipt |
| 实验脚本 | `scripts/` | 多轨 R3/R2 启动器与试听/误差 HTML 构建 |
| 诊断工具 | `tools/` | R2G4 shadow + 08-28 起大量 R2G3 缓存 replay / 子集烟测 |
| 提交包 | `submission/r2g4_track/` | 测试集 B 隔离运行时；目录名兼容 R2G4，profile 为 R2G3 可迭代 |
| 否决收据 | `receipts/` | 仓库内少量 NO_GO JSON；大量冻结产物在 `D:/XH-202615_*` |
| 归档 | `archive/` | 存储审计候选清单 |
| 代理约束 | `AGENTS.md` | 赛题事实、数据隔离、V5 冻结口径、V28 / A_TUNING_POLICY_V2 |

Gitignore（不入库、本次未扫内容）：`datasetA/`、`outputs/`、`work/`、`tmp/`、`output/`。大型实验根多在 `D:/XH-202615_*`。

## 三条入口不要混

| 角色 | 路径 | 是什么 |
| --- | --- | --- |
| 仓库正式脚本（回退） | `run_final.ps1 -Profile v5_post_block` → `python -m src.infer` | SenseVoice + CAM++ + 校准拒识；**不得静默替换** |
| 测试集 B 提交包 | `submission/r2g4_track/`（`demo_run_test.sh` / `run_test.py`） | 当前可迭代入口；`iteration_id` + `postprocess`；G3=0.45 冻结 |
| 研究实验 | `src/multitrack_*`、`src/v2*`、`tools/r2g3_*`、`D:/XH-202615_*` | A 诊断或外部门禁；不是 B 成绩 |

## 官方入口、推理主路径、配置

| 角色 | 路径 | 证据 |
| --- | --- | --- |
| 仓库正式入口 | `run_final.ps1` | `-Profile` 默认 `v5_post_block`；允许 `v42_balanced` / `v2_safe` / `v15_conditional_denoise_online` / `static_threshold` |
| 推理主模块 | `python -m src.infer` | SenseVoice + CAM++ + calibrated_model + post-ASR block |
| 静态预检 | `run_preflight.ps1` | compileall、解析 `run_final.ps1`、schema/manifest smoke |
| CUDA 检查 | `run_cuda_check.ps1` | 本地 GPU 环境 |
| 本地评估 | `python -m src.evaluate` | 仅在有标签的 A 集评估已有 submission JSON |
| V5 校准配置 | `configs/speaker_aware_v4_calibrated.yaml` | `run_final.ps1` 实际传入 |
| V5 锁定说明 | `configs/speaker_aware_v5_post_block.yaml` | `rule_locked: true`；`threshold_tuning_allowed: false` |
| 受保护文件哈希 | 多份协议 `protected_files` | `src/infer.py`、`run_final.ps1`、`configs/speaker_aware_v5_post_block.yaml` 绑定 SHA256 |
| B 容器入口 | `submission/r2g4_track/run_test.py` | `load_model` / `infer_model`；配置 `config/r2g4.json` |

## 数据集位置与隔离约定

| 集合 | 位置 | 约定 |
| --- | --- | --- |
| Dataset A | 本地 `datasetA/`（gitignore）；正样本 `pos.jsonl`，负样本必须 `neg_new.jsonl` | 历史协议：标签仅在预测封存后一次评估。`A_TUNING_POLICY_V2` 对**新注册**协议允许受控 A 调参，但不改写历史 receipt，也不得声称 B-clean |
| Dataset B | 官方测试根（运行时传入 `-DataRoot`）；目录可能为 `dir1/dir2` | 无 pos/neg 先验；禁止用目录名、文件名前缀、清单来源推断类别 |
| 推理可读字段 | `id`、唤醒音频、唤醒文本、待识别音频 | 禁止读识别文本、split、pos/neg、CER、人工试听、源目录类别 |
| A 派生词表 | `configs/commands_from_dev.txt` | 竞赛干净候选与 B 提交不得使用 |
| 外部实验 | `D:/XH-202615_*` | speaker-disjoint / file-disjoint；记录来源、许可证、SHA256、种子、划分清单 |
| A shadow 流程 | 中性 manifest → 无标签 raw → 封存预测 → 最后解封评估 | raw/seal 出现 `split/reference/label/cer/pos/neg` 即协议失败 |

规模口径（冻结 V5 / R2 评估）：正样本 1364、负样本 474、合计 1838；参考字符 9512。pair-hash 切分 dev `955/332`、holdout `409/142`，**未证明 speaker-disjoint**。RR≥0.90 ⇒ 误接受 ≤47。

## 当前冻结基线 / profile

**仓库正式默认：`run_final.ps1 -Profile v5_post_block`。** 不得静默替换为 R2G1、R2G3、V28 或 A 调参产物。

| 口径 | CER | RR | 性质 |
| --- | ---: | ---: | --- |
| 冻结 V5（AGENTS.md / V27 交接） | 3748/9512 = 0.3940285955 | 441/474 = 0.9303797468 | 正式脚本口径；正样本接受 1052、误拒 312；负样本误接受 33 |
| 裸 R2G3 `track_fixed` | 2964/9512 = 0.3116 | 444/474 = 0.9367 | B 包声学门本体；误接受 30；`A_ADAPTED`，不是 B |
| 活冻结 08-28（含 W2 缓存） | 1935/9512 = **0.2034** | 430/474 = **0.9072** | 选句回放；误接受 44、误拒 118、Q **0.8519**；**W2 未进 runtime** |
| 上一刀 challenger（含领域抢句 + W2） | 1974/9512 = 0.2075 | 0.9072 | Q 0.8498；已被 firered_no_maxdomain 取代 |
| V23 确定性口径 | 0.392767 | 0.928270 | 同 V5 profile 的 RNG/元数据隔离后输出变化 |
| FireRedASR2-AED 全正样本 raw | 2887/9512 = 0.3035113541 | — | raw 潜力，不是可提交系统 |
| R2G4_track_fixed | 0.2653 | 0.8987 | A 诊断；RR 低于 0.90，不是提交默认 |
| V27a（FireRed 仅 V5 已接受子集） | ≈0.3788898234 | 同 V5 | 旧拒识掩码限制；V27 整体 NO_GO |

榜单对照 0.17 / 0.97 **不是本仓库成绩**。活冻结相对那组大约还差等权 Q 0.048。

V27：23 个候选全部未过提交门，交接结论 `NO_GO_V27_PUBLIC_CANDIDATE_SEARCH_EXHAUSTED_KEEP_V5`。

## 近期实验协议：已冻结 vs 计划

### 已冻结 / 有 receipt 的结论

| 产物 | 状态 | 不可当作 |
| --- | --- | --- |
| V5 Full A | 冻结提交脚本基线 | B 成绩 |
| V27 交接 | NO_GO，保持 V5 | 可提交提升 |
| V28 expanded external presence gate | **NO_GO** | full-gate 推广 |
| 裸 R2G3 选择 receipt | A 上 CER 0.3116、RR 0.9367 | B-clean / 已改正式脚本 |
| R2G3 活冻结 08-28 | `FROZEN_A_DIAGNOSTIC_NO_NEW_INFERENCE`；CER 0.2034 / RR 0.9072 | B 成绩；在线 GPU 全 A |
| A 调参 R3 | 历史 **NO_GO** | 独立 holdout 通过 |
| 在线全 A GPU shadow | `NO_GO_INCOMPLETE`；15/1838，未封存 | 完成的在线成绩 |

### 08-28 已执行并 STOP（脚本在 `tools/`，不是未跑计划）

活冻结明文：CAM++ 切段+FireRed、DiCoW v3.3 中文乱码、Qwen3-ASR 混音、MOSS SATS、换 ECAPA/min 双声纹、为抬 RR 关灰区/G1。1.2s 唤醒 enrollment 步 B 已停。这些 **STOP 不等于没做过**。

### 计划 / 预注册 / 草稿（无本轮新成绩）

| 产物 | `status` | 说明 |
| --- | --- | --- |
| `docs/xh202615_r2g3_*_plan_2026-08-28.md` + `.receipt.json` | 落盘时 `PLAN_RECORDED_NO_EXECUTION` | 随后部分已跑并 STOP；以活冻结为准，不要把计划数字当成绩 |
| `configs/v28_firered_asnorm_rescue_protocol.json` | 中断前草稿 | 不是已验证实现 |
| `configs/r2g1_wake_*.json` / `a_tuning_r2g1_full_chain_protocol.json` | 预注册 | R3 已 NO_GO；不要重开仪式 |
| `D:/XH-202615_V28_a_shadow/windows/` | GPU 中断缓存 | 无封存 raw/预测/指标 |

## 提交包 `submission/`

当前唯一提交树：`submission/r2g4_track/`。默认 profile **`r2g3_track_fixed`**，阈值 0.45。

当前迭代（以 `config/r2g4.json` 为准，README 仍可能写旧 iteration）：

- `iteration_id=20260828_firered_no_maxdomain`
- `postprocess`：`domain_select=false`，`prefer_track_firered=true`，`gray_fill=true`，`raw_challenger=true`
- 失败回退无 Dataset A 词典的 V5 clean
- 证据类：`A_ADAPTED_NOT_B_CLEAN`；**未声称测试集 B 分数**
- 在线相对缓存可能略差（无 W2）；误接受可能少 2 条

关键入口：`demo_run_test.sh`、`run_test.py`、`runtime/r2g4_runtime.py`、`runtime/text_postprocess.py`、`config/r2g4.json`、`Dockerfile`、`compatibility/living_iteration_20260828_firered_no_maxdomain.json`。权重不在 Git。详见 [submission/r2g4_track/CLAUDE.md](./submission/r2g4_track/CLAUDE.md)。

## `work/` 与实验产物组织

| 位置 | 组织方式 | 扫描状态 |
| --- | --- | --- |
| `work/` | gitignore；中性 manifest、硬链接音频、V28 成对清单、未完成 online shadow | **未读内容** |
| `outputs/` | gitignore；本地推理 JSON、runtime、错误 CSV | **未读内容** |
| `docs/*.md` + `docs/*.receipt.json` | 计划/报告/计划收据入库 | 精读 08-28 活冻结与计划 |
| `receipts/` | 仓库内 NO_GO JSON | 见模块文档 |
| `D:/XH-202615_*` | 预测 seal 后再 join 标签 | 不在本仓库；本轮只读路径与 receipt 字段 |

约定：冻结产物只追加；失败写独立 `NO_GO`；dirty 工作区同时记 commit、diff 摘要与关键文件 SHA256。

## 当前该看的 D 盘根

| 目录 | 用途 | 结论（A / 外部，非 B） |
| --- | --- | --- |
| `D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE` | R2 门控 + 08-28 活冻结/烟测 | **现在最该看**。`evaluation_r2/` 裸 R2G3；`diagnostics/R2G3_living_freeze_20260828/`；`R2G3_selector_replay_20260828/` |
| `D:/XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION` | 分离/enrollment/文本池上游 | R2 缓存来源 |
| `D:/XH-202615_submission_models_r2g3` | B 镜像本地权重 | `MODEL_ROOT` |
| `D:/XH-202615_external_models` | MOSS / DiCoW / Qwen3-ASR 等 | 烟测已 STOP，勿与提交镜像混用 |
| `D:/XH-202615_A_TUNING_R2G1_V2_20260827_R3` | A 调参 R3 | 历史 **NO_GO**，不要重解释 |

## Running and Development

```powershell
conda env create -f environment.yml
conda activate voice-recognize
.\run_cuda_check.ps1 -MatmulSmoke
.\run_preflight.ps1
.\run_final.ps1 -Profile v5_post_block -DataRoot <TEST_ROOT> -InputJsonl <TEST_JSONL> -Output outputs\submission.json ...
```

B 包：`submission/r2g4_track/demo_run_test.sh`（或 `run_test.py`），`MODEL_ROOT` 指向 `D:/XH-202615_submission_models_r2g3`。改提交行为只动 `config/r2g4.json` 的 `iteration_id` / `postprocess`。

推荐 Python：`C:\Users\wfy\.conda\envs\voice-recognize\python.exe`。环境见 `environment.yml`（Python 3.10、Torch cu128、FunASR）。

## Testing Strategy

`tests/` 约 99 个 pytest 文件，按协议执行器一一对应。提交包另有 `submission/r2g4_track/test_run_test.py` 与 `tests/test_runtime.py`。这些测试验证契约、哈希、封存顺序与回退，**不能替代 Full A / 外部 test / batch=1 资源门**。本轮未跑 pytest。

## Coding Standards

- 始终简体中文沟通；先读冻结 receipt 再下判断。
- 不修改受保护正式入口，除非用户明确要求且门禁已过。
- 新方案先作为隔离 profile 或只改 B 包 `postprocess`，必须能一键回退 `v5_post_block`。
- 单条失败回退 V5；全局不可用则原子切回 V5；禁止半行 JSON 或错位 ID。
- 效率必须真实 batch=1，不得用研究吞吐冒充官方效率。

## AI Usage Guidelines

1. 区分 **计划 / 预注册协议 / 草稿代码** 与 **已冻结 receipt**。08-28 计划收据落盘时写 `PLAN_RECORDED_NO_EXECUTION`，但同日活冻结已记录若干 STOP——以活冻结为准。
2. A 指标即使显著优于 V5，也只是 `A_ADAPTED` 诊断，不能写成 B 成绩。
3. `A_TUNING_POLICY_V2` 仅适用于明确注册该策略的新协议。
4. 不覆盖历史有效证据；不把中断 GPU 缓存（15/1838 online shadow）写成完成实验。
5. 不删除或 reset 非本代理创建的未提交文件。

## 覆盖率与缺口（本次）

| 项 | 数值 |
| --- | ---: |
| 可见文件（Glob `*`，不含 gitignore 目录） | ~1083（08-27 为 ~1035） |
| 目录清单覆盖 | `src` 288、`configs` 194、`docs` 223、`tests` 100、`submission/r2g4_track` 193、`scripts` 25、`tools` 23 |
| 本轮内容精读 | ~43 个高信号文件（活冻结、B 配置、新 tools 头部、08-28 计划） |
| 内容覆盖率（本轮精读/可见） | ~4.0% |
| 累计高信号（含 08-27） | 约 80 文件 / ~7.4% |
| 截断 | 是（vendor 树、历史 v* 脚本、D: 产物正文、gitignore 数据） |

建议下次优先补扫：`work/submission_a_shadow/` 未完成 online 15 条 checkpoint；`src/infer.py` 决策后半；`r2g4_runtime.py` 与 `text_postprocess.py` 全文对齐；D: 上 `R2G3_living_freeze_20260828/` 与各 STOP smoke receipt 原文；`outputs/` 中 V5 冻结预测哈希。
