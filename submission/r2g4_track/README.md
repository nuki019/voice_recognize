# XH-202615 R2G3 Track Submission

本目录是**测试集 B 的正式提交运行时**，可按 `iteration_id` / `postprocess` 随时迭代。
仓库里的 `src/infer.py` 与 `run_final.ps1 -Profile v5_post_block` 仍是 V5 回退入口，本包不改它们。
默认声学门仍是 `r2g3_track_fixed`、阈值 `0.45`。当前迭代 `20260831_phonetic_enroll_rescue`：
关领域抢句、目标轨 FireRed 优先、灰区 `[0.42,0.45)` 邻窗填空、长邻窗加拒、empty-U1、
以及**仅当父输出已空**时用拼音覆盖度重选唤醒轨并用 FireRed 解新命令轨（N2 灰区 CTC 分差≥1.0）。
单条失败回退不含 Dataset A 词典的 V5 clean。目录名保留 `r2g4_track` 以兼容已登记路径。

缓存 A 诊断（不是 B）：N2+P3 拼音救援 CER 0.1901 / RR 0.9283 / Q 0.8691（误接受 34，空拒 101）；
父长邻窗 CER 0.1999 / RR 0.9283。W2 双尺度未进在线。

## 目录

镜像内按 2026-09 群公告：

```text
/workspace/
├── README.md
├── demo_run_test.sh
├── run_test.py
├── model/
├── src/                    # 与 runtime/ 相同，公告目录名
├── runtime/                # 实际推理实现
├── config/
└── doc/
    ├── 参赛方案说明.pdf
    └── 参赛报名表.pdf      # 盖章扫描件，含全员名单
```

权重不在 Git 工作区中。构建前通过 `MODEL_ROOT` 指向已审计的本地模型缓存，脚本会
检查并复制到镜像上下文；构建阶段完成全部安装，运行阶段设置 `HF_HUB_OFFLINE=1`、
`TRANSFORMERS_OFFLINE=1`、`MODELSCOPE_OFFLINE=1`，不会在线下载。

## 官方接口

```python
load_model(model_path, device)
infer_model(model, device, sample)   # 历史评测入口
infer_model(input_data)              # 2026-09 公告写法，需先 load_model
```

同时提供官方框架使用的 `CONFIG` / `load_config` 兼容钩子；直接接口调用时会合并已加载
配置，CLI 的 `--config` 与环境变量 `CONFIG` 仍走同一份 profile。

`sample` 只使用 `id`、`唤醒音频`、`唤醒文本`、`识别音频`。输入支持 JSONL、JSON 数组
和官方 `result.results` envelope；相对音频路径由 `--data-root` 解析。输出固定为：

```json
{"result":{"results":[{"id":0,"content":""}],"final_cer":"","duration":"0.123456"}}
```

ID 保留原始 JSON 类型且要求唯一。每条异常返回 V5 fallback，输出和 runtime report 均
采用临时文件 `fsync` 后原子替换，不留下半行 JSON。runtime report 包含 batch=1、
平均耗时、P50/P95、峰值 RSS、峰值 VRAM、加载失败、超时和降级计数。
`--sample-timeout-seconds` 使用 daemon watchdog thread（best effort）；超时后会立即记录降级并将该
R2 backend 标记为 tainted，后续样本不再进入可能仍在 native/CUDA 中运行的调用，统一走
V5 fallback。Python 不能强制终止已经进入 native/CUDA 的线程，正式评测仍建议在容器级别
配置进程 watchdog。

CPU 和 CUDA 均使用同一条完整链路；CPU 不使用 half。默认 `DEVICE=auto`：有 CUDA 时选择
`cuda:0`，否则自动回落 CPU；也可通过 `--device cpu` 或 `--device cuda:0` 显式固定。CUDA
版本不得高于 12.4。
`--model-path` 可传 staged 模型目录，也可传目录内任一权重文件；后者会向上解析到同时
包含七个 staged 子目录的模型根，而不是把单个权重文件误当成根目录。

## 本地 smoke 与官方启动

```bash
./demo_run_test.sh --smoke
python -m unittest submission/r2g4_track/test_run_test.py
python -m py_compile submission/r2g4_track/run_test.py
```

`--smoke` 使用显式 stub，只验证官方输入、输出、ID 和原子写入，不代表模型成绩。
不带 `--smoke` 时，启动脚本读取官方约定的 `DATA_ROOT`、`TEST_JSON`、`MODEL_PATH`、
`DEVICE`、`OUTPUT` 和可选 `CONFIG` 环境变量，实际加载模型并运行；`PROFILE=1` 或
命令行 `--profile` 会在 `result` 中写入官方兼容的 `avg_dur`、`cpu_mem`、`gpu_mem`。
真实运行示例：

```bash
python run_test.py \
  --config config.json \
  --test-json /workspace/test/test.jsonl \
  --data-root /workspace \
  --device cuda:0 \
  --output /workspace/out/result.json \
  --runtime-report /workspace/out/runtime.json \
  --require-audio \
  --sample-timeout-seconds 120
```

## Docker

```bash
# 包内已带有 model_manifest.json 中列出的 staged 权重；不传 MODEL_ROOT 时直接复用。
# 如需从另一份已审计缓存重建，可显式设置 MODEL_ROOT。
$env:APPLICANT_NAME = "申请人"
# $env:MODEL_ROOT = "D:\\audited_models"
./build_image.ps1
./verify_package.ps1
```

脚本默认生成 `r2g3-track:20260825` 并打印：

```text
docker save -o APPLICANT_NAME.tar r2g3-track:20260825
```

本次已在 Docker Desktop 4.88.1 / Engine 29.7.2（`desktop-linux`）完成实际
build、save、load 和容器 stub smoke。镜像标签为 `r2g3-track:20260826`，归档为
`<APPLICANT_NAME>.tar`；对应大小和 SHA256 记录在 `compatibility/package_verification_receipt.json`。
正式提交时如申请人姓名变化，请将构建参数 `-ApplicantName`（或 `APPLICANT_NAME`）替换为
组织方登记的申请人姓名。模型目录已 staged，
`model/model_inventory.generated.json` 已记录逐文件 SHA256；各模型的许可证说明随其
目录内 README/LICENSE 保留。

## A shadow 说明

`tools/run_r2g4_shadow_matrix.py` 会先生成不含标签的 1838 条中性 manifest，再统一运行
`V5_clean_fallback`、`R2G3_track_fixed`、`R2G4_track_fixed`，原子封存三个预测后才允许
一次性读取 A 标签。输出 receipt 明确标记 `A_ADAPTED_NOT_B_CLEAN`；A 指标不能宣称为
测试集 B 结果。`datasetA/neg_new.jsonl` 是唯一允许的 A 负样本来源，推理运行时不读取
Dataset A 标签、split、参考文本、`commands_from_dev.txt` 或目录类别。

历史冻结 A-only 诊断中，当前默认候选的等权质量 `Q=0.812551`，holdout `Q=0.807306`；
完整选择依据见 `compatibility/r2g3_selection_receipt.json`。这些数只用于 A shadow 风险
说明，不能解释为测试集 B 成绩，也不等同于本目录在线适配器的全量 A 重跑结果。

包级静态、接口、模型清单、Docker build/load/save 和脚本校验记录在
`compatibility/package_verification_receipt.json`。这些记录只证明接口和可复现打包流程，
不构成测试集 B 分数声明。

当前在线适配器的复核边界见 `compatibility/r2g3_online_shadow_status.json`：本机按
batch=1 重跑到 15/1838 条后因预计运行时间过长而中止，未读取 A 标签、未 seal、未产生
在线 CER/RR/Q。此前 `20260825_r2g4_matrix_full` 的 `Q=0.556294` 使用空的唤醒文本，
只作为已废弃的 `NO_GO` 对照，不能与上面的历史冻结 R2G3 数字混用。提交前必须在有
足够时间的评测机上完成新的全量 raw -> seal -> evaluate；在此之前不宣称在线 runtime
已验证 `Q>=0.80` 或任何测试集 B 分数。

当前包内另有 `compatibility/r2g3_gpu_smoke_receipt.json`：它保留了一次真实 staged 权重在
`cuda:0` 的历史成功 smoke（加载约 122 秒、单样本推理约 20.46 秒、峰值显存约 8.58 GB），
并明确标注该成功发生在惰性 V5 降级改动之前。当前源码的 exact-source 重试因本机 R2
加载资源限制自动回退到 V5，因此不把它写成当前 R2 性能保证。该记录只证明同一算法与
本地权重曾完成接口兼容性运行；CPU 单样本完整链路在 180 秒 watchdog 内未完成，不能据此
宣称 CPU 效率或质量。
