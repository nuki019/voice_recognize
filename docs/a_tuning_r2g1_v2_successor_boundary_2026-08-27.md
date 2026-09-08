# A 调参 V2 successor 边界

## 当前结论

- `D:/XH-202615_A_TUNING_R2G1_V2_20260827_R3` 保持历史 `NO_GO`；正式默认仍为 `run_final.ps1 -Profile v5_post_block`。
- R3 的 `A_TUNING_PROTOCOL_NONCONFORMANCE_ADDENDUM_20260827.json` 已记录：holdout 在 dev winner receipt 之前已物化。因此该轮只能保留为保守否决证据，不能重解释为独立 holdout 通过，也不能重跑、推广或取得 B-clean 身份。
- 本次代码加固不会触发新的 A 标签读取。旧 R3 receipt 与新执行器/测试哈希不匹配时必须拒绝继续。

## 新 successor 的固定边界

### 2026-08-27 执行补充

- 标签 join 在打开快照前先追加写入只读 intent；同一个文件流同时校验 SHA256 并解析 A 快照，随后立即写入由当前 Windows 用户 DPAPI 加密的 checkpoint。checkpoint 已存在的任何中断均从 checkpoint 恢复，不重读 A；intent 已存在而 checkpoint 缺失时一律拒绝重试，避免崩溃窗口造成第二次 A 标签读取。
- 组合阶段的每行和每候选超时必须运行在可终止子进程中；行级超时只回退该行 V5，候选级超时、OOM 或 worker 崩溃则原子回退整组 V5。W3/W4 alias 审计也必须走同一 watchdog。
- batch=1 原始测量只能由 `src/a_tuning_batch1_measure.py` 对冻结 request 实际逐条执行后生成，并先封存 execution receipt；request 必须把 adapter、入口、Python、I/O 契约和精确 argv 绑定到 SHA256。raw/runtime output/process log 必须作为已提交的原子事务 bundle 一起出现，旧式手写 raw 或未提交残片一律拒绝。显存只能按 launcher PID 树归因；无法归因、遗留子进程、超时或资源探针失败均为技术失败。receipt 从逐行数据重算 RTF/P50/P95/VRAM/RSS，只有资源门通过时才可标记为 `PASSED`。
- 没有冻结的离线 runtime adapter（launcher、runtime module、runtime config、模型 SHA、四类比赛输入契约以及已验证 V5 fallback）时，`promote` 必须拒绝，而不得生成 metadata-only profile。

1. 必须使用新的 `A_TUNING_POLICY_V2` 协议 ID、全新输出根目录和新的单写者锁；不得复用 R3 的预测、join、matrix 或 receipt 作为阶段输入。
2. 先完成无标签 audit、freeze、compose 与全部候选 seal。每次读取 seal 时重新核对候选集合、行序、预测哈希、seal 哈希、协议哈希、执行器哈希和测试哈希。
3. 单次 A 标签事务只允许写出 dev join；holdout 仅允许保存在由当前 Windows 用户 DPAPI 封装一次性密钥的 escrow 中。打开 A 快照前必须先写入 intent；若 intent 后未完成 checkpoint，只能终止该协议实例，不能重读。dev selection receipt 原子写入后，才可写出 key-release receipt、解密并物化 holdout；每一层都绑定 dev receipt 与 escrow 的 SHA256。checkpoint 已完成时可从已有 dev join/DPAPI escrow 恢复，且不重读 A 标签。
4. dev 只能在预注册的 32 组候选中按 `CER -> 等权质量 -> RR -> 误接受 -> 耗时 -> ID` 选择，且 `RR >= 0.90`、无技术失败。holdout 只比较 dev 胜者和 V5，不能修改候选、阈值、路由或文本。
5. promotion 仍需同时满足 CER 绝对改善至少 `0.03`、`RR >= 0.90`、等权质量不下降、2000 次 paired-cluster bootstrap 的 CER/质量方向与单侧 `p < 0.05` 一致、误接受经济性与无技术失败门；之后还必须有可复核的 batch=1 原始测量 JSON。该文件必须绑定 holdout 胜者的 prediction seal、sealed prediction、逐行 runtime output、无标签输入 manifest、入口/运行配置/Python/模型 SHA256、CUDA 身份与逐行计时。receipt 从逐行数据重算 RTF/P50/P95/VRAM/RSS，且 `promote` 只接受该已封存 receipt。
6. 即使 successor 通过 A 门，也只能生成隔离的 `a_tuned_r2g1_v2` profile；不得静默替换 `v5_post_block`，不得声明 B-clean。

## 在线运行边界

本轮 R2G1 候选由 A 的既有 wake/text/ASR 缓存确定性重组而来，不能直接作为 B 的在线推理实现。现有 `run_final.ps1`、`src/infer.py` 与 V5 配置保持受保护且不接收该 profile。后继协议若需要真正生成 `a_tuned_r2g1_v2`，必须另行冻结并测试独立 adapter：只读取 `id`、唤醒音频、唤醒文本和待识别音频，支持 batch=1 实测与逐行 V5 fallback，且不得读取任何 A cache、sealed prediction、标签、split、目录类别或 `commands_from_dev.txt`。

## 下一条外部 B-clean 路线

目前不应继续在 A 上扩大搜索。下一轮需要先取得满足许可证、speaker-disjoint 与 file-disjoint 记录要求的外部数据，并单独注册外部 gate/ASR 验证协议：

- `D:/XH-202615_V28_expanded_external_presence_gate` 已经 NO_GO：复杂 target-present recall `0.767708 < 0.90`，target-absent Clopper-Pearson 单侧上界 `0.01207016 > 0.01`。该 gate 不得用于 full-gate 推广。
- V32 clean-room BSRNN TSE 外部开发已 NO_GO：attribution `0.839 < 0.85`、presence recall `0.836 < 0.90`、FPR `0.105 > 0.05`。该路线不得接入正式 profile。

下一次实施前应先完成外部数据来源、许可证、SHA256、说话人/文件切分清单和冻结 gate 规则的 audit；只有外部测试全部通过后，才允许生成独立的 B-clean 推理候选。当前不下载模型、不训练、不合成数据，也不再读取 A 标签。
