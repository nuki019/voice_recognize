# tests

[Root Directory](../CLAUDE.md) > **tests**

## Change Log (Changelog)

- 2026-08-28T14:30:00+08:00：清单约 100 个文件（含本文件）。相对 08-27 无新根 `test_*.py`。提交包新增 `submission/r2g4_track/tests/test_runtime.py`（不在本目录）。本轮未跑 pytest。
- 2026-08-27T12:20:00+08:00：编目 99 个 `test_*.py`；精读 `test_a_tuning_campaign.py` 导入与 32 候选夹具。未跑 pytest。

## Module Responsibilities

协议执行器的契约测试：哈希、封存顺序、禁键、回退、候选计数。通过测试 ≠ Full A 指标成立，更 ≠ B 泛化。

## Entry and Startup

无统一 `conftest.py`（本轮未找到根 conftest）。运行：仓库根目录 `pytest tests/test_<name>.py`。提交包测试在 `submission/r2g4_track/`，不在本目录。

## External Interfaces

测试通过 import `src.*` 与临时目录模拟 receipt 写入。A 调参测试构造最小 config，不读取真实 Dataset A 标签文件。

## Key Dependencies and Configuration

pytest。部分测试依赖协议 JSON 与 SHA256。`test_v28_firered_asnorm_rescue.py` 绑定的是草稿实现。

## Data Models

夹具多为最小 jsonl/dict，不是 1838 条全量 A。

## Testing and Quality

按主题聚类：`test_multitrack_*`（R1/R2/R3）、`test_r2g1_*`、`test_a_tuning_campaign.py`、`test_v28_*`、`test_v30_*`、`test_v41_*`、`test_v48_v56_*`、`test_submission_v36_end_to_end.py`、`test_r2g4_a_shadow.py`。

B 包 runtime 纯函数测试：`submission/r2g4_track/tests/test_runtime.py`（选句/junk/设备归一化），**不是** Full A。

## Frequently Asked Questions (FAQ)

**CI 是否跑完全部 99 个文件？** 本轮未发现根目录 pytest.ini / pyproject 测试配置；以本地调用为准。本轮未执行。

## Related File List

高优先级：`test_a_tuning_campaign.py`、`test_r2g1_wake_replay.py`、`test_r2g1_wake_multiscale_eval.py`、`test_r2g1_wake_multiscale_window.py`、`test_r2g4_a_shadow.py`、`test_v28_firered_asnorm_rescue.py`、`test_multitrack_semantic_r2.py`。
