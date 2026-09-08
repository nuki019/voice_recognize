# scripts

[Root Directory](../CLAUDE.md) > **scripts**

## Change Log (Changelog)

- 2026-08-28T14:30:00+08:00：清单约 25 个文件。新增 `build_r2g3_residual_listening_review.py`（试听 HTML，诊断页，不是 CER/RR）。其余仍为多轨启动器与误差 HTML。
- 2026-08-27T12:20:00+08:00：编目约 23 个仓库根脚本（另有 submission 内 FireRed triton scripts，归 vendor）。未精读源码。

## Module Responsibilities

多轨实验启动器、VRAM 封顶运行、误差/试听 HTML 与上传包构建。不是官方 `run_final.ps1` 替代物，也不是 B 包入口。

## Entry and Startup

常见前缀：`run_multitrack_r3_*.py`、`run_multitrack_a_domain_r1_separation.py`、`run_multitrack_r2_vram_capped.py`。构建类：`build_*_error_review.py`、`build_cross_version_listening_review.py`、`build_v36_upload_package.py`、`build_r2g3_residual_listening_review.py`。

`build_r2g3_residual_listening_review.py` 读 D: 上 challenger 预测与 SATS/enrollment smoke 清单，写出仓库根 `r2g3_residual_listening_review.html`。

## External Interfaces

读取 `configs/multitrack_*` 与 `D:/` 产物根；写出 HTML 或 receipt。根目录已有 `model_error_review.html`、`multitrack_r2_error_review.html`、`r2g3_residual_listening_review.html` 等生成物。

## Key Dependencies and Configuration

依赖对应 `src/multitrack_*` 执行器；R2G3 试听页依赖 `tools/r2g3_gray_firered_replay.py` 的路径常量。

## Data Models

无独立模型层。

## Testing and Quality

逻辑测试多在 `tests/test_multitrack_*`，不直接测这些启动脚本。

## Frequently Asked Questions (FAQ)

运行这些脚本产生的 CER/RR 必须带协议 ID 与 seal；默认不能更新正式 V5 入口。试听 HTML 不是成绩。

## Related File List

`run_multitrack_r3_stage_c.py`、`run_multitrack_r3_minimal_causal_core.py`、`audit_multitrack_r2_completion.py`、`build_multitrack_r2_error_review.py`、`build_r2g3_residual_listening_review.py`。
