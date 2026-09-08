# archive

[Root Directory](../CLAUDE.md) > **archive**

## Change Log (Changelog)

- 2026-08-28T14:30:00+08:00：仍仅 `2026-08-16_storage-audit/` 四份 CSV/README。无 08-28 增量。
- 2026-08-27T12:20:00+08:00：仅发现 `2026-08-16_storage-audit/` 四份 CSV/README。未当作成绩。

## Module Responsibilities

存储审计：归档/删除候选清单与模型体积指标，服务于磁盘治理，不参与推理。

## Entry and Startup

无。

## External Interfaces

CSV 清单。

## Key Dependencies and Configuration

无。

## Data Models

`archive_candidates.csv`、`delete_candidates.csv`、`model_metrics.csv`。

## Testing and Quality

无。

## Frequently Asked Questions (FAQ)

删除候选不得在未获用户明确授权时执行。仓库规则禁止 reset/删除非本代理文件。

## Related File List

`2026-08-16_storage-audit/README.md` 及三份 CSV。
