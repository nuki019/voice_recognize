from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_PROFILES = ["v2_safe", "v42_balanced", "v5_post_block"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate fixed replay commands for gray-zone acoustic manifests."
    )
    parser.add_argument(
        "--manifest-summary",
        default="outputs/grayzone_acoustic_candidate_manifest_summary.json",
    )
    parser.add_argument("--data-root", default="datasetA")
    parser.add_argument("--denoise-mode", default="wiener_agc")
    parser.add_argument("--profiles", default=",".join(DEFAULT_PROFILES))
    parser.add_argument("--output-prefix", default="outputs/grayzone_acoustic")
    parser.add_argument(
        "--denoise-data-root",
        default="work/denoise_wiener_agc_grayzone_acoustic_datasetA",
    )
    parser.add_argument(
        "--denoise-work-dir",
        default="work/denoise_wiener_agc_grayzone_acoustic",
    )
    parser.add_argument(
        "--matrix-csv",
        default="outputs/grayzone_acoustic_replay_matrix.csv",
    )
    parser.add_argument(
        "--summary-json",
        default="outputs/grayzone_acoustic_replay_runbook_summary.json",
    )
    parser.add_argument(
        "--report-md",
        default="docs/a_set_grayzone_acoustic_replay_runbook.md",
    )
    return parser.parse_args()


def read_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return payload


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def ps_command(parts: list[str]) -> str:
    return " `\n  ".join(parts)


def run_final_command(
    *,
    data_root: str,
    input_jsonl: str,
    output: str,
    error_csv: str,
    runtime_report: str,
    profile: str,
) -> str:
    return ps_command(
        [
            ".\\run_final.ps1",
            f"-DataRoot {ps_quote(data_root)}",
            f"-InputJsonl {ps_quote(input_jsonl)}",
            f"-Output {ps_quote(output)}",
            f"-ErrorCsv {ps_quote(error_csv)}",
            f"-RuntimeReport {ps_quote(runtime_report)}",
            f"-Profile {profile}",
            "-WithLabel",
        ]
    )


def add_row(
    rows: list[dict[str, Any]],
    *,
    stage: str,
    command_id: str,
    purpose: str,
    command: str,
    expected_outputs: list[str],
    gate: str,
    notes: str = "",
) -> None:
    rows.append(
        {
            "stage": stage,
            "command_id": command_id,
            "purpose": purpose,
            "command": command,
            "expected_outputs": ";".join(expected_outputs),
            "gate": gate,
            "status": "pending",
            "notes": notes,
        }
    )


def build_rows(args: argparse.Namespace, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    manifest_paths = manifest.get("manifest_paths")
    if not isinstance(manifest_paths, dict):
        raise ValueError("manifest summary is missing manifest_paths")
    profiles = [item.strip() for item in str(args.profiles).split(",") if item.strip()]
    rows: list[dict[str, Any]] = []

    for profile in profiles:
        for split in ["pos", "neg"]:
            input_jsonl = str(manifest_paths[split])
            stem = f"{args.output_prefix}_{profile}_{split}"
            add_row(
                rows,
                stage="baseline_profile_replay",
                command_id=f"run_{profile}_{split}",
                purpose=f"Run {profile} on fixed gray-zone acoustic {split} manifest.",
                command=run_final_command(
                    data_root=args.data_root,
                    input_jsonl=input_jsonl,
                    output=f"{stem}_submission.json",
                    error_csv=f"{stem}_errors.csv",
                    runtime_report=f"{stem}_runtime.json",
                    profile=profile,
                ),
                expected_outputs=[
                    f"{stem}_submission.json",
                    f"{stem}_errors.csv",
                    f"{stem}_errors_metric_failures.csv",
                    f"{stem}_runtime.json",
                ],
                gate="V2/V4.2/V5 must be compared on the same manifest; WithLabel outputs stay local only.",
            )

    denoise_all_jsonl = str(Path(args.denoise_work_dir) / "all.jsonl")
    add_row(
        rows,
        stage="denoise_prepare",
        command_id=f"prepare_{args.denoise_mode}",
        purpose=f"Prepare {args.denoise_mode} command-audio copies for offline raw-vs-denoise replay.",
        command=ps_command(
            [
                "python -m src.frontend_denoise",
                f"--data-root {ps_quote(args.data_root)}",
                f"--input-jsonl {ps_quote(str(manifest_paths['all']))}",
                f"--output-data-root {ps_quote(args.denoise_data_root)}",
                f"--output-jsonl {ps_quote(denoise_all_jsonl)}",
                f"--mode {args.denoise_mode}",
                "--apply-to cmd",
                f"--report-csv {ps_quote(f'{args.output_prefix}_{args.denoise_mode}_prepare_report.csv')}",
                f"--summary-json {ps_quote(f'{args.output_prefix}_{args.denoise_mode}_prepare_summary.json')}",
            ]
        ),
        expected_outputs=[
            denoise_all_jsonl,
            f"{args.output_prefix}_{args.denoise_mode}_prepare_report.csv",
            f"{args.output_prefix}_{args.denoise_mode}_prepare_summary.json",
        ],
        gate="Audio-quality statistics are not CER/RR evidence; denoise remains offline until paired replay passes.",
    )

    for split in ["pos", "neg"]:
        stem = f"{args.output_prefix}_{args.denoise_mode}_v5_post_block_{split}"
        add_row(
            rows,
            stage="denoise_v5_replay",
            command_id=f"run_{args.denoise_mode}_v5_{split}",
            purpose=f"Run V5 on {args.denoise_mode} audio for {split} samples.",
            command=run_final_command(
                data_root=args.denoise_data_root,
                input_jsonl=str(manifest_paths[split]),
                output=f"{stem}_submission.json",
                error_csv=f"{stem}_errors.csv",
                runtime_report=f"{stem}_runtime.json",
                profile="v5_post_block",
            ),
            expected_outputs=[
                f"{stem}_submission.json",
                f"{stem}_errors.csv",
                f"{stem}_errors_metric_failures.csv",
                f"{stem}_runtime.json",
            ],
            gate="Denoised V5 must not improve RR by sacrificing positive CER beyond the fixed acceptance gate.",
        )

    raw_prefix = f"{args.output_prefix}_v5_post_block"
    denoise_prefix = f"{args.output_prefix}_{args.denoise_mode}_v5_post_block"
    add_row(
        rows,
        stage="denoise_paired_evaluation",
        command_id="evaluate_raw_vs_denoise_v5",
        purpose="Compare raw V5 and denoised V5 on the same acoustic gray-zone manifests.",
        command=ps_command(
            [
                "python -m src.evaluate_denoise_ablation",
                f"--data-root {ps_quote(args.data_root)}",
                f"--pos-jsonl {ps_quote(str(manifest_paths['pos']))}",
                f"--neg-jsonl {ps_quote(str(manifest_paths['neg']))}",
                f"--raw-pos-submission {ps_quote(f'{raw_prefix}_pos_submission.json')}",
                f"--raw-neg-submission {ps_quote(f'{raw_prefix}_neg_submission.json')}",
                f"--denoise-pos-submission {ps_quote(f'{denoise_prefix}_pos_submission.json')}",
                f"--denoise-neg-submission {ps_quote(f'{denoise_prefix}_neg_submission.json')}",
                f"--raw-pos-runtime {ps_quote(f'{raw_prefix}_pos_runtime.json')}",
                f"--raw-neg-runtime {ps_quote(f'{raw_prefix}_neg_runtime.json')}",
                f"--denoise-pos-runtime {ps_quote(f'{denoise_prefix}_pos_runtime.json')}",
                f"--denoise-neg-runtime {ps_quote(f'{denoise_prefix}_neg_runtime.json')}",
                f"--prepare-summary {ps_quote(f'{args.output_prefix}_{args.denoise_mode}_prepare_summary.json')}",
                f"--changes-csv {ps_quote(f'{args.output_prefix}_{args.denoise_mode}_ablation_changes.csv')}",
                f"--summary-json {ps_quote(f'{args.output_prefix}_{args.denoise_mode}_ablation_summary.json')}",
                f"--report-md {ps_quote(f'docs/a_set_grayzone_acoustic_{args.denoise_mode}_ablation.md')}",
            ]
        ),
        expected_outputs=[
            f"{args.output_prefix}_{args.denoise_mode}_ablation_changes.csv",
            f"{args.output_prefix}_{args.denoise_mode}_ablation_summary.json",
            f"docs/a_set_grayzone_acoustic_{args.denoise_mode}_ablation.md",
        ],
        gate="Only promote to the next validation stage if CER does not regress and RR/runtime gates hold.",
    )

    runtime_runs: list[str] = []
    for profile in profiles:
        for split in ["pos", "neg"]:
            runtime_runs.append(
                f"--run {profile}_{split}={args.output_prefix}_{profile}_{split}_runtime.json"
            )
    for split in ["pos", "neg"]:
        runtime_runs.append(
            f"--run {args.denoise_mode}_v5_{split}={args.output_prefix}_{args.denoise_mode}_v5_post_block_{split}_runtime.json"
        )
    add_row(
        rows,
        stage="runtime_audit",
        command_id="audit_grayzone_acoustic_runtime",
        purpose="Summarize runtime, RTF, memory, ASR calls, and segment evidence calls for the replay matrix.",
        command=ps_command(
            [
                "python -m src.runtime_audit",
                *runtime_runs,
                f"--output-csv {ps_quote(f'{args.output_prefix}_runtime_audit.csv')}",
                f"--summary-output {ps_quote(f'{args.output_prefix}_runtime_audit_summary.json')}",
                f"--report-md {ps_quote('docs/a_set_grayzone_acoustic_runtime_audit.md')}",
            ]
        ),
        expected_outputs=[
            f"{args.output_prefix}_runtime_audit.csv",
            f"{args.output_prefix}_runtime_audit_summary.json",
            "docs/a_set_grayzone_acoustic_runtime_audit.md",
        ],
        gate="Efficiency is part of the final score; report runtime even for local A-set experiments.",
    )

    group_split_counts = manifest.get("group_split_counts")
    if isinstance(group_split_counts, dict):
        for group, split_counts in sorted(group_split_counts.items()):
            if not isinstance(split_counts, dict):
                continue
            for split in ["pos", "neg"]:
                if int(split_counts.get(split) or 0) <= 0:
                    continue
                key = f"{group}_{split}"
                input_jsonl = manifest_paths.get(key)
                if not input_jsonl:
                    continue
                stem = f"{args.output_prefix}_v5_post_block_{key}"
                add_row(
                    rows,
                    stage="group_probe",
                    command_id=f"run_v5_{key}",
                    purpose=f"Run V5 on {group}/{split} subgroup for failure attribution.",
                    command=run_final_command(
                        data_root=args.data_root,
                        input_jsonl=str(input_jsonl),
                        output=f"{stem}_submission.json",
                        error_csv=f"{stem}_errors.csv",
                        runtime_report=f"{stem}_runtime.json",
                        profile="v5_post_block",
                    ),
                    expected_outputs=[
                        f"{stem}_submission.json",
                        f"{stem}_errors.csv",
                        f"{stem}_errors_metric_failures.csv",
                        f"{stem}_runtime.json",
                    ],
                    gate="Subgroup probes are diagnostic only and must not replace full manifest or full A validation.",
                )
    return rows


def render_report(path: str | Path, args: argparse.Namespace, manifest: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    group_counts = manifest.get("group_counts", {})
    split_counts = manifest.get("split_counts", {})
    group_split_counts = manifest.get("group_split_counts", {})
    lines = [
        "# XH-202615 A 集灰区声学 Replay Runbook",
        "",
        "本文档由 `python -m src.build_grayzone_acoustic_replay_runbook` 生成，用于把固定 acoustic gray-zone manifest 转成可执行实验矩阵。它不修改默认 `run_final.ps1`，不调整 V5 post-block 阈值，也不把降噪或灰区救援接入正式提交链路。",
        "",
        "## 1. FAQ 与提交边界",
        "",
        "- A 集只用于开发和调参，不决定最终入围；最终仍看 B 集、提交脚本核查和效率。",
        "- 正样本只计 CER，错误拒识按删除错误计入 CER。",
        "- 负样本只计 RR，输出非空内容即 false accept。",
        "- 最终 JSON 不应包含 `label`、`cer`、`ref_chars`、RR、内存占用等本地字段；本 runbook 的 `-WithLabel` 仅用于本地评估。",
        "- 唤醒音频只作为说话人/条件证据，不执行识别；统计的是待识别音频结果。",
        "",
        "## 2. 固定输入",
        "",
        f"- manifest summary：`{args.manifest_summary}`",
        f"- data root：`{args.data_root}`",
        f"- selected rows：`{manifest.get('selected_rows')}`",
        "",
        "### Split 统计",
        "",
        "| Split | Count |",
        "| --- | ---: |",
    ]
    for split, count in sorted(split_counts.items()):
        lines.append(f"| `{split}` | {count} |")
    lines.extend(["", "### 分组统计", "", "| Group | Total | Pos | Neg |", "| --- | ---: | ---: | ---: |"])
    if isinstance(group_counts, dict):
        for group, total in sorted(group_counts.items()):
            counts = group_split_counts.get(group, {}) if isinstance(group_split_counts, dict) else {}
            lines.append(f"| `{group}` | {total} | {counts.get('pos', 0)} | {counts.get('neg', 0)} |")

    lines.extend(
        [
            "",
            "## 3. 验收门禁",
            "",
            "1. V2、V4.2、V5 必须在同一 manifest 上 paired 对比。",
            "2. 每次 CER/RR 计算必须保留 `ErrorCsv` 和自动生成的 `_metric_failures.csv`。",
            "3. `wiener_agc` 或其他前端降噪若正样本 CER 变差，不得进入默认链路，即使 RR 改善。",
            "4. 若触发型流程耗时增幅超过 10%，或 group probe 只在小样本有效，不得替换 V5。",
            "5. 任何结果只能写成 A 集/固定压力集开发结论，不能声明 B 集有效。",
            "",
            "## 4. 执行矩阵",
            "",
            "| Stage | Command ID | Purpose | Gate |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        lines.append(
            f"| `{row['stage']}` | `{row['command_id']}` | {row['purpose']} | {row['gate']} |"
        )

    lines.extend(["", "## 5. 完整命令", ""])
    for row in rows:
        lines.extend(
            [
                f"### {row['command_id']}",
                "",
                row["purpose"],
                "",
                "```powershell",
                row["command"],
                "```",
                "",
                f"预期输出：`{row['expected_outputs']}`",
                "",
            ]
        )

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    manifest = read_json(args.manifest_summary)
    rows = build_rows(args, manifest)
    write_csv(args.matrix_csv, rows)
    summary = {
        "schema_version": 1,
        "manifest_summary": args.manifest_summary,
        "matrix_csv": args.matrix_csv,
        "report_md": args.report_md,
        "command_count": len(rows),
        "stage_counts": {
            stage: sum(1 for row in rows if row["stage"] == stage)
            for stage in sorted({row["stage"] for row in rows})
        },
        "default_profile_unchanged": "v5_post_block",
        "notes": [
            "This runbook is for offline A-set/stress development only.",
            "Do not use labels or failure CSV fields as inference features.",
            "Do not wire denoise or group probes into run_final.ps1 unless full gates pass.",
        ],
    }
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_report(args.report_md, args, manifest, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
