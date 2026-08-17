"""Finalize the frozen V28 external presence-gate experiment.

This module is outside the competition inference path.  It reads only the
sealed external raw/evaluation receipts and creates append-only handoff
artifacts: a NO_GO receipt, one experiment-matrix row, and a deterministic
50-item listening package.  It never imports ``src.infer`` or reads Dataset A.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXTERNAL_ROOT = Path(r"D:\XH-202615_V28_expanded_external_presence_gate")
PROTOCOL_ID = "XH-202615-V28-expanded-external-presence-gate-v1"
NO_GO = "NO_GO_V28_FULL_GATE_KEEP_V5_PIVOT_TO_CONDITIONAL_TSE_PREFLIGHT"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def artifact(path: Path, *, rows: int | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }
    if rows is not None:
        value["rows"] = rows
    return value


def refuse(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite frozen artifact: {path}")


def write_json(path: Path, value: Any) -> None:
    refuse(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return result.stdout.strip()


def model_manifest() -> tuple[Path, str, str]:
    model_root = Path(
        os.environ.get(
            "MODELSCOPE_CAMPP_ROOT",
            str(Path.home() / ".cache" / "modelscope" / "hub" / "models" / "iic" / "speech_campplus_sv_zh-cn_16k-common"),
        )
    )
    rows: list[dict[str, Any]] = []
    if model_root.is_dir():
        for path in sorted(p for p in model_root.rglob("*") if p.is_file()):
            rows.append({"path": str(path.relative_to(model_root)), "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    value = {
        "schema_version": 1,
        "model_id": "damo/speech_campplus_sv_zh-cn_16k-common",
        "revision": "v1.0.0",
        "root": str(model_root),
        "files": rows,
        "status": "LOCAL_CACHE_MANIFEST" if rows else "CACHE_NOT_FOUND",
    }
    path = DEFAULT_EXTERNAL_ROOT / "model_manifest.json"
    write_json(path, value)
    return path, sha256_file(path), value["status"]


def metric_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    return value


def sort_score(row: dict[str, Any]) -> tuple[float, str]:
    return (float(row.get("correct_asnorm_top1", 0.0)), str(row["case_id"]))


def boundary_score(row: dict[str, Any], threshold: float) -> tuple[float, str]:
    return (abs(float(row.get("correct_asnorm_top1", 0.0)) - threshold), str(row["case_id"]))


def choose_unique(
    pool: Iterable[dict[str, Any]],
    count: int,
    selected: set[str],
    key: Any,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in sorted(pool, key=key):
        case_id = str(row["case_id"])
        if case_id in selected:
            continue
        selected.add(case_id)
        result.append(row)
        if len(result) == count:
            break
    return result


def build_listening_rows(root: Path, evaluated: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    selected: set[str] = set()
    output: list[dict[str, Any]] = []

    def add(category: str, rows: Iterable[dict[str, Any]], count: int, key: Any, reason: str) -> None:
        for row in choose_unique(rows, count, selected, key):
            output.append({"category": category, "reason": reason, **row})

    complex_present = [row for row in evaluated if row["target_present"] and row["condition"] != "target_only"]
    complex_misses = [row for row in complex_present if not row["presence"]]
    target_only = [row for row in evaluated if row["condition"] == "target_only"]
    target_only_misses = [row for row in target_only if not row["presence"]]
    absent = [row for row in evaluated if not row["target_present"]]
    false_accepts = [row for row in absent if row["presence"]]
    complex_passes = [row for row in complex_present if row["presence"]]
    high_overlap = [row for row in complex_present if int(row.get("overlap_percent") or 0) == 100]

    add("complex_target_present_miss", complex_misses, 20, sort_score, "复杂混合场景 presence miss，优先试听最低目标人证据")
    add("target_only_miss_or_boundary", target_only_misses, 9, sort_score, "纯目标人场景 presence miss")
    add("target_only_miss_or_boundary", target_only, 1, lambda row: boundary_score(row, threshold), "纯目标人场景最接近固定阈值的对照")
    add("target_absent_false_accept_or_boundary", false_accepts, 3, lambda row: (-float(row["correct_asnorm_top1"]), str(row["case_id"])), "target-absent false accept")
    add("target_absent_false_accept_or_boundary", absent, 2, lambda row: boundary_score(row, threshold), "target-absent 最接近固定阈值的临界拒识")
    add("complex_boundary", complex_passes + complex_misses, 10, lambda row: boundary_score(row, threshold), "复杂场景接近固定阈值的边界样本")
    add("high_overlap_complex", high_overlap, 5, sort_score, "100% 重叠条件下的复杂场景")

    if len(output) < 50:
        add("external_gate_review_fill", evaluated, 50 - len(output), sort_score, "外部门禁复核补充样本")
    if len(output) != 50:
        raise RuntimeError(f"expected exactly 50 listening rows, got {len(output)}")

    listening_dir = root / "listening_50"
    refuse(listening_dir)
    listening_dir.mkdir(parents=True)
    for index, row in enumerate(output, start=1):
        source = root / "mixtures" / f"{row['case_id']}.wav"
        if not source.is_file():
            raise FileNotFoundError(source)
        target = listening_dir / f"{index:02d}_{row['case_id']}.wav"
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
        row["rank"] = index
        row["audio_path"] = str(source)
        row["listen_path"] = str(target)
        row["audio_sha256"] = sha256_file(source)
    return output


def write_listening_csv(root: Path, rows: list[dict[str, Any]]) -> Path:
    path = root / "top50_listening.csv"
    refuse(path)
    fields = [
        "rank",
        "category",
        "reason",
        "case_id",
        "recipe_id",
        "condition",
        "target_present",
        "presence",
        "cluster",
        "overlap_percent",
        "snr_db",
        "sir_db",
        "window_count",
        "correct_asnorm_top1",
        "wrong_asnorm_top1",
        "correct_raw_top1",
        "identity_gap",
        "threshold",
        "raw_score_floor",
        "audio_path",
        "listen_path",
        "audio_sha256",
    ]
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_matrix(root: Path, gate: dict[str, Any], raw: dict[str, Any], model_hash: str) -> Path:
    path = root / "experiment_matrix.csv"
    refuse(path)
    metrics = gate["metrics"]
    runtime = raw["runtime"]
    row = {
        "timestamp_utc": gate["created_at"],
        "experiment_id": gate["protocol_id"],
        "git_commit": git_value("rev-parse", "HEAD"),
        "random_seed": 20260813,
        "data_split": "external_test_only",
        "data_boundary": "AISHELL-3 test + fixed MUSAN/RIR mixtures; Dataset A forbidden",
        "features": "CAM++ embeddings + symmetric AS-Norm + max-window evidence",
        "threshold_or_regularization": "presence_threshold=2.48622275668442; raw_floor=0.34; frozen V27h",
        "model_hash": model_hash,
        "cer": "NA",
        "rr": "NA",
        "target_only_recall": metrics["target_only"]["recall"],
        "complex_target_present_recall": metrics["target_present"]["complex_recall"],
        "target_absent_fpr": metrics["target_absent"]["fpr"],
        "target_absent_cp_upper_95": metrics["target_absent"]["clopper_pearson_upper_95"],
        "false_accepts": metrics["target_absent"]["false_accepts"],
        "bootstrap_replicates": metrics["cluster_bootstrap"]["target_present_recall"]["replicates"],
        "bootstrap_seed_present": metrics["cluster_bootstrap"]["target_present_recall"]["seed"],
        "bootstrap_seed_absent": metrics["cluster_bootstrap"]["target_absent_fpr"]["seed"],
        "target_present_ci95": json.dumps(metrics["cluster_bootstrap"]["target_present_recall"]["ci95"], ensure_ascii=False, sort_keys=True),
        "target_absent_ci95": json.dumps(metrics["cluster_bootstrap"]["target_absent_fpr"]["ci95"], ensure_ascii=False, sort_keys=True),
        "inference_seconds": runtime["inference_seconds"],
        "model_load_seconds": runtime["model_load_seconds"],
        "cuda_peak_allocated_mb": runtime["cuda_peak_allocated_mb"],
        "cuda_peak_reserved_mb": runtime["cuda_peak_reserved_mb"],
        "rss_mb": runtime["rss_mb"],
        "decision": gate["status"],
    }
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return path


def finalize(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    if root != DEFAULT_EXTERNAL_ROOT.resolve():
        raise RuntimeError("V28 finalizer is locked to the frozen external root")
    gate_path = root / "external_gate_receipt.json"
    raw_receipt_path = root / "raw" / "raw_receipt.json"
    evaluated_path = root / "evaluation" / "evaluated_rows.jsonl"
    for path in (gate_path, raw_receipt_path, evaluated_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    gate = read_json(gate_path)
    raw = read_json(raw_receipt_path)
    evaluated = read_jsonl(evaluated_path)
    if gate.get("protocol_id") != PROTOCOL_ID or gate.get("status") != NO_GO:
        raise RuntimeError("finalizer requires the completed V28 external NO_GO receipt")
    if gate.get("dataset_a_accessed") or gate.get("src_infer_imported") or gate.get("formal_submission_modified"):
        raise RuntimeError("external-only invariants are not satisfied")
    if raw.get("labels_joined") or raw.get("dataset_a_accessed") or raw.get("src_infer_imported"):
        raise RuntimeError("raw seal invariant is not satisfied")
    if len(evaluated) != int(gate["metrics"]["rows"]["all"]):
        raise RuntimeError("evaluated row count does not match gate receipt")
    model_manifest_path, model_hash, model_status = model_manifest()
    threshold = float(gate["threshold"]["value"])
    listening_rows = build_listening_rows(root, evaluated, threshold)
    listening_path = write_listening_csv(root, listening_rows)
    matrix_path = write_matrix(root, gate, raw, model_hash)

    protected: dict[str, Any] = {}
    for relative in ("src/infer.py", "run_final.ps1", "configs/speaker_aware_v5_post_block.yaml"):
        path = ROOT / relative
        protected[relative] = artifact(path) if path.is_file() else {"path": str(path), "missing": True}
    artifact_paths = {
        "protocol_freeze": root / "protocol_freeze_receipt.json",
        "materialize": root / "materialize_receipt.json",
        "smoke": root / "smoke_receipt.json",
        "raw_receipt": raw_receipt_path,
        "raw": root / "raw" / "campp_asnorm_raw.jsonl",
        "external_gate": gate_path,
        "evaluated_rows": evaluated_path,
        "failure_rows": root / "evaluation" / "failure_rows.jsonl",
        "false_accepts": root / "evaluation" / "target_absent_false_accepts.jsonl",
        "model_manifest": model_manifest_path,
        "experiment_matrix": matrix_path,
        "top50_listening": listening_path,
    }
    artifacts = {name: artifact(path) for name, path in artifact_paths.items()}
    status = {
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_branch": git_value("branch", "--show-current"),
        "git_status_porcelain": git_value("status", "--porcelain"),
        "working_tree_dirty": bool(git_value("status", "--porcelain")),
        "diff_stat": git_value("diff", "--stat"),
    }
    receipt = {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "artifact_type": "v28_external_complete_no_go_handoff",
        "status": "V28_NO_GO_WITH_COMPLETE_EVIDENCE",
        "decision": NO_GO,
        "created_at": utc_now(),
        "external_only": True,
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "a_shadow": {"status": "NOT_RUN", "reason": "external presence gate failed; A shadow was not permitted"},
        "metrics": gate["metrics"],
        "gates": gate["gates"],
        "failed_gates": [name for name, value in gate["gates"].items() if name != "decision_gate" and value is False],
        "frozen_threshold": gate["threshold"],
        "git": status,
        "protected_files": protected,
        "artifacts": artifacts,
        "model_manifest_status": model_status,
        "next_route": "CONDITIONAL_ENROLLMENT_CONDITIONED_TSE_OR_PSE_PREFLIGHT_ONLY",
        "generic_asr_candidate_expansion": "PERMANENTLY_STOPPED_FOR_THIS_CAMPAIGN",
        "default_submission": "KEEP_V5_POST_BLOCK_UNCHANGED",
        "notes": [
            "target-only recall passed, but complex target-present recall was 0.767708 and failed the 0.90 gate.",
            "target-absent empirical FPR was 0.0046875, but the one-sided Clopper-Pearson upper bound was 0.0120701613 and failed the 0.01 gate.",
            "The 3 target-absent false accepts and 232 target-present misses are retained for manual listening.",
            "This external gate does not produce competition CER/RR and must not be mixed with Dataset A metrics.",
        ],
    }
    write_json(root / "no_go_receipt.json", receipt)
    print(json.dumps({"status": receipt["status"], "decision": receipt["decision"], "failed_gates": receipt["failed_gates"], "no_go_receipt": str(root / "no_go_receipt.json"), "experiment_matrix": str(matrix_path), "top50_listening": str(listening_path)}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_EXTERNAL_ROOT))
    finalize(parser.parse_args())


if __name__ == "__main__":
    main()
