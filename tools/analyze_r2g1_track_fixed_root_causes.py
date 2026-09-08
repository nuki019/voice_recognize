from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(r"C:\Users\wfy\Desktop\voice_recognize")
sys.path.insert(0, str(REPO))

from src.multitrack_semantic_r2 import _run_firered_cache, _run_funasr_cache


R1 = Path(r"D:\XH-202615_MULTITRACK_A_ADAPTED_R1_SEPARATION")
R2 = Path(r"D:\XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
ROOT = R2 / "diagnostics" / "R2G1_track_fixed_root_causes_20260825"
EVAL = R2 / "evaluation_r2" / "candidates" / "R2G1_track_fixed" / "evaluation_rows.csv"
GATE = R2 / "A_DOMAIN_R2_GATE_TRACE_SEALED.jsonl"
FEATURES = R2 / "A_DOMAIN_R2_GATE_FEATURES.jsonl"
GLOBAL = R1 / "global_tracks_r1" / "A_DOMAIN_R1_GLOBAL_TRACK_WAV_MANIFEST.jsonl"
ASR_SPEC = REPO / "configs" / "multitrack_a_domain_r2_track_asr.json"
TASKS = ROOT / "unselected_track_tasks.jsonl"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def prepare() -> dict[str, Any]:
    with EVAL.open("r", encoding="utf-8-sig", newline="") as handle:
        failures = {
            row["row_id"]: row
            for row in csv.DictReader(handle)
            if row["class"] == "positive" and row["attribution"] == "all_pool_hypotheses_wrong"
        }
    if len(failures) != 287:
        raise RuntimeError(f"R2G1_track_fixed failure population drift: {len(failures)}")
    gate = {row["row_id"]: row for row in read_jsonl(GATE) if row["row_id"] in failures}
    features = {row["row_id"]: row for row in read_jsonl(FEATURES) if row["row_id"] in failures}
    sample_to_row = {row["sample_id"]: row_id for row_id, row in gate.items()}
    selected: set[str] = set()
    for row in gate.values():
        candidate = row["candidates"]["G1_high_recall"]
        for name in ("top1", "top2"):
            if candidate.get(name):
                selected.add(str(candidate[name]["command_track_uid"]))
    feature_rank: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
    for row_id, row in features.items():
        paths = row["recipes"]["coverage_top1_mean"]["top_paths"]
        for rank, path in enumerate(paths, start=1):
            feature_rank[(row_id, str(path["command_track_uid"]))] = (rank, path)
    tasks: list[dict[str, Any]] = []
    for track in read_jsonl(GLOBAL):
        sample_id = str(track["sample_id"])
        uid = str(track["global_track_uid"])
        if track["stream"] != "command" or sample_id not in sample_to_row or uid in selected:
            continue
        row_id = sample_to_row[sample_id]
        ranked = feature_rank.get((row_id, uid))
        tasks.append({
            "row_id": row_id,
            "sample_id": sample_id,
            "global_track_uid": uid,
            "wav_path": str(track["wav_path"]),
            "wav_sha256": str(track["wav_sha256"]),
            "similarity_rank": None if ranked is None else ranked[0],
            "campp_similarity": None if ranked is None else ranked[1]["campp_similarity"],
            "eres2netv2_similarity": None if ranked is None else ranked[1]["eres2netv2_similarity"],
            "fused_similarity": None if ranked is None else ranked[1]["score"],
            "node_count": int(track["node_count"]),
            "active_fraction": float(track["active_fraction"]),
        })
    tasks.sort(key=lambda row: (row["row_id"], row["global_track_uid"]))
    if len(tasks) != 303 or len({row["global_track_uid"] for row in tasks}) != len(tasks):
        raise RuntimeError(f"unselected task coverage drift: {len(tasks)}")
    write_jsonl_atomic(TASKS, tasks)
    receipt = {
        "artifact_type": "XH202615_R2G1_TRACK_FIXED_POSTHOC_ROOT_CAUSE_PREPARE_RECEIPT",
        "status": "POSTHOC_LABEL_DERIVED_DIAGNOSTIC_TASKS_PREPARED",
        "candidate": "R2G1_track_fixed",
        "population_definition": "positive rows attributed all_pool_hypotheses_wrong in sealed R2G1_track_fixed evaluation",
        "population_rows": len(failures),
        "unselected_global_tracks": len(tasks),
        "task_manifest": {"path": str(TASKS), "sha256": sha256(TASKS), "rows": len(tasks)},
        "inputs": {str(path): sha256(path) for path in (EVAL, GATE, FEATURES, GLOBAL, ASR_SPEC)},
        "dataset_a_label_access": 1,
        "evidence_class": "A_POSTHOC_DIAGNOSTIC_NOT_CANDIDATE_NOT_B_CLEAN",
        "candidate_predictions_or_thresholds_changed": False,
        "formal_default_modified": False,
    }
    write_json_atomic(ROOT / "PREPARE_RECEIPT.json", receipt)
    return receipt


def run_asr(engine: str) -> dict[str, Any]:
    if engine not in {"firered", "sensevoice", "paraformer"}:
        raise ValueError(engine)
    if not TASKS.is_file():
        prepare()
    tasks = read_jsonl(TASKS)
    config = json.loads(ASR_SPEC.read_text(encoding="utf-8-sig"))
    tuples = [(str(row["global_track_uid"]), Path(row["wav_path"])) for row in tasks]
    out = ROOT / "unselected_asr" / engine / "raw.jsonl"
    receipt = ROOT / "unselected_asr" / engine / "CORE_RECEIPT.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if engine == "firered":
        core = _run_firered_cache(config, tuples, out, receipt, "R2G1_TRACK_FIXED_POSTHOC_UNSELECTED_FIRERED")
    else:
        core = _run_funasr_cache(config, engine, tuples, out, receipt)
    parent = {
        "artifact_type": "XH202615_R2G1_TRACK_FIXED_POSTHOC_UNSELECTED_ASR_RECEIPT",
        "status": "POSTHOC_UNSELECTED_TRACK_ASR_COMPLETE",
        "engine": engine,
        "candidate": "R2G1_track_fixed",
        "rows": len(tasks),
        "task_manifest_sha256": sha256(TASKS),
        "output": {"path": str(out), "sha256": sha256(out), "rows": len(read_jsonl(out))},
        "core_receipt": {"path": str(receipt), "sha256": sha256(receipt)},
        "task_selection_dataset_a_label_access": 1,
        "core_inference_label_access": 0,
        "evidence_class": "A_POSTHOC_DIAGNOSTIC_NOT_CANDIDATE_NOT_B_CLEAN",
        "candidate_predictions_or_thresholds_changed": False,
        "formal_default_modified": False,
        "core_summary": core,
    }
    write_json_atomic(ROOT / "unselected_asr" / engine / "POSTHOC_WRAPPER_RECEIPT.json", parent)
    return parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "run-asr"))
    parser.add_argument("--engine", choices=("firered", "sensevoice", "paraformer"))
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare()
    else:
        if not args.engine:
            parser.error("run-asr requires --engine")
        result = run_asr(args.engine)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
