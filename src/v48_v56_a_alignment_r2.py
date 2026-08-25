"""Additive R2 repair for the Dataset A neutral acoustic manifest join.

This module does not alter the frozen V48-V56 successor.  It repairs only the
failed positional alignment by joining the two already-frozen, label-free
input manifests on the exact SHA256 pair of wake and command audio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from . import v48_v56_successor as parent


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/v48_v56_a_alignment_r2_protocol.json"
RUNNER_PATH = Path(__file__).resolve()


class AlignmentFailure(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def config() -> dict[str, Any]:
    value = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AlignmentFailure("R2 protocol must be a JSON object")
    return value


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise AlignmentFailure(f"JSON object required: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise AlignmentFailure(f"JSON object required at {path}:{line_number}")
            rows.append(value)
    return rows


def require_hash(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise AlignmentFailure(f"missing {label}: {path}")
    observed = sha256_file(path)
    if observed != str(expected).upper():
        raise AlignmentFailure(f"{label} hash drift: expected={expected} observed={observed}")
    return observed


def _atomic_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise AlignmentFailure(f"existing artifact drift: {path}")
        return sha256_file(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def write_json(path: Path, value: dict[str, Any]) -> str:
    return _atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> str:
    return _atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def _audio_key(wake: Path, command: Path) -> tuple[str, str]:
    return sha256_file(wake), sha256_file(command)


def align_neutral_sources(
    paired: Sequence[dict[str, Any]],
    neutral: Sequence[dict[str, Any]],
    paired_root: Path,
    neutral_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if len(paired) != len(neutral):
        raise AlignmentFailure("paired and neutral row counts differ")
    expected_keys: list[tuple[str, str]] = []
    paired_ids: list[str] = []
    for item in paired:
        row_id = str(item.get("row_id") or "")
        if not row_id or row_id in paired_ids:
            raise AlignmentFailure("paired row IDs are empty or duplicated")
        wake = (paired_root / str(item["wake_audio_path"])).resolve()
        command = (paired_root / str(item["command_audio_path"])).resolve()
        wake_hash = require_hash(wake, str(item["wake_sha256"]), f"paired wake {row_id}")
        command_hash = require_hash(command, str(item["command_sha256"]), f"paired command {row_id}")
        paired_ids.append(row_id)
        expected_keys.append((wake_hash, command_hash))
    if len(set(expected_keys)) != len(expected_keys):
        raise AlignmentFailure("paired manifest contains duplicate audio pairs")

    source_by_key: dict[tuple[str, str], tuple[int, dict[str, Any]]] = {}
    for index, item in enumerate(neutral):
        wake = (neutral_root / str(item["唤醒音频"])).resolve()
        command = (neutral_root / str(item["识别音频"])).resolve()
        key = _audio_key(wake, command)
        if key in source_by_key:
            raise AlignmentFailure("neutral manifest contains duplicate audio pairs")
        source_by_key[key] = (index, item)
    expected_set = set(expected_keys)
    observed_set = set(source_by_key)
    if expected_set != observed_set:
        raise AlignmentFailure(
            f"audio-pair key sets differ: missing={len(expected_set - observed_set)} extra={len(observed_set - expected_set)}"
        )
    aligned = [source_by_key[key][1] for key in expected_keys]
    source_indices = [source_by_key[key][0] for key in expected_keys]
    return aligned, {
        "rows": len(aligned),
        "paired_unique_audio_pairs": len(expected_set),
        "neutral_unique_audio_pairs": len(observed_set),
        "missing_audio_pairs": 0,
        "extra_audio_pairs": 0,
        "permutation_changed_rows": sum(index != source_index for index, source_index in enumerate(source_indices)),
        "identity_order": source_indices == list(range(len(source_indices))),
    }


def build_outputs(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    inputs = cfg["inputs"]
    paired_path = resolve(inputs["paired_manifest"])
    neutral_path = resolve(inputs["neutral_manifest"])
    paired = read_jsonl(paired_path)
    neutral = read_jsonl(neutral_path)
    expected = int(inputs["expected_rows"])
    if len(paired) != expected or len(neutral) != expected:
        raise AlignmentFailure("R2 input row count drift")
    aligned, audit = align_neutral_sources(paired, neutral, paired_path.parent, resolve(inputs["neutral_audio_root"]))
    rows: list[dict[str, Any]] = []
    wakes: dict[str, dict[str, Any]] = {}
    for pair, source in zip(paired, aligned, strict=True):
        row_id = str(pair["row_id"])
        wake = (paired_path.parent / str(pair["wake_audio_path"])).resolve()
        command = (paired_path.parent / str(pair["command_audio_path"])).resolve()
        wake_hash = str(pair["wake_sha256"]).upper()
        command_hash = str(pair["command_sha256"]).upper()
        wake_text = str(source["唤醒文本"])
        wake_key = "v48_wake_" + hashlib.sha256(f"{wake_hash}\0{wake_text}".encode("utf-8")).hexdigest()[:24]
        row = {
            "row_id": row_id,
            "wake_id": wake_key,
            "wake_audio": str(wake),
            "wake_audio_sha256": wake_hash,
            "wake_text": wake_text,
            "command_audio": str(command),
            "command_audio_sha256": command_hash,
        }
        rows.append(row)
        wake_row = {key: row[key] for key in ("wake_id", "wake_audio", "wake_audio_sha256", "wake_text")}
        prior = wakes.get(wake_key)
        if prior is not None and prior != wake_row:
            raise AlignmentFailure(f"wake-key collision: {wake_key}")
        wakes[wake_key] = wake_row
    forbidden = {str(value).lower() for value in parent.config()["forbidden_prediction_fields"]}
    hits = parent.forbidden_hits([*rows, *wakes.values()], forbidden)
    if hits:
        raise AlignmentFailure(f"R2 acoustic manifest contains forbidden fields: {hits}")
    audit["unique_wakes"] = len(wakes)
    audit["forbidden_field_hits"] = hits
    return rows, sorted(wakes.values(), key=lambda row: str(row["wake_id"])), audit


def audit_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    hashes: dict[str, str] = {}
    for label, path_key, hash_key in (
        ("parent protocol", "protocol", "protocol_sha256"),
        ("parent runner", "runner", "runner_sha256"),
        ("parent tests", "tests", "tests_sha256"),
        ("parent protocol freeze", "protocol_freeze_receipt", "protocol_freeze_receipt_sha256"),
        ("parent runner freeze", "runner_freeze_receipt", "runner_freeze_receipt_sha256"),
    ):
        hashes[label] = require_hash(resolve(cfg["parent"][path_key]), cfg["parent"][hash_key], label)
    no_go = read_json(resolve(cfg["parent"]["v1_no_go_receipt"]))
    if no_go.get("status") != "AUTORUN_STOPPED_ON_STAGE_FAILURE" or no_go.get("stage") != "prepare_a_acoustic":
        raise AlignmentFailure("parent alignment NO_GO receipt drift")
    for label, path_key, hash_key in (
        ("paired manifest", "paired_manifest", "paired_manifest_sha256"),
        ("neutral manifest", "neutral_manifest", "neutral_manifest_sha256"),
    ):
        hashes[label] = require_hash(resolve(cfg["inputs"][path_key]), cfg["inputs"][hash_key], label)
    for path, expected in cfg["protected_files"].items():
        hashes[f"protected {path}"] = require_hash(resolve(path), expected, f"protected {path}")
    rows, wakes, alignment = build_outputs(cfg)
    return {
        "status": "R2_AUDIO_HASH_ALIGNMENT_AUDIT_PASS",
        "hashes": hashes,
        "rows": len(rows),
        "unique_wakes": len(wakes),
        "alignment": alignment,
        "dataset_a_audio_access": 1,
        "dataset_a_label_access": 0,
        "dataset_a_evaluation_key_parsed": False,
    }


def control_root(cfg: dict[str, Any]) -> Path:
    return resolve(cfg["outputs"]["control_root"])


def output_root(cfg: dict[str, Any]) -> Path:
    return resolve(cfg["outputs"]["root"])


def freeze(cfg: dict[str, Any]) -> dict[str, Any]:
    audit = audit_inputs(cfg)
    implementation = cfg["implementation"]
    runner_hash = require_hash(resolve(implementation["runner"]), implementation["runner_sha256"], "R2 runner")
    tests_hash = require_hash(resolve(implementation["tests"]), implementation["tests_sha256"], "R2 tests")
    out = output_root(cfg)
    for key in ("manifest", "wake_manifest", "runtime_protocol", "prepare_receipt", "alignment_receipt"):
        if (out / cfg["outputs"][key]).exists():
            raise AlignmentFailure(f"R2 output exists before freeze: {out / cfg['outputs'][key]}")
    receipt = {
        "schema_version": 1,
        "artifact_type": "V48_V56_A_ALIGNMENT_R2_FREEZE_RECEIPT",
        "status": "R2_HASH_ALIGNMENT_RUNNER_AND_TESTS_FROZEN_BEFORE_DATASET_A_SUCCESSOR_PREDICTIONS",
        "created_at": utc_now(),
        "protocol": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
        "runner": {"path": str(RUNNER_PATH), "sha256": runner_hash},
        "tests": {"path": str(resolve(implementation["tests"])), "sha256": tests_hash},
        "parent_no_go": {"path": cfg["parent"]["v1_no_go_receipt"], "sha256": sha256_file(resolve(cfg["parent"]["v1_no_go_receipt"]))},
        "audit": audit,
        "dataset_a_audio_access": 1,
        "dataset_a_label_access": 0,
    }
    path = control_root(cfg) / cfg["outputs"]["freeze_receipt"]
    write_json(path, receipt)
    return receipt


def require_frozen(cfg: dict[str, Any]) -> dict[str, Any]:
    path = control_root(cfg) / cfg["outputs"]["freeze_receipt"]
    receipt = read_json(path)
    if receipt.get("status") != "R2_HASH_ALIGNMENT_RUNNER_AND_TESTS_FROZEN_BEFORE_DATASET_A_SUCCESSOR_PREDICTIONS":
        raise AlignmentFailure("R2 freeze status drift")
    require_hash(CONFIG_PATH, receipt["protocol"]["sha256"], "frozen R2 protocol")
    require_hash(RUNNER_PATH, receipt["runner"]["sha256"], "frozen R2 runner")
    require_hash(resolve(cfg["implementation"]["tests"]), receipt["tests"]["sha256"], "frozen R2 tests")
    return receipt


def prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    frozen = require_frozen(cfg)
    audit = audit_inputs(cfg)
    rows, wakes, alignment = build_outputs(cfg)
    out = output_root(cfg)
    manifest_path = out / cfg["outputs"]["manifest"]
    wakes_path = out / cfg["outputs"]["wake_manifest"]
    runtime_path = out / cfg["outputs"]["runtime_protocol"]
    manifest_hash = write_jsonl(manifest_path, rows)
    wake_hash = write_jsonl(wakes_path, wakes)
    runtime = parent._a_runtime_config(parent.config())
    runtime_hash = write_json(runtime_path, runtime)
    alignment_receipt = {
        "schema_version": 1,
        "artifact_type": "DATASET_A_NEUTRAL_AUDIO_HASH_ALIGNMENT_R2_RECEIPT",
        "status": "ONE_TO_ONE_WAKE_COMMAND_SHA256_JOIN_COMPLETE_WITHOUT_LABELS",
        "created_at": utc_now(),
        "join_key": list(cfg["join"]["key"]),
        "alignment": alignment,
        "paired_manifest_sha256": cfg["inputs"]["paired_manifest_sha256"],
        "neutral_manifest_sha256": cfg["inputs"]["neutral_manifest_sha256"],
        "output_manifest": {"path": str(manifest_path), "sha256": manifest_hash},
        "dataset_a_audio_access": 1,
        "dataset_a_label_access": 0,
        "dataset_a_evaluation_key_parsed": False,
        "r2_freeze_receipt_sha256": sha256_file(control_root(cfg) / cfg["outputs"]["freeze_receipt"]),
    }
    alignment_path = out / cfg["outputs"]["alignment_receipt"]
    alignment_hash = write_json(alignment_path, alignment_receipt)
    receipt = {
        "schema_version": 1,
        "artifact_type": "V48_V56_A_ACOUSTIC_PREPARE_RECEIPT",
        "status": "FULL_A_NEUTRAL_ACOUSTIC_MANIFEST_PREPARED_WITHOUT_LABELS_VIA_R2_HASH_ALIGNMENT",
        "created_at": utc_now(),
        "rows": len(rows),
        "unique_wakes": len(wakes),
        "manifest": {"path": str(manifest_path), "sha256": manifest_hash},
        "wake_manifest": {"path": str(wakes_path), "sha256": wake_hash},
        "runtime_protocol": {"path": str(runtime_path), "sha256": runtime_hash},
        "alignment_receipt": {"path": str(alignment_path), "sha256": alignment_hash},
        "repair_lineage": {
            "r2_protocol_sha256": frozen["protocol"]["sha256"],
            "r2_runner_sha256": frozen["runner"]["sha256"],
            "r2_tests_sha256": frozen["tests"]["sha256"],
            "parent_v1_no_go_preserved": True
        },
        "dataset_a_audio_access": 1,
        "dataset_a_label_access": 0,
        "dataset_a_evaluation_key_parsed": False,
        "forbidden_field_hits": [],
        "protected_files": parent.master_protected_hashes(parent.master_config()),
        "successor_protocol_sha256": sha256_file(parent.CONFIG_PATH),
        "runner_sha256": sha256_file(RUNNER_PATH),
        "git": parent.git_state(),
    }
    write_json(out / cfg["outputs"]["prepare_receipt"], receipt)
    return receipt


def verify(cfg: dict[str, Any]) -> dict[str, Any]:
    require_frozen(cfg)
    out = output_root(cfg)
    receipt = read_json(out / cfg["outputs"]["prepare_receipt"])
    rows = read_jsonl(out / cfg["outputs"]["manifest"])
    wakes = read_jsonl(out / cfg["outputs"]["wake_manifest"])
    require_hash(out / cfg["outputs"]["manifest"], receipt["manifest"]["sha256"], "R2 A manifest")
    require_hash(out / cfg["outputs"]["wake_manifest"], receipt["wake_manifest"]["sha256"], "R2 wake manifest")
    require_hash(out / cfg["outputs"]["runtime_protocol"], receipt["runtime_protocol"]["sha256"], "R2 runtime")
    require_hash(out / cfg["outputs"]["alignment_receipt"], receipt["alignment_receipt"]["sha256"], "R2 alignment receipt")
    if len(rows) != int(cfg["inputs"]["expected_rows"]):
        raise AlignmentFailure("R2 output row count drift")
    if len({str(row["row_id"]) for row in rows}) != len(rows):
        raise AlignmentFailure("R2 output row IDs are not unique")
    forbidden = {str(value).lower() for value in parent.config()["forbidden_prediction_fields"]}
    hits = parent.forbidden_hits([*rows, *wakes], forbidden)
    if hits:
        raise AlignmentFailure(f"R2 verified artifacts contain forbidden fields: {hits}")
    return {
        "status": "R2_HASH_ALIGNED_A_MANIFEST_VERIFIED",
        "rows": len(rows),
        "unique_wakes": len(wakes),
        "forbidden_field_hits": hits,
        "dataset_a_label_access": 0,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "freeze", "prepare", "verify"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = config()
    if args.stage == "audit":
        result = audit_inputs(cfg)
    elif args.stage == "freeze":
        result = freeze(cfg)
    elif args.stage == "prepare":
        result = prepare(cfg)
    else:
        result = verify(cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
