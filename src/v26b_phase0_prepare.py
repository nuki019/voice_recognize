"""Create and freeze the V26b non-A TSE/PSE pilot recipe.

Only external speaker-disjoint manifests and audio file metadata are read.
This module never imports ``src.infer``, opens Dataset A, loads a model, or
generates waveforms.  The recipe is frozen before any future model access.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


SUCCESSOR_DATASET = "librispeech_slr12_train_clean_100"
NOISE_DATASET = "musan_slr17"
RIR_DATASET = "rirs_noises_slr28"
PRESENT_MODES = ("correct", "wrong", "random", "zero")
ABSENT_MODES = ("wrong", "random", "zero", "wrong")
OVERLAPS = (25, 50, 75, 100)
LEVELS = (-5, 0, 5)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def stable_int(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number} is not an object")
        rows.append(value)
    return rows


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def canonical_jsonl(rows: Iterable[dict[str, Any]]) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_jsonl(rows)
    target.write_text(payload, encoding="utf-8")
    return sha256_file(target)


def resolve_payload_path(payload: dict[str, Any] | None, successor_root: Path, external_root: Path) -> Path | None:
    if not payload:
        return None
    dataset_id = str(payload.get("dataset_id", ""))
    relative = Path(str(payload.get("path", "")))
    if dataset_id == SUCCESSOR_DATASET:
        return successor_root / "phase2" / "source_audio" / dataset_id / relative
    if dataset_id in {NOISE_DATASET, RIR_DATASET}:
        return external_root / "phase1" / "source_audio" / dataset_id / relative
    raise ValueError(f"unsupported external dataset: {dataset_id}")


def payload_from(row: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = row.get(key)
    return copy.deepcopy(value) if isinstance(value, dict) else None


def unique_payloads(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    result: list[dict[str, Any]] = []
    for row in rows:
        for key in ("target", "enrollment", "non_target"):
            value = payload_from(row, key)
            if not value or value.get("dataset_id") != SUCCESSOR_DATASET:
                continue
            identity = (str(value.get("speaker_id")), str(value.get("utterance_id")))
            if identity in seen:
                continue
            seen.add(identity)
            result.append(value)
    result.sort(key=lambda item: (str(item.get("speaker_id")), str(item.get("utterance_id"))))
    return result


def select_enrollment(
    mode: str,
    target_speaker: str | None,
    base_enrollment: dict[str, Any] | None,
    pool: list[dict[str, Any]],
    recipe_id: str,
) -> dict[str, Any] | None:
    if mode == "zero":
        return None
    if mode == "correct":
        if target_speaker is None:
            raise ValueError("correct enrollment is undefined for target-absent recipe")
        if base_enrollment and str(base_enrollment.get("speaker_id")) == target_speaker:
            return copy.deepcopy(base_enrollment)
        matching = [item for item in pool if str(item.get("speaker_id")) == target_speaker]
        if not matching:
            raise ValueError(f"no correct enrollment for speaker {target_speaker}")
        return copy.deepcopy(matching[0])

    candidates = [item for item in pool if str(item.get("speaker_id")) != str(target_speaker)]
    if not candidates:
        raise ValueError(f"no decoy enrollment for target speaker {target_speaker}")
    if mode == "wrong":
        return copy.deepcopy(candidates[0])
    if mode == "random":
        return copy.deepcopy(candidates[stable_int(recipe_id, mode) % len(candidates)])
    raise ValueError(f"unsupported enrollment mode: {mode}")


def source_paths(row: dict[str, Any], successor_root: Path, external_root: Path) -> list[str]:
    payloads = [row.get("target"), row.get("non_target"), row.get("noise"), row.get("rir"), row.get("enrollment")]
    paths: list[str] = []
    for payload in payloads:
        path = resolve_payload_path(payload, successor_root, external_root)
        if path is not None:
            paths.append(str(path.resolve()))
    return sorted(set(paths))


def make_record(
    base: dict[str, Any],
    index: int,
    condition: str,
    mode: str,
    enrollment_pool: list[dict[str, Any]],
    successor_root: Path,
    external_root: Path,
) -> dict[str, Any]:
    record = copy.deepcopy(base)
    record.pop("label_method", None)
    recipe_id = f"v26b_{index:04d}_{condition}_{mode}"
    target = payload_from(base, "target")
    target_speaker = str(target.get("speaker_id")) if target else None
    base_enrollment = payload_from(base, "enrollment")
    enrollment = select_enrollment(mode, target_speaker, base_enrollment, enrollment_pool, recipe_id)
    target_present = target is not None
    if condition == "target_absent":
        target_present = False
        target = None
        record["target"] = None
        record["target_duration_s"] = None
        record["target_start_s"] = None
    else:
        record["target"] = target

    record.update(
        {
            "schema_version": 2,
            "recipe_id": recipe_id,
            "base_recipe_id": str(base.get("recipe_id")),
            "protocol_id": "XH-202615-V26b-Phase0",
            "split": "successor_holdout",
            "condition": condition,
            "target_present": target_present,
            "enrollment_mode": mode,
            "enrollment_semantics": "correct_target" if mode == "correct" else ("missing" if mode == "zero" else "decoy"),
            "enrollment": enrollment,
            "overlap_percent": 0 if not target_present or condition == "target_only" else OVERLAPS[index % len(OVERLAPS)],
            "sir_db": None,
            "snr_db": None,
            "render_plan": {
                "sample_rate_hz": 16000,
                "target_gain_reference_db": 0.0,
                "speech_interference_sir_db": None,
                "environment_noise_snr_db": None,
                "rendered_before_freeze": False,
            },
            "dataset_a_accessed": False,
        }
    )
    if target_present and condition in {"target_plus_non_target", "target_plus_non_target_plus_noise"}:
        record["sir_db"] = LEVELS[index % len(LEVELS)]
        record["render_plan"]["speech_interference_sir_db"] = record["sir_db"]
    if target_present and condition in {"target_plus_noise", "target_plus_non_target_plus_noise"}:
        record["snr_db"] = LEVELS[(index + 1) % len(LEVELS)]
        record["render_plan"]["environment_noise_snr_db"] = record["snr_db"]
    if condition == "target_absent":
        record["overlap_percent"] = 0
    record["source_paths"] = source_paths(record, successor_root, external_root)
    return record


def validate_rows(rows: list[dict[str, Any]], successor_root: Path, external_root: Path) -> dict[str, Any]:
    if len(rows) != 512:
        raise ValueError(f"expected 512 V26b recipes, got {len(rows)}")
    ids = [str(row["recipe_id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("recipe ids are not unique")
    forbidden_keys = {"label", "label_method", "cer", "ref_chars", "reference_text", "识别文本"}
    for row in rows:
        encoded = json.dumps(row, ensure_ascii=False).lower()
        if any(key in row for key in forbidden_keys) or "dataseta" in encoded:
            raise ValueError(f"forbidden/local field found in {row['recipe_id']}")
        for path in row["source_paths"]:
            if not Path(path).is_file():
                raise FileNotFoundError(f"missing external source for {row['recipe_id']}: {path}")
        if row["target_present"] and row["condition"] != "target_absent":
            target_speaker = str(row["target"]["speaker_id"])
            if row["enrollment_mode"] == "correct" and str(row["enrollment"]["speaker_id"]) != target_speaker:
                raise ValueError(f"correct enrollment mismatch in {row['recipe_id']}")
            if row["enrollment_mode"] in {"wrong", "random"} and row["enrollment"] and str(row["enrollment"]["speaker_id"]) == target_speaker:
                raise ValueError(f"decoy enrollment matches target in {row['recipe_id']}")
    condition_counts = Counter(str(row["condition"]) for row in rows)
    mode_counts = Counter(str(row["enrollment_mode"]) for row in rows)
    overlap_counts = Counter(str(row["overlap_percent"]) for row in rows if row["condition"] != "target_only")
    sir_counts = Counter(str(row["sir_db"]) for row in rows if row["sir_db"] is not None)
    snr_counts = Counter(str(row["snr_db"]) for row in rows if row["snr_db"] is not None)
    return {
        "rows": len(rows),
        "unique_recipe_ids": len(set(ids)),
        "condition_counts": dict(sorted(condition_counts.items())),
        "enrollment_mode_counts": dict(sorted(mode_counts.items())),
        "overlap_counts": dict(sorted(overlap_counts.items())),
        "sir_counts": dict(sorted(sir_counts.items())),
        "snr_counts": dict(sorted(snr_counts.items())),
        "source_paths": len({path for row in rows for path in row["source_paths"]}),
        "dataset_a_accessed": False,
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    successor_root = Path(args.successor_root)
    external_root = Path(args.external_root)
    base_path = successor_root / "phase2" / "successor_mixture_recipes.jsonl"
    source_manifest = successor_root / "source_file_manifest.jsonl"
    holdout_manifest = successor_root / "successor_holdout_manifest.json"
    freeze_source = successor_root / "phase2" / "successor_recipe_freeze_receipt.json"
    if not base_path.is_file() or not source_manifest.is_file() or not holdout_manifest.is_file():
        raise FileNotFoundError("frozen external successor holdout inputs are incomplete")
    base_rows = read_jsonl(base_path)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in base_rows:
        groups[str(row.get("condition"))].append(row)
    required = {
        "target_only": 64,
        "target_plus_non_target": 128,
        "target_plus_noise": 64,
        "target_plus_non_target_plus_noise": 128,
        "non_target_only": 64,
        "noise_only": 64,
    }
    for condition, count in required.items():
        if len(groups[condition]) < count:
            raise ValueError(f"frozen pool {condition} has only {len(groups[condition])} rows")
    enrollment_pool = unique_payloads(base_rows)
    rows: list[dict[str, Any]] = []
    index = 0
    for condition, count in required.items():
        target_condition = "target_absent" if condition in {"non_target_only", "noise_only"} else condition
        modes = ABSENT_MODES if target_condition == "target_absent" else PRESENT_MODES
        for local_index, base in enumerate(groups[condition][:count]):
            mode = modes[local_index % len(modes)]
            rows.append(make_record(base, index, target_condition, mode, enrollment_pool, successor_root, external_root))
            index += 1
    validation = validate_rows(rows, successor_root, external_root)
    output_root = Path(args.output_root)
    recipe_path = output_root / "v26b_pilot_recipes.jsonl"
    recipe_sha = write_jsonl(recipe_path, rows)
    listening_candidates = [
        Path("outputs/v25a/evaluation/all_models_common_errors.csv"),
        Path("outputs/v25a/evaluation/top50_listening.csv"),
    ]
    listening = []
    for path in listening_candidates:
        if path.is_file():
            listening.append({"path": str(path.resolve()), "sha256": sha256_file(path), "usage": "manual_audio_only_no_rule_generation"})
    source_info = {
        "successor_holdout_manifest": str(holdout_manifest.resolve()),
        "successor_holdout_manifest_sha256": sha256_file(holdout_manifest),
        "source_file_manifest": str(source_manifest.resolve()),
        "source_file_manifest_sha256": sha256_file(source_manifest),
        "source_recipe_freeze_receipt": str(freeze_source.resolve()),
        "source_recipe_freeze_receipt_sha256": sha256_file(freeze_source),
        "base_recipe_sha256": sha256_file(base_path),
        "source_audio_roots": {
            "speech": str((successor_root / "phase2" / "source_audio" / SUCCESSOR_DATASET).resolve()),
            "noise_rir": str((external_root / "phase1" / "source_audio").resolve()),
        },
    }
    write_json(output_root / "v26b_source_manifest.json", source_info | {"validation": validation})
    write_json(output_root / "v26b_listening_manifest.json", {"policy": "Do not read A labels or derive rules; listen only for overlap/noise attribution.", "files": listening})
    receipt = {
        "schema_version": 1,
        "protocol_id": "XH-202615-V26b-Phase0-recipe-freeze-20260810",
        "status": "FROZEN_V26B_NON_A_PILOT_RECIPES",
        "decision": "PENDING_PRIMARY_SOURCE_GATE",
        "recipe_path": str(recipe_path.resolve()),
        "recipe_sha256": recipe_sha,
        "recipe_count": len(rows),
        "recipe_validation": validation,
        "source": source_info,
        "model_access_before_freeze": {
            "tse_checkpoint_loaded": False,
            "asr_checkpoint_loaded": False,
            "src_infer_imported": False,
            "dataset_a_accessed": False,
            "waveforms_rendered": False,
        },
        "pilot": {"status": "not_run_until_primary_source_gate_passes", "raw_asr_text_frozen": False},
        "listening_manifest": str((output_root / "v26b_listening_manifest.json").resolve()),
    }
    write_json(output_root / "v26b_recipe_freeze_receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the V26b external non-A pilot recipe")
    parser.add_argument("--successor-root", default=r"D:\XH-202615_V25b_successor_holdout")
    parser.add_argument("--external-root", default=r"D:\XH-202615_V25b_external_data")
    parser.add_argument("--output-root", default=r"D:\XH-202615_V26b_phase0")
    args = parser.parse_args()
    result = build(args)
    print(json.dumps({"status": result["status"], "recipe_count": result["recipe_count"], "recipe_sha256": result["recipe_sha256"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
