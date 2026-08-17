"""V37e fresh speaker/file-disjoint verification for V28r + Qwen rescue."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time
from typing import Any

import numpy as np

from . import v28r_external_rule_family as v28r
from . import v37c_qwen_acoustic_likelihood as v37c
from .v25b_phase1_data import AudioStore, SourceCatalog, render_recipe
from .v37_qwen_acoustic_presence import (
    feature_rows,
    presence_metrics,
    read_json,
    read_jsonl,
    sha256_file,
    write_json_once,
    write_jsonl_once,
    writer_lock,
)
from .v37d_qwen_v28r_or_rescue import exact_v28r_rows


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "v37e_fresh_speaker_interference_test.json"
PROTOCOL_ID = "XH-202615-V37e-fresh-speaker-interference-test-v1"
CONDITIONS = ("target_only", "non_target_only", "target_plus_non_target")
TARGET_PRESENT = {"target_only", "target_plus_non_target"}
NON_TARGET = {"non_target_only", "target_plus_non_target"}
SEALED_FIELDS = {
    "case_id", "v28r_evidence", "v28r_raw_max", "v28r_presence",
    "qwen_log_odds", "qwen_presence", "combined_presence",
}


def cfg() -> dict[str, Any]:
    value = read_json(CONFIG_PATH)
    if value.get("protocol_id") != PROTOCOL_ID:
        raise RuntimeError("unexpected V37e protocol")
    return value


def root(config: dict[str, Any]) -> Path:
    path = Path(str(config["external_root"]))
    v28r.ensure_external_path(path)
    return path


def activate_v28r(config: dict[str, Any]) -> None:
    v28r.CONFIG_PATH = CONFIG_PATH
    v28r.PROTOCOL_ID = PROTOCOL_ID
    v28r.CONDITIONS = CONDITIONS
    v28r.TARGET_PRESENT = set(TARGET_PRESENT)
    v28r.NON_TARGET_CONDITIONS = set(NON_TARGET)
    v28r.NOISE_CONDITIONS = set()


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    observed = sha256_file(path)
    if observed != expected.upper():
        raise RuntimeError(f"{label} hash mismatch: {observed} != {expected}")


def protected(config: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for relative, expected in config["protected_files"].items():
        path = ROOT / relative
        require_hash(path, str(expected), f"protected {relative}")
        output[relative] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    return output


def prior_speakers(config: dict[str, Any]) -> set[str]:
    speakers: set[str] = set()
    for spec in config["prior_speaker_manifests"]:
        path = Path(str(spec["path"]))
        require_hash(path, str(spec["sha256"]), "prior speaker manifest")
        for row in read_jsonl(path):
            speakers.add(str(row["target_speaker_id"]))
            for key in ("enrollment", "wrong_enrollment", "target", "non_target"):
                payload = row.get(key)
                if isinstance(payload, dict) and payload.get("speaker_id"):
                    speakers.add(str(payload["speaker_id"]))
    return speakers


def freeze(_: argparse.Namespace) -> None:
    config = cfg()
    activate_v28r(config)
    output = root(config)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    with writer_lock(output):
        fixed = v28r.validate_fixed_inputs(config)
        manifest = read_json(v28r.split_manifest_path(config))
        catalog = SourceCatalog(manifest)
        blocked, blocked_counts = v28r.blocked_payload_keys(config, catalog)
        old_speakers = prior_speakers(config)
        excluded = set(config["fixed_cohort"]["speakers"]) | old_speakers
        groups = v28r.speaker_groups(catalog, blocked, excluded)
        ordered = sorted(groups, key=lambda speaker: (-len(groups[speaker]), speaker))
        count = int(config["recipe"]["speaker_count"])
        speakers = ordered[:count]
        if len(speakers) != count:
            raise RuntimeError(f"fresh speaker capacity {len(speakers)} < {count}")
        available_counts = {speaker: len(groups[speaker]) for speaker in speakers}
        if min(available_counts.values()) < 300:
            raise RuntimeError("selected fresh speaker has fewer than 300 unused files")
        used_speech: set[str] = set()
        used_rir: set[str] = set()
        recipes = v28r.build_split_recipes(
            "fresh_test", speakers, groups, catalog, config, blocked,
            used_speech, used_rir, {}, 0,
        )
        for row in recipes:
            row["label_method"] = "external_source_waveform_v37e_fresh_speaker_interference_v1"
        expected_rows = len(CONDITIONS) * int(config["recipe"]["count_per_condition"])
        if len(recipes) != expected_rows:
            raise RuntimeError("fresh recipe row count mismatch")
        if Counter(str(row["condition"]) for row in recipes) != Counter({name: 640 for name in CONDITIONS}):
            raise RuntimeError("fresh condition balance mismatch")
        if any(str(row["target_speaker_id"]) in old_speakers for row in recipes):
            raise RuntimeError("historical speaker leaked into fresh recipes")
        store = AudioStore(v28r.source_root(config), cache_bytes=0)
        recipe_path = output / "recipes_fresh_test.jsonl"
        recipe_hash = write_jsonl_once(recipe_path, recipes)
        source_rows = v28r.source_manifest_rows(recipes, store)
        source_path = output / "source_manifest_fresh_test.jsonl"
        source_hash = write_jsonl_once(source_path, source_rows)
        write_json_once(output / "protocol_freeze_receipt.json", {
            "artifact_type": "v37e_fresh_recipe_freeze",
            "protocol_id": PROTOCOL_ID,
            "status": "FROZEN_EXTERNAL_RULE_FAMILY",
            "created_at": v28r.utc_now(),
            "dataset_a_access_count": 0,
            "fresh_scope": config["boundaries"]["fresh_test_scope"],
            "historical_speakers_excluded": len(old_speakers),
            "selected_speakers": speakers,
            "selected_speaker_count": len(speakers),
            "available_file_counts": available_counts,
            "unique_speech_files": len(used_speech),
            "prior_payloads_blocked": len(blocked),
            "blocked_counts": blocked_counts,
            "recipes": {"path": str(recipe_path), "sha256": recipe_hash, "rows": len(recipes)},
            "source_manifest": {"path": str(source_path), "sha256": source_hash, "rows": len(source_rows)},
            "config": {"path": str(CONFIG_PATH), "sha256": sha256_file(CONFIG_PATH)},
            "source": {"path": str(Path(__file__)), "sha256": sha256_file(Path(__file__))},
            "fixed_inputs": fixed,
            "protected_files": protected(config),
            "git": v28r.git_state(),
        })


def materialize(_: argparse.Namespace) -> None:
    config = cfg()
    activate_v28r(config)
    output = root(config)
    freeze_receipt = read_json(output / "protocol_freeze_receipt.json")
    if freeze_receipt.get("status") != "FROZEN_EXTERNAL_RULE_FAMILY":
        raise RuntimeError("fresh recipes are not frozen")
    receipt_path = output / "materialize_receipt.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    with writer_lock(output):
        recipes = read_jsonl(output / "recipes_fresh_test.jsonl")
        store = AudioStore(v28r.source_root(config), cache_bytes=256 * 1024 * 1024)
        window = int(round(float(config["speaker_gate"]["window_seconds"]) * v28r.SAMPLE_RATE))
        hop = int(round(float(config["speaker_gate"]["hop_seconds"]) * v28r.SAMPLE_RATE))
        mixtures: list[dict[str, Any]] = []
        windows: list[dict[str, Any]] = []
        inference: list[dict[str, Any]] = []
        for index, recipe in enumerate(recipes):
            case_id = f"dev_case_{index:04d}"
            raw_case_id = f"case_{index:04d}"
            rendered = render_recipe(recipe, store)
            mixture = np.asarray(rendered["mixture"], dtype=np.float32)
            mixture_path = output / "materialized" / "dev" / "mixtures" / f"{case_id}.wav"
            v28r.write_wav(mixture_path, mixture)
            starts = v28r.fixed_window_starts(int(mixture.size), window, hop)
            for window_index, start in enumerate(starts):
                stop = min(start + window, int(mixture.size))
                value = mixture[start:stop]
                if value.size < window:
                    value = np.pad(value, (0, window - value.size))
                path = output / "materialized" / "dev" / "windows" / case_id / f"window_{window_index:03d}.wav"
                v28r.write_wav(path, value)
                windows.append({
                    "case_id": case_id,
                    "window_index": window_index,
                    "path": str(path),
                    "sha256": sha256_file(path),
                    "start_sample": start,
                    "end_sample": stop,
                    "rms": float(np.sqrt(np.mean(np.square(value), dtype=np.float64))),
                    "peak": float(np.max(np.abs(value))) if value.size else 0.0,
                })
            mixtures.append({"case_id": case_id, "path": str(mixture_path), "sha256": sha256_file(mixture_path), "samples": int(mixture.size), "window_count": len(starts)})
            inference.append({
                "case_id": case_id,
                "raw_case_id": raw_case_id,
                "correct_embedding_key": v28r.payload_key(recipe["enrollment"]),
                "wrong_embedding_key": v28r.payload_key(recipe["wrong_enrollment"]),
            })
            if (index + 1) % 160 == 0 or index + 1 == len(recipes):
                print(f"V37e materialize {index + 1}/{len(recipes)}", flush=True)
        artifacts: dict[str, Any] = {}
        for name, rows in (("mixture_manifest", mixtures), ("window_manifest", windows), ("inference_manifest", inference)):
            path = output / "manifests" / "dev" / f"{name}.jsonl"
            digest = write_jsonl_once(path, rows)
            artifacts[name] = {"path": str(path), "sha256": digest, "rows": len(rows)}
        write_json_once(receipt_path, {
            "artifact_type": "v37e_fresh_materialization",
            "protocol_id": PROTOCOL_ID,
            "status": "FRESH_TEST_MATERIALIZED",
            "created_at": v28r.utc_now(),
            "dataset_a_access_count": 0,
            "recipe": freeze_receipt["recipes"],
            "manifests": artifacts,
            "windowing": {"sample_rate": v28r.SAMPLE_RATE, "window_samples": window, "hop_samples": hop},
            "labels_joined": False,
            "audio_cache": store.cache_stats(),
            "protected_files": protected(config),
            "git": v28r.git_state(),
        })


def smoke(args: argparse.Namespace) -> None:
    config = cfg()
    activate_v28r(config)
    v28r.run_smoke(args)


def raw(args: argparse.Namespace) -> None:
    config = cfg()
    activate_v28r(config)
    v28r.raw_split("dev", args)


def prepare_qwen(_: argparse.Namespace) -> None:
    config = cfg()
    output = root(config)
    raw_receipt_path = output / "raw" / "dev" / "raw_receipt.json"
    if not raw_receipt_path.is_file():
        raise RuntimeError("sealed CAM++ raw receipt required")
    if (output / "prepare_receipt.json").exists():
        raise FileExistsError("Qwen preparation already exists")
    with writer_lock(output):
        raw_receipt = read_json(raw_receipt_path)
        if raw_receipt.get("labels_joined") is not False:
            raise RuntimeError("fresh CAM++ raw is not label-free")
        raw_path = Path(str(raw_receipt["raw"]["path"]))
        require_hash(raw_path, str(raw_receipt["raw"]["sha256"]), "fresh CAM++ raw")
        examples = config["qwen"]["calibration_examples"]
        require_hash(Path(str(examples["path"])), str(examples["sha256"]), "Qwen calibration examples")
        features = feature_rows(raw_path)
        feature_path = output / "test_features_neutral.jsonl"
        feature_hash = write_jsonl_once(feature_path, features)
        threshold = float(config["decision_rule"]["qwen_log_odds_threshold"])
        write_json_once(output / "threshold_receipt.json", {
            "artifact_type": "v37e_reused_external_qwen_threshold",
            "protocol_id": PROTOCOL_ID,
            "status": "EXTERNAL_THRESHOLD_REUSED_BEFORE_FRESH_TEST_SCORE",
            "created_at": v28r.utc_now(),
            "dataset_a_access_count": 0,
            "fresh_recipe_labels_read": False,
            "threshold": threshold,
            "source_threshold_receipt": {
                "path": "D:/XH-202615_V37_qwen_acoustic_gate/likelihood_pilot_v1/threshold_receipt.json",
                "sha256": "6D50135E0523D1D40A80B38B1B11DCF4953576D6D6ED19591238C8BEA298B160"
            }
        })
        write_json_once(output / "prepare_receipt.json", {
            "artifact_type": "v37e_qwen_neutral_prepare",
            "protocol_id": PROTOCOL_ID,
            "status": "FRESH_QWEN_INPUTS_FROZEN",
            "created_at": v28r.utc_now(),
            "dataset_a_access_count": 0,
            "fresh_recipe_labels_read": False,
            "raw_receipt_sha256": sha256_file(raw_receipt_path),
            "neutral_features": {"path": str(feature_path), "sha256": feature_hash, "rows": len(features)},
            "config_sha256": sha256_file(CONFIG_PATH),
            "source_sha256": sha256_file(Path(__file__)),
            "protected_files": protected(config),
            "git": v28r.git_state(),
        })


def qwen_scoring_config(config: dict[str, Any]) -> dict[str, Any]:
    output = root(config)
    prepared = read_json(output / "prepare_receipt.json")
    return {
        "protocol_id": PROTOCOL_ID,
        "output_root": str(output),
        "inputs": {
            "calibration_examples": config["qwen"]["calibration_examples"],
            "test_features_neutral": prepared["neutral_features"],
        },
        "model": config["qwen"]["model"],
        "scoring": config["qwen"]["scoring"],
        "protected_files": config["protected_files"],
    }


def score_qwen(_: argparse.Namespace) -> None:
    config = cfg()
    scoring = qwen_scoring_config(config)
    old_cfg = v37c.cfg
    try:
        v37c.cfg = lambda: scoring
        v37c.score_split("test")
    finally:
        v37c.cfg = old_cfg


def seal_combination(_: argparse.Namespace) -> None:
    config = cfg()
    output = root(config)
    score_receipt_path = output / "test_score_receipt.json"
    if not score_receipt_path.is_file():
        raise RuntimeError("sealed fresh Qwen scores required")
    destination = output / "fresh_combined_predictions.jsonl"
    if destination.exists() or (output / "combination_receipt.json").exists():
        raise FileExistsError("fresh combination already sealed")
    with writer_lock(output):
        score_receipt = read_json(score_receipt_path)
        if score_receipt.get("test_labels_read") is not False:
            raise RuntimeError("fresh Qwen scores are not label-free")
        raw_receipt = read_json(output / "raw" / "dev" / "raw_receipt.json")
        raw_path = Path(str(raw_receipt["raw"]["path"]))
        rule = config["decision_rule"]
        base_rows = exact_v28r_rows(raw_path, float(rule["v28r_threshold"]), float(rule["v28r_raw_floor"]))
        qwen_rows = read_jsonl(output / "test_scores.jsonl")
        if len(base_rows) != 1920 or len(qwen_rows) != 1920:
            raise RuntimeError("fresh score row count mismatch")
        rows: list[dict[str, Any]] = []
        for base, qwen in zip(base_rows, qwen_rows, strict=True):
            if base["case_id"] != qwen["case_id"]:
                raise RuntimeError("fresh ids are misaligned")
            q_presence = int(float(qwen["log_odds"]) >= float(rule["qwen_log_odds_threshold"]))
            if q_presence != int(qwen["presence"]):
                raise RuntimeError("fresh Qwen threshold mismatch")
            base_presence = int(bool(base["presence"]))
            rows.append({
                "case_id": base["case_id"],
                "v28r_evidence": round(float(base["evidence"]), 10),
                "v28r_raw_max": round(float(base["raw_max"]), 10),
                "v28r_presence": base_presence,
                "qwen_log_odds": float(qwen["log_odds"]),
                "qwen_presence": q_presence,
                "combined_presence": int(bool(base_presence or q_presence)),
            })
        digest = write_jsonl_once(destination, rows)
        write_json_once(output / "combination_receipt.json", {
            "artifact_type": "v37e_fresh_label_free_combination",
            "protocol_id": PROTOCOL_ID,
            "status": "FRESH_COMBINATION_SEALED_BEFORE_RECIPE_LABEL_JOIN",
            "created_at": v28r.utc_now(),
            "dataset_a_access_count": 0,
            "fresh_recipe_labels_read": False,
            "decision_rule": rule,
            "predictions": {"path": str(destination), "sha256": digest, "rows": len(rows)},
            "counts": {
                "v28r_presence": sum(row["v28r_presence"] for row in rows),
                "qwen_presence": sum(row["qwen_presence"] for row in rows),
                "combined_presence": sum(row["combined_presence"] for row in rows),
                "qwen_only_rescues": sum(row["qwen_presence"] and not row["v28r_presence"] for row in rows),
            },
            "qwen_score_receipt_sha256": sha256_file(score_receipt_path),
            "raw_receipt_sha256": sha256_file(output / "raw" / "dev" / "raw_receipt.json"),
            "config_sha256": sha256_file(CONFIG_PATH),
            "source_sha256": sha256_file(Path(__file__)),
            "protected_files": protected(config),
            "git": v28r.git_state(),
        })


def predictions(rows: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    return [{"case_id": row["case_id"], "presence": int(row[field])} for row in rows]


def fresh_presence_metrics(prediction_rows: list[dict[str, Any]], recipes: list[dict[str, Any]]) -> dict[str, Any]:
    if len(prediction_rows) != len(recipes):
        raise RuntimeError("fresh prediction/recipe length mismatch")
    condition_counts: dict[str, dict[str, Any]] = {}
    target_present_rows = 0
    target_present_accepts = 0
    target_absent_rows = 0
    false_accepts = 0
    target_only_rows = 0
    target_only_accepts = 0
    complex_rows = 0
    complex_accepts = 0
    for prediction, recipe in zip(prediction_rows, recipes, strict=True):
        condition = str(recipe["condition"])
        target_present = bool(recipe["target_present"])
        accepted = int(bool(prediction["presence"]))
        details = condition_counts.setdefault(condition, {"rows": 0, "accepted": 0, "target_present": target_present})
        if bool(details["target_present"]) != target_present:
            raise RuntimeError(f"condition target-presence mismatch: {condition}")
        details["rows"] += 1
        details["accepted"] += accepted
        if target_present:
            target_present_rows += 1
            target_present_accepts += accepted
            if condition == "target_only":
                target_only_rows += 1
                target_only_accepts += accepted
            else:
                complex_rows += 1
                complex_accepts += accepted
        else:
            target_absent_rows += 1
            false_accepts += accepted
    return {
        "target_absent_rows": target_absent_rows,
        "false_accepts": false_accepts,
        "fpr": false_accepts / max(1, target_absent_rows),
        "fpr_cp_upper_95_one_sided": v28r.cp_upper(false_accepts, target_absent_rows),
        "target_present_rows": target_present_rows,
        "target_present_recall": target_present_accepts / max(1, target_present_rows),
        "target_only_recall": target_only_accepts / max(1, target_only_rows),
        "complex_target_present_recall": complex_accepts / max(1, complex_rows),
        "conditions": {
            name: {
                "rows": int(value["rows"]),
                "target_present": bool(value["target_present"]),
                "presence_rate": int(value["accepted"]) / max(1, int(value["rows"])),
                "false_accepts": None if bool(value["target_present"]) else int(value["accepted"]),
            }
            for name, value in sorted(condition_counts.items())
        },
    }


def evaluate(_: argparse.Namespace) -> None:
    config = cfg()
    output = root(config)
    combination_receipt = output / "combination_receipt.json"
    if not combination_receipt.is_file():
        raise RuntimeError("sealed fresh combination required")
    if (output / "evaluation_receipt.json").exists():
        raise FileExistsError("fresh evaluation already exists")
    with writer_lock(output):
        rows = read_jsonl(output / "fresh_combined_predictions.jsonl")
        if len(rows) != 1920 or any(set(row) != SEALED_FIELDS for row in rows):
            raise RuntimeError("fresh sealed schema mismatch")
        recipes = read_jsonl(output / "recipes_fresh_test.jsonl")
        baseline = fresh_presence_metrics(predictions(rows, "v28r_presence"), recipes)
        qwen = fresh_presence_metrics(predictions(rows, "qwen_presence"), recipes)
        combined = fresh_presence_metrics(predictions(rows, "combined_presence"), recipes)
        rescued_present = sum(
            not bool(row["v28r_presence"]) and bool(row["qwen_presence"]) and bool(recipe["target_present"])
            for row, recipe in zip(rows, recipes, strict=True)
        )
        gates_cfg = config["fresh_gates"]
        gates = {
            "cp_upper_le_0_01": combined["fpr_cp_upper_95_one_sided"] <= float(gates_cfg["target_absent_cp_upper_95_max"]),
            "no_added_false_accepts": combined["false_accepts"] - baseline["false_accepts"] <= int(gates_cfg["maximum_added_false_accepts_vs_v28r"]),
            "rescued_target_present_ge_10": rescued_present >= int(gates_cfg["minimum_rescued_target_present"]),
            "target_only_not_below_v28r": combined["target_only_recall"] >= baseline["target_only_recall"],
            "complex_not_below_v28r": combined["complex_target_present_recall"] >= baseline["complex_target_present_recall"],
        }
        decision = "GO_TO_PRE_REGISTERED_A_SHADOW_PREP" if all(gates.values()) else "NO_GO_V37E_FRESH_SPEAKER_GATE"
        receipt = {
            "artifact_type": "v37e_fresh_speaker_interference_evaluation",
            "protocol_id": PROTOCOL_ID,
            "status": decision,
            "decision": decision,
            "created_at": v28r.utc_now(),
            "dataset_a_access_count": 0,
            "fresh_test_scope": config["boundaries"]["fresh_test_scope"],
            "recipe_labels_joined_only_after_combination_seal": True,
            "v28r": baseline,
            "qwen_likelihood": qwen,
            "combined_or_rescue": combined,
            "rescued_target_present": rescued_present,
            "delta_vs_v28r": {
                "false_accepts": combined["false_accepts"] - baseline["false_accepts"],
                "target_only_recall": combined["target_only_recall"] - baseline["target_only_recall"],
                "complex_target_present_recall": combined["complex_target_present_recall"] - baseline["complex_target_present_recall"],
            },
            "gates": gates,
            "combination_receipt_sha256": sha256_file(combination_receipt),
            "recipe_sha256": sha256_file(output / "recipes_fresh_test.jsonl"),
            "config_sha256": sha256_file(CONFIG_PATH),
            "source_sha256": sha256_file(Path(__file__)),
            "prior_engineering_failure_receipt": {
                "path": str(output / "EVALUATION_CODE_FAILURE_RECEIPT.json"),
                "sha256": sha256_file(output / "EVALUATION_CODE_FAILURE_RECEIPT.json")
            },
            "protected_files": protected(config),
            "git": v28r.git_state(),
        }
        write_json_once(output / "evaluation_receipt.json", receipt)
        report = (
            "# V37e fresh 说话人干扰集结果\n\n"
            f"- 结论：`{decision}`\n"
            f"- V28r：FPR `{baseline['fpr']:.6f}` ({baseline['false_accepts']}/{baseline['target_absent_rows']})，"
            f"target-only `{baseline['target_only_recall']:.6f}`，complex `{baseline['complex_target_present_recall']:.6f}`。\n"
            f"- OR rescue：FPR `{combined['fpr']:.6f}` ({combined['false_accepts']}/{combined['target_absent_rows']})，"
            f"target-only `{combined['target_only_recall']:.6f}`，complex `{combined['complex_target_present_recall']:.6f}`，救援正例 `{rescued_present}`。\n"
            "- 限定：24 名全新说话人、文件隔离、无噪声/无 RIR；Dataset A access=0。\n"
        )
        path = output / "REPORT.md"
        if path.exists():
            raise FileExistsError(path)
        path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "materialize", "smoke", "raw", "prepare-qwen", "score-qwen", "seal-combination", "evaluate"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    started = time.monotonic()
    if args.command == "freeze":
        freeze(args)
    elif args.command == "materialize":
        materialize(args)
    elif args.command == "smoke":
        smoke(args)
    elif args.command == "raw":
        raw(args)
    elif args.command == "prepare-qwen":
        prepare_qwen(args)
    elif args.command == "score-qwen":
        score_qwen(args)
    elif args.command == "seal-combination":
        seal_combination(args)
    else:
        evaluate(args)
    print(f"V37e {args.command} completed in {time.monotonic() - started:.3f}s", flush=True)


if __name__ == "__main__":
    main()
