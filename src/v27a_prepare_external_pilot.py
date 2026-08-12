#!/usr/bin/env python3
"""Freeze a speaker-disjoint, non-A external recipe for the V27a pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXTERNAL_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
DEFAULT_OUTPUT_ROOT = Path(r"D:\XH-202615_V27a_external_pilot")
DEFAULT_CONFIG = REPO_ROOT / "configs" / "v27a_external_pilot.json"
DEFAULT_SPLIT = REPO_ROOT / "configs" / "v25b_phase0_speaker_split_manifest.json"

CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest().upper()


def stable_int(*parts: object) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def canonical_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":")))
            handle.write("\n")
    return sha256_file(path)


def parse_reference_file(path: Path) -> dict[str, str]:
    references: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.strip().split()
            if not fields:
                continue
            filename = fields[0]
            # AISHELL-3 stores each Chinese character followed by pinyin.
            text = "".join(token for token in fields[1:] if CJK.search(token))
            if not text:
                continue
            if filename in references and references[filename] != text:
                raise RuntimeError(f"duplicate reference with mismatch at {path}:{line_number}: {filename}")
            references[filename] = text
    return references


def get_test_speakers(split_path: Path) -> list[str]:
    manifest = read_json(split_path)
    for source in manifest.get("source_manifests", []):
        if source.get("dataset_id") == "aishell3_slr93":
            speakers = source.get("speakers", {}).get("test", [])
            if not speakers:
                raise RuntimeError("AISHELL-3 test speaker split is empty")
            return sorted(str(value) for value in speakers)
    raise RuntimeError("AISHELL-3 source manifest is missing")


def build_aishell_rows(external_root: Path, test_speakers: list[str]) -> list[dict[str, Any]]:
    dataset_root = external_root / "source_audio" / "aishell3_slr93"
    wav_root = dataset_root / "test" / "wav"
    content_path = dataset_root / "test" / "content.txt"
    if not wav_root.is_dir() or not content_path.is_file():
        raise FileNotFoundError(f"AISHELL-3 test source incomplete under {dataset_root}")
    refs = parse_reference_file(content_path)
    files_by_name = {path.name: path for path in wav_root.rglob("*.wav")}
    rows: list[dict[str, Any]] = []
    test_speaker_set = set(test_speakers)
    for filename, text in sorted(refs.items()):
        path = files_by_name.get(filename)
        if path is None:
            raise RuntimeError(f"reference has no audio file: {filename}")
        speaker_id = path.parent.name
        if speaker_id not in test_speaker_set:
            continue
        relative = path.relative_to(external_root).as_posix()
        rows.append(
            {
                "dataset_id": "aishell3_slr93",
                "speaker_id": speaker_id,
                "utterance_id": path.stem,
                "source_relpath": relative,
                "reference": text,
            }
        )
    if len(rows) < 512:
        raise RuntimeError(f"too few AISHELL-3 test rows: {len(rows)}")
    if len({row["speaker_id"] for row in rows}) != len(test_speakers):
        raise RuntimeError("not every frozen AISHELL-3 test speaker has usable references")
    return rows


def list_sources(external_root: Path, relative_root: str, pattern: str) -> list[str]:
    root = external_root / relative_root
    paths = sorted(path for path in root.rglob(pattern) if path.is_file())
    if not paths:
        raise RuntimeError(f"no source files under {root}")
    return [path.relative_to(external_root).as_posix() for path in paths]


def pick_row(rows_by_speaker: dict[str, list[dict[str, Any]]], speaker_id: str, seed: int, avoid: str | None = None) -> dict[str, Any]:
    candidates = rows_by_speaker[speaker_id]
    if len(candidates) < 2 and avoid is not None:
        raise RuntimeError(f"speaker {speaker_id} has no distinct enrollment utterance")
    index = stable_int(seed, speaker_id, "utterance") % len(candidates)
    selected = candidates[index]
    if avoid is not None and selected["utterance_id"] == avoid:
        selected = candidates[(index + 1) % len(candidates)]
    return selected


def make_recipes(
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    noise_paths: list[str],
    rir_paths: list[str],
) -> list[dict[str, Any]]:
    conditions = config["conditions"]
    count = int(config["count_per_condition"])
    seed_name = str(config["seed"])
    rows_by_speaker: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_speaker.setdefault(str(row["speaker_id"]), []).append(row)
    for group in rows_by_speaker.values():
        group.sort(key=lambda value: str(value["utterance_id"]))
    # A target speaker needs two distinct utterances: one target and one
    # enrollment. Single-utterance speakers remain eligible as interferers.
    speakers = sorted(speaker for speaker, group in rows_by_speaker.items() if len(group) >= 2)
    if len(speakers) < 2:
        raise RuntimeError("fewer than two AISHELL-3 test speakers have two utterances")
    recipes: list[dict[str, Any]] = []
    for condition in conditions:
        name = str(condition["name"])
        for ordinal in range(count):
            seed = stable_int(seed_name, name, ordinal)
            target_speaker = speakers[seed % len(speakers)]
            target = pick_row(rows_by_speaker, target_speaker, seed, avoid=None)
            enrollment = pick_row(rows_by_speaker, target_speaker, stable_int(seed, "enrollment"), avoid=target["utterance_id"])
            other_index = stable_int(seed, "other_speaker") % (len(speakers) - 1)
            target_index = speakers.index(target_speaker)
            if other_index >= target_index:
                other_index += 1
            interferer_speaker = speakers[other_index]
            interferer = pick_row(rows_by_speaker, interferer_speaker, stable_int(seed, "interferer"), avoid=None)
            noise = None
            rir = None
            if condition.get("noise"):
                noise = noise_paths[stable_int(seed, "noise") % len(noise_paths)]
            if condition.get("rir"):
                rir = rir_paths[stable_int(seed, "rir") % len(rir_paths)]
            recipes.append(
                {
                    "schema_version": 1,
                    "protocol_id": config["protocol_id"],
                    "recipe_id": f"v27a_{len(recipes):04d}_{name}",
                    "condition": name,
                    "recipe_seed": seed,
                    "target": {**target, "role": "target"},
                    "enrollment": {**enrollment, "role": "enrollment"},
                    "interferer": {**interferer, "role": "non_target"},
                    "noise_relpath": noise,
                    "rir_relpath": rir,
                    "target_gain_db": float(condition["target_gain_db"]),
                    "overlap_percent": int(condition["overlap_percent"]),
                    "snr_db": condition["snr_db"],
                    "sir_db": condition["sir_db"],
                    "reference": target["reference"],
                    "speaker_cluster": target_speaker,
                    "target_present": True,
                    "a_label_oracle": False,
                }
            )
    return recipes


def collect_source_manifest(external_root: Path, recipes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    relative_paths: set[str] = set()
    for recipe in recipes:
        relative_paths.add(str(recipe["target"]["source_relpath"]))
        relative_paths.add(str(recipe["enrollment"]["source_relpath"]))
        relative_paths.add(str(recipe["interferer"]["source_relpath"]))
        if recipe.get("noise_relpath"):
            relative_paths.add(str(recipe["noise_relpath"]))
        if recipe.get("rir_relpath"):
            relative_paths.add(str(recipe["rir_relpath"]))
    manifest: list[dict[str, Any]] = []
    for relative in sorted(relative_paths):
        path = external_root / Path(relative)
        if not path.is_file():
            raise FileNotFoundError(path)
        manifest.append(
            {
                "relative_path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return manifest


def build_receipt(
    args: argparse.Namespace,
    config: dict[str, Any],
    split_path: Path,
    rows: list[dict[str, Any]],
    recipes: list[dict[str, Any]],
    source_manifest: list[dict[str, Any]],
    recipe_sha256: str,
    source_manifest_sha256: str,
) -> dict[str, Any]:
    phase1_root = args.external_root
    receipt_files = {}
    for name in ("phase1_freeze_receipt.json", "source_extract_receipt.json"):
        path = phase1_root / name
        if path.is_file():
            receipt_files[name] = {"path": str(path), "sha256": sha256_file(path)}
    license_files = {}
    for path in (
        phase1_root / "source_audio" / "aishell3_slr93" / "ReadMe.txt",
        phase1_root / "source_audio" / "musan_slr17" / "musan" / "README",
        phase1_root / "source_audio" / "rirs_noises_slr28" / "RIRS_NOISES" / "README",
    ):
        if path.is_file():
            license_files[str(path)] = sha256_file(path)
    return {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27a_external_source_and_recipe_freeze",
        "status": "FROZEN_EXTERNAL_RECIPE",
        "created_at": utc_now(),
        "candidate": "FireRedASR2-AED only",
        "model_search": False,
        "dataset_a_accessed": False,
        "training": False,
        "source": {
            "external_root": str(phase1_root),
            "split_manifest": str(split_path),
            "split_manifest_sha256": sha256_file(split_path),
            "aishell3_license": "Apache-2.0 (source manifest)",
            "musan_license": "CC-BY-4.0 (source manifest)",
            "rirs_noises_license": "Apache-2.0 (source manifest)",
            "phase1_receipts": receipt_files,
            "license_readmes": license_files,
            "speaker_policy": "AISHELL-3 test speakers only; target/enrollment same speaker; interferer different speaker",
        },
        "recipe": {
            "config": str(args.config),
            "config_sha256": sha256_file(args.config),
            "speaker_count": len({row["speaker_id"] for row in rows}),
            "source_reference_count": len(rows),
            "condition_count": len(config["conditions"]),
            "count_per_condition": int(config["count_per_condition"]),
            "recipe_count": len(recipes),
            "recipe_jsonl": str(args.output_root / "v27a_external_recipe.jsonl"),
            "recipe_sha256": recipe_sha256,
            "source_file_manifest": str(args.output_root / "v27a_external_source_files.jsonl"),
            "source_file_manifest_sha256": source_manifest_sha256,
            "mixture_waveforms_written": False,
        },
        "conditions": config["conditions"],
        "immutability": {
            "threshold_search": False,
            "a_label_search": False,
            "src_infer_imported": False,
            "run_final_modified": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-root", type=Path, default=DEFAULT_EXTERNAL_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    args = parser.parse_args()
    args.external_root = args.external_root.resolve()
    args.output_root = args.output_root.resolve()
    args.config = args.config.resolve()
    args.split_manifest = args.split_manifest.resolve()

    config = read_json(args.config)
    test_speakers = get_test_speakers(args.split_manifest)
    rows = build_aishell_rows(args.external_root, test_speakers)
    noise_paths = list_sources(args.external_root, "source_audio/musan_slr17/musan/noise", "*.wav")
    rir_paths = list_sources(args.external_root, "source_audio/rirs_noises_slr28/RIRS_NOISES/simulated_rirs", "*.wav")
    recipes = make_recipes(config, rows, noise_paths, rir_paths)
    expected_count = int(config["count_per_condition"]) * len(config["conditions"])
    if len(recipes) != expected_count:
        raise RuntimeError(f"recipe count mismatch: {len(recipes)} != {expected_count}")
    source_manifest = collect_source_manifest(args.external_root, recipes)

    args.output_root.mkdir(parents=True, exist_ok=True)
    recipe_path = args.output_root / "v27a_external_recipe.jsonl"
    source_manifest_path = args.output_root / "v27a_external_source_files.jsonl"
    recipe_sha256 = canonical_jsonl(recipe_path, recipes)
    source_manifest_sha256 = canonical_jsonl(source_manifest_path, source_manifest)
    receipt_path = args.output_root / "v27a_external_source_recipe_receipt.json"
    receipt = build_receipt(args, config, args.split_manifest, rows, recipes, source_manifest, recipe_sha256, source_manifest_sha256)
    if receipt_path.is_file():
        old = read_json(receipt_path)
        old_recipe = old.get("recipe", {}).get("recipe_sha256")
        if old_recipe and old_recipe != recipe_sha256:
            raise RuntimeError("frozen V27a recipe differs; refusing overwrite")
    write_json(receipt_path, receipt)
    receipt_sha256 = sha256_file(receipt_path)
    (args.output_root / "v27a_external_source_recipe_receipt.sha256").write_text(
        f"{receipt_sha256} *{receipt_path.name}\n", encoding="ascii"
    )
    print(json.dumps({
        "status": receipt["status"],
        "recipe_count": len(recipes),
        "speaker_count": len(test_speakers),
        "source_file_count": len(source_manifest),
        "recipe_sha256": recipe_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "receipt_sha256": receipt_sha256,
        "output_root": str(args.output_root),
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
