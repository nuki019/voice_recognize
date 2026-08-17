#!/usr/bin/env python3
"""Build a fresh V29 external wake-text enrollment dev/test protocol.

Only the externally licensed AISHELL-3 source audio and official transcripts
are read. Historical V25b predictions, labels, checkpoints and failure tables
are deliberately outside this script's input graph.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "v29_campaign" / "p1_external"
EXTERNAL_ROOT = Path(r"D:\XH-202615_V25b_external_data\phase1")
SOURCE_ROOT = EXTERNAL_ROOT / "source_audio" / "aishell3_slr93"
SPLIT_MANIFEST = REPO_ROOT / "configs" / "v25b_phase0_speaker_split_manifest.json"
DATA_MANIFEST = REPO_ROOT / "configs" / "v25b_phase0_external_data_manifest.json"

SEED = 20260815
PRESENT_ROWS = 600
ABSENT_ROWS = 600
ABSENT_WRONG_ENROLLMENT_ROWS = 300
ABSENT_NON_TARGET_ROWS = 300


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def stable_int(*parts: object) -> int:
    text = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def transcript_map() -> dict[str, str]:
    result: dict[str, str] = {}
    for partition in ("train", "test"):
        path = SOURCE_ROOT / partition / "content.txt"
        for line in path.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            filename, raw = line.split("\t", 1)
            text = "".join(char for char in raw if "\u4e00" <= char <= "\u9fff")
            if text:
                result[filename] = text
    return result


def source_records(speakers: set[str], transcripts: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = {speaker: [] for speaker in speakers}
    for partition in ("train", "test"):
        root = SOURCE_ROOT / partition / "wav"
        for speaker_dir in root.iterdir():
            if not speaker_dir.is_dir() or speaker_dir.name not in speakers:
                continue
            for audio in sorted(speaker_dir.glob("*.wav")):
                text = transcripts.get(audio.name, "")
                if len(text) < 3:
                    continue
                info = sf.info(audio)
                if info.frames <= 0 or info.samplerate <= 0:
                    continue
                records[speaker_dir.name].append(
                    {
                        "path": audio,
                        "speaker_id": speaker_dir.name,
                        "utterance_id": audio.stem,
                        "text": text,
                        "duration_s": round(float(info.frames / info.samplerate), 6),
                        "sample_rate": int(info.samplerate),
                    }
                )
    for speaker in records:
        records[speaker].sort(key=lambda row: stable_int(SEED, speaker, row["utterance_id"]))
    return records


def choose_enrollment(records: dict[str, list[dict[str, Any]]], speaker: str) -> dict[str, Any]:
    candidates = [row for row in records[speaker] if 0.8 <= row["duration_s"] <= 8.0]
    if not candidates:
        raise RuntimeError(f"no enrollment candidate for {speaker}")
    return candidates[0]


def mix_target_and_interferer(target: Path, interferer: Path, output: Path, sir_db: float = 0.0) -> None:
    target_audio, target_sr = sf.read(target, dtype="float32", always_2d=False)
    other_audio, other_sr = sf.read(interferer, dtype="float32", always_2d=False)
    if target_audio.ndim > 1:
        target_audio = target_audio.mean(axis=1)
    if other_audio.ndim > 1:
        other_audio = other_audio.mean(axis=1)
    if target_sr != other_sr:
        raise RuntimeError(f"sample-rate mismatch: {target} {target_sr} vs {interferer} {other_sr}")
    target_audio = np.asarray(target_audio, dtype=np.float32)
    other_audio = np.asarray(other_audio, dtype=np.float32)
    if other_audio.size < target_audio.size:
        repeats = int(math.ceil(target_audio.size / max(1, other_audio.size)))
        other_audio = np.tile(other_audio, repeats)
    other_audio = other_audio[: target_audio.size]
    target_audio = target_audio - float(target_audio.mean())
    other_audio = other_audio - float(other_audio.mean())
    target_rms = float(np.sqrt(np.mean(target_audio * target_audio)) + 1e-8)
    other_rms = float(np.sqrt(np.mean(other_audio * other_audio)) + 1e-8)
    scale = target_rms / (other_rms * (10.0 ** (sir_db / 20.0)))
    mixture = target_audio + other_audio * scale
    peak = float(np.max(np.abs(mixture))) if mixture.size else 0.0
    if peak > 0.98:
        mixture = mixture * (0.98 / peak)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, mixture.astype(np.float32), target_sr, subtype="PCM_16")


def choose_unique_command(
    pool: list[dict[str, Any]],
    used: set[str],
    forbidden_speaker: str | None = None,
) -> dict[str, Any]:
    for row in pool:
        key = str(row["path"].resolve())
        if key in used:
            continue
        if forbidden_speaker is not None and row["speaker_id"] == forbidden_speaker:
            continue
        used.add(key)
        return row
    raise RuntimeError("external source pool exhausted")


def build_split(split: str, speakers: list[str], all_speaker_map: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    split_root = OUTPUT_ROOT / split
    audio_root = split_root / "generated_audio"
    split_root.mkdir(parents=True, exist_ok=True)
    records = {speaker: all_speaker_map[speaker] for speaker in speakers}
    enrollments = {speaker: choose_enrollment(records, speaker) for speaker in speakers}
    enrollment_paths = {str(row["path"].resolve()) for row in enrollments.values()}
    used_command_sources: set[str] = set(enrollment_paths)
    rows: list[dict[str, Any]] = []
    source_metadata: dict[str, dict[str, Any]] = {}

    def add_source(path: Path, role: str, speaker: str | None) -> None:
        key = str(path.resolve())
        if key not in source_metadata:
            source_metadata[key] = {
                "path": key,
                "sha256": sha256_file(path),
                "role": role,
                "speaker_id": speaker,
            }

    for speaker, row in enrollments.items():
        add_source(row["path"], "wake_enrollment", speaker)

    present_by_speaker: dict[str, list[dict[str, Any]]] = {}
    for speaker in speakers:
        present_by_speaker[speaker] = [
            row
            for row in records[speaker]
            if str(row["path"].resolve()) not in enrollment_paths
        ]
        present_by_speaker[speaker].sort(key=lambda row: stable_int(SEED, split, "present", speaker, row["utterance_id"]))

    per_speaker = PRESENT_ROWS // len(speakers)
    extra = PRESENT_ROWS % len(speakers)
    present_plan: list[tuple[str, dict[str, Any], str]] = []
    present_interferers: list[dict[str, Any]] = []
    for index, speaker in enumerate(speakers):
        count = per_speaker + (1 if index < extra else 0)
        need = count * 2
        if len(present_by_speaker[speaker]) < need:
            raise RuntimeError(f"speaker {speaker} lacks {need} present command files")
        for row_index in range(count):
            target_row = present_by_speaker[speaker][row_index]
            used_command_sources.add(str(target_row["path"].resolve()))
            present_plan.append((speaker, target_row, "clean_target_only"))
        for row_index in range(count, count * 2):
            target_row = present_by_speaker[speaker][row_index]
            used_command_sources.add(str(target_row["path"].resolve()))
            present_plan.append((speaker, target_row, "complex_target_plus_non_target_sir0"))

    all_rows = [row for speaker in speakers for row in records[speaker]]
    all_rows.sort(key=lambda row: stable_int(SEED, split, "all", row["speaker_id"], row["utterance_id"]))
    non_target_pool = [row for row in all_rows if str(row["path"].resolve()) not in used_command_sources]
    for index, (speaker, target_row, condition) in enumerate(present_plan):
        enrollment = enrollments[speaker]
        command_path = Path(target_row["path"])
        add_source(command_path, "target_command_source", speaker)
        generated = None
        interferer = None
        if condition.startswith("complex"):
            interferer = choose_unique_command(non_target_pool, used_command_sources, forbidden_speaker=speaker)
            add_source(interferer["path"], "non_target_interferer_source", interferer["speaker_id"])
            generated = audio_root / "complex" / f"{index:05d}.wav"
            mix_target_and_interferer(command_path, Path(interferer["path"]), generated, sir_db=0.0)
        row = {
            "row_id": f"v29_{split}_{condition}_{index:05d}",
            "split": split,
            "condition": condition,
            "target_present": True,
            "enrollment_speaker_id": speaker,
            "command_speaker_id": speaker,
            "target_speaker_id": speaker,
            "wake_audio": str(Path(enrollment["path"]).resolve()),
            "wake_text": enrollment["text"],
            "command_audio": str((generated or command_path).resolve()),
            "command_text": target_row["text"],
            "target_source_audio": str(command_path.resolve()),
            "interferer_source_audio": str(Path(interferer["path"]).resolve()) if interferer else None,
            "sir_db": 0.0 if interferer else None,
            "source_dataset": "aishell3_slr93",
        }
        rows.append(row)

    absent_pool = [row for row in all_rows if str(row["path"].resolve()) not in used_command_sources]
    absent_pool.sort(key=lambda row: stable_int(SEED, split, "absent", row["speaker_id"], row["utterance_id"]))
    if len(absent_pool) < ABSENT_ROWS:
        raise RuntimeError(f"speaker/file-disjoint absent pool too small: {len(absent_pool)}")
    for index in range(ABSENT_ROWS):
        command_row = choose_unique_command(absent_pool, used_command_sources)
        command_speaker = str(command_row["speaker_id"])
        valid_targets = [speaker for speaker in speakers if speaker != command_speaker]
        if not valid_targets:
            raise RuntimeError("no wrong-enrollment speaker available")
        enrollment_speaker = valid_targets[index % len(valid_targets)]
        enrollment = enrollments[enrollment_speaker]
        add_source(command_row["path"], "target_absent_command_source", command_speaker)
        condition = (
            "target_absent_wrong_enrollment"
            if index < ABSENT_WRONG_ENROLLMENT_ROWS
            else "target_absent_non_target_only"
        )
        rows.append(
            {
                "row_id": f"v29_{split}_{condition}_{index:05d}",
                "split": split,
                "condition": condition,
                "target_present": False,
                "enrollment_speaker_id": enrollment_speaker,
                "command_speaker_id": command_speaker,
                "target_speaker_id": enrollment_speaker,
                "wake_audio": str(Path(enrollment["path"]).resolve()),
                "wake_text": enrollment["text"],
                "command_audio": str(Path(command_row["path"]).resolve()),
                "command_text": command_row["text"],
                "target_source_audio": None,
                "interferer_source_audio": None,
                "sir_db": None,
                "source_dataset": "aishell3_slr93",
            }
        )

    rows.sort(key=lambda row: row["row_id"])
    for row in rows:
        command_path = Path(row["command_audio"])
        row["wake_audio_sha256"] = sha256_file(Path(row["wake_audio"]))
        row["command_audio_sha256"] = sha256_file(command_path)
        if row["target_source_audio"]:
            row["target_source_audio_sha256"] = sha256_file(Path(row["target_source_audio"]))
        if row["interferer_source_audio"]:
            row["interferer_source_audio_sha256"] = sha256_file(Path(row["interferer_source_audio"]))
        add_source(Path(row["wake_audio"]), "wake_enrollment", row["enrollment_speaker_id"])

    manifest_path = split_root / f"{split}.jsonl"
    write_jsonl(manifest_path, rows)
    source_list = sorted(source_metadata.values(), key=lambda item: item["path"])
    source_path = split_root / "source_hashes.json"
    write_json(source_path, source_list)
    generated_paths = sorted(
        str(path.resolve()) for path in audio_root.rglob("*.wav") if path.is_file()
    )
    return {
        "split": split,
        "rows": len(rows),
        "target_present_rows": sum(bool(row["target_present"]) for row in rows),
        "target_absent_rows": sum(not bool(row["target_present"]) for row in rows),
        "condition_counts": {
            condition: sum(row["condition"] == condition for row in rows)
            for condition in sorted({row["condition"] for row in rows})
        },
        "speaker_count": len(speakers),
        "enrollment_speaker_count": len({row["enrollment_speaker_id"] for row in rows}),
        "command_speaker_count": len({row["command_speaker_id"] for row in rows}),
        "source_file_count": len(source_list),
        "generated_mixture_count": len(generated_paths),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "source_hashes": str(source_path.resolve()),
        "source_hashes_sha256": sha256_file(source_path),
        "generated_audio_paths_sha256": hashlib.sha256("\n".join(generated_paths).encode("utf-8")).hexdigest().upper(),
        "rows_source_file_unique_command_count": len(
            {str(Path(row["command_audio"]).resolve()) for row in rows}
        ),
    }


def main() -> None:
    if OUTPUT_ROOT.exists():
        raise RuntimeError(f"V29 P1 output exists; refusing to overwrite: {OUTPUT_ROOT}")
    split_config = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    aishell = next(item for item in split_config["source_manifests"] if item["dataset_id"] == "aishell3_slr93")
    speakers_by_split = {
        name: sorted(str(value) for value in aishell["speakers"][name])
        for name in ("dev", "test")
    }
    if set(speakers_by_split["dev"]) & set(speakers_by_split["test"]):
        raise RuntimeError("dev/test speaker overlap in frozen external split")
    transcripts = transcript_map()
    all_speakers = set(speakers_by_split["dev"]) | set(speakers_by_split["test"])
    all_records = source_records(all_speakers, transcripts)
    for speaker in sorted(all_speakers):
        if len(all_records[speaker]) < 50:
            raise RuntimeError(f"insufficient transcript-backed audio for {speaker}")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    split_summaries = [
        build_split("dev", speakers_by_split["dev"], all_records),
        build_split("test", speakers_by_split["test"], all_records),
    ]
    dev_source = json.loads((OUTPUT_ROOT / "dev" / "source_hashes.json").read_text(encoding="utf-8"))
    test_source = json.loads((OUTPUT_ROOT / "test" / "source_hashes.json").read_text(encoding="utf-8"))
    dev_source_paths = {str(row["path"]) for row in dev_source}
    test_source_paths = {str(row["path"]) for row in test_source}
    if dev_source_paths & test_source_paths:
        raise RuntimeError("dev/test source file overlap")

    data_manifest = json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))
    source_asset = next(item for item in data_manifest["datasets"] if item["id"] == "aishell3_slr93")
    receipt = {
        "schema_version": 1,
        "artifact_type": "v29_p1_external_wake_text_enrollment_prepare_receipt",
        "protocol_id": "XH-202615-V29-P0-P5-v1",
        "status": "P1_EXTERNAL_DATA_PREPARED",
        "created_at": "2026-08-15T22:00:00+08:00",
        "a_access_count": 0,
        "dataset_a_accessed": False,
        "historical_v25b_metrics_read": False,
        "historical_v25b_checkpoints_read": False,
        "source_policy": {
            "dataset_id": source_asset["id"],
            "license": source_asset["license"],
            "archive_sha256": source_asset["sha256"],
            "archive_path": source_asset["local_archive"],
            "source_root": str(SOURCE_ROOT),
            "transcript_source": "official AISHELL-3 content.txt",
            "transcript_file_hashes": {
                partition: sha256_file(SOURCE_ROOT / partition / "content.txt")
                for partition in ("train", "test")
            },
        },
        "split_protocol": {
            "source_split_manifest": str(SPLIT_MANIFEST.resolve()),
            "source_split_manifest_sha256": sha256_file(SPLIT_MANIFEST),
            "speaker_split_seed": split_config["split_seed"],
            "speaker_disjoint": True,
            "file_disjoint": True,
            "source_file_disjoint": True,
            "dev_speakers": speakers_by_split["dev"],
            "test_speakers": speakers_by_split["test"],
            "speaker_overlap_count": 0,
            "source_file_overlap_count": 0,
        },
        "method_lock": {
            "wake_text_source": "official transcript for wake audio",
            "alignment": "FireRed CTC forced alignment with FP32 logits adapter; no equal-duration fallback",
            "enrollment": "multiple aligned token-span CAM++ prototypes with trimmed-mean aggregation",
            "command_identity": "frame/window CAM++ similarity to robust enrollment prototypes",
            "threshold_selection": "dev only, frozen before test",
            "test_reuse": "untouched test evaluated once",
        },
        "split_summaries": split_summaries,
        "artifacts": {
            "protocol": str((REPO_ROOT / "configs" / "v29_joint_target_speaker_asr_protocol.json").resolve()),
            "protocol_sha256": sha256_file(REPO_ROOT / "configs" / "v29_joint_target_speaker_asr_protocol.json"),
            "dev_manifest": str((OUTPUT_ROOT / "dev" / "dev.jsonl").resolve()),
            "test_manifest": str((OUTPUT_ROOT / "test" / "test.jsonl").resolve()),
        },
        "next_action": "run P1 dev enrollment/alignment/identity calibration, freeze gate, then run untouched test exactly once",
    }
    receipt_path = OUTPUT_ROOT / "p1_prepare_receipt.json"
    write_json(receipt_path, receipt)
    receipt["receipt_sha256"] = sha256_file(receipt_path)
    write_json(receipt_path, receipt)
    print(json.dumps({"status": receipt["status"], "receipt": str(receipt_path), "sha256": sha256_file(receipt_path)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
