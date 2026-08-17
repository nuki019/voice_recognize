"""Precompute CAM++ enrollment embeddings for P0b train/dev only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.batched_speaker import FunASRBatchSpeakerScorer


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v30_waketrack_p0b_enrollment_embeddings.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def required_enrollments(recipes: list[dict[str, Any]], allowed_splits: set[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for row in recipes:
        if row["split"] not in allowed_splits:
            continue
        member = str(row["enrollment_archive_member"])
        prior = result.setdefault(member, str(row["split"]))
        if prior != row["split"]:
            raise RuntimeError(f"enrollment member crosses split: {member}")
    return result


def source_path_map(source_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in source_rows:
        member = str(row["archive_member"])
        if member in result:
            raise RuntimeError(f"duplicate source member: {member}")
        result[member] = row
    return result


def load_partial(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    result: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                result[row["archive_member"]] = row
    return result


def run(protocol_path: Path) -> dict[str, Any]:
    protocol_path = protocol_path.resolve()
    protocol = read_json(protocol_path)
    output_root = Path(protocol["output"]["root"]).resolve()
    receipt_path = output_root / protocol["output"]["receipt"]
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        if receipt.get("status") != "V30_P0B_ENROLLMENT_EMBEDDING_PASS":
            raise RuntimeError("existing enrollment receipt is not a pass")
        return receipt
    output_root.mkdir(parents=True, exist_ok=True)
    source_receipt = Path(protocol["parents"]["source_receipt"]).resolve()
    source_manifest = Path(protocol["parents"]["source_manifest"]).resolve()
    recipes_path = (REPO_ROOT / protocol["parents"]["recipes"]).resolve()
    checkpoint = Path(protocol["model"]["checkpoint"]).resolve()
    expected = {
        source_receipt: protocol["parents"]["source_receipt_sha256"],
        source_manifest: protocol["parents"]["source_manifest_sha256"],
        recipes_path: protocol["parents"]["recipes_sha256"],
        checkpoint: protocol["model"]["checkpoint_sha256"],
    }
    for path, wanted in expected.items():
        actual = sha256_file(path)
        if actual != wanted:
            raise RuntimeError(f"SHA256 mismatch: {path}: {actual} != {wanted}")
    allowed = set(protocol["scope"]["allowed_splits"])
    if "evaluation" in allowed:
        raise RuntimeError("evaluation split cannot be embedded before dev freeze")
    recipes = read_jsonl(recipes_path)
    required = required_enrollments(recipes, allowed)
    if len(required) != int(protocol["scope"]["expected_unique_files"]):
        raise RuntimeError(f"unique enrollment count mismatch: {len(required)}")
    sources = source_path_map(read_jsonl(source_manifest))
    for member, split in required.items():
        if member not in sources:
            raise RuntimeError(f"missing materialized enrollment: {member}")
        if sources[member]["split"] != split:
            raise RuntimeError(f"source split mismatch: {member}")
        if not Path(sources[member]["local_path"]).is_file():
            raise FileNotFoundError(sources[member]["local_path"])

    partial_path = output_root / protocol["output"]["partial_jsonl"]
    final_path = output_root / protocol["output"]["final_jsonl"]
    npz_path = output_root / protocol["output"]["npz"]
    state_path = output_root / protocol["output"]["state"]
    completed = load_partial(partial_path)
    pending = [member for member in sorted(required) if member not in completed]
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    scorer = FunASRBatchSpeakerScorer(model=protocol["model"]["model_argument"], device=protocol["model"]["device"], batch_input=True)
    started = time.perf_counter()
    chunk_size = int(protocol["model"]["chunk_size"])
    with partial_path.open("a", encoding="utf-8", newline="\n") as handle:
        for start in range(0, len(pending), chunk_size):
            members = pending[start : start + chunk_size]
            paths = [Path(sources[member]["local_path"]) for member in members]
            embeddings = scorer.embed_many(paths)
            for member, path in zip(members, paths, strict=True):
                tensor = embeddings[str(path.resolve())]
                vector = tensor.detach().cpu().numpy().astype(np.float32)
                norm = float(np.linalg.norm(vector))
                if not np.isfinite(vector).all() or abs(norm - 1.0) > 1e-4:
                    raise RuntimeError(f"invalid normalized embedding: {member}: norm={norm}")
                row = {
                    "archive_member": member,
                    "split": required[member],
                    "source_sha256": sources[member]["sha256"],
                    "embedding": vector.tolist(),
                }
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                completed[member] = row
            handle.flush()
            atomic_write_json(state_path, {"status": "ACTIVE", "completed": len(completed), "required": len(required), "updated_at": utc_now()})
            if len(completed) % 256 < chunk_size:
                print(f"embedded {len(completed)}/{len(required)}", flush=True)
    if set(completed) != set(required):
        missing = sorted(set(required) - set(completed))
        raise RuntimeError(f"embedding incomplete: {missing[:5]}")
    rows = [completed[member] for member in sorted(completed)]
    temporary = final_path.with_name(final_path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, final_path)
    members = np.asarray([row["archive_member"] for row in rows])
    matrix = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(required):
        raise RuntimeError(f"embedding matrix shape mismatch: {matrix.shape}")
    temporary_npz = npz_path.with_name(npz_path.name + f".tmp.{os.getpid()}.npz")
    np.savez_compressed(temporary_npz, archive_members=members, embeddings=matrix)
    os.replace(temporary_npz, npz_path)
    elapsed = time.perf_counter() - started
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    receipt = {
        "schema_version": 1,
        "artifact_type": "V30_P0B_ENROLLMENT_EMBEDDING_RECEIPT",
        "protocol_id": protocol["protocol_id"],
        "created_at": utc_now(),
        "status": "V30_P0B_ENROLLMENT_EMBEDDING_PASS",
        "dataset_a_audio_passes": 0,
        "dataset_a_label_joins": 0,
        "evaluation_audio_reads": 0,
        "allowed_splits": sorted(allowed),
        "embedding_count": len(rows),
        "embedding_dimension": int(matrix.shape[1]),
        "runtime_seconds": elapsed,
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else None,
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved() / (1024 * 1024) if torch.cuda.is_available() else None,
        "checkpoint_sha256": expected[checkpoint],
        "protocol_sha256": sha256_file(protocol_path),
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "final_jsonl": {"path": str(final_path), "sha256": sha256_file(final_path)},
        "npz": {"path": str(npz_path), "sha256": sha256_file(npz_path)},
    }
    atomic_write_json(receipt_path, receipt)
    atomic_write_json(state_path, {"status": "COMPLETE", "completed": len(rows), "required": len(required), "updated_at": utc_now(), "receipt_sha256": sha256_file(receipt_path)})
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    args = parser.parse_args()
    print(json.dumps(run(args.protocol), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
