"""Read-only integrity audit for the sealed Stage-C I1 separation output.

The audit intentionally does not load a role key, external-test data, or
Dataset-A data.  It only verifies the opaque audio manifest, the I1 index, and
the per-item NPZ contracts produced by ``multitrack_semantic_r3_stage_c_i1``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.multitrack_semantic_r3_gate_audit import (
    R3Failure,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_file,
    utc_now,
    verify_hash,
    write_json_new,
)
from src.multitrack_semantic_r3_stage_c_i1_separation import (
    DEFAULT_SPEC,
    FORBIDDEN_RAW_FRAGMENTS,
    RAW_FIELDS,
)


AUDIT_RECEIPT = "R3_STAGE_C_I1_RAW_INTEGRITY_AUDIT_RECEIPT.json"
MANIFEST_RECEIPT = "R3_STAGE_C_I1_AUDIO_MANIFEST_RECEIPT.json"
SEPARATION_RECEIPT = "R3_STAGE_C_I1_SEPARATION_RECEIPT.json"
INDEX_NAME = "R3_STAGE_C_I1_SEPARATION_INDEX.jsonl"


def _expected_windows(samples: int, window: int, hop: int) -> int:
    if samples <= 0:
        raise R3Failure(f"non-positive audio length: {samples}")
    if samples <= window:
        return 1
    return int(math.ceil((samples - window) / hop)) + 1


def _scalar(payload: Any) -> Any:
    value = np.asarray(payload)
    if value.ndim != 0:
        raise R3Failure(f"expected scalar, got shape {value.shape}")
    return value.item()


def _validate_npz(
    path: Path,
    item_id: str,
    expected_samples: int,
    expected_windows: int,
    window: int,
    hop: int,
) -> dict[str, Any]:
    if not path.is_file():
        raise R3Failure(f"missing I1 NPZ: {path}")
    with np.load(path, allow_pickle=False) as payload:
        if set(payload.files) != RAW_FIELDS:
            raise R3Failure(f"I1 NPZ field drift: {path}: {sorted(set(payload.files) ^ RAW_FIELDS)}")
        observed_id = str(_scalar(payload["item_id"]))
        if observed_id != item_id:
            raise R3Failure(f"I1 item-id drift: {path}: {observed_id} != {item_id}")
        if any(fragment in item_id.casefold() for fragment in FORBIDDEN_RAW_FRAGMENTS):
            raise R3Failure(f"forbidden semantic fragment in opaque item id: {item_id}")
        if str(_scalar(payload["technical_status"])) != "ok":
            raise R3Failure(f"I1 technical status is not ok: {item_id}")
        starts = np.asarray(payload["starts"])
        tracks = np.asarray(payload["tracks_postscaled"])
        if starts.ndim != 1 or starts.dtype.kind not in "iu" or starts.size != expected_windows:
            raise R3Failure(f"I1 window-start shape drift: {item_id}: {starts.shape}")
        if starts.size:
            if int(starts[0]) != 0:
                raise R3Failure(f"I1 first window does not start at zero: {item_id}")
            gaps = np.diff(starts)
            if gaps.size:
                # Regular hops are used until the final start; the final tail
                # may be shorter than one hop because window_starts() appends
                # the exact end-aligned start.
                if np.any(gaps[:-1] != hop) or int(gaps[-1]) <= 0 or int(gaps[-1]) > hop:
                    raise R3Failure(f"I1 window-start spacing drift: {item_id}")
        if tracks.shape != (expected_windows, 2, window):
            raise R3Failure(f"I1 track shape drift: {item_id}: {tracks.shape}")
        if tracks.dtype.kind != "f" or not np.isfinite(tracks).all():
            raise R3Failure(f"I1 track non-finite/non-float output: {item_id}")
        for name in (
            "raw_rms",
            "raw_peak",
            "raw_clip_fraction_cropped",
            "raw_clip_fraction_full",
            "postscaled_rms",
            "postscaled_peak",
            "technical_track_valid",
        ):
            array = np.asarray(payload[name])
            if array.shape != (expected_windows, 2):
                raise R3Failure(f"I1 QA shape drift: {item_id}/{name}: {array.shape}")
            if name != "technical_track_valid" and not np.isfinite(array).all():
                raise R3Failure(f"I1 QA non-finite values: {item_id}/{name}")
        for name in ("input_rms", "shared_serialization_gain"):
            array = np.asarray(payload[name])
            if array.shape != (expected_windows,) or not np.isfinite(array).all():
                raise R3Failure(f"I1 vector drift: {item_id}/{name}: {array.shape}")
        original_samples = int(_scalar(payload["original_samples"]))
        if original_samples != expected_samples:
            raise R3Failure(f"I1 original sample drift: {item_id}: {original_samples} != {expected_samples}")
        if expected_windows > 1 and int(starts[-1]) <= 0:
            raise R3Failure(f"I1 final window start was not advanced: {item_id}")
    return {
        "item_id": item_id,
        "path": str(path),
        "sha256": sha256_file(path),
        "technical_status": "ok",
        "windows": expected_windows,
    }


def audit(spec_path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec_path = resolve(spec_path)
    spec = load_json(spec_path)
    if spec.get("artifact_type") != "R3_STAGE_C_I1_SEPARATION_EXECUTION_SPEC":
        raise R3Failure("unexpected I1 spec artifact type")
    spec_sha = sha256_file(spec_path)
    stage_root = resolve(spec["execution"]["raw_output_root"]).parent
    receipt_path = stage_root / SEPARATION_RECEIPT
    if not receipt_path.is_file():
        raise R3Failure("I1 separation receipt is not present; audit waits for full seal")
    separation = load_json(receipt_path)
    required = {
        "status": "FULL_10800_I1_SEPARATION_COMPLETE",
        "rows": 10800,
        "technical_errors": 0,
        "actual_batch": 1,
        "official_file_call": True,
    }
    for key, expected in required.items():
        if separation.get(key) != expected:
            raise R3Failure(f"I1 separation receipt gate failed: {key}={separation.get(key)!r}")
    for key in ("role_key_access", "external_test_access", "dataset_a_audio_access", "dataset_a_label_access"):
        if int(separation.get(key, -1)) != 0:
            raise R3Failure(f"I1 separation access drift: {key}")
    if bool(separation.get("new_CER_RR")) or bool(separation.get("formal_default_modified")):
        raise R3Failure("I1 separation receipt claims forbidden formal result")
    if separation.get("execution_spec", {}).get("sha256") != spec_sha:
        raise R3Failure("I1 separation receipt binds a different execution spec")

    manifest_receipt_path = stage_root / MANIFEST_RECEIPT
    manifest_receipt = load_json(manifest_receipt_path)
    manifest_info = manifest_receipt.get("audio_manifest", {})
    manifest_path = resolve(manifest_info["path"])
    verify_hash(manifest_path, manifest_info["sha256"], "I1 audio manifest")
    manifest = read_jsonl(manifest_path)
    if len(manifest) != 10800 or int(manifest_info.get("rows", -1)) != 10800:
        raise R3Failure(f"I1 audio manifest row drift: {len(manifest)}")
    required_manifest_fields = {
        "item_id",
        "audio_path",
        "audio_sha256",
        "sample_rate_hz",
        "samples",
        "duration_seconds",
    }
    if any(set(row) != required_manifest_fields for row in manifest):
        raise R3Failure("I1 audio manifest field drift")
    if len({str(row["item_id"]) for row in manifest}) != len(manifest):
        raise R3Failure("duplicate I1 audio manifest item id")

    index_path = stage_root / INDEX_NAME
    index_info = separation.get("index", {})
    verify_hash(index_path, index_info.get("sha256", ""), "I1 separation index")
    index = read_jsonl(index_path)
    if len(index) != len(manifest) or int(index_info.get("rows", -1)) != len(manifest):
        raise R3Failure(f"I1 index row drift: {len(index)}")
    window = int(spec["audio"]["window_samples"])
    hop = int(spec["audio"]["hop_samples"])
    sample_rate = int(spec["audio"]["sample_rate_hz"])
    entries: list[dict[str, Any]] = []
    total_windows = 0
    for manifest_row, index_row in zip(manifest, index, strict=True):
        item_id = str(manifest_row["item_id"])
        if str(index_row.get("item_id")) != item_id:
            raise R3Failure(f"I1 index order/id drift: {item_id}")
        if int(manifest_row["sample_rate_hz"]) != sample_rate:
            raise R3Failure(f"I1 sample-rate drift: {item_id}")
        npz_path = resolve(index_row["path"])
        if any(fragment in npz_path.name.casefold() for fragment in FORBIDDEN_RAW_FRAGMENTS):
            raise R3Failure(f"forbidden semantic fragment in I1 NPZ name: {npz_path.name}")
        expected_windows = _expected_windows(int(manifest_row["samples"]), window, hop)
        if int(index_row.get("windows", -1)) != expected_windows:
            raise R3Failure(f"I1 index window count drift: {item_id}")
        entry = _validate_npz(
            npz_path,
            item_id,
            int(manifest_row["samples"]),
            expected_windows,
            window,
            hop,
        )
        if str(index_row.get("sha256", "")).upper() != entry["sha256"]:
            raise R3Failure(f"I1 index NPZ hash drift: {item_id}")
        entries.append(entry)
        total_windows += expected_windows

    audit_receipt = {
        "schema_version": 1,
        "artifact_type": "R3_STAGE_C_I1_RAW_INTEGRITY_AUDIT_RECEIPT",
        "status": "I1_RAW_SEAL_COMPLETE_AND_AUDITED",
        "created_at": utc_now(),
        "execution_spec": {"path": str(spec_path), "sha256": spec_sha},
        "separation_receipt": {"path": str(receipt_path), "sha256": sha256_file(receipt_path)},
        "audio_manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path), "rows": len(manifest)},
        "index": {"path": str(index_path), "sha256": sha256_file(index_path), "rows": len(index)},
        "rows": len(entries),
        "windows": total_windows,
        "tracks": total_windows * 2,
        "technical_errors": 0,
        "raw_fields_exact": True,
        "role_key_access": 0,
        "external_test_access": 0,
        "dataset_a_audio_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "git": git_state(),
    }
    output = stage_root / AUDIT_RECEIPT
    write_json_new(output, audit_receipt)
    return audit_receipt


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", nargs="?", default="audit")
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    print(json.dumps(audit(args.spec), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
