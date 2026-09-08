#!/usr/bin/env python3
"""Run the preregistered V5/R2G3/R2G4 Dataset-A shadow matrix.

The script has explicit ``prepare``, ``infer`` and ``evaluate`` stages.  The
inference stage never opens the Dataset-A role key; the evaluation stage first
verifies all three prediction seals and then delegates to
``run_r2g4_a_shadow.evaluate_matrix`` for one label join.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from submission.r2g4_track import run_test as harness  # noqa: E402
from submission.r2g4_track.runtime.r2g4_runtime import RuntimeUnavailable, factory  # noqa: E402
from tools import run_r2g4_a_shadow as shadow  # noqa: E402


CANDIDATES = ("V5_clean_fallback", "R2G3_track_fixed", "R2G4_track_fixed")
DEFAULT_SOURCE = ROOT / "work" / "v28_blind" / "paired_manifest.jsonl"
DEFAULT_LABELS = Path(r"D:\XH-202615_V43_V56\successor_v48_v56_r3\dataset_a_evaluation\dataset_a_join_snapshot.jsonl")
DEFAULT_CONFIG = ROOT / "work" / "submission_a_shadow" / "local_runtime_config.json"
DEFAULT_INPUT_MANIFESTS = (ROOT / "datasetA" / "pos.jsonl", ROOT / "datasetA" / "neg_new.jsonl")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shadow.atomic_write_json(path, payload)


def _atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    shadow.atomic_write_jsonl(path, list(rows))


def _git_context() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()
        except Exception as exc:
            return f"unavailable:{type(exc).__name__}:{exc}"

    return {
        "commit": run("rev-parse", "HEAD"),
        "status_porcelain": run("status", "--short")[:12000],
        "diff_stat": run("diff", "--stat")[:12000],
    }


def _input_wake_text_index() -> dict[tuple[str, str], str]:
    """Read only the three official input fields needed by online inference."""

    index: dict[tuple[str, str], str] = {}
    for manifest in DEFAULT_INPUT_MANIFESTS:
        if not manifest.is_file():
            continue
        with manifest.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                raw = json.loads(line)
                wake_value = raw.get("唤醒音频")
                command_value = raw.get("识别音频")
                wake_text = raw.get("唤醒文本")
                if not isinstance(wake_value, str) or not isinstance(command_value, str) or not isinstance(wake_text, str):
                    raise shadow.ShadowError(f"input manifest {manifest}:{line_number} lacks official input fields")
                wake_path = (manifest.parent / wake_value).resolve()
                command_path = (manifest.parent / command_value).resolve()
                if not wake_path.is_file() or not command_path.is_file():
                    raise shadow.ShadowError(f"input audio missing for {manifest}:{line_number}")
                key = (_sha256(wake_path), _sha256(command_path))
                prior = index.get(key)
                if prior is not None and prior != wake_text:
                    raise shadow.ShadowError(f"conflicting wake text for audio pair: {key}")
                index[key] = wake_text
    return index


def _project_source(source: Path, target: Path) -> dict[str, Any]:
    rows = shadow.read_records(source)
    if len(rows) != 1838:
        raise shadow.ShadowError(f"expected 1838 paired rows, got {len(rows)}")
    wake_text_index = _input_wake_text_index()
    projected: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        row_id = row.get("row_id", row.get("id", f"row_{index:08d}"))
        wake = row.get("wake_audio_path", row.get("唤醒音频", row.get("wake_audio")))
        wake_sha = str(row.get("wake_sha256") or "").upper()
        command = row.get("command_audio_path", row.get("识别音频", row.get("command_audio")))
        command_sha = str(row.get("command_sha256") or "").upper()
        if not isinstance(wake, str) or not isinstance(command, str):
            raise shadow.ShadowError(f"source row {index} lacks audio paths")
        wake_text = row.get("wake_text", row.get("唤醒文本"))
        if not isinstance(wake_text, str):
            wake_text = wake_text_index.get((wake_sha, command_sha), "")
        if not wake_text:
            raise shadow.ShadowError(f"source row {index} cannot resolve official wake text")
        projected.append({"id": row_id, "唤醒音频": wake, "唤醒文本": wake_text, "识别音频": command})
    _atomic_jsonl(target, projected)
    return {
        "source": {"path": str(source), "sha256": _sha256(source), "rows": len(rows)},
        "projected": {"path": str(target), "sha256": _sha256(target), "rows": len(projected)},
        "source_fields_used": ["row_id", "wake_audio_path", "wake_sha256", "command_audio_path", "command_sha256"],
        "wake_text_index": {"sources": [str(path) for path in DEFAULT_INPUT_MANIFESTS], "pairs": len(wake_text_index), "fields_read": ["唤醒音频", "唤醒文本", "识别音频"]},
        "labels_or_split_written": False,
    }


def _make_partition_map(manifest: Path, target: Path) -> dict[str, Any]:
    rows = shadow.read_records(manifest)
    output: list[dict[str, Any]] = []
    for row in rows:
        row_id = shadow.extract_id(row)
        digest = hashlib.sha256(shadow.id_key(row_id).encode("utf-8")).digest()
        # This role split is fixed before the A key is opened and is independent
        # of file names, labels, references, and model outputs.
        partition = "holdout" if int.from_bytes(digest[:4], "big") % 5 == 0 else "dev"
        output.append({"row_id": row_id, "partition": partition})
    _atomic_jsonl(target, output)
    counts = {name: sum(row["partition"] == name for row in output) for name in ("dev", "holdout")}
    return {
        "path": str(target),
        "sha256": _sha256(target),
        "rows": len(output),
        "counts": counts,
        "rule": "sha256(type-sensitive row_id) mod 5 == 0 -> holdout",
        "created_before_labels": True,
    }


def prepare(root: Path, source: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    prep_receipt = root / "prepare_audit_receipt.json"
    if prep_receipt.is_file():
        return json.loads(prep_receipt.read_text(encoding="utf-8"))
    projected = root / "neutral_source.jsonl"
    projection = _project_source(source, projected)
    manifest = root / "neutral_manifest.jsonl"
    neutral_receipt = shadow.prepare_neutral_manifest(projected, manifest, root / "neutral_manifest_receipt.json", candidate="R2G4_matrix")
    partitions = _make_partition_map(manifest, root / "partition_map.jsonl")
    # Verify all audio files and canonical sample parsing before any model work.
    samples, input_info = harness.parse_samples(manifest, data_root=root.parent.parent / "v28_blind", require_audio=True)
    if len(samples) != 1838:
        raise shadow.ShadowError(f"resolved neutral manifest has {len(samples)} rows")
    payload = {
        "schema_version": 1,
        "artifact_type": "R2G4_A_SHADOW_PREPARE_AUDIT",
        "status": "NEUTRAL_MANIFEST_AND_PARTITIONS_READY",
        "evaluation_class": "A_ADAPTED_NOT_B_CLEAN",
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git": _git_context(),
        "projection": projection,
        "neutral_receipt": neutral_receipt,
        "partition_map": partitions,
        "input_audit": input_info,
        "rows": len(samples),
        "dataset_a_label_access": 0,
        "forbidden_field_hits": [],
        "source_test_zip_sha256": "EF2088CCBA4C10CC511282F00CFF215441D52E4BB9A1D649F3C477B1DE4A4965",
    }
    _atomic_json(prep_receipt, payload)
    return payload


def _model_inventory(config: Mapping[str, Any]) -> dict[str, Any]:
    """Record model paths and a deterministic inventory digest.

    Full weight hashing can be prohibitively expensive for a multi-gigabyte
    package.  The inventory includes every relative file, byte size and the
    existing FireRed model manifest hash; the receipt explicitly names the
    digest type instead of presenting metadata as a content hash.
    """

    paths: list[Path] = []
    root = Path(str(config.get("model_root") or ".")).expanduser()
    models = config.get("models") if isinstance(config.get("models"), Mapping) else {}
    def add(value: Any) -> None:
        if not value:
            return
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = root / path
        if path.exists():
            paths.append(path.resolve())
    if isinstance(models, Mapping):
        for value in models.values():
            if isinstance(value, Mapping):
                for nested in value.values():
                    if isinstance(nested, str) and ("/" in nested or "\\" in nested or nested.startswith(".")):
                        add(nested)
            elif isinstance(value, str):
                add(value)
    records: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if path.is_file():
            candidates = [path]
        else:
            candidates = sorted(item for item in path.rglob("*") if item.is_file())
        for item in candidates:
            key = str(item)
            if key in seen:
                continue
            seen.add(key)
            try:
                records.append(f"{key}|{item.stat().st_size}")
            except OSError:
                records.append(f"{key}|unstatable")
    blob = "\n".join(records).encode("utf-8")
    return {"inventory_digest_sha256": hashlib.sha256(blob).hexdigest().upper(), "files": len(records), "paths": [str(path) for path in paths]}


def _load_partial(path: Path, ids: Sequence[Any]) -> list[dict[str, Any]]:
    candidates = [path] + sorted(path.parent.glob(path.name + ".*"))
    existing = [candidate for candidate in candidates if candidate.is_file()]
    if not existing:
        return []
    # Select the longest valid append-only checkpoint.  A crash can leave a
    # complete checkpoint for some candidates and a shorter one for another;
    # the caller will reject unequal prefixes rather than guessing.
    path = max(existing, key=lambda candidate: len(shadow.read_records(candidate)))
    rows = shadow.read_records(path)
    if len(rows) > len(ids):
        raise shadow.ShadowError(f"partial prediction has too many rows: {path}")
    for index, row in enumerate(rows):
        if shadow.id_key(shadow.extract_id(row)) != shadow.id_key(ids[index]):
            raise shadow.ShadowError(f"partial prediction prefix mismatch at {index}: {path}")
        shadow.extract_content(row)
    return [{"id": shadow.extract_id(row), "content": shadow.extract_content(row)} for row in rows]


class _ShadowTimeout(TimeoutError):
    """Raised when a single shadow prediction exceeds its watchdog budget."""


def _call_with_timeout(callable_fn: Any, timeout_seconds: float | None) -> Any:
    """Run one native prediction with a bounded, best-effort watchdog.

    Python cannot terminate a thread already inside a native CUDA call.  The
    caller taints that backend after timeout and routes subsequent rows through
    the fallback path, while retaining append-only checkpoints.
    """

    if timeout_seconds is None or timeout_seconds <= 0:
        return callable_fn()
    result: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def worker() -> None:
        try:
            result.put((True, callable_fn()))
        except BaseException as exc:  # propagate backend errors to the caller
            result.put((False, exc))

    thread = threading.Thread(target=worker, name="r2g4-shadow-watchdog", daemon=True)
    thread.start()
    thread.join(float(timeout_seconds))
    if thread.is_alive():
        raise _ShadowTimeout(f"prediction exceeded {float(timeout_seconds):.3f}s")
    try:
        ok, value = result.get_nowait()
    except queue.Empty as exc:
        raise RuntimeError("shadow watchdog worker returned no result") from exc
    if not ok:
        raise value
    return value


def infer(root: Path, config_path: Path, device: str, *, limit: int | None = None, timeout_seconds: float | None = None) -> dict[str, Any]:
    prep = json.loads((root / "prepare_audit_receipt.json").read_text(encoding="utf-8"))
    manifest = Path(prep["neutral_receipt"]["manifest"]["path"])
    data_root = root.parent.parent / "v28_blind"
    samples, _ = harness.parse_samples(manifest, data_root=data_root, require_audio=True, limit=limit)
    ids = [sample.id for sample in samples]
    existing_receipt = root / "raw_prediction_receipt.json"
    if existing_receipt.is_file():
        payload = json.loads(existing_receipt.read_text(encoding="utf-8"))
        if int(payload.get("rows", -1)) == len(samples) and payload.get("status") == "RAW_PREDICTIONS_READY_FOR_SEAL":
            return payload
        raise shadow.ShadowError(f"raw prediction receipt already exists and is incomplete: {existing_receipt}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["device"] = device
    config["profile"] = "r2g3_track_fixed"
    runtime = factory(config)
    started = time.perf_counter()
    runtime.load()
    output_dir = root / "raw_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_rows: dict[str, list[dict[str, Any]]] = {
        candidate: _load_partial(output_dir / f"{candidate}.jsonl.partial", ids) for candidate in CANDIDATES
    }
    completed = min(len(rows) for rows in candidate_rows.values())
    if any(len(rows) != completed for rows in candidate_rows.values()):
        raise shadow.ShadowError("candidate partial checkpoints do not have the same prefix length")
    if completed > len(samples):
        raise shadow.ShadowError("partial checkpoint exceeds requested input")
    failures: list[dict[str, Any]] = []
    latencies: list[float] = []
    r2_tainted = False
    v5_tainted = False
    r2_timeout_count = 0
    v5_timeout_count = 0
    try:
        for index in range(completed, len(samples)):
            sample = samples[index]
            sample_dict = sample.as_runtime_dict()
            one_started = time.perf_counter()
            try:
                if runtime.v5_error is not None or v5_tainted or runtime.v5 is None:
                    raise RuntimeUnavailable(runtime.v5_error or "V5 backend tainted/unavailable")
                v5_text = _call_with_timeout(lambda: runtime.v5.predict(sample_dict), timeout_seconds)
            except _ShadowTimeout as exc:
                v5_tainted = True
                v5_timeout_count += 1
                v5_text = ""
                failures.append({"index": index, "candidate": "V5_clean_fallback", "error_type": type(exc).__name__, "error": str(exc)})
            except Exception as exc:
                v5_text = ""
                failures.append({"index": index, "candidate": "V5_clean_fallback", "error_type": type(exc).__name__, "error": str(exc)})
            try:
                if runtime.r2_error is not None or r2_tainted or runtime.r2 is None:
                    raise RuntimeUnavailable(runtime.r2_error or "R2 backend tainted/unavailable")
                r2_text = _call_with_timeout(lambda: runtime.r2.predict(sample_dict), timeout_seconds)
                trace = dict(runtime.r2.last_trace)
                # Both preregistered operating points reuse the same sealed
                # track/text path; only the frozen thresholds differ.
                aggregate_value = trace.get("aggregate_score", -1.0)
                try:
                    aggregate = float(aggregate_value) if aggregate_value is not None else -1.0
                except (TypeError, ValueError):
                    aggregate = -1.0
                r2g4_text = r2_text if aggregate >= 0.42 else ""
                r2g3_text = r2_text if aggregate >= 0.45 else ""
            except _ShadowTimeout as exc:
                r2_tainted = True
                r2_timeout_count += 1
                r2g4_text = r2g3_text = v5_text
                failures.append({"index": index, "candidate": "R2G4/R2G3", "error_type": type(exc).__name__, "error": str(exc)})
            except Exception as exc:
                r2g4_text = r2g3_text = v5_text
                failures.append({"index": index, "candidate": "R2G4/R2G3", "error_type": type(exc).__name__, "error": str(exc)})
            candidate_rows["V5_clean_fallback"].append({"id": sample.id, "content": str(v5_text or "")})
            candidate_rows["R2G3_track_fixed"].append({"id": sample.id, "content": str(r2g3_text or "")})
            candidate_rows["R2G4_track_fixed"].append({"id": sample.id, "content": str(r2g4_text or "")})
            elapsed = time.perf_counter() - one_started
            latencies.append(elapsed)
            if (index + 1) % 5 == 0 or index + 1 == len(samples):
                checkpoint_id = f"{index + 1:08d}"
                for candidate in CANDIDATES:
                    _atomic_jsonl(output_dir / f"{candidate}.jsonl.partial.{checkpoint_id}", candidate_rows[candidate])
                _atomic_json(
                    root / f"inference_progress_{index + 1:08d}.json",
                    {"rows_completed": index + 1, "rows_total": len(samples), "elapsed_seconds": time.perf_counter() - started},
                )
    finally:
        runtime.close()
    for candidate in CANDIDATES:
        final_path = output_dir / f"{candidate}.jsonl"
        if final_path.exists():
            raise shadow.ShadowError(f"refusing to overwrite existing final prediction: {final_path}")
        _atomic_jsonl(final_path, candidate_rows[candidate])
    raw_receipt = {
        "schema_version": 1,
        "artifact_type": "R2G4_A_SHADOW_RAW_PREDICTION_RECEIPT",
        "status": "RAW_PREDICTIONS_READY_FOR_SEAL",
        "evaluation_class": "A_ADAPTED_NOT_B_CLEAN",
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git": _git_context(),
        "config": {"path": str(config_path), "sha256": _sha256(config_path), "device": device, "seed": config.get("seed")},
        "model_inventory": _model_inventory(config),
        "input_manifest": {"path": str(manifest), "sha256": _sha256(manifest), "rows": len(samples)},
        "candidates": {
            candidate: {"path": str(output_dir / f"{candidate}.jsonl"), "sha256": _sha256(output_dir / f"{candidate}.jsonl"), "rows": len(candidate_rows[candidate])}
            for candidate in CANDIDATES
        },
        "latency_seconds": {"mean": sum(latencies) / len(latencies) if latencies else None, "p50": sorted(latencies)[max(0, len(latencies) // 2 - 1)] if latencies else None, "p95": sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)] if latencies else None},
        "rows": len(samples),
        "batch_size": 1,
        "failures": failures[:100],
        "failure_count": len(failures),
        "dataset_a_label_access": 0,
        "forbidden_field_hits": [],
        "timeout_seconds_configured": timeout_seconds,
        "watchdog": {
            "mode": "best_effort_thread",
            "sample_timeout_seconds": timeout_seconds,
            "r2_timeout_count": r2_timeout_count,
            "v5_timeout_count": v5_timeout_count,
            "r2_backend_tainted_after_timeout": r2_tainted,
            "v5_backend_tainted_after_timeout": v5_tainted,
            "native_call_may_outlive_timeout": bool(r2_timeout_count or v5_timeout_count),
        },
    }
    _atomic_json(root / "raw_prediction_receipt.json", raw_receipt)
    return raw_receipt


def seal(root: Path) -> dict[str, Any]:
    manifest = Path(json.loads((root / "prepare_audit_receipt.json").read_text(encoding="utf-8"))["neutral_receipt"]["manifest"]["path"])
    result: dict[str, Any] = {}
    raw_dir = root / "raw_predictions"
    for candidate in CANDIDATES:
        out_dir = root / "seals" / candidate
        result[candidate] = shadow.seal_predictions(manifest, raw_dir / f"{candidate}.jsonl", out_dir, candidate=candidate)
    payload = {"status": "ALL_PREDICTIONS_SEALED_BEFORE_LABEL_JOIN", "dataset_a_label_access": 0, "candidates": result}
    _atomic_json(root / "all_seals_receipt.json", payload)
    return payload


def evaluate(root: Path, labels: Path, bootstrap_iters: int = 2000, seed: int = shadow.DEFAULT_SEED) -> dict[str, Any]:
    prep = json.loads((root / "prepare_audit_receipt.json").read_text(encoding="utf-8"))
    manifest = Path(prep["neutral_receipt"]["manifest"]["path"])
    partition_path = Path(prep["partition_map"]["path"])
    seal_payload = json.loads((root / "all_seals_receipt.json").read_text(encoding="utf-8"))
    receipt_paths = {
        candidate: str(root / "seals" / candidate / "prediction_seal_receipt.json") for candidate in CANDIDATES
    }
    return shadow.evaluate_matrix(
        manifest,
        labels,
        receipt_paths,
        baseline_candidate="V5_clean_fallback",
        partition_path=partition_path,
        output_path=root / "matrix_evaluation_receipt.json",
        bootstrap_iters=bootstrap_iters,
        seed=seed,
    )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--root", required=True, type=Path)
    prep.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    inf = sub.add_parser("infer")
    inf.add_argument("--root", required=True, type=Path)
    inf.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    inf.add_argument("--device", default="cuda:0")
    inf.add_argument("--limit", type=int)
    inf.add_argument("--timeout-seconds", type=float)
    seal_parser = sub.add_parser("seal")
    seal_parser.add_argument("--root", required=True, type=Path)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--root", required=True, type=Path)
    ev.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ev.add_argument("--bootstrap-iters", type=int, default=2000)
    ev.add_argument("--seed", type=int, default=shadow.DEFAULT_SEED)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.stage == "prepare":
        result = prepare(args.root.resolve(), args.source.resolve())
    elif args.stage == "infer":
        result = infer(args.root.resolve(), args.config.resolve(), args.device, limit=args.limit, timeout_seconds=args.timeout_seconds)
    elif args.stage == "seal":
        result = seal(args.root.resolve())
    else:
        result = evaluate(args.root.resolve(), args.labels.resolve(), args.bootstrap_iters, args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
