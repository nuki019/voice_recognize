"""True batch-size-one V56 worker.

The worker is intentionally a separate process per candidate.  It never uses
the sealed text/acoustic caches to construct its prediction.  Those caches are
read only after the live prediction is sealed, solely for the required
bit-for-bit rule-output comparison performed by the parent campaign runner.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
import soundfile as sf

from . import v43r1_v46r1_campaign as r1
from . import v48_v56_successor as campaign
from . import v41b_chinese_enrollment_tracker as v41b


CANDIDATES = (
    "V56a_skip_equal_qwen",
    "V56b_skip_track_asr_after_reject",
    "V56c_skip_separation_when_stable",
    "V56d_conflict_only_expensive_path",
)


class Batch1Failure(RuntimeError):
    pass


def _atomic_npz(path: Path, **arrays: Any) -> str:
    if path.is_file():
        with np.load(path, allow_pickle=False) as prior:
            if set(prior.files) != set(arrays):
                raise Batch1Failure(f"existing NPZ schema drift: {path}")
            for key, value in arrays.items():
                if not np.array_equal(prior[key], np.asarray(value)):
                    raise Batch1Failure(f"existing NPZ content drift: {path}:{key}")
        return campaign.sha256_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    return campaign.sha256_file(path)


def _atomic_json_replace(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temporary.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _resume(path: Path, identifiers: Sequence[str], label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = campaign.read_jsonl(path)
    observed = [str(row.get("row_id") or "") for row in rows]
    if observed != list(identifiers[: len(observed)]) or len(observed) != len(set(observed)):
        raise Batch1Failure(f"{label} checkpoint is not an exact row-id prefix")
    return rows


def _seal_checkpoint(partial: Path, sealed: Path, rows: list[dict[str, Any]], identifiers: Sequence[str]) -> str:
    if [str(row.get("row_id") or "") for row in rows] != list(identifiers):
        raise Batch1Failure(f"cannot seal incomplete checkpoint: {sealed}")
    if sealed.is_file():
        prior = campaign.read_jsonl(sealed)
        if prior != rows:
            raise Batch1Failure(f"sealed checkpoint drift: {sealed}")
        return campaign.sha256_file(sealed)
    digest = campaign.write_jsonl_new(sealed, rows)
    return digest


def _append(path: Path, row: dict[str, Any]) -> None:
    campaign.append_jsonl_checkpoint(path, [row])


def _percentile(values: Iterable[float], probability: float) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    return float(np.quantile(array, probability)) if array.size else 0.0


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class RuntimeStats:
    def __init__(self, state_path: Path | None = None, timeout_seconds: float | None = None) -> None:
        self.state_path = state_path
        self.timeout_seconds = float(timeout_seconds) if timeout_seconds is not None else None
        self.started = time.perf_counter()
        prior = campaign.read_json(state_path) if state_path is not None and state_path.is_file() else {}
        self.prior_wall_seconds = float(prior.get("accumulated_wall_seconds", 0.0))
        self.model_load_seconds = float(prior.get("model_load_seconds", 0.0))
        self.row_latency_ms: defaultdict[str, float] = defaultdict(
            float, {str(key): float(value) for key, value in dict(prior.get("row_latency_ms", {})).items()}
        )
        self.calls: Counter[str] = Counter({str(key): int(value) for key, value in dict(prior.get("calls", {})).items()})
        self.fallbacks: Counter[str] = Counter(
            {str(key): int(value) for key, value in dict(prior.get("fallbacks", {})).items()}
        )
        self.oom_batch_reductions = int(prior.get("oom_batch_reductions", 0))
        self.peak_rss_bytes = int(prior.get("peak_rss_bytes", 0))
        try:
            import psutil

            self._process = psutil.Process()
        except Exception:
            self._process = None

    def sample(self) -> None:
        if self._process is not None:
            self.peak_rss_bytes = max(self.peak_rss_bytes, int(self._process.memory_info().rss))

    def persist(self) -> None:
        if self.state_path is None:
            return
        self.sample()
        _atomic_json_replace(
            self.state_path,
            {
                "schema_version": 1,
                "artifact_type": "V56_BATCH1_RUNTIME_CHECKPOINT",
                "updated_at": campaign.utc_now(),
                "accumulated_wall_seconds": self.prior_wall_seconds + (time.perf_counter() - self.started),
                "model_load_seconds": self.model_load_seconds,
                "row_latency_ms": dict(self.row_latency_ms),
                "calls": dict(self.calls),
                "fallbacks": dict(self.fallbacks),
                "oom_batch_reductions": self.oom_batch_reductions,
                "peak_rss_bytes": self.peak_rss_bytes,
            },
        )

    @contextmanager
    def row_call(self, row_id: str, name: str) -> Iterator[None]:
        started = time.perf_counter()
        self.calls[name] += 1
        try:
            yield
        finally:
            elapsed = time.perf_counter() - started
            self.row_latency_ms[row_id] += elapsed * 1000.0
            self.sample()
            self.persist()
            if self.timeout_seconds is not None and elapsed > self.timeout_seconds:
                raise TimeoutError(f"{name} exceeded {self.timeout_seconds:.3f}s for {row_id}")

    @contextmanager
    def model_load(self) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.model_load_seconds += time.perf_counter() - started
            self.sample()
            self.persist()

    def receipt(self, torch: Any | None) -> dict[str, Any]:
        latencies = list(self.row_latency_ms.values())
        return {
            "model_load_seconds": float(self.model_load_seconds),
            "end_to_end_seconds": float(self.prior_wall_seconds + time.perf_counter() - self.started),
            "row_latency_ms_p50": _percentile(latencies, 0.50),
            "row_latency_ms_p95": _percentile(latencies, 0.95),
            "peak_vram_allocated_mb": (
                float(torch.cuda.max_memory_allocated() / 1048576) if torch is not None and torch.cuda.is_available() else 0.0
            ),
            "peak_vram_reserved_mb": (
                float(torch.cuda.max_memory_reserved() / 1048576) if torch is not None and torch.cuda.is_available() else 0.0
            ),
            "peak_rss_mb": float(self.peak_rss_bytes / 1048576),
            "actual_call_counts": dict(sorted(self.calls.items())),
            "oom_batch_reductions": int(self.oom_batch_reductions),
            "fallback_counts": dict(sorted(self.fallbacks.items())),
        }


def _release(value: Any, torch: Any | None = None) -> None:
    del value
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _manifest(cfg: dict[str, Any], split: str) -> tuple[list[str], list[dict[str, Any]]]:
    artifacts = campaign._split_artifacts(cfg, split)
    rows = campaign.read_jsonl(artifacts["manifest"])
    expected = int(cfg["fresh_external_test"]["rows"]) if split == "fresh_test" else int(cfg["master_campaign"]["expected_a_rows"])
    identifiers = campaign.strict_ids(rows, expected, f"V56 batch1 {split} manifest")
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    hits = campaign.forbidden_hits(rows, forbidden)
    if hits:
        raise Batch1Failure(f"V56 batch1 neutral manifest contains forbidden fields: {hits}")
    return identifiers, rows


def _load_firered(cfg: dict[str, Any]) -> tuple[Any, Any]:
    import torch
    from src.v30_waketrack_p0l_separated_asr import prepare_firered

    model_cfg = cfg["models"]["firered"]
    prepare_firered(campaign.resolve(model_cfg["code_root"]))
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    model = FireRedAsr2.from_pretrained(
        "aed", str(campaign.resolve(model_cfg["model_root"])), FireRedAsr2Config(**model_cfg["decode"])
    )
    smoke = model.transcribe(["v56_batch1_warmup"], [str(campaign.resolve(model_cfg["smoke_wav"]))])
    if not smoke or str(smoke[0].get("text", "")) != "你好世界":
        raise Batch1Failure(f"FireRed warmup drift: {smoke}")
    torch.cuda.synchronize()
    return model, torch


def _firered_text(model: Any, row_id: str, path: Path) -> str:
    value = model.transcribe([row_id], [str(path)])
    if not value:
        raise Batch1Failure(f"FireRed returned no row for {row_id}")
    return campaign.clean_text(value[0].get("text", ""))


def _raw_asr_pass(
    cfg: dict[str, Any], root: Path, identifiers: Sequence[str], rows: Sequence[dict[str, Any]], stats: RuntimeStats
) -> list[dict[str, Any]]:
    partial = root / "raw_texts.partial.jsonl"
    sealed = root / "raw_texts_sealed.jsonl"
    if sealed.is_file():
        values = campaign.read_jsonl(sealed)
        if [str(row["row_id"]) for row in values] != list(identifiers):
            raise Batch1Failure("raw ASR seal order drift")
        return values
    existing = _resume(partial, identifiers, "raw ASR")
    if existing:
        # A row is appended only after all three ASRs have succeeded or recorded
        # their row-local fallback, so an exact prefix is safe to resume.
        start = len(existing)
    else:
        start = 0
    # The three models are loaded one at a time.  Their results are first kept
    # in append-only source checkpoints and joined only after all sources seal.
    source_rows: dict[str, list[dict[str, Any]]] = {}
    source_specs = ("firered_raw", "sensevoice_raw", "paraformer_raw")
    for source in source_specs:
        source_partial = root / f"{source}.partial.jsonl"
        source_sealed = root / f"{source}_sealed.jsonl"
        current = _resume(source_partial, identifiers, source)
        if source_sealed.is_file():
            current = campaign.read_jsonl(source_sealed)
            if [str(row["row_id"]) for row in current] != list(identifiers):
                raise Batch1Failure(f"{source} seal order drift")
            source_rows[source] = current
            continue
        if source == "firered_raw":
            with stats.model_load():
                backend, torch = _load_firered(cfg)
            for row_id, row in zip(identifiers[len(current) :], rows[len(current) :], strict=True):
                try:
                    with stats.row_call(row_id, "firered_raw_asr"):
                        text = _firered_text(backend, row_id, Path(str(row["command_audio"])))
                    status = "ok"
                except Exception as error:
                    text, status = "", f"row_fallback:{type(error).__name__}"
                    stats.fallbacks["firered_raw"] += 1
                item = {"row_id": row_id, "text": text, "status": status}
                _append(source_partial, item)
                current.append(item)
                print(f"V56 batch1 raw {source} {len(current)}/{len(identifiers)}", flush=True)
            _release(backend, torch)
        else:
            from .batched_asr import ASRItem, FunASRBatchASR

            name = "sensevoice" if source == "sensevoice_raw" else "paraformer"
            spec = cfg["models"][name]
            with stats.model_load():
                backend = FunASRBatchASR(
                    model=str(campaign.resolve(spec["model_path"])),
                    device="cuda",
                    language=spec.get("language"),
                    use_itn=spec.get("use_itn"),
                    batch_input=False,
                )
            import torch

            for row_id, row in zip(identifiers[len(current) :], rows[len(current) :], strict=True):
                try:
                    with stats.row_call(row_id, source + "_asr"):
                        result = backend.transcribe_many([ASRItem(item_id=row_id, audio_path=Path(str(row["command_audio"])))])
                        text = campaign.clean_text(result[row_id].text)
                    status = "ok"
                except Exception as error:
                    text, status = "", f"row_fallback:{type(error).__name__}"
                    stats.fallbacks[source] += 1
                item = {"row_id": row_id, "text": text, "status": status}
                _append(source_partial, item)
                current.append(item)
                print(f"V56 batch1 raw {source} {len(current)}/{len(identifiers)}", flush=True)
            _release(backend, torch)
        _seal_checkpoint(source_partial, source_sealed, current, identifiers)
        source_rows[source] = current
    joined = existing
    for index in range(start, len(identifiers)):
        row_id = identifiers[index]
        item = {
            "row_id": row_id,
            "firered_raw": source_rows["firered_raw"][index]["text"],
            "sensevoice_raw": source_rows["sensevoice_raw"][index]["text"],
            "paraformer_raw": source_rows["paraformer_raw"][index]["text"],
            "source_status": {source: source_rows[source][index]["status"] for source in source_specs},
        }
        _append(partial, item)
        joined.append(item)
    _seal_checkpoint(partial, sealed, joined, identifiers)
    return joined


def _qwen_pragmatic_pass(
    cfg: dict[str, Any], root: Path, identifiers: Sequence[str], texts: Sequence[str], name: str, stats: RuntimeStats
) -> list[dict[str, Any]]:
    partial = root / f"{name}.partial.jsonl"
    sealed = root / f"{name}_sealed.jsonl"
    if sealed.is_file():
        values = campaign.read_jsonl(sealed)
        if [str(row["row_id"]) for row in values] != list(identifiers):
            raise Batch1Failure(f"{name} seal order drift")
        return values
    values = _resume(partial, identifiers, name)
    with stats.model_load():
        model, tokenizer, torch = r1.load_qwen(r1.config())
    for row_id, text in zip(identifiers[len(values) :], texts[len(values) :], strict=True):
        try:
            if campaign.clean_text(text):
                with stats.row_call(row_id, "qwen_pragmatics"):
                    raw = r1.generate_pragmatic_batch(r1.config(), model, tokenizer, torch, [text])[0]
                    torch.cuda.synchronize()
                parsed = campaign.parse_pragmatic_output(raw, text)
                stats.calls["qwen_total"] += 1
            else:
                parsed = {
                    "speech_act": "unknown",
                    "response_obligation": "none",
                    "grounded_request": "",
                    "decision": "reject",
                    "valid": True,
                }
            item = {"row_id": row_id, **parsed}
        except Exception as error:
            stats.fallbacks["qwen_pragmatics"] += 1
            item = {
                "row_id": row_id,
                "speech_act": "unknown",
                "response_obligation": "unknown",
                "grounded_request": "",
                "decision": "keep",
                "valid": False,
                "error_type": type(error).__name__,
            }
        _append(partial, item)
        values.append(item)
        print(f"V56 batch1 {name} {len(values)}/{len(identifiers)}", flush=True)
    _release(model, torch)
    del tokenizer
    _seal_checkpoint(partial, sealed, values, identifiers)
    return values


def _speaker_raw_pass(
    cfg: dict[str, Any], root: Path, identifiers: Sequence[str], rows: Sequence[dict[str, Any]], backbone: str, stats: RuntimeStats
) -> list[dict[str, Any]]:
    partial = root / f"raw_presence_{backbone}.partial.jsonl"
    sealed = root / f"raw_presence_{backbone}_sealed.jsonl"
    if sealed.is_file():
        values = campaign.read_jsonl(sealed)
        if [str(row["row_id"]) for row in values] != list(identifiers):
            raise Batch1Failure(f"raw presence {backbone} order drift")
        return values
    values = _resume(partial, identifiers, f"raw presence {backbone}")
    from src.batched_speaker import FunASRBatchSpeakerScorer

    model_key = "eres2netv2" if backbone == "eres" else "campp"
    with stats.model_load():
        scorer = FunASRBatchSpeakerScorer(model=cfg["models"][model_key]["model_id"], device="cuda", batch_input=False)
    import torch

    for row_id, row in zip(identifiers[len(values) :], rows[len(values) :], strict=True):
        try:
            scorer.cache.clear()
            with stats.row_call(row_id, backbone + "_raw_presence"):
                wake = scorer._embed_one(Path(str(row["wake_audio"]))).detach().cpu().numpy().astype(np.float32)
                scorer.cache.clear()
                command = scorer._embed_one(Path(str(row["command_audio"]))).detach().cpu().numpy().astype(np.float32)
            score = float(np.dot(wake, command))
            item = {"row_id": row_id, "score": score, "status": "ok"}
        except Exception as error:
            stats.fallbacks[backbone + "_raw_presence"] += 1
            item = {"row_id": row_id, "score": -1000000000.0, "status": f"row_fallback:{type(error).__name__}"}
        _append(partial, item)
        values.append(item)
        print(f"V56 batch1 raw presence {backbone} {len(values)}/{len(identifiers)}", flush=True)
    _release(scorer, torch)
    _seal_checkpoint(partial, sealed, values, identifiers)
    return values


def _raw_family_actions(raw: dict[str, Any], cfg: dict[str, Any], weights: dict[str, float]) -> tuple[dict[str, str], dict[str, Any]]:
    texts = {
        "v5": str(raw.get("sensevoice_raw") or ""),
        "firered_raw": str(raw.get("firered_raw") or ""),
        "firered_track_top1": "",
        "firered_track_top2": "",
        "sensevoice_raw": str(raw.get("sensevoice_raw") or ""),
        "paraformer_raw": str(raw.get("paraformer_raw") or ""),
    }
    vote = campaign.family_vote(texts, cfg, weights)
    return texts, vote


def _plan_rows(
    cfg: dict[str, Any], candidate: str, identifiers: Sequence[str], raw: Sequence[dict[str, Any]],
    weights: dict[str, float], raw_pragmatics: Sequence[dict[str, Any]] | None,
    raw_presence: tuple[Sequence[dict[str, Any]], Sequence[dict[str, Any]]] | None,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    low, high = map(float, cfg["v56"]["raw_presence_gray_zone"])
    for index, row_id in enumerate(identifiers):
        _, vote = _raw_family_actions(raw[index], cfg, weights)
        if candidate == "V56b_skip_track_asr_after_reject":
            pragma = dict(raw_pragmatics[index]) if raw_pragmatics is not None else {}
            keep = not (
                bool(pragma.get("valid"))
                and (str(pragma.get("decision")) == "reject" or str(pragma.get("response_obligation")) == "none")
            )
            result.append(
                {
                    "row_id": row_id,
                    "needs_full": True,
                    "forced_reject_after_raw_pragmatics": not keep,
                    "fast_output": "",
                    "reason": "raw_keep" if keep else "raw_pragmatic_reject_skip_track_asr",
                }
            )
        elif candidate == "V56c_skip_separation_when_stable":
            if raw_presence is None:
                raise Batch1Failure("V56c requires live dual-backbone raw presence")
            score = min(float(raw_presence[0][index]["score"]), float(raw_presence[1][index]["score"]))
            stable = bool(
                int(vote["supporting_families"]) >= 3
                and float(vote["margin"]) >= 2.0
                and (score <= low or score >= high)
            )
            fast = "" if score <= low else campaign.clean_text(vote["text"])
            result.append(
                {
                    "row_id": row_id,
                    "needs_full": not stable,
                    "fast_output": fast if stable else "",
                    "reason": "stable_fastpath" if stable else "full_path",
                    "raw_presence": score,
                    "family_support": int(vote["supporting_families"]),
                    "family_margin": float(vote["margin"]),
                }
            )
        else:
            result.append({"row_id": row_id, "needs_full": True, "fast_output": "", "reason": "full_path"})
    return result


def _separate_rows(
    cfg: dict[str, Any], root: Path, identifiers: Sequence[str], manifest: Sequence[dict[str, Any]],
    plan: Sequence[dict[str, Any]], stats: RuntimeStats,
) -> dict[str, dict[str, Any]]:
    index_path = root / "separation_index.partial.jsonl"
    sealed_path = root / "separation_index_sealed.jsonl"
    needed_ids = [row_id for row_id, item in zip(identifiers, plan, strict=True) if bool(item["needs_full"])]
    if sealed_path.is_file():
        values = campaign.read_jsonl(sealed_path)
        if [str(row["row_id"]) for row in values] != needed_ids:
            raise Batch1Failure("V56 live separation index drift")
        return {str(row["row_id"]): row for row in values}
    values = _resume(index_path, needed_ids, "V56 live separation")
    row_map = {str(row["row_id"]): row for row in manifest}
    import torch
    from src.v30_waketrack_p0h_raw_chunk_identity import load_separator_model

    with stats.model_load():
        wrapper, model = load_separator_model(campaign.resolve(cfg["models"]["mossformer"]["runtime"]))
    sample_rate = int(cfg["audio"]["sample_rate_hz"])
    canonical = int(round(float(cfg["audio"]["canonical_seconds"]) * sample_rate))
    starts = list(map(int, cfg["audio"]["chunk_start_samples"]))
    chunk_samples = int(cfg["audio"]["chunk_samples"])
    peak_limit = float(cfg["audio"]["peak_limit"])
    for row_id in needed_ids[len(values) :]:
        row = row_map[row_id]
        try:
            with stats.row_call(row_id, "separator"):
                wake = v41b.load_audio(Path(str(row["wake_audio"])), sample_rate, canonical)
                command = v41b.load_audio(Path(str(row["command_audio"])), sample_rate, canonical)
                wake_chunks = np.stack([wake[start : start + chunk_samples] for start in starts]).astype(np.float32)
                command_chunks = np.stack([command[start : start + chunk_samples] for start in starts]).astype(np.float32)
                wake_tracks = np.concatenate([v41b._separator_batches(model, value[None, :], 1)[0] for value in wake_chunks], axis=0)
                command_tracks = np.concatenate([v41b._separator_batches(model, value[None, :], 1)[0] for value in command_chunks], axis=0)
                physical_wake, _, _ = v41b.overlap_add_physical_tracks(wake_tracks, starts, canonical, peak_limit)
            digest = campaign.sha256_text(row_id)[:24]
            npz_path = root / "separated" / f"{digest}.npz"
            _atomic_npz(
                npz_path,
                wake_tracks=wake_tracks.astype(np.float32),
                command_tracks=command_tracks.astype(np.float32),
                starts=np.asarray(starts, dtype=np.int32),
            )
            wake_paths = []
            for track in range(2):
                path = root / "wake_tracks" / digest / f"track_{track}.wav"
                if not path.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial.wav")
                    sf.write(temporary, physical_wake[track], sample_rate, subtype="PCM_16")
                    os.replace(temporary, path)
                wake_paths.append(str(path))
            item = {
                "row_id": row_id,
                "separation_path": str(npz_path),
                "wake_track_paths": wake_paths,
                "status": "ok",
            }
        except torch.cuda.OutOfMemoryError:
            stats.oom_batch_reductions += 1
            stats.fallbacks["separator_oom"] += 1
            torch.cuda.empty_cache()
            item = {"row_id": row_id, "separation_path": "", "wake_track_paths": [], "status": "row_fallback:OutOfMemoryError"}
        except Exception as error:
            stats.fallbacks["separator"] += 1
            item = {"row_id": row_id, "separation_path": "", "wake_track_paths": [], "status": f"row_fallback:{type(error).__name__}"}
        _append(index_path, item)
        values.append(item)
        print(f"V56 batch1 separation {len(values)}/{len(needed_ids)}", flush=True)
    _release(model, torch)
    del wrapper
    _seal_checkpoint(index_path, sealed_path, values, needed_ids)
    stats.calls["separator_rows"] = len(needed_ids)
    return {str(row["row_id"]): row for row in values}


def _wake_track_asr(
    cfg: dict[str, Any], root: Path, needed_ids: Sequence[str], separated: dict[str, dict[str, Any]], stats: RuntimeStats
) -> dict[str, dict[str, Any]]:
    partial = root / "wake_track_asr.partial.jsonl"
    sealed = root / "wake_track_asr_sealed.jsonl"
    if sealed.is_file():
        values = campaign.read_jsonl(sealed)
        if [str(row["row_id"]) for row in values] != list(needed_ids):
            raise Batch1Failure("wake-track ASR order drift")
        return {str(row["row_id"]): row for row in values}
    values = _resume(partial, needed_ids, "wake-track ASR")
    with stats.model_load():
        model, torch = _load_firered(cfg)
    for row_id in needed_ids[len(values) :]:
        item = separated[row_id]
        texts = ["", ""]
        statuses = ["upstream_fallback", "upstream_fallback"]
        if item["status"] == "ok":
            for track, value in enumerate(item["wake_track_paths"]):
                try:
                    with stats.row_call(row_id, "wake_track_asr"):
                        texts[track] = _firered_text(model, f"{row_id}:wake:{track}", Path(str(value)))
                    statuses[track] = "ok"
                except Exception as error:
                    statuses[track] = f"row_fallback:{type(error).__name__}"
                    stats.fallbacks["wake_track_asr"] += 1
        row = {"row_id": row_id, "track_texts": texts, "track_status": statuses}
        _append(partial, row)
        values.append(row)
        print(f"V56 batch1 wake-track ASR {len(values)}/{len(needed_ids)}", flush=True)
    _release(model, torch)
    _seal_checkpoint(partial, sealed, values, needed_ids)
    return {str(row["row_id"]): row for row in values}


def _embed_one_no_cache(scorer: Any, path: Path) -> np.ndarray:
    scorer.cache.clear()
    value = scorer._embed_one(path).detach().cpu().numpy().astype(np.float32)
    scorer.cache.clear()
    if value.ndim != 1 or not np.isfinite(value).all():
        raise Batch1Failure(f"invalid speaker embedding: {path}")
    return value


def _score_payload_for_row(
    scorer: Any,
    row: dict[str, Any],
    separation: dict[str, Any],
    wake_asr: dict[str, Any],
    sample_rate: int,
    temporary_root: Path,
) -> dict[str, Any]:
    if separation["status"] != "ok":
        raise Batch1Failure("cannot score a failed separation")
    with np.load(Path(str(separation["separation_path"])), allow_pickle=False) as payload:
        command_tracks = payload["command_tracks"].astype(np.float32)
        starts = payload["starts"].astype(int).tolist()
    wake_paths = [Path(str(value)) for value in separation["wake_track_paths"]]
    raw_wake = _embed_one_no_cache(scorer, Path(str(row["wake_audio"])))
    wake_tracks = np.stack([_embed_one_no_cache(scorer, path) for path in wake_paths])
    raw_command = _embed_one_no_cache(scorer, Path(str(row["command_audio"])))
    digest = campaign.sha256_text(str(row["row_id"]))[:24]
    directory = temporary_root / digest
    directory.mkdir(parents=True, exist_ok=True)
    track_embeddings: list[np.ndarray] = []
    for window in range(command_tracks.shape[0]):
        for track in range(2):
            path = directory / f"w{window}_t{track}.wav"
            sf.write(path, command_tracks[window, track], sample_rate, subtype="PCM_16")
            track_embeddings.append(_embed_one_no_cache(scorer, path))
            path.unlink(missing_ok=True)
    try:
        directory.rmdir()
    except OSError:
        pass
    track_matrix = np.stack(track_embeddings).reshape(command_tracks.shape[0], 2, -1)
    content = np.asarray(
        [
            v41b.normalized_text_similarity(str(row["wake_text"]), str(wake_asr["track_texts"][0])),
            v41b.normalized_text_similarity(str(row["wake_text"]), str(wake_asr["track_texts"][1])),
        ],
        dtype=np.float32,
    )
    selected = int(np.argmax(content))
    margin = float(abs(content[0] - content[1]))
    from src.v41_enrollment_anchored_tracker import overlap_continuity

    return {
        "raw_to_raw": np.asarray(float(np.dot(raw_command, raw_wake)), dtype=np.float32),
        "raw_to_wake_tracks": np.einsum("d,td->t", raw_command, wake_tracks).astype(np.float32),
        "tracks_to_raw": np.einsum("ctd,d->ct", track_matrix, raw_wake).astype(np.float32),
        "tracks_to_wake_tracks": np.einsum("ctd,kd->ctk", track_matrix, wake_tracks).astype(np.float32),
        "wake_content_similarity": content,
        "wake_content_selected_track": np.asarray(selected, dtype=np.int8),
        "wake_content_margin": np.asarray(margin, dtype=np.float32),
        "activity": np.sqrt(np.mean(command_tracks * command_tracks, axis=-1) + 1e-12).astype(np.float32),
        "continuity": overlap_continuity(command_tracks, starts).astype(np.float32),
    }


def _speaker_full_pass(
    cfg: dict[str, Any], root: Path, needed_ids: Sequence[str], manifest: dict[str, dict[str, Any]],
    separated: dict[str, dict[str, Any]], wake_asr: dict[str, dict[str, Any]], backbone: str, stats: RuntimeStats,
) -> dict[str, dict[str, Any]]:
    partial = root / f"full_score_{backbone}.partial.jsonl"
    sealed = root / f"full_score_{backbone}_sealed.jsonl"
    if sealed.is_file():
        values = campaign.read_jsonl(sealed)
        if [str(row["row_id"]) for row in values] != list(needed_ids):
            raise Batch1Failure(f"full speaker score {backbone} order drift")
        return {str(row["row_id"]): row for row in values}
    values = _resume(partial, needed_ids, f"full speaker score {backbone}")
    from src.batched_speaker import FunASRBatchSpeakerScorer

    model_key = "eres2netv2" if backbone == "eres" else "campp"
    with stats.model_load():
        scorer = FunASRBatchSpeakerScorer(model=cfg["models"][model_key]["model_id"], device="cuda", batch_input=False)
    import torch

    temporary_root = root / f"embedding_audio_{backbone}"
    sample_rate = int(cfg["audio"]["sample_rate_hz"])
    for row_id in needed_ids[len(values) :]:
        try:
            with stats.row_call(row_id, backbone + "_full_speaker"):
                payload = _score_payload_for_row(
                    scorer, manifest[row_id], separated[row_id], wake_asr[row_id], sample_rate, temporary_root
                )
            item = {
                "row_id": row_id,
                "status": "ok",
                "payload": {
                    key: (value.tolist() if isinstance(value, np.ndarray) else value)
                    for key, value in payload.items()
                },
            }
        except Exception as error:
            stats.fallbacks[backbone + "_full_speaker"] += 1
            item = {"row_id": row_id, "status": f"row_fallback:{type(error).__name__}", "payload": {}}
        _append(partial, item)
        values.append(item)
        print(f"V56 batch1 full speaker {backbone} {len(values)}/{len(needed_ids)}", flush=True)
    _release(scorer, torch)
    _seal_checkpoint(partial, sealed, values, needed_ids)
    return {str(row["row_id"]): row for row in values}


def _numpy_score_payload(row: dict[str, Any]) -> dict[str, np.ndarray]:
    return {key: np.asarray(value) for key, value in row["payload"].items()}


def _live_bundles(
    cfg: dict[str, Any], root: Path, needed_ids: Sequence[str], separated: dict[str, dict[str, Any]],
    eres: dict[str, dict[str, Any]], campp: dict[str, dict[str, Any]], raw: dict[str, dict[str, Any]], stats: RuntimeStats,
) -> dict[str, dict[str, Any]]:
    partial = root / "live_bundle.partial.jsonl"
    sealed = root / "live_bundle_sealed.jsonl"
    if sealed.is_file():
        values = campaign.read_jsonl(sealed)
        if [str(row["row_id"]) for row in values] != list(needed_ids):
            raise Batch1Failure("live bundle order drift")
        return {str(row["row_id"]): row for row in values}
    values = _resume(partial, needed_ids, "live bundle")
    sample_rate = int(cfg["audio"]["sample_rate_hz"])
    canonical = int(round(float(cfg["audio"]["canonical_seconds"]) * sample_rate))
    peak_limit = float(cfg["audio"]["peak_limit"])
    for row_id in needed_ids[len(values) :]:
        try:
            if eres[row_id]["status"] != "ok" or campp[row_id]["status"] != "ok":
                raise Batch1Failure("speaker-score upstream fallback")
            feature, detail = campaign.acoustic_feature_row(
                _numpy_score_payload(eres[row_id]), _numpy_score_payload(campp[row_id]), cfg
            )
            tracker = detail["global_tracker"]
            with np.load(Path(str(separated[row_id]["separation_path"])), allow_pickle=False) as payload:
                tracks = payload["command_tracks"].astype(np.float32)
                starts = payload["starts"].astype(int).tolist()
            top1 = campaign.overlap_add_path(
                tracks, starts, list(map(int, tracker["reconstruction_target_path"])), canonical, peak_limit
            )
            top2 = campaign.overlap_add_path(
                tracks, starts, list(map(int, tracker["reconstruction_second_target_path"])), canonical, peak_limit
            )
            digest = campaign.sha256_text(row_id)[:24]
            track_paths: list[str] = []
            track_qa: dict[str, Any] = {}
            for name, audio in (("top1", top1), ("top2", top2)):
                path = root / "target_tracks" / name / f"{digest}.wav"
                campaign._write_wav_once(path, audio, sample_rate)
                track_paths.append(str(path))
                track_qa[name] = campaign._audio_qa(audio, sample_rate, canonical)
            item = {
                "row_id": row_id,
                "status": "ok",
                "texts": {
                    "v5": raw[row_id]["sensevoice_raw"],
                    "firered_raw": raw[row_id]["firered_raw"],
                    "firered_track_top1": "",
                    "firered_track_top2": "",
                    "sensevoice_raw": raw[row_id]["sensevoice_raw"],
                    "paraformer_raw": raw[row_id]["paraformer_raw"],
                },
                "acoustic": {key: float(value) for key, value in feature.items()},
                "dp": _jsonable(detail["dp"]),
                "global_tracker": _jsonable(detail["global_tracker"]),
                "wake_hypotheses": _jsonable(detail["wake_hypotheses"]),
                "track_paths": {"top1": track_paths[0], "top2": track_paths[1]},
                "track_qa": track_qa,
            }
        except Exception as error:
            stats.fallbacks["live_bundle"] += 1
            item = {
                "row_id": row_id,
                "status": f"row_fallback:{type(error).__name__}",
                "texts": {
                    "v5": raw[row_id]["sensevoice_raw"],
                    "firered_raw": raw[row_id]["firered_raw"],
                    "firered_track_top1": "",
                    "firered_track_top2": "",
                    "sensevoice_raw": raw[row_id]["sensevoice_raw"],
                    "paraformer_raw": raw[row_id]["paraformer_raw"],
                },
            }
        _append(partial, item)
        values.append(item)
        print(f"V56 batch1 live bundles {len(values)}/{len(needed_ids)}", flush=True)
    _seal_checkpoint(partial, sealed, values, needed_ids)
    return {str(row["row_id"]): row for row in values}


def _preliminary_v56d_conflict(texts: dict[str, str], cfg: dict[str, Any], weights: dict[str, float]) -> bool:
    return campaign._v56d_preliminary_conflict(
        {
            "texts": texts,
            "track_qa": {
                "top1": {"finite": True, "track_alignment": True, "empty_track": not bool(texts.get("firered_track_top1"))},
                "top2": {"finite": True, "track_alignment": True, "empty_track": True},
            },
        },
        cfg,
        weights,
    )


def _track_asr_pass(
    cfg: dict[str, Any], root: Path, candidate: str, baseline: str, needed_ids: Sequence[str],
    bundles: dict[str, dict[str, Any]], weights: dict[str, float], freeze: dict[str, Any],
    plan: dict[str, dict[str, Any]], stats: RuntimeStats,
) -> dict[str, dict[str, Any]]:
    partial = root / "track_asr.partial.jsonl"
    sealed = root / "track_asr_sealed.jsonl"
    if sealed.is_file():
        values = campaign.read_jsonl(sealed)
        if [str(row["row_id"]) for row in values] != list(needed_ids):
            raise Batch1Failure("track ASR order drift")
        return {str(row["row_id"]): row for row in values}
    values = _resume(partial, needed_ids, "track ASR")
    with stats.model_load():
        model, torch = _load_firered(cfg)
    baseline_needs_family = baseline in {
        "V55b_acoustic_plus_family_vote",
        "V55c_acoustic_plus_vote_plus_pragmatics",
        "V55d_conflict_only_qwen_id_selector",
    }
    for row_id in needed_ids[len(values) :]:
        bundle = bundles[row_id]
        top1 = top2 = ""
        top1_status = top2_status = "not_called"
        conflict = False
        acoustic = False
        if bundle["status"] == "ok":
            acoustic, _ = _acoustic_accept(bundle, freeze)
        forced_reject = bool(plan[row_id].get("forced_reject_after_raw_pragmatics"))
        if bundle["status"] == "ok" and acoustic and not forced_reject:
            try:
                with stats.row_call(row_id, "track_asr_top1"):
                    top1 = _firered_text(model, f"{row_id}:top1", Path(bundle["track_paths"]["top1"]))
                top1_status = "ok"
            except Exception as error:
                top1_status = f"row_fallback:{type(error).__name__}"
                stats.fallbacks["track_asr_top1"] += 1
            texts = dict(bundle["texts"])
            texts["firered_track_top1"] = top1
            if candidate == "V56d_conflict_only_expensive_path":
                conflict = _preliminary_v56d_conflict(texts, cfg, weights)
                need_top2 = conflict
            else:
                need_top2 = baseline_needs_family
            if need_top2:
                try:
                    with stats.row_call(row_id, "track_asr_top2"):
                        top2 = _firered_text(model, f"{row_id}:top2", Path(bundle["track_paths"]["top2"]))
                    top2_status = "ok"
                except Exception as error:
                    top2_status = f"row_fallback:{type(error).__name__}"
                    stats.fallbacks["track_asr_top2"] += 1
        item = {
            "row_id": row_id,
            "top1": top1,
            "top2": top2,
            "top1_status": top1_status,
            "top2_status": top2_status,
            "preliminary_conflict": conflict,
            "acoustic_gate_passed_before_track_asr": acoustic,
            "forced_reject_after_raw_pragmatics": forced_reject,
        }
        _append(partial, item)
        values.append(item)
        print(f"V56 batch1 track ASR {len(values)}/{len(needed_ids)}", flush=True)
    _release(model, torch)
    _seal_checkpoint(partial, sealed, values, needed_ids)
    return {str(row["row_id"]): row for row in values}


def _call_pragmatics(
    model: Any, tokenizer: Any, torch: Any, text: str, row_id: str, stats: RuntimeStats
) -> dict[str, Any]:
    if not campaign.clean_text(text):
        return {
            "speech_act": "unknown",
            "response_obligation": "none",
            "grounded_request": "",
            "decision": "reject",
            "valid": True,
        }
    with stats.row_call(row_id, "qwen_pragmatics"):
        raw = r1.generate_pragmatic_batch(r1.config(), model, tokenizer, torch, [text])[0]
        torch.cuda.synchronize()
    stats.calls["qwen_total"] += 1
    return campaign.parse_pragmatic_output(raw, text)


def _call_selector(
    cfg: dict[str, Any], model: Any, tokenizer: Any, torch: Any, actions: dict[str, str], row_id: str,
    stats: RuntimeStats,
) -> tuple[str, bool, bool]:
    request = campaign._selector_request(actions)
    fallback_order = ("A4_family_vote", "A2_firered_track_top1", "A1_firered_raw", "A5_firered_track_top2")
    if request is None:
        chosen = next((key for key in fallback_order if campaign.normalize_text(actions.get(key, ""))), "A0_empty")
        return chosen, False, True
    _, candidates = request
    try:
        with stats.row_call(row_id, "qwen_selector"):
            raw = campaign._generate_selector_batch(cfg, model, tokenizer, torch, [candidates])[0]
            torch.cuda.synchronize()
        stats.calls["qwen_total"] += 1
        chosen, valid = campaign._parse_selector_output(raw, candidates)
        if valid and chosen is not None:
            return chosen, True, True
    except Exception:
        stats.fallbacks["qwen_selector"] += 1
    chosen = next((key for key in fallback_order if key in candidates), next(iter(candidates)))
    return chosen, True, False


def _acoustic_accept(bundle: dict[str, Any], freeze: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    accepted, score, threshold, status = campaign._gate_accept(bundle, freeze, "V52d_target_plus_interferer_bank")
    tracker = bundle["global_tracker"]
    final = bool(accepted and tracker["accepted"] and int(tracker["target_windows"]) >= 2)
    return final, {"score": score, "threshold": threshold, "status": status}


def _baseline_output(
    cfg: dict[str, Any], baseline: str, bundle: dict[str, Any], actions: dict[str, str], freeze: dict[str, Any],
    model: Any | None, tokenizer: Any | None, torch: Any | None, row_id: str, stats: RuntimeStats,
    *, suppress_selector_if_equal: bool,
) -> tuple[str, dict[str, Any]]:
    acoustic, gate = _acoustic_accept(bundle, freeze)
    if baseline == "V55a_acoustic_only":
        return (actions["A2_firered_track_top1"] if acoustic else ""), {
            "acoustic_accept": acoustic,
            "gate": gate,
            "pragmatic_keep": None,
            "qwen_selector_called": False,
        }
    if baseline == "V55b_acoustic_plus_family_vote":
        return (actions["A4_family_vote"] if acoustic else ""), {
            "acoustic_accept": acoustic,
            "gate": gate,
            "pragmatic_keep": None,
            "qwen_selector_called": False,
        }
    if not acoustic:
        return "", {
            "acoustic_accept": False,
            "gate": gate,
            "pragmatic_keep": None,
            "qwen_selector_called": False,
        }
    if model is None or tokenizer is None or torch is None:
        raise Batch1Failure("selected V55 baseline requires live Qwen but it is unavailable")
    pragmatic = _call_pragmatics(model, tokenizer, torch, actions["A4_family_vote"], row_id, stats)
    keep = not (
        bool(pragmatic.get("valid"))
        and (str(pragmatic.get("decision")) == "reject" or str(pragmatic.get("response_obligation")) == "none")
    )
    if not keep:
        return "", {
            "acoustic_accept": True,
            "gate": gate,
            "pragmatic_keep": False,
            "pragmatics": pragmatic,
            "qwen_selector_called": False,
        }
    if baseline == "V55c_acoustic_plus_vote_plus_pragmatics":
        return actions["A4_family_vote"], {
            "acoustic_accept": True,
            "gate": gate,
            "pragmatic_keep": True,
            "pragmatics": pragmatic,
            "qwen_selector_called": False,
        }
    if baseline != "V55d_conflict_only_qwen_id_selector":
        raise Batch1Failure(f"unknown V56 baseline: {baseline}")
    all_equal = len({campaign.normalize_text(value) for value in actions.values() if campaign.normalize_text(value)}) <= 1
    if suppress_selector_if_equal and all_equal:
        chosen = next(
            (key for key in ("A4_family_vote", "A2_firered_track_top1", "A1_firered_raw") if campaign.normalize_text(actions.get(key, ""))),
            "A0_empty",
        )
        called = False
        valid = True
    else:
        chosen, called, valid = _call_selector(cfg, model, tokenizer, torch, actions, row_id, stats)
    return actions[chosen], {
        "acoustic_accept": True,
        "gate": gate,
        "pragmatic_keep": True,
        "pragmatics": pragmatic,
        "qwen_selector_called": called,
        "qwen_selector_valid": valid,
        "selected_action": chosen,
        "all_nonempty_text_equal": all_equal,
    }


def _finish_outputs(
    cfg: dict[str, Any], root: Path, candidate: str, baseline: str, identifiers: Sequence[str],
    plan: Sequence[dict[str, Any]], bundles: dict[str, dict[str, Any]], tracks: dict[str, dict[str, Any]],
    weights: dict[str, float], freeze: dict[str, Any], fallback: dict[str, str], stats: RuntimeStats,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    partial = root / "final_rows.partial.jsonl"
    sealed = root / "final_rows_sealed.jsonl"
    if sealed.is_file():
        values = campaign.read_jsonl(sealed)
        if [str(row["row_id"]) for row in values] != list(identifiers):
            raise Batch1Failure("V56 live final-row order drift")
    else:
        values = _resume(partial, identifiers, "V56 live final rows")
        qwen_required = baseline in {
            "V55c_acoustic_plus_vote_plus_pragmatics",
            "V55d_conflict_only_qwen_id_selector",
        }
        model = tokenizer = torch = None
        if qwen_required and any(bool(item["needs_full"]) for item in plan[len(values) :]):
            with stats.model_load():
                model, tokenizer, torch = r1.load_qwen(r1.config())
        plan_map = {str(row["row_id"]): row for row in plan}
        for row_id in identifiers[len(values) :]:
            current_plan = plan_map[row_id]
            if bool(current_plan.get("forced_reject_after_raw_pragmatics")):
                content = ""
                trace = {
                    "execution_path": current_plan["reason"],
                    "baseline_candidate": baseline,
                    "fallback": False,
                    "track_asr_skipped": True,
                }
            elif not bool(current_plan["needs_full"]):
                content = campaign.clean_text(current_plan["fast_output"])
                trace = {
                    "execution_path": current_plan["reason"],
                    "baseline_candidate": baseline,
                    "fallback": False,
                }
            else:
                bundle = bundles[row_id]
                if bundle.get("status") != "ok":
                    content = campaign.clean_text(fallback[row_id])
                    stats.fallbacks["previous_fixed_version"] += 1
                    trace = {
                        "execution_path": "row_failure_previous_fixed_version_fallback",
                        "baseline_candidate": baseline,
                        "fallback": True,
                        "upstream_status": bundle.get("status"),
                    }
                else:
                    track = tracks[row_id]
                    bundle["texts"]["firered_track_top1"] = track["top1"]
                    bundle["texts"]["firered_track_top2"] = track["top2"]
                    actions = campaign.action_texts(bundle, cfg, weights)
                    try:
                        if candidate == "V56d_conflict_only_expensive_path" and not bool(track["preliminary_conflict"]):
                            acoustic, gate = _acoustic_accept(bundle, freeze)
                            content = actions["A4_family_vote"] if acoustic else ""
                            detail = {
                                "acoustic_accept": acoustic,
                                "gate": gate,
                                "qwen_selector_called": False,
                                "preliminary_conflict": False,
                            }
                        else:
                            content, detail = _baseline_output(
                                cfg,
                                baseline,
                                bundle,
                                actions,
                                freeze,
                                model,
                                tokenizer,
                                torch,
                                row_id,
                                stats,
                                suppress_selector_if_equal=candidate == "V56a_skip_equal_qwen",
                            )
                        content = campaign.clean_text(content)
                        trace = {
                            "execution_path": "full_live_batch1",
                            "baseline_candidate": baseline,
                            "fallback": False,
                            "preliminary_conflict": bool(track["preliminary_conflict"]),
                            "track_asr_top1_called": track["top1_status"] != "not_called",
                            "track_asr_top2_called": track["top2_status"] != "not_called",
                            **detail,
                        }
                    except Exception as error:
                        content = campaign.clean_text(fallback[row_id])
                        stats.fallbacks["previous_fixed_version"] += 1
                        trace = {
                            "execution_path": "row_exception_previous_fixed_version_fallback",
                            "baseline_candidate": baseline,
                            "fallback": True,
                            "error_type": type(error).__name__,
                        }
            item = {"row_id": row_id, "content": content, "trace": trace}
            _append(partial, item)
            values.append(item)
            print(f"V56 batch1 final {candidate} {len(values)}/{len(identifiers)}", flush=True)
        if model is not None:
            _release(model, torch)
        if tokenizer is not None:
            del tokenizer
        _seal_checkpoint(partial, sealed, values, identifiers)
    predictions = [{"row_id": str(row["row_id"]), "content": str(row["content"])} for row in values]
    traces = [{"row_id": str(row["row_id"]), **dict(row["trace"])} for row in values]
    return predictions, traces


def run_worker(cfg: dict[str, Any], split: str, candidate: str, destination: Path) -> dict[str, Any]:
    if split not in {"fresh_test", "a"}:
        raise Batch1Failure(f"unsupported efficiency split: {split}")
    if candidate not in CANDIDATES:
        raise Batch1Failure(f"unsupported V56 candidate: {candidate}")
    campaign._require_frozen_runner(cfg)
    baseline = campaign._v56_baseline(cfg)
    identifiers, manifest_rows = _manifest(cfg, split)
    destination.mkdir(parents=True, exist_ok=True)
    forbidden = {str(item).lower() for item in cfg["forbidden_prediction_fields"]}
    lock = destination / "ACTIVE_WRITER.lock"
    stats = RuntimeStats(
        destination / "runtime_checkpoint.json",
        timeout_seconds=float(cfg["failure_policy"]["row_operation_timeout_seconds"]),
    )
    import torch

    if not torch.cuda.is_available():
        raise Batch1Failure("true batch=1 V56 benchmark requires CUDA")
    torch.cuda.reset_peak_memory_stats()
    with campaign.writer_lock(destination, lock.name, f"benchmark-{split}-{candidate}"):
        raw_rows = _raw_asr_pass(cfg, destination, identifiers, manifest_rows, stats)
        raw_map = {str(row["row_id"]): row for row in raw_rows}
        freeze = campaign._load_model_freeze(cfg)
        weights = {str(key): float(value) for key, value in freeze["family_weights"].items()}
        raw_pragmatics = None
        if candidate == "V56b_skip_track_asr_after_reject":
            raw_pragmatics = _qwen_pragmatic_pass(
                cfg,
                destination,
                identifiers,
                [str(row["firered_raw"]) for row in raw_rows],
                "raw_pragmatics",
                stats,
            )
        raw_presence = None
        if candidate == "V56c_skip_separation_when_stable":
            raw_presence = (
                _speaker_raw_pass(cfg, destination, identifiers, manifest_rows, "eres", stats),
                _speaker_raw_pass(cfg, destination, identifiers, manifest_rows, "campp", stats),
            )
        plan = _plan_rows(cfg, candidate, identifiers, raw_rows, weights, raw_pragmatics, raw_presence)
        plan_path = destination / "execution_plan_sealed.jsonl"
        if plan_path.is_file():
            if campaign.read_jsonl(plan_path) != plan:
                raise Batch1Failure("live V56 execution plan drift")
        else:
            campaign.write_jsonl_new(plan_path, plan)
        needed_ids = [str(row["row_id"]) for row in plan if bool(row["needs_full"])]
        separated = _separate_rows(cfg, destination, identifiers, manifest_rows, plan, stats)
        wake_asr = _wake_track_asr(cfg, destination, needed_ids, separated, stats)
        manifest_map = {str(row["row_id"]): row for row in manifest_rows}
        eres = _speaker_full_pass(cfg, destination, needed_ids, manifest_map, separated, wake_asr, "eres", stats)
        campp = _speaker_full_pass(cfg, destination, needed_ids, manifest_map, separated, wake_asr, "campp", stats)
        bundles = _live_bundles(cfg, destination, needed_ids, separated, eres, campp, raw_map, stats)
        plan_map = {str(row["row_id"]): row for row in plan}
        track_texts = _track_asr_pass(
            cfg, destination, candidate, baseline, needed_ids, bundles, weights, freeze, plan_map, stats
        )

        # The frozen previous-layer output is consulted only for the explicitly
        # registered row-local fallback path, never for a successful live row.
        _, simulated, _ = campaign.build_candidate_outputs(cfg, split, baseline)
        baseline_map = {str(row["row_id"]): str(row["content"]) for row in simulated[baseline]}
        predictions, traces = _finish_outputs(
            cfg,
            destination,
            candidate,
            baseline,
            identifiers,
            plan,
            bundles,
            track_texts,
            weights,
            freeze,
            baseline_map,
            stats,
        )
        if any(set(row) != {"row_id", "content"} for row in predictions):
            raise Batch1Failure("actual V56 prediction schema drift")
        hits = campaign.forbidden_hits([*predictions, *traces], forbidden)
        if hits:
            raise Batch1Failure(f"actual V56 forbidden fields: {hits}")
        prediction_path = destination / "predictions_actual_sealed.jsonl"
        trace_path = destination / "decision_trace_actual_sealed.jsonl"
        if prediction_path.is_file():
            if campaign.read_jsonl(prediction_path) != predictions or campaign.read_jsonl(trace_path) != traces:
                raise Batch1Failure("actual V56 sealed output drift")
        else:
            campaign.write_jsonl_new(prediction_path, predictions)
            campaign.write_jsonl_new(trace_path, traces)

        expected = simulated[candidate]
        mismatches = [
            row_id
            for row_id, actual, rule in zip(identifiers, predictions, expected, strict=True)
            if actual != rule
        ]
        runtime = stats.receipt(torch)
        runtime["separator_calls"] = int(sum(bool(row["needs_full"]) for row in plan))
        runtime["track_asr_top1_calls"] = int(sum(row["top1_status"] != "not_called" for row in track_texts.values()))
        runtime["track_asr_top2_calls"] = int(sum(row["top2_status"] != "not_called" for row in track_texts.values()))
        runtime["qwen_calls"] = int(stats.calls["qwen_total"])
        runtime["row_fallbacks"] = int(sum(bool(row["trace"].get("fallback")) for row in campaign.read_jsonl(destination / "final_rows_sealed.jsonl")))
        receipt = {
            "schema_version": 1,
            "artifact_type": "V56_TRUE_BATCH1_EFFICIENCY_RECEIPT",
            "status": "TRUE_BATCH1_OUTPUT_MATCHES_FROZEN_RULE" if not mismatches else "ACTUAL_OUTPUT_RULE_MISMATCH_NO_GO",
            "created_at": campaign.utc_now(),
            "candidate": candidate,
            "split": split,
            "baseline_candidate": baseline,
            "rows": len(identifiers),
            "batch_size": 1,
            "cache_replay_used_for_successful_predictions": False,
            "prediction": {"path": str(prediction_path), "sha256": campaign.sha256_file(prediction_path)},
            "decision_trace": {"path": str(trace_path), "sha256": campaign.sha256_file(trace_path)},
            "rule_comparison": {
                "mismatch_count": len(mismatches),
                "first_mismatch_row_ids": mismatches[:20],
            },
            "runtime": runtime,
            "forbidden_field_hits": hits,
            "dataset_a_label_access": 0,
            "fresh_external_test_role_key_joins": 0,
            "successor_protocol_sha256": campaign.sha256_file(campaign.CONFIG_PATH),
            "successor_runner_sha256": campaign.sha256_file(campaign.RUNNER_PATH),
            "worker_sha256": campaign.sha256_file(Path(__file__).resolve()),
            "protected_files": campaign.master_protected_hashes(campaign.master_config()),
            "git": campaign.git_state(),
        }
        receipt_path = destination / "efficiency_receipt.json"
        campaign.write_or_verify_json(
            receipt_path,
            receipt,
            stable_keys=(
                "status",
                "candidate",
                "split",
                "baseline_candidate",
                "rows",
                "batch_size",
                "cache_replay_used_for_successful_predictions",
                "prediction",
                "decision_trace",
                "rule_comparison",
                "forbidden_field_hits",
                "successor_protocol_sha256",
                "successor_runner_sha256",
                "worker_sha256",
                "protected_files",
            ),
        )
    if mismatches:
        raise Batch1Failure(f"{candidate} actual/rule mismatch rows={len(mismatches)}")
    return receipt


def _atomic_global_v5_fallback(
    cfg: dict[str, Any], split: str, candidate: str, destination: Path, error: BaseException
) -> dict[str, Any]:
    identifiers, _ = _manifest(cfg, split)
    bundle_ids, bundle = campaign.load_split_bundle(cfg, split)
    if bundle_ids != identifiers:
        raise Batch1Failure("global V5 fallback bundle order mismatch") from error
    predictions = [
        {"row_id": row_id, "content": campaign.clean_text(bundle[row_id]["texts"]["v5"])} for row_id in identifiers
    ]
    traces = [
        {
            "row_id": row_id,
            "execution_path": "global_model_failure_atomic_v5_fallback",
            "error_type": type(error).__name__,
        }
        for row_id in identifiers
    ]
    prediction_path = destination / "predictions_global_v5_fallback.jsonl"
    trace_path = destination / "decision_trace_global_v5_fallback.jsonl"
    if not prediction_path.is_file():
        campaign.write_jsonl_new(prediction_path, predictions)
        campaign.write_jsonl_new(trace_path, traces)
    elif campaign.read_jsonl(prediction_path) != predictions:
        raise Batch1Failure("existing global V5 fallback drift") from error
    receipt = {
        "schema_version": 1,
        "artifact_type": "V56_TRUE_BATCH1_GLOBAL_FAILURE_NO_GO_RECEIPT",
        "status": "GLOBAL_MODEL_FAILURE_ATOMIC_V5_FALLBACK_NO_GO",
        "created_at": campaign.utc_now(),
        "candidate": candidate,
        "split": split,
        "rows": len(identifiers),
        "error_type": type(error).__name__,
        "error": str(error),
        "prediction": {"path": str(prediction_path), "sha256": campaign.sha256_file(prediction_path)},
        "decision_trace": {"path": str(trace_path), "sha256": campaign.sha256_file(trace_path)},
        "dataset_a_label_access": 0,
        "fresh_external_test_role_key_joins": 0,
        "worker_sha256": campaign.sha256_file(Path(__file__).resolve()),
        "protected_files": campaign.master_protected_hashes(campaign.master_config()),
    }
    path = destination / "GLOBAL_MODEL_FAILURE_NO_GO_RECEIPT.json"
    campaign.write_or_verify_json(
        path,
        receipt,
        stable_keys=(
            "status",
            "candidate",
            "split",
            "rows",
            "error_type",
            "error",
            "prediction",
            "decision_trace",
            "dataset_a_label_access",
            "fresh_external_test_role_key_joins",
            "worker_sha256",
            "protected_files",
        ),
    )
    return receipt


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("fresh_test", "a"))
    parser.add_argument("--candidate", required=True, choices=CANDIDATES)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = campaign.config()
    destination = Path(str(args.output))
    try:
        receipt = run_worker(cfg, str(args.split), str(args.candidate), destination)
    except Exception as error:
        destination.mkdir(parents=True, exist_ok=True)
        fallback = _atomic_global_v5_fallback(cfg, str(args.split), str(args.candidate), destination, error)
        print(json.dumps(fallback, ensure_ascii=False))
        raise
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "candidate": receipt["candidate"],
                "split": receipt["split"],
                "rows": receipt["rows"],
                "runtime": receipt["runtime"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
