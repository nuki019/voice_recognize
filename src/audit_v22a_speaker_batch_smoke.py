from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .audio import read_wav_mono
from .audio import rms_energy
from .audio import write_wav_mono
from .data import Sample
from .data import read_jsonl
from .data import resolve_audio_path
from .segment_evidence import detect_speech_segments
from .segment_evidence import select_longest_segments
from .speaker import build_speaker_verifier


DEFAULT_MANIFESTS = [
    ("pos", "datasetA/pos.jsonl", "datasetA"),
    ("neg", "datasetA/neg_new.jsonl", "datasetA"),
]


@dataclass(frozen=True)
class PairItem:
    pair_id: str
    pair_type: str
    sample_id: str
    split: str
    kws_audio: Path
    target_audio: Path


class LightBatchEmbedder:
    def __init__(self, bins: int = 64) -> None:
        self.bins = bins
        self.cache: dict[str, np.ndarray] = {}

    def _embed(self, path: Path) -> np.ndarray:
        key = str(path.resolve())
        if key in self.cache:
            return self.cache[key]
        audio, sample_rate = read_wav_mono(path)
        if audio.size == 0:
            emb = np.zeros(self.bins, dtype=np.float32)
        else:
            max_len = min(audio.size, sample_rate * 4)
            audio = audio[:max_len]
            audio = audio - float(audio.mean())
            spec = np.abs(np.fft.rfft(audio))
            spec = np.log1p(spec)
            chunks = np.array_split(spec, self.bins)
            emb = np.array([float(chunk.mean()) if chunk.size else 0.0 for chunk in chunks], dtype=np.float32)
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
        self.cache[key] = emb
        return emb

    def embed_many(self, paths: list[Path]) -> dict[str, Any]:
        started = time.perf_counter()
        embeddings = {str(path.resolve()): self._embed(path) for path in paths}
        return {
            "embeddings": embeddings,
            "duration_s": time.perf_counter() - started,
            "batch_supported": True,
            "batch_fallback": "python_loop_light_backend",
        }


class FunASRBatchEmbedder:
    def __init__(self, model: str = "cam++", device: str = "cuda", batch_input: bool = True) -> None:
        try:
            import torch
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError("FunASR batch smoke requires torch and funasr.") from exc
        self.torch = torch
        self.model = AutoModel(
            model=model,
            device=device,
            disable_update=True,
            disable_pbar=True,
            log_level="ERROR",
        )
        self.batch_input = batch_input
        self.cache: dict[str, Any] = {}

    def _parse_embedding(self, output: Any, path: Path):
        if not output or "spk_embedding" not in output:
            raise RuntimeError(f"Speaker model did not return spk_embedding for {path}")
        emb = output["spk_embedding"].detach().float().squeeze(0)
        emb = emb / self.torch.clamp(self.torch.linalg.norm(emb), min=1e-8)
        return emb

    def _embed_one(self, path: Path):
        key = str(path.resolve())
        if key in self.cache:
            return self.cache[key]
        output = self.model.generate(input=str(path), disable_pbar=True)
        if not output:
            raise RuntimeError(f"Speaker model returned empty output for {path}")
        emb = self._parse_embedding(output[0], path)
        self.cache[key] = emb
        return emb

    def embed_many(self, paths: list[Path]) -> dict[str, Any]:
        started = time.perf_counter()
        unique_paths = []
        seen = set()
        for path in paths:
            key = str(path.resolve())
            if key not in seen:
                seen.add(key)
                unique_paths.append(path)

        batch_supported = False
        batch_fallback = "sequential"
        missing = [path for path in unique_paths if str(path.resolve()) not in self.cache]
        if self.batch_input and missing:
            try:
                output = self.model.generate(input=[str(path) for path in missing], disable_pbar=True)
                if not isinstance(output, list) or len(output) != len(missing):
                    raise RuntimeError(
                        f"Batch output length mismatch: expected {len(missing)}, got {len(output) if isinstance(output, list) else type(output)}"
                    )
                for path, item in zip(missing, output, strict=False):
                    self.cache[str(path.resolve())] = self._parse_embedding(item, path)
                batch_supported = True
                batch_fallback = "none"
            except Exception as exc:
                batch_fallback = f"sequential_after_batch_error:{type(exc).__name__}"

        for path in unique_paths:
            self._embed_one(path)

        return {
            "embeddings": {str(path.resolve()): self.cache[str(path.resolve())] for path in unique_paths},
            "duration_s": time.perf_counter() - started,
            "batch_supported": batch_supported,
            "batch_fallback": batch_fallback,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Research-only V22a speaker embedding batch consistency smoke. "
            "It compares current sequential speaker scoring with scores computed from a batch embedding cache."
        )
    )
    parser.add_argument(
        "--manifest",
        action="append",
        default=None,
        help="Manifest spec SPLIT,JSONL,DATA_ROOT. Defaults use datasetA pos/neg.",
    )
    parser.add_argument("--limit-per-manifest", type=int, default=4)
    parser.add_argument("--backend", choices=["light", "funasr_campp"], default="light")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--include-segments", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-segments-per-sample", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--work-dir", default="work/v22a_speaker_batch_smoke")
    parser.add_argument("--detail-csv", default="outputs/v22a_speaker_batch_smoke_details.csv")
    parser.add_argument("--summary-json", default="outputs/v22a_speaker_batch_smoke_summary.json")
    parser.add_argument("--report-md", default="docs/v22a_speaker_batch_smoke_results.md")
    return parser.parse_args()


def parse_manifest_specs(values: list[str] | None) -> list[tuple[str, str, str]]:
    if not values:
        return DEFAULT_MANIFESTS
    specs: list[tuple[str, str, str]] = []
    for value in values:
        parts = [item.strip() for item in value.split(",", 2)]
        if len(parts) != 3:
            raise ValueError(f"--manifest must be SPLIT,JSONL,DATA_ROOT, got: {value}")
        specs.append((parts[0], parts[1], parts[2]))
    return specs


def safe_id(value: str) -> str:
    return value.replace("/", "_").replace("\\", "_").replace(":", "_")


def load_samples(specs: list[tuple[str, str, str]], limit_per_manifest: int | None) -> list[tuple[str, str, Sample]]:
    out: list[tuple[str, str, Sample]] = []
    for split, manifest, data_root in specs:
        if not Path(manifest).exists():
            continue
        for sample in read_jsonl(manifest, data_root, limit=limit_per_manifest):
            out.append((split, data_root, sample))
    return out


def collect_pairs(
    samples: list[tuple[str, str, Sample]],
    include_segments: bool,
    max_segments_per_sample: int,
    work_dir: Path,
) -> tuple[list[PairItem], list[Path]]:
    pairs: list[PairItem] = []
    temp_paths: list[Path] = []
    for split, data_root, sample in samples:
        kws_path = resolve_audio_path(data_root, sample.kws_audio)
        cmd_path = resolve_audio_path(data_root, sample.cmd_audio)
        sample_id = sample.submit_id
        pairs.append(
            PairItem(
                pair_id=f"{safe_id(sample_id)}::full",
                pair_type="full",
                sample_id=sample_id,
                split=split,
                kws_audio=kws_path,
                target_audio=cmd_path,
            )
        )
        if not include_segments:
            continue
        try:
            audio, sample_rate = read_wav_mono(cmd_path)
        except Exception:
            continue
        segments = detect_speech_segments(
            audio=audio,
            sample_rate=sample_rate,
            frame_ms=25.0,
            hop_ms=10.0,
            min_rms=0.002,
            threshold_ratio=2.2,
            min_segment_s=0.25,
            merge_gap_s=0.18,
            pad_s=0.08,
        )
        for index, segment in enumerate(select_longest_segments(segments, max_segments_per_sample), start=1):
            segment_audio = audio[segment.start : segment.end]
            if segment_audio.size == 0:
                continue
            segment_path = work_dir / safe_id(sample_id) / f"segment_{index:02d}.wav"
            write_wav_mono(segment_path, segment_audio, sample_rate)
            temp_paths.append(segment_path)
            pairs.append(
                PairItem(
                    pair_id=f"{safe_id(sample_id)}::segment_{index:02d}",
                    pair_type="segment",
                    sample_id=sample_id,
                    split=split,
                    kws_audio=kws_path,
                    target_audio=segment_path,
                )
            )
    return pairs, temp_paths


def build_batch_embedder(backend: str, device: str):
    if backend == "light":
        return LightBatchEmbedder()
    if backend == "funasr_campp":
        return FunASRBatchEmbedder(model="cam++", device=device, batch_input=True)
    raise ValueError(f"Unknown backend: {backend}")


def cosine_from_embeddings(left: Any, right: Any) -> float:
    if hasattr(left, "detach"):
        import torch

        return float(torch.dot(left, right).detach().cpu().item())
    return float(np.dot(np.asarray(left), np.asarray(right)))


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# XH-202615 V22a Speaker Batch Consistency Smoke",
        "",
        "本文档记录 V22a 对 speaker embedding 批处理的一致性 smoke。本阶段是 research-only，不修改 `speaker.py` 默认运行路径，不接入 `run_final.ps1`，不生成提交 JSON。",
        "",
        "## 1. 边界",
        "",
        "- 默认提交仍为 `v5_post_block`。",
        "- 该 smoke 只比较当前逐条 speaker score 与批量 embedding 复算 score 的差异。",
        "- `label`、`cer`、`ref_chars` 不参与推理；本脚本不输出提交 JSON。",
        "- 当前执行后端为 `" + str(summary["backend"]) + "`；若要验证真实 CAM++，需在安装 FunASR 后改用 `--backend funasr_campp --device cuda`。",
        "",
        "## 2. 输入与覆盖",
        "",
        "| Item | Value |",
        "| --- | ---: |",
        f"| samples | {summary['sample_count']} |",
        f"| score pairs | {summary['pair_count']} |",
        f"| full pairs | {summary['pair_type_counts'].get('full', 0)} |",
        f"| segment pairs | {summary['pair_type_counts'].get('segment', 0)} |",
        f"| unique audio files | {summary['unique_audio_count']} |",
        f"| batch supported | `{summary['batch_supported']}` |",
        f"| batch fallback | `{summary['batch_fallback']}` |",
        "",
        "## 3. 一致性结果",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| max abs delta | {fmt(summary['max_abs_delta'])} |",
        f"| mean abs delta | {fmt(summary['mean_abs_delta'])} |",
        f"| failures over tolerance | {summary['failure_count']} |",
        f"| tolerance | {summary['tolerance']} |",
        f"| sequential score time | {fmt(summary['sequential_score_duration_s'], 3)}s |",
        f"| batch embedding time | {fmt(summary['batch_embedding_duration_s'], 3)}s |",
        "",
        "## 4. 判定",
        "",
        f"- 当前判定：`{summary['verdict']}`。",
        "- light 后端通过只能证明批处理审计逻辑正确，不能证明 CAM++ 批处理可上线。",
        "- CAM++ 后端通过后，仍需继续做 score delta 分布、Full A + locked stress CER/RR delta、runtime 和显存复核。",
        "- 若 CAM++ `model.generate(input=[...])` 不支持批量，本方向仍可退化为预提取 embedding cache，但需要重新评估真实节省。",
        "",
        "## 5. 下一步",
        "",
        "1. 在完整模型环境运行：`python -m src.audit_v22a_speaker_batch_smoke --backend funasr_campp --device cuda --limit-per-manifest 8`。",
        "2. 若 CAM++ score delta 全部在阈值内，再实现 research-only batched speaker verifier。",
        "3. 只在小样本逐条一致后，才允许跑 Full A + locked stress runtime/CER/RR 对照。",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    temp_paths: list[Path] = []
    try:
        samples = load_samples(parse_manifest_specs(args.manifest), args.limit_per_manifest)
        pairs, temp_paths = collect_pairs(
            samples=samples,
            include_segments=args.include_segments,
            max_segments_per_sample=args.max_segments_per_sample,
            work_dir=work_dir,
        )
        sequential = build_speaker_verifier(args.backend, device=args.device)
        seq_started = time.perf_counter()
        sequential_scores = {pair.pair_id: sequential.score(pair.kws_audio, pair.target_audio).score for pair in pairs}
        sequential_duration = time.perf_counter() - seq_started

        batch_embedder = build_batch_embedder(args.backend, args.device)
        unique_paths = []
        seen = set()
        for pair in pairs:
            for path in [pair.kws_audio, pair.target_audio]:
                key = str(path.resolve())
                if key not in seen:
                    seen.add(key)
                    unique_paths.append(path)
        batch_result = batch_embedder.embed_many(unique_paths)
        embeddings = batch_result["embeddings"]

        detail_rows: list[dict[str, Any]] = []
        deltas: list[float] = []
        pair_type_counts: dict[str, int] = {}
        for pair in pairs:
            left = embeddings[str(pair.kws_audio.resolve())]
            right = embeddings[str(pair.target_audio.resolve())]
            batch_score = cosine_from_embeddings(left, right)
            sequential_score = sequential_scores[pair.pair_id]
            delta = abs(batch_score - sequential_score)
            deltas.append(delta)
            pair_type_counts[pair.pair_type] = pair_type_counts.get(pair.pair_type, 0) + 1
            detail_rows.append(
                {
                    "pair_id": pair.pair_id,
                    "pair_type": pair.pair_type,
                    "sample_id": pair.sample_id,
                    "split": pair.split,
                    "kws_audio": str(pair.kws_audio),
                    "target_audio": str(pair.target_audio),
                    "sequential_score": sequential_score,
                    "batch_score": batch_score,
                    "abs_delta": delta,
                    "passes_tolerance": delta <= args.tolerance,
                    "kws_rms": rms_energy(pair.kws_audio),
                    "target_rms": rms_energy(pair.target_audio),
                }
            )
        failure_count = sum(1 for value in deltas if value > args.tolerance)
        verdict = (
            "batch_score_consistency_passed_research_only"
            if pairs and failure_count == 0
            else "batch_score_consistency_failed_or_no_pairs"
        )
        summary = {
            "schema_version": 1,
            "profile": "v22a_speaker_batch_consistency_smoke",
            "status": "research_only_not_default",
            "default_profile_unchanged": "v5_post_block",
            "backend": args.backend,
            "device": args.device,
            "sample_count": len(samples),
            "pair_count": len(pairs),
            "pair_type_counts": pair_type_counts,
            "unique_audio_count": len(unique_paths),
            "tolerance": args.tolerance,
            "max_abs_delta": max(deltas) if deltas else None,
            "mean_abs_delta": float(np.mean(deltas)) if deltas else None,
            "failure_count": failure_count,
            "sequential_score_duration_s": sequential_duration,
            "batch_embedding_duration_s": batch_result["duration_s"],
            "batch_supported": batch_result["batch_supported"],
            "batch_fallback": batch_result["batch_fallback"],
            "verdict": verdict,
            "detail_csv": args.detail_csv,
            "summary_json": args.summary_json,
            "report_md": args.report_md,
            "notes": [
                "Default light backend validates smoke logic only.",
                "CAM++ backend must be run in a FunASR model environment before any runtime integration.",
                "This script does not modify inference defaults or write submission JSON.",
            ],
        }
        write_csv(args.detail_csv, detail_rows)
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report_path = Path(args.report_md)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(summary), encoding="utf-8")
        print(json.dumps({k: summary[k] for k in ["status", "backend", "verdict", "failure_count"]}, ensure_ascii=False, indent=2))
        print(f"wrote: {args.detail_csv}")
        print(f"wrote: {args.summary_json}")
        print(f"wrote: {args.report_md}")
    finally:
        for path in temp_paths:
            path.unlink(missing_ok=True)
        for directory in sorted(work_dir.glob("**/*"), reverse=True):
            if directory.is_dir():
                try:
                    directory.rmdir()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
