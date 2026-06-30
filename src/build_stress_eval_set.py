from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import read_wav_mono
from .audio import write_wav_mono


KWS_AUDIO = "\u5524\u9192\u97f3\u9891"
KWS_TEXT = "\u5524\u9192\u6587\u672c"
CMD_AUDIO = "\u8bc6\u522b\u97f3\u9891"
CMD_TEXT = "\u8bc6\u522b\u6587\u672c"


@dataclass(frozen=True)
class JsonlRow:
    row_id: str
    kws_audio: str
    kws_text: str
    cmd_audio: str
    label: str | None
    raw: dict[str, object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SNR/overlap stress eval set for XH-202615.")
    parser.add_argument("--data-root", default="datasetA")
    parser.add_argument("--pos-jsonl", default="datasetA/pos.jsonl")
    parser.add_argument("--neg-jsonl", default="datasetA/neg_new.jsonl")
    parser.add_argument("--output-dir", default="outputs/stress_eval_audio")
    parser.add_argument("--pos-output-jsonl", default="outputs/stress_eval_pos.jsonl")
    parser.add_argument("--neg-output-jsonl", default="outputs/stress_eval_neg.jsonl")
    parser.add_argument("--manifest-output", default="outputs/stress_eval_manifest.csv")
    parser.add_argument("--max-pos-targets", type=int, default=2)
    parser.add_argument("--max-neg-targets", type=int, default=2)
    parser.add_argument("--snrs", default="-5,0,5")
    parser.add_argument("--overlaps", default="0,25,50,75,100")
    parser.add_argument("--noise-modes", default="speech,white,steady")
    parser.add_argument("--seed", type=int, default=202615)
    parser.add_argument(
        "--exclude-targets-manifest",
        default=None,
        help="Optional stress manifest whose target_cmd_audio values should be excluded from new target sampling.",
    )
    parser.add_argument(
        "--exclude-source-manifest",
        default=None,
        help="Optional stress manifest whose target_cmd_audio and speech interferer_audio values should be excluded.",
    )
    return parser.parse_args()


def _parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _parse_modes(value: str) -> list[str]:
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def _resolve(data_root: Path, audio_path: str) -> Path:
    path = Path(audio_path)
    return path if path.is_absolute() else data_root / path


def read_rows(path: str | Path) -> list[JsonlRow]:
    rows: list[JsonlRow] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for index, line in enumerate(f):
            if not line.strip():
                continue
            raw = json.loads(line)
            rows.append(
                JsonlRow(
                    row_id=str(raw.get("id", index)),
                    kws_audio=str(raw[KWS_AUDIO]),
                    kws_text=str(raw.get(KWS_TEXT) or ""),
                    cmd_audio=str(raw[CMD_AUDIO]),
                    label=raw.get(CMD_TEXT),
                    raw=raw,
                )
            )
    return rows


def read_excluded_targets(path: str | Path | None) -> set[str]:
    if not path:
        return set()
    excluded: set[str] = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            target = str(row.get("target_cmd_audio") or "").replace("\\", "/")
            if target:
                excluded.add(target)
    return excluded


def read_excluded_sources(path: str | Path | None) -> set[str]:
    if not path:
        return set()
    excluded: set[str] = set()
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            for field in ("target_cmd_audio", "interferer_audio"):
                source = str(row.get(field) or "").replace("\\", "/")
                if source.startswith("datasetA/"):
                    excluded.add(source)
    return excluded


def filter_excluded(rows: list[JsonlRow], data_root: str, excluded_targets: set[str]) -> list[JsonlRow]:
    if not excluded_targets:
        return rows
    prefix = str(data_root).replace("\\", "/").rstrip("/")
    return [
        row
        for row in rows
        if f"{prefix}/{row.cmd_audio}".replace("\\", "/") not in excluded_targets
    ]


def _rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio)) + 1e-12))


def _steady_noise(length: int, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, 1.0, length).astype(np.float32)
    kernel = np.ones(240, dtype=np.float32) / 240.0
    smoothed = np.convolve(noise, kernel, mode="same").astype(np.float32)
    return smoothed / max(float(np.max(np.abs(smoothed), initial=0.0)), 1e-6)


def _make_interferer(
    mode: str,
    interferer_audio: np.ndarray,
    target_length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if mode == "speech":
        return interferer_audio
    if mode == "white":
        return rng.normal(0.0, 1.0, max(target_length, 1)).astype(np.float32)
    if mode == "steady":
        return _steady_noise(max(target_length, 1), rng)
    raise ValueError(f"Unknown noise mode: {mode}")


def mix_with_overlap(
    target: np.ndarray,
    interferer: np.ndarray,
    snr_db: int,
    overlap_pct: int,
) -> tuple[np.ndarray, int, float, float, float]:
    if target.size == 0:
        return target, 0, 0.0, 0.0, 1.0
    overlap_ratio = max(0.0, min(overlap_pct / 100.0, 1.0))
    overlap_len = int(min(target.size, interferer.size) * overlap_ratio)
    start = target.size if overlap_len <= 0 else max(0, target.size - overlap_len)
    output_len = max(target.size, start + interferer.size)

    target_rms = _rms(target)
    interferer_rms = _rms(interferer)
    desired_interferer_rms = target_rms / max(10.0 ** (snr_db / 20.0), 1e-6)
    scale = desired_interferer_rms / max(interferer_rms, 1e-6)

    mixed = np.zeros(output_len, dtype=np.float32)
    mixed[: target.size] += target
    mixed[start : start + interferer.size] += interferer * scale
    peak = float(np.max(np.abs(mixed), initial=0.0))
    if peak > 0.98:
        mixed = mixed * (0.98 / peak)
    return mixed.astype(np.float32), start, target_rms, interferer_rms, scale


def write_jsonl(path: str | Path, rows: list[dict[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    pos_rows = read_rows(args.pos_jsonl)
    neg_rows = read_rows(args.neg_jsonl)
    excluded_targets = read_excluded_targets(args.exclude_targets_manifest)
    excluded_targets.update(read_excluded_sources(args.exclude_source_manifest))
    pos_rows = filter_excluded(pos_rows, args.data_root, excluded_targets)
    neg_rows = filter_excluded(neg_rows, args.data_root, excluded_targets)
    if len(pos_rows) < args.max_pos_targets:
        raise ValueError(f"Not enough positive targets after exclusion: {len(pos_rows)} < {args.max_pos_targets}")
    if len(neg_rows) < args.max_neg_targets:
        raise ValueError(f"Not enough negative targets after exclusion: {len(neg_rows)} < {args.max_neg_targets}")
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)
    pos_targets = pos_rows[: args.max_pos_targets]
    neg_targets = neg_rows[: args.max_neg_targets]
    pos_interferers = pos_rows[args.max_pos_targets :] or pos_rows
    neg_interferers = neg_rows[args.max_neg_targets :] or neg_rows
    snrs = _parse_int_list(args.snrs)
    overlaps = _parse_int_list(args.overlaps)
    modes = _parse_modes(args.noise_modes)

    manifest: list[dict[str, object]] = []
    pos_jsonl: list[dict[str, object]] = []
    neg_jsonl: list[dict[str, object]] = []

    def build_one(
        split: str,
        target_row: JsonlRow,
        interferer_row: JsonlRow,
        target_index: int,
        snr: int,
        overlap: int,
        mode: str,
    ) -> dict[str, object]:
        target_path = _resolve(data_root, target_row.cmd_audio)
        interferer_path = _resolve(data_root, interferer_row.cmd_audio)
        target_audio, sample_rate = read_wav_mono(target_path)
        interferer_audio, interferer_rate = read_wav_mono(interferer_path)
        if sample_rate != interferer_rate:
            raise ValueError(f"Sample-rate mismatch: {target_path}={sample_rate}, {interferer_path}={interferer_rate}")
        interferer = _make_interferer(mode, interferer_audio, target_audio.size, np_rng)
        mixed, start, target_rms, interferer_rms, scale = mix_with_overlap(target_audio, interferer, snr, overlap)
        stress_id = f"{split}_{target_index:03d}_{mode}_snr{snr:+d}_ov{overlap:03d}"
        audio_path = output_dir / f"{stress_id}.wav"
        write_wav_mono(audio_path, mixed, sample_rate)
        relative_audio = audio_path.as_posix()
        json_row: dict[str, object] = {
            "id": stress_id,
            KWS_AUDIO: f"{args.data_root}/{target_row.kws_audio}".replace("\\", "/"),
            KWS_TEXT: target_row.kws_text,
            CMD_AUDIO: relative_audio,
        }
        if split == "pos" and target_row.label is not None:
            json_row[CMD_TEXT] = target_row.label
        manifest.append(
            {
                "stress_id": stress_id,
                "split": split,
                "label": target_row.label or "",
                "kws_audio": json_row[KWS_AUDIO],
                "cmd_audio": relative_audio,
                "target_cmd_audio": f"{args.data_root}/{target_row.cmd_audio}".replace("\\", "/"),
                "interferer_audio": f"{args.data_root}/{interferer_row.cmd_audio}".replace("\\", "/")
                if mode == "speech"
                else mode,
                "noise_mode": mode,
                "snr_db": snr,
                "overlap_pct": overlap,
                "interferer_start_sample": start,
                "sample_rate": sample_rate,
                "duration_s": mixed.size / sample_rate,
                "target_rms": target_rms,
                "interferer_rms": interferer_rms,
                "interferer_scale": scale,
                "seed": args.seed,
            }
        )
        return json_row

    for target_index, target in enumerate(pos_targets, start=1):
        for mode in modes:
            for snr in snrs:
                for overlap in overlaps:
                    interferer = rng.choice(neg_interferers)
                    pos_jsonl.append(build_one("pos", target, interferer, target_index, snr, overlap, mode))

    for target_index, target in enumerate(neg_targets, start=1):
        for mode in modes:
            for snr in snrs:
                for overlap in overlaps:
                    interferer = rng.choice(pos_interferers)
                    neg_jsonl.append(build_one("neg", target, interferer, target_index, snr, overlap, mode))

    write_jsonl(args.pos_output_jsonl, pos_jsonl)
    write_jsonl(args.neg_output_jsonl, neg_jsonl)
    manifest_path = Path(args.manifest_output)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = list(manifest[0].keys()) if manifest else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest)

    print(f"wrote: {args.pos_output_jsonl} ({len(pos_jsonl)} rows)")
    print(f"wrote: {args.neg_output_jsonl} ({len(neg_jsonl)} rows)")
    print(f"wrote: {args.manifest_output} ({len(manifest)} rows)")


if __name__ == "__main__":
    main()
