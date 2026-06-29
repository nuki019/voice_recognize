from __future__ import annotations

import math
import re
from dataclasses import asdict
from dataclasses import dataclass
from typing import Any

from .metrics import normalize_text


STRESS_RE = re.compile(r"_(?P<noise>speech|white|steady|clean)_snr(?P<snr>[+-]?\d+)_ov(?P<overlap>\d+)")


def to_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        result = float(text)
    except ValueError:
        return default
    if not math.isfinite(result):
        return default
    return result


def to_bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class RouterThresholds:
    fast_snr_db: float = 12.0
    fast_f0_similarity: float = 0.65
    fast_flatness: float = 0.40
    fast_speaker_score: float = 0.42
    fast_segment_mean: float = 0.34
    fast_domain_score: float = 0.35
    hard_snr_db: float = 5.0
    hard_speech_ratio: float = 0.20
    hard_f0_similarity: float = 0.35
    hard_hnr_similarity: float = 0.35
    hard_speaker_score: float = 0.22
    hard_segment_mean: float = 0.20
    low_margin_speaker: float = 0.28
    low_margin_segment: float = 0.28
    high_margin_speaker: float = 0.42
    high_margin_segment: float = 0.34


@dataclass(frozen=True)
class RouteResult:
    route_tag: str
    difficulty_bucket: str
    snr_bucket: str
    estimated_snr_bucket: str
    overlap_bucket: str
    noise_mode_bucket: str
    acoustic_cluster: str
    decision_margin_bucket: str
    route_feature_missing_flags: str
    route_reason: str

    def asdict(self) -> dict[str, str]:
        return asdict(self)


def snr_bucket(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value > 10.0:
        return "easy"
    if value >= 0.0:
        return "medium"
    return "hard"


def overlap_bucket(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value <= 0.0:
        return "easy"
    if value <= 50.0:
        return "medium"
    return "hard"


def noise_bucket(value: str) -> str:
    normalized = value.strip().lower()
    if normalized in {"clean", "white"}:
        return "easy"
    if normalized == "steady":
        return "medium"
    if normalized == "speech":
        return "hard"
    return "unknown"


def stress_dimensions(row_id: str) -> dict[str, str]:
    match = STRESS_RE.search(row_id.replace("\\", "/"))
    if not match:
        return {
            "manifest_noise_mode": "",
            "manifest_snr_db": "",
            "manifest_overlap_pct": "",
        }
    return {
        "manifest_noise_mode": match.group("noise"),
        "manifest_snr_db": str(float(match.group("snr"))),
        "manifest_overlap_pct": str(float(match.group("overlap"))),
    }


def decision_margin_bucket(speaker_score: float | None, segment_mean: float | None, thresholds: RouterThresholds) -> str:
    if speaker_score is None or segment_mean is None:
        return "unknown"
    if speaker_score >= thresholds.high_margin_speaker and segment_mean >= thresholds.high_margin_segment:
        return "high"
    if speaker_score < thresholds.low_margin_speaker or segment_mean < thresholds.low_margin_segment:
        return "low"
    return "medium"


def acoustic_cluster(row: dict[str, Any]) -> str:
    flatness = to_float(row.get("cmd_spectral_flatness_mean"))
    speech_ratio = to_float(row.get("cmd_speech_ratio"))
    f0_voiced_ratio = to_float(row.get("cmd_f0_voiced_ratio"))
    centroid = to_float(row.get("cmd_spectral_centroid_mean_hz"))
    if flatness is None or speech_ratio is None:
        return "cluster_unknown"
    if flatness < 0.35 and speech_ratio >= 0.35 and (f0_voiced_ratio or 0.0) >= 0.12:
        return "cluster_0_voice_clean_like"
    if flatness > 0.50 or speech_ratio < 0.18 or (centroid is not None and centroid > 2600.0):
        return "cluster_2_noise_or_sparse"
    return "cluster_1_mixed"


def _missing_flags(row: dict[str, Any], fields: list[str]) -> list[str]:
    missing: list[str] = []
    for field in fields:
        value = row.get(field)
        if value is None or str(value).strip() == "" or to_float(value) is None:
            missing.append(field)
    return missing


def text_length(row: dict[str, Any]) -> int:
    content = row.get("content") or row.get("raw_asr_text") or ""
    return len(normalize_text(str(content)))


def route_row(row: dict[str, Any], thresholds: RouterThresholds | None = None) -> RouteResult:
    thresholds = thresholds or RouterThresholds()
    row_id = str(row.get("id") or "")
    stress = stress_dimensions(row_id)
    cmd_snr = to_float(row.get("cmd_snr_db"))
    cmd_speech_ratio = to_float(row.get("cmd_speech_ratio"))
    flatness = to_float(row.get("cmd_spectral_flatness_mean"))
    f0_similarity = to_float(row.get("f0_similarity"))
    hnr_similarity = to_float(row.get("hnr_similarity"))
    speaker_score = to_float(row.get("speaker_score"))
    segment_mean = to_float(row.get("segment_mean_score"))
    domain_score = to_float(row.get("domain_score"))
    noise_floor = to_bool(row.get("noise_floor_flag"))
    post_asr_blocked = to_bool(row.get("post_asr_blocked"))

    route_fields = [
        "cmd_snr_db",
        "cmd_speech_ratio",
        "cmd_spectral_flatness_mean",
        "cmd_spectral_centroid_mean_hz",
        "f0_similarity",
        "hnr_similarity",
        "speaker_score",
        "segment_mean_score",
        "domain_score",
    ]
    missing = _missing_flags(row, route_fields)
    margin = decision_margin_bucket(speaker_score, segment_mean, thresholds)
    cluster = acoustic_cluster(row)
    estimated_snr = snr_bucket(cmd_snr)
    manifest_snr = to_float(stress.get("manifest_snr_db"))
    manifest_overlap = to_float(stress.get("manifest_overlap_pct"))
    manifest_noise = stress.get("manifest_noise_mode") or ""

    hard_reasons: list[str] = []
    if cmd_snr is not None and cmd_snr < thresholds.hard_snr_db:
        hard_reasons.append("low_snr")
    if cmd_speech_ratio is not None and cmd_speech_ratio < thresholds.hard_speech_ratio:
        hard_reasons.append("low_speech_ratio")
    if noise_floor:
        hard_reasons.append("noise_floor")
    if f0_similarity is not None and f0_similarity < thresholds.hard_f0_similarity:
        hard_reasons.append("low_f0_similarity")
    if hnr_similarity is not None and hnr_similarity < thresholds.hard_hnr_similarity:
        hard_reasons.append("low_hnr_similarity")
    if speaker_score is not None and speaker_score < thresholds.hard_speaker_score:
        hard_reasons.append("low_speaker_score")
    if segment_mean is not None and segment_mean < thresholds.hard_segment_mean:
        hard_reasons.append("low_segment_mean")
    if margin == "low":
        hard_reasons.append("low_decision_margin")
    if post_asr_blocked:
        hard_reasons.append("post_asr_blocked")

    fast_reasons: list[str] = []
    fast_conditions = [
        (cmd_snr is not None and cmd_snr > thresholds.fast_snr_db, "high_snr"),
        (f0_similarity is not None and f0_similarity > thresholds.fast_f0_similarity, "stable_f0"),
        (flatness is not None and flatness < thresholds.fast_flatness, "low_flatness"),
        (speaker_score is not None and speaker_score > thresholds.fast_speaker_score, "high_speaker_score"),
        (segment_mean is not None and segment_mean > thresholds.fast_segment_mean, "high_segment_mean"),
        (domain_score is not None and domain_score >= thresholds.fast_domain_score, "domain_supported"),
        (margin == "high", "high_decision_margin"),
    ]
    for ok, reason in fast_conditions:
        if ok:
            fast_reasons.append(reason)

    if hard_reasons:
        route_tag = "HardPath"
        route_reason = ";".join(hard_reasons)
    elif len(fast_reasons) == len(fast_conditions):
        route_tag = "FastPath"
        route_reason = ";".join(fast_reasons)
    else:
        route_tag = "NormalPath"
        route_reason = "default_normal"

    stress_hard = overlap_bucket(manifest_overlap) == "hard" or noise_bucket(manifest_noise) == "hard"
    stress_medium = overlap_bucket(manifest_overlap) == "medium" or noise_bucket(manifest_noise) == "medium"
    if route_tag == "HardPath" or stress_hard or snr_bucket(manifest_snr) == "hard":
        difficulty = "Hard"
    elif route_tag == "FastPath" and not stress_medium and not stress_hard:
        difficulty = "Easy"
    else:
        difficulty = "Medium"

    return RouteResult(
        route_tag=route_tag,
        difficulty_bucket=difficulty,
        snr_bucket=snr_bucket(manifest_snr) if manifest_snr is not None else estimated_snr,
        estimated_snr_bucket=estimated_snr,
        overlap_bucket=overlap_bucket(manifest_overlap),
        noise_mode_bucket=noise_bucket(manifest_noise),
        acoustic_cluster=cluster,
        decision_margin_bucket=margin,
        route_feature_missing_flags=";".join(missing),
        route_reason=route_reason,
    )

