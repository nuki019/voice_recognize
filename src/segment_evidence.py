from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import read_wav_mono, write_wav_mono
from .batched_speaker import BatchSpeakerScorer
from .batched_speaker import SpeakerPair
from .speaker import SpeakerScore
from .speaker import SpeakerVerifier


@dataclass(frozen=True)
class SegmentEvidence:
    enabled: bool
    segment_count: int
    scored_segment_count: int
    speech_ratio: float
    max_score: float | None
    top2_mean_score: float | None
    mean_score: float | None
    score_std: float | None
    kept_ratio: float
    kept_speech_ratio: float
    fallback_used: bool

    @classmethod
    def empty(cls, enabled: bool = False) -> "SegmentEvidence":
        return cls(
            enabled=enabled,
            segment_count=0,
            scored_segment_count=0,
            speech_ratio=0.0,
            max_score=None,
            top2_mean_score=None,
            mean_score=None,
            score_std=None,
            kept_ratio=0.0,
            kept_speech_ratio=0.0,
            fallback_used=False,
        )


@dataclass(frozen=True)
class SpeechSegment:
    start: int
    end: int

    @property
    def length(self) -> int:
        return max(0, self.end - self.start)


def _frame_rms(audio: np.ndarray, sample_rate: int, frame_ms: float, hop_ms: float) -> tuple[np.ndarray, int, int]:
    frame = max(1, int(sample_rate * frame_ms / 1000.0))
    hop = max(1, int(sample_rate * hop_ms / 1000.0))
    if audio.size == 0:
        return np.zeros(0, dtype=np.float32), frame, hop
    if audio.size <= frame:
        rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12))
        return np.asarray([rms], dtype=np.float32), frame, hop
    values = []
    for start in range(0, audio.size - frame + 1, hop):
        chunk = audio[start : start + frame]
        values.append(float(np.sqrt(np.mean(np.square(chunk)) + 1e-12)))
    return np.asarray(values, dtype=np.float32), frame, hop


def _detect_segments(
    audio: np.ndarray,
    sample_rate: int,
    frame_ms: float,
    hop_ms: float,
    min_rms: float,
    threshold_ratio: float,
    min_segment_s: float,
    merge_gap_s: float,
    pad_s: float,
) -> list[SpeechSegment]:
    frame_rms, frame, hop = _frame_rms(audio, sample_rate, frame_ms, hop_ms)
    if frame_rms.size == 0:
        return []

    noise_floor = float(np.percentile(frame_rms, 20))
    global_rms = float(np.sqrt(np.mean(np.square(audio)) + 1e-12)) if audio.size else 0.0
    threshold = max(min_rms, noise_floor * threshold_ratio, global_rms * 0.35)
    active = frame_rms >= threshold

    raw_segments: list[SpeechSegment] = []
    start_frame: int | None = None
    for index, is_active in enumerate(active):
        if is_active and start_frame is None:
            start_frame = index
        if (not is_active or index == len(active) - 1) and start_frame is not None:
            end_frame = index if not is_active else index + 1
            start = max(0, start_frame * hop)
            end = min(audio.size, end_frame * hop + frame)
            raw_segments.append(SpeechSegment(start=start, end=end))
            start_frame = None

    min_segment_samples = int(min_segment_s * sample_rate)
    merge_gap_samples = int(merge_gap_s * sample_rate)
    pad_samples = int(pad_s * sample_rate)
    padded = [
        SpeechSegment(start=max(0, item.start - pad_samples), end=min(audio.size, item.end + pad_samples))
        for item in raw_segments
        if item.length >= min_segment_samples
    ]
    if not padded:
        return []

    merged: list[SpeechSegment] = []
    for segment in padded:
        if not merged or segment.start - merged[-1].end > merge_gap_samples:
            merged.append(segment)
            continue
        previous = merged[-1]
        merged[-1] = SpeechSegment(start=previous.start, end=max(previous.end, segment.end))
    return merged


def detect_speech_segments(
    audio: np.ndarray,
    sample_rate: int,
    frame_ms: float,
    hop_ms: float,
    min_rms: float,
    threshold_ratio: float,
    min_segment_s: float,
    merge_gap_s: float,
    pad_s: float,
) -> list[SpeechSegment]:
    """Public wrapper for the segment detector used by SegmentEvidenceExtractor."""
    return _detect_segments(
        audio=audio,
        sample_rate=sample_rate,
        frame_ms=frame_ms,
        hop_ms=hop_ms,
        min_rms=min_rms,
        threshold_ratio=threshold_ratio,
        min_segment_s=min_segment_s,
        merge_gap_s=merge_gap_s,
        pad_s=pad_s,
    )


def select_longest_segments(segments: list[SpeechSegment], max_segments: int) -> list[SpeechSegment]:
    if max_segments <= 0:
        return []
    return sorted(segments, key=lambda item: item.length, reverse=True)[:max_segments]


class SegmentEvidenceExtractor:
    def __init__(
        self,
        speaker: SpeakerVerifier,
        work_dir: str | Path = "work/segment_evidence",
        frame_ms: float = 25.0,
        hop_ms: float = 10.0,
        min_rms: float = 0.002,
        threshold_ratio: float = 2.2,
        min_segment_s: float = 0.25,
        merge_gap_s: float = 0.18,
        pad_s: float = 0.08,
        keep_threshold: float = 0.28,
        max_segments: int = 8,
        fallback_to_full_score: bool = True,
    ) -> None:
        self.speaker = speaker
        self.work_dir = Path(work_dir)
        self.frame_ms = frame_ms
        self.hop_ms = hop_ms
        self.min_rms = min_rms
        self.threshold_ratio = threshold_ratio
        self.min_segment_s = min_segment_s
        self.merge_gap_s = merge_gap_s
        self.pad_s = pad_s
        self.keep_threshold = keep_threshold
        self.max_segments = max_segments
        self.fallback_to_full_score = fallback_to_full_score

    def _fallback(self, audio: np.ndarray, score: float | None) -> SegmentEvidence:
        if not self.fallback_to_full_score or score is None:
            return SegmentEvidence.empty(enabled=True)
        kept = score >= self.keep_threshold
        return SegmentEvidence(
            enabled=True,
            segment_count=0,
            scored_segment_count=1,
            speech_ratio=1.0 if audio.size else 0.0,
            max_score=score,
            top2_mean_score=score,
            mean_score=score,
            score_std=0.0,
            kept_ratio=1.0 if kept else 0.0,
            kept_speech_ratio=1.0 if kept and audio.size else 0.0,
            fallback_used=True,
        )

    def extract(
        self,
        kws_audio: Path,
        cmd_audio: Path,
        submit_id: str,
        full_score: SpeakerScore | None = None,
    ) -> SegmentEvidence:
        audio, sample_rate = read_wav_mono(cmd_audio)
        if audio.size == 0 or sample_rate <= 0:
            return SegmentEvidence.empty(enabled=True)
        fallback_score = full_score.score if full_score is not None else None

        segments = detect_speech_segments(
            audio=audio,
            sample_rate=sample_rate,
            frame_ms=self.frame_ms,
            hop_ms=self.hop_ms,
            min_rms=self.min_rms,
            threshold_ratio=self.threshold_ratio,
            min_segment_s=self.min_segment_s,
            merge_gap_s=self.merge_gap_s,
            pad_s=self.pad_s,
        )
        if not segments:
            return self._fallback(audio, fallback_score)

        segments = select_longest_segments(segments, self.max_segments)
        safe_id = submit_id.replace("/", "_").replace("\\", "_").replace(":", "_")
        sample_dir = self.work_dir / safe_id
        sample_dir.mkdir(parents=True, exist_ok=True)

        scores: list[float] = []
        scored_lengths: list[int] = []
        for index, segment in enumerate(segments, start=1):
            segment_audio = audio[segment.start : segment.end]
            if segment_audio.size == 0:
                continue
            segment_path = sample_dir / f"evidence_{index:02d}.wav"
            write_wav_mono(segment_path, segment_audio, sample_rate)
            try:
                score = self.speaker.score(kws_audio, segment_path).score
            finally:
                segment_path.unlink(missing_ok=True)
            scores.append(score)
            scored_lengths.append(segment.length)

        try:
            sample_dir.rmdir()
        except OSError:
            pass

        if not scores:
            return SegmentEvidence(
                enabled=True,
                segment_count=len(segments),
                scored_segment_count=0,
                speech_ratio=sum(item.length for item in segments) / max(audio.size, 1),
                max_score=None,
                top2_mean_score=None,
                mean_score=None,
                score_std=None,
                kept_ratio=0.0,
                kept_speech_ratio=0.0,
                fallback_used=False,
            )

        score_array = np.asarray(scores, dtype=np.float32)
        sorted_scores = np.sort(score_array)[::-1]
        top2 = sorted_scores[:2]
        kept = score_array >= self.keep_threshold
        kept_lengths = [length for length, keep in zip(scored_lengths, kept, strict=False) if bool(keep)]

        return SegmentEvidence(
            enabled=True,
            segment_count=len(segments),
            scored_segment_count=len(scores),
            speech_ratio=sum(item.length for item in segments) / max(audio.size, 1),
            max_score=float(score_array.max()),
            top2_mean_score=float(top2.mean()) if top2.size else None,
            mean_score=float(score_array.mean()),
            score_std=float(score_array.std()),
            kept_ratio=float(kept.mean()) if kept.size else 0.0,
            kept_speech_ratio=sum(kept_lengths) / max(audio.size, 1),
            fallback_used=False,
        )


class BatchSegmentEvidenceExtractor:
    """Research-only segment evidence extractor using a batch speaker scorer.

    It mirrors SegmentEvidenceExtractor's segment detection and aggregation
    semantics, but scores all selected segment pairs in one batch call. The
    default inference path does not instantiate this class.
    """

    def __init__(
        self,
        scorer: BatchSpeakerScorer,
        work_dir: str | Path = "work/segment_evidence_batch",
        frame_ms: float = 25.0,
        hop_ms: float = 10.0,
        min_rms: float = 0.002,
        threshold_ratio: float = 2.2,
        min_segment_s: float = 0.25,
        merge_gap_s: float = 0.18,
        pad_s: float = 0.08,
        keep_threshold: float = 0.28,
        max_segments: int = 8,
        fallback_to_full_score: bool = True,
    ) -> None:
        self.scorer = scorer
        self.work_dir = Path(work_dir)
        self.frame_ms = frame_ms
        self.hop_ms = hop_ms
        self.min_rms = min_rms
        self.threshold_ratio = threshold_ratio
        self.min_segment_s = min_segment_s
        self.merge_gap_s = merge_gap_s
        self.pad_s = pad_s
        self.keep_threshold = keep_threshold
        self.max_segments = max_segments
        self.fallback_to_full_score = fallback_to_full_score

    def _fallback(self, audio: np.ndarray, score: float | None) -> SegmentEvidence:
        if not self.fallback_to_full_score or score is None:
            return SegmentEvidence.empty(enabled=True)
        kept = score >= self.keep_threshold
        return SegmentEvidence(
            enabled=True,
            segment_count=0,
            scored_segment_count=1,
            speech_ratio=1.0 if audio.size else 0.0,
            max_score=score,
            top2_mean_score=score,
            mean_score=score,
            score_std=0.0,
            kept_ratio=1.0 if kept else 0.0,
            kept_speech_ratio=1.0 if kept and audio.size else 0.0,
            fallback_used=True,
        )

    @staticmethod
    def _safe_id(value: str) -> str:
        return value.replace("/", "_").replace("\\", "_").replace(":", "_")

    def extract_many(
        self,
        requests: list[tuple[str, Path, Path, SpeakerScore | None]],
    ) -> dict[str, SegmentEvidence]:
        if not requests:
            return {}

        self.work_dir.mkdir(parents=True, exist_ok=True)
        results: dict[str, SegmentEvidence] = {}
        pair_metadata: dict[str, tuple[str, int]] = {}
        pairs: list[SpeakerPair] = []
        temp_paths: list[Path] = []
        segment_info: dict[str, tuple[np.ndarray, list[SpeechSegment]]] = {}

        try:
            for submit_id, kws_audio, cmd_audio, full_score in requests:
                audio, sample_rate = read_wav_mono(cmd_audio)
                if audio.size == 0 or sample_rate <= 0:
                    results[submit_id] = SegmentEvidence.empty(enabled=True)
                    continue
                fallback_score = full_score.score if full_score is not None else None
                segments = detect_speech_segments(
                    audio=audio,
                    sample_rate=sample_rate,
                    frame_ms=self.frame_ms,
                    hop_ms=self.hop_ms,
                    min_rms=self.min_rms,
                    threshold_ratio=self.threshold_ratio,
                    min_segment_s=self.min_segment_s,
                    merge_gap_s=self.merge_gap_s,
                    pad_s=self.pad_s,
                )
                if not segments:
                    results[submit_id] = self._fallback(audio, fallback_score)
                    continue

                selected = select_longest_segments(segments, self.max_segments)
                safe_id = self._safe_id(submit_id)
                sample_dir = self.work_dir / safe_id
                sample_dir.mkdir(parents=True, exist_ok=True)
                scored_lengths: list[int] = []
                for index, segment in enumerate(selected, start=1):
                    segment_audio = audio[segment.start : segment.end]
                    if segment_audio.size == 0:
                        continue
                    segment_path = sample_dir / f"evidence_{index:02d}.wav"
                    write_wav_mono(segment_path, segment_audio, sample_rate)
                    temp_paths.append(segment_path)
                    pair_id = f"{safe_id}::segment_{index:02d}"
                    pairs.append(SpeakerPair(pair_id=pair_id, kws_audio=kws_audio, cmd_audio=segment_path))
                    pair_metadata[pair_id] = (submit_id, segment.length)
                    scored_lengths.append(segment.length)
                segment_info[submit_id] = (audio, selected)

            if pairs:
                batch_scores = self.scorer.score_pairs(pairs)
            else:
                batch_scores = {}

            scores_by_id: dict[str, list[float]] = {}
            lengths_by_id: dict[str, list[int]] = {}
            for pair_id, score in batch_scores.items():
                submit_id, length = pair_metadata[pair_id]
                scores_by_id.setdefault(submit_id, []).append(score.score)
                lengths_by_id.setdefault(submit_id, []).append(length)

            for submit_id, (audio, segments) in segment_info.items():
                if submit_id in results:
                    continue
                scores = scores_by_id.get(submit_id, [])
                scored_lengths = lengths_by_id.get(submit_id, [])
                if not scores:
                    results[submit_id] = SegmentEvidence(
                        enabled=True,
                        segment_count=len(segments),
                        scored_segment_count=0,
                        speech_ratio=sum(item.length for item in segments) / max(audio.size, 1),
                        max_score=None,
                        top2_mean_score=None,
                        mean_score=None,
                        score_std=None,
                        kept_ratio=0.0,
                        kept_speech_ratio=0.0,
                        fallback_used=False,
                    )
                    continue

                score_array = np.asarray(scores, dtype=np.float32)
                sorted_scores = np.sort(score_array)[::-1]
                top2 = sorted_scores[:2]
                kept = score_array >= self.keep_threshold
                kept_lengths = [
                    length for length, keep in zip(scored_lengths, kept, strict=False) if bool(keep)
                ]
                results[submit_id] = SegmentEvidence(
                    enabled=True,
                    segment_count=len(segments),
                    scored_segment_count=len(scores),
                    speech_ratio=sum(item.length for item in segments) / max(audio.size, 1),
                    max_score=float(score_array.max()),
                    top2_mean_score=float(top2.mean()) if top2.size else None,
                    mean_score=float(score_array.mean()),
                    score_std=float(score_array.std()),
                    kept_ratio=float(kept.mean()) if kept.size else 0.0,
                    kept_speech_ratio=sum(kept_lengths) / max(audio.size, 1),
                    fallback_used=False,
                )

            return results
        finally:
            for path in temp_paths:
                path.unlink(missing_ok=True)
            for directory in sorted(self.work_dir.glob("**/*"), reverse=True):
                if directory.is_dir():
                    try:
                        directory.rmdir()
                    except OSError:
                        pass
