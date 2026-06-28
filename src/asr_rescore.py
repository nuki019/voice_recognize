from __future__ import annotations

import json
from dataclasses import asdict
from dataclasses import dataclass
from typing import Iterable

from .metrics import normalize_text
from .slot_confidence import score_slot_confidence


@dataclass(frozen=True)
class AsrCandidate:
    text: str
    acoustic_score: float = 0.0
    speaker_score: float | None = None
    source: str = "asr"


@dataclass(frozen=True)
class RescoredCandidate:
    index: int
    text: str
    acoustic_score: float
    speaker_score: float | None
    slot_complete: bool
    command_like_score: float
    reject_risk_score: float
    final_score: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RescoreResult:
    selected_index: int
    selected_text: str
    selected_score: float
    selected_reason: str
    candidates: tuple[RescoredCandidate, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "selected_index": self.selected_index,
            "selected_text": self.selected_text,
            "selected_score": self.selected_score,
            "selected_reason": self.selected_reason,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }


def parse_nbest_texts(value: str | Iterable[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                return [str(item) for item in parsed if normalize_text(str(item))]
        for separator in ("|||", "\t", "\n"):
            if separator in text:
                return [part.strip() for part in text.split(separator) if normalize_text(part)]
        return [text]
    return [str(item) for item in value if normalize_text(str(item))]


def build_candidates(texts: Iterable[str], acoustic_scores: Iterable[float] | None = None) -> list[AsrCandidate]:
    score_values = list(acoustic_scores or [])
    candidates: list[AsrCandidate] = []
    for index, text in enumerate(texts):
        acoustic_score = score_values[index] if index < len(score_values) else 0.0
        candidates.append(AsrCandidate(text=text, acoustic_score=float(acoustic_score)))
    return candidates


def rescore_candidates(
    candidates: Iterable[AsrCandidate],
    *,
    entity_file: str | None = None,
    prefer_short: bool = True,
) -> RescoreResult:
    rescored: list[RescoredCandidate] = []
    for index, candidate in enumerate(candidates):
        slot = score_slot_confidence(candidate.text, entity_file=entity_file)
        length_penalty = min(slot.text_len / 80.0, 0.20) if prefer_short else 0.0
        speaker_bonus = 0.05 * max(min(candidate.speaker_score or 0.0, 1.0), 0.0)
        final_score = (
            float(candidate.acoustic_score)
            + 0.65 * slot.command_like_score
            + 0.15 * (1.0 if slot.slot_complete else 0.0)
            - 0.45 * slot.reject_risk_score
            - length_penalty
            + speaker_bonus
        )
        rescored.append(
            RescoredCandidate(
                index=index,
                text=candidate.text,
                acoustic_score=float(candidate.acoustic_score),
                speaker_score=candidate.speaker_score,
                slot_complete=slot.slot_complete,
                command_like_score=slot.command_like_score,
                reject_risk_score=slot.reject_risk_score,
                final_score=final_score,
                reason=slot.reason,
            )
        )
    if not rescored:
        return RescoreResult(selected_index=-1, selected_text="", selected_score=0.0, selected_reason="no_candidates", candidates=())
    selected = max(rescored, key=lambda item: (item.final_score, -item.index))
    return RescoreResult(
        selected_index=selected.index,
        selected_text=selected.text,
        selected_score=selected.final_score,
        selected_reason=selected.reason,
        candidates=tuple(rescored),
    )
