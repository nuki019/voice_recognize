from __future__ import annotations

from dataclasses import dataclass

from .asr import ASRResult
from .speaker import SpeakerScore


@dataclass
class Decision:
    content: str
    rejected: bool
    reason: str


def decide(
    asr_result: ASRResult,
    speaker_score: SpeakerScore,
    reject_threshold: float | None = None,
    accept_threshold: float | None = None,
) -> Decision:
    score = speaker_score.score
    if reject_threshold is not None and score < reject_threshold:
        return Decision(content="", rejected=True, reason="speaker_below_reject_threshold")
    if accept_threshold is not None and score < accept_threshold:
        if not asr_result.text.strip():
            return Decision(content="", rejected=True, reason="empty_asr_in_gray_zone")
    return Decision(content=asr_result.text, rejected=False, reason="accepted")
