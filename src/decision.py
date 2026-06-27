from __future__ import annotations

from dataclasses import dataclass

from .asr import ASRResult
from .domain_grammar import DomainSignals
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


def decide_with_gray_zone(
    asr_result: ASRResult,
    speaker_score: SpeakerScore,
    domain_signals: DomainSignals,
    gray_zone_low: float = 0.18,
    gray_zone_high: float = 0.34,
    min_domain_score: float = 0.45,
    relaxed_domain_score: float | None = None,
) -> Decision:
    score = speaker_score.score
    text = asr_result.text.strip()
    if score < gray_zone_low:
        return Decision(content="", rejected=True, reason="strong_reject_below_gray_zone")
    if score >= gray_zone_high:
        if not text:
            return Decision(content="", rejected=True, reason="empty_asr_in_accept_zone")
        return Decision(content=text, rejected=False, reason="accepted_above_gray_zone")
    if not text:
        return Decision(content="", rejected=True, reason="empty_asr_in_gray_zone")
    if domain_signals.score >= min_domain_score:
        return Decision(content=text, rejected=False, reason="gray_accept_domain_match")
    midpoint = (gray_zone_low + gray_zone_high) / 2.0
    if (
        relaxed_domain_score is not None
        and score >= midpoint
        and domain_signals.score >= relaxed_domain_score
        and domain_signals.char_count <= 32
    ):
        return Decision(content=text, rejected=False, reason="gray_accept_balanced_score")
    return Decision(content="", rejected=True, reason="gray_reject_low_domain_score")
