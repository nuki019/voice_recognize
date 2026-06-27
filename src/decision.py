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


def _has_repetitive_text(domain_signals: DomainSignals, min_unique_char_ratio: float, min_chars: int) -> bool:
    text = domain_signals.normalized_text
    if len(text) < min_chars:
        return False
    unique_ratio = len(set(text)) / max(len(text), 1)
    return unique_ratio < min_unique_char_ratio


def _passes_text_gate(
    domain_signals: DomainSignals,
    min_domain_score: float,
    max_chars: int,
    min_unique_char_ratio: float,
    repetitive_min_chars: int,
) -> tuple[bool, str]:
    if domain_signals.char_count == 0:
        return False, "empty_asr"
    if domain_signals.char_count > max_chars:
        return False, "too_long"
    if _has_repetitive_text(domain_signals, min_unique_char_ratio, repetitive_min_chars):
        return False, "repetitive_text"
    if domain_signals.score < min_domain_score:
        return False, "low_domain_score"
    return True, "domain_match"


def decide_calibrated_dynamic(
    asr_result: ASRResult,
    speaker_score: SpeakerScore,
    domain_signals: DomainSignals,
    gray_zone_low: float = 0.28,
    gray_zone_high: float = 0.34,
    gray_domain_score: float = 0.30,
    high_domain_score: float | None = None,
    low_score_domain_score: float = 0.65,
    allow_low_score_rescue: bool = False,
    low_score_rescue_min_score: float = 0.0,
    max_command_chars: int = 40,
    min_unique_char_ratio: float = 0.32,
    repetitive_min_chars: int = 12,
) -> Decision:
    score = speaker_score.score
    text = asr_result.text.strip()

    if score < gray_zone_low:
        if not allow_low_score_rescue:
            return Decision(content="", rejected=True, reason="dynamic_reject_below_low")
        if score < low_score_rescue_min_score:
            return Decision(content="", rejected=True, reason="dynamic_low_reject_below_rescue_min")
        passed, reason = _passes_text_gate(
            domain_signals,
            min_domain_score=low_score_domain_score,
            max_chars=max_command_chars,
            min_unique_char_ratio=min_unique_char_ratio,
            repetitive_min_chars=repetitive_min_chars,
        )
        if passed:
            return Decision(content=text, rejected=False, reason="dynamic_low_score_domain_rescue")
        return Decision(content="", rejected=True, reason=f"dynamic_low_reject_{reason}")

    if score < gray_zone_high:
        passed, reason = _passes_text_gate(
            domain_signals,
            min_domain_score=gray_domain_score,
            max_chars=max_command_chars,
            min_unique_char_ratio=min_unique_char_ratio,
            repetitive_min_chars=repetitive_min_chars,
        )
        if passed:
            return Decision(content=text, rejected=False, reason="dynamic_gray_accept_domain_match")
        return Decision(content="", rejected=True, reason=f"dynamic_gray_reject_{reason}")

    if not text:
        return Decision(content="", rejected=True, reason="dynamic_reject_empty_high_score")
    if high_domain_score is not None:
        passed, reason = _passes_text_gate(
            domain_signals,
            min_domain_score=high_domain_score,
            max_chars=max_command_chars,
            min_unique_char_ratio=min_unique_char_ratio,
            repetitive_min_chars=repetitive_min_chars,
        )
        if not passed:
            return Decision(content="", rejected=True, reason=f"dynamic_high_reject_{reason}")
    return Decision(content=text, rejected=False, reason="dynamic_accept_high_score")
