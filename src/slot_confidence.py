from __future__ import annotations

import re
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .domain_grammar import correct_domain_text
from .domain_grammar import score_domain_command
from .metrics import normalize_text


_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_CHINESE_NUMBER_CHARS = set("零一二两三四五六七八九十百千万半")
_COMMAND_CONNECTORS = ("然后", "再", "并且", "同时", "还有", "另外", "接着")
_RISKY_CHAT_FRAGMENTS = (
    "因为",
    "但是",
    "就是",
    "这个",
    "那个",
    "我们",
    "他们",
    "你们",
    "我觉得",
    "不会出现",
    "地方政府",
    "现场",
    "事情",
    "继续掺和",
)
_OPEN_QUERY_PREFIXES = ("告诉我", "帮我", "给我", "查询", "推荐", "建议", "什么时候", "什么", "怎么")


@dataclass(frozen=True)
class SlotConfidence:
    text: str
    normalized_text: str
    corrected_text: str
    text_len: int
    unique_char_ratio: float
    repeated_char_ratio: float
    digit_count: int
    chinese_number_count: int
    device_hits: int
    action_hits: int
    unit_hits: int
    scene_hits: int
    media_hits: int
    life_hits: int
    domain_score: float
    corrected_domain_score: float
    blacklist_hits: int
    syntax_valid: bool
    slot_complete: bool
    device_action_complete: bool
    media_action_complete: bool
    life_query_like: bool
    value_unit_like: bool
    value_without_unit_risk: bool
    unit_without_value_risk: bool
    multiple_action_risk: bool
    multi_command_risk: bool
    long_text_risk: bool
    chatty_text_risk: bool
    low_information_risk: bool
    command_like_score: float
    reject_risk_score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def unique_char_ratio(text: str) -> float:
    normalized = normalize_text(text)
    if not normalized:
        return 0.0
    return len(set(normalized)) / len(normalized)


def _count_chinese_numbers(text: str) -> int:
    return sum(1 for char in text if char in _CHINESE_NUMBER_CHARS)


def _has_number(text: str) -> bool:
    return bool(_NUMBER_RE.search(text)) or _count_chinese_numbers(text) > 0


def _bool_float(value: bool) -> float:
    return 1.0 if value else 0.0


def _reason_parts(**flags: bool) -> str:
    parts = [name for name, enabled in flags.items() if enabled]
    return "+".join(parts) if parts else "neutral"


def score_slot_confidence(text: str, entity_file: str | Path | None = None) -> SlotConfidence:
    original = text or ""
    normalized = normalize_text(original)
    correction = correct_domain_text(original, entity_file=entity_file)
    corrected = correction.text
    corrected_signals = correction.signals
    raw_signals = score_domain_command(original, entity_file=entity_file)
    text_len = len(normalized)
    unique_ratio = unique_char_ratio(original)
    repeated_ratio = 1.0 - unique_ratio if normalized else 0.0
    digit_count = len(_NUMBER_RE.findall(normalized))
    chinese_number_count = _count_chinese_numbers(normalized)
    has_number = digit_count > 0 or chinese_number_count > 0

    device_action_complete = corrected_signals.device_hits > 0 and (
        corrected_signals.action_hits > 0 or corrected_signals.unit_hits > 0 or corrected_signals.scene_hits > 0
    )
    media_action_complete = corrected_signals.media_hits > 0 and corrected_signals.action_hits > 0
    life_query_like = corrected_signals.life_hits > 0 or any(prefix in normalized for prefix in _OPEN_QUERY_PREFIXES)
    value_unit_like = has_number and corrected_signals.unit_hits > 0
    slot_complete = device_action_complete or media_action_complete or life_query_like or value_unit_like

    value_without_unit_risk = has_number and corrected_signals.unit_hits == 0 and corrected_signals.life_hits == 0
    unit_without_value_risk = (
        corrected_signals.unit_hits > 0
        and not has_number
        and corrected_signals.scene_hits == 0
        and corrected_signals.device_hits == 0
    )
    multiple_action_risk = corrected_signals.action_hits >= 3 and corrected_signals.device_hits == 0
    multi_command_risk = sum(1 for token in _COMMAND_CONNECTORS if token in normalized) >= 2
    long_text_risk = text_len >= 18 and not slot_complete
    chatty_text_risk = text_len >= 12 and any(fragment in normalized for fragment in _RISKY_CHAT_FRAGMENTS)
    low_information_risk = 0 < text_len <= 2 and corrected_signals.score < 0.45

    command_like_score = corrected_signals.score
    command_like_score += 0.20 * _bool_float(slot_complete)
    command_like_score += 0.10 * _bool_float(device_action_complete)
    command_like_score += 0.08 * _bool_float(value_unit_like)
    command_like_score += 0.06 * _bool_float(media_action_complete or life_query_like)
    command_like_score -= 0.20 * _bool_float(correction.blacklist_hits > 0)
    command_like_score -= 0.12 * _bool_float(long_text_risk)
    command_like_score -= 0.12 * _bool_float(chatty_text_risk)
    command_like_score -= 0.08 * _bool_float(multi_command_risk)
    command_like_score -= 0.08 * _bool_float(value_without_unit_risk or unit_without_value_risk)
    command_like_score -= 0.06 * _bool_float(repeated_ratio >= 0.55 and text_len >= 6)
    command_like_score = min(max(command_like_score, 0.0), 1.0)

    reject_risk_score = 0.0
    reject_risk_score += 0.25 * _bool_float(not slot_complete and text_len >= 8)
    reject_risk_score += 0.20 * _bool_float(long_text_risk)
    reject_risk_score += 0.18 * _bool_float(chatty_text_risk)
    reject_risk_score += 0.12 * _bool_float(correction.blacklist_hits > 0)
    reject_risk_score += 0.10 * _bool_float(value_without_unit_risk or unit_without_value_risk)
    reject_risk_score += 0.10 * _bool_float(multi_command_risk or multiple_action_risk)
    reject_risk_score += 0.08 * _bool_float(corrected_signals.score < 0.45 and text_len >= 6)
    reject_risk_score -= 0.20 * _bool_float(slot_complete)
    reject_risk_score -= 0.08 * _bool_float(corrected_signals.score >= 0.65)
    reject_risk_score = min(max(reject_risk_score, 0.0), 1.0)

    reason = _reason_parts(
        slot_complete=slot_complete,
        device_action=device_action_complete,
        media_action=media_action_complete,
        life_query=life_query_like,
        value_unit=value_unit_like,
        blacklist=correction.blacklist_hits > 0,
        long_text=long_text_risk,
        chatty=chatty_text_risk,
        multi_command=multi_command_risk,
        value_unit_risk=value_without_unit_risk or unit_without_value_risk,
        low_information=low_information_risk,
    )

    return SlotConfidence(
        text=original,
        normalized_text=normalized,
        corrected_text=corrected,
        text_len=text_len,
        unique_char_ratio=unique_ratio,
        repeated_char_ratio=repeated_ratio,
        digit_count=digit_count,
        chinese_number_count=chinese_number_count,
        device_hits=corrected_signals.device_hits,
        action_hits=corrected_signals.action_hits,
        unit_hits=corrected_signals.unit_hits,
        scene_hits=corrected_signals.scene_hits,
        media_hits=corrected_signals.media_hits,
        life_hits=corrected_signals.life_hits,
        domain_score=raw_signals.score,
        corrected_domain_score=corrected_signals.score,
        blacklist_hits=correction.blacklist_hits,
        syntax_valid=correction.syntax_valid,
        slot_complete=slot_complete,
        device_action_complete=device_action_complete,
        media_action_complete=media_action_complete,
        life_query_like=life_query_like,
        value_unit_like=value_unit_like,
        value_without_unit_risk=value_without_unit_risk,
        unit_without_value_risk=unit_without_value_risk,
        multiple_action_risk=multiple_action_risk,
        multi_command_risk=multi_command_risk,
        long_text_risk=long_text_risk,
        chatty_text_risk=chatty_text_risk,
        low_information_risk=low_information_risk,
        command_like_score=command_like_score,
        reject_risk_score=reject_risk_score,
        reason=reason,
    )
