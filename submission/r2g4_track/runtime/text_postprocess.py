"""Online text postprocess for the living R2G3 submission.

Input-only: no Dataset A labels, split, or commands_from_dev.txt.
Vocabulary is a fixed domain prior, not an A-derived lexicon.
"""

from __future__ import annotations

import re

_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[，。！？、,.!?;；:：\"'“”‘’（）()【】\[\]{}<>《》\-_/\\|]")

DEVICES = (
    "空调", "灯", "灯光", "顶灯", "窗帘", "卷帘", "洗衣机", "干衣机", "洗碗机",
    "冰箱", "油烟机", "烤箱", "新风", "风扇", "音响", "音乐", "闹钟", "热水器",
    "净水", "屏幕", "显示屏", "座椅", "烟机",
)
ACTIONS = (
    "打开", "开启", "关掉", "关闭", "取消", "暂停", "继续", "播放", "停止",
    "设置", "调到", "调高", "调低", "调大", "调小", "升高", "降低", "切换",
    "进入", "恢复", "放", "帮我", "预约", "提醒", "查询", "推荐", "建议",
)
UNITS = ("度", "百分之", "%", "分钟", "小时", "点", "档", "模式", "风速", "风量", "亮度", "温度")
SCENES = ("回家", "出门", "睡眠", "会议", "观影", "制冷", "制热", "除湿", "节能", "防直吹")
MEDIA = ("歌", "音乐", "播放", "儿歌", "故事", "专辑")
LIFE = ("吃", "饭", "做饭", "菜谱", "推荐", "天气")


def normalize_text(text: str | None) -> str:
    value = _SPACE_RE.sub("", str(text or "").strip())
    value = _PUNCT_RE.sub("", value)
    return value.lower()


def nonempty(text: str | None) -> bool:
    return bool(normalize_text(text))


def latin_ratio(text: str) -> float:
    letters = sum(ch.isascii() and ch.isalpha() for ch in text or "")
    hans = sum("\u4e00" <= ch <= "\u9fff" for ch in text or "")
    total = letters + hans
    return letters / total if total else 0.0


def is_loop_text(text: str) -> bool:
    normalized = normalize_text(text)
    if len(normalized) < 8:
        return False
    for size in (1, 2, 3, 4):
        for start in range(0, max(1, len(normalized) - size * 3)):
            unit = normalized[start : start + size]
            if unit and normalized.count(unit) >= 6:
                return True
    return False


def score_domain(text: str) -> float:
    normalized = normalize_text(text)
    if not normalized:
        return 0.0
    score = 0.0
    if any(word in normalized for word in DEVICES):
        score += 0.35
    if any(word in normalized for word in ACTIONS):
        score += 0.35
    if any(word in normalized for word in UNITS):
        score += 0.15
    if any(word in normalized for word in SCENES):
        score += 0.15
    if any(word in normalized for word in MEDIA):
        score += 0.30
    if any(word in normalized for word in LIFE):
        score += 0.25
    char_count = len(normalized)
    if 2 <= char_count <= 40:
        score += 0.10
    elif char_count > 60:
        score -= 0.20
    return max(0.0, min(score, 1.0))


def is_junk_track_text(text: str) -> bool:
    if not nonempty(text):
        return True
    normalized = normalize_text(text)
    if latin_ratio(text) >= 0.5:
        return True
    if is_loop_text(text):
        return True
    if len(normalized) >= 18:
        return True
    if score_domain(text) < 0.35:
        return True
    return False


def pick_prefer_track_firered(hypotheses: list[tuple[str, int, str]], fallback: str) -> str:
    """Prefer nonempty FireRed track-1, then other FireRed ranks, else fallback."""

    ranked: list[tuple[int, str]] = []
    for engine, rank, text in hypotheses:
        if engine != "firered" or not nonempty(text):
            continue
        ranked.append((int(rank), text))
    if not ranked:
        return fallback
    ranked.sort()
    return ranked[0][1]


def pick_max_domain(candidates: list[str], current: str) -> str:
    best = current
    best_score = -1.0
    for text in [current, *candidates]:
        if not nonempty(text):
            continue
        score = score_domain(text)
        if score > best_score:
            best_score = score
            best = text
    return best


def pick_clean_track(candidates: list[str]) -> str:
    scored: list[tuple[float, int, str]] = []
    for text in candidates:
        if not nonempty(text) or is_junk_track_text(text):
            continue
        scored.append((score_domain(text), -len(normalize_text(text)), text))
    if not scored:
        return ""
    scored.sort(reverse=True)
    return scored[0][2]


def maybe_raw_challenger(text: str, raw: str, track_candidates: list[str], raw_domain_min: float = 0.55) -> str:
    if not nonempty(text) or not is_junk_track_text(text):
        return text
    if nonempty(raw) and score_domain(raw) >= raw_domain_min:
        return raw
    clean = pick_clean_track(track_candidates)
    return clean or text


def should_decode(
    score: float | None,
    adjacent: int,
    threshold: float = 0.45,
    gray_fill: bool = True,
    gray_low: float = 0.42,
    gray_max_adjacent: int = 2,
) -> tuple[bool, str]:
    if score is None:
        return False, "no_path"
    if score >= threshold:
        return True, "accepted"
    if gray_fill and score >= gray_low and adjacent <= gray_max_adjacent:
        return True, "gray_fill"
    return False, "reject"
