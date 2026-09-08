"""Online text postprocess for the living R2G3 submission.

Input-only: no Dataset A labels, split, or commands_from_dev.txt.
Vocabulary is a fixed domain prior, not an A-derived lexicon.
"""

from __future__ import annotations

import re

_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[，。！？、,.!?;；:：\"'“”‘’（）()【】\[\]{}<>《》\-_/\\|]")

# Keep aligned with src.domain_grammar fallback lists (fixed prior, not A lexicon).
DEVICES = (
    "空调", "灯", "灯光", "顶灯", "窗帘", "卷帘", "洗衣机", "干衣机", "洗碗机",
    "冰箱", "油烟机", "烤箱", "新风", "风扇", "音响", "音乐", "闹钟", "热水器",
    "净水", "屏幕", "显示屏", "座椅", "烟机",
)
ACTIONS = (
    "打开", "开启", "关掉", "关闭", "取消", "暂停", "继续", "播放", "停止",
    "设置", "调到", "调高", "调低", "调大", "调小", "升高", "降低", "切换",
    "进入", "恢复", "放", "帮我", "预约", "提醒", "查询", "推荐", "建议",
    "吃", "做", "听", "看",
)
UNITS = (
    "度", "百分之", "%", "分钟", "小时", "点", "档", "模式", "风速", "风量",
    "亮度", "温度", "色温", "最小", "最大", "最低", "最高",
)
SCENES = (
    "回家", "出门", "睡眠", "会议", "观影", "日光", "制冷", "制热", "除湿",
    "送风", "ECO", "colmo", "科慕", "节能", "防直吹", "无风", "智控温",
    "回家了", "出门了",
)
MEDIA = (
    "歌", "音乐", "播放", "儿歌", "故事", "专辑", "周杰伦", "周笔畅", "权志龙", "有声", "听",
)
LIFE = (
    "吃", "饭", "做饭", "菜谱", "推荐", "建议", "适宜", "不推荐", "有利于",
    "便秘", "备孕", "更年期", "儿童", "皮肤", "颜色", "天气", "什么时候",
    "什么", "怎么", "医院", "衣服",
)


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
    long_adj_reject: bool = False,
    long_adj_score_max: float = 0.48,
    long_adj_min: int = 4,
) -> tuple[bool, str]:
    if score is None:
        return False, "no_path"
    if score >= threshold:
        if (
            long_adj_reject
            and score < long_adj_score_max
            and adjacent >= long_adj_min
        ):
            return False, "long_adj_reject"
        return True, "accepted"
    if gray_fill and score >= gray_low and adjacent <= gray_max_adjacent:
        return True, "gray_fill"
    return False, "reject"


def wake_unit_count(text: str) -> int:
    han = re.findall(r"[\u4e00-\u9fff]", text or "")
    latin = re.findall(r"[A-Za-z]+", text or "")
    return len(han) + sum(max(1, round(len(token) / 3)) for token in latin)


def wake_logical_samples(text: str, sample_rate: int = 16000) -> tuple[int, int]:
    """Short effective wake window / hop. Backend still pads to 2s for MossFormer."""

    units = wake_unit_count(text)
    if units <= 2:
        return int(0.80 * sample_rate), int(0.40 * sample_rate)
    if units == 3:
        return int(1.00 * sample_rate), int(0.50 * sample_rate)
    return int(1.20 * sample_rate), int(0.60 * sample_rate)


def is_ac_temperature_template(text: str) -> bool:
    normalized = normalize_text(text)
    if "空调" in normalized:
        return True
    if "温度" in normalized and "度" in normalized:
        return True
    if "度" in normalized and any(token in normalized for token in ("调到", "设成", "切换到", "切到", "调为")):
        return True
    return False


def accept_empty_rescue_text(text: str, domain_min: float = 0.55) -> bool:
    """Fill an empty reject only when track ASR looks like a command, not AC-temp FA."""

    if not nonempty(text) or is_junk_track_text(text):
        return False
    if score_domain(text) < domain_min:
        return False
    if is_ac_temperature_template(text):
        return False
    normalized = normalize_text(text)
    if "我想听" in normalized and "播放" not in normalized:
        return False
    return True


# Compact-roman phonetic coverage. Same rules as the 2026-08-31 empty-reject
# diagnostic (hi colmo / 嗨科姆). Used only to re-rank wake tracks when the
# parent long-adj output is already empty. Not an A-derived lexicon.
_PHONETIC_PUNCT_RE = re.compile(r"[，。！？、,.!?;；:：\"'“”‘’（）()【】\[\]{}<>《》\-_/\\|’`]")
_PHONETIC_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[a-z]+")
_EN_FUNCTION = {
    "hi": ["h", "ai"],
    "hey": ["h", "ei"],
    "hello": ["h", "e", "lou"],
    "ok": ["ou", "k"],
    "go": ["g", "ou"],
    "on": ["an"],
}


def _phonetic_light_norm(text: str) -> str:
    value = _PHONETIC_PUNCT_RE.sub(" ", str(text or "").strip().lower())
    return re.sub(r"\s+", " ", value).strip()


def _latin_grapheme_phones(word: str) -> list[str]:
    if word in _EN_FUNCTION:
        return list(_EN_FUNCTION[word])
    chars = list(word)
    out: list[str] = []
    i = 0
    while i < len(chars):
        pair = "".join(chars[i : i + 2])
        if pair in {"ch", "sh", "zh", "th", "ph", "ng"}:
            out.append({"th": "t", "ph": "f"}.get(pair, pair))
            i += 2
            continue
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if ch == "c" and nxt in "eiy":
            out.append("s")
        elif ch == "c":
            out.append("k")
        elif ch == "q":
            out.append("k")
        elif ch == "x":
            out.append("ks")
        elif ch == "y":
            out.append("i")
        else:
            out.append(ch)
        i += 1
    return out


def phonetic_phones(text: str) -> list[str]:
    tokens = _PHONETIC_TOKEN_RE.findall(_phonetic_light_norm(text))
    seq: list[str] = []
    for token in tokens:
        if re.fullmatch(r"[\u4e00-\u9fff]+", token):
            from pypinyin import Style, lazy_pinyin

            seq.extend(lazy_pinyin(token, style=Style.NORMAL))
        else:
            seq.extend(_latin_grapheme_phones(token))
    return seq


def phonetic_compact(seq: list[str]) -> str:
    return "".join(seq)


def _edit_distance_chars(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, lc in enumerate(left, start=1):
        current = [i]
        for j, rc in enumerate(right, start=1):
            cost = 0 if lc == rc else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def phonetic_coverage(wake_text: str, hyp_text: str) -> float:
    """Compact roman character edit similarity. Matches diagnostic cov_py."""

    left = phonetic_compact(phonetic_phones(wake_text))
    right = phonetic_compact(phonetic_phones(hyp_text))
    if not left or not right:
        return 0.0
    errors = _edit_distance_chars(left, right)
    return max(0.0, 1.0 - errors / max(len(left), len(right), 1))


def phonetic_energy_veto(energy_top1: float, energy_top2: float | None) -> bool:
    if energy_top2 is None:
        return False
    return float(energy_top1) < 0.10 and float(energy_top2) >= 0.50


def phonetic_dual_keep_n(cov_top1: float, cov_top2: float | None) -> int:
    if cov_top2 is None:
        return 1
    if float(cov_top1) >= 0.35 and (float(cov_top1) - float(cov_top2)) >= 0.12:
        return 1
    return 2


def phonetic_pair_ok(
    score: float | None,
    adjacent: int | None,
    *,
    threshold: float = 0.45,
    long_adj_reject: bool = True,
    long_adj_score_max: float = 0.48,
    long_adj_min: int = 4,
) -> tuple[bool, str]:
    if score is None:
        return False, "no_pair"
    if float(score) < threshold:
        return False, "below_045"
    if (
        long_adj_reject
        and adjacent is not None
        and float(score) < long_adj_score_max
        and int(adjacent) >= long_adj_min
    ):
        return False, "long_adj_reject"
    return True, "accepted"


def maybe_triple_agree_fill(
    current: str,
    firered: str,
    sensevoice: str,
    paraformer: str,
    *,
    score: float | None,
    orig_score_max: float = 0.50,
    domain_min: float = 0.55,
) -> str:
    """Fill empty rows when track FR/SV/PF normalize to the same non-junk text."""

    if nonempty(current):
        return current
    if score is None or float(score) >= float(orig_score_max):
        return current
    if not (nonempty(firered) and nonempty(sensevoice) and nonempty(paraformer)):
        return current
    if not (
        normalize_text(firered) == normalize_text(sensevoice)
        and normalize_text(firered) == normalize_text(paraformer)
    ):
        return current
    if is_junk_track_text(firered) or score_domain(firered) < float(domain_min):
        return current
    return firered


def maybe_junk_long_clear(
    text: str,
    *,
    score: float | None,
    adjacent: int | None,
    enabled: bool = True,
    len_min: int = 11,
    adjacent_min: int = 2,
    orig_score_max: float = 0.62,
    domain_max: float = 0.55,
) -> str:
    """Clear long junk accepts with weak speaker evidence (online, no labels)."""

    if not enabled or not nonempty(text):
        return text
    if not is_junk_track_text(text):
        return text
    if len(normalize_text(text)) < int(len_min):
        return text
    if adjacent is None or int(adjacent) < int(adjacent_min):
        return text
    if score is None or float(score) >= float(orig_score_max):
        return text
    if score_domain(text) >= float(domain_max):
        return text
    return ""


def maybe_latin_long_clear(
    text: str,
    *,
    enabled: bool = True,
    latin_ratio_min: float = 0.5,
    len_min: int = 20,
) -> str:
    """Clear long mostly-Latin garbage accepts (online, no labels)."""

    if not enabled or not nonempty(text):
        return text
    if latin_ratio(text) < float(latin_ratio_min):
        return text
    if len(normalize_text(text)) < int(len_min):
        return text
    return ""
