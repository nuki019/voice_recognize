from __future__ import annotations

import re


_REPLACEMENTS = {
    " ": "",
    "，": "",
    "。": "",
    ",": "",
    ".": "",
    "！": "",
    "？": "",
    "!": "",
    "?": "",
    "％": "%",
    "eco": "ECO",
    "Eco": "ECO",
    "eCO": "ECO",
    "e c o": "ECO",
    "依扣": "ECO",
    "一扣": "ECO",
    "科幕": "科慕",
    "colmo": "科慕",
    "Colmo": "科慕",
    "COLMO": "科慕",
    "摄氏度": "度",
}

_FUNASR_TAG_RE = re.compile(r"<\|[^|>]+(?:\|[^>]+)?\|>|<[^>]+>")
_BRACKET_CONTENT_RE = re.compile(r"[\[【（(][^\]】）)]{0,24}[\]】）)]")
_PERCENT_RE = re.compile(r"(?<!百分之)(\d{1,3})%")
_PERCENT_AFTER_RE = re.compile(r"百分之(\d{1,3})")
_NUMBER_WITH_UNIT_RE = re.compile(r"(?<![A-Za-z0-9])(\d{1,3})(?=(度|档|级|分钟|小时|秒|点|号|%))")
_FIVE_THOUSAND_RE = re.compile(r"(?<!\d)5000(?=(?:[Kk])?(?!\d))")
_TIME_MINUTE_RE = re.compile(r"点(\d{1,2})(?![A-Za-z0-9])")
_WIND_SPEED_RE = re.compile(r"(风(?:速)?)(\d{1,3})(?![A-Za-z0-9])")


def _number_to_chinese(value: int) -> str:
    digits = "零一二三四五六七八九"
    if value < 0 or value > 999:
        return str(value)
    if value < 10:
        return digits[value]
    if value < 20:
        return "十" + (digits[value % 10] if value % 10 else "")
    if value < 100:
        tens, ones = divmod(value, 10)
        return digits[tens] + "十" + (digits[ones] if ones else "")
    hundreds, rest = divmod(value, 100)
    if rest == 0:
        return digits[hundreds] + "百"
    if rest < 10:
        return digits[hundreds] + "百零" + digits[rest]
    return digits[hundreds] + "百" + _number_to_chinese(rest)


def _replace_percent(match: re.Match[str]) -> str:
    return "百分之" + _number_to_chinese(int(match.group(1)))


def _replace_number(match: re.Match[str]) -> str:
    return _number_to_chinese(int(match.group(1)))


def _replace_time_minute(match: re.Match[str]) -> str:
    return "点" + _number_to_chinese(int(match.group(1)))


def _replace_wind_speed(match: re.Match[str]) -> str:
    return match.group(1) + _number_to_chinese(int(match.group(2)))


def postprocess_text(text: str) -> str:
    value = text or ""
    value = _FUNASR_TAG_RE.sub("", value)
    value = _BRACKET_CONTENT_RE.sub("", value)
    for old, new in _REPLACEMENTS.items():
        value = value.replace(old, new)
    value = _PERCENT_RE.sub(_replace_percent, value)
    value = _PERCENT_AFTER_RE.sub(_replace_percent, value)
    value = _NUMBER_WITH_UNIT_RE.sub(_replace_number, value)
    value = _FIVE_THOUSAND_RE.sub("五千", value)
    value = _TIME_MINUTE_RE.sub(_replace_time_minute, value)
    value = _WIND_SPEED_RE.sub(_replace_wind_speed, value)
    value = re.sub(r"\s+", "", value)
    return value.strip()
