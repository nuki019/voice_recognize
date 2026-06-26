from __future__ import annotations

from dataclasses import dataclass

from .metrics import normalize_text


DEVICES = [
    "空调",
    "灯",
    "灯光",
    "顶灯",
    "窗帘",
    "卷帘",
    "洗衣机",
    "干衣机",
    "洗碗机",
    "冰箱",
    "油烟机",
    "烤箱",
    "新风",
    "风扇",
    "音响",
    "音乐",
    "闹钟",
    "热水器",
    "净水",
    "屏幕",
]

ACTIONS = [
    "打开",
    "开启",
    "关掉",
    "关闭",
    "取消",
    "暂停",
    "继续",
    "播放",
    "停止",
    "设置",
    "调到",
    "调高",
    "调低",
    "调大",
    "调小",
    "升高",
    "降低",
    "切换",
    "进入",
    "恢复",
]

UNITS = [
    "度",
    "百分之",
    "%",
    "分钟",
    "小时",
    "点",
    "档",
    "模式",
    "风速",
    "风量",
    "亮度",
    "温度",
    "色温",
]

SCENE_WORDS = [
    "回家",
    "出门",
    "睡眠",
    "会议",
    "观影",
    "日光",
    "制冷",
    "制热",
    "除湿",
    "送风",
    "ECO",
    "colmo",
    "科慕",
]


@dataclass(frozen=True)
class DomainSignals:
    normalized_text: str
    char_count: int
    device_hits: int
    action_hits: int
    unit_hits: int
    scene_hits: int
    score: float
    reason: str


def _hit_count(text: str, vocabulary: list[str]) -> int:
    return sum(1 for word in vocabulary if normalize_text(word) in text)


def score_domain_command(text: str) -> DomainSignals:
    normalized = normalize_text(text)
    char_count = len(normalized)
    if not normalized:
        return DomainSignals(
            normalized_text="",
            char_count=0,
            device_hits=0,
            action_hits=0,
            unit_hits=0,
            scene_hits=0,
            score=0.0,
            reason="empty_text",
        )

    device_hits = _hit_count(normalized, DEVICES)
    action_hits = _hit_count(normalized, ACTIONS)
    unit_hits = _hit_count(normalized, UNITS)
    scene_hits = _hit_count(normalized, SCENE_WORDS)

    score = 0.0
    if device_hits:
        score += 0.35
    if action_hits:
        score += 0.35
    if unit_hits:
        score += 0.15
    if scene_hits:
        score += 0.15
    if 2 <= char_count <= 40:
        score += 0.10
    elif char_count > 60:
        score -= 0.20

    score = max(0.0, min(score, 1.0))
    reason_parts = []
    if device_hits:
        reason_parts.append("device")
    if action_hits:
        reason_parts.append("action")
    if unit_hits:
        reason_parts.append("unit")
    if scene_hits:
        reason_parts.append("scene")
    if not reason_parts:
        reason_parts.append("no_domain_hit")

    return DomainSignals(
        normalized_text=normalized,
        char_count=char_count,
        device_hits=device_hits,
        action_hits=action_hits,
        unit_hits=unit_hits,
        scene_hits=scene_hits,
        score=score,
        reason="+".join(reason_parts),
    )
