from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
from pathlib import Path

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
    "显示屏",
    "座椅",
    "烟机",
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
    "放",
    "帮我",
    "预约",
    "提醒",
    "查询",
    "推荐",
    "建议",
    "吃",
    "做",
    "听",
    "看",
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
    "最小",
    "最大",
    "最低",
    "最高",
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
    "节能",
    "防直吹",
    "无风",
    "智控温",
    "回家了",
    "出门了",
]

MEDIA_WORDS = [
    "歌",
    "音乐",
    "播放",
    "儿歌",
    "故事",
    "专辑",
    "周杰伦",
    "周笔畅",
    "权志龙",
    "有声",
    "听",
]

LIFE_WORDS = [
    "吃",
    "饭",
    "做饭",
    "菜谱",
    "推荐",
    "建议",
    "适宜",
    "不推荐",
    "有利于",
    "便秘",
    "备孕",
    "更年期",
    "儿童",
    "皮肤",
    "颜色",
    "天气",
    "什么时候",
    "什么",
    "怎么",
    "医院",
    "衣服",
]

DEFAULT_ENTITY_FILE = Path(__file__).resolve().parents[1] / "configs" / "domain_entities.yaml"


@dataclass(frozen=True)
class DomainSignals:
    normalized_text: str
    char_count: int
    device_hits: int
    action_hits: int
    unit_hits: int
    scene_hits: int
    media_hits: int
    life_hits: int
    score: float
    reason: str


@dataclass(frozen=True)
class DomainCorrection:
    text: str
    changed: bool
    replacements: tuple[str, ...]
    blacklist_hits: int
    syntax_valid: bool
    signals: DomainSignals


@dataclass(frozen=True)
class DomainEntities:
    devices: tuple[str, ...]
    actions: tuple[str, ...]
    units: tuple[str, ...]
    scenes: tuple[str, ...]
    media: tuple[str, ...]
    life: tuple[str, ...]
    corrections: tuple[tuple[str, str], ...]
    blacklist: tuple[str, ...]


def _tuple_values(values: object, fallback: list[str]) -> tuple[str, ...]:
    if not isinstance(values, list):
        return tuple(fallback)
    return tuple(str(item) for item in values if str(item).strip())


def _correction_values(values: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(values, dict):
        return ()
    pairs = []
    for source, target in values.items():
        source_text = str(source).strip()
        target_text = str(target).strip()
        if source_text and target_text and source_text != target_text:
            pairs.append((source_text, target_text))
    return tuple(pairs)


@lru_cache(maxsize=4)
def load_domain_entities(path: str | Path | None = None) -> DomainEntities:
    config_path = Path(path) if path is not None else DEFAULT_ENTITY_FILE
    data: dict[str, object] = {}
    if config_path.exists():
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("Loading domain entity YAML requires PyYAML.") from exc
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            data = loaded
    return DomainEntities(
        devices=_tuple_values(data.get("devices"), DEVICES),
        actions=_tuple_values(data.get("actions"), ACTIONS),
        units=_tuple_values(data.get("units"), UNITS),
        scenes=_tuple_values(data.get("scenes"), SCENE_WORDS),
        media=_tuple_values(data.get("media"), MEDIA_WORDS),
        life=_tuple_values(data.get("life"), LIFE_WORDS),
        corrections=_correction_values(data.get("corrections")),
        blacklist=_tuple_values(data.get("blacklist"), []),
    )


@lru_cache(maxsize=1)
def _fallback_domain_entities() -> DomainEntities:
    return DomainEntities(
        devices=tuple(DEVICES),
        actions=tuple(ACTIONS),
        units=tuple(UNITS),
        scenes=tuple(SCENE_WORDS),
        media=tuple(MEDIA_WORDS),
        life=tuple(LIFE_WORDS),
        corrections=(),
        blacklist=(),
    )


def _hit_count(text: str, vocabulary: list[str]) -> int:
    return sum(1 for word in vocabulary if normalize_text(word) in text)


def _apply_correction(value: str, source: str, target: str) -> tuple[str, bool]:
    if target.startswith(source):
        suffix = target[len(source) :]
        if suffix:
            pattern = re.compile(f"{re.escape(source)}(?!{re.escape(suffix)})")
            updated = pattern.sub(target, value)
            return updated, updated != value
    updated = value.replace(source, target)
    return updated, updated != value


def score_domain_command(text: str, entity_file: str | Path | None = None) -> DomainSignals:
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
            media_hits=0,
            life_hits=0,
            score=0.0,
            reason="empty_text",
        )

    entities = _fallback_domain_entities() if entity_file is None else load_domain_entities(entity_file)
    device_hits = _hit_count(normalized, list(entities.devices))
    action_hits = _hit_count(normalized, list(entities.actions))
    unit_hits = _hit_count(normalized, list(entities.units))
    scene_hits = _hit_count(normalized, list(entities.scenes))
    media_hits = _hit_count(normalized, list(entities.media))
    life_hits = _hit_count(normalized, list(entities.life))

    score = 0.0
    if device_hits:
        score += 0.35
    if action_hits:
        score += 0.35
    if unit_hits:
        score += 0.15
    if scene_hits:
        score += 0.15
    if media_hits:
        score += 0.30
    if life_hits:
        score += 0.25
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
    if media_hits:
        reason_parts.append("media")
    if life_hits:
        reason_parts.append("life")
    if not reason_parts:
        reason_parts.append("no_domain_hit")

    return DomainSignals(
        normalized_text=normalized,
        char_count=char_count,
        device_hits=device_hits,
        action_hits=action_hits,
        unit_hits=unit_hits,
        scene_hits=scene_hits,
        media_hits=media_hits,
        life_hits=life_hits,
        score=score,
        reason="+".join(reason_parts),
    )


def correct_domain_text(text: str, entity_file: str | Path | None = None) -> DomainCorrection:
    config_path = DEFAULT_ENTITY_FILE if entity_file is None else entity_file
    entities = load_domain_entities(config_path)
    value = text or ""
    replacements: list[str] = []
    for source, target in entities.corrections:
        value, changed = _apply_correction(value, source, target)
        if changed:
            replacements.append(f"{source}->{target}")
    signals = score_domain_command(value, entity_file=config_path)
    normalized = signals.normalized_text
    blacklist_hits = _hit_count(normalized, list(entities.blacklist))
    syntax_valid = (
        signals.device_hits > 0 and (signals.action_hits > 0 or signals.unit_hits > 0 or signals.scene_hits > 0)
    ) or (signals.media_hits > 0 and signals.action_hits > 0) or signals.life_hits > 0
    return DomainCorrection(
        text=value,
        changed=value != (text or ""),
        replacements=tuple(replacements),
        blacklist_hits=blacklist_hits,
        syntax_valid=syntax_valid,
        signals=signals,
    )
