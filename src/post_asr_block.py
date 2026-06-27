from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

from .metrics import normalize_text


ATOM_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*(<=|>=)\s*(-?(?:\d+(?:\.\d*)?|\.\d+))\s*$")


@dataclass(frozen=True)
class BlockAtom:
    feature: str
    op: str
    threshold: float

    def describe(self) -> str:
        return f"{self.feature}{self.op}{self.threshold:.6g}"

    def matches(self, features: Mapping[str, float]) -> bool:
        value = float(features.get(self.feature, 0.0))
        if self.op == "<=":
            return value <= self.threshold
        if self.op == ">=":
            return value >= self.threshold
        raise ValueError(f"Unsupported post-ASR block op: {self.op}")


@dataclass(frozen=True)
class PostAsrBlockRule:
    atoms: tuple[BlockAtom, ...]

    def describe(self) -> str:
        return " AND ".join(atom.describe() for atom in self.atoms)

    def matches(self, features: Mapping[str, float]) -> bool:
        return all(atom.matches(features) for atom in self.atoms)


def parse_post_asr_block_rule(value: str | None) -> PostAsrBlockRule | None:
    if not value:
        return None
    atoms: list[BlockAtom] = []
    for part in value.split(" AND "):
        match = ATOM_RE.match(part)
        if not match:
            raise ValueError(f"Cannot parse post-ASR block atom: {part!r}")
        feature, op, threshold = match.groups()
        atoms.append(BlockAtom(feature=feature, op=op, threshold=float(threshold)))
    if not atoms:
        return None
    return PostAsrBlockRule(tuple(atoms))


def unique_char_ratio(text: str) -> float:
    normalized = normalize_text(text)
    if not normalized:
        return 0.0
    return len(set(normalized)) / len(normalized)


def normalized_len(text: str) -> int:
    return len(normalize_text(text))


def bool_float(value: object) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    text = str(value or "").strip().lower()
    return 1.0 if text in {"1", "true", "yes", "y", "on"} else 0.0
