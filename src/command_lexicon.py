from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .metrics import edit_distance, normalize_text


@dataclass(frozen=True)
class LexiconDecision:
    text: str
    changed: bool
    distance: int
    normalized_distance: float
    candidate: str


class CommandLexicon:
    def __init__(
        self,
        candidates: list[str],
        max_normalized_distance: float = 0.45,
        max_length_ratio: float = 2.4,
        min_input_chars: int = 2,
    ) -> None:
        unique: dict[str, str] = {}
        for candidate in candidates:
            value = candidate.strip()
            if not value:
                continue
            unique.setdefault(normalize_text(value), value)
        self.candidates = [(norm, raw) for norm, raw in unique.items() if norm]
        self.max_normalized_distance = max_normalized_distance
        self.max_length_ratio = max_length_ratio
        self.min_input_chars = min_input_chars

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        max_normalized_distance: float = 0.45,
        max_length_ratio: float = 2.4,
        min_input_chars: int = 2,
    ) -> "CommandLexicon":
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        return cls(
            candidates=lines,
            max_normalized_distance=max_normalized_distance,
            max_length_ratio=max_length_ratio,
            min_input_chars=min_input_chars,
        )

    def correct(self, text: str) -> LexiconDecision:
        hyp_norm = normalize_text(text)
        if len(hyp_norm) < self.min_input_chars or not self.candidates:
            return LexiconDecision(text=text, changed=False, distance=0, normalized_distance=0.0, candidate="")

        for candidate_norm, candidate_raw in self.candidates:
            if candidate_norm == hyp_norm:
                return LexiconDecision(
                    text=text,
                    changed=False,
                    distance=0,
                    normalized_distance=0.0,
                    candidate=candidate_raw,
                )

        best_norm = ""
        best_raw = ""
        best_distance = 10**9
        hyp_len = len(hyp_norm)
        for candidate_norm, candidate_raw in self.candidates:
            cand_len = len(candidate_norm)
            length_ratio = max(cand_len, hyp_len) / max(min(cand_len, hyp_len), 1)
            if length_ratio > self.max_length_ratio:
                continue
            lower_bound = abs(cand_len - hyp_len) / max(cand_len, hyp_len, 1)
            if lower_bound > self.max_normalized_distance:
                continue
            distance = edit_distance(candidate_norm, hyp_norm)
            if distance < best_distance:
                best_distance = distance
                best_norm = candidate_norm
                best_raw = candidate_raw

        denominator = max(len(best_norm), len(hyp_norm), 1)
        normalized_distance = best_distance / denominator
        length_ratio = max(len(best_norm), len(hyp_norm)) / max(min(len(best_norm), len(hyp_norm)), 1)
        changed = (
            best_raw != ""
            and best_raw != text
            and normalized_distance <= self.max_normalized_distance
            and length_ratio <= self.max_length_ratio
        )
        return LexiconDecision(
            text=best_raw if changed else text,
            changed=changed,
            distance=best_distance,
            normalized_distance=normalized_distance,
            candidate=best_raw,
        )
