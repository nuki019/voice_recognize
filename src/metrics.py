from __future__ import annotations

import re


_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[，。！？、,.!?;；:：\"'“”‘’（）()【】\[\]{}<>《》\-_/\\|]")


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    text = str(text).strip()
    text = _SPACE_RE.sub("", text)
    text = _PUNCT_RE.sub("", text)
    return text.lower()


def edit_distance(ref: str, hyp: str) -> int:
    if ref == hyp:
        return 0
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    previous = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, start=1):
        current = [i]
        for j, hc in enumerate(hyp, start=1):
            cost = 0 if rc == hc else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def cer(ref: str | None, hyp: str | None, normalize: bool = True) -> float:
    ref_text = normalize_text(ref) if normalize else (ref or "")
    hyp_text = normalize_text(hyp) if normalize else (hyp or "")
    if not ref_text:
        return 0.0 if not hyp_text else 1.0
    return edit_distance(ref_text, hyp_text) / len(ref_text)


def cer_counts(ref: str | None, hyp: str | None, normalize: bool = True) -> tuple[int, int]:
    ref_text = normalize_text(ref) if normalize else (ref or "")
    hyp_text = normalize_text(hyp) if normalize else (hyp or "")
    if not ref_text:
        return (0 if not hyp_text else len(hyp_text), 0)
    return edit_distance(ref_text, hyp_text), len(ref_text)


def rejection_correct(label: str | None, content: str | None) -> bool:
    return label is None and normalize_text(content) == ""
