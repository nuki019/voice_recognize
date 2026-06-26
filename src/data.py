from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Sample:
    row_id: str
    kws_audio: Path
    kws_text: str
    cmd_audio: Path
    label: str | None
    split: str

    @property
    def submit_id(self) -> str:
        # The numeric id is not unique in neg.jsonl. The command audio path is.
        return self.cmd_audio.as_posix()


def read_jsonl(path: str | Path, data_root: str | Path, limit: int | None = None) -> list[Sample]:
    path = Path(path)
    data_root = Path(data_root)
    rows: list[Sample] = []
    split = path.stem
    with path.open("r", encoding="utf-8") as f:
        for index, line in enumerate(f):
            if limit is not None and len(rows) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            kws_audio = Path(obj["唤醒音频"])
            cmd_audio = Path(obj["识别音频"])
            rows.append(
                Sample(
                    row_id=str(obj.get("id", index)),
                    kws_audio=kws_audio,
                    kws_text=obj.get("唤醒文本") or "",
                    cmd_audio=cmd_audio,
                    label=obj.get("识别文本"),
                    split=split,
                )
            )
    return rows


def resolve_audio_path(data_root: str | Path, audio_path: str | Path) -> Path:
    audio_path = Path(audio_path)
    if audio_path.is_absolute():
        return audio_path
    return Path(data_root) / audio_path


def iter_jsonl(paths: Iterable[str | Path], data_root: str | Path, limit: int | None = None) -> list[Sample]:
    samples: list[Sample] = []
    remaining = limit
    for path in paths:
        part = read_jsonl(path, data_root, remaining)
        samples.extend(part)
        if remaining is not None:
            remaining -= len(part)
            if remaining <= 0:
                break
    return samples
