from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Sample:
    row_id: str
    submit_id_value: str
    kws_audio: Path
    kws_text: str
    cmd_audio: Path
    label: str | None
    split: str

    @property
    def submit_id(self) -> str:
        return self.submit_id_value


def read_jsonl(path: str | Path, data_root: str | Path, limit: int | None = None) -> list[Sample]:
    path = Path(path)
    data_root = Path(data_root)
    raw_rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_rows.append(json.loads(line))
    raw_ids = [str(obj.get("id", index)) for index, obj in enumerate(raw_rows)]
    use_manifest_ids = len(set(raw_ids)) == len(raw_ids)
    if limit is not None:
        raw_rows = raw_rows[:limit]

    rows: list[Sample] = []
    split = path.stem
    for index, obj in enumerate(raw_rows):
        row_id = str(obj.get("id", index))
        kws_audio = Path(obj["唤醒音频"])
        cmd_audio = Path(obj["识别音频"])
        submit_id = row_id if use_manifest_ids else cmd_audio.as_posix()
        rows.append(
            Sample(
                row_id=row_id,
                submit_id_value=submit_id,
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
