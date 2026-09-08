"""FireRed on U1-pass empty watch negatives — measures extra FA if we fill empties.

Does not modify v5_post_block. Not Dataset B.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from src.domain_grammar import score_domain_command
from tools.r2g3_funasr_nano_track_smoke import _track_wav
from tools.r2g3_gray_firered_replay import FEAT, is_junk_track_text, nonempty, _load_jsonl
from tools.r2g3_keep_trying_replay import OUT
from tools.r2g3_tsasr_smoke import _load_firered

IDS = [
    "row_00000138", "row_00000236", "row_00000284", "row_00000384", "row_00000404",
    "row_00000580", "row_00000638", "row_00000734", "row_00000736", "row_00000901",
    "row_00001173",
]
OUT_GPU = OUT / "watch11_firered"


def main() -> None:
    OUT_GPU.mkdir(parents=True, exist_ok=True)
    feats = _load_jsonl(FEAT)
    firered = _load_firered()
    pass_dom = 0
    pass_any = 0
    with (OUT_GPU / "raw.jsonl").open("w", encoding="utf-8") as handle:
        for index, row_id in enumerate(IDS, start=1):
            wav = _track_wav(feats[row_id])
            record = {"row_id": row_id, "wav": wav, "status": "ok"}
            started = time.perf_counter()
            try:
                text = firered.transcribe(Path(wav)) if wav and Path(wav).is_file() else ""
                record["text"] = text or ""
                record["domain"] = float(score_domain_command(text or "").score)
                record["junk"] = is_junk_track_text(text or "")
                record["cover_055"] = bool(nonempty(text) and not record["junk"] and record["domain"] >= 0.55)
                pass_any += int(nonempty(text))
                pass_dom += int(record["cover_055"])
            except Exception as exc:
                record["status"] = "error"
                record["error"] = str(exc)
            record["seconds"] = round(time.perf_counter() - started, 3)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"watch11 {index}/11 {row_id} cover={record.get('cover_055')} {record.get('text','')[:40]}", flush=True)
    summary = {"n": 11, "nonempty": pass_any, "cover_055": pass_dom, "extra_fa_if_cover": pass_dom, "extra_fa_if_any": pass_any}
    (OUT_GPU / "SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
