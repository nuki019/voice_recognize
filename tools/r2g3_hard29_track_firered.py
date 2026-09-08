"""FireRed on the 29 U1-rescued hard rejects that have empty text pools.

Cache cannot fill them: G1 and track hypotheses are empty.
Does not modify v5_post_block. Not Dataset B.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from tools.r2g3_funasr_nano_track_smoke import _track_wav
from tools.r2g3_gray_firered_replay import FEAT, G3_ROWS, eval_pred, nonempty, _load_jsonl, _load_rows
from tools.r2g3_keep_trying_replay import BASE_PRED, U1_ROWS, OUT, load_pred, decide
from tools.r2g3_tsasr_smoke import _load_firered

OUT_GPU = OUT / "hard29_firered"


def main() -> None:
    OUT_GPU.mkdir(parents=True, exist_ok=True)
    g3 = _load_rows(G3_ROWS)
    feats = _load_jsonl(FEAT)
    base = load_pred(BASE_PRED)
    u1 = [json.loads(line) for line in U1_ROWS.read_text(encoding="utf-8").splitlines() if line.strip()]
    targets = [
        row["row_id"]
        for row in u1
        if row.get("bucket") == "hard_reject" and row.get("new_ge") and not nonempty(base.get(row["row_id"]))
    ]
    (OUT_GPU / "ids.txt").write_text("\n".join(targets) + "\n", encoding="utf-8")
    firered = _load_firered()
    raw_path = OUT_GPU / "raw.jsonl"
    pred = dict(base)
    t0 = time.perf_counter()
    with raw_path.open("w", encoding="utf-8") as handle:
        for index, row_id in enumerate(targets, start=1):
            wav = _track_wav(feats[row_id])
            record = {"row_id": row_id, "wav": wav, "status": "ok"}
            started = time.perf_counter()
            try:
                if not wav or not Path(wav).is_file():
                    raise FileNotFoundError(wav or "empty")
                text = firered.transcribe(Path(wav)) or ""
                record["text"] = text
                if nonempty(text):
                    pred[row_id] = text
            except Exception as exc:
                record["status"] = "error"
                record["error"] = str(exc)
            record["seconds"] = round(time.perf_counter() - started, 3)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"hard29 {index}/{len(targets)} {row_id} {record['status']} {record.get('text', '')[:40]}", flush=True)
    metrics = eval_pred(g3, pred)
    switched = sum(1 for row_id in targets if pred[row_id] != base[row_id])
    body = {
        "name": "gated_u1_hard29_track_firered",
        "n": len(targets),
        "switched": switched,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "decision": decide(metrics),
        **metrics,
    }
    pred_path = OUT / "gated_u1_hard29_track_firered_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as handle:
        for row_id in sorted(pred):
            handle.write(json.dumps({"row_id": row_id, "prediction_text": pred[row_id]}, ensure_ascii=False) + "\n")
    (OUT / "gated_u1_hard29_track_firered_EVAL.json").write_text(
        json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(body, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
