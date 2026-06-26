from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_submission(results: list[dict[str, Any]], final_cer: float | None, duration: float, output: str | Path) -> None:
    payload = {
        "result": {
            "results": results,
            "final_cer": "" if final_cer is None else f"{final_cer:.6f}",
            "duration": f"{duration:.6f}",
        }
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
