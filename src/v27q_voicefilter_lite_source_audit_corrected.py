"""Corrected V27q source gate entry point.

The first V27q receipt is retained as an immutable parser-error record: its
interface detector required ``speaker_embedding`` to appear in speaker.py,
although the pinned repository correctly passes that tensor from speaker.py
to model.py.  This wrapper runs the corrected source gate into a new artifact
namespace and never overwrites the first receipt.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import v27q_voicefilter_lite_source_audit as audit


audit.OUTPUT_ROOT = Path(r"D:\XH-202615_V27q_voicefilter_lite_source_gate_corrected_v2")
audit.RECEIPT = audit.ROOT / "outputs" / "v27_campaign" / "v27q_voicefilter_lite_source_gate_receipt_corrected_v2.json"
audit.REPORT = audit.ROOT / "docs" / "v27q_voicefilter_lite_source_gate_report_2026-08-12_corrected_v2.md"


if __name__ == "__main__":
    audit.main()
