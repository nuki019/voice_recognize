"""Corrected V27r source-gate entry point.

The first V27r receipt is retained as an immutable parser-error record.  The
original detector looked for ``kw_label`` in the KCE model only, while the
pinned data path carries it in ``dataset.py``.  This wrapper runs the corrected
detector into a new artifact namespace and never overwrites the first receipt.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import v27r_dae_tse_source_audit as audit


audit.OUTPUT_ROOT = Path(r"D:\XH-202615_V27r_dae_tse_source_gate_corrected_v2")
audit.RECEIPT = audit.ROOT / "outputs" / "v27_campaign" / "v27r_dae_tse_source_gate_receipt_corrected_v2.json"
audit.REPORT = audit.ROOT / "docs" / "v27r_dae_tse_source_gate_report_2026-08-12_corrected_v2.md"


if __name__ == "__main__":
    audit.main()
