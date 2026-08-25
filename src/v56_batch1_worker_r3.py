"""R3 entry point for the frozen V56 batch-size-one worker implementation."""
from __future__ import annotations

from pathlib import Path

from . import v48_v56_pragmatics_r3 as r3
from . import v56_batch1_worker as worker


def main() -> None:
    r3.activate()
    # The worker receipt must bind the executable entry point used by R3.
    worker.__file__ = str(Path(__file__).resolve())
    worker.main()


if __name__ == "__main__":
    main()
