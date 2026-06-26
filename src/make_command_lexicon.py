from __future__ import annotations

import argparse
from pathlib import Path

from .data import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a unique command lexicon from labeled jsonl.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output", default="configs/commands_from_dev.txt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = read_jsonl(args.input_jsonl, args.data_root)
    labels = sorted({sample.label.strip() for sample in samples if sample.label and sample.label.strip()})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(labels) + "\n", encoding="utf-8")
    print(f"wrote: {output} ({len(labels)} commands)")


if __name__ == "__main__":
    main()
