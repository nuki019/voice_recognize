from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


EXTRA_TERMS = [
    "空调",
    "灯光",
    "窗帘",
    "屏幕",
    "显示屏",
    "风速",
    "风量",
    "温度",
    "亮度",
    "防直吹",
    "无风感",
    "左右摆风",
    "上下摆风",
    "智清洁",
    "智控温",
    "节能模式",
    "睡眠模式",
    "ECO",
    "打开",
    "关闭",
    "开启",
    "关掉",
    "调高",
    "调低",
    "加大",
    "小一点",
    "大一点",
    "百分之",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a simple command-domain hotword file from labels.")
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--output", default="configs/hotwords.txt")
    parser.add_argument("--min-count", type=int, default=2)
    return parser.parse_args()


def split_label(text: str) -> list[str]:
    chunks = re.split(r"[，。！？、,.!?;；:：\s]+", text)
    terms = []
    for chunk in chunks:
        chunk = chunk.strip()
        if len(chunk) >= 2:
            terms.append(chunk)
    return terms


def main() -> None:
    args = parse_args()
    counter: Counter[str] = Counter()
    for line in Path(args.jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        label = json.loads(line).get("识别文本")
        if not label:
            continue
        for term in split_label(label):
            counter[term] += 1
    terms = set(EXTRA_TERMS)
    terms.update(term for term, count in counter.items() if count >= args.min_count)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(sorted(terms)) + "\n", encoding="utf-8")
    print(f"wrote {len(terms)} hotwords: {output}")


if __name__ == "__main__":
    main()
