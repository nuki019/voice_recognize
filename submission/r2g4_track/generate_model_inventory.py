#!/usr/bin/env python3
"""Generate the deterministic, append-only inventory for staged model files."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path


EXCLUDED_NAMES = {"model_inventory.generated.json", "model_manifest.json", ".DS_Store"}
EXCLUDED_PARTS = {".git", "__pycache__"}
DIRECTORIES = [
    "clearvoice_runtime",
    "campp",
    "eres2netv2",
    "sensevoice",
    "paraformer",
    "firered_code",
    "firered_model",
]


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def build_inventory(root: Path) -> dict[str, object]:
    root = root.expanduser().resolve()
    files: list[dict[str, object]] = []
    for path in sorted(root.rglob("*"), key=lambda value: value.relative_to(root).as_posix()):
        if not path.is_file() or path.name in EXCLUDED_NAMES:
            continue
        if any(part in EXCLUDED_PARTS for part in path.relative_to(root).parts):
            continue
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": file_digest(path),
            }
        )
    return {
        "schema_version": 1,
        "source": "local audited model caches; no network download",
        "directories": DIRECTORIES,
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(int(item["bytes"]) for item in files),
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {Path(argv[0]).name} MODEL_ROOT", file=sys.stderr)
        return 2
    root = Path(argv[1])
    if not root.is_dir():
        print(f"model root is not a directory: {root}", file=sys.stderr)
        return 2
    target = root / "model_inventory.generated.json"
    inventory = build_inventory(root)
    payload = json.dumps(inventory, ensure_ascii=False, indent=2) + "\n"
    temporary = target.with_name(f".{target.name}.{os.getpid()}.partial")
    try:
        with temporary.open("wb") as handle:
            handle.write(payload.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(json.dumps({"path": str(target), "file_count": inventory["file_count"], "total_bytes": inventory["total_bytes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
