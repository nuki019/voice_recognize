"""Multi-connection resume download for a single file (Range requests)."""

from __future__ import annotations

import argparse
import os
import threading
import time
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 voice-recognize-downloader"


def _size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        length = resp.headers.get("Content-Length")
        if not length:
            raise RuntimeError("no Content-Length")
        return int(length)


def _get(url: str, start: int, end: int, dest: Path, lock: threading.Lock, progress: list[int]) -> None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("r+b") as handle:
        handle.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            chunk = resp.read(min(1024 * 1024, remaining))
            if not chunk:
                raise RuntimeError(f"short read at {start}")
            handle.write(chunk)
            remaining -= len(chunk)
            with lock:
                progress[0] += len(chunk)


def download(url: str, dest: Path, parts: int = 8) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    total = _size(url)
    print(f"size={total} dest={dest} parts={parts}", flush=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists() and tmp.stat().st_size != total:
        tmp.unlink()
    if not tmp.exists():
        with tmp.open("wb") as handle:
            handle.truncate(total)
    span = total // parts
    lock = threading.Lock()
    progress = [0]
    started = time.perf_counter()
    threads: list[threading.Thread] = []
    for index in range(parts):
        start = index * span
        end = total - 1 if index == parts - 1 else (index + 1) * span - 1
        thread = threading.Thread(target=_get, args=(url, start, end, tmp, lock, progress), daemon=True)
        threads.append(thread)
        thread.start()

    def report() -> None:
        while any(thread.is_alive() for thread in threads):
            time.sleep(2)
            done = progress[0]
            elapsed = max(time.perf_counter() - started, 1e-6)
            speed = done / elapsed
            pct = 100.0 * done / total
            print(f"{pct:5.1f}% {done}/{total} {speed/1e6:.2f} MB/s", flush=True)

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    for thread in threads:
        thread.join()
    os.replace(tmp, dest)
    print(f"done {dest} bytes={dest.stat().st_size} elapsed={time.perf_counter()-started:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--dest", required=True)
    parser.add_argument("--parts", type=int, default=8)
    args = parser.parse_args()
    download(args.url, Path(args.dest), parts=args.parts)


if __name__ == "__main__":
    main()
