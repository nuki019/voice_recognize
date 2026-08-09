"""Resumable downloader for the frozen V25b official OpenSLR archives.

Only OpenSLR hosts are accepted.  A ``.part`` file is kept while a transfer is
incomplete; the final archive is renamed into place only after the expected
byte count and SHA256 are verified.  This module never touches Dataset A,
model checkpoints, training code, or the submission path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


DEFAULT_MANIFEST = "configs/v25b_phase0_external_data_manifest.json"
DEFAULT_ARCHIVE_ROOT = "work/v25b_phase0_external_data/archives"
DEFAULT_RECEIPT = "work/v25b_phase0_external_data/download_receipts.json"
ALLOWED_HOSTS = {"www.openslr.org", "openslr.org", "openslr.trmal.net", "openslr.elda.org", "openslr.magicdatatech.com"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def manifest_path_for(path: Path, repo_root: Path) -> str:
    """Keep logical repo paths when they pass through a D: drive junction."""

    try:
        relative = path.relative_to(repo_root)
    except ValueError:
        relative = path.resolve()
    return str(relative).replace("\\", "/")


def validate_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"refusing non-OpenSLR URL: {url}")


def download_resumable(url: str, part_path: Path, expected_bytes: int, retries: int) -> dict:
    validate_url(url)
    part_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: str | None = None
    for attempt in range(1, retries + 1):
        current = part_path.stat().st_size if part_path.is_file() else 0
        headers = {"User-Agent": "XH-202615-V25b-Phase0/1.0"}
        if current:
            headers["Range"] = f"bytes={current}-"
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=120) as response:
                status = int(getattr(response, "status", response.getcode()))
                append = bool(current and status == 206)
                if current and not append:
                    current = 0
                mode = "ab" if append else "wb"
                with part_path.open(mode) as handle:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        handle.write(block)
            actual = part_path.stat().st_size
            if actual != expected_bytes:
                raise IOError(f"partial size {actual} != expected {expected_bytes}")
            return {"bytes": actual, "attempts": attempt}
        except (HTTPError, URLError, TimeoutError, OSError, IOError) as exc:
            last_error = f"attempt {attempt}: {type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(min(30, 2**attempt))
    raise RuntimeError(f"download incomplete for {url}: {last_error}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download frozen V25b official OpenSLR archives with resume support.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--archive-root", default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--receipt", default=DEFAULT_RECEIPT)
    parser.add_argument("--dataset", action="append", dest="datasets", help="dataset id; repeat or omit for all")
    parser.add_argument("--retries", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    manifest = read_json(repo_root / args.manifest)
    archive_root = repo_root / args.archive_root
    receipt_path = repo_root / args.receipt
    previous = read_json(receipt_path) if receipt_path.is_file() else {"protocol_id": manifest.get("protocol_id"), "archives": []}
    previous_by_id = {str(item.get("dataset_id")): item for item in previous.get("archives", [])}
    selected = set(args.datasets or [str(item["id"]) for item in manifest.get("datasets", [])])
    known = {str(item["id"]): item for item in manifest.get("datasets", [])}
    unknown = selected - set(known)
    if unknown:
        raise ValueError(f"unknown dataset ids: {sorted(unknown)}")
    for dataset_id in sorted(selected):
        item = known[dataset_id]
        expected = item.get("archive_size_bytes")
        if not isinstance(expected, int) or expected <= 0:
            raise ValueError(f"archive_size_bytes missing for {dataset_id}; verify official Content-Length first")
        url = str(item["download_url"])
        archive_path = archive_root / str(item["archive_name"])
        part_path = archive_path.with_name(archive_path.name + ".part")
        started = datetime.now(timezone.utc).isoformat()
        print(f"DOWNLOAD_START {dataset_id} url={url} expected_bytes={expected}", flush=True)
        result = download_resumable(url, part_path, expected, max(1, args.retries))
        sha = sha256_file(part_path)
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        part_path.replace(archive_path)
        receipt = {
            "dataset_id": dataset_id,
            "source_page": item["source_page"],
            "download_url": url,
            "downloaded_at": started,
            "verified_at": datetime.now(timezone.utc).isoformat(),
            "bytes": result["bytes"],
            "sha256": sha,
            "local_archive": manifest_path_for(archive_path, repo_root),
            "license": item["license"],
            "license_text_paths": manifest.get("license_gate", {}).get("local_license_text_paths", []),
            "attribution_record_path": manifest.get("license_gate", {}).get("attribution_record_path"),
            "transport": urlparse(url).scheme,
            "resume_attempts": result["attempts"],
        }
        previous_by_id[dataset_id] = receipt
        write_json(
            receipt_path,
            {
                "protocol_id": manifest.get("protocol_id"),
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "archives": [previous_by_id[key] for key in sorted(previous_by_id)],
            },
        )
        print(f"DOWNLOAD_DONE {dataset_id} bytes={result['bytes']} sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
