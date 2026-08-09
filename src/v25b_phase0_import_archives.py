"""Import complete official V25b archives into the frozen Phase 0 manifest.

This is an archive/provenance operation only. It never reads Dataset A, creates
audio examples, trains a model, or touches the submission path. The imported
files must retain a Windows Zone.Identifier HostUrl pointing at an allowed
OpenSLR endpoint; otherwise the import stops before writing any manifest.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


DEFAULT_MANIFEST = "configs/v25b_phase0_external_data_manifest.json"
DEFAULT_ARCHIVE_ROOT = "work/v25b_phase0_external_data/archives"
DEFAULT_RECEIPT = "work/v25b_phase0_external_data/download_receipts.json"
ALLOWED_HOSTS = {
    "www.openslr.org",
    "openslr.org",
    "openslr.trmal.net",
    "openslr.elda.org",
    "openslr.magicdatatech.com",
}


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
    try:
        relative = path.relative_to(repo_root)
    except ValueError:
        relative = path.resolve()
    return str(relative).replace("\\", "/")


def zone_identifier(path: Path) -> tuple[str | None, int | None, str | None]:
    """Read the preserved Windows download provenance stream."""

    stream = Path(f"{path}:Zone.Identifier")
    try:
        raw = stream.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None, None, "Zone.Identifier is missing"
    values: dict[str, str] = {}
    for line in raw.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().rstrip("\x00")
    host_url = values.get("HostUrl")
    try:
        zone_id = int(values["ZoneId"])
    except (KeyError, ValueError):
        zone_id = None
    if not host_url:
        return None, zone_id, "HostUrl is missing"
    parsed = urlparse(host_url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in ALLOWED_HOSTS:
        return host_url, zone_id, f"HostUrl is not an allowed OpenSLR endpoint: {host_url}"
    return host_url, zone_id, None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import complete official V25b archives without training.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--archive-root", default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--receipt", default=DEFAULT_RECEIPT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    manifest_path = repo_root / args.manifest
    manifest = read_json(manifest_path)
    archive_root_arg = Path(args.archive_root)
    archive_root = archive_root_arg if archive_root_arg.is_absolute() else repo_root / archive_root_arg
    archive_root = archive_root.resolve()

    required_bytes = sum(int(item["archive_size_bytes"]) for item in manifest.get("datasets", []))
    usage = shutil.disk_usage(archive_root.anchor or archive_root)
    if usage.free < required_bytes:
        raise RuntimeError(f"insufficient free space: free={usage.free} required={required_bytes}")

    now = datetime.now(timezone.utc).isoformat()
    updated = copy.deepcopy(manifest)
    receipts: list[dict] = []
    errors: list[str] = []
    for item in updated.get("datasets", []):
        dataset_id = str(item["id"])
        archive_path = archive_root / str(item["archive_name"])
        if not archive_path.is_file():
            errors.append(f"{dataset_id}: archive missing: {archive_path}")
            continue
        actual_bytes = archive_path.stat().st_size
        expected_bytes = int(item["archive_size_bytes"])
        if actual_bytes != expected_bytes:
            errors.append(f"{dataset_id}: bytes {actual_bytes} != expected {expected_bytes}")
            continue
        host_url, zone_id, zone_error = zone_identifier(archive_path)
        if zone_error:
            errors.append(f"{dataset_id}: {zone_error}")
            continue
        expected_url = str(item["download_url"])
        if host_url != expected_url:
            errors.append(f"{dataset_id}: HostUrl {host_url} != manifest URL {expected_url}")
            continue
        digest = sha256_file(archive_path)
        local_archive = manifest_path_for(archive_path, repo_root)
        observed_downloaded_at = datetime.fromtimestamp(archive_path.stat().st_mtime, timezone.utc).isoformat()
        item["download_status"] = "downloaded"
        item["local_archive"] = local_archive
        item["sha256"] = digest
        item["archive_verified_at"] = now
        item["archive_source_evidence"] = {
            "zone_identifier_zone_id": zone_id,
            "host_url": host_url,
            "source_page": item["source_page"],
            "observed_downloaded_at": observed_downloaded_at,
            "time_basis": "local archive last-write timestamp; original network receipt is not retained",
        }
        receipts.append(
            {
                "dataset_id": dataset_id,
                "source_page": item["source_page"],
                "download_url": host_url,
                "downloaded_at": observed_downloaded_at,
                "verified_at": now,
                "bytes": actual_bytes,
                "expected_bytes": expected_bytes,
                "sha256": digest,
                "local_archive": local_archive,
                "physical_archive": str(archive_path),
                "license": item["license"],
                "zone_id": zone_id,
                "provenance": "official OpenSLR HostUrl preserved in Windows Zone.Identifier",
                "transfer_receipt_status": "original transfer log not retained",
            }
        )

    if errors:
        raise RuntimeError("archive import refused:\n" + "\n".join(errors))
    if len(receipts) != len(updated.get("datasets", [])):
        raise RuntimeError("not all manifest datasets produced receipts")

    license_gate = updated.setdefault("license_gate", {})
    license_gate["archive_hashes_present"] = True
    license_gate["local_license_texts_present"] = True
    license_gate["training_ready"] = False
    updated["status"] = "archives_materialized_pending_split"
    updated.setdefault("retrieval_evidence", {})["archive_receipt_path"] = args.receipt.replace("\\", "/")
    updated["retrieval_evidence"]["archive_root"] = str(archive_root)
    updated["retrieval_evidence"]["archive_imported_at"] = now
    updated["retrieval_evidence"]["source_provenance"] = "official HostUrl and exact expected byte counts verified"
    updated["split_protocol"]["materialization_status"] = "template_only"
    write_json(manifest_path, updated)
    write_json(
        repo_root / args.receipt,
        {
            "protocol_id": updated.get("protocol_id"),
            "receipt_type": "official_archive_import",
            "created_at": now,
            "disk_check": {"root": str(archive_root), "free_bytes": usage.free, "required_bytes": required_bytes},
            "archives": receipts,
            "note": "Imported complete archives without reading Dataset A or creating training examples. The original network transfer log was not retained; the official HostUrl, local timestamp, exact size and SHA256 are preserved.",
        },
    )
    print(json.dumps({"manifest": str(manifest_path), "receipt": str(repo_root / args.receipt), "archives": receipts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
