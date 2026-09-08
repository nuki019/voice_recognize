#!/usr/bin/env bash
set -euo pipefail
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
required=(README.md demo_run_test.sh demo.sh run_test.py runtime/r2g4_runtime.py generate_model_inventory.py config/submission_r2g4.json model/model_manifest.json model/model_inventory.generated.json compatibility/r2g3_selection_receipt.json compatibility/r2g3_online_shadow_status.json compatibility/r2g3_gpu_smoke_receipt.json compatibility/package_verification_receipt.json 'doc/参赛方案说明.pdf' 'doc/参赛报名表.pdf' Dockerfile requirements-lock.txt)
for name in "${required[@]}"; do [[ -f "$ROOT/$name" ]] || { echo "missing package file: $name" >&2; exit 2; }; done
for name in clearvoice_runtime campp eres2netv2 sensevoice paraformer firered_code firered_model; do
  [[ -d "$ROOT/model/$name" ]] || { echo "missing staged model directory: $name" >&2; exit 2; }
done
if find "$ROOT/model" -type d -name .git -print -quit | grep -q .; then
  echo "model staging contains excluded .git metadata" >&2
  exit 2
fi
if find "$ROOT/model" -type d -name __pycache__ -print -quit | grep -q .; then
  echo "model staging contains excluded __pycache__ metadata" >&2
  exit 2
fi
python3 - "$ROOT/model" "$ROOT/model/model_inventory.generated.json" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
payload = json.loads(open(sys.argv[2], encoding="utf-8-sig").read())
if int(payload.get("file_count", 0)) <= 0 or int(payload.get("total_bytes", 0)) <= 0:
    raise SystemExit("model inventory is empty")
entries = payload.get("files", [])
if len(entries) != int(payload["file_count"]):
    raise SystemExit("model inventory file count drift")
total = 0
for item in entries:
    relative = str(item.get("path", ""))
    path = root / pathlib.PurePosixPath(relative)
    if not path.is_file():
        raise SystemExit(f"missing inventory file: {relative}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest().upper() != str(item.get("sha256", "")).upper():
        raise SystemExit(f"model SHA256 mismatch: {relative}")
    total += path.stat().st_size
if total != int(payload["total_bytes"]):
    raise SystemExit("model inventory byte total drift")
for item in payload.get("files", []):
    path = str(item.get("path", "")).replace("\\", "/")
    if "/.git/" in f"/{path}/" or "/__pycache__/" in f"/{path}/" or path.endswith("/model_manifest.json") or path.endswith("/model_inventory.generated.json"):
        raise SystemExit(f"model inventory contains excluded cache metadata: {path}")
PY
python3 - "$ROOT" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
for name in ("run_test.py", "runtime/r2g4_runtime.py", "config/submission_r2g4.json", "Dockerfile"):
    text = (root / name).read_text(encoding="utf-8")
    for token in ("commands_from_dev.txt",):
        if token in text:
            raise SystemExit(f"forbidden token {token!r} in {name}")
PY
python3 -m py_compile "$ROOT/run_test.py" "$ROOT/runtime/r2g4_runtime.py"
bash -n "$ROOT/demo_run_test.sh" "$ROOT/build_image.sh" "$ROOT/verify_package.sh"
(cd "$ROOT" && bash demo_run_test.sh --smoke)
echo "package verification passed"
