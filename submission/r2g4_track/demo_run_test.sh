#!/usr/bin/env bash
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

run_smoke() {
    local tmp_dir
    tmp_dir="${TMPDIR:-/tmp}/r2g4_track_demo.$$.${RANDOM}"
    mkdir -p "$tmp_dir/data"
    # Expand the path while the local variable is still alive; the EXIT trap
    # may run after this function has returned.
    trap "rm -rf -- '$tmp_dir'" EXIT
    cat > "$tmp_dir/input.jsonl" <<'JSONL'
{"id":101,"wake_audio":"wake_a.wav","wake_text":"hello","command_audio":"command_a.wav"}
{"id":"case-b","唤醒音频":"wake_b.wav","唤醒文本":"你好","识别音频":"command_b.wav"}
JSONL
    "$PYTHON_BIN" "$ROOT/run_test.py" \
        --input-jsonl "$tmp_dir/input.jsonl" \
        --data-root "$tmp_dir/data" \
        --output "$tmp_dir/submission.json" \
        --runtime-report "$tmp_dir/runtime.json" \
        --backend stub \
        --backend-config '{"echo_wake_text":true}'
    "$PYTHON_BIN" - "$tmp_dir/submission.json" "$tmp_dir/runtime.json" <<'PY'
import json
import sys

submission = json.load(open(sys.argv[1], encoding="utf-8"))
runtime = json.load(open(sys.argv[2], encoding="utf-8"))
rows = submission["result"]["results"]
assert [row["id"] for row in rows] == [101, "case-b"]
assert submission["result"]["final_cer"] == ""
assert runtime["status"] == "COMPLETE"
print(json.dumps({"ok": True, "rows": len(rows), "ids_preserved": True}, ensure_ascii=False))
PY
}

if [[ "${1:-}" == "--smoke" ]]; then
    shift
    run_smoke "$@"
    exit 0
fi

# These names intentionally match the organizer's demo.sh contract.  Set them
# on the evaluation machine; no model or test data is downloaded here.
CONFIG="${CONFIG:-}"
# 公告样例的音频值包含 ``test/`` 前缀，因此默认根目录是 workspace；
# 评测方若提供的是 test 目录内相对路径，可显式覆盖 DATA_ROOT。
DATA_ROOT="${DATA_ROOT:-/workspace}"
TEST_JSON="${TEST_JSON:-/workspace/test/test.jsonl}"
MODEL_PATH="${MODEL_PATH:-/workspace/model}"
DEVICE="${DEVICE:-auto}"
OUTPUT="${OUTPUT:-/workspace/result.json}"
RUNTIME_REPORT="${RUNTIME_REPORT:-}"
PROFILE="${PROFILE:-0}"

extra_args=()
for arg in "$@"; do
    case "$arg" in
        --profile) PROFILE=1 ;;
        --smoke) run_smoke ; exit 0 ;;
        *) extra_args+=("$arg") ;;
    esac
done

cmd=("$PYTHON_BIN" "$ROOT/run_test.py"
     --data-root "$DATA_ROOT"
     --test-json "$TEST_JSON"
     --model-path "$MODEL_PATH"
     --device "$DEVICE"
     --output "$OUTPUT")
if [[ -n "$CONFIG" ]]; then
    cmd+=(--config "$CONFIG")
fi
if [[ -n "$RUNTIME_REPORT" ]]; then
    cmd+=(--runtime-report "$RUNTIME_REPORT")
fi
if [[ "$PROFILE" == "1" ]]; then
    cmd+=(--profile)
fi
cmd+=("${extra_args[@]}")

echo "[demo] 执行: ${cmd[*]}"
exec "${cmd[@]}"
