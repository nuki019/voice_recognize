from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import v56_batch1_worker as subject


def _cfg() -> dict:
    return subject.campaign.config()


def _raw(row_id: str, text: str = "打开灯") -> dict:
    return {
        "row_id": row_id,
        "firered_raw": text,
        "sensevoice_raw": text,
        "paraformer_raw": text,
        "source_status": {},
    }


def _weights(cfg: dict) -> dict[str, float]:
    return {name: 1.0 for name in cfg["family_vote"]["priority"]}


def test_v56b_valid_raw_reject_skips_every_full_path_operation() -> None:
    cfg = _cfg()
    identifiers = ["reject", "keep", "invalid"]
    pragmatics = [
        {"row_id": "reject", "valid": True, "decision": "reject", "response_obligation": "none"},
        {"row_id": "keep", "valid": True, "decision": "keep", "response_obligation": "execute"},
        {"row_id": "invalid", "valid": False, "decision": "reject", "response_obligation": "none"},
    ]
    plan = subject._plan_rows(
        cfg,
        "V56b_skip_track_asr_after_reject",
        identifiers,
        [_raw(row_id) for row_id in identifiers],
        _weights(cfg),
        pragmatics,
        None,
    )
    assert [row["needs_full"] for row in plan] == [True, True, True]
    assert [row["forced_reject_after_raw_pragmatics"] for row in plan] == [True, False, False]
    assert plan[0]["reason"] == "raw_pragmatic_reject_skip_track_asr"


def test_v56c_stable_extremes_skip_separator_but_gray_zone_does_not() -> None:
    cfg = _cfg()
    identifiers = ["low", "high", "gray"]
    raw = [_raw(row_id) for row_id in identifiers]
    eres = [{"row_id": row_id, "score": value} for row_id, value in zip(identifiers, [0.05, 0.95, 0.50], strict=True)]
    campp = [{"row_id": row_id, "score": value} for row_id, value in zip(identifiers, [0.04, 0.96, 0.55], strict=True)]
    plan = subject._plan_rows(
        cfg,
        "V56c_skip_separation_when_stable",
        identifiers,
        raw,
        _weights(cfg),
        None,
        (eres, campp),
    )
    assert [row["needs_full"] for row in plan] == [False, False, True]
    assert plan[0]["fast_output"] == ""
    assert plan[1]["fast_output"] == "打开灯"


def test_v56a_and_v56d_begin_on_full_live_path() -> None:
    cfg = _cfg()
    for candidate in ("V56a_skip_equal_qwen", "V56d_conflict_only_expensive_path"):
        plan = subject._plan_rows(cfg, candidate, ["r0"], [_raw("r0")], _weights(cfg), None, None)
        assert plan == [{"row_id": "r0", "needs_full": True, "fast_output": "", "reason": "full_path"}]


def test_jsonable_removes_numpy_scalars_and_arrays() -> None:
    value = subject._jsonable({"x": np.asarray([1, 2]), "y": np.float32(0.5), "z": (np.int64(3),)})
    assert value == {"x": [1, 2], "y": 0.5, "z": [3]}


def test_batch1_cli_rejects_non_registered_candidate() -> None:
    try:
        subject.parse_args(["--split", "a", "--candidate", "V56x", "--output", "x"])
    except SystemExit as error:
        assert error.code != 0
    else:
        raise AssertionError("unregistered V56 candidate must be rejected")


def test_runtime_stats_resume_preserves_calls_and_latency() -> None:
    with tempfile.TemporaryDirectory() as name:
        path = Path(name) / "runtime.json"
        first = subject.RuntimeStats(path)
        with first.row_call("r0", "separator"):
            pass
        second = subject.RuntimeStats(path)
        assert second.calls["separator"] == 1
        assert "r0" in second.row_latency_ms


def test_runtime_stats_turns_overlong_operation_into_timeout() -> None:
    stats = subject.RuntimeStats(timeout_seconds=0.0)
    try:
        with stats.row_call("r0", "slow_operation"):
            pass
    except TimeoutError:
        pass
    else:
        raise AssertionError("overlong row operation must raise TimeoutError for row fallback")


def test_row_failure_uses_previous_fixed_output_without_misalignment() -> None:
    cfg = _cfg()
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        stats = subject.RuntimeStats(root / "runtime.json")
        predictions, traces = subject._finish_outputs(
            cfg,
            root,
            "V56a_skip_equal_qwen",
            "V55a_acoustic_only",
            ["r0"],
            [{"row_id": "r0", "needs_full": True, "fast_output": "", "reason": "full_path"}],
            {"r0": {"row_id": "r0", "status": "row_fallback:TimeoutError"}},
            {},
            _weights(cfg),
            {},
            {"r0": "固定回退"},
            stats,
        )
        assert predictions == [{"row_id": "r0", "content": "固定回退"}]
        assert traces[0]["fallback"] is True
        assert traces[0]["row_id"] == "r0"


def main() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"PASS {len(tests)} tests")


if __name__ == "__main__":
    main()
