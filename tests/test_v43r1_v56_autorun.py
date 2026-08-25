from __future__ import annotations

import tempfile
from pathlib import Path

from src import v43r1_v56_autorun as subject


def test_stage_order_ends_with_single_a_evaluation() -> None:
    names = [stage["name"] for stage in subject.stages()]
    assert names[:5] == ["r1_audit", "r1_synthetic_smoke", "r1_freeze", "r1_run", "r1_verify"]
    assert names[-5:] == ["evaluate_external", "benchmark_a", "seal_a", "verify_all", "evaluate_a"]
    assert names.index("benchmark_fresh_test") < names.index("seal_external")
    assert names.index("benchmark_a") < names.index("seal_a")


def test_progress_parser_reads_done_total() -> None:
    match = subject.PROGRESS_RE.search("V48-V56 A command separation 12288/14228")
    assert match is not None
    assert (int(match.group("done")), int(match.group("total"))) == (12288, 14228)


def test_controller_success_is_atomic_and_resumable() -> None:
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        originals = {
            "CONTROL_ROOT": subject.CONTROL_ROOT,
            "STATE_PATH": subject.STATE_PATH,
            "LOCK_PATH": subject.LOCK_PATH,
            "stages": subject.stages,
            "_run_stage": subject._run_stage,
        }
        try:
            subject.CONTROL_ROOT = root
            subject.STATE_PATH = root / "campaign_state.json"
            subject.LOCK_PATH = root / "ACTIVE_WRITER.lock"
            receipt_a = root / "a.json"
            receipt_b = root / "b.json"
            specs = [
                {"name": "a", "command": ["a"], "receipt": receipt_a},
                {"name": "b", "command": ["b"], "receipt": receipt_b},
            ]
            subject.stages = lambda: specs

            def fake_run(spec, state):
                subject._atomic_json(Path(spec["receipt"]), {"status": "ok"})
                state.update({"stage": spec["name"], "total": 1, "done": 1})
                return 0

            subject._run_stage = fake_run
            first = subject.run_controller()
            second = subject.run_controller()
            assert first["status"] == "COMPLETE"
            assert second["completed_stages"] == ["a", "b"]
            assert not subject.LOCK_PATH.exists()
        finally:
            for key, value in originals.items():
                setattr(subject, key, value)


def test_controller_stops_without_skipping_failed_stage() -> None:
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        originals = {
            "CONTROL_ROOT": subject.CONTROL_ROOT,
            "STATE_PATH": subject.STATE_PATH,
            "LOCK_PATH": subject.LOCK_PATH,
            "stages": subject.stages,
            "_run_stage": subject._run_stage,
        }
        try:
            subject.CONTROL_ROOT = root
            subject.STATE_PATH = root / "campaign_state.json"
            subject.LOCK_PATH = root / "ACTIVE_WRITER.lock"
            specs = [
                {"name": "fails", "command": ["fails"], "receipt": root / "never.json"},
                {"name": "must_not_run", "command": ["later"], "receipt": None},
            ]
            subject.stages = lambda: specs
            calls = []

            def fake_run(spec, _state):
                calls.append(spec["name"])
                return 9

            subject._run_stage = fake_run
            state = subject.run_controller()
            assert state["status"] == "STOPPED_NO_GO"
            assert state["stage"] == "fails"
            assert calls == ["fails"]
            assert Path(state["latest_receipt"]).is_file()
        finally:
            for key, value in originals.items():
                setattr(subject, key, value)


def main() -> None:
    tests = [value for key, value in sorted(globals().items()) if key.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"PASS {len(tests)} tests")


if __name__ == "__main__":
    main()
