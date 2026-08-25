from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest import mock

from src import v48_v56_pragmatics_r3 as r3
from src import v48_v56_r3_autorun as autorun


def _valid_raw(text: str = "打开灯") -> str:
    return json.dumps(
        {
            "speech_act": "command",
            "response_obligation": "execute",
            "grounded_request": text,
            "decision": "keep",
        },
        ensure_ascii=False,
    )


def test_adapter_derives_valid_from_frozen_parse_status() -> None:
    parsed = r3.parse_pragmatic_output(_valid_raw(), "打开灯")
    assert parsed["parse_status"] == "valid"
    assert parsed["valid"] is True


def test_adapter_keeps_fail_open_invalid() -> None:
    parsed = r3.parse_pragmatic_output("not json", "打开灯")
    assert parsed["decision"] == "keep"
    assert parsed["parse_status"] == "invalid_fail_open"
    assert parsed["valid"] is False


def test_r3_config_is_isolated_and_preserves_shared_inputs() -> None:
    cfg = r3.config()
    parent_cfg = r3.parent.read_json(r3.parent.resolve(r3.addendum()["parent_successor"]["protocol"]))
    assert cfg["output"]["root"].endswith("successor_v48_v56_r3")
    assert cfg["output"]["external_root"] == parent_cfg["output"]["external_root"]
    assert cfg["output"]["a_acoustic_root"] == parent_cfg["output"]["a_acoustic_root"]


def test_r3_autorun_preserves_single_join_order() -> None:
    specs = autorun.stages()
    names = [str(row["name"]) for row in specs]
    assert names[:4] == ["r3_audit", "r3_synthetic_smoke", "r3_freeze", "r3_pragmatics_all"]
    assert names.index("r3_benchmark_fresh_test") < names.index("r3_seal_external")
    assert names.index("r3_seal_external") < names.index("r3_evaluate_external")
    assert names.index("r3_benchmark_a") < names.index("r3_seal_a")
    assert names[-1] == "r3_evaluate_a"


def test_activate_redirects_parent_boundaries() -> None:
    names = (
        "CONFIG_PATH",
        "RUNNER_PATH",
        "TEST_PATH",
        "V56_WORKER_PATH",
        "config",
        "parse_pragmatic_output",
        "run_pragmatic_cache",
    )
    originals = {name: getattr(r3.parent, name) for name in names}
    try:
        r3.activate()
        assert r3.parent.CONFIG_PATH == r3.CONFIG_PATH
        assert r3.parent.RUNNER_PATH == r3.RUNNER_PATH
        assert r3.parent.TEST_PATH == r3.TEST_PATH
        assert r3.parent.parse_pragmatic_output is r3.parse_pragmatic_output
    finally:
        for name, value in originals.items():
            setattr(r3.parent, name, value)


def test_pragmatic_cache_records_valid_rows() -> None:
    with tempfile.TemporaryDirectory() as name:
        tmp_path = Path(name)
        cfg = r3.config()
        cfg["output"]["root"] = str(tmp_path)
        no_go = tmp_path / "PARENT_PRAGMATICS_AND_MODELS_NO_GO_RECEIPT.json"
        no_go.write_text("{}\n", encoding="utf-8")
        with (
            mock.patch.object(r3.parent, "_all_online_texts", lambda _cfg, _splits: {"A": "打开灯"}),
            mock.patch.object(r3.parent, "load_qwen", lambda _cfg: (object(), object(), FakeTorch())),
            mock.patch.object(r3.r1, "generate_pragmatic_batch", lambda *_args, **_kwargs: [_valid_raw()]),
            mock.patch.object(r3.parent, "master_config", lambda: {}),
            mock.patch.object(r3.parent, "master_protected_hashes", lambda _cfg: {}),
            mock.patch.object(r3.parent, "git_state", lambda: {}),
        ):
            receipt = r3.run_pragmatic_cache(cfg, ("dev", "fresh_test", "a"))
        assert receipt["texts"] == 1
        assert receipt["valid"] == 1
        assert receipt["status"] == "R3_PRAGMATIC_DECISIONS_SEALED_BEFORE_ROLE_OR_A_LABEL_JOIN"


class FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def manual_seed_all(_seed: int) -> None:
        return None

    @staticmethod
    def reset_peak_memory_stats() -> None:
        return None

    @staticmethod
    def synchronize() -> None:
        return None

    @staticmethod
    def max_memory_allocated() -> int:
        return 0

    @staticmethod
    def max_memory_reserved() -> int:
        return 0

    @staticmethod
    def empty_cache() -> None:
        return None


class FakeTorch:
    cuda = FakeCuda()

    @staticmethod
    def manual_seed(_seed: int) -> None:
        return None
