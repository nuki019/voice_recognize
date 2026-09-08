from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import pytest

import src.a_tuning_campaign as campaign
import src.a_tuning_batch1_measure as batch1_measure

from src.a_tuning_campaign import (
    ATuningFailure,
    _canonical,
    _finalize_label_join_after_dev,
    _forbidden_hits,
    _load_config,
    _open_holdout_escrow,
    _prepare_dev_join,
    _release_holdout_escrow,
    _require,
    _require_seals,
    _runtime_hashes,
    _seal_label_join_checkpoint,
    _seal_holdout_escrow,
    _stamp_receipt,
    _validate_batch1_raw_measurement,
    _validate_prediction_rows,
    _write_receipt_once,
    atomic_global_fallback,
    candidate_ids,
    paired_cluster_bootstrap,
    parse_candidate_id,
    promotion_gate,
    route_with_v5_fallback,
    main,
    select_dev_candidate,
)


def _config() -> dict:
    return {
        "candidate_axes": {
            "wake": ["W0", "W1", "W2", "W5"],
            "gate": ["G1", "G2", "G3", "G4"],
            "pool": ["track_fixed", "full_fixed"],
            "expected_count": 32,
        },
        "holdout": {
            "cer_absolute_improvement_min": 0.03,
            "rr_floor": 0.90,
            "quality_ci_lower_min": 0.0,
            "quality_bad_probability_max": 0.05,
            "chars_recovered_per_added_false_accept_min": 40.14,
        },
        "batch1_resource_limits": {
            "rtf_max": 2.0,
            "p50_seconds_max": 2.0,
            "p95_seconds_max": 3.0,
            "peak_vram_mb_max": 2000.0,
            "peak_rss_mb_max": 2000.0,
        },
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _stage_config(root: Path) -> dict:
    return {
        "protocol_id": "fixture-a-tuning-v2",
        "candidate_axes": {"wake": ["W"], "gate": ["G"], "pool": ["P"]},
        "outputs": {
            "output_root": str(root),
            "writer_lock": "fixture.lock",
            "audit_receipt": "audit.json",
            "seal_receipt": "seal.json",
            "dev_selection_receipt": "dev.json",
            "holdout_receipt": "holdout.json",
            "verify_receipt": "verify.json",
            "batch1_smoke_receipt": "smoke.json",
            "no_go_receipt": "no_go.json",
            "promotion_profile": "profile.json",
            "promotion_receipt": "promotion.json",
            "label_join_receipt": "label_join.json",
            "label_join_started": "label_join_started.json",
            "joined_dev": "joined_dev.jsonl",
            "joined_holdout": "joined_holdout.jsonl",
            "holdout_escrow": "holdout_escrow.json",
        },
        "protected_files": {},
    }


def _seal_fixture_label_intent(config: dict, digest: str, snapshot: Path) -> dict:
    snapshot_ref = {"path": str(snapshot), "sha256": _sha256(snapshot)}
    config["inputs"] = {**config.get("inputs", {}), "evaluation_snapshot": snapshot_ref}
    return campaign._seal_label_join_intent(config, digest, snapshot_ref)


def test_candidate_enumeration_is_exact_and_stable() -> None:
    ids = candidate_ids(_config())
    assert len(ids) == 32
    assert ids[0] == "W0__G1__track_fixed"
    assert ids[-1] == "W5__G4__full_fixed"
    assert len(set(ids)) == 32
    assert parse_candidate_id(ids[7]) == ("W0", "G4", "full_fixed")


def test_selection_is_cer_first_after_rr_floor() -> None:
    results = {
        "bad_rr": {"metric": {"cer": 0.10, "rr": 0.89, "equal_weight_quality": 0.50, "negative_false_accepts": 1}},
        "best_cer": {"metric": {"cer": 0.20, "rr": 0.91, "equal_weight_quality": 0.70, "negative_false_accepts": 20}},
        "best_quality": {"metric": {"cer": 0.21, "rr": 0.99, "equal_weight_quality": 0.80, "negative_false_accepts": 1}},
    }
    assert select_dev_candidate(results, 0.90) == "best_cer"
    assert select_dev_candidate({"bad": {"metric": {"cer": 0.1, "rr": 0.1}}}, 0.90) is None


def test_prediction_schema_and_forbidden_scan() -> None:
    _validate_prediction_rows(
        [{"row_id": "row_00000000", "content": "打开灯"}],
        "fixture",
        ["row_00000000"],
    )
    assert _forbidden_hits({"row_id": "x", "content": "ok"}) == set()
    with pytest.raises(ATuningFailure):
        _validate_prediction_rows(
            [{"row_id": "row_00000000", "content": "ok", "reference_text": "泄漏"}],
            "fixture",
            ["row_00000000"],
        )


def test_bootstrap_is_deterministic_and_has_requested_replicates() -> None:
    rows = [
        {"row_id": "a", "sample_id": "a", "cluster_id": "s1", "class": "positive", "reference_text": "甲"},
        {"row_id": "b", "sample_id": "b", "cluster_id": "s1", "class": "negative", "reference_text": ""},
        {"row_id": "c", "sample_id": "c", "cluster_id": "s2", "class": "positive", "reference_text": "乙"},
        {"row_id": "d", "sample_id": "d", "cluster_id": "s2", "class": "negative", "reference_text": ""},
    ]
    candidate = {"a": "甲", "b": "", "c": "", "d": ""}
    baseline = {"a": "", "b": "误", "c": "乙", "d": ""}
    first = paired_cluster_bootstrap(rows, candidate, baseline, iterations=2000, seed=7)
    second = paired_cluster_bootstrap(rows, candidate, baseline, iterations=2000, seed=7)
    assert first == second
    assert first["valid_replicates"] == 2000
    assert first["clusters"] == 2


def test_promotion_gate_enforces_cer_rr_and_false_accept_economics() -> None:
    baseline = {"cer": 0.40, "rr": 0.90, "error_characters": 41, "reference_characters": 100, "negative_false_accepts": 2}
    candidate = {"cer": 0.35, "rr": 0.95, "error_characters": 0, "reference_characters": 100, "negative_false_accepts": 3}
    bootstrap = {
        "cer_delta_candidate_minus_v5": {
            "ci95": [-0.10, -0.01],
            "bad_probability": 0.01,
        },
        "quality_delta_candidate_minus_v5": {
            "ci95": [0.01, 0.10],
            "bad_probability": 0.01,
        }
    }
    result = promotion_gate(baseline, candidate, bootstrap, _config())
    assert result["pass"]
    assert result["chars_recovered_per_added_false_accept"] == 41.0


def test_promotion_gate_accepts_no_new_false_accepts_but_requires_cer_bootstrap() -> None:
    baseline = {"cer": 0.40, "rr": 0.90, "error_characters": 100, "reference_characters": 250, "negative_false_accepts": 2}
    candidate = {"cer": 0.35, "rr": 0.94, "error_characters": 80, "reference_characters": 250, "negative_false_accepts": 2}
    bootstrap = {
        "cer_delta_candidate_minus_v5": {"ci95": [-0.09, -0.01], "bad_probability": 0.01},
        "quality_delta_candidate_minus_v5": {"ci95": [0.01, 0.10], "bad_probability": 0.01},
    }
    result = promotion_gate(baseline, candidate, bootstrap, _config())
    assert result["pass"]
    assert result["chars_recovered_per_added_false_accept"] == float("inf")

    rejected = promotion_gate(
        baseline,
        candidate,
        {**bootstrap, "cer_delta_candidate_minus_v5": {"ci95": [-0.09, 0.01], "bad_probability": 0.10}},
        _config(),
    )
    assert not rejected["pass"]
    assert not rejected["checks"]["cer_ci_upper"]


def test_receipt_writer_is_resumable_without_overwrite() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "receipt.json"
        value = {"artifact_type": "X", "protocol_id": "P", "status": "S", "created_at": "one"}
        first = _write_receipt_once(path, value)
        second = _write_receipt_once(path, {**value, "created_at": "two"})
        assert first == second
        with pytest.raises(ATuningFailure):
            _write_receipt_once(path, {**value, "status": "different"})


def test_text_guard_and_exception_fallback_use_v5_content() -> None:
    assert route_with_v5_fallback(lambda: "", "V5") == ("V5", {"fallback": True, "reason": "empty"})
    assert route_with_v5_fallback(lambda: "哈哈哈哈哈哈", "V5") == ("V5", {"fallback": True, "reason": "repetition"})

    def oom() -> str:
        raise MemoryError("fixture")

    content, metadata = route_with_v5_fallback(oom, "V5")
    assert content == "V5"
    assert metadata == {"fallback": True, "reason": "MemoryError"}


def test_compose_timeout_falls_back_per_row_and_escalates_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow_row(*_: object) -> tuple[str, dict[str, object]]:
        time.sleep(0.01)
        return "新结果", {"accepted": True, "missing_track_uids": [], "degraded": False, "row_fallback": False}

    monkeypatch.setattr(campaign, "_compose_one", slow_row)
    rows, stats = campaign._compose_candidate({"row_ids": ["r"], "v5_map": {"r": "V5"}}, "W__G__P", row_timeout_seconds=0.001)
    assert rows == [{"row_id": "r", "content": "V5"}]
    assert stats["row_timeout"] == 1

    with pytest.raises(TimeoutError, match="candidate compose timeout"):
        campaign._compose_candidate_with_watchdog({"row_ids": ["r"], "v5_map": {"r": "V5"}}, "W__G__P", 1.0, 0.000001)


def test_compose_watchdog_escalates_to_kill_before_cleanup() -> None:
    class StubbornWorker:
        def __init__(self) -> None:
            self.alive = True
            self.terminated = 0
            self.killed = 0

        def is_alive(self) -> bool:
            return self.alive

        def terminate(self) -> None:
            self.terminated += 1

        def kill(self) -> None:
            self.killed += 1
            self.alive = False

        def join(self, timeout: float | None = None) -> None:
            del timeout

    worker = StubbornWorker()
    campaign._stop_compose_worker(worker, None, None)
    assert worker.terminated == 1
    assert worker.killed == 1
    assert not worker.alive


def test_global_fallback_copies_v5_atomically() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        baseline = root / "v5.jsonl"
        candidate = root / "nested" / "candidate.jsonl"
        baseline.write_bytes(b'{"row_id":"r","content":"V5"}\n')
        result = atomic_global_fallback(candidate, baseline)
        assert result["fallback"] is True
        assert candidate.read_bytes() == baseline.read_bytes()
        assert atomic_global_fallback(candidate, baseline)["sha256"] == result["sha256"]


def test_required_receipts_bind_protocol_and_runtime_identity() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = _stage_config(root)
        digest = "A" * 64
        receipt = _stamp_receipt(
            config,
            digest,
            {"schema_version": 1, "artifact_type": "fixture", "status": "AUDITED", "created_at": "fixture"},
        )
        _write_receipt_once(root / "audit.json", receipt)
        assert _require(config, "audit_receipt", "AUDITED", digest)["protocol_id"] == config["protocol_id"]

        tampered = json.loads((root / "audit.json").read_text(encoding="utf-8"))
        tampered["runner_sha256"] = "0" * 64
        (root / "audit.json").write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ATuningFailure, match="context drift"):
            _require(config, "audit_receipt", "AUDITED", digest)
    assert "src.multitrack_semantic_r2" in _runtime_hashes()["runtime_dependency_sha256"]


def test_seal_revalidation_detects_prediction_tampering() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = _stage_config(root)
        digest = "B" * 64
        candidate = "W__G__P"
        prediction = root / "prediction.jsonl"
        prediction.write_text('{"row_id":"row_00000000","content":"初始"}\n', encoding="utf-8")
        prediction_ref = {"path": str(prediction), "sha256": _sha256(prediction), "rows": 1}
        candidate_seal = root / "candidate.seal.json"
        seal = _stamp_receipt(
            config,
            digest,
            {
                "schema_version": 1,
                "artifact_type": "fixture-candidate-seal",
                "status": "A_TUNING_CANDIDATE_PREDICTION_SEALED",
                "candidate_id": candidate,
                "prediction": prediction_ref,
                "created_at": "fixture",
            },
        )
        _write_receipt_once(candidate_seal, seal)
        outer = _stamp_receipt(
            config,
            digest,
            {
                "schema_version": 1,
                "artifact_type": "fixture-seal",
                "status": "A_TUNING_ALL_CANDIDATES_SEALED_BEFORE_LABEL_JOIN",
                "candidate_count": 1,
                "candidates": {candidate: {"prediction": prediction_ref, "seal": {"path": str(candidate_seal), "sha256": _sha256(candidate_seal)}}},
                "created_at": "fixture",
            },
        )
        _write_receipt_once(root / "seal.json", outer)
        _require_seals(config, digest, ["row_00000000"])

        prediction.write_text('{"row_id":"row_00000000","content":"被篡改"}\n', encoding="utf-8")
        with pytest.raises(ATuningFailure, match="hash drift"):
            _require_seals(config, digest, ["row_00000000"])


def test_holdout_escrow_stays_unmaterialized_until_dev_receipt_is_frozen() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = _stage_config(root)
        digest = "C" * 64
        dev_path = root / "joined_dev.jsonl"
        dev_path.write_text('{"row_id":"row_00000000","partition":"dev"}\n', encoding="utf-8")
        dev_ref = {"path": str(dev_path), "sha256": _sha256(dev_path), "rows": 1}
        holdout_rows = [{"row_id": "row_00000001", "partition": "holdout", "class": "positive", "reference_text": "测试"}]
        source_ref = {"path": str(root / "snapshot.jsonl"), "sha256": "D" * 64, "rows": 2}
        (root / "snapshot.jsonl").write_text("fixture\n", encoding="utf-8")
        source_ref["sha256"] = _sha256(root / "snapshot.jsonl")
        label_read_intent = _seal_fixture_label_intent(config, digest, root / "snapshot.jsonl")
        _seal_label_join_checkpoint(
            config,
            digest,
            [{"row_id": "row_00000000", "partition": "dev"}],
            holdout_rows,
            source_ref,
            {"fixture": True},
            label_read_intent,
        )
        _seal_holdout_escrow(config, digest, dev_ref, holdout_rows, source_ref, {"fixture": True})
        with pytest.raises(ATuningFailure, match="阶段 receipt"):
            _open_holdout_escrow(config, digest)
        assert not (root / "joined_holdout.jsonl").exists()

        dev_receipt = _stamp_receipt(
            config,
            digest,
            {"schema_version": 1, "artifact_type": "fixture-dev", "status": "A_TUNING_DEV_WINNER_FROZEN_BEFORE_HOLDOUT_CONFIRMATION", "created_at": "fixture", "joined_dev": dev_ref},
        )
        _write_receipt_once(root / "dev.json", dev_receipt)
        _release_holdout_escrow(config, digest, dev_receipt)
        restored, _ = _open_holdout_escrow(config, digest)
        assert restored == holdout_rows
        joined = _finalize_label_join_after_dev(config, digest, dev_receipt, dev_ref)
        assert joined["holdout_materialized_after_dev_freeze"] is True
        assert joined["dev_selection_receipt_sha256"] == _sha256(root / "dev.json")
        assert (root / "joined_holdout.jsonl").is_file()


def test_interrupted_label_transaction_resumes_from_dev_join_without_label_reread() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = _stage_config(root)
        digest = "F" * 64
        dev_path = root / "joined_dev.jsonl"
        dev_path.write_text('{"row_id":"row_00000000","partition":"dev"}\n', encoding="utf-8")
        dev_ref = {"path": str(dev_path), "sha256": _sha256(dev_path), "rows": 1}
        holdout_rows_fixture = [{"row_id": "row_00000001", "partition": "holdout", "class": "positive", "reference_text": "不应重读"}]
        snapshot = root / "snapshot.jsonl"
        snapshot.write_text("fixture\n", encoding="utf-8")
        label_read_intent = _seal_fixture_label_intent(config, digest, snapshot)
        _seal_label_join_checkpoint(
            config,
            digest,
            [{"row_id": "row_00000000", "partition": "dev"}],
            holdout_rows_fixture,
            {"path": str(snapshot), "sha256": _sha256(snapshot), "rows": 2},
            {"fixture": True},
            label_read_intent,
        )
        resumed_rows, resumed_ref, holdout_rows, source, split_audit = _prepare_dev_join(config, digest)
        assert resumed_rows == [{"row_id": "row_00000000", "partition": "dev"}]
        assert resumed_ref == dev_ref
        assert holdout_rows is None and source is None and split_audit is None
        assert (root / "label_join_started.json").is_file()


def test_label_read_intent_without_checkpoint_refuses_any_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = _stage_config(root)
        digest = "9" * 64
        snapshot = root / "snapshot.jsonl"
        snapshot.write_text('{"row_id":"r"}\n', encoding="utf-8")
        _seal_fixture_label_intent(config, digest, snapshot)
        monkeypatch.setattr(
            campaign,
            "_read_labelled_snapshot_once",
            lambda _: pytest.fail("must not reread Dataset-A after an incomplete intent"),
        )
        with pytest.raises(ATuningFailure, match="refusing to reread Dataset-A labels"):
            _prepare_dev_join(config, digest)
        no_go = json.loads((root / "no_go.json").read_text(encoding="utf-8"))
        assert no_go["status"] == "A_TUNING_NO_GO_V5_RETAINED"
        assert no_go["reason"] == "LABEL_READ_INTENT_WITHOUT_CHECKPOINT"


def test_batch1_raw_measurement_requires_bound_artifacts_and_recomputed_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = _stage_config(root)
        digest = "E" * 64
        candidate = "W__G__P"

        prediction = root / "prediction.jsonl"
        prediction.write_text('{"row_id":"row_00000000","content":"结果"}\n', encoding="utf-8")
        prediction_ref = {"path": str(prediction), "sha256": _sha256(prediction), "rows": 1}
        candidate_seal = root / "candidate.seal.json"
        _write_receipt_once(candidate_seal, _stamp_receipt(config, digest, {"schema_version": 1, "artifact_type": "fixture-candidate-seal", "status": "A_TUNING_CANDIDATE_PREDICTION_SEALED", "candidate_id": candidate, "prediction": prediction_ref, "created_at": "fixture"}))
        seal_ref = {"path": str(candidate_seal), "sha256": _sha256(candidate_seal)}
        _write_receipt_once(root / "seal.json", _stamp_receipt(config, digest, {"schema_version": 1, "artifact_type": "fixture-seal", "status": "A_TUNING_ALL_CANDIDATES_SEALED_BEFORE_LABEL_JOIN", "candidate_count": 1, "candidates": {candidate: {"prediction": prediction_ref, "seal": seal_ref}}, "created_at": "fixture"}))
        _write_receipt_once(root / "holdout.json", _stamp_receipt(config, digest, {"schema_version": 1, "artifact_type": "fixture-holdout", "status": "A_TUNING_HOLDOUT_CONFIRMED", "winner": candidate, "promotion_gate": {"pass": True}, "created_at": "fixture"}))

        manifest = root / "manifest.jsonl"
        manifest.write_text('{"row_id":"row_00000000","wake_audio_sha256":"' + "A" * 64 + '","wake_text_sha256":"' + "B" * 64 + '","command_audio_sha256":"' + "C" * 64 + '","audio_seconds":1.0}\n', encoding="utf-8")
        config["inputs"] = {"batch1_input_manifest": {"path": str(manifest), "sha256": _sha256(manifest), "rows": 1}}
        runtime_output = root / "runtime_output.jsonl"
        runtime_output.write_bytes(prediction.read_bytes())
        entrypoint = root / "entrypoint.py"
        runtime_config = root / "runtime_config.json"
        python_binary = root / "python.bin"
        model = root / "model.bin"
        for item in (entrypoint, runtime_config, python_binary, model):
            item.write_text(item.name, encoding="utf-8")
        ref = lambda item: {"path": str(item), "sha256": _sha256(item)}
        process_log = root / "process_log.jsonl"
        process_log.write_text('{"row_id":"row_00000000","exit_code":0,"wall_seconds":0.5,"output_sha256":"' + "A" * 64 + '"}\n', encoding="utf-8")
        raw = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_TUNING_BATCH1_RAW_MEASUREMENT",
            "status": "BATCH1_RAW_MEASUREMENT_COMPLETE",
            "protocol_id": config["protocol_id"],
            "protocol_sha256": digest,
            "candidate": {"candidate_id": candidate, "prediction_seal": seal_ref, "sealed_prediction": prediction_ref, "runtime_output": {**ref(runtime_output), "rows": 1}},
            "input_manifest": {**ref(manifest), "rows": 1, "row_ids_sha256": hashlib.sha256(_canonical(["row_00000000"])).hexdigest().upper()},
            "execution": {"batch_size": 1, "timing_scope": "post_model_load_end_to_end_per_row_cuda_synchronized", "measurement_mode": "subprocess_per_row_observed", "measurement_runner": ref(campaign.BATCH1_MEASUREMENT_RUNNER_PATH), "entrypoint": ref(entrypoint), "runtime_config": ref(runtime_config), "python": {**ref(python_binary), "version": "3.10"}, "command_argv": ["fixture", "--batch-size", "1"], "device": {"kind": "cuda", "name": "L20", "cuda": "12", "driver": "fixture"}, "model_load_seconds": 0.1, "git": {"commit": "a" * 40, "dirty": False, "diff_sha256": "b" * 64}, "model_artifacts": [{"role": "wake_model", **ref(model)}], "process_log": {**ref(process_log), "rows": 1}},
            "records": [{"row_id": "row_00000000", "audio_seconds": 1.0, "wall_seconds": 0.5, "rtf": 0.5, "peak_vram_mb": 1200.0, "peak_rss_mb": 800.0, "status": "ok", "technical_failure": False, "fallback_reason": None}],
            "summary": {"timed_rows": 1, "technical_failures": 0, "fallback_rows": 0, "total_audio_seconds": 1.0, "total_wall_seconds": 0.5, "rtf": 0.5, "p50_seconds": 0.5, "p95_seconds": 0.5, "peak_vram_mb": 1200.0, "peak_rss_mb": 800.0},
        }
        raw_path = root / "raw_measurement.json"
        raw_path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ATuningFailure):
            _validate_batch1_raw_measurement(config, digest, raw_path)


def test_batch1_smoke_cli_requires_raw_measurement() -> None:
    with pytest.raises(SystemExit) as error:
        main(["batch1-smoke"])
    assert error.value.code == 2
    with pytest.raises(SystemExit) as error:
        main(["batch1-measure"])
    assert error.value.code == 2


def test_batch1_resource_gate_and_runtime_adapter_are_mandatory() -> None:
    summary = {"rtf": 0.5, "p50_seconds": 0.2, "p95_seconds": 0.3, "peak_vram_mb": 100.0, "peak_rss_mb": 100.0}
    assert not campaign._batch1_resource_gate({}, summary)["pass"]
    assert campaign._batch1_resource_gate(_config(), summary)["pass"]
    with pytest.raises(ATuningFailure, match="runtime adapter"):
        campaign._require_runtime_adapter(_stage_config(Path(tempfile.gettempdir())), "W__G__P", {})


def _batch1_runner_fixture(root: Path) -> tuple[dict, Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    fake_runtime = root / "fake_runtime.py"
    fake_runtime.write_text(
        "import json, sys, time\n"
        "args = sys.argv[1:]\n"
        "def value(flag): return args[args.index(flag) + 1]\n"
        "entrypoint = value('--entrypoint')\n"
        "row = json.loads(open(value('--row-input'), encoding='utf-8').read())\n"
        "assert set(row) == {'id', 'wake_audio', 'wake_text', 'command_audio'}\n"
        "assert row['id'] and row['wake_audio'] and row['wake_text'] and row['command_audio']\n"
        "assert entrypoint\n"
        "time.sleep(0.15)\n"
        "open(value('--row-output'), 'w', encoding='utf-8').write(json.dumps({'row_id': row['id'], 'content': '结果'}, ensure_ascii=False))\n",
        encoding="utf-8",
    )
    runtime_config = root / "runtime.json"
    model = root / "model.bin"
    seal = root / "seal.json"
    wake_audio = root / "wake.wav"
    command_audio = root / "command.wav"
    prediction = root / "prediction.jsonl"
    for item in (runtime_config, model, seal, wake_audio, command_audio):
        item.write_text(item.name, encoding="utf-8")
    prediction.write_bytes(batch1_measure._jsonl_payload([{"row_id": "row_00000000", "content": "结果"}]))
    manifest = root / "manifest.jsonl"
    wake_text = "小爱同学"
    manifest_row = {
        "row_id": "row_00000000",
        "id": "row_00000000",
        "wake_audio": str(wake_audio),
        "wake_audio_sha256": _sha256(wake_audio),
        "wake_text": wake_text,
        "wake_text_sha256": hashlib.sha256(wake_text.encode("utf-8")).hexdigest().upper(),
        "command_audio": str(command_audio),
        "command_audio_sha256": _sha256(command_audio),
        "audio_seconds": 1.0,
    }
    manifest.write_bytes(batch1_measure._jsonl_payload([manifest_row]))
    ref = lambda item: {"path": str(item), "sha256": _sha256(item)}
    template = [
        "{python}",
        "{adapter}",
        "--entrypoint",
        "{entrypoint}",
        "--row-input",
        "{row_input}",
        "--row-output",
        "{row_output}",
    ]
    request = {
        "artifact_type": "XH202615_A_TUNING_BATCH1_MEASUREMENT_REQUEST",
        "status": "BATCH1_MEASUREMENT_REQUEST_FROZEN",
        "protocol_id": "fixture",
        "protocol_sha256": "D" * 64,
        "candidate": {"candidate_id": "W__G__P", "prediction_seal": ref(seal), "sealed_prediction": ref(prediction)},
        "input_manifest": ref(manifest),
        "execution": {
            "batch_size": 1,
            "adapter": ref(fake_runtime),
            "entrypoint": ref(fake_runtime),
            "runtime_config": ref(runtime_config),
            "python": {**ref(Path(sys.executable)), "version": sys.version.split()[0]},
            "model_artifacts": [{"role": "fixture", **ref(model)}],
            "device": {"kind": "cuda", "name": "fixture", "cuda": "fixture", "driver": "fixture"},
            "gpu_index": 0,
            "row_timeout_seconds": 5.0,
            "model_load_seconds": 0.0,
            "git": {"commit": "a" * 40, "dirty": False, "diff_sha256": "b" * 64},
            "command_argv_template": template,
            "io_contract": {
                "input_fields": ["id", "wake_audio", "wake_text", "command_audio"],
                "row_input_placeholder": "{row_input}",
                "row_output_placeholder": "{row_output}",
                "row_output_fields": ["row_id", "content"],
            },
        },
    }
    request["execution"]["argv_binding"] = batch1_measure._expected_argv_binding(request["execution"])
    request_path = root / "request.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    return request, request_path, root / "raw.json"


def test_campaign_batch1_accepts_only_committed_bound_measurement(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        config = _stage_config(root)
        config["batch1_resource_limits"] = {
            "rtf_max": 1_000_000.0,
            "p50_seconds_max": 1_000_000.0,
            "p95_seconds_max": 1_000_000.0,
            "peak_vram_mb_max": 1_000_000.0,
            "peak_rss_mb_max": 1_000_000.0,
        }
        digest = "E" * 64
        candidate = "W__G__P"
        request, request_path, raw_path = _batch1_runner_fixture(root / "runner")
        prediction_path = Path(str(request["candidate"]["sealed_prediction"]["path"]))
        prediction_ref = {"path": str(prediction_path), "sha256": _sha256(prediction_path), "rows": 1}
        candidate_seal = root / "candidate.seal.json"
        _write_receipt_once(
            candidate_seal,
            _stamp_receipt(
                config,
                digest,
                {
                    "schema_version": 1,
                    "artifact_type": "fixture-candidate-seal",
                    "status": "A_TUNING_CANDIDATE_PREDICTION_SEALED",
                    "candidate_id": candidate,
                    "prediction": prediction_ref,
                    "created_at": "fixture",
                },
            ),
        )
        seal_ref = {"path": str(candidate_seal), "sha256": _sha256(candidate_seal)}
        request["protocol_id"] = config["protocol_id"]
        request["protocol_sha256"] = digest
        request["candidate"] = {
            "candidate_id": candidate,
            "prediction_seal": seal_ref,
            "sealed_prediction": dict(request["candidate"]["sealed_prediction"]),
        }
        request_path.write_text(json.dumps(request), encoding="utf-8")
        config["inputs"] = {"batch1_input_manifest": dict(request["input_manifest"])}
        _write_receipt_once(
            root / "seal.json",
            _stamp_receipt(
                config,
                digest,
                {
                    "schema_version": 1,
                    "artifact_type": "fixture-seal",
                    "status": "A_TUNING_ALL_CANDIDATES_SEALED_BEFORE_LABEL_JOIN",
                    "candidate_count": 1,
                    "candidates": {candidate: {"prediction": prediction_ref, "seal": seal_ref}},
                    "created_at": "fixture",
                },
            ),
        )
        _write_receipt_once(
            root / "holdout.json",
            _stamp_receipt(
                config,
                digest,
                {
                    "schema_version": 1,
                    "artifact_type": "fixture-holdout",
                    "status": "A_TUNING_HOLDOUT_CONFIRMED",
                    "winner": candidate,
                    "promotion_gate": {"pass": True},
                    "created_at": "fixture",
                },
            ),
        )
        _write_receipt_once(
            root / "verify.json",
            _stamp_receipt(
                config,
                digest,
                {
                    "schema_version": 1,
                    "artifact_type": "fixture-verify",
                    "status": "A_TUNING_CHAIN_VERIFIED",
                    "created_at": "fixture",
                },
            ),
        )
        monkeypatch.setattr(
            batch1_measure,
            "_gpu_process_memory_mb",
            lambda _, pids: (42.0, set(pids)) if pids else None,
        )
        raw = batch1_measure.measure(request_path, raw_path)
        validated = _validate_batch1_raw_measurement(config, digest, raw_path)
        assert validated["measurement_request"]["sha256"] == _sha256(request_path)
        assert validated["transaction"]["status"] == "BATCH1_MEASUREMENT_TRANSACTION_COMMITTED"
        monkeypatch.setattr(campaign, "_load_config", lambda _: (config, root / "fixture-config.json", digest))
        execution = campaign.measure_batch1.__wrapped__("fixture", request_path, raw_path)
        assert execution["measurement_request"] == validated["measurement_request"]
        smoke = campaign.record_batch1_smoke.__wrapped__("fixture", raw_path)
        assert smoke["resource_gate"]["pass"] is True
        raw_path.write_text(json.dumps({**raw, "summary": {**raw["summary"], "rtf": 0.0}}), encoding="utf-8")
        with pytest.raises(ATuningFailure, match="byte-identical"):
            _validate_batch1_raw_measurement(config, digest, raw_path)


def test_batch1_measurement_runner_executes_frozen_command(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        _, request_path, raw_path = _batch1_runner_fixture(root)
        monkeypatch.setattr(batch1_measure, "_gpu_process_memory_mb", lambda _, pids: (42.0, set(pids)) if pids else None)
        raw = batch1_measure.measure(request_path, raw_path)
        assert raw["records"][0]["technical_failure"] is False
        assert raw["records"][0]["peak_vram_mb"] == 42.0
        assert raw["records"][0]["gpu_attribution"] == "pid_tree"
        assert raw["measurement_request"]["sha256"] == _sha256(request_path)
        assert raw["execution"]["process_log"]["rows"] == 1
        transaction = root / "raw.batch1_transaction"
        assert transaction.is_dir()
        assert raw_path.read_bytes() == (transaction / "raw_measurement.json").read_bytes()
        assert campaign.read_jsonl(raw["candidate"]["runtime_output"]["path"]) == [{"row_id": "row_00000000", "content": "结果"}]


def test_batch1_measurement_resume_requires_same_frozen_request_and_complete_transaction(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        request, request_path, raw_path = _batch1_runner_fixture(root)
        monkeypatch.setattr(batch1_measure, "_gpu_process_memory_mb", lambda _, pids: (42.0, set(pids)) if pids else None)
        first = batch1_measure.measure(request_path, raw_path)
        assert batch1_measure.measure(request_path, raw_path) == first
        frozen_raw = raw_path.read_bytes()
        raw_path.unlink()
        assert batch1_measure.measure(request_path, raw_path) == first
        assert raw_path.read_bytes() == frozen_raw

        request["execution"]["row_timeout_seconds"] = 4.0
        request_path.write_text(json.dumps(request), encoding="utf-8")
        with pytest.raises(batch1_measure.MeasurementFailure, match="frozen request hash drift"):
            batch1_measure.measure(request_path, raw_path)


def test_batch1_measurement_rejects_unbound_argv_and_marks_unattributed_vram(monkeypatch: pytest.MonkeyPatch) -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        request, request_path, raw_path = _batch1_runner_fixture(root)
        request["execution"].pop("argv_binding")
        request_path.write_text(json.dumps(request), encoding="utf-8")
        with pytest.raises(batch1_measure.MeasurementFailure, match="cryptographically bound"):
            batch1_measure.measure(request_path, raw_path)

        request, request_path, raw_path = _batch1_runner_fixture(root / "unattributed")
        monkeypatch.setattr(batch1_measure, "_gpu_process_memory_mb", lambda *_: None)
        raw = batch1_measure.measure(request_path, raw_path)
        assert raw["records"][0]["technical_failure"] is True
        assert raw["records"][0]["fallback_reason"] == "vram_pid_attribution_unavailable"
        assert raw["records"][0]["gpu_attribution"] == "unavailable"


def test_batch1_timeout_uses_windows_process_tree_termination(monkeypatch: pytest.MonkeyPatch) -> None:
    class Process:
        pid = 4321

        def poll(self) -> None:
            return None

        def kill(self) -> None:
            raise AssertionError("taskkill should handle the Windows tree")

    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_: object) -> object:
        calls.append(argv)
        return object()

    monkeypatch.setattr(batch1_measure.os, "name", "nt")
    monkeypatch.setattr(batch1_measure.subprocess, "run", fake_run)
    batch1_measure._terminate_process_tree(Process())
    assert calls == [["taskkill", "/PID", "4321", "/T", "/F"]]


def test_run_all_verifies_no_go_then_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def stage(name: str, result: dict | None = None):
        def run(_: str) -> dict:
            calls.append(name)
            return result or {"status": name}

        return run

    monkeypatch.setattr(campaign, "audit", stage("audit"))
    monkeypatch.setattr(campaign, "freeze", stage("freeze"))
    monkeypatch.setattr(campaign, "compose", stage("compose"))
    monkeypatch.setattr(campaign, "seal", stage("seal"))
    monkeypatch.setattr(campaign, "select_dev", stage("select_dev"))
    monkeypatch.setattr(campaign, "confirm_holdout", stage("confirm_holdout", {"promotion_gate": {"pass": False}}))
    monkeypatch.setattr(campaign, "verify", stage("verify"))

    result = campaign.run_all.__wrapped__("fixture")
    assert calls == ["audit", "freeze", "compose", "seal", "select_dev", "confirm_holdout", "verify"]
    assert result["verify"]["status"] == "verify"


def test_config_contract_is_loadable() -> None:
    config, path, digest = _load_config()
    assert path.name == "a_tuning_r2g1_full_chain_protocol.json"
    assert digest
    assert len(candidate_ids(config)) == 32
