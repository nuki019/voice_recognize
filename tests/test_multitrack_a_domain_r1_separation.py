from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.multitrack_a_domain_r1_separation import (
    FORBIDDEN,
    _allocate_split,
    _forbidden_hits,
    _stable_key,
    synthetic_smoke,
)


def _row(class_name: str, number: int) -> dict[str, str]:
    return {
        "class": class_name,
        "pair_key": f"pair-{number:04d}",
        "original_id": str(number),
        "reference_text": "命令" if class_name == "positive" else "",
        "wake_text": "你好科慕",
    }


def test_split_is_deterministic_and_stratified() -> None:
    spec = {
        "split": {
            "seed": 7,
            "dev_counts": {"positive": 3, "negative": 2, "total": 5},
            "holdout_counts": {"positive": 2, "negative": 1, "total": 3},
        }
    }
    rows = [_row("positive", i) for i in range(5)] + [_row("negative", i + 10) for i in range(3)]
    first = _allocate_split(rows, spec)
    second = _allocate_split(list(reversed(rows)), spec)
    assert [[r["pair_key"] for r in first[name]] for name in ("dev", "holdout")] == [[r["pair_key"] for r in second[name]] for name in ("dev", "holdout")]
    assert len(first["dev"]) == 5 and len(first["holdout"]) == 3
    assert sum(r["class"] == "positive" for r in first["dev"]) == 3
    assert sum(r["class"] == "negative" for r in first["holdout"]) == 1


def test_stable_key_does_not_expose_source_id() -> None:
    value = _stable_key(20260824, "wake-sha", "command-sha")
    assert len(value) == 64
    assert "wake-sha" not in value


def test_runtime_forbidden_scan_is_exact_key_based() -> None:
    assert _forbidden_hits({"sample_id": "a1_x", "stream": "wake", "content": ""}) == set()
    assert "reference_text" in _forbidden_hits({"reference_text": "secret"})
    assert "class" in FORBIDDEN


def test_recovery_pure_smoke_contract(tmp_path: Path) -> None:
    # Keep this test independent from Dataset A/GPU.  The command-level smoke
    # writes its receipt only when explicitly invoked by the runner.
    from src.multitrack_semantic_r3_stage_c_raw_relative_repair import recover_raw_relative

    raw = np.ones((1, 2, 32), dtype=np.float32)
    raw[:, 1] *= 0.1
    raw_rms = np.sqrt(np.mean(raw * raw, axis=2))
    post = raw / raw_rms[:, :, None] * 0.05
    post_rms = np.sqrt(np.mean(post * post, axis=2))
    recovered, _, error = recover_raw_relative(post, raw_rms, post_rms)
    assert recovered.shape == raw.shape
    assert error <= 2e-6


def test_config_has_no_empty_json_or_label_runtime_fields() -> None:
    config = json.loads(Path("configs/multitrack_a_domain_r1_separation.json").read_text(encoding="utf-8"))
    assert config["source"]["negative_jsonl"].replace("\\", "/") == "datasetA/neg_new.jsonl"
    assert config["model"]["actual_batch"] == 1
    assert config["evidence_class"] == "A_ADAPTED_DEVELOPMENT_NOT_B_CLEAN"
