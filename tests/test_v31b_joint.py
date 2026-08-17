from __future__ import annotations

import numpy as np

from src.v31a_joint_a_cv import guard_text, sanitize_firered
from src.v31b_joint_infer import online_features


def test_firered_output_guard() -> None:
    assert sanitize_firered("<|zh|> 打开 空调 ") == "打开空调"
    assert guard_text("打开空调")
    assert not guard_text("")
    assert not guard_text("哈" * 20)


def test_online_feature_shape_for_one_rejected_row() -> None:
    row = {
        "raw_asr_text": "打开空调",
        "speaker_score": "0.4",
        "decision_speaker_score": "0.4",
        "calibrated_model_score": "0.7",
        "segment_mean_score": "0.3",
        "segment_max_score": "0.4",
        "segment_top2_mean_score": "0.35",
        "segment_kept_ratio": "1.0",
        "domain_score": "0.95",
        "domain_grammar_score": "0.95",
        "cmd_duration_s": "2.0",
        "cmd_snr_db": "20.0",
        "cmd_speech_ratio": "0.6",
    }
    values = online_features([row], [{"row_id": "one", "status": "ok", "text": "打开空调"}])
    assert values.shape == (1, 21)
    assert np.isfinite(values).all()
