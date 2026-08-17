from pathlib import Path

from src.v29_p1b4_wake_text_aligned_enrollment import (
    InfrastructureFailure,
    ValidationFailure,
    atomic_write_new,
    choose_three_segments,
    ctc_token_runs,
    frame_span_to_seconds,
    history_input_is_forbidden,
    segment_sample_bounds,
    token_spans_from_alignment,
)


def test_ctc_runs_keep_repeated_tokens_when_a_blank_separates_them():
    runs = ctc_token_runs([0, 5, 5, 0, 5, 0, 7, 7, 0])
    assert [row["token_id"] for row in runs] == [5, 5, 7]
    assert [(row["frame_start"], row["frame_end"]) for row in runs] == [(1, 3), (4, 5), (6, 8)]


def test_frame_projection_uses_true_waveform_duration_and_rejects_bounds():
    assert frame_span_to_seconds(2, 6, 10, 2.5) == (0.5, 1.5)
    try:
        frame_span_to_seconds(2, 11, 10, 2.5)
    except ValidationFailure:
        return
    raise AssertionError("out-of-bounds frame was accepted")


def test_token_spans_require_exact_ctc_target_collapse_and_monotonic_bounds():
    spans = token_spans_from_alignment([0, 1, 1, 0, 2, 2, 0], [1, 2], ["甲", "乙"], 2.0, 0.02)
    assert spans[0]["start_seconds"] < spans[0]["end_seconds"] <= spans[1]["start_seconds"]
    try:
        token_spans_from_alignment([0, 1, 1, 0, 2, 0], [1, 3], ["甲", "乙"], 2.0, 0.02)
    except ValidationFailure:
        return
    raise AssertionError("mismatched forced alignment was accepted")


def test_short_wake_has_no_fake_multi_prototype_fallback():
    spans = [
        {"start_seconds": 0.02, "end_seconds": 0.18},
        {"start_seconds": 0.19, "end_seconds": 0.34},
    ]
    assert choose_three_segments(spans, 0.45) is None


def test_valid_multi_prototype_has_three_distinct_boundaries():
    spans = [
        {"start_seconds": 0.10, "end_seconds": 0.72},
        {"start_seconds": 0.76, "end_seconds": 1.41},
        {"start_seconds": 1.47, "end_seconds": 2.19},
    ]
    result = choose_three_segments(spans, 0.45)
    assert result is not None
    assert [row["segment_id"] for row in result] == ["full", "left_tokens", "right_tokens"]
    assert len({(row["start_seconds"], row["end_seconds"]) for row in result}) == 3


def test_segment_bounds_are_sample_rate_correct_and_never_clip():
    assert segment_sample_bounds(0.10, 0.50, 8000, 8000) == (800, 4000)
    assert segment_sample_bounds(0.10, 0.50, 16000, 16000) == (1600, 8000)
    try:
        segment_sample_bounds(0.10, 1.10, 16000, 16000)
    except ValidationFailure:
        return
    raise AssertionError("segment exporter accepted an end that requires clipping")


def test_atomic_write_is_single_use(tmp_path: Path):
    target = tmp_path / "receipt.json"
    atomic_write_new(target, "first\n")
    assert target.read_text(encoding="utf-8") == "first\n"
    try:
        atomic_write_new(target, "second\n")
    except InfrastructureFailure:
        return
    raise AssertionError("atomic receipt helper overwrote existing evidence")


def test_forbidden_manual_listening_and_dataset_a_paths_are_rejected_before_reading():
    assert history_input_is_forbidden(Path(r"D:\XH-202615_V28_expanded_external_presence_gate\top50_listening.csv"))
    assert history_input_is_forbidden(Path(r"C:\Users\wfy\Desktop\voice_recognize\datasetA\labels.jsonl"))
    assert not history_input_is_forbidden(Path(r"D:\XH-202615_V28r_external_rule_family\recipes_test.jsonl"))
