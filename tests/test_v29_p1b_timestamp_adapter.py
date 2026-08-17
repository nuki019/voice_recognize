from src.v29_p1b_timestamp_adapter import (
    ValidationFailure,
    choose_three_segments,
    ctc_token_runs,
    frame_span_to_seconds,
    token_spans_from_alignment,
)


def test_ctc_runs_keep_repeated_target_tokens_separate_when_blank_separates_them():
    runs = ctc_token_runs([0, 5, 5, 0, 5, 0, 7, 7, 0])
    assert [row["token_id"] for row in runs] == [5, 5, 7]
    assert [(row["frame_start"], row["frame_end"]) for row in runs] == [(1, 3), (4, 5), (6, 8)]


def test_frame_clock_uses_waveform_duration_without_clipping():
    assert frame_span_to_seconds(2, 6, 10, 2.5) == (0.5, 1.5)


def test_out_of_bounds_frame_is_rejected_not_clipped():
    try:
        frame_span_to_seconds(2, 11, 10, 2.5)
    except ValidationFailure:
        return
    raise AssertionError("invalid frame end was silently accepted")


def test_token_spans_require_exact_ctc_collapse_match():
    try:
        token_spans_from_alignment([0, 1, 1, 0, 2, 0], [1, 3], ["a", "b"], 2.0, 0.02)
    except ValidationFailure:
        return
    raise AssertionError("mismatched CTC token sequence was silently accepted")


def test_three_segments_are_real_and_distinct():
    spans = [
        {"start_seconds": 0.2, "end_seconds": 0.9},
        {"start_seconds": 1.0, "end_seconds": 1.8},
        {"start_seconds": 1.9, "end_seconds": 2.8},
    ]
    segments = choose_three_segments(spans, 0.6)
    assert segments is not None
    assert [segment["segment_id"] for segment in segments] == ["full", "left_tokens", "right_tokens"]
    assert len({(segment["start_seconds"], segment["end_seconds"]) for segment in segments}) == 3
