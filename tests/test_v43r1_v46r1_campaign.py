from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import v43r1_v46r1_campaign as subject
from src import v43_v56_campaign as base


def _decision(action: str) -> dict:
    keep = action == "keep"
    return {
        "speech_act": "command" if keep else "statement",
        "response_obligation": "execute" if keep else "none",
        "grounded_request": "打开灯" if keep else "",
        "decision": action,
        "effective_action": action,
        "parse_status": "valid",
        "error": "",
    }


def test_safe_renderer_preserves_literal_json_braces() -> None:
    cfg = subject.config()
    rendered = subject.render_user_prompt(cfg, "打开灯")
    assert '"speech_act":"command"' in rendered
    assert rendered.endswith("打开灯")
    assert cfg["prompt"]["placeholder"] not in rendered


def test_safe_renderer_requires_one_placeholder() -> None:
    cfg = copy.deepcopy(subject.config())
    cfg["prompt"]["user_template"] = "没有占位符"
    try:
        subject.render_user_prompt(cfg, "打开灯")
    except subject.R1Failure:
        pass
    else:
        raise AssertionError("missing placeholder must fail")


def test_augmented_campaign_has_fifty_unique_candidates() -> None:
    master = subject.augmented_master()
    names = [name for values in master["candidates"].values() for name in values]
    assert len(names) == 50
    assert len(set(names)) == 50


def test_parser_accepts_fixed_json_schema() -> None:
    raw = json.dumps(
        {
            "speech_act": "command",
            "response_obligation": "execute",
            "grounded_request": "打开灯",
            "decision": "keep",
        },
        ensure_ascii=False,
    )
    assert base.parse_pragmatic_output(raw, "请打开灯")["parse_status"] == "valid"


def _rows() -> list[dict]:
    master = subject.augmented_master()
    candidates = {
        "v5": "打开灯",
        "firered_raw": "打开灯",
        "sensevoice_small": "打开灯",
        "paraformer_large": "打开灯",
        "v32_v1_best": "打开灯",
        "v32b_epoch20": "打开灯",
        "v32c_epoch07": "关闭灯",
        "v32c_epoch08": "关闭灯",
        "separated_firered": "关闭灯",
        "v41g": "打开灯",
    }
    return [
        {
            "row_id": "r0",
            "candidates": candidates,
            "raw_vote": base.exact_vote(candidates, master["source_priority"], include_empty=False),
            "family_vote": base.family_vote(candidates, master),
        }
    ]


def test_r1_outputs_apply_keep_without_rewrite() -> None:
    rows = _rows()
    decisions = {"打开灯": _decision("keep"), "关闭灯": _decision("reject")}
    predictions, traces = subject.build_r1_outputs(rows, decisions)
    assert predictions["V43r1a_v5_text"][0] == {"row_id": "r0", "content": "打开灯"}
    assert traces["V43r1a_v5_text"][0]["parse_status"] == "valid"


def test_r1_outputs_apply_reject_as_empty() -> None:
    rows = _rows()
    rows[0]["candidates"]["v5"] = "普通陈述"
    decisions = {"普通陈述": _decision("reject"), "打开灯": _decision("keep"), "关闭灯": _decision("reject")}
    predictions, _ = subject.build_r1_outputs(rows, decisions)
    assert predictions["V43r1a_v5_text"][0]["content"] == ""


def test_concentrated_fastpath_does_not_call_reject_decision() -> None:
    rows = _rows()
    rows[0]["family_vote"]["supporting_family_count"] = 3
    rows[0]["family_vote"]["vote_margin"] = 2
    decisions = {"打开灯": _decision("reject"), "关闭灯": _decision("reject")}
    predictions, traces = subject.build_r1_outputs(rows, decisions)
    candidate = "V46r1c_concentrated_vote_fastpath"
    assert predictions[candidate][0]["content"] == rows[0]["family_vote"]["winner_text"]
    assert traces[candidate][0]["parse_status"] == "concentrated_fastpath"


def test_r1_outputs_are_deterministic() -> None:
    rows = _rows()
    decisions = {"打开灯": _decision("keep"), "关闭灯": _decision("reject")}
    assert subject.build_r1_outputs(rows, decisions) == subject.build_r1_outputs(rows, decisions)


def main() -> None:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
    print(f"PASS {len(tests)} tests")


if __name__ == "__main__":
    main()
