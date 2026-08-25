from __future__ import annotations

import json

from src.v43_v56_campaign import exact_vote
from src.v43_v56_campaign import family_vote
from src.v43_v56_campaign import forbidden_hits
from src.v43_v56_campaign import parse_pragmatic_output


def test_exact_vote_can_ignore_or_include_empty() -> None:
    values = {"a": "打开灯", "b": "打开灯", "c": "", "d": "", "e": ""}
    priority = ["a", "b", "c", "d", "e"]
    nonempty = exact_vote(values, priority, include_empty=False)
    empty = exact_vote(values, priority, include_empty=True)
    assert nonempty["winner_text"] == "打开灯"
    assert nonempty["winner_votes"] == 2
    assert empty["winner_text"] == ""
    assert empty["winner_votes"] == 3


def test_exact_vote_tie_uses_frozen_source_priority() -> None:
    values = {"slow": "关闭灯", "first": "打开灯"}
    detail = exact_vote(values, ["first", "slow"], include_empty=False)
    assert detail["winner_text"] == "打开灯"
    assert detail["supporting_sources"] == ["first"]


def test_family_vote_collapses_correlated_sources() -> None:
    cfg = {
        "source_priority": ["fire", "v5", "sense", "para", "tse1", "tse2"],
        "family_priority": ["fire_family", "sense_family", "para_family", "tse_family"],
        "families": {
            "fire_family": ["fire"],
            "sense_family": ["v5", "sense"],
            "para_family": ["para"],
            "tse_family": ["tse1", "tse2"],
        },
    }
    candidates = {
        "fire": "打开灯", "v5": "打开灯", "sense": "打开灯", "para": "关闭灯",
        "tse1": "关闭灯", "tse2": "关闭灯",
    }
    detail = family_vote(candidates, cfg)
    assert detail["winner_text"] == "打开灯"
    assert detail["supporting_family_count"] == 2
    assert detail["second_votes"] == 2


def test_pragmatic_parser_accepts_grounded_keep() -> None:
    raw = json.dumps({
        "speech_act": "command",
        "response_obligation": "execute",
        "grounded_request": "打开卧室灯",
        "decision": "keep",
    }, ensure_ascii=False)
    parsed = parse_pragmatic_output(raw, "请打开卧室灯")
    assert parsed["parse_status"] == "valid"
    assert parsed["effective_action"] == "keep"


def test_pragmatic_parser_rejects_statement() -> None:
    raw = json.dumps({
        "speech_act": "statement",
        "response_obligation": "none",
        "grounded_request": "",
        "decision": "reject",
    }, ensure_ascii=False)
    parsed = parse_pragmatic_output(raw, "本台记者报道新的产业消息")
    assert parsed["parse_status"] == "valid"
    assert parsed["effective_action"] == "reject"


def test_invalid_or_hallucinated_pragmatic_output_fails_open() -> None:
    malformed = parse_pragmatic_output("not json", "打开灯")
    hallucinated = parse_pragmatic_output(json.dumps({
        "speech_act": "command",
        "response_obligation": "execute",
        "grounded_request": "关闭空调",
        "decision": "keep",
    }, ensure_ascii=False), "打开灯")
    assert malformed["effective_action"] == "keep"
    assert hallucinated["effective_action"] == "keep"
    assert malformed["parse_status"] == "invalid_fail_open"


def test_forbidden_scan_is_recursive() -> None:
    assert forbidden_hits([{"row_id": "r", "nested": {"split": "x"}}], {"split"}) == ["split"]
    assert forbidden_hits([{"row_id": "r", "content": "split is only text"}], {"split"}) == []
