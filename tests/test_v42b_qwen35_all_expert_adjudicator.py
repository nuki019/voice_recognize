from __future__ import annotations

from src.v42b_qwen35_all_expert_adjudicator import (
    config,
    correction_allowed,
    extract_json,
    prompt_messages,
    resolve_decision,
    shuffled_sources,
)


def candidates() -> dict[str, str]:
    cfg = config()
    return {source: ("打开卧室灯" if index % 2 else "打开卧室的灯") for index, source in enumerate(cfg["candidate_sources"])}


def test_prompt_hides_source_names_and_preserves_all_slots() -> None:
    cfg = config(); values = candidates(); messages, mapping = prompt_messages(cfg, "row_00000000", values)
    rendered = "\n".join(item["content"] for item in messages)
    assert len(mapping) == 10
    assert all(f"候选{label}" in rendered for label in mapping)
    assert all(source not in rendered for source in cfg["candidate_sources"])


def test_shuffle_is_deterministic_and_row_specific() -> None:
    cfg = config()
    assert shuffled_sources(cfg, "row_00000000") == shuffled_sources(cfg, "row_00000000")
    assert shuffled_sources(cfg, "row_00000000") != shuffled_sources(cfg, "row_00000001")


def test_json_and_fail_closed_decisions() -> None:
    cfg = config(); values = candidates(); _, mapping = prompt_messages(cfg, "row_00000000", values)
    label = next(iter(mapping))
    selected = resolve_decision(cfg, '{"action":"select","choice":"' + label + '"}', mapping, values)
    assert selected["action"] == "select" and selected["content"]
    assert resolve_decision(cfg, "not-json", mapping, values)["action"] == "reject"
    assert extract_json('```json\n{"action":"reject"}\n```') == {"action": "reject"}


def test_correction_guard_blocks_new_number() -> None:
    cfg = config(); values = {source: "空调调到二十二度" for source in cfg["candidate_sources"]}
    assert correction_allowed(cfg, "把空调调到二十二度", values)[0]
    assert not correction_allowed(cfg, "空调调到二十五度", values)[0]
