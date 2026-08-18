from __future__ import annotations

from src.v42a_qwen35_intent_gate import SOURCE_KEYS, config, forbidden_hits, parse_action, prompt_messages


def test_prompt_is_single_text_only_gate() -> None:
    cfg = config()
    messages = prompt_messages(cfg, "打开客厅灯")
    rendered = "\n".join(item["content"] for item in messages)
    assert "打开客厅灯" in rendered
    assert "可执行" in rendered
    assert "完整" in rendered
    assert all(source not in rendered for source in SOURCE_KEYS)


def test_parser_fails_closed() -> None:
    assert parse_action("K") == "K"
    assert parse_action(" K。 ") == "K"
    assert parse_action("R") == "R"
    assert parse_action("KEEP") == "R"
    assert parse_action("我认为是K") == "R"
    assert parse_action("") == "R"


def test_prediction_schema_has_no_label_fields() -> None:
    cfg = config()
    rows = [{"row_id": "row_00000000", "source_outputs": {key: "打开灯" for key in SOURCE_KEYS}, "gate_actions": {key: "K" for key in SOURCE_KEYS}}]
    forbidden = {str(value).lower() for value in cfg["data_boundary"]["neutral_manifest_forbidden_fields"]}
    assert forbidden_hits(rows, forbidden) == []
