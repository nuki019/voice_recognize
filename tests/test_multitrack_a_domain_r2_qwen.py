from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.multitrack_a_domain_r2_qwen import (
    GATES,
    _binary_request_id,
    _forbidden_hits,
    _load_spec,
    build_binary_requests,
    build_selector_requests,
    derive_candidate_row,
)


ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "configs" / "multitrack_a_domain_r2_qwen.json"


def _rep(candidate_id: str, text: str, support: int = 1) -> dict:
    return {
        "candidate_id": candidate_id,
        "text": text,
        "family_support": support,
        "normalized_length": len(text),
    }


def _gate(representatives: list[dict], *, accepted: bool = True) -> dict:
    fixed = representatives[0] if representatives else None
    return {
        "acoustic_accepted": accepted,
        "ambiguous": False,
        "path_margin": None,
        "pools": {
            "full": {
                "representatives": representatives if accepted else [],
                "fixed": {
                    "candidate_id": str(fixed["candidate_id"]) if accepted and fixed else "",
                    "content": str(fixed["text"]) if accepted and fixed else "",
                },
            }
        },
    }


def _row(representatives: list[dict], *, accepted: bool = True, row_id: str = "row_00000000") -> dict:
    return {
        "row_id": row_id,
        "sample_id": "a1_demo",
        "gates": {gate: _gate(representatives, accepted=accepted) for gate in GATES},
    }


def _binary(text: str, decision: str = "keep", parse_status: str = "ok") -> tuple[str, dict]:
    request_id = _binary_request_id("scaffold", text)
    return request_id, {
        "request_id": request_id,
        "status": "ok",
        "parse_status": parse_status,
        "decision": decision,
        "raw_sha256": "A",
    }


class TestADomainR2RestrictedQwen(unittest.TestCase):
    def setUp(self) -> None:
        self.spec, _, _ = _load_spec(SPEC_PATH)
        self.reps = [_rep("cand_A", "把灯打开", 3), _rep("cand_B", "打开客厅灯", 2)]

    def test_protocol_is_scaffold_only_four_gate_family(self) -> None:
        self.assertEqual(self.spec["execution"]["styles"], ["scaffold"])
        self.assertEqual(tuple(self.spec["execution"]["gates"]), GATES)
        self.assertEqual(len(self.spec["candidate_matrix"]), 4)

    def test_binary_exact_text_dedup_across_gates_and_rows(self) -> None:
        requests = build_binary_requests(self.spec, [_row(self.reps), _row(self.reps, row_id="row_00000001")])
        self.assertEqual(len(requests), 2)
        self.assertEqual(len({row["request_id"] for row in requests}), 2)

    def test_binary_prompt_does_not_expose_origin_or_gate_names(self) -> None:
        request = build_binary_requests(self.spec, [_row([_rep("cand_A", "把灯打开")])])[0]
        rendered = json.dumps(request["messages"], ensure_ascii=False)
        for value in ("V5", "FireRed", "SenseVoice", "Paraformer", "G1_high_recall", "top-1", "top-2"):
            self.assertNotIn(value, rendered)

    def test_selector_runs_once_per_gate_only_for_two_valid_keeps(self) -> None:
        responses = dict([_binary("把灯打开", "keep"), _binary("打开客厅灯", "keep")])
        requests = build_selector_requests(self.spec, [_row(self.reps)], "scaffold", responses)
        self.assertEqual(len(requests), 4)
        self.assertEqual({row["gate"] for row in requests}, set(GATES))
        self.assertTrue(all(set(row["allowed_ids"]) == {"cand_A", "cand_B"} for row in requests))

    def test_invalid_binary_suppresses_selector_request(self) -> None:
        responses = dict([
            _binary("把灯打开", "keep"),
            _binary("打开客厅灯", "unknown", "invalid_json"),
        ])
        self.assertEqual(build_selector_requests(self.spec, [_row(self.reps)], "scaffold", responses), [])

    def test_acoustic_rejection_cannot_be_overturned(self) -> None:
        content, trace = derive_candidate_row(
            _row(self.reps, accepted=False), GATES[0], "scaffold", {}, False, {}, False,
        )
        self.assertEqual(content, "")
        self.assertEqual(trace["fallback_reason"], "acoustic_reject")

    def test_zero_keep_rejects_to_empty(self) -> None:
        responses = dict([_binary("把灯打开", "reject"), _binary("打开客厅灯", "reject")])
        content, trace = derive_candidate_row(_row(self.reps), GATES[0], "scaffold", responses, False, {}, False)
        self.assertEqual(content, "")
        self.assertEqual(trace["fallback_reason"], "zero_keep_reject")

    def test_single_keep_copies_existing_candidate_text(self) -> None:
        responses = dict([_binary("把灯打开", "reject"), _binary("打开客厅灯", "keep")])
        content, trace = derive_candidate_row(_row(self.reps), GATES[0], "scaffold", responses, False, {}, False)
        self.assertEqual(content, "打开客厅灯")
        self.assertEqual(trace["output_candidate_id"], "cand_B")

    def test_multi_keep_selector_can_only_choose_allowed_id(self) -> None:
        responses = dict([_binary("把灯打开", "keep"), _binary("打开客厅灯", "keep")])
        request_id = f"sel_scaffold_{GATES[0]}_row_00000000"
        selector = {request_id: {"request_id": request_id, "parse_status": "ok", "decision": "cand_B"}}
        content, trace = derive_candidate_row(
            _row(self.reps), GATES[0], "scaffold", responses, False, selector, False,
        )
        self.assertEqual(content, "打开客厅灯")
        self.assertEqual(trace["fallback_reason"], "selector_existing_id")

    def test_binary_parse_failure_falls_back_to_corresponding_fixed(self) -> None:
        responses = dict([
            _binary("把灯打开", "keep"),
            _binary("打开客厅灯", "unknown", "invalid_json"),
        ])
        content, trace = derive_candidate_row(_row(self.reps), GATES[0], "scaffold", responses, False, {}, False)
        self.assertEqual(content, "把灯打开")
        self.assertEqual(trace["fallback_reason"], "binary_parse_failure_to_fixed")

    def test_selector_parse_failure_falls_back_to_corresponding_fixed(self) -> None:
        responses = dict([_binary("把灯打开", "keep"), _binary("打开客厅灯", "keep")])
        request_id = f"sel_scaffold_{GATES[0]}_row_00000000"
        selector = {request_id: {"request_id": request_id, "parse_status": "invalid_json", "decision": ""}}
        content, trace = derive_candidate_row(
            _row(self.reps), GATES[0], "scaffold", responses, False, selector, False,
        )
        self.assertEqual(content, "把灯打开")
        self.assertEqual(trace["fallback_reason"], "selector_parse_failure_to_fixed")

    def test_global_failure_falls_back_to_corresponding_fixed(self) -> None:
        content, trace = derive_candidate_row(_row(self.reps), GATES[0], "scaffold", {}, True, {}, False)
        self.assertEqual(content, "把灯打开")
        self.assertEqual(trace["fallback_reason"], "global_qwen_failure_to_fixed")

    def test_recursive_forbidden_key_scan(self) -> None:
        forbidden = {"label", "reference", "speaker", "source"}
        self.assertEqual(_forbidden_hits({"safe": [{"label": 1}]}, forbidden), ["label"])
        self.assertEqual(_forbidden_hits({"candidate_id": "cand_A"}, forbidden), [])


if __name__ == "__main__":
    unittest.main()
