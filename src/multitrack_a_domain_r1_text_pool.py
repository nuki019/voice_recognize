"""Build the label-free A-domain R1 multi-ASR text pool and fixed baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.multitrack_semantic_r2 import (
    eligible_text,
    normalized_text,
    pair_route,
    sanitize_asr_text,
    text_guard_flags,
)
from src.multitrack_semantic_r3_gate_audit import (
    REPO_ROOT,
    R3Failure,
    WriterLock,
    git_state,
    load_json,
    read_jsonl,
    resolve,
    sha256_file,
    utc_now,
    verify_hash,
    write_json_new,
    write_jsonl_new,
)


DEFAULT_SPEC = REPO_ROOT / "configs" / "multitrack_a_domain_r1_text_pool.json"
TEST_PATH = REPO_ROOT / "tests" / "test_multitrack_a_domain_r1_text_pool.py"
RUNNER_PATH = Path(__file__).resolve()
EXPECTED_ROWS = 1838
MODES = ("carrier_only", "carrier_minus_other")
POOLS = ("track", "full")
ENGINES = ("firered", "sensevoice", "paraformer")
FIXED_CANDIDATES = {
    "C0_carrier_only_track_fixed": ("carrier_only", "track"),
    "C1_carrier_only_full_fixed": ("carrier_only", "full"),
    "C2_carrier_minus_other_track_fixed": ("carrier_minus_other", "track"),
    "C3_carrier_minus_other_full_fixed": ("carrier_minus_other", "full"),
}
RAW_FIELDS = {
    "v5": "v5",
    "raw_firered": "firered_raw",
    "raw_sensevoice": "sensevoice_small",
    "raw_paraformer": "paraformer_large",
}


def _root(spec: Mapping[str, Any]) -> Path:
    return resolve(spec["outputs"]["output_root"])


def _out(spec: Mapping[str, Any], key: str) -> Path:
    return _root(spec) / str(spec["outputs"][key])


def _forbidden_hits(value: Any, forbidden: set[str]) -> list[str]:
    hits: list[str] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).casefold() in forbidden:
                hits.append(str(key))
            hits.extend(_forbidden_hits(child, forbidden))
    elif isinstance(value, (list, tuple)):
        for child in value:
            hits.extend(_forbidden_hits(child, forbidden))
    return hits


def _load_spec(path: str | Path = DEFAULT_SPEC) -> tuple[dict[str, Any], Path, str]:
    spec_path = resolve(path)
    spec = load_json(spec_path)
    if spec.get("artifact_type") != "XH202615_A_DOMAIN_R1_TEXT_POOL_SPEC":
        raise R3Failure("unexpected A-domain text-pool artifact type")
    if spec.get("status") != "PREREGISTERED_AFTER_TRACK_ASR_BEFORE_TEXT_POOL":
        raise R3Failure("A-domain text-pool protocol status drift")
    scope = spec.get("scope", {})
    if int(scope.get("role_key_access", -1)) != 0 or int(scope.get("dataset_a_label_access", -1)) != 0:
        raise R3Failure("A-domain text-pool isolation drift")
    if bool(scope.get("new_CER_RR")) or bool(scope.get("formal_default_modified")):
        raise R3Failure("A-domain text-pool protocol claims a formal result")
    routing = spec.get("text_routing", {})
    if float(routing.get("edit_similarity_threshold", -1)) != 0.80:
        raise R3Failure("text-pool overlap threshold drift")
    if int(routing.get("short_normalized_text_characters", -1)) != 4:
        raise R3Failure("text-pool short-text threshold drift")
    if routing.get("high_overlap_policy") != "deterministic_complete_representative_without_qwen":
        raise R3Failure("text-pool high-overlap policy drift")
    if not bool(routing.get("exact_text_merge")) or not bool(routing.get("raw_candidates_require_acoustic_acceptance")):
        raise R3Failure("text-pool acoustic/merge contract drift")
    priorities = list(map(str, routing.get("origin_priority", [])))
    expected_priorities = [
        "track_firered_top1", "track_sensevoice_top1", "track_paraformer_top1", "v5",
        "raw_firered", "raw_sensevoice", "raw_paraformer", "track_firered_top2",
        "track_sensevoice_top2", "track_paraformer_top2",
    ]
    if priorities != expected_priorities or set(routing.get("family_map", {})) != set(priorities):
        raise R3Failure("text-pool origin priority/family map drift")
    expected_matrix = {
        "C0_carrier_only_track_fixed", "C1_carrier_only_full_fixed",
        "C2_carrier_minus_other_track_fixed", "C3_carrier_minus_other_full_fixed",
        "Q0_carrier_only_full_direct", "Q1_carrier_only_full_scaffold",
        "Q2_carrier_minus_other_full_direct", "Q3_carrier_minus_other_full_scaffold",
    }
    if set(spec.get("candidate_matrix", {})) != expected_matrix:
        raise R3Failure("text-pool candidate matrix drift")
    return spec, spec_path, sha256_file(spec_path)


def _protected(spec: Mapping[str, Any]) -> dict[str, str]:
    actual = {str(path): sha256_file(path) for path in spec["protected_files"]}
    expected = {str(path): str(value).upper() for path, value in spec["protected_files"].items()}
    if actual != expected:
        raise R3Failure("protected file hash drift")
    return actual


def _read_registered_jsonl(info: Mapping[str, Any], label: str) -> list[dict[str, Any]]:
    verify_hash(info["path"], info["sha256"], label)
    rows = read_jsonl(info["path"])
    if len(rows) != int(info["rows"]):
        raise R3Failure(f"{label} row drift: {len(rows)}")
    return rows


def sample_id_from_pair(row: Mapping[str, Any]) -> str:
    wake_sha = str(row.get("wake_sha256") or "").upper()
    command_sha = str(row.get("command_sha256") or "").upper()
    if len(wake_sha) != 64 or len(command_sha) != 64:
        raise R3Failure("paired manifest hash schema drift")
    key = hashlib.sha256((wake_sha + "\x1f" + command_sha).encode("utf-8")).hexdigest().upper()
    return "a1_" + key[:24]


def _load_inputs(spec: Mapping[str, Any]) -> dict[str, Any]:
    inputs = spec["inputs"]
    for name in ("clean_manifest_receipt", "command_match_verify_receipt", "track_asr_verify_receipt"):
        info = inputs[name]
        verify_hash(info["path"], info["sha256"], name)
        receipt = load_json(info["path"])
        if receipt.get("status") != info["required_status"]:
            raise R3Failure(f"{name} status drift")
        if name != "clean_manifest_receipt" and int(receipt.get("dataset_a_label_access", -1)) != 0:
            raise R3Failure(f"{name} label isolation drift")
    verify_hash(inputs["reused_text_core"]["path"], inputs["reused_text_core"]["sha256"], "reused text core")
    paired = _read_registered_jsonl(inputs["paired_manifest"], "paired manifest")
    dev = _read_registered_jsonl(inputs["dev_neutral_manifest"], "dev neutral manifest")
    holdout = _read_registered_jsonl(inputs["holdout_neutral_manifest"], "holdout neutral manifest")
    clean = _read_registered_jsonl(inputs["clean_text_manifest"], "clean text manifest")
    selection = _read_registered_jsonl(inputs["command_selection"], "command-track selection")
    track_asr = _read_registered_jsonl(inputs["track_multi_asr"], "command-track multi-ASR")
    if len(paired) != EXPECTED_ROWS or len(dev) + len(holdout) != EXPECTED_ROWS:
        raise R3Failure("A-domain text-pool expected-row drift")
    row_ids = [str(row.get("row_id") or "") for row in paired]
    expected_row_ids = [f"row_{index:08d}" for index in range(EXPECTED_ROWS)]
    if row_ids != expected_row_ids or len(set(row_ids)) != EXPECTED_ROWS:
        raise R3Failure("paired manifest row order drift")
    if [str(row.get("row_id") or "") for row in clean] != row_ids:
        raise R3Failure("clean text manifest row order drift")
    pair_to_sample = {row_id: sample_id_from_pair(row) for row_id, row in zip(row_ids, paired, strict=True)}
    neutral_ids = [str(row.get("sample_id") or "") for row in dev + holdout]
    if len(set(neutral_ids)) != EXPECTED_ROWS or set(pair_to_sample.values()) != set(neutral_ids):
        raise R3Failure("row/sample neutral alignment drift")
    selection_ids = [str(row.get("sample_id") or "") for row in selection]
    if len(set(selection_ids)) != EXPECTED_ROWS or set(selection_ids) != set(neutral_ids):
        raise R3Failure("command-track selection coverage drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(selection, forbidden) + _forbidden_hits(track_asr, forbidden)))
    if hits:
        raise R3Failure(f"text-pool upstream forbidden fields: {hits}")
    selected_uid_to_sample: dict[str, str] = {}
    for row in selection:
        sample_id = str(row["sample_id"])
        if set(row.get("modes", {})) != set(MODES):
            raise R3Failure("command-track selection mode schema drift")
        for mode_name in MODES:
            mode = row["modes"][mode_name]
            if bool(mode.get("accepted")) and mode.get("top1") is None:
                raise R3Failure("acoustic acceptance without top-1 track")
            if mode.get("top2") is not None and not bool(mode.get("ambiguous")):
                raise R3Failure("top-2 track without ambiguity flag")
            for rank in ("top1", "top2"):
                path = mode.get(rank)
                if path is None:
                    continue
                uid = str(path.get("global_track_uid") or "")
                if not uid:
                    raise R3Failure("selected command track missing UID")
                prior = selected_uid_to_sample.setdefault(uid, sample_id)
                if prior != sample_id:
                    raise R3Failure("selected command track reused across samples")
    asr_by_uid: dict[str, dict[str, Any]] = {}
    for row in track_asr:
        if set(row) != {"global_track_id", "item_id", "statuses", "texts"}:
            raise R3Failure("command-track multi-ASR schema drift")
        uid = str(row["global_track_id"])
        if uid in asr_by_uid:
            raise R3Failure("duplicate command-track multi-ASR UID")
        if set(row["statuses"]) != set(ENGINES) or set(row["texts"]) != set(ENGINES):
            raise R3Failure("command-track engine schema drift")
        if selected_uid_to_sample.get(uid) != str(row["item_id"]):
            raise R3Failure("command-track multi-ASR lineage drift")
        asr_by_uid[uid] = row
    if set(asr_by_uid) != set(selected_uid_to_sample):
        raise R3Failure("command-track multi-ASR selected-track coverage drift")
    required_clean = set(RAW_FIELDS.values())
    for row in clean:
        candidates = row.get("candidates", {})
        if not required_clean.issubset(candidates):
            raise R3Failure("clean text manifest candidate schema drift")
    _protected(spec)
    return {
        "paired": paired,
        "clean": clean,
        "selection_by_sample": {str(row["sample_id"]): row for row in selection},
        "asr_by_uid": asr_by_uid,
        "row_to_sample": pair_to_sample,
        "evidence": {
            "paired_manifest_sha256": sha256_file(resolve(inputs["paired_manifest"]["path"])),
            "clean_text_manifest_sha256": sha256_file(resolve(inputs["clean_text_manifest"]["path"])),
            "command_selection_sha256": sha256_file(resolve(inputs["command_selection"]["path"])),
            "track_multi_asr_sha256": sha256_file(resolve(inputs["track_multi_asr"]["path"])),
            "neutral_rows": len(neutral_ids),
            "selected_track_uids": len(selected_uid_to_sample),
        },
    }


def _origin_priority(spec: Mapping[str, Any], origin: str) -> int:
    priorities = {name: index for index, name in enumerate(spec["text_routing"]["origin_priority"])}
    return int(priorities.get(origin, 9999))


def _candidate(
    spec: Mapping[str, Any], origin: str, value: Any, status: str, *, path_rank: int = 0, track_uid: str = "",
) -> dict[str, Any]:
    text = sanitize_asr_text(value)
    flags = text_guard_flags(text)
    return {
        "origin": origin,
        "family": str(spec["text_routing"]["family_map"][origin]),
        "text": text,
        "status": status,
        "path_rank": int(path_rank),
        "track_uid": track_uid,
        "guard_flags": flags,
        "eligible": bool(not flags and eligible_text(text)),
    }


def build_candidates(
    spec: Mapping[str, Any], mode: Mapping[str, Any], raw_candidates: Mapping[str, Any],
    asr_by_uid: Mapping[str, Mapping[str, Any]], pool: str,
) -> list[dict[str, Any]]:
    if pool not in POOLS:
        raise R3Failure(f"unregistered text pool: {pool}")
    if not bool(mode.get("accepted")):
        return []
    if mode.get("top1") is None:
        raise R3Failure("accepted acoustic mode missing top-1")
    result: list[dict[str, Any]] = []
    for rank_name, rank in (("top1", 1), ("top2", 2)):
        path = mode.get(rank_name)
        if path is None:
            continue
        uid = str(path["global_track_uid"])
        cached = asr_by_uid.get(uid)
        if cached is None:
            raise R3Failure(f"missing track ASR cache: {uid}")
        for engine in ENGINES:
            result.append(_candidate(
                spec,
                f"track_{engine}_{rank_name}",
                cached["texts"].get(engine, ""),
                str(cached["statuses"].get(engine, "error:missing_status")),
                path_rank=rank,
                track_uid=uid,
            ))
    if pool == "full":
        for origin, field in RAW_FIELDS.items():
            result.append(_candidate(spec, origin, raw_candidates.get(field, ""), "ok", path_rank=0))
    return sorted(result, key=lambda row: (_origin_priority(spec, str(row["origin"])), str(row["origin"])))


def _group_representative(group: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    return sorted(
        (dict(row) for row in group["members"]),
        key=lambda row: (_origin_priority(spec, str(row["origin"])), str(row["origin"]), str(row["text"])),
    )[0]


def _complete_group_key(group: Mapping[str, Any], spec: Mapping[str, Any]) -> tuple[Any, ...]:
    representative = group["representative"]
    text = str(representative["text"])
    terminal = int(bool(text) and text[-1] in "。！？!?；;")
    return (
        -int(group["family_support"]),
        -len(normalized_text(text)),
        -terminal,
        _origin_priority(spec, str(representative["origin"])),
        str(group["text_key"]),
    )


def _anonymous_id(
    spec: Mapping[str, Any], row_id: str, mode_name: str, pool: str, text_keys: Sequence[str],
) -> str:
    payload = "\x1f".join([
        str(spec["text_routing"]["anonymous_id_seed"]), row_id, mode_name, pool, *sorted(map(str, text_keys)),
    ])
    return "cand_" + hashlib.sha256(payload.encode("utf-8")).hexdigest().upper()[:12]


def cluster_candidates(
    spec: Mapping[str, Any], row_id: str, mode_name: str, pool: str, candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    eligible = [dict(row) for row in candidates if bool(row.get("eligible"))]
    exact: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        key = normalized_text(row["text"])
        if key:
            exact[key].append(row)
    groups: list[dict[str, Any]] = []
    for key, members in sorted(exact.items()):
        families = sorted({str(row["family"]) for row in members})
        group: dict[str, Any] = {
            "text_key": key,
            "members": members,
            "family_support": len(families),
        }
        group["representative"] = _group_representative(group, spec)
        groups.append(group)
    clusters: list[dict[str, Any]] = []
    for group in groups:
        placed = False
        for cluster in clusters:
            if all(
                pair_route(str(group["representative"]["text"]), str(other["representative"]["text"]), dict(spec))["high_overlap"]
                for other in cluster["groups"]
            ):
                cluster["groups"].append(group)
                placed = True
                break
        if not placed:
            clusters.append({"groups": [group]})
    representatives: list[dict[str, Any]] = []
    serialized_clusters: list[dict[str, Any]] = []
    for cluster in clusters:
        choice = sorted(cluster["groups"], key=lambda value: _complete_group_key(value, spec))[0]
        origins = sorted({str(row["origin"]) for group in cluster["groups"] for row in group["members"]})
        families = sorted({str(row["family"]) for group in cluster["groups"] for row in group["members"]})
        candidate_id = _anonymous_id(spec, row_id, mode_name, pool, [str(group["text_key"]) for group in cluster["groups"]])
        representative = {
            "candidate_id": candidate_id,
            "text": str(choice["representative"]["text"]),
            "family_support": len(families),
            "normalized_length": len(normalized_text(choice["representative"]["text"])),
            "origin_priority": _origin_priority(spec, str(choice["representative"]["origin"])),
        }
        representatives.append(representative)
        serialized_clusters.append({
            "candidate_id": candidate_id,
            "text": representative["text"],
            "family_support": len(families),
            "member_count": sum(len(group["members"]) for group in cluster["groups"]),
            "variant_count": len(cluster["groups"]),
            "relation": "exact_only" if len(cluster["groups"]) == 1 else "high_overlap",
            "origins": origins,
            "variants": [
                {
                    "text": str(group["representative"]["text"]),
                    "family_support": int(group["family_support"]),
                    "origins": sorted(str(row["origin"]) for row in group["members"]),
                }
                for group in sorted(cluster["groups"], key=lambda value: str(value["text_key"]))
            ],
        })
    representatives.sort(key=lambda row: (
        -int(row["family_support"]), -int(row["normalized_length"]), int(row["origin_priority"]), str(row["candidate_id"]),
    ))
    fixed = representatives[0] if representatives else None
    guarded_out = [
        {
            "origin": str(row["origin"]),
            "status": str(row["status"]),
            "guard_flags": list(map(str, row["guard_flags"])),
            "path_rank": int(row["path_rank"]),
        }
        for row in candidates if not bool(row.get("eligible"))
    ]
    return {
        "candidate_count_before_guard": len(candidates),
        "eligible_candidate_count": len(eligible),
        "guarded_out": guarded_out,
        "clusters": serialized_clusters,
        "representatives": [
            {key: value for key, value in row.items() if key != "origin_priority"}
            for row in representatives
        ],
        "fixed": {
            "candidate_id": str(fixed["candidate_id"]) if fixed else "",
            "content": str(fixed["text"]) if fixed else "",
            "selection_policy": "family_support_then_complete_length_then_frozen_origin_priority",
        },
    }


def build_row(
    spec: Mapping[str, Any], row_id: str, sample_id: str, clean_row: Mapping[str, Any],
    selection_row: Mapping[str, Any], asr_by_uid: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if str(clean_row.get("row_id")) != row_id or str(selection_row.get("sample_id")) != sample_id:
        raise R3Failure("text-pool row lineage drift")
    technical_failure = bool(selection_row.get("technical_failure"))
    result: dict[str, Any] = {
        "row_id": row_id,
        "sample_id": sample_id,
        "technical_failure": technical_failure,
        "modes": {},
    }
    raw_candidates = clean_row["candidates"]
    for mode_name in MODES:
        mode = selection_row["modes"][mode_name]
        accepted = bool(mode.get("accepted")) and not technical_failure
        effective_mode = {**mode, "accepted": accepted}
        mode_result = {
            "acoustic_accepted": accepted,
            "ambiguous": bool(mode.get("ambiguous")) if accepted else False,
            "path_margin": mode.get("path_margin"),
            "pools": {},
        }
        for pool in POOLS:
            candidates = build_candidates(spec, effective_mode, raw_candidates, asr_by_uid, pool)
            mode_result["pools"][pool] = cluster_candidates(spec, row_id, mode_name, pool, candidates)
        result["modes"][mode_name] = mode_result
    return result


def audit(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    values = _load_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_TEXT_POOL_AUDIT_RECEIPT",
        "status": "A_DOMAIN_R1_TEXT_POOL_INPUTS_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_path": str(spec_path),
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(values["paired"]),
        "input_evidence": values["evidence"],
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "audit_receipt"), receipt)
    return receipt


def _synthetic_checks(spec: Mapping[str, Any]) -> dict[str, Any]:
    base = {
        "wake_sha256": "A" * 64,
        "command_sha256": "B" * 64,
    }
    sample_id = sample_id_from_pair(base)
    candidates = [
        _candidate(spec, "track_firered_top1", "把灯打开", "ok", path_rank=1, track_uid="g0"),
        _candidate(spec, "track_sensevoice_top1", "把灯打开。", "ok", path_rank=1, track_uid="g0"),
        _candidate(spec, "track_paraformer_top1", "把灯打开", "ok", path_rank=1, track_uid="g0"),
        _candidate(spec, "v5", "把灯关上", "ok"),
    ]
    clustered = cluster_candidates(spec, "row_00000000", "carrier_only", "full", candidates)
    if not sample_id.startswith("a1_") or len(sample_id) != 27:
        raise R3Failure("synthetic sample-id derivation failed")
    if len(clustered["clusters"]) != 2:
        raise R3Failure("synthetic conflict/high-overlap clustering failed")
    if clustered["fixed"]["content"] != "把灯打开":
        raise R3Failure("synthetic family-support fixed selection failed")
    number_conflict = pair_route("把温度调到二十二度", "把温度调到二十三度", dict(spec))
    short_distinct = pair_route("开灯", "关灯", dict(spec))
    if "number" not in number_conflict["conflicts"] or number_conflict["high_overlap"]:
        raise R3Failure("synthetic number conflict failed")
    if not short_distinct["short_text_forces_distinct"] or short_distinct["high_overlap"]:
        raise R3Failure("synthetic short-text separation failed")
    rejected = build_candidates(spec, {"accepted": False}, {field: "打开灯" for field in RAW_FIELDS.values()}, {}, "full")
    if rejected:
        raise R3Failure("synthetic acoustic rejection was bypassed")
    return {
        "sample_id_derivation": True,
        "exact_merge": True,
        "high_overlap_complete_representative": True,
        "number_and_opposite_conflict_split": True,
        "short_text_exact_only": True,
        "acoustic_rejection_cannot_be_bypassed": True,
        "anonymous_candidate_ids": all(str(row["candidate_id"]).startswith("cand_") for row in clustered["representatives"]),
    }


def synthetic_smoke(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    checks = _synthetic_checks(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_TEXT_POOL_SYNTHETIC_SMOKE_RECEIPT",
        "status": "A_DOMAIN_R1_TEXT_POOL_SYNTHETIC_SMOKE_PASSED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "checks": checks,
        "runner_sha256": sha256_file(RUNNER_PATH),
        "test_sha256": sha256_file(TEST_PATH),
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "synthetic_smoke_receipt"), receipt)
    return receipt


def freeze(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, spec_path, spec_sha = _load_spec(path)
    audit_path = _out(spec, "audit_receipt")
    smoke_path = _out(spec, "synthetic_smoke_receipt")
    if not audit_path.is_file() or not smoke_path.is_file():
        raise R3Failure("text-pool audit/synthetic smoke required before freeze")
    audited = load_json(audit_path)
    smoked = load_json(smoke_path)
    runner_sha = sha256_file(RUNNER_PATH)
    test_sha = sha256_file(TEST_PATH)
    for receipt, expected_status in (
        (audited, "A_DOMAIN_R1_TEXT_POOL_INPUTS_VERIFIED"),
        (smoked, "A_DOMAIN_R1_TEXT_POOL_SYNTHETIC_SMOKE_PASSED"),
    ):
        if receipt.get("status") != expected_status or receipt.get("protocol_sha256") != spec_sha:
            raise R3Failure("text-pool pre-freeze receipt drift")
        if receipt.get("runner_sha256") != runner_sha or receipt.get("test_sha256") != test_sha:
            raise R3Failure("text-pool code/test changed after pre-freeze evidence")
    values = _load_inputs(spec)
    receipt = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_TEXT_POOL_FREEZE_RECEIPT",
        "status": "A_DOMAIN_R1_TEXT_POOL_FROZEN_BEFORE_RUN",
        "protocol_id": spec["protocol_id"],
        "protocol_path": str(spec_path),
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "runner_sha256": runner_sha,
        "test_sha256": test_sha,
        "audit_receipt_sha256": sha256_file(audit_path),
        "synthetic_smoke_receipt_sha256": sha256_file(smoke_path),
        "input_evidence": values["evidence"],
        "candidate_matrix": spec["candidate_matrix"],
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
        "git": git_state(),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "freeze_receipt"), receipt)
    return receipt


def _require_frozen(spec: Mapping[str, Any], spec_sha: str) -> dict[str, Any]:
    freeze_path = _out(spec, "freeze_receipt")
    if not freeze_path.is_file():
        raise R3Failure("freeze A-domain text pool before run")
    frozen = load_json(freeze_path)
    if frozen.get("protocol_sha256") != spec_sha:
        raise R3Failure("text-pool frozen protocol drift")
    if frozen.get("runner_sha256") != sha256_file(RUNNER_PATH) or frozen.get("test_sha256") != sha256_file(TEST_PATH):
        raise R3Failure("text-pool frozen runner/test drift")
    return frozen


def _prediction_paths(spec: Mapping[str, Any], candidate_id: str) -> tuple[Path, Path]:
    root = _root(spec) / str(spec["outputs"]["fixed_prediction_root"]) / candidate_id
    return root / "predictions_sealed.jsonl", root / "prediction_seal_receipt.json"


def run(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    values = _load_inputs(spec)
    hypothesis_rows: list[dict[str, Any]] = []
    prediction_rows: dict[str, list[dict[str, str]]] = {name: [] for name in FIXED_CANDIDATES}
    stats: dict[str, Counter[str]] = {f"{mode}/{pool}": Counter() for mode in MODES for pool in POOLS}
    started = time.perf_counter()
    for paired_row, clean_row in zip(values["paired"], values["clean"], strict=True):
        row_id = str(paired_row["row_id"])
        sample_id = str(values["row_to_sample"][row_id])
        selection_row = values["selection_by_sample"][sample_id]
        row = build_row(spec, row_id, sample_id, clean_row, selection_row, values["asr_by_uid"])
        hypothesis_rows.append(row)
        for mode_name in MODES:
            mode = row["modes"][mode_name]
            for pool in POOLS:
                pool_row = mode["pools"][pool]
                counter = stats[f"{mode_name}/{pool}"]
                counter["acoustic_accepted"] += int(mode["acoustic_accepted"])
                counter["nonempty_fixed"] += int(bool(pool_row["fixed"]["content"]))
                counter["low_overlap_rows"] += int(len(pool_row["representatives"]) >= 2)
                counter["guarded_out"] += len(pool_row["guarded_out"])
                counter["eligible_candidates"] += int(pool_row["eligible_candidate_count"])
        for candidate_id, (mode_name, pool) in FIXED_CANDIDATES.items():
            content = str(row["modes"][mode_name]["pools"][pool]["fixed"]["content"])
            prediction_rows[candidate_id].append({"row_id": row_id, "content": content})
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(hypothesis_rows, forbidden)))
    if hits:
        raise R3Failure(f"text-pool forbidden fields: {hits}")
    if len(hypothesis_rows) != EXPECTED_ROWS:
        raise R3Failure("text-pool hypothesis coverage drift")
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        hypothesis_path = _out(spec, "hypothesis_manifest")
        hypothesis_sha = write_jsonl_new(hypothesis_path, hypothesis_rows)
        candidate_outputs: dict[str, Any] = {}
        for candidate_id, rows in prediction_rows.items():
            prediction_path, seal_path = _prediction_paths(spec, candidate_id)
            prediction_sha = write_jsonl_new(prediction_path, rows)
            seal = {
                "schema_version": 1,
                "artifact_type": "XH202615_A_DOMAIN_R1_FIXED_PREDICTION_SEAL_RECEIPT",
                "status": "A_DOMAIN_R1_FIXED_PREDICTION_SEALED",
                "protocol_id": spec["protocol_id"],
                "protocol_sha256": spec_sha,
                "candidate_id": candidate_id,
                "created_at": utc_now(),
                "prediction": {"path": str(prediction_path), "sha256": prediction_sha, "rows": len(rows)},
                "hypothesis_manifest_sha256": hypothesis_sha,
                "nonempty_predictions": sum(bool(row["content"]) for row in rows),
                "role_key_access": 0,
                "dataset_a_label_access": 0,
                "new_CER_RR": False,
                "formal_default_modified": False,
                "protected_files": _protected(spec),
            }
            seal_sha = write_json_new(seal_path, seal)
            candidate_outputs[candidate_id] = {
                "prediction": seal["prediction"],
                "seal_receipt": {"path": str(seal_path), "sha256": seal_sha},
                "nonempty_predictions": seal["nonempty_predictions"],
            }
        receipt = {
            "schema_version": 1,
            "artifact_type": "XH202615_A_DOMAIN_R1_TEXT_POOL_RUN_RECEIPT",
            "status": "A_DOMAIN_R1_TEXT_POOL_COMPLETE",
            "protocol_id": spec["protocol_id"],
            "protocol_sha256": spec_sha,
            "created_at": utc_now(),
            "rows": len(hypothesis_rows),
            "hypothesis_manifest": {"path": str(hypothesis_path), "sha256": hypothesis_sha, "rows": len(hypothesis_rows)},
            "fixed_candidates": candidate_outputs,
            "unlabeled_statistics": {name: dict(counter) for name, counter in stats.items()},
            "forbidden_field_hits": [],
            "runtime_seconds": time.perf_counter() - started,
            "role_key_access": 0,
            "dataset_a_label_access": 0,
            "new_CER_RR": False,
            "formal_default_modified": False,
            "protected_files": _protected(spec),
            "git": git_state(),
        }
        write_json_new(_out(spec, "run_receipt"), receipt)
    return receipt


def verify(path: str | Path = DEFAULT_SPEC) -> dict[str, Any]:
    spec, _, spec_sha = _load_spec(path)
    _require_frozen(spec, spec_sha)
    values = _load_inputs(spec)
    run_path = _out(spec, "run_receipt")
    if not run_path.is_file():
        raise R3Failure("text-pool run receipt missing")
    receipt = load_json(run_path)
    if receipt.get("status") != "A_DOMAIN_R1_TEXT_POOL_COMPLETE" or receipt.get("protocol_sha256") != spec_sha:
        raise R3Failure("text-pool run receipt drift")
    verify_hash(receipt["hypothesis_manifest"]["path"], receipt["hypothesis_manifest"]["sha256"], "text hypotheses")
    hypotheses = read_jsonl(receipt["hypothesis_manifest"]["path"])
    row_ids = [str(row["row_id"]) for row in values["paired"]]
    if [str(row.get("row_id") or "") for row in hypotheses] != row_ids:
        raise R3Failure("text-pool hypothesis order drift")
    forbidden = {str(value).casefold() for value in spec["forbidden_trace_keys"]}
    hits = sorted(set(_forbidden_hits(hypotheses, forbidden)))
    if hits:
        raise R3Failure(f"text-pool forbidden fields: {hits}")
    verified_candidates: dict[str, Any] = {}
    for candidate_id, (mode_name, pool) in FIXED_CANDIDATES.items():
        info = receipt["fixed_candidates"][candidate_id]
        verify_hash(info["prediction"]["path"], info["prediction"]["sha256"], f"{candidate_id} prediction")
        verify_hash(info["seal_receipt"]["path"], info["seal_receipt"]["sha256"], f"{candidate_id} seal")
        seal = load_json(info["seal_receipt"]["path"])
        if seal.get("status") != "A_DOMAIN_R1_FIXED_PREDICTION_SEALED" or seal.get("candidate_id") != candidate_id:
            raise R3Failure(f"{candidate_id} prediction seal drift")
        predictions = read_jsonl(info["prediction"]["path"])
        if len(predictions) != EXPECTED_ROWS or any(set(row) != {"row_id", "content"} for row in predictions):
            raise R3Failure(f"{candidate_id} prediction schema/coverage drift")
        if [str(row["row_id"]) for row in predictions] != row_ids:
            raise R3Failure(f"{candidate_id} prediction order drift")
        expected = [str(row["modes"][mode_name]["pools"][pool]["fixed"]["content"]) for row in hypotheses]
        if [str(row["content"]) for row in predictions] != expected:
            raise R3Failure(f"{candidate_id} prediction/hypothesis mismatch")
        verified_candidates[candidate_id] = {
            "rows": len(predictions),
            "nonempty_predictions": sum(bool(row["content"]) for row in predictions),
            "prediction_sha256": sha256_file(resolve(info["prediction"]["path"])),
        }
    result = {
        "schema_version": 1,
        "artifact_type": "XH202615_A_DOMAIN_R1_TEXT_POOL_VERIFY_RECEIPT",
        "status": "A_DOMAIN_R1_TEXT_POOL_VERIFIED",
        "protocol_id": spec["protocol_id"],
        "protocol_sha256": spec_sha,
        "created_at": utc_now(),
        "rows": len(hypotheses),
        "fixed_candidates": verified_candidates,
        "hypothesis_manifest_sha256": sha256_file(resolve(receipt["hypothesis_manifest"]["path"])),
        "forbidden_field_hits": [],
        "role_key_access": 0,
        "dataset_a_label_access": 0,
        "new_CER_RR": False,
        "formal_default_modified": False,
        "protected_files": _protected(spec),
    }
    with WriterLock(_root(spec), str(spec["outputs"]["writer_lock"])):
        write_json_new(_out(spec, "verify_receipt"), result)
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "synthetic-smoke", "freeze", "run", "verify"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    args = parser.parse_args(argv)
    if args.command == "audit":
        result = audit(args.spec)
    elif args.command == "synthetic-smoke":
        result = synthetic_smoke(args.spec)
    elif args.command == "freeze":
        result = freeze(args.spec)
    elif args.command == "run":
        result = run(args.spec)
    else:
        result = verify(args.spec)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
