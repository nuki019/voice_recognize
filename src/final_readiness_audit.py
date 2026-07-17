from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any


EXPECTED_PROFILE = "v5_post_block"
EXPECTED_POST_BLOCK_RULE = "text_len>=11 AND segment_mean_score<=0.28"
REQUIRED_PROFILES = {"v5_post_block", "v42_balanced", "v2_safe", "static_threshold"}

REQUIRED_DOC_PATTERNS = {
    "README.md": [
        ".\\run_preflight.ps1",
        "v5_post_block",
        EXPECTED_POST_BLOCK_RULE,
        "label/cer/ref_chars/识别文本",
        "result.final_cer",
        "-WithLabel -PackageManifest",
        "runtime/validation/submission consistency",
        "package manifest consistency smoke",
        "Git branch/upstream provenance",
    ],
    "docs/final_submission_readiness_audit.md": [
        ".\\run_preflight.ps1",
        "v5_post_block",
        EXPECTED_POST_BLOCK_RULE,
        "label/cer/ref_chars/识别文本",
        "result_final_cer_empty",
        "branch/upstream/ahead/behind",
        "cross-report consistency",
        "src.final_package_manifest_smoke",
        "不再调 V5 post-block 阈值",
    ],
    "docs/final_v4_v5_implementation_report.md": [
        "v5_post_block",
        EXPECTED_POST_BLOCK_RULE,
        "label/cer/ref_chars/识别文本",
        "result.final_cer",
        "-WithLabel -PackageManifest",
        "ahead/behind",
    ],
    "docs/future_version_roadmap.md": [
        "v5_post_block",
        EXPECTED_POST_BLOCK_RULE,
        "label/cer/ref_chars/识别文本",
        "result.final_cer",
        "-PackageManifest",
        "validation/runtime/submission",
    ],
    "docs/v23_faq_compliance_and_blind_input_audit.md": [
        "content mismatch: 0",
        "id mutation mismatch: 0",
        "B strict-final forbidden fields: 0",
        "wake conditioned rows: 1838",
        "V23 通过",
    ],
    "docs/final_test_runbook.md": [
        ".\\run_preflight.ps1",
        "v5_post_block",
        EXPECTED_POST_BLOCK_RULE,
        "不使用 `-WithLabel`，不使用 `-Limit`",
        "src.final_package_manifest_smoke",
        "forbidden_final_field_count == 0",
        "result_final_cer_empty == true",
        "v42_balanced",
        "v2_safe",
        "禁止修改 `run_final.ps1` 的默认 profile",
        "官方真实 B 集当前不在本地工作区",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Static final-submission readiness audit. This does not run inference."
    )
    parser.add_argument("--output", default=None, help="Optional JSON summary path.")
    return parser.parse_args()


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def check(condition: bool, name: str, detail: str = "") -> dict[str, Any]:
    return {"name": name, "ok": bool(condition), "detail": detail}


def audit_run_final() -> list[dict[str, Any]]:
    text = read_text("run_final.ps1")
    default_match = re.search(r'\[string\]\$Profile\s*=\s*"([^"]+)"', text)
    validate_match = re.search(r'\[ValidateSet\(([^)]*)\)\]', text)
    validate_profiles: set[str] = set()
    if validate_match:
        validate_profiles = set(re.findall(r'"([^"]+)"', validate_match.group(1)))
    return [
        check(
            default_match is not None and default_match.group(1) == EXPECTED_PROFILE,
            "run_final.default_profile",
            default_match.group(1) if default_match else "missing",
        ),
        check(
            REQUIRED_PROFILES.issubset(validate_profiles),
            "run_final.validate_set_profiles",
            ",".join(sorted(validate_profiles)),
        ),
        check(
            f'"{EXPECTED_POST_BLOCK_RULE}"' in text,
            "run_final.v5_post_block_rule",
            EXPECTED_POST_BLOCK_RULE,
        ),
        check(
            "-PackageManifest cannot be combined with -WithLabel" in text,
            "run_final.with_label_package_guard",
        ),
        check("Default Python not found" in text, "run_final.default_python_fallback"),
        check("Python executable not found" in text, "run_final.explicit_python_guard"),
        check(
            "--strict-final" in text and "if (-not $WithLabel)" in text,
            "run_final.strict_final_validation_path",
        ),
    ]


def audit_runtime_guard() -> list[dict[str, Any]]:
    guard_text = read_text("src/runtime_guard.py")
    infer_text = read_text("src/infer.py")
    package_text = read_text("src/package_submission.py")
    return [
        check("resolve_runtime_device" in guard_text, "runtime_guard.resolve_runtime_device"),
        check("VOICE_RECOGNIZE_FORCE_CPU_FALLBACK" in guard_text, "runtime_guard.force_cpu_smoke_env"),
        check("cuda_unavailable" in guard_text, "runtime_guard.cuda_unavailable_reason"),
        check("requested_cuda_device_unavailable" in guard_text, "runtime_guard.bad_cuda_index_reason"),
        check("runtime_device = resolve_runtime_device(args.device)" in infer_text, "infer.runtime_device_resolved"),
        check("args.device = runtime_device.effective_device" in infer_text, "infer.effective_device_applied"),
        check("runtime_device.as_report()" in infer_text, "infer.runtime_device_reported"),
        check("stage_seconds" in infer_text, "infer.stage_seconds_reported"),
        check("stage_percent_of_duration" in infer_text, "infer.stage_percent_reported"),
        check("stage_average_s" in infer_text, "infer.stage_average_reported"),
        check('"effective_device"' in package_text, "package_submission.effective_device_compacted"),
        check('"fallback_applied"' in package_text, "package_submission.fallback_applied_compacted"),
        check('"stage_seconds"' in package_text, "package_submission.stage_seconds_compacted"),
    ]


def audit_preflight() -> list[dict[str, Any]]:
    text = read_text("run_preflight.ps1")
    return [
        check("Default Python not found" in text, "preflight.default_python_fallback"),
        check("Python executable not found" in text, "preflight.explicit_python_guard"),
        check("compileall src" in text, "preflight.compileall"),
        check("ParseFile" in text and "run_final.ps1" in text, "preflight.run_final_parse"),
        check("src.final_submission_schema_smoke" in text, "preflight.schema_smoke"),
        check("src.final_package_manifest_smoke" in text, "preflight.package_manifest_smoke"),
        check("src.v23_faq_compliance smoke" in text, "preflight.v23_faq_smoke"),
        check("src.final_readiness_audit" in text, "preflight.static_audit"),
        check("outputs\\final_readiness_static_audit.json" in text, "preflight.default_audit_output"),
    ]


def audit_v5_config() -> list[dict[str, Any]]:
    text = read_text("configs/speaker_aware_v5_post_block.yaml")
    return [
        check("profile: speaker_aware_v5_post_block" in text, "v5_config.profile"),
        check(
            f'post_asr_block_rule: "{EXPECTED_POST_BLOCK_RULE}"' in text,
            "v5_config.post_block_rule",
            EXPECTED_POST_BLOCK_RULE,
        ),
        check("rule_locked: true" in text, "v5_config.rule_locked"),
        check("threshold_tuning_allowed: false" in text, "v5_config.threshold_tuning_disabled"),
        check("replace_default_recommended: true" in text, "v5_config.default_recommended"),
        check("segment_evidence: true" in text, "v5_config.requires_segment_evidence"),
    ]


def audit_package_submission() -> list[dict[str, Any]]:
    text = read_text("src/package_submission.py")
    required = [
        "allow-non-strict-validation",
        "validation report is not strict-final",
        "build_consistency",
        "runtime_rows_match_validation",
        "runtime_output_matches_submission",
        "validation_submission_matches_submission",
        "runtime_input_matches_expected",
        "validation_input_matches_expected",
        "runtime_data_root_matches_expected",
        "validation_data_root_matches_expected",
        "head_tree_matches_upstream",
    ]
    return [check(pattern in text, f"package_submission.{pattern}") for pattern in required]


def audit_validate_submission() -> list[dict[str, Any]]:
    text = read_text("src/validate_submission.py")
    required = [
        'FORBIDDEN_FINAL_FIELDS = {"label", "cer", "ref_chars", "识别文本"}',
        "find_forbidden_fields",
        "strict final submission must leave result.final_cer empty",
        "result_final_cer_empty",
        "result_duration_present",
    ]
    return [check(pattern in text, f"validate_submission.{pattern}") for pattern in required]


def audit_v23() -> list[dict[str, Any]]:
    infer_text = read_text("src/infer.py")
    audit_text = read_text("src/v23_faq_compliance.py")
    required_infer = [
        'processing_keys = [f"row_{index:08d}"',
        'asr_sample = sample if args.asr_backend == "label_oracle" else None',
        '"wake_mode": "wake_all"',
        '"outer_batch_size": 1',
        '"rng_reset_per_asr_call": True',
        '"decision_processing_key_source": "row_index"',
    ]
    required_audit = [
        "full_path_order_label_invariance",
        "id_mutation_content_invariant",
        "b_strict_schema_clean",
        "wake_all_runtime_complete",
        "batch_1_e2e_reported",
        "offline_case_passed",
    ]
    checks = [check(pattern in infer_text, f"v23.infer.{pattern}") for pattern in required_infer]
    checks.extend(check(pattern in audit_text, f"v23.audit.{pattern}") for pattern in required_audit)
    return checks


def audit_docs() -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for path, patterns in REQUIRED_DOC_PATTERNS.items():
        text = read_text(path)
        for pattern in patterns:
            checks.append(check(pattern in text, f"doc.{path}.{pattern}"))
    return checks


def summarize(checks: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [item for item in checks if not item["ok"]]
    return {
        "ok": not failed,
        "checks": len(checks),
        "failed_count": len(failed),
        "failed": failed,
        "checks_detail": checks,
    }


def main() -> None:
    args = parse_args()
    checks = (
        audit_run_final()
        + audit_runtime_guard()
        + audit_preflight()
        + audit_v5_config()
        + audit_validate_submission()
        + audit_package_submission()
        + audit_v23()
        + audit_docs()
    )
    summary = summarize(checks)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["ok", "checks", "failed_count"]}, ensure_ascii=False))
    if not summary["ok"]:
        for item in summary["failed"]:
            print(f"FAIL {item['name']}: {item.get('detail', '')}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
