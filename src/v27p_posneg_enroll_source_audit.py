"""Source gate for the positive/negative-enrollment TSE implementation.

The pinned upstream checkout is used only as external-source evidence.  No
model checkpoint is downloaded and no contest audio is read.  The method
requires both a positive and a negative enrollment stream, while XH-202615
provides only one wake audio, and the repository has no explicit LICENSE.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "v27p_posneg_enroll_source_gate.json"
SOURCE_ROOT = Path(r"D:\XH-202615_V27p_posneg_source")
OUTPUT_ROOT = Path(r"D:\XH-202615_V27p_posneg_source_gate")
RECEIPT = ROOT / "outputs" / "v27_campaign" / "v27p_posneg_enroll_source_gate_receipt.json"
REPORT = ROOT / "docs" / "v27p_posneg_enroll_source_gate_report_2026-08-12.md"
PINNED_COMMIT = "c8fb49bdd2a25f0753563b2884fd49c2a35ee8e6"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(SOURCE_ROOT), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"git failed: {' '.join(args)}")
    return result.stdout.strip()


def copy_evidence(relative: str) -> dict[str, Any]:
    source = SOURCE_ROOT / relative
    if not source.is_file():
        raise FileNotFoundError(source)
    target = OUTPUT_ROOT / "source_evidence" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    target.write_bytes(source.read_bytes())
    return {"source": str(source), "path": str(target), "bytes": target.stat().st_size, "sha256": sha256_file(target)}


def main() -> None:
    if RECEIPT.exists() or REPORT.exists() or (OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir())):
        raise FileExistsError("V27p positive/negative enrollment artifacts already exist")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(f"pinned source checkout missing: {SOURCE_ROOT}")
    actual_commit = git("rev-parse", "HEAD")
    if actual_commit != PINNED_COMMIT:
        raise RuntimeError(f"source checkout commit {actual_commit} != pinned {PINNED_COMMIT}")
    tree = git("ls-tree", "-r", "--name-only", "HEAD").splitlines()
    tree_set = set(tree)
    readme_path = SOURCE_ROOT / "README.md"
    eval_path = SOURCE_ROOT / "eval_monaural.py"
    readme = readme_path.read_text(encoding="utf-8")
    eval_text = eval_path.read_text(encoding="utf-8")
    evidence = {
        "README.md": copy_evidence("README.md"),
        "eval_monaural.py": copy_evidence("eval_monaural.py"),
    }
    gates = {
        "source_checkout_present": True,
        "fixed_revision": actual_commit == PINNED_COMMIT,
        "positive_negative_enrollment_interface": "pos_example_length" in eval_text and "neg_example_length" in eval_text,
        "single_audio_enrollment_compatible": False,
        "explicit_code_license": any(path.lower() in {"license", "license.txt", "copying"} for path in tree_set),
        "explicit_weight_license": False,
        "fixed_checkpoint_revision": False,
        "checkpoint_sha256_present": False,
        "local_checkpoint_present": False,
        "offline_load": False,
    }
    reasons = [
        "the official evaluation path requires both positive and negative enrollment waveforms; the contest provides only one wake audio",
        "the pinned repository has no LICENSE/COPYING file and GitHub metadata did not provide an explicit code SPDX license",
        "README points to a Hugging Face checkpoint, but weight license, immutable revision, and SHA256 were not sealed",
        "source gate failed before checkpoint download; no external audio smoke or Dataset A shadow is permitted",
    ]
    decision = "NO_GO_V27P_POS_NEG_ENROLL_INPUT_OR_LICENSE_KEEP_V5"
    receipt = {
        "schema_version": 1,
        "protocol_id": config["protocol_id"],
        "artifact_type": "v27p_posneg_enroll_source_gate",
        "candidate_id": config["candidate_id"],
        "status": decision,
        "decision": decision,
        "created_at": utc_now(),
        "dataset_a_accessed": False,
        "src_infer_imported": False,
        "formal_submission_modified": False,
        "weight_downloaded": False,
        "audio_inference_run": False,
        "config": {"path": str(CONFIG), "sha256": sha256_file(CONFIG)},
        "official_code": {
            **config["official_code"],
            "actual_commit": actual_commit,
            "tree_sha256": hashlib.sha256("\n".join(tree).encode("utf-8")).hexdigest().upper(),
            "evidence": evidence,
        },
        "official_weights": config["official_weights"],
        "compatibility": {
            "positive_negative_enrollment_interface": gates["positive_negative_enrollment_interface"],
            "single_audio_enrollment_compatible": False,
            "README_mentions_huggingface_checkpoint": "huggingface.co" in readme.lower(),
        },
        "gates": gates,
        "failure_reasons": reasons,
        "notes": [
            "The method is scientifically relevant to enrollment-conditioned TSE, but its required two-stream enrollment contract is unavailable in the contest input.",
            "No checkpoint was downloaded and no inference was run.",
            "V5 remains the formal submission baseline; historical No-Go receipts are untouched.",
        ],
    }
    atomic_json(RECEIPT, receipt)
    report = [
        "# XH-202615 V27p 正负 enrollment TSE 来源门禁报告",
        "",
        f"日期：{utc_now()}",
        "候选：`V27p_TSE_Pos_Neg_Enroll`",
        "正式提交保持：`run_final.ps1 -Profile v5_post_block`",
        "",
        "## 结论",
        "",
        "```text",
        decision,
        "```",
        "",
        "该方法需要正 enrollment 和负 enrollment 两路音频，通过比较目标人说话与静默片段建立条件。赛题输入只有唤醒音频，没有第二路负 enrollment；同时固定仓库没有明确 LICENSE，权重许可、不可变 revision 和 SHA256 也未封存。",
        "",
        "因此在来源/接口门禁停止，不下载权重、不运行外部音频、不访问 Dataset A、不修改 V5 正式链路。",
        "",
        "## 门禁",
        "",
        "| 门禁 | 结果 |",
        "| --- | --- |",
    ]
    report.extend(f"| {key} | `{value}` |" for key, value in gates.items())
    report.extend(
        [
            "",
            "## 证据",
            "",
            f"- receipt：`{RECEIPT}`",
            f"- fixed source：`{SOURCE_ROOT}`",
            f"- source revision：`{actual_commit}`",
            f"- source evidence：`{OUTPUT_ROOT / 'source_evidence'}`",
            "- 官方 README：`https://github.com/xu-shitong/TSE-through-Positive-Negative-Enroll`",
            "- 官方权重入口：`https://huggingface.co/ShitongXu/TSE-Pos-Neg-Enroll`；未下载",
            "",
        ]
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"status": decision, "gates": gates, "receipt": str(RECEIPT), "report": str(REPORT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
