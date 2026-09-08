"""Fail-over campaign: one slot at a time, ledger every outcome, Docker at the end.

Does not modify v5_post_block. Does not overwrite 魏凡轶.tar.
A diagnostic only; not Dataset B.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = Path(
    r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
    r"R2G3_failover_campaign_20260828"
)
LEDGER = OUT / "ledger.jsonl"
CHAMPION = OUT / "CHAMPION.json"
PACKAGE = REPO / "submission" / "r2g4_track"

CHAMPION_SEED = {
    "iteration_id": "20260828_firered_no_maxdomain",
    "cer": 0.20342724978973928,
    "rr": 0.9071729957805907,
    "quality_equal": 0.8518728729954257,
    "false_accepts": 44,
    "positive_rejects": 118,
    "error_chars": 1935,
    "includes_w2_cache": True,
    "w2_in_runtime": False,
    "evidence_class": "A_ADAPTED_NOT_B_CLEAN",
    "source": "living_freeze_20260828",
}

KNOWN = [
    ("K01", "funasr_nano_track", "STOP_FUNASR_NANO_TRACK", "subset -155 chars / watch FA +5"),
    ("K02", "sv_pf_consensus", "STOP_CONSENSUS", "1935->1984 error chars"),
    ("K03", "domain_select", "STOP_DOMAIN_HIJACK", "G1 FA 103 or G3 Q worse than no-maxdomain"),
    ("K04", "qwen_open_adjudicator", "NO_GO_V42B", "FA 337 RR 0.29"),
    ("K05", "closed_qwen_select", "SKIP_USER_LOW_ACCEPT", "positive accept too low"),
    ("K06", "campp_segment_firered", "STOP_TSASR", "913->934 error chars"),
    ("K07", "dicow_v33", "STOP_DICOW", "Chinese garbage"),
    ("K08", "qwen3_asr_mix", "STOP_QWEN3ASR", "living freeze"),
    ("K09", "moss_sats", "STOP_SATS", "living freeze"),
    ("K10", "ecapa_min_sv", "STOP_SV_SWAP", "living freeze"),
    ("K11", "wake_12s_crop_no_sep", "STOP_SHORT_WINDOW_HYPOTHESIS_DEAD", "score dropped"),
    ("K12", "wesep_into_image", "NO_GO_V27K_LICENSE", "do not copy into docker"),
    ("K13", "v32_bsrnn_tse", "NO_GO_V32", "external gate"),
    ("K14", "disable_gray_g1", "STOP_RR_TIGHTEN", "false reject explosion"),
    ("K15", "a_tuning_w1_w5_empty_bank", "DISABLED_EMPTY_BANK", "CER 0.92-0.96"),
]

QUEUE = [
    ("S01", "wake_census_cpu", "cpu", 1800),
    ("S02", "mossformer_wake_L_1p2s", "gpu", 21600),
    ("S03", "mossformer_wake_M_1p0s", "gpu", 21600),
    ("S04", "u1_enrollment_only_rescore", "cpu", 10800),
    ("S05", "u2_window_argmax_track", "gpu", 21600),
    ("S06", "mossformer2_tse_if_licensed", "gpu", 21600),
    ("S07", "sepformer_external_if_present", "gpu", 21600),
    ("S08", "command_dualscale_cw2", "gpu", 21600),
    ("S09", "track_paraformer_junk_rescue", "gpu", 14400),
    ("S10", "track_sensevoice_junk_rescue", "gpu", 14400),
    ("S11", "raw_firered_domain_min_060", "cpu", 3600),
    ("S12", "gray_adjacent_1", "cpu", 3600),
    ("S13", "domain_junk_only_no_hijack", "cpu", 3600),
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, timeout=30
        ).strip()
    except Exception:
        return "UNKNOWN"


def append_ledger(row: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ensure_champion() -> dict:
    if not CHAMPION.exists():
        payload = dict(CHAMPION_SEED)
        payload["updated_at"] = utc_now()
        write_json(CHAMPION, payload)
        return payload
    return json.loads(CHAMPION.read_text(encoding="utf-8"))


def ingest_known() -> None:
    ensure_champion()
    for slot_id, name, decision, note in KNOWN:
        folder = OUT / "slots" / f"{slot_id}_{name}"
        receipt = folder / "SKIP_RECEIPT.json"
        if receipt.exists():
            continue
        body = {
            "slot": slot_id,
            "name": name,
            "status": "SKIP_KNOWN",
            "decision": decision,
            "note": note,
            "challenges_champion": False,
            "at": utc_now(),
        }
        write_json(receipt, body)
        append_ledger(body)
        print(f"{slot_id} SKIP_KNOWN {decision}", flush=True)


def slot_dir(slot_id: str, name: str) -> Path:
    return OUT / "slots" / f"{slot_id}_{name}"


def slot_finished(folder: Path) -> bool:
    skip = folder / "SKIP_RECEIPT.json"
    eval_p = folder / "EVAL_RECEIPT.json"
    stop = folder / "STOP_RECEIPT.json"
    if skip.exists() or eval_p.exists():
        return True
    if not stop.exists():
        return False
    try:
        body = json.loads(stop.read_text(encoding="utf-8"))
    except Exception:
        return True
    if body.get("status") == "SLOT_WAITING_IMPLEMENTATION":
        return False
    return True


def mark_waiting(slot_id: str, name: str, reason: str) -> None:
    folder = slot_dir(slot_id, name)
    body = {
        "slot": slot_id,
        "name": name,
        "status": "SLOT_WAITING_IMPLEMENTATION",
        "decision": "FAIL_OVER",
        "reason": reason,
        "challenges_champion": False,
        "at": utc_now(),
        "git_head": git_head(),
    }
    write_json(folder / "STARTED.json", {"slot": slot_id, "at": utc_now(), "git_head": git_head()})
    write_json(folder / "STOP_RECEIPT.json", body)
    append_ledger(body)
    print(f"{slot_id} WAITING -> FAIL_OVER ({reason})", flush=True)


def _run_script(script: str, extra: list[str], timeout: int) -> subprocess.CompletedProcess:
    python = sys.executable
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO)
    return subprocess.run(
        [python, str(REPO / "tools" / script), *extra],
        cwd=str(REPO),
        env=env,
        capture_output=False,
        timeout=timeout,
    )


def run_s01_census() -> None:
    name = "wake_census_cpu"
    folder = slot_dir("S01", name)
    write_json(folder / "STARTED.json", {"slot": "S01", "at": utc_now(), "git_head": git_head()})
    completed = _run_script("r2g3_wake_window_retry.py", ["--census"], 1800)
    census_src = Path(
        r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
        r"R2G3_wake_window_retry_20260828/CENSUS.json"
    )
    ok = completed.returncode == 0 and census_src.exists()
    body = {
        "slot": "S01",
        "name": name,
        "status": "EVAL_OK_NO_CER" if ok else "STOP",
        "decision": "CONTINUE_QUEUE" if ok else "FAIL_OVER",
        "returncode": completed.returncode,
        "census": str(census_src) if census_src.exists() else None,
        "challenges_champion": False,
        "at": utc_now(),
        "champion": ensure_champion(),
    }
    if census_src.exists():
        write_json(folder / "CENSUS.json", json.loads(census_src.read_text(encoding="utf-8")))
    write_json(folder / ("EVAL_RECEIPT.json" if ok else "STOP_RECEIPT.json"), body)
    append_ledger(body)
    print(f"S01 {body['status']}", flush=True)
    if not ok:
        raise SystemExit(1)


def run_s02_l_band() -> None:
    name = "mossformer_wake_L_1p2s"
    folder = slot_dir("S02", name)
    write_json(
        folder / "STARTED.json",
        {"slot": "S02", "at": utc_now(), "git_head": git_head(), "bin": "L"},
    )
    (folder / "COMMAND.txt").write_text(
        "python -m tools.r2g3_wake_window_retry --separate-l\n", encoding="utf-8"
    )
    try:
        completed = _run_script("r2g3_wake_window_retry.py", ["--separate-l"], 21600)
        code = completed.returncode
    except subprocess.TimeoutExpired:
        code = -9
        write_json(folder / "STOP_RECEIPT.json", {"slot": "S02", "status": "TIMEOUT", "at": utc_now()})
        append_ledger({"slot": "S02", "status": "TIMEOUT", "decision": "FAIL_OVER", "at": utc_now()})
        print("S02 TIMEOUT -> FAIL_OVER", flush=True)
        return
    summary_src = Path(
        r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
        r"R2G3_wake_window_retry_20260828/S02_L_SUMMARY.json"
    )
    summary = json.loads(summary_src.read_text(encoding="utf-8")) if summary_src.exists() else {}
    watch = int(summary.get("watch_ge_045") or 0)
    fa_med = summary.get("fa_median")
    fail = code != 0 or not summary_src.exists() or watch >= 8
    body = {
        "slot": "S02",
        "name": name,
        "status": "STOP" if fail else "EVAL_SUBSET",
        "decision": "FAIL_OVER" if fail else "CONTINUE_QUEUE",
        "returncode": code,
        "summary": summary,
        "gate": "watch_ge_045>=8 fail-over; FA median recorded for U1; not Full A",
        "challenges_champion": False,
        "at": utc_now(),
        "champion": ensure_champion(),
    }
    if summary_src.exists():
        write_json(folder / "S02_L_SUMMARY.json", summary)
    write_json(folder / ("STOP_RECEIPT.json" if fail else "EVAL_RECEIPT.json"), body)
    append_ledger(body)
    print(f"S02 {body['status']} fa_median={fa_med} watch_ge_045={watch}", flush=True)
    if fail:
        for skip_id, skip_name in (
            ("S03", "mossformer_wake_M_1p0s"),
            ("S04", "u1_enrollment_only_rescore"),
        ):
            skip_body = {
                "slot": skip_id,
                "name": skip_name,
                "status": "SKIP_PREREQ",
                "decision": "FAIL_OVER",
                "reason": "S02 failed; no new L-band enrollment",
                "at": utc_now(),
            }
            write_json(slot_dir(skip_id, skip_name) / "SKIP_RECEIPT.json", skip_body)
            append_ledger(skip_body)


def run_s03_m_band() -> None:
    name = "mossformer_wake_M_1p0s"
    folder = slot_dir("S03", name)
    write_json(folder / "STARTED.json", {"slot": "S03", "at": utc_now(), "git_head": git_head(), "bin": "M"})
    try:
        completed = _run_script("r2g3_wake_window_retry.py", ["--separate-m"], 21600)
        code = completed.returncode
    except subprocess.TimeoutExpired:
        write_json(folder / "STOP_RECEIPT.json", {"slot": "S03", "status": "TIMEOUT", "decision": "FAIL_OVER", "at": utc_now()})
        append_ledger({"slot": "S03", "status": "TIMEOUT", "decision": "FAIL_OVER", "at": utc_now()})
        return
    summary_src = Path(
        r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
        r"R2G3_wake_window_retry_20260828/S02_M_SUMMARY.json"
    )
    summary = json.loads(summary_src.read_text(encoding="utf-8")) if summary_src.exists() else {}
    fail = code != 0 or not summary_src.exists()
    body = {
        "slot": "S03",
        "name": name,
        "status": "STOP" if fail else "EVAL_SUBSET",
        "decision": "FAIL_OVER" if fail else "CONTINUE_QUEUE",
        "returncode": code,
        "summary": summary,
        "challenges_champion": False,
        "at": utc_now(),
    }
    write_json(folder / ("STOP_RECEIPT.json" if fail else "EVAL_RECEIPT.json"), body)
    append_ledger(body)
    print(f"S03 {body['status']}", flush=True)


def run_s04_u1() -> None:
    name = "u1_enrollment_only_rescore"
    folder = slot_dir("S04", name)
    write_json(folder / "STARTED.json", {"slot": "S04", "at": utc_now(), "git_head": git_head()})
    completed = _run_script("r2g3_wake_window_retry.py", ["--u1"], 1800)
    summary_src = Path(
        r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
        r"R2G3_wake_window_retry_20260828/U1_SUMMARY.json"
    )
    summary = json.loads(summary_src.read_text(encoding="utf-8")) if summary_src.exists() else {}
    fail = completed.returncode != 0 or not summary_src.exists() or summary.get("status") == "STOP"
    body = {
        "slot": "S04",
        "name": name,
        "status": "STOP" if fail else "EVAL_SUBSET",
        "decision": "FAIL_OVER" if fail else "CONTINUE_QUEUE",
        "summary": summary,
        "challenges_champion": False,
        "at": utc_now(),
        "note": "Subset enrollment rescore. Full-A seal not done; champion unchanged.",
    }
    write_json(folder / ("STOP_RECEIPT.json" if fail else "EVAL_RECEIPT.json"), body)
    append_ledger(body)
    print(f"S04 {body['status']} {summary}", flush=True)


def skip_slot(slot_id: str, name: str, reason: str) -> None:
    folder = slot_dir(slot_id, name)
    if slot_finished(folder):
        return
    body = {
        "slot": slot_id,
        "name": name,
        "status": "SKIP",
        "decision": "FAIL_OVER",
        "reason": reason,
        "challenges_champion": False,
        "at": utc_now(),
    }
    write_json(folder / "SKIP_RECEIPT.json", body)
    append_ledger(body)
    print(f"{slot_id} SKIP {reason}", flush=True)


def run_s05_u2() -> None:
    name = "u2_window_argmax_track"
    folder = slot_dir("S05", name)
    write_json(folder / "STARTED.json", {"slot": "S05", "at": utc_now(), "git_head": git_head()})
    try:
        completed = _run_script("r2g3_wake_window_retry.py", ["--u2"], 21600)
        code = completed.returncode
    except subprocess.TimeoutExpired:
        write_json(folder / "STOP_RECEIPT.json", {"slot": "S05", "status": "TIMEOUT", "decision": "FAIL_OVER", "at": utc_now()})
        append_ledger({"slot": "S05", "status": "TIMEOUT", "decision": "FAIL_OVER", "at": utc_now()})
        return
    summary_src = Path(
        r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
        r"R2G3_wake_window_retry_20260828/U2_SUMMARY.json"
    )
    summary = json.loads(summary_src.read_text(encoding="utf-8")) if summary_src.exists() else {}
    fail = code != 0 or not summary_src.exists() or summary.get("status") == "STOP"
    body = {
        "slot": "S05",
        "name": name,
        "status": "STOP" if fail else "EVAL_SUBSET",
        "decision": "FAIL_OVER" if fail else "CONTINUE_QUEUE",
        "summary": summary,
        "challenges_champion": False,
        "at": utc_now(),
    }
    write_json(folder / ("STOP_RECEIPT.json" if fail else "EVAL_RECEIPT.json"), body)
    append_ledger(body)
    print(f"S05 {body['status']} {summary}", flush=True)


def run_s06_skip() -> None:
    skip_slot("S06", "mossformer2_tse_if_licensed", "V27k/license; do not copy TSE into image")


def run_s07_skip() -> None:
    skip_slot("S07", "sepformer_external_if_present", "no licensed SepFormer in submission_models_r2g3")


def run_s08_skip() -> None:
    skip_slot("S08", "command_dualscale_cw2", "S04 enrollment did not become champion")


def run_s09_skip() -> None:
    skip_slot("S09", "track_paraformer_junk_rescue", "no new track ASR; junk already has pool FireRed/raw")


def run_s10_skip() -> None:
    skip_slot("S10", "track_sensevoice_junk_rescue", "no new track ASR; same as S09")


def _maybe_promote(slot_id: str, name: str, summary: dict) -> None:
    champion = ensure_champion()
    fa = int(summary.get("false_accepts") or 99)
    q = float(summary.get("quality") or 0)
    err = int(summary.get("error_chars") or 10**9)
    if fa > 47:
        return
    if q <= float(champion["quality_equal"]):
        return
    if err >= int(champion["error_chars"]) and fa >= int(champion["false_accepts"]):
        return
    payload = dict(champion)
    payload.update(
        {
            "iteration_id": f"failover_{slot_id}_{name}",
            "cer": summary.get("cer"),
            "rr": summary.get("rr"),
            "quality_equal": q,
            "false_accepts": fa,
            "error_chars": err,
            "positive_rejects": summary.get("positive_rejects"),
            "updated_at": utc_now(),
            "source": slot_id,
            "includes_w2_cache": True,
        }
    )
    write_json(CHAMPION, payload)
    append_ledger({"event": "champion_replaced", "slot": slot_id, "champion": payload})
    print(f"CHAMPION <- {slot_id} Q={q} FA={fa}", flush=True)


def run_rule_slot(slot_id: str, name: str, flag: str, eval_name: str) -> None:
    folder = slot_dir(slot_id, name)
    write_json(folder / "STARTED.json", {"slot": slot_id, "at": utc_now(), "git_head": git_head()})
    completed = _run_script("r2g3_failover_rule_replay.py", [flag], 1800)
    src = Path(
        r"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE/diagnostics/"
        r"R2G3_failover_campaign_20260828/rule_replay"
    ) / f"{eval_name}_EVAL.json"
    summary = json.loads(src.read_text(encoding="utf-8")) if src.exists() else {}
    fail = completed.returncode != 0 or not src.exists()
    if not fail:
        _maybe_promote(slot_id, name, summary)
    body = {
        "slot": slot_id,
        "name": name,
        "status": "STOP" if fail else "EVAL_FULL_A_CACHE",
        "decision": "FAIL_OVER" if fail else "CONTINUE_QUEUE",
        "summary": summary,
        "challenges_champion": True,
        "at": utc_now(),
        "evidence_class": "A_ADAPTED_CACHE_REPLAY_NOT_B",
    }
    write_json(folder / ("STOP_RECEIPT.json" if fail else "EVAL_RECEIPT.json"), body)
    append_ledger(body)
    print(f"{slot_id} {body['status']} {summary}", flush=True)


def run_s11() -> None:
    run_rule_slot("S11", "raw_firered_domain_min_060", "--s11", "s11_raw_min_060")


def run_s12() -> None:
    run_rule_slot("S12", "gray_adjacent_1", "--s12", "s12_gray_adj_1")


def run_s13() -> None:
    skip_slot("S13", "domain_junk_only_no_hijack", "already champion: domain_select=false")


def run_queue() -> None:
    ensure_champion()
    ingest_known()
    handlers = {
        "S01": run_s01_census,
        "S02": run_s02_l_band,
        "S03": run_s03_m_band,
        "S04": run_s04_u1,
        "S05": run_s05_u2,
        "S06": run_s06_skip,
        "S07": run_s07_skip,
        "S08": run_s08_skip,
        "S09": run_s09_skip,
        "S10": run_s10_skip,
        "S11": run_s11,
        "S12": run_s12,
        "S13": run_s13,
    }
    for slot_id, name, _kind, _timeout in QUEUE:
        folder = slot_dir(slot_id, name)
        if slot_finished(folder):
            print(f"{slot_id} already finished, skip", flush=True)
            continue
        handler = handlers.get(slot_id)
        if handler is None:
            mark_waiting(
                slot_id,
                name,
                "executor not wired yet; stop here so later slots are not fake-failed",
            )
            print(
                f"campaign paused at {slot_id}; implement this slot then --run again. "
                "Use --finalize-docker anytime to pack the current champion.",
                flush=True,
            )
            return
        handler()
    print("queue exhausted; champion unchanged unless S11/S12 promoted", flush=True)


def finalize_docker(skip_gpu: bool = False) -> None:
    ensure_champion()
    ingest_known()
    champion = json.loads(CHAMPION.read_text(encoding="utf-8"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    applicant = f"魏凡轶_failover_{stamp}"
    image = f"r2g3-track:20260828-failover-{stamp}"
    started = utc_now()
    log_path = OUT / "docker_finalize.log"
    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(PACKAGE / "build_image.ps1"),
        "-ApplicantName",
        applicant,
        "-ImageTag",
        image,
    ]
    model_root = os.environ.get("MODEL_ROOT", r"D:\XH-202615_submission_models_r2g3")
    if Path(model_root).is_dir():
        cmd.extend(["-ModelRoot", model_root])
    env = os.environ.copy()
    env["APPLICANT_NAME"] = applicant
    env["IMAGE_TAG"] = image
    write_json(
        OUT / "DOCKER_STARTED.json",
        {"at": started, "cmd": cmd, "champion": champion, "skip_gpu": skip_gpu},
    )
    print("docker:", " ".join(cmd), flush=True)
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(PACKAGE),
            env=env,
            capture_output=True,
            text=True,
            timeout=8 * 3600,
        )
        log_path.write_text(
            (completed.stdout or "") + "\n--- stderr ---\n" + (completed.stderr or ""),
            encoding="utf-8",
        )
        tar_path = PACKAGE / f"{applicant}.tar"
        close = {
            "status": "DOCKER_OK" if completed.returncode == 0 else "DOCKER_FAIL",
            "returncode": completed.returncode,
            "at": utc_now(),
            "started_at": started,
            "image": image,
            "tar": str(tar_path) if tar_path.exists() else None,
            "tar_bytes": tar_path.stat().st_size if tar_path.exists() else None,
            "champion": champion,
            "overwrote_legacy_tar": False,
            "legacy_tar_protected": str(PACKAGE / "魏凡轶.tar"),
        }
    except subprocess.TimeoutExpired:
        close = {
            "status": "DOCKER_FAIL",
            "returncode": None,
            "reason": "timeout",
            "at": utc_now(),
            "champion": champion,
        }
    write_json(OUT / "CAMPAIGN_CLOSE.json", close)
    append_ledger({"event": "finalize_docker", **close})
    print(json.dumps(close, ensure_ascii=False, indent=2), flush=True)
    if close.get("status") != "DOCKER_OK":
        raise SystemExit(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest-known", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--finalize-docker", action="store_true")
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args()
    if not (args.ingest_known or args.run or args.finalize_docker):
        parser.error("need --ingest-known and/or --run and/or --finalize-docker")
    if args.ingest_known:
        ingest_known()
    if args.run:
        run_queue()
    if args.finalize_docker:
        finalize_docker(skip_gpu=args.skip_gpu)


if __name__ == "__main__":
    main()
