"""One sealed Dataset-A shadow for the finite V32 checkpoint set."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf
import torch

import src.v32_bsrnn_tse_external as base
from src.metrics import cer_counts, normalize_text
from src.v30_waketrack_p0l_separated_asr import prepare_firered, transcribe_batch
from src.v32b_bsrnn_tse_capacity_recovery import GatedBandSplitTSE


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = REPO_ROOT / "configs" / "v32d_all_models_a_shadow_protocol.json"
FORBIDDEN = {"split", "reference", "reference_text", "label", "cer", "pos", "neg"}


def resolve(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def resolve_neutral_audio(protocol: dict[str, Any], value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    manifest_root = resolve(protocol["a_neutral_inputs"]["paired_manifest"]).parent
    return (manifest_root / path).resolve()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        raise RuntimeError(f"refusing to overwrite frozen artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".partial.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            if set(row) & FORBIDDEN:
                raise RuntimeError(f"forbidden raw field: {set(row) & FORBIDDEN}")
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def verify(protocol: dict[str, Any], labels: bool = False) -> None:
    groups = [protocol["a_neutral_inputs"]]
    if labels:
        groups.append(protocol["a_labels_after_seal"])
    for group in groups:
        for key, value in group.items():
            if key.endswith("_sha256"):
                continue
            expected_key = key + "_sha256"
            if expected_key not in group:
                continue
            path = resolve(value)
            actual = base.sha256_file(path)
            if actual != group[expected_key]:
                raise RuntimeError(f"input hash mismatch: {key}: {actual}")
    for name, spec in protocol["frozen_candidates"].items():
        if "checkpoint" in spec:
            path = Path(spec["checkpoint"]).resolve()
            if base.sha256_file(path) != spec["checkpoint_sha256"]:
                raise RuntimeError(f"checkpoint hash mismatch: {name}")
    for relative, expected in protocol["protected_files"].items():
        if base.sha256_file(REPO_ROOT / relative) != expected:
            raise RuntimeError(f"protected file changed: {relative}")


def candidate_names(protocol: dict[str, Any]) -> list[str]:
    return [name for name, spec in protocol["frozen_candidates"].items() if "checkpoint" in spec]


def prepare(protocol_path: Path) -> dict[str, Any]:
    protocol = base.read_json(protocol_path); verify(protocol, labels=False)
    root = Path(protocol["output"]["root"]).resolve(); path = root / protocol["output"]["prepare_receipt"]
    if path.exists(): return base.read_json(path)
    rows = read_jsonl(resolve(protocol["a_neutral_inputs"]["paired_manifest"]))
    v5 = read_jsonl(resolve(protocol["a_neutral_inputs"]["v5_neutral"]))
    original = read_jsonl(resolve(protocol["a_neutral_inputs"]["firered_original_raw"]))
    with np.load(resolve(protocol["a_neutral_inputs"]["wake_embeddings"]), allow_pickle=False) as payload:
        embedding_ids = [str(value) for value in payload["row_ids"].tolist()]
        embedding_shape = list(payload["embeddings"].shape)
    ids = [str(row["row_id"]) for row in rows]
    if len(ids) != 1838 or len(set(ids)) != 1838 or embedding_ids != ids:
        raise RuntimeError("neutral manifest / wake embedding row mismatch")
    if [str(row["row_id"]) for row in v5] != ids or [str(row["row_id"]) for row in original] != ids:
        raise RuntimeError("frozen V5/FireRed row order mismatch")
    for row in rows:
        for field, digest_field in (("wake_audio_path", "wake_sha256"), ("command_audio_path", "command_sha256")):
            audio_path = resolve_neutral_audio(protocol, str(row[field]))
            if not audio_path.is_file() or base.sha256_file(audio_path) != str(row[digest_field]):
                raise RuntimeError(f"neutral audio mismatch: {row['row_id']}:{field}")
    receipt = {
        "schema_version": 1, "artifact_type": "V32D_A_PREPARE_RECEIPT", "created_at": base.utc_now(),
        "status": "V32D_A_CANDIDATES_FROZEN", "rows": len(rows), "candidate_names": candidate_names(protocol),
        "wake_embedding_shape": embedding_shape, "labels_read": 0, "protocol_sha256": base.sha256_file(protocol_path),
        "runner_sha256": base.sha256_file(Path(__file__).resolve()),
    }
    base.atomic_write_json(path, receipt); return receipt


def load_audio(path: Path, cfg: dict[str, Any]) -> tuple[np.ndarray, float]:
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2: audio = audio.mean(axis=1)
    if rate != int(cfg["sample_rate_hz"]): raise RuntimeError(f"unexpected sample rate: {path}: {rate}")
    if cfg["subtract_mean"]: audio = audio - float(audio.mean())
    rms = float(np.sqrt(np.mean(audio * audio) + 1e-10))
    if rms > 1e-6: audio = audio * (float(cfg["active_rms"]) / rms)
    lead = int(round(float(cfg["prepend_seconds"]) * rate))
    return np.pad(audio, (lead, 0)).astype(np.float32), rms


def instantiate(spec: dict[str, Any], device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = torch.load(Path(spec["checkpoint"]), map_location=device, weights_only=False)
    config = checkpoint["model_config"]
    model = base.CleanRoomBandSplitTSE(config) if spec["model_class"] == "CleanRoomBandSplitTSE" else GatedBandSplitTSE(config)
    model.load_state_dict(checkpoint["model_state"]); model.to(device).eval()
    return model, checkpoint


@torch.inference_mode()
def separate_candidate(protocol: dict[str, Any], name: str, rows: list[dict[str, Any]], embeddings: dict[str, np.ndarray]) -> dict[str, Any]:
    root = Path(protocol["output"]["root"]).resolve() / name
    receipt_path = root / "TSE_RAW_RECEIPT.json"
    if receipt_path.exists(): return base.read_json(receipt_path)
    cfg = protocol["tse_inference"]; spec = protocol["frozen_candidates"][name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = instantiate(spec, device)
    wav_root = root / "wav"; wav_root.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda row: (float(row["command_duration_s"]), str(row["row_id"])))
    preferred_batch_size = int(cfg["batch_size"]); output_rows: list[dict[str, Any]] = []
    started = time.perf_counter(); latencies: list[float] = []; batch_histogram: Counter[int] = Counter(); oom_retries = 0
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    offset = 0
    while offset < len(ordered):
        next_duration = float(ordered[offset]["command_duration_s"])
        proactive_limit = preferred_batch_size
        if spec["model_class"] == "GatedBandSplitTSE" and next_duration > 8.0:
            proactive_limit = 1
        elif spec["model_class"] == "GatedBandSplitTSE" and next_duration > 6.0:
            proactive_limit = 2
        size = min(proactive_limit, len(ordered) - offset)
        while True:
            current = ordered[offset:offset + size]
            loaded = [load_audio(resolve_neutral_audio(protocol, str(row["command_audio_path"])), cfg) for row in current]
            lengths = [audio.size for audio, _ in loaded]; maximum = max(lengths)
            matrix = np.stack([np.pad(audio, (0, maximum - audio.size)) for audio, _ in loaded])
            embedding = np.stack([embeddings[str(row["row_id"])] for row in current])
            batch_started = time.perf_counter()
            try:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    output = model(torch.from_numpy(matrix).to(device), torch.from_numpy(embedding).to(device))
                if torch.cuda.is_available(): torch.cuda.synchronize()
                break
            except Exception as exc:
                message = f"{type(exc).__name__}:{exc}".lower()
                if "out of memory" not in message and "memoryallocation" not in message:
                    raise
                oom_retries += 1
                del matrix, embedding
                gc.collect(); torch.cuda.empty_cache()
                if size <= 1:
                    raise
                size = max(1, size // 2)
        elapsed = time.perf_counter() - batch_started; batch_histogram[size] += 1
        probability = torch.sigmoid(output["presence_logits"]).float().cpu().numpy()
        enhanced = output["enhanced"].float().cpu().numpy()
        lead = int(round(float(cfg["prepend_seconds"]) * int(cfg["sample_rate_hz"])))
        for index, row in enumerate(current):
            original_samples = lengths[index] - lead
            audio = enhanced[index, lead:lead + original_samples]
            input_rms = loaded[index][1]
            if cfg["restore_original_rms"] and input_rms > 1e-6: audio = audio * (input_rms / float(cfg["active_rms"]))
            peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            if peak > float(cfg["peak_limit"]): audio *= float(cfg["peak_limit"]) / peak
            destination = wav_root / f"{row['row_id']}.wav"
            sf.write(destination, audio, int(cfg["sample_rate_hz"]), subtype=str(cfg["pcm_subtype"]))
            item = {
                "row_id": str(row["row_id"]), "audio_path": str(destination), "audio_sha256": base.sha256_file(destination),
                "audio_samples": int(audio.size), "presence_probability": float(probability[index]),
                "output_rms": float(np.sqrt(np.mean(audio * audio) + 1e-10)), "tse_latency_ms_amortized": elapsed * 1000.0 / len(current),
            }
            output_rows.append(item); latencies.append(item["tse_latency_ms_amortized"])
        offset += size
        del output, matrix, embedding
        if len(output_rows) % 200 < size: print(f"{name} TSE {len(output_rows)}/{len(rows)}", flush=True)
    output_rows.sort(key=lambda row: row["row_id"])
    manifest_path = root / "tse_raw.jsonl"; atomic_jsonl(manifest_path, output_rows)
    receipt = {
        "schema_version": 1, "artifact_type": "V32D_TSE_RAW_RECEIPT", "created_at": base.utc_now(), "status": "V32D_TSE_RAW_SEALED",
        "candidate": name, "checkpoint_epoch": int(checkpoint["epoch"]), "rows": len(output_rows), "raw_path": str(manifest_path), "raw_sha256": base.sha256_file(manifest_path),
        "runtime_seconds": time.perf_counter() - started, "latency_ms": {"mean": float(np.mean(latencies)), "p50": float(np.quantile(latencies, .5)), "p95": float(np.quantile(latencies, .95))},
        "peak_vram_allocated_mb": torch.cuda.max_memory_allocated()/1048576 if torch.cuda.is_available() else None,
        "peak_vram_reserved_mb": torch.cuda.max_memory_reserved()/1048576 if torch.cuda.is_available() else None,
        "preferred_batch_size": preferred_batch_size, "batch_histogram": {str(key): value for key, value in sorted(batch_histogram.items())},
        "oom_retries": oom_retries, "labels_read": 0, "checkpoint_sha256": spec["checkpoint_sha256"],
    }
    base.atomic_write_json(receipt_path, receipt); del model; gc.collect(); torch.cuda.empty_cache(); return receipt


def separate(protocol_path: Path) -> dict[str, Any]:
    protocol = base.read_json(protocol_path); verify(protocol, labels=False); prepare(protocol_path)
    rows = read_jsonl(resolve(protocol["a_neutral_inputs"]["paired_manifest"]))
    with np.load(resolve(protocol["a_neutral_inputs"]["wake_embeddings"]), allow_pickle=False) as payload:
        embeddings = {str(row_id): vector.astype(np.float32) for row_id, vector in zip(payload["row_ids"].tolist(), payload["embeddings"], strict=True)}
    receipts = {}
    for name in candidate_names(protocol): receipts[name] = separate_candidate(protocol, name, rows, embeddings)
    return {"status": "V32D_ALL_TSE_RAW_SEALED", "candidates": receipts}


def transcribe(protocol_path: Path) -> dict[str, Any]:
    protocol = base.read_json(protocol_path); verify(protocol, labels=False)
    root = Path(protocol["output"]["root"]).resolve(); names = candidate_names(protocol)
    missing = [name for name in names if not (root / name / "FIRERED_RAW_RECEIPT.json").exists()]
    if not missing: return {name: base.read_json(root / name / "FIRERED_RAW_RECEIPT.json") for name in names}
    if not torch.cuda.is_available(): raise RuntimeError("FireRed requires CUDA")
    cfg = protocol["firered"]; prepare_firered(Path(cfg["code_root"]))
    from fireredasr2.asr import FireRedAsr2, FireRedAsr2Config
    model = FireRedAsr2.from_pretrained("aed", cfg["model_root"], FireRedAsr2Config(**cfg["decode"]))
    smoke = model.transcribe(["warmup"], [cfg["smoke_wav"]])
    if not smoke or str(smoke[0].get("text", "")) != "你好世界": raise RuntimeError(f"FireRed smoke failed: {smoke}")
    receipts = {}
    for name in names:
        receipt_path = root / name / "FIRERED_RAW_RECEIPT.json"
        if receipt_path.exists(): receipts[name] = base.read_json(receipt_path); continue
        manifest = read_jsonl(root / name / "tse_raw.jsonl")
        ids = [str(row["row_id"]) for row in manifest]; paths = [str(row["audio_path"]) for row in manifest]
        raw: list[dict[str, Any]] = []; usage: Counter[int] = Counter(); started = time.perf_counter(); latencies=[]
        candidates = [int(cfg["preferred_batch_size"])] + [int(value) for value in cfg["fallback_batch_sizes"]]
        block = max(candidates) * 8
        for offset in range(0, len(ids), block):
            block_started=time.perf_counter(); values, used = transcribe_batch(model, ids[offset:offset+block], paths[offset:offset+block], candidates)
            torch.cuda.synchronize(); elapsed=time.perf_counter()-block_started
            for value in used: usage[value]+=1
            per_row=elapsed*1000.0/len(values)
            for row_id, value in zip(ids[offset:offset+block], values, strict=True):
                raw.append({"row_id": row_id, "text": str(value.get("text", "")), "status": "ok", "asr_latency_ms_amortized": per_row})
                latencies.append(per_row)
            print(f"{name} FireRed {len(raw)}/{len(ids)}", flush=True)
        raw_path=root/name/"firered_raw.jsonl"; atomic_jsonl(raw_path,raw)
        receipt={"schema_version":1,"artifact_type":"V32D_FIRERED_RAW_RECEIPT","created_at":base.utc_now(),"status":"V32D_FIRERED_RAW_SEALED","candidate":name,"rows":len(raw),"raw_path":str(raw_path),"raw_sha256":base.sha256_file(raw_path),"runtime_seconds":time.perf_counter()-started,"latency_ms":{"mean":float(np.mean(latencies)),"p50":float(np.quantile(latencies,.5)),"p95":float(np.quantile(latencies,.95))},"microbatch_histogram":dict(usage),"labels_read":0}
        base.atomic_write_json(receipt_path,receipt); receipts[name]=receipt
    del model; gc.collect(); torch.cuda.empty_cache(); return receipts


def seal(protocol_path: Path) -> dict[str, Any]:
    protocol=base.read_json(protocol_path); verify(protocol,labels=False); root=Path(protocol["output"]["root"]).resolve()
    receipt_path=root/protocol["output"]["prediction_seal_receipt"]
    if receipt_path.exists(): return base.read_json(receipt_path)
    neutral=read_jsonl(resolve(protocol["a_neutral_inputs"]["paired_manifest"])); ids=[str(row["row_id"]) for row in neutral]
    v5={str(row["row_id"]):str(row["v5_text"]) for row in read_jsonl(resolve(protocol["a_neutral_inputs"]["v5_neutral"]))}
    original={str(row["row_id"]):str(row["text"]) for row in read_jsonl(resolve(protocol["a_neutral_inputs"]["firered_original_raw"]))}
    tse={}; asr={}
    for name in candidate_names(protocol):
        tse[name]={str(row["row_id"]):row for row in read_jsonl(root/name/"tse_raw.jsonl")}
        asr[name]={str(row["row_id"]):str(row["text"]) for row in read_jsonl(root/name/"firered_raw.jsonl")}
    rows=[]
    for row_id in ids:
        item={"row_id":row_id,"v5":v5[row_id],"firered_original":original[row_id]}
        for name in candidate_names(protocol):
            item[name+"__text"]=asr[name][row_id]; item[name+"__presence_probability"]=float(tse[name][row_id]["presence_probability"])
        rows.append(item)
    path=root/protocol["output"]["prediction_seal"]; atomic_jsonl(path,rows)
    receipt={"schema_version":1,"artifact_type":"V32D_A_PREDICTION_SEAL_RECEIPT","created_at":base.utc_now(),"status":"V32D_A_PREDICTIONS_SEALED","rows":len(rows),"candidate_fields":sorted(rows[0]),"prediction_path":str(path),"prediction_sha256":base.sha256_file(path),"labels_read":0,"protocol_sha256":base.sha256_file(protocol_path),"runner_sha256":base.sha256_file(Path(__file__).resolve())}
    base.atomic_write_json(receipt_path,receipt); return receipt


def metric(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    errors=chars=false_accepts=exact=accepted=0
    for row in rows:
        hypothesis=str(row[field] or "")
        if row["split"]=="pos":
            e,c=cer_counts(str(row["reference_text"]),hypothesis); errors+=e; chars+=c
            exact+=int(normalize_text(str(row["reference_text"]))==normalize_text(hypothesis)); accepted+=int(bool(normalize_text(hypothesis)))
        else: false_accepts+=int(bool(normalize_text(hypothesis)))
    cer=errors/max(1,chars); rr=1.0-false_accepts/474.0
    return {"errors":errors,"ref_chars":chars,"cer":cer,"rr":rr,"false_accepts":false_accepts,"exact_match":exact,"accepted_positive":accepted,"quality_equal":0.5*(1.0-cer)+0.5*rr}


def bootstrap(rows: list[dict[str, Any]], field: str, iterations: int, seed: int) -> dict[str, Any]:
    groups: defaultdict[str,list[dict[str,Any]]]=defaultdict(list)
    for row in rows: groups[str(row["cluster_id"])].append(row)
    keys=sorted(groups); rng=np.random.default_rng(seed); deltas=[]
    for _ in range(iterations):
        sampled=rng.choice(keys,size=len(keys),replace=True); base_errors=cand_errors=chars=base_fa=cand_fa=neg=0
        for key in sampled:
            for row in groups[str(key)]:
                if row["split"]=="pos":
                    be,c=cer_counts(str(row["reference_text"]),str(row["v5"])); ce,_=cer_counts(str(row["reference_text"]),str(row[field])); base_errors+=be; cand_errors+=ce; chars+=c
                else:
                    neg+=1; base_fa+=int(bool(normalize_text(str(row["v5"])))); cand_fa+=int(bool(normalize_text(str(row[field]))))
        if chars and neg:
            bq=.5*(1-base_errors/chars)+.5*(1-base_fa/neg); cq=.5*(1-cand_errors/chars)+.5*(1-cand_fa/neg); deltas.append(cq-bq)
    return {"iterations":len(deltas),"quality_delta_mean":float(np.mean(deltas)),"quality_delta_ci95":[float(np.quantile(deltas,.025)),float(np.quantile(deltas,.975))],"p_one_sided_le_zero":float(np.mean(np.asarray(deltas)<=0))}


def evaluate(protocol_path: Path) -> dict[str, Any]:
    protocol=base.read_json(protocol_path); root=Path(protocol["output"]["root"]).resolve(); seal_receipt=root/protocol["output"]["prediction_seal_receipt"]
    if not seal_receipt.exists(): raise RuntimeError("prediction seal missing")
    verify(protocol,labels=True); receipt_path=root/protocol["output"]["evaluation_receipt"]
    if receipt_path.exists(): return base.read_json(receipt_path)
    predictions={str(row["row_id"]):row for row in read_jsonl(root/protocol["output"]["prediction_seal"])}
    keys=read_jsonl(resolve(protocol["a_labels_after_seal"]["evaluation_key"])); clusters={str(row["row_id"]):str(row["cluster_id"]) for row in read_jsonl(resolve(protocol["a_labels_after_seal"]["cluster_assignments"]))}
    threshold=float(protocol["tse_inference"]["presence_threshold"]); rows=[]; fields=["v5","firered_original"]
    for key in keys:
        row_id=str(key["row_id"]); prediction=predictions[row_id]
        row={"row_id":row_id,"split":str(key["split"]),"reference_text":key.get("reference_text"),"cluster_id":clusters[row_id],"v5":prediction["v5"],"firered_original":prediction["firered_original"]}
        for name in candidate_names(protocol):
            direct=name+"__direct"; gated=name+"__presence_ge_0p5"; text=str(prediction[name+"__text"]); probability=float(prediction[name+"__presence_probability"])
            row[direct]=text; row[gated]=text if probability>=threshold else ""; row[name+"__presence_probability"]=probability
            if direct not in fields: fields.extend([direct,gated])
        rows.append(row)
    metrics={field:metric(rows,field) for field in fields}; base_metric=metrics["v5"]
    bootstraps={field:bootstrap(rows,field,int(protocol["evaluation"]["bootstrap_iterations"]),int(protocol["evaluation"]["bootstrap_seed"])+index) for index,field in enumerate(fields) if field!="v5"}
    detail_path=root/protocol["output"]["evaluation_rows"]
    with detail_path.open("x",encoding="utf-8-sig",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    receipt={"schema_version":1,"artifact_type":"V32D_A_EVALUATION_RECEIPT","created_at":base.utc_now(),"status":"V32D_A_ALL_MODELS_EVALUATED","evidence_label":protocol["evidence_label"],"metrics":metrics,"deltas_vs_v5":{field:{"cer":metrics[field]["cer"]-base_metric["cer"],"rr":metrics[field]["rr"]-base_metric["rr"],"quality_equal":metrics[field]["quality_equal"]-base_metric["quality_equal"],"error_characters_reduced":base_metric["errors"]-metrics[field]["errors"]} for field in fields if field!="v5"},"bootstrap":bootstraps,"best_equal_quality_candidate":max(fields,key=lambda field:metrics[field]["quality_equal"]),"prediction_seal_sha256":base.sha256_file(seal_receipt),"detail_rows":{"path":str(detail_path),"sha256":base.sha256_file(detail_path),"rows":len(rows)},"dataset_a_label_joins":1,"formal_v5_modified":False,"protocol_sha256":base.sha256_file(protocol_path),"runner_sha256":base.sha256_file(Path(__file__).resolve())}
    base.atomic_write_json(receipt_path,receipt); return receipt


def run_all(protocol_path: Path) -> dict[str,Any]:
    protocol=base.read_json(protocol_path); root=Path(protocol["output"]["root"]).resolve()
    with base.single_writer_lock(root/protocol["output"]["writer_lock"]):
        prepare(protocol_path); separate(protocol_path); transcribe(protocol_path); seal(protocol_path); return evaluate(protocol_path)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("stage",choices=["prepare","separate","transcribe","seal","evaluate","all"]); parser.add_argument("--protocol",type=Path,default=DEFAULT_PROTOCOL); args=parser.parse_args(); path=args.protocol.resolve()
    result={"prepare":prepare,"separate":separate,"transcribe":transcribe,"seal":seal,"evaluate":evaluate}.get(args.stage,run_all)(path); print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__": main()
