"""Isolated, one-candidate V28s rescue_guarded successor shadow.

Stages are intentionally one-way and write only under outputs/v28s_*.
prepare/raw/seal never read Dataset A labels or evaluation_key. evaluate is
the single permitted label join and refuses to run twice.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, math, os, random, re, subprocess, time, unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .audio import duration_seconds, read_wav_mono
from .batched_speaker import FunASRBatchSpeakerScorer
from .metrics import cer_counts, normalize_text

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/v28s_rescue_guarded_successor_protocol.json"
BLIND = ROOT / "work/v28_blind"
OUT = ROOT / "outputs/v28s_rescue_guarded_successor_shadow"
WINDOWS = OUT / "windows"
LOCK = OUT / "WRITER.lock"
OLD_FORBIDDEN = {"split", "reference", "reference_text", "label", "cer", "pos", "neg", "original_id", "v5_rejected"}
CONTROL = re.compile(r"<\|[^|]+\|>")

def now() -> str: return datetime.now(timezone.utc).isoformat()
def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(4 * 1024 * 1024): h.update(b)
    return h.hexdigest().upper()
def jread(path: Path) -> Any: return json.loads(path.read_text(encoding="utf-8"))
def jlread(path: Path) -> list[dict[str, Any]]: return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
def write(path: Path, value: Any) -> None:
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    h = hashlib.sha256()
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            f.write(line); h.update(line.encode("utf-8"))
    os.replace(tmp, path); return h.hexdigest().upper()
def git_state() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True)
    return {"commit": commit, "dirty": bool(status), "dirty_diff_summary": subprocess.check_output(["git", "-C", str(ROOT), "diff", "--stat"], text=True)}
def protected_hashes() -> dict[str, Any]:
    return {p: {"sha256": sha(ROOT / p), "bytes": (ROOT / p).stat().st_size} for p in jread(CONFIG)["protected_files"]}
def fresh_output() -> None:
    if OUT.exists(): raise FileExistsError(f"V28s output already exists: {OUT}")
    OUT.mkdir(parents=True, exist_ok=False); LOCK.write_text(json.dumps({"pid": os.getpid(), "created_at": now()}) + "\n", encoding="utf-8")
def check_neutral(rows: list[dict[str, Any]], exact: set[str]) -> None:
    if len(rows) != 1838 or any(set(r) != exact for r in rows): raise RuntimeError("neutral artifact schema/count failure")
    if any(set(str(k).lower() for k in r) & {x.lower() for x in OLD_FORBIDDEN} for r in rows): raise RuntimeError("forbidden field in neutral artifact")
    ids = [str(r["row_id"]) for r in rows]
    if ids != [f"row_{i:08d}" for i in range(1838)]: raise RuntimeError("ID order failure")
def stage_prepare(_: argparse.Namespace) -> None:
    fresh_output()
    manifest = BLIND / "paired_manifest.jsonl"; v5 = BLIND / "v5_neutral.jsonl"; prep = BLIND / "prepare_receipt.json"
    if not (manifest.is_file() and v5.is_file() and prep.is_file()): raise RuntimeError("missing cached neutral package")
    mr = jlread(manifest); vr = jlread(v5); check_neutral(mr, {"command_audio_path","command_duration_s","command_sha256","row_id","wake_audio_path","wake_duration_s","wake_sha256"})
    if len(vr) != 1838 or any(set(r) != {"row_id","v5_rejected","v5_text"} for r in vr): raise RuntimeError("V5 neutral schema failure")
    if [r["row_id"] for r in vr] != [r["row_id"] for r in mr]: raise RuntimeError("V5/manifest order failure")
    link_counts = {}; audio_hash_failures = 0
    for sub in ("command_audio", "wake_audio"):
        fs = list((BLIND / sub).glob("*.wav")); link_counts[sub] = {"count": len(fs), "hardlink": sum(1 for f in fs if f.is_file() and f.stat().st_nlink > 1)}
        if len(fs) != 1838 or link_counts[sub]["hardlink"] != 1838: raise RuntimeError("hardlink integrity failure")
    for r in mr:
        for field in ("command_audio_path", "wake_audio_path"):
            p = BLIND / str(r[field]); expected = r["command_sha256"] if field.startswith("command") else r["wake_sha256"]
            if not p.is_file() or sha(p) != str(expected).upper(): audio_hash_failures += 1
    if audio_hash_failures: raise RuntimeError("audio hash integrity failure")
    selection = Path(r"D:/XH-202615_V28r_external_rule_family/selection_receipt.json")
    sj = jread(selection); locked = sj.get("selected_rule") == "top2_mean" and sj.get("selected_params") == {"threshold":3.2099435650999997,"raw_floor":0.34,"coefficient":0.05}
    if not locked: raise RuntimeError("V28r locked parameters mismatch")
    receipt = {"artifact_type":"v28s_prepare_audit","protocol_id":jread(CONFIG)["protocol_id"],"status":"NEUTRAL_PACKAGE_AUDITED","created_at":now(),"a_access_count":0,"single_writer":{"path":str(LOCK),"pid":os.getpid()},"cached_prepare_receipt":{"path":str(prep),"sha256":sha(prep)},"paired_manifest":{"path":str(manifest),"sha256":sha(manifest),"rows":len(mr)},"v5_neutral":{"path":str(v5),"sha256":sha(v5),"rows":len(vr)},"link_counts":link_counts,"audio_hash_failures":0,"forbidden_fields":[],"id_order":"row_00000000..row_00001837","v28r_selection_receipt":{"path":str(selection),"sha256":sha(selection),"selected_rule":"top2_mean","selected_params":sj["selected_params"]},"protected_files":protected_hashes(),"git":git_state()}
    write(OUT/"prepare_receipt.json", receipt)
def fixed_starts(n: int, w: int, h: int) -> list[int]:
    if n <= w: return [0]
    starts = list(range(0, n-w+1, h)); last=n-w
    if starts[-1] != last: starts.append(last)
    return starts
def emb_stats(v: np.ndarray, c: np.ndarray) -> tuple[float,float]:
    s=v @ c.T; return float(s.mean()), float(s.std())
def stage_raw(args: argparse.Namespace) -> None:
    cfg=jread(CONFIG); ifile=OUT/"prepare_receipt.json"
    if not ifile.is_file() or (OUT/"raw_receipt.json").exists(): raise RuntimeError("prepare missing or raw already sealed")
    m=jlread(BLIND/"paired_manifest.jsonl"); check_neutral(m,{"command_audio_path","command_duration_s","command_sha256","row_id","wake_audio_path","wake_duration_s","wake_sha256"})
    import soundfile as sf, psutil, torch
    WINDOWS.mkdir(parents=True, exist_ok=False); wr=[]; sample_rate=None
    for r in m:
        a,sr=read_wav_mono(BLIND/str(r["command_audio_path"])); sample_rate=sample_rate or int(sr); w=round(.8*sr); h=round(.4*sr)
        for j,start in enumerate(fixed_starts(len(a),w,h)):
            v=a[start:start+w]; v=np.pad(v,(0,max(0,w-len(v))))
            p=WINDOWS/str(r["row_id"])/f"window_{j:03d}.wav"; p.parent.mkdir(parents=True,exist_ok=True); sf.write(p,v,int(sr),subtype="PCM_16"); wr.append({"row_id":r["row_id"],"window_index":j,"path":str(p)})
    os.environ.update({"HF_HUB_OFFLINE":"1","MODELSCOPE_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"})
    if not torch.cuda.is_available(): raise RuntimeError("CAM++ raw requires CUDA")
    proc=psutil.Process(os.getpid()); torch.cuda.reset_peak_memory_stats(); t0=time.perf_counter(); scorer=FunASRBatchSpeakerScorer(model="damo/speech_campplus_sv_zh-cn_16k-common",device=args.device,batch_input=True); load=time.perf_counter()-t0
    cohort_info=jread(Path(r"D:/XH-202615_V27c_external_pse/embeddings_manifest.json")); mat=np.asarray(np.load(r"D:/XH-202615_V27c_external_pse/embeddings.npz")["embeddings"],dtype=np.float32); keys=["aishell3_slr93::train/wav/SSB0009/SSB00090001.wav","aishell3_slr93::train/wav/SSB0011/SSB00110001.wav","aishell3_slr93::train/wav/SSB0012/SSB00120001.wav","aishell3_slr93::train/wav/SSB0016/SSB00160001.wav","aishell3_slr93::train/wav/SSB0018/SSB00180001.wav","aishell3_slr93::train/wav/SSB0038/SSB00380001.wav","aishell3_slr93::train/wav/SSB0080/SSB00800001.wav","aishell3_slr93::train/wav/SSB0112/SSB01120001.wav","aishell3_slr93::train/wav/SSB0122/SSB01220001.wav","aishell3_slr93::train/wav/SSB0133/SSB01330001.wav","aishell3_slr93::train/wav/SSB0139/SSB01390001.wav","aishell3_slr93::train/wav/SSB0145/SSB01450001.wav","aishell3_slr93::train/wav/SSB0149/SSB01490001.wav","aishell3_slr93::train/wav/SSB0197/SSB01970001.wav","aishell3_slr93::train/wav/SSB0246/SSB02460001.wav","aishell3_slr93::train/wav/SSB0261/SSB02610001.wav"]; ki={str(k):int(v) for k,v in cohort_info["key_to_index"].items()}; c=mat[[ki[k] for k in keys]]; c=c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-8)
    paths=[(BLIND/str(r["wake_audio_path"])).resolve() for r in m]+[Path(x["path"]).resolve() for x in wr]; em={}; t1=time.perf_counter()
    for off in range(0,len(paths),args.batch_size):
        vals=scorer.embed_many(paths[off:off+args.batch_size])
        for p,v in vals.items():
            x=v.detach().cpu().numpy().astype(np.float32); em[str(Path(p).resolve())]=x/max(float(np.linalg.norm(x)),1e-8)
        print(f"V28s CAM++ {min(off+args.batch_size,len(paths))}/{len(paths)}",flush=True)
    by=defaultdict(list)
    for x in wr: by[x["row_id"]].append(x)
    rows=[]; gate=cfg["locked_gate"]
    for r in m:
        e=em[str((BLIND/str(r["wake_audio_path"])).resolve())]; es=emb_stats(e,c); norms=[]; raws=[]
        for x in by[r["row_id"]]:
            q=em[str(Path(x["path"]).resolve())]; raw=float(e@q); raws.append(raw); qs=emb_stats(q,c); norms.append(.5*((raw-es[0])/max(es[1],.01)+(raw-qs[0])/max(qs[1],.01)))
        order=np.sort(norms); evidence=float(np.mean(order[-min(2,len(order)):]))
        rows.append({"row_id":r["row_id"],"top2_mean":evidence,"raw_max":max(raws),"window_count":len(norms),"gate":bool(evidence>=gate["threshold"] and max(raws)>=gate["raw_floor"]),"threshold":gate["threshold"],"raw_floor":gate["raw_floor"],"length_coefficient":gate["length_coefficient"]})
    forbidden=OLD_FORBIDDEN & set(rows[0]);
    if forbidden: raise RuntimeError(f"raw forbidden fields: {forbidden}")
    p=OUT/"raw.jsonl"; rsha=write_jsonl(p,rows); runtime={"model_load_seconds":load,"inference_seconds":time.perf_counter()-t1,"rows":len(rows),"windows":len(wr),"batch_size":args.batch_size,"rss_mb":proc.memory_info().rss/(1024*1024),"cuda_peak_allocated_mb":torch.cuda.max_memory_allocated()/(1024*1024),"cuda_peak_reserved_mb":torch.cuda.max_memory_reserved()/(1024*1024),"manifest_sha256":sha(BLIND/"paired_manifest.jsonl"),"raw_sha256":rsha}
    write(OUT/"raw_runtime.json",runtime); write(OUT/"raw_receipt.json",{"artifact_type":"v28s_raw_unlabeled","protocol_id":cfg["protocol_id"],"status":"RAW_SEALED","created_at":now(),"a_access_count":0,"dataset_a_labels_read":False,"evaluation_key_read":False,"forbidden_fields":[],"raw":{"path":str(p),"sha256":rsha,"rows":len(rows)},"runtime":{"path":str(OUT/"raw_runtime.json"),"sha256":sha(OUT/"raw_runtime.json")},"locked_gate":cfg["locked_gate"],"protected_files":protected_hashes(),"git":git_state()})
def guarded(t: str) -> tuple[str,list[str]]:
    t=CONTROL.sub("",str(t or "")).strip(); n=normalize_text(t); why=[]
    if not n: why.append("empty")
    if re.search(r"(.)\1{3,}",n) or re.search(r"(..)\1\1",n): why.append("repeated")
    if any(not (ch.isspace() or unicodedata.category(ch)[0] in {"P","S"} or ch.isalnum() or "\u3400"<=ch<="\u9fff") for ch in t): why.append("invalid_characters")
    return t,why
def stage_seal(_: argparse.Namespace) -> None:
    cfg=jread(CONFIG); rr=jread(OUT/"raw_receipt.json"); raw=Path(rr["raw"]["path"]); rows=jlread(raw); m=jlread(BLIND/"paired_manifest.jsonl"); v5=jlread(BLIND/"v5_neutral.jsonl"); fire=jlread(ROOT/"outputs/v27a_firered_shadow/raw.jsonl")
    if sha(raw)!=rr["raw"]["sha256"] or [x["row_id"] for x in rows]!=[x["row_id"] for x in m]!=[x["row_id"] for x in fire]!=[x["row_id"] for x in v5]: raise RuntimeError("seal input mismatch")
    fb={x["row_id"]:str(x.get("text") or "") for x in fire}; vb={x["row_id"]:x for x in v5}; out=[]
    for x in rows:
        safe,reasons=guarded(fb[x["row_id"]]); base=vb[x["row_id"]]; base_text=str(base.get("v5_text") or ""); safe=safe if not reasons else base_text; rejected=bool(base["v5_rejected"]); pred=safe if (not rejected or x["gate"]) else ""
        out.append({"row_id":x["row_id"],"gate":bool(x["gate"]),"top2_mean":x["top2_mean"],"raw_max":x["raw_max"],"guard_reasons":reasons,"rescue_guarded":pred})
    if OLD_FORBIDDEN & set(out[0]): raise RuntimeError("sealed forbidden fields")
    p=OUT/"predictions.jsonl"; ps=write_jsonl(p,out); write(OUT/"seal_receipt.json",{"artifact_type":"v28s_predictions_sealed_before_label_join","protocol_id":cfg["protocol_id"],"status":"PREDICTIONS_SEALED","created_at":now(),"a_access_count":0,"dataset_a_labels_read":False,"evaluation_key_read":False,"candidate":"v28s_rescue_guarded","candidate_count":1,"forbidden_fields":[],"prediction":{"path":str(p),"sha256":ps,"rows":len(out)},"raw_receipt_sha256":sha(OUT/"raw_receipt.json"),"firered_raw_sha256":sha(ROOT/"outputs/v27a_firered_shadow/raw.jsonl"),"v5_neutral_sha256":sha(BLIND/"v5_neutral.jsonl"),"protected_files":protected_hashes(),"git":git_state()})
def clusters(ids: list[str]) -> dict[str,str]:
    p=ROOT/"outputs/v25a/evaluation/cluster_assignments.jsonl"; result={}
    for x in jlread(p): result[str(x.get("row_id") or x.get("id"))]=str(x.get("cluster_id") or x.get("cluster") or x.get("row_id") or x.get("id"))
    return {i:result.get(i,i) for i in ids}
def summarize(base: dict[str,Any], cand: dict[str,Any], pos: list[str], neg: list[str]) -> dict[str,Any]:
    be=sum(base[i]["err"] for i in pos); ce=sum(cand[i]["err"] for i in pos); rc=sum(base[i]["chars"] for i in pos); rr0=sum(not bool(normalize_text(base[i]["text"])) for i in neg)/len(neg); rr1=sum(not bool(normalize_text(cand[i]["text"])) for i in neg)/len(neg); return {"cer":ce/rc,"errors":ce,"ref_chars":rc,"rr":rr1,"quality_equal":.5*(1-ce/rc)+.5*rr1,"quality_weighted_80":.4*(1-ce/rc)+.4*rr1,"baseline_cer":be/rc,"baseline_rr":rr0,"baseline_quality_equal":.5*(1-be/rc)+.5*rr0,"baseline_errors":be,"baseline_false_accepts":len(neg)-sum(not bool(normalize_text(base[i]["text"])) for i in neg),"false_accepts":len(neg)-sum(not bool(normalize_text(cand[i]["text"])) for i in neg)}
def stage_eval(args: argparse.Namespace) -> None:
    cfg=jread(CONFIG); out_receipt=OUT/"evaluation_receipt.json"
    if out_receipt.exists(): raise RuntimeError("A evaluation already performed")
    seal=jread(OUT/"seal_receipt.json"); pred=jlread(Path(seal["prediction"]["path"])); key=jlread(ROOT/"work/v25a_blind/evaluation_key.jsonl"); v5=jlread(BLIND/"v5_neutral.jsonl"); ids=[x["row_id"] for x in pred]
    if sha(Path(seal["prediction"]["path"]))!=seal["prediction"]["sha256"] or ids!=[x["row_id"] for x in key]: raise RuntimeError("sealed prediction/key mismatch")
    kb={x["row_id"]:x for x in key}; pb={x["row_id"]:x for x in pred}; vb={x["row_id"]:x for x in v5}; pos=[i for i in ids if kb[i]["split"]=="pos"]; neg=[i for i in ids if kb[i]["split"]=="neg"]; base={}; cand={}
    details=[]
    for i in ids:
        bt=str(vb[i].get("v5_text") or ""); ct=str(pb[i].get("rescue_guarded") or ""); base[i]={"text":bt,"err":0,"chars":0}; cand[i]={"text":ct,"err":0,"chars":0}
        if i in pos: base[i]["err"],base[i]["chars"]=cer_counts(kb[i]["reference_text"],bt); cand[i]["err"],cand[i]["chars"]=cer_counts(kb[i]["reference_text"],ct)
        details.append({"row_id":i,"split":kb[i]["split"],"original_id":kb[i]["original_id"],"reference_text":kb[i].get("reference_text","") if i in pos else "","v5_text":bt,"candidate_text":ct,"v5_errors":base[i]["err"] if i in pos else "","candidate_errors":cand[i]["err"] if i in pos else "","helped":bool(i in pos and cand[i]["err"]<base[i]["err"]),"harmed":bool(i in pos and cand[i]["err"]>base[i]["err"]),"gate":pb[i]["gate"]})
    metrics={"v5":summarize(base,base,pos,neg),"v28s_rescue_guarded":summarize(base,cand,pos,neg)}; cl=clusters(ids); grouped=defaultdict(list)
    for i in ids: grouped[cl[i]].append(i)
    rng=random.Random(args.seed); qd=[]; cd=[]; rd=[]
    for _ in range(args.replicates):
        sampled=[rng.choice(sorted(grouped)) for _ in grouped]; chosen=[i for g in sampled for i in grouped[g]]; pp=[i for i in chosen if i in pos]; nn=[i for i in chosen if i in neg]
        if not pp or not nn: continue
        br=sum(base[i]["err"] for i in pp)/max(1,sum(base[i]["chars"] for i in pp)); cr=sum(cand[i]["err"] for i in pp)/max(1,sum(cand[i]["chars"] for i in pp)); brr=sum(not bool(normalize_text(base[i]["text"])) for i in nn)/len(nn); crr=sum(not bool(normalize_text(cand[i]["text"])) for i in nn)/len(nn); cd.append(cr-br); rd.append(crr-brr); qd.append(.5*(1-cr)+.5*crr-(.5*(1-br)+.5*brr))
    def boot(a:list[float], lower:bool) -> dict[str,Any]:
        x=np.asarray(a); p=float(np.mean(x>=0)) if lower else float(np.mean(x<=0)); return {"replicates":len(a),"p_not_better":p,"ci95":[float(np.quantile(x,.025)),float(np.quantile(x,.975))],"median":float(np.median(x))}
    bootstrap={"seed":args.seed,"requested_replicates":args.replicates,"cer_delta_candidate_minus_v5":boot(cd,True),"rr_delta_candidate_minus_v5":boot(rd,False),"quality_delta_candidate_minus_v5":boot(qd,False)}
    helped=[d["row_id"] for d in details if d["helped"]]; harmed=[d["row_id"] for d in details if d["harmed"]]; baseq=metrics["v5"]; cm=metrics["v28s_rescue_guarded"]; new_fa=cm["false_accepts"]-baseq["baseline_false_accepts"]; net=baseq["errors"]-cm["errors"]; gates={"cer_improvement_ge_0_03":baseq["cer"]-cm["cer"]>=.03,"rr_ge_0_92":cm["rr"]>=.92,"quality_p_lt_0_05":bootstrap["quality_delta_candidate_minus_v5"]["p_not_better"]<.05,"quality_ci_positive":bootstrap["quality_delta_candidate_minus_v5"]["ci95"][0]>0,"false_accept_cost_gate":new_fa<=0 or net/new_fa>=40.14}; decision="GO_TO_SUPERVISED_REVIEW" if all(gates.values()) else "V28S_RESCUE_GUARDED_NO_GO"
    detail=OUT/"a_evaluation_rows.csv"; detail.write_text("\ufeff"+"".join([]),encoding="utf-8") if False else None
    with detail.open("w",encoding="utf-8-sig",newline="") as f: w=csv.DictWriter(f,fieldnames=list(details[0])); w.writeheader(); w.writerows(details)
    receipt={"artifact_type":"v28s_a_shadow_evaluation","protocol_id":cfg["protocol_id"],"status":decision,"created_at":now(),"a_access_count":1,"labels_joined_only_after_prediction_seal":True,"candidate_count":1,"metrics":metrics,"paired_speaker_cluster_bootstrap":bootstrap,"helped_rows":helped,"harmed_rows":harmed,"new_false_accepts":new_fa,"net_cer_error_reduction":net,"gates":gates,"next_route":"enrollment-conditioned TSE/PSE" if decision.endswith("NO_GO") else "supervised_review_only","detail_rows":{"path":str(detail),"sha256":sha(detail),"rows":len(details)},"sealed_prediction":seal["prediction"],"protected_files":protected_hashes(),"git":git_state()}; write(out_receipt,receipt)
    final=OUT/"V28S_RESCUE_GUARDED_NO_GO.json" if decision.endswith("NO_GO") else OUT/"V28S_RESCUE_GUARDED_GO_REVIEW_ONLY.json"; write(final,receipt)
def main() -> None:
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest="stage",required=True); s.add_parser("prepare-audit"); s.add_parser("seal"); e=s.add_parser("evaluate"); e.add_argument("--seed",type=int,default=20260813); e.add_argument("--replicates",type=int,default=2000); r=s.add_parser("raw"); r.add_argument("--device",default="cuda"); r.add_argument("--batch-size",type=int,default=32); a=p.parse_args(); {"prepare-audit":stage_prepare,"raw":stage_raw,"seal":stage_seal,"evaluate":stage_eval}[a.stage](a)
if __name__ == "__main__": main()
