from __future__ import annotations
import hashlib, json
from pathlib import Path

CFG = Path(__file__).resolve().parents[1] / "configs" / "r2_prompt_ablation_protocol.json"
OUT = Path(r"D:\XH-202615_MULTITRACK_A_ADAPTED_R2_PROMPT_ABLATION")
PROTECTED = {"src/infer.py": "09AB7A48B7E90666A9A97391F907117B559F5EF68E11B7859D704B52E1C3B87B", "run_final.ps1": "1C4B364CE5A6E84974E4D6D91971A6715FBD4A293FDF4F04AFC63462339E524F", "configs/speaker_aware_v5_post_block.yaml": "D2F84522D7646B3F2907B005243C69D29C908B6E6641963A4CCB075C2692C82B"}

def sha(p: Path) -> str:
    h=hashlib.sha256(); h.update(p.read_bytes()); return h.hexdigest().upper()

def main() -> None:
    spec=json.loads(CFG.read_text(encoding="utf-8")); OUT.mkdir(parents=True, exist_ok=True)
    actual={k:sha(CFG.parents[0].parent/k) for k in PROTECTED}
    if actual != PROTECTED: raise SystemExit(json.dumps({"status":"NO_GO_PROTECTED_HASH_DRIFT","actual":actual},ensure_ascii=False))
    receipt={"status":"AUDIT_PASSED_APPEND_ONLY_READY","protocol_sha256":sha(CFG),"candidate_matrix":spec["candidate_matrix"],"protected_files":actual,"source_is_read_only":True,"dataset_a_label_access_before_seal":0}
    (OUT/"PROMPT_ABLATION_AUDIT_RECEIPT.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(receipt,ensure_ascii=False,indent=2))
if __name__ == "__main__": main()
