from __future__ import annotations
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "configs" / "multitrack_a_domain_r2_qwen.json"
OUT = Path(r"D:\XH-202615_MULTITRACK_A_ADAPTED_R2_PROMPT_ABLATION\configs")
VARIANTS = {
    "P0_D0_current_control": ("current", "reject_to_empty"),
    "P1_D0_prompt_only": ("keep", "reject_to_empty"),
    "P2_D0_examples_only": ("examples", "reject_to_empty"),
    "P3_D0_self_doubt_only": ("doubt", "reject_to_empty"),
    "P1_D1_fixed_fallback": ("keep", "fixed_fallback"),
    "P3_D3_conflict_only": ("doubt", "conflict_only"),
}

def main() -> None:
    base=json.loads(BASE.read_text(encoding="utf-8-sig")); OUT.mkdir(parents=True, exist_ok=True)
    for name,(prompt,decision) in VARIANTS.items():
        spec=json.loads(json.dumps(base))
        root=f"D:/XH-202615_MULTITRACK_A_ADAPTED_R2_PROMPT_ABLATION/{name}"
        spec["output_root"]=root
        spec["protocol_id"]=f"XH-202615-R2-PROMPT-{name}-20260825"
        spec["prompts"]["variant_id"]=prompt
        spec["execution"]["decision_variant"]=decision
        spec["execution"]["zero_keep_policy"]=("reject_to_empty" if decision=="reject_to_empty" else "copy_corresponding_full_fixed")
        spec["scope"]["evidence_class"]="A_ADAPTED_POSTHOC_DIAGNOSTIC"
        (OUT/f"{name}.json").write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":"VARIANTS_PREPARED","count":len(VARIANTS),"root":str(OUT)},ensure_ascii=False))
if __name__ == "__main__": main()
