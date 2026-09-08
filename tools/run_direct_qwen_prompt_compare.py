from __future__ import annotations
import json, hashlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.multitrack_semantic_r2 import _load_qwen, _qwen_generate, parse_binary_output

ROOT=Path(r"D:\XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
OUT=Path(r"D:\XH-202615_MULTITRACK_A_ADAPTED_R2_PROMPT_ABLATION\direct_qwen")
CFG=json.loads((Path(__file__).resolve().parents[1]/"configs/multitrack_a_domain_r2_qwen.json").read_text(encoding="utf-8-sig"))
PROMPTS={
"P0_current": "只判断候选文本是否明确需要智能家居助手回答或执行。明确命令、提问或诉求keep；新闻、摘录、普通陈述、乱码reject。最后一行只输出 {\"decision\":\"keep\"} 或 {\"decision\":\"reject\"}。候选：<<T>>",
"P1_keep_biased": "你是智能家居助手。只要文本可能是设备/媒体命令、提问、场景触发、用户状态、设备异常，或有少量ASR音近字但仍可理解，就keep；只有明确无交互的新闻、广播、摘录、乱码才reject；不确定时keep。最后一行只输出 {\"decision\":\"keep\"} 或 {\"decision\":\"reject\"}。候选：<<T>>",
"P2_examples": "判断候选是否需要助手处理。窗帘半开、风速一百、防直吹、我有点热、室内有点暗、加热故障、我回家了、儿童不能吃什么均keep。新闻摘录、无意义残句才reject。最后一行只输出 {\"decision\":\"keep\"} 或 {\"decision\":\"reject\"}。候选：<<T>>",
"P3_self_doubt": "先判断候选是否需要助手处理。若想reject，必须复核它是否可能是省略命令、场景触发、用户状态、设备异常或轻微ASR错误；复核后仍明确无交互才reject，否则keep。最后一行只输出 {\"decision\":\"keep\"} 或 {\"decision\":\"reject\"}。候选：<<T>>",
}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for line in (ROOT/"text_pool_r2/A_DOMAIN_R2_TEXT_HYPOTHESES.jsonl").open(encoding="utf-8"):
        j=json.loads(line); seen=set()
        for gate in j.get("gates",{}).values():
            for item in gate.get("pools",{}).get("full",{}).get("representatives",[]):
                t=str(item.get("text","")).strip()
                if t and t not in seen: rows.append(t); seen.add(t)
    texts=sorted(set(rows)); model,tok,torch=_load_qwen(CFG); result={}
    for name,template in PROMPTS.items():
        decisions={}; batch=16
        for i in range(0,len(texts),batch):
            ts=texts[i:i+batch]; msgs=[[{"role":"system","content":"你必须严格遵守最后一行JSON格式。"},{"role":"user","content":template.replace("<<T>>",json.dumps({"candidate_text":t},ensure_ascii=False))}] for t in ts]
            raw=_qwen_generate(CFG,model,tok,torch,msgs,128)
            for t,x in zip(ts,raw): decisions[t]={**parse_binary_output(x),"raw_sha256":hashlib.sha256(x.encode()).hexdigest().upper()}
            print(f"{name} {min(i+batch,len(texts))}/{len(texts)}",flush=True)
        (OUT/f"{name}_decisions.json").write_text(json.dumps(decisions,ensure_ascii=False),encoding="utf-8"); result[name]=len(decisions)
    (OUT/"RUN_RECEIPT.json").write_text(json.dumps({"status":"DIRECT_QWEN_TEXT_COMPARE_COMPLETE","unique_texts":len(texts),"variants":result},ensure_ascii=False,indent=2),encoding="utf-8")
if __name__=="__main__": main()
