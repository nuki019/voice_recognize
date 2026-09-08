from __future__ import annotations
import csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.metrics import cer_counts

R=Path(r"D:\XH-202615_MULTITRACK_A_ADAPTED_R2_RECALL_GATE")
Q=Path(r"D:\XH-202615_MULTITRACK_A_ADAPTED_R2_PROMPT_ABLATION\direct_qwen")

def main():
    labels={r['row_id']:r for r in csv.DictReader((R/'evaluation_r2/candidates/R2G1_full_scaffold/evaluation_rows.csv').open(encoding='utf-8-sig'))}
    pools={j['row_id']:j['gates']['G1_high_recall'] for j in map(json.loads,(R/'text_pool_r2/A_DOMAIN_R2_TEXT_HYPOTHESES.jsonl').open(encoding='utf-8'))}
    summary={}
    for p in sorted(Q.glob('P*_decisions.json')):
        dec=json.loads(p.read_text(encoding='utf-8')); variants={}
        for mode in ('D0_hard_empty','D1_fixed_fallback'):
            err=fa=zero=0; preds=[]
            for rid,l in labels.items():
                g=pools[rid]; pool=g['pools']['full']; out=''
                if g['acoustic_accepted']:
                    reps=pool['representatives']; fixed=pool['fixed']['content']
                    kept=[x for x in reps if dec.get(x['text'],{}).get('decision')=='keep']
                    fixed_kept=dec.get(fixed,{}).get('decision')=='keep'
                    if fixed_kept: out=fixed
                    elif kept: out=kept[0]['text']
                    elif mode=='D1_fixed_fallback': out=fixed
                    else: zero+=1
                if l['class']=='positive': err+=cer_counts(l['reference_text'],out)[0]
                elif out: fa+=1
                preds.append({'row_id':rid,'content':out})
            cer=err/9512; rr=1-fa/474
            variants[mode]={'cer':cer,'rr':rr,'error_characters':err,'negative_false_accepts':fa,'equal_weight_quality':.5*(1-cer)+.5*rr,'zero_keep_rows':zero}
            (Q/f'{p.stem}_{mode}_predictions.jsonl').write_text('\n'.join(json.dumps(x,ensure_ascii=False,separators=(',',':')) for x in preds)+'\n',encoding='utf-8')
        summary[p.stem.replace('_decisions','')]=variants
    (Q/'EVALUATION_SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
