"""Compare rules, rules + MiniLM, and selective local LLM on identical test pairs."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import argparse,csv,json,math,os,platform,re,time,hashlib
import numpy as np
from rapidfuzz import fuzz
from parse_data import ROOT,DATA,read_csv,write_csv
from build_labels import geo_blocks,any_geo,reliable_location

RESULTS=ROOT/'results'
IDENTITY_FIELDS=['name','address','city','state','zip','type']
PROMPT_VERSION='cm-bs-v1'
SYSTEM="""Resolve whether two SEC CMBS records refer to the same reported property or named collateral complex.
Use only the two records, not outside knowledge. A shared brand or nearby address is insufficient.
Equivalent address abbreviations, spelling, and a shortened list of addresses can be compatible.
Different street numbers often indicate different properties; do not assume they are aliases.
If evidence is insufficient, select REVIEW rather than guess.
Return JSON with keys decision (MATCH, NONMATCH, or REVIEW) and reason (one brief sentence referencing the fields)."""
def sim(fn,a,b):
    return fn(a,b)/100.0 if a and b else 0.
def features(a,b):
    address=sim(fuzz.ratio,a['address_norm'],b['address_norm'])
    name=sim(fuzz.token_sort_ratio,a['name_norm'],b['name_norm'])
    valid=any_geo(a,b)
    same_number=bool(a['house_number']) and a['house_number']==b['house_number']
    different_state=bool(a['state_norm'] and b['state_norm'] and a['state_norm']!=b['state_norm'])
    # Strict conflict only for simple premises on an otherwise identical street.
    different_house=(reliable_location(a) and reliable_location(b) and not same_number and
                      a['address_norm'].split(maxsplit=1)[-1]==b['address_norm'].split(maxsplit=1)[-1] and
                      a['city_norm']==b['city_norm'])
    conflict=different_state or different_house
    rule=(valid and not conflict and (
         (a['address_norm'] and a['address_norm']==b['address_norm'] and name>=.65) or
         (address>=.91 and name>=.86 and (same_number or not a['house_number'] or not b['house_number'])) or
         (same_number and address>=.86 and name>=.93)))
    return {'blocked_in':int(valid),'hard_conflict':int(conflict),'address_similarity':address,'name_similarity':name,
            'same_house_number':int(same_number),'method_a':int(rule)}
def embed_text(r):
    return ' | '.join(r[k] for k in ['name_norm','address_norm','city_norm','state_norm'])
class MiniLM:
    def __init__(self):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        model=DATA/'model'
        self.tokenizer=Tokenizer.from_file(str(model/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
        opts=ort.SessionOptions();opts.intra_op_num_threads=min(6,os.cpu_count() or 1)
        opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(model/'model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
        self.inputs={i.name for i in self.session.get_inputs()}
    def encode(self,records,batch=32):
        out={}
        for i in range(0,len(records),batch):
            rs=records[i:i+batch]
            enc=self.tokenizer.encode_batch([embed_text(r) for r in rs])
            mask=np.array([x.attention_mask for x in enc],dtype=np.int64)
            d={'input_ids':np.array([x.ids for x in enc],dtype=np.int64),'attention_mask':mask,
               'token_type_ids':np.array([x.type_ids for x in enc],dtype=np.int64)}
            hidden=self.session.run(None,{k:v for k,v in d.items() if k in self.inputs})[0]
            # Attention-masked mean pooling and L2 normalization per model card.
            pooled=(hidden*mask[...,None]).sum(axis=1)/np.maximum(mask.sum(axis=1,keepdims=True),1)
            pooled=pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-12)
            for r,v in zip(rs,pooled):out[r['record_id']]=v
        return out

def eval_a(pairs,by):
    return [{**p,**features(by[p['left_id']],by[p['right_id']])} for p in pairs]
def eval_b(rows,by,model):
    # A matches and hard conflicts are terminal; embeddings are restricted to unresolved records.
    unresolved=[p for p in rows if p['blocked_in'] and not p['hard_conflict'] and not p['method_a']]
    ids=sorted({p[k] for p in unresolved for k in ('left_id','right_id')})
    emb=model.encode([by[i] for i in ids])
    for p in rows:
        p['embedding_similarity']='';p['hybrid_score']=''
        if p['blocked_in'] and not p['hard_conflict'] and not p['method_a']:
            cosine=float(np.clip(emb[p['left_id']]@emb[p['right_id']],-1,1))
            p['embedding_similarity']=cosine
            p['hybrid_score']=.55*p['address_similarity']+.15*p['name_similarity']+.30*max(0,cosine)
    return len(unresolved),len(ids)
def pred_b(p,threshold):
    return int(p['method_a'] or (p['hybrid_score']!='' and p['hybrid_score']>=threshold))
def calc(labels,predictions):
    tp=sum(y==1 and p==1 for y,p in zip(labels,predictions));fp=sum(y==0 and p==1 for y,p in zip(labels,predictions))
    fn=sum(y==1 and p==0 for y,p in zip(labels,predictions));tn=sum(y==0 and p==0 for y,p in zip(labels,predictions))
    precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    f05=1.25*precision*recall/(.25*precision+recall) if precision+recall else 0.
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=precision,recall=recall,f1=f1,f0_5=f05)
def tune(dev):
    labels=[int(p['label']) for p in dev];trials=[]
    for thr in [i/100 for i in range(60,100)]:
        m=calc(labels,[pred_b(p,thr) for p in dev])
        trials.append({'threshold':thr,**m})
    # Precision-weighted objective, tie goes to conservative threshold.
    winner=max(trials,key=lambda t:(t['f0_5'],t['precision'],t['threshold']))
    write_csv(RESULTS/'development_thresholds.csv',trials)
    return winner['threshold']
def llm_adjudicate(rows,by,threshold,limit,band=.075):
    from llama_cpp import Llama
    path=DATA/'model/qwen2.5-1.5b-instruct-q4_k_m.gguf'
    t=time.perf_counter()
    model=Llama(model_path=str(path),n_ctx=2048,n_threads=min(6,os.cpu_count() or 1),
                n_threads_batch=min(6,os.cpu_count() or 1),seed=20250117,verbose=False)
    load=time.perf_counter()-t
    targets=sorted([p for p in rows if p['hybrid_score']!='' and abs(p['hybrid_score']-threshold)<=band],
                   key=lambda p:(abs(p['hybrid_score']-threshold),p['pair_id']))
    uncertain_count=len(targets)
    targets=targets[:limit]
    ids={p['pair_id'] for p in targets}
    for p in rows:
        p['method_c']=p['method_b'];p['llm_called']=0;p['llm_decision']='';p['llm_reason']=''
        p['llm_input_tokens']='';p['llm_output_tokens']='';p['llm_seconds']='';p['llm_raw']=''
    schema={'type':'object','properties':{'decision':{'type':'string','enum':['MATCH','NONMATCH','REVIEW']},
                 'reason':{'type':'string'}},'required':['decision','reason']}
    start=time.perf_counter()
    for i,p in enumerate(targets,1):
        a,b=by[p['left_id']],by[p['right_id']]
        payload={'record_a':{k:a[k] for k in IDENTITY_FIELDS},'record_b':{k:b[k] for k in IDENTITY_FIELDS}}
        t=time.perf_counter()
        p['llm_called']=1
        try:
            answer=model.create_chat_completion(messages=[{'role':'system','content':SYSTEM},
                {'role':'user','content':json.dumps(payload,ensure_ascii=False)}],temperature=0.,max_tokens=100,
                response_format={'type':'json_object','schema':schema})
            raw=answer['choices'][0]['message']['content'] or ''
            p['llm_raw']=raw;p['llm_input_tokens']=answer['usage']['prompt_tokens'];p['llm_output_tokens']=answer['usage']['completion_tokens']
            data=json.loads(raw)
            decision=data.get('decision','REVIEW')
            if decision not in ('MATCH','NONMATCH','REVIEW') or not isinstance(data.get('reason'),str) or not data['reason'].strip():
                decision='REVIEW'
            p['llm_decision']=decision;p['llm_reason']=str(data.get('reason',''))
            # REVIEW/invalid is an abstention, not automatic acceptance.
            p['method_c']=int(decision=='MATCH')
        except Exception as exc:
            p['llm_decision']='REVIEW';p['llm_reason']=f'Invalid response: {type(exc).__name__}'
            p['method_c']=0
        p['llm_seconds']=time.perf_counter()-t
        print(f'LLM {i}/{len(targets)} {p["llm_decision"]} {p["llm_seconds"]:.2f}s',flush=True)
    return dict(model_load_seconds=load,llm_inference_seconds=time.perf_counter()-start,
                eligible_uncertain_pairs=uncertain_count,called=len(targets),limit=limit,band=band,
                prompt_version=PROMPT_VERSION)

def full_blocking(rows):
    start=time.perf_counter();keys=set()
    for group in geo_blocks(rows).values():
        for a,b in combinations(group,2):
            if a['cik']!=b['cik']:keys.add(tuple(sorted((a['record_id'],b['record_id']))))
    n=len(rows);same=Counter(r['cik'] for r in rows)
    allcross=n*(n-1)//2-sum(k*(k-1)//2 for k in same.values())
    return {'all_unordered_pairs':n*(n-1)//2,'all_cross_trust_pairs':allcross,'blocked_cross_trust_pairs':len(keys),
            'reduction_pct':100*(1-len(keys)/allcross),'blocking_seconds':time.perf_counter()-start}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--skip-llm',action='store_true')
    ap.add_argument('--llm-limit',type=int,default=45)
    ap.add_argument('--labels',default='data/silver_labels.csv',help='CSV with pair IDs, split and label columns. Use independently reviewed labels for publication.')
    args=ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    allrows=read_csv(DATA/'properties.csv');eligible=[r for r in allrows if r['eligible']=='1']
    by={r['record_id']:r for r in eligible};pairs=read_csv(ROOT/args.labels)
    assert all(p['left_id'] in by and p['right_id'] in by for p in pairs)
    assert all(p['label'] in ('0','1') for p in pairs)
    dev_pairs=[p for p in pairs if p['partition']=='development'];test_pairs=[p for p in pairs if p['partition']=='test']
    assert dev_pairs and test_pairs
    dev_ids={p[k] for p in dev_pairs for k in ('left_id','right_id')};test_ids={p[k] for p in test_pairs for k in ('left_id','right_id')}
    assert not (dev_ids & test_ids),'record leakage'
    blocks=full_blocking(eligible)
    s=time.perf_counter();model=MiniLM();load=time.perf_counter()-s
    # Development labels only are used to choose hybrid threshold.
    dev=eval_a(dev_pairs,by);eval_b(dev,by,model);threshold=tune(dev)
    print('Frozen threshold',threshold,flush=True)
    t=time.perf_counter();test=eval_a(test_pairs,by);t_a=time.perf_counter()-t
    t=time.perf_counter();unresolved,embed_n=eval_b(test,by,model)
    for p in test:p['method_b']=pred_b(p,threshold)
    t_b=t_a+time.perf_counter()-t
    labels=[int(p['label']) for p in test]
    metrics=[{'method':'A - Rules',**calc(labels,[p['method_a'] for p in test]),'wall_time_seconds':t_a,
              'external_api_cost_usd':0.,'llm_calls':0,'review':0},
             {'method':'A+B - Hybrid',**calc(labels,[p['method_b'] for p in test]),'wall_time_seconds':t_b,
              'external_api_cost_usd':0.,'llm_calls':0,'review':0}]
    write_csv(RESULTS/'metrics_ab.csv',metrics)
    write_csv(RESULTS/'test_ab_predictions.csv',test)
    print(json.dumps(metrics,indent=2),flush=True)
    llm_run=None
    if not args.skip_llm:
        llm_run=llm_adjudicate(test,by,threshold,args.llm_limit)
        metrics.append({'method':'A+B+C - Selective LLM',**calc(labels,[p['method_c'] for p in test]),
                        'wall_time_seconds':t_b+llm_run['llm_inference_seconds'],'external_api_cost_usd':0.,
                        'llm_calls':llm_run['called'],'review':sum(p['llm_decision']=='REVIEW' for p in test)})
    write_csv(RESULTS/'metrics.csv',metrics)
    write_csv(RESULTS/'test_predictions.csv',test)
    errors=[]
    for p in test:
        for key in ('method_a','method_b','method_c'):
            if key in p and int(p[key])!=int(p['label']):
                a,b=by[p['left_id']],by[p['right_id']]
                errors.append({'method':key,'error_type':'false_negative' if p['label']=='1' else 'false_positive',
                               **p,'left_name':a['name'],'left_address':a['address'],'left_city':a['city'],'left_zip':a['zip'],
                               'right_name':b['name'],'right_address':b['address'],'right_city':b['city'],'right_zip':b['zip'],
                               'left_source_url':a['file_url'],'right_source_url':b['file_url']})
    if errors:write_csv(RESULTS/'errors.csv',errors)
    label_counts={f'{k[0]}_{k[1]}':v for k,v in Counter((p['partition'],p['label']) for p in pairs).items()}
    report={'label_status':'provisional SILVER labels, not independently human-reviewed' if 'silver_labels' in args.labels else 'user-supplied labels; verify provenance',
            'labels_file':args.labels,'label_sha256':hashlib.sha256((ROOT/args.labels).read_bytes()).hexdigest(),
            'filings':len({r['accession'] for r in allrows}),'raw_properties':len(allrows),'eligible_properties':len(eligible),
            'pair_count':len(pairs),'label_counts':label_counts,'development_pairs':len(dev_pairs),'test_pairs':len(test_pairs),
            'test_positive_pairs_retrieved':sum(int(p['label'])==1 and p['blocked_in'] for p in test),
            'test_positive_pairs':sum(labels),'embedding_model_load_seconds':load,'embedding_unresolved_pairs':unresolved,
            'test_embedded_records':embed_n,'frozen_hybrid_threshold':threshold,'model_time_note':'Warm-stage wall time on sampled test pairs only; one-time model load, file I/O, label construction and corpus blocking measured separately. Local inference, not free compute.',
            'blocking':blocks,'llm':llm_run,'metrics':metrics,'environment':{'python':platform.python_version(),
             'platform':platform.platform(),'cpu_count':os.cpu_count(),'numpy':np.__version__}}
    (RESULTS/'run_summary.json').write_text(json.dumps(report,indent=2))
    print('Final metrics:',json.dumps(metrics,indent=2),flush=True)
if __name__=='__main__':main()
