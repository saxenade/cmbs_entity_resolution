"""Convert independent reviewer judgments to a separate evaluation file; never overwrite silver labels."""
from pathlib import Path
import argparse,collections
from parse_data import ROOT, DATA,read_csv,write_csv
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--review',default='data/review_queue_blind.csv')
    ap.add_argument('--out',default='data/reviewed_labels.csv')
    a=ap.parse_args()
    original={r['pair_id']:r for r in read_csv(DATA/'silver_labels.csv')}
    submitted=read_csv(ROOT/a.review)
    output=[];excluded=collections.Counter();ids=set()
    mapping={'1':1,'MATCH':1,'0':0,'NONMATCH':0}
    for r in submitted:
        pid=r['pair_id']
        if pid in ids:raise ValueError(f'duplicate pair: {pid}')
        if pid not in original:raise ValueError(f'unknown pair: {pid}')
        ids.add(pid)
        label=r.get('reviewer_label','').strip().upper()
        if label in ('','REVIEW'):
            excluded[label or 'UNLABELED']+=1;continue
        if label not in mapping:raise ValueError(f'unknown reviewer_label {label}')
        if not r.get('reviewer_name','').strip() or not r.get('reviewer_notes','').strip():
            raise ValueError(f'{pid}: reviewer name and evidence notes required')
        p=original[pid]
        output.append({**p,'label':mapping[label],'label_status':'REVIEWER_VERIFIED',
                       'label_reason':r['reviewer_notes'],'reviewer_name':r['reviewer_name'],
                       'reviewer_evidence_url':r.get('reviewer_evidence_url','')})
    if not output:raise ValueError('No independently reviewed binary labels')
    counts=collections.Counter((r['partition'],r['label']) for r in output)
    if any(counts[(part,label)]==0 for part in ('development','test') for label in (0,1)):
        raise ValueError('Both classes must be present in each reviewed partition.')
    write_csv(ROOT/a.out,output)
    print('Reviewed labels:',counts,'Excluded:',excluded)
if __name__=='__main__':main()
