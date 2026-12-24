"""Build an explicitly SILVER (document-corroborated, not independent gold) benchmark."""
from collections import defaultdict,Counter
from hashlib import sha256
from itertools import combinations
import random,re
from rapidfuzz import fuzz
from parse_data import DATA,read_csv,write_csv

def fingerprint(r):
    physical=('area',r['area_norm']) if r['area_norm'] else ('units',r['units_norm'])
    k=(r['origination'],r['valuation_date'],r['valuation_norm'],*physical,r['year_norm'],r['state_norm'])
    return k if all(k) else None

def reliable_location(r):
    return bool(r['house_number'] and r['address_norm'] and r['state_norm'] and
                r['city_norm'] and r['zip_norm'] and not re.search(r'[,;&]|\bAND\b|\d\s*-\s*\d|\bVARIOUS\b',r['address'].upper()))

def pair_id(a,b):return '::'.join(sorted((a['record_id'],b['record_id'])))
def partition(s):return 'development' if int(sha256(s.encode()).hexdigest()[:8],16)%10<3 else 'test'
def geo_blocks(rows):
    blocks=defaultdict(list)
    for r in rows:
        if r['zip_norm']:blocks[('zip',r['zip_norm'])].append(r)
        if r['city_norm'] and r['state_norm']:blocks[('city',r['city_norm'],r['state_norm'])].append(r)
    return blocks
def any_geo(a,b):
    return bool((a['zip_norm'] and a['zip_norm']==b['zip_norm']) or
                (a['city_norm'] and a['state_norm'] and (a['city_norm'],a['state_norm'])==(b['city_norm'],b['state_norm'])))
def simple_name_similarity(a,b):
    return fuzz.token_sort_ratio(a['name_norm'],b['name_norm'])/100 if a['name_norm'] and b['name_norm'] else 0.

def physically_distinct(a,b):
    # Conservative silver negative: differing independent origination and valuation fields,
    # plus geographically distinct simple addresses. Still subject to reviewer correction.
    if not (reliable_location(a) and reliable_location(b)):return False
    if not (a['origination'] and b['origination'] and a['origination']!=b['origination']):return False
    if not (a['valuation_norm'] and b['valuation_norm'] and a['valuation_norm']!=b['valuation_norm']):return False
    if a['state_norm']!=b['state_norm']:return True
    if a['address_norm']==b['address_norm']:return False
    if a['house_number']==b['house_number']:return False
    # Require different numeric addresses and at least one corroborating physical-size mismatch.
    for k in ('area_norm','units_norm'):
        if a[k] and b[k] and a[k]!=b[k]:
            x,y=float(a[k]),float(b[k])
            if abs(x-y)/max(x,y)>.15:return True
    return False

def main():
    rows=[r for r in read_csv(DATA/'properties.csv') if r['eligible']=='1']
    by={r['record_id']:r for r in rows}
    parent={r['record_id']:r['record_id'] for r in rows}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(x,y):
        x,y=find(x),find(y)
        if x!=y:parent[max(x,y)]=min(x,y)
    fp=defaultdict(list);addr=defaultdict(list)
    for r in rows:
        k=fingerprint(r)
        if k:fp[k].append(r)
        if r['address_norm'] and r['zip_norm']:addr[(r['address_norm'],r['zip_norm'])].append(r)
    for groups in (fp,addr):
        for group in groups.values():
            for r in group[1:]:union(group[0]['record_id'],r['record_id'])
    split={r['record_id']:partition(find(r['record_id'])) for r in rows}
    rec=[]
    selected=set()
    def record(a,b,label,stratum,reason):
        key=pair_id(a,b)
        if key in selected:return False
        selected.add(key)
        if a['record_id']>b['record_id']:a,b=b,a
        assert split[a['record_id']]==split[b['record_id']]
        rec.append({'pair_id':key,'left_id':a['record_id'],'right_id':b['record_id'],
                    'partition':split[a['record_id']],'label':label,'stratum':stratum,'label_status':'SILVER_UNREVIEWED',
                    'label_reason':reason})
        return True
    for k,group in fp.items():
        cross=[(a,b) for a,b in combinations(group,2) if a['cik']!=b['cik'] and a['name_norm'] and b['name_norm'] and a['address_norm'] and b['address_norm']]
        if not cross:continue
        # Deliberately select a non-identical pair when available instead of counting
        # every duplicated observation of popular assets.
        a,b=min(cross,key=lambda ab:(fuzz.ratio(ab[0]['address_norm'],ab[1]['address_norm'])+
                                      fuzz.ratio(ab[0]['name_norm'],ab[1]['name_norm']),pair_id(*ab)))
        record(a,b,1,'corroborated_positive','Same origination date, valuation date/value, securitization size/unit and year built in same state; cross-trust. Requires independent review.')
    blocked={}
    for group in geo_blocks(rows).values():
        for a,b in combinations(group,2):
            if a['cik']==b['cik'] or split[a['record_id']]!=split[b['record_id']]:continue
            if find(a['record_id'])==find(b['record_id']):continue
            key=pair_id(a,b)
            if key not in blocked and physically_distinct(a,b):blocked[key]=(a,b)
    # Exact name across states is a useful adversarial example regardless of blocking.
    names=defaultdict(list)
    for r in rows:
        if r['name_norm']:names[r['name_norm']].append(r)
    remote={}
    for group in names.values():
        for a,b in combinations(group,2):
            if a['cik']==b['cik'] or split[a['record_id']]!=split[b['record_id']]:continue
            if a['state_norm']!=b['state_norm'] and physically_distinct(a,b):
                remote[pair_id(a,b)]=(a,b)

    rng=random.Random(20250117)
    for part in ('development','test'):
        pos=sum(r['label']==1 and r['partition']==part for r in rec)
        candidates=[(key,a,b) for key,(a,b) in blocked.items() if split[a['record_id']]==part]
        candidates.sort(key=lambda x:(-simple_name_similarity(x[1],x[2]),x[0]))
        # Roughly two difficult in-block negatives per positive; one easier local
        # negative per positive; up to half as many same-name/different-state negatives.
        limit=2*pos; used=0; degree=Counter()
        for key,a,b in candidates:
            if degree[a['record_id']]>=3 or degree[b['record_id']]>=3:continue
            if record(a,b,0,'local_hard_negative','Distinct street numbers, dissimilar origination/value and physical size; same city or ZIP. Requires independent review.'):
                degree[a['record_id']]+=1;degree[b['record_id']]+=1;used+=1
            if used>=limit:break
        other=[x for x in candidates if x[0] not in selected];rng.shuffle(other)
        for key,a,b in other[:pos]:record(a,b,0,'local_random_negative','Distinct street numbers, dissimilar origination/value and physical size; same city or ZIP. Requires independent review.')
        elsewhere=sorted([(key,a,b) for key,(a,b) in remote.items() if split[a['record_id']]==part])
        rng.shuffle(elsewhere)
        for key,a,b in elsewhere[:pos//2]:record(a,b,0,'different_state_same_name','Same name but separate state and street address; origination/valuation differ. Requires independent review.')
    rec.sort(key=lambda r:(r['partition'],r['pair_id']))
    write_csv(DATA/'silver_labels.csv',rec)
    review=[]
    for p in rec:
        a,b=by[p['left_id']],by[p['right_id']]
        cols=['trust','accession','asset_number','name','address','city','state','zip','type','area','units','year','origination','maturity','valuation','valuation_date','file_url']
        # Export evidence and provisional labels; reviewer should enter verified label,
        # optionally use independent prospectus or map/address evidence.
        review.append({**p,**{f'left_{k}':a[k] for k in cols},**{f'right_{k}':b[k] for k in cols},
                       'reviewer_label':'','reviewer_name':'','reviewer_evidence_url':'','reviewer_notes':''})
    write_csv(DATA/'review_queue.csv',review)
    blind=[{k:v for k,v in r.items() if k not in {'label','stratum','label_status','label_reason'}} for r in review]
    random.Random(891012).shuffle(blind)
    blind_path=DATA/'review_queue_blind.csv'
    if not blind_path.exists():
        write_csv(blind_path,blind)
    elif {r['pair_id'] for r in read_csv(blind_path)}!={r['pair_id'] for r in blind}:
        # Preserve a user's ongoing independent review rather than overwriting it.
        write_csv(DATA/'review_queue_blind_new.csv',blind)
        print('Pair set changed; wrote review_queue_blind_new.csv without overwriting the existing review.')
    # Matching functions never use fingerprint inputs.
    print('Silver benchmark distribution:',Counter((r['partition'],r['label'],r['stratum']) for r in rec))
    print('Total:',len(rec))
if __name__=='__main__':main()
