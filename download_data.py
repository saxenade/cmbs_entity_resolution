"""Download a fixed, dated public SEC CMBS filing cohort with an auditable manifest."""
import argparse, csv, hashlib, json, os, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'raw'
SEARCH_URL = 'https://efts.sec.gov/LATEST/search-index?forms=ABS-EE&startdt=2025-01-01&enddt=2025-01-31&q=CMBS'
LOCK = threading.Lock()
LAST_CALL = 0.
UA = os.getenv("SEC_USER_AGENT", "CMBS Entity Resolution Research Pilot")
def sec_get(url, attempts=3):
    global LAST_CALL
    for attempt in range(attempts):
        with LOCK:
            time.sleep(max(0, 1.2 - (time.monotonic()-LAST_CALL)))
            LAST_CALL=time.monotonic()
        try:
            req=Request(url,headers={"User-Agent":UA,"Accept-Encoding":"identity"})
            with urlopen(req,timeout=40) as r: return r.read()
        except HTTPError as exc:
            if exc.code not in (429,500,502,503,504) or attempt==attempts-1: raise
            delay=max(5*(attempt+1), int(exc.headers.get("Retry-After","0")) if exc.headers.get("Retry-After","").isdigit() else 0)
            time.sleep(delay)
        except (TimeoutError,URLError):
            if attempt==attempts-1: raise
            time.sleep(5*(attempt+1))
    raise RuntimeError(url)

def read_search(refresh=False):
    path = ROOT/'data/sec_search_2025-01.json'
    if refresh or not path.exists(): path.write_bytes(sec_get(SEARCH_URL))
    return json.loads(path.read_text())

def retrieve(row):
    cik, accession, trust, date = row
    base=f'https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace("-","")}'
    path=RAW/f'{accession}.xml'
    meta=RAW/f'{accession}.json'
    try:
        if path.exists() and meta.exists():
            info=json.loads(meta.read_text()); return info
        idx=json.loads(sec_get(base+'/index.json'))
        xml=[x['name'] for x in idx['directory']['item'] if x['name'].lower().endswith('.xml') and re.search(r'102',x['name'])]
        if len(xml)!=1: raise ValueError(f'ambiguous EX-102 list: {xml}')
        url=base+'/'+xml[0]
        content=sec_get(url)
        if b'assetData' not in content[:1000] or b'cmbs' not in content[:1000]:
            raise ValueError('not recognized as CMBS assetData XML')
        path.write_bytes(content)
        info=dict(cik=cik,accession=accession,trust=trust,report_date=date,url=url,
                  xml_file=str(path.relative_to(ROOT)),sha256=hashlib.sha256(content).hexdigest(),
                  bytes=len(content),status='ok',error='')
        meta.write_text(json.dumps(info,indent=2))
        print('OK',trust,len(content),flush=True)
        return info
    except Exception as exc:
        print('FAILED',trust,str(exc),flush=True)
        return dict(cik=cik,accession=accession,trust=trust,report_date=date,url=base,
                    xml_file='',sha256='',bytes=0,status='failed',error=str(exc))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=34)
    parser.add_argument('--refresh-search',action='store_true')
    parser.add_argument('--workers',type=int,default=2,choices=[1,2])
    args=parser.parse_args()
    RAW.mkdir(parents=True,exist_ok=True)
    seen=set(); rows=[]
    for hit in read_search(args.refresh_search)['hits']['hits']:
        x=hit['_source']
        # Same report ending date; exclude amended/new issue snapshots and duplicates.
        if x['form']!='ABS-EE' or x.get('period_ending')!='2025-01-17' or len(x['ciks'])!=1: continue
        cik=x['ciks'][0]
        if cik in seen: continue
        seen.add(cik);rows.append((cik,hit['_id'].split(':')[0],x['display_names'][0].split('  (CIK')[0],x['period_ending']))
    rows=sorted(rows,key=lambda x:x[1])[:args.limit]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(retrieve,rows))
    with (ROOT/'data/filings_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader();writer.writerows(results)
    print(f'{sum(x["status"]=="ok" for x in results)}/{len(results)} filings downloaded',flush=True)
if __name__=='__main__':main()
