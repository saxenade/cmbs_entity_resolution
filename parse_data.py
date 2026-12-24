"""Preserve provenance and flatten the SEC CMBS XML asset/property hierarchy."""
from pathlib import Path
import csv,hashlib,re,unicodedata,xml.etree.ElementTree as ET
from decimal import Decimal,InvalidOperation
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
PROPERTY_FIELDS={
    'name':'propertyName','address':'propertyAddress','city':'propertyCity','state':'propertyState',
    'zip':'propertyZip','type':'propertyTypeCode','area':'netRentableSquareFeetSecuritizationNumber',
    'units':'unitsBedsRoomsSecuritizationNumber','year':'yearBuiltNumber','renovation':'yearLastRenovated',
    'valuation':'valuationSecuritizationAmount','valuation_date':'valuationSecuritizationDate',
    'county':'propertyCounty',
}
ASSET_FIELDS={'asset_number':'assetNumber','asset_type':'assetTypeNumber','origination':'originationDate',
              'maturity':'maturityDate','loan_amount':'originalLoanAmount',
              'number_properties':'NumberProperties','report_end':'reportingPeriodEndDate'}
MISSING={'','NA','N A','NAN','NONE','NULL','NOT APPLICABLE','UNKNOWN','VARIOUS','MULTIPLE','VARIOUS LOCATIONS','VARIOUS ADDRESSES'}
SUFFIX={'STREET':'ST','AVENUE':'AVE','ROAD':'RD','BOULEVARD':'BLVD','DRIVE':'DR','LANE':'LN','COURT':'CT',
        'PLACE':'PL','PARKWAY':'PKWY','HIGHWAY':'HWY','CIRCLE':'CIR','TERRACE':'TER','WAY':'WAY',
        'NORTH':'N','SOUTH':'S','EAST':'E','WEST':'W'}
ORDINAL={'FIRST':'1ST','SECOND':'2ND','THIRD':'3RD','FOURTH':'4TH','FIFTH':'5TH','SIXTH':'6TH',
         'SEVENTH':'7TH','EIGHTH':'8TH','NINTH':'9TH','TENTH':'10TH'}
def text_norm(s):
    s=unicodedata.normalize('NFKD',s or '').encode('ascii','ignore').decode().upper()
    s=re.sub(r'[^A-Z0-9]+',' ',s).strip()
    return '' if s in MISSING else s

def address_norm(s):
    # Preserve house numbers, unit tokens, directional information, and ranges.
    s=unicodedata.normalize('NFKD',s or '').encode('ascii','ignore').decode().upper()
    if text_norm(s)=='' or re.search(r'\b(?:VARIOUS|MULTIPLE)\b',s):return ''
    s=re.sub(r'[^A-Z0-9 -]+',' ',s)
    tokens=s.split()
    return ' '.join(ORDINAL.get(x,SUFFIX.get(x,x)) for x in tokens)

def zip_norm(s):
    s=(s or '').strip()
    if re.fullmatch(r'\d{1,5}',s):return s.zfill(5) if int(s)>0 else ''
    if re.fullmatch(r'\d{5}-?\d{4}',s):return s[:5]
    return ''

def numeric(s):
    try:
        v=Decimal((s or '').strip().replace(',',''))
        return str(v.normalize()) if v.is_finite() and v>0 else ''
    except (InvalidOperation,ValueError):return ''

def first_number(s):
    # Do not treat a range or multi-address property as a hard street-number conflict.
    m=re.match(r'^(\d+[A-Z]?)(?:\s|$)',s or '')
    return m.group(1) if m and not re.search(r'\bAND\b|\d-\d',s) else ''

def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write_csv(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows and not fields:raise ValueError(f'no rows for {path}')
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),extrasaction='ignore');w.writeheader();w.writerows(rows)

def parse():
    manifest=read_csv(DATA/'filings_manifest.csv')
    rows=[]
    for item in manifest:
        if item['status']!='ok':continue
        path=ROOT/item['xml_file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']: raise ValueError(f'checksum mismatch {path}')
        root=ET.parse(path).getroot()
        for e in root.iter():e.tag=e.tag.rsplit('}',1)[-1]
        for asset_idx,asset in enumerate(root.findall('assets')):
            ac={k:(asset.findtext(v) or '').strip() for k,v in ASSET_FIELDS.items()}
            for p_idx,p in enumerate(asset.findall('property')):
                row={'record_id':f"{item['accession']}:{asset_idx}:{p_idx}",
                     'cik':item['cik'],'accession':item['accession'],'trust':item['trust'],'file_url':item['url'],
                     **ac,**{k:(p.findtext(v) or '').strip() for k,v in PROPERTY_FIELDS.items()}}
                row.update(name_norm=text_norm(row['name']),address_norm=address_norm(row['address']),
                           city_norm=text_norm(row['city']),state_norm=text_norm(row['state']),zip_norm=zip_norm(row['zip']))
                row['house_number']=first_number(row['address_norm'])
                for k in ['area','units','year','valuation']:row[k+'_norm']=numeric(row[k])
                row['eligible']=int(bool(row['address_norm'] or row['name_norm']) and bool(row['state_norm'] or row['zip_norm'] or row['city_norm']))
                rows.append(row)
    write_csv(DATA/'properties.csv',rows)
    print(f'{len(rows)} property observations, {sum(int(r["eligible"]) for r in rows)} eligible')
    return rows
if __name__=='__main__':parse()
