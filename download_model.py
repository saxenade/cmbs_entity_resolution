"""Download the exact Hugging Face model revision used by the pilot."""
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'data/model'
REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
REPO='sentence-transformers/all-MiniLM-L6-v2'
FILES={'tokenizer.json':'tokenizer.json','onnx/model.onnx':'model.onnx'}
def main():
    MODEL.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for remote,local in FILES.items():
        url=f'https://huggingface.co/{REPO}/resolve/{REVISION}/{remote}'
        path=MODEL/local
        if not path.exists():
            print('Downloading',remote,flush=True)
            tmp=path.with_suffix(path.suffix+'.partial')
            with urlopen(Request(url,headers={'User-Agent':'CMBS Entity Resolution Research Pilot'}),timeout=120) as r,tmp.open('wb') as f:
                shutil.copyfileobj(r,f)
            tmp.replace(path)
        with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        manifest.append({'file':local,'url':url,'bytes':path.stat().st_size,'sha256':digest})
    (MODEL/'model_manifest.json').write_text(json.dumps({'model':REPO,'revision':REVISION,'files':manifest},indent=2))
    print('Embedding model downloaded and hashed',flush=True)
if __name__=='__main__':main()
