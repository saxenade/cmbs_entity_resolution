"""Fetch a pinned, quantized open-source instruction LLM; no API key required."""
from pathlib import Path
from urllib.request import Request,urlopen
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'data/model'
REPO='Qwen/Qwen2.5-1.5B-Instruct-GGUF'
REVISION='91cad51170dc346986eccefdc2dd33a9da36ead9'
NAME='qwen2.5-1.5b-instruct-q4_k_m.gguf'
def main():
    MODEL.mkdir(parents=True,exist_ok=True)
    path=MODEL/NAME
    url=f'https://huggingface.co/{REPO}/resolve/{REVISION}/{NAME}'
    if not path.exists():
        print('Downloading quantized LLM (approx. 1.1 GB)',flush=True)
        temp=path.with_suffix('.partial')
        with urlopen(Request(url,headers={'User-Agent':'CMBS Entity Resolution Research Pilot'}),timeout=180) as response,temp.open('wb') as f:
            shutil.copyfileobj(response,f)
        temp.replace(path)
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    (MODEL/'llm_manifest.json').write_text(json.dumps({'model':REPO,'revision':REVISION,'file':NAME,'url':url,'bytes':path.stat().st_size,'sha256':digest},indent=2))
    print('Downloaded and hashed',path.stat().st_size,flush=True)
if __name__=='__main__':main()
