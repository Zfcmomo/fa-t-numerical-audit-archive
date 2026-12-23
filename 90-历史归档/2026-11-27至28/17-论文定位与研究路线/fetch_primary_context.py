"""Save selected primary pages for research positioning; not a literature survey."""
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, re, urllib.request, sys
sys.stdout.reconfigure(encoding='utf-8')
from html.parser import HTMLParser
from pathlib import Path
class PlainText(HTMLParser):
 def __init__(self): super().__init__(); self.parts=[]; self.skip=0
 def handle_starttag(self,tag,attrs):
  if tag in ('script','style'): self.skip+=1
 def handle_endtag(self,tag):
  if tag in ('script','style') and self.skip:self.skip-=1
 def handle_data(self,data):
  if not self.skip:self.parts.append(data)
BASE=Path(__file__).resolve().parent/'primary_context'; BASE.mkdir(exist_ok=True)
URLS={
 'ptx':'https://docs.nvidia.com/cuda/parallel-thread-execution/index.html',
 'flash4':'https://tridao.me/blog/2026/flash4/',
 'fixed_shift':'https://arxiv.org/abs/2610.02229',
 'tf32_compensation':'https://arxiv.org/abs/2203.03341',
}
def fetch(item):
 key,url=item
 try:
  cache=BASE/(key+'.html')
  if cache.exists(): raw=cache.read_bytes(); final=url
  else:
   req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
   with urllib.request.urlopen(req,timeout=25) as response:
    raw=response.read(); final=response.url
  (BASE/(key+'.html')).write_bytes(raw)
  parser=PlainText();parser.feed(raw.decode('utf-8',errors='replace'))
  text=re.sub(r'\s+',' ',' '.join(parser.parts)).strip()
  (BASE/(key+'.txt')).write_text(text,encoding='utf-8')
  if key=='ptx':
   terms=['minimum of 10','cvt.rn.tf32','precision and format','TensorFloat-32','rounding mode']
   snippets=[]
   for term in terms:
    for match in list(re.finditer(re.escape(term),text,re.I))[:6]:
     snippets.append(text[max(0,match.start()-160):match.end()+550])
   excerpt='\n'.join(snippets)
  else: excerpt=text[:12000]
  return {'key':key,'url':url,'final_url':final,'sha256':hashlib.sha256(raw).hexdigest(),'excerpt':excerpt}
 except Exception as exc:return {'key':key,'url':url,'error':repr(exc)}
with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(fetch,URLS.items()))
(BASE/'manifest.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
for row in results:
 print(json.dumps(row,ensure_ascii=False))
