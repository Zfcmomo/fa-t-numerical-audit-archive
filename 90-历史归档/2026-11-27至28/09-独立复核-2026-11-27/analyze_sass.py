from pathlib import Path
from collections import Counter
import re,json,gzip
ROOT=Path(__file__).parent
def read_sass(tag):
    p=ROOT/'sass'/(tag+'.sass.txt')
    return p.read_text() if p.exists() else gzip.decompress(p.with_suffix(p.suffix+'.gz').read_bytes()).decode()
allcounts={}; kernels={}
for tag in ['A','B','C','D','C2','D2']:
    text=read_sass(tag)
    sections=re.split(r'Function\s*:\s*(\S+)',text)
    counts=Counter(); entries=[]
    for i in range(1,len(sections),2):
        name,code=sections[i:i+2]
        c=Counter()
        for line in code.splitlines():
            m=re.match(r'\s*/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)(?=\s|;)',line)
            if m: c[m[1]]+=1
        if not c: continue
        counts.update(c)
        entries.append({'name':name,'instructions':sum(c.values()),'ops':dict(c)})
    allcounts[tag]={'instructions':sum(counts.values()),'functions':len(entries),'ops':dict(counts)}
    kernels[tag]=entries
(ROOT/'sass_counts.json').write_text(json.dumps({'totals':allcounts,'kernels':kernels},indent=2),encoding='utf-8')
for tag,row in allcounts.items():
    c=row['ops']
    print(tag, row['functions'],row['instructions'],{op:sum(v for k,v in c.items() if k.startswith(op)) for op in ['SHFL','FMNMX','REDUX','WARPSYNC','UMOV','UIADD3','MUFU','FFMA','UFFMA','UFMA','BRA','BSSY','BSYNC']})
for tag in ['C','C2']:
    print(tag,'first_kernel',kernels[tag][0]['name'], {op:sum(v for k,v in kernels[tag][0]['ops'].items() if k.startswith(op)) for op in ['SHFL','FMNMX','REDUX','WARPSYNC','BSSY','BSYNC']})
code=read_sass('C2').splitlines()
for i,line in enumerate(code):
    if re.search(r'\bREDUX\.',line):
        print('\n'.join(code[max(0,i-6):i+13]));break
