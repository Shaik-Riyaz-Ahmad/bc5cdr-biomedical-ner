"""Original BC5CDR PubTator splits, preserving document IDs and exact offsets."""
import io, zipfile, hashlib, re
from pathlib import Path
from collections import Counter
import requests
from ner_core import words_offsets, bio_spans
URL='https://huggingface.co/datasets/bigbio/bc5cdr/resolve/main/CDR_Data.zip'
SPLITS={'train':'CDR_TrainingSet.PubTator.txt','validation':'CDR_DevelopmentSet.PubTator.txt','test':'CDR_TestSet.PubTator.txt'}

def archive(path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        response=requests.get(URL,timeout=180); response.raise_for_status()
        if not zipfile.is_zipfile(io.BytesIO(response.content)): raise ValueError('Invalid archive')
        path.write_bytes(response.content)
    print('Corpus archive SHA256:',hashlib.sha256(path.read_bytes()).hexdigest())
    return path

def parse_pubtator(content):
    docs=[]
    for block in re.split(r'\n[ \t]*\n+',content.strip()):
        title=abstract=None; spans=[]; pmid=None
        for line in block.splitlines():
            if '|t|' in line and title is None: pmid,title=line.split('|t|',1)
            elif '|a|' in line and abstract is None: _,abstract=line.split('|a|',1)
            else:
                cols=line.split('\t')
                if len(cols)>=6 and cols[1].isdigit() and cols[2].isdigit() and cols[4] in ('Chemical','Disease'):
                    spans.append((int(cols[1]),int(cols[2]),cols[4],cols[3]))
        if title is None or abstract is None: raise ValueError('Missing title/abstract in PubTator record')
        text=title+' '+abstract
        for a,b,t,mention in spans:
            if text[a:b]!=mention: raise ValueError(f'Offset mismatch {pmid}: {text[a:b]!r} != {mention!r}')
        words, offsets=words_offsets(text); tags=['O']*len(words)
        starts={a:i for i,(a,b) in enumerate(offsets)}; ends={b:i+1 for i,(a,b) in enumerate(offsets)}
        issues=Counter(); gold=set((a,b,t) for a,b,t,m in spans)
        # Deterministic longest-first resolution; never change surface tokenization using gold.
        for a,b,t in sorted(gold,key=lambda x:(-(x[1]-x[0]),x)):
            if a not in starts or b not in ends: issues['non_word_boundary']+=1; continue
            i,j=starts[a],ends[b]
            if any(tag!='O' for tag in tags[i:j]): issues['overlap']+=1; continue
            tags[i:j]=['B-'+t]+['I-'+t]*(j-i-1)
        projected={(a,b,t) for a,b,t,_,_ in bio_spans(tags,offsets)}
        assert projected <= gold
        docs.append({'id':pmid,'text':text,'words':words,'offsets':offsets,'tags':tags,
                     'gold':gold,'issues':dict(issues)})
    return docs

def read_split(path,split):
    with zipfile.ZipFile(path) as z:
        matches=[n for n in z.namelist() if n.rsplit('/',1)[-1]==SPLITS[split]]
        if len(matches)!=1: raise ValueError(f'Expected one {SPLITS[split]}, got {matches}')
        content=z.read(matches[0]).decode('utf-8-sig').replace('\r\n','\n')
    docs=parse_pubtator(content)
    assert len(docs)==500 and len({d['id'] for d in docs})==500,(split,len(docs))
    return docs
