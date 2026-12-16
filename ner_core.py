"""Shared tokenization, BIO decoding and offline inference for BC5CDR."""
import re
from pathlib import Path
from functools import lru_cache
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification

LABELS = ['O', 'B-Chemical', 'I-Chemical', 'B-Disease', 'I-Disease']
LABEL2ID = {s:i for i,s in enumerate(LABELS)}
MODELS = {'bert':'bert-base-cased', 'biobert':'dmis-lab/biobert-base-cased-v1.2',
          'pubmedbert':'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract'}
MAX_LENGTH = 256
MAX_CHARS = 12000
LOW_CONFIDENCE = 0.70
# Fixed, annotation-independent surface segmentation; punctuation remains separate.
WORD_RE = re.compile(r'\w+|[^\w\s]', re.UNICODE)

def words_offsets(text):
    matches = list(WORD_RE.finditer(text))
    return [m.group() for m in matches], [(m.start(),m.end()) for m in matches]

def encode_chunks(tokenizer, words, tags=None):
    """Greedy non-overlapping word-boundary windows; first subword supervised only."""
    if not words:
        return []
    pieces = tokenizer(words, add_special_tokens=False, is_split_into_words=True,
                       return_attention_mask=False, return_token_type_ids=False)
    counts = [0]*len(words)
    for w in pieces.word_ids():
        counts[w] += 1
    budget = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=False)
    if any(c == 0 or c > budget for c in counts):
        raise ValueError('A word cannot be represented within the token budget.')
    chunks=[]; start=0
    while start < len(words):
        end=start; total=0
        while end < len(words) and total+counts[end] <= budget:
            total += counts[end]; end += 1
        enc = tokenizer(words[start:end], is_split_into_words=True, truncation=False)
        assert len(enc['input_ids']) <= MAX_LENGTH
        first=[]; labels=[]; prev=None
        for pos,w in enumerate(enc.word_ids()):
            if w is not None and w != prev:
                first.append(pos)
                labels.append(LABEL2ID[tags[start+w]] if tags is not None else -100)
            else:
                labels.append(-100)
            prev=w
        assert len(first)==end-start
        item=dict(enc)
        if tags is not None: item['labels']=labels
        chunks.append({'features':item,'first':first,'start':start,'end':end})
        start=end
    return chunks

def bio_spans(tags, offsets):
    """Decode BIO into (start,end,type,first_word,last_word_exclusive); repair orphan I."""
    out=[]; active=None
    for i, tag in enumerate(list(tags)+['O']):
        typ = tag[2:] if tag != 'O' else None
        if active and (tag=='O' or tag.startswith('B-') or active[0]!=typ):
            t,j=active; out.append((offsets[j][0],offsets[i-1][1],t,j,i)); active=None
        if tag!='O' and active is None: active=(typ,i)
    return out

def word_probabilities(model, tokenizer, words, device=None):
    device = device or next(model.parameters()).device
    model.eval(); results=[]
    with torch.inference_mode():
        for chunk in encode_chunks(tokenizer,words):
            batch={k:torch.tensor([v],device=device) for k,v in chunk['features'].items()}
            probs=model(**batch).logits[0].float().softmax(-1).cpu()
            results.extend(probs[chunk['first']].tolist())
    return results

def predict_text(model, tokenizer, text):
    if not isinstance(text,str) or not text.strip(): raise ValueError('Enter a non-empty abstract.')
    if len(text)>MAX_CHARS: raise ValueError(f'Input exceeds {MAX_CHARS} characters.')
    words, offsets=words_offsets(text)
    probs=word_probabilities(model,tokenizer,words)
    ids=[max(range(len(p)),key=p.__getitem__) for p in probs]
    tags=[LABELS[i] for i in ids]
    entities=[]
    for a,b,typ,i,j in bio_spans(tags,offsets):
        score=sum(probs[k][ids[k]] for k in range(i,j))/(j-i)
        entities.append({'text':text[a:b],'type':typ,'start':a,'end':b,
                         'confidence':score,'low_confidence':score<LOW_CONFIDENCE})
    return {'entities':entities,'words':words,'labels':tags,'probabilities':probs,'label_order':LABELS}

@lru_cache(maxsize=3)
def load_local_model(directory):
    path=Path(directory)
    if not (path/'config.json').exists(): raise FileNotFoundError(f'Missing exported model: {path}')
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
    model=AutoModelForTokenClassification.from_pretrained(path,local_files_only=True).to('cpu').eval()
    if [model.config.id2label[i] for i in range(len(LABELS))]!=LABELS:
        raise ValueError('Exported model label order differs from application.')
    return model,tokenizer
