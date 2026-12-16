"""Training and exact document-level entity evaluation."""
import math, random, json, shutil
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, DataCollatorForTokenClassification, get_linear_schedule_with_warmup
from seqeval.metrics import f1_score as seq_f1
from seqeval.scheme import IOB2
from ner_core import LABELS,LABEL2ID,MODELS,encode_chunks,bio_spans


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False


def prepare(docs,tokenizer):
    rows=[]; metadata=[]
    for d in docs:
        for chunk in encode_chunks(tokenizer,d['words'],d['tags']):
            rows.append(chunk['features']); metadata.append((d['id'],chunk['first']))
    return rows,metadata


def scores(gold,pred):
    tp=len(gold&pred); fp=len(pred-gold); fn=len(gold-pred)
    p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
    return {'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0.,'tp':tp,'fp':fp,'fn':fn}


def evaluate_tags(docs,predictions):
    gold=set(); pred=set(); gold_bio=[]; pred_bio=[]
    for d in docs:
        tags=predictions[d['id']]; assert len(tags)==len(d['words'])
        gold.update((d['id'],a,b,t) for a,b,t in d['gold'])
        spans=bio_spans(tags,d['offsets']); pred.update((d['id'],a,b,t) for a,b,t,_,_ in spans)
        repaired=['O']*len(tags)
        for a,b,t,i,j in spans: repaired[i:j]=['B-'+t]+['I-'+t]*(j-i-1)
        gold_bio.append(d['tags']); pred_bio.append(repaired)
    result=scores(gold,pred)
    result['seqeval_f1']=seq_f1(gold_bio,pred_bio,mode='strict',scheme=IOB2,zero_division=0)
    for typ in ('Chemical','Disease'):
        result[typ+'_f1']=scores({x for x in gold if x[-1]==typ},{x for x in pred if x[-1]==typ})['f1']
    return result,gold,pred


def evaluate(model,docs,prepared,collator,device,batch_size=16):
    rows,meta=prepared; loader=DataLoader(rows,batch_size=batch_size,collate_fn=collator,shuffle=False)
    pred=defaultdict(list); losses=[]; total_tokens=0; pos=0; model.eval()
    with torch.inference_mode():
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()}; out=model(**batch)
            count=int((batch['labels']!=-100).sum()); losses.append(float(out.loss)*count); total_tokens+=count
            ids=out.logits.argmax(-1).cpu().tolist()
            for seq in ids:
                docid,first=meta[pos]; pos+=1; pred[docid].extend(LABELS[seq[i]] for i in first)
    metrics,gold,pred_set=evaluate_tags(docs,pred); metrics['loss']=sum(losses)/max(total_tokens,1)
    return metrics,gold,pred_set


def dictionary_from_training(docs):
    counts=defaultdict(Counter)
    for d in docs:
        for a,b,t,i,j in bio_spans(d['tags'],d['offsets']): counts[tuple(w.casefold() for w in d['words'][i:j])][t]+=1
    return {k:v.most_common(1)[0][0] for k,v in counts.items()}


def dictionary_predict(docs,dictionary):
    maximum=max(map(len,dictionary),default=1); predictions={}
    for d in docs:
        words=[w.casefold() for w in d['words']]; tags=['O']*len(words); i=0
        while i<len(words):
            for n in range(min(maximum,len(words)-i),0,-1):
                t=dictionary.get(tuple(words[i:i+n]))
                if t: tags[i:i+n]=['B-'+t]+['I-'+t]*(n-1); i+=n; break
            else: i+=1
        predictions[d['id']]=tags
    return predictions


def train_run(name,seed,lr,train,validation,root,epochs=5,batch_size=8,patience=2):
    seed_everything(seed); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run=Path(root)/f'{name}_seed{seed}_lr{lr:g}'; run.mkdir(parents=True,exist_ok=True)
    best=run/'best'; summary=run/'summary.json'; state_path=run/'resume.pt'
    if summary.exists() and (best/'config.json').exists():
        result=json.loads(summary.read_text()); print('Reusing completed run:',run.name); return result
    tokenizer=AutoTokenizer.from_pretrained(MODELS[name],use_fast=True)
    model=AutoModelForTokenClassification.from_pretrained(MODELS[name],num_labels=5,id2label=dict(enumerate(LABELS)),label2id=LABEL2ID).to(device)
    tr,_=prepare(train,tokenizer); va=prepare(validation,tokenizer)
    collator=DataCollatorForTokenClassification(tokenizer,pad_to_multiple_of=8)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.01)
    steps=math.ceil(len(tr)/batch_size)*epochs
    scheduler=get_linear_schedule_with_warmup(optimizer,int(.1*steps),steps)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    best_f1=-1.; stale=0; history=[]; best_metrics=None; start_epoch=1; best_epoch=None
    if state_path.exists():
        s=torch.load(state_path,map_location=device,weights_only=False) # only own locally generated trusted file
        model.load_state_dict(s['model']); optimizer.load_state_dict(s['optimizer']); scheduler.load_state_dict(s['scheduler']); scaler.load_state_dict(s['scaler'])
        history=s['history']; best_f1=s['best_f1']; stale=s['stale']; best_metrics=s['best_metrics']; best_epoch=s['best_epoch']; start_epoch=s['epoch']+1
    for epoch in range(start_epoch,epochs+1):
        if stale>=patience: break
        seed_everything(seed+epoch)
        loader=DataLoader(tr,batch_size=batch_size,shuffle=True,collate_fn=collator,generator=torch.Generator().manual_seed(seed+epoch))
        model.train(); loss_sum=0.; total=0
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()}; optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                out=model(**batch); loss=out.loss
            scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            old_scale=scaler.get_scale(); scaler.step(optimizer); scaler.update()
            if scaler.get_scale()>=old_scale: scheduler.step()
            count=int((batch['labels']!=-100).sum()); loss_sum+=float(loss.detach())*count; total+=count
        metrics,_,_=evaluate(model,validation,va,collator,device)
        history.append({'epoch':epoch,'train_loss':loss_sum/max(total,1),'val_loss':metrics['loss'],'val_f1':metrics['f1'],'val_seqeval_f1':metrics['seqeval_f1']})
        print(run.name,history[-1],flush=True)
        if metrics['f1']>best_f1:
            best_f1=metrics['f1']; best_metrics=metrics; best_epoch=epoch; stale=0
            model.save_pretrained(best,safe_serialization=True); tokenizer.save_pretrained(best)
        else: stale+=1
        temp=run/'resume.tmp'; torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'history':history,'best_f1':best_f1,'stale':stale,'best_metrics':best_metrics,'best_epoch':best_epoch,'epoch':epoch},temp); temp.replace(state_path)
        if stale>=patience: break
    result={'model':name,'seed':seed,'lr':lr,'epochs':epochs,'batch_size':batch_size,'best_epoch':best_epoch,'checkpoint':str(best),'history':history,**best_metrics}
    summary.write_text(json.dumps(result,indent=2)); state_path.unlink(missing_ok=True)
    del model,optimizer,scheduler,scaler
    if device.type=='cuda': torch.cuda.empty_cache()
    return result


def diagnostic_analysis(docs,gold,pred,tokenizer):
    """Exact-span F1 grouped by subword count per mention, plus exclusive error counts."""
    byid={d['id']:d for d in docs}; buckets=defaultdict(lambda:[set(),set()])
    for side,items in enumerate((gold,pred)):
        for x in items:
            pmid,a,b,t=x; mention=byid[pmid]['text'][a:b]
            from ner_core import words_offsets
            words,_=words_offsets(mention); n=len(tokenizer(words,is_split_into_words=True,add_special_tokens=False)['input_ids'])
            bucket='1' if n==1 else '2–3' if n<=3 else '4+'
            buckets[bucket][side].add(x)
    fragmentation=[{'pieces':k,**scores(g,p),'gold_support':len(g)} for k,(g,p) in sorted(buckets.items())]
    # Pair unmatched gold and predictions one-to-one by overlap, prioritizing same boundary then same type.
    missing=gold-pred; extra=pred-gold; candidates=[]
    bydoc=defaultdict(list)
    for x in extra: bydoc[x[0]].append(x)
    for g in missing:
        for p in bydoc[g[0]]:
            overlap=min(g[2],p[2])-max(g[1],p[1])
            if overlap>0: candidates.append((g[1:3]==p[1:3],g[3]==p[3],overlap,g,p))
    paired_g=set(); paired_p=set(); errors=Counter()
    for _,_,_,g,p in sorted(candidates,reverse=True):
        if g in paired_g or p in paired_p: continue
        paired_g.add(g); paired_p.add(p)
        errors['wrong_type' if g[1:3]==p[1:3] else 'boundary' if g[3]==p[3] else 'boundary_and_type']+=1
    errors['missed']=len(missing-paired_g); errors['false_positive']=len(extra-paired_p)
    return fragmentation,dict(errors)
