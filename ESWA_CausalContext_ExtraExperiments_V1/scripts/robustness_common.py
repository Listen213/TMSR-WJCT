from __future__ import annotations
import itertools, json, sys
from pathlib import Path
import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg,load_source_bundle,make_loader,get_group_array,full_contiguous_contexts,balanced_accuracy_by_group


def load_robust_cfg():
    with open(ROOT/'robustness_config.yaml','r',encoding='utf-8') as f:return yaml.safe_load(f)

def cls_metrics(y,p,num_classes):
    y=np.asarray(y,int);p=np.asarray(p,int);labels=list(range(int(num_classes)))
    pr,rc,f1,_=precision_recall_fscore_support(y,p,labels=labels,average='macro',zero_division=0)
    return {'n':int(len(y)),'accuracy':float(accuracy_score(y,p)),'macro_precision':float(pr),'macro_recall':float(rc),'macro_f1':float(f1)}

def checkpoint_state(path):
    o=torch.load(path,map_location='cpu',weights_only=False)
    if isinstance(o,dict) and 'state_dict' in o:return o['state_dict']
    return o

def source_wjct_checkpoint(src_root,seed):
    d=Path(src_root)/'outputs'/f'seed{int(seed)}'/'encoder_wjct'
    for name in ('model.pth','best.pth'):
        p=d/name
        if p.exists():return p
    return None

def ce_checkpoint(dataset,seed): return ROOT/'outputs'/'robustness_models'/'ce'/dataset/f'seed{int(seed)}'/'model.pth'

def save_json(obj,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')

def eval_temporal_feature_missing(model,ds,obj,dataset,num_classes,device,batch_size,num_workers,quarters=4):
    from itertools import combinations
    loader=make_loader(ds,batch_size,False,0,num_workers,device);model.eval()
    ys=[];rids=[];cis=[];gis=[];clean_logits=[]
    pred_by_drop={1:[],2:[]}
    with torch.no_grad():
        for x,y,r,ci,gi in loader:
            x=x.float().to(device,non_blocking=True);feat=model.forward_features(x);z=model.logits_from_features(feat)
            clean_logits.append(z.cpu());ys.extend(y.tolist());rids.extend(r.tolist());cis.extend(ci.tolist());gis.extend(gi.tolist())
            for d in (1,2):
                views=[]
                for combo in combinations(range(quarters),d):
                    zz=model.logits_from_features(model.leave_quarters_out(feat,combo,quarters));views.append(zz.argmax(1).cpu().numpy())
                pred_by_drop[d].append(np.stack(views,axis=1))
    z=torch.cat(clean_logits).numpy();y=np.asarray(ys,int);rid=np.asarray(rids,int);ci=np.asarray(cis,int);gi=np.asarray(gis,int);g=get_group_array(obj,gi,dataset)
    clean_pred=z.argmax(1);clean=cls_metrics(y,clean_pred,num_classes);clean['recording_balanced_accuracy']=balanced_accuracy_by_group(y,clean_pred,rid);clean['protocol_group_balanced_accuracy']=balanced_accuracy_by_group(y,clean_pred,g)
    out={'clean_3s':clean,'clean_logits':z,'y':y,'rid':rid,'ci':ci,'g':g}
    for d in (1,2):
        P=np.concatenate(pred_by_drop[d],axis=0) # [N, masks]
        yy=np.repeat(y,P.shape[1]);pp=P.reshape(-1)
        m=cls_metrics(yy,pp,num_classes);m['mask_patterns']=int(P.shape[1]);m['strict_robust_accuracy']=float(np.mean(np.all(P==y[:,None],axis=1)));m['mean_per_sample_mask_accuracy']=float(np.mean(P==y[:,None]));m['drop_from_clean_pp']=float(100*(m['accuracy']-clean['accuracy']))
        out[f'feature_drop_{d}q']=m
    return out

def eval_stream_missing_chunks(z,y,rid,ci,num_classes,context_k=10,drop_counts=(1,2,3)):
    contexts=full_contiguous_contexts(rid,ci,k=context_k,stride=context_k)
    if not contexts:return {'n_contexts':0,'clean_30s':None}
    Z=np.stack([z[q] for q in contexts]);Y=np.asarray([y[q[0]] for q in contexts],int)
    clean_pred=Z.mean(1).argmax(1);clean=cls_metrics(Y,clean_pred,num_classes)
    out={'n_contexts':int(len(contexts)),'clean_30s':clean}
    for d in drop_counts:
        combos=list(itertools.combinations(range(context_k),int(d)));preds=[]
        for combo in combos:
            keep=[j for j in range(context_k) if j not in combo];preds.append(Z[:,keep].mean(1).argmax(1))
        P=np.stack(preds,axis=1);yy=np.repeat(Y,P.shape[1]);pp=P.reshape(-1)
        m=cls_metrics(yy,pp,num_classes);m['drop_patterns']=int(P.shape[1]);m['strict_robust_accuracy']=float(np.mean(np.all(P==Y[:,None],axis=1)));m['mean_per_context_pattern_accuracy']=float(np.mean(P==Y[:,None]));m['drop_from_clean_pp']=float(100*(m['accuracy']-clean['accuracy']))
        out[f'drop_{d}_chunks']=m
    return out
