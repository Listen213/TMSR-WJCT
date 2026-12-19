from __future__ import annotations
from pathlib import Path
import json, math, csv, re, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import softmax
from scipy.signal import resample_poly
from modules.r1_m1.core import contexts, metric, paired, holm, save_json, array_sha
from modules.r1_m1.runtime import loader, infer, seed_all, lr_at, torch_load
from .protocol import prefix,calibration,fit_temperature,stop_metrics,choose_rule,save_csv,sliding_windows,check_windows,VERSION
from .train import atomic_npz,atomic_torch,cpu_state,state_sha
from .models import PrefixGRU,nparams

def aligned_context_logits(z,ds):
    ids=contexts(ds.rid,ds.ci)
    if not np.all(ds.y[ids]==ds.y[ids][:,:1]):raise ValueError("Mixed class context")
    return z[ids],ds.y[ids[:,0]],ids

def position_rows(z,ds,nc,dataset,seed,protocol,model):
    q,y,ids=aligned_context_logits(z,ds);cum=prefix(q);rows=[]
    for j in range(10):
        for name,zj in (("current_chunk",q[:,j]),("cumulative_prefix",cum[:,j])):
            rows.append({"dataset":dataset,"seed":seed,"protocol":protocol,"model":model,"seconds":3*(j+1),"rule":name,
                         **metric(y,zj.argmax(1),nc),"context_hash":array_sha(ds.indices[ids])})
    return rows

def calibration_cell(model,va,te,nc,device,path,seed,dataset,protocol,model_name,batch):
    vz,vy,vi=aligned_context_logits(infer(model,va,device,batch),va);tz,ty,ti=aligned_context_logits(infer(model,te,device,batch),te)
    v=prefix(vz);t=prefix(tz)
    # Single T learned from all validation prefixes. Positive T does not change argmax.
    T=fit_temperature(v,vy);rows=[];curve=[];selected=[]
    assert np.array_equal(t.argmax(2),(t/T).argmax(2))
    base={"dataset":dataset,"seed":seed,"protocol":protocol,"model":model_name,"temperature":T}
    for split,z,y in (("validation",v,vy),("test",t,ty)):
        for name,q in (("raw",z),("temperature",z/T)):
            for j in range(10):rows.append({**base,"split":split,"calibration":name,"seconds":3*(j+1),"n":len(y),**calibration(q[:,j],y)})
    rules=[("raw_confidence",v,t,"confidence",list(np.arange(.50,1.,.05).round(2))+[.99,1.1]),
           ("temperature_confidence",v/T,t/T,"confidence",list(np.arange(.50,1.,.05).round(2))+[.99,1.1]),
           ("stability",v,t,"stability",[2,3,4,5,10])]
    for name,zv,zt,rule,values in rules:
        chosen=choose_rule(zv,vy,nc,rule,values,max_drop=.01)
        if chosen is None:raise RuntimeError("No validation rule meets fixed-30 fallback")
        for th in values:
            for split,z,y in (("validation",zv,vy),("test",zt,ty)):
                row={**base,"rule":name,"threshold":float(th),"selected_on_validation":bool(th==chosen),"split":split,**stop_metrics(z,y,nc,rule,th)}
                curve.append(row)
                if th==chosen:selected.append(row)
    path=Path(path)
    save_csv(path/"calibration.csv",rows);save_csv(path/"early_exit_curve.csv",curve);save_csv(path/"selected_policy.csv",selected)
    atomic_npz(path/"prefix_logits.npz",val_logits=v,val_targets=vy,val_indices=va.indices[vi],test_logits=t,test_targets=ty,test_indices=te.indices[ti])
    save_json(path/"complete.json",{**base,"fit":"validation only, all 10 prefixes, shared temperature","deployment_rule":"fastest validation rule within 1 percentage point of fixed-30 accuracy; fallback at 30s","n_val":len(vy),"n_test":len(ty),"argmax_invariant":True})
    return rows,curve,selected

@torch.inference_mode()
def embed(model,ds,device,batch):
    hs=[];zs=[];model.eval()
    for x,_ in loader(ds,batch,False,0,device,0):
        h,z=model.encode(x.to(device));hs.append(h.cpu().numpy());zs.append(z.cpu().numpy())
    return np.concatenate(hs),np.concatenate(zs)

def gru_cell(model,tr,va,te,nc,device,folder,dataset,seed,protocol,batch,epochs=40):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    x,_=embed(model,tr,device,batch);v,vz=embed(model,va,device,batch);t,tz=embed(model,te,device,batch)
    vs,vy,vi=aligned_context_logits(vz,va);ts,ty,ti=aligned_context_logits(tz,te)
    windows=sliding_windows(tr.rid,tr.ci);check_windows(tr,windows)
    sig={"version":VERSION,"dataset":dataset,"seed":seed,"protocol":protocol,"epochs":epochs,"train_indices":array_sha(tr.indices),"val_indices":array_sha(va.indices),"test_indices":array_sha(te.indices),"encoder_state_sha256":state_sha(model)}
    # Frozen encoder, one unidirectional learned aggregator with identical context windows.
    seed_all(seed);agg=PrefixGRU(nc).to(device);ck=folder/"gru.pth"
    vh=torch.from_numpy(v[vi]).to(device);th=torch.from_numpy(t[ti]).to(device)
    if ck.exists():
        state=torch_load(ck)
        if state["signature"]!=sig:raise RuntimeError("GRU checkpoint signature mismatch; use new tag")
        agg.load_state_dict(state["state_dict"]);best_ep=state["best_epoch"]
    else:
        opt=torch.optim.AdamW(agg.parameters(),lr=1e-3,weight_decay=1e-4);best=None;history=[]
        for ep in range(1,epochs+1):
            rng=np.random.default_rng(np.random.SeedSequence([seed,ep,789]));agg.train();run=0.
            for _ in range(64):
                ids=windows[rng.integers(len(windows),size=32)];h=torch.from_numpy(x[ids]).to(device)
                y=torch.from_numpy(tr.y[ids[:,0]]).long().to(device);z=agg(h)
                ll=F.cross_entropy(z.reshape(-1,nc),y[:,None].expand(-1,10).reshape(-1))
                opt.zero_grad(set_to_none=True);ll.backward();torch.nn.utils.clip_grad_norm_(agg.parameters(),5.);opt.step();run+=float(ll.detach())
            agg.eval()
            with torch.no_grad():p=agg(vh).cpu().numpy()
            final=metric(vy,p[:,-1].argmax(1),nc);meanacc=float((p.argmax(2)==vy[:,None]).mean())
            key=(-final["accuracy"],-final["macro_f1"],-meanacc)
            if best is None or key<best["key"]:best={"key":key,"epoch":ep,"state":cpu_state(agg)}
            history.append({"epoch":ep,"loss":run/64,"val_30_acc":final["accuracy"],"val_30_f1":final["macro_f1"],"val_prefix_mean_acc":meanacc})
        best_ep=best["epoch"];agg.load_state_dict(best["state"])
        atomic_torch({"signature":sig,"state_dict":best["state"],"best_epoch":best_ep},ck);save_csv(folder/"history.csv",history)
    agg.eval()
    with torch.no_grad():gz=agg(th).cpu().numpy()
    # Explicit causal test, same prefix from truncated input.
    with torch.no_grad():
        if not torch.allclose(agg(th[:2,:3]),agg(th[:2])[:,:3],atol=1e-5,rtol=1e-5):raise RuntimeError("GRU future dependence")
    mz=prefix(ts);rows=[]
    for name,z,p in (("mean",mz,0),("gru",gz,nparams(agg))):
        for j in range(10):
            rows.append({"dataset":dataset,"seed":seed,"protocol":protocol,"aggregator":name,"seconds":3*(j+1),
                         "extra_parameters":p,"encoder_parameters":nparams(model),"state_floats":nc+1 if name=="mean" else 32,
                         "best_epoch":best_ep if name=="gru" else "",**metric(ty,z[:,j].argmax(1),nc)})
    save_csv(folder/"trajectory.csv",rows)
    atomic_npz(folder/"predictions.npz",mean_logits=mz,gru_logits=gz,y=ty,context_global_indices=te.indices[ti])
    save_json(folder/"complete.json",{"signature":sig,"best_epoch":best_ep,"training_contexts":len(windows),"validation_contexts":len(vy),"test_contexts":len(ty),"encoder_frozen":True,"causal_check":True})
    return rows

def norm_mel(power):
    x=torch.log1p(torch.clamp(power.float(),min=0))
    return (x-x.mean(dim=(-2,-1),keepdim=True))/(x.std(dim=(-2,-1),unbiased=False,keepdim=True)+1e-6)

def make_wave_cache(bundle,te,raw_root,device,path):
    """Use exact original ShipsEar WAV + clip index; build only once.
    Interventions: silence entire quarter (preserve time), excise quarter (shorter input).
    No external/noise simulation claim beyond the actual controlled interventions.
    """
    import soundfile as sf
    import torchaudio
    path=Path(path);sig={"version":VERSION,"global_indices":array_sha(te.indices),"raw_root":str(Path(raw_root).resolve())}
    if path.is_file():
        q=torch_load(path)
        if q["signature"]!=sig:raise RuntimeError("Wave cache signature mismatch")
        return q
    files=bundle.obj.get("files")
    if files is None:raise RuntimeError("Original ShipsEar feature cache missing files metadata")
    mel=torchaudio.transforms.MelSpectrogram(sample_rate=16000,n_fft=4096,win_length=4096,hop_length=1024,n_mels=128,power=2.,center=True,norm=None,mel_scale="htk").to(device)
    waves=np.empty((len(te),48000),np.float32)
    for rid in sorted(set(te.rid.tolist())):
        loc=np.flatnonzero(te.rid==rid);fn=str(files[int(te.indices[loc[0]])]).split("::clip")[0];file=Path(raw_root)/Path(fn).name
        if not file.is_file():raise FileNotFoundError(file)
        xx,sr=sf.read(file,dtype="float32",always_2d=False)
        if xx.ndim==2:xx=xx.mean(1)
        if sr!=16000:
            g=math.gcd(sr,16000);xx=resample_poly(xx,16000//g,sr//g).astype(np.float32)
        for i in loc:
            j=int(te.ci[i]);expect=str(files[int(te.indices[i])])
            if expect.split("::clip")[0]!=fn or int(expect.rsplit("::clip",1)[1])!=j:raise RuntimeError("Raw clip mapping mismatch")
            q=xx[j*48000:(j+1)*48000]
            if len(q)!=48000:raise RuntimeError("Raw clip shorter than original")
            waves[i]=(q-q.mean())/(q.std()+1e-8)
    result={"signature":sig,"clean":[],"silence":[[] for _ in range(4)],"excise":[[] for _ in range(4)]}
    with torch.inference_mode():
        for i in range(0,len(waves),64):
            x=torch.from_numpy(waves[i:i+64]).to(device)
            result["clean"].append(norm_mel(mel(x).unsqueeze(1)).cpu())
            for q in range(4):
                lo=q*12000;hi=(q+1)*12000
                z=x.clone();z[:,lo:hi]=0
                result["silence"][q].append(norm_mel(mel(z).unsqueeze(1)).cpu())
                z=torch.cat([x[:,:lo],x[:,hi:]],1)
                result["excise"][q].append(norm_mel(mel(z).unsqueeze(1)).cpu())
    result["clean"]=torch.cat(result["clean"])
    for kind in ("silence","excise"):result[kind]=[torch.cat(v) for v in result[kind]]
    # Verify clean WAV front-end matches stored features, not merely sample length.
    cached,_=te.get(np.arange(len(te)));rmse=float((result["clean"]-cached).square().mean().sqrt())
    if rmse>.03:raise RuntimeError(f"Raw clean front-end mismatch RMSE={rmse:.6f}; check root/source preprocessing")
    result["clean_normalized_mel_rmse"]=rmse
    atomic_torch(result,path);return result

def feature_cell(model,te,wave,device,path,seed,name,batch=128):
    nc=5; clean=[];rawclean=[];zfeat=[[] for _ in range(4)];zs=[[] for _ in range(4)];ze=[[] for _ in range(4)]
    with torch.inference_mode():
        for i in range(0,len(te),batch):
            j=min(len(te),i+batch);x,_=te.get(np.arange(i,j));x=x.to(device)
            feat=model.forward_features(x);clean.append(model.logits_from_features(feat).cpu().numpy())
            rawclean.append(model(wave["clean"][i:j].to(device)).cpu().numpy())
            for q in range(4):
                zfeat[q].append(model.logits_from_features(model.leave_quarter_out(feat,q,4)).cpu().numpy())
                zs[q].append(model(wave["silence"][q][i:j].to(device)).cpu().numpy())
                ze[q].append(model(wave["excise"][q][i:j].to(device)).cpu().numpy())
    clean=np.concatenate(clean);rawclean=np.concatenate(rawclean);y=te.y
    variants={k:np.stack([np.concatenate(z) for z in arr],axis=1) for k,arr in (("feature_delete",zfeat),("wave_silence",zs),("wave_excise",ze))}
    base={"seed":seed,"model":name,"protocol":"fixed20_recording_disjoint","n":len(y)};rows=[];agreement=[]
    cm=metric(y,clean.argmax(1),nc)
    for kind,z in variants.items():
        p=z.argmax(2)
        for q in range(4):rows.append({**base,"condition":kind,"quarter":q+1,**metric(y,p[:,q],nc)})
        mm=metric(np.repeat(y,4),p.ravel(),nc)
        rows.append({**base,"condition":kind,"quarter":"all",**mm,"strict_all_masks_accuracy":float((p==y[:,None]).all(1).mean()),"accuracy_change_pp":100*(mm["accuracy"]-cm["accuracy"])})
    rows.extend([{**base,"condition":"clean_cached","quarter":"none",**cm},{**base,"condition":"clean_reconstructed","quarter":"none",**metric(y,rawclean.argmax(1),nc)}])
    p=softmax(variants["feature_delete"],axis=-1);target=np.broadcast_to(y[:,None,None],(len(y),4,1))
    ce=-np.log(np.take_along_axis(p,target,axis=2).squeeze(2).clip(1e-12))
    for kind in ("wave_silence","wave_excise"):
        q=softmax(variants[kind],axis=-1);mid=(p+q)/2
        js=.5*np.sum(p*np.log(p.clip(1e-12)/mid.clip(1e-12))+q*np.log(q.clip(1e-12)/mid.clip(1e-12)),axis=2)
        cq=-np.log(np.take_along_axis(q,target,axis=2).squeeze(2).clip(1e-12))
        agreement.append({**base,"comparison":kind,"prediction_agreement":float((p.argmax(2)==q.argmax(2)).mean()),
                          "mean_js_divergence":float(js.mean()),"worst_quarter_agreement":float((ce.argmax(1)==cq.argmax(1)).mean()),
                          "mean_absolute_true_class_probability_diff":float(np.abs(np.take_along_axis(p-q,target,axis=2)).mean())})
    path=Path(path);save_csv(path/"metrics.csv",rows);save_csv(path/"agreement.csv",agreement)
    atomic_npz(path/"masked_logits.npz",clean=clean,raw_clean=rawclean,y=y,global_indices=te.indices,**variants)
    save_json(path/"complete.json",{"wave_cache_clean_rmse":wave["clean_normalized_mel_rmse"],"clean_prediction_agreement":float((clean.argmax(1)==rawclean.argmax(1)).mean()),"interventions":"controlled one-quarter feature excision vs waveform silence and waveform excision; not arbitrary real acoustic losses"})
    return rows,agreement

def permutation_cell(model,te,device,seed,path):
    # Diagnostic only, not accuracy training: feature positions permuted vs input-time reversal.
    x,y=te.get(np.arange(min(128,len(te))));x=x.to(device)
    with torch.inference_mode():
        f=model.forward_features(x);a=model.logits_from_features(f)
        perm=torch.randperm(f.shape[-1],generator=torch.Generator().manual_seed(seed)).to(device)
        b=model.logits_from_features(f[...,perm]);c=model(x.flip(-1))
    row={"seed":seed,"n":len(x),"feature_permutation_max_abs_logit_diff":float((a-b).abs().max()),
         "input_time_reversal_mean_abs_logit_diff":float((a-c).abs().mean()),
         "input_time_reversal_prediction_agreement":float((a.argmax(1)==c.argmax(1)).float().mean())}
    save_json(path,row);return row
