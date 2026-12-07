import gc, math, random, time, os
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset,DataLoader
from sklearn.metrics import accuracy_score,recall_score,f1_score,log_loss
from . import CLASSES
from .audio import feature,windows,normalize_wave
from .models import CNN,BiLSTM,WLSHead,WavLM
from .util import seed_all,write,read,identity,digest,git_commit,durable_checkpoint,load_checkpoint,checkpoint_exists,stamp

@lru_cache(maxsize=8)
def pooled_shard_memmap(path):
    """A bounded local mmap avoids decompressing a full shard for each sampled row."""
    path=Path(path);mapped=path.with_suffix('.pooled.npy');meta_path=path.with_suffix('.pooled.json')
    st=path.stat();fingerprint={'bytes':st.st_size,'mtime_ns':st.st_mtime_ns}
    compatible=False
    if mapped.exists() and meta_path.exists():
        meta=read(meta_path);compatible=meta['source_stat']==fingerprint and mapped.stat().st_size==meta['mapped_bytes']
    if not compatible:
        with np.load(path) as z:values=z['features']
        temp=mapped.with_suffix('.temporary.npy');np.save(temp,values)
        check=np.load(temp,mmap_mode='r')
        if not np.array_equal(values,check):raise IOError('Local memmap value verification failed')
        shape=list(values.shape);dtype=str(values.dtype);del check;os.replace(temp,mapped)
        write(meta_path,{'source_stat':fingerprint,'source_sha256':digest(path),'mapped_sha256':digest(mapped),
            'mapped_bytes':mapped.stat().st_size,'shape':shape,'dtype':dtype})
    values=np.load(mapped,mmap_mode='r');meta=read(meta_path)
    if list(values.shape)!=meta['shape'] or str(values.dtype)!=meta['dtype']:raise IOError('Local memmap metadata mismatch')
    return values

class Records(Dataset):
    def __init__(self,cfg,df,kind,stats=None,index=None,training=False):
        self.cfg=cfg;self.rows=list(df.itertuples());self.kind=kind;self.stats=stats;self.index=index;self.training=training
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];sid=r.sample_id
        if self.kind=='wavlm_frozen':
            path,j=self.index[sid]
            x=pooled_shard_memmap(str(path))[j].astype('float32')
        elif self.kind in ['cnn','bilstm']:
            x=np.load(Path(self.cfg['feature_cache_root'])/(self.kind+'_'+sid.replace(':','_')+'.npy'))
            # Core clips longer than 8s are windowed below during inference.
            if self.training and x.shape[-1]>800:
                start=np.random.randint(x.shape[-1]-800+1);x=x[:,start:start+800]
            s=self.stats[self.kind];x=(x-np.array(s['mean'],dtype='float32')[:,None])/np.array(s['std'],dtype='float32')[:,None]
        else:
            x,_=sf.read(Path(self.cfg['local_cache_root'])/'waveforms'/(sid.replace(':','_')+'.wav'),dtype='float32')
            if self.training:x=windows(x,True,np.random.default_rng(np.random.randint(2**31)))[0][0]
            if self.training and self.cfg['augmentation']:
                x=x*np.random.uniform(.8,1.2)+np.random.normal(0,np.sqrt(np.mean(x*x))*.01,x.shape).astype('float32')
            x=normalize_wave(x)
        return torch.tensor(x,dtype=torch.float32),CLASSES.index(r.canonical_label),i

def collate(batch):
    xs,ys,ids=zip(*batch);lens=torch.tensor([x.shape[-1] for x in xs]);shape=list(xs[0].shape);shape[-1]=int(lens.max())
    x=torch.zeros((len(xs),*shape),dtype=torch.float32)
    for i,v in enumerate(xs):x[i,...,:v.shape[-1]]=v
    return x,torch.tensor(ys),lens,torch.tensor(ids)

def build(kind,backbone=None,head_shape=None):
    if kind=='cnn':return CNN()
    if kind=='bilstm':return BiLSTM()
    if kind=='wavlm_frozen':return WLSHead(*head_shape)
    return WavLM(backbone['model_id'],backbone['revision'],kind.removeprefix('wavlm_'))

def score(y,logits):
    p=torch.softmax(torch.tensor(logits,dtype=torch.float32),-1).numpy();pred=p.argmax(1)
    return {'loss':float(log_loss(y,p,labels=list(range(6)))),'accuracy':float(accuracy_score(y,pred)),
        'uar':float(recall_score(y,pred,labels=list(range(6)),average='macro',zero_division=0)),
        'macro_f1':float(f1_score(y,pred,labels=list(range(6)),average='macro',zero_division=0))}

def infer(model,ds,batch_size):
    model.eval();ys=[];zs=[];ix=[]
    # One utterance at a time for deterministic windows with duration-weighted logits.
    with torch.inference_mode():
        for x,y,i in ds:
            window=800 if ds.kind in ['cnn','bilstm'] else 128000
            pieces=[x] if ds.kind=='wavlm_frozen' else [x[...,j:j+window] for j in range(0,x.shape[-1],window)]
            total=0;z=None
            for v in pieces:
                if ds.kind.startswith('wavlm_') and ds.kind!='wavlm_frozen' and v.shape[-1]<400:
                    v=torch.nn.functional.pad(v,(0,400-v.shape[-1]))
                xx=v[None].cuda();length=torch.tensor([v.shape[-1]],device='cuda')
                with torch.autocast('cuda',dtype=torch.float16):out=model(xx,length).float()[0]
                n=v.shape[-1];z=out*n if z is None else z+out*n;total+=n
            ys.append(y);zs.append((z/total).cpu().numpy());ix.append(i)
    return np.array(ys),np.stack(zs),np.array(ix)

def amp_optimizer_step(model,opt,scaler):
    """Let GradScaler skip overflowing updates and reduce its scale safely."""
    scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    finite=bool(torch.isfinite(norm))
    old_scale=scaler.get_scale()
    scaler.step(opt)  # checks the Inf/NaN flags recorded by unscale_; skips unsafe updates
    scaler.update()
    opt.zero_grad(set_to_none=True)
    return finite,float(norm),old_scale,scaler.get_scale()

def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def rng_restore(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])

def train(cfg,df,kind,seed,stats=None,index=None,backbone=None,smoke=False,stop_epoch=None):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU training is forbidden')
    seed_all(seed);root=Path(cfg['drive_root']);suffix=('_'+backbone['model_id'].split('/')[-1]) if backbone else ''
    run_id=f'{kind}{suffix}_seed{seed}'+('_smoke' if smoke else '')
    out=root/'runs'/run_id;out.mkdir(parents=True,exist_ok=True)
    run_cfg={**cfg,'kind':kind,'seed':seed,'backbone_identity':backbone,'smoke':smoke,'source_commit':git_commit()}
    key=identity({'config':run_cfg,'manifest':digest(root/'manifests/english_v1/manifest.csv'),'stats':stats,
        'cache_index_ids':sorted(index) if index else None})
    if (out/'completed.json').exists():
        marker=read(out/'completed.json')
        if marker['identity']!=key:raise ValueError('Completed run incompatible: '+run_id)
        load_checkpoint(out/'checkpoints/best.pt',key);return run_id
    tr=df[df.split=='train'];va=df[df.split=='validation']
    if smoke:tr=tr.sample(min(96,len(tr)),random_state=seed);va=va.sample(min(48,len(va)),random_state=seed)
    if cfg.get('limit') is not None and not smoke:raise ValueError('Full training cannot use sample limit')
    dtr=Records(cfg,tr,kind,stats,index,True);dva=Records(cfg,va,kind,stats,index)
    head_shape=None
    if kind=='wavlm_frozen':head_shape=dtr[0][0].shape
    model=build(kind,backbone,head_shape).cuda();torch.cuda.reset_peak_memory_stats()
    params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    groups=[{'params':[p for n,p in params if not n.startswith('backbone.')],'lr':cfg['head_lr']}]
    if any(n.startswith('backbone.') for n,p in params):groups.append({'params':[p for n,p in params if n.startswith('backbone.')],'lr':cfg['backbone_lr']})
    opt=torch.optim.AdamW(groups,weight_decay=cfg['weight_decay']);epochs=2 if smoke else cfg['epochs']
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs);scaler=torch.amp.GradScaler('cuda')
    mb=cfg['wavlm_microbatch'] if kind in ['wavlm_partial','wavlm_full'] else cfg['microbatch']
    accum=max(1,math.ceil(cfg['effective_batch']/mb));loader=DataLoader(dtr,batch_size=mb,shuffle=True,num_workers=0,collate_fn=collate)
    history=[];start=0;step=0;best=(-1,-1,float('-inf'));bad=0;last=out/'checkpoints/last.pt'
    write(out/'config.json',{**run_cfg,'identity':key,'head_shape':head_shape,'n_train':len(tr),'n_validation':len(va),
        'trainable_parameters':sum(p.numel() for n,p in params),'trainable_names':[n for n,p in params],
        'augmentation_policy':'disabled' if not cfg['augmentation'] else ('waveform-only-finetuning' if 'partial' in kind or 'full' in kind else 'unsupported')})
    if cfg['augmentation'] and kind not in ['wavlm_partial','wavlm_full']:raise ValueError('Requested augmentation is not implemented for this cached mode')
    write(out/'environment.json',read(root/'environment/runtime.json'))
    if checkpoint_exists(last) and cfg['resume']:
        ck=load_checkpoint(last,key);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        history=ck['history'];start=ck['epoch']+1;step=ck['step'];best=tuple(ck['best']);bad=ck['bad'];rng_restore(ck['rng'])
        print('Resumed',run_id,'from epoch',start,flush=True)
    begin=time.monotonic();gradient_evidence={};first_before=None;overflow_events=read(out/'amp_overflows.json') if (out/'amp_overflows.json').exists() else [];consecutive_overflows=0
    for epoch in range(start,epochs):
        model.train();opt.zero_grad(set_to_none=True);loss_sum=0;count=0;epoch_start=time.monotonic();preds=[];labels=[]
        for j,(x,y,lens,_) in enumerate(loader):
            x=x.cuda();y=y.cuda();lens=lens.cuda()
            if first_before is None and kind in ['wavlm_partial','wavlm_full']:
                first_before={n:p.detach().cpu().clone() for n,p in params if n.startswith('backbone.') and n.endswith('weight') and p.ndim==2}
            with torch.autocast('cuda',dtype=torch.float16):z=model(x,lens);loss=torch.nn.functional.cross_entropy(z.float(),y)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite FP16 loss')
            # Correctly scale the final incomplete accumulation group.
            group_size=min(accum,len(loader)-(j//accum)*accum)
            scaler.scale(loss/group_size).backward();loss_sum+=float(loss.detach())*len(y);count+=len(y)
            labels.extend(y.cpu().tolist());preds.extend(z.detach().float().cpu().numpy())
            if (j+1)%accum==0 or j+1==len(loader):
                # Capture measured gradients without treating a transient AMP overflow as a fatal run failure.
                gradients={n:float(p.grad.detach().float().norm()) for n,p in params if p.grad is not None} if not gradient_evidence else None
                finite,norm,old_scale,new_scale=amp_optimizer_step(model,opt,scaler)
                if not finite:
                    consecutive_overflows+=1
                    overflow_events.append({'epoch':epoch+1,'batch':j+1,'step':step,'old_scale':old_scale,'new_scale':new_scale})
                    write(out/'amp_overflows.json',overflow_events)
                    print(run_id,'AMP overflow: skipped unsafe update; scale',old_scale,'->',new_scale,flush=True)
                    if consecutive_overflows>=8:raise FloatingPointError('Persistent nonfinite gradients after 8 scale backoffs')
                else:
                    consecutive_overflows=0;step+=1
                    if not gradient_evidence:
                        gradient_evidence=gradients
                        write(out/'gradient_evidence.json',{'gradients':gradient_evidence,'finite':True,'values_are_scaled':True})
            if j%100==0:print(run_id,'epoch',epoch+1,'batch',j+1,'/',len(loader),'loss',float(loss.detach()),flush=True)
        yy,zz,_=infer(model,dva,mb);valid=score(yy,zz);train_scores=score(labels,np.array(preds));sched.step()
        row={'epoch':epoch+1,'seconds':time.monotonic()-epoch_start,'lr':opt.param_groups[0]['lr'],
            'amp_overflows_total':len(overflow_events),'peak_vram_bytes':torch.cuda.max_memory_allocated(),**{'train_'+k:v for k,v in train_scores.items()},**{'val_'+k:v for k,v in valid.items()}}
        history.append(row);pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        rank=(valid['uar'],valid['macro_f1'],-valid['loss']);improved=rank>best
        if improved:best=rank;bad=0
        else:bad+=1
        ck={'identity':key,'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),
            'epoch':epoch,'step':step,'best':best,'bad':bad,'history':history,'rng':rng_state(),'config':run_cfg,'class_order':CLASSES,
            'stats':stats,'manifest_sha256':digest(root/'manifests/english_v1/manifest.csv'),'head_shape':head_shape,
            'source_commit':git_commit(),'resume_policy':'epoch boundary; interrupted epoch restarts from prior verified boundary'}
        durable_checkpoint(last,ck)
        if improved:durable_checkpoint(out/'checkpoints/best.pt',ck)
        write(out/'progress.json',{'state':'running','epoch':epoch+1,'best_uar':best[0],'last_verified':stamp(),'run_id':run_id})
        print(run_id,row,flush=True)
        if stop_epoch and epoch+1>=stop_epoch:
            del model,opt;gc.collect();torch.cuda.empty_cache();return run_id
        if bad>=cfg['patience']:break
        if time.monotonic()-begin>cfg['max_training_seconds']:
            raise TimeoutError('Session time budget; verified epoch checkpoint saved; resume same run')
    if first_before:
        changes={n:float((p.detach().cpu()-first_before[n]).abs().max()) for n,p in params if n in first_before}
        write(out/'backbone_weight_changes.json',changes)
        if not any(v>0 for v in changes.values()):raise RuntimeError('Backbone did not change')
    model.load_state_dict(load_checkpoint(out/'checkpoints/best.pt',key)['model']);yy,zz,ii=infer(model,dva,mb)
    np.savez_compressed(out/'validation_predictions.npz',labels=yy,logits=zz,ids=np.array([dva.rows[i].sample_id for i in ii]))
    if kind=='wavlm_frozen':write(out/'wls_weights.json',model.weights.detach().softmax(0).cpu().tolist())
    write(out/'completed.json',{'identity':key,'run_id':run_id,'best_uar':best[0],'best_macro_f1':best[1],
        'best_loss':-best[2],'epochs':len(history),'smoke':smoke,'state':'completed','finished':stamp()})
    del model,opt;gc.collect();torch.cuda.empty_cache();return run_id
