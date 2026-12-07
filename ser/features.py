import os
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from .audio import feature,windows,normalize_wave,VERSION
from .util import write,read,identity,digest

def prepare_features(cfg,df):
    root=Path(cfg['drive_root']);wave=Path(cfg['local_cache_root'])/'waveforms'
    cache=Path(cfg['local_cache_root'])/'features';cache.mkdir(parents=True,exist_ok=True)
    key=identity({'manifest':digest(root/'manifests/english_v1/manifest.csv'),'preprocessing':VERSION,'features':'mel128-mfcc40-512-160-v1'})
    cache=cache/key;cache.mkdir(parents=True,exist_ok=True)
    cfg['feature_cache_root']=str(cache)
    statsfile=root/'manifests/english_v1/feature_stats.json'
    stats={}
    for kind in ['cnn','bilstm']:
        sums=None;squares=None;n=0
        for r in df[df.exclusion_reason.isna()].itertuples():
            out=cache/(kind+'_'+r.sample_id.replace(':','_')+'.npy')
            if not out.exists():
                y,_=sf.read(wave/(r.sample_id.replace(':','_')+'.wav'),dtype='float32')
                np.save(out,feature(y,kind))
            if r.split=='train':
                x=np.load(out,mmap_mode='r').astype('float64')
                if sums is None:sums=np.zeros(x.shape[0]);squares=sums.copy()
                sums+=x.sum(1);squares+=(x*x).sum(1);n+=x.shape[1]
        mean=sums/n;std=np.sqrt(np.maximum(squares/n-mean**2,1e-6))
        stats[kind]={'mean':mean.tolist(),'std':std.tolist(),'train_frames':n}
    stats['identity']=key
    if statsfile.exists() and read(statsfile)['identity']!=key:raise ValueError('Incompatible feature statistics')
    write(statsfile,stats)
    return cache,stats

def backbone_identity(cfg,model_id=None):
    from huggingface_hub import HfApi,snapshot_download
    model_id=model_id or cfg['backbone'];root=Path(cfg['drive_root']);p=root/'environment'/(model_id.replace('/','_')+'.json')
    if p.exists():info=read(p)
    else:
        meta=HfApi().model_info(model_id);info={'model_id':model_id,'revision':meta.sha};write(p,info)
    path=Path(snapshot_download(model_id,revision=info['revision'],allow_patterns=['config.json','preprocessor_config.json','model.safetensors','pytorch_model.bin']))
    hashes={f.name:digest(f) for f in path.iterdir() if f.is_file() and f.suffix in ['.json','.bin','.safetensors']}
    info['hashes']=hashes;info['snapshot_path']=str(path);write(p,info)
    return info

def extract_frozen(cfg,df,backbone):
    from .models import WavLM
    root=Path(cfg['drive_root']); manifest=digest(root/'manifests/english_v1/manifest.csv')
    key=identity({'manifest':manifest,'backbone':backbone,'version':VERSION,'pool':'meanstd-mask-v1'})
    dest=root/'feature_shards'/key;dest.mkdir(parents=True,exist_ok=True)
    local=Path(cfg['local_cache_root'])/'frozen'/key;local.mkdir(parents=True,exist_ok=True)
    rows=list(df[df.exclusion_reason.isna()].itertuples()); model=None; index={}
    for start in range(0,len(rows),64):
        name=f'{start//64:05}.npz';p=dest/name;check=dest/(name+'.json')
        if p.exists() and check.exists() and digest(p)==read(check)['sha256']:
            import shutil;shutil.copyfile(p,local/name)
        else:
            if model is None:
                model=WavLM(backbone['model_id'],backbone['revision'],'frozen').cuda().eval()
            values=[];ids=[]
            for r in rows[start:start+64]:
                y,_=sf.read(Path(cfg['local_cache_root'])/'waveforms'/(r.sample_id.replace(':','_')+'.wav'),dtype='float32')
                sums=None;total=0
                for w,n in windows(y):
                    x=torch.from_numpy(normalize_wave(w))[None].cuda();length=torch.tensor([len(w)],device='cuda')
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):v=model.pooled(x,length)[0].float().cpu().numpy()
                    sums=v*n if sums is None else sums+v*n;total+=n
                values.append((sums/total).astype('float16'));ids.append(r.sample_id)
            temp=local/name;np.savez_compressed(temp,features=np.stack(values),ids=ids)
            import shutil;shutil.copyfile(temp,p.with_suffix('.uploading'))
            if digest(p.with_suffix('.uploading'))!=digest(temp):raise IOError('Feature shard transfer failed')
            os.replace(p.with_suffix('.uploading'),p);write(check,{'sha256':digest(p),'key':key})
        with np.load(local/name) as z:
            for j,sid in enumerate(z['ids']):index[str(sid)]=[str(local/name),j]
        print('WavLM frozen extraction',min(start+64,len(rows)),'/',len(rows),flush=True)
    if model is not None:del model;torch.cuda.empty_cache()
    write(dest/'index.json',{'key':key,'index':index,'backbone':backbone})
    return index,key
