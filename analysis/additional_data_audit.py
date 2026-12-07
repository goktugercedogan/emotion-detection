"""Independent audit; never modifies frozen manifests or selects model settings."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd,soundfile as sf
from sklearn.neighbors import NearestNeighbors
ROOT=Path('/content/drive/MyDrive/GPT_SER_PROJECT')
OUT=ROOT/'reports/additional_audit';OUT.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(ROOT/'manifests/english_v1/manifest.csv');valid=df[df.exclusion_reason.isna()].reset_index(drop=True)
wave=Path('/content/ser_cache/waveforms');featurekey=json.loads((ROOT/'manifests/english_v1/feature_stats.json').read_text())['identity']
cache=Path('/content/ser_cache/features')/featurekey
vectors=[]
for r in valid.itertuples():
    x=np.load(cache/('cnn_'+r.sample_id.replace(':','_')+'.npy'))
    x=x.reshape(16,8,-1).mean(1)
    # A coarse spectral-time fingerprint only retrieves candidates; it is not proof of duplication.
    x=np.stack([np.interp(np.linspace(0,x.shape[1]-1,16),np.arange(x.shape[1]),v) for v in x]).ravel()
    x-=x.mean();x/=np.linalg.norm(x)+1e-8;vectors.append(x)
vectors=np.asarray(vectors,dtype='float32');nn=NearestNeighbors(n_neighbors=4,metric='cosine',algorithm='brute',n_jobs=1).fit(vectors)
dist,idx=nn.kneighbors(vectors);candidates=[];verified=[]
for i in range(len(valid)):
    for d,j in zip(dist[i,1:],idx[i,1:]):
        if j<=i or d>.0005:continue
        a,b=valid.iloc[i],valid.iloc[j];ya,_=sf.read(wave/(a.sample_id.replace(':','_')+'.wav'),dtype='float32');yb,_=sf.read(wave/(b.sample_id.replace(':','_')+'.wav'),dtype='float32')
        # Amplitude-invariant correlation after length normalization; strong candidates need manual review.
        ya=np.interp(np.linspace(0,len(ya)-1,8192),np.arange(len(ya)),ya);yb=np.interp(np.linspace(0,len(yb)-1,8192),np.arange(len(yb)),yb)
        corr=float(np.corrcoef(ya,yb)[0,1]);record=dict(a=a.sample_id,b=b.sample_id,spectral_cosine=float(1-d),waveform_correlation=corr,cross_partition=a.split!=b.split)
        candidates.append(record)
        if abs(corr)>.995:verified.append(record)
pd.DataFrame(candidates,columns=['a','b','spectral_cosine','waveform_correlation','cross_partition']).to_csv(OUT/'near_duplicate_candidates.csv',index=False)
ex=df[df.exclusion_reason.notna()];ex.groupby(['corpus','canonical_label','exclusion_reason'],dropna=False).size().reset_index(name='count').to_csv(OUT/'exclusions_by_class.csv',index=False)
valid.groupby(['corpus','split','canonical_label']).size().reset_index(name='count').to_csv(OUT/'support.csv',index=False)
summary=dict(manifest_sha256=hashlib.sha256((ROOT/'manifests/english_v1/manifest.csv').read_bytes()).hexdigest(),n_valid=len(valid),retrieval='Top3 cosine neighbors of 16x16 Log-Mel fingerprints; cosine>=0.9995',verification='Waveform correlation after length normalization; abs(correlation)>0.995 is suspicious and requires manual review',candidates=len(candidates),suspicious=verified,cross_partition_suspects=sum(x['cross_partition'] for x in verified),limitations=['This heuristic cannot prove the absence of every near duplicate.','Cross-corpus actor identity reconciliation is unavailable.','VAD exclusions have not been manually listened to; exclusion counts by class are saved.'])
(OUT/'audit.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
