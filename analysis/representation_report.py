"""Fixed train-only WLS embedding visualization, independent of selection."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ser.util import read,write
from ser import CLASSES

def main(root):
    root=Path(root);out=root/'reports/representation';out.mkdir(parents=True,exist_ok=True)
    run=root/'runs/wavlm_frozen_wavlm-large_seed42';weights=np.array(read(run/'wls_weights.json'))
    index_path=next(p for p in (root/'feature_shards').glob('*/index.json') if read(p)['backbone']['model_id']=='microsoft/wavlm-large');meta=read(index_path)
    df=pd.read_csv(root/'manifests/english_v1/manifest.csv');subset=df[df.split=='train'].sort_values('sample_id').groupby('canonical_label',group_keys=False).sample(n=100,random_state=2026)
    rows={r.sample_id:r for r in subset.itertuples()};shards={}
    for sid in rows:
        p,j=meta['index'][sid];shards.setdefault(p,[]).append((sid,j))
    vectors={}
    for path,indices in shards.items():
        p=Path(path)
        if not p.exists():p=index_path.parent/p.name
        with np.load(p) as z:
            for sid,j in indices:
                assert str(z['ids'][j])==sid
                vectors[sid]=(z['features'][j].astype('float32')*weights[:,None]).sum(0)
    ids=sorted(vectors);x=np.stack([vectors[sid] for sid in ids]);reduced=PCA(n_components=50,random_state=2026).fit_transform(x)
    projected=TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',random_state=2026,max_iter=1000).fit_transform(reduced)
    frame=pd.DataFrame({'sample_id':ids,'x':projected[:,0],'y':projected[:,1],'emotion':[rows[s].canonical_label for s in ids],'corpus':[rows[s].corpus for s in ids]});frame.to_csv(out/'projection.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,field in zip(axes,['emotion','corpus']):
        for label,g in frame.groupby(field):ax.scatter(g.x,g.y,s=10,alpha=.7,label=label)
        ax.set(title='WavLM Large frozen seed42 | train n=600 | '+field,xlabel='t-SNE1 (arbitrary units)',ylabel='t-SNE2 (arbitrary units)');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'tsne.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));ax.bar(range(len(weights)),weights);ax.set(xlabel='Hidden-state layer (0=encoder input)',ylabel='Learned normalized WLS weight',title='WavLM Large frozen seed42 | best selection checkpoint');fig.tight_layout();fig.savefig(out/'wls.png');plt.close(fig)
    pd.DataFrame({'hidden_state_layer':range(len(weights)),'weight':weights}).to_csv(out/'wls.csv',index=False)
    write(out/'protocol.json',{'split':'train','sample_count':600,'sampling':'100 per canonical emotion after sorted sample IDs; random_state2026','model':'wavlm_frozen_wavlm-large_seed42','preprojection':'PCA50','tsne':{'perplexity':30,'max_iter':1000,'seed':2026,'init':'pca'},'limitation':'Visualization only; cluster separation is not classifier accuracy or evidence of natural-speech generalization'})
    print('REPRESENTATION_REPORT_SAVED',out,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/content/drive/MyDrive/GPT_SER_PROJECT');a=p.parse_args();main(a.root)
