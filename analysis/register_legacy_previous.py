"""Register the independently verified legacy best as the preserved prior epoch."""
import os,sys
from pathlib import Path
os.chdir('/content/emotion-detection');sys.path.insert(0,os.getcwd())
import torch
from ser.util import read,write,digest,stamp,load_checkpoint
root=Path('/content/drive/MyDrive/GPT_SER_PROJECT');run=root/'runs/wavlm_partial_wavlm-large_seed42';d=run/'checkpoints';p=d/'best.pt';meta=read(p.with_suffix('.integrity.json'))
assert digest(p)==meta['sha256']=='8c24ba326a97462362105077bc82dfaef9ca6e4f50093bedd2f9c70781a69672'
ck=torch.load(p,map_location='cpu',weights_only=False);assert ck['epoch']==0 and ck['identity']==read(run/'config.json')['identity']
assert ck['manifest_sha256']==digest(root/'manifests/english_v1/manifest.csv')
for role in ['last','best']:
    record=d/'commits'/(role+'_000001_'+meta['sha256']+'.json')
    obj={**meta,'role':role,'object':'best.pt','epoch':0,'identity':ck['identity'],'source_commit':ck['source_commit'],'verified_at':stamp(),'legacy_object_preserved':True}
    if not record.exists():write(record,obj)
    assert load_checkpoint(d/(role+'.previous.pt'),ck['identity'])['epoch']==0
print('LEGACY_PRIOR_EPOCH1_REGISTERED',meta['sha256'],flush=True)
