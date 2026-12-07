"""Recover a hash-matched complete epoch3 temporary; preserve all legacy files."""
import os,sys,shutil
from pathlib import Path
os.chdir('/content/emotion-detection');sys.path.insert(0,os.getcwd())
import torch
from ser.util import read,write,digest,identity,durable_checkpoint,load_checkpoint,checkpoint_reference,stamp
root=Path('/content/drive/MyDrive/GPT_SER_PROJECT');run=root/'runs/wavlm_partial_wavlm-large_seed42';directory=run/'checkpoints'
assert not (root/'status/active_run.json').exists()
source=directory/'last.uploading';local=Path('/tmp')/(identity(str(directory/'last.pt'))+'.pt')
expected='fb34c5c68b447ca47dd7d6a040ff269f8ff1a4ff9f69d65a6997591ff273210f'
assert digest(source)==expected and digest(local)==expected
ck=torch.load(source,map_location='cpu',weights_only=False);assert ck['epoch']==2 and ck['identity']==read(run/'config.json')['identity']
assert ck['manifest_sha256']==digest(root/'manifests/english_v1/manifest.csv')
# Existing best is independently verified; preserve its actual bytes and provenance.
old_best=load_checkpoint(directory/'best.pt',ck['identity']);old_rank=tuple(old_best['best'])
for name in ['last.pt','last.previous.pt','last.integrity.json','last.previous.integrity.json']:
    p=directory/name
    if p.exists():
        quarantine=directory/'legacy_copy_failure';quarantine.mkdir(exist_ok=True)
        if not (quarantine/name).exists():shutil.copyfile(p,quarantine/name)
durable_checkpoint(directory/'last.pt',ck);load_checkpoint(directory/'last.pt',ck['identity'])
if tuple(ck['best'])>old_rank:durable_checkpoint(directory/'best.pt',ck);load_checkpoint(directory/'best.pt',ck['identity'])
# The completed two-epoch pilot may have the same mutable-alias problem; its best contains full state.
pilot=root/'runs/wavlm_partial_wavlm-large_seed42_smoke';best=load_checkpoint(pilot/'checkpoints/best.pt',read(pilot/'config.json')['identity'])
try:load_checkpoint(pilot/'checkpoints/last.pt',best['identity'])
except OSError:
    assert best['epoch']==read(pilot/'completed.json')['epochs']-1
    durable_checkpoint(pilot/'checkpoints/last.pt',best)
write(run/'progress.json',{'state':'checkpoint_recovered','epoch':3,'best_uar':ck['best'][0],'last_verified':stamp(),'run_id':run.name})
write(root/'status/partial_epoch3_recovery.json',{'epoch':3,'best_uar':ck['best'][0],'original_complete_temporary_sha256':expected,'source_commit':ck['source_commit'],'new_last_object':str(checkpoint_reference(directory/'last.pt')[0]),'legacy_files_preserved':True,'at':stamp()})
print('EPOCH3_RECOVERED_VERIFIED',ck['best'],flush=True)
