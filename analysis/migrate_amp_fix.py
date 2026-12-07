"""Explicit audited compatibility migration for the measured AMP bug fix only."""
import json,shutil,subprocess,sys,os
from pathlib import Path
import yaml
ROOT=Path('/content/drive/MyDrive/GPT_SER_PROJECT')
REPO=Path('/content/emotion-detection')
os.chdir(REPO)
sys.path.insert(0,str(REPO))
from ser.util import read,write,identity,digest,load_checkpoint,durable_checkpoint,git_commit,stamp
new_source=git_commit();base=yaml.safe_load((REPO/'configs/english_colab/core_en.yaml').read_text())
ledger=read(ROOT/'status/execution_state.json');old_source=ledger['source_commit']
assert old_source=='67c6306d31d7b2937ceb4b5499e0af5be8053077',old_source
assert not (ROOT/'status/active_run.json').exists(),'Prior pipeline still owns lock'
original_ledger=ROOT/'status/pre_amp_fix_execution_state.json'
if not original_ledger.exists():shutil.copyfile(ROOT/'status/execution_state.json',original_ledger)
manifest_hash=digest(ROOT/'manifests/english_v1/manifest.csv');stats=read(ROOT/'manifests/english_v1/feature_stats.json');changes=[]
for run in sorted((ROOT/'runs').iterdir()):
    if not (run/'config.json').exists():continue
    rc=read(run/'config.json')
    assert rc['kind']=='cnn' and rc['backbone_identity'] is None,'Only the observed CNN runs may migrate'
    cfg={**base,'feature_cache_root':rc['feature_cache_root']}
    old_config={**cfg,'kind':rc['kind'],'seed':rc['seed'],'backbone_identity':None,'smoke':rc['smoke'],'source_commit':old_source}
    old_identity=identity({'config':old_config,'manifest':manifest_hash,'stats':stats,'cache_index_ids':None})
    assert old_identity==rc['identity'],'Source/config incompatibility: '+run.name
    new_config={**old_config,'source_commit':new_source}
    new_identity=identity({'config':new_config,'manifest':manifest_hash,'stats':stats,'cache_index_ids':None})
    backup=run/'pre_amp_fix';backup.mkdir(exist_ok=True)
    for p in (run/'checkpoints').glob('*'):
        if p.is_file() and not (backup/p.name).exists():shutil.copyfile(p,backup/p.name)
    shutil.copyfile(run/'config.json',backup/'config.json')
    for name in ['last.pt','best.pt']:
        p=run/'checkpoints'/name
        if not p.exists():continue
        ck=load_checkpoint(p,old_identity)
        assert ck['manifest_sha256']==manifest_hash
        ck.update(identity=new_identity,source_commit=new_source,config=new_config,
            source_migration={'old_source':old_source,'new_source':new_source,'reason':'AMP overflow skip/backoff correction; no model/data/optimizer/scheduler change','at':stamp()})
        durable_checkpoint(p,ck);load_checkpoint(p,new_identity)
        changes.append({'run':run.name,'checkpoint':name,'epoch':ck['epoch']+1,'old_identity':old_identity,'new_identity':new_identity})
    rc.update(identity=new_identity,source_commit=new_source);write(run/'config.json',rc)
    if (run/'completed.json').exists():
        marker=read(run/'completed.json');assert marker['identity']==old_identity;marker['identity']=new_identity
        write(run/'completed.json',marker)
ledger.update(identity=identity({'config':base,'source':new_source}),source_commit=new_source)
ledger['source_migration']={'old_source':old_source,'new_source':new_source,'changes':changes,'at':stamp()}
ledger['stages']['04']['previous_failure']=ledger['stages']['04'].copy();ledger['stages']['04']['state']='pending'
ledger.pop('error',None)
# Source bundle is replaced only after the corrected code and every migrated checkpoint verify.
bundle=ROOT/'environment/source.bundle';shutil.copyfile(bundle,ROOT/'environment/pre_amp_fix_source.bundle')
subprocess.run(['git','bundle','create',str(bundle),'--all'],check=True)
ledger['stages']['01']['outputs']['environment/source.bundle']=digest(bundle)
write(ROOT/'status/amp_fix_migration.json',ledger['source_migration']);write(ROOT/'status/execution_state.json',ledger)
print('AUDITED_MIGRATION_OK',new_source,changes,flush=True)
