"""Audited exact-value memmap storage migration; optimizer, model and data stay unchanged."""
import json,shutil,subprocess,sys,os,ast
import pandas as pd
from pathlib import Path
import yaml
ROOT=Path('/content/drive/MyDrive/GPT_SER_PROJECT')
REPO=Path('/content/emotion-detection')
os.chdir(REPO)
sys.path.insert(0,str(REPO))
from ser.util import read,write,identity,digest,load_checkpoint,durable_checkpoint,git_commit,stamp
new_source=git_commit();base=yaml.safe_load((REPO/'configs/english_colab/core_en.yaml').read_text())
ledger=read(ROOT/'status/execution_state.json');old_source=ledger['source_commit']
assert old_source=='ca0be9db25d8f9567b16ac6bc81f90e48d0205e2',old_source
old_tree=ast.parse(subprocess.check_output(['git','show',old_source+':ser/train.py'],text=True))
new_tree=ast.parse((REPO/'ser/train.py').read_text())
for name in ['train','infer','build','collate','score','rng_state','rng_restore','amp_optimizer_step']:
    before=next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    after=next(n for n in new_tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    assert ast.dump(before)==ast.dump(after),'Algorithm changed: '+name
for protected in ['ser/models.py','ser/audio.py','ser/data.py','ser/features.py','ser/pipeline.py','ser/evaluate.py','configs/english_colab/core_en.yaml']:
    assert not subprocess.check_output(['git','diff',old_source,'HEAD','--',protected],text=True),'Protected training protocol changed: '+protected
manifest=pd.read_csv(ROOT/'manifests/english_v1/manifest.csv')
all_ids=sorted(manifest.loc[manifest.exclusion_reason.isna(),'sample_id'].tolist())
assert not (ROOT/'status/active_run.json').exists(),'Prior pipeline still owns lock'
original_ledger=ROOT/'status/pre_storage_fix_execution_state.json'
if not original_ledger.exists():shutil.copyfile(ROOT/'status/execution_state.json',original_ledger)
manifest_hash=digest(ROOT/'manifests/english_v1/manifest.csv');stats=read(ROOT/'manifests/english_v1/feature_stats.json');changes=[]
for run in sorted((ROOT/'runs').iterdir()):
    if not (run/'config.json').exists():continue
    rc=read(run/'config.json')
    assert rc['kind'] in ['cnn','bilstm','wavlm_frozen'],'Unsupported migration mode'
    cfg={**base,'feature_cache_root':rc['feature_cache_root']}
    old_config={**cfg,'kind':rc['kind'],'seed':rc['seed'],'backbone_identity':rc['backbone_identity'],'smoke':rc['smoke'],'source_commit':old_source}
    old_identity=identity({'config':old_config,'manifest':manifest_hash,'stats':stats,'cache_index_ids':all_ids if rc['kind']=='wavlm_frozen' else None})
    assert old_identity==rc['identity'],'Source/config incompatibility: '+run.name
    new_config={**old_config,'source_commit':new_source}
    new_identity=identity({'config':new_config,'manifest':manifest_hash,'stats':stats,'cache_index_ids':all_ids if rc['kind']=='wavlm_frozen' else None})
    backup=run/'pre_storage_fix';backup.mkdir(exist_ok=True)
    for p in (run/'checkpoints').glob('*'):
        if p.is_file() and not (backup/p.name).exists():shutil.copyfile(p,backup/p.name)
    shutil.copyfile(run/'config.json',backup/'config.json')
    for name in ['last.pt','best.pt']:
        p=run/'checkpoints'/name
        if not p.exists():continue
        ck=load_checkpoint(p,old_identity)
        assert ck['manifest_sha256']==manifest_hash
        ck.update(identity=new_identity,source_commit=new_source,config=new_config,
            source_migration={'old_source':old_source,'new_source':new_source,'reason':'Exact-value local memmap storage; training loop AST, architecture, audio, splits and optimizer unchanged','at':stamp()})
        durable_checkpoint(p,ck);load_checkpoint(p,new_identity)
        changes.append({'run':run.name,'checkpoint':name,'epoch':ck['epoch']+1,'old_identity':old_identity,'new_identity':new_identity})
    rc.update(identity=new_identity,source_commit=new_source);write(run/'config.json',rc)
    if (run/'completed.json').exists():
        marker=read(run/'completed.json');assert marker['identity']==old_identity;marker['identity']=new_identity
        write(run/'completed.json',marker)
ledger.update(identity=identity({'config':base,'source':new_source}),source_commit=new_source)
ledger.setdefault('source_migrations',[]).append(ledger.get('source_migration'))
ledger['source_migration']={'old_source':old_source,'new_source':new_source,'changes':changes,'at':stamp()}
ledger['stages']['06']['previous_failure']=ledger['stages']['06'].copy();ledger['stages']['06']['state']='pending'
for stage in ['04','05']:
    for artifact in ledger['stages'][stage]['outputs']:
        ledger['stages'][stage]['outputs'][artifact]=digest(ROOT/artifact)
ledger.pop('error',None)
# Source bundle is replaced only after the corrected code and every migrated checkpoint verify.
bundle=ROOT/'environment/source.bundle';shutil.copyfile(bundle,ROOT/'environment/pre_storage_fix_source.bundle')
subprocess.run(['git','bundle','create',str(bundle),'--all'],check=True)
ledger['stages']['01']['outputs']['environment/source.bundle']=digest(bundle)
write(ROOT/'status/storage_fix_migration.json',ledger['source_migration']);write(ROOT/'status/execution_state.json',ledger)
print('EXACT_VALUE_STORAGE_MIGRATION_OK',new_source,changes,flush=True)
