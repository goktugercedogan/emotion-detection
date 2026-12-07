"""Audited isolated-worker orchestration migration; training math unchanged."""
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
assert old_source=='4f86400d2afb69932133baf11c857f258f66ee4b',old_source
old_tree=ast.parse(subprocess.check_output(['git','show',old_source+':ser/train.py'],text=True))
new_tree=ast.parse((REPO/'ser/train.py').read_text())
for name in ['train','infer','build','collate','score','rng_state','rng_restore','amp_optimizer_step']:
    before=next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    after=next(n for n in new_tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    assert ast.dump(before)==ast.dump(after),'Algorithm changed: '+name
for protected in ['ser/audio.py','ser/data.py','ser/features.py','ser/evaluate.py','configs/english_colab/core_en.yaml']:
    assert not subprocess.check_output(['git','diff',old_source,'HEAD','--',protected],text=True),'Protected training protocol changed: '+protected
# Only the explicit reentrant policy changes in model source; no completed fine-tune exists.
old_models=ast.parse(subprocess.check_output(['git','show',old_source+':ser/models.py'],text=True))
new_models=ast.parse((REPO/'ser/models.py').read_text())
for tree in [old_models,new_models]:
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='gradient_checkpointing_enable':
            node.keywords=[]
assert ast.dump(old_models)==ast.dump(new_models),'Unexpected model change'
assert not subprocess.check_output(['git','diff',old_source,'HEAD','--','ser/pipeline.py'],text=True)
assert not (ROOT/'status/selection_lock.json').exists(),'Final selection already locked; no new experiment migration'
manifest=pd.read_csv(ROOT/'manifests/english_v1/manifest.csv')
all_ids=sorted(manifest.loc[manifest.exclusion_reason.isna(),'sample_id'].tolist())
assert not (ROOT/'status/active_run.json').exists(),'Prior pipeline still owns lock'
original_ledger=ROOT/'status/pre_nonreentrant_fix_execution_state.json'
if not original_ledger.exists():shutil.copyfile(ROOT/'status/execution_state.json',original_ledger)
manifest_hash=digest(ROOT/'manifests/english_v1/manifest.csv');stats=read(ROOT/'manifests/english_v1/feature_stats.json');changes=[]
for run in sorted((ROOT/'runs').iterdir()):
    if not (run/'config.json').exists():continue
    rc=read(run/'config.json')
    assert rc['kind'] in ['cnn','bilstm','wavlm_frozen','wavlm_partial','wavlm_full'],'Unsupported migration mode'
    assert rc['kind'] in ['cnn','bilstm','wavlm_frozen'] or not (run/'checkpoints/last.pt').exists(),'Unexpected fine-tuning checkpoint'
    if rc['kind'] in ['wavlm_partial','wavlm_full']:continue
    cfg={**base,'feature_cache_root':rc['feature_cache_root']}
    old_config={**cfg,'kind':rc['kind'],'seed':rc['seed'],'backbone_identity':rc['backbone_identity'],'smoke':rc['smoke'],'source_commit':old_source}
    # Stage08 supplies the frozen index to baselines too; preserve that exact identity scope.
    scopes=[scope for scope in [None,all_ids] if rc['identity'] in [identity({'config':{**old_config,'source_commit':source},'manifest':manifest_hash,'stats':stats,'cache_index_ids':scope}) for source in [old_source,new_source]]]
    assert len(scopes)==1,'Source/config incompatibility: '+run.name
    index_scope=scopes[0]
    old_identity=identity({'config':old_config,'manifest':manifest_hash,'stats':stats,'cache_index_ids':index_scope})
    new_config={**old_config,'source_commit':new_source}
    new_identity=identity({'config':new_config,'manifest':manifest_hash,'stats':stats,'cache_index_ids':index_scope})
    backup=run/'pre_nonreentrant_fix';backup.mkdir(exist_ok=True)
    for p in (run/'checkpoints').glob('*'):
        if p.is_file() and not (backup/p.name).exists():shutil.copyfile(p,backup/p.name)
    if not (backup/'config.json').exists():shutil.copyfile(run/'config.json',backup/'config.json')
    for name in ['last.pt','best.pt']:
        p=run/'checkpoints'/name
        if not p.exists():continue
        ck=load_checkpoint(p)
        assert ck['identity'] in [old_identity,new_identity],'Incompatible checkpoint: '+str(p)
        assert ck['manifest_sha256']==manifest_hash
        ck.update(identity=new_identity,source_commit=new_source,config=new_config,
            source_migration={'old_source':old_source,'new_source':new_source,'reason':'Nonreentrant fine-tuning checkpointing; completed baseline/frozen math and data unchanged; no fine-tune checkpoint reused','at':stamp()})
        durable_checkpoint(p,ck);load_checkpoint(p,new_identity)
        changes.append({'run':run.name,'checkpoint':name,'epoch':ck['epoch']+1,'old_identity':old_identity,'new_identity':new_identity})
    rc.update(identity=new_identity,source_commit=new_source);write(run/'config.json',rc)
    if (run/'completed.json').exists():
        marker=read(run/'completed.json');assert marker['identity'] in [old_identity,new_identity];marker['identity']=new_identity
        write(run/'completed.json',marker)
ledger.update(identity=identity({'config':base,'source':new_source}),source_commit=new_source)
ledger.setdefault('source_migrations',[]).append(ledger.get('source_migration'))
ledger['source_migration']={'old_source':old_source,'new_source':new_source,'changes':changes,'at':stamp()}
ledger['stages']['07']['previous_attempt']=ledger['stages']['07'].copy();ledger['stages']['07']['state']='pending'
ledger['stages']['08']['previous_attempt']=ledger['stages']['08'].copy();ledger['stages']['08']['state']='pending'
if (ROOT/'status/finetuning_attempts.json').exists():shutil.copyfile(ROOT/'status/finetuning_attempts.json',ROOT/'status/pre_nonreentrant_finetuning_attempts.json')
for stage in ['04','05','06']:

    for artifact in ledger['stages'][stage]['outputs']:
        ledger['stages'][stage]['outputs'][artifact]=digest(ROOT/artifact)
ledger.pop('error',None)
# Source bundle is replaced only after the corrected code and every migrated checkpoint verify.
bundle=ROOT/'environment/source.bundle';shutil.copyfile(bundle,ROOT/'environment/pre_nonreentrant_fix_source.bundle')
subprocess.run(['git','bundle','create',str(bundle),'--all'],check=True)
ledger['stages']['01']['outputs']['environment/source.bundle']=digest(bundle)
write(ROOT/'status/nonreentrant_fix_migration.json',ledger['source_migration']);write(ROOT/'status/execution_state.json',ledger)
print('NONREENTRANT_SOURCE_MIGRATION_OK',new_source,changes,flush=True)
