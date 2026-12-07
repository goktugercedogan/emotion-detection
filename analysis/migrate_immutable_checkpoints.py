"""Storage-only compatibility bridge; preserves original checkpoint bytes/source."""
import os,sys,subprocess,ast,copy,shutil,json
from pathlib import Path
import pandas as pd
import yaml
ROOT=Path('/content/drive/MyDrive/GPT_SER_PROJECT');REPO=Path('/content/emotion-detection');os.chdir(REPO);sys.path.insert(0,str(REPO))
from ser.util import read,write,digest,identity,git_commit,load_checkpoint,checkpoint_reference,stamp
ledger=read(ROOT/'status/execution_state.json');old_source=ledger['source_commit'];new_source=git_commit()
assert old_source=='a35b1bddf9dacf7f3167f869939759cbffc6f5e4',old_source
assert not (ROOT/'status/active_run.json').exists()
assert not (ROOT/'status/selection_lock.json').exists()
# The training algorithm is identical: only the resume-existence predicate changes.
old_train=ast.parse(subprocess.check_output(['git','show',old_source+':ser/train.py'],text=True));new_train=ast.parse((REPO/'ser/train.py').read_text())
for node in ast.walk(new_train):
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='checkpoint_exists':
        assert len(node.args)==1 and isinstance(node.args[0],ast.Name) and node.args[0].id=='last'
        node.func=ast.Attribute(value=node.args[0],attr='exists',ctx=ast.Load());node.args=[]
for name in ['train','infer','build','collate','score','rng_state','rng_restore','amp_optimizer_step']:
    a=next(n for n in old_train.body if isinstance(n,ast.FunctionDef) and n.name==name);b=next(n for n in new_train.body if isinstance(n,ast.FunctionDef) and n.name==name)
    assert ast.dump(a)==ast.dump(b),'Training computation changed: '+name
for name in ['ser/models.py','ser/data.py','ser/features.py','ser/pipeline.py','configs/english_colab/core_en.yaml']:
    assert subprocess.check_output(['git','show',old_source+':'+name])==(REPO/name).read_bytes(),'Protected protocol changed: '+name
old_audio=subprocess.check_output(['git','show',old_source+':ser/audio.py'],text=True)
assert (REPO/'ser/audio.py').read_text().replace("'ffmpeg','-nostdin'","'ffmpeg'")==old_audio
old_eval=subprocess.check_output(['git','show',old_source+':ser/evaluate.py'],text=True)
new_eval=(REPO/'ser/evaluate.py').read_text().replace("ck['_loaded_checkpoint']['sha256']","digest(p/'checkpoints/best.pt')")
assert new_eval==old_eval,'Evaluation computation changed'
base=yaml.safe_load((REPO/'configs/english_colab/core_en.yaml').read_text());df=pd.read_csv(ROOT/'manifests/english_v1/manifest.csv');ids=sorted(df.loc[df.exclusion_reason.isna(),'sample_id'].tolist());mh=digest(ROOT/'manifests/english_v1/manifest.csv');stats=read(ROOT/'manifests/english_v1/feature_stats.json');plans=[]
for run in sorted((ROOT/'runs').iterdir()):
    if not (run/'config.json').exists():continue
    rc=read(run/'config.json');marker=read(run/'completed.json') if (run/'completed.json').exists() else None
    has_checkpoint=bool(list((run/'checkpoints/commits').glob('*.json'))) or (run/'checkpoints/best.pt').exists()
    if not has_checkpoint:continue
    actual={k:rc[k] for k in [*base.keys(),'feature_cache_root']};actual.update(kind=rc['kind'],seed=rc['seed'],backbone_identity=rc['backbone_identity'],smoke=rc['smoke'],source_commit=rc['source_commit'])
    scopes=[scope for scope in [None,ids] if identity({'config':actual,'manifest':mh,'stats':stats,'cache_index_ids':scope})==rc['identity']]
    assert len(scopes)==1,'Configuration mismatch: '+run.name
    scope=scopes[0];new_cfg={**actual,'source_commit':new_source};new_key=identity({'config':new_cfg,'manifest':mh,'stats':stats,'cache_index_ids':scope})
    cps=[]
    for role in ['last','best']:
        p=run/'checkpoints'/(role+'.pt');ck=load_checkpoint(p,rc['identity']);assert ck['manifest_sha256']==mh
        assert ck['config']==actual,'Checkpoint config mismatch: '+str(p)
        cps.append({'role':role,'identity':ck['identity'],'sha256':ck['_loaded_checkpoint']['sha256'],'epoch':ck['epoch']+1,'source':ck['source_commit']})
    for role in ['last.previous','best.previous']:
        try:
            ck=load_checkpoint(run/'checkpoints'/(role+'.pt'),rc['identity'])
        except (OSError,ValueError):continue
        assert ck['manifest_sha256']==mh and ck['config']==actual
        cps.append({'role':role,'identity':ck['identity'],'sha256':ck['_loaded_checkpoint']['sha256'],'epoch':ck['epoch']+1,'source':ck['source_commit']})
    if marker:assert marker['identity'] in [rc['identity'],new_key]
    plans.append((run,rc,marker,new_key,cps))
# Preflight all runs before mutating any identity metadata.
changes=[]
for run,rc,marker,new_key,cps in plans:
    backup=run/'pre_immutable_storage_metadata';backup.mkdir(exist_ok=True)
    for name in ['config.json','completed.json','identity_migrations.json']:
        if (run/name).exists() and not (backup/name).exists():shutil.copyfile(run/name,backup/name)
    bridges=read(run/'identity_migrations.json') if (run/'identity_migrations.json').exists() else []
    record={'from_identity':rc['identity'],'to_identity':new_key,'approved_checkpoint_sha256':sorted(set(c['sha256'] for c in cps)),
        'manifest_sha256':mh,'original_training_source':rc['source_commit'],'compatible_storage_source':new_source,'at':stamp(),
        'reason':'Immutable object storage; exact training-function AST, model/data/config, stats and original checkpoint hash verified. Original checkpoint identity/source stays unchanged.'}
    if not any(b['from_identity']==record['from_identity'] and b['to_identity']==new_key for b in bridges):bridges.append(record)
    write(run/'identity_migrations.json',bridges)
    if marker:
        marker.update(identity=new_key,executed_identity=rc['identity'],executed_training_source=rc['source_commit']);write(run/'completed.json',marker)
        # Keep completed-run config/checkpoint provenance at its actual training version.
    else:
        rc.update(identity=new_key,source_commit=new_source,training_origin_source=rc['source_commit']);write(run/'config.json',rc)
    for role in ['last','best']:load_checkpoint(run/'checkpoints'/(role+'.pt'),new_key)
    changes.append({'run':run.name,'new_skip_identity':new_key,'checkpoints':cps})
shutil.copyfile(ROOT/'status/execution_state.json',ROOT/'status/pre_immutable_storage_execution_state.json')
ledger.update(identity=identity({'config':base,'source':new_source}),source_commit=new_source)
for s in ['07','08']:
    ledger['stages'][s]['previous_attempt']=copy.deepcopy(ledger['stages'][s]);ledger['stages'][s]['state']='pending'
for s in ['04','05','06']:
    for p in ledger['stages'][s]['outputs']:ledger['stages'][s]['outputs'][p]=digest(ROOT/p)
ledger.pop('error',None);ledger['storage_source_bridge']={'old_source':old_source,'new_source':new_source,'changes':changes,'at':stamp()}
bundle=ROOT/'environment/source.bundle';shutil.copyfile(bundle,ROOT/'environment/pre_immutable_storage_source.bundle');subprocess.run(['git','bundle','create',str(bundle),'--all'],check=True);ledger['stages']['01']['outputs']['environment/source.bundle']=digest(bundle)
write(ROOT/'status/immutable_storage_source_bridge.json',ledger['storage_source_bridge']);write(ROOT/'status/execution_state.json',ledger)
print('IMMUTABLE_STORAGE_BRIDGE_OK',new_source,[(c['run'],[(p['role'],p['epoch']) for p in c['checkpoints']]) for c in changes],flush=True)
