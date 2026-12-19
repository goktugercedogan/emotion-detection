PROFILE = 'core_en'
SEEDS = [42, 123, 2026]
RESUME = True
RUN_FROM_STAGE = '01'
TRAINING_MODES = ['cnn', 'bilstm', 'wavlm_frozen', 'wavlm_partial', 'wavlm_full']
DRIVE_ROOT = '/content/drive/MyDrive/GPT_SER_PROJECT'
from google.colab import drive
drive.mount('/content/drive')
import torch
assert torch.cuda.is_available(), 'awaiting_gpu_quota: Select a T4 when Colab quota permits. No CPU training.'
assert 'T4' in torch.cuda.get_device_name(0), 'This recorded experiment requires a T4.'
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import os, subprocess, sys, yaml
PROJECT_ROOT = Path('/content/emotion-detection')
REPOSITORY = 'https://github.com/goktugercedogan/emotion-detection.git'
BRANCH = 'gpt/ser-english-colab-20261206'
if not (PROJECT_ROOT / '.git').exists():
    saved_bundle = Path(DRIVE_ROOT) / 'environment/source.bundle'
    if saved_bundle.exists():
        subprocess.run(['git', 'clone', str(saved_bundle), str(PROJECT_ROOT)], check=True)
    else:
        subprocess.run(['git', 'clone', '--branch', BRANCH, REPOSITORY, str(PROJECT_ROOT)], check=True)
os.chdir(PROJECT_ROOT)
# Restore the recorded training source before importing the pipeline.
import json
ledger_path = Path(DRIVE_ROOT) / 'status/execution_state.json'
if ledger_path.exists():
    recorded = json.loads(ledger_path.read_text()).get('source_commit')
    current = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if recorded and current != recorded:
        if subprocess.check_output(['git','status','--porcelain'],text=True).strip():
            raise RuntimeError('Preserve the modified checkout before restoring the recorded training source')
        import re
        assert re.fullmatch('[0-9a-f]{40}',recorded), 'Invalid recorded source commit'
        exists = subprocess.run(['git','cat-file','-e',recorded+'^{commit}'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode == 0
        if not exists:
            saved = Path(DRIVE_ROOT) / 'environment/source.bundle'
            if not saved.exists(): raise RuntimeError('Restore the verified training source bundle to Drive environment/source.bundle')
            subprocess.run(['git','fetch',str(saved),'HEAD'],check=True)
        subprocess.run(['git','checkout','--detach',recorded],check=True)
# Deliberately do not pull into a running experiment; restore the recorded commit for resume.
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements-colab.txt'], check=True)
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(PROJECT_ROOT))
from ser.bootstrap import setup
setup(DRIVE_ROOT)

# Verify persistence and restore cache; the training loader chooses the latest verified epoch.
import hashlib,json,socket,time,importlib.metadata
ROOT=Path(DRIVE_ROOT)
SOURCE=PROJECT_ROOT
assert not (ROOT/'status/active_run.json').exists(), 'An existing coordinator lock must be checked before explicit recovery; never launch duplicate training.'
from ser.util import stamp,git_commit
probe=ROOT/'environment'/('resume_probe_'+socket.gethostname()+'_'+str(time.time_ns())+'.json')
payload={'at':stamp(),'host':socket.gethostname(),'gpu':torch.cuda.get_device_name(0),'source_commit':git_commit()}
with probe.open('x') as f:
    json.dump(payload,f);f.flush();os.fsync(f.fileno())
assert json.loads(probe.read_text())==payload
print('DRIVE_WRITE_READ_VERIFIED',probe,flush=True)
assert hashlib.sha256((ROOT/'manifests/english_v1/manifest.csv').read_bytes()).hexdigest()=='ab00cfda7c98cfe9fa3b43dcf4e879b5606a8b1786aba564cd3644737a3f1bfe'
restore=ROOT/'status/extra_scripts/processed_waveform_checkpoint_a4886a9b.py'
assert hashlib.sha256(restore.read_bytes()).hexdigest()=='a4886a9b239158bc5abe31ace0bfa40a381ab982091d58d55d5dc72e41b07d91'
subprocess.run([sys.executable,'-u',str(restore),'restore','--root',str(ROOT),'--cache','/content/ser_cache'],check=True)
session=ROOT/'environment'/('verified_resume_'+socket.gethostname()+'_'+str(time.time_ns()))
session.mkdir()
(session/'runtime.json').write_text(json.dumps({**payload,'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'packages':{p:importlib.metadata.version(p) for p in ['transformers','numpy','librosa','silero-vad']}},indent=2))
(session/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
helper=ROOT/'status/extra_scripts/application_training.py'
assert hashlib.sha256(helper.read_bytes()).hexdigest()=='65f8ae8f6086efc6fbd5c9596d053167de9f1511143ee26cb2bae96eeafd3254'
exec(compile((ROOT/'status/extra_scripts/checkpoint_io_stable_archive.py').read_text(),'checkpoint_io_stable_archive.py','exec'))
from ser.pipeline import Pipeline,GRAPH
cfg=yaml.safe_load(Path('configs/english_colab/core_en.yaml').read_text())
cfg.update(profile='core_en',seeds=[42,123,2026],resume=True,run_from_stage='01',training_modes=['cnn','bilstm','wavlm_frozen','wavlm_partial','wavlm_full'],drive_root=str(ROOT))
scope={'user_approved':True,'purpose':'Finish existing seed123 training then evaluate and package a usable English speech emotion application','remaining_training_runs':['wavlm_full_wavlm-large_seed123'],'omitted_runs':['wavlm_full_wavlm-large_seed2026','wavlm_partial_wavlm-large_seed123','wavlm_partial_wavlm-large_seed2026'],'final_test_consulted_at_scope_change':False}
from ser.util import write
if (ROOT/'status/application_scope.json').exists():
    assert json.loads((ROOT/'status/application_scope.json').read_text())==scope, 'Existing application scope differs'
else:
    assert not (ROOT/'status/selection_lock.json').exists(), 'Inspect existing selection before changing application scope'
write(ROOT/'status/application_scope.json',scope)
pipeline=Pipeline(cfg)
# Reuse the audited frozen manifest and restored waveforms during evaluation.
# Acquisition APIs are unnecessary for an already frozen experiment.
import pandas as pd
manifest=ROOT/'manifests/english_v1/manifest.csv'
assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='ab00cfda7c98cfe9fa3b43dcf4e879b5606a8b1786aba564cd3644737a3f1bfe'
pipeline.df=pd.read_csv(manifest)
valid=pipeline.df[pipeline.df.exclusion_reason.isna()]
assert all((Path(cfg['local_cache_root'])/'waveforms'/(sid.replace(':','_')+'.wav')).exists() for sid in valid.sample_id), 'Restore verified waveform cache before evaluation'
print('FROZEN_MANIFEST_AND_WAVEFORMS_READY',len(valid),flush=True)
pipeline.run(list(GRAPH)[:7])
import signal
repetition_done=ROOT/'status/application_training_complete.json'
if not repetition_done.exists():
    worker=subprocess.Popen([sys.executable,'-u',str(helper),'--root',str(ROOT),'--source',str(SOURCE)],cwd=SOURCE,env={**os.environ,'PYTHONPATH':str(SOURCE)},start_new_session=True)
    try:
        code=worker.wait()
        if code: raise subprocess.CalledProcessError(code,worker.args)
    except BaseException:
        if worker.poll() is None:
            os.killpg(worker.pid,signal.SIGINT)
            try: worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid,signal.SIGTERM)
                try: worker.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        raise
else:
    assert json.loads(repetition_done.read_text())['state']=='completed'
    print('DECLARED_FINE_TUNING_REPETITIONS_ALREADY_COMPLETED',flush=True)
pipeline.run(['08'])

# Runs after the active serial training/evaluation cell finishes.
from pathlib import Path
import os, sys, json, zipfile, hashlib, subprocess
ROOT = Path('/content/drive/MyDrive/GPT_SER_PROJECT')
state = json.loads((ROOT/'status/execution_state.json').read_text())
assert all(v['state']=='completed' for v in state['stages'].values()), 'Resume the unfinished training stage before finalization.'
archive = ROOT/'environment/SER_Finalization.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest() == 'c617d81121ddcf9116240bb954665f31262523dc54d1c05b2c96752f4226baae'
work = Path('/content/ser_postprocessing'); work.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    assert all((work/name).resolve().is_relative_to(work.resolve()) for name in z.namelist())
    z.extractall(work)
# Export verification uses original audio paths relative to the saved data root.
# Preserve the pinned archive; apply this separately audited post-training fix.
patched=ROOT/'status/extra_scripts/portable_export.py'
assert hashlib.sha256(patched.read_bytes()).hexdigest()=='5a9ef61454482489a844d4da71a2011ec960e70108b1ac116d0d7f785dff78db'
target=work/'analysis/portable_export.py'
original=target.read_bytes()
(ROOT/'status/extra_scripts/portable_export_original.py').write_bytes(original)
target.write_bytes(patched.read_bytes())
write(ROOT/'status/portable_export_path_fix.json',{'original_sha256':hashlib.sha256(original).hexdigest(),'updated_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'reason':'Resolve frozen relative audio paths and restore only hash-verified original validation probes'})
subprocess.run([sys.executable,'-u','-m','analysis.post_training','--root',str(ROOT)],cwd=work,env={**os.environ,'PYTHONPATH':str(work),'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'},check=True)
from IPython.display import display, Markdown, Image
display(Markdown((ROOT/'reports/RESULTS_REPORT.md').read_text()))
for relative in ['reports/figures/seed_comparison.png','reports/representation/tsne.png','reports/representation/wls.png']:
    if (ROOT/relative).exists(): display(Image(filename=str(ROOT/relative)))
print((ROOT/'status/ARTIFACT_INDEX.md').read_text())

# Additional nontraining probe audit after the selected export passes.
from pathlib import Path
import json, os, sys, subprocess, hashlib
ROOT=Path('/content/drive/MyDrive/GPT_SER_PROJECT')
verification=ROOT/'status/portable_export_verification.json'
assert verification.exists() and json.loads(verification.read_text())['state']=='passed', 'Selected offline export must pass first.'
script=ROOT/'status/extra_scripts/ood_runtime_audit.py'
assert hashlib.sha256(script.read_bytes()).hexdigest()=='57400dccd4432b7e1528589e585060e6080d94f215813f925447d077a8cc91c6'
assert (ROOT/'ood_assets/manifest.json').exists(), 'See saved ood_asset_preparation.log for the probe source issue.'
subprocess.run([sys.executable,'-u',str(script),'--root',str(ROOT)],cwd='/content/ser_postprocessing',env={**os.environ,'PYTHONPATH':'/content/ser_postprocessing','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'},check=True)
print((ROOT/'status/ARTIFACT_INDEX.md').read_text())

# Final report policy check; all classifier test cases remain included.
from pathlib import Path
import os,sys,hashlib,subprocess
ROOT=Path('/content/drive/MyDrive/GPT_SER_PROJECT')
assert (ROOT/'reports/quality_gate/selected_model_ood.json').exists(), 'Complete the selected-model probe audit first.'
script=ROOT/'status/extra_scripts/final_report_qa.py'
assert hashlib.sha256(script.read_bytes()).hexdigest()=='10e8d12b634bb35c38b730abade3805fd206380fad8e6830c06c6d4bbe541e9c'
subprocess.run([sys.executable,'-u',str(script),'--root',str(ROOT)],cwd='/content/ser_postprocessing',env={**os.environ,'PYTHONPATH':'/content/ser_postprocessing','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'},check=True)
from IPython.display import display,Markdown,Image
display(Markdown((ROOT/'reports/RESULTS_REPORT.md').read_text()))
for name in ['eda_counts.png','eda_durations.png','eda_neutral_processing.png']:
    if (ROOT/'reports/figures'/name).exists():display(Image(filename=str(ROOT/'reports/figures'/name),width=1000))
print((ROOT/'status/ARTIFACT_INDEX.md').read_text())

# Report the reduced repetition scope explicitly.
report=ROOT/"reports/RESULTS_REPORT.md"
if report.exists():
    report.write_text(report.read_text()+"\n\n## User-approved application delivery scope\n\nFull seed123 was completed. Full seed2026 and Partial seeds123/2026 were omitted by user instruction before final testing. Seed statistics describe completed runs only.\n")

finish=ROOT/'status/extra_scripts/application_delivery_finish.py'
assert hashlib.sha256(finish.read_bytes()).hexdigest()=='e8a30646615f14895f9fb48323145b368d749eabb922cfd49c959bb438fa4fef'
subprocess.run([sys.executable,'-u',str(finish),'--root',str(ROOT)],cwd='/content/ser_postprocessing',env={**os.environ,'PYTHONPATH':'/content/ser_postprocessing','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'},check=True)
# Final scope notes change the report after QA; preserve correct resume evidence.
ledger=json.loads((ROOT/'status/execution_state.json').read_text())
for artifact in ledger['stages']['08']['outputs']:
    ledger['stages']['08']['outputs'][artifact]=hashlib.sha256((ROOT/artifact).read_bytes()).hexdigest()
write(ROOT/'status/execution_state.json',ledger)
