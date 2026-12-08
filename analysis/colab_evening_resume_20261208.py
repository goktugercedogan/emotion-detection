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

# Evening resume: verify mounted persistence and restore the immutable waveform cache.
ROOT=Path(DRIVE_ROOT)
assert not (ROOT/'status/active_run.json').exists(), 'Another coordinator owns the experiment.'
import hashlib,socket,time,importlib.metadata,gc
pause=json.loads((ROOT/'status/user_pause_20261208_1796715516571624440.json').read_text())
assert pause['completed_partial_epochs']==20
assert hashlib.sha256((ROOT/'manifests/english_v1/manifest.csv').read_bytes()).hexdigest()=='ab00cfda7c98cfe9fa3b43dcf4e879b5606a8b1786aba564cd3644737a3f1bfe'
helper=ROOT/'status/extra_scripts/processed_waveform_checkpoint_a4886a9b.py'
assert hashlib.sha256(helper.read_bytes()).hexdigest()=='a4886a9b239158bc5abe31ace0bfa40a381ab982091d58d55d5dc72e41b07d91'
print('RESTORING_VERIFIED_PROCESSED_WAVEFORMS',flush=True)
subprocess.run([sys.executable,'-u',str(helper),'restore','--cache','/content/ser_cache'],check=True)
from ser.util import checkpoint_reference,digest,write,stamp,git_commit
path,meta=checkpoint_reference(ROOT/'runs/wavlm_partial_wavlm-large_seed42/checkpoints/last.pt')
assert meta['epoch']==19 and meta['sha256']==pause['last_checkpoint']['sha256']
assert path.stat().st_size==meta['bytes'] and digest(path)==meta['sha256']
print('CHECKPOINT20_HASH_VERIFIED_NEXT_EPOCH21',meta['sha256'],flush=True)
session=ROOT/'environment'/('evening_20261208_'+socket.gethostname());session.mkdir(exist_ok=True)
stats=ROOT/'manifests/english_v1/feature_stats.json'
(session/'feature_stats_before_resume.json').write_bytes(stats.read_bytes())
info={'at':stamp(),'host':socket.gethostname(),'python':sys.version,'torch':torch.__version__,'compiled_cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'source':git_commit(),'next_partial_epoch':21,'drive_probe':'passed in preceding preflight cell','processed_cache':'restored and every WAV verified','packages':{p:importlib.metadata.version(p) for p in ['transformers','huggingface-hub','numpy','scipy','librosa','silero-vad','pandas','scikit-learn']}}
write(session/'runtime.json',info)
(session/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
write(ROOT/'status/evening_resume_20261208.json',{'state':'resuming','session':str(session),'source':git_commit(),'host':socket.gethostname(),'completed_baseline_runs':9,'next_partial_epoch':21,'last_checkpoint_sha256':meta['sha256'],'final_test_consulted':False})
from ser.pipeline import Pipeline,GRAPH
cfg=yaml.safe_load(Path('configs/english_colab/core_en.yaml').read_text())
cfg.update(profile=PROFILE,seeds=SEEDS,resume=RESUME,run_from_stage=RUN_FROM_STAGE,training_modes=TRAINING_MODES,drive_root=DRIVE_ROOT)
pipeline=Pipeline(cfg)
print('RESUMING_ORIGINAL_SERIAL_PIPELINE',git_commit(),flush=True)
pipeline.run(list(GRAPH))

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
