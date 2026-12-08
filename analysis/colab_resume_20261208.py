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
# Explicit recovery of the retired runtime confirmed during the 7 December audit.
import socket, hashlib, json, time
lock = Path(DRIVE_ROOT)/'status/active_run.json'
if lock.exists():
    old = json.loads(lock.read_text())
    assert old['host']=='03270f313c2a' and socket.gethostname()!=old['host'], 'Unrecognized run lock: verify the other runtime stopped first.'
    assert old['source']=='d432095fb31f90abcdc55f803e528f07c38b7985', 'Unexpected lock source'
    audit=Path(DRIVE_ROOT)/'status/gpu_quota_block.json'
    assert audit.exists() and json.loads(audit.read_text())['state']=='awaiting_gpu_quota', 'Missing recorded resource-block audit'
    archived=lock.parent/'recovered_locks'/('retired_03270f313c2a_'+str(time.time_ns())+'.json')
    archived.parent.mkdir(exist_ok=True)
    payload=lock.read_bytes()
    with open(archived,'xb') as f:f.write(payload)
    assert archived.read_bytes()==payload
    lock.unlink()
    print('Explicitly archived confirmed retired runtime lock:',archived,flush=True)
from ser.pipeline import Pipeline
cfg = yaml.safe_load(Path('configs/english_colab/core_en.yaml').read_text())
cfg.update(profile=PROFILE, seeds=SEEDS, resume=RESUME, run_from_stage=RUN_FROM_STAGE,
           training_modes=TRAINING_MODES, drive_root=DRIVE_ROOT)
pipeline = Pipeline(cfg)
from ser.util import write, stamp, checkpoint_reference
print('RESUME_GPU',torch.cuda.get_device_name(0),'SOURCE',recorded,'HOST',socket.gethostname(),flush=True)
verified_path,verified_meta=checkpoint_reference(Path(DRIVE_ROOT)/'runs/wavlm_partial_wavlm-large_seed42/checkpoints/last.pt')
print('RESUME_CHECKPOINT',str(verified_path),'NEXT_EPOCH',verified_meta['epoch']+2,'SHA256',verified_meta['sha256'],flush=True)
write(Path(DRIVE_ROOT)/'status/resume_session_20261208.json',{'state':'restoring_and_resuming','started':stamp(),'host':socket.gethostname(),'gpu':torch.cuda.get_device_name(0),'training_source':recorded,'execution_notebook':'https://colab.research.google.com/drive/15lvB4bPs_cHJSMcwBM6WnCOLWEbntIfB','canonical_master':'https://colab.research.google.com/drive/1mY1ftF37CkrSyCcsk59tdlIY0_mM44-h','verified_checkpoint_meta':verified_meta})
pipeline.run([s for s in pipeline.state['stages'] if s >= RUN_FROM_STAGE])

