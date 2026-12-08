# Serial scheduling: complete declared repetitions, then resume fine-tuning from its verified boundary.
from pathlib import Path
import os,sys,json,subprocess,hashlib,yaml,socket
ROOT=Path('/content/drive/MyDrive/GPT_SER_PROJECT')
PROJECT_ROOT=Path('/content/emotion-detection')
os.chdir(PROJECT_ROOT)
from ser.util import checkpoint_reference,write,stamp,git_commit
assert git_commit()=='d432095fb31f90abcdc55f803e528f07c38b7985'
assert not (ROOT/'status/active_run.json').exists(), 'Previous coordinator must stop and release its lock first.'
last_path,last_meta=checkpoint_reference(ROOT/'runs/wavlm_partial_wavlm-large_seed42/checkpoints/last.pt')
best_path,best_meta=checkpoint_reference(ROOT/'runs/wavlm_partial_wavlm-large_seed42/checkpoints/best.pt')
assert last_meta['epoch']>=15 and best_meta['epoch']>=15, 'Wait for epoch16 durable checkpoint records.'
write(ROOT/'status/scheduling_decision_20261208.json',{'state':'repetitions_before_conditional_finetuning','at':stamp(),'reason':'Preserve the new best partial checkpoint and complete shorter declared comparisons within the available GPU session; unchanged training configs and selection policy','last_verified_completed_epochs':last_meta['epoch']+1,'last_checkpoint':last_meta,'best_checkpoint':best_meta,'interrupted_partial_epoch_replays_from_boundary':True,'test_consulted':False})
script=ROOT/'status/extra_scripts/repeat_baselines_before_conditional_full.py'
assert hashlib.sha256(script.read_bytes()).hexdigest()=='b7476bd8d3d979f051f7591ee83e83fa3b5a50be4b6004efb4bbf01155846d43'
print('SERIAL_REPETITIONS_BEGIN',stamp(),flush=True)
with open(ROOT/'status/repeated_baselines_20261208.log','a') as log:
    child=subprocess.Popen([sys.executable,'-u',str(script)],cwd=PROJECT_ROOT,env={**os.environ,'PYTHONPATH':str(PROJECT_ROOT)},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    try:
        for line in child.stdout:
            print(line,end='',flush=True);log.write(line);log.flush()
        returncode=child.wait()
    except BaseException:
        child.terminate()
        try:child.wait(timeout=20)
        except subprocess.TimeoutExpired:child.kill();child.wait()
        raise
    if returncode:raise subprocess.CalledProcessError(returncode,child.args)
print('SERIAL_REPETITIONS_COMPLETED_RESUMING_FINE_TUNING',stamp(),flush=True)
from ser.pipeline import Pipeline,GRAPH
cfg=yaml.safe_load(Path('configs/english_colab/core_en.yaml').read_text())
pipeline=Pipeline(cfg)
pipeline.run(list(GRAPH))

# Serial post-training reports, offline export and verification. Guarded against incomplete training.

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
