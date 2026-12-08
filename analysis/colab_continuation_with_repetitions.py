# Continue on this already verified T4/Drive session after the earlier coordinator exits.
from pathlib import Path
import os,sys,json,hashlib,subprocess,yaml
import torch
ROOT=Path('/content/drive/MyDrive/GPT_SER_PROJECT')
SOURCE=Path('/content/emotion-detection')
os.chdir(SOURCE)
assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
assert not (ROOT/'status/active_run.json').exists(), 'Wait for the existing coordinator to exit; do not start another worker'
from ser.util import git_commit
assert git_commit()==json.loads((ROOT/'status/execution_state.json').read_text())['source_commit']
helper=ROOT/'status/extra_scripts/finetuning_repetitions.py'
assert hashlib.sha256(helper.read_bytes()).hexdigest()=='30e67e4ef21bffd8afcd69e547ee8de3eeb58b8d2e3a3b353fb156a20e938341'
from ser.pipeline import Pipeline,GRAPH
cfg=yaml.safe_load(Path('configs/english_colab/core_en.yaml').read_text())
cfg.update(profile='core_en',seeds=[42,123,2026],resume=True,run_from_stage='01',training_modes=['cnn','bilstm','wavlm_frozen','wavlm_partial','wavlm_full'],drive_root=str(ROOT))
pipeline=Pipeline(cfg)
pipeline.run(list(GRAPH)[:7])
import signal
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
