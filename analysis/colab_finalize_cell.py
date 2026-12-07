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
