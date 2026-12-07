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
