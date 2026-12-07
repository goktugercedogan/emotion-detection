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
