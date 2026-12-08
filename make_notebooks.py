"""Generate exactly eight stage notebooks plus one serial master."""
from pathlib import Path
import nbformat as nbf
STAGES=['environment_and_repo','data_acquisition_and_audit','audio_features_and_eda','train_cnn','train_bilstm','train_wavlm_frozen','train_wavlm_finetuning','evaluation_calibration_and_gui_export']
BOOT='''from google.colab import drive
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
'''
CONFIG='''PROFILE = 'core_en'
SEEDS = [42, 123, 2026]
RESUME = True
RUN_FROM_STAGE = '01'
TRAINING_MODES = ['cnn', 'bilstm', 'wavlm_frozen', 'wavlm_partial', 'wavlm_full']
DRIVE_ROOT = '/content/drive/MyDrive/GPT_SER_PROJECT'
'''
LOAD='''from ser.pipeline import Pipeline
cfg = yaml.safe_load(Path('configs/english_colab/core_en.yaml').read_text())
cfg.update(profile=PROFILE, seeds=SEEDS, resume=RESUME, run_from_stage=RUN_FROM_STAGE,
           training_modes=TRAINING_MODES, drive_root=DRIVE_ROOT)
pipeline = Pipeline(cfg)
'''
root=Path('notebooks/colab');root.mkdir(parents=True,exist_ok=True)
for num,name in [(0,'master_execution')]+list(enumerate(STAGES,1)):
    nb=nbf.v4.new_notebook();nb.metadata={'colab':{'provenance':[]},'accelerator':'GPU','gpuClass':'standard','kernelspec':{'name':'python3','display_name':'Python 3'}}
    heading=f'{num:02d} · {name.replace("_"," ").title()}'
    execution="pipeline.run([s for s in pipeline.state['stages'] if s >= RUN_FROM_STAGE])" if num==0 else f"pipeline.run(['{num:02d}'])"
    nb.cells=[nbf.v4.new_markdown_cell('# '+heading+'\n\nEnglish-only audio SER. Six-class order: neutral, happy, sad, angry, fearful, disgust.\n\nRequires T4 and user-authorized Drive mount. Run all. No CPU fallback. Each stage restores source/config and checks durable prerequisites. Authentication can require a user step.\n\nStatus is recorded from actual execution; source preparation does not imply training.'),
        nbf.v4.new_code_cell(CONFIG),nbf.v4.new_markdown_cell('## Setup and source preservation'),nbf.v4.new_code_cell(BOOT),
        nbf.v4.new_markdown_cell('## Work and verification'),nbf.v4.new_code_cell(LOAD+execution),
        nbf.v4.new_code_cell("from IPython.display import display, Markdown\ndisplay(Markdown((Path(DRIVE_ROOT) / 'status/TRAINING_STATUS.md').read_text()))")]
    if num==0:
        master=Path('analysis/colab_verified_resume.py')
        nb.cells=[nb.cells[0],nbf.v4.new_code_cell(master.read_text())]
    nbf.validate(nb);nbf.write(nb,root/f'{num:02d}_{name}.ipynb')
print('Generated and validated nine notebooks')
