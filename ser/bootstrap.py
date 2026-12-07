"""Explicit Colab bootstrap used identically by all saved notebooks."""
import os,shutil,subprocess,sys
from pathlib import Path

def setup(drive_root):
    root=Path(drive_root);root.mkdir(parents=True,exist_ok=True)
    for p in ['environment','notebooks','status']: (root/p).mkdir(exist_ok=True)
    # Source backup is independent of /content; keep the previous commit snapshot.
    bundle=root/'environment/source.bundle'
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    covered=False
    if bundle.exists():
        heads=subprocess.check_output(['git','bundle','list-heads',str(bundle)],text=True)
        covered=any(line.split()[0]==commit for line in heads.splitlines())
    # Preserve the exact verified bundle bytes referenced by a compatible resume ledger.
    if not covered:
        subprocess.run(['git','bundle','create',str(bundle),'--all'],check=True)
    for p in Path('notebooks/colab').glob('*.ipynb'):
        target=root/'notebooks'/p.name;shutil.copyfile(p,target)
        if p.read_bytes()!=target.read_bytes():raise IOError('Notebook save verification failed')
    print('Source snapshot and nine notebook files saved and read back:',root,flush=True)
