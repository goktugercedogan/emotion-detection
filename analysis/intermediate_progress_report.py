"""Intermediate, validation-only progress report from actual epoch journals."""
from pathlib import Path
import csv,json,datetime
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path('/content/drive/MyDrive/GPT_SER_PROJECT')
D=R/'reports/progress'/('snapshot_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
D.mkdir(parents=True,exist_ok=False)
rows=[];histories=[]
fig,ax=plt.subplots(figsize=(13,7))
for p in sorted((R/'runs').glob('*/history.csv')):
    if 'smoke' in p.parent.name:continue
    h=pd.read_csv(p)
    if h.empty:continue
    ax.plot(h.epoch,h.val_uar*100,label=p.parent.name,linewidth=1.5)
    h.assign(run_id=p.parent.name).to_csv(D/(p.parent.name+'_history.csv'),index=False)
    marker=p.parent/'completed.json'
    rows.append({'run_id':p.parent.name,'logged_epochs':len(h),'best_validation_uar':float(h.val_uar.max()),'state':'completed' if marker.exists() else 'checkpointed_or_running','final_test':'pending'})
ax.set(xlabel='Epoch',ylabel='Selection-validation UAR (%)',title='Actual English SER progress — intermediate; final test not used')
ax.grid(alpha=.2);ax.legend(fontsize=7,loc='lower right');fig.tight_layout()
fig.savefig(D/'validation_progress.png',dpi=150);fig.savefig(D/'validation_progress.svg');plt.close(fig)
pd.DataFrame(rows).to_csv(D/'runs.csv',index=False)
(D/'summary.json').write_text(json.dumps({'state':'intermediate','final_test_consulted':False,'runs':rows},indent=2))
(D/'PROGRESS.md').write_text('# Intermediate English SER progress\n\nValidation scores only; final test/calibration/export remain pending. Logged epochs are distinct from completed training runs.\n\n'+pd.DataFrame(rows).to_markdown(index=False)+'\n\n![Actual validation progress](validation_progress.png)\n')
print('INTERMEDIATE_REPORT_SAVED',D,flush=True)
print(json.dumps(rows),flush=True)
