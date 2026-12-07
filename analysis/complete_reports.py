"""Complete portable reports from already-locked, measured prediction artifacts only."""
from pathlib import Path
import argparse,html,json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score,recall_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ser import CLASSES
from ser.util import read,write,digest,stamp


def finalize(root):
    root=Path(root);lock=read(root/'status/selection_lock.json')
    manifest=pd.read_csv(root/'manifests/english_v1/manifest.csv').set_index('sample_id')
    report=root/'reports';figures=report/'figures';figures.mkdir(exist_ok=True)
    rows=[];resources=[];plots=[];predictions={}
    for rid in lock['comparators']:
        run=root/'runs'/rid;rc=read(run/'config.json');marker=read(run/'completed.json')
        assert not marker['smoke']
        frame=pd.read_csv(run/'test_predictions.csv');assert set(frame.sample_id)==set(manifest[manifest.split=='test'].index)
        predictions[rid]=frame
        y=np.array([CLASSES.index(v) for v in frame.true_label]);p=frame[['prob_'+c for c in CLASSES]].to_numpy();pred=p.argmax(1)
        m=read(run/'metrics.json');m['weighted_f1']=float(f1_score(y,pred,average='weighted',zero_division=0))
        onehot=np.eye(6)[y];supported=[c for c in range(6) if np.any(y==c) and np.any(y!=c)]
        m['average_precision_macro_supported']=float(np.mean([average_precision_score(onehot[:,c],p[:,c]) for c in supported]))
        m['roc_auc_micro']=float(roc_auc_score(onehot.ravel(),p.ravel()));m['average_precision_micro']=float(average_precision_score(onehot.ravel(),p.ravel()))
        m['averaging_policy']={'class_order':CLASSES,'supported_ovr_classes':[CLASSES[c] for c in supported],
            'macro':'unweighted mean across supported classes; unsupported per-class values N/A',
            'micro':'flattened six-column one-vs-rest indicator and score arrays','brier':'sum squared errors over all six classes, mean over utterances',
            'ece':'15 equal-width probability bins, sample-count weighted absolute accuracy-confidence gap'}
        accepted=frame.accepted.astype(bool).to_numpy();m['accepted_uar']=float(recall_score(y[accepted],pred[accepted],labels=range(6),average='macro',zero_division=0)) if accepted.any() else None
        m['accepted_uar_policy']='six-class macro recall; missing accepted classes have recall zero; support is reported'
        m['accepted_count']=int(accepted.sum());m['rejected_count']=int((~accepted).sum());m['full_error_count']=int((pred!=y).sum());m['accepted_class_support']=np.bincount(y[accepted],minlength=6).tolist()
        for c in frame.corpus.unique():
            ix=frame.corpus.to_numpy()==c;m['per_corpus'][c]['weighted_f1']=float(f1_score(y[ix],pred[ix],average='weighted',zero_division=0))
        write(run/'metrics.json',m)
        for field in ['speech_s','trimmed_s','original_s','clipping_fraction','rms','preprocessing_version']:
            if field in manifest:frame[field]=manifest.loc[frame.sample_id,field].to_numpy()
        frame['quality_gate_passed']=True;frame.to_csv(run/'test_predictions.csv',index=False)
        curves=[]
        for q in np.linspace(0,1,51):
            ix=p.max(1)>=q
            curves.append({'threshold':q,'coverage':float(ix.mean()),'accepted_count':int(ix.sum()),'risk':float((pred[ix]!=y[ix]).mean()) if ix.any() else None,
                'accuracy':float((pred[ix]==y[ix]).mean()) if ix.any() else None,'uar_six_class':float(recall_score(y[ix],pred[ix],labels=range(6),average='macro',zero_division=0)) if ix.any() else None})
        pd.DataFrame(curves).to_csv(run/'coverage_risk.csv',index=False)
        rows.append({'run_id':rid,'model':rc['kind'],'backbone':rc['backbone_identity']['model_id'] if rc['backbone_identity'] else 'none','seed':rc['seed'],
            'selection_uar':marker['best_uar'],**{k:m[k] for k in ['accuracy','uar','macro_f1','weighted_f1','macro_auc_supported','average_precision_macro_supported','ece_15_equal_width','coverage','accepted_accuracy','accepted_uar']}})
        history=pd.read_csv(run/'history.csv');best=int(history.sort_values(['val_uar','val_macro_f1','val_loss'],ascending=[False,False,True]).iloc[0].epoch)
        fig,axes=plt.subplots(1,3,figsize=(15,4))
        for ax,key in zip(axes,['accuracy','macro_f1','uar']):
            ax.plot(history.epoch,history['train_'+key],label='train');ax.plot(history.epoch,history['val_'+key],label='selection');ax.axvline(best,color='black',linestyle=':',label='best epoch');ax.set(xlabel='Epoch',ylabel=key,title=rid);ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(run/'figures/learning_scores.png');plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(15,4));axes[0].plot(history.epoch,history.lr);axes[0].set(xlabel='Epoch',ylabel='Head learning rate')
        axes[1].plot(history.epoch,history.seconds);axes[1].set(xlabel='Epoch',ylabel='Epoch seconds')
        axes[2].plot(history.epoch,history.peak_vram_bytes/1024**3);axes[2].set(xlabel='Epoch',ylabel='Peak allocated GPU GiB');fig.suptitle(rid);fig.tight_layout();fig.savefig(run/'figures/resources.png');plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(10,4));confidence=p.max(1);entropy=-(p*np.log(np.maximum(p,1e-12))).sum(1)
        axes[0].hist(confidence,bins=20);axes[0].set(xlabel='Calibrated maximum probability',ylabel='Test utterances');axes[1].hist(entropy,bins=20);axes[1].set(xlabel='Calibrated entropy (nats)',ylabel='Test utterances');fig.suptitle(rid);fig.tight_layout();fig.savefig(run/'figures/confidence_entropy.png');plt.close(fig)
        fig,ax=plt.subplots();ax.plot([v['coverage'] for v in curves],[v['risk'] for v in curves]);ax.set(xlabel='Test coverage',ylabel='Selective error rate',title=rid+' test coverage-risk');fig.tight_layout();fig.savefig(run/'figures/coverage_risk.png');plt.close(fig)
        pd.DataFrame(m['per_class']).T.to_csv(run/'per_class.csv')
        frame[frame.true_label!=frame.predicted_label].assign(max_probability=p.max(1)[pred!=y]).sort_values('max_probability',ascending=False).to_csv(run/'failure_examples.csv',index=False)
        resources.append({'run_id':rid,'epochs':len(history),'best_epoch':best,'train_samples':rc['n_train'],'selection_samples':rc['n_validation'],'epoch_and_validation_seconds':float(history.seconds.sum()),
            'samples_per_epoch_second_including_validation':rc['n_train']/float(history.seconds.median()),'peak_allocated_vram_bytes':int(history.peak_vram_bytes.max()),
            'peak_reserved_vram_bytes':None,'peak_ram_bytes':None,'unmeasured_fields_reason':'Not collected by original loop; no invented historical values',
            'checkpoint_bytes':sum(p.stat().st_size for p in (run/'checkpoints').rglob('*.pt'))})
        plots.append((rid,['confusion_raw','confusion_normalized','learning','learning_scores','resources','roc_pr','reliability','confidence_entropy','coverage_risk']))
    table=pd.DataFrame(rows);table.to_csv(report/'comparison_detailed.csv',index=False);pd.DataFrame(resources).to_csv(report/'resources.csv',index=False)
    stats=table.groupby(['model','backbone']).agg(seeds=('seed','count'),test_uar_mean=('uar','mean'),test_uar_sd=('uar','std'),test_macro_f1_mean=('macro_f1','mean'),test_macro_f1_sd=('macro_f1','std')).reset_index();stats.to_csv(report/'seed_summary.csv',index=False)
    fig,ax=plt.subplots(figsize=(11,5));xx=np.arange(len(stats));ax.bar(xx,stats.test_uar_mean,yerr=stats.test_uar_sd.fillna(0));ax.set_xticks(xx,[r.model+'\n'+r.backbone.split('/')[-1]+f'\nn={r.seeds} seeds' for r in stats.itertuples()]);ax.set(ylabel='Six-class test UAR (mean ± sample SD)',ylim=(0,1));fig.tight_layout();fig.savefig(figures/'seed_comparison.png');plt.close(fig)
    corp=[]
    for rid in lock['comparators']:
        for name,m in read(root/'runs'/rid/'metrics.json')['per_corpus'].items():corp.append({'run_id':rid,'corpus':name,**{k:m[k] for k in ['accuracy','uar','macro_f1']}})
    pd.DataFrame(corp).to_csv(report/'per_corpus.csv',index=False)
    # Paired speaker bootstrap uses identical held-out IDs; it does not choose models.
    selected=predictions[lock['winner']].set_index('sample_id');paired=[];rng=np.random.default_rng(2026)
    y=np.array([CLASSES.index(v) for v in selected.true_label]);groups=selected.group_id.to_numpy();speakers=np.unique(groups);wp=np.array([CLASSES.index(v) for v in selected.predicted_label])
    for rid,frame in predictions.items():
        aligned=frame.set_index('sample_id').loc[selected.index];cp=np.array([CLASSES.index(v) for v in aligned.predicted_label]);delta=[]
        for _ in range(1000):
            ix=np.concatenate([np.flatnonzero(groups==g) for g in rng.choice(speakers,len(speakers),replace=True)])
            if len(np.unique(y[ix]))<6:continue
            delta.append(recall_score(y[ix],wp[ix],labels=range(6),average='macro',zero_division=0)-recall_score(y[ix],cp[ix],labels=range(6),average='macro',zero_division=0))
        paired.append({'selected':lock['winner'],'comparator':rid,'uar_difference_95_percentile_ci':np.percentile(delta,[2.5,97.5]).tolist() if delta else None,'valid_resamples':len(delta),'requested':1000,'seed':2026,'method':'paired speaker-cluster bootstrap; correlated utterances stay together'})
    write(report/'paired_bootstrap.json',paired)
    summary=['# Measured English speech emotion results','',f'Updated {stamp()}. Validation-selected model: **{lock["winner"]}**.','',
        'Six acted-emotion classes from English CREMA-D and RAVDESS speech. Labels are intended emotion, not a diagnosis or internal-state measurement.',
        '', 'Train/selection/calibration/test are frozen by speaker. Selection uses validation UAR, macro-F1, then lower loss. Temperature and rejection thresholds use calibration only. The final test never selects the winner.','',
        '## Executed comparator results','',table.to_markdown(index=False),'','## Seed comparison','',stats.to_markdown(index=False),'',
        'Standard deviations use completed seeds only; a single seed has undefined SD. Small speaker-group confidence intervals have limited precision.',
        '', '## Resources','',pd.DataFrame(resources).to_markdown(index=False),'',
        'Epoch timing includes training and validation, but excludes checkpoint transfer and earlier extraction. Reserved VRAM and peak RAM were not historically measured; they remain N/A.','',
        '## Reliability and limitations','',
        'Positive scalar temperature changes probabilities but preserves the predicted argmax. The confidence threshold targets 90% calibration coverage; test coverage is measured independently. Rejected samples remain in full-set metrics. Accepted UAR uses all six classes and publishes accepted support.',
        '', 'Core data contain scripted acted English speech. No guarantee of language detection or reliable music/noise/natural-speech rejection. Coarse near-duplicate screening is heuristic; cross-corpus shared identities remain unknown. Audio exclusions were not all manually listened to.',
        '', 'Fine-tuning attempt details are in status/finetuning_attempts.json; failed attempts are preserved separately. Optional dataset access is described in data_sources.yaml. Local laptop GUI verification remains pending until tested on that machine.','',
        '## Reproduction','', 'Open the saved master listed in NOTEBOOK_INDEX.md. Restore environment/source.bundle, the original config and matching frozen manifest; run with RESUME=True. No background agent monitoring is promised after disconnection.','']
    (report/'RESULTS_REPORT.md').write_text('\n'.join(summary))
    page=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Measured English SER results</title><style>body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:20px}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #bbb}img{max-width:100%}section{margin:30px 0}</style><h1>Measured English SER results</h1>',
          '<p>Validation-selected: '+html.escape(lock['winner'])+'. Six-class acted English speech; independent calibration and held-out speaker test. Local laptop GUI verification is pending.</p>',table.to_html(index=False,float_format=lambda x:f'{x:.4f}'),'<h2>Completed seed comparison</h2>',stats.to_html(index=False),'<img src="figures/seed_comparison.png" alt="Measured seed comparison">']
    for rid,names in plots:
        page.append('<section><h2>'+html.escape(rid)+'</h2>')
        for name in names:page.append('<figure><img loading="lazy" src="../runs/'+rid+'/figures/'+name+'.png" alt="'+html.escape(name)+'"></figure>')
        page.append('</section>')
    if (report/'representation/tsne.png').exists():
        page.extend(['<h2>Frozen WavLM representation: train only, n=600</h2><p>Visualization only; this plot does not measure classifier quality.</p><img src="representation/tsne.png" alt="Fixed train embedding projection"><img src="representation/wls.png" alt="Learned WLS weights">'])
    page.append('<p>Underlying CSV/JSON files include predictions, group bootstrap confidence intervals, class support, calibration, error examples and measured resources. No accuracy target was promised.</p></html>');(report/'index.html').write_text('\n'.join(page))
    write(report/'completion_manifest.json',{'selection_lock_sha256':digest(root/'status/selection_lock.json'),'comparators':lock['comparators'],'generated':stamp(),'local_gui':'pending','files':{str(p.relative_to(report)):digest(p) for p in report.rglob('*') if p.is_file() and p.name!='completion_manifest.json'}})
    print('MEASURED_REPORTS_COMPLETED',lock['winner'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/content/drive/MyDrive/GPT_SER_PROJECT');a=p.parse_args();finalize(a.root)
