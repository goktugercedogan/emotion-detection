"""Calibration-only temperature; locked comparator tests and reproducible figures."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import softmax,logsumexp
from sklearn.metrics import classification_report,confusion_matrix,roc_auc_score,average_precision_score,roc_curve,precision_recall_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import CLASSES
from .train import build,Records,infer,score
from .util import read,write,digest,load_checkpoint

def reliability(y,p,bins=15):
    pred=p.argmax(1);conf=p.max(1);rows=[];ece=0.
    for lo,hi in zip(np.linspace(0,1,bins+1)[:-1],np.linspace(0,1,bins+1)[1:]):
        ix=(conf>lo)&(conf<=hi);n=int(ix.sum())
        acc=float((pred[ix]==y[ix]).mean()) if n else None;mean=float(conf[ix].mean()) if n else None
        if n:ece+=n/len(y)*abs(acc-mean)
        rows.append({'low':lo,'high':hi,'n':n,'accuracy':acc,'confidence':mean})
    return ece,rows

def metrics(y,z,temp=1):
    p=softmax(z/temp,axis=1);out=score(y,z/temp);ece,bins=reliability(y,p)
    out.update(nll=float(np.mean(logsumexp(z/temp,axis=1)-(z/temp)[np.arange(len(y)),y])),
        brier_sum_squares=float(np.mean(np.sum((p-np.eye(6)[y])**2,axis=1))),ece_15_equal_width=ece)
    out['per_class']=classification_report(y,p.argmax(1),labels=list(range(6)),target_names=CLASSES,output_dict=True,zero_division=0)
    out['roc_auc']={};out['average_precision']={}
    for c,name in enumerate(CLASSES):
        binary=(y==c)
        if binary.any() and not binary.all():
            out['roc_auc'][name]=float(roc_auc_score(binary,p[:,c]));out['average_precision'][name]=float(average_precision_score(binary,p[:,c]))
        else:out['roc_auc'][name]=None;out['average_precision'][name]=None
    vals=[v for v in out['roc_auc'].values() if v is not None];out['macro_auc_supported']=float(np.mean(vals)) if vals else None
    return out,p,bins

def clustered_ci(y,z,groups,iterations=1000):
    rng=np.random.default_rng(2026);unique=np.unique(groups);values=[]
    for _ in range(iterations):
        sampled=rng.choice(unique,len(unique),replace=True);ix=np.concatenate([np.flatnonzero(groups==g) for g in sampled])
        if len(np.unique(y[ix]))<6:continue
        values.append(score(y[ix],z[ix])['uar'])
    return {'uar_95_percentile_ci':np.percentile(values,[2.5,97.5]).tolist() if values else None,
        'method':'speaker-cluster bootstrap','iterations':iterations,'valid_resamples':len(values),'seed':2026,'groups':len(unique)}

def plots(folder,y,z,temp,title):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);p=softmax(z/temp,axis=1)
    raw=confusion_matrix(y,p.argmax(1),labels=list(range(6)))
    for normalized in [False,True]:
        cm=raw/np.maximum(raw.sum(1,keepdims=True),1) if normalized else raw
        fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(cm,cmap='Blues');fig.colorbar(im,ax=ax)
        ax.set(xticks=range(6),yticks=range(6),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='Actual',title=title+(' normalized' if normalized else ' counts'))
        plt.setp(ax.get_xticklabels(),rotation=40,ha='right')
        for i in range(6):
            for j in range(6):ax.text(j,i,f'{cm[i,j]:.2f}' if normalized else str(cm[i,j]),ha='center',va='center',fontsize=8)
        fig.tight_layout();fig.savefig(folder/('confusion_normalized.png' if normalized else 'confusion_raw.png'));plt.close(fig)
    pd.DataFrame(raw,index=CLASSES,columns=CLASSES).to_csv(folder/'confusion.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5));curves={}
    for c,name in enumerate(CLASSES):
        binary=y==c
        if not binary.any() or binary.all():continue
        fpr,tpr,_=roc_curve(binary,p[:,c]);prec,rec,_=precision_recall_curve(binary,p[:,c]);axes[0].plot(fpr,tpr,label=name);axes[1].plot(rec,prec,label=name)
        curves[name]={'fpr':fpr.tolist(),'tpr':tpr.tolist(),'precision':prec.tolist(),'recall':rec.tolist()}
    axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title=title+' ROC');axes[1].set(xlabel='Recall',ylabel='Precision',title='PR')
    for ax in axes:ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(folder/'roc_pr.png');plt.close(fig);write(folder/'roc_pr.json',curves)
    fig,ax=plt.subplots(figsize=(6,5));reliabilities={}
    for label,t in [('uncalibrated',1.),('calibrated',temp)]:
        ece,bins=reliability(y,softmax(z/t,axis=1));kept=[b for b in bins if b['n']]
        ax.plot([b['confidence'] for b in kept],[b['accuracy'] for b in kept],marker='o',label=label);reliabilities[label]=bins
    ax.plot([0,1],[0,1],'--');ax.set(xlabel='Mean model probability',ylabel='Empirical accuracy',title=title+' reliability');ax.legend()
    fig.tight_layout();fig.savefig(folder/'reliability.png');plt.close(fig);write(folder/'reliability.json',reliabilities)

def evaluate_export(cfg,df,stats,index,run_ids):
    root=Path(cfg['drive_root']);registry=[]
    for rid in run_ids:
        p=root/'runs'/rid;meta=read(p/'completed.json')
        if meta['smoke']:continue
        registry.append(meta)
    # Validation only; ties by macro F1 then loss. Never consult test for selection.
    lock=root/'status/selection_lock.json'
    winner=max(registry,key=lambda m:(m['best_uar'],m['best_macro_f1'],-m['best_loss']))['run_id']
    if lock.exists() and read(lock)['winner']!=winner:raise ValueError('Selection lock exists with another winner')
    write(lock,{'winner':winner,'selection':'validation UAR, macro-F1, lower loss','comparators':run_ids})
    rows=[]
    for rid in run_ids:
        p=root/'runs'/rid;rc=read(p/'config.json');ck=load_checkpoint(p/'checkpoints/best.pt',rc['identity'])
        model=build(rc['kind'],rc['backbone_identity'],rc['head_shape']).cuda();model.load_state_dict(ck['model'])
        cal=Records(cfg,df[df.split=='calibration'],rc['kind'],stats,index)
        yc,zc,_=infer(model,cal,1)
        result=minimize_scalar(lambda t:np.mean(logsumexp(zc/np.exp(t),axis=1)-(zc/np.exp(t))[np.arange(len(yc)),yc]),bounds=(-3,3),method='bounded')
        temp=float(np.exp(result.x));pc=softmax(zc/temp,axis=1)
        threshold=float(np.quantile(pc.max(1),.1));write(p/'calibration.json',{'temperature':temp,'threshold':threshold,'policy':'10th percentile calibration confidence; target 90% calibration coverage','split':'calibration'})
        dtest=Records(cfg,df[df.split=='test'],rc['kind'],stats,index);y,z,ii=infer(model,dtest,1);m,pred,bins=metrics(y,z,temp)
        ids=[dtest.rows[i].sample_id for i in ii];groups=np.array([dtest.rows[i].speaker_id for i in ii]);corpora=np.array([dtest.rows[i].corpus for i in ii])
        records=pd.DataFrame({'sample_id':ids,'group_id':groups,'corpus':corpora,'true_label':[CLASSES[v] for v in y],
            'predicted_label':[CLASSES[v] for v in pred.argmax(1)],'accepted':pred.max(1)>=threshold})
        for c,name in enumerate(CLASSES):records['logit_'+name]=z[:,c];records['prob_'+name]=pred[:,c];records['uncalibrated_'+name]=softmax(z,axis=1)[:,c]
        records.to_csv(p/'test_predictions.csv',index=False);m['uncalibrated']=metrics(y,z,1)[0];m['confidence_interval']=clustered_ci(y,z,groups)
        m['per_corpus']={c:metrics(y[corpora==c],z[corpora==c],temp)[0] for c in np.unique(corpora)}
        keep=pred.max(1)>=threshold;m['coverage']=float(keep.mean());m['accepted_accuracy']=float((pred.argmax(1)[keep]==y[keep]).mean()) if keep.any() else None
        curves=[]
        for q in np.linspace(0,1,51):
            k=pred.max(1)>=q;curves.append({'threshold':q,'coverage':float(k.mean()),'risk':float((pred.argmax(1)[k]!=y[k]).mean()) if k.any() else None})
        pd.DataFrame(curves).to_csv(p/'coverage_risk.csv',index=False);write(p/'metrics.json',m)
        plots(p/'figures',y,z,temp,rid+f' test n={len(y)}')
        history=pd.read_csv(p/'history.csv');fig,axes=plt.subplots(1,3,figsize=(15,4))
        for ax,metric in zip(axes,['loss','uar','macro_f1']):
            ax.plot(history.epoch,history['train_'+metric],label='train');ax.plot(history.epoch,history['val_'+metric],label='validation');ax.set(xlabel='Epoch',ylabel=metric,title=rid);ax.legend()
        fig.tight_layout();fig.savefig(p/'figures/learning.png');plt.close(fig)
        rows.append({'run_id':rid,**{k:m[k] for k in ['accuracy','uar','macro_f1','ece_15_equal_width']}})
        if rid==winner:
            export=root/'exports'/rid;export.mkdir(parents=True,exist_ok=True)
            torch.save({'model':ck['model'],'config':rc,'stats':stats,'class_order':CLASSES,'calibration':read(p/'calibration.json')},export/'model.pt')
            # FP32 CPU load/forward comparison still must be measured before offline-ready claim.
            write(export/'metadata.json',{'run_id':rid,'checkpoint_sha256':ck['_loaded_checkpoint']['sha256'],'source_commit':rc['source_commit'],
                'model_sha256':digest(export/'model.pt'),'local_gui_verification':'pending','offline_validation':'pending'})
        del model;torch.cuda.empty_cache()
    report=root/'reports';report.mkdir(parents=True,exist_ok=True);table=pd.DataFrame(rows);table.to_csv(report/'comparison.csv',index=False)
    text='# Measured English SER results\n\nSelected on validation: '+winner+'\n\n'+table.to_markdown(index=False)+'\n\nSix acted-emotion classes; intended filename labels, not psychological ground truth.\nLocal GUI, near-duplicate robustness, OOD false accepts and optional expansions require separate verification.\n'
    (report/'RESULTS_REPORT.md').write_text(text)
    import html
    (report/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>English SER results</title><h1>Measured English SER results</h1>'+table.to_html(index=False)+'<p>Validation-selected: '+html.escape(winner)+'</p>'+''.join('<h2>'+html.escape(r['run_id'])+'</h2><img width="600" src="../runs/'+r['run_id']+'/figures/confusion_normalized.png">' for r in rows))
    return winner
