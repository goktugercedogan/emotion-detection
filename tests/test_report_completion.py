"""Recompute known classifier outcomes through the saved-artifact report path."""
import numpy as np
import pandas as pd
from scipy.special import softmax
from ser import CLASSES
from ser.evaluate import metrics
from ser.util import write,read
from analysis.complete_reports import finalize

def test_report_computes_seed_uncertainty_and_selective_counts(tmp_path):
    rid='cnn_seed42';run=tmp_path/'runs'/rid;(run/'figures').mkdir(parents=True);(run/'checkpoints').mkdir()
    (tmp_path/'reports').mkdir();(tmp_path/'manifests/english_v1').mkdir(parents=True)
    y=np.tile(np.arange(6),2);z=np.eye(6)[y]*4;p=softmax(z,axis=1);ids=['example'+str(i) for i in range(12)]
    manifest=pd.DataFrame({'sample_id':ids,'split':'test','speaker_id':['speaker'+str(i//6) for i in range(12)],'speech_s':2.0,'preprocessing_version':'unit-test'})
    manifest.to_csv(tmp_path/'manifests/english_v1/manifest.csv',index=False)
    frame=pd.DataFrame({'sample_id':ids,'group_id':manifest.speaker_id,'corpus':['a']*6+['b']*6,'true_label':[CLASSES[c] for c in y],'predicted_label':[CLASSES[c] for c in y],'accepted':[True]*6+[False]*6})
    for c,name in enumerate(CLASSES):frame['prob_'+name]=p[:,c]
    frame.to_csv(run/'test_predictions.csv',index=False)
    m=metrics(y,z)[0];m.update(coverage=.5,accepted_accuracy=1.0);m['per_corpus']={c:metrics(y[:6],z[:6])[0] for c in ['a','b']};write(run/'metrics.json',m)
    write(tmp_path/'status/selection_lock.json',{'winner':rid,'comparators':[rid]})
    write(run/'config.json',{'kind':'cnn','seed':42,'backbone_identity':None,'n_train':12,'n_validation':6})
    write(run/'completed.json',{'smoke':False,'best_uar':1.0})
    history=pd.DataFrame({'epoch':[1,2],'lr':[.001,.0005],'seconds':[1.,2.],'peak_vram_bytes':[1000,1000]})
    for prefix in ['train','val']:
        for metric in ['accuracy','uar','macro_f1']:history[prefix+'_'+metric]=[.5,1.]
        history[prefix+'_loss']=[1.,.1]
    history.to_csv(run/'history.csv',index=False)
    finalize(tmp_path)
    output=read(run/'metrics.json');assert output['weighted_f1']==1.0 and output['accepted_uar']==1.0
    assert output['accepted_count']==6 and output['rejected_count']==6 and output['full_error_count']==0
    seeds=pd.read_csv(tmp_path/'reports/seed_summary.csv');assert seeds.iloc[0].seeds==1 and np.isnan(seeds.iloc[0].test_uar_sd)
    assert (tmp_path/'reports/index.html').exists() and (tmp_path/'reports/figures/seed_comparison.png').exists()
    ci=read(tmp_path/'reports/paired_bootstrap.json')[0];assert ci['uar_difference_95_percentile_ci']==[0.,0.]
