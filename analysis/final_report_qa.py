"""Report the predeclared GUI duration gate separately from full classifier metrics."""
from pathlib import Path
import argparse,os,shutil,zipfile,uuid,html
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from ser import CLASSES
from ser.util import read,write,digest,stamp


def gui_gate(frame):
    duration=frame.speech_s.to_numpy(dtype=float);assert np.isfinite(duration).all()
    source=frame['accepted_confidence_only'] if 'accepted_confidence_only' in frame else frame['accepted']
    mapped=source.map({True:True,False:False,'True':True,'False':False});assert mapped.notna().all()
    confidence=mapped.to_numpy(dtype=bool);eligible=duration>=1.;accepted=confidence&eligible
    state=np.where(~eligible,'Insufficient speech',np.where(confidence,frame.predicted_label,'Uncertain'))
    return confidence,eligible,accepted,state


def main(root):
    root=Path(root);lock=root/'status/selection_lock.json';locked_sha=digest(lock);selection=read(lock);winner=selection['winner'];bundle=root/'portable'/winner
    assert read(bundle/'offline_verification.json')['state']=='passed'
    manifest=pd.read_csv(root/'manifests/english_v1/manifest.csv');valid=manifest[manifest.exclusion_reason.isna()];indexed=manifest.set_index('sample_id');rows=[]
    for rid in selection['comparators']:
        run=root/'runs'/rid;prediction=run/'test_predictions.csv';frame=pd.read_csv(prediction);assert set(frame.sample_id)==set(valid[valid.split=='test'].sample_id)
        frame['speech_s']=indexed.loc[frame.sample_id,'speech_s'].to_numpy();confidence,eligible,accepted,states=gui_gate(frame)
        y=np.array([CLASSES.index(v) for v in frame.true_label]);pred=np.array([CLASSES.index(v) for v in frame.predicted_label])
        m=read(run/'metrics.json');assert abs(float((pred==y).mean())-m['accuracy'])<1e-9
        row={'run_id':rid,'test_n':len(frame),'confidence_only_coverage':float(confidence.mean()),'gui_combined_coverage':float(accepted.mean()),
             'gui_accepted_count':int(accepted.sum()),'insufficient_speech_count':int((~eligible).sum()),'uncertain_count':int((eligible&~confidence).sum()),
             'gui_accepted_accuracy':float((pred[accepted]==y[accepted]).mean()) if accepted.any() else None,
             'gui_accepted_uar_six_class':float(recall_score(y[accepted],pred[accepted],labels=range(6),average='macro',zero_division=0)) if accepted.any() else None,
             'full_classifier_accuracy':m['accuracy'],'full_classifier_uar':m['uar']}
        assert row['gui_accepted_count']+row['insufficient_speech_count']+row['uncertain_count']==len(frame)
        m['gui_combined']={**row,'speech_seconds_minimum':1.,'accepted_class_support':np.bincount(y[accepted],minlength=6).tolist(),
            'policy':'The predeclared1s speech-duration gate and the existing calibrated confidence threshold both pass. No thresholds are tuned here. Six-class accepted UAR includes zero recall for absent accepted classes.'}
        m['coverage_policy']='Top-level coverage/accepted_accuracy use confidence only; gui_combined adds the predeclared1s speech-duration gate. Full-set classifier scores include all eligible test examples.'
        write(run/'metrics.json',m)
        frame['accepted_confidence_only']=confidence;frame['gui_duration_eligible']=eligible;frame['accepted_gui_gate']=accepted;frame['gui_state']=states;frame['frozen_manifest_eligible']=True;frame['quality_gate_passed']=eligible
        frame.to_csv(prediction,index=False);rows.append(row)
        # Include reproducible report data, excluding all original/processed audio.
        destination=bundle/'runs'/rid;destination.mkdir(parents=True,exist_ok=True)
        for name in ['test_predictions.csv','history.csv','metrics.json','calibration.json','coverage_risk.csv','per_class.csv','failure_examples.csv']:
            if (run/name).exists():shutil.copyfile(run/name,destination/name)
    assert digest(lock)==locked_sha
    table=pd.DataFrame(rows);report=root/'reports';table.to_csv(report/'gui_gate_comparison.csv',index=False)
    counts=valid.groupby(['corpus','split']).size().unstack(fill_value=0);speakers=valid.groupby(['corpus','split']).speaker_id.nunique().unstack(fill_value=0)
    exclusions=manifest.exclusion_reason.fillna('eligible').value_counts().rename_axis('status').reset_index(name='count');exclusions.to_csv(report/'exclusion_summary.csv',index=False)
    section='\n## GUI duration gate and complete test coverage\n\nThe preceding comparison coverage fields use the calibrated confidence threshold only. The GUI additionally requires at least1s of VAD-detected speech. That threshold was declared before final testing. This table applies both gates; no model or threshold was selected using these outcomes. Full classifier metrics retain all814 test examples, including short speech.\n\n'+table.to_markdown(index=False)+'\n\n## Actual corpus and speaker partitions\n\n'+counts.to_markdown()+'\n\nDistinct corpus-namespaced speakers:\n\n'+speakers.to_markdown()+'\n\nManifest/exclusions:\n\n'+exclusions.to_markdown(index=False)+'\n\nTemperature was fit only on calibration. VAD and confidence do not establish language, natural emotion ground truth or reliable OOD rejection. Audio is excluded from the portable package. EDA waveform/feature images and underlying non-audio tables are included; waveform-containing NPZs remain in the original authorized project.\n'
    md=report/'RESULTS_REPORT.md';md.write_text(md.read_text().split('\n## GUI duration gate and complete test coverage')[0]+section)
    images=[]
    (report/'figures').mkdir(exist_ok=True)
    for p in sorted((report/'eda').glob('*.png')):
        name='eda_'+p.name;shutil.copyfile(p,report/'figures'/name);images.append(name)
    extra='<h2>GUI duration gate and complete test coverage</h2><p>The first comparison table uses confidence-only coverage. The following combines that threshold with the predeclared1s speech gate. Full classifier metrics keep every eligible test example; no threshold was retuned.</p>'+table.to_html(index=False)+'<h2>Actual corpus partitions</h2>'+counts.to_html()+'<h2>Distinct speakers per partition</h2>'+speakers.to_html()+'<h2>Exclusion audit</h2>'+exclusions.to_html(index=False)+'<h2>Measured audio/feature EDA</h2>'+''.join('<img loading="lazy" src="figures/'+html.escape(n)+'" alt="'+html.escape(n)+'">' for n in images)
    page=report/'index.html';page.write_text(page.read_text().replace('</html>',extra+'</html>'))
    for name in ['RESULTS_REPORT.md','index.html','comparison_detailed.csv','seed_summary.csv','gui_gate_comparison.csv','resources.csv','per_corpus.csv','paired_bootstrap.json','cpu_inference_latency.csv','exclusion_summary.csv']:
        if (report/name).exists():shutil.copyfile(report/name,bundle/'reports'/name)
    for folder in ['figures','eda']:
        source=report/folder;target=bundle/'reports'/folder;target.mkdir(exist_ok=True)
        for p in source.glob('*'):
            if p.is_file() and p.suffix in ['.png','.csv','.json']:shutil.copyfile(p,target/p.name)
    for name in ['data_sources.yaml']:
        if (root/name).exists():shutil.copyfile(root/name,bundle/name)
    provenance=read(bundle/'package_manifest.json');provenance['files']={str(p.relative_to(bundle)):digest(p) for p in bundle.rglob('*') if p.is_file() and p.name!='package_manifest.json' and '__pycache__' not in p.parts};write(bundle/'package_manifest.json',provenance)
    # Publish a new uniquely named archive; never replace a large verified ZIP alias.
    temporary=root/'portable'/('qa_'+uuid.uuid4().hex+'.zip')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in sorted(bundle.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,str(p.relative_to(bundle.parent)))
    with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
    sha=digest(temporary);destination=root/'portable'/(winner+'_verified_'+sha[:16]+'.zip')
    if destination.exists():assert digest(destination)==sha;temporary.unlink()
    else:os.rename(temporary,destination)
    assert digest(destination)==sha
    post=read(root/'status/postprocessing_state.json');old_path=post['portable_zip'];old_sha=post['portable_sha256'];post.update(portable_zip=str(destination),portable_sha256=sha,gui_combined_metrics='completed');write(root/'status/postprocessing_state.json',post)
    index=root/'status/ARTIFACT_INDEX.md';index.write_text(index.read_text().replace(old_path,str(destination)).replace(old_sha,sha))
    ledger=read(root/'status/execution_state.json')
    for p in ledger['stages']['08']['outputs']:ledger['stages']['08']['outputs'][p]=digest(root/p)
    write(root/'status/execution_state.json',ledger)
    write(report/'gui_gate_protocol.json',{'minimum_speech_seconds':1.,'selection_lock_unchanged':digest(lock)==locked_sha,'generated':stamp(),'full_test_preserved':True,'source':'Frozen preprocessing speech_s; predeclared GUI rule; no model/threshold tuning'})
    completion=read(report/'completion_manifest.json');completion['files']={str(p.relative_to(report)):digest(p) for p in report.rglob('*') if p.is_file() and p.name!='completion_manifest.json'};write(report/'completion_manifest.json',completion)
    print('GUI_GATE_AND_PORTABLE_REPORT_COMPLETED',str(destination),sha,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/content/drive/MyDrive/GPT_SER_PROJECT');a=p.parse_args();main(a.root)
