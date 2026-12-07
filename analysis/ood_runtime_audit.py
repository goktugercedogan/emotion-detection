"""Licensed nontraining music/narration probes; no emotion accuracy is invented."""
import os,sys,argparse,io,contextlib,time,shutil,zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
from ser.util import read,write,digest,stamp


def prepare(root):
    root=Path(root);out=root/'ood_assets';out.mkdir(exist_ok=True)
    os.environ['LIBROSA_DATA_DIR']=str(out/'download_cache')
    import librosa
    from ser.audio import AudioProcessor
    processor=AudioProcessor();items=[]
    for key,scope in [('trumpet','instrumental_music'),('choice','instrumental_music'),('fishin','singing_music'),('libri1','English_narration_domain_shift'),('libri2','English_narration_domain_shift'),('libri3','English_narration_domain_shift')]:
        metadata=io.StringIO()
        with contextlib.redirect_stdout(metadata):librosa.util.example_info(key)
        (out/(key+'_source_and_license.txt')).write_text(metadata.getvalue())
        source=Path(librosa.ex(key));y,sr=sf.read(source,dtype='float32',always_2d=True);y=y.mean(1)
        y=librosa.resample(y,orig_sr=sr,target_sr=16000) if sr!=16000 else y
        for start in [0,24,48]:
            sample=y[start*16000:(start+8)*16000]
            if len(sample)<16000:continue
            path=out/(key+'_'+str(start)+'.wav');sf.write(path,sample,16000,subtype='PCM_16')
            try:_,quality=processor(path,True);gate='speech_present'
            except (ValueError,RuntimeError) as e:quality=None;gate=str(e)
            items.append({'key':key,'scope':scope,'path':str(path),'start_s':start,'duration_s':len(sample)/16000,'sha256':digest(path),'original_source_sha256':digest(source),'license_metadata':str(out/(key+'_source_and_license.txt')),'gate':gate,'quality':quality})
    write(out/'manifest.json',{'items':items,'policy':'Fixed0,24,48s starts, up to8s, >=1s available. Nontraining evaluation probes only; English narration has no emotion labels. Never used to select/tune a model.','source':'Official librosa example data, provider hash-checked by librosa/pooch; per-track attribution/terms preserved','at':stamp()})
    write(root/'reports/quality_gate/licensed_ood_gate.json',{'items':items,'limitation':'Gate observations only; final emotion false accepts must be measured with the selected calibrated model.'})
    print('OOD_ASSETS_PREPARED',len(items),flush=True)


def audit(root):
    import torch
    from ser.serve import create_app
    from ser import CLASSES
    root=Path(root);winner=read(root/'status/selection_lock.json')['winner'];bundle=root/'portable'/winner
    assert read(bundle/'offline_verification.json')['state']=='passed'
    torch.set_num_threads(2);os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    client=create_app(bundle,bundle/'reports',bundle/'backbone' if (bundle/'backbone').exists() else None).test_client();results=[]
    for item in read(root/'ood_assets/manifest.json')['items']:
        p=Path(item['path']);assert digest(p)==item['sha256'];begin=time.monotonic()
        response=client.post('/api/analyze',data={'audio':(io.BytesIO(p.read_bytes()),p.name)},content_type='multipart/form-data');data=response.json or {}
        results.append({**item,'http_status':response.status_code,'model_response':data,'emotion_accepted':data.get('state') in CLASSES,'seconds':time.monotonic()-begin})
    music=[r for r in results if r['scope'] in ['instrumental_music','singing_music']];narration=[r for r in results if r['scope']=='English_narration_domain_shift']
    result={'model':winner,'items':results,'nonspoken_audio_accepted_count':sum(r['emotion_accepted'] for r in music),'nonspoken_audio_count':len(music),
        'nonspoken_audio_acceptance_rate':sum(r['emotion_accepted'] for r in music)/len(music) if music else None,'narration_accepted_count':sum(r['emotion_accepted'] for r in narration),'narration_count':len(narration),
        'narration_emotion_accuracy':None,'limitation':'Small convenience probe set, correlated excerpts, no general rejection guarantee. Narration has no emotion ground truth. Probe scores never tune thresholds or select a model.','at':stamp()}
    write(root/'reports/quality_gate/selected_model_ood.json',result)
    report=root/'reports/RESULTS_REPORT.md';report.write_text(report.read_text()+'\n## Fixed music and narration probes\n\n'+str(result['nonspoken_audio_accepted_count'])+'/'+str(len(music))+' nonspoken music excerpts received an accepted emotion label; '+str(result['narration_accepted_count'])+'/'+str(len(narration))+' unlabeled English narration excerpts were accepted. These are small, correlated convenience probes, not emotion accuracy or a general OOD guarantee. Per-example scores and licensed source metadata are preserved in quality_gate/selected_model_ood.json and ood_assets/. No threshold was retuned.\n')
    result_state=read(root/'status/result.json');result_state['ood_audit']='completed_small_convenience_set'
    result_state['remaining']=['Local MacBook GUI/browser microphone and interaction checks','Broader natural-speech robustness remains unverified; no labeled natural-speech benchmark used']
    write(root/'status/result.json',result_state)
    paragraph='<h2>Fixed music and narration probes</h2><p>'+str(result['nonspoken_audio_accepted_count'])+'/'+str(len(music))+' music excerpts received accepted emotion labels. Small correlated convenience sample; no OOD guarantee. Narration has no emotion ground truth.</p>'
    html_page=root/'reports/index.html';html_page.write_text(html_page.read_text().replace('</html>',paragraph+'</html>'))
    shutil.copyfile(report,bundle/'reports/RESULTS_REPORT.md');shutil.copyfile(html_page,bundle/'reports/index.html')
    (bundle/'reports/quality_gate').mkdir(exist_ok=True);shutil.copyfile(root/'reports/quality_gate/selected_model_ood.json',bundle/'reports/quality_gate/selected_model_ood.json')
    for source in (root/'ood_assets').glob('*_source_and_license.txt'):shutil.copyfile(source,bundle/'reports/quality_gate'/source.name)
    meta=read(bundle/'package_manifest.json');meta['files']={str(p.relative_to(bundle)):digest(p) for p in bundle.rglob('*') if p.is_file() and p.name!='package_manifest.json' and '__pycache__' not in p.parts};write(bundle/'package_manifest.json',meta)
    destination=root/'portable'/(winner+'.zip');old_sha=digest(destination);backup=destination.with_suffix('.pre_ood.zip')
    if not backup.exists():shutil.copyfile(destination,backup);assert digest(backup)==old_sha
    temporary=destination.with_suffix('.ood_uploading.zip')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in sorted(bundle.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,str(p.relative_to(bundle.parent)))
    with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
    new_sha=digest(temporary);os.replace(temporary,destination);assert digest(destination)==new_sha
    post=read(root/'status/postprocessing_state.json');post.update(portable_sha256=new_sha,ood_audit='completed_small_convenience_set');write(root/'status/postprocessing_state.json',post)
    index=root/'status/ARTIFACT_INDEX.md';index.write_text(index.read_text().replace(old_sha,new_sha))
    ledger=read(root/'status/execution_state.json')
    for artifact in ledger['stages']['08']['outputs']:ledger['stages']['08']['outputs'][artifact]=digest(root/artifact)
    write(root/'status/execution_state.json',ledger)
    print('SELECTED_MODEL_OOD_AUDIT',result['nonspoken_audio_accepted_count'],len(music),result['narration_accepted_count'],len(narration),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/content/drive/MyDrive/GPT_SER_PROJECT');p.add_argument('--prepare',action='store_true');a=p.parse_args();prepare(a.root) if a.prepare else audit(a.root)
