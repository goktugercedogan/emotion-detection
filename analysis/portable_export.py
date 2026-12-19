"""Package and verify the selected actual model; CPU-only, no laptop claim."""
import argparse,os,shutil,sys,time,json,io,socket
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import soundfile as sf
from ser.util import read,write,digest,stamp
from ser import CLASSES


def restore_verification_audio(root, df, source_root):
    """Restore only the fixed validation probes, verifying original file hashes."""
    import tarfile, zipfile
    root=Path(root);source_root=Path(source_root)
    probes=pd.concat([df[(df.split=='validation')&(df.canonical_label==label)&(df.speech_s>=1.2)]
        .sort_values('sample_id').sample(2,random_state=2026) for label in CLASSES])
    missing={}
    for row in probes.itertuples():
        relative=Path(row.source_path)
        assert not relative.is_absolute() and '..' not in relative.parts
        path=source_root/relative
        if path.exists():assert digest(path)==row.source_sha256, str(path)
        else:missing[row.source_path]=row
    crema={str(Path(k).relative_to('CREMA-D')):v for k,v in missing.items() if k.startswith('CREMA-D/')}
    if crema:
        with tarfile.open(root/'data_archives/CREMA-D-audiowav.tar.gz','r:gz') as archive:
            for member in archive:
                if member.name in crema:
                    assert member.isfile()
                    row=crema.pop(member.name);path=source_root/row.source_path;path.parent.mkdir(parents=True,exist_ok=True)
                    with archive.extractfile(member) as src,path.open('xb') as dest:shutil.copyfileobj(src,dest)
                    assert digest(path)==row.source_sha256, str(path)
        assert not crema, 'Verification audio absent from CREMA-D archive'
    ravdess={str(Path(k).relative_to('RAVDESS')):v for k,v in missing.items() if k.startswith('RAVDESS/')}
    if ravdess:
        with zipfile.ZipFile(root/'data_archives/Audio_Speech_Actors_01-24.zip') as archive:
            for name,row in ravdess.items():
                path=source_root/row.source_path;path.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(name) as src,path.open('xb') as dest:shutil.copyfileobj(src,dest)
                assert digest(path)==row.source_sha256, str(path)
    assert all((source_root/row.source_path).exists() and digest(source_root/row.source_path)==row.source_sha256 for row in probes.itertuples())
    print('VERIFICATION_ORIGINAL_AUDIO_HASHED',len(probes),flush=True)


def package(root):
    root=Path(root);winner=read(root/'status/selection_lock.json')['winner'];original=root/'exports'/winner
    assert (original/'model.pt').exists()
    target=root/'portable'/winner;target.mkdir(parents=True,exist_ok=True)
    for name in ['model.pt','metadata.json']:shutil.copyfile(original/name,target/name)
    repo=Path(__file__).resolve().parents[1]
    shutil.copytree(repo/'ser',target/'ser',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    obj=torch.load(target/'model.pt',map_location='cpu',weights_only=False);bb=obj['config']['backbone_identity']
    torch.set_num_threads(2)
    if bb:
        from transformers import WavLMModel
        foundation=WavLMModel.from_pretrained(bb['model_id'],revision=bb['revision']).cpu().float()
        foundation.save_pretrained(target/'backbone',safe_serialization=True,max_shard_size='2GB');del foundation
    # Silero6.2 ships its JIT model in the installed package; no hub fetch is needed.
    import silero_vad
    vad_dir=Path(silero_vad.__file__).parent/'data';jit=vad_dir/'silero_vad.jit'
    assert jit.exists(),'Packaged VAD asset is absent'
    (target/'assets').mkdir(exist_ok=True);shutil.copyfile(jit,target/'assets/silero_vad.jit')
    (target/'requirements-inference.txt').write_text('torch>=2.6\ntorchaudio>=2.6\ntransformers>=4.44,<5\nhuggingface-hub>=0.25,<1\nlibrosa>=0.10.2,<0.12\nsoundfile>=0.12\nnumpy>=1.26\nscipy>=1.11\npandas>=2.1\nscikit-learn>=1.4\nflask>=3\nsilero-vad==6.2.0\nmatplotlib>=3.8\n')
    # A minimal result subtree is copied; never include training audio or optimizer checkpoints.
    for folder in ['reports','status']:
        (target/folder).mkdir(exist_ok=True)
    for name in ['index.html','RESULTS_REPORT.md','comparison_detailed.csv','seed_summary.csv']:
        if (root/'reports'/name).exists():shutil.copyfile(root/'reports'/name,target/'reports'/name)
    if (root/'reports/representation').exists():shutil.copytree(root/'reports/representation',target/'reports/representation',dirs_exist_ok=True)
    if (root/'reports/figures').exists():shutil.copytree(root/'reports/figures',target/'reports/figures',dirs_exist_ok=True)
    shutil.copyfile(root/'status/selection_lock.json',target/'status/selection_lock.json')
    for rid in read(root/'status/selection_lock.json')['comparators']:
        shutil.copytree(root/'runs'/rid/'figures',target/'runs'/rid/'figures',dirs_exist_ok=True)
    (target/'launch.py').write_text('''import os,sys\nfrom pathlib import Path\nos.environ['HF_HUB_OFFLINE']='1'\nos.environ['TRANSFORMERS_OFFLINE']='1'\nroot=Path(__file__).resolve().parent\nsys.path.insert(0,str(root))\nimport torch\ntorch.set_num_threads(2)\nfrom ser.serve import create_app\ncreate_app(root,root/'reports',root/'backbone' if (root/'backbone').exists() else None).run(host='127.0.0.1',port=8765,threaded=True)\n''')
    (target/'README.md').write_text('# Verified model package\n\nModel: '+winner+'\n\nInstall requirements-inference.txt once in a Python3.11/3.12 environment, then run python launch.py and open http://127.0.0.1:8765. WAV/FLAC decode through libsndfile; microphone WebM may require a local ffmpeg installation. No public tunnel is used.\n\nTraining ran on Colab T4. Verification here is on Colab CPU FP32, not on the user laptop. Laptop launch, browser microphone permissions and measured Mac latency remain pending. Foundation and VAD assets are included; original training audio is excluded. Supported speech is English; no automatic language detection is claimed.\n')
    write(target/'package_manifest.json',{'model':winner,'training_source_commit':obj['config']['source_commit'],'packaged':stamp(),
        'files':{str(p.relative_to(target)):digest(p) for p in target.rglob('*') if p.is_file() and p.name!='package_manifest.json' and '__pycache__' not in p.parts}})
    print('PORTABLE_PACKAGE_SAVED',target,flush=True);return target


def verify(root,target):
    from unittest.mock import patch
    from ser.serve import create_app
    root=Path(root);target=Path(target);os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';torch.set_num_threads(2)
    def denied(*a,**k):raise RuntimeError('Network forbidden during offline verification')
    begin=time.monotonic()
    with patch.object(socket.socket,'connect',denied),patch('socket.create_connection',denied):
        app=create_app(target,target/'reports',target/'backbone' if (target/'backbone').exists() else None);client=app.test_client()
        assert client.get('/').status_code==200 and client.get('/api/model').status_code==200 and client.get('/results/').status_code==200
        winner=read(root/'status/selection_lock.json')['winner'];df=pd.read_csv(root/'manifests/english_v1/manifest.csv');run=root/'runs'/winner
        source_root=Path(read(run/'config.json')['local_data_root'])
        restore_verification_audio(root,df,source_root)
        with np.load(run/'validation_predictions.npz') as z:stored={str(s):v for s,v in zip(z['ids'],z['logits'])}
        calibration=read(run/'calibration.json');rows=[]
        for label in CLASSES:
            candidates=df[(df.split=='validation')&(df.canonical_label==label)&(df.speech_s>=1.2)].sort_values('sample_id').sample(2,random_state=2026)
            for row in candidates.itertuples():
                wav=source_root/row.source_path;assert wav.exists(),str(wav)
                raw=wav.read_bytes();t=time.monotonic();response=client.post('/api/analyze',data={'audio':(io.BytesIO(raw),'sample.wav')},content_type='multipart/form-data');elapsed=time.monotonic()-t
                assert response.status_code==200,(row.sample_id,response.json)
                actual=np.array([response.json['probabilities'][c] for c in CLASSES]);expected=torch.softmax(torch.tensor(stored[row.sample_id]/calibration['temperature']),0).numpy()
                rows.append({'sample_id':row.sample_id,'label':label,'seconds':elapsed,'max_probability_absolute_error':float(np.max(np.abs(actual-expected))),
                    'same_argmax':bool(actual.argmax()==expected.argmax()),'state':response.json['state']})
        # Public error paths and all-no-speech gate require no emotion call.
        silence=io.BytesIO();sf.write(silence,np.zeros(48000,dtype='float32'),16000,format='WAV');silence.seek(0)
        checks={'missing_file':client.post('/api/analyze').status_code,
            'corrupt_file':client.post('/api/analyze',data={'audio':(io.BytesIO(b'invalidaudio'),'bad.wav')},content_type='multipart/form-data').status_code,
            'silence':client.post('/api/analyze',data={'audio':(silence,'silence.wav')},content_type='multipart/form-data').status_code}
        assert checks=={'missing_file':400,'corrupt_file':422,'silence':422},checks
        for rid in read(root/'status/selection_lock.json')['comparators']:
            assert client.get('/runs/'+rid+'/figures/confusion_normalized.png').status_code==200
    passed=all(r['max_probability_absolute_error']<=.05 and r['same_argmax'] for r in rows)
    result={'state':'passed' if passed else 'numerical_consistency_needs_review','network':'socket connections forbidden throughout app load and requests',
        'device':'Colab CPU FP32, two threads; not laptop','sample_policy':'two selection-validation examples per class, speech>=1.2s, sorted IDs then random_state2026',
        'n':len(rows),'absolute_probability_tolerance':.05,'p50_seconds':float(np.percentile([r['seconds'] for r in rows],50)),
        'p95_seconds':float(np.percentile([r['seconds'] for r in rows],95)),'total_seconds':time.monotonic()-begin,'requests':rows,'error_path_status':checks,
        'microphone_browser_permissions':'pending on laptop','long_window_browser_checks':'pending','at':stamp()}
    write(target/'offline_verification.json',result);metadata=read(target/'metadata.json');metadata['offline_validation']=result['state'];metadata['local_gui_verification']='pending';write(target/'metadata.json',metadata)
    write(root/'status/portable_export_verification.json',result)
    manifest=read(target/'package_manifest.json');manifest['files']={str(p.relative_to(target)):digest(p) for p in target.rglob('*') if p.is_file() and p.name!='package_manifest.json' and '__pycache__' not in p.parts};write(target/'package_manifest.json',manifest)
    pd.DataFrame(rows).to_csv(root/'reports/cpu_inference_latency.csv',index=False)
    print('OFFLINE_VERIFICATION',result,flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/content/drive/MyDrive/GPT_SER_PROJECT');a=p.parse_args();t=package(a.root);verify(a.root,t)
