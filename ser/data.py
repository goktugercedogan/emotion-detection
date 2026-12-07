"""Official-source acquisition, decoded-audio audit and immutable speaker splits."""
import hashlib, os, shutil, subprocess, tarfile, zipfile
from pathlib import Path
import requests
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from . import CLASSES
from .audio import AudioProcessor, VERSION
from .util import digest, write, read, identity

MAP={'NEU':'neutral','HAP':'happy','SAD':'sad','ANG':'angry','FEA':'fearful','DIS':'disgust'}
RAV={'01':'neutral','03':'happy','04':'sad','05':'angry','06':'fearful','07':'disgust'}

def parse(path,corpus):
    name=Path(path).stem
    if corpus=='CREMA-D':
        p=name.split('_')
        if len(p)!=4 or not p[0].isdigit() or p[2] not in MAP: raise ValueError('Invalid CREMA-D name: '+name)
        return p[0],p[2],MAP[p[2]]
    p=name.split('-')
    if len(p)!=7 or p[:2]!=['03','01']:raise ValueError('Not RAVDESS audio speech')
    return p[-1],p[2],RAV.get(p[2])

def download(url,target,checksum=None):
    target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and checksum and hashlib.md5(target.read_bytes()).hexdigest()==checksum:return
    if target.exists() and not checksum:return
    tmp=target.with_suffix('.partial')
    with requests.get(url,stream=True,timeout=(30,180)) as r:
        r.raise_for_status()
        with open(tmp,'wb') as f:
            for chunk in r.iter_content(1<<20):f.write(chunk)
    if checksum:
        h=hashlib.md5()
        with open(tmp,'rb') as f:
            for b in iter(lambda:f.read(1<<20),b''):h.update(b)
        if h.hexdigest()!=checksum:raise IOError('Provider MD5 mismatch: '+str(target))
    os.replace(tmp,target)

def acquire(cfg):
    root=Path(cfg['drive_root']); local=Path(cfg['local_data_root']); local.mkdir(parents=True,exist_ok=True)
    archives=root/'data_archives';archives.mkdir(parents=True,exist_ok=True)
    sources={}
    # Obtain live official metadata including current license and checksum.
    response=requests.get('https://zenodo.org/api/records/1188976',timeout=90);response.raise_for_status();meta=response.json()
    f=next(x for x in meta['files'] if x['key']=='Audio_Speech_Actors_01-24.zip')
    checksum=f['checksum'].removeprefix('md5:')
    if checksum!='bc696df654c87fed845eb13823edef8a':raise ValueError('RAVDESS provider checksum changed; audit required')
    write(archives/'ravdess_provider_metadata.json',meta)
    archive=archives/f['key'];download(f['links']['self'],archive,checksum)
    dest=local/'RAVDESS'
    if not (dest/'.extracted').exists():
        dest.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                p=(dest/info.filename).resolve()
                if not p.is_relative_to(dest.resolve()):raise ValueError('Unsafe ZIP path')
            z.extractall(dest)
        (dest/'.extracted').write_text(digest(archive))
    sources['RAVDESS']={'official_url':'https://zenodo.org/records/1188976','version':meta.get('updated'),
        'license':meta['metadata'].get('license'),'checksum_md5':checksum,'access_status':'available','role':'core_en',
        'local_path':str(dest),'counts_downloaded':len(list(dest.rglob('*.wav')))}
    archive=archives/'CREMA-D-audiowav.tar.gz';repo=local/'CREMA-D'
    if not archive.exists():
        if shutil.which('git-lfs') is None:subprocess.run(['apt-get','-qq','install','-y','git-lfs'],check=True)
        if not (repo/'.git').exists():
            env=dict(os.environ,GIT_LFS_SKIP_SMUDGE='1')
            subprocess.run(['git','clone','--depth','1','https://github.com/CheyneyComputerScience/CREMA-D.git',str(repo)],check=True,env=env)
        subprocess.run(['git','-C',str(repo),'lfs','pull','--include=AudioWAV/*.wav','--exclude='],check=True)
        files=list((repo/'AudioWAV').glob('*.wav'))
        if len(files)!=7442:raise ValueError(f'Incomplete official CREMA-D: {len(files)} / 7442')
        for p in files:
            if p.stat().st_size<1024 or sf.info(p).frames<1:raise ValueError('Missing/LFS audio '+str(p))
        tmp=archive.with_suffix('.partial')
        with tarfile.open(tmp,'w:gz') as t:
            t.add(repo/'AudioWAV',arcname='AudioWAV');t.add(repo/'LICENSE.txt',arcname='LICENSE.txt')
        os.replace(tmp,archive)
        revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
        write(archives/'crema_revision.json',{'revision':revision,'sha256':digest(archive)})
    if not (repo/'AudioWAV').exists():
        repo.mkdir(exist_ok=True)
        with tarfile.open(archive) as t:t.extractall(repo,filter='data')
    sources['CREMA-D']={'official_url':'https://github.com/CheyneyComputerScience/CREMA-D',
        **read(archives/'crema_revision.json'),'license':'ODbL-1.0 and Database Contents License 1.0',
        'terms_url':'https://github.com/CheyneyComputerScience/CREMA-D/blob/master/LICENSE.txt',
        'access_status':'available','role':'core_en','label_policy':'filename intended emotion v1; not audio-perceived votes',
        'local_path':str(repo/'AudioWAV'),'counts_downloaded':len(list((repo/'AudioWAV').glob('*.wav')))}
    for name,url in {'TESS':'https://tspace.library.utoronto.ca/handle/1807/24487','SAVEE':'http://kahlan.eps.surrey.ac.uk/savee/',
        'ESD':'https://github.com/HLTSingapore/Emotional-Speech-Data','MSP-Podcast':'https://www.lab-msp.com/MSP/MSP-Podcast.html',
        'IEMOCAP':'https://sail.usc.edu/iemocap/','MSP-IMPROV':'https://www.lab-msp.com/MSP/MSP-Improv.html'}.items():
        sources[name]={'official_url':url,'access_status':'not_selected' if name in ['TESS','SAVEE'] else 'awaiting_access',
            'reason':'Core comparison first; optional expansion not acquired','role':'supplementary'}
    import yaml
    (root/'data_sources.yaml').write_text(yaml.safe_dump(sources,sort_keys=False))
    return sources

def prepare(cfg,sources):
    root=Path(cfg['drive_root']); out=root/'manifests'/'english_v1';out.mkdir(parents=True,exist_ok=True)
    if (out/'frozen.json').exists():
        frozen=read(out/'frozen.json')
        if digest(out/'manifest.csv')!=frozen['sha256']:raise IOError('Frozen manifest changed')
        return pd.read_csv(out/'manifest.csv')
    processor=AudioProcessor();rows=[];seen={};audio_cache=Path(cfg['local_cache_root'])/'waveforms';audio_cache.mkdir(parents=True,exist_ok=True)
    for corpus in ['CREMA-D','RAVDESS']:
        src=sources[corpus]
        for i,p in enumerate(sorted(Path(src['local_path']).rglob('*.wav'))):
            speaker,original,label=parse(p,corpus);sid=corpus+':'+p.stem
            row=dict(sample_id=sid,corpus=corpus,corpus_version=src.get('revision',src.get('version')),language='en',
                speaker_id=corpus+':'+speaker,group_id=corpus+':'+speaker,session_id=None,source_recording_id=sid,
                source_path=str(p.relative_to(Path(cfg['local_data_root']))),channel='mono_or_ordinary_stereo',start_s=0,end_s=None,
                sample_rate=None,duration_s=None,original_label=original,canonical_label=label,label_policy='intended-filename-common6-v1',
                annotation_confidence=None,intended_label=original,perceived_label=None,split=None,fold=None,
                source_sha256=digest(p),canonical_pcm_sha256=None,duplicate_group_id=None,exclusion_reason=None,
                license_id=str(src.get('license')),preprocessing_version=VERSION)
            try:
                if label is None:raise ValueError('excluded_label')
                raw,sr=sf.read(p,dtype='float32',always_2d=True)
                pcm=raw.mean(1);pcm=librosa.resample(pcm,orig_sr=sr,target_sr=16000) if sr!=16000 else pcm
                if not np.isfinite(pcm).all():raise ValueError('nonfinite')
                canonical=hashlib.sha256(np.round(pcm*32767).astype('<i2').tobytes()).hexdigest()
                row.update(sample_rate=sr,duration_s=len(pcm)/16000,end_s=len(pcm)/16000,canonical_pcm_sha256=canonical,duplicate_group_id=canonical)
                if canonical in seen:raise ValueError('exact_pcm_duplicate_of:'+seen[canonical])
                seen[canonical]=sid
                y,info=processor(p,return_info=True);row.update(info)
                sf.write(audio_cache/(sid.replace(':','_')+'.wav'),y,16000,subtype='FLOAT')
            except (ValueError,RuntimeError,IOError) as e:row['exclusion_reason']=str(e)
            rows.append(row)
            if i%250==0:print(corpus,i,'audited',flush=True)
    df=pd.DataFrame(rows);valid=df[df.exclusion_reason.isna()]
    rng=np.random.default_rng(42)
    for corpus,g in valid.groupby('corpus'):
        speakers=np.array(sorted(g.speaker_id.unique()));rng.shuffle(speakers);n=len(speakers)
        a,b,c=round(n*.70),round(n*.85),round(n*.90)
        for split,ids in zip(['train','validation','calibration','test'],[speakers[:a],speakers[a:b],speakers[b:c],speakers[c:]]):
            df.loc[df.speaker_id.isin(ids)&df.exclusion_reason.isna(),'split']=split
    assert_independent(df)
    for split in ['train','validation','calibration','test']:
        labels=set(df.loc[df.split==split,'canonical_label'])
        if labels!=set(CLASSES):raise ValueError('Missing class in '+split+': '+str(labels))
    df.to_csv(out/'manifest.csv',index=False)
    write(out/'frozen.json',{'sha256':digest(out/'manifest.csv'),'split_seed':42,'preprocessing_version':VERSION,
        'protocol':'speaker independent within corpus; cross-corpus speaker identities unavailable',
        'near_duplicate_limitation':'Exact decoded PCM and source hashes checked; acoustic near-duplicate audit pending',
        'counts':df.groupby(['corpus','split','canonical_label']).size().to_dict() if False else df.groupby(['corpus','split','canonical_label']).size().reset_index(name='n').to_dict('records')})
    return df

def assert_independent(df):
    valid=df[df.exclusion_reason.isna()]
    if set(valid.language)!={'en'}:raise ValueError('Non-English active manifest')
    for col in ['speaker_id','group_id','source_recording_id','duplicate_group_id']:
        if valid.groupby(col).split.nunique().max()>1:raise ValueError('Partition leakage: '+col)

def restore_audio(cfg,df):
    cache=Path(cfg['local_cache_root'])/'waveforms';cache.mkdir(parents=True,exist_ok=True)
    processor=None
    for r in df[df.exclusion_reason.isna()].itertuples():
        p=cache/(r.sample_id.replace(':','_')+'.wav')
        if p.exists():continue
        if processor is None:processor=AudioProcessor()
        src=Path(cfg['local_data_root'])/r.source_path
        if digest(src)!=r.source_sha256:raise IOError('Source changed '+str(src))
        sf.write(p,processor(src),16000,subtype='FLOAT')
    return cache
