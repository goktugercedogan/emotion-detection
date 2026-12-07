"""Synthetic gate probes and one validation speech example, without final-test tuning."""
import os,sys,json,tempfile,time
from pathlib import Path
import numpy as np,pandas as pd,soundfile as sf,torch
os.chdir('/content/emotion-detection');sys.path.insert(0,os.getcwd())
from ser.audio import AudioProcessor
ROOT=Path('/content/drive/MyDrive/GPT_SER_PROJECT');OUT=ROOT/'reports/quality_gate';OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1);processor=AudioProcessor();rng=np.random.default_rng(2026);sr=16000
manifest=pd.read_csv(ROOT/'manifests/english_v1/manifest.csv');example=manifest[(manifest.split=='validation')&manifest.exclusion_reason.isna()].iloc[0]
speech,_=sf.read(Path('/content/ser_cache/waveforms')/(example.sample_id.replace(':','_')+'.wav'),dtype='float32')
cases={'silence':np.zeros(sr*4,dtype='float32'),'quiet_white_noise':rng.normal(0,.01,sr*4).astype('float32'),'loud_white_noise':rng.normal(0,.2,sr*4).astype('float32'),'pure_220hz_tone':(.3*np.sin(2*np.pi*220*np.arange(sr*4)/sr)).astype('float32'),'short_speech':speech[:1600],'clipped_speech':np.clip(speech*30,-1,1),'long_121s':np.zeros(sr*121,dtype='float32'),'validation_speech':speech}
rows=[]
with tempfile.TemporaryDirectory() as d:
    for name,y in cases.items():
        p=Path(d)/(name+'.wav');sf.write(p,y,sr);start=time.monotonic()
        try:
            _,info=processor(p,True);state='eligible_for_emotion' if info['speech_s']>=1 else 'Insufficient speech'
            rows.append({'case':name,'gate_state':state,'seconds':time.monotonic()-start,**info})
        except Exception as e:rows.append({'case':name,'gate_state':str(e),'seconds':time.monotonic()-start})
    p=Path(d)/'corrupt.wav';p.write_bytes(b'not an audio file'*100)
    try:processor(p);rows.append({'case':'corrupt','gate_state':'unexpected_accept'})
    except Exception as e:rows.append({'case':'corrupt','gate_state':str(e)})
pd.DataFrame(rows).to_csv(OUT/'gate_probes.csv',index=False)
summary={'probes':rows,'validation_example_id':example.sample_id,'policy':'No final test files used; thresholds unchanged. This probes speech gating, not model accuracy or comprehensive OOD detection.','limitations':['Real music and non-English speech have not been measured.','A VAD accept is not proof that an input is in the emotion model domain.','Clipping is a quality flag; rejection behavior still needs calibration and GUI verification.']}
(OUT/'gate_audit.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
