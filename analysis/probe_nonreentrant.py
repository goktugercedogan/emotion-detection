"""Bounded real CUDA backward diagnostic; never a completed training result."""
import os,sys,time,traceback
from pathlib import Path
os.chdir('/content/emotion-detection');sys.path.insert(0,os.getcwd())
import torch,pandas as pd,numpy as np,soundfile as sf
from ser.models import WavLM
from ser.audio import normalize_wave
from ser.util import read,write,seed_all,stamp
root=Path('/content/drive/MyDrive/GPT_SER_PROJECT');out=root/'status/nonreentrant_probe';out.mkdir(exist_ok=True)
seed_all(42);torch.set_num_threads(2);begin=time.monotonic()
try:
    assert torch.cuda.is_available()
    rc=read(root/'runs/wavlm_partial_wavlm-large_seed42_smoke/config.json');bb=rc['backbone_identity']
    model=WavLM(bb['model_id'],bb['revision'],'partial')
    model.backbone.gradient_checkpointing_disable()
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.cuda().train();params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-5);scaler=torch.amp.GradScaler('cuda')
    frame=pd.read_csv(root/'manifests/english_v1/manifest.csv');frame=frame[frame.split=='train'].sample(96,random_state=42)
    torch.cuda.reset_peak_memory_stats();losses=[]
    initial=model.backbone.encoder.layers[-1].feed_forward.output_dense.weight.detach().cpu().clone()
    for j,row in enumerate(frame.iloc[:32].itertuples()):
        y,_=sf.read(Path('/content/ser_cache/waveforms')/(row.sample_id.replace(':','_')+'.wav'),dtype='float32');x=torch.from_numpy(normalize_wave(y))[None].cuda();lens=torch.tensor([len(y)],device='cuda')
        with torch.autocast('cuda',dtype=torch.float16):z=model(x,lens);loss=torch.nn.functional.cross_entropy(z.float(),torch.tensor([['neutral','happy','sad','angry','fearful','disgust'].index(row.canonical_label)],device='cuda'))
        scaler.scale(loss/32).backward();losses.append(float(loss.detach()));print('PROBE_BATCH',j+1,'samples',len(y),'seconds',time.monotonic()-begin,'peak_MiB',torch.cuda.max_memory_allocated()/1024**2,flush=True)
    scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(params,1.);scaler.step(opt);scaler.update()
    change=float((model.backbone.encoder.layers[-1].feed_forward.output_dense.weight.detach().cpu()-initial).abs().max())
    result={'state':'passed' if torch.isfinite(norm) and change>0 else 'failed','batches':32,'seconds':time.monotonic()-begin,'peak_vram_bytes':torch.cuda.max_memory_allocated(),'gradient_norm':float(norm),'last_block_max_weight_change':change,'losses':losses,'checkpointing':'use_reentrant=False','at':stamp()}
    write(out/'result.json',result);print('PROBE_RESULT',result,flush=True)
except BaseException as e:
    write(out/'result.json',{'state':'failed','error':str(e),'trace':traceback.format_exc(),'at':stamp()});raise
