"""Local-only CPU FP32 inference UI; never stores submitted recordings."""
import argparse, io, tempfile, threading, time
from pathlib import Path
import numpy as np
import torch
from flask import Flask,request,jsonify,send_from_directory
from . import CLASSES
from .audio import AudioProcessor,feature,windows,normalize_wave
from .train import build
from .models import WavLM
from .util import digest,read

PAGE='''<!doctype html><html lang="tr"><meta charset="utf-8"><title>Ses Atlası · English SER</title>
<style>body{font:17px system-ui;background:#101820;color:#e9eff3;max-width:820px;margin:60px auto;padding:24px}button,input{font:inherit;padding:12px;margin:8px 0}button{background:#b7ee7e;border:0;border-radius:9px}a{color:#b7ee7e}pre{white-space:pre-wrap}small{color:#bec9d2}</style>
<h1>İngilizce konuşmadan duygu tahmini</h1><p>Sesin ifade ettiği algılanan duyguyu tahmin eder. 3–8 saniye İngilizce konuşma önerilir.</p>
<small>WAV/FLAC/OGG: en fazla 20 MB ve 120 saniye. Kayıtlar saklanmaz. Uzun kayıtlar pencereler halinde değerlendirilir.</small><p id="model"></p>
<input type="file" accept=".wav,.flac,.ogg" id="file"><br><button id="record">Mikrofonla kaydet</button><button id="stop" disabled>Kaydı bitir</button><br><audio id="player" controls></audio><br><button id="analyze">Analiz et</button><button id="cancel">İptal</button><pre id="result" role="status"></pre><a href="/results/">Proje sonuçları</a>
<script>
let selected=null,stream=null,recorder=null,chunks=[],seq=0,abort=null;
const el=id=>document.getElementById(id),clear=()=>{seq++;abort?.abort();el('result').textContent='';};
el('file').onchange=()=>{clear();selected=el('file').files[0];if(selected)el('player').src=URL.createObjectURL(selected)};
el('record').onclick=async()=>{clear();el('record').disabled=true;try{stream=await navigator.mediaDevices.getUserMedia({audio:true});chunks=[];recorder=new MediaRecorder(stream);recorder.ondataavailable=e=>chunks.push(e.data);recorder.onstop=()=>{selected=new Blob(chunks,{type:recorder.mimeType});el('player').src=URL.createObjectURL(selected);stream.getTracks().forEach(t=>t.stop());el('stop').disabled=true;el('record').disabled=false;};recorder.start();el('stop').disabled=false;}catch(e){el('record').disabled=false;el('result').textContent='Mikrofon izni verilmedi. Ses dosyası yükleyebilirsin.'}};
el('stop').onclick=()=>recorder?.stop();el('cancel').onclick=()=>{clear();el('result').textContent='İptal edildi.'};
el('analyze').onclick=async()=>{clear();const current=seq;if(!selected){el('result').textContent='Önce ses seç.';return}const form=new FormData();form.append('audio',selected,'recording');abort=new AbortController();el('result').textContent='Analiz ediliyor…';try{const r=await fetch('/api/analyze',{method:'POST',body:form,signal:abort.signal});const data=await r.json();if(current===seq)el('result').textContent=JSON.stringify(data,null,2)}catch(e){if(current===seq)el('result').textContent='İstek tamamlanamadı: '+e.message}};
fetch('/api/model').then(r=>r.json()).then(d=>el('model').textContent='Model: '+d.model);
</script></html>'''

def create_app(bundle,reports=None,backbone_path=None):
    bundle=Path(bundle);metadata=read(bundle/'metadata.json')
    if digest(bundle/'model.pt')!=metadata['model_sha256']:raise ValueError('Export checksum mismatch')
    obj=torch.load(bundle/'model.pt',map_location='cpu',weights_only=False);cfg=obj['config'];kind=cfg['kind']
    backbone_info=cfg['backbone_identity']
    if backbone_path is not None:
        backbone_info={**backbone_info,'model_id':str(Path(backbone_path).resolve()),'revision':None}
    model=build(kind,backbone_info,cfg['head_shape']).cpu().float().eval();model.load_state_dict(obj['model'])
    backbone=None
    if kind=='wavlm_frozen':backbone=WavLM(backbone_info['model_id'],backbone_info['revision'],'frozen').cpu().float().eval()
    processor=AudioProcessor();lock=threading.Lock();app=Flask(__name__);app.config['MAX_CONTENT_LENGTH']=20*1024*1024
    @app.get('/')
    def home():return PAGE
    @app.get('/api/model')
    def info():return jsonify(model=metadata['run_id'],offline_validation=metadata['offline_validation'])
    @app.get('/results/')
    def results():
        if reports and (Path(reports)/'index.html').exists():return send_from_directory(reports,'index.html')
        return 'No measured result report is available.',404
    @app.get('/results/figures/<path:name>')
    def report_figure(name):
        if not reports:return 'No result report.',404
        return send_from_directory(Path(reports)/'figures',name)
    @app.get('/results/representation/<path:name>')
    def representation_figure(name):
        if not reports:return 'No result report.',404
        return send_from_directory(Path(reports)/'representation',name)
    @app.get('/runs/<run_id>/figures/<path:name>')
    def run_figure(run_id,name):
        if not reports or run_id not in read(Path(reports).parent/'status/selection_lock.json')['comparators']:return 'Unknown result.',404
        return send_from_directory(Path(reports).parent/'runs'/run_id/'figures',name)
    @app.post('/api/analyze')
    def analyze():
        if not lock.acquire(blocking=False):return jsonify(error='Another analysis is running; retry shortly'),429
        try:
            upload=request.files.get('audio')
            if not upload:return jsonify(error='Audio file required'),400
            with tempfile.NamedTemporaryFile(suffix='.audio') as f:
                upload.save(f.name)
                try:y,quality=processor(f.name,True)
                except (RuntimeError,ValueError) as e:return jsonify(state=str(e)),422
            if quality['speech_s']<1:return jsonify(state='Insufficient speech',quality=quality),422
            total=0;logits=None;begin=time.monotonic()
            with torch.inference_mode():
                for w,n in windows(y):
                    if kind in ['cnn','bilstm']:
                        x=feature(w,kind);s=obj['stats'][kind];x=(x-np.array(s['mean'])[:,None])/np.array(s['std'])[:,None]
                        xx=torch.tensor(x,dtype=torch.float32)[None];lens=torch.tensor([x.shape[-1]])
                    else:
                        samples=normalize_wave(w)
                        if len(samples)<400:samples=np.pad(samples,(0,400-len(samples)))
                        xx=torch.tensor(samples)[None];lens=torch.tensor([len(samples)])
                        if kind=='wavlm_frozen':xx=backbone.pooled(xx,lens)
                    z=model(xx,lens)[0];logits=z*n if logits is None else logits+z*n;total+=n
            p=torch.softmax(logits/total/obj['calibration']['temperature'],0).numpy();accepted=float(p.max())>=obj['calibration']['threshold']
            return jsonify(state=CLASSES[int(p.argmax())] if accepted else 'Uncertain',model=metadata['run_id'],
                probabilities=dict(zip(CLASSES,map(float,p))),quality=quality,seconds=time.monotonic()-begin)
        except Exception as e:return jsonify(error=str(e)),400
        finally:lock.release()
    @app.errorhandler(413)
    def too_large(e):return jsonify(error='Maximum upload size is 20 MB'),413
    return app

def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--reports');p.add_argument('--backbone-path');p.add_argument('--host',default='127.0.0.1',choices=['127.0.0.1']);p.add_argument('--port',type=int,default=8765)
    a=p.parse_args();create_app(a.bundle,a.reports,a.backbone_path).run(host=a.host,port=a.port,threaded=True)
if __name__=='__main__':main()
