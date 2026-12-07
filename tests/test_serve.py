"""Real Flask routing and inference contract, with a deterministic input decoder."""
import io
from pathlib import Path
import numpy as np
import torch
from ser.models import CNN
from ser.util import write,digest

def test_export_upload_results_and_error_paths(tmp_path,monkeypatch):
    import ser.serve as serve
    class Decoder:
        def __call__(self,path,return_info=False):
            content=Path(path).read_bytes()
            if content==b'bad':raise ValueError('Corrupt or unsupported audio')
            if content==b'silence':raise ValueError('No speech detected')
            return np.sin(np.arange(32000)*.01).astype('float32'),{'speech_s':2.,'trimmed_s':2.}
    monkeypatch.setattr(serve,'AudioProcessor',Decoder)
    torch.set_num_threads(2);torch.manual_seed(42);model=CNN().eval()
    cfg={'kind':'cnn','backbone_identity':None,'head_shape':None}
    torch.save({'config':cfg,'model':model.state_dict(),'stats':{'cnn':{'mean':[0.]*128,'std':[1.]*128}},'calibration':{'temperature':1.,'threshold':0.}},tmp_path/'model.pt')
    write(tmp_path/'metadata.json',{'model_sha256':digest(tmp_path/'model.pt'),'run_id':'cnn_real_test','offline_validation':'test'})
    reports=tmp_path/'reports';reports.mkdir();(reports/'index.html').write_text('<img src="../runs/cnn_real_test/figures/confusion_normalized.png">')
    figures=tmp_path/'runs/cnn_real_test/figures';figures.mkdir(parents=True);(figures/'confusion_normalized.png').write_bytes(b'PNG')
    write(tmp_path/'status/selection_lock.json',{'comparators':['cnn_real_test']})
    app=serve.create_app(tmp_path,reports);client=app.test_client()
    assert client.get('/').status_code==200
    assert client.get('/api/model').json['model']=='cnn_real_test'
    assert client.get('/results/').status_code==200
    assert client.get('/runs/cnn_real_test/figures/confusion_normalized.png').data==b'PNG'
    assert client.get('/runs/unknown/figures/confusion_normalized.png').status_code==404
    assert client.get('/runs/cnn_real_test/figures/../../model.pt').status_code==404
    def post(raw):return client.post('/api/analyze',data={'audio':(io.BytesIO(raw),'test.wav')},content_type='multipart/form-data')
    result=post(b'valid');assert result.status_code==200
    assert len(result.json['probabilities'])==6 and abs(sum(result.json['probabilities'].values())-1)<1e-5
    assert result.json['model']=='cnn_real_test'
    assert post(b'bad').status_code==422
    assert post(b'silence').json['state']=='No speech detected'
    assert client.post('/api/analyze').status_code==400
    assert len(list(tmp_path.glob('*.audio')))==0

def test_wavlm_tiny_final_window_is_padded_and_returns_finite_scores(tmp_path,monkeypatch):
    import ser.serve as serve
    from ser.models import WLSHead
    seen=[]
    class Decoder:
        def __call__(self,*a,**k):return np.sin(np.arange(128001)*.01).astype('float32'),{'speech_s':8.}
    class Backbone:
        def __init__(self,*a,**k):pass
        def cpu(self):return self
        def float(self):return self
        def eval(self):return self
        def pooled(self,x,lens):
            seen.append(x.shape[-1]);assert x.shape[-1]>=400
            return torch.tensor([[[1.,2.,3.,4.],[2.,3.,4.,5.]]])
    monkeypatch.setattr(serve,'AudioProcessor',Decoder);monkeypatch.setattr(serve,'WavLM',Backbone)
    model=WLSHead(2,4).eval();cfg={'kind':'wavlm_frozen','backbone_identity':{'model_id':'stub','revision':'pinned'},'head_shape':[2,4]}
    torch.save({'config':cfg,'model':model.state_dict(),'stats':{},'calibration':{'temperature':1.,'threshold':0.}},tmp_path/'model.pt')
    write(tmp_path/'metadata.json',{'model_sha256':digest(tmp_path/'model.pt'),'run_id':'long_window_test','offline_validation':'test'})
    response=serve.create_app(tmp_path).test_client().post('/api/analyze',data={'audio':(io.BytesIO(b'long'),'long.wav')},content_type='multipart/form-data')
    assert response.status_code==200
    assert seen==[128000,400]
    assert all(np.isfinite(p) for p in response.json['probabilities'].values())
