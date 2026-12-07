from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import pytest
import torch
from ser.data import parse,assert_independent
from ser.models import mask_pool,CNN,BiLSTM,WLSHead
from ser.audio import windows,feature
from ser.util import durable_checkpoint,load_checkpoint
from ser.evaluate import reliability,metrics

def test_actual_filename_policies():
    assert parse('1001_DFA_ANG_XX.wav','CREMA-D')==('1001','ANG','angry')
    assert parse('03-01-01-01-01-01-01.wav','RAVDESS')==('01','01','neutral')
    assert parse('03-01-02-01-01-01-24.wav','RAVDESS')[-1] is None
    with pytest.raises(ValueError):parse('02-02-03-01-01-01-01.wav','RAVDESS')

def test_duplicate_and_speaker_leakage_rejected():
    frame=pd.DataFrame([dict(language='en',speaker_id='c:1',group_id='c:1',source_recording_id='x',duplicate_group_id='h',split='train',exclusion_reason=None),
        dict(language='en',speaker_id='c:1',group_id='c:1',source_recording_id='y',duplicate_group_id='j',split='test',exclusion_reason=None)])
    with pytest.raises(ValueError,match='leakage'):assert_independent(frame)
    frame.loc[1,['speaker_id','group_id']]=['c:2','c:2'];assert_independent(frame)
    frame.loc[1,'duplicate_group_id']='h'
    with pytest.raises(ValueError,match='leakage'):assert_independent(frame)

def test_padding_excluded_from_pooling():
    x=torch.tensor([[[1.,3.],[3.,5.],[999.,999.]]]);actual=mask_pool(x,torch.tensor([2]));expected=torch.tensor([[2.,4.,1.,1.]])
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=0)

def test_models_output_six_logits_and_backward():
    for model,shape,lengths in [(CNN(),(2,128,30),[30,20]),(BiLSTM(),(2,40,30),[30,20]),(WLSHead(3,8),(2,3,8),[8,8])]:
        output=model(torch.randn(shape),torch.tensor(lengths));assert output.shape==(2,6)
        torch.nn.functional.cross_entropy(output,torch.tensor([0,5])).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

def test_checkpoint_integrity_and_identity():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'last.pt';durable_checkpoint(p,{'identity':'a','weights':torch.randn(2)})
        assert load_checkpoint(p,'a')['identity']=='a'
        with pytest.raises(ValueError):load_checkpoint(p,'b')
        from ser.util import checkpoint_reference
        object_path,_=checkpoint_reference(p);object_path.write_bytes(b'corrupt')
        with pytest.raises(IOError):load_checkpoint(p,'a')

def test_deterministic_windows_cover_entire_recording():
    y=np.arange(300000);ws=windows(y)
    assert sum(n for _,n in ws)==len(y)
    np.testing.assert_array_equal(np.concatenate([w for w,_ in ws]),y)

def test_temperature_does_not_change_argmax_and_perfect_metrics():
    y=np.arange(6);z=np.eye(6)*10
    m,p,_=metrics(y,z,2)
    assert m['uar']==1 and m['accuracy']==1
    np.testing.assert_array_equal(p.argmax(1),y)
    assert 0<=m['brier_sum_squares']<=2

def test_amp_overflow_skips_update_and_backs_off_scale():
    from ser.train import amp_optimizer_step
    model=torch.nn.Linear(2,2);opt=torch.optim.SGD(model.parameters(),lr=.1);scaler=torch.amp.GradScaler('cpu')
    before={k:v.detach().clone() for k,v in model.state_dict().items()}
    loss=model(torch.ones(2,2)).sum();scaler.scale(loss).backward()
    for p in model.parameters():p.grad.fill_(float('inf'))
    finite,norm,old_scale,new_scale=amp_optimizer_step(model,opt,scaler)
    assert not finite and new_scale<old_scale
    for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k])
    scaler.scale(model(torch.ones(2,2)).sum()).backward()
    finite,_,_,_=amp_optimizer_step(model,opt,scaler)
    assert finite and any(not torch.equal(v,before[k]) for k,v in model.state_dict().items())

def test_previous_checkpoint_retains_integrity_metadata():
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'last.pt';durable_checkpoint(p,{'identity':'a','epoch':0})
        durable_checkpoint(p,{'identity':'a','epoch':1})
        assert load_checkpoint(p.with_suffix('.previous.pt'),'a')['epoch']==0

def test_pooled_memmap_preserves_all_values_and_refreshes_changed_shard():
    from ser.train import pooled_shard_memmap
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'00001.npz';values=np.random.default_rng(42).normal(size=(4,3,8)).astype('float16')
        np.savez_compressed(p,features=values,ids=['a','b','c','d'])
        pooled_shard_memmap.cache_clear();mapped=pooled_shard_memmap(str(p))
        assert isinstance(mapped,np.memmap)
        np.testing.assert_array_equal(mapped,values)
        np.testing.assert_array_equal(mapped[2].astype('float32'),values[2].astype('float32'))
        del mapped
        values=values+1;np.savez_compressed(p,features=values,ids=['a','b','c','d'])
        pooled_shard_memmap.cache_clear();np.testing.assert_array_equal(pooled_shard_memmap(str(p)),values)
        pooled_shard_memmap.cache_clear()

def test_wavlm_native_augmentation_is_explicitly_disabled(monkeypatch):
    import sys,types
    from ser.models import WavLM
    class FakeBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__();self.config=types.SimpleNamespace(apply_spec_augment=True,num_hidden_layers=2,hidden_size=4)
        @classmethod
        def from_pretrained(cls,*a,**kw):return cls()
    monkeypatch.setitem(sys.modules,'transformers',types.SimpleNamespace(WavLMModel=FakeBackbone))
    model=WavLM('test','revision','frozen')
    assert model.backbone.config.apply_spec_augment is False
    assert all(not p.requires_grad for p in model.backbone.parameters())

def test_partial_checkpointing_uses_nonreentrant_and_only_last_two_blocks(monkeypatch):
    import sys,types
    from ser.models import WavLM
    class FakeBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__();self.config=types.SimpleNamespace(apply_spec_augment=True,num_hidden_layers=3,hidden_size=4)
            self.encoder=torch.nn.Module();self.encoder.layers=torch.nn.ModuleList([torch.nn.Linear(4,4) for _ in range(3)])
            self.feature_extractor=torch.nn.Linear(4,4)
        @classmethod
        def from_pretrained(cls,*a,**kw):return cls()
        def gradient_checkpointing_enable(self,**kw):self.checkpointing=kw
    monkeypatch.setitem(sys.modules,'transformers',types.SimpleNamespace(WavLMModel=FakeBackbone))
    model=WavLM('test','revision','partial')
    assert model.backbone.checkpointing=={'gradient_checkpointing_kwargs':{'use_reentrant':False}}
    assert all(not p.requires_grad for p in model.backbone.encoder.layers[0].parameters())
    assert all(p.requires_grad for layer in model.backbone.encoder.layers[-2:] for p in layer.parameters())
    assert all(not p.requires_grad for p in model.backbone.feature_extractor.parameters())

def test_immutable_checkpoint_survives_alias_corruption_and_incomplete_copy():
    from ser.util import checkpoint_reference,checkpoint_exists
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'last.pt';durable_checkpoint(p,{'identity':'a','epoch':0})
        assert checkpoint_exists(p)
        p.write_bytes(b'stale cached mutable alias')
        (Path(d)/'objects/uncommitted.pt').write_bytes(b'incomplete copy')
        assert load_checkpoint(p,'a')['epoch']==0
        durable_checkpoint(p,{'identity':'a','epoch':1})
        newest,_=checkpoint_reference(p);newest.write_bytes(b'corrupt newest object')
        assert load_checkpoint(p,'a')['epoch']==0

def test_identity_bridge_is_checksum_and_manifest_scoped():
    from ser.util import checkpoint_reference,write
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'checkpoints/last.pt';durable_checkpoint(p,{'identity':'old','epoch':0,'manifest_sha256':'manifest'})
        _,meta=checkpoint_reference(p)
        write(Path(d)/'identity_migrations.json',[{'from_identity':'old','to_identity':'new','approved_checkpoint_sha256':[meta['sha256']],'manifest_sha256':'manifest'}])
        assert load_checkpoint(p,'new')['identity']=='old'
        with pytest.raises(ValueError):load_checkpoint(p,'unapproved')
