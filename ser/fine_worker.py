"""One fine-tuning run in an isolated CUDA process."""
import argparse,time,traceback
from pathlib import Path
import pandas as pd
from .util import read,write,stamp

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--model-id',required=True);p.add_argument('--mode',choices=['wavlm_partial','wavlm_full'],required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--smoke',action='store_true');p.add_argument('--status',required=True)
    a=p.parse_args();cfg=read(a.config);start=time.monotonic()
    write(a.status,{'state':'running','started':stamp(),'model_id':a.model_id,'mode':a.mode,'seed':a.seed,'smoke':a.smoke})
    try:
        import torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        from .features import backbone_identity
        from .train import train
        root=Path(cfg['drive_root']);df=pd.read_csv(root/'manifests/english_v1/manifest.csv');stats=read(root/'manifests/english_v1/feature_stats.json')
        backbone=backbone_identity(cfg,a.model_id)
        print('ISOLATED_GPU_WORKER',a.model_id,a.mode,'smoke',a.smoke,'GPU',torch.cuda.get_device_name(0),flush=True)
        rid=train(cfg,df,a.mode,a.seed,stats,None,backbone,a.smoke)
        write(a.status,{'state':'completed','run_id':rid,'seconds':time.monotonic()-start,'finished':stamp()});return 0
    except BaseException as e:
        import torch
        state='not_feasible_on_current_runtime' if isinstance(e,(torch.cuda.OutOfMemoryError,FloatingPointError)) else 'checkpointed_handoff' if isinstance(e,TimeoutError) else 'failed'
        write(a.status,{'state':state,'error':str(e),'trace':traceback.format_exc(),'seconds':time.monotonic()-start,'finished':stamp()})
        print(traceback.format_exc()[-6000:],flush=True);return 20 if state=='not_feasible_on_current_runtime' else 22 if state=='checkpointed_handoff' else 23
if __name__=='__main__':raise SystemExit(main())
