"""Single-runtime stage graph with durable evidence and honest incomplete statuses."""
import argparse, contextlib, gc, importlib.metadata, json, os, platform, shutil, socket, subprocess, sys, time, traceback, uuid
from pathlib import Path
import yaml
from .util import write,read,digest,identity,git_commit,stamp

GRAPH={'01':[],'02':['01'],'03':['02'],'04':['03'],'05':['03'],'06':['03'],'07':['04','05','06'],'08':['04','05','06','07']}
NAMES={'01':'environment_and_repo','02':'data_acquisition_and_audit','03':'audio_features_and_eda','04':'train_cnn','05':'train_bilstm','06':'train_wavlm_frozen','07':'train_wavlm_finetuning','08':'evaluation_calibration_and_gui_export'}

class Pipeline:
    def __init__(self,cfg):
        self.cfg=cfg;self.root=Path(cfg['drive_root']);self.status=self.root/'status';self.status.mkdir(parents=True,exist_ok=True)
        if cfg['languages']!=['en'] or cfg['class_order']!=['neutral','happy','sad','angry','fearful','disgust']:raise ValueError('Invalid language/class contract')
        if cfg['profile']!='core_en':raise ValueError('Only core_en acquisition currently implemented; expansion must be explicit')
        self.key=identity({'config':cfg,'source':git_commit()});self.path=self.status/'execution_state.json'
        self.state=read(self.path) if self.path.exists() else {'identity':self.key,'source_commit':git_commit(),'stages':{s:{'state':'pending'} for s in GRAPH}}
        if self.state['identity']!=self.key:raise ValueError('Incompatible ledger: use a versioned new drive_root or restore exact config/source')
        self.df=None;self.stats=None;self.index=None;self.backbone=None
    def save(self):
        self.state['updated']=stamp();write(self.path,self.state)
        lines=['# Actual training status','',f"Source: {git_commit()}",f"Last ledger write: {stamp()}",'','| Stage | State |','|---|---|']
        for s,x in self.state['stages'].items():lines.append(f"| {s} {NAMES[s]} | {x['state']} |")
        lines+=['','No completion is implied by source code or a launched job.','Local GUI validation: pending.','']
        for p in sorted((self.root/'runs').glob('*/progress.json')) if (self.root/'runs').exists() else []:lines.append(p.parent.name+': '+json.dumps(read(p)))
        if self.state.get('error'):lines+=['','Latest error: '+self.state['error']]
        (self.status/'TRAINING_STATUS.md').write_text('\n'.join(lines))
    def ready_data(self):
        if self.df is None:
            from .data import acquire,prepare,restore_audio
            sources=acquire(self.cfg);self.df=prepare(self.cfg,sources);restore_audio(self.cfg,self.df)
        return self.df
    def ready_features(self):
        from .features import prepare_features
        df=self.ready_data()
        if self.stats is None:_,self.stats=prepare_features(self.cfg,df)
    def ready_frozen(self,model_id=None):
        self.ready_features()
        from .features import backbone_identity,extract_frozen
        if self.index is None or (model_id and self.backbone['model_id']!=model_id):
            self.backbone=backbone_identity(self.cfg,model_id);self.index,_=extract_frozen(self.cfg,self.df,self.backbone)
    def doctor(self):
        import torch,psutil
        self.root.mkdir(parents=True,exist_ok=True);probe=self.root/'environment/write_probe.txt';probe.parent.mkdir(parents=True,exist_ok=True)
        probe.write_text('persistent-drive-check');assert probe.read_text()=='persistent-drive-check'
        if not str(self.root).startswith('/content/drive/') or not Path('/content/drive/MyDrive').exists():raise RuntimeError('Mounted Drive required')
        if shutil.disk_usage(self.root).free<15*1024**3:raise RuntimeError('At least 15 GiB free Drive space required')
        if not torch.cuda.is_available():raise RuntimeError('CUDA training required; allocate T4')
        name=torch.cuda.get_device_name(0)
        if 'T4' not in name:raise RuntimeError('Expected T4; actual device '+name)
        x=torch.randn(16,16,device='cuda',requires_grad=True)
        with torch.autocast('cuda',dtype=torch.float16):loss=(x@x).square().mean()
        scaler=torch.amp.GradScaler('cuda');scaler.scale(loss).backward()
        if not torch.isfinite(x.grad).all():raise RuntimeError('FP16 forward/backward check failed')
        report={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':name,
            'memory':torch.cuda.mem_get_info(),'ram':psutil.virtual_memory()._asdict(),'source_commit':git_commit(),
            'nvidia_smi':subprocess.check_output(['nvidia-smi'],text=True),'pip_check':subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True).stdout,
            'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()}}
        write(self.root/'environment/runtime.json',report)
        (self.root/'environment/pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
        snapshot=self.root/'environment/source.bundle';subprocess.run(['git','bundle','create',str(snapshot),'HEAD'],check=True)
        for p in Path('notebooks/colab').glob('*.ipynb'):
            dest=self.root/'notebooks'/p.name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(p,dest)
            if digest(dest)!=digest(p):raise IOError('Notebook save verification failed')
        write(self.status/'dependency_graph.json',GRAPH)
        (self.status/'RESUME_GUIDE.md').write_text('Open saved master, approve Drive mount if requested, select T4 and Run all. Keep PROFILE=core_en, RESUME=True, RUN_FROM_STAGE=01 and original source/config. Each interrupted epoch restarts from last verified epoch. Stale lock removal requires verifying the prior runtime is stopped. Source bundle: environment/source.bundle.\n')
    def run_stage(self,s):
        import torch
        from .train import train
        if s=='01':self.doctor()
        elif s=='02':self.ready_data()
        elif s=='03':
            self.ready_features()
            from .eda import eda
            eda(self.cfg,self.df)
        elif s in ['04','05','06']:
            kind={'04':'cnn','05':'bilstm','06':'wavlm_frozen'}[s];self.ready_features()
            if s=='06':self.ready_frozen()
            # Controlled epoch-boundary interruption/restart, distinct smoke identity.
            train(self.cfg,self.df,kind,42,self.stats,self.index,self.backbone if s=='06' else None,True,1)
            train(self.cfg,self.df,kind,42,self.stats,self.index,self.backbone if s=='06' else None,True)
            train(self.cfg,self.df,kind,42,self.stats,self.index,self.backbone if s=='06' else None)
        elif s=='07':
            self.ready_features()
            from .isolated import finetuning
            finetuning(self.cfg)
        elif s=='08':
            self.ready_frozen()
            # Complete seed42 mandatory models before planned repetitions.
            for seed in self.cfg['seeds']:
                if seed==42:continue
                for kind in ['cnn','bilstm','wavlm_frozen']:
                    train(self.cfg,self.df,kind,seed,self.stats,self.index,self.backbone if kind=='wavlm_frozen' else None)
            ids=[p.parent.name for p in (self.root/'runs').glob('*/completed.json') if not read(p)['smoke']]
            from .evaluate import evaluate_export
            winner=evaluate_export(self.cfg,self.df,self.stats,self.index,ids)
            write(self.status/'result.json',{'state':'trained_with_verification_pending','selected_run':winner,'local_gui':'pending',
                'remaining':['local GUI and offline FP32 inference checks','near duplicate and out-of-domain audit','full specification compliance review']})
    def evidence(self,s):
        targets={'01':['environment/runtime.json','environment/source.bundle'],'02':['manifests/english_v1/manifest.csv','manifests/english_v1/frozen.json'],
            '03':['manifests/english_v1/feature_stats.json','reports/eda/counts.csv'],'04':[], '05':[],'06':[],'07':['status/finetuning_attempts.json'],
            '08':['reports/RESULTS_REPORT.md','reports/comparison.csv','status/result.json']}[s]
        if s in ['04','05','06']:
            prefix={'04':'cnn','05':'bilstm','06':'wavlm_frozen'}[s]
            targets=[str(p.relative_to(self.root)) for p in (self.root/'runs').glob(prefix+'*seed42/completed.json')]
            if not targets:raise RuntimeError('Missing full seed42 completion evidence')
        return {t:digest(self.root/t) for t in targets}
    def run(self,stages):
        lock=self.status/'active_run.json'
        if lock.exists():raise RuntimeError('Single-run lock exists; verify prior runtime has stopped before explicit recovery: '+str(lock))
        write(lock,{'host':socket.gethostname(),'pid':os.getpid(),'started':stamp(),'source':git_commit()})
        try:
            for s in stages:
                rec=self.state['stages'][s]
                if rec['state']=='completed' and self.cfg['resume']:
                    if all((self.root/p).exists() and digest(self.root/p)==h for p,h in rec['outputs'].items()):continue
                    raise IOError('Completed stage artifact missing/corrupt: '+s)
                for dep in GRAPH[s]:
                    if self.state['stages'][dep]['state']!='completed':raise RuntimeError('Prerequisite '+dep+' incomplete for '+s)
                rec.update(state='running',started=stamp());self.save()
                print('STAGE',s,NAMES[s],'START',stamp(),flush=True)
                try:self.run_stage(s);rec.update(state='completed',finished=stamp(),outputs=self.evidence(s));self.save()
                except BaseException as e:
                    rec.update(state='blocked' if isinstance(e,(TimeoutError,PermissionError)) else 'failed',error=str(e),trace=traceback.format_exc())
                    self.state['error']=str(e);self.save();raise
                print('STAGE',s,'COMPLETED',flush=True)
        finally:
            if lock.exists():lock.unlink()

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/english_colab/core_en.yaml');p.add_argument('--stage',choices=list(GRAPH));p.add_argument('--all',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args();cfg=yaml.safe_load(Path(a.config).read_text());cfg['resume']=cfg['resume'] or a.resume
    pipe=Pipeline(cfg);stages=[a.stage] if a.stage else [s for s in GRAPH if s>=cfg['run_from_stage']];pipe.run(stages)
if __name__=='__main__':main()
