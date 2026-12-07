"""Serial workers destroy the CUDA context after every fine-tuning attempt."""
import os,subprocess,sys
from pathlib import Path
from .util import read,write,stamp

def run_worker(cfg,model_id,mode,smoke):
    cfg={**cfg,'wavlm_microbatch':8 if mode=='wavlm_partial' else 2}
    root=Path(cfg['drive_root']);name=model_id.split('/')[-1]+'_'+mode+('_smoke' if smoke else '_full')
    out=root/'status/isolated_workers';out.mkdir(parents=True,exist_ok=True)
    config=out/(name+'_config.json');status=out/(name+'_status.json');log=out/(name+'.log');write(config,cfg)
    cmd=[sys.executable,'-u','-m','ser.fine_worker','--config',str(config),'--model-id',model_id,'--mode',mode,'--seed','42','--status',str(status)]
    if smoke:cmd.append('--smoke')
    env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with open(log,'a') as f:
        f.write('\nWORKER_START '+stamp()+'\n');f.flush()
        process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env)
        write(out/'active_worker.json',{'pid':process.pid,'run':name,'state':'running','started':stamp()})
        try:
            for line in process.stdout:
                print(line,end='',flush=True);f.write(line);f.flush()
            code=process.wait()
        except BaseException:
            process.terminate()
            try:process.wait(timeout=20)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            write(out/'active_worker.json',{'pid':process.pid,'run':name,'state':'terminated_by_parent_interrupt','finished':stamp()})
            raise
        write(out/'active_worker.json',{'pid':process.pid,'run':name,'state':'exited','returncode':code,'finished':stamp()})
    result=read(status) if status.exists() else {'state':'failed','error':'Worker exited without a durable status'}
    result.update(returncode=code,log=str(log),model=model_id,mode=mode)
    if code!=0 and result['state']=='running':result.update(state='failed',error='Worker terminated before status update')
    return result

def finetuning(cfg):
    root=Path(cfg['drive_root']);attempts=[]
    for model_id in [cfg['backbone'],cfg['fallback_backbone']]:
        success=True
        for mode in ['wavlm_partial','wavlm_full']:
            if mode not in cfg['training_modes']:continue
            pilot=run_worker(cfg,model_id,mode,True)
            if pilot['state']=='completed':
                result=run_worker(cfg,model_id,mode,False);result['pilot']=pilot
            else:result=pilot
            attempts.append(result);write(root/'status/finetuning_attempts.json',attempts)
            if result['state'] in ['failed','checkpointed_handoff']:raise RuntimeError('Fine-tuning needs recovery; see '+result['log'])
            if result['state']!='completed':success=False
        if success:break
    return attempts
