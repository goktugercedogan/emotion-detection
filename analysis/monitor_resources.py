"""Bounded passive process/GPU sampling; never sends browser activity or keepalives."""
import argparse,csv,json,time,subprocess
from pathlib import Path
import psutil


def main(root):
    root=Path(root);report=root/'reports';report.mkdir(exist_ok=True);path=report/'resource_history.csv';begin=time.monotonic();seen_lock=False;idle=0
    fields=['utc','stage','worker','pid','summed_rss_bytes','system_used_ram_bytes','system_total_ram_bytes','gpu_name','gpu_util_percent','device_used_vram_mib','device_total_vram_mib','power_watts','drive_free_bytes','error']
    with open(path,'a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if path.stat().st_size==0:writer.writeheader();f.flush()
        while time.monotonic()-begin<18*3600:
            row={k:None for k in fields};row['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());lock=root/'status/active_run.json'
            try:
                ledger=json.loads((root/'status/execution_state.json').read_text());row['stage']=','.join(k for k,v in ledger['stages'].items() if v['state']=='running')
                if lock.exists():
                    data=json.loads(lock.read_text());pid=data['pid'];seen_lock=True;idle=0;parent=psutil.Process(pid);processes=[parent,*parent.children(recursive=True)];row['pid']=pid;row['summed_rss_bytes']=sum(p.memory_info().rss for p in processes if p.is_running())
                else:idle+=1
                worker=root/'status/isolated_workers/active_worker.json'
                if worker.exists():
                    info=json.loads(worker.read_text());row['worker']=info.get('run') if info.get('state')=='running' else ''
                mem=psutil.virtual_memory();row.update(system_used_ram_bytes=mem.used,system_total_ram_bytes=mem.total,drive_free_bytes=psutil.disk_usage(root).free)
                result=subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
                if result.returncode:row['error']=result.stderr[-300:]
                else:
                    values=next(csv.reader([result.stdout.strip()]));row.update(gpu_name=values[0].strip(),gpu_util_percent=float(values[1]),device_used_vram_mib=float(values[2]),device_total_vram_mib=float(values[3]),power_watts=float(values[4]))
            except (OSError,ValueError,KeyError,psutil.Error,subprocess.TimeoutExpired) as e:row['error']=str(e)
            writer.writerow(row);f.flush()
            if seen_lock and idle>=3:break
            time.sleep(30)
    # Figures summarize observed samples only; never backfill unmeasured historical peaks.
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.read_csv(path);x=pd.to_datetime(df.utc,utc=True);fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
    axes[0].plot(x,df.summed_rss_bytes/1024**3,label='process-tree summed RSS');axes[0].plot(x,df.system_used_ram_bytes/1024**3,label='VM used RAM');axes[0].set_ylabel('GiB');axes[0].legend()
    axes[1].plot(x,df.device_used_vram_mib/1024);axes[1].set_ylabel('Device VRAM GiB')
    axes[2].plot(x,df.gpu_util_percent);axes[2].set(xlabel='UTC',ylabel='GPU utilization %',ylim=(0,100));fig.suptitle('Observed runtime resources |30s samples | shared RSS may be counted twice');fig.autofmt_xdate();fig.tight_layout();(report/'figures').mkdir(exist_ok=True);fig.savefig(report/'figures/resource_history.png');plt.close(fig)
    summary={'samples':len(df),'interval_seconds':30,'first_utc':str(df.utc.iloc[0]),'last_utc':str(df.utc.iloc[-1]),'observed_max_summed_rss_bytes':float(df.summed_rss_bytes.max()),'observed_max_device_vram_mib':float(df.device_used_vram_mib.max()),'mean_sampled_gpu_utilization_percent':float(df.gpu_util_percent.mean()),'limitations':'Observation starts during partial training after earlier epochs. Not an exact historical peak. Summed RSS can double-count shared pages. Device memory includes CUDA/framework context and is not PyTorch reserved-memory telemetry.'}
    (report/'resource_history_summary.json').write_text(json.dumps(summary,indent=2));(report/'RESOURCE_HISTORY.md').write_text('# Observed runtime resources\n\n'+json.dumps(summary,indent=2)+'\n\nChart:figures/resource_history.png\nUnderlying samples:resource_history.csv\n')
    print('RESOURCE_SAMPLING_FINISHED',summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/content/drive/MyDrive/GPT_SER_PROJECT');a=p.parse_args();main(a.root)
