"""Serial post-training finishing, guarded by all core stage completion markers."""
from pathlib import Path
import argparse,subprocess,sys,os,traceback,zipfile
from ser.util import read,write,digest,stamp

def main(root):
    root=Path(root);ledger=read(root/'status/execution_state.json');state=root/'status/postprocessing_state.json'
    assert all(v['state']=='completed' for v in ledger['stages'].values()),'Training/evaluation not complete; preserve original failure and resume master first.'
    rec={'state':'running','started':stamp(),'training_source':ledger['source_commit'],'steps':{}};write(state,rec)
    try:
        for module in ['representation_report','complete_reports','portable_export']:
            rec['steps'][module]={'state':'running','started':stamp()};write(state,rec)
            logfile=root/'status'/('post_'+module+'.log')
            env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            with open(logfile,'a') as f:
                process=subprocess.Popen([sys.executable,'-u','-m','analysis.'+module,'--root',str(root)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=env)
                try:
                    for line in process.stdout:print(line,end='',flush=True);f.write(line);f.flush()
                    code=process.wait()
                except BaseException:
                    process.terminate();process.wait(timeout=20);raise
            if code:raise RuntimeError(module+' failed; saved log '+str(logfile))
            rec['steps'][module]={'state':'completed','finished':stamp(),'log':str(logfile)};write(state,rec)
        verification=read(root/'status/portable_export_verification.json')
        if verification['state']!='passed':raise RuntimeError('CPU/offline numerical verification needs review; artifacts preserved')
        result=read(root/'status/result.json');result.update(offline_validation=verification['state'],local_gui='pending',
            remaining=['Local MacBook GUI/browser microphone and interaction checks','Music and natural-speech out-of-domain false-accept audit; no automatic language rejection claim'])
        write(root/'status/result.json',result)
        winner=read(root/'status/selection_lock.json')['winner'];package=root/'portable'/winner;destination=root/'portable'/(winner+'.zip')
        with zipfile.ZipFile(destination,'w',zipfile.ZIP_STORED,allowZip64=True) as z:
            for p in sorted(package.rglob('*')):
                if p.is_file() and '__pycache__' not in p.parts:z.write(p,str(p.relative_to(package.parent)))
        rec.update(state='completed_with_local_verification_pending',finished=stamp(),portable_zip=str(destination),portable_sha256=digest(destination))
        for artifact in ledger['stages']['08']['outputs']:ledger['stages']['08']['outputs'][artifact]=digest(root/artifact)
        ledger['postprocessing']={'state':rec['state'],'finished':rec['finished'],'offline_verification':verification['state']};write(root/'status/execution_state.json',ledger)
        (root/'status/ARTIFACT_INDEX.md').write_text('# Measured artifact index\n\nTraining source: '+ledger['source_commit']+'\n\nReports: '+str(root/'reports/RESULTS_REPORT.md')+'\nHTML: '+str(root/'reports/index.html')+'\nPortable model ZIP: '+str(destination)+'\nPortable SHA256: '+rec['portable_sha256']+'\n\nOffline verification: '+verification['state']+' on Colab CPU FP32. Laptop GUI verification remains pending.\n\nMaster: https://colab.research.google.com/drive/1mY1ftF37CkrSyCcsk59tdlIY0_mM44-h\n')
        write(state,rec);print('POSTPROCESSING_FINISHED',rec,flush=True)
    except BaseException as e:
        rec.update(state='failed',error=str(e),trace=traceback.format_exc(),failed_at=stamp());write(state,rec);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/content/drive/MyDrive/GPT_SER_PROJECT');a=p.parse_args();main(a.root)
