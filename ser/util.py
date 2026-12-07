import hashlib, json, os, random, shutil, subprocess, time
from pathlib import Path
import numpy as np
import torch

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, default=str)); os.replace(temp, path)

def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def git_commit():
    return subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()

def _checkpoint_role(path):
    name=Path(path).stem
    return (name.removesuffix('.previous'),name.endswith('.previous'))

def checkpoint_records(path):
    path=Path(path);role,previous=_checkpoint_role(path)
    records=[]
    for p in (path.parent/'commits').glob(role+'_*.json'):
        try:
            meta=read(p)
            if meta.get('role')==role:records.append(meta)
        except (OSError,ValueError):continue
    records.sort(key=lambda m:(m.get('epoch',-1),m['verified_at']),reverse=True)
    # Different source migrations may reference the same epoch: previous means prior epoch.
    if previous and records:
        records=[r for r in records if r['epoch']<records[0]['epoch']]
    return records

def checkpoint_exists(path):
    return bool(checkpoint_records(path)) or Path(path).exists()

def checkpoint_reference(path):
    path=Path(path);records=checkpoint_records(path)
    if records:return path.parent/records[0]['object'],records[0]
    return path,read(path.with_suffix('.integrity.json'))

def _approved_identity(path,obj,expected,sha):
    if expected is None or obj['identity']==expected:return True
    bridge=Path(path).parent.parent/'identity_migrations.json'
    if not bridge.exists():return False
    for approved in read(bridge):
        if (approved['from_identity']==obj['identity'] and approved['to_identity']==expected
            and sha in approved['approved_checkpoint_sha256']
            and obj.get('manifest_sha256')==approved['manifest_sha256']):return True
    return False

def durable_checkpoint(path,obj):
    """Immutable hashed objects + immutable commit records avoid Drive rename/cache aliasing."""
    import tempfile,uuid
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    role,_=_checkpoint_role(path);objects=path.parent/'objects';objects.mkdir(exist_ok=True)
    commits=path.parent/'commits';commits.mkdir(exist_ok=True)
    fd,local_name=tempfile.mkstemp(suffix='.pt');os.close(fd);local=Path(local_name)
    torch.save(obj,local)
    with open(local,'rb') as f:os.fsync(f.fileno())
    sha=digest(local);target=objects/(sha+'.pt');events=[]
    try:
        if target.exists() and digest(target)!=sha:raise IOError('Immutable object collision/corruption: '+str(target))
        for attempt in range(3):
            if not target.exists():
                # A content-addressed name is new; no overwrite/rename of a verified checkpoint.
                with open(local,'rb') as src,open(target,'xb') as dst:
                    shutil.copyfileobj(src,dst,1<<20);dst.flush();os.fsync(dst.fileno())
            if target.stat().st_size==local.stat().st_size and digest(target)==sha:break
            quarantine=objects/(sha+'.rejected_'+uuid.uuid4().hex)
            # Failed new copies are retained under distinct names; no previous checkpoint is touched.
            os.rename(target,quarantine);events.append({'attempt':attempt+1,'rejected':str(quarantine),'reason':'copy integrity mismatch'})
        else:raise IOError('Checkpoint object transfer failed after3 attempts')
        probe=torch.load(target,map_location='cpu',weights_only=False)
        if probe['identity']!=obj['identity'] or probe.get('epoch')!=obj.get('epoch'):raise IOError('Checkpoint object load check failed')
        del probe
        meta={'role':role,'object':str(target.relative_to(path.parent)),'sha256':sha,'bytes':target.stat().st_size,
            'epoch':obj.get('epoch',-1),'identity':obj['identity'],'verified_at':stamp(),'source_commit':obj.get('source_commit')}
        record=commits/(role+'_'+f"{obj.get('epoch',-1)+1:06d}"+'_'+sha+'.json')
        if not record.exists():
            payload=json.dumps(meta,indent=2)
            with open(record,'x') as f:f.write(payload);f.flush();os.fsync(f.fileno())
            if read(record)!=meta:raise IOError('Immutable checkpoint commit readback failed')
        write(path.with_suffix('.latest.json'),meta) # convenience only; loader uses immutable records
        # Rotate only generated objects: retain latest and previous for both last/best roles.
        keep=set()
        for r in ['last','best']:
            records=checkpoint_records(path.parent/(r+'.pt'));epochs=[]
            for m in records:
                if m['epoch'] not in epochs:epochs.append(m['epoch']);keep.add(m['sha256'])
                if len(epochs)>=2:break
        pruned=[]
        for p in objects.glob('*.pt'):
            if p.stem not in keep:pruned.append({'object':p.name,'bytes':p.stat().st_size});p.unlink()
        if events or pruned:
            write(path.parent/'checkpoint_storage_events.json',{'at':stamp(),'copy_events':events,'rotated_generated_objects':pruned,'policy':'Keep latest and previous objects for last and best. Legacy source files are never deleted.'})
    finally:
        local.unlink(missing_ok=True)

def load_checkpoint(path,expected=None):
    path=Path(path);records=checkpoint_records(path);failures=[];incompatible=False
    candidates=[(path.parent/m['object'],m) for m in records]
    if path.exists() and path.with_suffix('.integrity.json').exists():candidates.append((path,read(path.with_suffix('.integrity.json'))))
    for candidate,meta in candidates:
        try:
            if not candidate.exists() or candidate.stat().st_size!=meta['bytes'] or digest(candidate)!=meta['sha256']:raise IOError('Missing/corrupt checkpoint object')
            obj=torch.load(candidate,map_location='cpu',weights_only=False)
            if not _approved_identity(path,obj,expected,meta['sha256']):incompatible=True;continue
            if failures:write(path.parent/'checkpoint_recovery.json',{'at':stamp(),'selected':str(candidate),'excluded':failures})
            obj['_loaded_checkpoint']={'path':str(candidate),'sha256':meta['sha256']}
            return obj
        except (OSError,RuntimeError,ValueError,EOFError) as e:failures.append({'object':str(candidate),'reason':str(e)})
    if incompatible:raise ValueError('Incompatible source/config/manifest')
    raise IOError('No verified checkpoint: '+str(path)+'; '+str(failures))
