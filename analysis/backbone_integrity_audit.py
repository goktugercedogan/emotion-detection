"""Verify actual automatically converted safetensors against the pinned vendor checkpoint."""
import json,hashlib,time
from pathlib import Path
import torch
from safetensors import safe_open
ROOT=Path('/content/drive/MyDrive/GPT_SER_PROJECT');OUT=ROOT/'reports/backbone_integrity';OUT.mkdir(parents=True,exist_ok=True)
info=json.loads((ROOT/'environment/microsoft_wavlm-large.json').read_text());original=Path(info['snapshot_path'])/'pytorch_model.bin'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
original_hash=sha(original);assert original_hash==info['hashes']['pytorch_model.bin']
state=torch.load(original,map_location='cpu',weights_only=True)
if 'state_dict' in state:state=state['state_dict']
def canon(k):
 return k.replace('.weight_g','.parametrizations.weight.original0').replace('.weight_v','.parametrizations.weight.original1')
state={canon(k):v for k,v in state.items()};results=[]
for converted in original.parent.parent.rglob('model.safetensors'):
 with safe_open(converted,framework='pt',device='cpu') as f:
  keys={canon(k):k for k in f.keys()};common=set(keys)&set(state);unequal=[]
  for k in sorted(common):
   if not torch.equal(state[k],f.get_tensor(keys[k])):unequal.append(k)
  results.append({'converted_path':str(converted),'converted_revision':converted.parent.name,'sha256':sha(converted),'matching_tensor_keys':len(common),'unequal_tensors':unequal,'original_only_keys':sorted(set(state)-set(keys)),'converted_only_keys':sorted(set(keys)-set(state)),'exact_match':not unequal and set(state)==set(keys)})
report={'pinned_original_revision':info['revision'],'pinned_original_sha256':original_hash,'converted_files':results,'pass':bool(results) and all(x['exact_match'] for x in results),'mapping':'Legacy weight_g/v names canonicalized to parametrizations.weight.original0/1; values compared with torch.equal.','model_id':info['model_id']}
(OUT/'backbone_integrity.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
if not report['pass']:raise RuntimeError('Backbone conversion identity requires review; no unqualified integrity claim')
