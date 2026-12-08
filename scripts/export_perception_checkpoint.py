from pathlib import Path
import argparse,json,hashlib,shutil,gc
from safetensors import safe_open
from safetensors.torch import save_file,load_file
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=True)
 assert not list(a.output.glob('model*.safetensors')),'Output must not already contain weights'
 source=a.source/'model.safetensors'
 expected='1d126604feacc18de2fb2865013974b979a2c51953c70acd45a35c0583aa1f71'
 assert sha(source)==expected,'Source checkpoint identity mismatch'
 index={};retained=[];removed=[];shards=[];sizes={}
 with safe_open(str(source),framework='pt',device='cpu') as f:
  for k in f.keys():
   if k.startswith('action_head.perception_'):removed.append(k)
   else:
    t=f.get_slice(k); shape=t.get_shape()
    import math
    sizes[k]=math.prod(shape)*{'BF16':2,'F32':4,'F16':2,'I64':8}[t.get_dtype()]
    retained.append(k)
  assert len(removed)==27 and len(retained)==906,(len(removed),len(retained))
  groups=[];current=[];n=0
  for k in retained:
   if current and n+sizes[k]>4_000_000_000:groups.append(current);current=[];n=0
   current.append(k);n+=sizes[k]
  if current:groups.append(current)
  for i,keys in enumerate(groups,1):
   name=f'model-{i:05d}-of-{len(groups):05d}.safetensors'
   tensors={k:f.get_tensor(k) for k in keys}
   save_file(tensors,str(a.output/name),metadata={'format':'pt'})
   del tensors;gc.collect()
   loaded=load_file(str(a.output/name))
   import torch
   for k in keys:assert torch.equal(loaded[k],f.get_tensor(k)),k
   del loaded;gc.collect()
   for k in keys:index[k]=name
   shards.append(dict(file=name,sha256=sha(a.output/name),bytes=(a.output/name).stat().st_size))
   print('VERIFIED',name,flush=True)
 (a.output/'model.safetensors.index.json').write_text(json.dumps(dict(metadata={'total_size':sum(sizes.values())},weight_map=index),indent=2))
 cfg=json.loads((a.source/'config.json').read_text());cfg['use_perception_attention']=False;cfg['perception_layers']=[]
 cfg['_name_or_path']='';(a.output/'config.json').write_text(json.dumps(cfg,indent=2))
 for name in ['stats.json','processor_config.json','tokenizer_config.json','tokenizer.json','chat_template.jinja']:
  shutil.copy2(a.source/name,a.output/name)
 manifest=dict(source_sha256=expected,retained_tensor_count=906,removed_tensor_count=27,removed_keys=removed,retained_values_bitwise_equal=True,serialized_tensor_numel=sum(sizes.values())//2,shards=shards)
 (a.output/'export_manifest.json').write_text(json.dumps(manifest,indent=2))
 print('EXPORT COMPLETE',flush=True)
if __name__=='__main__':main()
