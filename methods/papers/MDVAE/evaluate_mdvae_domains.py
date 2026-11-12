"""只评估已保存的 MDVAE 表征；沿用复现表的分域 MAP@all。"""
import json,time
from pathlib import Path
import numpy as np
from hash_metrics import evaluate,digest

root=Path('/home/gmn/codes/ZS-CMR/methods/papers/MDVAE/outputs/full_20261107T074643_087087')
dest=Path('/home/gmn/logs/MDVAE/reproduction_hash_20261107')
assert not (dest/'reproduction_hash.json').exists()
dest.mkdir(parents=True,exist_ok=True)
full=json.loads((root/'results.json').read_text());assert full['complete'] and len(full['runs'])==6
report=dict(metric='MAP@all',protocol='pure_seen to pure_seen; contains_unseen to contains_unseen; any shared task label',
 tie_break='ascending gallery row; stable sort',representation='MDVAE-RH',training=False,device='CPU',runs=[])
start=time.time()
for run in full['runs']:
 ds,fold=run['dataset'],run['fold'];folder=root/f'{ds}_fold{fold}';source=folder/'embeddings.npz';before=digest(source)
 config=json.loads((folder/'config.json').read_text());splitroot=Path('/home/gmn/datasets/processed')/(ds+'_gzsl_v2')
 labels=np.load(splitroot/'labels_task.npy')
 with np.load(splitroot/f'fold_{fold}.npz') as split,np.load(source) as z:
  qr,gr=z['query_rows'],z['gallery_rows']
  assert np.array_equal(qr,split['query']) and np.array_equal(gr,np.sort(split['gallery']))
  arrays={k:z[k] for k in z.files if k.endswith('embeddings')}
  ql,gl=labels[qr],labels[gr];qu=ql[:,split['unseen_columns']].any(1);gu=gl[:,split['unseen_columns']].any(1)
  for bits in [8,16,32,64,128]:
   projection=np.load(folder/f'projection_{bits}bit.npy')
   assert np.array_equal(projection,np.random.RandomState(config['seed']).normal(size=(config['latent'],bits)).astype(np.float32))
   codes={k:np.where(v@projection>0,1,-1).astype(np.float32) for k,v in arrays.items()}
   item=dict(dataset=ds,fold=fold,bits=bits,source=str(source),source_sha256=before,domains={})
   for name,qmask,gmask in [('closed',~qu,~gu),('open',qu,gu)]:
    assert qmask.sum()==2000 and gmask.sum()>0
    item['domains'][name]={}
    for a,b,direction in [('image','text','I2T'),('text','image','T2I')]:
     item['domains'][name][direction]=evaluate(codes['query_'+a+'_embeddings'][qmask],codes['gallery_'+b+'_embeddings'][gmask],ql[qmask],gl[gmask],bits)
   report['runs'].append(item)
   (dest/'reproduction_hash.json').write_text(json.dumps(report))
   print(json.dumps(dict(completed=len(report['runs']),expected=30,dataset=ds,fold=fold,bits=bits,seconds=time.time()-start)),flush=True)
 assert digest(source)==before
report.update(complete=True,elapsed_seconds=time.time()-start,source_inputs_unchanged=True)
(dest/'reproduction_hash.json').write_text(json.dumps(report))
print('COMPLETE',flush=True)
