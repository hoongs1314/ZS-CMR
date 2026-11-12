"""共同完整库评分；二值复用冻结程序，连续按精确分数并列计算同一定义。"""
import sys,json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from evaluation.metrics.hashing import evaluate_direction_v11,tie_aware_from_counts
from .quantize import SharedITQ

def continuous(q,g,ql,gl,seen,unseen,device):
 q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12);g=g/np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-12)
 gt=torch.as_tensor(g,device=device);arrays={k:[] for k in ['any','seen','unseen']}
 columns={'any':np.arange(ql.shape[1]),'seen':seen,'unseen':unseen}
 label_q=torch.as_tensor(ql.astype(np.float32),device=device);label_g=torch.as_tensor(gl.astype(np.float32),device=device)
 with torch.inference_mode():
  for start in range(0,len(q),16):
   scores=(torch.as_tensor(q[start:start+16],device=device)@gt.T).cpu().numpy()
   relations={name:(label_q[start:start+16][:,cols]@label_g[:,cols].T>0).cpu().numpy() for name,cols in columns.items()}
   for offset,score in enumerate(scores):
    row=start+offset;order=np.argsort(-score,kind='stable');sorted_score=score[order]
    boundaries=np.r_[0,np.flatnonzero(sorted_score[1:]!=sorted_score[:-1])+1,len(score)]
    counts=np.diff(boundaries)[None]
    for name,cols in columns.items():
     rel=relations[name][offset]
     positives=np.add.reduceat(rel[order].astype(np.int64),boundaries[:-1])[None]
     arrays[name].append(tie_aware_from_counts(counts,positives)[0])
 arrays={k:np.stack(v) for k,v in arrays.items()};s=ql[:,seen].any(1);u=ql[:,unseen].any(1)
 groups={'seen_semantics':('seen',s),'unseen_semantics':('unseen',u),'pure_unseen':('unseen',u&~s),'mixed_unseen_semantics':('unseen',s&u),'pure_seen_any_label':('any',s&~u),'pure_unseen_any_label':('any',u&~s),'mixed_any_label':('any',s&u),'overall_any_label':('any',np.ones(len(q),bool))}
 result={}
 for name,(scope,mask) in groups.items():
  v=arrays[scope][mask];result[name]={'queries':int(mask.sum()),'gallery_count':len(g),'zero_positive_queries':int((v[:,3]==0).sum()),**{k:float(v[:,j].mean()) if len(v) else None for j,k in enumerate(['map_all','p50','map50'])}}
 result['harmonic']={}
 for key in ['map_all','p50','map50']:
  a,b=result['seen_semantics'][key],result['unseen_semantics'][key]
  result['harmonic'][key]=None if a is None or b is None else 2*a*b/(a+b) if a+b else 0.
 return result,arrays

def evaluate_all(out,corpus,device,kinds=None):
 out=Path(out);rows=np.load(out/'rows.npy');assert np.array_equal(rows,corpus.rows)
 images=np.load(out/'image.npy',mmap_mode='r');texts=np.load(out/'text.npy',mmap_mode='r')
 at={k:np.searchsorted(rows,getattr(corpus,k)) for k in ['train','query','gallery']}
 ql=corpus.labels[corpus.query];gl=corpus.labels[corpus.gallery]
 # 指定 kinds 时仅补缺失评价，保留已完成码长，避免重训或重复量化。
 results={}
 if kinds is not None:
  for path in out.glob("results_*.json"):
   results[path.stem.removeprefix("results_")]=json.loads(path.read_text())
 for bits in [32,8,16,64,128,None]:
  kind='continuous' if bits is None else str(bits)+'bit';result={}
  if kinds is not None and kind not in kinds:continue
  if bits is not None:
   quant=SharedITQ().fit(images[at['train']],texts[at['train']],bits)
   quant.save(out/('itq_'+kind+'.npz'))
   iq,tq=[quant.transform(x[at['query']]) for x in [images,texts]]
   ig,tg=[quant.transform(x[at['gallery']]) for x in [images,texts]]
   np.savez_compressed(out/('codes_'+kind+'.npz'),query_rows=corpus.query,gallery_rows=corpus.gallery,query_image=iq,query_text=tq,gallery_image=ig,gallery_text=tg)
  else:iq,tq=[x[at['query']] for x in [images,texts]];ig,tg=[x[at['gallery']] for x in [images,texts]]
  for direction,q,g in [('I2T',iq,tg),('T2I',tq,ig)]:
   fn=continuous if bits is None else evaluate_direction_v11
   metrics,arrays=fn(q,g,ql,gl,corpus.seen,corpus.unseen,device)
   result[direction]=metrics
   np.savez_compressed(out/('per_query_'+kind+'_'+direction+'.npz'),query_rows=corpus.query,**arrays)
  if bits in [32,None]:
   from .supplement import supplementary,packed_search_benchmark
   extra=supplementary(iq,tq,ig,tg,corpus,continuous if bits is None else evaluate_direction_v11,device)
   if bits==32:extra['packed_search']={'I2T':packed_search_benchmark(iq,tg),'T2I':packed_search_benchmark(tq,ig)}
   (out/('supplement_'+kind+'.json')).write_text(json.dumps(extra,indent=2))
  results[kind]=result
  (out/('results_'+kind+'.json')).write_text(json.dumps(result,indent=2))
  print('EVALUATED',kind,flush=True)
 (out/'results.json').write_text(json.dumps(results,indent=2))
 return results
