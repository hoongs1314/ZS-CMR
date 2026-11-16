"""共同完整库评分；二值复用冻结程序，连续按精确分数并列计算同一定义。"""
import sys,json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from evaluation.metrics.hashing import evaluate_direction_v11,tie_aware_from_counts
from .quantize import SharedITQ

def continuous(q,g,ql,gl,seen,unseen,device):
 from evaluation.evaluate_features import normalize
 from evaluation.metrics.continuous import evaluate_cosine
 return evaluate_cosine(normalize(q),normalize(g),ql,gl,seen,unseen,device)


def evaluate_all(out,corpus,device,kinds=None):
 if kinds is None:kinds=['continuous']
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
