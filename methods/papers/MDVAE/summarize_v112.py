"""核验项目正式补实验产物，并在项目内生成三折及双向汇总，供工作簿直接回填。"""
from pathlib import Path
import argparse,json,math,hashlib
import numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args();root=Path(args.run)
 assert root.resolve().is_relative_to(Path('/home/gmn/codes/ZS-CMR/methods/papers/MDVAE/outputs'))
 runs=json.loads((root/'results.json').read_text());assert runs['complete'] and len(runs['runs'])==3
 fields=['map_all','p50','map50'];records=[];audit=[];cache={}
 def sha(path):
  if path not in cache:cache[path]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
  return cache[path]
 for run in runs['runs']:
  fold=run['fold'];folder=Path(run['output']);tr=run['training'];cfg=json.loads((folder/'config.json').read_text())
  assert cfg['seed']==2024 and cfg['device']=='cuda:1' and cfg['epochs']==50
  assert tr['complete'] and tr['epochs']==50 and tr['steps']==3950 and tr['train_samples']==5000 and tr['query']==4000 and tr['gallery']==18483
  assert tr['checkpoint_reload_exact'] and sha(str(folder/'model.pt'))==tr['checkpoint_sha256']
  assert all(v>0 and math.isfinite(v) for v in tr['module_parameter_changes'].values())
  assert all(row['samples']==5000 and all(math.isfinite(row[k]) for k in ['total','classification','alignment']) for row in tr['history'])
  for stage in ['train_encode','evaluate']:assert (root/'logs'/f'fold{fold}_{stage}.log').read_text().rstrip().endswith('EXIT_STATUS 0')
  for rec in run['metrics']['results']:
   bits=rec['bits']
   for f,digest in rec['input_sha256'].items():assert sha(f)==digest,f
   with np.load(folder/'evaluation_v112'/f'{bits}bit_queries.npz') as z:
    assert len(z['query_rows'])==4000 and len(z['gallery_rows'])==18483
    for key in [k for k in z.files if k not in ['query_rows','gallery_rows']]:
     assert z[key].shape==(4000,4) and np.isfinite(z[key]).all()
     assert (z[key][:,:3]>=-1e-12).all() and (z[key][:,:3]<=1+1e-12).all()
   directions=rec['directions'];directions['MAP']={}
   # 双向平均先在同折内求；H沿用各折各方向已算好的值，不由平均S/U反推。
   for scope in directions['I2T']:
    directions['MAP'][scope]={k:(directions['I2T'][scope][k]+directions['T2I'][scope][k])/2 for k in fields}
   records.append(dict(fold=fold,bits=bits,directions=directions,percent={di:{s:{k:100*v[k] for k in fields} for s,v in groups.items()} for di,groups in directions.items()},source=str(folder/'evaluation_v112/results.json'),query_output_sha256=sha(str(folder/'evaluation_v112'/f'{bits}bit_queries.npz')),input_sha256=rec['input_sha256']))
  audit.append({k:tr[k] for k in ['epochs','steps','train_samples','query','gallery','checkpoint_reload_exact','elapsed_seconds','peak_cuda_allocated_mb']}|{'fold':fold})
 assert len(records)==15
 for bits in [8,16,32,64,128]:
  selected=[r for r in records if r['bits']==bits];assert len(selected)==3
  # 各折等权，单种子不计算种子标准差；原生指标未再次计算或近似替代。
  dirs={di:{scope:{k:sum(r['directions'][di][scope][k] for r in selected)/3 for k in fields} for scope in selected[0]['directions'][di]} for di in ['I2T','T2I','MAP']}
  records.append(dict(fold=0,bits=bits,directions=dirs,percent={di:{s:{k:100*v[k] for k in fields} for s,v in groups.items()} for di,groups in dirs.items()}))
 summary=dict(complete=True,method='MDVAE-RH',dataset='mirflickr',guide_version='1.1.2',training_status='固定适配配置补实验',records=records,audit=audit,source_results_sha256=sha(str(root/'results.json')))
 (root/'summary_v112.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps({'complete':True,'training_jobs':3,'evaluation_jobs':15,'audit':audit},ensure_ascii=False))
if __name__=='__main__':main()
