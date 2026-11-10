"""正式补实验评价：调用项目已有tie-aware统计函数，不运行历史mAP@50旧入口。"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from data_gzsl import Dataset,sha
from gzsl_metrics import evaluate_direction_v11

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--device',default='cuda:1');a=p.parse_args()
 torch.set_num_threads(2)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 folder=Path(a.run);cfg=json.loads((folder/'config.json').read_text());d=Dataset(cfg['dataset'],cfg['fold'])
 with np.load(folder/'embeddings.npz') as f:z={k:f[k] for k in f.files}
 assert np.array_equal(z['query_rows'],d.split['query'])
 assert np.array_equal(z['gallery_rows'],np.sort(d.split['gallery']))
 hashes={str(f):sha(f) for f in [folder/'embeddings.npz',folder/'config.json',d.splits/'labels_task.npy',d.splits/f"fold_{cfg['fold']}.npz",Path(__file__),Path(__file__).with_name('gzsl_metrics.py')]}
 out=folder/'evaluation_v112';out.mkdir(exist_ok=False);results=[]
 for bits in [8,16,32,64,128]:
  # 与既有MDVAE-RH相同：每个码长独立使用RandomState(seed)，不做前缀截断。
  rotation=np.random.RandomState(cfg['seed']).normal(size=(cfg['latent'],bits)).astype(np.float32)
  projection=out/f'projection_{bits}bit.npy';np.save(projection,rotation)
  codes={k:np.where(z[k+'_embeddings']@rotation>0,1,-1).astype(np.int8) for k in ['query_image','query_text','gallery_image','gallery_text']}
  directions={};saved={'query_rows':z['query_rows'],'gallery_rows':z['gallery_rows']}
  for direction,qm,gm in [('I2T','image','text'),('T2I','text','image')]:
   # 四核心口径和完整留档口径均由各项目已有统计项产生，逐查询结果一并保存。
   metrics,values=evaluate_direction_v11(codes['query_'+qm],codes['gallery_'+gm],d.labels_all[z['query_rows']],d.labels_all[z['gallery_rows']],d.seen,d.unseen,a.device,batch_size=16)
   directions[direction]=metrics
   for scope,v in values.items():saved[direction+'_'+scope]=v
  np.savez_compressed(out/f'{bits}bit_queries.npz',**saved)
  results.append(dict(method='MDVAE-RH',dataset=cfg['dataset'],fold=cfg['fold'],bits=bits,seed=cfg['seed'],protocol='v1.1.2; v1.1 tie-aware scoring unchanged',training_status='固定适配配置补实验',directions=directions,input_sha256=hashes|{str(projection):sha(projection)}))
  (out/'results.json').write_text(json.dumps(dict(complete=len(results)==5,jobs=len(results),expected=5,results=results),ensure_ascii=False))
  print(f'completed {bits}bit',flush=True)
if __name__=='__main__':main()
