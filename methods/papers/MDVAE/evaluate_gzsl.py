"""全量查询/混合库 MAP@50；可选共享随机超平面，无可学习哈希层。"""
# v1.1 重评只调用本项目指标模块，跳过模型构建与训练；历史入口保持原样。
import sys as _v11_sys
if '--reevaluate-v11' in _v11_sys.argv:
    from pathlib import Path as _v11_Path
    import runpy as _v11_runpy
    _v11_sys.argv.remove('--reevaluate-v11')
    _v11_runpy.run_path(str(_v11_Path(__file__).with_name('reevaluate_v11.py')), run_name='__main__')
    raise SystemExit(0)

import argparse
import json
import time
from pathlib import Path
import numpy as np
from data_gzsl import Dataset, sha
from gzsl_metrics import evaluate_direction, average_precision


def evaluate(folder,bits):
    folder=Path(folder);config=json.loads((folder/'config.json').read_text())
    d=Dataset(config['dataset'],config['fold']);source=folder/'embeddings.npz'
    out=dict(dataset=d.name,fold=d.fold,metric='MAP@50; denominator=min(all relevant gallery items,50)',
             gallery='one complete mixed gallery excluding all queries; includes training',
             relevance='any shared task label for pure_seen/pure_unseen/mixed; semantic groups use respective label columns',
             tie_break='global gallery row ascending; stable sort',source_sha256=sha(source),representations={})
    with np.load(source) as z:
        qr,gr=z['query_rows'],z['gallery_rows']
        assert np.array_equal(qr,d.split['query']) and np.array_equal(gr,np.sort(d.split['gallery']))
        arrays={k:z[k] for k in z.files if k.endswith('embeddings')}
    ql,gl=d.labels_all[qr],d.labels_all[gr]
    for bit in [None]+bits:
        start=time.time();representation='continuous_cosine' if bit is None else f'random_hyperplane_{bit}bit'
        if bit is None:
            a={k:v/np.linalg.norm(v,axis=1,keepdims=True) for k,v in arrays.items()}
        else:
            projection=np.random.RandomState(config['seed']).normal(size=(config['latent'],bit)).astype(np.float32)
            np.save(folder/f'projection_{bit}bit.npy',projection)
            a={k:np.where(v@projection>0,1,-1).astype(np.float32) for k,v in arrays.items()}
        scores={};checks=[]
        for source_mod,target_mod in [('image','text'),('text','image')]:
            q=a['query_'+source_mod+'_embeddings'];g=a['gallery_'+target_mod+'_embeddings']
            direction=source_mod+'_to_'+target_mod
            scores[direction]=evaluate_direction(q,g,ql,gl,d.seen,d.unseen,topk=50)
            # 独立核对三种查询各一个样本的 AP 分母和前50名。
            seen,unseen=ql[:,d.seen].any(1),ql[:,d.unseen].any(1)
            for mask in [seen&~unseen,~seen&unseen,seen&unseen]:
                idx=int(np.flatnonzero(mask)[0]);rel=(gl@ql[idx])>0
                rank=np.argsort(-(q[idx]@g.T),kind='stable')[:50]
                value=average_precision(rel,rank,50)[0]
                hits=rel[rank];manual=sum(sum(hits[:j+1])/(j+1) for j in range(50) if hits[j])/max(1,min(50,int(rel.sum())))
                assert abs(value-manual)<1e-12
                checks.append(dict(direction=direction,row=int(qr[idx]),ap=value))
            print(json.dumps({'evaluation':d.name,'fold':d.fold,'representation':representation,'direction':direction,'elapsed':time.time()-start}),flush=True)
        out['representations'][representation]=dict(scores=scores,independent_ap_checks=checks,elapsed_seconds=time.time()-start)
        (folder/'metrics.json').write_text(json.dumps(out,indent=2))
    out['complete']=True
    (folder/'metrics.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True)
    p.add_argument('--hash-bits',type=int,nargs='*',default=[]);args=p.parse_args()
    assert all(b>0 for b in args.hash_bits)
    evaluate(args.run,args.hash_bits)
