"""固定MIRFlickr第1折试运行；不搜索参数，不自动扩展其他数据或码长。"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import json,time,platform,resource,sys
from pathlib import Path
import numpy as np
import torch
from data_gzsl import Dataset,preflight,sha
from gzsl_metrics import evaluate_direction_v11
from continuous_metrics import evaluate_cosine

def normalize(x):
    x=np.asarray(x,dtype=np.float32);n=np.linalg.norm(x,axis=1,keepdims=True)
    assert np.isfinite(x).all() and (n>0).all()
    return x/n

def fit_itq(train,bits=32,seed=2024,iterations=50):
    # 只由训练图文拟合共同均值、PCA和旋转，保留跨模态坐标一致性。
    x=np.asarray(train,dtype=np.float64);mean=x.mean(0);x=x-mean
    values,vectors=np.linalg.eigh(x.T@x);pca=vectors[:,np.argsort(values)[::-1][:bits]]
    # 固定特征向量符号，减少不同线性代数库的符号不确定性。
    pca*=np.where(pca[np.argmax(abs(pca),axis=0),np.arange(bits)]>=0,1.,-1.)
    v=x@pca;rng=np.random.RandomState(seed);rotation=np.linalg.qr(rng.normal(size=(bits,bits)))[0]
    objectives=[]
    for _ in range(iterations):
        binary=np.where(v@rotation>=0,1.,-1.)
        u,_,vt=np.linalg.svd(v.T@binary,full_matrices=False);rotation=u@vt
        objectives.append(float(np.square(binary-v@rotation).sum()))
    assert np.isfinite(objectives).all() and np.all(np.diff(objectives)<=1e-7)
    return mean,pca,rotation,objectives

def main():
    import argparse,datetime
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');a=parser.parse_args()
    config=dict(dataset='mirflickr',fold=1,seed=2024,bits=32,itq_iterations=50,device='cuda:1',cpu_threads=2,batch=16,guide='1.1.2',methods=['CLIP-cosine','CLIP-RH','CLIP-PCA-ITQ'],normalization='per-vector L2 before all methods',selection='fixed engineering configuration; no test-based selection')
    print(json.dumps(config),flush=True)
    if not a.execute:return
    assert not os.environ.get('CUDA_VISIBLE_DEVICES'),'不允许设备编号重映射'
    torch.cuda.set_device(1);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    out=Path(__file__).parent/'outputs'/datetime.datetime.now().strftime('mir_fold1_%Y%m%dT%H%M%S_%f');out.mkdir(parents=True)
    start=time.time();(out/'config.json').write_text(json.dumps(config,indent=2))
    preflight(out/'inputs.json',datasets=['mirflickr']);d=Dataset('mirflickr',1)
    image=normalize(d.image);text=normalize(d.text)
    sources={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}
    reports=[]
    for method in config['methods']:
        t=time.time();torch.cuda.reset_peak_memory_stats(1)
        if method=='CLIP-cosine':im,tx=image,text;evaluate=evaluate_cosine;fit_seconds=0.
        elif method=='CLIP-RH':
            projection=np.random.RandomState(2024).normal(size=(512,32)).astype(np.float32)
            np.save(out/'rh_projection.npy',projection)
            im=np.where(image@projection>=0,1,-1).astype(np.int8);tx=np.where(text@projection>=0,1,-1).astype(np.int8);evaluate=evaluate_direction_v11;fit_seconds=time.time()-t
        else:
            mean,pca,rotation,objectives=fit_itq(np.concatenate([image[d.train],text[d.train]]))
            np.savez(out/'itq_fit.npz',mean=mean,pca=pca,rotation=rotation,train_rows=d.rows[d.train],objectives=objectives)
            im=np.where((image-mean)@pca@rotation>=0,1,-1).astype(np.int8);tx=np.where((text-mean)@pca@rotation>=0,1,-1).astype(np.int8);evaluate=evaluate_direction_v11;fit_seconds=time.time()-t
        folder=out/method;folder.mkdir();np.savez(folder/'representations.npz',image=im,text=tx,rows=d.rows)
        directions={};perquery={}
        for direction,q,g in [('I2T',im,tx),('T2I',tx,im)]:
            metrics,arrays=evaluate(q[d.query],g[d.gallery],d.labels[d.query],d.labels[d.gallery],d.seen,d.unseen,device='cuda:1',batch_size=16)
            directions[direction]=metrics;perquery.update({direction+'_'+k:v for k,v in arrays.items()})
        np.savez(folder/'per_query.npz',query_rows=d.rows[d.query],**perquery)
        core=['seen_semantics','unseen_semantics','pure_unseen','mixed_unseen_semantics']
        record=dict(method=method,directions=directions,core_percent={k:100*(directions['I2T'][k]['map_all']+directions['T2I'][k]['map_all'])/2 for k in core},seconds=time.time()-t,fit_and_encode_seconds=fit_seconds,peak_tensor_mib=torch.cuda.max_memory_allocated(1)/2**20,output_sha256={p.name:sha(p) for p in folder.iterdir()})
        assert all(np.isfinite(v).all() for v in perquery.values())
        (folder/'results.json').write_text(json.dumps(record,indent=2));reports.append(record);print(json.dumps({k:record[k] for k in ['method','seconds','core_percent']}),flush=True)
    final=dict(complete=True,config=config,records=reports,total_seconds=time.time()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_sha256=sources,runtime=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__),output=str(out))
    (out/'summary.json').write_text(json.dumps(final,indent=2));print('COMPLETE '+str(out),flush=True)
if __name__=='__main__':main()
