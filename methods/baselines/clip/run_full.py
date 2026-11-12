"""三数据集固定三折批次；沿用试运行参数，复用3组结果，只补96组。"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import argparse,datetime,json,time,shutil,subprocess,resource,platform
from pathlib import Path
import numpy as np
import torch
from run_pilot import normalize,fit_itq
from data_gzsl import Dataset,preflight,sha,DATASETS
from continuous_metrics import evaluate_cosine
from gzsl_metrics import evaluate_direction_v11
ROOT=Path(__file__).resolve().parent
PILOT=ROOT/'outputs/mir_fold1_20261109T234230_656376'
BITS=(8,16,32,64,128)

def jobs():
    return [(ds,fold,method,bits) for ds in ('mirflickr','coco2017','nuswide') for fold in (1,2,3)
            for method in ('CLIP-cosine','CLIP-RH','CLIP-PCA-ITQ') for bits in ((None,) if method=='CLIP-cosine' else BITS)]

def reused(ds,fold,method,bits):
    return ds=='mirflickr' and fold==1 and (bits is None or bits==32)

def storage_estimate():
    # 上界按全部99组保存，预留JSON、拟合参数、日志及格式头；不依赖压缩率。
    samples=sum(n for n,c in DATASETS.values())
    continuous=2*samples*512*4
    packed=2*samples*sum(BITS)//8*3*2
    rows=samples*8+99*4000*8
    per_query=99*2*3*4000*4*8
    return dict(continuous_bytes=continuous,packed_binary_bytes=packed,rows_bytes=rows,
                per_query_bytes=per_query,reserved_misc_bytes=128*2**20,
                total_bytes=continuous+packed+rows+per_query+128*2**20)

def idle_gpu(device):
    # 设备编号直接使用物理编号，不重映射；资源忙时退出，禁止抢占或结束其他进程。
    raw=subprocess.check_output(['nvidia-smi','-i',str(device),'--query-gpu=utilization.gpu,memory.free','--format=csv,noheader,nounits'],text=True)
    utilization,free=[int(x.strip()) for x in raw.split(',')]
    return utilization<=5 and free>=4096

def main():
    p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--device',type=int,default=0,choices=[0]);a=p.parse_args()
    config=dict(guide='1.1.2',device='cuda:0',device_authorization='2026-11-10 user override for this batch',seed=2024,itq_iterations=50,bits=BITS,cpu_threads=2,batch_size=16,normalization='per-vector L2',selection='fixed; no search',new_jobs=96,reused_jobs=3,storage=storage_estimate())
    assert len(jobs())==99 and sum(reused(*j) for j in jobs())==3
    print(json.dumps(config),flush=True)
    if not a.execute:return
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    for sample in range(3):
        assert idle_gpu(0),'GPU0 busy: no experiment started'
        if sample<2:time.sleep(10)
    assert shutil.disk_usage(ROOT).free>storage_estimate()['total_bytes']+5*2**30,'Insufficient disk reserve'
    pilot=json.loads((PILOT/'summary.json').read_text());assert pilot['complete'] and len(pilot['records'])==3
    # 复用须同时锁定生成实现和指标实现，不能只靠旧分数。
    for name,h in pilot['source_sha256'].items():assert sha(ROOT/name)==h,(name,'pilot source changed')
    torch.cuda.set_device(0);torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    out=ROOT/'outputs'/datetime.datetime.now().strftime('full_gpu0_%Y%m%dT%H%M%S_%f');out.mkdir()
    (out/'config.json').write_text(json.dumps(config,indent=2));start=time.time();records=[]
    for ds in ('mirflickr','coco2017','nuswide'):
        dataset_out=out/ds;dataset_out.mkdir();inputs=preflight(dataset_out/'inputs.json',datasets=[ds])
        if ds=='mirflickr':
            previous=json.loads((PILOT/'inputs.json').read_text())
            assert inputs['datasets'][ds]['input_sha256']==previous['datasets'][ds]['input_sha256']
        base=Dataset(ds,1);image=normalize(base.image);text=normalize(base.text)
        # 连续表示不依赖外层折，只保存一份；保留全部行编号供后续重评。
        np.savez(dataset_out/'continuous.npz',image=image,text=text,rows=base.rows)
        continuous_hash=sha(dataset_out/'continuous.npz')
        for fold in (1,2,3):
            d=Dataset(ds,fold)
            for _,_,method,bits in [j for j in jobs() if j[0]==ds and j[1]==fold]:
                if reused(ds,fold,method,bits):
                    r=next(r for r in pilot['records'] if r['method']==method)
                    for name,h in r['output_sha256'].items():assert sha(PILOT/method/name)==h
                    records.append(dict(dataset=ds,fold=fold,bits=bits,seed=2024,source=str(PILOT/method),reused=True,device='cuda:1',**r))
                    continue
                # 每组开始前检查磁盘，其他任务持续写盘时及时停止并保留已完成结果。
                assert shutil.disk_usage(ROOT).free>5*2**30,'Disk reserve below 5 GiB'
                assert time.time()-start<6*3600,'Batch time limit reached'
                folder=dataset_out/f'fold{fold}_{method}_{bits or "512D"}';folder.mkdir();t=time.time();torch.cuda.reset_peak_memory_stats(0)
                if method=='CLIP-cosine':
                    im,tx=image,text;evaluate=evaluate_cosine
                    representation=dict(path=str(dataset_out/'continuous.npz'),sha256=continuous_hash,kind='float32 normalized 512D')
                elif method=='CLIP-RH':
                    projection=np.random.RandomState(2024).normal(size=(512,bits)).astype(np.float32)
                    np.save(folder/'projection.npy',projection)
                    im=np.where(image@projection>=0,1,-1).astype(np.int8);tx=np.where(text@projection>=0,1,-1).astype(np.int8);evaluate=evaluate_direction_v11
                else:
                    mean,pca,rotation,objectives=fit_itq(np.concatenate([image[d.train],text[d.train]]),bits=bits)
                    np.savez(folder/'fit.npz',mean=mean,pca=pca,rotation=rotation,train_rows=d.rows[d.train],objectives=objectives)
                    im=np.where((image-mean)@pca@rotation>=0,1,-1).astype(np.int8);tx=np.where((text-mean)@pca@rotation>=0,1,-1).astype(np.int8);evaluate=evaluate_direction_v11
                fit_seconds=time.time()-t
                if bits is not None:
                    # 打包仅改变落盘方式；恢复时unpackbits(count=bits)*2-1，评分仍用同一±1码。
                    packed_i=np.packbits(im>0,axis=1);packed_t=np.packbits(tx>0,axis=1)
                    assert np.array_equal(np.unpackbits(packed_i,axis=1,count=bits).astype(np.int8)*2-1,im)
                    assert np.array_equal(np.unpackbits(packed_t,axis=1,count=bits).astype(np.int8)*2-1,tx)
                    np.savez(folder/'codes.npz',image=packed_i,text=packed_t,bits=bits,rows=d.rows)
                    representation=dict(path=str(folder/'codes.npz'),sha256=sha(folder/'codes.npz'),kind='packed bits, big bit order')
                directions={};perquery={}
                for direction,q,g in [('I2T',im,tx),('T2I',tx,im)]:
                    metrics,arrays=evaluate(q[d.query],g[d.gallery],d.labels[d.query],d.labels[d.gallery],d.seen,d.unseen,device='cuda:0',batch_size=16)
                    directions[direction]=metrics;perquery.update({direction+'_'+k:v for k,v in arrays.items()})
                assert all(v.shape==(4000,4) and np.isfinite(v).all() for v in perquery.values())
                np.savez(folder/'per_query.npz',query_rows=d.rows[d.query],**perquery)
                core=['seen_semantics','unseen_semantics','pure_unseen','mixed_unseen_semantics']
                r=dict(dataset=ds,fold=fold,bits=bits,seed=2024,method=method,device='cuda:0',reused=False,source=str(folder),representation=representation,directions=directions,core_percent={k:100*(directions['I2T'][k]['map_all']+directions['T2I'][k]['map_all'])/2 for k in core},seconds=time.time()-t,fit_and_encode_seconds=fit_seconds,peak_tensor_mib=torch.cuda.max_memory_allocated(0)/2**20,output_sha256={p.name:sha(p) for p in folder.iterdir()})
                (folder/'results.json').write_text(json.dumps(r,indent=2));records.append(r)
                print(json.dumps(dict(completed=len(records),dataset=ds,fold=fold,method=method,bits=bits,seconds=r['seconds'])),flush=True)
    assert len(records)==99
    means=[]
    for ds in ('mirflickr','coco2017','nuswide'):
        for method in ('CLIP-cosine','CLIP-RH','CLIP-PCA-ITQ'):
            for bits in ((None,) if method=='CLIP-cosine' else BITS):
                group=[r for r in records if (r['dataset'],r['method'],r['bits'])==(ds,method,bits)]
                assert len(group)==3
                directions={direction:{scope:{metric:float(np.mean([r['directions'][direction][scope][metric] for r in group])) for metric in ['map_all','p50','map50']} for scope in group[0]['directions'][direction]} for direction in ['I2T','T2I']}
                means.append(dict(dataset=ds,method=method,bits=bits,directions=directions))
    summary=dict(complete=True,records=records,three_fold_means=means,config=config,total_seconds=time.time()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,runtime=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__),source_sha256={p.name:sha(p) for p in ROOT.glob('*.py')},output=str(out))
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE '+str(out),flush=True)
if __name__=='__main__':main()
