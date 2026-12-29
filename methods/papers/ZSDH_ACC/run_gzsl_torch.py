"""ZSDH_ACC 固定协议 全折 PyTorch 入口；MATLAB 原码保留作公式对照。"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
from scipy.io import loadmat,savemat
from torch_solver import fit,KernelMap
from evaluation.api import sha


def run(a):
    d=loadmat(a.data);sem=loadmat(a.semantics)['class_semantics']
    from tools.runtime.config import split_dir
    from tools.data_access.fixed_splits import fixed_split
    ds=json.loads((a.data.parent/"report.json").read_text(encoding="utf8"))["dataset"]
    y,split=fixed_split(split_dir(ds),ds,a.fold)
    rows=np.asarray(d["row_indices"]).ravel()
    labels=np.asarray(d["labels"])
    if not np.array_equal(rows,np.sort(split["eligible"])) or not np.array_equal(labels,y[rows]):
        raise ValueError("MAT 样本或标签与固定划分不符")
    tr,qu,ga=[np.searchsorted(rows,split[k]) for k in ("train","query","gallery")]
    seen,unseen=split["seen_columns"],split["unseen_columns"]
    assert sem.shape[0]==labels.shape[1]
    if a.mode=='check':return
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    tensor=lambda x:torch.as_tensor(np.asarray(x),dtype=torch.float64,device=a.device)
    if a.mode=='smoke':tr,qu,ga=tr[:320],qu[:8],ga[:64]
    views=[tensor(d[k][tr]) for k in ('image','text')]
    kernels=[KernelMap.fit(x,a.seed+i) for i,x in enumerate(views)]
    state,history=fit(*(k.transform(x) for k,x in zip(kernels,views)),tensor(labels[tr][:,seen]),tensor(sem[seen]),a.bits,1 if a.mode=='smoke' else a.epochs,a.seed,gamma_w=a.gamma_w)
    torch.save(dict(state=state,kernels=[k.state() for k in kernels],seed=a.seed,bits=a.bits,gamma_w=a.gamma_w,center_scores=a.center_scores),a.output/'model.pt')
    loaded=torch.load(a.output/'model.pt',map_location=a.device)
    assert all(torch.equal(v,loaded['state'][key]) for key,v in state.items())
    result={}
    rows=np.asarray(d['row_indices']).ravel()
    subsets = [('query', qu), ('gallery', ga)]
    if 'excluded' in split:
        excluded = np.searchsorted(rows, split['excluded'])
        subsets.append(('excluded', excluded[:8] if a.mode=='smoke' else excluded))
    for subset,indices in subsets:
        result[subset+'_rows']=rows[indices]
        for i,mod in enumerate(('image','text')):
            chunks=[]
            for start in range(0,len(indices),a.batch_size):
                ix=indices[start:start+a.batch_size]
                x=kernels[i].transform(tensor(d[mod][ix]))
                linear=state['W'+str(i+1)].T@x.T
                raw=state['P']@state['Z']@(linear if a.center_scores else linear+state['t'+str(i+1)])
                chunks.append((2*(raw.T>0).to(torch.int8)-1).cpu().numpy())
            codes=np.concatenate(chunks)
            result[subset+'_'+mod+'_codes']=codes
    savemat(a.output/'codes.mat',result|dict(train_rows=rows[tr],obj=np.asarray(history),bits=a.bits,fold=a.fold,seed=a.seed))
    files=[a.data,a.semantics,Path(__file__),Path(__file__).with_name('torch_solver.py'),Path(__file__).with_name('utils')/'ZSDH_ACC.m']
    record=dict(method='ZSDH_ACC PyTorch',backend='pytorch',mode=a.mode,complete=a.mode=='train',fold=a.fold,bits=a.bits,seed=a.seed,device=a.device,iterations=len(history),objective=history,checkpoint_reload_exact=True,input_sha256={str(p):sha(p) for p in files},migration='float64 author alternating updates; RNG differs from MATLAB',training_samples=len(tr),gamma_w=a.gamma_w,gamma_p=10000,center_scores=a.center_scores)
    (a.output/'run.json').write_text(json.dumps(record,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('data','semantics','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--fold',type=int,choices=(1,2,3,4),required=True)
    p.add_argument('--bits',type=int,choices=(16,32,64,128),default=32)
    p.add_argument('--gamma-w',type=float,default=1e4)
    p.add_argument('--center-scores',action='store_true')
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--batch-size',type=int,default=1024)
    p.add_argument('--device',default='cpu')
    p.add_argument('--mode',choices=('check','smoke','train'),default='check')
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1:p.error('epochs and batch-size must be positive')
    run(a)
