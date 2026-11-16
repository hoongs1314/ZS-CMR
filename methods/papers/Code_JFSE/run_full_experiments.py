"""JFSE阶段1三数据集三折编排：默认显示计划，--launch 执行连续训练与评价。"""
import argparse
import datetime
import json
import hashlib
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
# 历史多码长工具仍导入这些无副作用的文件工具；当前主入口不会调用该工具。
DATASETS={'nuswide':(190421,21),'coco2017':(122218,80),'mirflickr':(22483,24)}
EVAL_PYTHON=Path('/home/gmn/miniconda3/envs/mdvae_torch221/bin/python')
def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--launch',action='store_true');p.add_argument('--plan',action='store_true')
    p.add_argument('--output',type=Path)
    p.add_argument('--epochs',type=int,default=500);p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--seed',type=int,default=2024);p.add_argument('--unseen-batch-size',type=int,default=0)
    for name,value in [('beta-da',.0001),('gamma-adv',.01),('lambda-cyc',.1)]:p.add_argument('--'+name,type=float,default=value)
    p.add_argument('--datasets',nargs='+',choices=['mirflickr','coco2017','nuswide'],default=['mirflickr','coco2017','nuswide'])
    p.add_argument('--folds',nargs='+',type=int,choices=[1,2,3],default=[1,2,3])
    p.add_argument('--train-python',default='/home/gmn/miniconda3/envs/jfse_tf215_gpu/bin/python')
    p.add_argument('--eval-python',default='/home/gmn/miniconda3/envs/mdvae_torch221/bin/python')
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES'):raise ValueError('禁止显卡编号重映射')
    stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
    output=a.output or Path(__file__).parent/'outputs'/('continuous_'+stamp)
    jobs=[]
    for ds in a.datasets:
        for fold in a.folds:
            out=output/f'{ds}_fold{fold}';base=Path('/home/gmn/datasets/processed')
            train=[a.train_python,'-u','-B',str(Path(__file__).with_name('run_gzsl.py')),'--mode','train',
                   '--device','gpu:1','--data',str(base/(ds+'_zscmr_clip_global_v1')),
                   '--semantics',str(base/(ds+'_zscmr_class_semantics_v1')),'--fold',str(fold),'--output',str(out)]
            for key in ['epochs','batch_size','seed','unseen_batch_size','beta_da','gamma_adv','lambda_cyc']:
                train+=['--'+key.replace('_','-'),str(getattr(a,key))]
            evaluate=[a.eval_python,'-u','-B','-m','evaluation.evaluate_features','--source',str(out/'embeddings.npz'),
                      '--splits',str(base/(ds+'_gzsl_v2')),'--dataset',ds,'--fold',str(fold),'--method','JFSE',
                      '--seed',str(a.seed),'--device','cuda:1','--output',str(out/'continuous_v113')]
            jobs.append(dict(dataset=ds,fold=fold,train=train,evaluate=evaluate))
    print(json.dumps(jobs,ensure_ascii=False,indent=2),flush=True)
    if not a.launch:return
    output.mkdir(parents=True,exist_ok=False)
    (output/'commands.json').write_text(json.dumps(jobs,indent=2),encoding='utf-8')
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
    for job in jobs:
        for stage in ['train','evaluate']:
            with (output/f"{job['dataset']}_fold{job['fold']}_{stage}.log").open('x') as log:
                subprocess.run(job[stage],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('COMPLETE',len(jobs),output,flush=True)
if __name__=='__main__':main()
