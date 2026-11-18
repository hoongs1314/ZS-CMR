"""核验已训练模型后串行重评连续特征；从不读取历史指标作为新结果。"""
import os, sys
from pathlib import Path as _RuntimePath
sys.path.insert(0, str(next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())))
from tools.runtime.config import settings, dataset_paths
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from evaluation.evaluate_features import ROOT,DATASETS,sha,write_json,fixed_split,load_features,evaluate_run

METHODS=['JFSE','MDVAE','DePro-ML','PuXIM-ML']
GROUPS=['seen_semantics','unseen_semantics','pure_unseen','mixed_unseen_semantics']

def locate(root,method,dataset,fold):
    if method=='JFSE':
        paths=[root/'Code_JFSE/outputs/full_20261106T111158_853269Z'/f'{dataset}_fold{fold}']
    elif method=='MDVAE':
        batch='v112_mirflickr_20261109T212234_606454' if dataset=='mirflickr' else 'full_20261107T074643_087087'
        paths=[root/'MDVAE/outputs'/batch/f'{dataset}_fold{fold}']
    else:
        paper=method.removesuffix('-ML')
        batches=['20261110_retry1','20261110_formal'] if paper=='PuXIM' else ['20261110_formal']
        paths=[root/paper/'runs'/batch/f'{dataset}_f{fold}_seed2024' for batch in batches]
    for folder in paths:
        # 目录重组后也接受相同批次在 methods/papers 下的实际位置。
        for candidate in [folder,root/'methods/papers'/folder.relative_to(root)]:
            if (candidate/('config.json' if method=='MDVAE' else 'run.json')).is_file():
                cfg=json.loads((candidate/('config.json' if method=='MDVAE' else 'run.json')).read_text())
                if method in ['DePro-ML','PuXIM-ML'] and cfg.get('status')!='complete':continue
                return candidate,cfg
    raise FileNotFoundError(f'{method} {dataset} fold {fold}: no completed source')

def audit(root,data_root,method,dataset,fold):
    folder,cfg=locate(root,method,dataset,fold);splits=data_root/(dataset+'_splits')
    labels,split=fixed_split(splits,dataset,fold)
    assert cfg['dataset']==dataset and cfg['fold']==fold and cfg['seed']==2024
    files=[folder/('config.json' if method=='MDVAE' else 'run.json')]
    if method=='JFSE':
        assert cfg['mode']=='train' and cfg['epochs']==500 and cfg['steps']==500*79
        assert np.isfinite([x['losses'] for x in cfg['history']]).all()
        for name,expected in cfg['split_sha256'].items():assert sha(splits/name)==expected,name
        files+=list(folder.glob('model.*'))+[folder/'scalers.npz']
        assert (folder/'model.index').is_file() and (folder/'model.data-00000-of-00001').is_file()
        source=folder/'codes.npz' # 原NPZ同时保存浮点表示；仅取 *_embeddings 字段。
    elif method=='MDVAE':
        report=json.loads((folder/'training_report.json').read_text())
        assert report['complete'] and report['checkpoint_reload_exact'] and report['epochs']==cfg['epochs']==50
        assert report['train_samples']==5000 and report['query']==4000 and report['steps']==50*79
        assert all(v>0 for v in report['module_parameter_changes'].values())
        assert sha(folder/'model.pt')==report['checkpoint_sha256']
        inputs=json.loads((folder.parent/'inputs.json').read_text())['datasets'][dataset]['input_sha256']
        for file,expected in inputs.items():
            # 本轮核对划分、标签、类别；大输入特征保留原训练签名并避免重复加载。
            if Path(file).parent.name==dataset+'_splits':assert sha(file)==expected,file
        files += [folder/'model.pt',folder/'training_report.json',folder.parent/'inputs.json']
        source=folder/'embeddings.npz'
    else:
        assert not cfg['smoke'] and cfg['train_pairs']==5000
        assert cfg['epochs']==(10 if method=='DePro-ML' else 40)
        for file,expected in cfg['provenance']['sha256'].items():assert sha(file)==expected,file
        assert sha(folder/'model_delta.pt')==cfg['checkpoint_sha256']
        records=[]
        for logfile in sorted(folder.glob('train*.jsonl')):
            records += [json.loads(line) for line in logfile.read_text().splitlines() if line.strip()]
            files.append(logfile)
        assert max(x['epoch'] for x in records)==cfg['epochs']
        assert all(np.isfinite(x['total']) for x in records)
        files.append(folder/'model_delta.pt');source=folder
    vectors,features=load_features(source,split)
    dimension=vectors['query_image'].shape[1]
    assert dimension=={'JFSE':512,'MDVAE':64,'DePro-ML':1024,'PuXIM-ML':512}[method]
    return dict(method=method,dataset=dataset,fold=fold,seed=2024,source=str(source),splits=str(splits),
                training_directory=str(folder),epochs=cfg['epochs'],feature_dimension=dimension,
                retrain_required=False,decision='完整训练产物、有限连续表示、固定索引与输入签名通过核对；仅重评',
                training_sha256={str(f):sha(f) for f in files},feature_sha256={str(f):sha(f) for f in features})

def summarize(output,results,expected):
    rows=[]
    for result in results:
        for direction in ['I2T','T2I']:
            for group in GROUPS:
                m=result['directions'][direction][group]
                rows.append([result['method'],result['dataset'],result['fold'],direction,group,m['map_all'],m['p50'],m['map50']])
    means=[]
    for method in dict.fromkeys(r['method'] for r in results):
        for dataset in DATASETS:
            chosen=[r for r in results if r['method']==method and r['dataset']==dataset]
            if {r['fold'] for r in chosen}!={1,2,3}:continue
            for direction in ['I2T','T2I']:
                for group in GROUPS:
                    scores=[r['directions'][direction][group] for r in chosen]
                    values=[None if any(s[k] is None for s in scores) else float(np.mean([s[k] for s in scores])) for k in ['map_all','p50','map50']]
                    means.append([method,dataset,'mean_3_folds',direction,group,*values])
    with (output/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['method','dataset','fold','direction','group','mAP@ALL','P@50','mAP@50']);w.writerows(rows+means)
    write_json(output/'results.json',dict(complete=len(results)==expected,completed=len(results),expected=expected,stage=1,runs=results))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,default=ROOT);p.add_argument('--data-root',type=Path,default=(settings()['processed']))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--audit-only',action='store_true')
    p.add_argument('--methods',choices=METHODS,nargs='+',default=METHODS)
    p.add_argument('--datasets',choices=DATASETS,nargs='+',default=list(DATASETS));p.add_argument('--folds',choices=[1,2,3],type=int,nargs='+',default=[1,2,3])
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);jobs=[]
    for dataset in a.datasets:
        for method in a.methods:
            for fold in a.folds:
                job=audit(a.source_root,a.data_root,method,dataset,fold);jobs.append(job)
                print('AUDITED',method,dataset,fold,flush=True)
    write_json(a.output/'manifest.json',dict(complete=True,jobs=jobs,protocol='1.1.3',scoring='fresh continuous features only'))
    if a.audit_only:return
    results=[]
    for job in jobs:
        # 审核与使用之间再次核对，避免串行等待时来源被其他任务替换。
        assert all(sha(path)==digest for path,digest in (job['training_sha256']|job['feature_sha256']).items())
        out=a.output/(job['method']+'_'+job['dataset']+'_fold'+str(job['fold']))
        result=evaluate_run(job['source'],job['splits'],job['dataset'],job['fold'],job['method'],out,provenance=job)
        results.append(result);summarize(a.output,results,len(jobs))
    print('COMPLETE',len(results),a.output,flush=True)
if __name__=='__main__':main()
