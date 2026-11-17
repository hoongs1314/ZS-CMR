"""汇总完整候选矩阵：核验逐查询产物与三折均值，供实验表精确回填。"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import numpy as np
from evaluation.evaluate_features import fixed_split, sha, write_json
from .features import unpack

METHODS=['JFSE','MDVAE','DePro-ML','PuXIM-ML']
DATASETS=['nuswide','coco2017','mirflickr']
BITS=[8,16,32,64,128]
CORE=['seen_semantics','unseen_semantics','pure_unseen','mixed_unseen_semantics']
FIELDS=['map_all','p50','map50']


def aggregate(records, allow_partial=False, methods=METHODS, datasets=DATASETS, encoders=('bihalf','sh'), bits=BITS):
    expected=set(itertools.product(methods,datasets,[1,2,3],encoders,bits))
    keys=[(r['method'],r['dataset'],r['fold'],r['encoder'],r['bits']) for r in records]
    if len(set(keys))!=len(keys) or not set(keys)<=expected or (not allow_partial and set(keys)!=expected):
        raise ValueError(f'必须覆盖指定的{len(expected)}组，且无重复或范围外结果')
    means=[]
    for method,dataset,encoder,bits in itertools.product(methods,datasets,encoders,bits):
        selected=sorted([r for r in records if (r['method'],r['dataset'],r['encoder'],r['bits'])==(method,dataset,encoder,bits)],key=lambda r:r['fold'])
        # 暂停快照仅汇总齐全的三折；一折或两折结果仍保留在逐折记录中。
        if allow_partial and [r['fold'] for r in selected]!=[1,2,3]:continue
        directions={}
        for direction in ['I2T','T2I']:
            directions[direction]={}
            for group in selected[0]['directions'][direction]:
                item={}
                for field in FIELDS:
                    values=[r['directions'][direction][group][field] for r in selected]
                    item[field]=None if any(v is None for v in values) else float(np.mean(values))
                directions[direction][group]=item
        means.append(dict(method=method,dataset=dataset,encoder=encoder,bits=bits,folds=[1,2,3],seed=2024,directions=directions))
    return means


def check_run(run, folder, split_cache):
    if not run['complete'] or run['pilot'] or run['stage']!=2 or run['protocol']!='1.1.3':
        raise ValueError('非完整预算阶段2产物')
    assert run['fit_pairs']==5000 and run['seed']==2024
    if run['encoder']=='bihalf':
        assert run['fit_config']==dict(epochs=100,batch_size=32,lr=1e-4,gamma=6.,seed=2024)
        history=json.loads((folder/'fit_history.json').read_text())
        assert len(history)==100 and all(x['steps']==313 and np.isfinite(x['loss']) for x in history)
        assert run['parameter_change_l2']>0
    else:
        assert json.loads((folder/'fit_history.json').read_text())['fit_vectors']==10000
    key=(run['dataset'],run['fold'])
    if key not in split_cache:
        split_cache[key]=fixed_split(run['stage1_provenance']['splits'],*key)
    labels,split=split_cache[key]
    np.testing.assert_array_equal(np.load(folder/'fit_rows.npy'),split['train'])
    assert sha(folder/'encoder.npz')==run['parameters_sha256']
    assert sha(folder/'codes_packed.npz')==run['codes_sha256']
    with np.load(folder/'codes_packed.npz',allow_pickle=False) as z:
        assert int(z['bits'])==run['bits']
        for subset in ['query','gallery']:
            np.testing.assert_array_equal(z[subset+'_rows'],split[subset])
            for mod in ['image','text']:
                packed=z[subset+'_'+mod]
                assert packed.dtype==np.uint8 and packed.shape==(len(split[subset]),(run['bits']+7)//8)
                assert unpack(packed[:17],run['bits']).shape==(17,run['bits'])
    ql=labels[split['query']]
    seen=ql[:,split['seen_columns']].any(1);unseen=ql[:,split['unseen_columns']].any(1)
    groups={'seen_semantics':('seen',seen),'unseen_semantics':('unseen',unseen),
            'pure_unseen':('unseen',unseen&~seen),'mixed_unseen_semantics':('unseen',seen&unseen),
            'pure_seen_any_label':('any',seen&~unseen),'pure_unseen_any_label':('any',unseen&~seen),
            'mixed_any_label':('any',seen&unseen),'overall_any_label':('any',np.ones(len(ql),bool))}
    for direction in ['I2T','T2I']:
        with np.load(folder/(direction+'_per_query.npz'),allow_pickle=False) as z:
            np.testing.assert_array_equal(z['query_rows'],split['query'])
            for field in ['any','seen','unseen']:
                assert z[field].shape==(4000,4) and np.isfinite(z[field]).all()
            for group,(scope,mask) in groups.items():
                values=z[scope][mask];metric=run['directions'][direction][group]
                assert metric['queries']==int(mask.sum()) and metric['gallery_count']==len(split['gallery'])
                assert metric['zero_positive_queries']==int((values[:,3]==0).sum())
                for col,field in enumerate(FIELDS):
                    if len(values):
                        assert abs(float(values[:,col].mean())-metric[field])<1e-12
                        assert -1e-12<=metric[field]<=1+1e-12
                    else:assert metric[field] is None
        for field in FIELDS:
            a=run['directions'][direction]['seen_semantics'][field]
            b=run['directions'][direction]['unseen_semantics'][field]
            expected=2*a*b/(a+b) if a+b else 0.
            assert abs(expected-run['directions'][direction]['harmonic'][field])<1e-12


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-partial',action='store_true',help='核验已完成记录，仅对齐全三折生成均值')
    p.add_argument('--methods',nargs='+',default=METHODS)
    p.add_argument('--datasets',nargs='+',default=DATASETS)
    p.add_argument('--encoders',nargs='+',choices=['bihalf','sh','itq','agh'],default=['bihalf','sh'])
    p.add_argument('--bits',nargs='+',type=int,choices=BITS,default=BITS)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    records=[];signatures={};split_cache={};paths=[]
    per_method=len(args.datasets)*3*len(args.encoders)*len(args.bits)
    expected=len(args.methods)*per_method
    for method in args.methods:
        result=json.loads((args.batch/method/'results.json').read_text())
        assert result['completed']==len(result['runs']) and result['expected']==per_method
        if not args.allow_partial:assert result['complete'] and result['completed']==per_method
        for r in result['runs']:
            folder=args.batch/method/f"{method}_{r['dataset']}_fold{r['fold']}_{r['encoder']}_{r['bits']}bit"
            check_run(r,folder,split_cache)
            for file,digest in r['input_sha256'].items():
                if file in signatures:assert signatures[file]==digest
                signatures[file]=digest
            records.append(r);paths.append(str(folder))
        print('VERIFIED',method,len(result['runs']),flush=True)
    means=aggregate(records,args.allow_partial,args.methods,args.datasets,args.encoders,args.bits)
    for file,digest in signatures.items():assert sha(file)==digest,file
    args.output.mkdir(parents=True)
    # 由项目程序生成完整三折均值；表格只做映射与百分数显示，不重新定义评分。
    policy=args.batch/'execution_policy.json'
    execution_policy=json.loads(policy.read_text()) if policy.exists() else {}
    timing_note=('本批次先并行启动后串行执行；初始作业计时受并发和调度暂停影响。保留原始墙钟耗时，不用于候选速度排名。'
                 if 'paused workers' in execution_policy.get('policy','') else '保留原始墙钟耗时；比较效率时须核对设备、并发负载与评价计时范围。')
    write_json(args.output/'results.json',dict(complete=len(records)==expected,expected=expected,verified=True,runs=records,means=means,protocol='1.1.3',candidate_status='comparison only; final encoder not selected',timing_note=timing_note))
    headers=['method','dataset','fold','encoder','bits','direction','scope','map_all','p50','map50']
    with (args.output/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(headers)
        for r in records+means:
            for direction,groups in r['directions'].items():
                for group,m in groups.items():
                    w.writerow([r['method'],r['dataset'],r.get('fold','mean_3_folds'),r['encoder'],r['bits'],direction,group,*[m[k] for k in FIELDS]])
    diagnostics=[]
    for r,folder in zip(records,paths):
        diagnostics.append(dict(method=r['method'],dataset=r['dataset'],fold=r['fold'],encoder=r['encoder'],bits=r['bits'],
                                diagnostics=r['diagnostics'],fit_seconds=r['fit_seconds'],result_directory=folder))
    write_json(args.output/'diagnostics.json',diagnostics)
    write_json(args.output/'validation.json',dict(complete=True,runs=len(records),three_fold_means=len(means),full_matrix_complete=len(records)==expected,per_query_and_harmonic_verified=True,
                                                fit_rows_exact=True,source_files_verified=len(signatures),input_sha256=signatures,
                                                summarizer_sha256=sha(__file__)))
    print('VERIFIED SNAPSHOT',len(records),len(means),args.output,flush=True)

if __name__=='__main__':main()
