"""JFSE-RH 分域 MAP@all；CPU，读现有码，不训练、不修改原结果。"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


def digest(path):
    import hashlib
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def evaluate(q,g,ql,gl,bits):
    q,g=np.asarray(q,np.float32),np.asarray(g,np.float32)
    ql,gl=np.asarray(ql,np.float32),np.asarray(gl,np.float32)
    aps=[];checks=0
    for start in range(0,len(q),16):
        scores=q[start:start+16]@g.T
        # 二值内积是精确整数。整数稳定排序保留行号并列规则，避免浮点排序开销。
        integers=scores.astype(np.int16)
        assert np.array_equal(scores,integers) and np.all((bits-integers)%2==0)
        order=np.argsort(-integers,axis=1,kind='stable')
        rel=ql[start:start+16]@gl.T>0
        for offset,rank in enumerate(order):
            positions=np.flatnonzero(rel[offset,rank])+1
            ap=float(np.mean(np.arange(1,len(positions)+1)/positions)) if len(positions) else 0.0
            assert np.isfinite(ap) and 0<=ap<=1
            if start==0 and offset==0:
                reference=np.argsort(-scores[offset],kind='stable')
                assert np.array_equal(rank,reference)
                hits=rel[offset,reference].astype(np.float64)
                reference_ap=float(np.sum(hits*np.cumsum(hits)/np.arange(1,len(hits)+1))/max(1,hits.sum()))
                assert abs(ap-reference_ap)<1e-12
                checks+=1
            aps.append(ap)
    return dict(map=float(np.mean(aps)),queries=len(q),gallery=len(g),ap=aps,independent_checks=checks)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    assert not args.output.exists()
    run=args.run_dir
    status=json.loads((run/'status.json').read_text())
    assert status['status']=='complete' and status['completed_jobs']==45
    full=json.loads((run/'results.json').read_text())
    config=json.loads((run/'config.json').read_text())
    assert len(full['results'])==45
    report=dict(representation='JFSE-RH binary Hamming',metric='MAP@all',
                protocol='pure_seen to pure_seen; contains_unseen to contains_unseen; any shared task label',
                tie_break='ascending gallery row_index; stable sorting',training=False,device='CPU',
                source_run=str(run),original_hash_results='not reported by JFSE paper',runs=[])
    args.output.mkdir(parents=True,exist_ok=False)
    start=time.time()
    for result in full['results']:
        ds,fold,bits=result['dataset'],result['fold'],result['bits']
        source=next(s for s in config['sources'] if s['dataset']==ds and s['fold']==fold)
        folder=Path(result['output']); code=folder/'codes.npz'; before=digest(code)
        splitroot=Path(source['splits'])
        labels=np.load(splitroot/'labels_task.npy')
        with np.load(splitroot/f'fold_{fold}.npz') as split, np.load(code) as data:
            qr,gr=data['query_rows'],data['gallery_rows']
            assert np.array_equal(qr,split['query']) and np.array_equal(gr,split['gallery'])
            order=np.argsort(gr);gr=gr[order]
            ql,gl=labels[qr],labels[gr]
            qu=ql[:,split['unseen_columns']].any(1);gu=gl[:,split['unseen_columns']].any(1)
            item=dict(dataset=ds,fold=fold,bits=bits,source=str(code),source_sha256=before,domains={})
            arrays={key:data[key+'_codes'][order] if key.startswith('gallery') else data[key+'_codes']
                    for key in ('query_image','query_text','gallery_image','gallery_text')}
            assert all(v.shape[1]==bits and np.isin(v,[-1,1]).all() for v in arrays.values())
            for name,qmask,gmask in [('closed',~qu,~gu),('open',qu,gu)]:
                assert qmask.sum()==2000 and gmask.sum()>0
                item['domains'][name]={}
                for a,b,direction in [('image','text','I2T'),('text','image','T2I')]:
                    score=evaluate(arrays['query_'+a][qmask],arrays['gallery_'+b][gmask],ql[qmask],gl[gmask],bits)
                    item['domains'][name][direction]=score
        assert digest(code)==before
        report['runs'].append(item)
        report['completed_jobs']=len(report['runs'])
        (args.output/'reproduction_hash.json').write_text(json.dumps(report))
        print(json.dumps(dict(completed=len(report['runs']),dataset=ds,fold=fold,bits=bits,
                              elapsed_seconds=time.time()-start)),flush=True)
    report.update(complete=True,elapsed_seconds=time.time()-start)
    (args.output/'reproduction_hash.json').write_text(json.dumps(report))
    print('COMPLETE',report['elapsed_seconds'],flush=True)


if __name__=='__main__':main()
