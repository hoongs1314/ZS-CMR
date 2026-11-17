"""按固定三折等权汇总实际运行的PQ指标及同源对照，不挑选最佳折。"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def summarize(path):
    batch=json.loads((path/'results.json').read_text())
    assert batch['complete'] and len(batch['runs'])==batch['expected']
    records=[]
    for dataset in sorted({r['dataset'] for r in batch['runs']}):
        runs=[r for r in batch['runs'] if r['dataset']==dataset]
        assert sorted(r['fold'] for r in runs)==[1,2,3]
        for variant in ['continuous','itq_hamming','itq_rotation_pq']:
            dirs=[r['directions'] if variant=='itq_rotation_pq' else r['comparisons'][variant] for r in runs]
            for direction in ['I2T','T2I']:
                for scope in dirs[0][direction]:
                    scores={}
                    for field in ['map_all','p50','map50']:
                        values=[d[direction][scope][field] for d in dirs]
                        if all(v is None for v in values):scores[field]=None
                        else:
                            assert all(v is not None and math.isfinite(v) for v in values)
                            scores[field]=mean(values)
                    records.append(dict(method=runs[0]['method'],dataset=dataset,variant=variant,
                        direction=direction,scope=scope,folds=[1,2,3],
                        bits=None if variant=='continuous' else runs[0]['itq_dimension'] if variant=='itq_hamming' else runs[0]['bits'],**scores))
    output=dict(complete=True,expected=batch['expected'],runs=len(batch['runs']),means=records,
                fit_seconds=sum(r['fit_seconds'] for r in batch['runs']),
                evaluation_wall_seconds=sum(r['evaluation_wall_seconds'] for r in batch['runs']))
    (path/'comparison.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False))
    for dataset in sorted({r['dataset'] for r in records}):
        print(dataset,{variant:round(100*mean(r['map_all'] for r in records if r['dataset']==dataset and r['variant']==variant and r['scope']=='unseen_semantics'),4)
                       for variant in ['continuous','itq_hamming','itq_rotation_pq']})
    print('Completed:',output['runs'],'fit_seconds:',round(output['fit_seconds'],2),'evaluation_seconds:',round(output['evaluation_wall_seconds'],2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);summarize(p.parse_args().output)
