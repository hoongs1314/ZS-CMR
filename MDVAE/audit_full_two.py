"""验收两数据集各三折50轮正式批次；不训练，不改指标。"""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import numpy as np
from data_gzsl import Dataset,sha

p=argparse.ArgumentParser();p.add_argument('--run',required=True);args=p.parse_args()
root=Path(args.run);result=json.loads((root/'results.json').read_text());plan=json.loads((root/'plan.json').read_text())
assert result['complete'] and result['mode']=='full' and result['epochs']==50 and result['jobs']==6
assert {(r['dataset'],r['fold']) for r in result['runs']}=={(ds,f) for ds in ['nuswide','coco2017'] for f in (1,2,3)}
inputs=json.loads((root/'inputs.json').read_text());signatures={};summary=[]
for r in result['runs']:
    folder=Path(r['output']);d=Dataset(r['dataset'],r['fold']);training=r['training'];metrics=r['metrics']
    assert training['epochs']==50 and len(training['history'])==50 and training['steps']==3950 and training['train_samples']==5000 and training['query']==4000
    assert training['gallery']==len(d.gallery) and training['checkpoint_reload_exact']
    assert all(v>0 and math.isfinite(v) for v in training['module_parameter_changes'].values())
    assert training['checkpoint_sha256']==sha(folder/'model.pt')
    config=json.loads((folder/'config.json').read_text())
    for name,digest in config['source_sha256'].items():
        assert sha(Path(__file__).parent/name)==digest,('executed source changed',name)
    assert metrics['source_sha256']==sha(folder/'embeddings.npz')
    with np.load(folder/'embeddings.npz') as z:
        assert np.array_equal(z['query_rows'],d.split['query'])
        assert np.array_equal(z['gallery_rows'],np.sort(d.split['gallery']))
        for key in z.files:
            if key.endswith('embeddings'):
                assert z[key].shape==(4000 if key.startswith('query') else len(d.gallery),64)
                assert np.isfinite(z[key]).all()
    labels=d.labels[d.query];seen=labels[:,d.seen].any(1);unseen=labels[:,d.unseen].any(1)
    counts=dict(overall=4000,pure_seen=int((seen&~unseen).sum()),pure_unseen=int((~seen&unseen).sum()),
                mixed=int((seen&unseen).sum()),seen_semantics=int(seen.sum()),unseen_semantics=int(unseen.sum()))
    assert set(metrics['representations'])=={'continuous_cosine'} | {f'random_hyperplane_{b}bit' for b in (8,16,32,64,128)}
    for rep,v in metrics['representations'].items():
        assert len(v['independent_ap_checks'])==6
        for direction,groups in v['scores'].items():
            for group,score in groups.items():
                assert score['queries']==counts[group]
                assert math.isfinite(score['map']) and 0<=score['map']<=1
                assert 0<=score['zero_positive_queries']<=score['queries']
            weighted=sum(groups[g]['map']*groups[g]['queries'] for g in ['pure_seen','pure_unseen','mixed'])/4000
            assert abs(weighted-groups['overall']['map'])<1e-12
        summary.append(dict(dataset=d.name,fold=d.fold,representation=rep,**{g:100*sum(v['scores'][direction][g]['map'] for direction in ['image_to_text','text_to_image'])/2 for g in ['pure_seen','pure_unseen','mixed']}))
    projection=np.load(folder/'projection_64bit.npy')
    assert np.array_equal(projection,np.random.RandomState(config['seed']).normal(size=(64,64)).astype(np.float32))
    for stage in ['train_encode','evaluate']:
        log=Path(plan['logs'])/f'{d.name}_fold{d.fold}_{stage}.log'
        assert log.read_text().rstrip().endswith('EXIT_STATUS 0'),log
    for file in ['model.pt','config.json','training_report.json','metrics.json','embeddings.npz','projection_64bit.npy']:
        signatures[str(folder/file)]=sha(folder/file)
for ds,v in inputs['datasets'].items():
    for name,digest in v['input_sha256'].items():assert sha(name)==digest,name
rows=list(csv.DictReader((root/'summary.csv').open()))
assert len(rows)==6*6*2*6
for row in rows:
    r=next(r for r in result['runs'] if r['dataset']==row['dataset'] and r['fold']==int(row['fold']))
    score=r['metrics']['representations'][row['representation']]['scores'][row['direction']][row['group']]
    assert float(row['MAP@50'])==score['map'] and int(row['queries'])==score['queries']
project=Path(__file__).parent
assert subprocess.check_output(['git','diff','--name-only'],cwd=project,text=True).strip()==''
audit=dict(complete=True,full_jobs=6,checked_input_folds=9,optimizer_steps=23700,
           query_direction_representation_evaluations=288000,csv_rows=432,independent_ap_checks=216,
           original_reference_files_unchanged=True,source_inputs_unchanged=True,
           official_repository_confirmed=False,full_training_matrix_completed=True,
           summary_percent=summary,artifact_sha256=signatures)
(root/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps({k:v for k,v in audit.items() if k!='artifact_sha256'}))
