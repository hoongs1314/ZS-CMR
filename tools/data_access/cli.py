"""按模型去重准备数据；已有数组直接复用，固定划分只读。"""
import os, sys
from pathlib import Path as _RuntimePath
sys.path.insert(0, str(next(p for p in _RuntimePath(__file__).resolve().parents if (p / '零样本跨模态检索固定实验指导方案.md').is_file())))
from tools.runtime.config import settings, dataset_paths
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from .catalog import DATASETS, MODELS, ORDER


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def paths(root, ds):
    return {k: root / section / (ds + suffix) for k, section, suffix in [
        ('base', 'processed', '_base'), ('splits', 'processed', '_splits'),
        ('heads', 'features', '_clip_heads'), ('global', 'processed', '_clip_global'),
        ('semantics', 'processed', '_class_semantics'),
        ('tzshml', 'features', '_tzshml')]}


def validate_splits(p, ds):
    from .fixed_splits import validate_directory
    validate_directory(ds, p)
    full, count, classes = DATASETS[ds]
    y = np.load(p / 'labels_task.npy', mmap_mode='r', allow_pickle=False)
    if y.shape != (full, classes):
        raise ValueError(f'{ds}: labels shape {y.shape}')
    records = {}
    for f in (1, 2, 3):
        with np.load(p / f'fold_{f}.npz', allow_pickle=False) as z:
            t, q, g, e, s, u = [z[k] for k in ('train', 'query', 'gallery', 'eligible', 'seen_columns', 'unseen_columns')]
        for a in (t, q, g, e):
            if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) or len(np.unique(a)) != len(a) or np.any(a < 0) or np.any(a >= full):
                raise ValueError('Invalid or duplicate global row IDs')
        if (len(t), len(q), len(e)) != (5000, 4000, count):
            raise ValueError('Fixed split size mismatch')
        if np.intersect1d(t,q).size or np.intersect1d(q,g).size or not np.isin(t,g).all() or not np.array_equal(np.union1d(q,g),np.sort(e)):
            raise ValueError('Train/query/gallery overlap or coverage mismatch')
        if np.intersect1d(s,u).size or not np.array_equal(np.union1d(s,u),np.arange(classes)):
            raise ValueError('Class partition mismatch')
        if y[t][:,u].any() or not y[t][:,s].any(1).all() or y[q][:,u].any(1).sum()!=2000:
            raise ValueError('Seen/unseen split mismatch')
        records[f'fold_{f}.npz'] = sha(p / f'fold_{f}.npz')
    records.update({n:sha(p/n) for n in ('classes.json','labels_task.npy')})
    return y, np.sort(e), records


def check_globals(p, y, rows):
    actual = np.load(p/'row_indices.npy', allow_pickle=False)
    if not np.array_equal(actual, rows) or not np.array_equal(np.load(p/'labels.npy'),y[rows]):
        raise ValueError('Global features row/label mismatch')
    report = json.loads((p/'report.json').read_text())
    if report['status'] != 'complete':
        raise ValueError('Incomplete feature export')
    for name in ('image.npy','text.npy'):
        a = np.load(p/name,mmap_mode='r',allow_pickle=False)
        if a.shape != (len(rows),512) or a.dtype != np.float32:
            raise ValueError(f'Invalid feature contract: {p/name}')
        for start in range(0,len(a),8192):
            if not np.isfinite(a[start:start+8192]).all():
                raise ValueError('Nonfinite features')
        expected = report.get('output_sha256',{}).get(name)
        if not expected or sha(p/name) != expected:
            raise ValueError(f'Feature checksum mismatch: {p/name}')


def check_raw(p, ds, rows):
    samples = [json.loads(l) for l in (p/'samples.jsonl').open(encoding='utf-8')]
    if len(samples)!=DATASETS[ds][0] or any(s['row_index']!=i for i,s in enumerate(samples)):
        raise ValueError('Base row mapping mismatch')
    kind = {'nuswide':'tags_1k','coco2017':'caption','mirflickr':'tags'}[ds]
    by_id = {samples[int(r)]['sample_id']:int(r) for r in rows}
    found = set()
    for line in (p/'texts.jsonl').open(encoding='utf-8'):
        t=json.loads(line)
        if t['sample_id'] in by_id and t['kind']==kind:
            r=by_id[t['sample_id']]
            if t['text_id'] not in samples[r]['text_ids'] or not t['text'].strip():
                raise ValueError('Invalid paired text')
            found.add(r)
    if found != set(rows.tolist()):
        raise ValueError('Missing eligible paired texts')
    return {'image_files':'not opened; original model loader retains transforms',
            'samples_sha256':sha(p/'samples.jsonl'),'texts_sha256':sha(p/'texts.jsonl')}


def export_mat(p, split, rows):
    from scipy.io import savemat
    values={k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ('image','text','labels','row_indices')}
    for f in (1,2,3):
        with np.load(split/f'fold_{f}.npz') as z:
            for k in ('train','query','gallery'):
                values[f'fold{f}_{k}']=np.searchsorted(rows,z[k])+1
            for k in ('seen_columns','unseen_columns'):
                values[f'fold{f}_{k}']=z[k]+1
    # MAT 中训练索引为一基紧凑位置；row_indices 继续使用原始零基行号。
    tmp=p/'dataset.partial.mat'
    savemat(tmp,values,do_compression=False)
    tmp.rename(p/'dataset.mat')


def make_tzshml(p, source, rows):
    if p.exists():
        m=json.loads((p/'manifest.json').read_text())
        if not m['complete'] or not all(sha(p/n)==h for n,h in m['file_sha256'].items()):
            raise ValueError('TZSHML cache signature mismatch')
        return
    p.mkdir(parents=True)
    for name,src in [('image.npy','image.npy'),('text.npy','text.npy'),('row_index.npy','row_indices.npy')]:
        os.symlink((source/src).resolve(),p/name)
    m={'complete':True,'rows':len(rows),'dimension':512,'normalization':'none; original CLIP globals',
       'source':str(source),'file_sha256':{n:sha(p/n) for n in ('image.npy','text.npy','row_index.npy')}}
    (p/'manifest.json').write_text(json.dumps(m,indent=2))


def build_plan(root, models, datasets):
    needs=set(k for m in models for k in MODELS[m])
    result=[]
    for ds in datasets:
        p=paths(root,ds)
        for kind in ORDER:
            if kind not in needs:continue
            target=p['base'] if kind=='raw' else p['global']/'dataset.mat' if kind=='mat' else p[kind]
            result.append({'dataset':ds,'kind':kind,'path':str(target),
                           'action':'validate/reuse' if target.exists() else ('missing_source' if kind in ('raw','heads') else 'prepare'),
                           'models':[m for m in models if kind in MODELS[m]]})
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['plan','prepare'])
    ap.add_argument('--models',nargs='+',choices=sorted(MODELS),required=True)
    ap.add_argument('--datasets',nargs='+',choices=sorted(DATASETS),required=True)
    ap.add_argument('--data-root',type=Path,default=(settings()['data']))
    ap.add_argument('--checkpoint',type=Path,default=settings()['clip'])
    ap.add_argument('--device',default=settings()['device'])
    ap.add_argument('--report',type=Path,help='prepare 的新报告路径，不能覆盖已有报告')
    a=ap.parse_args();a.models=list(dict.fromkeys(a.models));a.datasets=list(dict.fromkeys(a.datasets))
    plan=build_plan(a.data_root,a.models,a.datasets)
    if a.command=='plan':
        print(json.dumps(plan,indent=2,ensure_ascii=False));return
    if a.report and a.report.exists():ap.error('report already exists')
    guide=Path(__file__).resolve().parents[2]/'零样本跨模态检索固定实验指导方案.md'
    report={'guide_version':'1.1.3','guide_sha256':sha(guide) if guide.exists() else None,
            'preparation_code_sha256':sha(Path(__file__)), 'training_started':False,'steps':[]}
    for ds in a.datasets:
        p=paths(a.data_root,ds);y,rows,hashes=validate_splits(p['splits'],ds)
        expected=json.loads((Path(__file__).parent/'legacy/zscmr_common/expected_server_splits.json').read_text())
        for job in [j for j in plan if j['dataset']==ds]:
            kind=job['kind'];details={}
            if kind=='raw':details=check_raw(p['base'],ds,rows)
            elif kind=='heads':
                m=json.loads((p['heads']/'metadata.json').read_text());r=json.loads((p['heads']/'report.json').read_text())
                if r['status']!='complete' or m['eligible_count']!=len(rows):raise ValueError('Incomplete MSIH features')
                for n,h in m['split_sha256'].items():
                    if sha(p['splits']/n)!=h:raise ValueError('MSIH split mismatch')
                for n,h in m['base_sha256'].items():
                    if sha(p['base']/n)!=h:raise ValueError('MSIH base signature mismatch')
                details={'validation':'metadata, base and split signatures; per-row tensors checked by native loader'}
            elif kind=='global':
                if not p['global'].exists():
                    if shutil.disk_usage(a.data_root).free < len(rows)*512*8 + 2*1024**3:raise OSError('Insufficient disk space')
                    from .export_globals import prepare
                    prepare(ds,expected,p['global'],a.data_root)
                check_globals(p['global'],y,rows)
            elif kind=='mat':
                if not (p['global']/'dataset.mat').exists():
                    if shutil.disk_usage(a.data_root).free < len(rows)*512*8 + 2*1024**3:raise OSError('Insufficient disk space')
                    export_mat(p['global'],p['splits'],rows)
                from scipy.io import loadmat
                mat=loadmat(p['global']/'dataset.mat',variable_names=['row_indices'])
                if not np.array_equal(mat['row_indices'].ravel(),rows):raise ValueError('MAT row mapping mismatch')
            elif kind=='semantics':
                if not p['semantics'].exists():
                    if not a.checkpoint:ap.error('missing class semantics requires --checkpoint')
                    subprocess.run([sys.executable,str(Path(__file__).parent/'extract_class_semantics.py'),
                        '--splits',str(p['splits']),'--checkpoint',str(a.checkpoint),'--output',str(p['semantics']),
                        '--device',a.device],check=True)
                meta=json.loads((p['semantics']/'metadata.json').read_text())
                if meta['classes_sha256']!=sha(p['splits']/'classes.json') or meta['sha256']!=sha(p['semantics']/'class_semantics.npy'):
                    raise ValueError('Class semantic signature mismatch')
                from scipy.io import loadmat
                vectors=np.load(p['semantics']/'class_semantics.npy',allow_pickle=False)
                if vectors.shape!=(DATASETS[ds][2],512) or not np.isfinite(vectors).all():raise ValueError('Class semantic shape mismatch')
                mat=loadmat(p['semantics']/'class_semantics.mat')['class_semantics']
                if not np.array_equal(vectors,mat):raise ValueError('Class semantic MAT mismatch')
            elif kind=='tzshml':make_tzshml(p['tzshml'],p['global'],rows)
            report['steps'].append(dict(job,split_sha256=hashes,details=details,status='complete'))
    report['notes']=['TZSHML class attributes remain method-specific (GloVe/author attributes).',
                     'Raw images and weights are checked by original loaders before training.',
                     'PCA, ITQ, kernels and all fitted transforms remain train-only per fold.']
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        with a.report.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2,ensure_ascii=False)
    print(json.dumps({'status':'complete','steps':len(report['steps'])}))
