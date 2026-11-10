"""复用固定三折和 MSIH 缓存，导出共同全局特征，不训练模型或重新划分。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.io import savemat


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(dataset, expected, destination):
    base = Path('/home/gmn/datasets/processed') / (dataset + '_base_v1')
    splits = base.parent / (dataset + '_gzsl_v2')
    features = Path('/home/gmn/datasets/features') / (dataset + '_msih_v1')
    meta = json.loads((features / 'metadata.json').read_text())
    report = json.loads((features / 'report.json').read_text())
    assert report['status'] == 'complete'
    hashes = {name: sha(splits / name) for name in expected[dataset]}
    assert hashes == expected[dataset], 'Local/server split mismatch'
    for name, digest in meta['split_sha256'].items():
        assert sha(splits / name) == digest, name
    for name, digest in meta['base_sha256'].items():
        assert sha(base / name) == digest, name
    labels = np.load(splits / 'labels_task.npy', allow_pickle=False)
    samples = [json.loads(line) for line in (base / 'samples.jsonl').open()]
    manifests = [json.loads(line) for line in (features / 'manifest.jsonl').open()]
    by_row = {int(x['row_index']): x for x in manifests}
    assert len(by_row) == len(manifests)
    folds = []
    counts = []
    for fold in range(1, 4):
        with np.load(splits / ('fold_%d.npz' % fold)) as archive:
            f = {key: archive[key] for key in archive.files}
        train, query, gallery = (f[k] for k in ('train', 'query', 'gallery'))
        seen, unseen = f['seen_columns'], f['unseen_columns']
        assert len(train) == 5000 and len(query) == 4000
        assert not np.intersect1d(train, query).size
        assert not np.intersect1d(gallery, query).size
        assert np.isin(train, gallery).all()
        assert np.array_equal(np.union1d(query, gallery), np.sort(f['eligible']))
        assert not labels[train][:, unseen].any()
        assert labels[train][:, seen].any(axis=0).all()
        assert labels[query][:, unseen].any(axis=1).sum() == 2000
        assert len(set(f['eligible'].tolist())) == len(f['eligible'])
        assert set(f['eligible'].tolist()) == set(by_row)
        assert np.array_equal(np.union1d(seen, unseen), np.arange(labels.shape[1]))
        assert not np.intersect1d(seen, unseen).size
        folds.append(f)
        counts.append({'fold': fold, 'train': len(train), 'query': len(query),
                       'gallery': len(gallery), 'seen_classes': len(seen),
                       'unseen_classes': len(unseen),
                       'mixed_queries': int((labels[query][:,seen].any(1) & labels[query][:,unseen].any(1)).sum())})
    rows = np.sort(folds[0]['eligible'])
    assert len(rows) == meta['eligible_count'] == report['selected']
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(splits / 'classes.json', destination / 'classes.json')
    shutil.copyfile(splits / 'protocol.json', destination / 'protocol.json')
    for fold in range(1, 4):
        shutil.copyfile(splits / ('fold_%d.npz' % fold), destination / ('fold_%d.npz' % fold))
    np.save(destination / 'row_indices.npy', rows)
    np.save(destination / 'labels.npy', labels[rows])
    image = np.lib.format.open_memmap(destination / 'image.npy', mode='w+', dtype='float32', shape=(len(rows),512))
    text = np.lib.format.open_memmap(destination / 'text.npy', mode='w+', dtype='float32', shape=(len(rows),512))
    with (destination / 'samples.jsonl').open('w') as out:
        for index, row in enumerate(rows):
            entry = by_row[int(row)]
            sample = samples[int(row)]
            assert sample['row_index'] == int(row)
            assert sample['sample_id'] == entry['sample_id']
            path = (features / entry['feature_path']).resolve()
            assert features.resolve() in path.parents
            item = np.load(path, allow_pickle=True).item()
            assert item['row_index'] == row and item['sample_id'] == sample['sample_id']
            assert np.array_equal(item['label'].reshape(-1), labels[row])
            for key, heads in [('image_attn',144), ('text_attn',96)]:
                a = item[key]
                assert a.shape == (1,heads,512) and a.dtype == np.float32 and np.isfinite(a).all()
            for key, target in [('image_feat', image), ('text_feat', text)]:
                a = item[key]
                assert a.shape == (1,512) and a.dtype == np.float32 and np.isfinite(a).all()
                target[index] = a[0]
            out.write(json.dumps({'offset':index, 'row_index':int(row), 'sample_id':sample['sample_id']})+'\n')
            if (index + 1) % 10000 == 0:
                print(dataset, index + 1, '/', len(rows), flush=True)
    image.flush()
    text.flush()
    # MATLAB 使用从 1 开始的紧凑数组下标，global row_index 始终保留为零基。
    mat = {'image':image, 'text':text, 'labels':labels[rows], 'row_indices':rows}
    for index, fold in enumerate(folds, 1):
        for key in ('train','query','gallery'):
            mat['fold%d_%s' % (index,key)] = np.searchsorted(rows, fold[key])+1
        for key in ('seen_columns','unseen_columns'):
            mat['fold%d_%s' % (index,key)] = fold[key]+1
    savemat(destination / 'dataset.mat', mat, do_compression=False)
    out_report = {'status':'complete', 'dataset':dataset, 'samples':len(rows), 'folds':counts,
                  'source_features':str(features), 'source_metadata_sha256':sha(features/'metadata.json'),
                  'split_sha256':hashes, 'global_features':'raw frozen CLIP ViT-B/16, no new normalization',
                  'all_feature_arrays_validated':True,
                  'output_sha256':{p.name:sha(p) for p in destination.iterdir() if p.is_file()}}
    (destination/'report.json').write_text(json.dumps(out_report, indent=2))
    print(json.dumps(out_report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['nuswide','coco2017','mirflickr'], required=True)
    parser.add_argument('--expected', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.dataset, json.loads(args.expected.read_text()), args.output)
