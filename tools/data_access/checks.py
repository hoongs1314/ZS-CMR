"""恢复既有 checks-v1.1.2 名单；不重新抽样，也不读取模型成绩。"""
import json
import shutil
from pathlib import Path

import numpy as np

from .fixed_splits import array_sha, validate_directory
from tools.runtime.config import dataset_paths, settings

BUNDLE = Path(__file__).resolve().parents[2] / 'config/checks'


def validate_checks(dataset, fold, labels, split, path=None):
    """核对冻结名单身份和内外层隔离，返回全局行号数组。"""
    path = Path(path) if path is not None else settings()['checks'] / dataset / f'fold_{fold}.npz'
    registry = json.loads((BUNDLE / 'manifest.json').read_text(encoding='utf-8'))
    expected = next(r for r in registry['folds'] if r['dataset'] == dataset and r['fold'] == fold)
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    actual = {k: dict(shape=list(v.shape), dtype=str(v.dtype), sha256=array_sha(v)) for k, v in arrays.items()}
    if actual != expected['arrays']:
        raise ValueError(f'{dataset} fold {fold}: 检查名单与冻结基准不同')
    fixed = json.loads((BUNDLE.parent / 'fixed_splits.json').read_text(encoding='utf-8'))[dataset]
    if array_sha(labels) != fixed['labels'] or {k: array_sha(v) for k, v in split.items()} != fixed['folds'][str(fold)]:
        raise ValueError('检查名单所依赖的正式标签或索引发生变化')
    check, train, query, gallery, seen, held = [arrays[k] for k in
        ('check', 'inner_train', 'inner_query', 'inner_gallery', 'inner_seen_columns', 'heldout_columns')]
    outer_train, outer_query, outer_gallery, outer_seen, outer_unseen = [split[k] for k in
        ('train', 'query', 'gallery', 'seen_columns', 'unseen_columns')]
    assert len(check) == len(np.unique(check)) == 1000
    assert np.isin(check, outer_gallery).all() and not np.intersect1d(check, np.union1d(outer_train, outer_query)).size
    assert not labels[check][:, outer_unseen].any() and labels[check][:, outer_seen].any(0).all()
    assert np.array_equal(arrays['outer_seen_columns'], outer_seen) and np.array_equal(arrays['outer_unseen_columns'], outer_unseen)
    assert np.array_equal(np.union1d(seen, held), np.sort(outer_seen)) and not np.intersect1d(seen, held).size
    assert np.array_equal(gallery, outer_train)
    assert np.array_equal(train, gallery[~labels[gallery][:, held].any(1)])
    assert np.array_equal(query, check[labels[check][:, held].any(1)])
    assert len(train) and len(query) and not np.intersect1d(query, gallery).size
    assert labels[train][:, seen].any(0).all() and labels[query][:, held].any(0).all()
    assert labels[gallery][:, held].any(0).all() and not labels[train][:, held].any()
    return arrays


def prepare_checks(dataset):
    """已有文件只校验；缺失折从仓库冻结资源复制，保留现有数据。"""
    splits = dataset_paths(dataset)['splits']
    validate_directory(dataset, splits)
    labels = np.load(splits / 'labels_task.npy', allow_pickle=False)
    target = settings()['checks'] / dataset
    prepared = []
    for fold in (1, 2, 3):
        with np.load(splits / f'fold_{fold}.npz', allow_pickle=False) as z:
            split = dict(z)
        path = target / f'fold_{fold}.npz'
        source = path if path.exists() else BUNDLE / dataset / path.name
        arrays = validate_checks(dataset, fold, labels, split, source)
        if not path.exists():
            target.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as output, source.open('rb') as input_file:
                shutil.copyfileobj(input_file, output)
        prepared.append(dict(fold=fold, check=len(arrays['check']), inner_train=len(arrays['inner_train']),
                             inner_query=len(arrays['inner_query']), path=str(path)))
    return dict(dataset=dataset, version='checks-v1.1.2', status='complete', folds=prepared)
