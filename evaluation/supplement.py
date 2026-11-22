"""指南 4.2 的独立补充评价；复用当前表示和公共评分器，不重新拟合。"""
from pathlib import Path

import numpy as np

from evaluation.feature_io import sha, write_json
from tools.runtime.config import settings


def check_path(dataset, fold):
    return settings()['checks'] / dataset / f'fold_{fold}.npz'


def load_checks(dataset, fold, labels, split):
    path = check_path(dataset, fold)
    from tools.data_access.checks import validate_checks
    data = validate_checks(dataset, fold, labels, split, path=path)
    return data['check'], path


def evaluate_supplement(features, labels, split, checks, scorer, device, output):
    """features 与 query/gallery 原索引顺序一致；scorer 遵循公共双向单方向接口。"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    query, gallery = split['query'], split['gallery']
    ql, gl = labels[query], labels[gallery]
    seen, unseen = split['seen_columns'], split['unseen_columns']
    pure_q = ql[:, unseen].any(1) & ~ql[:, seen].any(1)
    pure_g = gl[:, unseen].any(1) & ~gl[:, seen].any(1)
    retained = ~np.isin(gallery, np.union1d(split['train'], checks))
    full_q, full_g = np.ones(len(query), bool), np.ones(len(gallery), bool)
    report = dict(complete=False, protocol='1.1.3', guide_section='4.2', directions={})
    write_json(output / 'results.json', report)
    for direction, qm, gm in [('I2T', 'image', 'text'), ('T2I', 'text', 'image')]:
        q, g = features['query_' + qm], features['gallery_' + gm]

        def measure(name, qmask, gmask, columns=None):
            if not qmask.any():
                return dict(status='no_queries', queries=0, gallery_count=int(gmask.sum()), metrics=None)
            if not gmask.any():
                raise ValueError('补充评价候选库为空: ' + name)
            qlabels, glabels = ql[qmask], gl[gmask]
            s, u = seen, unseen
            if columns is not None:
                # 逐类诊断只按该类判相关，其他共享标签不贡献命中。
                qlabels, glabels = qlabels[:, columns], glabels[:, columns]
                s, u = np.array([], dtype=int), np.arange(len(columns))
            metrics, arrays = scorer(q[qmask], g[gmask], qlabels, glabels, s, u, device)
            if not all(np.isfinite(v).all() for v in arrays.values()):
                raise ValueError('补充评价出现非有限值')
            target = output / (direction + '_' + name + '_per_query.npz')
            np.savez_compressed(target, query_rows=query[qmask], gallery_rows=gallery[gmask], **arrays)
            return dict(status='complete', queries=int(qmask.sum()), gallery_count=int(gmask.sum()),
                        metrics=metrics, per_query=target.name, per_query_sha256=sha(target))

        report['directions'][direction] = dict(
            pure_unseen_gallery=measure('pure_unseen_gallery', pure_q, pure_g),
            exclude_train_and_checks=measure('exclude_train_and_checks', full_q, retained),
            per_unseen_class={str(int(c)): measure('class_' + str(int(c)), ql[:, c].astype(bool), full_g, [c]) for c in unseen},
        )
        write_json(output / 'results.json', report)
    report['complete'] = True
    write_json(output / 'results.json', report)
    return report
