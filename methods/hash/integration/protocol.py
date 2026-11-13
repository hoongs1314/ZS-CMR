"""对已有图文二值码进行四口径评分；不读取训练划分或执行训练。"""
import json
from pathlib import Path
import numpy as np

VERSION = 'normal-hashing-tie-aware-v1'

def tie_metrics(distance, relevant, topk=50):
    """Expected AP under uniform permutations within each exact distance tie."""
    distance, relevant = np.asarray(distance), np.asarray(relevant, dtype=bool)
    if not len(distance):
        raise ValueError('Empty gallery')
    if not relevant.any():
        return np.zeros(3, dtype=np.float64)
    _, inverse, counts = np.unique(distance, return_inverse=True, return_counts=True)
    positives = np.bincount(inverse, weights=relevant, minlength=len(counts))
    ap = apk = hits = 0.0
    before = pos_before = 0
    k = min(topk, len(distance))
    for n, m in zip(counts, positives):
        n = int(n)
        j = np.arange(1, n + 1, dtype=np.float64)
        # Conditional expected number of earlier positives given a hit at position j.
        earlier = (j - 1) * (m - 1) / (n - 1) if n > 1 else np.zeros(1)
        contribution = (m / n) * (pos_before + 1 + earlier) / (before + j)
        ap += contribution.sum()
        take = max(0, min(n, k - before))
        apk += contribution[:take].sum()
        hits += take * m / n
        before += n
        pos_before += m
    return np.array([ap / pos_before, hits / k, apk / min(topk, pos_before)])

def evaluate(qi, qt, gi, gt, qlabels, glabels, seen, unseen, output):
    output = Path(output)
    qseen, qunseen = qlabels[:, seen].any(1), qlabels[:, unseen].any(1)
    groups = {'seen_semantics': (qseen, 'seen'), 'unseen_semantics': (qunseen, 'unseen'),
              'pure_unseen': (~qseen & qunseen, 'unseen'),
              'mixed_unseen_semantics': (qseen & qunseen, 'unseen'),
              'overall': (np.ones(len(qi), bool), 'all'),
              'pure_seen': (qseen & ~qunseen, 'all'),
              'mixed_any_label': (qseen & qunseen, 'all')}
    all_results = {}
    details = {}
    for direction, query, gallery in [('i2t', qi, gt), ('t2i', qt, gi)]:
        if not np.isin(query, [-1, 1]).all() or not np.isin(gallery, [-1, 1]).all():
            raise ValueError('Hash codes must contain exactly -1/+1 values')
        # float32 dot products avoid int8 overflow for 128-bit codes.
        gallery = gallery.astype(np.float32)
        metrics = {s: np.zeros((len(query), 3)) for s in ('seen', 'unseen', 'all')}
        zeros = {s: np.zeros(len(query), bool) for s in metrics}
        for row, code in enumerate(query.astype(np.float32)):
            d = np.rint((query.shape[1] - gallery @ code) / 2).astype(np.int16)
            for semantic, columns in [('seen', seen), ('unseen', unseen), ('all', np.arange(qlabels.shape[1]))]:
                relevant = (glabels[:, columns] & qlabels[row, columns]).any(1)
                metrics[semantic][row] = tie_metrics(d, relevant)
                zeros[semantic][row] = not relevant.any()
        result = {}
        for name, (mask, semantic) in groups.items():
            vals = metrics[semantic][mask]
            result[name] = dict(zip(('mAP@ALL','P@50','mAP@50'), vals.mean(0).tolist() if len(vals) else [None]*3))
            result[name].update(queries=int(mask.sum()), gallery=len(gallery), zero_positive_queries=int(zeros[semantic][mask].sum()))
        result['H'] = {}
        for metric in ('mAP@ALL','P@50','mAP@50'):
            s, u = result['seen_semantics'][metric], result['unseen_semantics'][metric]
            result['H'][metric] = None if s is None or u is None else (2*s*u/(s+u) if s+u else 0.0)
        all_results[direction] = result
        details.update({f'{direction}_{k}': v for k,v in metrics.items()})
    np.savez_compressed(output/'per_query.npz', **details)
    (output/'metrics.json').write_text(json.dumps({'scorer': VERSION, 'directions':all_results},indent=2),encoding='utf-8')
    return all_results
