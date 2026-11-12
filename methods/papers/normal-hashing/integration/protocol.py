"""Fixed indices and analytical tie-aware metrics, protocol 1.1.1."""
import hashlib
import json
from pathlib import Path
import numpy as np

VERSION = 'normal-hashing-tie-aware-v1'

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def load_split(directory, fold):
    directory = Path(directory)
    labels = np.load(directory / 'labels_task.npy', mmap_mode='r')
    with np.load(directory / f'fold_{fold}.npz') as data:
        split = {k: data[k] for k in data.files}
    tr, qu, ga = (split[k] for k in ('train', 'query', 'gallery'))
    seen, unseen = split['seen_columns'], split['unseen_columns']
    assert (len(tr), len(qu)) == (5000, 4000)
    assert all(len(x) == len(np.unique(x)) for x in (tr, qu, ga))
    assert not np.intersect1d(tr, qu).size and not np.intersect1d(qu, ga).size
    assert np.isin(tr, ga).all()
    assert np.array_equal(np.sort(np.r_[qu, ga]), np.sort(split['eligible']))
    assert np.array_equal(np.sort(np.r_[seen, unseen]), np.arange(labels.shape[1]))
    assert not labels[tr][:, unseen].any()
    assert labels[tr][:, seen].any(axis=1).all()
    assert labels[tr][:, seen].any(axis=0).all()
    assert labels[qu][:, unseen].any(axis=1).sum() == 2000
    return labels, split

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
